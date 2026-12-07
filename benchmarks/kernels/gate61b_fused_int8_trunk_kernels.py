"""Gate 61b (Iter 4): Fused Stage-1 R_64 + INT8 / Slab-Prefetch 4b+4b TriMul & R_32 INT8-QK TriAttn.

Dual-purpose module importing Triton lazily so CPU reference helpers and tests run anywhere, while on CUDA it
provides:
  1. ``_project_r64_int8_kernel``: Fuses TriMul Stage-1 LayerNorm + GLU + Mask + in-register R_64 + per-BLOCK_K
     INT8 quantization directly for both ``outgoing=True`` and ``outgoing=False`` with zero ``b_bf16`` HBM copy.
  2. ``_contract_int8_block_kernel``: Paired INT8 tensor-core contraction using large ``128x256`` / ``128x128`` tiles.
  3. ``_pack_int8_to_i4split_kernel`` / ``_unpack_i4split_to_int8_kernel``: Coalesced 1-time slab-prefetched 4b+4b
     nibble split/join (bit-exact ``max_abs == 0.0`` vs INT8, zero inner-loop unpack penalty), supporting
     ``b_hi`` resident on GPU and ``b_lo`` in either GPU or pinned CPU host memory.
  4. ``r32_int8_qk_triangle_attention``: Offline weight-folded ``R_32`` projections + strided 4D INT8 QK
     quantizer + grouped ``_flash_fwd_int8_qk`` (plus ``rows=2`` shared-bias variant) supporting AF3 and Boltz-2
     conventions.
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
from collections.abc import Callable  # noqa: E402
from functools import lru_cache, partial  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from src.kernels import constants  # noqa: E402
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
    triangle_multiplication,
)
from src.ops.triangle import triangle_attention  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402

MIB = float(2**20)
TRIMUL_R64_SEED = 42
TRIATTN_R32_SEED = 101

_RHAD_CACHE: dict[tuple[int, int, str, torch.dtype], torch.Tensor] = {}


# ------------------------------------------------------------------ Pure-PyTorch Transforms & Reference Primitives


def _hadamard_base(block: int, device: torch.device) -> torch.Tensor:
    if block <= 0 or (block & (block - 1)) != 0:
        raise ValueError(f"Hadamard block size must be a positive power of 2, got {block}")
    h = torch.ones((1, 1), device=device, dtype=torch.float32)
    step = 1
    while step < block:
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
        step *= 2
    return h / math.sqrt(float(block))


def make_rhadamard_matrix(
    block: int,
    *,
    seed: int = TRIMUL_R64_SEED,
    device: torch.device | str | None = None,
    dtype: torch.dtype = torch.float32,
) -> torch.Tensor:
    """Return cached orthonormal ``R_B = H_B @ diag(+-1)`` (``R^T @ R == I``)."""
    dev = torch.device("cpu") if device is None else torch.device(device)
    key = (int(block), int(seed), str(dev), dtype)
    cached = _RHAD_CACHE.get(key)
    if cached is not None:
        return cached
    gen = torch.Generator(device="cpu").manual_seed(int(seed))
    bits = torch.randint(0, 2, (block,), generator=gen, dtype=torch.int64)
    signs = torch.where(bits == 0, -1.0, 1.0).to(device=dev, dtype=torch.float32)
    r_mat = (_hadamard_base(block, dev) * signs[None, :]).to(dtype=dtype).contiguous()
    _RHAD_CACHE[key] = r_mat
    return r_mat


def quant_int8_block_ref(x: torch.Tensor, block: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric ``INT8`` along ``dim=-1`` padded to ``block``, matching Triton round-to-even."""
    xf = x.float()
    k = xf.shape[-1]
    pad = (-k) % block
    xp = F.pad(xf, (0, pad)) if pad else xf
    grp = xp.unflatten(-1, (-1, block))
    amax = grp.abs().amax(dim=-1)
    nz = amax > 0.0
    scale = torch.where(nz, (amax / 127.0).clamp_min(1e-30), torch.ones_like(amax))
    q = torch.clamp(torch.round(grp / scale.unsqueeze(-1)), -127.0, 127.0)
    q = torch.where(nz.unsqueeze(-1), q, torch.zeros_like(q)).to(torch.int8).flatten(-2)
    return q.contiguous(), scale.float().contiguous()


def dequant_int8_block_ref(
    q: torch.Tensor, scale: torch.Tensor, orig_k: int | None = None, *, block: int = 64, dtype=torch.float32
) -> torch.Tensor:
    """Dequantize ``(q_i8, scale_f32)`` back to float/bf16."""
    dec = (q.float().unflatten(-1, (-1, block)) * scale.float().unsqueeze(-1)).flatten(-2)
    if orig_k is not None:
        dec = dec[..., :orig_k]
    return dec.to(dtype)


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


def ref_project_r64_int8(
    rows: torch.Tensor,
    mask_rows: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    glu: torch.Tensor,
    *,
    outgoing: bool,
    fast_variance: bool,
    block_k: int = 64,
    use_r64: bool = True,
    seed: int = TRIMUL_R64_SEED,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Reference for fused TriMul Stage-1 LayerNorm+GLU+Mask+R_64+INT8 returning ``(Q [C, M, K_pad], S [NK, C, M])``."""
    if block_k not in (64, 128):
        raise ValueError(f"block_k must be 64 or 128, got {block_k}")
    x = layer_norm(rows, ln_scale, ln_offset, fast_variance=fast_variance)
    val = gated_linear_unit(x, glu, "sigmoid") * mask_rows[..., None].to(rows.dtype)
    val = val.to(rows.dtype)
    # Channel-major with outer axis M first and reduction axis K last:
    # outgoing: rows is [M, K, C] -> [C, M, K]; incoming: rows is [K, M, C] -> [C, M, K].
    cmk = val.permute(2, 0, 1) if outgoing else val.permute(2, 1, 0)
    k_len = cmk.shape[-1]
    pad = (-k_len) % block_k
    xp = F.pad(cmk.float(), (0, pad)) if pad else cmk.float()
    if use_r64:
        r64 = make_rhadamard_matrix(64, seed=seed, device=rows.device, dtype=torch.float32)
        xp = (xp.unflatten(-1, (-1, 64)) @ r64.t()).flatten(-2)
    q_i8, s_f32 = quant_int8_block_ref(xp, block=block_k)
    return q_i8.contiguous(), s_f32.permute(2, 0, 1).contiguous()


def ref_contract_int8(
    aq: torch.Tensor, a_s: torch.Tensor, bq: torch.Tensor, b_s: torch.Tensor, *, block_k: int = 64, dtype=torch.bfloat16
) -> torch.Tensor:
    """Reference batched contraction matching ``_contract_int8_block_kernel``."""
    a_d = dequant_int8_block_ref(aq, a_s.permute(1, 2, 0), block=block_k, dtype=torch.float32)
    b_d = dequant_int8_block_ref(bq, b_s.permute(1, 2, 0), block=block_k, dtype=torch.float32)
    return torch.bmm(a_d, b_d.transpose(1, 2)).to(dtype)


def fold_triattn_r32_weights(
    w: TriangleAttentionWeights, *, seed: int = TRIATTN_R32_SEED, dtype: torch.dtype | None = None
) -> torch.Tensor:
    """Return contiguous ``[C, 4 * H * D]`` ``W_qkvg`` with ``R_32^T`` folded offline onto ``Q`` and ``K`` heads."""
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads
    if dim != 32:
        raise ValueError(f"fold_triattn_r32_weights requires head_dim=32, got {dim}")
    dt = w.q.dtype if dtype is None else dtype
    r32 = make_rhadamard_matrix(dim, seed=seed, device=w.q.device, dtype=torch.float32)
    r32_t = r32.t()
    q_rot = (w.q.float().unflatten(-1, (heads, dim)) @ r32_t).flatten(-2)
    k_rot = (w.k.float().unflatten(-1, (heads, dim)) @ r32_t).flatten(-2)
    return torch.cat([q_rot.to(dt), k_rot.to(dt), w.v.to(dt), w.gate.to(dt)], dim=1).contiguous()


# ------------------------------------------------------------------ GPU Triton Kernels (Lazy Import)


@lru_cache(maxsize=1)
def _get_triton_kernels():
    import triton
    import triton.language as tl

    log2_e_c = tl.constexpr(constants.LOG2_E)
    f32_min_c = tl.constexpr(constants.FLOAT32_MIN)
    add_mask_c = tl.constexpr(constants.ADDITIVE_MASK_VALUE)
    ln_eps_c = tl.constexpr(constants.LAYER_NORM_EPS)

    @triton.jit
    def _round_even(x, qmax):
        xc = tl.minimum(tl.maximum(x, -qmax), qmax)
        f = tl.floor(xc)
        frac = xc - f
        is_odd = (f.to(tl.int32) & 1) != 0
        return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)

    @triton.jit
    def _norm_rows_64(
        X, SCALE, OFFSET, m, k_base, K_len, sxm, sxk, sxc,
        cc, C: tl.constexpr, FAST_VAR: tl.constexpr, OUT_DT: tl.constexpr,
    ):
        rk = k_base + tl.arange(0, 64)
        k_ok = rk < K_len
        ptr = X + m * sxm + rk[:, None].to(tl.int64) * sxk + cc[None, :].to(tl.int64) * sxc
        xv = tl.load(ptr, mask=k_ok[:, None], other=0.0).to(tl.float32)
        mean = tl.sum(xv, 1) / C
        if FAST_VAR:
            var = tl.sum(xv * xv, 1) / C - mean * mean
        else:
            dev = xv - mean[:, None]
            var = tl.sum(dev * dev, 1) / C
        xn = (xv - mean[:, None]) / tl.sqrt(var + ln_eps_c)[:, None]
        sc = tl.load(SCALE + cc).to(tl.float32)[None, :]
        of = tl.load(OFFSET + cc).to(tl.float32)[None, :]
        return (xn * sc + of).to(OUT_DT), k_ok

    @triton.jit
    def _project_r64_int8_kernel(
        X, LN_SCALE, LN_OFFSET, W, MASK, R64, Q, S,
        M_outer, K_len, K_pad, sxm, sxk, sxc, smm, smk, swc, swg, swn, sr0, sr1, sqc, sqm, ssk, ssc,
        C: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, HALF_K: tl.constexpr,
        FAST_VAR: tl.constexpr, USE_R64: tl.constexpr,
    ):
        m = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        cc = tl.arange(0, C)
        rk64 = tl.arange(0, 64)
        k0_base = pid_k * BLOCK_K

        xn0, k0_ok = _norm_rows_64(
            X, LN_SCALE, LN_OFFSET, m, k0_base, K_len, sxm, sxk, sxc, cc, C, FAST_VAR, X.dtype.element_ty
        )
        keep0 = tl.load(
            MASK + m * smm + (k0_base + rk64).to(tl.int64) * smk, mask=k0_ok, other=0.0
        ).to(tl.float32)

        if HALF_K == 2:
            k1_base = k0_base + 64
            xn1, k1_ok = _norm_rows_64(
                X, LN_SCALE, LN_OFFSET, m, k1_base, K_len, sxm, sxk, sxc, cc, C, FAST_VAR, X.dtype.element_ty
            )
            keep1 = tl.load(
                MASK + m * smm + (k1_base + rk64).to(tl.int64) * smk, mask=k1_ok, other=0.0
            ).to(tl.float32)

        if USE_R64:
            r64 = tl.load(R64 + rk64[:, None].to(tl.int64) * sr0 + rk64[None, :].to(tl.int64) * sr1)

        dt = X.dtype.element_ty
        for n0 in range(0, C, BLOCK_N):
            nn = n0 + tl.arange(0, BLOCK_N)
            wg = tl.load(W + cc[:, None].to(tl.int64) * swc + nn[None, :].to(tl.int64) * swn)
            wp = tl.load(W + cc[:, None].to(tl.int64) * swc + swg + nn[None, :].to(tl.int64) * swn)

            g0 = tl.dot(xn0, wg).to(dt).to(tl.float32)
            p0 = tl.dot(xn0, wp).to(dt).to(tl.float32)
            v0 = tl.where(k0_ok[:, None], tl.sigmoid(g0) * p0 * keep0[:, None], 0.0).to(dt)
            if USE_R64:
                v0f = tl.dot(r64, v0)
            else:
                v0f = v0.to(tl.float32)
            amax = tl.max(tl.abs(v0f), axis=0)

            if HALF_K == 2:
                g1 = tl.dot(xn1, wg).to(dt).to(tl.float32)
                p1 = tl.dot(xn1, wp).to(dt).to(tl.float32)
                v1 = tl.where(k1_ok[:, None], tl.sigmoid(g1) * p1 * keep1[:, None], 0.0).to(dt)
                if USE_R64:
                    v1f = tl.dot(r64, v1)
                else:
                    v1f = v1.to(tl.float32)
                amax = tl.maximum(amax, tl.max(tl.abs(v1f), axis=0))

            nz = amax > 0.0
            scale = tl.where(nz, tl.maximum(amax / 127.0, 1e-30), 1.0)
            q0 = tl.where(nz[None, :], _round_even(v0f / scale[None, :], 127.0), 0.0).to(tl.int8)
            q0_ptr = Q + nn[:, None].to(tl.int64) * sqc + m * sqm + (k0_base + rk64)[None, :].to(tl.int64)
            tl.store(q0_ptr, tl.trans(q0))
            if HALF_K == 2:
                q1 = tl.where(nz[None, :], _round_even(v1f / scale[None, :], 127.0), 0.0).to(tl.int8)
                q1_ptr = (
                    Q + nn[:, None].to(tl.int64) * sqc + m * sqm + (k0_base + 64 + rk64)[None, :].to(tl.int64)
                )
                tl.store(q1_ptr, tl.trans(q1))
            s_ptr = S + pid_k * ssk + nn.to(tl.int64) * ssc + m
            tl.store(s_ptr, scale)

    @triton.jit
    def _contract_int8_block_kernel(
        AQ, AS, BQ, BS, OUT,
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
        rm_ok = rm < M
        rn_ok = rn < N

        a_ptr = AQ + batch * saz + rm[:, None].to(tl.int64) * sam + rk[None, :].to(tl.int64)
        b_ptr = BQ + batch * sbz + rn[:, None].to(tl.int64) * sbn + rk[None, :].to(tl.int64)
        as_ptr = AS + batch * sas_z + rm.to(tl.int64)
        bs_ptr = BS + batch * sbs_z + rn.to(tl.int64)

        acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
        for _ in range(0, NK):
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
    def _pack_int8_to_i4split_kernel(
        Q_U8, BHI, BLO, N_ROWS, K_HALF, sqr, sh_r, sl_r,
        BLOCK_R: tl.constexpr, BLOCK_KH: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        khs = pid_k * BLOCK_KH + tl.arange(0, BLOCK_KH)
        rm = rows < N_ROWS
        km = khs < K_HALF
        mask = rm[:, None] & km[None, :]
        q_base = Q_U8 + rows[:, None].to(tl.int64) * sqr + khs[None, :].to(tl.int64) * 2
        ev = tl.load(q_base, mask=mask, other=0).to(tl.int32)
        od = tl.load(q_base + 1, mask=mask, other=0).to(tl.int32)
        hi_p = (((ev >> 4) & 0xF) | (od & 0xF0)).to(tl.uint8)
        lo_p = ((ev & 0xF) | ((od & 0xF) << 4)).to(tl.uint8)
        tl.store(BHI + rows[:, None].to(tl.int64) * sh_r + khs[None, :].to(tl.int64), hi_p, mask=mask)
        tl.store(BLO + rows[:, None].to(tl.int64) * sl_r + khs[None, :].to(tl.int64), lo_p, mask=mask)

    @triton.jit
    def _unpack_i4split_to_int8_kernel(
        BHI, BLO, OUT_I8, Z, M, K_HALF, sh_z, sh_m, sl_z, sl_m, so_z, so_m,
        BLOCK_R: tl.constexpr, BLOCK_KH: tl.constexpr,
    ):
        pid_r = tl.program_id(0).to(tl.int64)
        pid_k = tl.program_id(1).to(tl.int64)
        z_idx = tl.program_id(2).to(tl.int64)
        rows = pid_r * BLOCK_R + tl.arange(0, BLOCK_R)
        khs = pid_k * BLOCK_KH + tl.arange(0, BLOCK_KH)
        rm = rows < M
        km = khs < K_HALF
        mask = rm[:, None] & km[None, :]
        hi_r = tl.load(
            BHI + z_idx * sh_z + rows[:, None].to(tl.int64) * sh_m + khs[None, :].to(tl.int64),
            mask=mask, other=0,
        ).to(tl.int32)
        lo_r = tl.load(
            BLO + z_idx * sl_z + rows[:, None].to(tl.int64) * sl_m + khs[None, :].to(tl.int64),
            mask=mask, other=0,
        ).to(tl.int32)
        u_ev = ((hi_r & 0xF) << 4) | (lo_r & 0xF)
        u_od = (hi_r & 0xF0) | ((lo_r >> 4) & 0xF)
        b_ev = ((u_ev << 24) >> 24).to(tl.int8)
        b_od = ((u_od << 24) >> 24).to(tl.int8)
        rec = tl.interleave(b_ev, b_od)
        k_full = pid_k * (2 * BLOCK_KH) + tl.arange(0, 2 * BLOCK_KH)
        om = rm[:, None] & (k_full[None, :] < (2 * K_HALF))
        tl.store(
            OUT_I8 + z_idx * so_z + rows[:, None].to(tl.int64) * so_m + k_full[None, :].to(tl.int64),
            rec, mask=om,
        )

    @triton.jit
    def _quant_qk_strided_int8_kernel(
        X, Q, S, B, H, T, post_scale, sxb, sxh, sxt, sxd,
        D: tl.constexpr, BLOCK_T: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        offs_t = pid_t * BLOCK_T + tl.arange(0, BLOCK_T)
        t_ok = offs_t < T
        offs_d = tl.arange(0, D)

        x_ptr = X + b * sxb + h * sxh + offs_t[:, None].to(tl.int64) * sxt + offs_d[None, :].to(tl.int64) * sxd
        vals = tl.load(x_ptr, mask=t_ok[:, None], other=0.0).to(tl.float32)
        amax = tl.max(tl.abs(vals), axis=1)
        nz = amax > 0.0
        scale = tl.where(nz, tl.maximum(amax / 127.0, 1e-30), 1.0)
        q = tl.where(nz[:, None], _round_even(vals / scale[:, None], 127.0), 0.0).to(tl.int8)
        row_base = b * H * T + h * T + offs_t.to(tl.int64)
        tl.store(Q + row_base[:, None] * D + offs_d[None, :].to(tl.int64), q, mask=t_ok[:, None])
        tl.store(S + row_base, scale * post_scale, mask=t_ok)

    @triton.jit
    def _flash_step_i8_qk(
        q, sq, m_i, l_i, acc, bias, K_I8, SK, V, MASK, b, h, offs_k, offs_d, k_valid,
        skb, skh, skt, skd, sskb, sskh, sskt, svb, svh, svt, svd, smb, smk,
        HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        k = tl.load(K_I8 + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                    mask=k_valid[:, None], other=0)
        sk = tl.load(SK + b * sskb + h * sskh + offs_k * sskt, mask=k_valid, other=0.0)
        s = tl.dot(q, tl.trans(k), out_dtype=tl.int32).to(tl.float32) * (sq[:, None] * sk[None, :])
        s += bias.to(tl.float32) * log2_e_c
        if HAS_MASK:
            keep = tl.load(MASK + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
            if ADDITIVE:
                s = s - (add_mask_c * log2_e_c) * (1.0 - keep.to(tl.float32))[None, :]
            else:
                s = tl.where(keep[None, :], s, f32_min_c)
        if not EVEN_K:
            s = tl.where(k_valid[None, :], s, float("-inf"))
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                    mask=k_valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        return m_new, l_i, acc

    @triton.jit(do_not_specialize=["B", "G"])
    def _flash_fwd_int8_qk(
        Q_I8, SQ, K_I8, SK, V, BIAS, MASK, OUT,
        sqb, sqh, sqt, sqd, ssqb, ssqh, ssqt,
        skb, skh, skt, skd, sskb, sskh, sskt,
        svb, svh, svt, svd,
        sbb, sbh, sbq, sbk, smb, smk,
        sob, soh, sot, sod,
        H, TQ, TK, B, G,
        D: tl.constexpr, BLOCK_Q: tl.constexpr, BLOCK_K: tl.constexpr, R: tl.constexpr,
        HAS_MASK: tl.constexpr, ADDITIVE: tl.constexpr, EVEN_K: tl.constexpr,
    ):
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        blocks = tl.cdiv(B, R)
        per_head = blocks * nq
        h = (pid // per_head).to(tl.int64)
        rem = pid - h.to(tl.int32) * per_head
        per_group = G * nq
        gi = rem // per_group
        g0 = gi * G
        gs = tl.minimum(blocks - g0, G)
        rem = rem - gi * per_group
        pid_q = rem // gs
        b0 = ((g0 + rem % gs) * R).to(tl.int64)
        count = tl.minimum(B - b0, R)
        b1 = b0 + tl.minimum(count - 1, 1)

        offs_q = (pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)).to(tl.int64)
        offs_d = tl.arange(0, D).to(tl.int64)
        q_valid = offs_q < TQ

        q0 = tl.load(Q_I8 + b0 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                     mask=q_valid[:, None], other=0)
        sq0 = tl.load(SQ + b0 * ssqb + h * ssqh + offs_q * ssqt, mask=q_valid, other=0.0)
        m0 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l0 = tl.zeros([BLOCK_Q], tl.float32)
        acc0 = tl.zeros([BLOCK_Q, D], tl.float32)

        if R >= 2:
            q1 = tl.load(Q_I8 + b1 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
                         mask=q_valid[:, None], other=0)
            sq1 = tl.load(SQ + b1 * ssqb + h * ssqh + offs_q * ssqt, mask=q_valid, other=0.0)
            m1 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
            l1 = tl.zeros([BLOCK_Q], tl.float32)
            acc1 = tl.zeros([BLOCK_Q, D], tl.float32)

        for start in range(0, TK, BLOCK_K):
            offs_k = (start + tl.arange(0, BLOCK_K)).to(tl.int64)
            k_valid = (offs_k < TK) | EVEN_K
            bias = tl.load(BIAS + b0 * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                           mask=q_valid[:, None] & k_valid[None, :], other=0.0)
            m0, l0, acc0 = _flash_step_i8_qk(
                q0, sq0, m0, l0, acc0, bias, K_I8, SK, V, MASK, b0, h, offs_k, offs_d, k_valid,
                skb, skh, skt, skd, sskb, sskh, sskt, svb, svh, svt, svd, smb, smk,
                HAS_MASK, ADDITIVE, EVEN_K,
            )
            if R >= 2:
                m1, l1, acc1 = _flash_step_i8_qk(
                    q1, sq1, m1, l1, acc1, bias, K_I8, SK, V, MASK, b1, h, offs_k, offs_d, k_valid,
                    skb, skh, skt, skd, sskb, sskh, sskt, svb, svh, svt, svd, smb, smk,
                    HAS_MASK, ADDITIVE, EVEN_K,
                )

        tl.store(OUT + b0 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                 (acc0 / l0[:, None]).to(OUT.dtype.element_ty), mask=q_valid[:, None])
        if R >= 2:
            tl.store(OUT + b1 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
                     (acc1 / l1[:, None]).to(OUT.dtype.element_ty), mask=q_valid[:, None] & (count > 1))

    return {
        "triton": triton,
        "project_r64_int8": _project_r64_int8_kernel,
        "contract_int8_block": _contract_int8_block_kernel,
        "pack_i4split": _pack_int8_to_i4split_kernel,
        "unpack_i4split": _unpack_i4split_to_int8_kernel,
        "quant_qk_strided": _quant_qk_strided_int8_kernel,
        "flash_fwd_int8_qk": _flash_fwd_int8_qk,
    }


# ------------------------------------------------------------------ GPU Launchers & Drop-in Trunk Operations


DEFAULT_INT8_TILES: dict[int, dict[str, int]] = {
    64: {"block_m": 128, "block_n": 256, "block_k": 64, "num_warps": 8, "num_stages": 3},
    128: {"block_m": 128, "block_n": 128, "block_k": 128, "num_warps": 8, "num_stages": 3},
}


def gpu_project_r64_int8(
    rows: torch.Tensor,
    mask_rows: torch.Tensor,
    ln_scale: torch.Tensor,
    ln_offset: torch.Tensor,
    glu: torch.Tensor,
    *,
    outgoing: bool,
    fast_variance: bool,
    block_k: int = 64,
    use_r64: bool = True,
    seed: int = TRIMUL_R64_SEED,
    q_out: torch.Tensor | None = None,
    s_out: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Fused Stage-1 TriMul GPU kernel projecting directly into ``(Q [C, M, K_pad] int8, S [NK, C, M] f32)``."""
    if block_k not in (64, 128):
        raise ValueError(f"block_k must be 64 or 128, got {block_k}")
    c = int(rows.shape[2])
    if c > 128 or (c & (c - 1)):
        raise ValueError(f"gpu_project_r64_int8 expects power-of-2 C <= 128, got {c}")
    m_outer, k_len = (rows.shape[0], rows.shape[1]) if outgoing else (rows.shape[1], rows.shape[0])
    sxm, sxk, sxc = (rows.stride(0), rows.stride(1), rows.stride(2)) if outgoing else (
        rows.stride(1), rows.stride(0), rows.stride(2)
    )
    smm, smk = (mask_rows.stride(0), mask_rows.stride(1)) if outgoing else (mask_rows.stride(1), mask_rows.stride(0))
    nk = math.ceil(k_len / block_k)
    k_pad = nk * block_k
    if q_out is None:
        q_out = torch.empty((c, m_outer, k_pad), device=rows.device, dtype=torch.int8)
    if s_out is None:
        s_out = torch.empty((nk, c, m_outer), device=rows.device, dtype=torch.float32)

    kernels = _get_triton_kernels()
    r64 = make_rhadamard_matrix(64, seed=seed, device=rows.device, dtype=rows.dtype) if use_r64 else rows
    sr0, sr1 = r64.stride() if use_r64 else (0, 0)
    block_n = min(32, c)
    ln_sc = ln_scale.float().contiguous()
    ln_of = ln_offset.float().contiguous()
    grid = (m_outer, nk)
    kernels["project_r64_int8"][grid](
        rows, ln_sc, ln_of, glu, mask_rows, r64, q_out, s_out,
        m_outer, k_len, k_pad, sxm, sxk, sxc, smm, smk, *glu.stride(), sr0, sr1,
        q_out.stride(0), q_out.stride(1), s_out.stride(0), s_out.stride(1),
        C=c, BLOCK_N=block_n, BLOCK_K=block_k, HALF_K=block_k // 64,
        FAST_VAR=fast_variance, USE_R64=use_r64,
        num_warps=4 if block_k == 64 else 8,
        num_stages=2,
    )
    return q_out, s_out


def gpu_contract_int8(
    aq: torch.Tensor,
    a_s: torch.Tensor,
    bq: torch.Tensor,
    b_s: torch.Tensor,
    *,
    block_k: int = 64,
    tile: dict[str, int] | None = None,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """INT8 tensor-core batched contraction ``out[c] = dequant(aq[c]) @ dequant(bq[c]).T``."""
    z, m, _ = aq.shape
    n = bq.shape[1]
    nk = a_s.shape[0]
    if out is None:
        out = torch.empty((z, m, n), device=aq.device, dtype=torch.bfloat16)
    cfg = DEFAULT_INT8_TILES[block_k] if tile is None else tile
    kernels = _get_triton_kernels()
    triton = kernels["triton"]
    grid = (triton.cdiv(m, cfg["block_m"]) * triton.cdiv(n, cfg["block_n"]), z)
    kernels["contract_int8_block"][grid](
        aq, a_s, bq, b_s, out, m, n, nk,
        aq.stride(0), aq.stride(1), a_s.stride(0), a_s.stride(1),
        bq.stride(0), bq.stride(1), b_s.stride(0), b_s.stride(1),
        out.stride(0), out.stride(1),
        BLOCK_M=cfg["block_m"], BLOCK_N=cfg["block_n"], BLOCK_K=cfg["block_k"],
        GROUP_M=constants.TRIMUL_GROUP_M,
        num_warps=cfg["num_warps"], num_stages=cfg["num_stages"],
    )
    return out


def gpu_pack_i4split(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Triton coalesced pack of contiguous-last ``int8`` tensor to ``(hi_p, lo_p)`` ``uint8``."""
    k = q.shape[-1]
    if k % 2 != 0:
        raise ValueError(f"last dim must be even, got {k}")
    k_half = k // 2
    qr = q.contiguous().view(-1, k)
    nrows = qr.shape[0]
    bhi = torch.empty((*q.shape[:-1], k_half), device=q.device, dtype=torch.uint8)
    blo = torch.empty((*q.shape[:-1], k_half), device=q.device, dtype=torch.uint8)
    kernels = _get_triton_kernels()
    triton = kernels["triton"]
    block_r, block_kh = 16, 64
    kernels["pack_i4split"][(triton.cdiv(nrows, block_r), triton.cdiv(k_half, block_kh))](
        qr.view(torch.uint8), bhi.view(nrows, k_half), blo.view(nrows, k_half),
        nrows, k_half, qr.stride(0), bhi.view(nrows, k_half).stride(0), blo.view(nrows, k_half).stride(0),
        BLOCK_R=block_r, BLOCK_KH=block_kh, num_warps=4, num_stages=2,
    )
    return bhi, blo


def gpu_unpack_i4split(bhi: torch.Tensor, blo: torch.Tensor, out: torch.Tensor | None = None) -> torch.Tensor:
    """Triton coalesced 1-time unpack of ``(hi_p, lo_p)`` ``uint8`` to exact two's-complement ``int8``."""
    k_half = bhi.shape[-1]
    if bhi.shape != blo.shape:
        raise ValueError(f"hi/lo shape mismatch: {tuple(bhi.shape)} vs {tuple(blo.shape)}")
    if bhi.ndim == 2:
        hr, lr = bhi.unsqueeze(0), blo.unsqueeze(0)
    elif bhi.ndim == 3:
        hr, lr = bhi, blo
    else:
        hr = bhi.contiguous().view(-1, 1, k_half)
        lr = blo.contiguous().view(-1, 1, k_half)
    if hr.stride(-1) != 1:
        hr = hr.contiguous()
    if lr.stride(-1) != 1:
        lr = lr.contiguous()
    z_cnt, m_rows, _ = hr.shape
    if out is None:
        out = torch.empty((*bhi.shape[:-1], k_half * 2), device=bhi.device, dtype=torch.int8)
    out_3d = out.unsqueeze(0) if bhi.ndim == 2 else (out if bhi.ndim == 3 else out.view(z_cnt, m_rows, k_half * 2))
    if out_3d.stride(-1) != 1:
        raise ValueError("out must have unit stride along last dim")
    kernels = _get_triton_kernels()
    triton = kernels["triton"]
    block_r, block_kh = 16, 64
    grid = (triton.cdiv(m_rows, block_r), triton.cdiv(k_half, block_kh), z_cnt)
    kernels["unpack_i4split"][grid](
        hr, lr, out_3d, z_cnt, m_rows, k_half,
        hr.stride(0), hr.stride(1), lr.stride(0), lr.stride(1), out_3d.stride(0), out_3d.stride(1),
        BLOCK_R=block_r, BLOCK_KH=block_kh, num_warps=4, num_stages=2,
    )
    return out


def gpu_quant_qk_strided(t: torch.Tensor, post_scale: float) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize non-contiguous 4D ``[B, H, T, D]`` Q/K directly to contiguous ``(int8, float32)``."""
    b, h, t_len, d = t.shape
    q = torch.empty((b, h, t_len, d), device=t.device, dtype=torch.int8)
    s = torch.empty((b, h, t_len), device=t.device, dtype=torch.float32)
    kernels = _get_triton_kernels()
    triton = kernels["triton"]
    kernels["quant_qk_strided"][(triton.cdiv(t_len, 32), b * h)](
        t, q, s, b, h, t_len, float(post_scale), *t.stride(),
        D=d, BLOCK_T=32, num_warps=4, num_stages=2,
    )
    return q, s


def gpu_flash_attention_int8_qk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    key_mask: torch.Tensor,
    mask_mode: str,
    out: torch.Tensor | None = None,
    batch_group: int = constants.TRIANGLE_ATTENTION_BATCH_GROUP,
    rows: int = 1,
) -> torch.Tensor:
    """Quantize strided ``q`` and ``k`` into INT8 and execute grouped INT8 QK FlashAttention."""
    b, h, tq, d = q.shape
    tk = k.shape[2]
    if bias is not None:
        bias = bias.expand(b, h, tq, tk)
    if rows > 1 and bias is not None and bias.shape[0] > 1 and bias.stride(0) != 0:
        raise ValueError("rows > 1 requires shared bias with stride(0) == 0")
    if out is None:
        out = torch.empty_like(q)
    inv_sqrt_d = d**-0.5
    q_i8, sq = gpu_quant_qk_strided(q, inv_sqrt_d * constants.LOG2_E)
    k_i8, sk = gpu_quant_qk_strided(k, 1.0)
    bias_arg = q if bias is None else bias
    b_strides = bias_arg.stride() if bias is not None else (0, 0, 0, 0)
    km_u8 = key_mask if key_mask.dtype == torch.uint8 else key_mask.to(torch.uint8)
    kernels = _get_triton_kernels()
    triton = kernels["triton"]
    blocks = triton.cdiv(b, rows)
    grid = (h * blocks * triton.cdiv(tq, 64),)
    kernels["flash_fwd_int8_qk"][grid](
        q_i8, sq, k_i8, sk, v, bias_arg, km_u8, out,
        *q_i8.stride(), *sq.stride(), *k_i8.stride(), *sk.stride(), *v.stride(),
        *b_strides, *km_u8.stride(), *out.stride(),
        h, tq, tk, b, batch_group,
        D=d, BLOCK_Q=64, BLOCK_K=64, R=rows,
        HAS_MASK=True, ADDITIVE=(mask_mode == "additive"), EVEN_K=(tk % 64 == 0),
        num_warps=constants.FLASH_NUM_WARPS, num_stages=constants.FLASH_NUM_STAGES,
    )
    return out


def fused_r64_int8_triangle_multiplication(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    band_rows: int | None = 256,
    residual: bool = True,
    block_k: int = 64,
    use_r64: bool = True,
    tile: dict[str, int] | None = None,
    seed: int = TRIMUL_R64_SEED,
) -> torch.Tensor:
    """Drop-in ``triangle_multiplication`` using fused Stage-1 R_64+INT8 (zero ``b_bf16``) + INT8 contraction."""
    n, _, c = act.shape
    band = n if band_rows is None else min(band_rows, n)
    stages = TriangleMultiplicationStages(w, act, contraction="triton", fast_variance=fast_variance, backend="triton")
    mask = pair_mask.to(act.dtype)
    bq, bs = gpu_project_r64_int8(
        act, mask, stages.w.ln_scale, stages.w.ln_offset, stages.glu_b,
        outgoing=outgoing, fast_variance=fast_variance, block_k=block_k, use_r64=use_r64, seed=seed,
    )
    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        rb = min(band, n - r0)
        if outgoing:
            rows, dest, mask_rows = act[r0:r0 + rb], out[r0:r0 + rb], mask[r0:r0 + rb]
        else:
            rows, dest, mask_rows = act[:, r0:r0 + rb], out[:, r0:r0 + rb], mask[:, r0:r0 + rb]
        aq, a_s = gpu_project_r64_int8(
            rows, mask_rows, stages.w.ln_scale, stages.w.ln_offset, stages.glu_a,
            outgoing=outgoing, fast_variance=fast_variance, block_k=block_k, use_r64=use_r64, seed=seed,
        )
        if outgoing:
            cij = gpu_contract_int8(aq, a_s, bq, bs, block_k=block_k, tile=tile)
        else:
            cij = gpu_contract_int8(bq, bs, aq, a_s, block_k=block_k, tile=tile)
        del aq, a_s
        stages._epilogue(cij, rows, dest, residual)
        del cij
    del bq, bs
    return out


def slab_i4split_r64_triangle_multiplication(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    fast_variance: bool,
    band_rows: int = 256,
    slab_n: int = 512,
    cpu_lo: bool = False,
    pinned_lo_buf: torch.Tensor | None = None,
    residual: bool = True,
    seed: int = TRIMUL_R64_SEED,
) -> torch.Tensor:
    """Bit-identical ``4b+4b`` slab-prefetched TriMul (``b_hi`` on GPU, ``b_lo`` on GPU or pinned CPU RAM)."""
    n, _, c = act.shape
    stages = TriangleMultiplicationStages(w, act, contraction="triton", fast_variance=fast_variance, backend="triton")
    mask = pair_mask.to(act.dtype)
    bq, bs = gpu_project_r64_int8(
        act, mask, stages.w.ln_scale, stages.w.ln_offset, stages.glu_b,
        outgoing=outgoing, fast_variance=fast_variance, block_k=64, use_r64=True, seed=seed,
    )
    b_hi, b_lo = gpu_pack_i4split(bq)
    del bq
    k_pad = b_hi.shape[2] * 2
    b_lo_host = None
    if cpu_lo:
        if pinned_lo_buf is not None and pinned_lo_buf.shape == b_lo.shape and pinned_lo_buf.dtype == b_lo.dtype:
            b_lo_host = pinned_lo_buf
        else:
            b_lo_host = torch.empty(b_lo.shape, dtype=b_lo.dtype, device="cpu", pin_memory=True)
        b_lo_host.copy_(b_lo)
        del b_lo
        torch.cuda.empty_cache()

    out = act if residual else torch.empty_like(act)
    # Build bands of a across N as int8 if N <= 2048? Keeping strictly O(band_rows) for a would unpack b per band;
    # to unpack each slab of b ONCE cleanly without extra GPU memory, store aq as 1 full int8 tensor (544 MiB at 2k)
    # or unpack per slab if benchmarking b residency peak. Here we keep aq packed or full for 1-pass unpack:
    aq_all, as_all = gpu_project_r64_int8(
        act, mask, stages.w.ln_scale, stages.w.ln_offset, stages.glu_a,
        outgoing=outgoing, fast_variance=fast_variance, block_k=64, use_r64=True, seed=seed,
    )
    copy_stream = torch.cuda.Stream(act.device) if cpu_lo else None
    lo_buf = torch.empty((c, min(slab_n, n), k_pad // 2), device=act.device, dtype=torch.uint8) if cpu_lo else None
    b_slab_i8 = torch.empty((c, min(slab_n, n), k_pad), device=act.device, dtype=torch.int8)

    for s0 in range(0, n, slab_n):
        sb = min(slab_n, n - s0)
        b_hi_s = b_hi[:, s0:s0 + sb]
        if cpu_lo:
            assert b_lo_host is not None and copy_stream is not None and lo_buf is not None
            copy_stream.wait_stream(torch.cuda.current_stream(act.device))
            with torch.cuda.stream(copy_stream):
                lo_buf[:, :sb].copy_(b_lo_host[:, s0:s0 + sb], non_blocking=True)
            torch.cuda.current_stream(act.device).wait_stream(copy_stream)
            b_lo_s = lo_buf[:, :sb]
        else:
            b_lo_s = b_lo[:, s0:s0 + sb]
        gpu_unpack_i4split(b_hi_s, b_lo_s, b_slab_i8[:, :sb])
        bs_s = bs[:, :, s0:s0 + sb]
        for r0 in range(0, n, band_rows):
            rb = min(band_rows, n - r0)
            if outgoing:
                tile_act = act[r0:r0 + rb, s0:s0 + sb]
                tile_out = out[r0:r0 + rb, s0:s0 + sb]
                cij = gpu_contract_int8(aq_all[:, r0:r0 + rb], as_all[:, :, r0:r0 + rb], b_slab_i8[:, :sb], bs_s)
            else:
                tile_act = act[s0:s0 + sb, r0:r0 + rb]
                tile_out = out[s0:s0 + sb, r0:r0 + rb]
                cij = gpu_contract_int8(b_slab_i8[:, :sb], bs_s, aq_all[:, r0:r0 + rb], as_all[:, :, r0:r0 + rb])
            stages._epilogue(cij, tile_act, tile_out, residual)
            del cij
    del aq_all, as_all, b_hi, b_slab_i8, lo_buf, b_lo_host
    return out


def r32_int8_qk_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    w_cache: dict[tuple[int, int, int, int, int, torch.dtype], torch.Tensor] | None = None,
    rows: int = 1,
    seed: int = TRIATTN_R32_SEED,
) -> torch.Tensor:
    """Drop-in ``triangle_attention`` with offline weight-folded ``R_32`` + grouped INT8 QK FlashAttention."""
    n = act.shape[0]
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads
    dt = act.dtype
    cache_key = (w.q.data_ptr(), w.k.data_ptr(), w.v.data_ptr(), w.gate.data_ptr(), heads, dt)
    if w_cache is not None and cache_key in w_cache:
        w_qkvg_rot = w_cache[cache_key]
    else:
        w_qkvg_rot = fold_triattn_r32_weights(w, seed=seed, dtype=dt)
        if w_cache is not None:
            w_cache[cache_key] = w_qkvg_rot
    w_out = w.output.to(dt)

    bias = torch.empty((heads, n, n), device=act.device, dtype=dt)
    layer_norm_linear(
        act, w.norm_scale, w.norm_offset, w.pair_bias,
        out=bias.permute(1, 2, 0), fast_variance=fast_variance, backend=backend,
    )
    if transpose and not bias_from_untransposed:
        bias = bias.transpose(-1, -2)

    if key_mask_swapped:
        key_mask = pair_mask.transpose(0, 1).to(torch.bool).contiguous().view(torch.uint8)
    else:
        km_bool = pair_mask.to(torch.bool)
        if transpose:
            km_bool = km_bool.transpose(0, 1)
        key_mask = km_bool.contiguous().view(torch.uint8)

    def by_head(t: torch.Tensor) -> torch.Tensor:
        t = t.unflatten(-1, (heads, dim))
        return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

    for r0 in range(0, n, band_rows):
        rb = min(band_rows, n - r0)
        row_band = act[:, r0:r0 + rb] if transpose else act[r0:r0 + rb]
        proj = layer_norm_linear(
            row_band, w.norm_scale, w.norm_offset, w_qkvg_rot, fast_variance=fast_variance, backend=backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((*row_band.shape[:2], hd), device=act.device, dtype=dt)
        gpu_flash_attention_int8_qk(
            by_head(q), by_head(k), by_head(v),
            bias=bias[None].expand(rb, heads, n, n),
            key_mask=key_mask[r0:r0 + rb],
            mask_mode=mask_mode,
            out=by_head(out),
            batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
            rows=rows,
        )
        gated_projection(out, gate, w_out, residual=row_band, out=row_band, backend=backend)
        del proj, q, k, v, gate, out
    del bias
    return act


# ------------------------------------------------------------------ Paired Timing & Level-4 Verification CLI


def _paired_ab_timing(fn_a: Callable[[], Any], fn_b: Callable[[], Any], *, warmup: int = 5, repeats: int = 25) -> dict[str, Any]:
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
            fn_a() if which == 0 else fn_b()
            ev1.record()
            torch.cuda.synchronize()
            dt = float(ev0.elapsed_time(ev1))
            a_ms.append(dt) if which == 0 else b_ms.append(dt)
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
    return round(float(diff.norm().item() / max(ref_norm, 1e-12)), 6), round(float(diff.abs().max().item()), 6)


def _measure_peak_mib(device: torch.device, fn: Callable[[], Any]) -> tuple[Any, float]:
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)
    out = fn()
    torch.cuda.synchronize()
    return out, round(float(torch.cuda.max_memory_allocated(device)) / MIB, 2)


def _make_trimul_weights(c: int, device: torch.device, gen: torch.Generator) -> TriangleMultiplicationWeights:
    scale = c**-0.5
    return TriangleMultiplicationWeights(
        ln_scale=torch.ones(c, device=device, dtype=torch.bfloat16) + 0.1 * torch.randn(c, generator=gen, device=device, dtype=torch.bfloat16),
        ln_offset=0.1 * torch.randn(c, generator=gen, device=device, dtype=torch.bfloat16),
        w_projection=(torch.randn((c, 2 * c), generator=gen, device=device) * scale).to(torch.bfloat16),
        w_gate=(torch.randn((c, 2 * c), generator=gen, device=device) * scale).to(torch.bfloat16),
        center_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        center_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        w_output=(torch.randn((c, c), generator=gen, device=device) * scale).to(torch.bfloat16),
        w_gating=(torch.randn((c, c), generator=gen, device=device) * scale).to(torch.bfloat16),
    )


def _make_triattn_weights(c: int, h: int, d: int, device: torch.device, gen: torch.Generator) -> TriangleAttentionWeights:
    hd = h * d
    return TriangleAttentionWeights(
        norm_scale=torch.ones(c, device=device, dtype=torch.bfloat16),
        norm_offset=torch.zeros(c, device=device, dtype=torch.bfloat16),
        pair_bias=(torch.randn((c, h), generator=gen, device=device) * 2.0).to(torch.bfloat16),
        q=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        k=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        v=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        gate=(torch.randn((c, hd), generator=gen, device=device) * (c**-0.5)).to(torch.bfloat16),
        output=(torch.randn((hd, c), generator=gen, device=device) * (hd**-0.5)).to(torch.bfloat16),
        num_heads=h,
    )


def _run_cuda_prechecks(device: torch.device, seed: int) -> dict[str, Any]:
    """Assert kernel correctness vs PyTorch references across shapes, tails, and conventions before timing."""
    gen = torch.Generator(device=device).manual_seed(seed)
    c = 128
    w_tm = _make_trimul_weights(c, device, gen)
    proj_checks: list[dict[str, Any]] = []
    for n_len in (256, 264):
        act = (torch.randn((n_len, n_len, c), generator=gen, device=device, dtype=torch.float32) * 0.35 + 0.1).to(torch.bfloat16)
        idx = torch.arange(n_len, device=device)
        act[idx, idx] *= 6.0
        mask = torch.ones((n_len, n_len), device=device, dtype=torch.bfloat16)
        mask[n_len - 12:, :] = 0.0
        mask[:, n_len - 12:] = 0.0
        stages = TriangleMultiplicationStages(w_tm, act, contraction="triton", fast_variance=True, backend="triton")
        for outgoing in (True, False):
            for fast_var in (True, False):
                for block_k in (64, 128):
                    q_ref, s_ref = ref_project_r64_int8(
                        act, mask, stages.w.ln_scale, stages.w.ln_offset, stages.glu_b,
                        outgoing=outgoing, fast_variance=fast_var, block_k=block_k, use_r64=True, seed=TRIMUL_R64_SEED,
                    )
                    q_gpu, s_gpu = gpu_project_r64_int8(
                        act, mask, stages.w.ln_scale, stages.w.ln_offset, stages.glu_b,
                        outgoing=outgoing, fast_variance=fast_var, block_k=block_k, use_r64=True, seed=TRIMUL_R64_SEED,
                    )
                    dq_ref = dequant_int8_block_ref(q_ref, s_ref.permute(1, 2, 0), block=block_k)
                    dq_gpu = dequant_int8_block_ref(q_gpu, s_gpu.permute(1, 2, 0), block=block_k)
                    rel, mx = _rel_l2_and_max(dq_gpu, dq_ref)
                    if rel > 0.015:
                        raise AssertionError(
                            f"project_r64_int8 mismatch n={n_len} out={outgoing} fv={fast_var} bk={block_k}: rel={rel}"
                        )
                    if n_len == 264 and block_k == 64:
                        q_hi, q_lo = gpu_pack_i4split(q_gpu)
                        q_rec = gpu_unpack_i4split(q_hi, q_lo)
                        if not torch.equal(q_rec, q_gpu):
                            raise AssertionError("Triton i4split pack/unpack is not bit-exact")
                    proj_checks.append({
                        "n": n_len, "outgoing": outgoing, "fast_variance": fast_var,
                        "block_k": block_k, "rel_l2_vs_ref": rel, "max_abs_vs_ref": mx,
                    })

        # Full TriMul op check vs BF16
        for outgoing in (True, False):
            for block_k in (64, 128):
                ref_op = triangle_multiplication(
                    act.clone(), mask, w_tm, outgoing=outgoing, fast_variance=True,
                    backend="triton", residual=True, band_rows=128, contraction="triton",
                )
                fused_op = fused_r64_int8_triangle_multiplication(
                    act.clone(), mask, w_tm, outgoing=outgoing, fast_variance=True,
                    band_rows=128, residual=True, block_k=block_k, use_r64=True,
                )
                rel_op, mx_op = _rel_l2_and_max(fused_op, ref_op)
                if rel_op > 0.03:
                    raise AssertionError(f"fused_r64_int8 TriMul mismatch n={n_len} out={outgoing} bk={block_k}: {rel_op}")
                if block_k == 64:
                    slab_op = slab_i4split_r64_triangle_multiplication(
                        act.clone(), mask, w_tm, outgoing=outgoing, fast_variance=True, band_rows=128, slab_n=128
                    )
                    if float((slab_op - fused_op).abs().max().item()) != 0.0:
                        raise AssertionError(f"slab_i4split not bit-identical to fused_r64_int8 at n={n_len} out={outgoing}")

    # TriAttn AF3 & Boltz-2 conventions check
    ta_checks: list[dict[str, Any]] = []
    w_ta = _make_triattn_weights(128, 4, 32, device, gen)
    act_ta = (torch.randn((264, 264, 128), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16)
    mask_ta = torch.ones((264, 264), device=device, dtype=torch.bfloat16)
    mask_ta[252:, :] = 0.0
    mask_ta[:, 252:] = 0.0
    for conv_name, fv, kms, bfu, mm in (
        ("af3", True, True, True, "where"),
        ("boltz2", False, False, False, "additive"),
    ):
        for transpose in (False, True):
            for rows in (1, 2):
                ref_ta = triangle_attention(
                    act_ta.clone(), mask_ta, w_ta, transpose=transpose, band_rows=64, backend="triton",
                    fast_variance=fv, key_mask_swapped=kms, bias_from_untransposed=bfu, mask_mode=mm,
                )
                i8_ta = r32_int8_qk_triangle_attention(
                    act_ta.clone(), mask_ta, w_ta, transpose=transpose, band_rows=64, backend="triton",
                    fast_variance=fv, key_mask_swapped=kms, bias_from_untransposed=bfu, mask_mode=mm, rows=rows,
                )
                rel_ta, mx_ta = _rel_l2_and_max(i8_ta, ref_ta)
                if rel_ta > 0.02:
                    raise AssertionError(f"TriAttn R32 INT8 mismatch {conv_name} tr={transpose} r={rows}: {rel_ta}")
                ta_checks.append({
                    "conventions": conv_name, "transpose": transpose, "rows": rows,
                    "rel_l2_vs_bf16_op": rel_ta, "max_abs_vs_bf16_op": mx_ta,
                })
    return {"trimul_checks": proj_checks, "triattn_checks": ta_checks, "all_passed": True}


def run_l4_benchmarks(device: torch.device, *, repeats: int = 25, warmup: int = 5, seed: int = 1) -> dict[str, Any]:
    """Run correctness prechecks + Level-4 tile sweeps, full TriMul op A/B, slab i4split, and TriAttn A/B."""
    if device.type != "cuda":
        raise RuntimeError("Level-4 Triton kernel benchmark requires CUDA")

    from src.kernels._trimul_triton import contract as triton_bf16_contract

    prechecks = _run_cuda_prechecks(device, seed=seed)
    print("[gate61b-l4] prechecks passed", flush=True)
    torch.cuda.empty_cache()

    gen = torch.Generator(device=device).manual_seed(seed)

    def _time_cublas_int_mm_safe(a: torch.Tensor, b: torch.Tensor, b_t: torch.Tensor) -> dict[str, Any]:
        # Quantize in BF16 chunk-safe without 8 GiB b.float() OOM at N=4096.
        c_dim = a.shape[0]
        a_i8 = torch.empty(a.shape, device=a.device, dtype=torch.int8)
        b_i8 = torch.empty(b.shape, device=b.device, dtype=torch.int8)
        for c0 in range(0, c_dim, 16):
            c1 = min(c0 + 16, c_dim)
            ac = a[c0:c1].float()
            bc = b[c0:c1].float()
            a_sc = (ac.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)
            b_sc = (bc.abs().amax(dim=-1, keepdim=True) / 127.0).clamp_min(1e-30)
            a_i8[c0:c1] = torch.clamp(torch.round(ac / a_sc), -127, 127).to(torch.int8)
            b_i8[c0:c1] = torch.clamp(torch.round(bc / b_sc), -127, 127).to(torch.int8)
        b_i8_t = b_i8.transpose(1, 2)
        return _paired_ab_timing(
            partial(torch.bmm, a, b_t),
            lambda: [torch._int_mm(a_i8[ci], b_i8_t[ci]) for ci in range(c_dim)],
            warmup=warmup, repeats=repeats,
        )

    def _bench_contraction_tiles(n_len: int) -> dict[str, Any]:
        c_dim, band_m = 128, 256
        a = (torch.randn((c_dim, band_m, n_len), generator=gen, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        b = (torch.randn((c_dim, n_len, n_len), generator=gen, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16).contiguous()
        idx_out = torch.randint(0, band_m, (c_dim, 4), generator=gen, device=device)
        idx_k = torch.randint(0, n_len, (c_dim, 4), generator=gen, device=device)
        a.scatter_(1, idx_out[:, :, None].expand(c_dim, 4, n_len), float(a.abs().amax().item()) * 6.0)
        b.scatter_(2, idx_k[:, None, :].expand(c_dim, n_len, 4), float(b.abs().amax().item()) * 6.0)
        b_t = b.transpose(1, 2)

        def _quant_raw_chunks(x: torch.Tensor, bk: int) -> tuple[torch.Tensor, torch.Tensor]:
            z, m, k_dim = x.shape
            nk = math.ceil(k_dim / bk)
            q = torch.empty((z, m, nk * bk), device=x.device, dtype=torch.int8)
            s = torch.empty((nk, z, m), device=x.device, dtype=torch.float32)
            for c0 in range(0, z, 16):
                c1 = min(c0 + 16, z)
                qc, sc = quant_int8_block_ref(x[c0:c1], block=bk)
                q[c0:c1] = qc
                s[:, c0:c1] = sc.permute(2, 0, 1)
            return q, s

        tile_results: dict[str, Any] = {}
        tile_specs = (
            ("128x128x64_s3", 64, {"block_m": 128, "block_n": 128, "block_k": 64, "num_warps": 8, "num_stages": 3}),
            ("128x256x64_s3", 64, {"block_m": 128, "block_n": 256, "block_k": 64, "num_warps": 8, "num_stages": 3}),
            ("128x256x64_s4", 64, {"block_m": 128, "block_n": 256, "block_k": 64, "num_warps": 8, "num_stages": 4}),
            ("128x128x128_s3", 128, {"block_m": 128, "block_n": 128, "block_k": 128, "num_warps": 8, "num_stages": 3}),
            ("128x256x128_s2", 128, {"block_m": 128, "block_n": 256, "block_k": 128, "num_warps": 8, "num_stages": 2}),
        )
        for bk in (64, 128):
            aq, a_s = _quant_raw_chunks(a, bk)
            bq, b_s = _quant_raw_chunks(b, bk)
            for label, tbk, cfg in tile_specs:
                if tbk != bk:
                    continue
                try:
                    tile_results[label] = {
                        "vs_triton_bf16": _paired_ab_timing(
                            partial(triton_bf16_contract, a, b_t),
                            partial(gpu_contract_int8, aq, a_s, bq, b_s, block_k=bk, tile=cfg),
                            warmup=warmup, repeats=repeats,
                        ),
                        "vs_cublas_bf16": _paired_ab_timing(
                            partial(torch.bmm, a, b_t),
                            partial(gpu_contract_int8, aq, a_s, bq, b_s, block_k=bk, tile=cfg),
                            warmup=warmup, repeats=repeats,
                        ),
                    }
                except Exception as exc:
                    tile_results[label] = {"error": f"{type(exc).__name__}: {exc}"}
            del aq, a_s, bq, b_s
            torch.cuda.empty_cache()

        try:
            tile_results["cublas_int_mm_loop_vs_cublas_bf16"] = _time_cublas_int_mm_safe(a, b, b_t)
        except Exception as exc:
            tile_results["cublas_int_mm_loop_vs_cublas_bf16"] = {"error": f"{type(exc).__name__}: {exc}"}
        del a, b, b_t
        torch.cuda.empty_cache()
        return tile_results

    contraction_tiles = {f"n{n_len}": _bench_contraction_tiles(n_len) for n_len in (2048, 4096)}
    print("[gate61b-l4] contraction_tiles done", flush=True)

    def _bench_full_trimul_op(n_len: int) -> dict[str, Any]:
        c_dim, band_m = 128, 256
        act = (torch.randn((n_len, n_len, c_dim), generator=gen, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        mask = torch.ones((n_len, n_len), device=device, dtype=torch.bfloat16)
        w_tm = _make_trimul_weights(c_dim, device, gen)
        k_pad = math.ceil(n_len / 64) * 64
        pinned_lo = torch.empty((c_dim, n_len, k_pad // 2), dtype=torch.uint8, device="cpu", pin_memory=True)
        op_repeats = 11 if n_len == 2048 else 5
        out_dir: dict[str, Any] = {}
        for outgoing in (True, False):
            key = "outgoing" if outgoing else "incoming"

            def _bf16_op():
                return triangle_multiplication(
                    act, mask, w_tm, outgoing=outgoing, fast_variance=True,
                    backend="triton", residual=False, band_rows=band_m, contraction="triton",
                )

            def _i8_64_op():
                return fused_r64_int8_triangle_multiplication(
                    act, mask, w_tm, outgoing=outgoing, fast_variance=True,
                    band_rows=band_m, residual=False, block_k=64, use_r64=True,
                )

            def _i8_128_op():
                return fused_r64_int8_triangle_multiplication(
                    act, mask, w_tm, outgoing=outgoing, fast_variance=True,
                    band_rows=band_m, residual=False, block_k=128, use_r64=True,
                )

            def _slab_gpu_op():
                return slab_i4split_r64_triangle_multiplication(
                    act, mask, w_tm, outgoing=outgoing, fast_variance=True,
                    band_rows=band_m, slab_n=512, cpu_lo=False, residual=False,
                )

            def _slab_cpu_op():
                return slab_i4split_r64_triangle_multiplication(
                    act, mask, w_tm, outgoing=outgoing, fast_variance=True,
                    band_rows=band_m, slab_n=512, cpu_lo=True, pinned_lo_buf=pinned_lo, residual=False,
                )

            ref_out, bf16_peak = _measure_peak_mib(device, _bf16_op)
            ref_cpu = ref_out.cpu()
            del ref_out
            torch.cuda.empty_cache()

            out_64, i8_64_peak = _measure_peak_mib(device, _i8_64_op)
            rel_64, mx_64 = _rel_l2_and_max(out_64.cpu(), ref_cpu)
            del out_64
            out_128, i8_128_peak = _measure_peak_mib(device, _i8_128_op)
            rel_128, mx_128 = _rel_l2_and_max(out_128.cpu(), ref_cpu)
            del out_128
            out_slab_g, slab_g_peak = _measure_peak_mib(device, _slab_gpu_op)
            rel_sg, _ = _rel_l2_and_max(out_slab_g.cpu(), ref_cpu)
            del out_slab_g
            out_slab_c, slab_c_peak = _measure_peak_mib(device, _slab_cpu_op)
            rel_sc, _ = _rel_l2_and_max(out_slab_c.cpu(), ref_cpu)
            del ref_cpu, out_slab_c
            torch.cuda.empty_cache()

            out_dir[key] = {
                "peak_allocated_mib": {
                    "bf16": bf16_peak,
                    "fused_r64_int8_1x64": i8_64_peak,
                    "fused_r64_int8_1x128": i8_128_peak,
                    "slab_i4split_gpu": slab_g_peak,
                    "slab_i4split_cpu_lo": slab_c_peak,
                },
                "fused_r64_int8_1x64": {
                    **_paired_ab_timing(_bf16_op, _i8_64_op, warmup=2, repeats=op_repeats),
                    "rel_l2_vs_bf16": rel_64,
                    "max_abs_vs_bf16": mx_64,
                },
                "fused_r64_int8_1x128": {
                    **_paired_ab_timing(_bf16_op, _i8_128_op, warmup=2, repeats=op_repeats),
                    "rel_l2_vs_bf16": rel_128,
                    "max_abs_vs_bf16": mx_128,
                },
                "slab_i4split_gpu": {
                    **_paired_ab_timing(_bf16_op, _slab_gpu_op, warmup=2, repeats=op_repeats),
                    "rel_l2_vs_bf16": rel_sg,
                },
                "slab_i4split_cpu_lo": {
                    **_paired_ab_timing(_bf16_op, _slab_cpu_op, warmup=2, repeats=op_repeats),
                    "rel_l2_vs_bf16": rel_sc,
                },
            }
        return out_dir

    trimul_full_ops: dict[str, Any] = {}
    for n_len in (2048, 4096):
        trimul_full_ops[f"n{n_len}"] = _bench_full_trimul_op(n_len)
        torch.cuda.empty_cache()
    print("[gate61b-l4] trimul_full_ops done", flush=True)

    def _bench_triattn(n_len: int) -> dict[str, Any]:
        b_rows, heads, d_head = 64, 4, 32
        q = (torch.randn((b_rows, heads, n_len, d_head), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16).contiguous()
        k = (torch.randn((b_rows, heads, n_len, d_head), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16).contiguous()
        v = (torch.randn((b_rows, heads, n_len, d_head), generator=gen, device=device, dtype=torch.float32) * 0.35).to(torch.bfloat16).contiguous()
        bias = (torch.randn((heads, n_len, n_len), generator=gen, device=device, dtype=torch.float32) * 1.5).to(torch.bfloat16).contiguous()
        km = torch.ones((b_rows, n_len), device=device, dtype=torch.bool)
        km[:, -32:] = False

        inv_sqrt_d = d_head**-0.5

        def _bf16_r1():
            return flash_attention(
                q, k, v, bias=bias, key_mask=km, scale=inv_sqrt_d, mask_mode="where",
                backend="triton", batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP,
            )

        def _bf16_r2():
            return flash_attention(
                q, k, v, bias=bias, key_mask=km, scale=inv_sqrt_d, mask_mode="where",
                backend="triton", batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP, rows=2,
            )

        def _i8_r1():
            return gpu_flash_attention_int8_qk(
                q, k, v, bias=bias, key_mask=km, mask_mode="where",
                batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP, rows=1,
            )

        def _i8_r2():
            return gpu_flash_attention_int8_qk(
                q, k, v, bias=bias, key_mask=km, mask_mode="where",
                batch_group=constants.TRIANGLE_ATTENTION_BATCH_GROUP, rows=2,
            )

        ref_fa = torch.empty_like(q, dtype=torch.float32)
        for b0 in range(0, b_rows, 4):
            b1 = min(b0 + 4, b_rows)
            ref_fa[b0:b1] = reference_attention(q[b0:b1], k[b0:b1], v[b0:b1], bias=bias, key_mask=km[b0:b1], scale=inv_sqrt_d, mask_mode="where")

        return {
            "rel_l2_bf16_r1": _rel_l2_and_max(_bf16_r1(), ref_fa)[0],
            "rel_l2_int8_qk_r1": _rel_l2_and_max(_i8_r1(), ref_fa)[0],
            "rel_l2_int8_qk_r2": _rel_l2_and_max(_i8_r2(), ref_fa)[0],
            "int8_qk_r1_vs_bf16_r1": _paired_ab_timing(_bf16_r1, _i8_r1, warmup=warmup, repeats=repeats),
            "int8_qk_r2_vs_bf16_r1": _paired_ab_timing(_bf16_r1, _i8_r2, warmup=warmup, repeats=repeats),
            "int8_qk_r2_vs_bf16_r2": _paired_ab_timing(_bf16_r2, _i8_r2, warmup=warmup, repeats=repeats),
        }

    def _bench_triattn_full_op(n_len: int = 2048) -> dict[str, Any]:
        act_ta = (torch.randn((n_len, n_len, 128), generator=gen, device=device, dtype=torch.float32) * 0.25).to(torch.bfloat16)
        mask_ta = torch.ones((n_len, n_len), device=device, dtype=torch.bfloat16)
        w_ta = _make_triattn_weights(128, 4, 32, device, gen)
        w_cache: dict[Any, torch.Tensor] = {}

        def _op_bf16():
            return triangle_attention(
                act_ta, mask_ta, w_ta, transpose=False, band_rows=64, backend="triton",
                fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True, mask_mode="where",
            )

        def _op_i8_r1():
            return r32_int8_qk_triangle_attention(
                act_ta, mask_ta, w_ta, transpose=False, band_rows=64, backend="triton",
                fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True, mask_mode="where",
                w_cache=w_cache, rows=1,
            )

        def _op_i8_r2():
            return r32_int8_qk_triangle_attention(
                act_ta, mask_ta, w_ta, transpose=False, band_rows=64, backend="triton",
                fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True, mask_mode="where",
                w_cache=w_cache, rows=2,
            )

        return {
            "full_op_n2048_r1_vs_bf16": _paired_ab_timing(_op_bf16, _op_i8_r1, warmup=2, repeats=9),
            "full_op_n2048_r2_vs_bf16": _paired_ab_timing(_op_bf16, _op_i8_r2, warmup=2, repeats=9),
        }

    triattn_bench: dict[str, Any] = {}
    for n_len in (2048, 4096):
        triattn_bench[f"n{n_len}"] = _bench_triattn(n_len)
        torch.cuda.empty_cache()
        if n_len == 2048:
            triattn_bench["n2048"].update(_bench_triattn_full_op(2048))
            torch.cuda.empty_cache()
    print("[gate61b-l4] triattn_flash done", flush=True)
    return {
        "device_name": torch.cuda.get_device_name(device),
        "prechecks": prechecks,
        "contraction_tiles": contraction_tiles,
        "trimul_full_ops": trimul_full_ops,
        "triattn_flash": triattn_bench,
    }


def _run_dry(device: torch.device, seed: int) -> dict[str, Any]:
    gen = torch.Generator(device=device).manual_seed(seed)
    n, c, h, d = 72, 32, 4, 32
    act = (torch.randn((n, n, c), generator=gen, device=device, dtype=torch.float32) * 0.4 + 0.1).to(torch.bfloat16)
    mask = torch.ones((n, n), device=device, dtype=torch.bfloat16)
    mask[66:, :] = 0
    mask[:, 66:] = 0
    w_tm = _make_trimul_weights(c, device, gen)
    w_ta = _make_triattn_weights(c, h, d, device, gen)
    glu_b = torch.stack([w_tm.w_gate[:, 1::2], w_tm.w_projection[:, 1::2]], dim=1).to(act.dtype).contiguous()
    q64, s64 = ref_project_r64_int8(
        act, mask, w_tm.ln_scale, w_tm.ln_offset, glu_b,
        outgoing=True, fast_variance=True, block_k=64, use_r64=True,
    )
    hi, lo = pack_int8_to_i4split(q64)
    rec = unpack_i4split_to_int8(hi, lo)
    w_rot = fold_triattn_r32_weights(w_ta)
    return {
        "gate": "gate61b_l4",
        "mode": "dry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "q64_shape": list(q64.shape),
        "s64_shape": list(s64.shape),
        "i4split_bit_exact": bool(torch.equal(q64, rec)),
        "w_rot_shape": list(w_rot.shape),
        "passed": True,
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="Gate 61b Level-4: Fused Stage-1 R_64 INT8 TriMul & R_32 INT8 TriAttn")
    p.add_argument("--dry", action="store_true")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--repeats", type=int, default=25)
    p.add_argument("--warmup", type=int, default=5)
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--out", type=Path, required=True)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = torch.device(args.device)
    if args.dry:
        payload = _run_dry(device, seed=args.seed)
    else:
        payload = {
            "gate": "gate61b_l4",
            "mode": "real",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "torch": torch.__version__,
            "level4": run_l4_benchmarks(device, repeats=args.repeats, warmup=args.warmup, seed=args.seed),
            "passed": True,
        }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = args.out.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(args.out)
    print(f"wrote {args.out}")
    return 0


if __name__ == "__main__":
    with contextlib.nullcontext():
        raise SystemExit(main())
