"""Gate 54b: Vectorized + Multi-Sample Shared-Bias (R=3) + Pipelined DecDEC Diffusion Attention (v2).

Builds on Gate 54 (v1, job 28049 on RTX 4090) where fused low-bit kernels already beat
``bf16_hoststack`` by 5.19x-6.14x at N=8192 in 3.56x-5.30x less VRAM, while trailing resident
``bf16_resident_grouped`` (16.13 ms vs 10.56 ms) due to scalar duplicate byte loads, per-element
``LOG2_E`` multiplies, and 5x redundant bias unpacking across the S=5 diffusion samples.

Gate 54b introduces three targeted systems optimizations (zero ``src/`` edits):
  1. Contiguous vectorized packed byte loads (``[64, 16]`` for u2_max -> single LDG.128 per row,
     ``[64, 32]`` for INT4 and sparse 16x16 residuals -> 2x LDG.128 per row) unpacked in registers
     via ``tl.interleave``, with ``LOG2_E`` pre-folded into 1D per-row scale vectors.
  2. Multi-sample shared-bias CTA (``R=3`` samples per CTA, ``num_warps=8``, matching StreamFold's
     ``_flash_fwd_rows``) that unpacks the low-bit base + sparse 3D residual ONCE for 3 samples,
     plus L2-grouped launch order across row blocks.
  3. True 3-way pipelined multi-block execution (double-buffered pinned CPU gather + async CUDA
     ``copy_stream`` H2D DMA overlapped with GPU attention, plus once-per-step ``slot_map`` and
     ``blk_has_res`` tables shared across all 24 blocks).

Benchmarks paired alternating rounds on real GPU hardware against:
  - ``bf16_resident``           : StreamFold production ``flash_attention`` (default)
  - ``bf16_resident_grouped``   : StreamFold ``flash_attention(..., batch_group=5)``
  - ``bf16_resident_rows3``     : StreamFold fastest shared-bias ``flash_attention(..., rows=3, num_warps=8, batch_group=2)``
  - ``bf16_hoststack``          : Serial pinned H2D + ``flash_attention``
  - ``v1_int4`` / ``v1_u2max``  : Gate 54 v1 kernels for direct regression/speedup proof
  - ``v2_r1_*`` / ``v2_r3_*``   : Gate 54b vectorized R=1 and shared-bias R=3 kernels
  - Pipelined 8-block stream benchmark: ``bf16_hoststack_pipelined`` vs ``u2max_decdec_pipelined``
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
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (  # noqa: E402
    configure_and_verify_cpu_threads,
    cpu_3d_contact_tile_indices,
    make_realistic_chain_centroids,
    read_cpu_info,
    read_gpu_hw_state,
)
from benchmarks.kernels.gate54_decdec_diff_attn import (  # noqa: E402
    BLOCK_K,
    BLOCK_Q,
    GIB,
    TILE_SIZE,
    PackedInt4Bias,
    PackedSparseResidualHost,
    PackedU2MaxBias,
    SparseResidualGPU,
    build_sparse_residual_tables_cpu,
    decdec_diffusion_attention,
    gather_and_stage_sparse_residual,
    pack_int4_1x32,
    pack_sparse_residual_16x16_host,
    pack_u2_max_1x32,
    unpack_int4_1x32,
    unpack_sparse_residual_reference,
    unpack_u2_max_1x32,
)
from src.kernels.constants import ADDITIVE_MASK_VALUE, LOG2_E  # noqa: E402
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:
    _LOG2_E = tl.constexpr(LOG2_E)

    @triton.jit
    def _unpack_bias_l2_v2(
        BASE_CODES, BASE_P0, BASE_P1,
        RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
        h, pid_q, k_blk_idx, start,
        offs_q, offs_q64, q_valid,
        sbc_h, sbc_q, sbs_h, sbs_q,
        srs_s, srs_h, srsc_s, srsc_h,
        N, NT, NK_BLKS,
        BASE_MODE: tl.constexpr,
        HAS_RES: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """Load contiguous packed low-bit base (+ optional sparse 3D residual) and unpack to [64, 64] log2 logits."""
        bc_base = BASE_CODES + h * sbc_h
        bp0_base = BASE_P0 + h * sbs_h
        bp1_base = BASE_P1 + h * sbs_h
        grp0 = start >> 5
        has_g1 = ((start + 32) < N) | EVEN_K

        if BASE_MODE == 0:
            # u2_max_1x32: 16 contiguous uint8/row (single LDG.128) -> 64 FP32 logits via tl.interleave
            offs_b = (start >> 2) + tl.arange(0, 16)
            b_valid = ((offs_b << 2) < N) | EVEN_K
            packed = tl.load(
                bc_base + offs_q64[:, None] * sbc_q + offs_b.to(tl.int64)[None, :],
                mask=q_valid[:, None] & b_valid[None, :],
                other=0,
            )
            hi0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            hi1 = tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * _LOG2_E
            st0 = tl.load(bp1_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            st1 = tl.load(bp1_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * _LOG2_E
            in_g0 = (tl.arange(0, 16) < 8)[None, :]
            hi = tl.where(in_g0, hi0[:, None], hi1[:, None])
            st = tl.where(in_g0, st0[:, None], st1[:, None])
            pi = packed.to(tl.int32)
            b0 = hi - (pi & 3).to(tl.float32) * st
            b1 = hi - ((pi >> 2) & 3).to(tl.float32) * st
            b2 = hi - ((pi >> 4) & 3).to(tl.float32) * st
            b3 = hi - ((pi >> 6) & 3).to(tl.float32) * st
            bias_l2 = tl.interleave(tl.interleave(b0, b2), tl.interleave(b1, b3))
        else:
            # int4_1x32: 32 contiguous uint8/row (2x LDG.128) -> 64 FP32 logits via tl.interleave
            offs_b = (start >> 1) + tl.arange(0, 32)
            b_valid = ((offs_b << 1) < N) | EVEN_K
            packed = tl.load(
                bc_base + offs_q64[:, None] * sbc_q + offs_b.to(tl.int64)[None, :],
                mask=q_valid[:, None] & b_valid[None, :],
                other=0,
            )
            sc0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            sc1 = tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32) * _LOG2_E
            in_g0 = (tl.arange(0, 32) < 16)[None, :]
            sc = tl.where(in_g0, sc0[:, None], sc1[:, None])
            pi = packed.to(tl.int32)
            b0 = ((pi & 15).to(tl.float32) - 7.0) * sc
            b1 = (((pi >> 4) & 15).to(tl.float32) - 7.0) * sc
            bias_l2 = tl.interleave(b0, b1)

        if HAS_RES:
            blk_flag = tl.load(BLK_HAS_RES + pid_q * NK_BLKS + k_blk_idx)
            if blk_flag != 0:
                offs_r = tl.arange(0, 32)
                rk_valid = ((start + (offs_r << 1)) < N) | EVEN_K
                tq = (offs_q >> 4).to(tl.int64)
                tk = ((start >> 4) + (offs_r >> 3)).to(tl.int64)
                slot = tl.load(
                    SLOT_MAP + tq[:, None] * NT + tk[None, :],
                    mask=q_valid[:, None] & rk_valid[None, :],
                    other=-1,
                )
                has_slot = (slot >= 0) & q_valid[:, None] & rk_valid[None, :]
                safe_slot = tl.where(has_slot, slot, 0).to(tl.int64)
                rq = (offs_q & 15).to(tl.int64)
                rk_byte = (offs_r & 7).to(tl.int64)
                rp = tl.load(
                    RES_CODES + safe_slot * srs_s + h * srs_h + rq[:, None] * 8 + rk_byte[None, :],
                    mask=has_slot,
                    other=0,
                ).to(tl.int32)
                rsc = tl.load(
                    RES_SCALES + safe_slot * srsc_s + h * srsc_h + rq[:, None],
                    mask=has_slot,
                    other=0.0,
                ).to(tl.float32) * _LOG2_E
                rsc = tl.where(has_slot, rsc, 0.0)
                r0 = ((rp & 15).to(tl.float32) - 7.0) * rsc
                r1 = (((rp >> 4) & 15).to(tl.float32) - 7.0) * rsc
                bias_l2 = bias_l2 + tl.interleave(r0, r1)

        return bias_l2

    @triton.jit
    def _v2_sample_step(
        q, m_i, l_i, acc, bias_l2,
        K, V, MASK, b, h, offs_k64, offs_d, k_valid, d_valid,
        skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
        qk_scale, add_mask,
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
            s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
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

    @triton.jit
    def _decdec_v2_rows_fwd(
        Q, K, V, MASK, OUT,
        BASE_CODES, BASE_P0, BASE_P1,
        RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        smb, smk,
        sob, soh, sot, sod,
        sbc_h, sbc_q,
        sbs_h, sbs_q,
        srs_s, srs_h,
        srsc_s, srsc_h,
        B, H, N, NT, NQ_BLKS, NK_BLKS, RBLKS, scale, mask_value,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        R: tl.constexpr,
        BASE_MODE: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_MASK: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """Vectorized low-bit + sparse-residual FlashAttention serving R samples sharing one bias tile."""
        # L2-grouped launch order: h slowest, then pid_q, then row-block fastest
        pid = tl.program_id(0)
        per_head = NQ_BLKS * RBLKS
        h_i32 = pid // per_head
        rem = pid - h_i32 * per_head
        pid_q = rem // RBLKS
        rb = rem - pid_q * RBLKS
        h = h_i32.to(tl.int64)

        b0_i32 = rb * R
        count = tl.minimum(B - b0_i32, R)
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
        add_mask = mask_value * _LOG2_E

        for k_blk_idx in range(0, NK_BLKS):
            start = k_blk_idx * BLOCK_K
            offs_k = start + tl.arange(0, BLOCK_K)
            offs_k64 = offs_k.to(tl.int64)
            k_valid = (offs_k < N) | EVEN_K

            bias_l2 = _unpack_bias_l2_v2(
                BASE_CODES, BASE_P0, BASE_P1,
                RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
                h, pid_q, k_blk_idx, start,
                offs_q, offs_q64, q_valid,
                sbc_h, sbc_q, sbs_h, sbs_q,
                srs_s, srs_h, srsc_s, srsc_h,
                N, NT, NK_BLKS,
                BASE_MODE, HAS_RES, EVEN_K,
            )

            m0, l0, acc0 = _v2_sample_step(
                q0, m0, l0, acc0, bias_l2,
                K, V, MASK, b0, h, offs_k64, offs_d, k_valid, d_valid,
                skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                qk_scale, add_mask, HAS_MASK, EVEN_K,
            )
            if R >= 2:
                m1, l1, acc1 = _v2_sample_step(
                    q1, m1, l1, acc1, bias_l2,
                    K, V, MASK, b1, h, offs_k64, offs_d, k_valid, d_valid,
                    skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                    qk_scale, add_mask, HAS_MASK, EVEN_K,
                )
            if R >= 3:
                m2, l2, acc2 = _v2_sample_step(
                    q2, m2, l2, acc2, bias_l2,
                    K, V, MASK, b2, h, offs_k64, offs_d, k_valid, d_valid,
                    skb, skh, skt, skd, svb, svh, svt, svd, smb, smk,
                    qk_scale, add_mask, HAS_MASK, EVEN_K,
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


def decdec_diffusion_attention_v2(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    base: PackedU2MaxBias | PackedInt4Bias,
    *,
    sparse_res: SparseResidualGPU | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_value: float = ADDITIVE_MASK_VALUE,
    rows: int = 3,
    backend: str = "triton",
    num_warps: int | None = None,
    num_stages: int = 2,
) -> torch.Tensor:
    """Gate 54b v2 vectorized + multi-sample shared-bias (R=1,2,3) Diffusion attention."""
    if rows not in (1, 2, 3):
        raise ValueError(f"rows must be 1, 2, or 3, got {rows!r}")
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"q, k, v must share shape [B, H, N, D], got {tuple(q.shape)}")
    b, h, n, d = q.shape
    eff_scale = (d**-0.5) if scale is None else float(scale)

    if backend == "torch":
        return decdec_diffusion_attention(
            q, k, v, base, sparse_res=sparse_res, key_mask=key_mask,
            scale=eff_scale, mask_value=mask_value, backend="torch",
        )
    if backend != "triton":
        raise ValueError(f"backend must be 'torch' or 'triton', got {backend!r}")
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("backend='triton' requires Triton and CUDA tensors (no silent fallback)")

    out = torch.empty_like(q)
    block_d = 1 << (d - 1).bit_length()
    nq_blks = math.ceil(n / BLOCK_Q)
    nk_blks = math.ceil(n / BLOCK_K)
    rblks = math.ceil(b / rows)
    warps = (8 if rows == 3 else 4) if num_warps is None else int(num_warps)
    # Float32 tiles take 2x shared memory; cap at 1 stage so every launch fits RTX 4090 (101,376 B).
    eff_stages = 1 if q.dtype == torch.float32 else int(num_stages)

    if isinstance(base, PackedU2MaxBias):
        base_mode = 0
        bp0, bp1 = base.hi, base.step
        sbc_h, sbc_q = base.codes.stride(0), base.codes.stride(1)
        sbs_h, sbs_q = base.hi.stride(0), base.hi.stride(1)
    else:
        base_mode = 1
        bp0, bp1 = base.scale, base.scale
        sbc_h, sbc_q = base.codes.stride(0), base.codes.stride(1)
        sbs_h, sbs_q = base.scale.stride(0), base.scale.stride(1)

    has_res = sparse_res is not None and sparse_res.k_active > 0
    if sparse_res is not None:
        r_codes, r_scales = sparse_res.codes_slab, sparse_res.scales_slab
        slot_map, blk_has = sparse_res.slot_map, sparse_res.blk_has_res
        nt = sparse_res.nt
        srs_s, srs_h = r_codes.stride(0), r_codes.stride(1)
        srsc_s, srsc_h = r_scales.stride(0), r_scales.stride(1)
    else:
        r_codes = base.codes
        r_scales = bp0
        slot_map = base.codes
        blk_has = base.codes
        nt = 1
        srs_s = srs_h = srsc_s = srsc_h = 0

    has_mask = key_mask is not None
    km = key_mask.to(torch.uint8) if has_mask else base.codes
    smb, smk = (km.stride(0), km.stride(1)) if has_mask else (0, 0)

    grid = (h * nq_blks * rblks,)
    _decdec_v2_rows_fwd[grid](
        q, k, v, km, out,
        base.codes, bp0, bp1,
        r_codes, r_scales, slot_map, blk_has,
        q.stride(0), q.stride(1), q.stride(2), q.stride(3),
        k.stride(0), k.stride(1), k.stride(2), k.stride(3),
        v.stride(0), v.stride(1), v.stride(2), v.stride(3),
        smb, smk,
        out.stride(0), out.stride(1), out.stride(2), out.stride(3),
        sbc_h, sbc_q, sbs_h, sbs_q,
        srs_s, srs_h, srsc_s, srsc_h,
        b, h, n, nt, nq_blks, nk_blks, rblks, eff_scale, float(mask_value),
        D=d, BLOCK_D=block_d, BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K, R=rows,
        BASE_MODE=base_mode, HAS_RES=has_res, HAS_MASK=has_mask, EVEN_K=(n % BLOCK_K == 0),
        num_warps=warps, num_stages=eff_stages,
    )
    return out


# ------------------------------------------------------------------ Pipelined Multi-Block Co-Execution Engine


def run_pipelined_u2max_decdec_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    base: PackedU2MaxBias,
    host_res: PackedSparseResidualHost,
    centroids: torch.Tensor,
    *,
    num_blocks: int,
    r_cut: float,
    key_mask: torch.Tensor,
    pin_codes_pair: list[torch.Tensor],
    pin_scales_pair: list[torch.Tensor],
    pin_slot: torch.Tensor,
    pin_blk: torch.Tensor,
    gpu_codes_pair: list[torch.Tensor],
    gpu_scales_pair: list[torch.Tensor],
    gpu_slot: torch.Tensor,
    gpu_blk: torch.Tensor,
    copy_stream: torch.cuda.Stream,
    rows: int = 1,
    device: torch.device,
) -> torch.Tensor:
    """True 3-way CPU gather + async PCIe copy_stream + GPU compute_stream pipeline over ``num_blocks`` blocks.

    Step-level 3D contact index, ``slot_map``, and ``blk_has_res`` are built and uploaded ONCE per
    diffusion step (shared by all 24 blocks), while per-block sparse 4-bit residual slabs are
    double-buffered so block ``blk + 1`` CPU gather and H2D DMA overlap with block ``blk`` attention.
    """
    compute_stream = torch.cuda.current_stream(device)
    active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=TILE_SIZE)
    k_act = int(active_idx.numel())
    slot_cpu, blk_cpu = build_sparse_residual_tables_cpu(active_idx, nt=host_res.nt, n=host_res.n)
    pin_slot.copy_(slot_cpu)
    pin_blk.copy_(blk_cpu)

    with torch.cuda.stream(copy_stream):
        gpu_slot.copy_(pin_slot, non_blocking=True)
        gpu_blk.copy_(pin_blk, non_blocking=True)

    # Double-buffer synchronization events (2 slots)
    copy_done = [torch.cuda.Event(), torch.cuda.Event()]
    pin_free = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_free = [torch.cuda.Event(), torch.cuda.Event()]
    for s in (0, 1):
        pin_free[s].record(copy_stream)
        gpu_free[s].record(compute_stream)

    def _stage_block(slot_id: int) -> None:
        if k_act > 0:
            pin_free[slot_id].synchronize()
            torch.index_select(host_res.codes, 0, active_idx, out=pin_codes_pair[slot_id][:k_act])
            torch.index_select(host_res.scales, 0, active_idx, out=pin_scales_pair[slot_id][:k_act])
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(gpu_free[slot_id])
            if k_act > 0:
                gpu_codes_pair[slot_id][:k_act].copy_(pin_codes_pair[slot_id][:k_act], non_blocking=True)
                gpu_scales_pair[slot_id][:k_act].copy_(pin_scales_pair[slot_id][:k_act], non_blocking=True)
            pin_free[slot_id].record(copy_stream)
            copy_done[slot_id].record(copy_stream)

    # Prime slot 0
    _stage_block(0)
    out = q
    k_alloc = max(k_act, 1)

    for blk in range(num_blocks):
        cur = blk & 1
        nxt = cur ^ 1
        compute_stream.wait_event(copy_done[cur])
        sp = SparseResidualGPU(
            codes_slab=gpu_codes_pair[cur][:k_alloc],
            scales_slab=gpu_scales_pair[cur][:k_alloc],
            slot_map=gpu_slot,
            blk_has_res=gpu_blk,
            k_active=k_act,
            nt=host_res.nt,
        )
        out = decdec_diffusion_attention_v2(q, k, v, base, sparse_res=sp, key_mask=key_mask, rows=rows, backend="triton")
        gpu_free[cur].record(compute_stream)
        # Overlap next block CPU gather + H2D DMA on copy_stream while GPU executes current block!
        if blk + 1 < num_blocks:
            _stage_block(nxt)

    return out


def run_pipelined_bf16_hoststack_blocks(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dense_pin: torch.Tensor,
    dense_stage_pair: list[torch.Tensor],
    *,
    num_blocks: int,
    key_mask: torch.Tensor,
    copy_stream: torch.cuda.Stream,
    device: torch.device,
) -> torch.Tensor:
    """Double-buffered async CUDA copy_stream HostStack BF16 baseline (strongest possible HostStack)."""
    compute_stream = torch.cuda.current_stream(device)
    b, h, n, _ = q.shape
    copy_done = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_free = [torch.cuda.Event(), torch.cuda.Event()]
    for s in (0, 1):
        gpu_free[s].record(compute_stream)

    with torch.cuda.stream(copy_stream):
        dense_stage_pair[0].copy_(dense_pin, non_blocking=True)
        copy_done[0].record(copy_stream)

    out = q
    for blk in range(num_blocks):
        cur = blk & 1
        nxt = cur ^ 1
        if blk + 1 < num_blocks:
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(gpu_free[nxt])
                dense_stage_pair[nxt].copy_(dense_pin, non_blocking=True)
                copy_done[nxt].record(copy_stream)
        compute_stream.wait_event(copy_done[cur])
        out = flash_attention(
            q, k, v,
            bias=dense_stage_pair[cur][None].expand(b, h, n, n),
            key_mask=key_mask, mask_mode="additive", backend="triton",
            batch_group=b,
        )
        gpu_free[cur].record(compute_stream)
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


def verify_level1_v2_gpu(device: torch.device) -> list[dict]:
    """Verify Gate 54b v2 (rows=1 and rows=3) across aligned + unaligned lengths against FP32 reference."""
    checks: list[dict] = []
    for n, n_valid in ((128, 112), (200, 185), (1024, 960)):
        g = torch.Generator(device="cpu").manual_seed(5420 + n)
        b, h, d = 5, 16, 48
        q = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        k = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        v = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        bias = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
        seq_mask = torch.arange(n, device=device) < n_valid
        key_mask = seq_mask[None].expand(b, n).contiguous()

        pb_u2 = pack_u2_max_1x32(bias, valid_k=seq_mask)
        pb_i4 = pack_int4_1x32(bias, valid_k=seq_mask)
        res_exact = bias.float() - unpack_u2_max_1x32(pb_u2)
        host_res = pack_sparse_residual_16x16_host(res_exact, valid_k=seq_mask)
        centroids = make_realistic_chain_centroids(n, seed=5430 + n)
        active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=12.0, tile_size=TILE_SIZE)
        sparse_gpu, _, _ = gather_and_stage_sparse_residual(host_res, active_idx, device=device)

        for rows in (1, 3):
            for name, base_obj, sp_obj in (
                ("u2_max", pb_u2, None),
                ("int4", pb_i4, None),
                ("u2_max_plus_sparse3d", pb_u2, sparse_gpu),
            ):
                dense_ref = (
                    unpack_u2_max_1x32(base_obj) if isinstance(base_obj, PackedU2MaxBias) else unpack_int4_1x32(base_obj)
                )
                if sp_obj is not None:
                    dense_ref = dense_ref + unpack_sparse_residual_reference(sp_obj, n)
                out_ref = reference_attention(
                    q, k, v, bias=dense_ref[None].expand(b, h, n, n),
                    key_mask=key_mask, mask_mode="additive",
                )
                out_v2 = decdec_diffusion_attention_v2(
                    q, k, v, base_obj, sparse_res=sp_obj, key_mask=key_mask, rows=rows, backend="triton",
                )
                torch.cuda.synchronize(device)
                diff = (out_v2.float()[:, :, :n_valid] - out_ref.float()[:, :, :n_valid]).abs()
                rel = float(diff.norm().item() / out_ref.float()[:, :, :n_valid].norm().clamp_min(1e-12).item())
                mx = float(diff.max().item())
                passed = bool(torch.isfinite(out_v2).all() and rel < 0.015 and mx < 0.05)
                checks.append({
                    "n": n, "n_valid": n_valid, "rows": rows, "variant": name,
                    "rel_l2": round(rel, 6), "max_abs": round(mx, 6), "pass": passed,
                })
                if not passed:
                    raise RuntimeError(f"Level-1 v2 check FAILED for n={n} r={rows} {name}: rel={rel} max={mx}")
    return checks


def bench_v2_and_pipeline(
    sizes: list[int],
    *,
    device: torch.device,
    repeats: int,
    pipe_blocks: int = 8,
    num_samples: int = 5,
    num_head: int = 16,
    head_dim: int = 48,
    r_cut: float = 12.0,
) -> list[dict]:
    """Alternating paired timing of BF16 baselines, v1, v2 (R=1 and R=3), and 8-block async pipelines."""
    rows_out: list[dict] = []
    copy_stream = torch.cuda.Stream(device=device)

    for n in sizes:
        g = torch.Generator(device="cpu").manual_seed(5480 + n)
        q = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        k = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        v = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        key_mask = torch.ones((num_samples, n), device=device, dtype=torch.bool)
        bias_bf16 = (torch.randn((num_head, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)

        pb_u2 = pack_u2_max_1x32(bias_bf16)
        pb_i4 = pack_int4_1x32(bias_bf16)
        nt = math.ceil(n / TILE_SIZE)
        n_tiles = nt * nt
        centroids = make_realistic_chain_centroids(n, seed=5490 + n)
        active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=TILE_SIZE)
        active_frac = float(active_idx.numel()) / max(1, n_tiles)

        host_res = PackedSparseResidualHost(
            codes=torch.randint(0, 255, (n_tiles, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8),
            scales=torch.ones((n_tiles, num_head, TILE_SIZE), dtype=torch.float16) * 0.05,
            nt=nt,
            n=n,
        )
        k_act = max(int(active_idx.numel()), 1)
        nq_b = math.ceil(n / BLOCK_Q)
        nk_b = math.ceil(n / BLOCK_K)
        pin_codes_pair = [torch.empty((k_act, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
        pin_scales_pair = [torch.empty((k_act, num_head, TILE_SIZE), dtype=torch.float16, pin_memory=True) for _ in range(2)]
        pin_slot = torch.empty((nt, nt), dtype=torch.int32, pin_memory=True)
        pin_blk = torch.empty((nq_b, nk_b), dtype=torch.uint8, pin_memory=True)
        gpu_codes_pair = [torch.empty((k_act, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, device=device) for _ in range(2)]
        gpu_scales_pair = [torch.empty((k_act, num_head, TILE_SIZE), dtype=torch.float16, device=device) for _ in range(2)]
        gpu_slot = torch.empty((nt, nt), dtype=torch.int32, device=device)
        gpu_blk = torch.empty((nq_b, nk_b), dtype=torch.uint8, device=device)

        dense_pin = torch.empty((num_head, n, n), dtype=torch.bfloat16, pin_memory=True)
        dense_pin.copy_(bias_bf16.cpu())
        dense_stage_pair = [torch.empty_like(bias_bf16), torch.empty_like(bias_bf16)]

        sp_warm, _, _ = gather_and_stage_sparse_residual(
            host_res, active_idx, device=device,
            pinned_codes=pin_codes_pair[0], pinned_scales=pin_scales_pair[0],
            pinned_slot=pin_slot, pinned_blk=pin_blk,
            gpu_codes=gpu_codes_pair[0], gpu_scales=gpu_scales_pair[0],
            gpu_slot=gpu_slot, gpu_blk=gpu_blk,
        )

        # Warm up every single variant once before timed rounds (gpu-ab-kernel-timing)
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton")
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton", batch_group=num_samples)
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton", rows=3, num_warps=8, batch_group=2)
        _ = decdec_diffusion_attention(q, k, v, pb_i4, key_mask=key_mask, backend="triton")
        _ = decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp_warm, key_mask=key_mask, backend="triton")
        for r_val in (1, 3):
            _ = decdec_diffusion_attention_v2(q, k, v, pb_i4, key_mask=key_mask, rows=r_val, backend="triton")
            _ = decdec_diffusion_attention_v2(q, k, v, pb_u2, key_mask=key_mask, rows=r_val, backend="triton")
            _ = decdec_diffusion_attention_v2(q, k, v, pb_u2, sparse_res=sp_warm, key_mask=key_mask, rows=r_val, backend="triton")
        _ = run_pipelined_bf16_hoststack_blocks(
            q, k, v, dense_pin, dense_stage_pair, num_blocks=2, key_mask=key_mask, copy_stream=copy_stream, device=device,
        )
        _ = run_pipelined_u2max_decdec_blocks(
            q, k, v, pb_u2, host_res, centroids, num_blocks=2, r_cut=r_cut, key_mask=key_mask,
            pin_codes_pair=pin_codes_pair, pin_scales_pair=pin_scales_pair, pin_slot=pin_slot, pin_blk=pin_blk,
            gpu_codes_pair=gpu_codes_pair, gpu_scales_pair=gpu_scales_pair,
            gpu_slot=gpu_slot, gpu_blk=gpu_blk, copy_stream=copy_stream, rows=1, device=device,
        )
        torch.cuda.synchronize(device)

        timings: dict[str, list[float]] = {
            "bf16_resident": [],
            "bf16_resident_grouped": [],
            "bf16_resident_rows3": [],
            "bf16_hoststack_serial": [],
            "bf16_hoststack_pipelined": [],
            "v1_int4": [],
            "v1_u2max_res": [],
            "v2_r1_int4": [],
            "v2_r1_u2max": [],
            "v2_r1_u2max_res": [],
            "v2_r1_u2max_decdec_pipelined": [],
            "v2_r3_int4": [],
            "v2_r3_u2max_res_kern": [],
        }
        variants = list(timings.keys())

        for rep in range(repeats):
            order = variants if (rep % 2 == 0) else list(reversed(variants))
            for name in order:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                if name == "bf16_resident":
                    _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "bf16_resident_grouped":
                    _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton", batch_group=num_samples)
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "bf16_resident_rows3":
                    _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton", rows=3, num_warps=8, batch_group=2)
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "bf16_hoststack_serial":
                    dense_stage_pair[0].copy_(dense_pin, non_blocking=True)
                    _ = flash_attention(q, k, v, bias=dense_stage_pair[0][None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton", batch_group=num_samples)
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "bf16_hoststack_pipelined":
                    _ = run_pipelined_bf16_hoststack_blocks(
                        q, k, v, dense_pin, dense_stage_pair, num_blocks=pipe_blocks,
                        key_mask=key_mask, copy_stream=copy_stream, device=device,
                    )
                    torch.cuda.synchronize(device)
                    timings[name].append(((time.perf_counter() - t0) * 1000.0) / pipe_blocks)
                elif name == "v1_int4":
                    _ = decdec_diffusion_attention(q, k, v, pb_i4, key_mask=key_mask, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "v1_u2max_res":
                    _ = decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp_warm, key_mask=key_mask, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "v2_r1_int4":
                    _ = decdec_diffusion_attention_v2(q, k, v, pb_i4, key_mask=key_mask, rows=1, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "v2_r1_u2max":
                    _ = decdec_diffusion_attention_v2(q, k, v, pb_u2, key_mask=key_mask, rows=1, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "v2_r1_u2max_res":
                    _ = decdec_diffusion_attention_v2(q, k, v, pb_u2, sparse_res=sp_warm, key_mask=key_mask, rows=1, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "v2_r1_u2max_decdec_pipelined":
                    _ = run_pipelined_u2max_decdec_blocks(
                        q, k, v, pb_u2, host_res, centroids, num_blocks=pipe_blocks, r_cut=r_cut,
                        key_mask=key_mask, pin_codes_pair=pin_codes_pair, pin_scales_pair=pin_scales_pair,
                        pin_slot=pin_slot, pin_blk=pin_blk,
                        gpu_codes_pair=gpu_codes_pair, gpu_scales_pair=gpu_scales_pair,
                        gpu_slot=gpu_slot, gpu_blk=gpu_blk, copy_stream=copy_stream, rows=1, device=device,
                    )
                    torch.cuda.synchronize(device)
                    timings[name].append(((time.perf_counter() - t0) * 1000.0) / pipe_blocks)
                elif name == "v2_r3_int4":
                    _ = decdec_diffusion_attention_v2(q, k, v, pb_i4, key_mask=key_mask, rows=3, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "v2_r3_u2max_res_kern":
                    _ = decdec_diffusion_attention_v2(q, k, v, pb_u2, sparse_res=sp_warm, key_mask=key_mask, rows=3, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)

        st = {k_name: _stats_ms(v_list) for k_name, v_list in timings.items()}
        # Recomputed 200-step x 24-block Diffusion attention time (132 high-sigma + 68 low-sigma) using winning v2_r1
        t_host_pipe = 200.0 * 24.0 * st["bf16_hoststack_pipelined"]["median_ms"] / 1000.0
        t_res_def = 200.0 * 24.0 * st["bf16_resident"]["median_ms"] / 1000.0
        t_res_grp = 200.0 * 24.0 * st["bf16_resident_grouped"]["median_ms"] / 1000.0
        t_v2_i4 = 200.0 * 24.0 * st["v2_r1_int4"]["median_ms"] / 1000.0
        t_v2_decdec_pipe = (
            132.0 * 24.0 * st["v2_r1_u2max"]["median_ms"]
            + 68.0 * 24.0 * st["v2_r1_u2max_decdec_pipelined"]["median_ms"]
        ) / 1000.0

        mem_bf16_24 = round(24.0 * bias_bf16.nbytes / GIB, 3)
        mem_int4_24 = round(24.0 * pb_i4.nbytes / GIB, 3)
        # Double-buffered sparse residual uses 2 slabs on GPU (still tiny: ~96 MiB @ 8k!)
        mem_u2_24_dbl = round((24.0 * pb_u2.nbytes + 2.0 * sp_warm.nbytes) / GIB, 3)

        rows_out.append({
            "n": n,
            "pipe_blocks": pipe_blocks,
            "active_tile_frac": round(active_frac, 4),
            "active_tiles": int(active_idx.numel()),
            "gpu_24blk_gib": {
                "bf16_resident": mem_bf16_24,
                "int4_resident": mem_int4_24,
                "u2max_plus_2slabs": mem_u2_24_dbl,
            },
            "per_block_ms": st,
            "v2_vs_v1_speedup": {
                "int4_v2r1_vs_v1": round(st["v1_int4"]["median_ms"] / max(st["v2_r1_int4"]["median_ms"], 1e-9), 2),
                "u2res_v2r1_vs_v1": round(st["v1_u2max_res"]["median_ms"] / max(st["v2_r1_u2max_res"]["median_ms"], 1e-9), 2),
            },
            "recomputed_200step_24blk_s": {
                "bf16_hoststack_pipelined_s": round(t_host_pipe, 2),
                "bf16_resident_s": round(t_res_def, 2),
                "bf16_resident_grouped_s": round(t_res_grp, 2),
                "v2_r1_int4_s": round(t_v2_i4, 2),
                "v2_r1_u2max_decdec_pipelined_s": round(t_v2_decdec_pipe, 2),
                "v2_int4_vs_hoststack_pipe_x": round(t_host_pipe / max(t_v2_i4, 1e-9), 2),
                "v2_decdec_pipe_vs_hoststack_pipe_x": round(t_host_pipe / max(t_v2_decdec_pipe, 1e-9), 2),
                "v2_int4_vs_bf16_resident_x": round(t_res_def / max(t_v2_i4, 1e-9), 2),
                "v2_int4_vs_bf16_grouped_x": round(t_res_grp / max(t_v2_i4, 1e-9), 2),
                "v2_decdec_pipe_vs_bf16_resident_x": round(t_res_def / max(t_v2_decdec_pipe, 1e-9), 2),
                "v2_decdec_pipe_vs_bf16_grouped_x": round(t_res_grp / max(t_v2_decdec_pipe, 1e-9), 2),
            },
        })
        del (
            q, k, v, key_mask, bias_bf16, pb_u2, pb_i4, host_res,
            pin_codes_pair, pin_scales_pair, pin_slot, pin_blk, gpu_codes_pair, gpu_scales_pair,
            gpu_slot, gpu_blk, dense_pin, dense_stage_pair, sp_warm,
        )
        torch.cuda.empty_cache()

    return rows_out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("bench", "dry-run"), default="bench")
    ap.add_argument("--sizes", type=str, default="2048,4096,8192")
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--pipe-blocks", type=int, default=8)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(5420)
        b, h, n, d = 5, 4, 64, 48
        q = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        k = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        v = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.0
        pb_u2 = pack_u2_max_1x32(bias)
        pb_i4 = pack_int4_1x32(bias)
        o_u2 = decdec_diffusion_attention_v2(q, k, v, pb_u2, rows=3, backend="torch")
        o_i4 = decdec_diffusion_attention_v2(q, k, v, pb_i4, rows=3, backend="torch")
        payload = {
            "gate": "gate54b_decdec_v2_kernel",
            "mode": "dry-run",
            "commit": commit,
            "finite": bool(torch.isfinite(o_u2).all() and torch.isfinite(o_i4).all()),
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print("[Gate 54b dry-run] ok")
        return 0

    device = torch.device("cuda")
    thr_info = configure_and_verify_cpu_threads(args.threads)
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()

    print(f"[Gate 54b] running Level-1 v2 Triton verification on {gpu_info.get('gpu_name')} ...", flush=True)
    l1_checks = verify_level1_v2_gpu(device)
    for c in l1_checks:
        print(
            f"  L1 n={c['n']:4d} r={c['rows']} {c['variant']:22s} rel={c['rel_l2']:.6f} max={c['max_abs']:.6f} pass={c['pass']}",
            flush=True,
        )

    print(
        f"\n[Gate 54b] running paired Level-4 v2 + {args.pipe_blocks}-blk pipelined timing for N={sizes} (repeats={args.repeats}) ...",
        flush=True,
    )
    bench_rows = bench_v2_and_pipeline(sizes, device=device, repeats=args.repeats, pipe_blocks=args.pipe_blocks)

    payload = {
        "gate": "gate54b_decdec_v2_kernel",
        "mode": "bench",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "cpu_info": cpu_info,
        "gpu_hw_state": gpu_info,
        "thread_audit": thr_info,
        "level1_checks": l1_checks,
        "bench_rows": bench_rows,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    for r in bench_rows:
        pm = r["per_block_ms"]
        s200 = r["recomputed_200step_24blk_s"]
        sp = r["v2_vs_v1_speedup"]
        print(
            f"\n  N={r['n']:5d} (active={r['active_tile_frac']*100:.1f}%, v2r1/v1: int4={sp['int4_v2r1_vs_v1']}x u2res={sp['u2res_v2r1_vs_v1']}x)\n"
            f"    BF16 ms : res={pm['bf16_resident']['median_ms']:.2f} grp={pm['bf16_resident_grouped']['median_ms']:.2f} "
            f"rows3={pm['bf16_resident_rows3']['median_ms']:.2f} host_ser={pm['bf16_hoststack_serial']['median_ms']:.2f} "
            f"host_pipe={pm['bf16_hoststack_pipelined']['median_ms']:.2f}\n"
            f"    v1   ms : int4={pm['v1_int4']['median_ms']:.2f} u2res={pm['v1_u2max_res']['median_ms']:.2f}\n"
            f"    v2r1 ms : int4={pm['v2_r1_int4']['median_ms']:.2f} u2={pm['v2_r1_u2max']['median_ms']:.2f} "
            f"u2res={pm['v2_r1_u2max_res']['median_ms']:.2f} u2_decdec_pipe={pm['v2_r1_u2max_decdec_pipelined']['median_ms']:.2f}\n"
            f"    v2r3 ms : int4={pm['v2_r3_int4']['median_ms']:.2f} u2res_kern={pm['v2_r3_u2max_res_kern']['median_ms']:.2f}\n"
            f"    200st s : host_pipe={s200['bf16_hoststack_pipelined_s']}s res={s200['bf16_resident_s']}s res_grp={s200['bf16_resident_grouped_s']}s "
            f"v2_int4={s200['v2_r1_int4_s']}s ({s200['v2_int4_vs_hoststack_pipe_x']}x vs host, {s200['v2_int4_vs_bf16_resident_x']}x vs res, {s200['v2_int4_vs_bf16_grouped_x']}x vs grp) "
            f"v2_decdec_pipe={s200['v2_r1_u2max_decdec_pipelined_s']}s ({s200['v2_decdec_pipe_vs_hoststack_pipe_x']}x vs host, {s200['v2_decdec_pipe_vs_bf16_resident_x']}x vs res, {s200['v2_decdec_pipe_vs_bf16_grouped_x']}x vs grp)",
            flush=True,
        )

    print(f"\n=== Gate 54b DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
