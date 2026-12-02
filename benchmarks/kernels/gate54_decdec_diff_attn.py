"""Gate 54: Fused Triton Low-Bit (u2_max / INT4) + Sparse 3D-Contact Residual Diffusion Attention Kernel.

Implements Level-1 verified and Level-4 timed fused Triton FlashAttention kernels for AlphaFold 3's
Diffusion TokenTransformer (S=5 samples sharing one [H=16, N, N] pair bias, D=48, additive 1e9 mask):

  1. Packed GPU-resident low-bit bases (5.33x and 3.56x smaller than BF16):
       - ``u2_max_1x32``: 2-bit peak-anchored codes packed 4/byte ([H, N, N//4] uint8) +
                          BF16 per-32-key ``hi`` and ``step`` ([H, N, N//32]) = 3.0 b/entry.
       - ``int4_1x32``  : 4-bit signed symmetric codes packed 2/byte ([H, N, N//2] uint8) +
                          FP16 per-32-key ``scale`` ([H, N, N//32]) = 4.5 b/entry.
  2. Sparse 16x16 3D-contact 4-bit residual slab (CPU-gathered into one contiguous pinned buffer):
       - Host stores all NT*NT tiles as packed 4-bit INT4 nibbles [NT*NT, H, 16, 8] + FP16 scales
         [NT*NT, H, 16] (1x16 per tile row).
       - At low-noise steps (t_hat <= 16 A, 68/200 steps), CPU builds the active tile list (dist < 12 A),
         gathers ONLY the K active tiles into one contiguous pinned slab, and builds a compact
         ``slot_map [NT, NT]`` (int32) and ``blk_has_res [NQ_blk, NK_blk]`` (uint8) skip bitmap.
       - Inside the Triton FlashAttention key loop (BLOCK_Q=64, BLOCK_K=64), when ``blk_has_res == 0``
         (~80-85% of key steps at N=8k), the CTA skips ALL residual loads with zero warp divergence.
         Only when ``blk_has_res != 0`` does it unpack active 16x16 residual tiles directly into
         attention score registers, never materializing a dense [16, N, N] BF16 buffer on GPU.

Zero edits to ``src/``. Benchmarks alternating paired rounds on real GPU hardware against:
  - ``bf16_resident``    : Production StreamFold ``flash_attention`` with dense GPU BF16 bias
  - ``bf16_hoststack``   : Pinned-host [16, N, N] BF16 H2D DMA + production ``flash_attention``
  - ``int4_resident``    : Fused Triton INT4 (1x32) kernel (0% PCIe)
  - ``u2max_high_sigma`` : Fused Triton u2_max (1x32) kernel (0% PCIe, 132/200 steps)
  - ``u2max_decdec_low`` : End-to-end CPU 3D gather + contiguous pinned H2D DMA + fused Triton u2_max+res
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
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (  # noqa: E402
    configure_and_verify_cpu_threads,
    cpu_3d_contact_tile_indices,
    make_realistic_chain_centroids,
    read_cpu_info,
    read_gpu_hw_state,
)
from src.kernels.constants import ADDITIVE_MASK_VALUE, LOG2_E  # noqa: E402
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402

GIB = float(2**30)
TILE_SIZE = 16
BLOCK_Q = 64
BLOCK_K = 64


# ------------------------------------------------------------------ Packed Format Containers


@dataclass
class PackedU2MaxBias:
    """Bit-packed 2-bit peak-anchored ``u2_max (1x32)`` pair bias for ``[H, N, N]``."""

    codes: torch.Tensor  # [H, N_pad, N_pad // 4] uint8 (4 x 2-bit codes per byte)
    hi: torch.Tensor  # [H, N_pad, N_pad // 32] bfloat16
    step: torch.Tensor  # [H, N_pad, N_pad // 32] bfloat16
    n: int

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.hi.nbytes + self.step.nbytes)


@dataclass
class PackedInt4Bias:
    """Bit-packed 4-bit signed symmetric ``INT4 (1x32)`` pair bias for ``[H, N, N]``."""

    codes: torch.Tensor  # [H, N_pad, N_pad // 2] uint8 (2 x 4-bit codes per byte, biased by +7)
    scale: torch.Tensor  # [H, N_pad, N_pad // 32] float16
    n: int

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scale.nbytes)


@dataclass
class PackedSparseResidualHost:
    """Host-resident packed 4-bit INT4 residual organized in ``16x16`` tiles for contiguous CPU gather."""

    codes: torch.Tensor  # [NT * NT, H, 16, 8] uint8 (2 x 4-bit codes per byte, biased by +7)
    scales: torch.Tensor  # [NT * NT, H, 16] float16 (1 scale per 16-key tile row)
    nt: int
    n: int


@dataclass
class SparseResidualGPU:
    """Active ``K`` 16x16 3D-contact residual tiles staged on GPU with O(1) lookup tables."""

    codes_slab: torch.Tensor  # [max(K, 1), H, 16, 8] uint8
    scales_slab: torch.Tensor  # [max(K, 1), H, 16] float16
    slot_map: torch.Tensor  # [NT, NT] int32 (-1 if inactive, else 0..K-1)
    blk_has_res: torch.Tensor  # [ceil(N/BLOCK_Q), ceil(N/BLOCK_K)] uint8 (0 or 1)
    k_active: int
    nt: int

    @property
    def nbytes(self) -> int:
        return int(
            self.codes_slab.nbytes + self.scales_slab.nbytes + self.slot_map.nbytes + self.blk_has_res.nbytes
        )


# ------------------------------------------------------------------ Exact Pack / Unpack Primitives


def pack_u2_max_1x32(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> PackedU2MaxBias:
    """Bit-pack ``bias [H, N, N]`` into 2-bit peak-anchored ``u2_max (1x32)`` (4 codes per uint8)."""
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

    step = _bf16_ceil(((hi - lo) / 3.0).clamp_min(1e-30))
    for _ in range(4):
        short = (hi - 3.0 * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

    q = torch.clamp(torch.round((hi - g) / step), 0.0, 3.0).to(torch.uint8)
    # Pack 4 consecutive 2-bit codes along key axis into 1 uint8
    q4 = q.view(h, n_pad, n_pad // 4, 4)
    packed = (q4[..., 0] | (q4[..., 1] << 2) | (q4[..., 2] << 4) | (q4[..., 3] << 6)).contiguous()
    return PackedU2MaxBias(
        codes=packed,
        hi=hi.squeeze(-1).to(torch.bfloat16).contiguous(),
        step=step.squeeze(-1).to(torch.bfloat16).contiguous(),
        n=n,
    )


def unpack_u2_max_1x32(pb: PackedU2MaxBias) -> torch.Tensor:
    """Reference FP32 unpack of :class:`PackedU2MaxBias` to ``[H, N, N]``."""
    h, n_pad, n4 = pb.codes.shape
    c0 = (pb.codes & 3).to(torch.float32)
    c1 = ((pb.codes >> 2) & 3).to(torch.float32)
    c2 = ((pb.codes >> 4) & 3).to(torch.float32)
    c3 = ((pb.codes >> 6) & 3).to(torch.float32)
    q = torch.stack([c0, c1, c2, c3], dim=-1).view(h, n_pad, n4 * 4 // 32, 32)
    rec = pb.hi.float().unsqueeze(-1) - q * pb.step.float().unsqueeze(-1)
    return rec.view(h, n_pad, n_pad)[:, : pb.n, : pb.n].contiguous()


def pack_int4_1x32(bias: torch.Tensor, valid_k: torch.Tensor | None = None) -> PackedInt4Bias:
    """Bit-pack ``bias [H, N, N]`` into signed symmetric ``INT4 (1x32)`` (2 codes per uint8, +7 bias)."""
    if bias.ndim != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"expected [H, N, N] bias, got {tuple(bias.shape)}")
    h, n, _ = bias.shape
    pad = (-n) % 32
    n_pad = n + pad
    xf = bias.to(torch.bfloat16).to(torch.float32)
    if pad:
        xf = F.pad(xf, (0, pad, 0, pad), value=0.0)
    ng = n_pad // 32
    g = xf.view(h, n_pad, ng, 32)
    if valid_k is not None:
        vk = valid_k.to(device=bias.device, dtype=torch.bool)
        if pad:
            vk = F.pad(vk, (0, pad), value=False)
        clean = torch.where(vk.view(1, 1, ng, 32), g, torch.zeros_like(g))
    else:
        clean = g
    amax = clean.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_scale = torch.where(nz, amax / 7.0, torch.ones_like(amax))
    sc_f16 = raw_scale.to(torch.float16).float()
    scale = torch.where(nz, torch.where(sc_f16 > 0.0, sc_f16, raw_scale.clamp_min(1e-30)), torch.ones_like(amax))
    q_signed = torch.where(nz, torch.clamp(torch.round(clean / scale), -7.0, 7.0), torch.zeros_like(clean))
    q_u4 = (q_signed + 7.0).to(torch.uint8).view(h, n_pad, n_pad // 2, 2)
    packed = (q_u4[..., 0] | (q_u4[..., 1] << 4)).contiguous()
    sc_out = torch.where(nz, scale, torch.zeros_like(scale)).squeeze(-1).to(torch.float16).contiguous()
    return PackedInt4Bias(codes=packed, scale=sc_out, n=n)


def unpack_int4_1x32(pb: PackedInt4Bias) -> torch.Tensor:
    """Reference FP32 unpack of :class:`PackedInt4Bias` to ``[H, N, N]``."""
    h, n_pad, n2 = pb.codes.shape
    c0 = (pb.codes & 15).to(torch.float32) - 7.0
    c1 = ((pb.codes >> 4) & 15).to(torch.float32) - 7.0
    q = torch.stack([c0, c1], dim=-1).view(h, n_pad, (n2 * 2) // 32, 32)
    rec = q * pb.scale.float().unsqueeze(-1)
    return rec.view(h, n_pad, n_pad)[:, : pb.n, : pb.n].contiguous()


def pack_sparse_residual_16x16_host(
    residual: torch.Tensor,
    valid_k: torch.Tensor | None = None,
) -> PackedSparseResidualHost:
    """Pack residual ``[H, N, N]`` into host-side ``16x16`` 4-bit INT4 tiles ``[NT*NT, H, 16, 8]``."""
    if residual.ndim != 3 or residual.shape[1] != residual.shape[2]:
        raise ValueError(f"expected [H, N, N] residual, got {tuple(residual.shape)}")
    h, n, _ = residual.shape
    nt = math.ceil(n / TILE_SIZE)
    n_pad = nt * TILE_SIZE
    pad = n_pad - n
    rf = residual.detach().to(device="cpu", dtype=torch.float32)
    if pad:
        rf = F.pad(rf, (0, pad, 0, pad), value=0.0)
    if valid_k is not None:
        vk = valid_k.detach().to(device="cpu", dtype=torch.bool)
        if pad:
            vk = F.pad(vk, (0, pad), value=False)
        rf = torch.where(vk[None, None, :], rf, torch.zeros_like(rf))

    # [H, NT, 16, NT, 16] -> [NT, NT, H, 16, 16] -> [NT*NT, H, 16, 16]
    tiles = rf.view(h, nt, TILE_SIZE, nt, TILE_SIZE).permute(1, 3, 0, 2, 4).reshape(nt * nt, h, TILE_SIZE, TILE_SIZE)
    amax = tiles.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_sc = torch.where(nz, amax / 7.0, torch.ones_like(amax))
    sc_f16 = raw_sc.to(torch.float16).float()
    scale = torch.where(nz, torch.where(sc_f16 > 0.0, sc_f16, raw_sc.clamp_min(1e-30)), torch.ones_like(amax))
    q_s = torch.where(nz, torch.clamp(torch.round(tiles / scale), -7.0, 7.0), torch.zeros_like(tiles))
    q_u4 = (q_s + 7.0).to(torch.uint8).view(nt * nt, h, TILE_SIZE, TILE_SIZE // 2, 2)
    codes = (q_u4[..., 0] | (q_u4[..., 1] << 4)).contiguous()
    scales = torch.where(nz, scale, torch.zeros_like(scale)).squeeze(-1).to(torch.float16).contiguous()
    return PackedSparseResidualHost(codes=codes, scales=scales, nt=nt, n=n)


def build_sparse_residual_tables_cpu(
    active_idx: torch.Tensor,
    *,
    nt: int,
    n: int,
    block_q: int = BLOCK_Q,
    block_k: int = BLOCK_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build ``slot_map [NT, NT]`` (int32) and ``blk_has_res [NQ_blk, NK_blk]`` (uint8) on CPU."""
    slot_map = torch.full((nt * nt,), -1, dtype=torch.int32)
    k = int(active_idx.numel())
    if k > 0:
        slot_map[active_idx] = torch.arange(k, dtype=torch.int32)
    slot_2d = slot_map.view(nt, nt)

    # Mark each (block_q x block_k) FlashAttention block that touches >= 1 active 16x16 tile.
    nq_blk = math.ceil(n / block_q)
    nk_blk = math.ceil(n / block_k)
    sub_q = block_q // TILE_SIZE
    sub_k = block_k // TILE_SIZE
    nt_q_pad = nq_blk * sub_q
    nt_k_pad = nk_blk * sub_k
    active_2d = slot_2d >= 0
    if nt_q_pad > nt or nt_k_pad > nt:
        active_2d = F.pad(active_2d, (0, nt_k_pad - nt, 0, nt_q_pad - nt), value=False)
    blk_has_res = active_2d.view(nq_blk, sub_q, nk_blk, sub_k).any(dim=(1, 3)).to(torch.uint8).contiguous()
    return slot_2d.contiguous(), blk_has_res


def gather_and_stage_sparse_residual(
    host_res: PackedSparseResidualHost,
    active_idx: torch.Tensor,
    *,
    device: torch.device,
    pinned_codes: torch.Tensor | None = None,
    pinned_scales: torch.Tensor | None = None,
    pinned_slot: torch.Tensor | None = None,
    pinned_blk: torch.Tensor | None = None,
    gpu_codes: torch.Tensor | None = None,
    gpu_scales: torch.Tensor | None = None,
    gpu_slot: torch.Tensor | None = None,
    gpu_blk: torch.Tensor | None = None,
) -> tuple[SparseResidualGPU, float, float]:
    """Gather ``K`` active 16x16 tiles on CPU into contiguous pinned buffers, then H2D DMA to GPU.

    Returns ``(SparseResidualGPU, cpu_gather_ms, h2d_dma_ms)``.
    """
    k = int(active_idx.numel())
    h = host_res.codes.shape[1]
    k_alloc = max(k, 1)
    use_cuda = device.type == "cuda"

    t0 = time.perf_counter()
    slot_cpu, blk_cpu = build_sparse_residual_tables_cpu(active_idx, nt=host_res.nt, n=host_res.n)
    if pinned_codes is None or pinned_codes.shape[0] < k_alloc:
        pinned_codes = torch.zeros((k_alloc, h, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, pin_memory=use_cuda)
    if pinned_scales is None or pinned_scales.shape[0] < k_alloc:
        pinned_scales = torch.zeros((k_alloc, h, TILE_SIZE), dtype=torch.float16, pin_memory=use_cuda)
    if k > 0:
        torch.index_select(host_res.codes, 0, active_idx, out=pinned_codes[:k])
        torch.index_select(host_res.scales, 0, active_idx, out=pinned_scales[:k])
    if pinned_slot is not None and pinned_slot.shape == slot_cpu.shape:
        pinned_slot.copy_(slot_cpu)
        slot_src = pinned_slot
    else:
        slot_src = slot_cpu
    if pinned_blk is not None and pinned_blk.shape == blk_cpu.shape:
        pinned_blk.copy_(blk_cpu)
        blk_src = pinned_blk
    else:
        blk_src = blk_cpu
    cpu_gather_ms = (time.perf_counter() - t0) * 1000.0

    if use_cuda:
        torch.cuda.synchronize(device)
    t1 = time.perf_counter()
    if gpu_codes is None or gpu_codes.shape[0] < k_alloc:
        gpu_codes = torch.zeros((k_alloc, h, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, device=device)
    if gpu_scales is None or gpu_scales.shape[0] < k_alloc:
        gpu_scales = torch.zeros((k_alloc, h, TILE_SIZE), dtype=torch.float16, device=device)
    if k > 0:
        gpu_codes[:k].copy_(pinned_codes[:k], non_blocking=use_cuda)
        gpu_scales[:k].copy_(pinned_scales[:k], non_blocking=use_cuda)
    if gpu_slot is not None and gpu_slot.shape == slot_src.shape:
        gpu_slot.copy_(slot_src, non_blocking=use_cuda)
        slot_gpu = gpu_slot
    else:
        slot_gpu = slot_src.to(device=device, non_blocking=use_cuda)
    if gpu_blk is not None and gpu_blk.shape == blk_src.shape:
        gpu_blk.copy_(blk_src, non_blocking=use_cuda)
        blk_gpu = gpu_blk
    else:
        blk_gpu = blk_src.to(device=device, non_blocking=use_cuda)
    if use_cuda:
        torch.cuda.synchronize(device)
    h2d_dma_ms = (time.perf_counter() - t1) * 1000.0

    return (
        SparseResidualGPU(
            codes_slab=gpu_codes[:k_alloc],
            scales_slab=gpu_scales[:k_alloc],
            slot_map=slot_gpu,
            blk_has_res=blk_gpu,
            k_active=k,
            nt=host_res.nt,
        ),
        cpu_gather_ms,
        h2d_dma_ms,
    )


def unpack_sparse_residual_reference(res: SparseResidualGPU, n: int) -> torch.Tensor:
    """Reference FP32 dense reconstruction of active sparse 16x16 residual tiles ``[H, N, N]``."""
    h = res.codes_slab.shape[1]
    nt = res.nt
    out = torch.zeros((h, nt * TILE_SIZE, nt * TILE_SIZE), dtype=torch.float32, device=res.codes_slab.device)
    if res.k_active == 0:
        return out[:, :n, :n]
    slot = res.slot_map  # [NT, NT]
    c0 = (res.codes_slab[: res.k_active] & 15).to(torch.float32) - 7.0
    c1 = ((res.codes_slab[: res.k_active] >> 4) & 15).to(torch.float32) - 7.0
    q = torch.stack([c0, c1], dim=-1).view(res.k_active, h, TILE_SIZE, TILE_SIZE)
    tiles = q * res.scales_slab[: res.k_active].float().unsqueeze(-1)  # [K, H, 16, 16]
    coords = torch.nonzero(slot >= 0, as_tuple=False)
    for row in coords:
        ti, tj = int(row[0].item()), int(row[1].item())
        sidx = int(slot[ti, tj].item())
        out[:, ti * TILE_SIZE : (ti + 1) * TILE_SIZE, tj * TILE_SIZE : (tj + 1) * TILE_SIZE] = tiles[sidx]
    return out[:, :n, :n].contiguous()


# ------------------------------------------------------------------ Fused Triton Kernel (u2_max / INT4 + Sparse 3D Res)


try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False


if _HAS_TRITON:
    _LOG2_E = tl.constexpr(LOG2_E)

    @triton.jit
    def _decdec_diff_flash_fwd(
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
        B, H, N, NT, NQ_BLKS, NK_BLKS, scale, mask_value,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        BASE_MODE: tl.constexpr,  # 0 = u2_max_1x32, 1 = int4_1x32
        HAS_RES: tl.constexpr,
        HAS_MASK: tl.constexpr,
    ):
        # L2-grouped launch order: h slowest, then pid_q, then b fastest so all B samples
        # sharing one packed bias + sparse residual tile execute side-by-side in L2 cache.
        pid = tl.program_id(0)
        per_head = NQ_BLKS * B
        h_i32 = pid // per_head
        rem = pid - h_i32 * per_head
        pid_q = rem // B
        b = (rem - pid_q * B).to(tl.int64)
        h = h_i32.to(tl.int64)

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_q64 = offs_q.to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        q_valid = offs_q < N
        d_valid = (offs_d < D) | (D == BLOCK_D)

        q = tl.load(
            Q + b * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd,
            mask=q_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        qk_scale = scale * _LOG2_E
        add_mask = mask_value * _LOG2_E
        bc_base = BASE_CODES + h * sbc_h
        bp0_base = BASE_P0 + h * sbs_h
        bp1_base = BASE_P1 + h * sbs_h

        for k_blk_idx in range(0, NK_BLKS):
            start = k_blk_idx * BLOCK_K
            offs_k = start + tl.arange(0, BLOCK_K)
            offs_k64 = offs_k.to(tl.int64)
            k_valid = offs_k < N
            k = tl.load(
                K + b * skb + h * skh + offs_k64[:, None] * skt + offs_d[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k)) * qk_scale

            # Unpack GPU-resident low-bit base (BLOCK_K=64 -> two 1x32 groups per K-step)
            grp0 = start >> 5
            has_g1 = (start + 32) < N
            in_g0 = (offs_k < (start + 32))[None, :]
            if BASE_MODE == 0:
                # u2_max_1x32: 4 x 2-bit codes per uint8, hi - code * step
                byte_k = (offs_k >> 2).to(tl.int64)
                shift_k = (offs_k & 3) << 1
                packed = tl.load(
                    bc_base + offs_q64[:, None] * sbc_q + byte_k[None, :],
                    mask=q_valid[:, None] & k_valid[None, :],
                    other=0,
                )
                code = ((packed.to(tl.int32) >> shift_k[None, :]) & 3).to(tl.float32)
                hi0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32)
                hi1 = tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32)
                st0 = tl.load(bp1_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32)
                st1 = tl.load(bp1_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32)
                hi = tl.where(in_g0, hi0[:, None], hi1[:, None])
                step = tl.where(in_g0, st0[:, None], st1[:, None])
                bias = hi - code * step
            else:
                # int4_1x32: 2 x 4-bit codes per uint8 (+7 biased), (code - 7) * scale
                byte_k = (offs_k >> 1).to(tl.int64)
                shift_k = (offs_k & 1) << 2
                packed = tl.load(
                    bc_base + offs_q64[:, None] * sbc_q + byte_k[None, :],
                    mask=q_valid[:, None] & k_valid[None, :],
                    other=0,
                )
                code = (((packed.to(tl.int32) >> shift_k[None, :]) & 15).to(tl.float32) - 7.0)
                sc0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32)
                sc1 = tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32)
                sc = tl.where(in_g0, sc0[:, None], sc1[:, None])
                bias = code * sc

            # Two-level sparse 3D-contact residual patch: uniform scalar skip when block has 0 active tiles!
            if HAS_RES:
                blk_flag = tl.load(BLK_HAS_RES + pid_q * NK_BLKS + k_blk_idx)
                if blk_flag != 0:
                    tq = (offs_q >> 4).to(tl.int64)
                    tk = (offs_k >> 4).to(tl.int64)
                    slot = tl.load(
                        SLOT_MAP + tq[:, None] * NT + tk[None, :],
                        mask=q_valid[:, None] & k_valid[None, :],
                        other=-1,
                    )
                    has_slot = (slot >= 0) & q_valid[:, None] & k_valid[None, :]
                    safe_slot = tl.where(has_slot, slot, 0).to(tl.int64)
                    rq = (offs_q & 15).to(tl.int64)
                    rk_byte = ((offs_k & 15) >> 1).to(tl.int64)
                    rk_shift = (offs_k & 1) << 2
                    r_packed = tl.load(
                        RES_CODES + safe_slot * srs_s + h * srs_h + rq[:, None] * 8 + rk_byte[None, :],
                        mask=has_slot,
                        other=0,
                    )
                    r_code = (((r_packed.to(tl.int32) >> rk_shift[None, :]) & 15).to(tl.float32) - 7.0)
                    r_sc = tl.load(
                        RES_SCALES + safe_slot * srsc_s + h * srsc_h + rq[:, None],
                        mask=has_slot,
                        other=0.0,
                    ).to(tl.float32)
                    bias = bias + tl.where(has_slot, r_code * r_sc, 0.0)

            s = s + bias * _LOG2_E

            if HAS_MASK:
                keep = tl.load(MASK + b * smb + offs_k64 * smk, mask=k_valid, other=0) != 0
                s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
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
            m_i = m_new

        out = acc / l_i[:, None]
        tl.store(
            OUT + b * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod,
            out.to(OUT.dtype.element_ty),
            mask=q_valid[:, None] & d_valid[None, :],
        )


def decdec_diffusion_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    base: PackedU2MaxBias | PackedInt4Bias,
    *,
    sparse_res: SparseResidualGPU | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_value: float = ADDITIVE_MASK_VALUE,
    backend: str = "triton",
    num_warps: int = 4,
    num_stages: int = 2,
) -> torch.Tensor:
    """Diffusion FlashAttention reading bit-packed ``u2_max`` / ``INT4`` base + optional sparse 3D residual.

    ``q, k, v`` have shape ``[B, H, N, D]`` (BF16 or FP32). ``backend='torch'`` unpacks to reference FP32
    attention for exact verification; ``backend='triton'`` runs the fused Triton kernel on CUDA (never falls back).
    """
    if q.ndim != 4 or k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"q, k, v must share shape [B, H, N, D], got {tuple(q.shape)}")
    b, h, n, d = q.shape
    eff_scale = (d**-0.5) if scale is None else float(scale)

    if backend == "torch":
        bias = unpack_u2_max_1x32(base) if isinstance(base, PackedU2MaxBias) else unpack_int4_1x32(base)
        if sparse_res is not None and sparse_res.k_active > 0:
            bias = bias + unpack_sparse_residual_reference(sparse_res, n)
        return reference_attention(
            q, k, v, bias=bias[None].expand(b, h, n, n), key_mask=key_mask,
            scale=eff_scale, mask_mode="additive", mask_value=mask_value,
        )

    if backend != "triton":
        raise ValueError(f"backend must be 'torch' or 'triton', got {backend!r}")
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("backend='triton' requires Triton and CUDA tensors (no silent fallback)")

    out = torch.empty_like(q)
    block_d = 1 << (d - 1).bit_length()
    nq_blks = math.ceil(n / BLOCK_Q)
    nk_blks = math.ceil(n / BLOCK_K)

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
        # Dummy valid device pointers (never dereferenced when HAS_RES=False)
        r_codes = base.codes
        r_scales = bp0
        slot_map = base.codes
        blk_has = base.codes
        nt = 1
        srs_s = srs_h = srsc_s = srsc_h = 0

    has_mask = key_mask is not None
    km = key_mask.to(torch.uint8) if has_mask else base.codes
    smb, smk = (km.stride(0), km.stride(1)) if has_mask else (0, 0)

    grid = (h * nq_blks * b,)
    _decdec_diff_flash_fwd[grid](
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
        b, h, n, nt, nq_blks, nk_blks, eff_scale, float(mask_value),
        D=d, BLOCK_D=block_d, BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K,
        BASE_MODE=base_mode, HAS_RES=has_res, HAS_MASK=has_mask,
        num_warps=num_warps, num_stages=num_stages,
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


def verify_level1_gpu(device: torch.device) -> list[dict]:
    """Verify Triton u2_max, INT4, and u2_max+sparse_res against exact unpacked FP32/flash reference."""
    checks: list[dict] = []
    for n, n_valid in ((128, 112), (200, 185), (1024, 960)):
        g = torch.Generator(device="cpu").manual_seed(5400 + n)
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
        centroids = make_realistic_chain_centroids(n, seed=5410 + n)
        active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=12.0, tile_size=TILE_SIZE)
        sparse_gpu, _, _ = gather_and_stage_sparse_residual(host_res, active_idx, device=device)

        for name, base_obj, sp_obj in (
            ("u2_max", pb_u2, None),
            ("int4", pb_i4, None),
            ("u2_max_plus_sparse3d", pb_u2, sparse_gpu),
        ):
            dense_ref_bias = (
                unpack_u2_max_1x32(base_obj) if isinstance(base_obj, PackedU2MaxBias) else unpack_int4_1x32(base_obj)
            )
            if sp_obj is not None:
                dense_ref_bias = dense_ref_bias + unpack_sparse_residual_reference(sp_obj, n)
            out_ref = reference_attention(
                q, k, v, bias=dense_ref_bias[None].expand(b, h, n, n),
                key_mask=key_mask, mask_mode="additive",
            )
            out_tri = decdec_diffusion_attention(q, k, v, base_obj, sparse_res=sp_obj, key_mask=key_mask, backend="triton")
            torch.cuda.synchronize(device)
            diff = (out_tri.float()[:, :, :n_valid] - out_ref.float()[:, :, :n_valid]).abs()
            rel = float(diff.norm().item() / out_ref.float()[:, :, :n_valid].norm().clamp_min(1e-12).item())
            mx = float(diff.max().item())
            passed = bool(torch.isfinite(out_tri).all() and rel < 0.015 and mx < 0.05)
            checks.append({"n": n, "n_valid": n_valid, "variant": name, "rel_l2": round(rel, 6), "max_abs": round(mx, 6), "pass": passed})
            if not passed:
                raise RuntimeError(f"Level-1 check FAILED for n={n} {name}: rel={rel} max={mx}")
    return checks


def bench_diffusion_kernels(
    sizes: list[int],
    *,
    device: torch.device,
    repeats: int,
    num_samples: int = 5,
    num_head: int = 16,
    head_dim: int = 48,
    r_cut: float = 12.0,
) -> list[dict]:
    """Paired alternating benchmark of BF16 resident/HostStack vs fused Triton INT4 & u2_max+3D DecDEC."""
    rows: list[dict] = []
    for n in sizes:
        g = torch.Generator(device="cpu").manual_seed(5450 + n)
        q = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        k = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        v = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        key_mask = torch.ones((num_samples, n), device=device, dtype=torch.bool)
        bias_bf16 = (torch.randn((num_head, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)

        pb_u2 = pack_u2_max_1x32(bias_bf16)
        pb_i4 = pack_int4_1x32(bias_bf16)
        nt = math.ceil(n / TILE_SIZE)
        n_tiles = nt * nt
        centroids = make_realistic_chain_centroids(n, seed=5460 + n)
        active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=TILE_SIZE)
        active_frac = float(active_idx.numel()) / max(1, n_tiles)

        # Host packed 4-bit residual tiles + reusable pinned/GPU staging buffers
        host_res = PackedSparseResidualHost(
            codes=torch.randint(0, 255, (n_tiles, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8),
            scales=torch.ones((n_tiles, num_head, TILE_SIZE), dtype=torch.float16) * 0.05,
            nt=nt,
            n=n,
        )
        k_act = max(int(active_idx.numel()), 1)
        nq_b = math.ceil(n / BLOCK_Q)
        nk_b = math.ceil(n / BLOCK_K)
        pin_codes = torch.empty((k_act, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, pin_memory=True)
        pin_scales = torch.empty((k_act, num_head, TILE_SIZE), dtype=torch.float16, pin_memory=True)
        pin_slot = torch.empty((nt, nt), dtype=torch.int32, pin_memory=True)
        pin_blk = torch.empty((nq_b, nk_b), dtype=torch.uint8, pin_memory=True)
        gpu_codes = torch.empty((k_act, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, device=device)
        gpu_scales = torch.empty((k_act, num_head, TILE_SIZE), dtype=torch.float16, device=device)
        gpu_slot = torch.empty((nt, nt), dtype=torch.int32, device=device)
        gpu_blk = torch.empty((nq_b, nk_b), dtype=torch.uint8, device=device)
        dense_pin = torch.empty((num_head, n, n), dtype=torch.bfloat16, pin_memory=True)
        dense_pin.copy_(bias_bf16.cpu())
        dense_stage = torch.empty_like(bias_bf16)

        # Warm up every variant once before timed rounds (gpu-ab-kernel-timing)
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton")
        _ = flash_attention(q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton", batch_group=num_samples)
        dense_stage.copy_(dense_pin, non_blocking=False)
        _ = flash_attention(q, k, v, bias=dense_stage[None].expand(num_samples, num_head, n, n), key_mask=key_mask, mask_mode="additive", backend="triton")
        _ = decdec_diffusion_attention(q, k, v, pb_i4, key_mask=key_mask, backend="triton")
        _ = decdec_diffusion_attention(q, k, v, pb_u2, key_mask=key_mask, backend="triton")
        sp_warm, _, _ = gather_and_stage_sparse_residual(
            host_res, active_idx, device=device,
            pinned_codes=pin_codes, pinned_scales=pin_scales, pinned_slot=pin_slot, pinned_blk=pin_blk,
            gpu_codes=gpu_codes, gpu_scales=gpu_scales, gpu_slot=gpu_slot, gpu_blk=gpu_blk,
        )
        _ = decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp_warm, key_mask=key_mask, backend="triton")
        torch.cuda.synchronize(device)

        # Time 3D index once per step (shared over 24 blocks)
        idx_samples: list[float] = []
        for _ in range(repeats):
            t0 = time.perf_counter()
            _ = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=TILE_SIZE)
            idx_samples.append((time.perf_counter() - t0) * 1000.0)
        idx_per_blk_ms = statistics.median(idx_samples) / 24.0

        timings: dict[str, list[float]] = {
            "bf16_resident": [],
            "bf16_resident_grouped": [],
            "bf16_hoststack": [],
            "int4_resident": [],
            "u2max_high_sigma": [],
            "u2max_decdec_kernel_only": [],
            "u2max_decdec_e2e_low_sigma": [],
        }
        variants = list(timings.keys())

        for r in range(repeats):
            order = variants if (r % 2 == 0) else list(reversed(variants))
            for name in order:
                torch.cuda.synchronize(device)
                t0 = time.perf_counter()
                if name == "bf16_resident":
                    _ = flash_attention(
                        q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n),
                        key_mask=key_mask, mask_mode="additive", backend="triton",
                    )
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "bf16_resident_grouped":
                    _ = flash_attention(
                        q, k, v, bias=bias_bf16[None].expand(num_samples, num_head, n, n),
                        key_mask=key_mask, mask_mode="additive", backend="triton", batch_group=num_samples,
                    )
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "bf16_hoststack":
                    dense_stage.copy_(dense_pin, non_blocking=True)
                    _ = flash_attention(
                        q, k, v, bias=dense_stage[None].expand(num_samples, num_head, n, n),
                        key_mask=key_mask, mask_mode="additive", backend="triton",
                    )
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "int4_resident":
                    _ = decdec_diffusion_attention(q, k, v, pb_i4, key_mask=key_mask, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "u2max_high_sigma":
                    _ = decdec_diffusion_attention(q, k, v, pb_u2, key_mask=key_mask, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "u2max_decdec_kernel_only":
                    _ = decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp_warm, key_mask=key_mask, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0)
                elif name == "u2max_decdec_e2e_low_sigma":
                    sp, _, _ = gather_and_stage_sparse_residual(
                        host_res, active_idx, device=device,
                        pinned_codes=pin_codes, pinned_scales=pin_scales, pinned_slot=pin_slot, pinned_blk=pin_blk,
                        gpu_codes=gpu_codes, gpu_scales=gpu_scales, gpu_slot=gpu_slot, gpu_blk=gpu_blk,
                    )
                    _ = decdec_diffusion_attention(q, k, v, pb_u2, sparse_res=sp, key_mask=key_mask, backend="triton")
                    torch.cuda.synchronize(device)
                    timings[name].append((time.perf_counter() - t0) * 1000.0 + idx_per_blk_ms)

        st = {k_name: _stats_ms(v_list) for k_name, v_list in timings.items()}
        # 200-step x 24-block recomputed Diffusion attention time (132 high-sigma + 68 low-sigma steps)
        t_host_200 = 200.0 * 24.0 * st["bf16_hoststack"]["median_ms"] / 1000.0
        t_res_200 = 200.0 * 24.0 * st["bf16_resident"]["median_ms"] / 1000.0
        t_i4_200 = 200.0 * 24.0 * st["int4_resident"]["median_ms"] / 1000.0
        t_decdec_200 = (
            132.0 * 24.0 * st["u2max_high_sigma"]["median_ms"]
            + 68.0 * 24.0 * st["u2max_decdec_e2e_low_sigma"]["median_ms"]
        ) / 1000.0

        # Exact 24-block GPU memory footprint (GiB)
        mem_bf16_24 = round(24.0 * bias_bf16.nbytes / GIB, 3)
        mem_int4_24 = round(24.0 * pb_i4.nbytes / GIB, 3)
        mem_u2_24 = round((24.0 * pb_u2.nbytes + sp_warm.nbytes) / GIB, 3)

        rows.append(
            {
                "n": n,
                "num_samples": num_samples,
                "num_head": num_head,
                "head_dim": head_dim,
                "active_tile_frac": round(active_frac, 4),
                "active_tiles": int(active_idx.numel()),
                "total_tiles": n_tiles,
                "gpu_24blk_gib": {
                    "bf16_resident": mem_bf16_24,
                    "int4_resident": mem_int4_24,
                    "u2max_plus_1slab": mem_u2_24,
                    "compression_int4_vs_bf16": round(mem_bf16_24 / max(mem_int4_24, 1e-9), 2),
                    "compression_u2max_vs_bf16": round(mem_bf16_24 / max(mem_u2_24, 1e-9), 2),
                },
                "per_block_ms": st,
                "recomputed_200step_24blk_s": {
                    "bf16_hoststack_s": round(t_host_200, 2),
                    "bf16_resident_s": round(t_res_200, 2),
                    "int4_resident_s": round(t_i4_200, 2),
                    "u2max_decdec_s": round(t_decdec_200, 2),
                    "int4_vs_hoststack_x": round(t_host_200 / max(t_i4_200, 1e-9), 2),
                    "u2max_decdec_vs_hoststack_x": round(t_host_200 / max(t_decdec_200, 1e-9), 2),
                    "int4_vs_bf16_resident_x": round(t_res_200 / max(t_i4_200, 1e-9), 2),
                    "u2max_decdec_vs_bf16_resident_x": round(t_res_200 / max(t_decdec_200, 1e-9), 2),
                },
            }
        )
        del q, k, v, key_mask, bias_bf16, pb_u2, pb_i4, host_res, pin_codes, pin_scales, pin_slot, pin_blk, gpu_codes, gpu_scales, gpu_slot, gpu_blk, dense_pin, dense_stage, sp_warm
        torch.cuda.empty_cache()
    return rows


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("bench", "dry-run"), default="bench")
    ap.add_argument("--sizes", type=str, default="2048,4096,8192")
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    sizes = [int(x.strip()) for x in args.sizes.split(",") if x.strip()]

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(5400)
        b, h, n, d = 2, 4, 64, 48
        q = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        k = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        v = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        bias = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.0
        pb_u2 = pack_u2_max_1x32(bias)
        pb_i4 = pack_int4_1x32(bias)
        o_u2 = decdec_diffusion_attention(q, k, v, pb_u2, backend="torch")
        o_i4 = decdec_diffusion_attention(q, k, v, pb_i4, backend="torch")
        payload = {
            "gate": "gate54_decdec_diff_attn",
            "mode": "dry-run",
            "commit": commit,
            "u2max_bytes": pb_u2.nbytes,
            "int4_bytes": pb_i4.nbytes,
            "bf16_bytes": bias.nbytes,
            "finite": bool(torch.isfinite(o_u2).all() and torch.isfinite(o_i4).all()),
        }
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 54 dry-run] ok u2={pb_u2.nbytes}B i4={pb_i4.nbytes}B bf16={bias.nbytes}B")
        return 0

    device = torch.device("cuda")
    thr_info = configure_and_verify_cpu_threads(args.threads)
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()

    print(f"[Gate 54] running Level-1 Triton verification on {gpu_info.get('gpu_name')} ...", flush=True)
    l1_checks = verify_level1_gpu(device)
    for c in l1_checks:
        print(f"  L1 n={c['n']:4d} {c['variant']:22s} rel={c['rel_l2']:.6f} max={c['max_abs']:.6f} pass={c['pass']}", flush=True)

    print(f"\n[Gate 54] running paired Level-4 Diffusion attention timing for N={sizes} (repeats={args.repeats}) ...", flush=True)
    bench_rows = bench_diffusion_kernels(sizes, device=device, repeats=args.repeats)

    payload = {
        "gate": "gate54_decdec_diff_attn",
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
        g24 = r["gpu_24blk_gib"]
        print(
            f"\n  N={r['n']:5d} (active={r['active_tile_frac']*100:.1f}%, 24blk VRAM: BF16={g24['bf16_resident']}G INT4={g24['int4_resident']}G u2+slab={g24['u2max_plus_1slab']}G)\n"
            f"    1-blk ms: bf16_res={pm['bf16_resident']['median_ms']:.2f} bf16_grp={pm['bf16_resident_grouped']['median_ms']:.2f} "
            f"bf16_host={pm['bf16_hoststack']['median_ms']:.2f} "
            f"int4={pm['int4_resident']['median_ms']:.2f} u2_hi={pm['u2max_high_sigma']['median_ms']:.2f} "
            f"u2_kern={pm['u2max_decdec_kernel_only']['median_ms']:.2f} u2_e2e_lo={pm['u2max_decdec_e2e_low_sigma']['median_ms']:.2f}\n"
            f"    200st s : host={s200['bf16_hoststack_s']}s res={s200['bf16_resident_s']}s "
            f"int4={s200['int4_resident_s']}s ({s200['int4_vs_hoststack_x']}x vs host, {s200['int4_vs_bf16_resident_x']}x vs res) "
            f"decdec={s200['u2max_decdec_s']}s ({s200['u2max_decdec_vs_hoststack_x']}x vs host, {s200['u2max_decdec_vs_bf16_resident_x']}x vs res)",
            flush=True,
        )

    print(f"\n=== Gate 54 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
