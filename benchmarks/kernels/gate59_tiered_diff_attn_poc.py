"""Gate 59-A2: Level-4 Zero-Divergence Per-Head Tiered Diffusion Attention PoC (D3a).

Evaluates per-head 3-tier precision & sparse 3D-contact residual streaming for AlphaFold 3's
Diffusion TokenTransformer (S=5, H=16, D=48, 24 blocks) with zero edits to ``src/``:
  - Tier 2 (INT4 1x32, 4.5 bpe, 0% PCIe)      : 58/384 hottest heads (static GPU-resident).
  - Tier 1 (u2_max + 3D r12 INT4, 3.0 bpe)    : 57/384 next-hottest heads (sparse 3D H2D at t_hat<=16 A).
  - Tier 0 (u2_max-only, 3.0 bpe, 0% PCIe)    : 269/384 quiet heads (0% PCIe).

Compares two zero-intra-warp-divergence dispatch architectures head-to-head:
  1. ``poc_tiered_unified_cta``   : Standalone Triton kernel (grid = H * NQ_BLKS * RBLKS) reading
     CTA-uniform ``HEAD_TIER[h]`` and ``HEAD_SLOT[h]`` inside 1 kernel launch per block.
  2. ``poc_tiered_sliced_dispatch``: Dispatches contiguous pre-permuted head slices directly to
     existing specialized ``src/kernels/packed_bias_attention.py`` (1-3 launches at low noise,
     1-2 launches at high noise).

Verification & timing protocol:
  - Level-1 accuracy (N=128, 200, 1024; modal block 4 INT4 + 3 u2+3D + 9 u2) vs FP32
    ``reference_attention`` (rel_L2 <= 0.004), 5-repeat identical-call CUDA bit-identity, and
    deliberately permuted-head positive-failure stand-in (must fail with rel_L2 > 0.05).
  - Level-4 single-block modal timing & 24-block full-step pipelined timing (N=2048, 4096, 8192;
    9 warm alternating rounds, reversed order per round, 1 untimed warm-up; tagged
    ``input_source="generated_chain_poc"``).
  - D3a real L1 cached-input cell (``--real-l1``, N=1,872 / bucket 2,048, modal block b=12,
    t_hat <= 2 A real Q/K/V and 3D centroids; tagged ``input_source="real_L1_cached"``).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate59_diff_heads_probe import (  # noqa: E402
    DEFAULT_CAL_JSON,
    NUM_BLOCKS,
    NUM_HEADS,
    TIER_INT4,
    TIER_U2_3D,
    TIER_U2_ONLY,
    TOTAL_SLICES,
    atomic_write_json,
    build_head_tier_masks,
    load_7nu0_head_calibration,
)
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (  # noqa: E402
    configure_and_verify_cpu_threads,
    cpu_3d_contact_tile_indices,
    make_realistic_chain_centroids,
    read_cpu_info,
    read_gpu_hw_state,
)
from benchmarks.kernels.gate54_decdec_diff_attn import build_sparse_residual_tables_cpu  # noqa: E402
from src.kernels import constants  # noqa: E402
from src.kernels.flash_attention import flash_attention, reference_attention  # noqa: E402
from src.kernels.packed_bias_attention import (  # noqa: E402
    PackedBlockBias,
    PackedInt4Bias,
    PackedU2MaxBias,
    SparseResidualTiles,
    pack_int4_bias,
    pack_u2max_and_residuals,
    packed_bias_attention,
    unpack_int4_bias,
    unpack_u2max_bias,
)

try:
    import triton
    import triton.language as tl

    _HAS_TRITON = True
except ImportError:
    _HAS_TRITON = False

GIB = float(2**30)
TILE_SIZE = constants.PACKED_BIAS_TILE  # 16
BLOCK_Q = constants.PACKED_BIAS_BLOCK_Q  # 64
BLOCK_K = constants.PACKED_BIAS_BLOCK_K  # 64
R_CUT = 12.0
MODAL_BLOCK_IDX = 12
HIGH_NOISE_STEPS = 132
LOW_NOISE_STEPS = 68

# Non-identity modal head-tier layout (4 INT4 + 3 u2+3D + 9 u2) when no cal JSON is supplied.
FALLBACK_MODAL_TIERS: tuple[int, ...] = (0, 2, 0, 1, 2, 0, 0, 1, 0, 2, 0, 0, 1, 0, 2, 0)


# ------------------------------------------------------------------ Hardware & Queue Provenance


def read_card_hw_state() -> dict:
    """Query live SM clock, power, PCIe link, and throttle reasons via ``nvidia-smi --id=$SF_CARD_BUS``."""
    base = read_gpu_hw_state()
    if not torch.cuda.is_available():
        return base
    bus = os.environ.get("SF_CARD_BUS")
    id_args = [f"--id={bus}"] if bus else []
    query_attempts = (
        "pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,clocks.sm,clocks.max.sm,power.draw,power.limit,clocks_event_reasons.active",
        "pci.bus_id,name,pcie.link.gen.current,pcie.link.gen.max,"
        "pcie.link.width.current,clocks.sm,clocks.max.sm,power.draw,power.limit,clocks_throttle_reasons.active",
    )
    for fields in query_attempts:
        try:
            res = subprocess.run(
                ["nvidia-smi", *id_args, f"--query-gpu={fields}", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=True,
                timeout=10,
            )
            rows = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
            base["card_query_fields"] = fields
            base["card_query_rows"] = rows
            base["card_id_arg"] = bus
            return base
        except Exception as exc:
            base["card_query_error"] = str(exc)
    return base


def snapshot_node_queue(node_name: str | None = None) -> dict:
    """Read-only ``squeue -a -h -w <node>`` snapshot to verify no overlapping job of ours on timed node."""
    node = node_name or os.environ.get("SLURMD_NODENAME")
    user = os.environ.get("USER")
    my_job = os.environ.get("SLURM_JOB_ID")
    if not node or shutil.which("squeue") is None:
        return {"node": node, "available": False, "rows": [], "overlapping_user_jobs": []}
    try:
        res = subprocess.run(
            ["squeue", "-a", "-h", "-w", node, "-o", "%i|%u|%t|%j"],
            capture_output=True,
            text=True,
            check=True,
            timeout=10,
        )
        rows = [ln.strip() for ln in res.stdout.splitlines() if ln.strip()]
        overlaps: list[str] = []
        for row in rows:
            parts = row.split("|")
            if len(parts) < 3:
                continue
            jid, juser, jstate = parts[0].strip(), parts[1].strip(), parts[2].strip()
            if user and juser == user and jstate == "R" and my_job and jid != my_job:
                overlaps.append(row)
        return {
            "node": node,
            "available": True,
            "rows": rows,
            "overlapping_user_jobs": overlaps,
        }
    except Exception as exc:
        return {"node": node, "available": False, "error": str(exc), "rows": [], "overlapping_user_jobs": []}


def _stats_ms(samples: list[float], *, label: str) -> dict:
    if not samples:
        raise RuntimeError(f"STOP RULE #4: empty timing samples for {label}")
    med = statistics.median(samples)
    if (not math.isfinite(med)) or med <= 0.0:
        raise RuntimeError(f"STOP RULE #4: non-positive/non-finite median_ms={med} for {label}")
    lo, hi = min(samples), max(samples)
    return {
        "median_ms": round(med, 3),
        "min_ms": round(lo, 3),
        "max_ms": round(hi, 3),
        "spread_pct": round(100.0 * (hi - lo) / max(med, 1e-9), 2),
        "repeats": len(samples),
        "drop_first_median_ms": round(statistics.median(samples[1:]), 3) if len(samples) >= 3 else round(med, 3),
    }


def _resolve_cpu_threads(requested: int | None) -> int | None:
    if requested is not None:
        return int(requested)
    omp = os.environ.get("OMP_NUM_THREADS")
    if omp and omp.isdigit() and int(omp) >= 1:
        return int(omp)
    return None


# ------------------------------------------------------------------ Head-Permutation Tiered Packing


@dataclass(frozen=True)
class TieredPackedBlock:
    """Per-head tiered packed bias container in static pre-permuted contiguous head order.

    Permuted head layout (zero runtime copy when applied at static weight-bind time):
      - ``[0 : h_int4]``                 -> Tier 2: ``INT4 (1x32)`` base, 0% PCIe
      - ``[h_int4 : h_int4 + h_3d]``     -> Tier 1: ``u2_max (1x32)`` base + sparse 3D INT4 host residual
      - ``[h_int4 + h_3d : h_total]``    -> Tier 0: ``u2_max (1x32)`` base only, 0% PCIe

    Invariant: Tier-1 heads occupy indices ``0 .. h_3d - 1`` in BOTH ``u2_base`` and ``host_res_*``,
    so a single ``head_slot[h]`` indexes both ``u2_base`` and ``sparse_res_3d`` inside unified CTA dispatch.
    """

    h_total: int
    n: int
    nt: int
    h_int4: int
    h_3d: int
    h_u2_only: int
    perm: tuple[int, ...]
    inv_perm: tuple[int, ...]
    perm_tiers: tuple[int, ...]
    head_tier_t: torch.Tensor  # [H] int32 on device
    head_slot_t: torch.Tensor  # [H] int32 on device
    int4_base: PackedInt4Bias | None
    u2_base: PackedU2MaxBias | None
    u2_3d_sub: PackedU2MaxBias | None
    u2_only_sub: PackedU2MaxBias | None
    host_res_codes: torch.Tensor | None  # [NT*NT, h_3d, 16, 8] uint8 on CPU
    host_res_scales: torch.Tensor | None  # [NT*NT, h_3d, 16] float16 on CPU

    @property
    def gpu_base_nbytes(self) -> int:
        nbytes = 0
        if self.int4_base is not None:
            nbytes += self.int4_base.nbytes
        if self.u2_base is not None:
            nbytes += self.u2_base.nbytes
        return nbytes

    @property
    def host_res_nbytes(self) -> int:
        if self.host_res_codes is None or self.host_res_scales is None:
            return 0
        return int(self.host_res_codes.nbytes + self.host_res_scales.nbytes)


def compute_head_tier_permutation(head_tiers: Sequence[int]) -> tuple[list[int], list[int], int, int, int]:
    """Compute contiguous tier permutation ``[INT4 | u2+3D | u2_only]`` and its exact inverse."""
    h_total = len(head_tiers)
    if h_total < 1:
        raise ValueError("head_tiers must be non-empty")
    i4_idx: list[int] = []
    u2_3d_idx: list[int] = []
    u2_only_idx: list[int] = []
    for h, t in enumerate(head_tiers):
        ti = int(t)
        if ti == TIER_INT4:
            i4_idx.append(h)
        elif ti == TIER_U2_3D:
            u2_3d_idx.append(h)
        elif ti == TIER_U2_ONLY:
            u2_only_idx.append(h)
        else:
            raise ValueError(f"unsupported tier {t!r} at head {h}; expected 0, 1, or 2")
    perm = i4_idx + u2_3d_idx + u2_only_idx
    inv_perm = [0] * h_total
    for new_h, old_h in enumerate(perm):
        inv_perm[old_h] = new_h
    return perm, inv_perm, len(i4_idx), len(u2_3d_idx), len(u2_only_idx)


def _make_u2_subview(u2_base: PackedU2MaxBias, start: int, stop: int) -> PackedU2MaxBias:
    return PackedU2MaxBias(
        codes=u2_base.codes[start:stop],
        hi=u2_base.hi[start:stop],
        step=u2_base.step[start:stop],
        n=u2_base.n,
    )


def pack_tiered_block_heads(
    bias: torch.Tensor,
    head_tiers: Sequence[int],
    *,
    valid_k: torch.Tensor | None = None,
    backend: str = "torch",
) -> TieredPackedBlock:
    """Pack one ``[H, N, N]`` block into contiguous ``[INT4 | u2+3D | u2_only]`` tiered storage + inverse map."""
    if bias.ndim != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"expected [H, N, N] bias, got {tuple(bias.shape)}")
    h_total, n, _ = bias.shape
    if len(head_tiers) != h_total:
        raise ValueError(f"head_tiers len {len(head_tiers)} != H={h_total}")

    perm, inv_perm, h_int4, h_3d, h_u2_only = compute_head_tier_permutation(head_tiers)
    perm_tiers = [TIER_INT4] * h_int4 + [TIER_U2_3D] * h_3d + [TIER_U2_ONLY] * h_u2_only
    head_slots = list(range(h_int4)) + list(range(h_3d + h_u2_only))
    dev = bias.device
    nt = math.ceil(n / TILE_SIZE)

    int4_base: PackedInt4Bias | None = None
    if h_int4 > 0:
        idx_i4 = torch.tensor(perm[:h_int4], device=dev, dtype=torch.long)
        int4_base = pack_int4_bias(bias.index_select(0, idx_i4).contiguous(), valid_k=valid_k, backend=backend)

    u2_base: PackedU2MaxBias | None = None
    u2_3d_sub: PackedU2MaxBias | None = None
    u2_only_sub: PackedU2MaxBias | None = None
    host_res_codes: torch.Tensor | None = None
    host_res_scales: torch.Tensor | None = None

    h_u2_total = h_3d + h_u2_only
    if h_u2_total > 0:
        idx_u2 = torch.tensor(perm[h_int4:], device=dev, dtype=torch.long)
        u2_bias_in = bias.index_select(0, idx_u2).contiguous()
        u2_base, res_codes_all, res_scales_all = pack_u2max_and_residuals(
            u2_bias_in, valid_k=valid_k, backend=backend
        )
        if h_3d > 0:
            u2_3d_sub = _make_u2_subview(u2_base, 0, h_3d)
            host_res_codes = res_codes_all[:, :h_3d].contiguous().to(device="cpu")
            host_res_scales = res_scales_all[:, :h_3d].contiguous().to(device="cpu")
        if h_u2_only > 0:
            u2_only_sub = _make_u2_subview(u2_base, h_3d, h_u2_total)
        del res_codes_all, res_scales_all

    return TieredPackedBlock(
        h_total=h_total,
        n=n,
        nt=nt,
        h_int4=h_int4,
        h_3d=h_3d,
        h_u2_only=h_u2_only,
        perm=tuple(perm),
        inv_perm=tuple(inv_perm),
        perm_tiers=tuple(perm_tiers),
        head_tier_t=torch.tensor(perm_tiers, device=dev, dtype=torch.int32),
        head_slot_t=torch.tensor(head_slots, device=dev, dtype=torch.int32),
        int4_base=int4_base,
        u2_base=u2_base,
        u2_3d_sub=u2_3d_sub,
        u2_only_sub=u2_only_sub,
        host_res_codes=host_res_codes,
        host_res_scales=host_res_scales,
    )


def unpack_tiered_block_bias(
    blk: TieredPackedBlock,
    sparse_res_3d: SparseResidualTiles | None = None,
) -> torch.Tensor:
    """Reference FP32 unpack of :class:`TieredPackedBlock` in permuted head order ``[H, N, N]``."""
    parts: list[torch.Tensor] = []
    if blk.int4_base is not None:
        parts.append(unpack_int4_bias(blk.int4_base))
    if blk.u2_3d_sub is not None:
        sp = sparse_res_3d if (sparse_res_3d is not None and sparse_res_3d.k_active > 0) else None
        parts.append(unpack_u2max_bias(blk.u2_3d_sub, sp))
    if blk.u2_only_sub is not None:
        parts.append(unpack_u2max_bias(blk.u2_only_sub, None))
    return torch.cat(parts, dim=0).contiguous()


def stage_sparse_residual_for_block(
    host_codes: torch.Tensor,
    host_scales: torch.Tensor,
    active_idx: torch.Tensor,
    *,
    nt: int,
    n: int,
    device: torch.device,
) -> SparseResidualTiles:
    """Gather active ``16x16`` residual tiles for ``h_3d`` heads and stage :class:`SparseResidualTiles` on ``device``."""
    k_act = int(active_idx.numel())
    h_3d = int(host_codes.shape[1])
    slot_cpu, blk_cpu = build_sparse_residual_tables_cpu(active_idx, nt=nt, n=n, block_q=BLOCK_Q, block_k=BLOCK_K)
    if k_act > 0:
        c_sel = torch.index_select(host_codes, 0, active_idx).to(device=device, non_blocking=False).contiguous()
        s_sel = torch.index_select(host_scales, 0, active_idx).to(device=device, non_blocking=False).contiguous()
    else:
        c_sel = torch.zeros((1, h_3d, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, device=device)
        s_sel = torch.zeros((1, h_3d, TILE_SIZE), dtype=torch.float16, device=device)
    return SparseResidualTiles(
        codes=c_sel,
        scales=s_sel,
        slot_map=slot_cpu.to(device=device),
        blk_has_res=blk_cpu.to(device=device),
        k_active=k_act,
        nt=nt,
    )


# ------------------------------------------------------------------ Standalone Unified CTA Triton Kernel


if _HAS_TRITON:
    _LOG2_E = tl.constexpr(constants.LOG2_E)
    _INT4_BIAS = tl.constexpr(float(constants.PACKED_BIAS_INT4_BIAS))

    @triton.jit
    def _tiered_unpack_base_l2(
        BASE_CODES, BASE_P0, BASE_P1,
        h_slot, start,
        offs_q64, q_valid,
        sbc_h, sbc_q, sbs_h, sbs_q,
        N,
        BASE_MODE: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """Unpack ``[64, 64]`` log2 bias tile for one head slot (``BASE_MODE=0`` u2_max, ``1`` INT4)."""
        bc_base = BASE_CODES + h_slot * sbc_h
        bp0_base = BASE_P0 + h_slot * sbs_h
        bp1_base = BASE_P1 + h_slot * sbs_h
        grp0 = start >> 5
        has_g1 = ((start + 32) < N) | EVEN_K

        if BASE_MODE == 0:
            offs_b = (start >> 2) + tl.arange(0, 16)
            b_valid = ((offs_b << 2) < N) | EVEN_K
            packed = tl.load(
                bc_base + offs_q64[:, None] * sbc_q + offs_b.to(tl.int64)[None, :],
                mask=q_valid[:, None] & b_valid[None, :],
                other=0,
            )
            hi0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            hi1 = (
                tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32)
                * _LOG2_E
            )
            st0 = tl.load(bp1_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            st1 = (
                tl.load(bp1_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32)
                * _LOG2_E
            )
            in_g0 = (tl.arange(0, 16) < 8)[None, :]
            hi = tl.where(in_g0, hi0[:, None], hi1[:, None])
            st = tl.where(in_g0, st0[:, None], st1[:, None])
            pi = packed.to(tl.int32)
            b0 = hi - (pi & 3).to(tl.float32) * st
            b1 = hi - ((pi >> 2) & 3).to(tl.float32) * st
            b2 = hi - ((pi >> 4) & 3).to(tl.float32) * st
            b3 = hi - ((pi >> 6) & 3).to(tl.float32) * st
            return tl.interleave(tl.interleave(b0, b2), tl.interleave(b1, b3))
        else:
            offs_b = (start >> 1) + tl.arange(0, 32)
            b_valid = ((offs_b << 1) < N) | EVEN_K
            packed = tl.load(
                bc_base + offs_q64[:, None] * sbc_q + offs_b.to(tl.int64)[None, :],
                mask=q_valid[:, None] & b_valid[None, :],
                other=0,
            )
            sc0 = tl.load(bp0_base + offs_q64 * sbs_q + grp0, mask=q_valid, other=0.0).to(tl.float32) * _LOG2_E
            sc1 = (
                tl.load(bp0_base + offs_q64 * sbs_q + grp0 + 1, mask=q_valid & has_g1, other=0.0).to(tl.float32)
                * _LOG2_E
            )
            in_g0 = (tl.arange(0, 32) < 16)[None, :]
            sc = tl.where(in_g0, sc0[:, None], sc1[:, None])
            pi = packed.to(tl.int32)
            b0 = ((pi & 15).to(tl.float32) - _INT4_BIAS) * sc
            b1 = (((pi >> 4) & 15).to(tl.float32) - _INT4_BIAS) * sc
            return tl.interleave(b0, b1)

    @triton.jit
    def _tiered_add_sparse_res_l2(
        bias_l2,
        RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
        h_res_slot, pid_q, k_blk_idx, start,
        offs_q, q_valid,
        srs_s, srs_h, srsc_s, srsc_h,
        N, NT, NK_BLKS,
        EVEN_K: tl.constexpr,
    ):
        """Add sparse ``16x16`` INT4 residual log2 logits into ``bias_l2 [64, 64]`` for ``h_res_slot``."""
        blk_flag = tl.load(BLK_HAS_RES + pid_q.to(tl.int64) * NK_BLKS + k_blk_idx)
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
                RES_CODES + safe_slot * srs_s + h_res_slot * srs_h + rq[:, None] * 8 + rk_byte[None, :],
                mask=has_slot,
                other=0,
            ).to(tl.int32)
            rsc = (
                tl.load(
                    RES_SCALES + safe_slot * srsc_s + h_res_slot * srsc_h + rq[:, None],
                    mask=has_slot,
                    other=0.0,
                ).to(tl.float32)
                * _LOG2_E
            )
            rsc = tl.where(has_slot, rsc, 0.0)
            r0 = ((rp & 15).to(tl.float32) - _INT4_BIAS) * rsc
            r1 = (((rp >> 4) & 15).to(tl.float32) - _INT4_BIAS) * rsc
            bias_l2 = bias_l2 + tl.interleave(r0, r1)
        return bias_l2

    @triton.jit(do_not_specialize=["B", "RBLKS"])
    def _tiered_bias_fwd(
        Q, K, V, MASK, OUT,
        HEAD_TIER, HEAD_SLOT,
        I4_CODES, I4_SCALE,
        U2_CODES, U2_HI, U2_STEP,
        RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        smb, smk,
        sob, soh, sot, sod,
        si4c_h, si4c_q, si4s_h, si4s_q,
        su2c_h, su2c_q, su2s_h, su2s_q,
        srs_s, srs_h, srsc_s, srsc_h,
        B, H, N, NT, NQ_BLKS, NK_BLKS, RBLKS, scale, mask_value,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_RES: tl.constexpr,
        HAS_MASK: tl.constexpr,
        IEEE: tl.constexpr,
        EVEN_K: tl.constexpr,
    ):
        """Zero-divergence CTA-uniform tiered FlashAttention dispatching INT4 / u2+3D / u2-only in 1 launch."""
        pid = tl.program_id(0)
        per_head = NQ_BLKS * RBLKS
        h_i32 = pid // per_head
        rem = pid - h_i32 * per_head
        pid_q = rem // RBLKS
        b0_i32 = rem - pid_q * RBLKS
        h = h_i32.to(tl.int64)
        b0 = b0_i32.to(tl.int64)

        # CTA-uniform scalar loads: every thread and warp in this CTA owns the same head h.
        tier = tl.load(HEAD_TIER + h)
        h_slot = tl.load(HEAD_SLOT + h).to(tl.int64)

        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q)
        offs_q64 = offs_q.to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D)
        q_valid = offs_q < N
        d_valid = (offs_d < D) | (D == BLOCK_D)
        qd_mask = q_valid[:, None] & d_valid[None, :]

        q0 = tl.load(
            Q + b0 * sqb + h * sqh + offs_q64[:, None] * sqt + offs_d[None, :] * sqd,
            mask=qd_mask,
            other=0.0,
        )
        m0 = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l0 = tl.zeros([BLOCK_Q], tl.float32)
        acc0 = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        qk_scale = scale * _LOG2_E
        add_mask = mask_value * _LOG2_E

        # Single K-loop keeps shared memory identical to _packed_bias_fwd (<= 101,376 B even in FP32).
        for k_blk_idx in range(0, NK_BLKS):
            start = k_blk_idx * BLOCK_K
            offs_k = start + tl.arange(0, BLOCK_K)
            offs_k64 = offs_k.to(tl.int64)
            k_valid = (offs_k < N) | EVEN_K

            k = tl.load(
                K + b0 * skb + h * skh + offs_k64[:, None] * skt + offs_d[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if IEEE:
                s = tl.dot(q0, tl.trans(k), input_precision="ieee") * qk_scale
            else:
                s = tl.dot(q0, tl.trans(k)) * qk_scale

            if tier == 2:
                bias_l2 = _tiered_unpack_base_l2(
                    I4_CODES, I4_SCALE, I4_SCALE,
                    h_slot, start,
                    offs_q64, q_valid,
                    si4c_h, si4c_q, si4s_h, si4s_q,
                    N,
                    1, EVEN_K,
                )
            else:
                bias_l2 = _tiered_unpack_base_l2(
                    U2_CODES, U2_HI, U2_STEP,
                    h_slot, start,
                    offs_q64, q_valid,
                    su2c_h, su2c_q, su2s_h, su2s_q,
                    N,
                    0, EVEN_K,
                )
                if HAS_RES:
                    if tier == 1:
                        bias_l2 = _tiered_add_sparse_res_l2(
                            bias_l2,
                            RES_CODES, RES_SCALES, SLOT_MAP, BLK_HAS_RES,
                            h_slot, pid_q, k_blk_idx, start,
                            offs_q, q_valid,
                            srs_s, srs_h, srsc_s, srsc_h,
                            N, NT, NK_BLKS,
                            EVEN_K,
                        )
            s = s + bias_l2

            if HAS_MASK:
                keep = tl.load(MASK + b0 * smb + offs_k64 * smk, mask=k_valid, other=0) != 0
                s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
            if not EVEN_K:
                s = tl.where(k_valid[None, :], s, float("-inf"))
            m_new = tl.maximum(m0, tl.max(s, 1))
            p = tl.exp2(s - m_new[:, None])
            alpha = tl.exp2(m0 - m_new)
            l0 = l0 * alpha + tl.sum(p, 1)
            v = tl.load(
                V + b0 * svb + h * svh + offs_k64[:, None] * svt + offs_d[None, :] * svd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            if IEEE:
                pv = tl.dot(p.to(v.dtype), v, input_precision="ieee")
            else:
                pv = tl.dot(p.to(v.dtype), v)
            acc0 = acc0 * alpha[:, None] + pv
            m0 = m_new

        out0 = acc0 / l0[:, None]
        tl.store(
            OUT + b0 * sob + h * soh + offs_q64[:, None] * sot + offs_d[None, :] * sod,
            out0.to(OUT.dtype.element_ty),
            mask=qd_mask,
        )


# ------------------------------------------------------------------ Two Tiered Dispatch Wrappers


def tiered_bias_attention_unified(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blk: TieredPackedBlock,
    *,
    sparse_res_3d: SparseResidualTiles | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    allow_tf32: bool = False,
    backend: str = "triton",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch 1, 2, or 3 head tiers inside ONE CTA-uniform Triton launch per block (``poc_tiered_unified_cta``)."""
    b, h, n, d = q.shape
    if h != blk.h_total or n != blk.n:
        raise ValueError(f"q shape {tuple(q.shape)} incompatible with block (H={blk.h_total}, N={blk.n})")
    eff_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)

    if backend == "torch":
        dense = unpack_tiered_block_bias(blk, sparse_res_3d)
        res = reference_attention(
            q,
            k,
            v,
            bias=dense[None].expand(b, h, n, n),
            key_mask=key_mask,
            scale=eff_scale,
            mask_mode="additive",
            mask_value=mask_value,
        )
        return res if out is None else out.copy_(res)

    if backend != "triton":
        raise ValueError(f"backend must be 'torch' or 'triton', got {backend!r}")
    if not _HAS_TRITON or not q.is_cuda:
        raise RuntimeError("backend='triton' requires Triton and CUDA tensors (no silent fallback)")

    if out is None:
        out = torch.empty((b, h, n, d), device=q.device, dtype=q.dtype)

    block_d = max(constants.DOT_MIN_SIZE, 1 << (d - 1).bit_length())
    nq_blks = triton.cdiv(n, BLOCK_Q)
    nk_blks = triton.cdiv(n, BLOCK_K)
    rblks = b
    has_res = (sparse_res_3d is not None) and (sparse_res_3d.k_active > 0) and (blk.h_3d > 0)

    # Keep FP32 strictly at 1 stage so shared memory fits RTX_4090_SHARED_MEMORY (101,376 B).
    stages = constants.FP32_NUM_STAGES if q.dtype == torch.float32 else constants.FLASH_NUM_STAGES
    warps = constants.PACKED_BIAS_WARPS

    if blk.int4_base is not None:
        i4_codes = blk.int4_base.codes
        i4_scale = blk.int4_base.scale
        si4c_h, si4c_q = i4_codes.stride(0), i4_codes.stride(1)
        si4s_h, si4s_q = i4_scale.stride(0), i4_scale.stride(1)
    else:
        assert blk.u2_base is not None
        i4_codes = blk.u2_base.codes
        i4_scale = blk.u2_base.hi
        si4c_h = si4c_q = si4s_h = si4s_q = 0

    if blk.u2_base is not None:
        u2_codes = blk.u2_base.codes
        u2_hi = blk.u2_base.hi
        u2_step = blk.u2_base.step
        su2c_h, su2c_q = u2_codes.stride(0), u2_codes.stride(1)
        su2s_h, su2s_q = u2_hi.stride(0), u2_hi.stride(1)
    else:
        assert blk.int4_base is not None
        u2_codes = blk.int4_base.codes
        u2_hi = blk.int4_base.scale
        u2_step = blk.int4_base.scale
        su2c_h = su2c_q = su2s_h = su2s_q = 0

    if has_res:
        assert sparse_res_3d is not None
        r_codes = sparse_res_3d.codes
        r_scales = sparse_res_3d.scales
        slot_map = sparse_res_3d.slot_map
        blk_has = sparse_res_3d.blk_has_res
        nt = sparse_res_3d.nt
        srs_s, srs_h = r_codes.stride(0), r_codes.stride(1)
        srsc_s, srsc_h = r_scales.stride(0), r_scales.stride(1)
    else:
        r_codes = u2_codes
        r_scales = u2_hi
        slot_map = u2_codes
        blk_has = u2_codes
        nt = 1
        srs_s = srs_h = srsc_s = srsc_h = 0

    has_mask = key_mask is not None
    if has_mask:
        mask_arg = key_mask.to(torch.uint8) if key_mask.dtype == torch.bool else key_mask
        smb, smk = mask_arg.stride(0), mask_arg.stride(1)
    else:
        mask_arg = u2_codes
        smb, smk = 0, 0

    grid = (h * nq_blks * rblks,)
    _tiered_bias_fwd[grid](
        q, k, v, mask_arg, out,
        blk.head_tier_t, blk.head_slot_t,
        i4_codes, i4_scale,
        u2_codes, u2_hi, u2_step,
        r_codes, r_scales, slot_map, blk_has,
        *q.stride(),
        *k.stride(),
        *v.stride(),
        smb, smk,
        *out.stride(),
        si4c_h, si4c_q, si4s_h, si4s_q,
        su2c_h, su2c_q, su2s_h, su2s_q,
        srs_s, srs_h, srsc_s, srsc_h,
        b, h, n, nt, nq_blks, nk_blks, rblks, eff_scale, float(mask_value),
        D=d, BLOCK_D=block_d, BLOCK_Q=BLOCK_Q, BLOCK_K=BLOCK_K,
        HAS_RES=has_res, HAS_MASK=has_mask,
        IEEE=(q.dtype == torch.float32 and not allow_tf32),
        EVEN_K=(n % BLOCK_K == 0),
        num_warps=warps,
        num_stages=stages,
    )
    return out


def tiered_bias_attention_sliced(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blk: TieredPackedBlock,
    *,
    sparse_res_3d: SparseResidualTiles | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_value: float = constants.ADDITIVE_MASK_VALUE,
    allow_tf32: bool = False,
    rows: int = 1,
    backend: str = "triton",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dispatch contiguous head slices to specialized ``packed_bias_attention`` (``poc_tiered_sliced_dispatch``)."""
    b, h, n, d = q.shape
    if h != blk.h_total or n != blk.n:
        raise ValueError(f"q shape {tuple(q.shape)} incompatible with block (H={blk.h_total}, N={blk.n})")
    if out is None:
        out = torch.empty((b, h, n, d), device=q.device, dtype=q.dtype)

    if blk.h_int4 > 0:
        assert blk.int4_base is not None
        s0, s1 = 0, blk.h_int4
        packed_bias_attention(
            q[:, s0:s1],
            k[:, s0:s1],
            v[:, s0:s1],
            blk.int4_base,
            key_mask=key_mask,
            mask_mode="additive",
            scale=scale,
            mask_value=mask_value,
            allow_tf32=allow_tf32,
            rows=rows,
            backend=backend,
            out=out[:, s0:s1],
        )

    use_res = (sparse_res_3d is not None) and (sparse_res_3d.k_active > 0) and (blk.h_3d > 0)
    if use_res:
        assert blk.u2_3d_sub is not None and sparse_res_3d is not None
        s0, s1 = blk.h_int4, blk.h_int4 + blk.h_3d
        packed_bias_attention(
            q[:, s0:s1],
            k[:, s0:s1],
            v[:, s0:s1],
            PackedBlockBias(blk.u2_3d_sub, sparse_res_3d),
            key_mask=key_mask,
            mask_mode="additive",
            scale=scale,
            mask_value=mask_value,
            allow_tf32=allow_tf32,
            rows=rows,
            backend=backend,
            out=out[:, s0:s1],
        )
        if blk.h_u2_only > 0:
            assert blk.u2_only_sub is not None
            s0, s1 = blk.h_int4 + blk.h_3d, h
            packed_bias_attention(
                q[:, s0:s1],
                k[:, s0:s1],
                v[:, s0:s1],
                blk.u2_only_sub,
                key_mask=key_mask,
                mask_mode="additive",
                scale=scale,
                mask_value=mask_value,
                allow_tf32=allow_tf32,
                rows=rows,
                backend=backend,
                out=out[:, s0:s1],
            )
    elif (blk.h_3d + blk.h_u2_only) > 0:
        # High-noise (or h_3d==0): merge u2_3d + u2_only into ONE specialized u2_max launch!
        assert blk.u2_base is not None
        s0, s1 = blk.h_int4, h
        packed_bias_attention(
            q[:, s0:s1],
            k[:, s0:s1],
            v[:, s0:s1],
            blk.u2_base,
            key_mask=key_mask,
            mask_mode="additive",
            scale=scale,
            mask_value=mask_value,
            allow_tf32=allow_tf32,
            rows=rows,
            backend=backend,
            out=out[:, s0:s1],
        )

    return out


# ------------------------------------------------------------------ Level-1 Verification & Determinism


def verify_level1_tiered_gpu(
    device: torch.device,
    modal_tiers: Sequence[int],
) -> list[dict]:
    """Level-1 accuracy (<=0.004 rel_L2), 5-repeat bit-identity, and positive-failure stand-in."""
    checks: list[dict] = []
    b, h, d = 5, len(modal_tiers), 48

    for n, n_valid in ((128, 112), (200, 185), (1024, 960)):
        g = torch.Generator(device="cpu").manual_seed(5920 + n)
        q_orig = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        k_orig = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        v_orig = (torch.randn((b, h, n, d), generator=g) * 0.4).to(device=device, dtype=torch.bfloat16)
        bias_orig = (torch.randn((h, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)
        seq_mask = torch.arange(n, device=device) < n_valid
        key_mask = seq_mask[None].expand(b, n).contiguous()

        blk = pack_tiered_block_heads(bias_orig, modal_tiers, valid_k=seq_mask, backend="triton")
        perm_t = torch.tensor(blk.perm, device=device, dtype=torch.long)
        inv_perm_t = torch.tensor(blk.inv_perm, device=device, dtype=torch.long)
        q_p = q_orig.index_select(1, perm_t).contiguous()
        k_p = k_orig.index_select(1, perm_t).contiguous()
        v_p = v_orig.index_select(1, perm_t).contiguous()

        centroids = make_realistic_chain_centroids(n, seed=5930 + n)
        active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=R_CUT, tile_size=TILE_SIZE)
        assert blk.host_res_codes is not None and blk.host_res_scales is not None
        sp_3d = stage_sparse_residual_for_block(
            blk.host_res_codes, blk.host_res_scales, active_idx, nt=blk.nt, n=n, device=device
        )

        for regime, sp_arg in (("high_noise_nores", None), ("low_noise_3d_res", sp_3d)):
            dense_perm = unpack_tiered_block_bias(blk, sp_arg)
            dense_orig = dense_perm.index_select(0, inv_perm_t)
            out_ref_orig = reference_attention(
                q_orig,
                k_orig,
                v_orig,
                bias=dense_orig[None].expand(b, h, n, n),
                key_mask=key_mask,
                mask_mode="additive",
            )
            ref_v = out_ref_orig.float()[:, :, :n_valid]
            ref_norm = float(ref_v.norm().clamp_min(1e-12).item())

            for vname, fn in (
                ("poc_tiered_unified_cta", tiered_bias_attention_unified),
                ("poc_tiered_sliced_dispatch", tiered_bias_attention_sliced),
            ):
                out_p0 = fn(q_p, k_p, v_p, blk, sparse_res_3d=sp_arg, key_mask=key_mask, backend="triton")
                torch.cuda.synchronize(device)

                # Stop Rule #1: 5-repeat identical-call CUDA bit-identity
                bit_identical_5x = True
                for _ in range(4):
                    out_pi = fn(q_p, k_p, v_p, blk, sparse_res_3d=sp_arg, key_mask=key_mask, backend="triton")
                    torch.cuda.synchronize(device)
                    if not torch.equal(out_p0, out_pi):
                        bit_identical_5x = False
                        break
                if not bit_identical_5x:
                    raise RuntimeError(
                        f"STOP RULE #1: non-deterministic CUDA output across 5 identical calls for "
                        f"{vname} n={n} {regime}"
                    )

                out_orig = out_p0.index_select(1, inv_perm_t)
                diff = (out_orig.float()[:, :, :n_valid] - ref_v).abs()
                rel = float(diff.norm().item() / ref_norm)
                mx = float(diff.max().item())
                passed = bool(torch.isfinite(out_orig).all() and rel <= 0.004)
                checks.append(
                    {
                        "n": n,
                        "n_valid": n_valid,
                        "regime": regime,
                        "variant": vname,
                        "rel_l2": round(rel, 6),
                        "max_abs": round(mx, 6),
                        "bit_identical_5x": bit_identical_5x,
                        "pass": passed,
                    }
                )
                if not passed:
                    raise RuntimeError(
                        f"STOP RULE #1: Level-1 check FAILED for {vname} n={n} {regime}: rel_l2={rel} max={mx}"
                    )

            # Stop Rule #1: deliberately permuted-head stand-in MUST fail (rel_l2 > 0.05)
            if regime == "low_noise_3d_res":
                wrong_perm = torch.roll(perm_t, shifts=1)
                q_bad = q_orig.index_select(1, wrong_perm).contiguous()
                k_bad = k_orig.index_select(1, wrong_perm).contiguous()
                v_bad = v_orig.index_select(1, wrong_perm).contiguous()
                out_bad_p = tiered_bias_attention_unified(
                    q_bad, k_bad, v_bad, blk, sparse_res_3d=sp_arg, key_mask=key_mask, backend="triton"
                )
                torch.cuda.synchronize(device)
                out_bad = out_bad_p.index_select(1, inv_perm_t)
                bad_rel = float((out_bad.float()[:, :, :n_valid] - ref_v).norm().item() / ref_norm)
                standin_caught = bad_rel > 0.05
                checks.append(
                    {
                        "n": n,
                        "n_valid": n_valid,
                        "regime": "positive_failure_wrong_perm",
                        "variant": "poc_tiered_unified_cta_wrong_perm",
                        "rel_l2": round(bad_rel, 6),
                        "caught_as_expected": standin_caught,
                    }
                )
                if not standin_caught:
                    raise RuntimeError(
                        f"STOP RULE #1: deliberately wrong-head stand-in did NOT fail at n={n} (rel_l2={bad_rel:.6f})"
                    )

        del q_orig, k_orig, v_orig, bias_orig, q_p, k_p, v_p, blk, sp_3d
        torch.cuda.empty_cache()

    return checks


# ------------------------------------------------------------------ 24-Block Full-Step Pipelined Runners


def _run_pipelined_bf16_hoststack_24blk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    dense_pin_pool: list[torch.Tensor],
    dense_stage_pair: list[torch.Tensor],
    *,
    num_blocks: int,
    key_mask: torch.Tensor,
    copy_stream: torch.cuda.Stream,
    device: torch.device,
) -> torch.Tensor:
    compute_stream = torch.cuda.current_stream(device)
    b, h, n, _ = q.shape
    n_pool = len(dense_pin_pool)
    copy_done = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_free = [torch.cuda.Event(), torch.cuda.Event()]
    for s in (0, 1):
        gpu_free[s].record(compute_stream)

    with torch.cuda.stream(copy_stream):
        dense_stage_pair[0].copy_(dense_pin_pool[0], non_blocking=True)
        copy_done[0].record(copy_stream)

    out = q
    for blk in range(num_blocks):
        cur = blk & 1
        nxt = cur ^ 1
        if blk + 1 < num_blocks:
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(gpu_free[nxt])
                dense_stage_pair[nxt].copy_(dense_pin_pool[(blk + 1) % n_pool], non_blocking=True)
                copy_done[nxt].record(copy_stream)
        compute_stream.wait_event(copy_done[cur])
        out = flash_attention(
            q,
            k,
            v,
            bias=dense_stage_pair[cur][None].expand(b, h, n, n),
            key_mask=key_mask,
            mask_mode="additive",
            backend="triton",
            batch_group=b,
        )
        gpu_free[cur].record(compute_stream)
    return out


def _run_pipelined_uniform_u2_24blk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    u2_bases: list[PackedU2MaxBias],
    host_codes_pool: list[torch.Tensor],
    host_scales_pool: list[torch.Tensor],
    centroids: torch.Tensor,
    *,
    num_blocks: int,
    r_cut: float,
    nt: int,
    n: int,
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
    device: torch.device,
) -> torch.Tensor:
    """24-block uniform ``u2_max + 3D r12 INT4`` (all 16 heads) 3-way CPU+PCIe+GPU pipeline."""
    compute_stream = torch.cuda.current_stream(device)
    active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=TILE_SIZE)
    k_act = int(active_idx.numel())
    slot_cpu, blk_cpu = build_sparse_residual_tables_cpu(active_idx, nt=nt, n=n, block_q=BLOCK_Q, block_k=BLOCK_K)
    pin_slot.copy_(slot_cpu)
    pin_blk.copy_(blk_cpu)

    with torch.cuda.stream(copy_stream):
        gpu_slot.copy_(pin_slot, non_blocking=True)
        gpu_blk.copy_(pin_blk, non_blocking=True)

    copy_done = [torch.cuda.Event(), torch.cuda.Event()]
    pin_free = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_free = [torch.cuda.Event(), torch.cuda.Event()]
    for s in (0, 1):
        pin_free[s].record(copy_stream)
        gpu_free[s].record(compute_stream)

    n_hpool = len(host_codes_pool)
    n_bpool = len(u2_bases)

    def _stage_block(blk_idx: int, slot_id: int) -> None:
        if k_act > 0:
            pin_free[slot_id].synchronize()
            torch.index_select(host_codes_pool[blk_idx % n_hpool], 0, active_idx, out=pin_codes_pair[slot_id][:k_act])
            torch.index_select(host_scales_pool[blk_idx % n_hpool], 0, active_idx, out=pin_scales_pair[slot_id][:k_act])
        with torch.cuda.stream(copy_stream):
            copy_stream.wait_event(gpu_free[slot_id])
            if k_act > 0:
                gpu_codes_pair[slot_id][:k_act].copy_(pin_codes_pair[slot_id][:k_act], non_blocking=True)
                gpu_scales_pair[slot_id][:k_act].copy_(pin_scales_pair[slot_id][:k_act], non_blocking=True)
            pin_free[slot_id].record(copy_stream)
            copy_done[slot_id].record(copy_stream)

    _stage_block(0, 0)
    out = q
    k_alloc = max(k_act, 1)

    for blk in range(num_blocks):
        cur = blk & 1
        nxt = cur ^ 1
        compute_stream.wait_event(copy_done[cur])
        sp = SparseResidualTiles(
            codes=gpu_codes_pair[cur][:k_alloc],
            scales=gpu_scales_pair[cur][:k_alloc],
            slot_map=gpu_slot,
            blk_has_res=gpu_blk,
            k_active=k_act,
            nt=nt,
        )
        out = packed_bias_attention(
            q,
            k,
            v,
            PackedBlockBias(u2_bases[blk % n_bpool], sp),
            key_mask=key_mask,
            mask_mode="additive",
            rows=1,
            backend="triton",
        )
        gpu_free[cur].record(compute_stream)
        if blk + 1 < num_blocks:
            _stage_block(blk + 1, nxt)
    return out


def _run_pipelined_tiered_24blk(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    blocks_24: list[TieredPackedBlock],
    centroids: torch.Tensor,
    *,
    dispatch: str,  # "unified" | "sliced"
    r_cut: float,
    key_mask: torch.Tensor,
    pin_codes_flat: list[torch.Tensor],
    pin_scales_flat: list[torch.Tensor],
    pin_slot: torch.Tensor,
    pin_blk: torch.Tensor,
    gpu_codes_flat: list[torch.Tensor],
    gpu_scales_flat: list[torch.Tensor],
    gpu_slot: torch.Tensor,
    gpu_blk: torch.Tensor,
    copy_stream: torch.cuda.Stream,
    device: torch.device,
) -> torch.Tensor:
    """24-block exact 7NU0-tiered 3-way pipeline gathering ONLY each block's ``h_3d`` residual heads."""
    compute_stream = torch.cuda.current_stream(device)
    nt = blocks_24[0].nt
    n = blocks_24[0].n
    active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=TILE_SIZE)
    k_act = int(active_idx.numel())
    slot_cpu, blk_cpu = build_sparse_residual_tables_cpu(active_idx, nt=nt, n=n, block_q=BLOCK_Q, block_k=BLOCK_K)
    pin_slot.copy_(slot_cpu)
    pin_blk.copy_(blk_cpu)

    with torch.cuda.stream(copy_stream):
        gpu_slot.copy_(pin_slot, non_blocking=True)
        gpu_blk.copy_(pin_blk, non_blocking=True)

    copy_done = [torch.cuda.Event(), torch.cuda.Event()]
    pin_free = [torch.cuda.Event(), torch.cuda.Event()]
    gpu_free = [torch.cuda.Event(), torch.cuda.Event()]
    for s in (0, 1):
        pin_free[s].record(copy_stream)
        gpu_free[s].record(compute_stream)

    staged_shapes: list[tuple[int, int] | None] = [None, None]

    def _stage_block(blk_idx: int, slot_id: int) -> None:
        blk_obj = blocks_24[blk_idx]
        h_3d_b = blk_obj.h_3d
        if k_act > 0 and h_3d_b > 0:
            assert blk_obj.host_res_codes is not None and blk_obj.host_res_scales is not None
            pin_free[slot_id].synchronize()
            n_c = k_act * h_3d_b * TILE_SIZE * (TILE_SIZE // 2)
            n_s = k_act * h_3d_b * TILE_SIZE
            pin_c = pin_codes_flat[slot_id][:n_c].view(k_act, h_3d_b, TILE_SIZE, TILE_SIZE // 2)
            pin_s = pin_scales_flat[slot_id][:n_s].view(k_act, h_3d_b, TILE_SIZE)
            torch.index_select(blk_obj.host_res_codes, 0, active_idx, out=pin_c)
            torch.index_select(blk_obj.host_res_scales, 0, active_idx, out=pin_s)
            with torch.cuda.stream(copy_stream):
                copy_stream.wait_event(gpu_free[slot_id])
                gpu_c = gpu_codes_flat[slot_id][:n_c].view(k_act, h_3d_b, TILE_SIZE, TILE_SIZE // 2)
                gpu_s = gpu_scales_flat[slot_id][:n_s].view(k_act, h_3d_b, TILE_SIZE)
                gpu_c.copy_(pin_c, non_blocking=True)
                gpu_s.copy_(pin_s, non_blocking=True)
                pin_free[slot_id].record(copy_stream)
                copy_done[slot_id].record(copy_stream)
            staged_shapes[slot_id] = (k_act, h_3d_b)
        else:
            with torch.cuda.stream(copy_stream):
                copy_done[slot_id].record(copy_stream)
            staged_shapes[slot_id] = None

    _stage_block(0, 0)
    out = q
    attn_fn = tiered_bias_attention_unified if dispatch == "unified" else tiered_bias_attention_sliced

    for blk_idx, blk_obj in enumerate(blocks_24):
        cur = blk_idx & 1
        nxt = cur ^ 1
        compute_stream.wait_event(copy_done[cur])
        st = staged_shapes[cur]
        if st is not None:
            k_cur, h3_cur = st
            n_c = k_cur * h3_cur * TILE_SIZE * (TILE_SIZE // 2)
            n_s = k_cur * h3_cur * TILE_SIZE
            sp_cur: SparseResidualTiles | None = SparseResidualTiles(
                codes=gpu_codes_flat[cur][:n_c].view(k_cur, h3_cur, TILE_SIZE, TILE_SIZE // 2),
                scales=gpu_scales_flat[cur][:n_s].view(k_cur, h3_cur, TILE_SIZE),
                slot_map=gpu_slot,
                blk_has_res=gpu_blk,
                k_active=k_cur,
                nt=nt,
            )
        else:
            sp_cur = None

        out = attn_fn(q, k, v, blk_obj, sparse_res_3d=sp_cur, key_mask=key_mask, backend="triton")
        gpu_free[cur].record(compute_stream)
        if blk_idx + 1 < len(blocks_24):
            _stage_block(blk_idx + 1, nxt)
    return out


# ------------------------------------------------------------------ Level-4 Paired Benchmark (Generated Chains)


def _build_24_tiered_blocks_for_timing(
    tier_schedule_24x16: Sequence[Sequence[int]],
    pb_i4_16: PackedInt4Bias,
    pb_u2_16: PackedU2MaxBias,
    *,
    n: int,
    nt: int,
    device: torch.device,
) -> list[TieredPackedBlock]:
    """Construct 24 distinct tiered blocks matching exact 7NU0 per-block ``(h_int4, h_3d, h_u2_only)``."""
    n_tiles = nt * nt
    # Small deterministic template for fast CPU host residual initialization (evicts CPU L3 across 24 blocks).
    g_cpu = torch.Generator(device="cpu").manual_seed(5960 + n)
    tmpl_c = torch.randint(0, 255, (n_tiles, 1, TILE_SIZE, TILE_SIZE // 2), generator=g_cpu, dtype=torch.uint8)
    tmpl_s = torch.full((n_tiles, 1, TILE_SIZE), 0.05, dtype=torch.float16)

    blocks_24: list[TieredPackedBlock] = []
    for bidx, row_tiers in enumerate(tier_schedule_24x16):
        perm, inv_perm, h_int4, h_3d, h_u2_only = compute_head_tier_permutation(row_tiers)
        perm_tiers = [TIER_INT4] * h_int4 + [TIER_U2_3D] * h_3d + [TIER_U2_ONLY] * h_u2_only
        head_slots = list(range(h_int4)) + list(range(h_3d + h_u2_only))
        h_u2_total = h_3d + h_u2_only

        int4_b: PackedInt4Bias | None = None
        if h_int4 > 0:
            int4_b = PackedInt4Bias(
                codes=pb_i4_16.codes[:h_int4].clone(),
                scale=pb_i4_16.scale[:h_int4].clone(),
                n=n,
            )

        u2_b: PackedU2MaxBias | None = None
        u2_3d_sub: PackedU2MaxBias | None = None
        u2_only_sub: PackedU2MaxBias | None = None
        h_rc: torch.Tensor | None = None
        h_rs: torch.Tensor | None = None
        if h_u2_total > 0:
            u2_b = PackedU2MaxBias(
                codes=pb_u2_16.codes[:h_u2_total].clone(),
                hi=pb_u2_16.hi[:h_u2_total].clone(),
                step=pb_u2_16.step[:h_u2_total].clone(),
                n=n,
            )
            if h_3d > 0:
                u2_3d_sub = _make_u2_subview(u2_b, 0, h_3d)
                h_rc = tmpl_c.expand(n_tiles, h_3d, TILE_SIZE, TILE_SIZE // 2).clone()
                h_rs = tmpl_s.expand(n_tiles, h_3d, TILE_SIZE).clone()
            if h_u2_only > 0:
                u2_only_sub = _make_u2_subview(u2_b, h_3d, h_u2_total)

        blocks_24.append(
            TieredPackedBlock(
                h_total=len(row_tiers),
                n=n,
                nt=nt,
                h_int4=h_int4,
                h_3d=h_3d,
                h_u2_only=h_u2_only,
                perm=tuple(perm),
                inv_perm=tuple(inv_perm),
                perm_tiers=tuple(perm_tiers),
                head_tier_t=torch.tensor(perm_tiers, device=device, dtype=torch.int32),
                head_slot_t=torch.tensor(head_slots, device=device, dtype=torch.int32),
                int4_base=int4_b,
                u2_base=u2_b,
                u2_3d_sub=u2_3d_sub,
                u2_only_sub=u2_only_sub,
                host_res_codes=h_rc,
                host_res_scales=h_rs,
            )
        )
    del tmpl_c, tmpl_s
    return blocks_24


def _time_cuda_event_ms(fn, device: torch.device) -> float:
    ev0 = torch.cuda.Event(enable_timing=True)
    ev1 = torch.cuda.Event(enable_timing=True)
    torch.cuda.synchronize(device)
    ev0.record()
    fn()
    ev1.record()
    ev1.synchronize()
    return float(ev0.elapsed_time(ev1))


def _time_synced_wall_ms(fn, device: torch.device) -> float:
    torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    fn()
    torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0


def _bench_one_generated_chain_length(
    n: int,
    tier_schedule_24x16: list[list[int]],
    *,
    copy_stream: torch.cuda.Stream,
    max_h_3d: int,
    device: torch.device,
    repeats: int,
    num_samples: int,
    num_head: int,
    head_dim: int,
    r_cut: float,
) -> dict:
    """Run paired alternating modal + 24-block pipelined timing for one length ``n``."""
    g = torch.Generator(device="cpu").manual_seed(5980 + n)
    q = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(
        device=device, dtype=torch.bfloat16
    )
    k = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(
        device=device, dtype=torch.bfloat16
    )
    v = (torch.randn((num_samples, num_head, n, head_dim), generator=g) * 0.4).to(
        device=device, dtype=torch.bfloat16
    )
    key_mask = torch.ones((num_samples, n), device=device, dtype=torch.bool)
    bias_bf16 = (torch.randn((num_head, n, n), generator=g) * 2.5).to(device=device, dtype=torch.bfloat16)

    pb_i4_16 = pack_int4_bias(bias_bf16, backend="triton")
    pb_u2_16, rc_16_gpu, rs_16_gpu = pack_u2max_and_residuals(bias_bf16, backend="triton")
    del rc_16_gpu, rs_16_gpu
    torch.cuda.synchronize(device)

    nt = math.ceil(n / TILE_SIZE)
    n_tiles = nt * nt
    centroids = make_realistic_chain_centroids(n, seed=5990 + n)
    active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=r_cut, tile_size=TILE_SIZE)
    k_act = int(active_idx.numel())
    k_alloc = max(k_act, 1)
    active_frac = k_act / float(max(1, n_tiles))
    nq_b = math.ceil(n / BLOCK_Q)
    nk_b = math.ceil(n / BLOCK_K)

    # Build 24 distinct tiered blocks following exact 7NU0 [58, 57, 269] schedule.
    blocks_24 = _build_24_tiered_blocks_for_timing(
        tier_schedule_24x16, pb_i4_16, pb_u2_16, n=n, nt=nt, device=device
    )
    modal_blk = blocks_24[MODAL_BLOCK_IDX]

    # Distinct GPU u2_max pool for uniform 24-block timing (evicts L2 cache; <= 1.5 GiB at 8k).
    n_u2_pool = 24 if (24 * pb_u2_16.nbytes <= 3 * GIB) else 4
    u2_pool = [
        PackedU2MaxBias(codes=pb_u2_16.codes.clone(), hi=pb_u2_16.hi.clone(), step=pb_u2_16.step.clone(), n=n)
        for _ in range(n_u2_pool)
    ]

    # Distinct CPU host residual pools for uniform 16-head pipeline (evicts CPU L3; <= 2.5 GiB at 8k).
    n_hpool = 4
    h_tmpl_c = torch.randint(0, 255, (n_tiles, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8)
    h_tmpl_s = torch.full((n_tiles, num_head, TILE_SIZE), 0.05, dtype=torch.float16)
    unif_host_codes = [h_tmpl_c.clone() for _ in range(n_hpool)]
    unif_host_scales = [h_tmpl_s.clone() for _ in range(n_hpool)]
    del h_tmpl_c, h_tmpl_s

    # Double-buffered pinned + GPU staging slabs for uniform (16 heads) and tiered (max_h_3d heads).
    pin_slot = torch.empty((nt, nt), dtype=torch.int32, pin_memory=True)
    pin_blk = torch.empty((nq_b, nk_b), dtype=torch.uint8, pin_memory=True)
    gpu_slot = torch.empty((nt, nt), dtype=torch.int32, device=device)
    gpu_blk = torch.empty((nq_b, nk_b), dtype=torch.uint8, device=device)

    unif_pin_c = [
        torch.empty((k_alloc, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, pin_memory=True)
        for _ in range(2)
    ]
    unif_pin_s = [
        torch.empty((k_alloc, num_head, TILE_SIZE), dtype=torch.float16, pin_memory=True) for _ in range(2)
    ]
    unif_gpu_c = [
        torch.empty((k_alloc, num_head, TILE_SIZE, TILE_SIZE // 2), dtype=torch.uint8, device=device)
        for _ in range(2)
    ]
    unif_gpu_s = [
        torch.empty((k_alloc, num_head, TILE_SIZE), dtype=torch.float16, device=device) for _ in range(2)
    ]

    max_c_elems = max(1, k_alloc * max(1, max_h_3d) * TILE_SIZE * (TILE_SIZE // 2))
    max_s_elems = max(1, k_alloc * max(1, max_h_3d) * TILE_SIZE)
    tier_pin_c_flat = [torch.empty((max_c_elems,), dtype=torch.uint8, pin_memory=True) for _ in range(2)]
    tier_pin_s_flat = [torch.empty((max_s_elems,), dtype=torch.float16, pin_memory=True) for _ in range(2)]
    tier_gpu_c_flat = [torch.empty((max_c_elems,), dtype=torch.uint8, device=device) for _ in range(2)]
    tier_gpu_s_flat = [torch.empty((max_s_elems,), dtype=torch.float16, device=device) for _ in range(2)]

    # Pinned + GPU staging pair for BF16 HostStack 24-block baseline.
    dense_pin_pool = [torch.empty((num_head, n, n), dtype=torch.bfloat16, pin_memory=True) for _ in range(2)]
    bias_cpu = bias_bf16.cpu()
    for dp in dense_pin_pool:
        dp.copy_(bias_cpu)
    del bias_cpu
    dense_stage_pair = [torch.empty_like(bias_bf16), torch.empty_like(bias_bf16)]

    # Staged sparse residuals for single-block modal timing (16 heads vs 3 heads).
    sp_16 = stage_sparse_residual_for_block(
        unif_host_codes[0], unif_host_scales[0], active_idx, nt=nt, n=n, device=device
    )
    assert modal_blk.host_res_codes is not None and modal_blk.host_res_scales is not None
    sp_modal_3 = stage_sparse_residual_for_block(
        modal_blk.host_res_codes, modal_blk.host_res_scales, active_idx, nt=nt, n=n, device=device
    )

    # ---- Single-block modal callables ----
    bias_bcast = bias_bf16[None].expand(num_samples, num_head, n, n)
    single_fns = {
        "bf16_resident_grp": lambda: flash_attention(
            q, k, v, bias=bias_bcast, key_mask=key_mask, mask_mode="additive", backend="triton", batch_group=num_samples
        ),
        "bf16_resident": lambda: flash_attention(
            q, k, v, bias=bias_bcast, key_mask=key_mask, mask_mode="additive", backend="triton"
        ),
        "v2_int4_all16": lambda: packed_bias_attention(
            q, k, v, pb_i4_16, key_mask=key_mask, mask_mode="additive", rows=1, backend="triton"
        ),
        "v2_u2max_all16": lambda: packed_bias_attention(
            q, k, v, pb_u2_16, key_mask=key_mask, mask_mode="additive", rows=1, backend="triton"
        ),
        "v2_u2max_3d_all16": lambda: packed_bias_attention(
            q, k, v, PackedBlockBias(pb_u2_16, sp_16), key_mask=key_mask, mask_mode="additive", rows=1, backend="triton"
        ),
        "poc_tiered_unified_cta": lambda: tiered_bias_attention_unified(
            q, k, v, modal_blk, sparse_res_3d=sp_modal_3, key_mask=key_mask, backend="triton"
        ),
        "poc_tiered_sliced_dispatch": lambda: tiered_bias_attention_sliced(
            q, k, v, modal_blk, sparse_res_3d=sp_modal_3, key_mask=key_mask, rows=1, backend="triton"
        ),
        "poc_tiered_unified_cta_high": lambda: tiered_bias_attention_unified(
            q, k, v, modal_blk, sparse_res_3d=None, key_mask=key_mask, backend="triton"
        ),
        "poc_tiered_sliced_dispatch_high": lambda: tiered_bias_attention_sliced(
            q, k, v, modal_blk, sparse_res_3d=None, key_mask=key_mask, rows=1, backend="triton"
        ),
    }

    # ---- 24-block full-step pipelined callables ----
    def _run_v2_high_24() -> None:
        for bidx in range(NUM_BLOCKS):
            packed_bias_attention(
                q, k, v, u2_pool[bidx % n_u2_pool], key_mask=key_mask, mask_mode="additive", rows=1, backend="triton"
            )

    def _run_tiered_high_24(dispatch: str) -> None:
        fn = tiered_bias_attention_unified if dispatch == "unified" else tiered_bias_attention_sliced
        for blk_obj in blocks_24:
            fn(q, k, v, blk_obj, sparse_res_3d=None, key_mask=key_mask, backend="triton")

    pipe_fns = {
        "bf16_hoststack_pipelined_24blk": lambda: _run_pipelined_bf16_hoststack_24blk(
            q, k, v, dense_pin_pool, dense_stage_pair, num_blocks=NUM_BLOCKS,
            key_mask=key_mask, copy_stream=copy_stream, device=device,
        ),
        "v2_decdec_high_24blk": _run_v2_high_24,
        "v2_decdec_low_pipelined_24blk": lambda: _run_pipelined_uniform_u2_24blk(
            q, k, v, u2_pool, unif_host_codes, unif_host_scales, centroids,
            num_blocks=NUM_BLOCKS, r_cut=r_cut, nt=nt, n=n, key_mask=key_mask,
            pin_codes_pair=unif_pin_c, pin_scales_pair=unif_pin_s, pin_slot=pin_slot, pin_blk=pin_blk,
            gpu_codes_pair=unif_gpu_c, gpu_scales_pair=unif_gpu_s, gpu_slot=gpu_slot, gpu_blk=gpu_blk,
            copy_stream=copy_stream, device=device,
        ),
        "tiered_unified_high_24blk": lambda: _run_tiered_high_24("unified"),
        "tiered_unified_low_pipelined_24blk": lambda: _run_pipelined_tiered_24blk(
            q, k, v, blocks_24, centroids, dispatch="unified", r_cut=r_cut, key_mask=key_mask,
            pin_codes_flat=tier_pin_c_flat, pin_scales_flat=tier_pin_s_flat, pin_slot=pin_slot, pin_blk=pin_blk,
            gpu_codes_flat=tier_gpu_c_flat, gpu_scales_flat=tier_gpu_s_flat, gpu_slot=gpu_slot, gpu_blk=gpu_blk,
            copy_stream=copy_stream, device=device,
        ),
        "tiered_sliced_high_24blk": lambda: _run_tiered_high_24("sliced"),
        "tiered_sliced_low_pipelined_24blk": lambda: _run_pipelined_tiered_24blk(
            q, k, v, blocks_24, centroids, dispatch="sliced", r_cut=r_cut, key_mask=key_mask,
            pin_codes_flat=tier_pin_c_flat, pin_scales_flat=tier_pin_s_flat, pin_slot=pin_slot, pin_blk=pin_blk,
            gpu_codes_flat=tier_gpu_c_flat, gpu_scales_flat=tier_gpu_s_flat, gpu_slot=gpu_slot, gpu_blk=gpu_blk,
            copy_stream=copy_stream, device=device,
        ),
    }

    # 1 untimed warm-up per shape + per variant (gpu-ab-kernel-timing); sync between pipelined calls sharing slots
    for fn in single_fns.values():
        fn()
    torch.cuda.synchronize(device)
    for fn in pipe_fns.values():
        fn()
        torch.cuda.synchronize(device)

    # 9 alternating warm rounds for single-block modal timing (CUDA events, reversed order every odd round)
    single_names = list(single_fns.keys())
    single_samples: dict[str, list[float]] = {k_n: [] for k_n in single_names}
    for rep in range(repeats):
        order = single_names if (rep % 2 == 0) else list(reversed(single_names))
        for vname in order:
            single_samples[vname].append(_time_cuda_event_ms(single_fns[vname], device))

    # 9 alternating warm rounds for 24-block full-step pipelined timing (synced wall ms)
    pipe_names = list(pipe_fns.keys())
    pipe_samples: dict[str, list[float]] = {k_n: [] for k_n in pipe_names}
    for rep in range(repeats):
        order = pipe_names if (rep % 2 == 0) else list(reversed(pipe_names))
        for vname in order:
            pipe_samples[vname].append(_time_synced_wall_ms(pipe_fns[vname], device))

    st_single = {k_n: _stats_ms(v_l, label=f"N={n}:{k_n}") for k_n, v_l in single_samples.items()}
    st_pipe = {k_n: _stats_ms(v_l, label=f"N={n}:{k_n}") for k_n, v_l in pipe_samples.items()}

    # Exact 200-step projections (132 high-noise + 68 low-noise steps)
    t200_host_pipe = 200.0 * st_pipe["bf16_hoststack_pipelined_24blk"]["median_ms"] / 1000.0
    t200_bf16_res = 200.0 * NUM_BLOCKS * st_single["bf16_resident"]["median_ms"] / 1000.0
    t200_bf16_grp = 200.0 * NUM_BLOCKS * st_single["bf16_resident_grp"]["median_ms"] / 1000.0
    t200_v2_decdec = (
        HIGH_NOISE_STEPS * st_pipe["v2_decdec_high_24blk"]["median_ms"]
        + LOW_NOISE_STEPS * st_pipe["v2_decdec_low_pipelined_24blk"]["median_ms"]
    ) / 1000.0
    t200_tiered_unified = (
        HIGH_NOISE_STEPS * st_pipe["tiered_unified_high_24blk"]["median_ms"]
        + LOW_NOISE_STEPS * st_pipe["tiered_unified_low_pipelined_24blk"]["median_ms"]
    ) / 1000.0
    t200_tiered_sliced = (
        HIGH_NOISE_STEPS * st_pipe["tiered_sliced_high_24blk"]["median_ms"]
        + LOW_NOISE_STEPS * st_pipe["tiered_sliced_low_pipelined_24blk"]["median_ms"]
    ) / 1000.0

    # Memory & low-noise H2D volume accounting
    mem_bf16_24 = round(NUM_BLOCKS * bias_bf16.nbytes / GIB, 3)
    mem_i4_24 = round(NUM_BLOCKS * pb_i4_16.nbytes / GIB, 3)
    mem_u2_24 = round((NUM_BLOCKS * pb_u2_16.nbytes + 2 * sp_16.nbytes) / GIB, 3)
    tier_24_base_bytes = sum(b_obj.gpu_base_nbytes for b_obj in blocks_24)
    tier_2slabs_bytes = 2 * (tier_gpu_c_flat[0].nbytes + tier_gpu_s_flat[0].nbytes) + gpu_slot.nbytes + gpu_blk.nbytes
    mem_tier_24 = round((tier_24_base_bytes + tier_2slabs_bytes) / GIB, 3)

    bytes_per_head_tile = TILE_SIZE * (TILE_SIZE // 2) + TILE_SIZE * 2  # 128B codes + 32B FP16 scales = 160 B
    h2d_unif_mb = round(NUM_BLOCKS * num_head * k_act * bytes_per_head_tile / (1024**2), 2)
    h2d_tier_mb = round(sum(b_obj.h_3d for b_obj in blocks_24) * k_act * bytes_per_head_tile / (1024**2), 2)

    winner_single = (
        "poc_tiered_unified_cta"
        if st_single["poc_tiered_unified_cta"]["median_ms"] <= st_single["poc_tiered_sliced_dispatch"]["median_ms"]
        else "poc_tiered_sliced_dispatch"
    )
    winner_200 = (
        "poc_tiered_unified_cta" if t200_tiered_unified <= t200_tiered_sliced else "poc_tiered_sliced_dispatch"
    )

    return {
        "input_source": "generated_chain_poc",
        "n": n,
        "num_samples": num_samples,
        "num_heads": num_head,
        "head_dim": head_dim,
        "modal_block_idx": MODAL_BLOCK_IDX,
        "modal_counts": {
            "int4": modal_blk.h_int4,
            "u2_3d": modal_blk.h_3d,
            "u2_only": modal_blk.h_u2_only,
        },
        "active_tile_frac": round(active_frac, 4),
        "active_tiles": k_act,
        "low_noise_h2d_mb_per_step": {
            "v2_decdec_all16_mb": h2d_unif_mb,
            "tiered_57heads_mb": h2d_tier_mb,
            "h2d_cut_x": round(h2d_unif_mb / max(h2d_tier_mb, 1e-9), 2),
        },
        "gpu_24blk_gib": {
            "bf16_resident": mem_bf16_24,
            "int4_all16": mem_i4_24,
            "u2max_all16_plus_2slabs": mem_u2_24,
            "tiered_58_57_269_plus_2slabs": mem_tier_24,
        },
        "single_block_modal_ms": st_single,
        "full_24blk_step_ms": st_pipe,
        "projected_200step_24blk_s": {
            "bf16_hoststack_pipelined_s": round(t200_host_pipe, 2),
            "bf16_resident_s": round(t200_bf16_res, 2),
            "bf16_resident_grp_s": round(t200_bf16_grp, 2),
            "v2_decdec_pipelined_s": round(t200_v2_decdec, 2),
            "tiered_unified_pipelined_s": round(t200_tiered_unified, 2),
            "tiered_sliced_pipelined_s": round(t200_tiered_sliced, 2),
        },
        "speedups_higher_is_faster": {
            "modal_unified_vs_v2_u2res_x": round(
                st_single["v2_u2max_3d_all16"]["median_ms"]
                / st_single["poc_tiered_unified_cta"]["median_ms"],
                3,
            ),
            "modal_sliced_vs_v2_u2res_x": round(
                st_single["v2_u2max_3d_all16"]["median_ms"]
                / st_single["poc_tiered_sliced_dispatch"]["median_ms"],
                3,
            ),
            "step200_unified_vs_v2_decdec_x": round(t200_v2_decdec / t200_tiered_unified, 3),
            "step200_sliced_vs_v2_decdec_x": round(t200_v2_decdec / t200_tiered_sliced, 3),
            "step200_unified_vs_bf16_hoststack_x": round(t200_host_pipe / t200_tiered_unified, 3),
            "step200_sliced_vs_bf16_hoststack_x": round(t200_host_pipe / t200_tiered_sliced, 3),
            "step200_unified_vs_bf16_resident_x": round(t200_bf16_res / t200_tiered_unified, 3),
            "step200_sliced_vs_bf16_resident_x": round(t200_bf16_res / t200_tiered_sliced, 3),
            "winner_single_block": winner_single,
            "winner_200step_pipelined": winner_200,
        },
    }


def bench_generated_chain_shapes(
    lengths: list[int],
    tier_schedule_24x16: list[list[int]],
    *,
    device: torch.device,
    repeats: int,
    num_samples: int = 5,
    num_head: int = NUM_HEADS,
    head_dim: int = 48,
    r_cut: float = R_CUT,
) -> list[dict]:
    """Paired alternating single-block modal + 24-block full-step pipelined timing across N=2k/4k/8k."""
    rows_out: list[dict] = []
    copy_stream = torch.cuda.Stream(device=device)
    max_h_3d = max(sum(1 for t in row if t == TIER_U2_3D) for row in tier_schedule_24x16)
    for n in lengths:
        row = _bench_one_generated_chain_length(
            n,
            tier_schedule_24x16,
            copy_stream=copy_stream,
            max_h_3d=max_h_3d,
            device=device,
            repeats=repeats,
            num_samples=num_samples,
            num_head=num_head,
            head_dim=head_dim,
            r_cut=r_cut,
        )
        rows_out.append(row)
        torch.cuda.empty_cache()
    return rows_out


# ------------------------------------------------------------------ D3a Real L1 Cached-Input Cell


@torch.no_grad()
def run_real_l1_cached_cell(
    *,
    tier_schedule_24x16: list[list[int]],
    data: Path,
    weights: Path,
    seed: int,
    repeats: int,
    device: torch.device,
) -> dict:
    """D3a real L1 (N=1,872 / bucket 2,048) modal block b=12 accuracy + 9-round alternating timing."""
    bench_run_dir = str(Path(__file__).resolve().parents[1] / "run")
    if bench_run_dir not in sys.path:
        sys.path.insert(0, bench_run_dir)
    from official_model import load_batch as load_af3_batch
    from official_model import padded_batch

    from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51
    from benchmarks.accuracy import gate58_common as g58
    from benchmarks.accuracy import gate58_diffusion_probe as g58_diff
    from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params
    from src.models.af3.features import batch_from_arrays
    from src.models.af3.model import Model
    from src.runtime.policy import FastPolicy

    t0_all = time.perf_counter()
    spec = g58.GATE58_AF3_TARGETS["L1"]
    batch_path = data / spec["bundle"] / spec["batch_tpl"].format(seed=seed)
    params = load_official_params(weights).to(device=device)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)

    raw_payload = load_af3_batch(batch_path)
    padded_arrays, bucket, _, _ = padded_batch(raw_payload["batch"])
    batch = batch_from_arrays(padded_arrays, device=device)
    seq_mask = batch["seq_mask"].to(torch.bool)
    n_valid = int(seq_mask.sum().item())
    n = int(seq_mask.shape[0])

    trunk_cache = g51.run_cached_trunk_once(model, batch, num_recycles=10, seed=seed)
    assert trunk_cache["static"].token_pair_logits is not None
    raw_blocks = g58_diff._flatten_24_blocks(trunk_cache["static"].token_pair_logits)
    bias_b12 = raw_blocks[MODAL_BLOCK_IDX].to(torch.bfloat16).contiguous()

    snapshots, _ = g58_diff.capture_window_snapshots(model, batch, trunk_cache, seq_mask, num_steps=200)
    le2_snap = snapshots["le2"]
    q_s, k_raw, v_raw = g58_diff._project_qkv_for_block(le2_snap["blocks"][MODAL_BLOCK_IDX], device)
    # _project_qkv_for_block returns [N, H, D] with q pre-scaled by D^-0.5; unscale & format to [S=5, H, N, D] BF16.
    head_dim = int(q_s.shape[-1])
    q1 = (q_s * math.sqrt(head_dim)).permute(1, 0, 2).unsqueeze(0).to(torch.bfloat16)
    k1 = k_raw.permute(1, 0, 2).unsqueeze(0).to(torch.bfloat16)
    v1 = v_raw.permute(1, 0, 2).unsqueeze(0).to(torch.bfloat16)
    num_samples = 5
    q_orig = q1.repeat(num_samples, 1, 1, 1).contiguous()
    k_orig = k1.repeat(num_samples, 1, 1, 1).contiguous()
    v_orig = v1.repeat(num_samples, 1, 1, 1).contiguous()
    key_mask = seq_mask[None].expand(num_samples, n).contiguous()

    centroids_cpu = le2_snap["centroids_cpu"]
    tok_valid_cpu = le2_snap["tok_valid_cpu"]
    c3d_mask = g51.compute_3d_contact_tile_mask(centroids_cpu, tok_valid_cpu, r_cut=R_CUT, tile_size=TILE_SIZE)
    active_idx = torch.nonzero(c3d_mask.reshape(-1), as_tuple=False).squeeze(-1)

    # Free heavy model & trunk tensors before timing so L1 cell VRAM stays clean.
    del snapshots, trunk_cache, raw_blocks, batch, padded_arrays, raw_payload, model, params
    torch.cuda.empty_cache()

    modal_tiers = tier_schedule_24x16[MODAL_BLOCK_IDX]
    blk = pack_tiered_block_heads(bias_b12, modal_tiers, valid_k=seq_mask, backend="triton")
    pb_u2_16, rc_16, rs_16 = pack_u2max_and_residuals(bias_b12, valid_k=seq_mask, backend="triton")
    sp_16 = stage_sparse_residual_for_block(
        rc_16.cpu(), rs_16.cpu(), active_idx, nt=blk.nt, n=n, device=device
    )
    del rc_16, rs_16
    assert blk.host_res_codes is not None and blk.host_res_scales is not None
    sp_3d = stage_sparse_residual_for_block(
        blk.host_res_codes, blk.host_res_scales, active_idx, nt=blk.nt, n=n, device=device
    )

    perm_t = torch.tensor(blk.perm, device=device, dtype=torch.long)
    inv_perm_t = torch.tensor(blk.inv_perm, device=device, dtype=torch.long)
    q_p = q_orig.index_select(1, perm_t).contiguous()
    k_p = k_orig.index_select(1, perm_t).contiguous()
    v_p = v_orig.index_select(1, perm_t).contiguous()

    # Level-1 verification on real L1 b=12 logits (packed-bias FP32 reference) + Level-2 vs raw BF16
    dense_tiered_orig = unpack_tiered_block_bias(blk, sp_3d).index_select(0, inv_perm_t)
    out_ref_packed = reference_attention(
        q_orig[:1], k_orig[:1], v_orig[:1],
        bias=dense_tiered_orig[None], key_mask=key_mask[:1], mask_mode="additive",
    )
    out_ref_bf16 = reference_attention(
        q_orig[:1], k_orig[:1], v_orig[:1],
        bias=bias_b12[None], key_mask=key_mask[:1], mask_mode="additive",
    )
    ref_p_v = out_ref_packed.float()[:, :, :n_valid]
    ref_b_v = out_ref_bf16.float()[:, :, :n_valid]
    ref_p_norm = float(ref_p_v.norm().clamp_min(1e-12).item())
    ref_b_norm = float(ref_b_v.norm().clamp_min(1e-12).item())

    l1_accuracy: dict[str, dict] = {}
    for vname, fn in (
        ("poc_tiered_unified_cta", tiered_bias_attention_unified),
        ("poc_tiered_sliced_dispatch", tiered_bias_attention_sliced),
    ):
        o0 = fn(q_p[:1], k_p[:1], v_p[:1], blk, sparse_res_3d=sp_3d, key_mask=key_mask[:1], backend="triton")
        torch.cuda.synchronize(device)
        bit_id_5x = True
        for _ in range(4):
            oi = fn(q_p[:1], k_p[:1], v_p[:1], blk, sparse_res_3d=sp_3d, key_mask=key_mask[:1], backend="triton")
            torch.cuda.synchronize(device)
            if not torch.equal(o0, oi):
                bit_id_5x = False
                break
        if not bit_id_5x:
            raise RuntimeError(f"STOP RULE #1: real L1 {vname} failed 5-repeat bit-identity")
        o_orig = o0.index_select(1, inv_perm_t)
        rel_packed = float((o_orig.float()[:, :, :n_valid] - ref_p_v).norm().item() / ref_p_norm)
        mx_packed = float((o_orig.float()[:, :, :n_valid] - ref_p_v).abs().max().item())
        rel_vs_raw_bf16 = float((o_orig.float()[:, :, :n_valid] - ref_b_v).norm().item() / ref_b_norm)
        passed = bool(torch.isfinite(o_orig).all() and rel_packed <= 0.004)
        l1_accuracy[vname] = {
            "rel_l2_vs_packed_fp32_ref": round(rel_packed, 6),
            "max_abs_vs_packed_fp32_ref": round(mx_packed, 6),
            "rel_l2_vs_raw_bf16_attn": round(rel_vs_raw_bf16, 6),
            "bit_identical_5x": bit_id_5x,
            "pass": passed,
        }
        if not passed:
            raise RuntimeError(f"STOP RULE #1: real L1 Level-1 accuracy failed for {vname}: rel={rel_packed}")

    # 9-round alternating timing on real L1 modal block b=12
    bias_bcast = bias_b12[None].expand(num_samples, NUM_HEADS, n, n)
    l1_fns = {
        "bf16_resident": lambda: flash_attention(
            q_orig, k_orig, v_orig, bias=bias_bcast, key_mask=key_mask, mask_mode="additive", backend="triton"
        ),
        "v2_u2max_3d_all16": lambda: packed_bias_attention(
            q_orig, k_orig, v_orig, PackedBlockBias(pb_u2_16, sp_16),
            key_mask=key_mask, mask_mode="additive", rows=1, backend="triton",
        ),
        "poc_tiered_unified_cta": lambda: tiered_bias_attention_unified(
            q_p, k_p, v_p, blk, sparse_res_3d=sp_3d, key_mask=key_mask, backend="triton"
        ),
        "poc_tiered_sliced_dispatch": lambda: tiered_bias_attention_sliced(
            q_p, k_p, v_p, blk, sparse_res_3d=sp_3d, key_mask=key_mask, rows=1, backend="triton"
        ),
    }
    for fn in l1_fns.values():
        fn()
    torch.cuda.synchronize(device)

    names = list(l1_fns.keys())
    samples_ms: dict[str, list[float]] = {k_n: [] for k_n in names}
    for rep in range(repeats):
        order = names if (rep % 2 == 0) else list(reversed(names))
        for vname in order:
            samples_ms[vname].append(_time_cuda_event_ms(l1_fns[vname], device))

    st_l1 = {k_n: _stats_ms(v_l, label=f"real_L1:{k_n}") for k_n, v_l in samples_ms.items()}
    nt_valid = math.ceil(n_valid / TILE_SIZE)
    active_frac_valid = int(active_idx.numel()) / float(max(1, nt_valid * nt_valid))

    return {
        "input_source": "real_L1_cached",
        "target": "L1",
        "batch": str(batch_path),
        "block_idx": MODAL_BLOCK_IDX,
        "valid_tokens": n_valid,
        "bucket": bucket,
        "t_hat_le2": round(float(le2_snap["t_hat"]), 4),
        "le2_step": int(le2_snap["step"]),
        "qkv_samples_mode": "1_real_sample_replicated_to_S5",
        "modal_counts": {
            "int4": sum(1 for t in modal_tiers if t == TIER_INT4),
            "u2_3d": sum(1 for t in modal_tiers if t == TIER_U2_3D),
            "u2_only": sum(1 for t in modal_tiers if t == TIER_U2_ONLY),
        },
        "active_tiles": int(active_idx.numel()),
        "active_tile_frac_over_valid": round(active_frac_valid, 4),
        "level1_accuracy": l1_accuracy,
        "timing_ms": st_l1,
        "speedups_higher_is_faster": {
            "unified_vs_v2_u2res_x": round(
                st_l1["v2_u2max_3d_all16"]["median_ms"] / st_l1["poc_tiered_unified_cta"]["median_ms"], 3
            ),
            "sliced_vs_v2_u2res_x": round(
                st_l1["v2_u2max_3d_all16"]["median_ms"] / st_l1["poc_tiered_sliced_dispatch"]["median_ms"], 3
            ),
            "unified_vs_bf16_resident_x": round(
                st_l1["bf16_resident"]["median_ms"] / st_l1["poc_tiered_unified_cta"]["median_ms"], 3
            ),
            "sliced_vs_bf16_resident_x": round(
                st_l1["bf16_resident"]["median_ms"] / st_l1["poc_tiered_sliced_dispatch"]["median_ms"], 3
            ),
        },
        "cell_wall_s": round(time.perf_counter() - t0_all, 2),
    }


# ------------------------------------------------------------------ Schedule Loader & CPU Dry-Run


def load_hero_24blk_schedule(cal_json: Path) -> tuple[list[list[int]], dict[str, int], list[dict[str, int]], float, dict]:
    """Load exact [58, 57, 269] 24-block schedule from 7NU0 calibration JSON (synthetic fallback in dry-run)."""
    if cal_json.is_file():
        cal = load_7nu0_head_calibration(cal_json)
        scores = cal["scores_24x16"]
        meta = {
            "cal_source_mode": "file",
            "cal_source_target": cal["cal_source_target"],
            "cal_json_path": cal["cal_json_path"],
            "cal_json_sha256": cal["cal_json_sha256"],
        }
    else:
        g_syn = torch.Generator(device="cpu").manual_seed(5902)
        scores = torch.rand((NUM_BLOCKS, NUM_HEADS), generator=g_syn).tolist()
        meta = {
            "cal_source_mode": "synthetic_fallback",
            "cal_source_target": "synthetic_24x16",
            "cal_json_path": str(cal_json),
            "cal_json_sha256": "synthetic_fallback",
        }
    n_int4 = round(0.15 * TOTAL_SLICES)  # 58
    n_u2_3d = round(0.30 * TOTAL_SLICES) - n_int4  # 57
    tiers, counts, per_blk, bpe = build_head_tier_masks(scores, n_int4=n_int4, n_u2_3d=n_u2_3d)
    assert counts == {"int4": 58, "u2_3d": 57, "u2_only": 269, "total": 384}, counts
    return tiers, counts, per_blk, bpe, meta


def run_dry(args: argparse.Namespace, commit: str) -> int:
    """CPU dry-run verifying permutation invertibility, tiered packing, PyTorch ref parity, and [58, 57, 269] schedule."""
    tiers_24, counts, per_blk, bpe, cal_meta = load_hero_24blk_schedule(args.cal_json)
    modal_tiers = tiers_24[MODAL_BLOCK_IDX] if cal_meta["cal_source_mode"] == "file" else list(FALLBACK_MODAL_TIERS)

    # Verify launch counts across 24 blocks for sliced dispatch
    low_launches = [
        int(r["int4"] > 0) + int(r["u2_3d"] > 0) + int(r["u2_only"] > 0) for r in per_blk
    ]
    high_launches = [
        int(r["int4"] > 0) + int((r["u2_3d"] + r["u2_only"]) > 0) for r in per_blk
    ]

    cpu_checks: list[dict] = []
    for n, n_valid in ((64, 56), (80, 73)):
        g = torch.Generator(device="cpu").manual_seed(5940 + n)
        b, h, d = 2, NUM_HEADS, 48
        q_orig = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        k_orig = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        v_orig = torch.randn((b, h, n, d), generator=g, dtype=torch.bfloat16) * 0.4
        bias_orig = torch.randn((h, n, n), generator=g, dtype=torch.bfloat16) * 2.5
        seq_mask = torch.arange(n) < n_valid
        key_mask = seq_mask[None].expand(b, n).contiguous()

        blk = pack_tiered_block_heads(bias_orig, modal_tiers, valid_k=seq_mask, backend="torch")
        assert [blk.perm[blk.inv_perm[i]] for i in range(h)] == list(range(h))
        assert [blk.inv_perm[blk.perm[i]] for i in range(h)] == list(range(h))

        perm_t = torch.tensor(blk.perm, dtype=torch.long)
        inv_perm_t = torch.tensor(blk.inv_perm, dtype=torch.long)
        q_p = q_orig.index_select(1, perm_t).contiguous()
        k_p = k_orig.index_select(1, perm_t).contiguous()
        v_p = v_orig.index_select(1, perm_t).contiguous()

        centroids = make_realistic_chain_centroids(n, seed=5950 + n)
        active_idx = cpu_3d_contact_tile_indices(centroids, r_cut=R_CUT, tile_size=TILE_SIZE)
        assert blk.host_res_codes is not None and blk.host_res_scales is not None
        sp_3d = stage_sparse_residual_for_block(
            blk.host_res_codes, blk.host_res_scales, active_idx, nt=blk.nt, n=n, device=torch.device("cpu")
        )

        dense_orig = unpack_tiered_block_bias(blk, sp_3d).index_select(0, inv_perm_t)
        out_ref = reference_attention(
            q_orig, k_orig, v_orig, bias=dense_orig[None].expand(b, h, n, n), key_mask=key_mask, mask_mode="additive"
        )
        o_uni = tiered_bias_attention_unified(
            q_p, k_p, v_p, blk, sparse_res_3d=sp_3d, key_mask=key_mask, backend="torch"
        ).index_select(1, inv_perm_t)
        o_sli = tiered_bias_attention_sliced(
            q_p, k_p, v_p, blk, sparse_res_3d=sp_3d, key_mask=key_mask, backend="torch"
        ).index_select(1, inv_perm_t)
        o_uni_hi = tiered_bias_attention_unified(
            q_p, k_p, v_p, blk, sparse_res_3d=None, key_mask=key_mask, backend="torch"
        ).index_select(1, inv_perm_t)
        o_sli_hi = tiered_bias_attention_sliced(
            q_p, k_p, v_p, blk, sparse_res_3d=None, key_mask=key_mask, backend="torch"
        ).index_select(1, inv_perm_t)
        assert torch.equal(o_uni, out_ref)
        assert torch.equal(o_sli, out_ref)
        assert torch.equal(o_uni_hi, o_sli_hi)

        # Positive-failure wrong-permutation stand-in on CPU
        wrong_perm = torch.roll(perm_t, shifts=1)
        o_bad = tiered_bias_attention_unified(
            q_orig.index_select(1, wrong_perm),
            k_orig.index_select(1, wrong_perm),
            v_orig.index_select(1, wrong_perm),
            blk,
            sparse_res_3d=sp_3d,
            key_mask=key_mask,
            backend="torch",
        ).index_select(1, inv_perm_t)
        bad_rel = float(
            (o_bad.float()[:, :, :n_valid] - out_ref.float()[:, :, :n_valid]).norm().item()
            / out_ref.float()[:, :, :n_valid].norm().clamp_min(1e-12).item()
        )
        assert bad_rel > 0.05, f"wrong-perm stand-in failed to trigger: rel={bad_rel}"

        cpu_checks.append(
            {
                "n": n,
                "n_valid": n_valid,
                "perm_invertible": True,
                "torch_ref_exact_match": True,
                "wrong_perm_rel_l2": round(bad_rel, 6),
                "active_tiles": int(active_idx.numel()),
            }
        )

    payload = {
        "gate": "gate59_a2_tiered_diff_attn_poc",
        "mode": "dry-run",
        "commit": commit,
        **cal_meta,
        "schedule_counts": counts,
        "gpu_base_bpe": round(bpe, 7),
        "per_block_counts": per_blk,
        "sliced_avg_launches_per_block": {
            "low_noise": round(statistics.mean(low_launches), 3),
            "high_noise": round(statistics.mean(high_launches), 3),
        },
        "modal_block_idx": MODAL_BLOCK_IDX,
        "modal_tiers": list(modal_tiers),
        "real_l1_enabled_default": bool(args.real_l1),
        "dry_checks": cpu_checks,
    }
    atomic_write_json(args.out_json, payload)
    print(f"[Gate 59-A2 tiered kernel dry-run] ok -> {args.out_json}")
    return 0


# ------------------------------------------------------------------ CLI Main


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--cal-json", type=Path, default=DEFAULT_CAL_JSON)
    ap.add_argument("--lengths", type=str, default="2048,4096,8192")
    ap.add_argument("--repeats", type=int, default=9)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--real-l1", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        return run_dry(args, commit)
    if dirty and not args.unclean:
        raise SystemExit(f"STOP RULE #1: refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    if not args.cal_json.is_file():
        raise FileNotFoundError(f"calibration JSON missing for run mode: {args.cal_json}")

    lengths = [int(x.strip()) for x in args.lengths.replace(":", ",").split(",") if x.strip()]
    tiers_24, counts, per_blk, bpe, cal_meta = load_hero_24blk_schedule(args.cal_json)
    modal_tiers = tiers_24[MODAL_BLOCK_IDX]

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    thr_info = configure_and_verify_cpu_threads(_resolve_cpu_threads(args.threads))
    cpu_info = read_cpu_info()
    gpu_hw_start = read_card_hw_state()
    queue_start = snapshot_node_queue()
    if queue_start["overlapping_user_jobs"]:
        raise RuntimeError(
            f"STOP RULE #4: overlapping user job(s) on timed node {queue_start['node']} at start: "
            f"{queue_start['overlapping_user_jobs']}"
        )

    payload: dict[str, object] = {
        "gate": "gate59_a2_tiered_diff_attn_poc",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        **cal_meta,
        "schedule_counts": counts,
        "gpu_base_bpe": round(bpe, 7),
        "per_block_counts": per_blk,
        "cpu_info": cpu_info,
        "thread_audit": thr_info,
        "gpu_hw_start": gpu_hw_start,
        "gpu_hw_end": None,
        "queue_start": queue_start,
        "queue_end": None,
        "level1_checks": [],
        "bench_rows": [],
        "real_l1_cell": None,
    }

    print(
        f"[Gate 59-A2] Level-1 verification + 5x determinism on {gpu_hw_start.get('gpu_name')} "
        f"(bus={os.environ.get('SF_CARD_BUS')}) ...",
        flush=True,
    )
    l1_checks = verify_level1_tiered_gpu(device, modal_tiers)
    payload["level1_checks"] = l1_checks
    atomic_write_json(args.out_json, payload)
    for c in l1_checks:
        print(f"  L1 {c}", flush=True)

    print(
        f"\n[Gate 59-A2] Level-4 paired modal + 24-blk pipelined timing for N={lengths} (repeats={args.repeats}) ...",
        flush=True,
    )
    bench_rows: list[dict] = []
    for n in lengths:
        row_list = bench_generated_chain_shapes(
            [n], tiers_24, device=device, repeats=args.repeats
        )
        r = row_list[0]
        bench_rows.append(r)
        payload["bench_rows"] = bench_rows
        atomic_write_json(args.out_json, payload)
        sm = r["single_block_modal_ms"]
        s200 = r["projected_200step_24blk_s"]
        sp = r["speedups_higher_is_faster"]
        print(
            f"  N={n:5d} (active={r['active_tile_frac']*100:.1f}%, h2d_cut={r['low_noise_h2d_mb_per_step']['h2d_cut_x']}x)\n"
            f"    modal ms : bf16={sm['bf16_resident']['median_ms']:.2f} grp={sm['bf16_resident_grp']['median_ms']:.2f} "
            f"i4={sm['v2_int4_all16']['median_ms']:.2f} u2={sm['v2_u2max_all16']['median_ms']:.2f} "
            f"u2res={sm['v2_u2max_3d_all16']['median_ms']:.2f} "
            f"uni={sm['poc_tiered_unified_cta']['median_ms']:.2f} ({sp['modal_unified_vs_v2_u2res_x']}x) "
            f"sli={sm['poc_tiered_sliced_dispatch']['median_ms']:.2f} ({sp['modal_sliced_vs_v2_u2res_x']}x)\n"
            f"    200st s  : host_pipe={s200['bf16_hoststack_pipelined_s']}s bf16_res={s200['bf16_resident_s']}s "
            f"v2_decdec={s200['v2_decdec_pipelined_s']}s "
            f"uni={s200['tiered_unified_pipelined_s']}s ({sp['step200_unified_vs_v2_decdec_x']}x vs v2) "
            f"sli={s200['tiered_sliced_pipelined_s']}s ({sp['step200_sliced_vs_v2_decdec_x']}x vs v2) "
            f"winner={sp['winner_200step_pipelined']}",
            flush=True,
        )

    if args.real_l1:
        print("\n[Gate 59-A2] D3a real L1 cached-input cell (modal block b=12, N=1872/2048) ...", flush=True)
        real_l1 = run_real_l1_cached_cell(
            tier_schedule_24x16=tiers_24,
            data=args.data,
            weights=args.weights,
            seed=args.seed,
            repeats=args.repeats,
            device=device,
        )
        torch.cuda.empty_cache()
        payload["real_l1_cell"] = real_l1
        tm = real_l1["timing_ms"]
        sp = real_l1["speedups_higher_is_faster"]
        print(
            f"  real_L1 b=12 (t_hat={real_l1['t_hat_le2']} A, active={real_l1['active_tiles']}): "
            f"bf16={tm['bf16_resident']['median_ms']:.2f}ms "
            f"v2_u2res={tm['v2_u2max_3d_all16']['median_ms']:.2f}ms "
            f"uni={tm['poc_tiered_unified_cta']['median_ms']:.2f}ms ({sp['unified_vs_v2_u2res_x']}x) "
            f"sli={tm['poc_tiered_sliced_dispatch']['median_ms']:.2f}ms ({sp['sliced_vs_v2_u2res_x']}x)",
            flush=True,
        )

    gpu_hw_end = read_card_hw_state()
    queue_end = snapshot_node_queue()
    payload["gpu_hw_end"] = gpu_hw_end
    payload["queue_end"] = queue_end
    atomic_write_json(args.out_json, payload)

    if queue_end["overlapping_user_jobs"]:
        raise RuntimeError(
            f"STOP RULE #4: overlapping user job(s) detected on timed node {queue_end['node']} at end: "
            f"{queue_end['overlapping_user_jobs']}"
        )

    print(f"\n=== Gate 59-A2 Tiered Diffusion Kernel PoC DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
