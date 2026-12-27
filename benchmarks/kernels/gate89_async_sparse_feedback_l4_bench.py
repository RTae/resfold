"""Gate 89 (Decision 98b): Level-4 Real Async CPU-GPU Sparse Feedback Overlap Benchmark.

Measures real Blackwell SM120 GPU wall time, exposed PCIe + CPU feedback stall, PCIe traffic
(D2H and sparse H2D GiB), host CPU accumulation latency, persistent/peak GPU VRAM, determinism
(5x bit-identical), and numerical parity across a 4-sublayer real AlphaFold 3 ``TriMul`` sequence
(``Out -> In -> Out -> In``) with ZERO edits to ``src/``:

  - ``bf16_resident``: shipping BF16 ``Z`` + BF16 ``TriMul`` baseline (`16.25 GiB` pair VRAM at 8k).
  - ``nvfp4_bf16_state``: BF16 ``Z`` + native SM120 ``NVFP4 TriMul`` compute ceiling reference.
  - ``g89_d1_p100_i8d2h``: 4-bit GPU ``Z_hat`` + async ``lag=1``, 100% INT8 D2H, CPU ``E_cpu``, 100% INT8 H2D.
  - ``g89_d1_p20_i8d2h``: Gate 88A winner: 4-bit ``Z_hat`` + ``lag=1``, 100% INT8 D2H, sparse 20% H2D (5x H2D cut).
  - ``g89_d1_p20_i4d2h``: Gate 88B compressed: 4-bit ``Z_hat`` + ``lag=1``, 100% INT4 D2H (2x cut) + sparse 20% H2D.
  - ``g89_d1_p20_p25d2h``: Gate 88B sparse: 4-bit ``Z_hat`` + ``lag=1``, sparse 25% INT8 D2H (4x cut) + sparse 20% H2D.
  - ``g89_d2_p20_i4d2h``: ``lag=2`` full-sublayer overlap + 100% INT4 D2H + sparse 20% H2D.
  - ``g89_d2_p20_p25d2h``: ``lag=2`` full-sublayer overlap + sparse 25% INT8 D2H + sparse 20% H2D.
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
import concurrent.futures  # noqa: E402
import gc  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sysconfig  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.kernels._gate72_cublaslt_nvfp4 import (  # noqa: E402
    TorchScaledMMDispatcher,
    load_gate72_cublaslt_extension,
    nvfp4_scale_shape,
    round_up,
    verify_cublaslt_batched_per_channel_scales,
    verify_nvfp4_nonuniform_scales,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.kernels.gate72_nvfp4_trimul_trial import (  # noqa: E402
    NVFP4TriMulRunner,
    compute_static_glu_nvfp4_g_scale,
    load_real_af3_block0_input,
)
from benchmarks.kernels.gate75_de0_pair_offload_trial import (  # noqa: E402
    C_PAIR,
    FP16_MAX,
    HALF_C_PAIR,
    INT4_BIAS,
    INT4_QMAX,
    SCALE_FLOOR,
    TILE_SPATIAL,
    ceil_tiles,
)
from benchmarks.kernels.gate81_c1a_fused_nvfp4_overlap_trial import (  # noqa: E402
    DEFAULT_BAND_ROWS,
    DEFAULT_CASES,
    DEFAULT_PREPARED_DIR,
    GIB,
    PACK_BLOCK_C,
    PACK_HALF_BC,
    PACK_NUM_WARPS,
    RTX4090_SMEM_LIMIT_BYTES,
    _as_fp32_contig,
    _bf16_pair_run,
    _chunked_rel_rms,
    _make_outlier_synthetic_input,
    _query_node_gpu_occupancy,
    _ratio,
    _summarize_times,
    epilogue_de0_delta_nvfp4_triton,
    epilogue_de0_delta_reference,
    project_de0_nvfp4_fused_triton,
    project_de0_nvfp4_reference,
    triton_available,
)
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights  # noqa: E402
from src.runtime.host_grid import band_bounds  # noqa: E402

INT8_QMAX: float = 127.0
TILE_PIXELS: int = TILE_SPATIAL * TILE_SPATIAL  # 256
DEFAULT_SUBLAYERS: int = 4


@dataclass(frozen=True)
class Gate89Arm:
    name: str
    kind: str  # "bf16" | "nvfp4_bf16" | "feedback"
    lag: int = 1
    h2d_top_p: float = 0.20
    d2h_mode: str = "dense"  # "dense" | "top_p"
    d2h_top_p: float = 1.0
    d2h_bits: int = 8  # 8 | 4

    def __post_init__(self) -> None:
        if self.kind not in ("bf16", "nvfp4_bf16", "feedback"):
            raise ValueError(f"invalid arm kind={self.kind!r}")
        if self.lag < 1:
            raise ValueError(f"lag must be >= 1, got {self.lag}")
        if not (0.0 < self.h2d_top_p <= 1.0):
            raise ValueError(f"h2d_top_p must lie in (0, 1], got {self.h2d_top_p}")
        if self.d2h_mode not in ("dense", "top_p"):
            raise ValueError(f"invalid d2h_mode={self.d2h_mode!r}")
        if not (0.0 < self.d2h_top_p <= 1.0):
            raise ValueError(f"d2h_top_p must lie in (0, 1], got {self.d2h_top_p}")
        if self.d2h_bits not in (4, 8):
            raise ValueError(f"d2h_bits must be 4 or 8, got {self.d2h_bits}")


GATE89_ARMS: tuple[Gate89Arm, ...] = (
    Gate89Arm("bf16_resident", kind="bf16"),
    Gate89Arm("nvfp4_bf16_state", kind="nvfp4_bf16"),
    Gate89Arm("g89_d1_p100_i8d2h", kind="feedback", lag=1, h2d_top_p=1.00, d2h_mode="dense", d2h_bits=8),
    Gate89Arm("g89_d1_p20_i8d2h", kind="feedback", lag=1, h2d_top_p=0.20, d2h_mode="dense", d2h_bits=8),
    Gate89Arm("g89_d1_p20_i4d2h", kind="feedback", lag=1, h2d_top_p=0.20, d2h_mode="dense", d2h_bits=4),
    Gate89Arm("g89_d1_p20_p25d2h", kind="feedback", lag=1, h2d_top_p=0.20, d2h_mode="top_p", d2h_top_p=0.25, d2h_bits=8),
    Gate89Arm("g89_d2_p20_i4d2h", kind="feedback", lag=2, h2d_top_p=0.20, d2h_mode="dense", d2h_bits=4),
    Gate89Arm("g89_d2_p20_p25d2h", kind="feedback", lag=2, h2d_top_p=0.20, d2h_mode="top_p", d2h_top_p=0.25, d2h_bits=8),
)
GATE89_ARM_MAP: dict[str, Gate89Arm] = {a.name: a for a in GATE89_ARMS}
# Default GPU benchmark arms keep only mass-conserving D2H modes; lossy p25d2h failed Gate 88B accuracy
# and remains selectable via --arms for explicit negative-control checks.
DEFAULT_ARM_NAMES: tuple[str, ...] = tuple(a.name for a in GATE89_ARMS if a.d2h_mode == "dense")


def select_gpu_precheck_arms(requested_arms: Sequence[str]) -> tuple[str, ...]:
    """Return every requested feedback arm so GPU precheck mirrors all timed feedback calls."""
    return tuple(a for a in requested_arms if GATE89_ARM_MAP[a].kind == "feedback")


def validate_arms(arms: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in arms:
        a = str(raw).strip()
        if a not in GATE89_ARM_MAP:
            raise ValueError(f"unsupported arm {a!r}; expected subset of {tuple(GATE89_ARM_MAP)}")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError("--arms must specify at least one arm")
    return out


# ------------------------------------------------------------------ Exact VRAM & PCIe Traffic Formulas


def compute_gate89_state_and_traffic(
    n: int,
    *,
    h2d_top_p: float = 0.20,
    d2h_top_p: float = 1.0,
    d2h_bits: int = 8,
) -> dict[str, float]:
    """Compute exact persistent VRAM, host RAM, and per-sublayer PCIe bytes for Gate 89."""
    nt = ceil_tiles(n)
    n_tiles = nt * nt
    bf16_b = n * n * C_PAIR * 2
    gpu_z_b = n * n * HALF_C_PAIR + n_tiles * C_PAIR * 2 + n * C_PAIR * 2 + C_PAIR * 8
    # Tile-major INT8 E_cpu [T, 256, 128] + FP16 scale [T, 128] + metadata [T]*8B
    host_e_b = n_tiles * TILE_PIXELS * C_PAIR + n_tiles * C_PAIR * 2 + n_tiles * 8
    k_d2h = max(1, min(n_tiles, int(math.ceil(d2h_top_p * n_tiles))))
    k_h2d = max(1, min(n_tiles, int(math.ceil(h2d_top_p * n_tiles))))
    rem_row_bytes = C_PAIR if d2h_bits == 8 else HALF_C_PAIR
    d2h_b = k_d2h * (TILE_PIXELS * rem_row_bytes + C_PAIR * 2 + 4) + n_tiles * 4
    h2d_b = k_h2d * (TILE_PIXELS * C_PAIR + C_PAIR * 2) + n_tiles * 4
    dense_i8_bidir = 2 * (n_tiles * (TILE_PIXELS * C_PAIR + C_PAIR * 2))
    return {
        "n": int(n),
        "nt": int(nt),
        "n_tiles": int(n_tiles),
        "bf16_pair_gib": round(bf16_b / GIB, 4),
        "gpu_z_hat_gib": round(gpu_z_b / GIB, 4),
        "gpu_vram_compression": round(bf16_b / gpu_z_b, 4),
        "host_e_cpu_gib": round(host_e_b / GIB, 4),
        "d2h_gib_per_sublayer": round(d2h_b / GIB, 4),
        "h2d_gib_per_sublayer": round(h2d_b / GIB, 4),
        "total_pcie_gib_per_sublayer": round((d2h_b + h2d_b) / GIB, 4),
        "bidir_pcie_reduction_vs_dense_i8": round(dense_i8_bidir / max(d2h_b + h2d_b, 1), 3),
    }


def _estimate_gate89_smem_bytes() -> dict[str, int]:
    """Conservative upper-bound shared memory per CTA for Gate 89 kernels (RTX 4090 limit = 101,376 B)."""
    return {
        "project_de0_nvfp4_upper_bytes": 49_152,
        "epilogue_de0_delta_upper_bytes": 49_152,
        "gate89_sparse_merge_emit_upper_bytes": 32_768,
        "rtx4090_smem_limit_bytes": RTX4090_SMEM_LIMIT_BYTES,
    }


# ------------------------------------------------------------------ Stage-4 Sparse Merge + Remainder Emit (PyTorch + Triton)


def _round_even_sym(x: torch.Tensor, qmax: float) -> torch.Tensor:
    return torch.round(x).clamp(-qmax, qmax)


@torch.no_grad()
def gate89_sparse_merge_and_emit_reference(
    z_hi_b: torch.Tensor,
    s_hi_b: torch.Tensor,
    diag_1d_full: torch.Tensor,
    mu_stored: torch.Tensor,
    mu_lagged: torch.Tensor,
    delta_b: torch.Tensor,
    mask_b: torch.Tensor,
    *,
    r0: int,
    c0: int,
    nt_full: int,
    h2d_tile_slot: torch.Tensor | None,
    corr_q: torch.Tensor | None,
    corr_s: torch.Tensor | None,
    d2h_tile_slot: torch.Tensor,
    rem_q_out: torch.Tensor,
    rem_s_out: torch.Tensor,
    delta_sq_full: torch.Tensor,
    d2h_bits: int,
) -> torch.Tensor:
    """Exact PyTorch reference for Gate 89 Stage-4 sparse H2D merge, Z_hat repack, and tile-major D2H emit."""
    d0, d1, _ = z_hi_b.shape
    nt_r, nt_c = ceil_tiles(d0), ceil_tiles(d1)
    tr0, tc0 = r0 // TILE_SPATIAL, c0 // TILE_SPATIAL
    qmax_d2h = INT8_QMAX if d2h_bits == 8 else INT4_QMAX
    mu_st = mu_stored.float()
    mu_lg = mu_lagged.float()
    band_sum = torch.zeros((C_PAIR,), device=z_hi_b.device, dtype=torch.float64)

    for tr in range(nt_r):
        rl0 = tr * TILE_SPATIAL
        rl1 = min(rl0 + TILE_SPATIAL, d0)
        rh = rl1 - rl0
        tr_g = tr0 + tr
        for tc in range(nt_c):
            cl0 = tc * TILE_SPATIAL
            cl1 = min(cl0 + TILE_SPATIAL, d1)
            cw = cl1 - cl0
            tc_g = tc0 + tc
            global_tid = tr_g * nt_full + tc_g

            # Unpack 4-bit GPU Z_hi for this [rh, cw, 128] tile.
            p_hi = z_hi_b[rl0:rl1, cl0:cl1].to(torch.int32)
            lo_nib = (p_hi & 0x0F) - INT4_BIAS
            hi_nib = ((p_hi >> 4) & 0x0F) - INT4_BIAS
            q_hi_old = torch.stack((lo_nib, hi_nib), dim=-1).reshape(rh, cw, C_PAIR).float()
            s_hi_old = s_hi_b[tr, tc].float()
            rec_old = (q_hi_old * s_hi_old).to(torch.bfloat16)

            # Diagonal restore if tile straddles i == j.
            g_rows = torch.arange(rl0, rl1, device=z_hi_b.device) + r0
            g_cols = torch.arange(cl0, cl1, device=z_hi_b.device) + c0
            is_diag = g_rows[:, None] == g_cols[None, :]
            if bool(is_diag.any().item()):
                diag_vals = diag_1d_full[g_rows].to(torch.bfloat16)[:, None, :].expand(rh, cw, C_PAIR)
                rec_old = torch.where(is_diag.unsqueeze(-1), diag_vals, rec_old)

            z_old = rec_old.float() + mu_st

            # Sparse H2D correction merge (0 HBM read on unselected tiles where h2d_slot < 0).
            if h2d_tile_slot is not None and corr_q is not None and corr_s is not None:
                h_slot = int(h2d_tile_slot[tr_g, tc_g].item())
                if h_slot >= 0:
                    cq = corr_q[h_slot].view(TILE_SPATIAL, TILE_SPATIAL, C_PAIR)[:rh, :cw].float()
                    cs = corr_s[h_slot].float()
                    z_old = z_old + cq * cs

            delta_t = delta_b[rl0:rl1, cl0:cl1].float()
            keep = mask_b[rl0:rl1, cl0:cl1].float() > 0.5
            valid_offdiag = keep & (~is_diag)
            delta_masked = torch.where(keep.unsqueeze(-1), delta_t, 0.0)
            delta_sq_full[global_tid] = float((delta_masked * delta_masked).sum().item())

            z_new = torch.where(keep.unsqueeze(-1), z_old + delta_t, 0.0)
            band_sum.add_(z_new.sum(dim=(0, 1), dtype=torch.float64))

            res_new = torch.where(keep.unsqueeze(-1), z_new - mu_lg, 0.0).to(torch.bfloat16).float()
            if bool(is_diag.any().item()):
                d_idx = torch.nonzero(is_diag, as_tuple=False)
                gr = g_rows[d_idx[:, 0]]
                diag_1d_full[gr] = res_new[d_idx[:, 0], d_idx[:, 1]].to(torch.bfloat16)

            clean = torch.where(valid_offdiag.unsqueeze(-1), res_new, 0.0)
            amax_hi = clean.abs().amax(dim=(0, 1))
            s_hi_f16 = (amax_hi / INT4_QMAX).clamp(max=FP16_MAX).to(torch.float16)
            s_hi_f = s_hi_f16.float()
            act_hi = s_hi_f > SCALE_FLOOR
            safe_hi = torch.where(act_hi, s_hi_f, torch.ones_like(s_hi_f))
            q_hi = torch.where(act_hi, _round_even_sym(clean / safe_hi, INT4_QMAX), torch.zeros_like(clean))

            q_hi_u4 = (q_hi.to(torch.int32) + INT4_BIAS).view(rh, cw, HALF_C_PAIR, 2)
            z_hi_b[rl0:rl1, cl0:cl1].copy_((q_hi_u4[..., 0] | (q_hi_u4[..., 1] << 4)).to(torch.uint8))
            s_hi_b[tr, tc].copy_(s_hi_f16)

            # Emit tile-major D2H remainder packet only for selected D2H tiles.
            d_slot = int(d2h_tile_slot[tr_g, tc_g].item())
            if d_slot >= 0:
                rem = torch.where(valid_offdiag.unsqueeze(-1), clean - q_hi * s_hi_f, 0.0)
                amax_r = rem.abs().amax(dim=(0, 1))
                s_r_f16 = (amax_r / qmax_d2h).clamp(max=FP16_MAX).to(torch.float16)
                s_r_f = s_r_f16.float()
                act_r = s_r_f > SCALE_FLOOR
                safe_r = torch.where(act_r, s_r_f, torch.ones_like(s_r_f))
                q_r = torch.where(act_r, _round_even_sym(rem / safe_r, qmax_d2h), torch.zeros_like(rem))

                rem_s_out[d_slot].copy_(s_r_f16)
                if d2h_bits == 8:
                    buf = torch.zeros((TILE_SPATIAL, TILE_SPATIAL, C_PAIR), device=z_hi_b.device, dtype=torch.int8)
                    buf[:rh, :cw].copy_(q_r.to(torch.int8))
                    rem_q_out[d_slot].copy_(buf.view(TILE_PIXELS, C_PAIR))
                else:
                    buf = torch.full((TILE_SPATIAL, TILE_SPATIAL, HALF_C_PAIR), 0x88, device=z_hi_b.device, dtype=torch.uint8)
                    q_u4 = (q_r.to(torch.int32) + INT4_BIAS).view(rh, cw, HALF_C_PAIR, 2)
                    buf[:rh, :cw].copy_((q_u4[..., 0] | (q_u4[..., 1] << 4)).to(torch.uint8))
                    rem_q_out[d_slot].copy_(buf.view(TILE_PIXELS, HALF_C_PAIR))

    return band_sum


if triton_available():
    import triton
    import triton.language as tl

    _T_INT4_QMAX = tl.constexpr(7.0)
    _T_INT4_BIAS_F = tl.constexpr(8.0)
    _T_INT4_BIAS_I = tl.constexpr(8)
    _T_INT8_QMAX = tl.constexpr(127.0)
    _T_FP16_MAX = tl.constexpr(65504.0)
    _T_SCALE_FLOOR = tl.constexpr(1e-7)

    @triton.jit
    def _t_round_even_g89(x, QMAX: tl.constexpr):
        ax = tl.abs(x)
        f = tl.floor(ax)
        frac = ax - f
        is_odd = (f.to(tl.int32) & 1) != 0
        r = tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)
        r = tl.minimum(r, QMAX)
        return tl.where(x < 0.0, -r, r)

    @triton.jit
    def _gate89_sparse_merge_and_emit_kernel(
        Z_HI_ptr,
        S_HI_ptr,
        DIAG_FULL_ptr,
        MU_STORED_ptr,
        MU_LAGGED_ptr,
        DELTA_ptr,
        MASK_ptr,
        H2D_SLOT_ptr,
        CORR_Q_ptr,
        CORR_S_ptr,
        D2H_SLOT_ptr,
        REM_Q_ptr,
        REM_S_ptr,
        TILE_SUM_ptr,
        DELTA_SQ_ptr,
        sh0,
        sh1,
        ssh0,
        ssh1,
        sd0,
        sd1,
        sm0,
        sm1,
        sdg0,
        d0,
        d1,
        r0,
        c0,
        nt_c,
        nt_full,
        HAS_CORR: tl.constexpr,
        D2H_BITS: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HALF_BC: tl.constexpr,
    ):
        """Fused single-pass sparse H2D merge + Z_hat repack + tile-major INT8/INT4 D2H emit."""
        tr = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        cg = tl.program_id(2).to(tl.int64)

        p = tl.arange(0, 256).to(tl.int64)
        r = tr * 16 + (p // 16)
        c = tc * 16 + (p % 16)
        in_bounds = (r < d0) & (c < d1)
        g_row = r + r0
        g_col = c + c0
        is_diag = in_bounds & (g_row == g_col)
        valid_offdiag = in_bounds & (~is_diag)
        tile_has_diag = (tr * 16 + r0) == (tc * 16 + c0)

        tr_g = tr + (r0 // 16)
        tc_g = tc + (c0 // 16)
        global_tid = tr_g * nt_full + tc_g

        ch_offs = cg * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        byte_offs = cg * HALF_BC + tl.arange(0, HALF_BC).to(tl.int64)
        m2d = in_bounds[:, None]

        s_hi_old = tl.load(S_HI_ptr + tr * ssh0 + tc * ssh1 + ch_offs).to(tl.float32)
        mu_stored = tl.load(MU_STORED_ptr + ch_offs).to(tl.float32)
        mu_lagged = tl.load(MU_LAGGED_ptr + ch_offs).to(tl.float32)

        hi_row = r * sh0 + c * sh1
        p_hi = tl.load(Z_HI_ptr + hi_row[:, None] + byte_offs[None, :], mask=m2d, other=0x88).to(tl.int32)
        q_hi_old = tl.interleave(
            ((p_hi & 0x0F) - _T_INT4_BIAS_I).to(tl.float32),
            (((p_hi >> 4) & 0x0F) - _T_INT4_BIAS_I).to(tl.float32),
        )
        rec_old = (q_hi_old * s_hi_old[None, :]).to(tl.bfloat16)

        if tile_has_diag:
            diag_old = tl.load(
                DIAG_FULL_ptr + (g_row * sdg0)[:, None] + ch_offs[None, :],
                mask=is_diag[:, None],
                other=0.0,
            ).to(tl.bfloat16)
            rec_old = tl.where(is_diag[:, None], diag_old, rec_old)

        z_old = rec_old.to(tl.float32) + mu_stored[None, :]

        # Sparse H2D merge: 1 scalar tile-slot load skips HBM reads on 80% unselected tiles.
        if HAS_CORR:
            h_slot = tl.load(H2D_SLOT_ptr + global_tid).to(tl.int64)
            if h_slot >= 0:
                c_s = tl.load(CORR_S_ptr + h_slot * 128 + ch_offs).to(tl.float32)
                c_q = tl.load(CORR_Q_ptr + (h_slot * 256 + p)[:, None] * 128 + ch_offs[None, :]).to(tl.float32)
                z_old = z_old + c_q * c_s[None, :]

        delta = tl.load(DELTA_ptr + (r * sd0 + c * sd1)[:, None] + ch_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        keep = tl.load(MASK_ptr + r * sm0 + c * sm1, mask=in_bounds, other=0.0).to(tl.float32) > 0.5
        valid_mask = in_bounds & keep

        delta_masked = tl.where(valid_mask[:, None], delta, 0.0)
        delta_sq_cg = tl.sum(delta_masked * delta_masked)
        tl.store(DELTA_SQ_ptr + global_tid * 4 + cg, delta_sq_cg)

        z_new = tl.where(valid_mask[:, None], z_old + delta, 0.0)
        tile_sum = tl.sum(z_new, axis=0)
        tl.store(TILE_SUM_ptr + (tr * nt_c + tc) * 128 + ch_offs, tile_sum)

        res_new = tl.where(valid_mask[:, None], z_new - mu_lagged[None, :], 0.0).to(tl.bfloat16).to(tl.float32)
        if tile_has_diag:
            tl.store(
                DIAG_FULL_ptr + (g_row * sdg0)[:, None] + ch_offs[None, :],
                res_new.to(tl.bfloat16),
                mask=is_diag[:, None],
            )

        clean = tl.where(valid_offdiag[:, None], res_new, 0.0)
        amax_hi = tl.max(tl.abs(clean), axis=0)
        raw_s_hi = tl.minimum(tl.div_rn(amax_hi, tl.full((), _T_INT4_QMAX, tl.float32)), _T_FP16_MAX)
        s_hi_f16 = raw_s_hi.to(tl.float16)
        s_hi = s_hi_f16.to(tl.float32)
        active_hi = s_hi > _T_SCALE_FLOOR
        safe_s_hi = tl.where(active_hi, s_hi, 1.0)
        q_hi = tl.where(active_hi[None, :], _t_round_even_g89(tl.div_rn(clean, safe_s_hi[None, :]), _T_INT4_QMAX), 0.0)

        qe_hi, qo_hi = tl.split(tl.reshape((q_hi + _T_INT4_BIAS_F).to(tl.int32), (256, HALF_BC, 2)))
        tl.store(Z_HI_ptr + hi_row[:, None] + byte_offs[None, :], (qe_hi | (qo_hi << 4)).to(tl.uint8), mask=m2d)
        tl.store(S_HI_ptr + tr * ssh0 + tc * ssh1 + ch_offs, s_hi_f16)

        # Tile-major D2H remainder emit (skipped on unselected tiles when sparse D2H is active).
        d_slot = tl.load(D2H_SLOT_ptr + global_tid).to(tl.int64)
        if d_slot >= 0:
            rem = tl.where(valid_offdiag[:, None], clean - q_hi * s_hi[None, :], 0.0)
            amax_r = tl.max(tl.abs(rem), axis=0)
            if D2H_BITS == 8:
                raw_s_r = tl.minimum(tl.div_rn(amax_r, tl.full((), _T_INT8_QMAX, tl.float32)), _T_FP16_MAX)
                s_r_f16 = raw_s_r.to(tl.float16)
                s_r = s_r_f16.to(tl.float32)
                act_r = s_r > _T_SCALE_FLOOR
                safe_s_r = tl.where(act_r, s_r, 1.0)
                q_r = tl.where(act_r[None, :], _t_round_even_g89(tl.div_rn(rem, safe_s_r[None, :]), _T_INT8_QMAX), 0.0)
                tl.store(REM_Q_ptr + (d_slot * 256 + p)[:, None] * 128 + ch_offs[None, :], q_r.to(tl.int8))
                tl.store(REM_S_ptr + d_slot * 128 + ch_offs, s_r_f16)
            else:
                raw_s_r = tl.minimum(tl.div_rn(amax_r, tl.full((), _T_INT4_QMAX, tl.float32)), _T_FP16_MAX)
                s_r_f16 = raw_s_r.to(tl.float16)
                s_r = s_r_f16.to(tl.float32)
                act_r = s_r > _T_SCALE_FLOOR
                safe_s_r = tl.where(act_r, s_r, 1.0)
                q_r = tl.where(act_r[None, :], _t_round_even_g89(tl.div_rn(rem, safe_s_r[None, :]), _T_INT4_QMAX), 0.0)
                qe_r, qo_r = tl.split(tl.reshape((q_r + _T_INT4_BIAS_F).to(tl.int32), (256, HALF_BC, 2)))
                tl.store(
                    REM_Q_ptr + (d_slot * 256 + p)[:, None] * 64 + byte_offs[None, :],
                    (qe_r | (qo_r << 4)).to(tl.uint8),
                )
                tl.store(REM_S_ptr + d_slot * 128 + ch_offs, s_r_f16)


@torch.no_grad()
def gate89_sparse_merge_and_emit_triton(
    z_hi_b: torch.Tensor,
    s_hi_b: torch.Tensor,
    diag_1d_full: torch.Tensor,
    mu_stored: torch.Tensor,
    mu_lagged: torch.Tensor,
    delta_b: torch.Tensor,
    mask_b: torch.Tensor,
    tile_sum_buf: torch.Tensor,
    delta_sq_cg_buf: torch.Tensor,
    *,
    r0: int,
    c0: int,
    nt_full: int,
    h2d_tile_slot: torch.Tensor | None,
    corr_q: torch.Tensor | None,
    corr_s: torch.Tensor | None,
    d2h_tile_slot: torch.Tensor,
    rem_q_out: torch.Tensor,
    rem_s_out: torch.Tensor,
    d2h_bits: int,
) -> torch.Tensor:
    """Launch fused Gate 89 Stage-4 sparse merge + repack + tile-major D2H emit Triton kernel."""
    if not (z_hi_b.is_cuda and triton_available()):
        raise RuntimeError(f"gate89_sparse_merge_and_emit_triton requires CUDA+Triton (got {z_hi_b.device})")
    d0, d1 = int(z_hi_b.shape[0]), int(z_hi_b.shape[1])
    nt_r, nt_c = ceil_tiles(d0), ceil_tiles(d1)
    tile_sum = tile_sum_buf[: nt_r * nt_c]
    has_corr = h2d_tile_slot is not None and corr_q is not None and corr_s is not None
    dummy_i32 = d2h_tile_slot
    dummy_i8 = rem_q_out
    dummy_f16 = rem_s_out
    grid = (nt_r, nt_c, C_PAIR // PACK_BLOCK_C)
    _gate89_sparse_merge_and_emit_kernel[grid](
        z_hi_b,
        s_hi_b,
        diag_1d_full,
        _as_fp32_contig(mu_stored),
        _as_fp32_contig(mu_lagged),
        delta_b,
        mask_b,
        h2d_tile_slot if has_corr else dummy_i32,
        corr_q if has_corr else dummy_i8,
        corr_s if has_corr else dummy_f16,
        d2h_tile_slot,
        rem_q_out,
        rem_s_out,
        tile_sum,
        delta_sq_cg_buf,
        z_hi_b.stride(0),
        z_hi_b.stride(1),
        s_hi_b.stride(0),
        s_hi_b.stride(1),
        delta_b.stride(0),
        delta_b.stride(1),
        mask_b.stride(0),
        mask_b.stride(1),
        diag_1d_full.stride(0),
        d0,
        d1,
        int(r0),
        int(c0),
        nt_c,
        int(nt_full),
        HAS_CORR=bool(has_corr),
        D2H_BITS=int(d2h_bits),
        BLOCK_C=PACK_BLOCK_C,
        HALF_BC=PACK_HALF_BC,
        num_warps=PACK_NUM_WARPS,
    )
    return tile_sum.sum(dim=0, dtype=torch.float64)


# ------------------------------------------------------------------ Optional C++ OpenMP CPU Feedback Extension

_CPU_OMP_EXT_CACHE: dict[str, Any] = {}
_CPU_OMP_EXT_INFO: dict[str, dict[str, Any]] = {}

_CPU_OMP_CPP_SOURCE = r"""
#include <torch/extension.h>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <vector>
#ifdef _OPENMP
#include <omp.h>
#endif

static inline float round_even_clamp(float x, float qmax) {
    float ax = std::fabs(x);
    float f = std::floor(ax);
    float frac = ax - f;
    bool is_odd = (static_cast<int32_t>(f) & 1) != 0;
    float r = ((frac > 0.5f) || ((frac == 0.5f) && is_odd)) ? (f + 1.0f) : f;
    if (r > qmax) r = qmax;
    return (x < 0.0f) ? -r : r;
}

void accumulate_and_select_omp(
    torch::Tensor e_q,             // [T, 256, 128] int8
    torch::Tensor e_s,             // [T, 128] float16
    torch::Tensor e_rms,           // [T] float32
    torch::Tensor accum_delta,     // [T] float32
    torch::Tensor valid_counts,    // [T] float32
    torch::Tensor rem_q,           // [K_d2h, 256, 128] int8 or [K_d2h, 256, 64] uint8
    torch::Tensor rem_s,           // [K_d2h, 128] float16
    torch::Tensor d2h_tile_ids,    // [K_d2h] int32
    torch::Tensor delta_rms,       // [T] float32
    torch::Tensor corr_q_out,      // [K_h2d_cap, 256, 128] int8
    torch::Tensor corr_s_out,      // [K_h2d_cap, 128] float16
    torch::Tensor tile_slot_out,   // [T] int32
    int64_t k_d2h,
    int64_t k_h2d,
    int64_t d2h_bits
) {
    constexpr int64_t P = 256;
    constexpr int64_t C = 128;
    constexpr int64_t HALF_C = 64;
    constexpr int64_t TILE_EL = P * C;
    constexpr float QMAX = 127.0f;
    constexpr float FP16_MAX_V = 65504.0f;
    constexpr float S_FLOOR = 1e-7f;

    const int64_t n_tiles = e_q.size(0);
    auto* eq_ptr = e_q.data_ptr<int8_t>();
    auto* es_ptr = e_s.data_ptr<at::Half>();
    auto* erms_ptr = e_rms.data_ptr<float>();
    auto* ad_ptr = accum_delta.data_ptr<float>();
    const auto* vc_ptr = valid_counts.data_ptr<float>();
    const auto* drms_ptr = delta_rms.data_ptr<float>();
    const auto* ids_ptr = d2h_tile_ids.data_ptr<int32_t>();
    const auto* rs_ptr = rem_s.data_ptr<at::Half>();
    const int8_t* rq8_ptr = (d2h_bits == 8) ? rem_q.data_ptr<int8_t>() : nullptr;
    const uint8_t* rq4_ptr = (d2h_bits == 4) ? rem_q.data_ptr<uint8_t>() : nullptr;
    auto* cq_ptr = corr_q_out.data_ptr<int8_t>();
    auto* cs_ptr = corr_s_out.data_ptr<at::Half>();
    auto* slot_ptr = tile_slot_out.data_ptr<int32_t>();

    // Step 1: Tile-parallel cache-resident INT8/INT4 remainder merge into E_cpu.
    #pragma omp parallel
    {
        std::vector<float> tmp(TILE_EL);
        float amax[C];
        float es_f[C];
        float rs_f[C];
        float new_s[C];
        float inv_s[C];
        #pragma omp for schedule(static)
        for (int64_t k = 0; k < k_d2h; ++k) {
            const int64_t tid = static_cast<int64_t>(ids_ptr[k]);
            if (tid < 0 || tid >= n_tiles || vc_ptr[tid] <= 0.0f) continue;

            int8_t* eq_t = eq_ptr + tid * TILE_EL;
            at::Half* es_t = es_ptr + tid * C;
            const at::Half* rs_t = rs_ptr + k * C;
            for (int64_t c = 0; c < C; ++c) {
                es_f[c] = static_cast<float>(es_t[c]);
                rs_f[c] = static_cast<float>(rs_t[c]);
                amax[c] = 0.0f;
            }

            if (d2h_bits == 8) {
                const int8_t* rq_t = rq8_ptr + k * TILE_EL;
                for (int64_t p = 0; p < P; ++p) {
                    const int64_t base = p * C;
                    for (int64_t c = 0; c < C; ++c) {
                        const float v = static_cast<float>(eq_t[base + c]) * es_f[c]
                                      + static_cast<float>(rq_t[base + c]) * rs_f[c];
                        tmp[base + c] = v;
                        const float av = std::fabs(v);
                        if (av > amax[c]) amax[c] = av;
                    }
                }
            } else {
                const uint8_t* rq_t = rq4_ptr + k * (P * HALF_C);
                for (int64_t p = 0; p < P; ++p) {
                    const int64_t base = p * C;
                    const int64_t b4 = p * HALF_C;
                    for (int64_t h = 0; h < HALF_C; ++h) {
                        const uint8_t byte = rq_t[b4 + h];
                        const int32_t q0 = static_cast<int32_t>(byte & 0x0F) - 8;
                        const int32_t q1 = static_cast<int32_t>((byte >> 4) & 0x0F) - 8;
                        const int64_t c0 = 2 * h;
                        const int64_t c1 = c0 + 1;
                        const float v0 = static_cast<float>(eq_t[base + c0]) * es_f[c0] + static_cast<float>(q0) * rs_f[c0];
                        const float v1 = static_cast<float>(eq_t[base + c1]) * es_f[c1] + static_cast<float>(q1) * rs_f[c1];
                        tmp[base + c0] = v0;
                        tmp[base + c1] = v1;
                        const float av0 = std::fabs(v0);
                        const float av1 = std::fabs(v1);
                        if (av0 > amax[c0]) amax[c0] = av0;
                        if (av1 > amax[c1]) amax[c1] = av1;
                    }
                }
            }

            for (int64_t c = 0; c < C; ++c) {
                float raw = amax[c] / QMAX;
                if (raw > FP16_MAX_V) raw = FP16_MAX_V;
                at::Half sf16 = static_cast<at::Half>(raw);
                es_t[c] = sf16;
                float sf = static_cast<float>(sf16);
                new_s[c] = sf;
                inv_s[c] = (sf > S_FLOOR) ? (1.0f / sf) : 0.0f;
            }

            double sq = 0.0;
            for (int64_t p = 0; p < P; ++p) {
                const int64_t base = p * C;
                for (int64_t c = 0; c < C; ++c) {
                    if (inv_s[c] > 0.0f) {
                        const float q = round_even_clamp(tmp[base + c] * inv_s[c], QMAX);
                        eq_t[base + c] = static_cast<int8_t>(q);
                        const float dq = q * new_s[c];
                        sq += static_cast<double>(dq) * static_cast<double>(dq);
                    } else {
                        eq_t[base + c] = 0;
                    }
                }
            }
            const double denom = static_cast<double>(vc_ptr[tid]) * static_cast<double>(C);
            erms_ptr[tid] = static_cast<float>(std::sqrt(sq / std::max(denom, 1.0)));
        }
    }

    // Step 2: Activity-gated drift score & deterministic top-K_h2d selection.
    std::vector<std::pair<float, int32_t>> cand;
    cand.reserve(static_cast<size_t>(n_tiles));
    for (int64_t tid = 0; tid < n_tiles; ++tid) {
        slot_ptr[tid] = -1;
        if (vc_ptr[tid] <= 0.0f) continue;
        const float d = ad_ptr[tid] + drms_ptr[tid];
        ad_ptr[tid] = d;
        const float e = erms_ptr[tid];
        const float score = (e * d) / (e + d + 1e-7f);
        cand.emplace_back(score, static_cast<int32_t>(tid));
    }

    const int64_t n_valid = static_cast<int64_t>(cand.size());
    const int64_t sel_k = std::min(k_h2d, n_valid);
    auto cmp = [](const std::pair<float, int32_t>& a, const std::pair<float, int32_t>& b) {
        if (a.first != b.first) return a.first > b.first;
        return a.second < b.second;
    };
    if (sel_k > 0 && sel_k < n_valid) {
        std::nth_element(cand.begin(), cand.begin() + sel_k, cand.end(), cmp);
    }
    std::vector<int32_t> sel_ids(static_cast<size_t>(sel_k));
    for (int64_t j = 0; j < sel_k; ++j) sel_ids[static_cast<size_t>(j)] = cand[static_cast<size_t>(j)].second;
    std::sort(sel_ids.begin(), sel_ids.end());

    // Step 3: Parallel sparse packet gather into pinned H2D buffer & clear selected E_cpu tiles.
    #pragma omp parallel for schedule(static)
    for (int64_t j = 0; j < sel_k; ++j) {
        const int64_t tid = static_cast<int64_t>(sel_ids[static_cast<size_t>(j)]);
        slot_ptr[tid] = static_cast<int32_t>(j);
        int8_t* eq_t = eq_ptr + tid * TILE_EL;
        at::Half* es_t = es_ptr + tid * C;
        std::memcpy(cq_ptr + j * TILE_EL, eq_t, TILE_EL * sizeof(int8_t));
        std::memcpy(cs_ptr + j * C, es_t, C * sizeof(at::Half));
        std::memset(eq_t, 0, TILE_EL * sizeof(int8_t));
        std::memset(es_t, 0, C * sizeof(at::Half));
        erms_ptr[tid] = 0.0f;
        ad_ptr[tid] = 0.0f;
    }
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("accumulate_and_select_omp", &accumulate_and_select_omp, "Gate 89 OpenMP tile feedback update & select");
}
"""


def _omp_cache_key(build_dir: Path | None) -> str:
    return str(Path(build_dir).resolve()) if build_dir is not None else "default"


def _gate89_omp_compile_flags(platform: str | None = None) -> tuple[list[str], list[str]]:
    """Return ``(extra_cflags, extra_ldflags)`` for the Gate 89 C++20 OpenMP extension."""
    plat = sys.platform if platform is None else platform
    if plat.startswith("linux"):
        return ["-O3", "-std=c++20", "-fopenmp"], ["-fopenmp"]
    return ["-O3", "-std=c++20"], []


def _isolated_omp_build_dir(base_dir: Path | None) -> Path:
    """Create a unique per-job/process build directory so concurrent or stale builds never collide."""
    raw_job = os.environ.get("SLURM_JOB_ID", "").strip()
    job_tag = "".join(ch for ch in raw_job if ch.isalnum() or ch in ("_", "-"))
    prefix = (
        f"gate89_cpu_omp_ext_j{job_tag}_p{os.getpid()}_"
        if job_tag
        else f"gate89_cpu_omp_ext_p{os.getpid()}_"
    )
    if base_dir is not None:
        parent = Path(base_dir)
        parent.mkdir(parents=True, exist_ok=True)
        return Path(tempfile.mkdtemp(prefix=prefix, dir=str(parent)))
    return Path(tempfile.mkdtemp(prefix=prefix))


def _clip_diagnostic_text(text: str, limit: int = 1200) -> str:
    s = text.strip()
    if len(s) <= limit:
        return s
    half = limit // 2
    return f"{s[:half]} ... {s[-half:]}"


def get_gate89_cpu_omp_build_info(build_dir: Path | None = None) -> dict[str, Any]:
    """Return recorded build metadata/diagnostics for ``load_gate89_cpu_omp_extension``."""
    info = _CPU_OMP_EXT_INFO.get(_omp_cache_key(build_dir))
    if info is not None:
        return dict(info)
    return {
        "status": "not_loaded",
        "build_method": None,
        "build_dir": None,
        "extra_cflags": None,
        "extra_ldflags": None,
        "error": None,
        "stderr_snippet": None,
    }


def _record_omp_build_failure(
    key: str,
    *,
    build_method: str,
    build_dir: Path | None,
    extra_cflags: Sequence[str],
    extra_ldflags: Sequence[str],
    reason: str,
    stderr_snippet: str = "",
) -> None:
    clipped = _clip_diagnostic_text(stderr_snippet) if stderr_snippet else ""
    detail = reason if not clipped else f"{reason}: {clipped}"
    _CPU_OMP_EXT_CACHE[key] = None
    _CPU_OMP_EXT_INFO[key] = {
        "status": "failed",
        "build_method": build_method,
        "build_dir": str(build_dir) if build_dir is not None else None,
        "extra_cflags": list(extra_cflags),
        "extra_ldflags": list(extra_ldflags),
        "error": reason,
        "stderr_snippet": clipped or None,
    }
    print(
        f"[gate89] WARNING: C++ OpenMP extension unavailable ({build_method}, build_dir={build_dir}): "
        f"{detail}; falling back to torch_chunked",
        file=sys.stderr,
        flush=True,
    )


def load_gate89_cpu_omp_extension(build_dir: Path | None = None) -> Any | None:
    """Lazily compile the OpenMP host CPU feedback kernel (direct C++20 fallback when ninja is absent)."""
    key = _omp_cache_key(build_dir)
    if key in _CPU_OMP_EXT_CACHE:
        return _CPU_OMP_EXT_CACHE[key]
    extra_cflags, extra_ldflags = _gate89_omp_compile_flags()
    bdir_path: Path | None = None
    build_method = "init"
    try:
        from torch.utils.cpp_extension import include_paths, library_paths, load_inline

        mod_name = "gate89_cpu_feedback_omp_ext"
        bdir_path = _isolated_omp_build_dir(build_dir)

        if shutil.which("ninja"):
            build_method = "torch_load_inline"
            ext = load_inline(
                name=mod_name,
                cpp_sources=[_CPU_OMP_CPP_SOURCE],
                extra_cflags=extra_cflags,
                extra_ldflags=extra_ldflags,
                build_directory=str(bdir_path),
                with_cuda=False,
                verbose=False,
            )
        else:
            build_method = "direct_cxx"
            compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
            if not compiler:
                _record_omp_build_failure(
                    key,
                    build_method=build_method,
                    build_dir=bdir_path,
                    extra_cflags=extra_cflags,
                    extra_ldflags=extra_ldflags,
                    reason="no C++ compiler (g++/clang++/c++) found on PATH",
                )
                return None
            ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
            cpp_path = bdir_path / f"{mod_name}.cpp"
            so_path = bdir_path / f"{mod_name}{ext_suffix}"
            cpp_path.write_text(f"#define TORCH_EXTENSION_NAME {mod_name}\n" + _CPU_OMP_CPP_SOURCE, encoding="utf-8")
            inc_dirs: list[str] = []
            py_inc = sysconfig.get_path("include")
            if py_inc and Path(py_inc).is_dir():
                inc_dirs.append(py_inc)
            for p in include_paths():
                if Path(p).is_dir() and p not in inc_dirs:
                    inc_dirs.append(p)
            lib_dirs = [p for p in library_paths() if Path(p).is_dir()]
            abi_flag = 1 if bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True)) else 0
            cmd = [
                compiler,
                "-shared",
                "-fPIC",
                *extra_cflags,
                f"-D_GLIBCXX_USE_CXX11_ABI={abi_flag}",
                *[f"-I{d}" for d in inc_dirs],
                str(cpp_path),
                "-o",
                str(so_path),
                *[f"-L{lp}" for lp in lib_dirs],
                *[f"-Wl,-rpath,{lp}" for lp in lib_dirs],
                "-lc10",
                "-ltorch",
                "-ltorch_cpu",
                "-ltorch_python",
                *extra_ldflags,
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
            if proc.returncode != 0:
                _record_omp_build_failure(
                    key,
                    build_method=build_method,
                    build_dir=bdir_path,
                    extra_cflags=extra_cflags,
                    extra_ldflags=extra_ldflags,
                    reason=f"{Path(compiler).name} exited with rc={proc.returncode}",
                    stderr_snippet=proc.stderr or proc.stdout or "",
                )
                return None
            spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
            if spec is None or spec.loader is None:
                _record_omp_build_failure(
                    key,
                    build_method=build_method,
                    build_dir=bdir_path,
                    extra_cflags=extra_cflags,
                    extra_ldflags=extra_ldflags,
                    reason=f"could not create import spec for {so_path}",
                )
                return None
            ext = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(ext)
        _CPU_OMP_EXT_CACHE[key] = ext
        _CPU_OMP_EXT_INFO[key] = {
            "status": "loaded",
            "build_method": build_method,
            "build_dir": str(bdir_path),
            "extra_cflags": list(extra_cflags),
            "extra_ldflags": list(extra_ldflags),
            "error": None,
            "stderr_snippet": None,
        }
        return ext
    except Exception as exc:
        _record_omp_build_failure(
            key,
            build_method=build_method,
            build_dir=bdir_path,
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
            reason=type(exc).__name__,
            stderr_snippet=str(exc),
        )
        return None


@torch.no_grad()
def cpu_accumulate_and_select_torch(
    e_q: torch.Tensor,
    e_s: torch.Tensor,
    e_rms: torch.Tensor,
    accum_delta: torch.Tensor,
    valid_counts: torch.Tensor,
    rem_q: torch.Tensor,
    rem_s: torch.Tensor,
    d2h_tile_ids: torch.Tensor,
    delta_rms: torch.Tensor,
    corr_q_out: torch.Tensor,
    corr_s_out: torch.Tensor,
    tile_slot_out: torch.Tensor,
    *,
    k_d2h: int,
    k_h2d: int,
    d2h_bits: int,
    chunk_tiles: int = 256,
) -> int:
    """Chunked PyTorch CPU reference matching ``accumulate_and_select_omp`` with bounded working RAM."""
    n_tiles = int(e_q.shape[0])
    # Step 1: Merge D2H remainders into E_cpu in cache-friendly tile chunks.
    for s0 in range(0, k_d2h, chunk_tiles):
        s1 = min(s0 + chunk_tiles, k_d2h)
        tids = d2h_tile_ids[s0:s1].to(torch.long)
        valid_mask = (tids >= 0) & (tids < n_tiles)
        if not bool(valid_mask.all().item()):
            keep_idx = torch.nonzero(valid_mask, as_tuple=False).squeeze(-1)
            tids = tids[keep_idx]
            rq_chunk = rem_q[s0:s1][keep_idx]
            rs_chunk = rem_s[s0:s1][keep_idx]
        else:
            rq_chunk = rem_q[s0:s1]
            rs_chunk = rem_s[s0:s1]
        if int(tids.numel()) == 0:
            continue

        vc = valid_counts[tids]
        act_t = vc > 0.0
        if not bool(act_t.all().item()):
            tids = tids[act_t]
            rq_chunk = rq_chunk[act_t]
            rs_chunk = rs_chunk[act_t]
            vc = vc[act_t]
        if int(tids.numel()) == 0:
            continue

        eq_f = e_q[tids].float() * e_s[tids].float().unsqueeze(1)
        if d2h_bits == 8:
            rem_f = rq_chunk.float() * rs_chunk.float().unsqueeze(1)
        else:
            pi = rq_chunk.to(torch.int32)
            lo = (pi & 0x0F) - INT4_BIAS
            hi = ((pi >> 4) & 0x0F) - INT4_BIAS
            q4 = torch.stack((lo, hi), dim=-1).reshape(-1, TILE_PIXELS, C_PAIR).float()
            rem_f = q4 * rs_chunk.float().unsqueeze(1)
        merged = eq_f + rem_f
        amax = merged.abs().amax(dim=1)
        s_new_f16 = (amax / INT8_QMAX).clamp(max=FP16_MAX).to(torch.float16)
        s_new_f = s_new_f16.float()
        act = s_new_f > SCALE_FLOOR
        safe_s = torch.where(act, s_new_f, torch.ones_like(s_new_f))
        q_new = torch.where(
            act.unsqueeze(1),
            _round_even_sym(merged / safe_s.unsqueeze(1), INT8_QMAX),
            torch.zeros_like(merged),
        )
        e_q[tids] = q_new.to(torch.int8)
        e_s[tids] = s_new_f16
        dq = q_new * s_new_f.unsqueeze(1)
        sq = (dq * dq).sum(dim=(1, 2), dtype=torch.float64)
        e_rms[tids] = torch.sqrt(sq / (vc.double() * float(C_PAIR)).clamp(min=1.0)).float()

    # Step 2: Activity-gated drift score & deterministic top-K_h2d selection (tie-break by smaller tid).
    tile_slot_out.fill_(-1)
    valid_t = valid_counts > 0.0
    accum_delta.copy_(torch.where(valid_t, accum_delta + delta_rms, torch.zeros_like(accum_delta)))
    scores = (e_rms * accum_delta) / (e_rms + accum_delta + 1e-7)
    valid_ids = torch.nonzero(valid_t, as_tuple=False).squeeze(-1)
    n_valid = int(valid_ids.numel())
    sel_k = min(int(k_h2d), n_valid)
    if sel_k <= 0:
        return 0
    if sel_k == n_valid:
        sel_ids = valid_ids
    else:
        # Stable descending sort by score with ascending tid tie-break.
        v_scores = scores[valid_ids].tolist()
        v_tids = valid_ids.tolist()
        paired = sorted(zip(v_scores, v_tids), key=lambda x: (-x[0], x[1]))
        sel_ids = torch.tensor(sorted(tid for _, tid in paired[:sel_k]), dtype=torch.long)

    # Step 3: Gather sparse H2D packet & zero pushed tiles in E_cpu (exact conservation).
    corr_q_out[:sel_k].copy_(e_q[sel_ids])
    corr_s_out[:sel_k].copy_(e_s[sel_ids])
    tile_slot_out[sel_ids] = torch.arange(sel_k, dtype=torch.int32)
    e_q[sel_ids] = 0
    e_s[sel_ids] = 0
    e_rms[sel_ids] = 0.0
    accum_delta[sel_ids] = 0.0
    return sel_k


# ------------------------------------------------------------------ Persistent Gate 89 State Container


class Gate89FeedbackState:
    """GPU-resident 4-bit ``Z_hat`` + tile-major pinned Host-RAM ``E_cpu`` + drift state."""

    def __init__(
        self,
        n: int,
        c: int,
        device: torch.device,
        *,
        pin_host: bool = True,
    ) -> None:
        if c != C_PAIR:
            raise ValueError(f"Gate89FeedbackState requires C={C_PAIR}, got {c}")
        self.n = int(n)
        self.c = int(c)
        self.nt = ceil_tiles(self.n)
        self.n_tiles = self.nt * self.nt
        self.device = device
        self.pin_host = bool(pin_host and device.type == "cuda")

        # GPU-resident 4-bit Z_hat (~0.508 B/el = 1.02 GiB @ 4k, 4.13 GiB @ 8k).
        self.z_hi = torch.empty((self.n, self.n, HALF_C_PAIR), device=device, dtype=torch.uint8)
        self.s_hi = torch.empty((self.nt, self.nt, self.c), device=device, dtype=torch.float16)
        self.diag_1d = torch.empty((self.n, self.c), device=device, dtype=torch.bfloat16)
        self.mu_stored = torch.zeros((self.c,), device=device, dtype=torch.float32)
        self.mu_next = torch.zeros((self.c,), device=device, dtype=torch.float32)

        # Host-resident tile-major INT8 E_cpu accumulator (32 KiB per tile -> L1/L2 friendly).
        self.e_q = torch.zeros((self.n_tiles, TILE_PIXELS, self.c), dtype=torch.int8)
        self.e_s = torch.zeros((self.n_tiles, self.c), dtype=torch.float16)
        self.e_rms = torch.zeros((self.n_tiles,), dtype=torch.float32)
        self.accum_delta = torch.zeros((self.n_tiles,), dtype=torch.float32)
        self.tile_valid_counts = torch.zeros((self.n_tiles,), dtype=torch.float32)

    @property
    def persistent_gpu_bytes(self) -> int:
        return int(
            self.z_hi.nbytes
            + self.s_hi.nbytes
            + self.diag_1d.nbytes
            + self.mu_stored.nbytes
            + self.mu_next.nbytes
        )

    @property
    def persistent_host_bytes(self) -> int:
        return int(
            self.e_q.nbytes
            + self.e_s.nbytes
            + self.e_rms.nbytes
            + self.accum_delta.nbytes
            + self.tile_valid_counts.nbytes
        )

    @torch.no_grad()
    def init_from_dense_cpu(
        self,
        act_cpu: torch.Tensor,
        pair_mask_cpu: torch.Tensor,
        *,
        band_rows: int = DEFAULT_BAND_ROWS,
    ) -> None:
        """Stream-pack dense CPU BF16 ``[N, N, 128]`` into GPU 4-bit ``Z_hat`` + CPU INT8 ``E_cpu``."""
        step = max(TILE_SPATIAL, (int(band_rows) // TILE_SPATIAL) * TILE_SPATIAL)
        mu_sum = torch.zeros((self.c,), dtype=torch.float64)
        valid_cnt = 0.0
        for r0, r1 in band_bounds(self.n, step):
            mb = pair_mask_cpu[r0:r1] > 0.5
            valid_cnt += float(mb.sum().item())
            sub = act_cpu[r0:r1].float()
            sub = torch.where(mb.unsqueeze(-1), sub, torch.zeros_like(sub))
            mu_sum.add_(sub.sum(dim=(0, 1), dtype=torch.float64))
        mu_f = (mu_sum / max(valid_cnt, 1.0)).float()
        self.mu_stored.copy_(mu_f.to(self.device))
        self.mu_next.copy_(mu_f.to(self.device))

        self.e_q.zero_()
        self.e_s.zero_()
        self.e_rms.zero_()
        self.accum_delta.zero_()
        self.tile_valid_counts.zero_()

        for r0, r1 in band_bounds(self.n, step):
            rb = r1 - r0
            nt_r = ceil_tiles(rb)
            tr0 = r0 // TILE_SPATIAL
            pad_r = nt_r * TILE_SPATIAL - rb
            pad_c = self.nt * TILE_SPATIAL - self.n
            tid0 = tr0 * self.nt
            tid1 = (tr0 + nt_r) * self.nt

            sub = act_cpu[r0:r1].float()
            mb = pair_mask_cpu[r0:r1] > 0.5
            res = torch.where(mb.unsqueeze(-1), sub - mu_f, 0.0).to(torch.bfloat16).float()

            diag_rows = torch.arange(r0, min(r1, self.n))
            if int(diag_rows.numel()) > 0:
                self.diag_1d[diag_rows] = res[diag_rows - r0, diag_rows].to(
                    device=self.device, dtype=torch.bfloat16
                )

            mb_p = torch.nn.functional.pad(mb, (0, pad_c, 0, pad_r), value=False) if (pad_r or pad_c) else mb
            res_p = torch.nn.functional.pad(res, (0, 0, 0, pad_c, 0, pad_r), value=0.0) if (pad_r or pad_c) else res

            g_rows = torch.arange(r0, r0 + nt_r * TILE_SPATIAL)
            g_cols = torch.arange(0, self.nt * TILE_SPATIAL)
            is_diag_p = (g_rows[:, None] == g_cols[None, :]) & (g_rows[:, None] < r1) & (g_cols[None, :] < self.n)
            valid_off_p = mb_p & (~is_diag_p)

            keep_t = mb_p.view(nt_r, TILE_SPATIAL, self.nt, TILE_SPATIAL).permute(0, 2, 1, 3)
            vc_t = keep_t.sum(dim=(2, 3)).float()
            self.tile_valid_counts[tid0:tid1].copy_(vc_t.reshape(-1))

            valid_off_t = valid_off_p.view(nt_r, TILE_SPATIAL, self.nt, TILE_SPATIAL).permute(0, 2, 1, 3)
            res_t = res_p.view(nt_r, TILE_SPATIAL, self.nt, TILE_SPATIAL, self.c).permute(0, 2, 1, 3, 4)
            clean_t = torch.where(valid_off_t.unsqueeze(-1), res_t, 0.0)

            amax_hi = clean_t.abs().amax(dim=(2, 3))
            s_hi_f16 = (amax_hi / INT4_QMAX).clamp(max=FP16_MAX).to(torch.float16)
            s_hi_f = s_hi_f16.float()
            act_hi = s_hi_f > SCALE_FLOOR
            safe_hi = torch.where(act_hi, s_hi_f, torch.ones_like(s_hi_f))
            q_hi = torch.where(
                act_hi[:, :, None, None, :],
                _round_even_sym(clean_t / safe_hi[:, :, None, None, :], INT4_QMAX),
                torch.zeros_like(clean_t),
            )
            q_hi_u4 = (q_hi.to(torch.int32) + INT4_BIAS).view(nt_r, self.nt, TILE_SPATIAL, TILE_SPATIAL, HALF_C_PAIR, 2)
            packed_t = (q_hi_u4[..., 0] | (q_hi_u4[..., 1] << 4)).to(torch.uint8)
            z_hi_band = (
                packed_t.permute(0, 2, 1, 3, 4)
                .reshape(nt_r * TILE_SPATIAL, self.nt * TILE_SPATIAL, HALF_C_PAIR)[:rb, : self.n]
                .contiguous()
            )
            self.z_hi[r0:r1].copy_(z_hi_band.to(self.device))
            self.s_hi[tr0 : tr0 + nt_r].copy_(s_hi_f16.to(self.device))

            rem_t = torch.where(valid_off_t.unsqueeze(-1), clean_t - q_hi * s_hi_f[:, :, None, None, :], 0.0)
            amax_r = rem_t.abs().amax(dim=(2, 3))
            s_r_f16 = (amax_r / INT8_QMAX).clamp(max=FP16_MAX).to(torch.float16)
            s_r_f = s_r_f16.float()
            act_r = s_r_f > SCALE_FLOOR
            safe_r = torch.where(act_r, s_r_f, torch.ones_like(s_r_f))
            q_r = torch.where(
                act_r[:, :, None, None, :],
                _round_even_sym(rem_t / safe_r[:, :, None, None, :], INT8_QMAX),
                torch.zeros_like(rem_t),
            )
            self.e_q[tid0:tid1].copy_(q_r.to(torch.int8).reshape(-1, TILE_PIXELS, self.c))
            self.e_s[tid0:tid1].copy_(s_r_f16.reshape(-1, self.c))

            dq_r = q_r * s_r_f[:, :, None, None, :]
            sq_flat = (dq_r * dq_r).sum(dim=(2, 3, 4), dtype=torch.float64).reshape(-1)
            vc_flat = vc_t.reshape(-1)
            rms_flat = torch.where(
                vc_flat > 0.0,
                torch.sqrt(sq_flat / (vc_flat.double() * float(self.c)).clamp(min=1.0)).float(),
                torch.zeros_like(vc_flat),
            )
            self.e_rms[tid0:tid1].copy_(rms_flat)

    @torch.no_grad()
    def snapshot_cpu(self) -> dict[str, torch.Tensor]:
        return {
            "z_hi": self.z_hi.detach().cpu().clone(),
            "s_hi": self.s_hi.detach().cpu().clone(),
            "diag_1d": self.diag_1d.detach().cpu().clone(),
            "mu_stored": self.mu_stored.detach().cpu().clone(),
            "mu_next": self.mu_next.detach().cpu().clone(),
            "e_q": self.e_q.clone(),
            "e_s": self.e_s.clone(),
            "e_rms": self.e_rms.clone(),
            "accum_delta": self.accum_delta.clone(),
            "tile_valid_counts": self.tile_valid_counts.clone(),
        }

    @torch.no_grad()
    def restore_cpu(self, snap: dict[str, torch.Tensor]) -> None:
        self.z_hi.copy_(snap["z_hi"].to(self.device))
        self.s_hi.copy_(snap["s_hi"].to(self.device))
        self.diag_1d.copy_(snap["diag_1d"].to(self.device))
        self.mu_stored.copy_(snap["mu_stored"].to(self.device))
        self.mu_next.copy_(snap["mu_next"].to(self.device))
        self.e_q.copy_(snap["e_q"])
        self.e_s.copy_(snap["e_s"])
        self.e_rms.copy_(snap["e_rms"])
        self.accum_delta.copy_(snap["accum_delta"])
        self.tile_valid_counts.copy_(snap["tile_valid_counts"])

    @torch.no_grad()
    def reconstruct_dense_cpu(
        self,
        pair_mask_cpu: torch.Tensor,
        *,
        include_e_cpu: bool = True,
        inflight_packets: Sequence[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = (),
    ) -> torch.Tensor:
        """Reconstruct dense ``[N, N, 128]`` BF16 on CPU from ``Z_hat + E_cpu + sum(inflight C)``."""
        out = torch.zeros((self.n, self.n, self.c), dtype=torch.bfloat16)
        z_hi_c = self.z_hi.detach().cpu()
        s_hi_c = self.s_hi.detach().cpu()
        diag_c = self.diag_1d.detach().cpu()
        mu_c = self.mu_stored.detach().cpu().float()
        step = max(TILE_SPATIAL, (DEFAULT_BAND_ROWS // TILE_SPATIAL) * TILE_SPATIAL)
        pad_c = self.nt * TILE_SPATIAL - self.n

        for r0, r1 in band_bounds(self.n, step):
            rb = r1 - r0
            nt_r = ceil_tiles(rb)
            tr0 = r0 // TILE_SPATIAL
            pad_r = nt_r * TILE_SPATIAL - rb
            tid0 = tr0 * self.nt
            tid1 = (tr0 + nt_r) * self.nt

            z_band = z_hi_c[r0:r1]
            z_p = torch.nn.functional.pad(z_band, (0, 0, 0, pad_c, 0, pad_r), value=0) if (pad_r or pad_c) else z_band
            pi = z_p.to(torch.int32)
            q_hi_p = torch.stack(((pi & 0x0F) - INT4_BIAS, ((pi >> 4) & 0x0F) - INT4_BIAS), dim=-1).reshape(
                nt_r, TILE_SPATIAL, self.nt, TILE_SPATIAL, self.c
            ).permute(0, 2, 1, 3, 4).float()
            rec_t = (q_hi_p * s_hi_c[tr0 : tr0 + nt_r].float()[:, :, None, None, :]).to(torch.bfloat16)
            rec = (
                rec_t.permute(0, 2, 1, 3, 4)
                .reshape(nt_r * TILE_SPATIAL, self.nt * TILE_SPATIAL, self.c)[:rb, : self.n]
                .clone()
            )
            diag_rows = torch.arange(r0, min(r1, self.n))
            if int(diag_rows.numel()) > 0:
                rec[diag_rows - r0, diag_rows] = diag_c[diag_rows]

            val = rec.float() + mu_c
            if include_e_cpu:
                e_t = (
                    self.e_q[tid0:tid1].view(nt_r, self.nt, TILE_SPATIAL, TILE_SPATIAL, self.c).float()
                    * self.e_s[tid0:tid1].view(nt_r, self.nt, 1, 1, self.c).float()
                )
                val = val + e_t.permute(0, 2, 1, 3, 4).reshape(
                    nt_r * TILE_SPATIAL, self.nt * TILE_SPATIAL, self.c
                )[:rb, : self.n]

            for t_slot, cq, cs in inflight_packets:
                band_slots = t_slot[tid0:tid1]
                active_local = torch.nonzero(band_slots >= 0, as_tuple=False).squeeze(-1)
                if int(active_local.numel()) > 0:
                    for loc in active_local.tolist():
                        hs = int(band_slots[loc].item())
                        tr_l = loc // self.nt
                        tc_l = loc % self.nt
                        rl0 = tr_l * TILE_SPATIAL
                        rl1 = min(rl0 + TILE_SPATIAL, rb)
                        cl0 = tc_l * TILE_SPATIAL
                        cl1 = min(cl0 + TILE_SPATIAL, self.n)
                        val[rl0:rl1, cl0:cl1] += (
                            cq[hs].view(TILE_SPATIAL, TILE_SPATIAL, self.c)[: rl1 - rl0, : cl1 - cl0].float()
                            * cs[hs].float()
                        )

            keep = pair_mask_cpu[r0:r1] > 0.5
            out[r0:r1] = torch.where(keep.unsqueeze(-1), val, 0.0).to(torch.bfloat16)
        return out


# ------------------------------------------------------------------ Gate 89 Real Async Sparse Feedback Runner


class Gate89AsyncFeedbackRunner:
    """Runs multi-sublayer ``TriMul`` sequence with real GPU NVFP4 compute + async CPU sparse feedback."""

    def __init__(
        self,
        w_out: TriangleMultiplicationWeights,
        w_in: TriangleMultiplicationWeights,
        n: int,
        device: torch.device,
        *,
        arm: Gate89Arm,
        band_rows: int = DEFAULT_BAND_ROWS,
        dispatch_mode: str = "nvfp4_cublaslt_batched",
        ext: Any | None = None,
        workspace: torch.Tensor | None = None,
        use_out_kwarg: bool = False,
        fast_variance: bool = True,
        cpu_omp_ext: Any | None = None,
    ) -> None:
        self.n = int(n)
        self.c = C_PAIR
        self.nt = ceil_tiles(self.n)
        self.n_tiles = self.nt * self.nt
        self.device = device
        self.arm = arm
        self.fast_variance = bool(fast_variance)
        self.dispatch_mode = dispatch_mode
        self.ext = ext
        self.workspace = workspace
        self.use_out_kwarg = bool(use_out_kwarg)
        self.cpu_omp_ext = cpu_omp_ext

        req_b = max(TILE_SPATIAL, (min(int(band_rows), self.n) // TILE_SPATIAL) * TILE_SPATIAL)
        self.band_rows = min(self.n, req_b) if req_b <= self.n else self.n

        # Precompute projection weights and static NVFP4 global scales for Out and In.
        self._params: dict[bool, dict[str, torch.Tensor]] = {}
        for out_flag, w in ((True, w_out), (False, w_in)):
            g_a = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 0::2]).to(device)
            g_b = compute_static_glu_nvfp4_g_scale(w.ln_scale, w.ln_offset, w.w_projection[:, 1::2]).to(device)
            glu_a = torch.stack([w.w_gate[:, 0::2], w.w_projection[:, 0::2]], dim=1).to(
                device=device, dtype=torch.bfloat16
            ).contiguous()
            glu_b = torch.stack([w.w_gate[:, 1::2], w.w_projection[:, 1::2]], dim=1).to(
                device=device, dtype=torch.bfloat16
            ).contiguous()
            self._params[out_flag] = {
                "g_a": g_a,
                "g_b": g_b,
                "g_ab": (g_a * g_b).contiguous(),
                "glu_a": glu_a,
                "glu_b": glu_b,
                "w_out": w.w_output.to(device=device, dtype=torch.bfloat16).contiguous(),
                "w_gating": w.w_gating.to(device=device, dtype=torch.bfloat16).contiguous(),
                "ln_scale": _as_fp32_contig(w.ln_scale.to(device)),
                "ln_offset": _as_fp32_contig(w.ln_offset.to(device)),
                "center_scale": _as_fp32_contig(w.center_scale.to(device)),
                "center_offset": _as_fp32_contig(w.center_offset.to(device)),
            }

        self.k_pad = round_up(self.n, 32)
        self.n_pad, self.kb_pad = nvfp4_scale_shape(self.n, self.k_pad)
        self._plans: dict[int, int] = {}
        self._torch_dispatchers: dict[int, TorchScaledMMDispatcher] = {}
        self._static_bufs: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}

        # Persistent NVFP4 operand-b buffer + band staging.
        self.b_q = torch.empty((self.c, self.n_pad, self.k_pad // 2), device=device, dtype=torch.uint8)
        self.b_s = torch.empty((self.c, self.n_pad, self.kb_pad), device=device, dtype=torch.uint8)
        bounds = band_bounds(self.n, self.band_rows)
        max_rb = max(r1 - r0 for r0, r1 in bounds)
        max_nt_b = ceil_tiles(max_rb)
        self._delta_flat = torch.empty((max_rb * self.n * self.c,), device=device, dtype=torch.bfloat16)
        self._tile_sum_buf = torch.empty((max_nt_b * self.nt, self.c), device=device, dtype=torch.float32)
        self._delta_sq_cg_buf = torch.zeros((self.n_tiles, 4), device=device, dtype=torch.float32)
        self._delta_sq_ref_buf = torch.zeros((self.n_tiles,), device=device, dtype=torch.float32)

        # Ring slot count = lag + 1 so GPU, D2H, CPU, and H2D never collide on any slot.
        self.n_slots = self.arm.lag + 1
        self.k_d2h_cap = (
            self.n_tiles
            if self.arm.d2h_mode == "dense"
            else sum(
                max(1, min(ceil_tiles(r1 - r0) * self.nt, int(math.ceil(self.arm.d2h_top_p * ceil_tiles(r1 - r0) * self.nt))))
                for r0, r1 in bounds
            )
        )
        self.k_h2d_cap = max(1, min(self.n_tiles, int(math.ceil(self.arm.h2d_top_p * self.n_tiles))))

        is_cuda = device.type == "cuda"
        rem_dtype = torch.int8 if self.arm.d2h_bits == 8 else torch.uint8
        rem_cols = self.c if self.arm.d2h_bits == 8 else HALF_C_PAIR

        def _alloc_pin(shape: tuple[int, ...], dtype: torch.dtype) -> torch.Tensor:
            t = torch.zeros(shape, dtype=dtype)
            return t.pin_memory() if is_cuda else t

        # Per-slot GPU + pinned host D2H buffers and H2D sparse correction packet buffers.
        self._d2h_slot_map_gpu = torch.full((self.nt, self.nt), -1, device=device, dtype=torch.int32)
        self._rem_q_gpu = [torch.empty((self.k_d2h_cap, TILE_PIXELS, rem_cols), device=device, dtype=rem_dtype) for _ in range(self.n_slots)]
        self._rem_s_gpu = [torch.empty((self.k_d2h_cap, self.c), device=device, dtype=torch.float16) for _ in range(self.n_slots)]
        self._d2h_ids_gpu = [torch.full((self.k_d2h_cap,), -1, device=device, dtype=torch.int32) for _ in range(self.n_slots)]

        self._rem_q_pin = [_alloc_pin((self.k_d2h_cap, TILE_PIXELS, rem_cols), rem_dtype) for _ in range(self.n_slots)]
        self._rem_s_pin = [_alloc_pin((self.k_d2h_cap, self.c), torch.float16) for _ in range(self.n_slots)]
        self._d2h_ids_pin = [_alloc_pin((self.k_d2h_cap,), torch.int32) for _ in range(self.n_slots)]
        self._delta_rms_pin = [_alloc_pin((self.n_tiles,), torch.float32) for _ in range(self.n_slots)]

        self._corr_q_pin = [_alloc_pin((self.k_h2d_cap, TILE_PIXELS, self.c), torch.int8) for _ in range(self.n_slots)]
        self._corr_s_pin = [_alloc_pin((self.k_h2d_cap, self.c), torch.float16) for _ in range(self.n_slots)]
        self._h2d_slot_pin = [_alloc_pin((self.n_tiles,), torch.int32) for _ in range(self.n_slots)]

        self._corr_q_gpu = [torch.empty((self.k_h2d_cap, TILE_PIXELS, self.c), device=device, dtype=torch.int8) for _ in range(self.n_slots)]
        self._corr_s_gpu = [torch.empty((self.k_h2d_cap, self.c), device=device, dtype=torch.float16) for _ in range(self.n_slots)]
        self._h2d_slot_gpu = [torch.full((self.nt, self.nt), -1, device=device, dtype=torch.int32) for _ in range(self.n_slots)]

        self._executor = concurrent.futures.ThreadPoolExecutor(max_workers=1, thread_name_prefix="g89-cpu-fb")
        if is_cuda:
            self.d2h_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            self.h2d_stream: torch.cuda.Stream | None = torch.cuda.Stream(device=device)
            for b in self._rem_q_gpu + self._rem_s_gpu + self._d2h_ids_gpu:
                b.record_stream(self.d2h_stream)
            for b in self._corr_q_gpu + self._corr_s_gpu + self._h2d_slot_gpu:
                b.record_stream(self.h2d_stream)
        else:
            self.d2h_stream = None
            self.h2d_stream = None

    def _get_band_bufs(self, rb: int) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        r_pad = round_up(rb, 128)
        if r_pad not in self._static_bufs:
            a_q = torch.empty((self.c, r_pad, self.k_pad // 2), device=self.device, dtype=torch.uint8)
            a_s = torch.empty((self.c, r_pad, self.kb_pad), device=self.device, dtype=torch.uint8)
            d_pad = torch.empty((self.c, r_pad, self.n_pad), device=self.device, dtype=torch.bfloat16)
            self._static_bufs[r_pad] = (a_q, a_s, d_pad)
        return self._static_bufs[r_pad]

    def _contract_cuda(self, a_q: torch.Tensor, a_s: torch.Tensor, d_pad: torch.Tensor) -> None:
        r_pad = int(a_q.shape[1])
        m, n, k = r_pad, self.n_pad, self.k_pad
        if self.dispatch_mode == "nvfp4_cublaslt_batched":
            assert self.ext is not None and self.workspace is not None
            if r_pad not in self._plans:
                self._plans[r_pad] = int(
                    self.ext.create_batched_plan(
                        self.c, m, n, k, "bf16", n * k, m * k, m * n, self.b_s, a_s, int(self.workspace.nbytes)
                    )
                )
            self.ext.run_batched_plan(self._plans[r_pad], self.b_q, a_q, self.b_s, a_s, d_pad, self.workspace)
        elif self.dispatch_mode in ("nvfp4_cublaslt_cached_loop", "nvfp4_cublaslt_4stream"):
            assert self.ext is not None and self.workspace is not None
            n_streams = 4 if self.dispatch_mode == "nvfp4_cublaslt_4stream" else 1
            ws_per = int(self.workspace.nbytes) // n_streams
            if r_pad not in self._plans:
                self._plans[r_pad] = int(
                    self.ext.create_channel_plan(m, n, k, "bf16", n_streams, self.b_s[0], a_s[0], ws_per)
                )
            self.ext.run_channel_loop(
                self._plans[r_pad],
                self.c,
                self.b_q,
                a_q,
                self.b_s,
                a_s,
                d_pad,
                self.workspace,
                self.b_q[0].nbytes,
                a_q[0].nbytes,
                self.b_s[0].nbytes,
                a_s[0].nbytes,
                d_pad[0].nbytes,
            )
        elif self.dispatch_mode in ("nvfp4_torch_scaled_mm_loop", "nvfp4_torch_scaled_mm_graphed"):
            if r_pad not in self._torch_dispatchers:
                self._torch_dispatchers[r_pad] = TorchScaledMMDispatcher(
                    self.c,
                    m,
                    n,
                    k,
                    self.device,
                    graphed=(self.dispatch_mode == "nvfp4_torch_scaled_mm_graphed"),
                    use_out_kwarg=self.use_out_kwarg,
                )
            self._torch_dispatchers[r_pad].run(a_q, self.b_q, a_s, self.b_s, d_pad)
        else:
            raise ValueError(f"unsupported dispatch_mode {self.dispatch_mode!r}")

    def _contract_cpu(self, a_q: torch.Tensor, a_s: torch.Tensor, d_pad: torch.Tensor) -> None:
        from benchmarks.kernels._gate72_cublaslt_nvfp4 import dequantize_nvfp4_packed_torch

        r_pad = int(a_q.shape[1])
        ones = torch.ones((self.c,), device=a_q.device, dtype=torch.float32)
        af = dequantize_nvfp4_packed_torch(a_q, a_s, ones, r_pad, self.k_pad)
        bf = dequantize_nvfp4_packed_torch(self.b_q, self.b_s, ones, self.n_pad, self.k_pad)
        d_pad.copy_(torch.bmm(af, bf.transpose(1, 2)).to(torch.bfloat16))

    def _select_band_d2h_tiles(
        self,
        delta_b: torch.Tensor,
        mask_b: torch.Tensor,
        *,
        r0_k: int,
        c0_k: int,
        d2h_cursor: int,
        d2h_ids_gpu: torch.Tensor,
    ) -> int:
        """Assign compact D2H slots for the current band into ``self._d2h_slot_map_gpu``; return new cursor."""
        d0, d1 = int(delta_b.shape[0]), int(delta_b.shape[1])
        nt_r, nt_c = ceil_tiles(d0), ceil_tiles(d1)
        tr0, tc0 = r0_k // TILE_SPATIAL, c0_k // TILE_SPATIAL
        n_band = nt_r * nt_c

        tr_grid = torch.arange(tr0, tr0 + nt_r, device=self.device, dtype=torch.int32)[:, None]
        tc_grid = torch.arange(tc0, tc0 + nt_c, device=self.device, dtype=torch.int32)[None, :]
        band_tids = (tr_grid * self.nt + tc_grid).reshape(-1)

        if self.arm.d2h_mode == "dense":
            k_sel = n_band
            sel_tids = band_tids
        else:
            pad_r = nt_r * TILE_SPATIAL - d0
            pad_c = nt_c * TILE_SPATIAL - d1
            dm = torch.where((mask_b > 0.5).unsqueeze(-1), delta_b.float(), 0.0)
            if pad_r > 0 or pad_c > 0:
                dm = torch.nn.functional.pad(dm, (0, 0, 0, pad_c, 0, pad_r), value=0.0)
            tile_e = dm.view(nt_r, TILE_SPATIAL, nt_c, TILE_SPATIAL, self.c).pow(2).sum(dim=(1, 3, 4)).reshape(-1)
            k_sel = max(1, min(n_band, int(math.ceil(self.arm.d2h_top_p * n_band))))
            # Deterministic selection (tie-break by smaller global tid).
            top_idx = torch.topk(tile_e, k=k_sel, largest=True, sorted=False).indices
            sel_tids = torch.sort(band_tids[top_idx]).values

        slots = torch.arange(d2h_cursor, d2h_cursor + k_sel, device=self.device, dtype=torch.int32)
        self._d2h_slot_map_gpu.view(-1)[sel_tids.long()] = slots
        d2h_ids_gpu[d2h_cursor : d2h_cursor + k_sel].copy_(sel_tids)
        return d2h_cursor + k_sel

    def _cpu_worker_step(
        self,
        state: Gate89FeedbackState,
        slot: int,
        k_d2h: int,
        d2h_done_ev: torch.cuda.Event | None,
        h2d_free_ev: torch.cuda.Event | None,
        launch_h2d: bool,
    ) -> dict[str, Any]:
        """Background host thread: wait on D2H, update E_cpu + select top-p%, and launch async sparse H2D."""
        is_cuda = self.device.type == "cuda"
        if is_cuda and d2h_done_ev is not None:
            d2h_done_ev.synchronize()

        t_cpu0 = time.perf_counter()
        if self.cpu_omp_ext is not None:
            self.cpu_omp_ext.accumulate_and_select_omp(
                state.e_q,
                state.e_s,
                state.e_rms,
                state.accum_delta,
                state.tile_valid_counts,
                self._rem_q_pin[slot],
                self._rem_s_pin[slot],
                self._d2h_ids_pin[slot],
                self._delta_rms_pin[slot],
                self._corr_q_pin[slot],
                self._corr_s_pin[slot],
                self._h2d_slot_pin[slot],
                int(k_d2h),
                int(self.k_h2d_cap),
                int(self.arm.d2h_bits),
            )
            sel_k = int((self._h2d_slot_pin[slot] >= 0).sum().item())
        else:
            sel_k = cpu_accumulate_and_select_torch(
                state.e_q,
                state.e_s,
                state.e_rms,
                state.accum_delta,
                state.tile_valid_counts,
                self._rem_q_pin[slot],
                self._rem_s_pin[slot],
                self._d2h_ids_pin[slot],
                self._delta_rms_pin[slot],
                self._corr_q_pin[slot],
                self._corr_s_pin[slot],
                self._h2d_slot_pin[slot],
                k_d2h=int(k_d2h),
                k_h2d=int(self.k_h2d_cap),
                d2h_bits=int(self.arm.d2h_bits),
            )
        cpu_ms = (time.perf_counter() - t_cpu0) * 1000.0

        h2d_ev: torch.cuda.Event | None = None
        h2d_s0: torch.cuda.Event | None = None
        h2d_s1: torch.cuda.Event | None = None
        h2d_bytes = 0
        if launch_h2d and sel_k > 0:
            h2d_bytes = sel_k * (TILE_PIXELS * self.c + self.c * 2) + self.n_tiles * 4
            if is_cuda:
                assert self.h2d_stream is not None
                with torch.cuda.stream(self.h2d_stream):
                    if h2d_free_ev is not None:
                        self.h2d_stream.wait_event(h2d_free_ev)
                    h2d_s0 = torch.cuda.Event(enable_timing=True)
                    h2d_s1 = torch.cuda.Event(enable_timing=True)
                    h2d_s0.record(self.h2d_stream)
                    self._corr_q_gpu[slot][:sel_k].copy_(self._corr_q_pin[slot][:sel_k], non_blocking=True)
                    self._corr_s_gpu[slot][:sel_k].copy_(self._corr_s_pin[slot][:sel_k], non_blocking=True)
                    self._h2d_slot_gpu[slot].view(-1).copy_(self._h2d_slot_pin[slot], non_blocking=True)
                    h2d_s1.record(self.h2d_stream)
                    h2d_ev = h2d_s1
            else:
                self._corr_q_gpu[slot][:sel_k].copy_(self._corr_q_pin[slot][:sel_k])
                self._corr_s_gpu[slot][:sel_k].copy_(self._corr_s_pin[slot][:sel_k])
                self._h2d_slot_gpu[slot].view(-1).copy_(self._h2d_slot_pin[slot])
        elif launch_h2d:
            if is_cuda:
                assert self.h2d_stream is not None
                with torch.cuda.stream(self.h2d_stream):
                    if h2d_free_ev is not None:
                        self.h2d_stream.wait_event(h2d_free_ev)
                    self._h2d_slot_gpu[slot].fill_(-1)
                    h2d_ev = torch.cuda.Event(enable_timing=True)
                    h2d_ev.record(self.h2d_stream)
            else:
                self._h2d_slot_gpu[slot].fill_(-1)

        return {
            "slot": slot,
            "k_h2d": sel_k,
            "h2d_bytes": h2d_bytes,
            "cpu_ms": cpu_ms,
            "h2d_ev": h2d_ev,
            "h2d_s0": h2d_s0,
            "h2d_s1": h2d_s1,
        }

    @torch.no_grad()
    def run_sequence(
        self,
        state: Gate89FeedbackState,
        pair_mask: torch.Tensor,
        *,
        n_sublayers: int = DEFAULT_SUBLAYERS,
        async_overlap: bool = True,
        profile_stages: bool = False,
        valid_count: float | None = None,
    ) -> dict[str, Any]:
        """Run ``n_sublayers`` alternating ``TriMulOut/In`` sublayers with closed-loop CPU feedback."""
        is_cuda = self.device.type == "cuda"
        pair_mask_t = (
            pair_mask
            if (pair_mask.device == self.device and pair_mask.dtype == torch.bfloat16)
            else pair_mask.to(device=self.device, dtype=torch.bfloat16)
        )
        if valid_count is None:
            valid_count = float((pair_mask > 0.5).sum().item())
        valid_tile_counts_dev = state.tile_valid_counts.to(self.device)
        bounds = band_bounds(self.n, self.band_rows)

        def _mark(stream: torch.cuda.Stream | None = None) -> torch.cuda.Event:
            ev = torch.cuda.Event(enable_timing=True)
            if stream is None:
                ev.record()
            else:
                ev.record(stream)
            return ev

        futures: dict[int, concurrent.futures.Future[dict[str, Any]]] = {}
        sync_results: dict[int, dict[str, Any]] = {}
        h2d_free_ev: list[torch.cuda.Event | None] = [None] * self.n_slots
        d2h_events: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        comp_events: list[tuple[str, torch.cuda.Event, torch.cuda.Event]] = []
        exposed_wait_ms_host = 0.0
        exposed_wait_cuda_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        total_d2h_bytes = 0
        total_h2d_bytes = 0
        total_cpu_ms = 0.0
        h2d_stream_evs: list[tuple[torch.cuda.Event, torch.cuda.Event]] = []
        inflight_packets_cpu: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []

        t_seq0 = time.perf_counter()

        for step in range(int(n_sublayers)):
            outgoing = (step % 2) == 0
            pr = self._params[outgoing]
            slot_out = step % self.n_slots
            mu_stored = state.mu_stored.clone()
            mu_lagged = state.mu_next.clone()

            # Stage-1 (b): GPU-only 4-bit Z_hat -> NVFP4 operand b (ZERO wait on CPU or H2D!).
            eb0 = _mark() if (is_cuda and profile_stages) else None
            if is_cuda:
                project_de0_nvfp4_fused_triton(
                    state.z_hi,
                    state.s_hi,
                    mu_stored,
                    state.diag_1d,
                    pr["ln_scale"],
                    pr["ln_offset"],
                    pr["glu_b"],
                    pair_mask_t,
                    pr["g_b"],
                    band_offset=0,
                    outgoing=outgoing,
                    fast_variance=self.fast_variance,
                    q_out=self.b_q,
                    s_swiz_out=self.b_s,
                )
            else:
                qb, sb = project_de0_nvfp4_reference(
                    state.z_hi,
                    state.s_hi,
                    mu_stored,
                    state.diag_1d,
                    pr["ln_scale"],
                    pr["ln_offset"],
                    pr["glu_b"],
                    pair_mask_t,
                    pr["g_b"],
                    band_offset=0,
                    outgoing=outgoing,
                    fast_variance=self.fast_variance,
                )
                self.b_q.copy_(qb)
                self.b_s.copy_(sb)
            if eb0 is not None:
                comp_events.append(("b_proj_ms", eb0, _mark()))

            # Resolve arrived sparse H2D packet from step - lag right before Stage-4 merge.
            arrived_slot: int | None = None
            h2d_slot_arr: torch.Tensor | None = None
            corr_q_arr: torch.Tensor | None = None
            corr_s_arr: torch.Tensor | None = None
            src_step = step - self.arm.lag

            self._d2h_slot_map_gpu.fill_(-1)
            self._delta_sq_cg_buf.zero_()
            self._delta_sq_ref_buf.zero_()
            d2h_cursor = 0
            mu_sum_acc = torch.zeros((self.c,), device=self.device, dtype=torch.float64)

            for idx, (b0, b1) in enumerate(bounds):
                rb = b1 - b0
                tb0, tb1 = b0 // TILE_SPATIAL, ceil_tiles(b1)
                a_q, a_s, d_pad = self._get_band_bufs(rb)

                if outgoing:
                    z_hi_b = state.z_hi[b0:b1, :]
                    s_hi_b = state.s_hi[tb0:tb1, :]
                    m_b = pair_mask_t[b0:b1, :]
                    delta_b = self._delta_flat[: rb * self.n * self.c].view(rb, self.n, self.c)
                    r0_k, c0_k = b0, 0
                else:
                    z_hi_b = state.z_hi[:, b0:b1]
                    s_hi_b = state.s_hi[:, tb0:tb1]
                    m_b = pair_mask_t[:, b0:b1]
                    delta_b = self._delta_flat[: self.n * rb * self.c].view(self.n, rb, self.c)
                    r0_k, c0_k = 0, b0

                # Stage-1 (a): GPU-only Z_hat -> NVFP4 operand a.
                ea0 = _mark() if (is_cuda and profile_stages) else None
                if is_cuda:
                    project_de0_nvfp4_fused_triton(
                        z_hi_b,
                        state.s_hi,
                        mu_stored,
                        state.diag_1d,
                        pr["ln_scale"],
                        pr["ln_offset"],
                        pr["glu_a"],
                        m_b,
                        pr["g_a"],
                        band_offset=b0,
                        outgoing=outgoing,
                        fast_variance=self.fast_variance,
                        q_out=a_q,
                        s_swiz_out=a_s,
                    )
                else:
                    qa, sa = project_de0_nvfp4_reference(
                        z_hi_b,
                        state.s_hi,
                        mu_stored,
                        state.diag_1d,
                        pr["ln_scale"],
                        pr["ln_offset"],
                        pr["glu_a"],
                        m_b,
                        pr["g_a"],
                        band_offset=b0,
                        outgoing=outgoing,
                        fast_variance=self.fast_variance,
                    )
                    a_q.copy_(qa)
                    a_s.copy_(sa)
                if ea0 is not None:
                    comp_events.append(("a_proj_ms", ea0, _mark()))

                # Stage-2: Blackwell NVFP4 cuBLASLt contraction.
                ec0 = _mark() if (is_cuda and profile_stages) else None
                if is_cuda:
                    self._contract_cuda(a_q, a_s, d_pad)
                else:
                    self._contract_cpu(a_q, a_s, d_pad)
                if ec0 is not None:
                    comp_events.append(("contract_ms", ec0, _mark()))

                # Stage-3: fused de0 epilogue -> delta_b.
                ee0 = _mark() if (is_cuda and profile_stages) else None
                if is_cuda:
                    epilogue_de0_delta_nvfp4_triton(
                        d_pad,
                        z_hi_b,
                        state.s_hi,
                        mu_stored,
                        state.diag_1d,
                        pr["ln_scale"],
                        pr["ln_offset"],
                        pr["center_scale"],
                        pr["center_offset"],
                        pr["w_out"],
                        pr["w_gating"],
                        pr["g_ab"],
                        delta_b,
                        band_offset=b0,
                        outgoing=outgoing,
                        fast_variance=self.fast_variance,
                    )
                else:
                    delta_b.copy_(
                        epilogue_de0_delta_reference(
                            d_pad,
                            z_hi_b,
                            state.s_hi,
                            mu_stored,
                            state.diag_1d,
                            pr["ln_scale"],
                            pr["ln_offset"],
                            pr["center_scale"],
                            pr["center_offset"],
                            pr["w_out"],
                            pr["w_gating"],
                            pr["g_ab"],
                            band_offset=b0,
                            outgoing=outgoing,
                        )
                    )
                if ee0 is not None:
                    comp_events.append(("epilogue_ms", ee0, _mark()))

                # Wait for arrived packet C_{step - lag} right before band-0 Stage-4 (maximizes overlap!).
                if idx == 0 and src_step >= 0:
                    tw0 = time.perf_counter()
                    res_prev = futures.pop(src_step).result() if async_overlap else sync_results.pop(src_step)
                    exposed_wait_ms_host += (time.perf_counter() - tw0) * 1000.0
                    arrived_slot = int(res_prev["slot"])
                    total_cpu_ms += float(res_prev["cpu_ms"])
                    total_h2d_bytes += int(res_prev["h2d_bytes"])
                    if res_prev["h2d_s0"] is not None and res_prev["h2d_s1"] is not None:
                        h2d_stream_evs.append((res_prev["h2d_s0"], res_prev["h2d_s1"]))
                    if is_cuda and res_prev["h2d_ev"] is not None:
                        ew0 = _mark() if profile_stages else None
                        torch.cuda.current_stream(self.device).wait_event(res_prev["h2d_ev"])
                        if ew0 is not None:
                            exposed_wait_cuda_evs.append((ew0, _mark()))
                    if int(res_prev["k_h2d"]) > 0:
                        h2d_slot_arr = self._h2d_slot_gpu[arrived_slot]
                        corr_q_arr = self._corr_q_gpu[arrived_slot]
                        corr_s_arr = self._corr_s_gpu[arrived_slot]

                # Assign D2H slots for this band (dense or top-25% delta-gated sparse D2H).
                d2h_cursor = self._select_band_d2h_tiles(
                    delta_b,
                    m_b,
                    r0_k=r0_k,
                    c0_k=c0_k,
                    d2h_cursor=d2h_cursor,
                    d2h_ids_gpu=self._d2h_ids_gpu[slot_out],
                )

                # Stage-4: fused sparse H2D merge + Z_hat repack + tile-major D2H emit.
                ek0 = _mark() if (is_cuda and profile_stages) else None
                if is_cuda:
                    bsum = gate89_sparse_merge_and_emit_triton(
                        z_hi_b,
                        s_hi_b,
                        state.diag_1d,
                        mu_stored,
                        mu_lagged,
                        delta_b,
                        m_b,
                        self._tile_sum_buf,
                        self._delta_sq_cg_buf,
                        r0=r0_k,
                        c0=c0_k,
                        nt_full=self.nt,
                        h2d_tile_slot=h2d_slot_arr,
                        corr_q=corr_q_arr,
                        corr_s=corr_s_arr,
                        d2h_tile_slot=self._d2h_slot_map_gpu,
                        rem_q_out=self._rem_q_gpu[slot_out],
                        rem_s_out=self._rem_s_gpu[slot_out],
                        d2h_bits=self.arm.d2h_bits,
                    )
                else:
                    bsum = gate89_sparse_merge_and_emit_reference(
                        z_hi_b,
                        s_hi_b,
                        state.diag_1d,
                        mu_stored,
                        mu_lagged,
                        delta_b,
                        m_b,
                        r0=r0_k,
                        c0=c0_k,
                        nt_full=self.nt,
                        h2d_tile_slot=h2d_slot_arr,
                        corr_q=corr_q_arr,
                        corr_s=corr_s_arr,
                        d2h_tile_slot=self._d2h_slot_map_gpu,
                        rem_q_out=self._rem_q_gpu[slot_out],
                        rem_s_out=self._rem_s_gpu[slot_out],
                        delta_sq_full=self._delta_sq_ref_buf,
                        d2h_bits=self.arm.d2h_bits,
                    )
                mu_sum_acc.add_(bsum)
                if ek0 is not None:
                    comp_events.append(("repack_emit_ms", ek0, _mark()))

            # Mark arrived H2D slot free for reuse by future sublayers.
            if is_cuda and arrived_slot is not None:
                h2d_free_ev[arrived_slot] = _mark()

            state.mu_stored.copy_(mu_lagged)
            state.mu_next.copy_((mu_sum_acc / max(valid_count, 1.0)).float())

            # Compute compact [n_tiles] delta_rms vector on GPU (only 1 MB at 8k) and stream D2H.
            delta_sq_tot = self._delta_sq_cg_buf.sum(dim=1) if is_cuda else self._delta_sq_ref_buf
            denom = (valid_tile_counts_dev * float(self.c)).clamp(min=1.0)
            delta_rms_gpu = torch.where(valid_tile_counts_dev > 0.0, torch.sqrt(delta_sq_tot / denom), 0.0)

            k_d2h = int(d2h_cursor)
            rem_row_b = self.c if self.arm.d2h_bits == 8 else HALF_C_PAIR
            total_d2h_bytes += k_d2h * (TILE_PIXELS * rem_row_b + self.c * 2 + 4) + self.n_tiles * 4
            will_consume = (step + self.arm.lag) < int(n_sublayers)

            d2h_done_ev: torch.cuda.Event | None = None
            if is_cuda:
                assert self.d2h_stream is not None
                comp_done = _mark()
                with torch.cuda.stream(self.d2h_stream):
                    self.d2h_stream.wait_event(comp_done)
                    d0_ev = _mark(self.d2h_stream) if profile_stages else None
                    if k_d2h > 0:
                        self._rem_q_pin[slot_out][:k_d2h].copy_(self._rem_q_gpu[slot_out][:k_d2h], non_blocking=True)
                        self._rem_s_pin[slot_out][:k_d2h].copy_(self._rem_s_gpu[slot_out][:k_d2h], non_blocking=True)
                        self._d2h_ids_pin[slot_out][:k_d2h].copy_(self._d2h_ids_gpu[slot_out][:k_d2h], non_blocking=True)
                    self._delta_rms_pin[slot_out].copy_(delta_rms_gpu, non_blocking=True)
                    d2h_done_ev = _mark(self.d2h_stream)
                    if d0_ev is not None:
                        d2h_events.append((d0_ev, d2h_done_ev))
            else:
                if k_d2h > 0:
                    self._rem_q_pin[slot_out][:k_d2h].copy_(self._rem_q_gpu[slot_out][:k_d2h])
                    self._rem_s_pin[slot_out][:k_d2h].copy_(self._rem_s_gpu[slot_out][:k_d2h])
                    self._d2h_ids_pin[slot_out][:k_d2h].copy_(self._d2h_ids_gpu[slot_out][:k_d2h])
                self._delta_rms_pin[slot_out].copy_(delta_rms_gpu)

            if async_overlap:
                futures[step] = self._executor.submit(
                    self._cpu_worker_step,
                    state,
                    slot_out,
                    k_d2h,
                    d2h_done_ev,
                    h2d_free_ev[slot_out],
                    will_consume,
                )
            else:
                sync_results[step] = self._cpu_worker_step(
                    state,
                    slot_out,
                    k_d2h,
                    d2h_done_ev,
                    h2d_free_ev[slot_out],
                    will_consume,
                )

        # Drain remaining tail CPU feedback steps cleanly before stopping the overall timer.
        t_drain0 = time.perf_counter()
        pending_steps = sorted(futures.keys()) if async_overlap else sorted(sync_results.keys())
        for p_step in pending_steps:
            res_tail = futures.pop(p_step).result() if async_overlap else sync_results.pop(p_step)
            total_cpu_ms += float(res_tail["cpu_ms"])
            total_h2d_bytes += int(res_tail["h2d_bytes"])
            sl = int(res_tail["slot"])
            if int(res_tail["k_h2d"]) > 0:
                inflight_packets_cpu.append(
                    (
                        self._h2d_slot_pin[sl].clone(),
                        self._corr_q_pin[sl][: int(res_tail["k_h2d"])].clone(),
                        self._corr_s_pin[sl][: int(res_tail["k_h2d"])].clone(),
                    )
                )
        if is_cuda:
            torch.cuda.synchronize(self.device)
        tail_drain_ms = (time.perf_counter() - t_drain0) * 1000.0
        wall_ms = (time.perf_counter() - t_seq0) * 1000.0

        breakdown: dict[str, Any] = {
            "wall_ms": round(wall_ms, 4),
            "tail_drain_ms": round(tail_drain_ms, 4),
            "raw_cpu_feedback_ms": round(total_cpu_ms, 4),
            "exposed_host_wait_ms": round(exposed_wait_ms_host, 4),
            "d2h_gib": round(total_d2h_bytes / GIB, 4),
            "h2d_gib": round(total_h2d_bytes / GIB, 4),
            "total_pcie_gib": round((total_d2h_bytes + total_h2d_bytes) / GIB, 4),
            "cpu_backend": "cpp_openmp" if self.cpu_omp_ext is not None else "torch_chunked",
            "inflight_packets_cpu": inflight_packets_cpu,
        }
        if is_cuda and profile_stages:
            sums: dict[str, float] = {
                "b_proj_ms": 0.0,
                "a_proj_ms": 0.0,
                "contract_ms": 0.0,
                "epilogue_ms": 0.0,
                "repack_emit_ms": 0.0,
            }
            for key, e0, e1 in comp_events:
                sums[key] += float(e0.elapsed_time(e1))
            raw_d2h_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in d2h_events)
            raw_h2d_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in h2d_stream_evs)
            exposed_cuda_wait_ms = sum(float(e0.elapsed_time(e1)) for e0, e1 in exposed_wait_cuda_evs)
            gpu_compute_ms = sum(sums.values())
            raw_offload_ms = raw_d2h_ms + total_cpu_ms + raw_h2d_ms
            exposed_total_ms = max(exposed_wait_ms_host, exposed_cuda_wait_ms) + tail_drain_ms
            overlap_pct = (
                round(100.0 * max(0.0, 1.0 - exposed_total_ms / raw_offload_ms), 2) if raw_offload_ms > 0.0 else 100.0
            )
            breakdown.update({k: round(v, 4) for k, v in sums.items()})
            breakdown["gpu_compute_ms"] = round(gpu_compute_ms, 4)
            breakdown["raw_d2h_ms"] = round(raw_d2h_ms, 4)
            breakdown["raw_h2d_ms"] = round(raw_h2d_ms, 4)
            breakdown["exposed_cuda_wait_ms"] = round(exposed_cuda_wait_ms, 4)
            breakdown["exposed_feedback_wait_ms"] = round(exposed_total_ms, 4)
            breakdown["overlap_hidden_pct"] = overlap_pct
        return breakdown

    def close(self) -> None:
        self._executor.shutdown(wait=True)
        if self.ext is not None:
            for pid in self._plans.values():
                try:
                    self.ext.destroy_plan(pid)
                except Exception:
                    pass
        self._plans.clear()
        for disp in self._torch_dispatchers.values():
            disp.close()
        self._torch_dispatchers.clear()
        self._static_bufs.clear()


# ------------------------------------------------------------------ Reference Baselines (4-Sublayer Sequence)


def _bf16_seq_run(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w_out: TriangleMultiplicationWeights,
    w_in: TriangleMultiplicationWeights,
    *,
    n_sublayers: int,
    band_rows: int,
) -> torch.Tensor:
    for _ in range(n_sublayers // 2):
        _bf16_pair_run(act, pair_mask, w_out, w_in, band_rows=band_rows)
    if (n_sublayers % 2) == 1:
        _bf16_pair_run(act, pair_mask, w_out, w_out, band_rows=band_rows)
    return act


# ------------------------------------------------------------------ Stage: check (CPU-only) & GPU Pre-Check


@torch.no_grad()
def run_cpu_check() -> dict[str, Any]:
    """Pure-CPU check: VRAM/PCIe math, SMEM caps, aligned & tail sync==async bit-identity, conservation & parity."""
    dev = torch.device("cpu")
    smem = _estimate_gate89_smem_bytes()
    smem_ok = all(v <= RTX4090_SMEM_LIMIT_BYTES for k, v in smem.items() if k != "rtx4090_smem_limit_bytes")
    traffic_table = {
        f"n{n}_{arm.name}": compute_gate89_state_and_traffic(
            n, h2d_top_p=arm.h2d_top_p, d2h_top_p=arm.d2h_top_p, d2h_bits=arm.d2h_bits
        )
        for n in (4096, 8256)
        for arm in GATE89_ARMS
        if arm.kind == "feedback"
    }

    cases_out: dict[str, Any] = {}
    all_ok = smem_ok
    check_arms = ("g89_d1_p20_i8d2h", "g89_d1_p20_i4d2h", "g89_d1_p20_p25d2h", "g89_d2_p20_i4d2h")

    for label, n_tok, b_rows in (("aligned_48_b16", 48, 16), ("tail_50_b32", 50, 32)):
        act, mask, w_out, w_in = _make_outlier_synthetic_input(n_tok, dev, seed=890 + n_tok)
        if n_tok == 50:
            mask[-2:, :] = False
            mask[:, -2:] = False
            act = torch.where(mask.unsqueeze(-1), act, torch.zeros_like(act))

        ref_bf16 = _bf16_seq_run(act.clone(), mask, w_out, w_in, n_sublayers=4, band_rows=b_rows)
        st_init = Gate89FeedbackState(n_tok, C_PAIR, dev, pin_host=False)
        st_init.init_from_dense_cpu(act, mask, band_rows=b_rows)
        snap_init = st_init.snapshot_cpu()

        for arm_name in check_arms:
            arm = GATE89_ARM_MAP[arm_name]
            st_sync = Gate89FeedbackState(n_tok, C_PAIR, dev, pin_host=False)
            st_async = Gate89FeedbackState(n_tok, C_PAIR, dev, pin_host=False)
            runner = Gate89AsyncFeedbackRunner(w_out, w_in, n_tok, dev, arm=arm, band_rows=b_rows)
            try:
                st_sync.restore_cpu(snap_init)
                res_sync = runner.run_sequence(st_sync, mask, n_sublayers=4, async_overlap=False)
                snap_sync = st_sync.snapshot_cpu()

                st_async.restore_cpu(snap_init)
                res_async = runner.run_sequence(st_async, mask, n_sublayers=4, async_overlap=True)
                snap_async = st_async.snapshot_cpu()

                bit_id = all(torch.equal(snap_sync[k], snap_async[k]) for k in snap_sync)

                # Repeat async run to check determinism.
                st_async.restore_cpu(snap_init)
                runner.run_sequence(st_async, mask, n_sublayers=4, async_overlap=True)
                snap_async2 = st_async.snapshot_cpu()
                det2x = all(torch.equal(snap_async[k], snap_async2[k]) for k in snap_async)

                rec_async = st_async.reconstruct_dense_cpu(
                    mask, include_e_cpu=True, inflight_packets=res_async["inflight_packets_cpu"]
                )
                parity = _chunked_rel_rms(rec_async, ref_bf16, mask)
                pad_zero = True
                if n_tok == 50:
                    pad_zero = float(rec_async[~mask].abs().max().item()) == 0.0
                ok = bool(
                    bit_id
                    and det2x
                    and pad_zero
                    and res_async["wall_ms"] > 0.0
                    and res_sync["d2h_gib"] == res_async["d2h_gib"]
                    and math.isfinite(parity["rel_rms"])
                    and parity["rel_rms"] < 0.12
                )
                all_ok = all_ok and ok
                cases_out[f"{label}/{arm_name}"] = {
                    "n": n_tok,
                    "sync_eq_async_bit_identical": bit_id,
                    "det2x": det2x,
                    "pad_zero": pad_zero,
                    "d2h_gib": res_async["d2h_gib"],
                    "h2d_gib": res_async["h2d_gib"],
                    "parity_vs_bf16": parity,
                    "passed": ok,
                }
            finally:
                runner.close()

    return {
        "stage": "check",
        "commit": _git_head(),
        "smem_budget": smem,
        "traffic_table": traffic_table,
        "cases": cases_out,
        "passed": bool(all_ok),
    }


@torch.no_grad()
def _run_gpu_precheck(
    device: torch.device,
    ext: Any | None,
    workspace: torch.Tensor,
    dispatch_mode: str,
    use_out_kwarg: bool,
    cpu_omp_ext: Any | None,
    requested_arms: Sequence[str] = DEFAULT_ARM_NAMES,
) -> dict[str, Any]:
    """Mirror timed calls on GPU (aligned N=64 + padded tail N=50 with masked rows, 2 calls each)."""
    results: dict[str, Any] = {}
    all_ok = True
    precheck_arms = select_gpu_precheck_arms(requested_arms)
    if not precheck_arms:
        precheck_arms = ("g89_d1_p20_i8d2h",)
    for label, n_tok, b_rows in (("precheck_64_b32", 64, 32), ("precheck_tail_50_b32", 50, 32)):
        act_gpu, mask_gpu, w_out, w_in = _make_outlier_synthetic_input(n_tok, device, seed=891 + n_tok)
        if n_tok == 50:
            mask_gpu[-2:, :] = False
            mask_gpu[:, -2:] = False
            act_gpu = torch.where(mask_gpu.unsqueeze(-1), act_gpu, torch.zeros_like(act_gpu))
        act_cpu, mask_cpu = act_gpu.cpu(), mask_gpu.cpu()
        w_out_c = TriangleMultiplicationWeights(**{k: getattr(w_out, k).cpu() for k in w_out.__dataclass_fields__})
        w_in_c = TriangleMultiplicationWeights(**{k: getattr(w_in, k).cpu() for k in w_in.__dataclass_fields__})

        for arm_name in precheck_arms:
            arm = GATE89_ARM_MAP[arm_name]
            st_ref = Gate89FeedbackState(n_tok, C_PAIR, torch.device("cpu"), pin_host=False)
            st_ref.init_from_dense_cpu(act_cpu, mask_cpu, band_rows=b_rows)
            snap_init = st_ref.snapshot_cpu()
            r_ref = Gate89AsyncFeedbackRunner(w_out_c, w_in_c, n_tok, torch.device("cpu"), arm=arm, band_rows=b_rows)
            res_ref = r_ref.run_sequence(st_ref, mask_cpu, n_sublayers=4, async_overlap=False)
            ref_dense = st_ref.reconstruct_dense_cpu(
                mask_cpu, include_e_cpu=True, inflight_packets=res_ref["inflight_packets_cpu"]
            )

            st_gpu = Gate89FeedbackState(n_tok, C_PAIR, device, pin_host=True)
            r_gpu = Gate89AsyncFeedbackRunner(
                w_out,
                w_in,
                n_tok,
                device,
                arm=arm,
                band_rows=b_rows,
                dispatch_mode=dispatch_mode,
                ext=ext,
                workspace=workspace,
                use_out_kwarg=use_out_kwarg,
                cpu_omp_ext=cpu_omp_ext,
            )
            try:
                st_gpu.restore_cpu(snap_init)
                r_gpu.run_sequence(st_gpu, mask_gpu, n_sublayers=4, async_overlap=False)
                snap_s1 = st_gpu.snapshot_cpu()

                st_gpu.restore_cpu(snap_init)
                r_gpu.run_sequence(st_gpu, mask_gpu, n_sublayers=4, async_overlap=False)
                snap_s2 = st_gpu.snapshot_cpu()

                st_gpu.restore_cpu(snap_init)
                res_a1 = r_gpu.run_sequence(st_gpu, mask_gpu, n_sublayers=4, async_overlap=True)
                snap_a1 = st_gpu.snapshot_cpu()

                st_gpu.restore_cpu(snap_init)
                r_gpu.run_sequence(st_gpu, mask_gpu, n_sublayers=4, async_overlap=True)
                snap_a2 = st_gpu.snapshot_cpu()

                sync_det = all(torch.equal(snap_s1[k], snap_s2[k]) for k in snap_s1)
                async_det = all(torch.equal(snap_a1[k], snap_a2[k]) for k in snap_a1)
                sync_eq_async = all(torch.equal(snap_s1[k], snap_a1[k]) for k in snap_s1)
                gpu_dense = st_gpu.reconstruct_dense_cpu(
                    mask_cpu, include_e_cpu=True, inflight_packets=res_a1["inflight_packets_cpu"]
                )
                vs_cpu = _chunked_rel_rms(gpu_dense, ref_dense, mask_cpu)
                ok = bool(sync_det and async_det and sync_eq_async and vs_cpu["rel_rms"] < 0.02)
                all_ok = all_ok and ok
                results[f"{label}/{arm_name}"] = {
                    "sync_det2x": sync_det,
                    "async_det2x": async_det,
                    "sync_eq_async_bit_identical": sync_eq_async,
                    "vs_cpu_ref": vs_cpu,
                    "passed": ok,
                }
            finally:
                r_gpu.close()
                r_ref.close()
    return {"passed": all_ok, "cases": results}


# ------------------------------------------------------------------ GPU Benchmark Driver


def _time_arm_wall(
    reset_fn: Callable[[], None],
    run_fn: Callable[[], Any],
    *,
    device: torch.device,
    warmup: int,
    repeats: int,
) -> dict[str, Any]:
    for _ in range(warmup):
        reset_fn()
        run_fn()
    torch.cuda.synchronize(device)
    times: list[float] = []
    for _ in range(repeats):
        reset_fn()
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        run_fn()
        torch.cuda.synchronize(device)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        if dt_ms <= 0.0:
            raise RuntimeError(f"non-positive measured time: {dt_ms}")
        times.append(dt_ms)
    return _summarize_times(times, warmup)


def run_gpu_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("Gate 89 --stage all requires an available CUDA GPU")

    arms = validate_arms([x.strip() for x in args.arms.split(",") if x.strip()])
    cases = [x.strip() for x in args.cases.split(",") if x.strip()]
    ext_dir = Path(args.ext_build_dir) if args.ext_build_dir else None

    # Resolve SM120 NVFP4 cuBLASLt extension & dispatch mode (exact Gate 72 / 81A path).
    workspace = torch.empty((4 * 32 * 1024 * 1024,), device=device, dtype=torch.uint8)
    ext, _ext_info = load_gate72_cublaslt_extension(build_dir=ext_dir)
    nonuniform_verify = verify_nvfp4_nonuniform_scales(ext, device, workspace)
    batched_verify = verify_cublaslt_batched_per_channel_scales(ext, device, workspace)
    use_out_kwarg = bool(nonuniform_verify.get("torch_scaled_mm", {}).get("supports_out_kwarg", False))
    if ext is not None and nonuniform_verify.get("cublaslt", {}).get("status") == "verified":
        dispatch_mode = (
            "nvfp4_cublaslt_batched"
            if batched_verify.get("status") == "verified"
            else "nvfp4_cublaslt_cached_loop"
        )
    elif nonuniform_verify.get("torch_scaled_mm", {}).get("status") == "verified":
        dispatch_mode = "nvfp4_torch_scaled_mm_loop"
    else:
        raise RuntimeError("No working Blackwell SM120 NVFP4 GEMM dispatcher available on this GPU")

    cpu_omp_ext = load_gate89_cpu_omp_extension(build_dir=ext_dir) if args.use_cpp_omp else None
    cpu_omp_info = (
        get_gate89_cpu_omp_build_info(build_dir=ext_dir)
        if args.use_cpp_omp
        else {
            "status": "disabled",
            "build_method": None,
            "build_dir": None,
            "extra_cflags": None,
            "extra_ldflags": None,
            "error": None,
            "stderr_snippet": None,
        }
    )
    precheck = _run_gpu_precheck(device, ext, workspace, dispatch_mode, use_out_kwarg, cpu_omp_ext, requested_arms=arms)
    if not precheck["passed"]:
        raise RuntimeError(f"Gate 89 GPU precheck failed: {json.dumps(precheck, indent=2)}")
    omp_detail = f"omp={cpu_omp_ext is not None}"
    if cpu_omp_ext is not None and cpu_omp_info.get("build_method"):
        omp_detail += f" ({cpu_omp_info['build_method']})"
    elif args.use_cpp_omp and cpu_omp_info.get("error"):
        omp_detail += f" (fallback_reason={cpu_omp_info['error']})"
    print(f"[gate89] GPU precheck passed ({len(precheck['cases'])} cases, dispatch={dispatch_mode}, {omp_detail})", flush=True)

    pci_bus = _active_pci_bus_id(device)
    occupancy = _query_node_gpu_occupancy()
    case_results: dict[str, Any] = {}

    for case_name in cases:
        if args.synthetic:
            n_syn = 4096 if "4k" in case_name else (8256 if "8k" in case_name else 2048)
            act_dev, mask_dev, w_out, w_in = _make_outlier_synthetic_input(n_syn, device, seed=899)
            act_cpu, mask_cpu = act_dev.cpu(), mask_dev.cpu()
            del act_dev, mask_dev
            input_source = "generated_input_synthetic"
        else:
            cdir = Path(args.prepared_dir) / case_name
            if not cdir.is_dir():
                raise FileNotFoundError(f"Prepared case dir not found: {cdir}")
            w_path = Path(args.weights) if args.weights else None
            act_dev, mask_dev, w_out, w_in = load_real_af3_block0_input(cdir, w_path, device)
            act_cpu = act_dev.detach().cpu().contiguous()
            mask_cpu = mask_dev.detach().cpu().contiguous()
            del act_dev, mask_dev
            gc.collect()
            torch.cuda.empty_cache()
            input_source = "real_af3_block0"

        n_tok = int(act_cpu.shape[0])
        mask_gpu = mask_cpu.to(device=device, dtype=torch.bfloat16)
        valid_cnt = float((mask_cpu > 0.5).sum().item())
        arm_rows: dict[str, Any] = {}
        bf16_ref_cpu: torch.Tensor | None = None
        bf16_med_ms: float | None = None
        shared_snap_init: dict[str, torch.Tensor] | None = None
        print(f"[gate89] case={case_name} tokens={n_tok} source={input_source} arms={arms}", flush=True)

        for arm_name in arms:
            arm = GATE89_ARM_MAP[arm_name]
            gc.collect()
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats(device)
            tel_pre = _query_gpu_telemetry(pci_bus)

            if arm.kind == "bf16":
                act_buf = act_cpu.to(device)
                timing = _time_arm_wall(
                    lambda: act_buf.copy_(act_cpu),
                    lambda: _bf16_seq_run(act_buf, mask_gpu, w_out, w_in, n_sublayers=args.sublayers, band_rows=args.band_rows),
                    device=device,
                    warmup=args.warmup,
                    repeats=args.repeats,
                )
                peak_alloc = int(torch.cuda.max_memory_allocated(device))
                peak_res = int(torch.cuda.max_memory_reserved(device))
                bf16_ref_cpu = act_buf.detach().cpu().clone()
                bf16_med_ms = float(timing["median_ms"])
                del act_buf
                tel_post = _query_gpu_telemetry(pci_bus)
                arm_rows[arm_name] = {
                    "timing": timing,
                    "speedup_vs_bf16": 1.0,
                    "peak_allocated_gib": round(peak_alloc / GIB, 4),
                    "peak_reserved_gib": round(peak_res / GIB, 4),
                    "persistent_gpu_gib": round((n_tok * n_tok * C_PAIR * 2) / GIB, 4),
                    "persistent_host_gib": 0.0,
                    "telemetry_pre": tel_pre,
                    "telemetry_post": tel_post,
                }
                print(
                    f"[gate89] {case_name}/{arm_name}: med={timing['median_ms']:.2f}ms sp=1.00x peak={peak_alloc / GIB:.2f}GiB",
                    flush=True,
                )
            elif arm.kind == "nvfp4_bf16":
                act_buf = act_cpu.to(device)
                r_out = NVFP4TriMulRunner(
                    w_out,
                    act_buf,
                    dispatch_mode=dispatch_mode,
                    band_rows=args.band_rows,
                    outgoing=True,
                    ext=ext,
                    workspace=workspace,
                    use_out_kwarg=use_out_kwarg,
                    excise_w1=False,
                    fused_stages=True,
                )
                r_in = NVFP4TriMulRunner(
                    w_in,
                    act_buf,
                    dispatch_mode=dispatch_mode,
                    band_rows=args.band_rows,
                    outgoing=False,
                    ext=ext,
                    workspace=workspace,
                    use_out_kwarg=use_out_kwarg,
                    excise_w1=False,
                    fused_stages=True,
                )
                try:
                    def _run_nvfp4_seq() -> None:
                        for s in range(args.sublayers):
                            (r_out if (s % 2 == 0) else r_in).run(act_buf, mask_gpu, residual=True)

                    timing = _time_arm_wall(
                        lambda: act_buf.copy_(act_cpu),
                        _run_nvfp4_seq,
                        device=device,
                        warmup=args.warmup,
                        repeats=args.repeats,
                    )
                    peak_alloc = int(torch.cuda.max_memory_allocated(device))
                    peak_res = int(torch.cuda.max_memory_reserved(device))
                    parity = _chunked_rel_rms(act_buf.detach().cpu(), bf16_ref_cpu, mask_cpu) if bf16_ref_cpu is not None else None
                finally:
                    r_out.close()
                    r_in.close()
                    del act_buf
                tel_post = _query_gpu_telemetry(pci_bus)
                arm_rows[arm_name] = {
                    "timing": timing,
                    "speedup_vs_bf16": _ratio(bf16_med_ms, timing["median_ms"]) if bf16_med_ms else None,
                    "peak_allocated_gib": round(peak_alloc / GIB, 4),
                    "peak_reserved_gib": round(peak_res / GIB, 4),
                    "persistent_gpu_gib": round((n_tok * n_tok * C_PAIR * 2) / GIB, 4),
                    "persistent_host_gib": 0.0,
                    "parity_vs_bf16": parity,
                    "telemetry_pre": tel_pre,
                    "telemetry_post": tel_post,
                }
                sp_nv = arm_rows[arm_name]["speedup_vs_bf16"]
                print(
                    f"[gate89] {case_name}/{arm_name}: med={timing['median_ms']:.2f}ms sp={sp_nv}x peak={peak_alloc / GIB:.2f}GiB",
                    flush=True,
                )
            else:
                st = Gate89FeedbackState(n_tok, C_PAIR, device, pin_host=True)
                if shared_snap_init is None:
                    t_init0 = time.perf_counter()
                    st.init_from_dense_cpu(act_cpu, mask_cpu, band_rows=args.band_rows)
                    shared_snap_init = st.snapshot_cpu()
                    print(f"[gate89] {case_name} init_from_dense_cpu done in {time.perf_counter() - t_init0:.2f}s", flush=True)
                else:
                    st.restore_cpu(shared_snap_init)
                snap_init = shared_snap_init
                runner = Gate89AsyncFeedbackRunner(
                    w_out,
                    w_in,
                    n_tok,
                    device,
                    arm=arm,
                    band_rows=args.band_rows,
                    dispatch_mode=dispatch_mode,
                    ext=ext,
                    workspace=workspace,
                    use_out_kwarg=use_out_kwarg,
                    cpu_omp_ext=cpu_omp_ext,
                )
                try:
                    # 5x determinism check on GPU before timing (streamed against det_ref to keep RAM bounded).
                    det_ref: dict[str, torch.Tensor] | None = None
                    det5x = True
                    for _ in range(5):
                        st.restore_cpu(snap_init)
                        runner.run_sequence(st, mask_gpu, n_sublayers=args.sublayers, async_overlap=True)
                        cur_snap = st.snapshot_cpu()
                        if det_ref is None:
                            det_ref = cur_snap
                        else:
                            det5x = det5x and all(torch.equal(det_ref[k], cur_snap[k]) for k in det_ref)
                            del cur_snap
                    del det_ref

                    # Timed steady stretch (resets outside timer).
                    torch.cuda.reset_peak_memory_stats(device)
                    timing = _time_arm_wall(
                        lambda: st.restore_cpu(snap_init),
                        lambda: runner.run_sequence(
                            st, mask_gpu, n_sublayers=args.sublayers, async_overlap=True, valid_count=valid_cnt
                        ),
                        device=device,
                        warmup=args.warmup,
                        repeats=args.repeats,
                    )
                    peak_alloc = int(torch.cuda.max_memory_allocated(device))
                    peak_res = int(torch.cuda.max_memory_reserved(device))

                    # Separate instrumented stage-profiled pass (does not perturb timed stretch).
                    st.restore_cpu(snap_init)
                    prof = runner.run_sequence(
                        st,
                        mask_gpu,
                        n_sublayers=args.sublayers,
                        async_overlap=True,
                        profile_stages=True,
                        valid_count=valid_cnt,
                    )
                    rec_cpu = st.reconstruct_dense_cpu(
                        mask_cpu, include_e_cpu=True, inflight_packets=prof.pop("inflight_packets_cpu")
                    )
                    parity = _chunked_rel_rms(rec_cpu, bf16_ref_cpu, mask_cpu) if bf16_ref_cpu is not None else None
                    del rec_cpu
                finally:
                    runner.close()
                tel_post = _query_gpu_telemetry(pci_bus)
                arm_rows[arm_name] = {
                    "arm_config": {
                        "lag": arm.lag,
                        "h2d_top_p": arm.h2d_top_p,
                        "d2h_mode": arm.d2h_mode,
                        "d2h_top_p": arm.d2h_top_p,
                        "d2h_bits": arm.d2h_bits,
                    },
                    "det5x": det5x,
                    "timing": timing,
                    "speedup_vs_bf16": _ratio(bf16_med_ms, timing["median_ms"]) if bf16_med_ms else None,
                    "stage_profile": prof,
                    "peak_allocated_gib": round(peak_alloc / GIB, 4),
                    "peak_reserved_gib": round(peak_res / GIB, 4),
                    "persistent_gpu_gib": round(st.persistent_gpu_bytes / GIB, 4),
                    "persistent_host_gib": round(st.persistent_host_bytes / GIB, 4),
                    "parity_vs_bf16": parity,
                    "telemetry_pre": tel_pre,
                    "telemetry_post": tel_post,
                }
                print(
                    f"[gate89] {case_name}/{arm_name}: med={timing['median_ms']:.2f}ms "
                    f"sp={arm_rows[arm_name]['speedup_vs_bf16']}x peak={peak_alloc / GIB:.2f}GiB det5x={det5x}",
                    flush=True,
                )

        case_results[case_name] = {
            "tokens": n_tok,
            "sublayers": int(args.sublayers),
            "band_rows": int(args.band_rows),
            "input_source": input_source,
            "generated_input": bool(args.synthetic),
            "arms": arm_rows,
        }

    return {
        "gate": "gate89_async_sparse_feedback_l4",
        "stage": "all",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "pci_bus_id": pci_bus,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated",
        "dispatch_mode": dispatch_mode,
        "cpu_omp_compiled": cpu_omp_ext is not None,
        "cpu_omp_build_info": cpu_omp_info,
        "node_occupancy": occupancy,
        "precheck": precheck,
        "cases": case_results,
    }


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=("check", "all"), default="check")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES))
    p.add_argument("--arms", default=",".join(DEFAULT_ARM_NAMES))
    p.add_argument("--sublayers", type=int, default=DEFAULT_SUBLAYERS)
    p.add_argument("--band-rows", type=int, default=DEFAULT_BAND_ROWS)
    p.add_argument("--warmup", type=int, default=2)
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--ext-build-dir", type=Path, default=None)
    p.add_argument("--device", default="cpu")
    p.add_argument("--synthetic", action="store_true")
    p.add_argument("--use-cpp-omp", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        res = run_cpu_check()
    else:
        res = run_gpu_benchmark(args)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=2, sort_keys=True), encoding="utf-8")
    print(json.dumps(res, indent=2, sort_keys=True), flush=True)
    if args.stage == "check":
        return 0 if res["passed"] else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
