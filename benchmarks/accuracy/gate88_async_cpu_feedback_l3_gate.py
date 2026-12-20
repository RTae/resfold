"""Gate 88 (Decision 88a): Closed-Loop Async & Sparse CPU-Feedback Folding (Level-3 Falsification Probe).

Standalone Level-3 harness strictly outside ``src/`` testing an Approximate-then-Correct
closed-loop GPU-CPU feedback architecture for mutable 2D pair states in AlphaFold 3 and Boltz-2:

  1. GPU Approximate Pass (Zero H2D Forward Stall):
     Forward operators (raw native NVFP4 ``TriMul`` or ``4/6`` ``(r, c)`` NVFP4 ``TriMul``,
     ``FP8 E4M3`` ``TriAttn``, and ``PairTransition``) read strictly from the GPU-resident 4-bit
     pair state ``Z_hat``.
  2. Async CPU Residual Accumulation & Drift Estimator:
     Each sublayer streams its rounding remainder ``r_t`` asynchronously to host RAM, where the
     CPU maintains the exact ``INT8`` residual buffer ``E_cpu`` and scores each ``16 x 16`` tile
     by accumulated drift energy.
  3. Selective Delayed Feedback Push (``Correct Later``):
     With pipeline lag ``d >= 0`` sublayers, the CPU pushes sparse corrections ``C_t`` back to
     the GPU only for selected tiles (dense ``100%``, budgeted ``top-p%``, or scale-invariant
     event-driven drift trigger ``rms(E_cpu[b]) >= tau * mean_rem_rms``) and zeroes those tiles
     in ``E_cpu`` while leaving unselected tiles to keep accumulating on CPU.

Exact Conservation Law (proven in unit tests for any lag ``d >= 0`` and any selector ``S``):
    ``Z_hat_T + E_cpu_T + sum(inflight C) == Z_0 + sum(delta_t)`` (up to host INT8 precision).

Emulates storage, delayed sparse H2D packets, and compute precision numerically on GPU buffers
for Level-3 accuracy, covalent geometry, and H2D/D2H sparsity telemetry only (zero Level-4
wall-time or VRAM claims).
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
import contextlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import deque  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84  # noqa: E402
from benchmarks.accuracy import gate85_polymer_4bit_l3_gate as gate85  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "fold", "score")
VALID_SELECT_MODES: tuple[str, ...] = ("dense", "top_p", "event_ratio", "drift_ratio")
VALID_D2H_MODES: tuple[str, ...] = ("dense", "top_p")
VALID_TRIMUL_MODES: tuple[str, ...] = ("raw_nvfp4", "rc46_nvfp4", "w16_nvfp4", "bf16")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_TILE_SIZE: int = 16


@dataclass(frozen=True)
class Gate88Arm:
    name: str
    lag: int = 1
    select_mode: str = "top_p"
    select_param: float = 0.20
    trimul_mode: str = "raw_nvfp4"
    band_w: int = 16
    host_bits: int = 8
    tile_size: int = DEFAULT_TILE_SIZE
    d2h_mode: str = "dense"
    d2h_param: float = 1.0
    d2h_bits: int = 0
    is_ctrl: bool = False

    def __post_init__(self) -> None:
        if self.lag < 0:
            raise ValueError(f"lag must be >= 0, got {self.lag}")
        if self.select_mode not in VALID_SELECT_MODES:
            raise ValueError(f"invalid select_mode={self.select_mode!r}")
        if self.select_mode == "top_p" and not (0.0 < self.select_param <= 1.0):
            raise ValueError(f"top_p select_param must lie in (0, 1], got {self.select_param}")
        if self.select_mode in ("event_ratio", "drift_ratio") and self.select_param <= 0.0:
            raise ValueError(f"{self.select_mode} select_param must be > 0, got {self.select_param}")
        if self.trimul_mode not in VALID_TRIMUL_MODES:
            raise ValueError(f"invalid trimul_mode={self.trimul_mode!r}")
        if self.band_w < -1:
            raise ValueError(f"band_w must be >= -1, got {self.band_w}")
        if self.host_bits not in (4, 8, 32):
            raise ValueError(f"host_bits must be 4, 8, or 32, got {self.host_bits}")
        if self.tile_size <= 0:
            raise ValueError(f"tile_size must be > 0, got {self.tile_size}")
        if self.d2h_mode not in VALID_D2H_MODES:
            raise ValueError(f"invalid d2h_mode={self.d2h_mode!r}")
        if self.d2h_mode == "top_p" and not (0.0 < self.d2h_param <= 1.0):
            raise ValueError(f"top_p d2h_param must lie in (0, 1], got {self.d2h_param}")
        if self.d2h_bits not in (0, 4, 8, 32):
            raise ValueError(f"d2h_bits must be 0, 4, 8, or 32, got {self.d2h_bits}")


GATE88_ARMS: tuple[Gate88Arm, ...] = (
    Gate88Arm("ctrl_bf16", lag=0, select_mode="dense", select_param=1.0, trimul_mode="bf16", is_ctrl=True),
    # Sync baseline + async lag=1 dense with raw native NVFP4 TriMul (2.07x @8k)
    Gate88Arm("fb_d0_p100_raw_tm", lag=0, select_mode="dense", select_param=1.0, trimul_mode="raw_nvfp4"),
    Gate88Arm("fb_d1_p100_raw_tm", lag=1, select_mode="dense", select_param=1.0, trimul_mode="raw_nvfp4"),
    # Sparse top-p% tile CPU->GPU feedback push with async lag=1 + raw NVFP4 TriMul
    Gate88Arm("fb_d1_p20_raw_tm", lag=1, select_mode="top_p", select_param=0.20, trimul_mode="raw_nvfp4"),
    Gate88Arm("fb_d1_p10_raw_tm", lag=1, select_mode="top_p", select_param=0.10, trimul_mode="raw_nvfp4"),
    Gate88Arm("fb_d1_p05_raw_tm", lag=1, select_mode="top_p", select_param=0.05, trimul_mode="raw_nvfp4"),
    # Scale-invariant event-driven drift triggers (legacy ev125 + unit-consistent drift_ratio dr150)
    Gate88Arm("fb_d1_ev125_raw_tm", lag=1, select_mode="event_ratio", select_param=1.25, trimul_mode="raw_nvfp4"),
    Gate88Arm("fb_d1_dr150_raw_tm", lag=1, select_mode="drift_ratio", select_param=1.50, trimul_mode="raw_nvfp4"),
    # Longer async lags (2 sublayers and 5 sublayers = 1 full Pairformer block)
    Gate88Arm("fb_d2_p20_raw_tm", lag=2, select_mode="top_p", select_param=0.20, trimul_mode="raw_nvfp4"),
    Gate88Arm("fb_d5_p20_raw_tm", lag=5, select_mode="top_p", select_param=0.20, trimul_mode="raw_nvfp4"),
    # TriMul A/B under identical d=1, p=20% async sparse feedback: (r,c)+4/6 (W=-1) and W=16
    Gate88Arm("fb_d1_p20_rc46_tm", lag=1, select_mode="top_p", select_param=0.20, trimul_mode="rc46_nvfp4"),
    Gate88Arm("fb_d1_p20_w16_tm", lag=1, select_mode="top_p", select_param=0.20, trimul_mode="w16_nvfp4"),
    # Gate 88B: Z_hat band-heuristic removal (pure uniform 4-bit band_w=-1; 1D self-diagonal band_w=0)
    Gate88Arm("fb_d1_p20_znone_raw_tm", lag=1, select_mode="top_p", select_param=0.20, trimul_mode="raw_nvfp4", band_w=-1),
    Gate88Arm("fb_d1_p20_zdiag_raw_tm", lag=1, select_mode="top_p", select_param=0.20, trimul_mode="raw_nvfp4", band_w=0),
    # Gate 88B: Bidirectional PCIe sparsity (INT4 compressed D2H 2x cut; sparse top-25% D2H 4x cut)
    Gate88Arm("fb_d1_p20_d2hi4_raw_tm", lag=1, select_mode="top_p", select_param=0.20, trimul_mode="raw_nvfp4", d2h_bits=4),
    Gate88Arm(
        "fb_d1_p20_d2hp25_raw_tm",
        lag=1,
        select_mode="top_p",
        select_param=0.20,
        trimul_mode="raw_nvfp4",
        d2h_mode="top_p",
        d2h_param=0.25,
    ),
)
GATE88_ARM_MAP: dict[str, Gate88Arm] = {a.name: a for a in GATE88_ARMS}
DEFAULT_SCREEN_ARMS: tuple[str, ...] = (
    "fb_d1_p100_raw_tm",
    "fb_d1_p20_raw_tm",
    "fb_d1_p10_raw_tm",
    "fb_d1_ev125_raw_tm",
)
GATE88B_SCREEN_ARMS: tuple[str, ...] = (
    "fb_d1_p20_znone_raw_tm",
    "fb_d1_p20_zdiag_raw_tm",
    "fb_d1_p20_d2hi4_raw_tm",
    "fb_d1_p20_d2hp25_raw_tm",
    "fb_d1_dr150_raw_tm",
)


def _dir_arm_label(arm_name: str) -> str:
    return gate83._dir_arm_label(arm_name)


def validate_arms(arms: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in arms:
        a = "ctrl_bf16" if raw in ("ctrl_bf16", "control_bf16") else str(raw)
        if a not in GATE88_ARM_MAP:
            raise ValueError(f"unsupported arm {raw!r}; expected subset of {tuple(GATE88_ARM_MAP)}")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError("--arms must specify at least one arm")
    return out


# ------------------------------------------------------------------ Exact Async & Sparse Feedback State Manager


def _quantize_host_residual(rem_cnn: torch.Tensor, *, host_bits: int) -> torch.Tensor:
    """Quantize residual chunk ``[Cc, N, N]`` to host storage precision (INT4/INT8 1x16 or exact FP32)."""
    if host_bits == 32:
        return rem_cnn.to(torch.float32)
    qmax = gate85._epilogue_qmax(host_bits)
    return gate85._quantize_int_1x16_torch(rem_cnn, qmax=qmax)


def _select_tile_mask(
    tile_rms: torch.Tensor,
    valid_tile_mask: torch.Tensor,
    *,
    select_mode: str,
    select_param: float,
    step_rem_rms_mean: float,
) -> torch.Tensor:
    """Return boolean ``[nt, nt]`` mask of tiles to push from CPU to GPU this step."""
    if select_mode == "dense":
        return valid_tile_mask.clone()

    n_valid = int(valid_tile_mask.sum().item())
    if n_valid == 0:
        return torch.zeros_like(valid_tile_mask)

    if select_mode == "top_p":
        k = max(1, min(n_valid, int(math.ceil(select_param * n_valid))))
        scores = torch.where(valid_tile_mask, tile_rms, torch.full_like(tile_rms, -1.0)).reshape(-1)
        topk_idx = torch.topk(scores, k=k, largest=True, sorted=False).indices
        sel = torch.zeros_like(scores, dtype=torch.bool)
        sel[topk_idx] = True
        sel = sel.view_as(valid_tile_mask) & valid_tile_mask
        return sel

    # select_mode in ("event_ratio", "drift_ratio"): push valid tiles whose score >= tau * step_rem_rms_mean.
    thresh = float(select_param) * max(float(step_rem_rms_mean), 1e-7)
    return valid_tile_mask & (tile_rms >= thresh)


class _AsyncCPUFeedbackStateManager:
    """Emulates closed-loop GPU 4-bit base + delayed sparse CPU residual feedback.

    Maintains:
      - ``z_fwd_nnc`` (BF16): GPU-resident 4-bit base read by all forward ops (zero H2D forward stall).
      - ``e_cpu_nnc`` (FP16 or FP32): CPU-side accumulated residual store (quantized at ``host_bits``).
      - ``inflight_queue`` (deque of length ``lag``): compact sparse/dense H2D correction packets in transit.

    Exact conservation holds at every step:
      ``z_fwd + e_cpu + sum(inflight) == Z_0 + sum(delta_t)`` (exact in FP32 when ``host_bits=32``).
    """

    def __init__(
        self,
        pair_nnc: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        band_w: int,
        lag: int,
        select_mode: str,
        select_param: float,
        host_bits: int,
        tile_size: int,
        use_triton: bool,
        c_chunk: int = 16,
        d2h_mode: str = "dense",
        d2h_param: float = 1.0,
        d2h_bits: int = 0,
    ) -> None:
        self.n, _, self.c = (int(s) for s in pair_nnc.shape)
        self.device = pair_nnc.device
        self.band_w = int(band_w)
        self.lag = int(lag)
        self.select_mode = str(select_mode)
        self.select_param = float(select_param)
        self.host_bits = int(host_bits)
        self.tile_size = int(tile_size)
        self.use_triton = bool(use_triton and pair_nnc.is_cuda)
        self.c_chunk = int(c_chunk)
        self.d2h_mode = str(d2h_mode)
        self.d2h_param = float(d2h_param)
        self.d2h_bits = int(d2h_bits)
        self.eff_d2h_bits = self.host_bits if self.d2h_bits == 0 else self.d2h_bits

        self.nt = (self.n + self.tile_size - 1) // self.tile_size
        self.n_pad = self.nt * self.tile_size
        self.pad = self.n_pad - self.n

        if pair_mask is None:
            self.m1d = torch.ones((self.n,), device=self.device, dtype=torch.bool)
        else:
            self.m1d = gate84._valid_1d_mask(pair_mask.to(device=self.device))
        self.valid2d = self.m1d[:, None] & self.m1d[None, :]
        _, self.far_mask = gate84._band_and_far_masks(self.n, self.m1d, self.band_w)

        # Precompute per-tile spatial masks and element counts in padded [nt, ts, nt, ts] space over all valid2d pairs.
        valid_pad = self._pad_2d(self.valid2d, False)
        valid_tiles = valid_pad.view(self.nt, self.tile_size, self.nt, self.tile_size)
        self.tile_valid_counts = valid_tiles.sum(dim=(1, 3)).to(torch.float32)  # [nt, nt]
        self.valid_tile_mask = self.tile_valid_counts > 0
        self.n_valid_tiles = int(self.valid_tile_mask.sum().item())
        self.n_valid_elems = int(self.valid2d.sum().item())

        t_idx = torch.arange(self.nt, device=self.device)
        t_dist = (t_idx[:, None] - t_idx[None, :]).abs()
        self.cov_tile_mask = self.valid_tile_mask & (t_dist <= 1)
        self.far_tile_mask = self.valid_tile_mask & (t_dist > 1)
        self.n_cov_tiles = int(self.cov_tile_mask.sum().item())
        self.n_far_tiles = int(self.far_tile_mask.sum().item())

        # Host storage dtype: FP32 for exact unit tests (host_bits=32), FP16 for 4/8-bit (exact for INT8*FP16).
        self.host_dtype = torch.float32 if self.host_bits == 32 else torch.float16
        self.z_fwd_nnc = torch.empty((self.n, self.n, self.c), device=self.device, dtype=torch.bfloat16)
        self.e_cpu_nnc = torch.zeros((self.n, self.n, self.c), device=self.device, dtype=self.host_dtype)
        # Anti-ping-pong activity tracker: accumulates per-tile update RMS since last H2D push (reset on push).
        self.tile_accum_delta = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        self.inflight_queue: deque[tuple[str, Any] | None] = deque([None] * self.lag)

        # Telemetry accumulators across all sublayer updates.
        self.steps: int = 0
        self.sum_h2d_tile_frac: float = 0.0
        self.sum_h2d_elem_frac: float = 0.0
        self.sum_d2h_tile_frac: float = 0.0
        self.sum_d2h_sent_tile_frac: float = 0.0
        self.sum_cov_refresh_frac: float = 0.0
        self.sum_far_refresh_frac: float = 0.0
        self.sum_e_cpu_rms: float = 0.0
        self.max_e_cpu_rms: float = 0.0
        self.max_tile_drift_rms: float = 0.0

        self._init_pack_from_nnc(pair_nnc)

    def _tile_mask_to_pixel_mask(self, tile_mask: torch.Tensor) -> torch.Tensor:
        """Expand ``[nt, nt]`` tile boolean mask to ``[n, n]`` valid pixel mask."""
        expanded = tile_mask.repeat_interleave(self.tile_size, dim=0).repeat_interleave(self.tile_size, dim=1)
        return expanded[: self.n, : self.n] & self.valid2d

    def _pad_2d(self, x_nn: torch.Tensor, val: Any) -> torch.Tensor:
        if self.pad == 0:
            return x_nn
        return torch.nn.functional.pad(x_nn, (0, self.pad, 0, self.pad), value=val)

    def _pad_nnc(self, x_nnc: torch.Tensor) -> torch.Tensor:
        if self.pad == 0:
            return x_nnc
        return torch.nn.functional.pad(x_nnc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)

    def _apply_packet_to_nnc(self, target_nnc: torch.Tensor, pkt: tuple[str, Any] | None) -> None:
        """Add an arrived H2D correction packet onto ``target_nnc`` in place."""
        if pkt is None:
            return
        kind, payload = pkt
        if kind == "dense":
            target_nnc.add_(payload.to(target_nnc.dtype))
            return
        tile_flat_idx, tile_vals = payload  # tile_flat_idx: [K], tile_vals: [K, ts, ts, C]
        if int(tile_flat_idx.numel()) == 0:
            return
        if self.pad == 0:
            tiles = target_nnc.view(self.nt, self.tile_size, self.nt, self.tile_size, self.c).permute(0, 2, 1, 3, 4)
            flat = tiles.reshape(self.nt * self.nt, self.tile_size, self.tile_size, self.c)
            flat.index_add_(0, tile_flat_idx, tile_vals.to(target_nnc.dtype))
            target_nnc.copy_(flat.view(self.nt, self.nt, self.tile_size, self.tile_size, self.c).permute(0, 2, 1, 3, 4).reshape(self.n, self.n, self.c))
        else:
            padded = self._pad_nnc(target_nnc)
            tiles = padded.view(self.nt, self.tile_size, self.nt, self.tile_size, self.c).permute(0, 2, 1, 3, 4)
            flat = tiles.reshape(self.nt * self.nt, self.tile_size, self.tile_size, self.c)
            flat.index_add_(0, tile_flat_idx, tile_vals.to(target_nnc.dtype))
            restored = flat.view(self.nt, self.nt, self.tile_size, self.tile_size, self.c).permute(0, 2, 1, 3, 4).reshape(self.n_pad, self.n_pad, self.c)
            target_nnc.copy_(restored[: self.n, : self.n])

    def _extract_packet_and_clear_cpu(self, sel_mask: torch.Tensor) -> tuple[str, Any] | None:
        """Extract selected tiles from ``e_cpu_nnc`` as an H2D packet and zero them on CPU (exact conservation)."""
        n_sel = int(sel_mask.sum().item())
        if n_sel == 0:
            return None
        if self.select_mode == "dense" or n_sel == self.n_valid_tiles:
            pkt_tensor = self.e_cpu_nnc.clone()
            self.e_cpu_nnc.zero_()
            return ("dense", pkt_tensor)

        tile_flat_idx = torch.nonzero(sel_mask.reshape(-1), as_tuple=False).squeeze(-1)
        padded = self._pad_nnc(self.e_cpu_nnc)
        tiles = padded.view(self.nt, self.tile_size, self.nt, self.tile_size, self.c).permute(0, 2, 1, 3, 4).contiguous()
        flat = tiles.reshape(self.nt * self.nt, self.tile_size, self.tile_size, self.c)
        tile_vals = flat.index_select(0, tile_flat_idx).clone()
        flat.index_fill_(0, tile_flat_idx, 0.0)
        restored = flat.view(self.nt, self.nt, self.tile_size, self.tile_size, self.c).permute(0, 2, 1, 3, 4).reshape(self.n_pad, self.n_pad, self.c)
        self.e_cpu_nnc.copy_(restored[: self.n, : self.n])
        return ("sparse", (tile_flat_idx, tile_vals))

    def _compute_tile_rms(self, x_nnc: torch.Tensor) -> torch.Tensor:
        """Compute per-tile RMS ``[nt, nt]`` over valid pairs across all ``C`` channels."""
        sq_sum = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            xc = torch.where(self.valid2d.unsqueeze(-1), x_nnc[:, :, c0:c1].to(torch.float32), 0.0)
            if self.pad > 0:
                xc = torch.nn.functional.pad(xc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
            xt = xc.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0)
            sq_sum.add_(xt.pow(2).sum(dim=(1, 3, 4)))
        denom = (self.tile_valid_counts * float(self.c)).clamp(min=1.0)
        return torch.where(self.valid_tile_mask, torch.sqrt(sq_sum / denom), torch.zeros_like(sq_sum))

    def _init_pack_from_nnc(self, src_nnc: torch.Tensor) -> None:
        """Initial pack at stack entry: GPU keeps 4-bit base; CPU keeps exact initial valid2d remainder."""
        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            xc = src_nnc[:, :, c0:c1].permute(2, 0, 1).to(torch.float32).contiguous()
            r, col, far_amax = gate85._compute_rc_and_far_amax(
                xc, self.m1d, band_w=self.band_w, valid2d=self.valid2d, far_mask=self.far_mask
            )
            fwd_c, _ = gate85.polymer_46_pack(
                xc, r, col, far_amax, self.m1d,
                band_w=self.band_w, epilogue_bits=0, strip_rc=False, use_triton=self.use_triton,
            )
            rem_c = torch.where(self.valid2d, xc - fwd_c.to(torch.float32), 0.0)
            e_q = torch.where(self.valid2d, _quantize_host_residual(rem_c, host_bits=self.host_bits), 0.0)
            self.z_fwd_nnc[:, :, c0:c1].copy_(fwd_c.permute(1, 2, 0))
            self.e_cpu_nnc[:, :, c0:c1].copy_(e_q.permute(1, 2, 0).to(self.host_dtype))

    def reconstruct_fwd_into(self, dst_nnc: torch.Tensor) -> torch.Tensor:
        """Forward read strictly from GPU 4-bit base (zero H2D read)."""
        dst_nnc.copy_(self.z_fwd_nnc.to(dst_nnc.dtype))
        return dst_nnc

    def reconstruct_total_conserved_into(self, dst_nnc: torch.Tensor) -> torch.Tensor:
        """Drain all pending CPU & in-flight residuals into ``dst_nnc`` (used at stack exit / conservation check)."""
        acc = self.z_fwd_nnc.to(torch.float32) + self.e_cpu_nnc.to(torch.float32)
        for pkt in self.inflight_queue:
            self._apply_packet_to_nnc(acc, pkt)
        acc = torch.where(self.valid2d.unsqueeze(-1), acc, 0.0)
        dst_nnc.copy_(acc.to(dst_nnc.dtype))
        return dst_nnc

    def integrate_delta(self, delta_nnc: torch.Tensor) -> None:
        """Execute one closed-loop Approximate-then-Correct sublayer update with lag ``d`` and selector ``S``."""
        # Step A: Determine correction packet arriving at GPU this sublayer.
        if self.lag == 0:
            # Synchronous feedback: select & pull from current E_cpu before GPU re-quantizes.
            pre_rms = self._compute_tile_rms(self.e_cpu_nnc)
            step_ref_rms = float(pre_rms[self.valid_tile_mask].mean().item()) if self.n_valid_tiles > 0 else 0.0
            sel_mask = _select_tile_mask(
                pre_rms,
                self.valid_tile_mask,
                select_mode=self.select_mode,
                select_param=self.select_param,
                step_rem_rms_mean=step_ref_rms,
            )
            arrived_pkt = self._extract_packet_and_clear_cpu(sel_mask)
            self.tile_accum_delta = torch.where(sel_mask, torch.zeros_like(self.tile_accum_delta), self.tile_accum_delta)
            h2d_sel_mask = sel_mask
        else:
            # Asynchronous delayed feedback: pop packet produced `lag` sublayers ago (zero stall on current step).
            arrived_pkt = self.inflight_queue.popleft()
            h2d_sel_mask = None

        # Step B: GPU forms Z_upd = Z_hat + delta + C_arrived, re-quantizes Z_hat', streams remainder r_t D2H.
        d2h_sq_sum = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        e_sq_sum = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
        delta_sq_sum = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)

        # Materialize arrived correction in a lightweight working view only when needed.
        corr_full: torch.Tensor | None = None
        if arrived_pkt is not None:
            corr_full = torch.zeros((self.n, self.n, self.c), device=self.device, dtype=self.host_dtype)
            self._apply_packet_to_nnc(corr_full, arrived_pkt)

        # Optional sparse D2H tile gating: score tiles by injected perturbation RMS (delta + corr_arrived)
        # before packing so quiet tiles skip PCIe D2H transfer and CPU RAM writes completely.
        d2h_sel_mask: torch.Tensor | None = None
        d2h_pixel_mask: torch.Tensor | None = None
        if self.d2h_mode == "top_p":
            pert_sq_sum = torch.zeros((self.nt, self.nt), device=self.device, dtype=torch.float32)
            for c0 in range(0, self.c, self.c_chunk):
                c1 = min(c0 + self.c_chunk, self.c)
                p_c = torch.where(self.valid2d.unsqueeze(-1), delta_nnc[:, :, c0:c1].to(torch.float32), 0.0)
                if corr_full is not None:
                    p_c = p_c + torch.where(self.valid2d.unsqueeze(-1), corr_full[:, :, c0:c1].to(torch.float32), 0.0)
                if self.pad > 0:
                    p_c = torch.nn.functional.pad(p_c, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
                pert_sq_sum.add_(p_c.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))
            pert_denom = (self.tile_valid_counts * float(self.c)).clamp(min=1.0)
            pert_tile_rms = torch.where(self.valid_tile_mask, torch.sqrt(pert_sq_sum / pert_denom), torch.zeros_like(pert_sq_sum))
            d2h_sel_mask = _select_tile_mask(
                pert_tile_rms,
                self.valid_tile_mask,
                select_mode="top_p",
                select_param=self.d2h_param,
                step_rem_rms_mean=0.0,
            )
            d2h_pixel_mask = self._tile_mask_to_pixel_mask(d2h_sel_mask)

        for c0 in range(0, self.c, self.c_chunk):
            c1 = min(c0 + self.c_chunk, self.c)
            d_c = torch.where(self.valid2d.unsqueeze(-1), delta_nnc[:, :, c0:c1].to(torch.float32), 0.0)
            z_upd_c = self.z_fwd_nnc[:, :, c0:c1].to(torch.float32) + d_c
            if corr_full is not None:
                z_upd_c.add_(corr_full[:, :, c0:c1].to(torch.float32))
            xc = z_upd_c.permute(2, 0, 1).contiguous()
            r, col, far_amax = gate85._compute_rc_and_far_amax(
                xc, self.m1d, band_w=self.band_w, valid2d=self.valid2d, far_mask=self.far_mask
            )
            fwd_c, _ = gate85.polymer_46_pack(
                xc, r, col, far_amax, self.m1d,
                band_w=self.band_w, epilogue_bits=0, strip_rc=False, use_triton=self.use_triton,
            )
            rem_c = torch.where(self.valid2d, xc - fwd_c.to(torch.float32), 0.0)
            self.z_fwd_nnc[:, :, c0:c1].copy_(fwd_c.permute(1, 2, 0))

            # Optional D2H packet compression (e.g., INT4 1x16 packet = 2x smaller PCIe D2H) and tile gating.
            rem_d2h = rem_c
            if d2h_pixel_mask is not None:
                rem_d2h = torch.where(d2h_pixel_mask, rem_d2h, 0.0)
            if self.d2h_bits != 0:
                rem_d2h = torch.where(self.valid2d, _quantize_host_residual(rem_d2h, host_bits=self.d2h_bits), 0.0)

            # Async CPU accumulation: E_new = Q_host(E_cpu + r_d2h) on all valid2d pairs (covers band BF16 too).
            e_prev_c = self.e_cpu_nnc[:, :, c0:c1].permute(2, 0, 1).to(torch.float32)
            e_new_c = torch.where(self.valid2d, _quantize_host_residual(e_prev_c + rem_d2h, host_bits=self.host_bits), 0.0)
            self.e_cpu_nnc[:, :, c0:c1].copy_(e_new_c.permute(1, 2, 0).to(self.host_dtype))

            # Accumulate tile energy for delta activity, D2H remainder, and post-update CPU residual.
            rem_nnc = rem_c.permute(1, 2, 0)
            en_nnc = e_new_c.permute(1, 2, 0)
            if self.pad > 0:
                d_c = torch.nn.functional.pad(d_c, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
                rem_nnc = torch.nn.functional.pad(rem_nnc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
                en_nnc = torch.nn.functional.pad(en_nnc, (0, 0, 0, self.pad, 0, self.pad), value=0.0)
            delta_sq_sum.add_(d_c.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))
            d2h_sq_sum.add_(rem_nnc.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))
            e_sq_sum.add_(en_nnc.view(self.nt, self.tile_size, self.nt, self.tile_size, c1 - c0).pow(2).sum(dim=(1, 3, 4)))

        del corr_full
        denom = (self.tile_valid_counts * float(self.c)).clamp(min=1.0)
        delta_tile_rms = torch.where(self.valid_tile_mask, torch.sqrt(delta_sq_sum / denom), torch.zeros_like(delta_sq_sum))
        rem_tile_rms = torch.where(self.valid_tile_mask, torch.sqrt(d2h_sq_sum / denom), torch.zeros_like(d2h_sq_sum))
        e_tile_rms = torch.where(self.valid_tile_mask, torch.sqrt(e_sq_sum / denom), torch.zeros_like(e_sq_sum))
        self.tile_accum_delta.add_(delta_tile_rms)

        # Step C: For async lag >= 1, CPU drift estimator selects sparse feedback packet C_t for step t + lag.
        # Activity-gated drift score prevents sub-bin ping-pong on quiet tiles.
        # Note: drift_ratio omits the factor of 2 so e_eff = e*d/(e+d) <= min(e, d) shares exact units with rem_rms.
        if self.lag >= 1:
            if self.select_mode == "drift_ratio":
                drift_score = (e_tile_rms * self.tile_accum_delta) / (e_tile_rms + self.tile_accum_delta + 1e-7)
            else:
                drift_score = (2.0 * e_tile_rms * self.tile_accum_delta) / (e_tile_rms + self.tile_accum_delta + 1e-7)
            mean_rem_rms = float(rem_tile_rms[self.valid_tile_mask].mean().item()) if self.n_valid_tiles > 0 else 0.0
            sel_mask = _select_tile_mask(
                drift_score,
                self.valid_tile_mask,
                select_mode=self.select_mode,
                select_param=self.select_param,
                step_rem_rms_mean=mean_rem_rms,
            )
            out_pkt = self._extract_packet_and_clear_cpu(sel_mask)
            self.tile_accum_delta = torch.where(sel_mask, torch.zeros_like(self.tile_accum_delta), self.tile_accum_delta)
            self.inflight_queue.append(out_pkt)
            h2d_sel_mask = sel_mask

        # Step D: Record exact sparsity & drift telemetry.
        self.steps += 1
        if self.n_valid_tiles > 0 and h2d_sel_mask is not None:
            self.sum_h2d_tile_frac += float(h2d_sel_mask.sum().item()) / float(self.n_valid_tiles)
            sel_elems = float(torch.where(h2d_sel_mask, self.tile_valid_counts, 0.0).sum().item())
            self.sum_h2d_elem_frac += sel_elems / float(max(self.n_valid_elems, 1))
            d2h_active = int((self.valid_tile_mask & (rem_tile_rms > 1e-7)).sum().item())
            self.sum_d2h_tile_frac += float(d2h_active) / float(self.n_valid_tiles)
            if d2h_sel_mask is not None:
                self.sum_d2h_sent_tile_frac += float(d2h_sel_mask.sum().item()) / float(self.n_valid_tiles)
            else:
                self.sum_d2h_sent_tile_frac += float(d2h_active) / float(self.n_valid_tiles)
            if self.n_cov_tiles > 0:
                self.sum_cov_refresh_frac += float((h2d_sel_mask & self.cov_tile_mask).sum().item()) / float(self.n_cov_tiles)
            if self.n_far_tiles > 0:
                self.sum_far_refresh_frac += float((h2d_sel_mask & self.far_tile_mask).sum().item()) / float(self.n_far_tiles)
            e_rms_mean = float(e_tile_rms[self.valid_tile_mask].mean().item())
            e_rms_max = float(e_tile_rms[self.valid_tile_mask].max().item())
            self.sum_e_cpu_rms += e_rms_mean
            self.max_e_cpu_rms = max(self.max_e_cpu_rms, e_rms_mean)
            self.max_tile_drift_rms = max(self.max_tile_drift_rms, e_rms_max)

    def telemetry_summary(self) -> dict[str, Any]:
        s = max(self.steps, 1)
        h2d_frac = self.sum_h2d_tile_frac / s
        d2h_sent_frac = self.sum_d2h_sent_tile_frac / s
        d2h_rel_bytes = d2h_sent_frac * (float(self.eff_d2h_bits) / 8.0)
        h2d_rel_bytes = h2d_frac * (float(self.host_bits) / 8.0)
        return {
            "sublayer_steps": self.steps,
            "lag": self.lag,
            "band_w": self.band_w,
            "select_mode": self.select_mode,
            "select_param": self.select_param,
            "d2h_mode": self.d2h_mode,
            "d2h_param": self.d2h_param,
            "d2h_bits": self.eff_d2h_bits,
            "host_bits": self.host_bits,
            "tile_size": self.tile_size,
            "n_valid_tiles": self.n_valid_tiles,
            "mean_h2d_tile_frac": round(h2d_frac, 6),
            "mean_h2d_elem_frac": round(self.sum_h2d_elem_frac / s, 6),
            "h2d_reduction_vs_dense": round(1.0 / max(h2d_frac, 1e-6), 3),
            "mean_d2h_nonzero_tile_frac": round(self.sum_d2h_tile_frac / s, 6),
            "mean_d2h_tile_frac": round(d2h_sent_frac, 6),
            "d2h_bytes_reduction_vs_i8_dense": round(1.0 / max(d2h_rel_bytes, 1e-6), 3),
            "bidir_pcie_reduction_vs_i8_dense": round(2.0 / max(d2h_rel_bytes + h2d_rel_bytes, 1e-6), 3),
            "mean_cov_tile_refresh_frac": round(self.sum_cov_refresh_frac / s, 6),
            "mean_far_tile_refresh_frac": round(self.sum_far_refresh_frac / s, 6),
            "cov_to_far_refresh_ratio": round(
                (self.sum_cov_refresh_frac / s) / max(self.sum_far_refresh_frac / s, 1e-6), 3
            ),
            "mean_e_cpu_rms": round(self.sum_e_cpu_rms / s, 6),
            "max_step_mean_e_cpu_rms": round(self.max_e_cpu_rms, 6),
            "max_tile_drift_rms": round(self.max_tile_drift_rms, 6),
        }

    def close(self) -> None:
        self.z_fwd_nnc = torch.empty((0,), device=self.device, dtype=torch.bfloat16)
        self.e_cpu_nnc = torch.empty((0,), device=self.device, dtype=self.host_dtype)
        self.inflight_queue.clear()


# ------------------------------------------------------------------ Patched Trunk Context Manager


def _run_trimul_delta(
    arm_obj: Gate88Arm,
    pair_buf: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    outgoing: bool,
    policy: FastPolicy,
    conventions: Any,
    eff_backend: str,
    use_triton: bool,
    c_chunk: int,
) -> torch.Tensor:
    fv = bool(conventions.triangle_multiplication_fast_variance)
    if arm_obj.trimul_mode == "raw_nvfp4":
        return gate79.nvfp4_bulk_triangle_multiplication(
            pair_buf,
            pair_mask,
            w,
            outgoing=outgoing,
            band_rows=policy.trimul_band_rows,
            contraction=policy.trimul_contraction,
            backend=eff_backend,
            fast_variance=fv,
            residual=False,
        )
    if arm_obj.trimul_mode == "rc46_nvfp4":
        return gate85.polymer_nvfp4_trimul_delta(
            pair_buf, pair_mask, w, outgoing=outgoing, fast_variance=fv, band_w=-1, use_triton=use_triton, c_chunk=c_chunk
        )
    if arm_obj.trimul_mode == "w16_nvfp4":
        return gate85.polymer_nvfp4_trimul_delta(
            pair_buf, pair_mask, w, outgoing=outgoing, fast_variance=fv, band_w=16, use_triton=use_triton, c_chunk=c_chunk
        )
    # trimul_mode == "bf16"
    from src.ops.triangle_multiplication import triangle_multiplication

    return triangle_multiplication(
        pair_buf,
        pair_mask,
        w,
        outgoing=outgoing,
        band_rows=policy.trimul_band_rows,
        contraction=policy.trimul_contraction,
        backend=eff_backend,
        fast_variance=fv,
        residual=False,
    )


@contextlib.contextmanager
def patch_gate88_trunk(
    arm: Gate88Arm | str,
    *,
    counts: dict[str, int],
    telemetry_list: list[dict[str, Any]],
    c_chunk: int = 16,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Monkeypatch ``src.stacks.gpu.pairformer_stack`` for Gate 88 async sparse CPU-feedback L3 evaluation."""
    arm_obj = GATE88_ARM_MAP[arm] if isinstance(arm, str) else arm
    orig_pf_stack = trunk_gpu.pairformer_stack

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks,
        pair,
        single,
        pair_mask,
        seq_mask,
        *,
        policy: FastPolicy,
        conventions,
        inplace: bool = False,
        extra_logit_bias=None,
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        if arm_obj.is_ctrl:
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            counts["ctrl_blocks"] = counts.get("ctrl_blocks", 0) + len(blocks)
            return orig_pf_stack(
                blocks, pair, single, pair_mask, seq_mask,
                policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
            )

        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_buf = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        )
        eff_backend = policy.backend if pair_buf.is_cuda else "torch"
        use_triton = bool(pair_buf.is_cuda and gate85._HAS_TRITON)
        ta_conv = conventions.triangle_attention()

        mgr = _AsyncCPUFeedbackStateManager(
            pair_buf,
            pair_mask,
            band_w=arm_obj.band_w,
            lag=arm_obj.lag,
            select_mode=arm_obj.select_mode,
            select_param=arm_obj.select_param,
            host_bits=arm_obj.host_bits,
            tile_size=arm_obj.tile_size,
            use_triton=use_triton,
            c_chunk=c_chunk,
            d2h_mode=arm_obj.d2h_mode,
            d2h_param=arm_obj.d2h_param,
            d2h_bits=arm_obj.d2h_bits,
        )
        counts["state_init_packs"] = counts.get("state_init_packs", 0) + 1
        try:
            for w in blocks:
                # 1. TriMulOut
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = _run_trimul_delta(
                    arm_obj, pair_buf, pair_mask, w.pair.triangle_multiplication_outgoing,
                    outgoing=True, policy=policy, conventions=conventions,
                    eff_backend=eff_backend, use_triton=use_triton, c_chunk=c_chunk,
                )
                counts[f"trimul_{arm_obj.trimul_mode}_calls"] = counts.get(f"trimul_{arm_obj.trimul_mode}_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 2. TriMulIn
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = _run_trimul_delta(
                    arm_obj, pair_buf, pair_mask, w.pair.triangle_multiplication_incoming,
                    outgoing=False, policy=policy, conventions=conventions,
                    eff_backend=eff_backend, use_triton=use_triton, c_chunk=c_chunk,
                )
                counts[f"trimul_{arm_obj.trimul_mode}_calls"] = counts.get(f"trimul_{arm_obj.trimul_mode}_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 3. TriAttnStart (FP8)
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
                    pair_buf, pair_mask, w.pair.triangle_attention_starting,
                    transpose=False, band_rows=policy.band_rows, backend=eff_backend, residual=False, **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 4. TriAttnEnd (FP8)
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
                    pair_buf, pair_mask, w.pair.triangle_attention_ending,
                    transpose=True, band_rows=policy.band_rows, backend=eff_backend, residual=False, **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 5. PairTransition
                mgr.reconstruct_fwd_into(pair_buf)
                counts["fwd_4b_reads"] = counts.get("fwd_4b_reads", 0) + 1
                delta = gate79._pair_transition_delta(pair_buf, w.pair.pair_transition, policy, conventions)
                counts["pair_transition_calls"] = counts.get("pair_transition_calls", 0) + 1
                mgr.integrate_delta(delta)
                del delta

                # 6. Single track
                if single_buf is not None:
                    mgr.reconstruct_fwd_into(pair_buf)
                    counts["single_track_calls"] = counts.get("single_track_calls", 0) + 1
                    single_buf = gate79._run_single_track_block(
                        w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )

            mgr.reconstruct_total_conserved_into(pair_buf)
            telemetry_list.append(mgr.telemetry_summary())
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return pair_buf, single_buf
        finally:
            mgr.close()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]):
        yield


def _aggregate_telemetry(per_pass: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    if not per_pass:
        return {}
    keys_mean = (
        "mean_h2d_tile_frac",
        "mean_h2d_elem_frac",
        "mean_d2h_nonzero_tile_frac",
        "mean_d2h_tile_frac",
        "mean_cov_tile_refresh_frac",
        "mean_far_tile_refresh_frac",
        "mean_e_cpu_rms",
    )
    eff_d2h_bits = int(per_pass[0].get("d2h_bits", per_pass[0]["host_bits"]))
    host_bits = int(per_pass[0]["host_bits"])
    out: dict[str, Any] = {
        "passes": len(per_pass),
        "total_sublayer_steps": sum(int(p["sublayer_steps"]) for p in per_pass),
        "lag": per_pass[0]["lag"],
        "band_w": int(per_pass[0].get("band_w", 16)),
        "select_mode": per_pass[0]["select_mode"],
        "select_param": per_pass[0]["select_param"],
        "d2h_mode": str(per_pass[0].get("d2h_mode", "dense")),
        "d2h_param": float(per_pass[0].get("d2h_param", 1.0)),
        "d2h_bits": eff_d2h_bits,
        "host_bits": host_bits,
    }
    for k in keys_mean:
        fallback = "mean_d2h_nonzero_tile_frac" if k == "mean_d2h_tile_frac" else k
        out[k] = round(sum(float(p.get(k, p.get(fallback, 0.0))) for p in per_pass) / len(per_pass), 6)
    out["h2d_reduction_vs_dense"] = round(1.0 / max(out["mean_h2d_tile_frac"], 1e-6), 3)
    d2h_rel = out["mean_d2h_tile_frac"] * (float(eff_d2h_bits) / 8.0)
    h2d_rel = out["mean_h2d_tile_frac"] * (float(host_bits) / 8.0)
    out["d2h_bytes_reduction_vs_i8_dense"] = round(1.0 / max(d2h_rel, 1e-6), 3)
    out["bidir_pcie_reduction_vs_i8_dense"] = round(2.0 / max(d2h_rel + h2d_rel, 1e-6), 3)
    out["cov_to_far_refresh_ratio"] = round(
        out["mean_cov_tile_refresh_frac"] / max(out["mean_far_tile_refresh_frac"], 1e-6), 3
    )
    out["max_step_mean_e_cpu_rms"] = round(max(float(p["max_step_mean_e_cpu_rms"]) for p in per_pass), 6)
    out["max_tile_drift_rms"] = round(max(float(p["max_tile_drift_rms"]) for p in per_pass), 6)
    return out


# ------------------------------------------------------------------ Diagnosis Classifier


def diagnose_gate88_feedback_l3(agg: Mapping[str, Any]) -> dict[str, Any]:
    """Classify Gate 88 async & sparse CPU-feedback Level-3 outcome in preference order (sparsest + fastest first)."""
    pmv = agg.get("paired_median_verdict") or {}
    summaries = pmv.get("arm_summaries") or {}

    def _status(arm_name: str) -> bool | None:
        entry = summaries.get(arm_name)
        if not isinstance(entry, Mapping):
            return None
        if int(entry.get("cells_total", 0)) == 0 or int(entry.get("cells_present", 0)) < int(entry.get("cells_total", 0)):
            return None
        return bool(entry.get("passes_all_cells", False))

    preference: tuple[tuple[str, str, str], ...] = (
        ("fb_d1_p20_znone_raw_tm", "GO_PURE_UNIFORM_4B_ASYNC_RAW_NVFP4", "Zero-band uniform 4-bit Z + async lag=1 top-20% feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_p20_zdiag_raw_tm", "GO_DIAG1D_4B_ASYNC_RAW_NVFP4", "1D self-diagonal Z (no 2D band) + async lag=1 top-20% feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_p20_d2hp25_raw_tm", "GO_BIDIR_SPARSE_ASYNC_RAW_NVFP4", "Bidirectional sparse D2H (25%) + H2D (20%) async feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_p20_d2hi4_raw_tm", "GO_INT4_D2H_SPARSE_H2D_ASYNC_RAW_NVFP4", "INT4 D2H (2x cut) + top-20% H2D (5x cut) async feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_dr150_raw_tm", "GO_DRIFT_RATIO_ASYNC_RAW_NVFP4", "Unit-consistent drift-ratio async feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_ev125_raw_tm", "GO_EVENT_DRIVEN_ASYNC_RAW_NVFP4", "Event-driven async CPU feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_p05_raw_tm", "GO_SPARSE_P05_ASYNC_RAW_NVFP4", "Async lag=1 top-5% sparse CPU feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_p10_raw_tm", "GO_SPARSE_P10_ASYNC_RAW_NVFP4", "Async lag=1 top-10% sparse CPU feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_p20_raw_tm", "GO_SPARSE_P20_ASYNC_RAW_NVFP4", "Async lag=1 top-20% sparse CPU feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d2_p20_raw_tm", "GO_SPARSE_D2_ASYNC_RAW_NVFP4", "Async lag=2 top-20% sparse CPU feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d5_p20_raw_tm", "GO_SPARSE_D5_BLOCK_RAW_NVFP4", "Block-lag d=5 top-20% sparse CPU feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d1_p20_rc46_tm", "GO_SPARSE_P20_ASYNC_RC46", "Async lag=1 top-20% sparse CPU feedback + (r,c)+4/6 TriMul passes all cells"),
        ("fb_d1_p20_w16_tm", "GO_SPARSE_P20_ASYNC_W16", "Async lag=1 top-20% sparse CPU feedback + W=16 TriMul passes all cells"),
        ("fb_d1_p100_raw_tm", "GO_DENSE_ASYNC_D1_RAW_NVFP4", "Async lag=1 dense CPU feedback + raw NVFP4 TriMul passes all cells"),
        ("fb_d0_p100_raw_tm", "GO_SYNC_D0_RAW_NVFP4", "Sync d=0 dense CPU feedback + raw NVFP4 TriMul passes all cells"),
    )
    arm_pass = {arm_name: _status(arm_name) for arm_name, _, _ in preference}
    for arm_name, diag_code, reason in preference:
        if arm_pass[arm_name] is True:
            return {
                "gate": "gate88_async_cpu_feedback_l3",
                "diagnosis": diag_code,
                "go": True,
                "winner": arm_name,
                "arm_pass": arm_pass,
                "reason": reason,
            }
    if any(v is False for v in arm_pass.values()):
        return {
            "gate": "gate88_async_cpu_feedback_l3",
            "diagnosis": "KILL_OR_REFINE_ASYNC_FEEDBACK",
            "go": False,
            "winner": None,
            "arm_pass": arm_pass,
            "reason": f"Evaluated Gate 88 arms failed at least one strict L3 cell: { {k: v for k, v in arm_pass.items() if v is not None} }",
        }
    return {
        "gate": "gate88_async_cpu_feedback_l3",
        "diagnosis": "INCOMPLETE",
        "go": False,
        "winner": None,
        "arm_pass": arm_pass,
        "reason": "No complete Gate 88 L3 arms evaluated yet",
    }


# ------------------------------------------------------------------ Stage: fold (Worker + Driver)


def run_worker_fold(args: argparse.Namespace) -> int:
    arm_obj = GATE88_ARM_MAP[args.worker_arm]
    model_name = args.worker_model
    gate80.validate_models((model_name,))
    dir_arm = _dir_arm_label(arm_obj.name)
    args.model = model_name
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    sig: dict[str, Any] = {
        "gate": "gate88_async_cpu_feedback_l3",
        "model": model_name,
        "arm": arm_obj.name,
        "lag": arm_obj.lag,
        "select_mode": arm_obj.select_mode,
        "select_param": arm_obj.select_param,
        "trimul_mode": arm_obj.trimul_mode,
        "band_w": arm_obj.band_w,
        "host_bits": arm_obj.host_bits,
        "tile_size": arm_obj.tile_size,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
    }
    if arm_obj.d2h_mode != "dense" or arm_obj.d2h_bits != 0:
        sig["d2h_mode"] = arm_obj.d2h_mode
        sig["d2h_param"] = arm_obj.d2h_param
        sig["d2h_bits"] = arm_obj.d2h_bits
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate88-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate88_arm": arm_obj.name,
        "gate88_config": {
            "lag": arm_obj.lag,
            "select_mode": arm_obj.select_mode,
            "select_param": arm_obj.select_param,
            "trimul_mode": arm_obj.trimul_mode,
            "band_w": arm_obj.band_w,
            "host_bits": arm_obj.host_bits,
            "tile_size": arm_obj.tile_size,
            "d2h_mode": arm_obj.d2h_mode,
            "d2h_param": arm_obj.d2h_param,
            "d2h_bits": arm_obj.d2h_bits,
        },
        "emulated_precision_only": True,
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        if device.type == "cuda" and gate85._HAS_TRITON and not arm_obj.is_ctrl:
            gate85._verify_triton_parity_on_cuda(device)

        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_record["tokens"] = int(tokens_actual)

        tracker = e2e_driver._PhaseTracker(device)
        counts: dict[str, int] = {}
        telemetry_list: list[dict[str, Any]] = []
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate88_trunk(arm_obj, counts=counts, telemetry_list=telemetry_list, c_chunk=int(args.c_chunk)):
            out = gate79._run_fold_forward(
                model_name,
                params,
                config,
                batch,
                args,
                recycles=int(args.recycles),
                steps=int(args.steps),
                samples=int(args.samples),
                tracker=tracker,
            )

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 88 L3 forward")

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        all_alloc = [float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None]
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate88_call_counts": counts,
            "gate88_feedback_telemetry": _aggregate_telemetry(telemetry_list),
            "gate88_per_pass_telemetry": telemetry_list,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "fit", "config_signature": sig, "record_path": str(record_path)},
        )
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        bench_driver._write_json_atomic(
            record_path,
            {**base_record, "status": status, "failure_class": fclass, "first_error_line": fline, "coords_finite": False},
        )
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": status, "failure_class": fclass, "first_error_line": fline, "config_signature": sig},
        )
        print(f"GATE88_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out is None:
        raise ValueError("--out is required for --stage fold")
    folds_dir = args.out / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ran: list[dict[str, Any]] = []
    skipped: list[str] = []

    for seed in seeds:
        for model_name in models:
            wl = bench_driver._effective_workload(args, model_name)
            for case in cases:
                bpath = case.batch_for(model_name)
                if bpath is None or not bpath.is_file():
                    skipped.append(f"{model_name}/{case.name}")
                    continue
                for arm_name in arms:
                    dir_arm = _dir_arm_label(arm_name)
                    cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(seed)}"
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--worker-model", model_name,
                        "--worker-arm", arm_name,
                        "--seed", str(int(seed)),
                        "--worker-case", case.name,
                        "--worker-pdb-id", case.pdb_id or "",
                        "--worker-tokens", str(case.tokens),
                        "--worker-batch", str(bpath),
                        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                        "--worker-cell-dir", str(cell_dir),
                        "--recycles", str(wl["recycles"]),
                        "--steps", str(wl["steps"]),
                        "--samples", str(wl["samples"]),
                        "--band-rows", str(args.band_rows),
                        "--trimul-band", str(args.trimul_band),
                        "--c-chunk", str(args.c_chunk),
                        "--device", str(args.device),
                        "--backend", str(args.backend),
                        "--out", str(args.out),
                    ]
                    if args.weights is not None:
                        cmd.extend(["--weights", str(args.weights)])
                    if args.resume:
                        cmd.append("--resume")
                    timeout_s = None if int(args.cell_timeout_s) <= 0 else float(args.cell_timeout_s)
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
                        rc = int(proc.returncode)
                        out_txt, err_txt = proc.stdout or "", proc.stderr or ""
                    except subprocess.TimeoutExpired as exc:
                        rc = 124
                        out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                        err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                        fclass, fline = bench_driver.classify_failure(exc, timed_out=True)
                        cell_dir.mkdir(parents=True, exist_ok=True)
                        bench_driver._write_json_atomic(
                            cell_dir / "status.json",
                            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "timeout", "failure_class": fclass, "first_error_line": fline},
                        )
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    (cell_dir / "stdout.log").write_text(out_txt, encoding="utf-8")
                    (cell_dir / "stderr.log").write_text(err_txt, encoding="utf-8")
                    print(f"[gate88-fold] {model_name}/{arm_name}/{case.name}/seed-{seed}: rc={rc}", flush=True)
                    ran.append(
                        {"model": model_name, "arm": arm_name, "dir_arm": dir_arm, "case": case.name, "seed": int(seed), "returncode": rc, "cell_dir": str(cell_dir)}
                    )

    manifest = {
        "gate": "gate88",
        "stage": "fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": list(models),
        "arms": list(arms),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "ran": ran,
        "skipped_missing_batch": skipped,
    }
    bench_driver._write_json_atomic(args.out / "gate88_fold_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out is None:
        raise ValueError("--out is required for --stage score")
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (args.out / "l3_folds")
    ctrl_folds_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else None
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"--folds-dir does not exist: {folds_dir}")

    args.out.mkdir(parents=True, exist_ok=True)
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(_dir_arm_label(a) for a in score_arms))
    stage_root = args.out / "_score_stage"
    src_map = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_folds_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )

    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=list(models),
        arms=dir_arms,
        cases=cases,
        seeds=tuple(int(s) for s in seeds),
        usalign_bin=str(args.usalign),
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )
    kept_rows: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            arm_label = rec.get("gate88_arm", rec.get("gate79_arm", row.get("arm")))
            row["gate79_arm"] = arm_label
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            fb_tel = rec.get("gate88_feedback_telemetry")
            if isinstance(fb_tel, Mapping) and fb_tel:
                row["gate88_feedback_telemetry"] = dict(fb_tel)
                telemetry_rows.append(
                    {"model": row["model"], "case": row["case"], "seed": row["seed"], "arm": arm_label, **fb_tel}
                )
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    diag = diagnose_gate88_feedback_l3(agg)
    doc = {
        **agg,
        "gate88_diagnosis": diag,
        "gate88_telemetry": telemetry_rows,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "ctrl_folds_dir": None if ctrl_folds_dir is None else str(ctrl_folds_dir),
        "models": list(models),
        "arms": list(score_arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out / "gate88_feedback_l3_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    if telemetry_rows:
        report += "\n## Gate 88 Async & Sparse Feedback Telemetry\n\n"
        report += "| Cell | Seed | Arm | W | Lag | H2D Tile% (Cut) | D2H Sent% (Bits, Cut) | Bidir Cut | Cov/Far | Mean E_cpu RMS |\n"
        report += "| --- | ---: | --- | ---: | ---: | --- | --- | ---: | ---: | ---: |\n"
        for t in telemetry_rows:
            d2h_sent = float(t.get("mean_d2h_tile_frac", t["mean_d2h_nonzero_tile_frac"]))
            d2h_bits = int(t.get("d2h_bits", t.get("host_bits", 8)))
            d2h_cut = float(t.get("d2h_bytes_reduction_vs_i8_dense", 1.0 / max(d2h_sent * (d2h_bits / 8.0), 1e-6)))
            bidir_cut = float(
                t.get(
                    "bidir_pcie_reduction_vs_i8_dense",
                    2.0 / max(d2h_sent * (d2h_bits / 8.0) + float(t["mean_h2d_tile_frac"]) * (float(t.get("host_bits", 8)) / 8.0), 1e-6),
                )
            )
            report += (
                f"| `{t['model']}/{t['case']}` | {t['seed']} | `{t['arm']}` | {t.get('band_w', 16)} | {t['lag']} | "
                f"{100.0 * t['mean_h2d_tile_frac']:.1f}% ({t['h2d_reduction_vs_dense']:.1f}x) | "
                f"{100.0 * d2h_sent:.1f}% ({d2h_bits}b, {d2h_cut:.1f}x) | "
                f"{bidir_cut:.2f}x | "
                f"{t['cov_to_far_refresh_ratio']:.2f}x | {t['mean_e_cpu_rms']:.4f} |\n"
            )
    report += (
        f"\n## Gate 88 Async CPU-Feedback Diagnosis\n\n"
        f"- Verdict: **{diag['diagnosis']}** (`go={diag['go']}`, winner=`{diag['winner']}`)\n"
        f"- Arm pass map: `{diag['arm_pass']}`\n"
        f"- Reason: {diag['reason']}\n"
    )
    (args.out / "gate88_feedback_l3_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check


def run_stage_check(device_str: str = "cpu") -> dict[str, Any]:
    """Verify exact conservation law across lags & selectors, drift suppression vs GPU-only, and diagnosis."""
    device = torch.device(device_str)
    gen = torch.Generator(device="cpu").manual_seed(8801)
    n, n_valid, c = 37, 31, 64  # Non-multiple of 16 to exercise tail tile padding!
    m1d = torch.zeros(n, dtype=torch.bool)
    m1d[:n_valid] = True
    pm = (m1d[:, None] & m1d[None, :]).to(torch.float32).to(device)
    valid2d = (m1d[:, None] & m1d[None, :]).to(device)

    idx = torch.arange(n, device=device)
    dist = (idx[:, None] - idx[None, :]).abs()
    z0 = (torch.randn((n, n, c), generator=gen) * 0.5 + torch.randn((1, 1, c), generator=gen) * 4.0).to(device)
    z0 = torch.where((dist <= 2).unsqueeze(-1), z0 + 20.0, z0)
    z0 = (z0 * pm.unsqueeze(-1)).to(torch.bfloat16)

    use_tri = bool(device.type == "cuda" and gate85._HAS_TRITON)
    # 1. Exact conservation law across lag in {0, 1, 2, 5} and all selectors with exact FP32 host store.
    conservation_errs: dict[str, float] = {}
    deltas = [(torch.full((n, n, c), 0.018, device=device) * pm.unsqueeze(-1)).to(torch.bfloat16) for _ in range(12)]
    z_ref = z0.to(torch.float32).clone()
    for d in deltas:
        z_ref = z_ref + d.to(torch.float32)
    z_ref_norm = float(z_ref[valid2d].norm().item())

    for label, lag, mode, param, bw in (
        ("d0_dense", 0, "dense", 1.0, 4),
        ("d1_dense", 1, "dense", 1.0, 4),
        ("d1_top20", 1, "top_p", 0.20, 4),
        ("d1_top20_znone", 1, "top_p", 0.20, -1),
        ("d1_top20_zdiag", 1, "top_p", 0.20, 0),
        ("d2_top10", 2, "top_p", 0.10, 4),
        ("d5_ev125", 5, "event_ratio", 1.25, 4),
        ("d1_dr150", 1, "drift_ratio", 1.50, 4),
    ):
        mgr = _AsyncCPUFeedbackStateManager(
            z0, pm, band_w=bw, lag=lag, select_mode=mode, select_param=param,
            host_bits=32, tile_size=16, use_triton=use_tri, c_chunk=16,
        )
        for d in deltas:
            mgr.integrate_delta(d)
        out = torch.empty((n, n, c), device=device, dtype=torch.float32)
        mgr.reconstruct_total_conserved_into(out)
        conservation_errs[label] = round(float((out[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm), 7)
        mgr.close()

    # 2. Verify INT8 delayed sparse feedback (and INT4 D2H compressed variant) beat GPU-only 4-bit on directional drift.
    mgr_gpu = gate85._PolymerPairStateManager(z0, pm, band_w=4, epilogue_bits=0, use_triton=use_tri, c_chunk=16)
    mgr_fb = _AsyncCPUFeedbackStateManager(
        z0, pm, band_w=4, lag=1, select_mode="top_p", select_param=0.25,
        host_bits=8, tile_size=16, use_triton=use_tri, c_chunk=16,
    )
    mgr_i4 = _AsyncCPUFeedbackStateManager(
        z0, pm, band_w=4, lag=1, select_mode="top_p", select_param=0.25,
        host_bits=8, tile_size=16, use_triton=use_tri, c_chunk=16, d2h_bits=4,
    )
    for d in deltas:
        mgr_gpu.integrate_delta(d)
        mgr_fb.integrate_delta(d)
        mgr_i4.integrate_delta(d)
    out_gpu = torch.empty((n, n, c), device=device, dtype=torch.float32)
    out_fb = torch.empty((n, n, c), device=device, dtype=torch.float32)
    out_i4 = torch.empty((n, n, c), device=device, dtype=torch.float32)
    mgr_gpu.reconstruct_comp_into(out_gpu)
    mgr_fb.reconstruct_total_conserved_into(out_fb)
    mgr_i4.reconstruct_total_conserved_into(out_i4)
    err_gpu = float((out_gpu[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    err_fb = float((out_fb[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    err_i4 = float((out_i4[valid2d] - z_ref[valid2d]).norm().item() / z_ref_norm)
    tel_fb = mgr_fb.telemetry_summary()
    tel_i4 = mgr_i4.telemetry_summary()
    mgr_gpu.close()
    mgr_fb.close()
    mgr_i4.close()

    passed = bool(
        all(e < 1e-4 for e in conservation_errs.values())
        and err_fb < 0.25 * err_gpu
        and err_i4 < 0.25 * err_gpu
        and 0.15 <= tel_fb["mean_h2d_tile_frac"] <= 0.45
        and tel_i4["bidir_pcie_reduction_vs_i8_dense"] >= 2.2
    )
    return {
        "gate": "gate88_check",
        "passed": passed,
        "conservation_rel_err": conservation_errs,
        "drift_12step_gpu_only_vs_async_sparse_i8_vs_d2hi4": [round(err_gpu, 6), round(err_fb, 6), round(err_i4, 6)],
        "drift_12step_gpu_only_vs_async_sparse_i8": [round(err_gpu, 6), round(err_fb, 6)],
        "sample_telemetry": tel_fb,
        "d2hi4_telemetry": tel_i4,
    }


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-model", default="af3")
    p.add_argument("--worker-arm", default="fb_d1_p20_raw_tm")
    p.add_argument("--worker-case", default="4k_10fd")
    p.add_argument("--worker-pdb-id", default="10FD")
    p.add_argument("--worker-tokens", type=int, default=3802)
    p.add_argument("--worker-batch", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-cell-dir", default="")
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--arms", default=",".join(DEFAULT_SCREEN_ARMS))
    p.add_argument("--seeds", default="1")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--c-chunk", type=int, default=16)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="cute")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=None)
    p.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/data/ccp4_monlib"))
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return run_worker_fold(args)
    if args.stage == "check":
        res = run_stage_check(device_str=args.device if args.device != "cuda" or torch.cuda.is_available() else "cpu")
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    arms = validate_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))
    seeds = [int(s) for s in bench_driver.parse_csv_strings(args.seeds, flag_name="--seeds")]
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)

    if args.stage == "fold":
        manifest = run_stage_fold(args, models, case_specs, arms, seeds)
        n_fail = sum(1 for r in manifest["ran"] if r["returncode"] != 0)
        print(
            f"[gate88-fold] complete -> {args.out / 'gate88_fold_manifest.json'} "
            f"(ran={len(manifest['ran'])}, failed={n_fail}, skipped={len(manifest['skipped_missing_batch'])})",
            flush=True,
        )
        return 0 if n_fail == 0 else 1

    doc = run_stage_score(args, models, case_specs, arms, seeds)
    diag = doc["gate88_diagnosis"]
    print(
        f"[gate88-score] complete -> {args.out / 'gate88_feedback_l3_summary.json'} "
        f"(diagnosis={diag['diagnosis']}, go={diag['go']}, winner={diag['winner']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
