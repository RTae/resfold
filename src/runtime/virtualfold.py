"""Algorithm 3: VirtualFold Auto-Policy Planner and Out-of-Core ``T_A = 1`` Ring-Window TriMul.

Implements:
  - :class:`VirtualFoldConfig`, :class:`VirtualFoldPlan`, and :func:`plan_virtualfold`:
    clean automatic placement across ``{trunk, diffusion, confidence}`` using the unified
    ``working_bytes <= 0.90 * v_gpu_bytes -> "GPU_RES" else "STREAM"`` rule, plus host-RAM
    feasibility accounting against ``v_host_bytes``.
  - :class:`HostRingScratchSlabs` and :func:`ring_window_trimul_ooc`:
    out-of-core ``T_A = 1`` channel-chunked zero-copy ``(2M - 1)``-block Ring-Window triangle
    multiplication over pinned :class:`~src.runtime.host_grid.HostSlabs`, achieving exact
    ``9 * S_d / M`` PCIe traffic (``5 * U`` H2D + ``4 * U`` D2H with ``store_gate=False``) using
    fixed pre-allocated double-buffered GPU staging slots overlapped across 3 streams
    (``load || compute || store``) with GPU-only event synchronization.
"""

from __future__ import annotations

import math
import os
import time
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any, Literal

import torch

from src.kernels.primitives import layer_norm, linear
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.ops import virtual_pair as virtual_pair_ops
from src.ops.virtual_pair import DEFAULT_RING_CHANNEL_CHUNK, ring_window_start_index
from src.runtime.block_table import BlockTableLayout, HostOrbitTable, VirtualPairTable
from src.runtime.constants import DEFAULT_BAND_ROWS, DEFAULT_PREFETCH_DEPTH, GIB
from src.runtime.host_grid import HostSlabs, active_pinned_bytes, band_bounds
from src.runtime.host_orbit_logits import estimate_host_stack_bytes, estimate_orbit_logits_bytes
from src.runtime.offload_events import band_position, get_recorder

__all__ = [
    "DEFAULT_GPU_UTILIZATION",
    "DEFAULT_HOST_UTILIZATION",
    "DEFAULT_OOC_CHANNEL_CHUNK",
    "DEFAULT_OOC_ROW_BAND",
    "PHASE_MODES",
    "PHASE_OVERRIDES",
    "HostRingScratchSlabs",
    "VirtualFoldConfig",
    "VirtualFoldPlan",
    "detect_device_memory_bytes",
    "plan_virtualfold",
    "ring_window_trimul_ooc",
]

PHASE_MODES: tuple[str, ...] = ("GPU_RES", "STREAM")
PHASE_OVERRIDES: tuple[str, ...] = ("auto", "gpu", "stream")
DEFAULT_GPU_UTILIZATION: float = 0.90
DEFAULT_HOST_UTILIZATION: float = 0.90
DEFAULT_OOC_CHANNEL_CHUNK: int = 16
DEFAULT_OOC_ROW_BAND: int = 256
_DEFAULT_OVERHEAD_BYTES: int = 4 * GIB
_VALID_BACKENDS: tuple[str, ...] = ("torch", "triton", "cute")


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _validate_backend(backend: str, device: torch.device) -> str:
    if backend not in _VALID_BACKENDS:
        raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {backend!r}")
    if backend == "cute" and device.type != "cuda":
        raise RuntimeError(f"backend 'cute' requires a CUDA device, got {device}; no fallback")
    if backend == "triton" and device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"backend 'triton' requires a CUDA device (or TRITON_INTERPRET=1), got {device}; no fallback"
        )
    return backend


def _weights_on_device(
    w: TriangleMultiplicationWeights,
    device: torch.device,
) -> TriangleMultiplicationWeights:
    if w.ln_scale.device == device:
        return w
    return TriangleMultiplicationWeights(
        ln_scale=w.ln_scale.to(device=device),
        ln_offset=w.ln_offset.to(device=device),
        w_projection=w.w_projection.to(device=device),
        w_gate=w.w_gate.to(device=device),
        center_scale=w.center_scale.to(device=device),
        center_offset=w.center_offset.to(device=device),
        w_output=w.w_output.to(device=device),
        w_gating=w.w_gating.to(device=device),
    )


def _check_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


def _aligned_stride(n: int, align: int) -> int:
    if align <= 1:
        return int(n)
    rem = int(n) % int(align)
    return int(n) if rem == 0 else int(n) + (int(align) - rem)


def _dtype_bytes(dt: torch.dtype) -> int:
    return int(torch.empty((), dtype=dt).element_size())


def _build_ring_blocks(blocks: torch.Tensor, *, dim: int) -> torch.Tensor:
    m = int(blocks.shape[dim])
    if m <= 1:
        return blocks.contiguous()
    return torch.cat([blocks, blocks.narrow(dim, 0, m - 1)], dim=dim)


def detect_device_memory_bytes(device: torch.device | str) -> tuple[int, int]:
    """Return ``(v_gpu_bytes, v_host_bytes)`` for ``device`` (nominal 80 GiB GPU when running on CPU)."""
    dev = _resolve_device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        idx = dev.index if dev.index is not None else torch.cuda.current_device()
        v_gpu = int(torch.cuda.get_device_properties(idx).total_memory)
    else:
        v_gpu = 80 * GIB

    v_host = 256 * GIB
    try:
        with open("/proc/meminfo", encoding="utf-8") as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    v_host = int(line.split()[1]) * 1024
                    break
    except OSError:
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            phys_pages = int(os.sysconf("SC_PHYS_PAGES"))
            if page_size > 0 and phys_pages > 0:
                v_host = page_size * phys_pages
        except (AttributeError, ValueError, OSError):
            pass
    return v_gpu, max(v_host, GIB)


# ------------------------------------------------------------------ Algorithm 3 Auto-Policy


@dataclass(frozen=True)
class VirtualFoldConfig:
    """Configuration for Algorithm 3 VirtualFold planning and execution."""

    backend: str = "torch"
    pair_dtype: torch.dtype = torch.bfloat16
    bmm_dtype: torch.dtype | None = None
    l_orb_dtype: torch.dtype = torch.bfloat16
    channels: int = 128
    triattn_heads: int = 4
    diffusion_layers: int = 24
    diffusion_heads: int = 16
    gpu_utilization: float = DEFAULT_GPU_UTILIZATION
    host_utilization: float = DEFAULT_HOST_UTILIZATION
    trunk_overhead_bytes: int = _DEFAULT_OVERHEAD_BYTES
    diffusion_overhead_bytes: int = _DEFAULT_OVERHEAD_BYTES
    confidence_overhead_bytes: int = _DEFAULT_OVERHEAD_BYTES
    ring_channel_chunk: int | None = None
    ooc_channel_chunk: int = DEFAULT_OOC_CHANNEL_CHUNK
    ooc_row_band: int = DEFAULT_OOC_ROW_BAND
    store_gate: bool = False
    prefetch_depth: int = DEFAULT_PREFETCH_DEPTH
    l_stride_align: int = 8
    trunk_mode: str = "auto"
    diffusion_mode: str = "auto"
    confidence_mode: str = "auto"
    band_rows: int = DEFAULT_BAND_ROWS
    trimul_band_rows: int = 256
    use_cyclic_relsym: bool = True
    force_ooc: bool = False
    l_orb_backend: str | None = None
    use_cuda_graph: bool = True
    diffusion_allow_tf32: bool | None = None

    def __post_init__(self) -> None:
        if self.backend not in _VALID_BACKENDS:
            raise ValueError(f"backend must be one of {_VALID_BACKENDS}, got {self.backend!r}")
        if self.l_orb_backend is not None and self.l_orb_backend not in ("torch", "cute"):
            raise ValueError(f"l_orb_backend must be None, 'torch', or 'cute', got {self.l_orb_backend!r}")
        if not isinstance(self.use_cyclic_relsym, bool):
            raise TypeError(f"use_cyclic_relsym must be bool, got {type(self.use_cyclic_relsym).__name__}")
        if not isinstance(self.force_ooc, bool):
            raise TypeError(f"force_ooc must be bool, got {type(self.force_ooc).__name__}")
        if not isinstance(self.use_cuda_graph, bool):
            raise TypeError(f"use_cuda_graph must be bool, got {type(self.use_cuda_graph).__name__}")
        if self.diffusion_allow_tf32 is not None and not isinstance(self.diffusion_allow_tf32, bool):
            raise TypeError(
                f"diffusion_allow_tf32 must be bool or None, got {type(self.diffusion_allow_tf32).__name__}"
            )
        if self.ring_channel_chunk is not None:
            _check_positive_int(self.ring_channel_chunk, "ring_channel_chunk")
        for name in ("pair_dtype", "l_orb_dtype"):
            dt = getattr(self, name)
            if dt not in (torch.float32, torch.bfloat16, torch.float16):
                raise TypeError(f"{name} must be float32, bfloat16, or float16, got {dt}")
        if self.bmm_dtype is not None and self.bmm_dtype not in (torch.float32, torch.bfloat16, torch.float16):
            raise TypeError(f"bmm_dtype must be None, float32, bfloat16, or float16, got {self.bmm_dtype}")
        for name in (
            "channels",
            "triattn_heads",
            "diffusion_layers",
            "diffusion_heads",
            "ooc_channel_chunk",
            "ooc_row_band",
            "l_stride_align",
            "band_rows",
            "trimul_band_rows",
        ):
            _check_positive_int(getattr(self, name), name)
        if isinstance(self.prefetch_depth, bool) or not isinstance(self.prefetch_depth, int) or self.prefetch_depth < 0:
            raise ValueError(f"prefetch_depth must be a non-negative integer, got {self.prefetch_depth!r}")
        for name in ("gpu_utilization", "host_utilization"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, (int, float)) or not math.isfinite(float(val)):
                raise ValueError(f"{name} must be a finite number in (0, 1], got {val!r}")
            if not (0.0 < float(val) <= 1.0):
                raise ValueError(f"{name} must lie in (0, 1], got {val!r}")
        for name in ("trunk_overhead_bytes", "diffusion_overhead_bytes", "confidence_overhead_bytes"):
            val = getattr(self, name)
            if isinstance(val, bool) or not isinstance(val, int) or val < 0:
                raise ValueError(f"{name} must be a non-negative integer, got {val!r}")
        for name in ("trunk_mode", "diffusion_mode", "confidence_mode"):
            val = getattr(self, name)
            if val not in PHASE_OVERRIDES:
                raise ValueError(f"{name} must be one of {PHASE_OVERRIDES}, got {val!r}")


@dataclass(frozen=True)
class VirtualFoldPlan:
    """Resolved per-phase ``GPU_RES`` / ``STREAM`` placement and byte budgets."""

    layout_mode: str
    m: int
    k_phys: int
    unit_len: int
    l_stride: int
    n_pad: int
    v_gpu_bytes: int
    v_host_bytes: int
    gpu_budget_bytes: int
    host_budget_bytes: int
    trunk: Literal["GPU_RES", "STREAM"]
    diffusion: Literal["GPU_RES", "STREAM"]
    confidence: Literal["GPU_RES", "STREAM"]
    trunk_working_bytes: int
    diffusion_working_bytes: int
    confidence_working_bytes: int
    trunk_host_bytes: int
    diffusion_host_bytes: int
    confidence_host_bytes: int
    trunk_fits_host: bool
    diffusion_fits_host: bool
    confidence_fits_host: bool
    ring_channel_chunk: int
    ooc_channel_chunk: int
    ooc_row_band: int
    store_gate: bool
    prefetch_depth: int

    @property
    def trunk_on_host(self) -> bool:
        return self.trunk == "STREAM"

    @property
    def diffusion_on_host(self) -> bool:
        return self.diffusion == "STREAM"

    @property
    def confidence_on_host(self) -> bool:
        return self.confidence == "STREAM"

    @property
    def fits_host(self) -> bool:
        return self.trunk_fits_host and self.diffusion_fits_host and self.confidence_fits_host


def _resolve_phase(
    override: str,
    working_bytes: int,
    gpu_budget_bytes: int,
) -> Literal["GPU_RES", "STREAM"]:
    if override == "gpu":
        return "GPU_RES"
    if override == "stream":
        return "STREAM"
    return "GPU_RES" if working_bytes <= gpu_budget_bytes else "STREAM"


def plan_virtualfold(
    layout: BlockTableLayout,
    v_gpu_bytes: int,
    v_host_bytes: int,
    cfg: VirtualFoldConfig | None = None,
) -> VirtualFoldPlan:
    """Resolve ``GPU_RES`` vs ``STREAM`` across ``{trunk, diffusion, confidence}``.

    Applies the exact physical working-set rule ``working_bytes <= cfg.gpu_utilization * v_gpu_bytes``
    (default ``0.90 * v_gpu_bytes``) per phase and reports pinned host-RAM requirements and
    feasibility against ``cfg.host_utilization * v_host_bytes``.
    """
    if not isinstance(layout, BlockTableLayout):
        raise TypeError(f"layout must be BlockTableLayout, got {type(layout).__name__}")
    if isinstance(v_gpu_bytes, bool) or not isinstance(v_gpu_bytes, int) or v_gpu_bytes <= 0:
        raise ValueError(f"v_gpu_bytes must be a positive integer, got {v_gpu_bytes!r}")
    if isinstance(v_host_bytes, bool) or not isinstance(v_host_bytes, int) or v_host_bytes <= 0:
        raise ValueError(f"v_host_bytes must be a positive integer, got {v_host_bytes!r}")
    eff_cfg = VirtualFoldConfig() if cfg is None else cfg

    m = layout.m
    k_phys = layout.k_phys
    unit_len = layout.unit_len
    n_pad = layout.n_pad
    c = eff_cfg.channels
    pair_bpe = _dtype_bytes(eff_cfg.pair_dtype)
    bmm_bpe = _dtype_bytes(eff_cfg.pair_dtype if eff_cfg.bmm_dtype is None else eff_cfg.bmm_dtype)
    l_stride = _aligned_stride(unit_len, eff_cfg.l_stride_align)

    gpu_budget = int(eff_cfg.gpu_utilization * v_gpu_bytes)
    host_budget = int(eff_cfg.host_utilization * v_host_bytes)

    # 1. Trunk working set: in-VRAM Z_table + A + B + (2M-1) chunk ring vs Row-0 TriAttn bias.
    z_table_bytes = m * unit_len * unit_len * c * pair_bpe  # S_d / M
    if eff_cfg.ring_channel_chunk is None:
        ring_chunk = 128 if (4 * m * unit_len * unit_len * c * 2 <= 8 * GIB) else DEFAULT_RING_CHANNEL_CHUNK
    else:
        ring_chunk = eff_cfg.ring_channel_chunk
    cc = min(c, ring_chunk)
    ring_chunk_bytes = cc * (4 * m - 1) * unit_len * unit_len * bmm_bpe
    trimul_working = 3 * z_table_bytes + ring_chunk_bytes
    triattn_working = 2 * z_table_bytes + eff_cfg.triattn_heads * n_pad * n_pad * pair_bpe
    trunk_working = max(trimul_working, triattn_working) + eff_cfg.trunk_overhead_bytes

    # 2. Diffusion working set: full factored L_orb + pair_cond_orb + weights/denoising scratch.
    l_orb_bytes = estimate_orbit_logits_bytes(
        eff_cfg.diffusion_layers, eff_cfg.diffusion_heads, k_phys, unit_len, l_stride, eff_cfg.l_orb_dtype,
    )
    pair_cond_bytes = k_phys * unit_len * unit_len * c * pair_bpe
    diffusion_working = l_orb_bytes + pair_cond_bytes + eff_cfg.diffusion_overhead_bytes

    # 3. Confidence working set: un-shared dense [N_pad, N_pad, C] pair grid + TriMul A, B + overhead.
    dense_sd_bytes = n_pad * n_pad * c * pair_bpe
    confidence_working = 3 * dense_sd_bytes + eff_cfg.confidence_overhead_bytes

    if eff_cfg.force_ooc:
        trunk_mode: Literal["GPU_RES", "STREAM"] = "STREAM"
        diffusion_mode: Literal["GPU_RES", "STREAM"] = "STREAM"
        confidence_mode: Literal["GPU_RES", "STREAM"] = "STREAM"
    else:
        trunk_mode = _resolve_phase(eff_cfg.trunk_mode, trunk_working, gpu_budget)
        diffusion_mode = _resolve_phase(eff_cfg.diffusion_mode, diffusion_working, gpu_budget)
        confidence_mode = _resolve_phase(eff_cfg.confidence_mode, confidence_working, gpu_budget)

    trunk_host = 0 if trunk_mode == "GPU_RES" else ((4 if eff_cfg.store_gate else 3) * z_table_bytes)
    diffusion_host = (
        0
        if diffusion_mode == "GPU_RES"
        else estimate_host_stack_bytes(
            eff_cfg.diffusion_layers, eff_cfg.diffusion_heads, k_phys, l_stride, eff_cfg.l_orb_dtype,
        )
    )
    confidence_host = 0 if confidence_mode == "GPU_RES" else (2 * dense_sd_bytes)

    return VirtualFoldPlan(
        layout_mode=layout.mode,
        m=m,
        k_phys=k_phys,
        unit_len=unit_len,
        l_stride=l_stride,
        n_pad=n_pad,
        v_gpu_bytes=v_gpu_bytes,
        v_host_bytes=v_host_bytes,
        gpu_budget_bytes=gpu_budget,
        host_budget_bytes=host_budget,
        trunk=trunk_mode,
        diffusion=diffusion_mode,
        confidence=confidence_mode,
        trunk_working_bytes=trunk_working,
        diffusion_working_bytes=diffusion_working,
        confidence_working_bytes=confidence_working,
        trunk_host_bytes=trunk_host,
        diffusion_host_bytes=diffusion_host,
        confidence_host_bytes=confidence_host,
        trunk_fits_host=(trunk_host <= host_budget),
        diffusion_fits_host=(diffusion_host <= host_budget),
        confidence_fits_host=(confidence_host <= host_budget),
        ring_channel_chunk=ring_chunk,
        ooc_channel_chunk=eff_cfg.ooc_channel_chunk,
        ooc_row_band=eff_cfg.ooc_row_band,
        store_gate=eff_cfg.store_gate,
        prefetch_depth=eff_cfg.prefetch_depth,
    )


# ------------------------------------------------------------------ OOC T_A = 1 Ring-Window TriMul


class HostRingScratchSlabs:
    """Pre-allocated channel-chunked pinned :class:`HostSlabs` workspace for :func:`ring_window_trimul_ooc`.

    Holds ``a_chunk_slabs`` (overwritten in place with ``o`` in Stage 2), ``b_chunk_slabs``, and
    optional ``g_slabs`` (``2 * S_d / M`` bytes when ``store_gate=False``, ``3 * S_d / M`` when
    ``store_gate=True``). Deterministically releases all pinned memory on :meth:`close` or error.
    """

    def __init__(
        self,
        m: int,
        unit_len: int,
        channels: int,
        dtype: torch.dtype,
        *,
        channel_chunk: int = DEFAULT_OOC_CHANNEL_CHUNK,
        row_band: int = DEFAULT_OOC_ROW_BAND,
        store_gate: bool = False,
        pin: bool = True,
    ) -> None:
        if m <= 0 or unit_len <= 0 or channels <= 0 or channel_chunk <= 0 or row_band <= 0:
            raise ValueError(
                f"m, unit_len, channels, channel_chunk, row_band must be positive, "
                f"got ({m}, {unit_len}, {channels}, {channel_chunk}, {row_band})"
            )
        self.m = int(m)
        self.unit_len = int(unit_len)
        self.channels = int(channels)
        self.dtype = dtype
        self.channel_chunk = max(1, min(self.channels, int(channel_chunk)))
        self.row_band = min(self.unit_len, int(row_band))
        self.store_gate = bool(store_gate)
        self.chunk_bounds = band_bounds(self.channels, self.channel_chunk)
        self.a_chunk_slabs: list[HostSlabs] = []
        self.b_chunk_slabs: list[HostSlabs] = []
        self.g_slabs: HostSlabs | None = None
        try:
            for c0, c1 in self.chunk_bounds:
                cc = c1 - c0
                self.a_chunk_slabs.append(HostSlabs(self.unit_len, self.m * cc, dtype, slab=self.row_band, pin=pin))
                self.b_chunk_slabs.append(HostSlabs(self.unit_len, self.m * cc, dtype, slab=self.row_band, pin=pin))
            if self.store_gate:
                self.g_slabs = HostSlabs(self.unit_len, self.m * self.channels, dtype, slab=self.row_band, pin=pin)
        except BaseException:
            self.close()
            raise

    @property
    def nbytes(self) -> int:
        return (
            sum(int(s.nbytes) for s in self.a_chunk_slabs)
            + sum(int(s.nbytes) for s in self.b_chunk_slabs)
            + (0 if self.g_slabs is None else int(self.g_slabs.nbytes))
        )

    @property
    def page_lock_s(self) -> float:
        return (
            sum(float(s.register_s) for s in self.a_chunk_slabs)
            + sum(float(s.register_s) for s in self.b_chunk_slabs)
            + (0.0 if self.g_slabs is None else float(self.g_slabs.register_s))
        )

    @property
    def closed(self) -> bool:
        slabs = [*self.a_chunk_slabs, *self.b_chunk_slabs]
        if self.g_slabs is not None:
            slabs.append(self.g_slabs)
        return all(sl.closed for sl in slabs)

    def close(self) -> None:
        for sl in self.a_chunk_slabs:
            sl.close()
        for sl in self.b_chunk_slabs:
            sl.close()
        if self.g_slabs is not None:
            self.g_slabs.close()

    def __enter__(self) -> HostRingScratchSlabs:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _record_event(stream: torch.cuda.Stream | None, *, enable_timing: bool = False) -> torch.cuda.Event | None:
    if stream is None:
        return None
    ev = torch.cuda.Event(enable_timing=enable_timing)
    ev.record(stream)
    return ev


def _wait_events_gpu(
    device: torch.device,
    events: Sequence[Any],
    *,
    rec: Any = None,
    ring_kind: str = "update",
    band_pos: str = "inner",
) -> Any:
    """Order ``current_stream`` after every non-None event strictly on GPU (zero host sync).

    When ``rec`` is active on CUDA, brackets the GPU waits with timing events and records the
    exposed wait via ``rec.stall``; returns the post-wait timing event for ``rec.compute``.
    """
    valid = [ev for ev in events if ev is not None]
    if device.type != "cuda":
        for ev in valid:
            sync_fn = getattr(ev, "synchronize", None)
            if callable(sync_fn):
                sync_fn()
        return None
    cur = torch.cuda.current_stream(device)
    if not valid:
        return rec.event(cur) if rec is not None else None
    if rec is None:
        for ev in valid:
            cur.wait_event(ev)
        return None
    before = rec.event(cur)
    for ev in valid:
        cur.wait_event(ev)
    after = rec.event(cur)
    rec.stall(ring_kind, band_pos, before, after)
    return after


def _join_streams_gpu(
    device: torch.device,
    streams: Sequence[torch.cuda.Stream | None],
    *,
    rec: Any = None,
    ring_kind: str = "update",
) -> None:
    """Order ``current_stream`` after every non-None copy stream strictly on GPU, recording end wait."""
    if device.type != "cuda":
        return
    valid = [s for s in streams if s is not None]
    if not valid:
        return
    cur = torch.cuda.current_stream(device)
    if rec is not None:
        before = rec.event(cur)
    for s in valid:
        cur.wait_stream(s)
    if rec is not None:
        rec.stall(ring_kind, "end", before, rec.event(cur))


@torch.no_grad()
def ring_window_trimul_ooc(
    w: TriangleMultiplicationWeights,
    z_table: torch.Tensor | HostOrbitTable | VirtualPairTable,
    *,
    outgoing: bool,
    fast_variance: bool,
    device: torch.device | str | None = None,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = DEFAULT_OOC_CHANNEL_CHUNK,
    row_band: int = DEFAULT_OOC_ROW_BAND,
    backend: str = "torch",
    residual: bool = True,
    store_gate: bool = False,
    pin: bool | None = None,
    scratch_slabs: HostRingScratchSlabs | None = None,
    recorder_phase_prefix: str | None = None,
) -> tuple[torch.Tensor | HostOrbitTable | VirtualPairTable, dict[str, Any]]:
    """Out-of-core ``T_A = 1`` channel-chunked zero-copy ``(2M - 1)``-block Ring-Window ``TriMul``.

    Streams ``z_table [M, L, L, C]`` between pinned host slabs and ``device`` across three stages
    using double-buffered GPU staging slots overlapped across 3 streams (``H2D || Compute || D2H``)
    with GPU-only event synchronization and 16-byte Tensor Core ``L``-padding on 16-bit CUDA GEMMs:
      - Stage 1: ``1 * U`` H2D (``Z``) + ``2 * U`` D2H (``a, b``; ``3 * U`` with ``store_gate=True``).
      - Stage 2 (``T_A = 1``): ``2 * U`` H2D (``a, b`` once per chunk) + ``1 * U`` D2H (``o`` over ``a``).
      - Stage 3: ``2 * U`` H2D (``o, Z``) + ``1 * U`` D2H (updated ``Z``).
      - Total default traffic (``store_gate=False``): ``5 * U`` H2D + ``4 * U`` D2H = ``9 * S_d / M``.

    Every owned pinned buffer is closed inside ``finally:`` so ``active_pinned_bytes() == 0`` on exit
    or exception.
    """
    if not isinstance(outgoing, bool):
        raise TypeError(f"outgoing must be True or False, got {outgoing!r}")
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if store_gate and backend in ("triton", "cute"):
        raise NotImplementedError(
            f"ring_window_trimul_ooc with store_gate=True is not supported on backend={backend!r}; "
            f"fused triton/cute epilogue recomputes gate in Stage 3 (use store_gate=False or backend='torch')"
        )

    ret_obj = z_table
    if isinstance(z_table, VirtualPairTable):
        if z_table.closed:
            raise RuntimeError("VirtualPairTable is closed")
        if z_table.is_host_backed:
            target_obj: torch.Tensor | HostOrbitTable = z_table.host_table
        else:
            target_obj = z_table.z_table
    else:
        target_obj = z_table

    if isinstance(target_obj, HostOrbitTable):
        if target_obj.closed:
            raise RuntimeError("z_table HostOrbitTable is closed")
        own_z_table = False
        host_z: HostOrbitTable | None = target_obj
        m, unit_len, c = target_obj.m, target_obj.unit_len, target_obj.channels
        dt = target_obj.dtype
        eff_row_band = target_obj.row_band
        default_dev = (
            z_table.device
            if isinstance(z_table, VirtualPairTable)
            else ("cuda:0" if torch.cuda.is_available() else "cpu")
        )
        dev = _resolve_device(default_dev if device is None else device)
    else:
        if target_obj.ndim != 4 or target_obj.shape[1] != target_obj.shape[2]:
            raise ValueError(f"z_table must be [M, L, L, C], got {tuple(target_obj.shape)}")
        own_z_table = True
        m, unit_len, _, c = (int(x) for x in target_obj.shape)
        dt = target_obj.dtype
        eff_row_band = min(unit_len, max(1, int(row_band)))
        dev = _resolve_device(target_obj.device if device is None else device)
        host_z = None

    _validate_backend(backend, dev)
    is_cuda = dev.type == "cuda"
    eff_pin = is_cuda if pin is None else bool(pin)
    eff_chunk = max(1, min(c, int(channel_chunk)))
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    elem_bytes = _dtype_bytes(dt)
    unit_bytes = m * unit_len * unit_len * c * elem_bytes  # S_d / M
    dense_s_d_bytes = m * unit_bytes
    n_tot = m * unit_len
    ring_blocks = 2 * m - 1
    pad_l = virtual_pair_ops._ring_window_pad_len(unit_len, dev, gemm_dt)
    l_eff = unit_len + pad_l
    n_tot_eff = m * l_eff

    chunk_bounds = band_bounds(c, eff_chunk)
    n_chunks = len(chunk_bounds)
    max_cc = max(c1 - c0 for c0, c1 in chunk_bounds)
    row_bounds = band_bounds(unit_len, eff_row_band)
    n_rows = len(row_bounds)
    n_row_slots = min(2, n_rows)
    n_chunk_slots = min(2, n_chunks)

    if scratch_slabs is not None:
        if scratch_slabs.closed:
            raise RuntimeError("scratch_slabs HostRingScratchSlabs is closed")
        expected_spec = (m, unit_len, c, dt, eff_chunk, eff_row_band, bool(store_gate))
        actual_spec = (
            scratch_slabs.m,
            scratch_slabs.unit_len,
            scratch_slabs.channels,
            scratch_slabs.dtype,
            scratch_slabs.channel_chunk,
            scratch_slabs.row_band,
            scratch_slabs.store_gate,
        )
        if actual_spec != expected_spec:
            raise ValueError(f"scratch_slabs spec {actual_spec} mismatches expected {expected_spec}")

    w_dev = _weights_on_device(w, dev)
    use_fused_stages = backend in ("triton", "cute") and dt in (torch.bfloat16, torch.float16)
    stage13_backend = backend if use_fused_stages else "torch"
    stages = (
        TriangleMultiplicationStages(
            w_dev, torch.empty(0, device=dev, dtype=dt), contraction="cublas", fast_variance=fast_variance,
            backend=backend,
        )
        if use_fused_stages
        else None
    )

    if not use_fused_stages:
        ln_s = w_dev.ln_scale
        ln_o = w_dev.ln_offset
        w_ga_all = w_dev.w_gate[:, 0::2].to(dtype=dt).contiguous()
        w_pa_all = w_dev.w_projection[:, 0::2].to(dtype=dt).contiguous()
        w_gb_all = w_dev.w_gate[:, 1::2].to(dtype=dt).contiguous()
        w_pb_all = w_dev.w_projection[:, 1::2].to(dtype=dt).contiguous()
        cs_f32 = w_dev.center_scale.to(dtype=torch.float32)
        co_f32 = w_dev.center_offset.to(dtype=torch.float32)
        w_out_dt = w_dev.w_output.to(dtype=dt)
        w_gating_dt = w_dev.w_gating.to(dtype=dt)

    own_scratch = scratch_slabs is None
    active_scratch: HostRingScratchSlabs | None = scratch_slabs

    stage1_h2d = 0
    stage1_d2h = 0
    stage2_h2d = 0
    stage2_d2h = 0
    stage3_h2d = 0
    stage3_d2h = 0
    stage1_s = 0.0
    stage2_s = 0.0
    stage3_s = 0.0
    peak_slab_bytes = 0
    peak_pinned_observed = active_pinned_bytes()
    page_lock_s = 0.0
    rec = get_recorder() if is_cuda else None
    if rec is not None and torch.cuda.is_current_stream_capturing():
        rec = None
    cur_stream = torch.cuda.current_stream(dev) if is_cuda else None
    load_stream: torch.cuda.Stream | None = None
    store_stream: torch.cuda.Stream | None = None

    try:
        if own_z_table:
            assert isinstance(target_obj, torch.Tensor)
            host_z = HostOrbitTable(m, unit_len, c, dt, row_band=eff_row_band, pin=eff_pin)
            host_z.copy_from_tensor(target_obj)
            page_lock_s += host_z.page_lock_s
        assert host_z is not None
        z_slabs = host_z.slabs
        if is_cuda:
            load_stream = z_slabs.stream("load", dev)
            store_stream = z_slabs.stream("store", dev)

        if own_scratch:
            active_scratch = HostRingScratchSlabs(
                m, unit_len, c, dt, channel_chunk=eff_chunk, row_band=eff_row_band,
                store_gate=store_gate, pin=eff_pin,
            )
            page_lock_s += active_scratch.page_lock_s
        assert active_scratch is not None
        a_chunk_slabs = active_scratch.a_chunk_slabs
        b_chunk_slabs = active_scratch.b_chunk_slabs
        g_slabs = active_scratch.g_slabs

        peak_slab_bytes = active_scratch.nbytes
        peak_pinned_observed = max(peak_pinned_observed, active_pinned_bytes())

        # ---------------- Stage 1: Z_table -> GPU (1 * U H2D), project a, b (, g) -> HostSlabs
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage1")
        ev_s1_start = _record_event(cur_stream, enable_timing=True) if is_cuda else None
        t1_0 = 0.0 if is_cuda else time.perf_counter()

        band_max_elems = m * eff_row_band * unit_len * c
        z_band_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(n_row_slots)]
        a_d2h_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(n_row_slots)]
        b_d2h_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(n_row_slots)]
        g_d2h_slots = (
            [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(n_row_slots)]
            if g_slabs is not None
            else None
        )
        mask_ones_buf = (
            torch.ones((m * eff_row_band, unit_len), device=dev, dtype=dt) if use_fused_stages else None
        )
        s1_begin = _record_event(cur_stream)
        z_free: list[Any] = [s1_begin] * n_row_slots
        z_loaded: list[Any] = [None] * n_row_slots
        d2h_done: list[Any] = [None] * n_row_slots

        def _load_s1_z(k_idx: int, z_slots: list[torch.Tensor]) -> None:
            nonlocal stage1_h2d
            r0, r1 = row_bounds[k_idx]
            sl_idx = k_idx % n_row_slots
            elems = m * (r1 - r0) * unit_len * c
            z_view = z_slots[sl_idx][:elems].view(m, r1 - r0, unit_len, c)
            z_loaded[sl_idx] = z_slabs.load(
                r0, r1, z_view,
                stream=load_stream,
                after=(z_free[sl_idx],) if is_cuda else None,
            )
            stage1_h2d += int(elems * elem_bytes)

        if n_rows > 0:
            _load_s1_z(0, z_band_slots)

        for k, (i0, i1) in enumerate(row_bounds):
            rb = i1 - i0
            slot = k % n_row_slots
            rb_elems = m * rb * unit_len * c
            if k + 1 < n_rows:
                _load_s1_z(k + 1, z_band_slots)

            after_wait = _wait_events_gpu(
                dev, (z_loaded[slot], d2h_done[slot]),
                rec=rec, ring_kind="update", band_pos=band_position(k, n_rows),
            )
            z_band = z_band_slots[slot][:rb_elems].view(m, rb, unit_len, c)

            if use_fused_stages:
                assert stages is not None and mask_ones_buf is not None
                z_flat = z_band.view(m * rb, unit_len, c)
                m_ones = mask_ones_buf[: m * rb]
                a_all = stages.operand_a(z_flat, m_ones).view(c, m, rb, unit_len)
                b_all = stages.operand(z_flat, m_ones).view(c, m, rb, unit_len)
                del z_flat
                for c0, c1 in chunk_bounds:
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    a_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len).copy_(
                        a_all[c0:c1].permute(2, 0, 1, 3),
                    )
                    b_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len).copy_(
                        b_all[c0:c1].permute(2, 0, 1, 3),
                    )
                del a_all, b_all
            else:
                x = layer_norm(z_band, ln_s, ln_o, fast_variance=fast_variance)
                if g_slabs is not None and g_d2h_slots is not None:
                    g_d2h_slots[slot][:rb_elems].view(m, rb, unit_len, c).copy_(
                        torch.sigmoid(linear(x, w_gating_dt)).to(dtype=dt),
                    )
                for c0, c1 in chunk_bounds:
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    a_f = (
                        torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float()
                    ).to(dtype=dt)
                    b_f = (
                        torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float()
                    ).to(dtype=dt)
                    a_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len).copy_(
                        a_f.permute(1, 3, 0, 2),
                    )
                    b_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len).copy_(
                        b_f.permute(1, 3, 0, 2),
                    )
                    del a_f, b_f
                del x

            if rec is not None and is_cuda:
                computed_ev: Any = rec.event(cur_stream)
                rec.compute("band", after_wait, computed_ev)
            else:
                computed_ev = _record_event(cur_stream)
            z_free[slot] = computed_ev

            first_store = True
            last_ev: Any = None
            if g_slabs is not None and g_d2h_slots is not None:
                g_band = g_d2h_slots[slot][:rb_elems].view(m, rb, unit_len, c)
                last_ev = g_slabs.store(
                    i0, i1, g_band,
                    stream=store_stream,
                    after=((computed_ev,) if first_store else ()) if is_cuda else None,
                )
                first_store = False
                stage1_d2h += int(rb_elems * elem_bytes)
            for ci, (c0, c1) in enumerate(chunk_bounds):
                cc = c1 - c0
                off = c0 * rb * m * unit_len
                sub_elems = cc * rb * m * unit_len
                a_sub = a_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                b_sub = b_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                a_chunk_slabs[ci].store(
                    i0, i1, a_sub,
                    stream=store_stream,
                    after=((computed_ev,) if first_store else ()) if is_cuda else None,
                )
                first_store = False
                last_ev = b_chunk_slabs[ci].store(
                    i0, i1, b_sub,
                    stream=store_stream,
                    after=() if is_cuda else None,
                )
                stage1_d2h += int(2 * sub_elems * elem_bytes)
            d2h_done[slot] = last_ev

        _join_streams_gpu(dev, (load_stream, store_stream), rec=rec, ring_kind="update")
        ev_s1_end = _record_event(cur_stream, enable_timing=True) if is_cuda else None
        if not is_cuda:
            stage1_s = time.perf_counter() - t1_0
        del z_band_slots, a_d2h_slots, b_d2h_slots, g_d2h_slots, mask_ones_buf

        # ---------------- Stage 2: T_A = 1 Channel-Chunked Zero-Copy (2M - 1) Ring-Window Contraction
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage2")
        t2_0 = 0.0 if is_cuda else time.perf_counter()

        chunk_max_elems = unit_len * max_cc * m * unit_len
        a_stage_slots = [torch.empty(chunk_max_elems, device=dev, dtype=dt) for _ in range(n_chunk_slots)]
        b_stage_slots = [torch.empty(chunk_max_elems, device=dev, dtype=dt) for _ in range(n_chunk_slots)]
        o_stage_slots = [torch.empty(chunk_max_elems, device=dev, dtype=dt) for _ in range(n_chunk_slots)]
        s2_begin = _record_event(cur_stream)
        ab_free: list[Any] = [s2_begin] * n_chunk_slots
        ab_loaded: list[Any] = [None] * n_chunk_slots
        o_stored: list[Any] = [None] * n_chunk_slots

        def _load_s2_ab(
            ci_idx: int,
            a_slots: list[torch.Tensor],
            b_slots: list[torch.Tensor],
        ) -> None:
            nonlocal stage2_h2d
            c0_l, c1_l = chunk_bounds[ci_idx]
            cc_l = c1_l - c0_l
            sl_idx = ci_idx % n_chunk_slots
            elems = unit_len * cc_l * m * unit_len
            a_st = a_slots[sl_idx][:elems].view(unit_len, cc_l, m, unit_len)
            b_st = b_slots[sl_idx][:elems].view(unit_len, cc_l, m, unit_len)
            first_ld = True
            for r0, r1 in row_bounds:
                a_chunk_slabs[ci_idx].load(
                    r0, r1, a_st[r0:r1],
                    stream=load_stream,
                    after=((ab_free[sl_idx],) if first_ld else ()) if is_cuda else None,
                )
                first_ld = False
                stage2_h2d += int(a_st[r0:r1].numel() * elem_bytes)
            last_ld: Any = None
            for r0, r1 in row_bounds:
                last_ld = b_chunk_slabs[ci_idx].load(
                    r0, r1, b_st[r0:r1],
                    stream=load_stream,
                    after=() if is_cuda else None,
                )
                stage2_h2d += int(b_st[r0:r1].numel() * elem_bytes)
            ab_loaded[sl_idx] = last_ld

        if n_chunks > 0:
            _load_s2_ab(0, a_stage_slots, b_stage_slots)

        direct_out = (gemm_dt == dt) and (pad_l == 0)
        for ci, (c0, c1) in enumerate(chunk_bounds):
            cc = c1 - c0
            slot = ci % n_chunk_slots
            stage_elems = unit_len * cc * m * unit_len
            if ci + 1 < n_chunks:
                _load_s2_ab(ci + 1, a_stage_slots, b_stage_slots)

            after_wait = _wait_events_gpu(
                dev, (ab_loaded[slot],),
                rec=rec, ring_kind="update", band_pos=band_position(ci, n_chunks),
            )
            a_stage = a_stage_slots[slot][:stage_elems].view(unit_len, cc, m, unit_len)
            b_stage = b_stage_slots[slot][:stage_elems].view(unit_len, cc, m, unit_len)

            if pad_l > 0:
                if outgoing:
                    a_buf = torch.zeros((cc, l_eff, m, l_eff), device=dev, dtype=gemm_dt)
                    a_buf[:, :unit_len, :, :unit_len].copy_(a_stage.permute(1, 0, 2, 3))
                    a_mat = a_buf.view(cc, l_eff, n_tot_eff)
                    del a_buf
                    b_buf = torch.zeros((cc, ring_blocks, l_eff, l_eff), device=dev, dtype=gemm_dt)
                    b_buf[:, :m, :unit_len, :unit_len].copy_(b_stage.permute(1, 2, 3, 0))
                    if m > 1:
                        b_buf[:, m:, :unit_len, :unit_len].copy_(b_buf[:, : m - 1, :unit_len, :unit_len])
                    b_ring = b_buf.view(cc, ring_blocks * l_eff, l_eff)
                    del b_buf
                else:
                    a_buf = torch.zeros((cc, m, l_eff, l_eff), device=dev, dtype=gemm_dt)
                    a_buf[:, :, :unit_len, :unit_len].copy_(a_stage.permute(1, 2, 0, 3))
                    a_mat = a_buf.view(cc, n_tot_eff, l_eff)
                    del a_buf
                    b_buf = torch.zeros((cc, ring_blocks, l_eff, l_eff), device=dev, dtype=gemm_dt)
                    b_buf[:, :m, :unit_len, :unit_len].copy_(b_stage.permute(1, 2, 0, 3))
                    if m > 1:
                        b_buf[:, m:, :unit_len, :unit_len].copy_(b_buf[:, : m - 1, :unit_len, :unit_len])
                    b_ring = b_buf.view(cc, ring_blocks * l_eff, l_eff)
                    del b_buf
            else:
                if outgoing:
                    a_mat = a_stage.permute(1, 0, 2, 3).reshape(cc, unit_len, n_tot).to(dtype=gemm_dt).contiguous()
                    b_t = b_stage.permute(1, 2, 3, 0)
                    b_ring = _build_ring_blocks(b_t, dim=1).reshape(cc, ring_blocks * unit_len, unit_len)
                    del b_t
                else:
                    a_mat = a_stage.permute(1, 2, 0, 3).reshape(cc, n_tot, unit_len).to(dtype=gemm_dt).contiguous()
                    b_p = b_stage.permute(1, 2, 0, 3)
                    b_ring = _build_ring_blocks(b_p, dim=1).reshape(cc, ring_blocks * unit_len, unit_len)
                    del b_p
                if b_ring.dtype != gemm_dt:
                    b_ring = b_ring.to(dtype=gemm_dt)

            o_chunk = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=dt)
            b_elem = b_ring.element_size()
            ring_ptr = b_ring.data_ptr()
            for r in range(m):
                start = ring_window_start_index(m, r)
                b_win = b_ring[:, start * l_eff : (start + m) * l_eff, :]
                if b_win.data_ptr() != ring_ptr + start * l_eff * l_eff * b_elem or not b_win[0].is_contiguous():
                    raise RuntimeError("OOC Ring-Window slice unexpectedly copied or lost inner contiguity")
                if outgoing:
                    if direct_out:
                        torch.bmm(a_mat, b_win, out=o_chunk[:, r])
                    else:
                        prod = torch.bmm(a_mat, b_win)
                        if pad_l > 0:
                            prod = prod[:, :unit_len, :unit_len]
                        o_chunk[:, r] = prod if gemm_dt == dt else prod.to(dtype=dt)
                        del prod
                else:
                    if direct_out:
                        torch.bmm(b_win.transpose(1, 2), a_mat, out=o_chunk[:, r])
                    else:
                        prod = torch.bmm(b_win.transpose(1, 2), a_mat)
                        if pad_l > 0:
                            prod = prod[:, :unit_len, :unit_len]
                        o_chunk[:, r] = prod if gemm_dt == dt else prod.to(dtype=dt)
                        del prod
            del a_mat, b_ring

            if rec is not None and is_cuda:
                bmm_done = rec.event(cur_stream)
                rec.compute("band", after_wait, bmm_done)

            _wait_events_gpu(
                dev, (o_stored[slot],),
                rec=rec, ring_kind="update", band_pos=band_position(ci, n_chunks),
            )
            o_stage = o_stage_slots[slot][:stage_elems].view(unit_len, cc, m, unit_len)
            o_stage.copy_(o_chunk.permute(2, 0, 1, 3))
            del o_chunk

            computed_ev = _record_event(cur_stream)
            ab_free[slot] = computed_ev

            first_st = True
            last_st: Any = None
            for i0, i1 in row_bounds:
                last_st = a_chunk_slabs[ci].store(
                    i0, i1, o_stage[i0:i1],
                    stream=store_stream,
                    after=((computed_ev,) if first_st else ()) if is_cuda else None,
                )
                first_st = False
                stage2_d2h += int(o_stage[i0:i1].numel() * elem_bytes)
            o_stored[slot] = last_st

        _join_streams_gpu(dev, (load_stream, store_stream), rec=rec, ring_kind="update")
        ev_s2_end = _record_event(cur_stream, enable_timing=True) if is_cuda else None
        if not is_cuda:
            stage2_s = time.perf_counter() - t2_0
        del a_stage_slots, b_stage_slots, o_stage_slots

        # ---------------- Stage 3: CenterNorm + Output Projection + Gate + Residual -> Z_table
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage3")
        t3_0 = 0.0 if is_cuda else time.perf_counter()

        need_load_z = use_fused_stages or (g_slabs is None) or bool(residual)
        z_band_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(n_row_slots)]
        o_sub_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(n_row_slots)]
        o_band_flat = torch.empty(band_max_elems, device=dev, dtype=dt)
        g_band_slots = (
            [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(n_row_slots)]
            if g_slabs is not None
            else None
        )
        s3_begin = _record_event(cur_stream)
        o_free: list[Any] = [s3_begin] * n_row_slots
        z_free_s3: list[Any] = [s3_begin if need_load_z else None] * n_row_slots
        band_loaded: list[Any] = [None] * n_row_slots

        def _load_s3_band(
            k_idx: int,
            z_slots: list[torch.Tensor],
            o_slots: list[torch.Tensor],
            g_slots: list[torch.Tensor] | None,
        ) -> None:
            nonlocal stage3_h2d
            r0, r1 = row_bounds[k_idx]
            rb_l = r1 - r0
            sl_idx = k_idx % n_row_slots
            elems = m * rb_l * unit_len * c
            first_ld = True
            last_ld: Any = None
            for ci_l, (c0_l, c1_l) in enumerate(chunk_bounds):
                cc_l = c1_l - c0_l
                off_l = c0_l * rb_l * m * unit_len
                sub_elems_l = cc_l * rb_l * m * unit_len
                o_sub_l = o_slots[sl_idx][off_l : off_l + sub_elems_l].view(rb_l, cc_l, m, unit_len)
                last_ld = a_chunk_slabs[ci_l].load(
                    r0, r1, o_sub_l,
                    stream=load_stream,
                    after=((o_free[sl_idx],) if first_ld else ()) if is_cuda else None,
                )
                first_ld = False
                stage3_h2d += int(sub_elems_l * elem_bytes)
            if g_slabs is not None and g_slots is not None:
                g_view = g_slots[sl_idx][:elems].view(m, rb_l, unit_len, c)
                last_ld = g_slabs.load(
                    r0, r1, g_view,
                    stream=load_stream,
                    after=() if is_cuda else None,
                )
                stage3_h2d += int(elems * elem_bytes)
            if need_load_z:
                z_view = z_slots[sl_idx][:elems].view(m, rb_l, unit_len, c)
                last_ld = z_slabs.load(
                    r0, r1, z_view,
                    stream=load_stream,
                    after=(z_free_s3[sl_idx],) if is_cuda else None,
                )
                stage3_h2d += int(elems * elem_bytes)
            band_loaded[sl_idx] = last_ld

        if n_rows > 0:
            _load_s3_band(0, z_band_slots, o_sub_slots, g_band_slots)

        for k, (i0, i1) in enumerate(row_bounds):
            rb = i1 - i0
            slot = k % n_row_slots
            rb_elems = m * rb * unit_len * c
            if k + 1 < n_rows:
                _load_s3_band(k + 1, z_band_slots, o_sub_slots, g_band_slots)

            wait_evs = (band_loaded[slot],) if need_load_z else (band_loaded[slot], z_free_s3[slot])
            after_wait = _wait_events_gpu(
                dev, wait_evs,
                rec=rec, ring_kind="update", band_pos=band_position(k, n_rows),
            )
            z_band = z_band_slots[slot][:rb_elems].view(m, rb, unit_len, c)

            if use_fused_stages:
                assert stages is not None
                o_cmrl = o_band_flat[:rb_elems].view(c, m, rb, unit_len)
                for c0, c1 in chunk_bounds:
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    o_sub = o_sub_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    o_cmrl[c0:c1].copy_(o_sub.permute(1, 2, 0, 3))
                z_flat = z_band.view(m * rb, unit_len, c)
                stages._epilogue(o_cmrl.view(c, m * rb, unit_len), z_flat, z_flat, residual=residual)
                del z_flat
            else:
                o_band = o_band_flat[:rb_elems].view(m, rb, unit_len, c)
                for c0, c1 in chunk_bounds:
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    o_sub = o_sub_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    o_band[:, :, :, c0:c1] = o_sub.permute(2, 0, 3, 1)
                normed = layer_norm(o_band.float(), cs_f32, co_f32, fast_variance=fast_variance).to(dtype=dt)
                out_proj = linear(normed, w_out_dt)
                del normed

                if g_slabs is not None and g_band_slots is not None:
                    g_band = g_band_slots[slot][:rb_elems].view(m, rb, unit_len, c)
                    upd = out_proj * g_band
                    del out_proj
                    if residual:
                        z_band.add_(upd)
                    else:
                        z_band.copy_(upd)
                    del upd
                else:
                    x_band = layer_norm(z_band, ln_s, ln_o, fast_variance=fast_variance)
                    g_band = torch.sigmoid(linear(x_band, w_gating_dt))
                    del x_band
                    upd = out_proj * g_band
                    del out_proj, g_band
                    if residual:
                        z_band.add_(upd)
                    else:
                        z_band.copy_(upd)
                    del upd

            if rec is not None and is_cuda:
                computed_ev = rec.event(cur_stream)
                rec.compute("band", after_wait, computed_ev)
            else:
                computed_ev = _record_event(cur_stream)
            o_free[slot] = computed_ev

            z_free_s3[slot] = z_slabs.store(
                i0, i1, z_band,
                stream=store_stream,
                after=(computed_ev,) if is_cuda else None,
            )
            stage3_d2h += int(rb_elems * elem_bytes)

        _join_streams_gpu(dev, (load_stream, store_stream), rec=rec, ring_kind="update")
        ev_s3_end = _record_event(cur_stream, enable_timing=True) if is_cuda else None
        if is_cuda:
            assert ev_s1_start is not None and ev_s1_end is not None and ev_s2_end is not None and ev_s3_end is not None
            ev_s3_end.synchronize()
            stage1_s = ev_s1_start.elapsed_time(ev_s1_end) / 1e3
            stage2_s = ev_s1_end.elapsed_time(ev_s2_end) / 1e3
            stage3_s = ev_s2_end.elapsed_time(ev_s3_end) / 1e3
        else:
            stage3_s = time.perf_counter() - t3_0
        del z_band_slots, o_sub_slots, o_band_flat, g_band_slots

        if own_z_table:
            assert isinstance(target_obj, torch.Tensor)
            host_z.copy_to_tensor(target_obj)
    finally:
        if is_cuda:
            _join_streams_gpu(dev, (load_stream, store_stream))
        if own_scratch and active_scratch is not None:
            active_scratch.close()
        if own_z_table and host_z is not None:
            host_z.close()

    total_h2d = stage1_h2d + stage2_h2d + stage3_h2d
    total_d2h = stage1_d2h + stage2_d2h + stage3_d2h
    total_pcie = total_h2d + total_d2h
    telemetry: dict[str, Any] = {
        "m_copies": m,
        "unit_len": unit_len,
        "n_tokens": n_tot,
        "channels": c,
        "outgoing": bool(outgoing),
        "fast_variance": bool(fast_variance),
        "residual": bool(residual),
        "store_gate": bool(store_gate),
        "backend": backend,
        "stage13_backend": stage13_backend,
        "page_lock_s": round(page_lock_s, 6),
        "dtype": str(dt).removeprefix("torch."),
        "bmm_dtype": str(gemm_dt).removeprefix("torch."),
        "channel_chunk": eff_chunk,
        "row_band": eff_row_band,
        "t_a_sweeps": 1,
        "dense_s_d_bytes": dense_s_d_bytes,
        "unit_bytes": unit_bytes,
        "peak_slab_bytes": peak_slab_bytes,
        "peak_slab_multiple_of_unit": round(float(peak_slab_bytes) / float(unit_bytes), 4),
        "peak_pinned_bytes_observed": peak_pinned_observed,
        "active_pinned_bytes_after": active_pinned_bytes(),
        "stage1_h2d_bytes": stage1_h2d,
        "stage1_d2h_bytes": stage1_d2h,
        "stage2_h2d_bytes": stage2_h2d,
        "stage2_d2h_bytes": stage2_d2h,
        "stage3_h2d_bytes": stage3_h2d,
        "stage3_d2h_bytes": stage3_d2h,
        "total_h2d_bytes": total_h2d,
        "total_d2h_bytes": total_d2h,
        "total_pcie_bytes": total_pcie,
        "total_h2d_gib": round(float(total_h2d) / float(GIB), 6),
        "total_d2h_gib": round(float(total_d2h) / float(GIB), 6),
        "total_pcie_gib": round(float(total_pcie) / float(GIB), 6),
        "pcie_multiple_of_unit": round(float(total_pcie) / float(unit_bytes), 4),
        "stage1_s": round(stage1_s, 6),
        "stage2_s": round(stage2_s, 6),
        "stage3_s": round(stage3_s, 6),
        "total_s": round(stage1_s + stage2_s + stage3_s, 6),
    }
    return ret_obj, telemetry
