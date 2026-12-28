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
    fixed pre-allocated bounded GPU staging buffers synchronized via ``_sync_event`` so allocator
    deferred-free blocks never accumulate.
"""

from __future__ import annotations

import math
import os
import time
from dataclasses import dataclass
from typing import Any, Literal

import torch

from src.kernels.primitives import layer_norm, linear
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.ops.virtual_pair import DEFAULT_RING_CHANNEL_CHUNK, ring_window_start_index
from src.runtime.block_table import BlockTableLayout, HostOrbitTable, VirtualPairTable
from src.runtime.constants import DEFAULT_BAND_ROWS, DEFAULT_PREFETCH_DEPTH, GIB
from src.runtime.host_grid import HostSlabs, active_pinned_bytes, band_bounds
from src.runtime.host_orbit_logits import estimate_host_stack_bytes, estimate_orbit_logits_bytes
from src.runtime.offload_events import get_recorder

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


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _sync_event(device: torch.device, event: Any) -> None:
    """Order ``current_stream`` after ``event`` and synchronize on host so reused staging buffers never pile up."""
    if event is None:
        return
    if device.type == "cuda":
        torch.cuda.current_stream(device).wait_event(event)
    sync_fn = getattr(event, "synchronize", None)
    if callable(sync_fn):
        sync_fn()


def _wait_store_streams(device: torch.device, slabs_list: list[HostSlabs]) -> None:
    if device.type != "cuda":
        return
    cur = torch.cuda.current_stream(device)
    for sl in slabs_list:
        cur.wait_stream(sl.stream("store", device))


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
    using fixed pre-allocated GPU staging buffers synchronized per slot/chunk via :func:`_sync_event`:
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
    eff_pin = (dev.type == "cuda") if pin is None else bool(pin)
    eff_chunk = max(1, min(c, int(channel_chunk)))
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    elem_bytes = _dtype_bytes(dt)
    unit_bytes = m * unit_len * unit_len * c * elem_bytes  # S_d / M
    dense_s_d_bytes = m * unit_bytes
    n_tot = m * unit_len
    ring_blocks = 2 * m - 1

    chunk_bounds = band_bounds(c, eff_chunk)
    max_cc = max(c1 - c0 for c0, c1 in chunk_bounds)
    row_bounds = band_bounds(unit_len, eff_row_band)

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
    rec = get_recorder() if dev.type == "cuda" else None

    try:
        if own_z_table:
            assert isinstance(target_obj, torch.Tensor)
            host_z = HostOrbitTable(m, unit_len, c, dt, row_band=eff_row_band, pin=eff_pin)
            host_z.copy_from_tensor(target_obj)
            page_lock_s += host_z.page_lock_s
        assert host_z is not None
        z_slabs = host_z.slabs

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
        _sync_if_cuda(dev)
        t1_0 = time.perf_counter()

        band_max_elems = m * eff_row_band * unit_len * c
        z_band_flat = torch.empty(band_max_elems, device=dev, dtype=dt)
        a_d2h_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)]
        b_d2h_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)]
        g_d2h_slots = (
            [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)] if g_slabs is not None else None
        )
        slot_events: list[list[Any]] = [[], []]
        mask_ones_buf = (
            torch.ones((m * eff_row_band, unit_len), device=dev, dtype=dt) if use_fused_stages else None
        )

        for k, (i0, i1) in enumerate(row_bounds):
            rb = i1 - i0
            slot = k % 2
            rb_elems = m * rb * unit_len * c

            for ev in slot_events[slot]:
                _sync_event(dev, ev)
            slot_events[slot] = []

            z_band = z_band_flat[:rb_elems].view(m, rb, unit_len, c)
            ev_z = z_slabs.load(i0, i1, z_band)
            stage1_h2d += int(rb_elems * elem_bytes)
            _sync_event(dev, ev_z)

            if use_fused_stages:
                assert stages is not None and mask_ones_buf is not None
                z_flat = z_band.view(m * rb, unit_len, c)
                m_ones = mask_ones_buf[: m * rb]
                a_all = stages.operand_a(z_flat, m_ones).view(c, m, rb, unit_len)
                b_all = stages.operand(z_flat, m_ones).view(c, m, rb, unit_len)
                del z_flat
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    a_sub = a_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    b_sub = b_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    a_sub.copy_(a_all[c0:c1].permute(2, 0, 1, 3))
                    b_sub.copy_(b_all[c0:c1].permute(2, 0, 1, 3))
                    ev_a = a_chunk_slabs[ci].store(i0, i1, a_sub)
                    ev_b = b_chunk_slabs[ci].store(i0, i1, b_sub)
                    stage1_d2h += int(2 * sub_elems * elem_bytes)
                    slot_events[slot].extend((ev_a, ev_b))
                del a_all, b_all
            else:
                x = layer_norm(z_band, ln_s, ln_o, fast_variance=fast_variance)
                if g_slabs is not None and g_d2h_slots is not None:
                    g_band = g_d2h_slots[slot][:rb_elems].view(m, rb, unit_len, c)
                    g_band.copy_(torch.sigmoid(linear(x, w_gating_dt)).to(dtype=dt))
                    ev_g = g_slabs.store(i0, i1, g_band)
                    stage1_d2h += int(rb_elems * elem_bytes)
                    slot_events[slot].append(ev_g)
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    a_f = (
                        torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float()
                    ).to(dtype=dt)
                    b_f = (
                        torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float()
                    ).to(dtype=dt)
                    a_sub = a_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    b_sub = b_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    a_sub.copy_(a_f.permute(1, 3, 0, 2))
                    b_sub.copy_(b_f.permute(1, 3, 0, 2))
                    del a_f, b_f
                    ev_a = a_chunk_slabs[ci].store(i0, i1, a_sub)
                    ev_b = b_chunk_slabs[ci].store(i0, i1, b_sub)
                    stage1_d2h += int(2 * sub_elems * elem_bytes)
                    slot_events[slot].extend((ev_a, ev_b))
                del x

        for evs in slot_events:
            for ev in evs:
                _sync_event(dev, ev)
        wait_list = [*a_chunk_slabs, *b_chunk_slabs]
        if g_slabs is not None:
            wait_list.append(g_slabs)
        _wait_store_streams(dev, wait_list)
        _sync_if_cuda(dev)
        del z_band_flat, a_d2h_slots, b_d2h_slots, g_d2h_slots, slot_events, mask_ones_buf
        stage1_s = time.perf_counter() - t1_0

        # ---------------- Stage 2: T_A = 1 Channel-Chunked Zero-Copy (2M - 1) Ring-Window Contraction
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage2")
        _sync_if_cuda(dev)
        t2_0 = time.perf_counter()

        io_stage_flat = torch.empty(unit_len * max_cc * m * unit_len, device=dev, dtype=dt)

        for ci, (c0, c1) in enumerate(chunk_bounds):
            cc = c1 - c0
            stage_elems = unit_len * cc * m * unit_len
            a_stage = io_stage_flat[:stage_elems].view(unit_len, cc, m, unit_len)
            ev_a = None
            for i0, i1 in row_bounds:
                ev_a = a_chunk_slabs[ci].load(i0, i1, a_stage[i0:i1])
                stage2_h2d += int(a_stage[i0:i1].numel() * elem_bytes)
            _sync_event(dev, ev_a)

            if outgoing:
                a_mat = a_stage.permute(1, 0, 2, 3).reshape(cc, unit_len, n_tot).to(dtype=gemm_dt).contiguous()
            else:
                a_mat = a_stage.permute(1, 2, 0, 3).reshape(cc, n_tot, unit_len).to(dtype=gemm_dt).contiguous()
            if a_mat.data_ptr() == io_stage_flat.data_ptr():
                a_mat = a_mat.clone()

            b_stage = io_stage_flat[:stage_elems].view(unit_len, cc, m, unit_len)
            ev_b = None
            for i0, i1 in row_bounds:
                ev_b = b_chunk_slabs[ci].load(i0, i1, b_stage[i0:i1])
                stage2_h2d += int(b_stage[i0:i1].numel() * elem_bytes)
            _sync_event(dev, ev_b)

            if outgoing:
                b_t = b_stage.permute(1, 2, 3, 0)
                b_ring = _build_ring_blocks(b_t, dim=1).reshape(cc, ring_blocks * unit_len, unit_len)
                del b_t
            else:
                b_p = b_stage.permute(1, 2, 0, 3)
                b_ring = _build_ring_blocks(b_p, dim=1).reshape(cc, ring_blocks * unit_len, unit_len)
                del b_p
            if b_ring.dtype != gemm_dt:
                b_ring = b_ring.to(dtype=gemm_dt)

            o_chunk = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=dt)
            b_elem = b_ring.element_size()
            ring_ptr = b_ring.data_ptr()
            direct_out = gemm_dt == dt
            for r in range(m):
                start = ring_window_start_index(m, r)
                b_win = b_ring[:, start * unit_len : (start + m) * unit_len, :]
                if b_win.data_ptr() != ring_ptr + start * unit_len * unit_len * b_elem or not b_win[0].is_contiguous():
                    raise RuntimeError("OOC Ring-Window slice unexpectedly copied or lost inner contiguity")
                if outgoing:
                    if direct_out:
                        torch.bmm(a_mat, b_win, out=o_chunk[:, r])
                    else:
                        o_chunk[:, r] = torch.bmm(a_mat, b_win).to(dtype=dt)
                else:
                    if direct_out:
                        torch.bmm(b_win.transpose(1, 2), a_mat, out=o_chunk[:, r])
                    else:
                        o_chunk[:, r] = torch.bmm(b_win.transpose(1, 2), a_mat).to(dtype=dt)
            del a_mat, b_ring

            o_stage = io_stage_flat[:stage_elems].view(unit_len, cc, m, unit_len)
            o_stage.copy_(o_chunk.permute(2, 0, 1, 3))
            del o_chunk
            ev_o = None
            for i0, i1 in row_bounds:
                ev_o = a_chunk_slabs[ci].store(i0, i1, o_stage[i0:i1])
                stage2_d2h += int(o_stage[i0:i1].numel() * elem_bytes)
            _sync_event(dev, ev_o)

        _wait_store_streams(dev, a_chunk_slabs)
        _sync_if_cuda(dev)
        del io_stage_flat
        if own_scratch:
            for sl in b_chunk_slabs:
                sl.close()
        stage2_s = time.perf_counter() - t2_0

        # ---------------- Stage 3: CenterNorm + Output Projection + Gate + Residual -> Z_table
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage3")
        _sync_if_cuda(dev)
        t3_0 = time.perf_counter()

        z_band_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)]
        z_slot_events: list[Any] = [None, None]
        o_sub_flat = torch.empty(eff_row_band * max_cc * m * unit_len, device=dev, dtype=dt)
        o_band_flat = torch.empty(band_max_elems, device=dev, dtype=dt)
        g_band_flat = torch.empty(band_max_elems, device=dev, dtype=dt) if g_slabs is not None else None

        for k, (i0, i1) in enumerate(row_bounds):
            rb = i1 - i0
            slot = k % 2
            rb_elems = m * rb * unit_len * c

            _sync_event(dev, z_slot_events[slot])
            z_slot_events[slot] = None
            z_band = z_band_slots[slot][:rb_elems].view(m, rb, unit_len, c)

            if use_fused_stages:
                assert stages is not None
                o_cmrl = o_band_flat[:rb_elems].view(c, m, rb, unit_len)
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    sub_elems = rb * cc * m * unit_len
                    o_sub = o_sub_flat[:sub_elems].view(rb, cc, m, unit_len)
                    ev_o = a_chunk_slabs[ci].load(i0, i1, o_sub)
                    stage3_h2d += int(sub_elems * elem_bytes)
                    _sync_event(dev, ev_o)
                    o_cmrl[c0:c1].copy_(o_sub.permute(1, 2, 0, 3))
                ev_z = z_slabs.load(i0, i1, z_band)
                stage3_h2d += int(rb_elems * elem_bytes)
                _sync_event(dev, ev_z)
                z_flat = z_band.view(m * rb, unit_len, c)
                stages._epilogue(o_cmrl.view(c, m * rb, unit_len), z_flat, z_flat, residual=residual)
                del z_flat
            else:
                o_band = o_band_flat[:rb_elems].view(m, rb, unit_len, c)
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    sub_elems = rb * cc * m * unit_len
                    o_sub = o_sub_flat[:sub_elems].view(rb, cc, m, unit_len)
                    ev_o = a_chunk_slabs[ci].load(i0, i1, o_sub)
                    stage3_h2d += int(sub_elems * elem_bytes)
                    _sync_event(dev, ev_o)
                    o_band[:, :, :, c0:c1] = o_sub.permute(2, 0, 3, 1)
                normed = layer_norm(o_band.float(), cs_f32, co_f32, fast_variance=fast_variance).to(dtype=dt)
                out_proj = linear(normed, w_out_dt)
                del normed

                if g_slabs is not None and g_band_flat is not None:
                    g_band = g_band_flat[:rb_elems].view(m, rb, unit_len, c)
                    ev_g = g_slabs.load(i0, i1, g_band)
                    stage3_h2d += int(rb_elems * elem_bytes)
                    _sync_event(dev, ev_g)
                    upd = out_proj * g_band
                    del out_proj
                    if residual:
                        ev_z = z_slabs.load(i0, i1, z_band)
                        stage3_h2d += int(rb_elems * elem_bytes)
                        _sync_event(dev, ev_z)
                        z_band.add_(upd)
                    else:
                        z_band.copy_(upd)
                    del upd
                else:
                    ev_z = z_slabs.load(i0, i1, z_band)
                    stage3_h2d += int(rb_elems * elem_bytes)
                    _sync_event(dev, ev_z)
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

            z_slot_events[slot] = z_slabs.store(i0, i1, z_band)
            stage3_d2h += int(rb_elems * elem_bytes)

        for ev in z_slot_events:
            _sync_event(dev, ev)
        _wait_store_streams(dev, [z_slabs])
        _sync_if_cuda(dev)
        del z_band_slots, z_slot_events, o_sub_flat, o_band_flat, g_band_flat
        stage3_s = time.perf_counter() - t3_0

        if own_z_table:
            assert isinstance(target_obj, torch.Tensor)
            host_z.copy_to_tensor(target_obj)
    finally:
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
