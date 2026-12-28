"""Algorithm 3 Diffusion: double-buffered pinned ``HostStack`` streaming for factored orbit logits.

Promoted from ``benchmarks/accuracy/_gate108_host_l_orb.py``. Reuses ``src/runtime/host_grid.py``
(:class:`HostStack`, :class:`SliceWriter`, :func:`slice_buffers`, :func:`read_slices`,
:func:`active_pinned_bytes`) and ``src/runtime/offload_events.py`` (:class:`Recorder`,
:func:`union_seconds`) with zero new CUDA kernels.

Memory and stride invariants:
  - Slices in ``HostStack`` are ordered ``(layer, head, k)`` across ``count = num_layers * num_heads * k_orb``
    square ``[l_stride, l_stride]`` slices.
  - Each layer occupies one contiguous group of ``group = num_heads * k_orb`` slices, so ``read_slices``
    copies a whole layer with one contiguous H2D transfer and views it as
    ``[num_heads, k_orb, unit_len, l_stride]`` with row-major strides
    ``(k_orb * l_stride**2, l_stride**2, l_stride, 1)``.
  - :func:`build_host_orbit_logits` writes one row band of one layer at a time through :class:`SliceWriter`,
    so conditioning never allocates full ``[num_layers, H, K_orb, L, l_stride]`` or a second full pair
    grid on GPU, and explicitly zeroes pad columns ``[unit_len:l_stride]`` and pad rows
    ``[unit_len:l_stride]``.
  - ``slice_buffers`` are allocated once on the target device and reused across all denoising steps
    with zero per-step GPU allocation, and every pinned buffer is deterministically unlocked on exit
    or exception so ``active_pinned_bytes() == 0``.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Iterator
from typing import Any

import torch

from src.runtime.constants import DEFAULT_PREFETCH_DEPTH, GIB
from src.runtime.host_grid import (
    HostStack,
    SliceWriter,
    active_pinned_bytes,
    band_bounds,
    read_slices,
    slice_buffers,
)
from src.runtime.offload_events import Recorder, union_seconds

__all__ = [
    "DEFAULT_ORBIT_LOGITS_OFFLOAD",
    "DEFAULT_ORBIT_LOGITS_OFFLOAD_MAX_GIB",
    "DEFAULT_ORBIT_LOGITS_PREFETCH_DEPTH",
    "DEFAULT_ORBIT_LOGITS_WRITE_BAND_ROWS",
    "VALID_ORBIT_LOGITS_OFFLOAD_MODES",
    "HostOrbitLogits",
    "active_pinned_bytes",
    "build_host_orbit_logits",
    "estimate_host_stack_bytes",
    "estimate_orbit_logits_bytes",
    "should_offload_orbit_logits",
    "summarize_orbit_logits_events",
    "validate_orbit_logits_offload_policy",
]

VALID_ORBIT_LOGITS_OFFLOAD_MODES: tuple[str, ...] = ("auto", "never", "always")
DEFAULT_ORBIT_LOGITS_OFFLOAD: str = "auto"
DEFAULT_ORBIT_LOGITS_OFFLOAD_MAX_GIB: float = 16.0
DEFAULT_ORBIT_LOGITS_PREFETCH_DEPTH: int = DEFAULT_PREFETCH_DEPTH
# Multiple of PROJECTION_TILE['block_m'] == 64 (src/kernels/constants.py) for bit-exact row bands.
DEFAULT_ORBIT_LOGITS_WRITE_BAND_ROWS: int = 64


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _dtype_element_size(dtype: torch.dtype) -> int:
    return int(torch.empty((), dtype=dtype).element_size())


def validate_orbit_logits_offload_policy(
    mode: str,
    max_gib: float = DEFAULT_ORBIT_LOGITS_OFFLOAD_MAX_GIB,
    prefetch_depth: int = DEFAULT_ORBIT_LOGITS_PREFETCH_DEPTH,
) -> tuple[str, float, int]:
    """Validate ``(mode, max_gib, prefetch_depth)`` arguments for host orbit-logit streaming."""
    if not isinstance(mode, str) or mode not in VALID_ORBIT_LOGITS_OFFLOAD_MODES:
        raise ValueError(
            f"orbit logits offload mode must be one of {VALID_ORBIT_LOGITS_OFFLOAD_MODES}, got {mode!r}"
        )
    if isinstance(max_gib, bool) or not isinstance(max_gib, (int, float)):
        raise ValueError(f"max_gib must be a finite non-negative number, got {max_gib!r}")
    max_gib_f = float(max_gib)
    if not math.isfinite(max_gib_f) or max_gib_f < 0.0:
        raise ValueError(f"max_gib must be finite and >= 0, got {max_gib!r}")
    if isinstance(prefetch_depth, bool) or not isinstance(prefetch_depth, int) or prefetch_depth < 0:
        raise ValueError(f"prefetch_depth must be a non-negative integer, got {prefetch_depth!r}")
    return mode, max_gib_f, int(prefetch_depth)


def estimate_orbit_logits_bytes(
    num_layers: int,
    num_heads: int,
    k_orb: int,
    unit_len: int,
    l_stride: int,
    dtype: torch.dtype,
) -> int:
    """Exact logical byte footprint ``num_layers * num_heads * k_orb * unit_len * l_stride * dtype_bytes``."""
    dims = (num_layers, num_heads, k_orb, unit_len, l_stride)
    if any(isinstance(v, bool) or int(v) <= 0 for v in dims):
        raise ValueError(f"all orbit logit dimensions must be positive, got {dims}")
    if int(l_stride) < int(unit_len):
        raise ValueError(f"l_stride ({l_stride}) must be >= unit_len ({unit_len})")
    return int(num_layers) * int(num_heads) * int(k_orb) * int(unit_len) * int(l_stride) * _dtype_element_size(dtype)


def estimate_host_stack_bytes(
    num_layers: int,
    num_heads: int,
    k_orb: int,
    l_stride: int,
    dtype: torch.dtype,
) -> int:
    """Exact ``HostStack`` pinned byte footprint ``num_layers * num_heads * k_orb * l_stride^2 * dtype_bytes``."""
    dims = (num_layers, num_heads, k_orb, l_stride)
    if any(isinstance(v, bool) or int(v) <= 0 for v in dims):
        raise ValueError(f"all HostStack dimensions must be positive, got {dims}")
    return int(num_layers) * int(num_heads) * int(k_orb) * int(l_stride) * int(l_stride) * _dtype_element_size(dtype)


def should_offload_orbit_logits(
    num_layers: int,
    num_heads: int,
    k_orb: int,
    unit_len: int,
    l_stride: int,
    dtype: torch.dtype,
    *,
    mode: str = DEFAULT_ORBIT_LOGITS_OFFLOAD,
    max_gib: float = DEFAULT_ORBIT_LOGITS_OFFLOAD_MAX_GIB,
) -> bool:
    """Route factored diffusion logits between GPU-resident (``False``) and pinned ``HostStack`` (``True``)."""
    eff_mode, eff_max_gib, _ = validate_orbit_logits_offload_policy(
        mode, max_gib, DEFAULT_ORBIT_LOGITS_PREFETCH_DEPTH,
    )
    nbytes = estimate_orbit_logits_bytes(num_layers, num_heads, k_orb, unit_len, l_stride, dtype)
    if eff_mode == "never":
        return False
    if eff_mode == "always":
        return True
    return nbytes > eff_max_gib * GIB


class HostOrbitLogits:
    """Pinned ``HostStack`` backing factored ``L_orb`` with reusable double-buffered GPU ``slice_buffers``."""

    def __init__(
        self,
        stack: HostStack,
        *,
        num_layers: int,
        num_heads: int,
        k_orb: int,
        unit_len: int,
        l_stride: int,
        device: torch.device | str,
        prefetch_depth: int = DEFAULT_ORBIT_LOGITS_PREFETCH_DEPTH,
        buffers: list[torch.Tensor] | None = None,
    ) -> None:
        _, _, eff_depth = validate_orbit_logits_offload_policy("always", 0.0, prefetch_depth)
        estimate_orbit_logits_bytes(num_layers, num_heads, k_orb, unit_len, l_stride, stack.dtype)
        expected_count = int(num_layers) * int(num_heads) * int(k_orb)
        if stack.count != expected_count or stack.side != int(l_stride):
            raise ValueError(
                f"HostStack shape ({stack.count}, {stack.side}, {stack.side}) mismatches "
                f"({expected_count}, {l_stride}, {l_stride})"
            )
        self.stack = stack
        self.num_layers = int(num_layers)
        self.num_heads = int(num_heads)
        self.k_orb = int(k_orb)
        self.unit_len = int(unit_len)
        self.l_stride = int(l_stride)
        self.group = self.num_heads * self.k_orb
        self.dtype = stack.dtype
        self.device = _resolve_device(device)
        self.prefetch_depth = eff_depth
        self.buffers: list[torch.Tensor] | None = None if buffers is None else list(buffers)

    @property
    def closed(self) -> bool:
        return self.stack.closed

    @property
    def pinned(self) -> bool:
        return self.stack.pinned

    @property
    def logical_nbytes(self) -> int:
        return estimate_orbit_logits_bytes(
            self.num_layers, self.num_heads, self.k_orb, self.unit_len, self.l_stride, self.dtype,
        )

    @property
    def host_nbytes(self) -> int:
        return int(self.stack.nbytes)

    @property
    def gpu_buffer_nbytes(self) -> int:
        if not self.buffers:
            return 0
        return sum(int(buf.numel() * buf.element_size()) for buf in self.buffers)

    @property
    def logical_gib(self) -> float:
        return float(self.logical_nbytes) / float(GIB)

    @property
    def host_gib(self) -> float:
        return float(self.host_nbytes) / float(GIB)

    @property
    def gpu_buffer_gib(self) -> float:
        return float(self.gpu_buffer_nbytes) / float(GIB)

    def ensure_buffers(self, device: torch.device | str | None = None) -> list[torch.Tensor]:
        """Allocate reusable ``slice_buffers`` once for ``device`` (zero per-step allocation afterwards)."""
        if self.closed:
            raise RuntimeError("HostOrbitLogits is closed")
        target = self.device if device is None else _resolve_device(device)
        if self.buffers is None:
            self.buffers = slice_buffers(
                self.stack, self.group, target, prefetch_depth=self.prefetch_depth,
            )
            self.device = target
            return self.buffers
        if self.buffers[0].device != target:
            raise ValueError(
                f"HostOrbitLogits buffers live on {self.buffers[0].device}, requested {target}"
            )
        return self.buffers

    def iter_layers(self, device: torch.device | str | None = None) -> Iterator[tuple[int, torch.Tensor]]:
        """Yield ``(layer_idx, l_orb_layer)`` views of shape ``[H, K_orb, unit_len, l_stride]``."""
        if self.closed:
            raise RuntimeError("HostOrbitLogits is closed")
        bufs = self.ensure_buffers(device)
        target = self.device
        layer_iter = read_slices(
            self.stack, self.group, target, buffers=bufs, prefetch_depth=self.prefetch_depth,
        )
        try:
            for layer_idx, (first, stop, slices) in enumerate(layer_iter):
                exp_first = layer_idx * self.group
                exp_stop = exp_first + self.group
                if (first, stop) != (exp_first, exp_stop):
                    raise RuntimeError(
                        f"HostOrbitLogits layer {layer_idx} expected slices [{exp_first}, {exp_stop}), "
                        f"got [{first}, {stop})"
                    )
                l_orb_blk = slices.view(
                    self.num_heads, self.k_orb, self.l_stride, self.l_stride,
                )[:, :, : self.unit_len, :]
                yield layer_idx, l_orb_blk
        finally:
            layer_iter.close()

    def close(self) -> None:
        """Release reusable GPU buffers, wait for copy streams, unlock pages, and free host memory."""
        self.buffers = None
        self.stack.close()

    def __enter__(self) -> HostOrbitLogits:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


@torch.no_grad()
def build_host_orbit_logits(
    *,
    num_layers: int,
    num_heads: int,
    k_orb: int,
    unit_len: int,
    l_stride: int,
    dtype: torch.dtype,
    device: torch.device | str,
    project_layer_k_band: Callable[[int, int, int, int], torch.Tensor],
    prefetch_depth: int = DEFAULT_ORBIT_LOGITS_PREFETCH_DEPTH,
    write_band_rows: int = DEFAULT_ORBIT_LOGITS_WRITE_BAND_ROWS,
    pin: bool | None = None,
    allocate_buffers: bool = False,
) -> HostOrbitLogits:
    """Build a :class:`HostOrbitLogits` row-band by row-band via :class:`SliceWriter` with bounded GPU scratch.

    ``project_layer_k_band(layer, k, r0, r1)`` must return a ``[num_heads, r1 - r0, unit_len]`` tensor in
    ``dtype`` on ``device``. Pad columns ``[unit_len:l_stride]`` and pad rows ``[unit_len:l_stride]`` are
    explicitly zeroed before writing into ``HostStack``. Closes the underlying ``HostStack`` on any error.
    """
    _, _, eff_depth = validate_orbit_logits_offload_policy("always", 0.0, prefetch_depth)
    estimate_orbit_logits_bytes(num_layers, num_heads, k_orb, unit_len, l_stride, dtype)
    if isinstance(write_band_rows, bool) or int(write_band_rows) <= 0:
        raise ValueError(f"write_band_rows must be positive, got {write_band_rows!r}")

    eff_device = _resolve_device(device)
    eff_pin = (eff_device.type == "cuda") if pin is None else bool(pin)
    group = int(num_heads) * int(k_orb)
    eff_band_rows = min(int(write_band_rows), int(l_stride))

    stack = HostStack(int(num_layers) * group, int(l_stride), dtype, pin=eff_pin)
    try:
        writer = SliceWriter(stack, group, eff_band_rows, eff_device)
        scratch = torch.empty(group * eff_band_rows * int(l_stride), device=eff_device, dtype=dtype)
        try:
            for layer in range(int(num_layers)):
                first = layer * group
                stop = first + group
                for r0, r1 in band_bounds(int(unit_len), eff_band_rows):
                    rows = r1 - r0
                    band_view = scratch[: group * rows * int(l_stride)].view(
                        int(num_heads), int(k_orb), rows, int(l_stride),
                    )
                    if int(l_stride) > int(unit_len):
                        band_view[:, :, :, int(unit_len) :].zero_()
                    for k in range(int(k_orb)):
                        proj_k = project_layer_k_band(layer, k, r0, r1)
                        exp_shape = (int(num_heads), rows, int(unit_len))
                        if tuple(proj_k.shape) != exp_shape:
                            raise ValueError(
                                f"project_layer_k_band({layer}, {k}, {r0}, {r1}) returned "
                                f"{tuple(proj_k.shape)}, expected {exp_shape}"
                            )
                        band_view[:, k, :, : int(unit_len)].copy_(proj_k)
                        del proj_k
                    writer.store(first, stop, r0, r1, band_view.view(group, rows, int(l_stride)))
                if int(l_stride) > int(unit_len):
                    for p0, p1 in band_bounds(int(l_stride) - int(unit_len), eff_band_rows):
                        pr = p1 - p0
                        pad_view = scratch[: group * pr * int(l_stride)].view(group, pr, int(l_stride))
                        pad_view.zero_()
                        writer.store(first, stop, int(unit_len) + p0, int(unit_len) + p1, pad_view)
        finally:
            writer.close()
            del writer, scratch

        holder = HostOrbitLogits(
            stack,
            num_layers=int(num_layers),
            num_heads=int(num_heads),
            k_orb=int(k_orb),
            unit_len=int(unit_len),
            l_stride=int(l_stride),
            device=eff_device,
            prefetch_depth=eff_depth,
            buffers=None,
        )
        if allocate_buffers:
            holder.ensure_buffers(eff_device)
        return holder
    except BaseException:
        stack.close()
        raise


def summarize_orbit_logits_events(
    recorder: Recorder,
    *,
    phase: str | None = None,
) -> dict[str, Any]:
    """Summarize ``offload_events.Recorder`` copy, stall, and overlap metrics for ``HostStack`` slices."""
    summary = recorder.summary()
    items = recorder.items()
    tl = recorder.timeline()

    if phase is None:
        phases = list(summary.keys())
    elif phase in summary:
        phases = [phase]
    else:
        phases = []

    load_spans = [
        (float(c["start_s"]), float(c["end_s"]))
        for c in tl["copies"]
        if c["item"] == "slice" and c["kind"] == "load" and (phase is None or c["phase"] == phase)
    ]
    store_spans = [
        (float(c["start_s"]), float(c["end_s"]))
        for c in tl["copies"]
        if c["item"] == "slice" and c["kind"] == "store" and (phase is None or c["phase"] == phase)
    ]
    compute_spans = [
        (float(c["start_s"]), float(c["end_s"]))
        for c in tl["computes"]
        if c["kind"] == "slice" and (phase is None or c["phase"] == phase)
    ]

    load_s = union_seconds(load_spans)
    store_s = union_seconds(store_spans)
    compute_s = union_seconds(compute_spans)
    union_lc_s = union_seconds(load_spans + compute_spans)
    overlap_s = max(0.0, load_s + compute_s - union_lc_s)

    first_wait_s = 0.0
    inner_wait_s = 0.0
    last_wait_s = 0.0
    ring_end_wait_s = 0.0
    page_lock_s = 0.0
    host_wait_s = 0.0
    gib_loaded = 0.0
    gib_stored = 0.0
    loads = 0
    stores = 0
    median_rates: list[float] = []

    for pname in phases:
        p = summary[pname]
        ro = p["stall"]["read_only"]
        first_wait_s += float(ro["first"])
        inner_wait_s += float(ro["inner"])
        last_wait_s += float(ro["last"])
        ring_end_wait_s += float(p["ring_end_wait_s"])
        page_lock_s += float(p["page_lock_s"])
        host_wait_s += float(p["host_wait_s"])
        slice_load = items.get(pname, {}).get(("slice", "load"))
        if slice_load is not None:
            gib_loaded += float(slice_load["gib"])
            loads += int(slice_load["copies"])
            if math.isfinite(float(slice_load["median_gib_per_s"])):
                median_rates.append(float(slice_load["median_gib_per_s"]))
        slice_store = items.get(pname, {}).get(("slice", "store"))
        if slice_store is not None:
            gib_stored += float(slice_store["gib"])
            stores += int(slice_store["copies"])

    stall_s = first_wait_s + inner_wait_s + last_wait_s
    overlap_pct = (100.0 * overlap_s / load_s) if load_s > 0.0 else 0.0
    achieved_h2d = (gib_loaded / load_s) if load_s > 0.0 else 0.0
    return {
        "phase": phase,
        "loads": loads,
        "stores": stores,
        "gib_loaded": round(gib_loaded, 6),
        "gib_stored": round(gib_stored, 6),
        "load_ms": round(load_s * 1e3, 4),
        "store_ms": round(store_s * 1e3, 4),
        "compute_ms": round(compute_s * 1e3, 4),
        "overlap_ms": round(overlap_s * 1e3, 4),
        "overlap_pct": round(overlap_pct, 2),
        "load_wait_ms": round(stall_s * 1e3, 4),
        "first_wait_ms": round(first_wait_s * 1e3, 4),
        "inner_wait_ms": round(inner_wait_s * 1e3, 4),
        "last_wait_ms": round(last_wait_s * 1e3, 4),
        "ring_end_wait_ms": round(ring_end_wait_s * 1e3, 4),
        "page_lock_ms": round(page_lock_s * 1e3, 4),
        "host_wait_ms": round(host_wait_s * 1e3, 4),
        "achieved_h2d_gib_per_s": round(achieved_h2d, 3),
        "median_h2d_gib_per_s": (
            round(median_rates[0], 3)
            if len(median_rates) == 1
            else (round(sum(median_rates) / len(median_rates), 3) if median_rates else None)
        ),
    }
