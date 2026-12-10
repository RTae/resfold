"""Opt-in macro memory/phase sampler and micro stream-overlap timeline builder.

Captures two complementary views of a whole-model ResFold or BF16 offload fold without adding GPU
synchronizations during execution:

1. **Macro resource timeline (``samples`` + ``bins_1s``):**
   - A daemon host thread samples non-blocking PyTorch CUDA memory counters
     (``memory_allocated``, ``memory_reserved``) and OS host memory (``/proc/self/status``
     ``VmRSS`` and pinned ``VmLck`` on Linux) at ``interval_s`` (default ``0.1 s``), plus exact
     samples on every phase transition.
   - Raw CUDA event intervals from :meth:`src.runtime.offload_events.Recorder.timeline` are binned
     into ``bin_s`` (default ``1.0 s``) buckets reporting instantaneous H2D/D2H throughput
     (``GiB/s``), copy/quant/stall busy fractions, and estimated GPU compute overlap.

2. **Micro stream-overlap windows (``windows``):**
   - Extracts compact raw ``(start_s, end_s)`` event slices for a representative mid-trunk window
     and late low-noise diffusion window so a Gantt plotter can render exact millisecond stream
     overlap (``H2D`` || ``D2H`` || ``Pack/Unpack`` || ``Exposed Stall``) while keeping
     ``timeline.json`` compact.
"""

from __future__ import annotations

import math
import os
import resource
import sys
import threading
import time
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import torch

from src.runtime.host_grid import active_pinned_bytes
from src.runtime.offload_events import union_seconds

SCHEMA_VERSION = "resfold.timeline.v1"
_GIB = float(1024**3)


def read_proc_memory_gib() -> tuple[float, float | None]:
    """Return ``(rss_gib, pinned_vmlck_gib)`` for the current process without blocking GPU streams.

    On Linux reads ``/proc/self/status`` (``VmRSS`` and ``VmLck`` in kB). On non-Linux platforms
    falls back to ``ru_maxrss`` for RSS and ``None`` for pinned memory.
    """
    status_path = Path("/proc/self/status")
    if status_path.is_file():
        rss_kb: int | None = None
        lck_kb: int | None = None
        try:
            for line in status_path.read_text(encoding="utf-8", errors="ignore").splitlines():
                if line.startswith("VmRSS:"):
                    rss_kb = int(line.split()[1])
                elif line.startswith("VmLck:"):
                    lck_kb = int(line.split()[1])
        except (OSError, ValueError, IndexError):
            rss_kb = None
        if rss_kb is not None:
            return rss_kb / (1024.0 * 1024.0), (None if lck_kb is None else lck_kb / (1024.0 * 1024.0))
    raw_rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    rss_bytes = float(raw_rss) if sys.platform == "darwin" else float(raw_rss) * 1024.0
    return rss_bytes / _GIB, None


class TimelineSampler:
    """Background daemon sampler for GPU/CPU memory and phase transitions during one fold."""

    def __init__(self, device: torch.device, *, interval_s: float = 0.1) -> None:
        if interval_s <= 0.0:
            raise ValueError(f"interval_s must be positive, got {interval_s!r}")
        self.device = torch.device(device)
        self.interval_s = float(interval_s)
        self._lock = threading.Lock()
        self._stop = threading.Event()
        self._stopped = False
        self._thread: threading.Thread | None = None
        self._t0: float = 0.0
        self._phase_start: float = 0.0
        self._current_phase: str = "init"
        self.samples: list[dict[str, Any]] = []
        self.phase_spans: list[dict[str, Any]] = []

    def _snapshot(self, phase: str, t_now: float) -> dict[str, Any]:
        if self.device.type == "cuda":
            gpu_alloc = torch.cuda.memory_allocated(self.device) / _GIB
            gpu_resv = torch.cuda.memory_reserved(self.device) / _GIB
        else:
            gpu_alloc = 0.0
            gpu_resv = 0.0
        cpu_rss, proc_pinned = read_proc_memory_gib()
        host_pinned = active_pinned_bytes() / _GIB
        if host_pinned > 0.0:
            cpu_pinned: float | None = max(host_pinned, proc_pinned or 0.0)
        else:
            cpu_pinned = proc_pinned
        return {
            "t_s": round(max(0.0, t_now - self._t0), 4),
            "phase": phase,
            "gpu_alloc_gib": round(gpu_alloc, 4),
            "gpu_resv_gib": round(gpu_resv, 4),
            "cpu_rss_gib": round(cpu_rss, 4),
            "cpu_pinned_gib": None if cpu_pinned is None else round(cpu_pinned, 4),
        }

    def start(self, initial_phase: str = "init") -> None:
        now = time.perf_counter()
        with self._lock:
            self._t0 = now
            self._phase_start = now
            self._current_phase = initial_phase
            self.samples.clear()
            self.phase_spans.clear()
            self.samples.append(self._snapshot(initial_phase, now))
        self._stop.clear()
        self._stopped = False
        self._thread = threading.Thread(target=self._run, name="resfold-timeline-sampler", daemon=True)
        self._thread.start()

    def _run(self) -> None:
        while not self._stop.wait(self.interval_s):
            now = time.perf_counter()
            with self._lock:
                self.samples.append(self._snapshot(self._current_phase, now))

    def mark_phase_end(self, completed_phase: str, next_phase: str | None = None) -> None:
        """Record the end of ``completed_phase`` and switch live label to ``next_phase``."""
        now = time.perf_counter()
        with self._lock:
            # Backfill earlier samples labeled with the placeholder phase name before completion.
            t_start = max(0.0, self._phase_start - self._t0)
            t_end = max(t_start, now - self._t0)
            for s in reversed(self.samples):
                if s["t_s"] < t_start - 1e-6:
                    break
                if s["phase"] == self._current_phase:
                    s["phase"] = completed_phase
            self.phase_spans.append(
                {
                    "phase": completed_phase,
                    "start_s": round(t_start, 4),
                    "end_s": round(t_end, 4),
                    "duration_s": round(t_end - t_start, 4),
                }
            )
            self.samples.append(self._snapshot(completed_phase, now))
            self._phase_start = now
            self._current_phase = next_phase or "next"

    def stop(self) -> None:
        if self._stopped:
            return
        self._stopped = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
            self._thread = None
        now = time.perf_counter()
        with self._lock:
            last_phase = self.phase_spans[-1]["phase"] if self.phase_spans else self._current_phase
            self.samples.append(self._snapshot(last_phase, now))


def _clip_intervals_to_bin(
    spans: Sequence[tuple[float, float]],
    b0: float,
    b1: float,
) -> list[tuple[float, float]]:
    out: list[tuple[float, float]] = []
    for s, e in spans:
        if e <= b0 or s >= b1:
            continue
        cs = b0 if s < b0 else s
        ce = b1 if e > b1 else e
        if ce > cs:
            out.append((cs, ce))
    return out


def bin_stream_events(
    raw_events: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    wall_s: float,
    bin_s: float = 1.0,
) -> list[dict[str, Any]]:
    """Aggregate raw CUDA event intervals into fixed ``bin_s`` macro activity buckets."""
    if bin_s <= 0.0:
        raise ValueError(f"bin_s must be positive, got {bin_s!r}")
    copies = raw_events.get("copies", ())
    kernels = raw_events.get("kernels", ())
    stalls = raw_events.get("stalls", ())
    computes = raw_events.get("computes", ())

    max_end = max(
        [float(wall_s)]
        + [float(ev["end_s"]) for ev in copies]
        + [float(ev["end_s"]) for ev in kernels]
        + [float(ev["end_s"]) for ev in stalls]
        + [float(ev["end_s"]) for ev in computes],
        default=0.0,
    )
    n_bins = max(1, int(math.ceil(max_end / bin_s)))

    h2d_bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    d2h_bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    h2d_bytes = [0.0] * n_bins
    d2h_bytes = [0.0] * n_bins
    quant_bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    stall_bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]
    compute_bins: list[list[tuple[float, float]]] = [[] for _ in range(n_bins)]

    def _scatter(s: float, e: float, target: list[list[tuple[float, float]]], byte_acc: list[float] | None, nbytes: float) -> None:
        if e <= s or e <= 0.0:
            return
        s0 = max(0.0, s)
        dur = e - s0
        i0 = max(0, min(n_bins - 1, int(s0 // bin_s)))
        i1 = max(0, min(n_bins - 1, int(max(s0, e - 1e-12) // bin_s)))
        for idx in range(i0, i1 + 1):
            b0 = idx * bin_s
            b1 = (idx + 1) * bin_s
            cs = max(s0, b0)
            ce = min(e, b1)
            if ce > cs:
                target[idx].append((cs, ce))
                if byte_acc is not None and dur > 0.0:
                    byte_acc[idx] += nbytes * ((ce - cs) / dur)

    for ev in copies:
        s, e, nb = float(ev["start_s"]), float(ev["end_s"]), float(ev.get("nbytes", 0))
        if ev.get("kind") == "load":
            _scatter(s, e, h2d_bins, h2d_bytes, nb)
        elif ev.get("kind") == "store":
            _scatter(s, e, d2h_bins, d2h_bytes, nb)

    for ev in kernels:
        _scatter(float(ev["start_s"]), float(ev["end_s"]), quant_bins, None, 0.0)

    for ev in stalls:
        _scatter(float(ev["start_s"]), float(ev["end_s"]), stall_bins, None, 0.0)

    for ev in computes:
        _scatter(float(ev["start_s"]), float(ev["end_s"]), compute_bins, None, 0.0)

    bins: list[dict[str, Any]] = []
    for idx in range(n_bins):
        b0 = idx * bin_s
        b1 = min((idx + 1) * bin_s, max(max_end, 1e-6))
        width = max(b1 - b0, 1e-6)
        h2d_u = union_seconds(h2d_bins[idx])
        d2h_u = union_seconds(d2h_bins[idx])
        copy_u = union_seconds(h2d_bins[idx] + d2h_bins[idx])
        quant_u = union_seconds(quant_bins[idx])
        stall_u = union_seconds(stall_bins[idx])
        compute_u = union_seconds(compute_bins[idx])
        bins.append(
            {
                "t_start_s": round(b0, 3),
                "t_end_s": round(b1, 3),
                "t_mid_s": round(0.5 * (b0 + b1), 3),
                "h2d_gib_per_s": round((h2d_bytes[idx] / _GIB) / width, 3),
                "d2h_gib_per_s": round((d2h_bytes[idx] / _GIB) / width, 3),
                "h2d_busy_frac": round(min(1.0, h2d_u / width), 4),
                "d2h_busy_frac": round(min(1.0, d2h_u / width), 4),
                "copy_busy_frac": round(min(1.0, copy_u / width), 4),
                "quant_busy_frac": round(min(1.0, quant_u / width), 4),
                "stall_busy_frac": round(min(1.0, stall_u / width), 4),
                "compute_busy_frac": round(min(1.0, compute_u / width), 4),
            }
        )
    return bins


def extract_micro_window(
    raw_events: Mapping[str, Sequence[Mapping[str, Any]]],
    *,
    phase: str,
    anchor_frac: float = 0.5,
    window_s: float = 1.5,
    max_events_per_kind: int = 2000,
    phase_span: tuple[float, float] | None = None,
) -> dict[str, Any] | None:
    """Slice a compact millisecond-resolution stream-overlap window inside ``phase``."""
    copies = [ev for ev in raw_events.get("copies", ()) if ev.get("phase") == phase]
    kernels = [ev for ev in raw_events.get("kernels", ()) if ev.get("phase") == phase]
    stalls = [ev for ev in raw_events.get("stalls", ()) if ev.get("phase") == phase]
    computes = [ev for ev in raw_events.get("computes", ()) if ev.get("phase") == phase]
    all_ev = [*copies, *kernels, *stalls, *computes]
    if not all_ev:
        return None

    # In diffusion, prefer low-noise copies in the second half of the phase when present;
    # otherwise anchor inside the denoising compute loop instead of startup table copies.
    effective_anchor = anchor_frac
    if phase == "diffusion":
        if phase_span is not None and phase_span[1] > phase_span[0]:
            late_cut = phase_span[0] + 0.45 * (phase_span[1] - phase_span[0])
            late_copies = [ev for ev in copies if float(ev["start_s"]) >= late_cut]
        else:
            all_t0 = min(float(ev["start_s"]) for ev in all_ev)
            all_t1 = max(float(ev["end_s"]) for ev in all_ev)
            late_cut = all_t0 + 0.45 * (all_t1 - all_t0)
            late_copies = [ev for ev in copies if float(ev["start_s"]) >= late_cut]
        if late_copies:
            anchor_pool = late_copies
            effective_anchor = 0.5
        elif computes:
            anchor_pool = computes
        else:
            anchor_pool = copies if copies else all_ev
    else:
        anchor_pool = copies if copies else (computes if computes else all_ev)

    t_min = min(float(ev["start_s"]) for ev in anchor_pool)
    t_max = max(float(ev["end_s"]) for ev in anchor_pool)
    span = max(0.0, t_max - t_min)
    if span <= window_s:
        w0, w1 = t_min, t_max
    else:
        center = t_min + effective_anchor * span
        w0 = max(t_min, min(t_max - window_s, center - 0.5 * window_s))
        w1 = w0 + window_s

    def _slice(events: Sequence[Mapping[str, Any]], extra_keys: tuple[str, ...]) -> list[dict[str, Any]]:
        sliced: list[dict[str, Any]] = []
        for ev in events:
            s, e = float(ev["start_s"]), float(ev["end_s"])
            if e <= w0 or s >= w1:
                continue
            item: dict[str, Any] = {
                "start_ms": round((max(s, w0) - w0) * 1e3, 3),
                "end_ms": round((min(e, w1) - w0) * 1e3, 3),
            }
            for k in extra_keys:
                if k in ev:
                    item[k] = ev[k]
            sliced.append(item)
            if len(sliced) >= max_events_per_kind:
                break
        return sliced

    return {
        "phase": phase,
        "window_start_s": round(w0, 4),
        "window_end_s": round(w1, 4),
        "window_ms": round((w1 - w0) * 1e3, 3),
        "copies": _slice(copies, ("kind", "nbytes", "item")),
        "kernels": _slice(kernels, ("kind",)),
        "stalls": _slice(stalls, ("ring", "band")),
        "computes": _slice(computes, ("kind",)),
    }


def build_timeline_payload(
    *,
    meta: Mapping[str, Any],
    samples: Sequence[Mapping[str, Any]],
    phase_spans: Sequence[Mapping[str, Any]],
    raw_events: Mapping[str, Sequence[Mapping[str, Any]]] | None,
    wall_s: float,
    bin_s: float = 1.0,
    window_s: float = 1.5,
) -> dict[str, Any]:
    """Assemble the compact ``timeline.json`` artifact for plotting macro and micro overlap."""
    events = raw_events or {"copies": [], "kernels": [], "stalls": [], "computes": []}
    bins = bin_stream_events(events, wall_s=wall_s, bin_s=bin_s)
    span_by_phase: dict[str, tuple[float, float]] = {}
    for sp in phase_spans:
        ph = str(sp.get("phase") or "")
        if ph:
            span_by_phase[ph] = (float(sp.get("start_s", 0.0)), float(sp.get("end_s", 0.0)))
    windows = {
        "trunk": extract_micro_window(
            events, phase="trunk", anchor_frac=0.5, window_s=window_s, phase_span=span_by_phase.get("trunk")
        ),
        "diffusion": extract_micro_window(
            events,
            phase="diffusion",
            anchor_frac=0.82,
            window_s=window_s,
            phase_span=span_by_phase.get("diffusion"),
        ),
        "heads": extract_micro_window(
            events, phase="heads", anchor_frac=0.5, window_s=window_s, phase_span=span_by_phase.get("heads")
        ),
    }
    return {
        "schema_version": SCHEMA_VERSION,
        "meta": dict(meta),
        "wall_s": round(float(wall_s), 4),
        "bin_s": float(bin_s),
        "pid": os.getpid(),
        "phase_spans": list(phase_spans),
        "samples": list(samples),
        "bins_1s": bins,
        "windows": windows,
    }
