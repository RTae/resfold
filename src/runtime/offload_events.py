"""Copy and wait events of the host grid's band copies, for the events forward of the speed gate.

Item 4 of the speed gate. A :class:`Recorder` that
:func:`set_recorder` installs gets, from ``src/runtime/host_grid.py``:

    copy       timing events before and after each band load and store, on the copy's own stream, with the item that
               it moves: a band, a tile (a block of a host grid that is no band), a slab of operand ``b`` or a slice of
               a host stack
    stall      timing events before and after each wait of the compute stream for a band (``BandRing``), with the
               ring kind (``read_only`` without write-back, ``update`` with it) and the band's position: ``first``,
               ``inner`` or ``last``. A ring of one band counts its band as ``first``. The waits at the ring's end
               for its copy streams take the position ``end``
    host_wait  the host's seconds in the synchronizes of ``HostTensor.close`` and ``HostGrid.release``
    page_lock  the seconds of ``cudaHostRegister`` in ``HostTensor.pin``

Each record belongs to the phase that :meth:`Recorder.phase` named last. No record makes a host synchronize. Call
:meth:`Recorder.summary` after the device is synchronized. Without a recorder, the default, the host grid makes no
timing event and reads no timer.

The first :meth:`Recorder.phase` call records the origin event. Call it right after a synchronize, as
``benchmarks/run/official_model.py``'s ``Phases.start`` does, so every later event lies after the origin. Each time is
then the origin's ``elapsed_time`` to the event. The union of the copy intervals is ``copy_s``: the time in which at
least one load or store runs. :meth:`Recorder.items` gives each item's loads and stores on their own, with the rate of
each copy over its own interval.
"""

from __future__ import annotations

import statistics
from collections import defaultdict

import torch

__all__ = ["BANDS", "COMPUTE_KINDS", "COPY_ITEMS", "COPY_KINDS", "KERNEL_KINDS", "RING_KINDS", "Recorder",
           "band_position", "get_recorder", "set_recorder", "union_seconds"]

COPY_KINDS = ("load", "store")
COPY_ITEMS = ("band", "tile", "slab", "slice")
KERNEL_KINDS = ("pack", "unpack", "unpack_hi")
COMPUTE_KINDS = ("band", "diffusion", "slice")
RING_KINDS = ("read_only", "update")
BANDS = ("first", "inner", "last")
RING_END = "end"
_RECORDER = None


def set_recorder(recorder):
    """Install ``recorder`` for the host grid (``None`` turns the events off). Returns the one it replaces."""
    global _RECORDER
    previous, _RECORDER = _RECORDER, recorder
    return previous


def get_recorder():
    """The installed recorder, or ``None``."""
    return _RECORDER


def band_position(k: int, count: int) -> str:
    """The position of band ``k`` of ``count`` bands: ``first``, ``inner`` or ``last``."""
    return "first" if k == 0 else "last" if k == count - 1 else "inner"


def union_seconds(intervals) -> float:
    """The length of the union of ``(start, end)`` intervals."""
    total, reach = 0.0, None
    for start, end in sorted(intervals):
        if reach is None or start > reach:
            total += end - start
            reach = end
        elif end > reach:
            total += end - reach
            reach = end
    return total


class Recorder:
    """The copy and wait records of one forward, by phase (the module docstring).

    ``event_factory`` makes the timing events, by default ``torch.cuda.Event``. It is called as
    ``event_factory(enable_timing=True)``, and its events need ``record(stream)`` and ``elapsed_time(other)`` in ms.
    """

    def __init__(self, event_factory=None):
        self._factory = torch.cuda.Event if event_factory is None else event_factory
        self.origin = None
        self.current = None
        self._phases: list[str] = []
        self._copies: list[tuple] = []
        self._stalls: list[tuple] = []
        self._kernels: list[tuple] = []
        self._computes: list[tuple] = []
        self._host = defaultdict(float)

    def event(self, stream=None):
        """A timing event recorded now on ``stream``, by default the current stream."""
        if self.origin is None:
            self.origin = self._record(None)
        return self._record(stream)

    def _record(self, stream):
        event = self._factory(enable_timing=True)
        if stream is None:
            event.record()
        else:
            event.record(stream)
        return event

    def _phase_of_now(self) -> str:
        return "none" if self.current is None else self.current

    def phase(self, name: str) -> None:
        """Every later record belongs to phase ``name``. The first call records the origin."""
        if self.origin is None:
            self.origin = self._record(None)
        self.current = name
        if name not in self._phases:
            self._phases.append(name)

    def copy(self, kind: str, start, end, nbytes: int, *, item: str = "band") -> None:
        if kind not in COPY_KINDS:
            raise ValueError(f"a copy is one of {COPY_KINDS}, not {kind!r}")
        if item not in COPY_ITEMS:
            raise ValueError(f"a copy moves one of {COPY_ITEMS}, not {item!r}")
        self._copies.append((self._phase_of_now(), kind, start, end, int(nbytes), item))

    def stall(self, ring_kind: str, band: str, start, end) -> None:
        if ring_kind not in RING_KINDS:
            raise ValueError(f"a ring kind is one of {RING_KINDS}, not {ring_kind!r}")
        if band not in BANDS + (RING_END,):
            raise ValueError(f"a band is one of {BANDS + (RING_END,)}, not {band!r}")
        self._stalls.append((self._phase_of_now(), ring_kind, band, start, end))

    def host_wait(self, seconds: float) -> None:
        self._host[(self._phase_of_now(), "host_wait_s")] += seconds

    def page_lock(self, seconds: float) -> None:
        self._host[(self._phase_of_now(), "page_lock_s")] += seconds

    def cpu_pack(self, seconds: float) -> None:
        """Record CPU-side staging/gathering/packing wall seconds for the current phase."""
        self._host[(self._phase_of_now(), "cpu_pack_s")] += max(0.0, float(seconds))

    def kernel(self, kind: str, start, end) -> None:
        """Record a stream-timed pack/unpack kernel interval for the current phase."""
        if kind not in KERNEL_KINDS:
            raise ValueError(f"a kernel is one of {KERNEL_KINDS}, not {kind!r}")
        self._kernels.append((self._phase_of_now(), kind, start, end))

    def compute(self, kind: str, start, end) -> None:
        """Record a stream-timed GPU compute interval for the current phase."""
        if kind not in COMPUTE_KINDS:
            raise ValueError(f"a compute interval is one of {COMPUTE_KINDS}, not {kind!r}")
        self._computes.append((self._phase_of_now(), kind, start, end))

    def _seconds(self, event) -> float:
        return self.origin.elapsed_time(event) / 1e3

    def summary(self) -> dict:
        """``{phase: {copy_s, load_s, store_s, stall_s, stall, ring_end_wait_s, host_wait_s, page_lock_s, loads,
        stores, gib_loaded, gib_stored}}``, in the order the phases began. Call it after a synchronize."""
        names = list(self._phases)
        for record in self._copies + self._stalls:
            if record[0] not in names:
                names.append(record[0])
        for phase, _ in self._host:
            if phase not in names:
                names.append(phase)
        out = {}
        for name in names:
            spans = {kind: [(self._seconds(s), self._seconds(e)) for p, k, s, e, _, _ in self._copies
                            if p == name and k == kind] for kind in COPY_KINDS}
            sizes = {kind: [b for p, k, _, _, b, _ in self._copies if p == name and k == kind] for kind in COPY_KINDS}
            stall = {ring: dict.fromkeys(BANDS, 0.0) for ring in RING_KINDS}
            ring_end = 0.0
            for p, ring, band, s, e in self._stalls:
                if p != name:
                    continue
                seconds = self._seconds(e) - self._seconds(s)
                if band == RING_END:
                    ring_end += seconds
                else:
                    stall[ring][band] += seconds
            out[name] = dict(
                copy_s=union_seconds(spans["load"] + spans["store"]), load_s=union_seconds(spans["load"]),
                store_s=union_seconds(spans["store"]), stall_s=sum(sum(v.values()) for v in stall.values()),
                stall=stall, ring_end_wait_s=ring_end, host_wait_s=self._host.get((name, "host_wait_s"), 0.0),
                page_lock_s=self._host.get((name, "page_lock_s"), 0.0), loads=len(sizes["load"]),
                stores=len(sizes["store"]), gib_loaded=sum(sizes["load"]) / 2**30,
                gib_stored=sum(sizes["store"]) / 2**30)
        return out

    def overhead(self) -> dict:
        """``{phase: {pack_s, unpack_s, unpack_hi_s, quant_s, cpu_pack_s, pack_calls, unpack_calls,
        unpack_hi_calls}}`` in phase order. Call it after a synchronize."""
        names = list(self._phases)
        for record in (*self._copies, *self._stalls, *self._kernels):
            if record[0] not in names:
                names.append(record[0])
        for phase, _ in self._host:
            if phase not in names:
                names.append(phase)
        out: dict = {}
        for name in names:
            durations = dict.fromkeys(KERNEL_KINDS, 0.0)
            calls = dict.fromkeys(KERNEL_KINDS, 0)
            for p, kind, s, e in self._kernels:
                if p != name:
                    continue
                durations[kind] += self._seconds(e) - self._seconds(s)
                calls[kind] += 1
            out[name] = {
                "pack_s": durations["pack"],
                "unpack_s": durations["unpack"],
                "unpack_hi_s": durations["unpack_hi"],
                "quant_s": durations["pack"] + durations["unpack"] + durations["unpack_hi"],
                "cpu_pack_s": self._host.get((name, "cpu_pack_s"), 0.0),
                "pack_calls": calls["pack"],
                "unpack_calls": calls["unpack"],
                "unpack_hi_calls": calls["unpack_hi"],
            }
        return out

    def items(self) -> dict:
        """``{phase: {(item, kind): {copies, gib, copy_s, gib_per_s, min_gib_per_s, median_gib_per_s}}}`` for each item
        and kind that copied, such as ``("slab", "load")``. ``copy_s`` is the union of the copies' intervals, and
        ``gib_per_s`` the GiB over it. The rate of one copy is its GiB over its own interval, from its stream's events, so
        it excludes the waits before the copy. Call it after a synchronize."""
        out: dict = {}
        for phase, kind, start, end, nbytes, item in self._copies:
            span = (self._seconds(start), self._seconds(end))
            entry = out.setdefault(phase, {}).setdefault((item, kind), dict(spans=[], sizes=[]))
            entry["spans"].append(span)
            entry["sizes"].append(nbytes)
        for groups in out.values():
            for key, entry in groups.items():
                spans, sizes = entry["spans"], entry["sizes"]
                rates = [b / 2**30 / (e - s) for (s, e), b in zip(spans, sizes, strict=True) if e > s]
                copy_s = union_seconds(spans)
                gib = sum(sizes) / 2**30
                groups[key] = dict(copies=len(sizes), gib=gib, copy_s=copy_s,
                                   gib_per_s=gib / copy_s if copy_s > 0 else float("nan"),
                                   min_gib_per_s=min(rates, default=float("nan")),
                                   median_gib_per_s=statistics.median(rates) if rates else float("nan"))
        return out

    def timeline(self, phase_map: dict[str, str] | None = None) -> dict:
        """Return raw ``(start_s, end_s)`` spans for copies, kernels, stalls, and computes relative to ``origin``.

        Call after device synchronization. ``phase_map``, when given, renames recorded segment keys
        (such as ``"seg_0" -> "trunk"``).
        """
        if self.origin is None:
            return {"copies": [], "kernels": [], "stalls": [], "computes": []}

        def _map(phase: str) -> str:
            return phase_map.get(phase, phase) if phase_map is not None else phase

        copies = [
            {
                "phase": _map(phase),
                "kind": kind,
                "start_s": self._seconds(start),
                "end_s": self._seconds(end),
                "nbytes": int(nbytes),
                "item": item,
            }
            for phase, kind, start, end, nbytes, item in self._copies
        ]
        kernels = [
            {
                "phase": _map(phase),
                "kind": kind,
                "start_s": self._seconds(start),
                "end_s": self._seconds(end),
            }
            for phase, kind, start, end in self._kernels
        ]
        stalls = [
            {
                "phase": _map(phase),
                "ring": ring,
                "band": band,
                "start_s": self._seconds(start),
                "end_s": self._seconds(end),
            }
            for phase, ring, band, start, end in self._stalls
        ]
        computes = [
            {
                "phase": _map(phase),
                "kind": kind,
                "start_s": self._seconds(start),
                "end_s": self._seconds(end),
            }
            for phase, kind, start, end in self._computes
        ]
        return {"copies": copies, "kernels": kernels, "stalls": stalls, "computes": computes}
