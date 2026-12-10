"""A pair grid in host memory, and band copies between it and the GPU.

:class:`HostTensor` holds the values of one large tensor in ordinary host memory, its two copy streams and its page
lock. :meth:`HostTensor.pin` page-locks it with ``cudaHostRegister`` at its exact size. Four views read it:
:class:`HostGrid`, an ``[N, N, C]`` grid with bands of rows and columns, :class:`HostSlabs`, slabs of tokens,
:class:`HostStack`, ``[K, S, S]`` slices, and :class:`HostWhole`, a whole tensor. :class:`HostGrid` holds ``N * N * C``
values. PyTorch's own pinned blocks round a request up to a power of two (``ATen/core/CachingHostAllocator.h:340-345``),
which turns 36 GiB into 64 GiB at ``N = 12288``. A copy from page-locked (pinned) memory runs asynchronously on a
copy engine beside the compute, and faster than from pageable memory (measured by
``benchmarks/kernels/offload_copy_bench.py``). The offload of ``memory.py`` keeps its pageable copy.

A band is ``rows`` whole rows or ``cols`` whole columns of the grid. On the GPU a band is one contiguous
tensor, ``[rows, N, C]`` for a row band and ``[N, cols, C]`` for a column band. A block is the pairs of rows
``[r0, r1)`` and columns ``[c0, c1)``, one contiguous ``[r1 - r0, c1 - c0, C]`` tensor on the GPU. A band is the block
of its rows or columns and every column or row. The host grid has one of two layouts:

    rows   row-major ``[N, N, C]``, as the GPU pair grid. A row band is one contiguous copy. A column
           band, and any block, is one pitched copy (``cudaMemcpy2DAsync``) of ``r1 - r0`` lines of
           ``(c1 - c0) * C`` values.
    tiles  tiles of ``tile x tile`` token pairs, each tile contiguous, in row-major tile order. A band
           or a block covers whole tiles. A row band is one pitched copy per tile, into the tile's columns of
           the band. A column band is one pitched copy of whole tiles.

Each copy is a list of :class:`Segment`. A segment of one line runs as a plain copy through PyTorch, and a
segment of several lines as one ``cudaMemcpy2DAsync`` of the CUDA runtime that PyTorch loaded. The same
segments also run on CPU tensors through strided views, so the CPU tests check the geometry that the GPU
copies use.

GPU copies run on the grid's two dedicated streams, one per direction, and return a CUDA event that the
consumer waits on. :class:`BandRing` moves every band of one axis through the GPU with a prefetch: the next
band, or the next ``prefetch_depth`` bands, load and the last band stores while the current band computes.
:func:`ring_buffers` counts its device buffers. :class:`BlockRing` runs the same schedule on a list of blocks, and
:class:`SlabRing` on the slabs of a :class:`HostSlabs`. :func:`read_bands` reads every band of one axis, through a ring on
a GPU and by plain copies on the CPU, and :func:`read_slabs` every slab. :func:`lockstep` runs band loops side by side,
each to its end.

:class:`HostSlabs` holds operand ``b`` of a triangle multiplication in host memory as slabs of tokens, one after
another, for the tile schedule of ``src/runtime/pair_stream.py``. Each slab copies as one plain copy.

:class:`HostStack` holds square slices one after another in page-locked memory, for a read-only tensor that the GPU
builds once in bands of rows and then reads in whole slices many times. :class:`SliceWriter` stores the bands through
two staging buffers on the GPU. :func:`read_slices` reads every group of slices through two buffers of
:func:`slice_buffers`, one group ahead, and a CUDA graph can capture it.

:class:`HostWhole` holds a tensor that waits in host memory between two reads on the GPU, one copy out and one copy
back. Its store returns after the copy, so the caller can free the tensor and the next allocation can take its memory.

A copy changes no value, so a band that goes to the host and back comes back bit for bit.

A recorder of ``src/runtime/offload_events.py``, when one is installed, gets timing events around each GPU copy and
each wait of a ring's compute stream, and host timers around page-locking and the waits of ``close`` and ``release``.
Each copy names its item: a band, a tile (a block that is no band), a slab or a slice of a stack. Without a recorder,
the default, none of them runs. A copy in a CUDA graph capture gives it no event.
"""

from __future__ import annotations

import ctypes
import ctypes.util
import math
import os
import threading
import time
import weakref
from collections.abc import Iterable, Iterator
from dataclasses import dataclass

import torch

from src.runtime.constants import (
    DEFAULT_PREFETCH_DEPTH,
    GIB,
    HOST_GRID_TILE,
    READ_ONLY_RING_BUFFERS,
    RING_BUFFERS,
    STAGING_BUFFERS,
    TILE_SLAB_TOKENS,
)
from src.runtime.offload_events import band_position, get_recorder

__all__ = ["AXES", "LAYOUTS", "BandRing", "BlockRing", "HostGrid", "HostSlabs", "HostStack", "HostTensor",
           "HostWhole", "Segment", "SlabRing", "SliceWriter", "active_pinned_bytes", "band_bounds", "lockstep",
           "read_bands", "read_slabs", "read_slices", "ring_buffers", "slice_buffers"]

AXES = ("rows", "columns")
LAYOUTS = ("rows", "tiles")
HOST_REGISTER_PORTABLE = 1  # cudaHostRegisterPortable, the flag of torch/cuda/_pin_memory_utils.py
_HOST_TO_DEVICE, _DEVICE_TO_HOST = 1, 2  # cudaMemcpyKind
_MAX_PITCH = 2**31  # cudaDevAttrMaxPitch of current GPUs is 2**31 - 1, so a merged copy stays below it
_CUDART = None
_PINNED_LOCK = threading.Lock()
_ACTIVE_PINNED_BYTES = 0


def active_pinned_bytes() -> int:
    """Return total bytes currently page-locked via :class:`HostTensor` in this process."""
    with _PINNED_LOCK:
        return int(_ACTIVE_PINNED_BYTES)


@dataclass(frozen=True)
class Segment:
    """One pitched copy between the host grid and a band, with every field in bytes.

    ``height`` lines of ``width`` bytes. Line ``i`` starts at ``host + i * host_pitch`` in the host grid and
    at ``device + i * device_pitch`` in the band. A segment of one line has both pitches equal to its width.
    """

    host: int
    host_pitch: int
    device: int
    device_pitch: int
    width: int
    height: int


def band_bounds(n: int, band_rows: int) -> list[tuple[int, int]]:
    """The ``(start, stop)`` of each band of ``band_rows`` rows over ``n`` rows. The last band may be shorter."""
    if n <= 0 or band_rows <= 0:
        raise ValueError(f"n and band_rows must be positive, got {n} and {band_rows}")
    return [(start, min(start + band_rows, n)) for start in range(0, n, band_rows)]


def _plain(host: int, device: int, width: int) -> Segment:
    return Segment(host, width, device, width, width, 1)


def _flatten(seg: Segment) -> Segment:
    """A pitched copy whose lines follow each other on both sides, as one plain copy."""
    if seg.height > 1 and seg.host_pitch == seg.width and seg.device_pitch == seg.width:
        return _plain(seg.host, seg.device, seg.width * seg.height)
    return seg


def _merge(segments: Iterable[Segment]) -> tuple[Segment, ...]:
    """The same copy in fewer segments.

    Plain copies that follow each other on both sides join into one. Then a run of plain copies of one
    width at fixed strides on both sides joins into one pitched copy.
    """
    joined: list[Segment] = []
    for seg in map(_flatten, segments):
        last = joined[-1] if joined else None
        if (last is not None and last.height == 1 and seg.height == 1
                and seg.host == last.host + last.width and seg.device == last.device + last.width):
            joined[-1] = _plain(last.host, last.device, last.width + seg.width)
        else:
            joined.append(seg)
    out: list[Segment] = []
    i = 0
    while i < len(joined):
        seg, lines = joined[i], 1
        if seg.height == 1 and i + 1 < len(joined):
            host_pitch, device_pitch = joined[i + 1].host - seg.host, joined[i + 1].device - seg.device
            if seg.width <= host_pitch < _MAX_PITCH and seg.width <= device_pitch < _MAX_PITCH:
                while i + lines < len(joined):
                    prev, nxt = joined[i + lines - 1], joined[i + lines]
                    if not (nxt.height == 1 and nxt.width == seg.width and nxt.host - prev.host == host_pitch
                            and nxt.device - prev.device == device_pitch):
                        break
                    lines += 1
        if lines > 1:
            seg = _flatten(Segment(seg.host, host_pitch, seg.device, device_pitch, seg.width, lines))
        out.append(seg)
        i += lines
    return tuple(out)


def _bytes(t: torch.Tensor) -> torch.Tensor:
    """A contiguous tensor as a flat view of its bytes."""
    if not t.is_contiguous():
        raise ValueError("a band tensor must be contiguous")
    return t.reshape(-1).view(torch.uint8)


def _run_cpu(host: torch.Tensor, band: torch.Tensor, segments, to_band: bool) -> None:
    """The segments as strided copies between two CPU byte views. It checks the geometry of the GPU copies."""
    for seg in segments:
        h = host.as_strided((seg.height, seg.width), (seg.host_pitch, 1), host.storage_offset() + seg.host)
        b = band.as_strided((seg.height, seg.width), (seg.device_pitch, 1), band.storage_offset() + seg.device)
        if to_band:
            b.copy_(h)
        else:
            h.copy_(b)


def _loaded_cudart_paths() -> list[str]:
    """The CUDA runtime libraries that this process has loaded, read from ``/proc/self/maps`` (Linux)."""
    paths: list[str] = []
    try:
        with open("/proc/self/maps") as maps:
            for line in maps:
                parts = line.split(None, 5)
                if len(parts) == 6:
                    path = parts[5].strip()
                    if os.path.basename(path).startswith("libcudart.so") and path not in paths:
                        paths.append(path)
    except OSError:
        pass
    return paths


def _cudart():
    """The CUDA runtime library of this process through ctypes, for ``cudaMemcpy2DAsync``.

    PyTorch binds no pitched copy, so this loads the runtime that PyTorch itself loaded. It looks first in
    the process's memory map, then by the name of PyTorch's CUDA major version. Pitched copies fail clearly
    without it. No copy falls back to another method.
    """
    global _CUDART
    if _CUDART is not None:
        return _CUDART
    torch.cuda.init()
    names = _loaded_cudart_paths()
    major = (torch.version.cuda or "").split(".")[0]
    if major:
        names.append(f"libcudart.so.{major}")
    names += ["libcudart.so", ctypes.util.find_library("cudart")]
    for name in names:
        if not name:
            continue
        try:
            lib = ctypes.CDLL(name)
            copy2d = lib.cudaMemcpy2DAsync
        except (OSError, AttributeError):
            continue
        copy2d.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_size_t,
                           ctypes.c_size_t, ctypes.c_int, ctypes.c_void_p]
        copy2d.restype = ctypes.c_int
        lib.cudaGetErrorString.argtypes = [ctypes.c_int]
        lib.cudaGetErrorString.restype = ctypes.c_char_p
        _CUDART = lib
        return lib
    raise RuntimeError("pitched copies need the CUDA runtime library (libcudart) that PyTorch loaded, "
                       f"and none of {names} loads")


def _error_text(code: int) -> str:
    try:
        return f"{_cudart().cudaGetErrorString(int(code)).decode()} (CUDA error {int(code)})"
    except RuntimeError:
        return f"CUDA error {int(code)}"


def _run_cuda(host: torch.Tensor, band: torch.Tensor, segments, to_band: bool, stream) -> None:
    """The segments as asynchronous copies on ``stream``: plain copies through PyTorch, pitched copies
    through ``cudaMemcpy2DAsync``."""
    with torch.cuda.device(band.device), torch.cuda.stream(stream):
        for seg in segments:
            if seg.height == 1:
                h = host[seg.host:seg.host + seg.width]
                b = band[seg.device:seg.device + seg.width]
                if to_band:
                    b.copy_(h, non_blocking=True)
                else:
                    h.copy_(b, non_blocking=True)
                continue
            h_ptr, b_ptr = host.data_ptr() + seg.host, band.data_ptr() + seg.device
            if to_band:
                args = (b_ptr, seg.device_pitch, h_ptr, seg.host_pitch, _HOST_TO_DEVICE)
            else:
                args = (h_ptr, seg.host_pitch, b_ptr, seg.device_pitch, _DEVICE_TO_HOST)
            dst, dst_pitch, src, src_pitch, kind = args
            err = _cudart().cudaMemcpy2DAsync(dst, dst_pitch, src, src_pitch, seg.width, seg.height, kind,
                                              stream.cuda_stream)
            if err:
                raise RuntimeError(f"cudaMemcpy2DAsync of {seg} failed: {_error_text(err)}")


def _capturing() -> bool:
    """True while the current CUDA stream captures a CUDA graph. False without CUDA."""
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _copy_segments(grid: HostTensor, segs, band: torch.Tensor, *, to_band: bool, stream, after,
                   record_stream: bool = True, item: str = "band"):
    """The copies ``segs`` between the host memory of ``grid`` and ``band``, for :class:`HostGrid`, :class:`HostSlabs`
    and :class:`HostStack`. ``item`` names what the copy moves for the recorder (``offload_events.COPY_ITEMS``).

    A CPU ``band`` copies at once, and the call returns ``None``. On a GPU the copies run on ``stream``, by default the
    grid's load or store stream, after the streams or events of ``after``, by default the current stream. The call
    returns the event after the copies. ``record_stream`` marks the band as used on that stream. A caller that marked
    its buffers once turns it off, so a copy in a CUDA graph capture makes no call to the allocator. A capture gives
    the recorder of ``offload_events.py`` no events, as it runs no copy at that time.
    """
    if band.device.type == "cpu":
        _run_cpu(grid._host_bytes, _bytes(band), segs, to_band)
        return None
    if band.device.type != "cuda":
        raise ValueError(f"a band lives on the CPU or on a CUDA device, not {band.device}")
    stream = grid.stream("load" if to_band else "store", band.device) if stream is None else stream
    if after is None:
        after = (torch.cuda.current_stream(band.device),)
    elif isinstance(after, (torch.cuda.Stream, torch.cuda.Event)):
        after = (after,)
    for dep in after:
        if isinstance(dep, torch.cuda.Stream):
            stream.wait_stream(dep)
        else:
            stream.wait_event(dep)
    recorder = get_recorder()
    if recorder is not None and _capturing():
        recorder = None
    if recorder is not None:
        start = recorder.event(stream)  # it completes once the stream's waits end: the copy's start
    _run_cuda(grid._host_bytes, _bytes(band), segs, to_band, stream)
    if record_stream:
        band.record_stream(stream)  # the allocator must not hand the band to other work before the copy ends
    done = torch.cuda.Event()
    done.record(stream)
    if recorder is not None:
        recorder.copy("load" if to_band else "store", start, recorder.event(stream),
                      sum(seg.width * seg.height for seg in segs), item=item)
    return done


def _unregister(data: torch.Tensor, streams: dict, nbytes: int = 0) -> int:
    """Wait for the grid's copies, then unlock its pages. A copy still in flight must not meet unlocked pages."""
    global _ACTIVE_PINNED_BYTES
    for stream in streams.values():
        stream.synchronize()
    try:
        return int(torch.cuda.cudart().cudaHostUnregister(data.data_ptr()))
    finally:
        if nbytes > 0:
            with _PINNED_LOCK:
                _ACTIVE_PINNED_BYTES = max(0, _ACTIVE_PINNED_BYTES - int(nbytes))


class HostTensor:
    """``numel`` values of ``dtype`` in host memory, page-locked at their exact size unless ``pin=False``, with one copy
    stream per direction and device. Its four views are the classes HostGrid, HostSlabs, HostStack and HostWhole.

    ``pin=False`` keeps the values in pageable memory, which the copy benchmark compares and the CPU tests use.
    :meth:`close` waits for the copies, unlocks the pages and frees the values.
    """

    _kind = "host tensor"   # the name of the view in an error

    def __init__(self, numel: int, dtype: torch.dtype, *, pin: bool = True):
        self.dtype = dtype
        # Ordinary host memory of the exact size. The allocation does not touch the pages.
        self.data: torch.Tensor | None = torch.empty(numel, dtype=dtype)
        self._host_bytes: torch.Tensor | None = self.data.view(torch.uint8)
        self.nbytes = numel * self.data.element_size()
        self.registered_bytes = 0
        self.register_s = 0.0
        self._streams: dict[tuple[str, int], torch.cuda.Stream] = {}
        self._finalizer = None
        if pin:
            self.pin()

    # memory -----------------------------------------------------------------------------------------

    @property
    def pinned(self) -> bool:
        return self.registered_bytes > 0

    @property
    def closed(self) -> bool:
        return self.data is None

    def pin(self, flags: int = HOST_REGISTER_PORTABLE) -> None:
        """Page-lock the values with ``cudaHostRegister``, exactly their bytes. ``register_s`` records the time, which
        includes the first touch of each page."""
        if self.data is None:
            raise RuntimeError(f"the {self._kind} is closed")
        if self.registered_bytes:
            return
        if not torch.cuda.is_available():
            raise RuntimeError(f"page-locking the {self._kind} needs CUDA")
        torch.cuda.init()
        start = time.perf_counter()
        err = int(torch.cuda.cudart().cudaHostRegister(self.data.data_ptr(), self.nbytes, flags))
        self.register_s = time.perf_counter() - start
        if err:
            raise RuntimeError(f"cudaHostRegister of {self.nbytes / GIB:.3f} GiB failed: {_error_text(err)}")
        recorder = get_recorder()
        if recorder is not None:
            recorder.page_lock(self.register_s)
        self.registered_bytes = self.nbytes
        global _ACTIVE_PINNED_BYTES
        with _PINNED_LOCK:
            _ACTIVE_PINNED_BYTES += int(self.nbytes)
        # Unlock the pages before PyTorch frees them, also when the tensor is dropped without close(), for example
        # when an error unwinds the frames that hold it. The finalizer first waits for the copies.
        self._finalizer = weakref.finalize(self, _unregister, self.data, self._streams, int(self.nbytes))
        self._finalizer.atexit = False

    def _wait_copies(self) -> None:
        """Wait for the copies on the tensor's own streams, and give a recorder the seconds of the wait."""
        recorder = get_recorder()
        if recorder is not None:
            waited = time.perf_counter()
        for stream in self._streams.values():
            stream.synchronize()
        if recorder is not None:
            recorder.host_wait(time.perf_counter() - waited)

    def close(self) -> None:
        """Wait for the copies, unlock the pages and free the values. Closing twice is a no-op."""
        if self.data is None:
            return
        self._wait_copies()
        if self._finalizer is not None:
            err = self._finalizer()
            self._finalizer = None
            self.registered_bytes = 0
            if err:
                raise RuntimeError(f"cudaHostUnregister failed: {_error_text(err)}")
        self.data = self._host_bytes = None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        self.close()

    def stream(self, direction: str, device=None) -> torch.cuda.Stream:
        """The dedicated copy stream on ``device``: ``"load"`` copies to the GPU, ``"store"`` to the host."""
        if direction not in ("load", "store"):
            raise ValueError(f"direction must be 'load' or 'store', got {direction!r}")
        device = torch.device("cuda" if device is None else device)
        index = torch.cuda.current_device() if device.index is None else device.index
        key = (direction, index)
        if key not in self._streams:
            self._streams[key] = torch.cuda.Stream(torch.device("cuda", index))
        return self._streams[key]


class HostGrid(HostTensor):
    """An ``[N, N, C]`` grid in host memory, page-locked at its exact size, with band copies to the GPU: the grid
    view of a :class:`HostTensor`.

    ``layout`` is ``"rows"`` or ``"tiles"`` (see the module docstring). ``pin=False`` keeps the grid in
    pageable memory, which the copy benchmark compares. :meth:`close` unlocks the pages and frees the grid.

    GPU copies are asynchronous. :meth:`load` and :meth:`store` return a CUDA event recorded after the copy.
    By default the copy first waits for the current stream of the band's device, so it follows the work that
    produced or last used the band. The host memory of a band must not be read or written on the CPU until
    its copy's event completes.
    """

    _kind = "host grid"

    def __init__(self, n: int, channels: int, dtype: torch.dtype = torch.bfloat16, *, layout: str = "rows",
                 tile: int = HOST_GRID_TILE, pin: bool = True):
        if layout not in LAYOUTS:
            raise ValueError(f"layout must be one of {LAYOUTS}, got {layout!r}")
        if n <= 0 or channels <= 0 or tile <= 0:
            raise ValueError(f"n, channels and tile must be positive, got {n}, {channels} and {tile}")
        self.n, self.channels, self.layout, self.tile = n, channels, layout, tile
        self._segments: dict[tuple[str, int, int], tuple[Segment, ...]] = {}
        super().__init__(n * n * channels, dtype, pin=pin)
        self.pair_bytes = channels * self.data.element_size()

    def release(self) -> torch.Tensor:
        """Close the grid and return its values as an ordinary CPU ``[N, N, C]`` tensor.

        As :meth:`close`, it first waits for the copies on the grid's own streams and unlocks the pages. The
        row layout hands over its own memory without a copy. The tiled layout returns :meth:`to_dense`.
        """
        if self.data is None:
            raise RuntimeError("the host grid is closed")
        self._wait_copies()
        values = self.data.view(self.n, self.n, self.channels) if self.layout == "rows" else self.to_dense()
        self.close()
        return values

    # geometry ---------------------------------------------------------------------------------------

    def band_shape(self, axis: str, start: int, stop: int) -> tuple[int, int, int]:
        """The shape of the band on the GPU: ``[rows, N, C]`` or ``[N, cols, C]``."""
        self._check_band(axis, start, stop)
        width = stop - start
        return (width, self.n, self.channels) if axis == "rows" else (self.n, width, self.channels)

    def _check_band(self, axis: str, start: int, stop: int) -> None:
        if axis not in AXES:
            raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
        if not 0 <= start < stop <= self.n:
            raise ValueError(f"band [{start}, {stop}) is outside the grid of {self.n} rows")
        if self.layout == "tiles" and (start % self.tile or (stop % self.tile and stop != self.n)):
            raise ValueError(f"a band of the tiled layout covers whole tiles of {self.tile}, "
                             f"got [{start}, {stop})")

    def block_shape(self, r0: int, r1: int, c0: int, c1: int) -> tuple[int, int, int]:
        """The shape of the block of rows ``[r0, r1)`` and columns ``[c0, c1)`` on the GPU: ``[r1 - r0, c1 - c0, C]``."""
        for name, lo, hi in (("rows", r0, r1), ("columns", c0, c1)):
            if not 0 <= lo < hi <= self.n:
                raise ValueError(f"the block's {name} [{lo}, {hi}) are outside the grid of {self.n} rows")
            if self.layout == "tiles" and (lo % self.tile or (hi % self.tile and hi != self.n)):
                raise ValueError(f"a block of the tiled layout covers whole tiles of {self.tile}, "
                                 f"got {name} [{lo}, {hi})")
        return (r1 - r0, c1 - c0, self.channels)

    def _tile_offset(self, r0: int, r1: int, c0: int) -> int:
        """The byte offset of the tile of rows ``[r0, r1)`` that starts at column ``c0``."""
        return (r0 * self.n + (r1 - r0) * c0) * self.pair_bytes

    def segments(self, axis: str, start: int, stop: int) -> tuple[Segment, ...]:
        """The copies that move the band between the host grid and a contiguous band tensor: those of its block."""
        key = (axis, start, stop)
        if key not in self._segments:
            self._check_band(axis, start, stop)
            block = (start, stop, 0, self.n) if axis == "rows" else (0, self.n, start, stop)
            self._segments[key] = self.block_segments(*block)
        return self._segments[key]

    def block_segments(self, r0: int, r1: int, c0: int, c1: int) -> tuple[Segment, ...]:
        """The copies that move the block of rows ``[r0, r1)`` and columns ``[c0, c1)`` between the host grid and a
        contiguous block tensor. In the row layout it is one pitched copy, or one plain copy for whole rows."""
        key = (r0, r1, c0, c1)
        if key in self._segments:
            return self._segments[key]
        self.block_shape(r0, r1, c0, c1)
        n, s, width = self.n, self.pair_bytes, c1 - c0
        if self.layout == "rows":
            host = (r0 * n + c0) * s
            segs = [Segment(host, n * s, 0, width * s, width * s, r1 - r0) if r1 - r0 > 1 else _plain(host, 0, width * s)]
        else:
            segs = []
            tiles = band_bounds(n, self.tile)
            for t0, t1 in tiles:
                if not r0 <= t0 < r1:
                    continue
                for u0, u1 in tiles:
                    if not c0 <= u0 < c1:
                        continue
                    segs.append(Segment(self._tile_offset(t0, t1, u0), (u1 - u0) * s, ((t0 - r0) * width + u0 - c0) * s,
                                        width * s, (u1 - u0) * s, t1 - t0))
        self._segments[key] = _merge(segs)
        return self._segments[key]

    # copies -----------------------------------------------------------------------------------------

    def _check_tensor(self, band: torch.Tensor, shape: tuple[int, int, int], what: str = "band") -> None:
        if tuple(band.shape) != shape or band.dtype != self.dtype or not band.is_contiguous():
            raise ValueError(f"the {what} must be a contiguous {self.dtype} tensor of shape {shape}, "
                             f"got {band.dtype} {tuple(band.shape)}, contiguous={band.is_contiguous()}")

    def _copy(self, axis: str, start: int, stop: int, band: torch.Tensor, *, to_band: bool, stream, after):
        if self.data is None:
            raise RuntimeError("the host grid is closed")
        self._check_tensor(band, self.band_shape(axis, start, stop))
        return _copy_segments(self, self.segments(axis, start, stop), band, to_band=to_band, stream=stream,
                              after=after)

    def _copy_block(self, block: tuple[int, int, int, int], tensor: torch.Tensor, *, to_band: bool, stream, after):
        if self.data is None:
            raise RuntimeError("the host grid is closed")
        r0, r1, c0, c1 = block
        self._check_tensor(tensor, self.block_shape(*block), "block")
        whole_axis = (r0, r1) == (0, self.n) or (c0, c1) == (0, self.n)
        return _copy_segments(self, self.block_segments(*block), tensor, to_band=to_band, stream=stream, after=after,
                              item="band" if whole_axis else "tile")

    def load(self, axis: str, start: int, stop: int, out: torch.Tensor, *, stream=None, after=None):
        """Copy a band of the host grid into ``out`` and return the event after the copy.

        ``out`` is a contiguous tensor of :meth:`band_shape`. On a GPU the copy runs on ``stream``, by default
        the grid's load stream, after the streams or events of ``after``, by default the current stream.
        ``after=()`` waits for nothing. A CPU ``out`` copies at once and returns ``None``.
        """
        return self._copy(axis, start, stop, out, to_band=True, stream=stream, after=after)

    def store(self, axis: str, start: int, stop: int, band: torch.Tensor, *, stream=None, after=None):
        """Copy ``band`` into its band of the host grid and return the event after the copy. As :meth:`load`,
        with the grid's store stream."""
        return self._copy(axis, start, stop, band, to_band=False, stream=stream, after=after)

    def load_rows(self, start: int, stop: int, out: torch.Tensor, **kw):
        return self.load("rows", start, stop, out, **kw)

    def load_columns(self, start: int, stop: int, out: torch.Tensor, **kw):
        return self.load("columns", start, stop, out, **kw)

    def store_rows(self, start: int, stop: int, band: torch.Tensor, **kw):
        return self.store("rows", start, stop, band, **kw)

    def store_columns(self, start: int, stop: int, band: torch.Tensor, **kw):
        return self.store("columns", start, stop, band, **kw)

    def load_block(self, r0: int, r1: int, c0: int, c1: int, out: torch.Tensor, *, stream=None, after=None):
        """Copy the block of rows ``[r0, r1)`` and columns ``[c0, c1)`` into ``out``, a contiguous tensor of
        :meth:`block_shape`, and return the event after the copy. ``stream`` and ``after`` work as in :meth:`load`."""
        return self._copy_block((r0, r1, c0, c1), out, to_band=True, stream=stream, after=after)

    def store_block(self, r0: int, r1: int, c0: int, c1: int, block: torch.Tensor, *, stream=None, after=None):
        """Copy ``block`` into its block of the host grid and return the event after the copy. As :meth:`load_block`,
        with the grid's store stream."""
        return self._copy_block((r0, r1, c0, c1), block, to_band=False, stream=stream, after=after)

    def _row_blocks(self) -> list[tuple[int, int]]:
        return band_bounds(self.n, self.tile if self.layout == "tiles" else self.n)

    def to_dense(self) -> torch.Tensor:
        """A new CPU ``[N, N, C]`` tensor with the grid's values. Wait for pending stores before calling it."""
        out = torch.empty((self.n, self.n, self.channels), dtype=self.dtype)
        for start, stop in self._row_blocks():
            self.load("rows", start, stop, out[start:stop])
        return out

    def copy_from_dense(self, dense: torch.Tensor) -> None:
        """Write a contiguous ``[N, N, C]`` tensor into the grid and wait for the copy.

        A CPU tensor copies on the CPU. Wait for pending copies before calling it. A GPU tensor copies on the
        grid's store stream after the work queued on the current stream, and the call returns once the copy
        has ended, so the caller may free the tensor at once.
        """
        done = None
        for start, stop in self._row_blocks():
            done = self.store("rows", start, stop, dense[start:stop])
        if done is not None:  # every store ran on the one store stream, so the last event ends them all
            done.synchronize()


class HostSlabs(HostTensor):
    """Operand ``b`` of a triangle multiplication, ``C x N x N`` values, in host memory as slabs of ``slab`` tokens,
    page-locked at its exact size unless ``pin=False``: the slab view of a :class:`HostTensor`, for the tile schedule of
    ``src/runtime/pair_stream.py``.

    Slab ``[start, stop)`` covers the tokens ``start`` to ``stop`` of the axis of ``b`` that the output's other axis
    takes: the rows ``j`` of outgoing ``b[c, j, k]`` and the columns ``i`` of incoming ``b[c, k, i]``. It holds the
    ``C * (stop - start) * N`` values from value ``C * N * start`` on, so the slabs follow each other and each is one run
    of memory, copied as one plain copy. Its layout is that of the operand's share of one band of the grid on the GPU,
    ``[C, stop - start, N]`` outgoing and ``[C, N, stop - start]`` incoming (:meth:`slab_shape`). The slabs are those of
    :func:`band_bounds`, so only the last may be shorter.

    :meth:`load` and :meth:`store` work as those of :class:`HostGrid`, on any contiguous tensor of the slab's values, such
    as the ``[C, (stop - start) * N]`` share of a band. A copy on a stream that the caller passes, such as a grid's load
    stream, adds that stream to the streams that :meth:`close` waits for. One tensor may serve each triangle
    multiplication of a phase in turn, as each writes every slab before it reads one.
    """

    _kind = "host slabs"

    def __init__(self, n: int, channels: int, dtype: torch.dtype = torch.bfloat16, *, slab: int = TILE_SLAB_TOKENS,
                 pin: bool = True):
        if n <= 0 or channels <= 0 or slab <= 0:
            raise ValueError(f"n, channels and slab must be positive, got {n}, {channels} and {slab}")
        self.n, self.channels, self.slab = n, channels, slab
        self.bounds = band_bounds(n, slab)
        super().__init__(channels * n * n, dtype, pin=pin)
        self.token_bytes = channels * n * self.data.element_size()   # one token of a slab

    def _check_slab(self, start: int, stop: int) -> None:
        if not 0 <= start < self.n or start % self.slab or stop != min(start + self.slab, self.n):
            raise ValueError(f"[{start}, {stop}) is no slab of {self.slab} tokens over {self.n}")

    def slab_shape(self, start: int, stop: int, *, outgoing: bool) -> tuple[int, int, int]:
        """The shape of the slab on the GPU: ``[C, stop - start, N]`` outgoing, ``[C, N, stop - start]`` incoming."""
        self._check_slab(start, stop)
        width = stop - start
        return (self.channels, width, self.n) if outgoing else (self.channels, self.n, width)

    def segments(self, start: int, stop: int) -> tuple[Segment, ...]:
        """The one plain copy that moves the slab between host memory and a contiguous tensor."""
        self._check_slab(start, stop)
        return (_plain(start * self.token_bytes, 0, (stop - start) * self.token_bytes),)

    def _copy(self, start: int, stop: int, tensor: torch.Tensor, *, to_band: bool, stream, after):
        if self.closed:
            raise RuntimeError("the host slabs are closed")
        segs = self.segments(start, stop)
        numel = self.channels * self.n * (stop - start)
        if tensor.numel() != numel or tensor.dtype != self.dtype or not tensor.is_contiguous():
            raise ValueError(f"the slab must be a contiguous {self.dtype} tensor of {numel} values, "
                             f"got {tensor.dtype} {tuple(tensor.shape)}, contiguous={tensor.is_contiguous()}")
        if stream is not None and tensor.device.type == "cuda":
            self._streams.setdefault(("passed", id(stream)), stream)   # close() and the finalizer wait for it
        return _copy_segments(self, segs, tensor, to_band=to_band, stream=stream, after=after, item="slab")

    def load(self, start: int, stop: int, out: torch.Tensor, *, stream=None, after=None):
        """Copy slab ``[start, stop)`` into ``out`` and return the event after the copy, or ``None`` on the CPU.
        ``stream`` and ``after`` work as in :meth:`HostGrid.load`, with the slabs' own load stream by default."""
        return self._copy(start, stop, out, to_band=True, stream=stream, after=after)

    def store(self, start: int, stop: int, slab: torch.Tensor, *, stream=None, after=None):
        """Copy ``slab`` into slab ``[start, stop)`` and return the event after the copy. As :meth:`load`, with the
        slabs' own store stream by default."""
        return self._copy(start, stop, slab, to_band=False, stream=stream, after=after)


def ring_buffers(write_back: bool = True, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH) -> int:
    """The device buffers of a :class:`BandRing`: one for each band that loads ahead, one for the band that computes,
    and with ``write_back`` one for the band that stores. That is three, or two for a ring that reads only, at a
    ``prefetch_depth`` of one band. A depth of 0 copies and computes one band at a time, on one buffer."""
    if prefetch_depth < 0:
        raise ValueError(f"prefetch_depth is a number of bands of 0 or more, got {prefetch_depth}")
    if prefetch_depth == 0:
        return 1
    return (RING_BUFFERS if write_back else READ_ONLY_RING_BUFFERS) + prefetch_depth - 1


class BandRing:
    """Every band of one axis of a :class:`HostGrid`, moved through the GPU with a prefetch of ``prefetch_depth`` bands.

        for start, stop, band in BandRing(grid, "rows", 128, device):
            update(band)   # on the stream that was current when the loop began

    While the current stream computes band ``k``, the grid's load stream copies bands ``k + 1`` to
    ``k + prefetch_depth`` in and its store stream copies band ``k - 1`` out. The depth is one band unless the
    caller sets another. The ring issues the load of band ``k + prefetch_depth`` just before it hands out band ``k``,
    so the bands, their order and every value stay those of a depth of one band. Only the start of the copies
    moves. A depth of 0 turns the prefetch off: on its one buffer, band ``k`` loads after band ``k - 1`` has stored
    (or computed, without write-back), so no copy runs beside the compute. CUDA events order the three streams. A band computes after its load and stores after its compute. A
    buffer takes a new band only after its last band has stored, or, with ``write_back=False``, after its last
    band has computed. The ring then reads only and needs one buffer less (:func:`ring_buffers`). With
    ``load=False`` the ring writes only: each band starts as whatever its buffer holds, and the loop body must
    write all of it before the ring stores it.

    The ring allocates its buffers once and keeps them for its whole life, or it takes ``buffers``: flat
    tensors of the grid's dtype on ``device``, at least :func:`ring_buffers` of them, each of at least one band's
    values. A caller that runs ring after ring passes the same buffers to each, so no ring
    allocates or frees device memory. The ring marks its buffers as used on both copy streams, so the
    caching allocator never hands a buffer to other work while a copy still uses it. The end of the loop,
    also an early ``break``, makes the current stream wait for every copy of the ring, so the next ring on
    the same buffers starts after it. An early ``break`` stores no band after the last one computed. A
    band's update may read only its own band and tensors built before the loop, as every banded operation
    does. Read the host grid on the CPU only after the current stream is synchronized.

    :class:`BlockRing` and :class:`SlabRing` run the same schedule on other copies. Each names a copy by its key, here
    ``(start, stop)``, and the loop yields the key's fields and then the band.
    """

    def __init__(self, grid: HostGrid, axis: str, band_rows: int, device, *, write_back: bool = True,
                 load: bool = True, buffers=None, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
                 record_compute: bool = True):
        if axis not in AXES:
            raise ValueError(f"axis must be one of {AXES}, got {axis!r}")
        self.axis = axis
        self._setup(grid, lambda: band_bounds(grid.n, band_rows), device, write_back=write_back, load=load,
                    buffers=buffers, prefetch_depth=prefetch_depth, record_compute=record_compute)

    def _setup(self, grid, items, device, *, write_back: bool, load: bool, buffers, prefetch_depth: int,
               load_stream=None, record_compute: bool = True) -> None:
        """The ring of ``items()``, a list of the copies' keys, through ``grid``, a :class:`HostTensor`. A subclass
        names a copy's shape and its two copies by its key (:meth:`_shape`, :meth:`_copy_in` and :meth:`_copy_out`).
        ``load_stream`` is the stream of the loads, by default the grid's own."""
        if not (load or write_back):
            raise ValueError("a ring that neither loads nor stores moves nothing")
        device = torch.device(device)
        if device.type != "cuda":
            raise ValueError("a band ring moves bands through a CUDA device")
        if device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.grid, self.device, self.write_back, self.load = grid, device, write_back, load
        self._record_compute = bool(record_compute)
        count = ring_buffers(write_back, prefetch_depth)
        self.prefetch_depth = prefetch_depth
        self.bounds = [tuple(item) for item in items()]
        if not self.bounds:
            raise ValueError("a ring moves one copy or more")
        numel = max(math.prod(self._shape(item)) for item in self.bounds)  # the tiled layout needs whole tiles
        self._load = grid.stream("load", device) if load_stream is None else load_stream
        self._store = grid.stream("store", device)
        if buffers is None:
            self.buffers = [torch.empty(numel, dtype=grid.dtype, device=device) for _ in range(count)]
        else:
            self.buffers = list(buffers)[:count]
            if len(self.buffers) < count or any(
                    buf.ndim != 1 or buf.numel() < numel or buf.dtype != grid.dtype or buf.device != device
                    for buf in self.buffers):
                raise ValueError(f"the ring needs {count} flat {grid.dtype} buffers on {device} of at least "
                                 f"{numel} values each")
        for buf in self.buffers:
            if load:
                buf.record_stream(self._load)
            if write_back:
                buf.record_stream(self._store)

    def _shape(self, item) -> tuple[int, ...]:
        return self.grid.band_shape(self.axis, *item)

    def _copy_in(self, item, out: torch.Tensor, after):
        return self.grid.load(self.axis, *item, out, stream=self._load, after=after)

    def _copy_out(self, item, band: torch.Tensor, after):
        return self.grid.store(self.axis, *item, band, stream=self._store, after=after)

    def __len__(self) -> int:
        return len(self.bounds)

    def _view(self, slot: int, item) -> torch.Tensor:
        shape = self._shape(item)
        return self.buffers[slot][:math.prod(shape)].view(shape)

    def __iter__(self) -> Iterator[tuple]:
        bounds, count, depth = self.bounds, len(self.buffers), self.prefetch_depth
        recorder = get_recorder()
        ring_kind = "update" if self.write_back else "read_only"
        current = torch.cuda.current_stream(self.device)
        begin = torch.cuda.Event()
        begin.record(current)  # the buffers' earlier work on the current stream
        free = [begin] * count  # the event after which each buffer may take a new band
        loaded = [None] * count

        def load(k: int) -> None:
            slot, item = k % count, bounds[k]
            if not self.load:
                loaded[slot] = free[slot]  # nothing to copy: the band may start once its buffer is free
                return
            loaded[slot] = self._copy_in(item, self._view(slot, item), (free[slot],))

        try:
            for k in range(min(depth, len(bounds))):
                load(k)
            for k, item in enumerate(bounds):
                if k + depth < len(bounds):
                    load(k + depth)  # into the buffer of band k - 2, or of band k - 1 without write_back or at depth 0
                slot = k % count
                if recorder is None:
                    current.wait_event(loaded[slot])
                    band = self._view(slot, item)
                    yield (*item, band)
                    computed = torch.cuda.Event()
                    computed.record(current)
                else:  # the compute stream's wait for the band: events before and after it
                    before = recorder.event(current)
                    current.wait_event(loaded[slot])
                    after_wait = recorder.event(current)
                    recorder.stall(ring_kind, band_position(k, len(bounds)), before, after_wait)
                    band = self._view(slot, item)
                    yield (*item, band)
                    if self._record_compute:
                        computed = recorder.event(current)
                        recorder.compute("band", after_wait, computed)
                    else:
                        computed = torch.cuda.Event()
                        computed.record(current)
                if self.write_back:
                    free[slot] = self._copy_out(item, band, (computed,))
                else:
                    free[slot] = computed
        finally:
            if recorder is not None:
                before = recorder.event(current)
            if self.load:
                current.wait_stream(self._load)
            if self.write_back:
                current.wait_stream(self._store)
            if recorder is not None:
                recorder.stall(ring_kind, "end", before, recorder.event(current))


class BlockRing(BandRing):
    """Every block of ``blocks``, ``(r0, r1, c0, c1)`` each, of a :class:`HostGrid`, moved through the GPU on the schedule
    of :class:`BandRing`, in the order of the list.

        for r0, r1, c0, c1, block in BlockRing(grid, [(0, 64, 0, 256), (0, 64, 256, 512)], device):
            update(block)   # a contiguous [r1 - r0, c1 - c0, C] tensor

    The blocks copy by :meth:`HostGrid.load_block` and :meth:`HostGrid.store_block`. Each buffer holds the largest block.
    The rules of :class:`BandRing` hold for each block: an update may read only its own block and tensors built before
    the loop, so no two blocks of one ring may share a token pair.
    """

    def __init__(self, grid: HostGrid, blocks, device, *, write_back: bool = True, load: bool = True, buffers=None,
                 prefetch_depth: int = DEFAULT_PREFETCH_DEPTH, record_compute: bool = True):
        self._setup(grid, lambda: blocks, device, write_back=write_back, load=load, buffers=buffers,
                    prefetch_depth=prefetch_depth, record_compute=record_compute)

    def _shape(self, item) -> tuple[int, ...]:
        return self.grid.block_shape(*item)

    def _copy_in(self, item, out, after):
        return self.grid.load_block(*item, out, stream=self._load, after=after)

    def _copy_out(self, item, band, after):
        return self.grid.store_block(*item, band, stream=self._store, after=after)


class SlabRing(BandRing):
    """Every slab of a :class:`HostSlabs`, loaded through the GPU on the schedule of :class:`BandRing`, for reading only.

        for start, stop, slab in SlabRing(slabs, device, outgoing=True, stream=grid.stream("load", device)):
            contract(slab)   # a contiguous tensor of HostSlabs.slab_shape

    ``stream`` is the stream of the loads, by default the slabs' own load stream. The tile schedule passes the grid's
    load stream, so the loads of its slabs and of its tiles run one after the other.
    """

    def __init__(self, slabs: HostSlabs, device, *, outgoing: bool, buffers=None, stream=None,
                 prefetch_depth: int = DEFAULT_PREFETCH_DEPTH, record_compute: bool = False):
        self.outgoing = outgoing
        self._setup(slabs, lambda: slabs.bounds, device, write_back=False, load=True, buffers=buffers,
                    prefetch_depth=prefetch_depth, load_stream=stream, record_compute=record_compute)

    def _shape(self, item) -> tuple[int, ...]:
        return self.grid.slab_shape(*item, outgoing=self.outgoing)

    def _copy_in(self, item, out, after):
        return self.grid.load(*item, out, stream=self._load, after=after)


def lockstep(*band_iterables) -> Iterator[tuple]:
    """Band loops that advance together: one tuple of their items per band, like ``zip``.

    ``zip`` stops at the first loop that ends and never resumes the others, so a ring among them would
    never store its last band. This runs every loop to its end, so each ring stores its last band and makes
    the current stream wait for its copies. The loops must have the same number of bands.
    """
    loops = [iter(bands) for bands in band_iterables]
    try:
        while True:
            items, ended = [], []
            for loop in loops:
                try:
                    items.append(next(loop))
                except StopIteration:
                    ended.append(loop)
            if ended:
                if len(ended) != len(loops):
                    raise ValueError("band loops in lockstep must have the same number of bands")
                return
            yield tuple(items)
    finally:
        for loop in loops:
            close = getattr(loop, "close", None)
            if callable(close):
                close()


def read_bands(grid: HostGrid, axis: str, band_rows: int, device, *,
               prefetch_depth: int = DEFAULT_PREFETCH_DEPTH) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Every band of one axis of ``grid`` on ``device``, for reading only: ``(start, stop, band)``.

    On a CUDA device a :class:`BandRing` without write-back loads the next band, or the next ``prefetch_depth``
    bands, while the current band computes, and none at a depth of 0. Its band is a view of a ring buffer that a
    later band reuses, so the consumer keeps only what it computes from a band. On the CPU each band is a plain copy
    into a new tensor, with the geometry of the GPU copies.
    """
    device = torch.device(device)
    if device.type == "cuda":
        yield from BandRing(grid, axis, band_rows, device, write_back=False, prefetch_depth=prefetch_depth)
        return
    if device.type != "cpu":
        raise ValueError(f"bands are read to the CPU or to a CUDA device, not {device}")
    for start, stop in band_bounds(grid.n, band_rows):
        band = torch.empty(grid.band_shape(axis, start, stop), dtype=grid.dtype)
        grid.load(axis, start, stop, band)
        yield start, stop, band


def read_slabs(slabs: HostSlabs, device, *, outgoing: bool, buffers, stream=None,
               prefetch_depth: int = DEFAULT_PREFETCH_DEPTH) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Every slab of ``slabs`` on ``device``, in order, for reading only: ``(start, stop, slab)``.

    ``slab`` is a view of :meth:`HostSlabs.slab_shape` of one of ``buffers``, flat tensors of the slabs' dtype on
    ``device``, which a later slab reuses. On a CUDA device a :class:`SlabRing` loads on ``stream`` the next slab, or the
    next ``prefetch_depth`` slabs, while the current slab computes. It takes :func:`ring_buffers` of the buffers for a ring
    that reads only. On the CPU each slab is a plain copy into a buffer.
    """
    device = _cuda_device(device)
    if device.type == "cuda":
        yield from SlabRing(slabs, device, outgoing=outgoing, buffers=buffers, stream=stream,
                            prefetch_depth=prefetch_depth)
        return
    if device.type != "cpu":
        raise ValueError(f"slabs are read to the CPU or to a CUDA device, not {device}")
    for k, (start, stop) in enumerate(slabs.bounds):
        shape = slabs.slab_shape(start, stop, outgoing=outgoing)
        slab = buffers[k % len(buffers)][:math.prod(shape)].view(shape)
        slabs.load(start, stop, slab)
        yield start, stop, slab


class HostStack(HostTensor):
    """``count`` slices of ``[side, side]`` values, one after another in host memory, page-locked at their exact size:
    the slice view of a :class:`HostTensor`.

    A stack holds a read-only tensor that the GPU builds once in bands of rows and then reads many times in whole
    slices, for example the pair logits of the diffusion transformer's blocks. Slice ``i`` is the ``side * side``
    values from value ``i * side * side`` on, so a run of slices is one run of memory.

    :meth:`load` copies whole slices to a contiguous tensor in one plain copy. :meth:`store_rows` copies a band of
    rows of a run of slices from a contiguous tensor, in one pitched copy of one line per slice while a slice's bytes
    stay below the pitch limit, ``side`` below 32768 in BF16. Above that limit each slice copies on its own. A copy
    takes no non-contiguous tensor, as PyTorch would copy it through a pageable temporary. The copies run as those of
    :meth:`HostGrid.load` and :meth:`HostGrid.store`: on a GPU asynchronously, and on the CPU at once.
    """

    _kind = "host stack"

    def __init__(self, count: int, side: int, dtype: torch.dtype = torch.bfloat16, *, pin: bool = True):
        if count <= 0 or side <= 0:
            raise ValueError(f"count and side must be positive, got {count} and {side}")
        self.count, self.side = count, side
        super().__init__(count * side * side, dtype, pin=pin)
        self.row_bytes = side * self.data.element_size()
        self.slice_bytes = side * self.row_bytes

    def close(self) -> None:
        """Wait for every copy of the stack, unlock the pages and free the stack. Closing twice is a no-op.

        A CUDA graph runs its captured copies on the stream that replays it, not on the stack's own streams. So the
        close first waits for the current stream of each GPU whose copy streams the stack made, and the pages stay
        locked until the last replay has read them.
        """
        if self.closed:
            return
        for index in sorted({index for _, index in self._streams}):
            torch.cuda.current_stream(index).synchronize()
        super().close()

    def values(self) -> torch.Tensor:
        """The ``[count, side, side]`` values, a view of the host memory. Read it only after the stores have ended."""
        if self.closed:
            raise RuntimeError("the host stack is closed")
        return self.data.view(self.count, self.side, self.side)

    def segments(self, first: int, stop: int, start: int = 0, end: int | None = None) -> tuple[Segment, ...]:
        """The copies of rows ``[start, end)`` of slices ``[first, stop)``, all rows by default, to or from a
        contiguous ``[stop - first, end - start, side]`` tensor."""
        end = self.side if end is None else end
        if not 0 <= first < stop <= self.count:
            raise ValueError(f"slices [{first}, {stop}) are outside the stack of {self.count}")
        if not 0 <= start < end <= self.side:
            raise ValueError(f"rows [{start}, {end}) are outside a slice of {self.side}")
        width = (end - start) * self.row_bytes
        return _merge(_plain(i * self.slice_bytes + start * self.row_bytes, (i - first) * width, width)
                      for i in range(first, stop))

    def _copy(self, first: int, stop: int, start: int, end: int, band: torch.Tensor, *, to_band: bool, stream, after,
              record_stream: bool):
        if self.closed:
            raise RuntimeError("the host stack is closed")
        shape = (stop - first, end - start, self.side)
        if tuple(band.shape) != shape or band.dtype != self.dtype or not band.is_contiguous():
            raise ValueError(f"the band must be a contiguous {self.dtype} tensor of shape {shape}, "
                             f"got {band.dtype} {tuple(band.shape)}, contiguous={band.is_contiguous()}")
        return _copy_segments(self, self.segments(first, stop, start, end), band, to_band=to_band, stream=stream,
                              after=after, record_stream=record_stream, item="slice")

    def load(self, first: int, stop: int, out: torch.Tensor, *, stream=None, after=None, record_stream: bool = True):
        """Copy slices ``[first, stop)`` into ``out``, a contiguous ``[stop - first, side, side]`` tensor, and return
        the event after the copy, or ``None`` on the CPU. ``stream`` and ``after`` work as in :meth:`HostGrid.load`.
        ``record_stream=False`` leaves ``out`` unmarked on the stream: the caller marked its buffer once."""
        return self._copy(first, stop, 0, self.side, out, to_band=True, stream=stream, after=after,
                          record_stream=record_stream)

    def store_rows(self, first: int, stop: int, start: int, end: int, band: torch.Tensor, *, stream=None,
                   after=None, record_stream: bool = True):
        """Copy ``band``, a contiguous ``[stop - first, end - start, side]`` tensor, into rows ``[start, end)`` of
        slices ``[first, stop)``, and return the event after the copy. As :meth:`load`, with the store stream."""
        return self._copy(first, stop, start, end, band, to_band=False, stream=stream, after=after,
                          record_stream=record_stream)


class HostWhole(HostTensor):
    """A tensor of any ``shape`` in host memory, page-locked at its exact size unless ``pin=False``, that moves whole:
    the whole view of a :class:`HostTensor`. It holds a tensor that waits in host memory between two reads on the GPU,
    for example the MSA of an MSA block during the block's pair updates (``src/stacks/host.py``).

    :meth:`store` copies a contiguous tensor of the shape and dtype into host memory in one plain copy, and returns
    after the copy. :meth:`load` copies the values into a new tensor on a device. On a GPU the copies run on the
    tensor's own streams, and on the CPU at once, as those of :meth:`HostGrid.load` and :meth:`HostGrid.store`.
    """

    _kind = "whole host tensor"

    def __init__(self, shape, dtype: torch.dtype = torch.bfloat16, *, pin: bool = True):
        shape = tuple(int(size) for size in shape)
        if not shape or min(shape) <= 0:
            raise ValueError(f"the shape must have one or more positive sizes, got {shape}")
        self.shape = shape
        super().__init__(math.prod(shape), dtype, pin=pin)
        self._whole = (_plain(0, 0, self.nbytes),)

    def _check_tensor(self, t: torch.Tensor) -> None:
        if self.closed:
            raise RuntimeError(f"the {self._kind} is closed")
        if tuple(t.shape) != self.shape or t.dtype != self.dtype or not t.is_contiguous():
            raise ValueError(f"the tensor must be a contiguous {self.dtype} tensor of shape {self.shape}, "
                             f"got {t.dtype} {tuple(t.shape)}, contiguous={t.is_contiguous()}")

    def store(self, t: torch.Tensor) -> None:
        """Copy ``t`` into host memory and wait for the copy.

        On a GPU the copy runs on the store stream after the current stream, so it follows the work that last wrote
        ``t``. The host then waits for the copy, so the caller may free ``t`` on return. The copy does not mark ``t``
        as used on the store stream (``record_stream``), so its memory goes back to the current stream's pool at the
        free, with no event to wait for, and the next allocation can take it. A CUDA graph capture cannot wait on the
        host, so the store refuses one.
        """
        self._check_tensor(t)
        if _capturing():
            raise RuntimeError(f"a store of the {self._kind} waits on the host, which a CUDA graph capture cannot")
        _copy_segments(self, self._whole, t, to_band=False, stream=None, after=None, record_stream=False)
        self._wait_copies()

    def load(self, device) -> torch.Tensor:
        """A new contiguous tensor on ``device`` that holds the values in host memory.

        On a GPU the copy runs on the load stream after the current stream, so it follows the work that last used the
        new tensor's memory, and the current stream waits for the copy, with no host wait. That wait orders every later
        use of the tensor's memory after the copy, so the copy does not mark the tensor as used on the load stream.
        """
        if self.closed:
            raise RuntimeError(f"the {self._kind} is closed")
        out = torch.empty(self.shape, dtype=self.dtype, device=device)
        done = _copy_segments(self, self._whole, out, to_band=True, stream=None, after=None, record_stream=False)
        if done is not None:
            torch.cuda.current_stream(out.device).wait_event(done)
        return out


def _cuda_device(device) -> torch.device:
    device = torch.device(device)
    if device.type == "cuda" and device.index is None:
        device = torch.device("cuda", torch.cuda.current_device())
    return device


class SliceWriter:
    """Bands of rows of runs of slices, written to a :class:`HostStack` through staging buffers on the GPU.

        writer = SliceWriter(stack, group, band_rows, device)
        try:
            writer.store(first, stop, start, end, rows)   # any [stop - first, end - start, side] tensor on device
        finally:
            writer.close()

    :meth:`store` copies ``rows`` into a contiguous staging buffer on the current stream, and the stack's store stream
    copies the buffer to the host. A buffer takes new rows only after its last store has ended: the current stream
    waits for that store's event. So the GPU holds :data:`STAGING_BUFFERS` buffers of ``group x band_rows x side``
    values however far the host runs ahead of the GPU. A staging tensor that is freed with a use on the store stream
    stays out of reuse until the host sees its store end, so such tensors pile up while the host runs ahead.
    :meth:`close` makes the current stream wait for the store stream. Read the stack on the CPU only after the current
    stream is synchronized. On the CPU :meth:`store` copies at once.
    """

    def __init__(self, stack: HostStack, group: int, band_rows: int, device):
        if group <= 0 or band_rows <= 0:
            raise ValueError(f"group and band_rows must be positive, got {group} and {band_rows}")
        self.stack, self.device = stack, _cuda_device(device)
        self.buffers: list[torch.Tensor] = []
        if self.device.type != "cuda":
            return
        self._store = stack.stream("store", self.device)
        self._current = torch.cuda.current_stream(self.device)
        numel = group * band_rows * stack.side
        self.buffers = [torch.empty(numel, dtype=stack.dtype, device=self.device) for _ in range(STAGING_BUFFERS)]
        for buf in self.buffers:
            buf.record_stream(self._store)  # once, so no store marks its buffer again
        self._stored = [None] * STAGING_BUFFERS  # the event after each buffer's last store
        self._next = 0

    def store(self, first: int, stop: int, start: int, end: int, rows: torch.Tensor) -> None:
        """Write ``rows``, ``[stop - first, end - start, side]``, into rows ``[start, end)`` of slices
        ``[first, stop)``."""
        shape = (stop - first, end - start, self.stack.side)
        if tuple(rows.shape) != shape:
            raise ValueError(f"rows of shape {tuple(rows.shape)} do not fill {shape}")
        if self.device.type != "cuda":
            self.stack.store_rows(first, stop, start, end, rows.contiguous())
            return
        slot = self._next % len(self.buffers)
        self._next += 1
        numel = shape[0] * shape[1] * shape[2]
        if numel > self.buffers[slot].numel():
            raise ValueError(f"rows of shape {shape} exceed the staging buffer of {self.buffers[slot].numel()} values")
        if self._stored[slot] is not None:
            self._current.wait_event(self._stored[slot])
        staging = self.buffers[slot][:numel].view(shape)
        staging.copy_(rows)
        self._stored[slot] = self.stack.store_rows(first, stop, start, end, staging, stream=self._store,
                                                   after=(self._current,), record_stream=False)

    def close(self) -> None:
        """Make the current stream wait for every store, so the staging buffers may be freed."""
        if self.device.type == "cuda":
            self._current.wait_stream(self._store)


def slice_buffers(
    stack: HostStack, group: int, device, *, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH
) -> list[torch.Tensor]:
    """The buffers of :func:`read_slices` for groups of ``group`` slices: :func:`ring_buffers` flat tensors of
    the stack's dtype on ``device``, each of one group's values.

    Make them once, before the reads and outside a CUDA graph capture. On a GPU each buffer is marked here, once, as
    used on the stack's load stream, so the allocator never hands it to other work while a load fills it, and the
    reads make no call to the allocator. This also makes the load stream, which a capture must not make.
    """
    if not 0 < group <= stack.count:
        raise ValueError(f"a group holds 1 to {stack.count} slices, got {group}")
    device = _cuda_device(device)
    count = ring_buffers(write_back=False, prefetch_depth=prefetch_depth)
    buffers = [torch.empty(group * stack.side * stack.side, dtype=stack.dtype, device=device)
               for _ in range(count)]
    if device.type == "cuda":
        load = stack.stream("load", device)
        for buf in buffers:
            buf.record_stream(load)
    return buffers


def read_slices(
    stack: HostStack, group: int, device, *, buffers, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH
) -> Iterator[tuple[int, int, torch.Tensor]]:
    """Every group of ``group`` slices of ``stack`` on ``device``, in order, for reading only: ``(first, stop, slices)``.

    ``slices`` is a contiguous ``[stop - first, side, side]`` view of one of ``buffers`` (:func:`slice_buffers`), which
    a later group reuses, so the consumer keeps only what it computes from a group. On a GPU the stack's load stream
    copies group ``k + prefetch_depth`` while the current stream computes group ``k`` (or waits synchronously when
    ``prefetch_depth=0``). The load of a group waits for the event after the previous consumer on its buffer finished,
    and the current stream waits for the load of group ``k``. The end of the loop, also an early ``break`` or an error,
    makes the current stream wait for the load stream. Every wait is a CUDA event, and no load marks its buffer again,
    so a CUDA graph can capture a whole loop: the load stream forks from the current stream and joins it again. Run the
    loop to its end inside a capture, so the join is captured. On the CPU each group is a plain copy into its buffer.
    """
    device = _cuda_device(device)
    bounds = band_bounds(stack.count, group)
    numel = group * stack.side * stack.side
    req_count = ring_buffers(write_back=False, prefetch_depth=prefetch_depth)
    buffers = list(buffers)[:req_count]
    if len(buffers) < req_count or any(
            buf.ndim != 1 or buf.numel() < numel or buf.dtype != stack.dtype or buf.device != device for buf in buffers):
        raise ValueError(f"read_slices needs {req_count} flat {stack.dtype} buffers on {device} of at "
                         f"least {numel} values each (slice_buffers)")
    count = len(buffers)

    def view(slot: int, first: int, stop: int) -> torch.Tensor:
        return buffers[slot][:(stop - first) * stack.side * stack.side].view(stop - first, stack.side, stack.side)

    if device.type == "cpu":
        for k, (first, stop) in enumerate(bounds):
            slices = view(k % count, first, stop)
            stack.load(first, stop, slices)
            yield first, stop, slices
        return
    if device.type != "cuda":
        raise ValueError(f"slices are read to the CPU or to a CUDA device, not {device}")
    current = torch.cuda.current_stream(device)
    load_stream = stack.stream("load", device)
    recorder = get_recorder()
    if recorder is not None and _capturing():
        recorder = None
    begin = torch.cuda.Event()
    begin.record(current)  # the buffers' earlier work on the current stream
    free = [begin] * count  # the event after which each buffer may take a new group
    loaded = [None] * count

    def load(k: int) -> None:
        slot, (first, stop) = k % count, bounds[k]
        loaded[slot] = stack.load(first, stop, view(slot, first, stop), stream=load_stream, after=(free[slot],),
                                  record_stream=False)

    try:
        for k in range(min(prefetch_depth, len(bounds))):
            load(k)
        for k, (first, stop) in enumerate(bounds):
            if k + prefetch_depth < len(bounds):
                load(k + prefetch_depth)  # into a free buffer (or same buffer synchronously when prefetch_depth == 0)
            slot = k % count
            if recorder is None:
                current.wait_event(loaded[slot])
                yield first, stop, view(slot, first, stop)
                computed = torch.cuda.Event()
                computed.record(current)
            else:
                before = recorder.event(current)
                current.wait_event(loaded[slot])
                after_wait = recorder.event(current)
                recorder.stall("read_only", band_position(k, len(bounds)), before, after_wait)
                yield first, stop, view(slot, first, stop)
                computed = recorder.event(current)
                recorder.compute("slice", after_wait, computed)
            free[slot] = computed
    finally:
        if recorder is not None:
            before = recorder.event(current)
        current.wait_stream(load_stream)
        if recorder is not None:
            recorder.stall("read_only", "end", before, recorder.event(current))
