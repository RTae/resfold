"""Two-stage GPU-base + pinned-host-residual :class:`BandStream` for trunk pair state ``Z``.

Stores compact quantized bases (``MXFP8 E4M3`` or ``INT4``) resident in GPU VRAM beside
quantized rounding residuals (``INT4`` or ``INT8``) in a page-locked :class:`HostGrid`.
Read-only passes can read the GPU base directly with zero PCIe transfer, while modifying
update passes stream residuals over PCIe band-by-band through :class:`BandRing` and apply
dense 5-sublayer error-feedback without materializing a whole BF16 ``N x N`` tensor.
"""

from __future__ import annotations

import os
import time
from collections.abc import Iterator
from typing import Literal

import torch

from src.kernels import constants
from src.kernels.residual_pair import (
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_band,
    unpack_residual_pair_band,
    unpack_residual_pair_hi_band,
)
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import (
    BandRing,
    BlockRing,
    HostGrid,
    HostSlabs,
    band_bounds,
    lockstep,
    ring_buffers,
)
from src.runtime.offload_events import get_recorder
from src.runtime.resfold import BandStream

__all__ = ["ResidualPairStream"]

_C = constants.RESIDUAL_PAIR_CHANNELS


def _active_recorder():
    recorder = get_recorder()
    if recorder is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        return None
    return recorder


def _wait_recorded(recorder, current, ring_kind: str, band: str, event) -> None:
    if recorder is not None:
        before = recorder.event(current)
    current.wait_event(event)
    if recorder is not None:
        recorder.stall(ring_kind, band, before, recorder.event(current))


def _run_recorded_kernel(recorder, stream, kind: str, fn, *args, **kwargs):
    if recorder is None:
        return fn(*args, **kwargs)
    k_start = recorder.event(stream)
    out = fn(*args, **kwargs)
    recorder.kernel(kind, k_start, recorder.event(stream))
    return out


class ResidualPairStream(BandStream):
    """A :class:`BandStream` backed by packed GPU ``z_hi`` and pinned host residual ``lo_grid``.

    Inherits directly from :class:`~src.runtime.resfold.BandStream` so ``src.stacks.host`` stacks and
    model trunk builders operate on its row/column bands without depending on legacy full-BF16 offload.
    """

    def __init__(
        self,
        n: int,
        device,
        band_rows: int,
        *,
        fmt: str = "mxfp8_i4lo",
        backend: str = "triton",
        prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
        read_only_hi_bypass: bool | None = None,
        hi_placement: str = "gpu",
        slabs: HostSlabs | None = None,
    ) -> None:
        if isinstance(n, bool) or n < 1:
            raise ValueError(f"n must be positive, got {n!r}")
        if isinstance(band_rows, bool) or band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {band_rows!r}")
        if fmt not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(f"residual pair fmt must be one of {tuple(RESIDUAL_PAIR_FORMATS)}, got {fmt!r}")
        if backend not in ("torch", "triton", "cute"):
            raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")
        if hi_placement not in ("gpu", "host"):
            raise ValueError(f"hi_placement must be 'gpu' or 'host', got {hi_placement!r}")
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if backend == "cute":
            from src.kernels._cute_common import check_cute_device

            check_cute_device(dev)
            kernel_backend = "cute"
        else:
            kernel_backend = backend
        if kernel_backend == "triton" and dev.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
            raise RuntimeError(f"ResidualPairStream(backend={backend!r}) requires a CUDA device, got {dev}; no fallback")
        if slabs is not None and (slabs.n != int(n) or slabs.channels != _C):
            raise ValueError(
                f"slabs must have n={n} and channels={_C}, got n={slabs.n}, channels={slabs.channels}"
            )

        hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
        self._n = int(n)
        self.fmt = fmt
        self.backend = backend
        self._kernel_backend = kernel_backend
        self.hi_bytes = hi_bytes
        self.lo_bytes = lo_bytes
        self.hi_placement = hi_placement
        self.read_only_hi_bypass = (fmt == "mxfp8_i4lo") if read_only_hi_bypass is None else bool(read_only_hi_bypass)
        self.device = dev
        self.band_rows = int(band_rows)
        self.prefetch_depth = int(prefetch_depth)
        self.slabs = slabs
        self._active = False

        pin = dev.type == "cuda"
        self.lo_grid = HostGrid(self._n, lo_bytes, torch.uint8, pin=pin)
        self.z_hi: torch.Tensor | None = None
        self.hi_grid: HostGrid | None = None
        try:
            if hi_placement == "gpu":
                self.z_hi = torch.empty((self._n, self._n, hi_bytes), dtype=torch.uint8, device=dev)
            else:
                self.hi_grid = HostGrid(self._n, hi_bytes, torch.uint8, pin=pin)
        except BaseException:
            self.lo_grid.close()
            raise

        self._lo_buffers: list[torch.Tensor] = []
        self._hi_buffers: list[torch.Tensor] = []
        self._work_buf: torch.Tensor | None = None
        self._closed = False
        self.pcie_h2d_bands = 0
        self.pcie_d2h_bands = 0
        self.gpu_hi_only_read_bands = 0
        self.host_hi_h2d_bands = 0
        self.host_hi_d2h_bands = 0

    @property
    def n(self) -> int:
        return self._n

    @property
    def channels(self) -> int:
        return _C

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def closed(self) -> bool:
        return self._closed or self.lo_grid.closed or (self.hi_grid is not None and self.hi_grid.closed)

    @property
    def gpu_z_nbytes(self) -> int:
        return 0 if self.z_hi is None else int(self.z_hi.nbytes)

    @property
    def host_z_nbytes(self) -> int:
        return int(self.lo_grid.nbytes) + (0 if self.hi_grid is None else int(self.hi_grid.nbytes))

    def copy_stream(self, kind: Literal["load", "store"]):
        """Return the asynchronous CUDA copy stream for ``'load'`` or ``'store'`` transfers."""
        if kind not in ("load", "store"):
            raise ValueError(f"copy stream kind must be 'load' or 'store', got {kind!r}")
        return self.lo_grid.stream(kind, self.device)

    def _ensure_pool(self, attr: str, numel: int, count: int) -> list[torch.Tensor]:
        pool: list[torch.Tensor] = getattr(self, attr)
        if len(pool) < count or any(buf.numel() < numel for buf in pool[:count]):
            setattr(self, attr, [])
            pool = [torch.empty(numel, dtype=torch.uint8, device=self.device) for _ in range(count)]
            setattr(self, attr, pool)
        return pool[:count]

    def _lo_pool(self, band_rows: int, *, write_back: bool = True) -> list[torch.Tensor]:
        numel = min(band_rows, self._n) * self._n * self.lo_bytes
        return self._ensure_pool("_lo_buffers", numel, ring_buffers(write_back=write_back, prefetch_depth=self.prefetch_depth))

    def _hi_pool(self, band_rows: int, *, write_back: bool = True) -> list[torch.Tensor]:
        numel = min(band_rows, self._n) * self._n * self.hi_bytes
        return self._ensure_pool("_hi_buffers", numel, ring_buffers(write_back=write_back, prefetch_depth=self.prefetch_depth))

    def _work_tensor(self, shape: tuple[int, int, int]) -> torch.Tensor:
        numel = shape[0] * shape[1] * shape[2]
        if self._work_buf is None or self._work_buf.numel() < numel:
            self._work_buf = None
            self._work_buf = torch.empty(numel, dtype=torch.bfloat16, device=self.device)
        return self._work_buf[:numel].view(shape)

    def _work_view(self, axis: str, start: int, stop: int) -> torch.Tensor:
        width = stop - start
        shape = (width, self._n, _C) if axis == "rows" else (self._n, width, _C)
        return self._work_tensor(shape)

    def _hi_slice(self, axis: str, start: int, stop: int) -> torch.Tensor:
        assert self.z_hi is not None
        return self.z_hi[start:stop] if axis == "rows" else self.z_hi[:, start:stop]

    def _ensure_open(self) -> None:
        if self.closed or (self.z_hi is None and self.hi_grid is None):
            raise RuntimeError("ResidualPairStream is closed")

    def _iter_items(
        self,
        items: list[tuple[int, ...]],
        *,
        axis: str | None,
        band_rows: int | None,
        load: bool,
        write_back: bool,
        hi_only: bool,
    ) -> Iterator[tuple]:
        def work_shape(item: tuple[int, ...]) -> tuple[int, int, int]:
            if axis is not None:
                start, stop = item
                width = stop - start
                return (width, self._n, _C) if axis == "rows" else (self._n, width, _C)
            r0, r1, c0, c1 = item
            return (r1 - r0, c1 - c0, _C)

        def gpu_hi_slice(item: tuple[int, ...]) -> torch.Tensor:
            if axis is not None:
                return self._hi_slice(axis, item[0], item[1])
            r0, r1, c0, c1 = item
            assert self.z_hi is not None
            return self.z_hi[r0:r1, c0:c1]

        def host_grid_shape(grid: HostGrid, item: tuple[int, ...]) -> tuple[int, int, int]:
            if axis is not None:
                return grid.band_shape(axis, item[0], item[1])
            return grid.block_shape(*item)

        def host_grid_load(grid: HostGrid, item: tuple[int, ...], out: torch.Tensor) -> None:
            if axis is not None:
                grid.load(axis, item[0], item[1], out)
            else:
                grid.load_block(*item, out)

        def host_grid_store(grid: HostGrid, item: tuple[int, ...], band: torch.Tensor) -> None:
            if axis is not None:
                grid.store(axis, item[0], item[1], band)
            else:
                grid.store_block(*item, band)

        if not items:
            return

        if hi_only:
            if self.hi_grid is None:
                rec_hi = _active_recorder() if self.device.type == "cuda" else None
                cur_hi = torch.cuda.current_stream(self.device) if rec_hi is not None else None
                for item in items:
                    work = self._work_tensor(work_shape(item))
                    _run_recorded_kernel(
                        rec_hi,
                        cur_hi,
                        "unpack_hi",
                        unpack_residual_pair_hi_band,
                        gpu_hi_slice(item),
                        out=work,
                        fmt=self.fmt,
                        backend=self._kernel_backend,
                    )
                    self.gpu_hi_only_read_bands += 1
                    if rec_hi is not None:
                        c_start = rec_hi.event(cur_hi)
                    yield (*item, work)
                    if rec_hi is not None:
                        rec_hi.compute("band", c_start, rec_hi.event(cur_hi))
                return

            if self.device.type == "cuda":
                rec_hi = _active_recorder()
                cur_hi = torch.cuda.current_stream(self.device) if rec_hi is not None else None
                max_hi = max(
                    host_grid_shape(self.hi_grid, it)[0]
                    * host_grid_shape(self.hi_grid, it)[1]
                    * self.hi_bytes
                    for it in items
                )
                hi_bufs = self._ensure_pool("_hi_buffers", max_hi, ring_buffers(False, self.prefetch_depth))
                hi_ring = (
                    BandRing(
                        self.hi_grid,
                        axis,
                        band_rows,
                        self.device,
                        write_back=False,
                        load=True,
                        buffers=hi_bufs,
                        prefetch_depth=self.prefetch_depth,
                        record_compute=False,
                    )
                    if axis is not None
                    else BlockRing(
                        self.hi_grid,
                        items,
                        self.device,
                        write_back=False,
                        load=True,
                        buffers=hi_bufs,
                        prefetch_depth=self.prefetch_depth,
                        record_compute=False,
                    )
                )
                hi_iter = iter(hi_ring)
                try:
                    for *item_parts, z_hi_band in hi_iter:
                        work = self._work_tensor(work_shape(tuple(item_parts)))
                        _run_recorded_kernel(
                            rec_hi,
                            cur_hi,
                            "unpack_hi",
                            unpack_residual_pair_hi_band,
                            z_hi_band,
                            out=work,
                            fmt=self.fmt,
                            backend=self._kernel_backend,
                        )
                        self.gpu_hi_only_read_bands += 1
                        self.host_hi_h2d_bands += 1
                        if rec_hi is not None:
                            c_start = rec_hi.event(cur_hi)
                        yield (*item_parts, work)
                        if rec_hi is not None:
                            rec_hi.compute("band", c_start, rec_hi.event(cur_hi))
                finally:
                    hi_iter.close()
                return

            if self.device.type != "cpu":
                raise ValueError(f"a pair stream moves bands to the CPU or to a CUDA device, not {self.device}")
            for item in items:
                z_hi_band = torch.empty(host_grid_shape(self.hi_grid, item), dtype=torch.uint8)
                host_grid_load(self.hi_grid, item, z_hi_band)
                work = self._work_tensor(work_shape(item))
                unpack_residual_pair_hi_band(z_hi_band, out=work, fmt=self.fmt, backend=self._kernel_backend)
                self.gpu_hi_only_read_bands += 1
                self.host_hi_h2d_bands += 1
                yield (*item, work)
            return

        if self.device.type == "cuda":
            rec = _active_recorder()
            cur = torch.cuda.current_stream(self.device) if rec is not None else None
            count = ring_buffers(write_back=write_back, prefetch_depth=self.prefetch_depth)
            max_lo = max(
                host_grid_shape(self.lo_grid, it)[0]
                * host_grid_shape(self.lo_grid, it)[1]
                * self.lo_bytes
                for it in items
            )
            lo_bufs = self._ensure_pool("_lo_buffers", max_lo, count)
            lo_ring = (
                BandRing(
                    self.lo_grid,
                    axis,
                    band_rows,
                    self.device,
                    write_back=write_back,
                    load=load,
                    buffers=lo_bufs,
                    prefetch_depth=self.prefetch_depth,
                    record_compute=False,
                )
                if axis is not None
                else BlockRing(
                    self.lo_grid,
                    items,
                    self.device,
                    write_back=write_back,
                    load=load,
                    buffers=lo_bufs,
                    prefetch_depth=self.prefetch_depth,
                    record_compute=False,
                )
            )
            if self.hi_grid is None:
                lo_iter = iter(lo_ring)
                try:
                    for *item_parts, z_lo_band in lo_iter:
                        item = tuple(item_parts)
                        z_hi_slice = gpu_hi_slice(item)
                        work = self._work_tensor(work_shape(item))
                        if load:
                            _run_recorded_kernel(
                                rec,
                                cur,
                                "unpack",
                                unpack_residual_pair_band,
                                z_hi_slice,
                                z_lo_band,
                                out=work,
                                fmt=self.fmt,
                                backend=self._kernel_backend,
                            )
                            self.pcie_h2d_bands += 1
                        if rec is not None:
                            c_start = rec.event(cur)
                        yield (*item, work)
                        if rec is not None:
                            rec.compute("band", c_start, rec.event(cur))
                        if write_back:
                            _run_recorded_kernel(
                                rec,
                                cur,
                                "pack",
                                pack_residual_pair_band,
                                work,
                                z_hi_slice,
                                z_lo_band,
                                fmt=self.fmt,
                                backend=self._kernel_backend,
                            )
                            self.pcie_d2h_bands += 1
                finally:
                    lo_iter.close()
                return

            max_hi = max(
                host_grid_shape(self.hi_grid, it)[0]
                * host_grid_shape(self.hi_grid, it)[1]
                * self.hi_bytes
                for it in items
            )
            hi_bufs = self._ensure_pool("_hi_buffers", max_hi, count)
            hi_ring = (
                BandRing(
                    self.hi_grid,
                    axis,
                    band_rows,
                    self.device,
                    write_back=write_back,
                    load=load,
                    buffers=hi_bufs,
                    prefetch_depth=self.prefetch_depth,
                    record_compute=False,
                )
                if axis is not None
                else BlockRing(
                    self.hi_grid,
                    items,
                    self.device,
                    write_back=write_back,
                    load=load,
                    buffers=hi_bufs,
                    prefetch_depth=self.prefetch_depth,
                    record_compute=False,
                )
            )
            hi_iter = iter(hi_ring)
            lo_iter = iter(lo_ring)
            try:
                for hi_entry, lo_entry in lockstep(hi_iter, lo_iter):
                    item = tuple(lo_entry[:-1])
                    z_hi_slice = hi_entry[-1]
                    z_lo_band = lo_entry[-1]
                    work = self._work_tensor(work_shape(item))
                    if load:
                        _run_recorded_kernel(
                            rec,
                            cur,
                            "unpack",
                            unpack_residual_pair_band,
                            z_hi_slice,
                            z_lo_band,
                            out=work,
                            fmt=self.fmt,
                            backend=self._kernel_backend,
                        )
                        self.pcie_h2d_bands += 1
                        self.host_hi_h2d_bands += 1
                    if rec is not None:
                        c_start = rec.event(cur)
                    yield (*item, work)
                    if rec is not None:
                        rec.compute("band", c_start, rec.event(cur))
                    if write_back:
                        _run_recorded_kernel(
                            rec,
                            cur,
                            "pack",
                            pack_residual_pair_band,
                            work,
                            z_hi_slice,
                            z_lo_band,
                            fmt=self.fmt,
                            backend=self._kernel_backend,
                        )
                        self.pcie_d2h_bands += 1
                        self.host_hi_d2h_bands += 1
            finally:
                try:
                    hi_iter.close()
                finally:
                    lo_iter.close()
            return

        if self.device.type != "cpu":
            raise ValueError(f"a pair stream moves bands to the CPU or to a CUDA device, not {self.device}")
        for item in items:
            z_lo_band = torch.empty(host_grid_shape(self.lo_grid, item), dtype=torch.uint8)
            if self.hi_grid is None:
                z_hi_slice = gpu_hi_slice(item)
            else:
                z_hi_slice = torch.empty(host_grid_shape(self.hi_grid, item), dtype=torch.uint8)
                if load:
                    host_grid_load(self.hi_grid, item, z_hi_slice)
            work = self._work_tensor(work_shape(item))
            if load:
                host_grid_load(self.lo_grid, item, z_lo_band)
                unpack_residual_pair_band(z_hi_slice, z_lo_band, out=work, fmt=self.fmt, backend=self._kernel_backend)
                self.pcie_h2d_bands += 1
                if self.hi_grid is not None:
                    self.host_hi_h2d_bands += 1
            yield (*item, work)
            if write_back:
                pack_residual_pair_band(work, z_hi_slice, z_lo_band, fmt=self.fmt, backend=self._kernel_backend)
                host_grid_store(self.lo_grid, item, z_lo_band)
                self.pcie_d2h_bands += 1
                if self.hi_grid is not None:
                    host_grid_store(self.hi_grid, item, z_hi_slice)
                    self.host_hi_d2h_bands += 1

    def bands(
        self,
        axis: str = "rows",
        band_rows: int | None = None,
        *,
        load: bool = True,
        write_back: bool = True,
        include_residual: bool | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Yield ``(start, stop, work)`` bands of ``axis`` on ``self.device``.

        Read-only passes (``load=True, write_back=False``) unpack only ``z_hi``
        when ``read_only_hi_bypass`` is enabled unless ``include_residual=True``.
        """
        band_rows = self.band_rows if band_rows is None else band_rows
        if band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {band_rows}")
        if axis not in ("rows", "columns"):
            raise ValueError(f"axis must be 'rows' or 'columns', got {axis!r}")
        if not (load or write_back):
            raise ValueError("a pass that neither loads nor writes back moves nothing")
        self._ensure_open()
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        self._active = True
        try:
            hi_only = bool(
                load
                and not write_back
                and (not include_residual if include_residual is not None else self.read_only_hi_bypass)
            )
            items = band_bounds(self._n, band_rows)
            yield from self._iter_items(
                items, axis=axis, band_rows=band_rows, load=load, write_back=write_back, hi_only=hi_only
            )
        finally:
            self._active = False

    def read(self, band_rows: int | None = None, *, exact: bool = False):
        """Read every row band; set ``exact=True`` to force base+residual reconstruction."""
        return self.bands("rows", band_rows, write_back=False, include_residual=True if exact else None)

    @torch.no_grad()
    def read_band(self, axis: str, start: int, stop: int, *, exact: bool = True) -> torch.Tensor:
        """Read one band ``[start, stop)`` along ``axis`` into a fresh contiguous BF16 tensor on ``self.device``."""
        self._ensure_open()
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        band_shape = self.lo_grid.band_shape(axis, start, stop)
        out_shape = (stop - start, self._n, _C) if axis == "rows" else (self._n, stop - start, _C)
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=self.device)
        recorder = _active_recorder() if self.device.type == "cuda" else None
        current = torch.cuda.current_stream(self.device) if self.device.type == "cuda" else None
        if self.hi_grid is None:
            z_hi_slice = self._hi_slice(axis, start, stop)
            hi_done = None
        else:
            z_hi_slice = torch.empty(self.hi_grid.band_shape(axis, start, stop), dtype=torch.uint8, device=self.device)
            hi_done = self.hi_grid.load(axis, start, stop, z_hi_slice)
        if not exact and self.read_only_hi_bypass:
            if hi_done is not None:
                _wait_recorded(recorder, current, "read_only", "first", hi_done)
                self.host_hi_h2d_bands += 1
            _run_recorded_kernel(
                recorder,
                current,
                "unpack_hi",
                unpack_residual_pair_hi_band,
                z_hi_slice,
                out=out,
                fmt=self.fmt,
                backend=self._kernel_backend,
            )
            self.gpu_hi_only_read_bands += 1
            return out
        z_lo_band = torch.empty(band_shape, dtype=torch.uint8, device=self.device)
        done = self.lo_grid.load(axis, start, stop, z_lo_band)
        if hi_done is not None:
            _wait_recorded(recorder, current, "read_only", "first", hi_done)
            self.host_hi_h2d_bands += 1
        if done is not None:
            _wait_recorded(recorder, current, "read_only", "first", done)
        _run_recorded_kernel(
            recorder,
            current,
            "unpack",
            unpack_residual_pair_band,
            z_hi_slice,
            z_lo_band,
            out=out,
            fmt=self.fmt,
            backend=self._kernel_backend,
        )
        self.pcie_h2d_bands += 1
        return out

    def whole(self) -> torch.Tensor:
        """Reconstruct the full ``[N, N, 128]`` bfloat16 grid on ``self.device`` with exact residuals."""
        out = torch.empty((self._n, self._n, _C), dtype=torch.bfloat16, device=self.device)
        for start, stop, band in self.read(exact=True):
            out[start:stop].copy_(band)
        return out

    def blocks(
        self,
        blocks,
        *,
        load: bool = True,
        write_back: bool = True,
        include_residual: bool | None = None,
    ):
        """Yield ``(r0, r1, c0, c1, block)`` sub-blocks of the residual pair grid."""
        if not (load or write_back):
            raise ValueError("a pass that neither loads nor writes back moves nothing")
        self._ensure_open()
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        block_list = [tuple(block) for block in blocks]
        self._active = True
        try:
            hi_only = bool(
                load
                and not write_back
                and (not include_residual if include_residual is not None else self.read_only_hi_bypass)
            )
            yield from self._iter_items(
                block_list, axis=None, band_rows=None, load=load, write_back=write_back, hi_only=hi_only
            )
        finally:
            self._active = False

    @torch.no_grad()
    def initialize_from_zeros(self, band_rows: int | None = None) -> None:
        """Initialize packed ``z_hi`` and ``lo_grid`` to exact zeros band-by-band."""
        for _, _, band in self.write(band_rows):
            band.zero_()

    @torch.no_grad()
    def initialize_from_tensor(self, z: torch.Tensor, *, band_rows: int | None = None) -> None:
        """Populate packed ``z_hi`` and ``lo_grid`` band-by-band from ``z [N, N, 128]``."""
        expected = (self._n, self._n, _C)
        if not z.is_floating_point() or tuple(z.shape) != expected:
            raise ValueError(f"z must be a floating-point tensor of shape {expected}, got {z.dtype} {tuple(z.shape)}")
        for start, stop, band in self.write(band_rows):
            band.copy_(z[start:stop].to(device=self.device, dtype=torch.bfloat16))

    @torch.no_grad()
    def export_to_host_grid(
        self,
        *,
        dtype: torch.dtype | None = None,
        band_rows: int | None = None,
        layout: str = "rows",
        pin: bool | None = None,
    ) -> HostGrid:
        """Stream base+residual rows into a newly allocated :class:`HostGrid` cleanly."""
        target_dtype = torch.bfloat16 if dtype is None else dtype
        if pin is None:
            pin = self.device.type == "cuda"
        grid = HostGrid(self._n, _C, target_dtype, layout=layout, pin=pin)
        chunk_rows = grid.tile if layout == "tiles" and band_rows is None else (band_rows or self.band_rows)
        try:
            done = None
            cuda = self.device.type == "cuda"
            recorder = _active_recorder() if cuda else None
            current = torch.cuda.current_stream(self.device) if cuda else None
            stage_bufs: list[torch.Tensor] | None = None
            stage_events: list[torch.cuda.Event | None] = [None, None]
            stage_slot = 0
            for start, stop, band in self.read(chunk_rows, exact=True):
                if cuda and band.dtype != target_dtype:
                    if stage_bufs is None:
                        stage_bufs = [
                            torch.empty((chunk_rows, self._n, _C), device=self.device, dtype=target_dtype)
                            for _ in range(2)
                        ]
                    prev_ev = stage_events[stage_slot]
                    if prev_ev is not None:
                        _wait_recorded(recorder, current, "update", "inner", prev_ev)
                    dst = stage_bufs[stage_slot][: stop - start]
                    dst.copy_(band)
                    stage_events[stage_slot] = grid.store_rows(start, stop, dst)
                    stage_slot ^= 1
                else:
                    chunk = band if band.dtype == target_dtype else band.to(target_dtype).contiguous()
                    done = grid.store_rows(start, stop, chunk)
                    if done is not None and chunk is band:
                        # The next read band overwrites self._work_buf, so wait until D2H finishes reading it.
                        _wait_recorded(recorder, current, "update", "inner", done)
            pending = [ev for ev in (done, *stage_events) if ev is not None]
            for ev in pending:
                if recorder is None:
                    ev.synchronize()
                else:
                    t_w = time.perf_counter()
                    ev.synchronize()
                    recorder.host_wait(time.perf_counter() - t_w)
            stage_bufs = None
        except BaseException:
            grid.close()
            raise
        return grid

    def close(self) -> None:
        """Wait for copies, unlock pinned host pages, and release GPU state. Idempotent."""
        if self._closed:
            return
        try:
            self.lo_grid.close()
        finally:
            try:
                if self.hi_grid is not None:
                    self.hi_grid.close()
            finally:
                self.z_hi = None
                self._lo_buffers = []
                self._hi_buffers = []
                self._work_buf = None
                self._closed = True

    def __enter__(self) -> ResidualPairStream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
