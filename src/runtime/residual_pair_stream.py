"""Two-stage GPU-base + pinned-host-residual :class:`BandStream` for trunk pair state ``Z``.

Stores compact quantized bases (``MXFP8 E4M3`` or ``INT4``) resident in GPU VRAM beside
quantized rounding residuals (``INT4`` or ``INT8``) in a page-locked :class:`HostGrid`.
Read-only passes can read the GPU base directly with zero PCIe transfer, while modifying
update passes stream residuals over PCIe band-by-band through :class:`BandRing` and apply
dense 5-sublayer error-feedback without materializing a whole BF16 ``N x N`` tensor.
"""

from __future__ import annotations

import os
from collections.abc import Iterator

import torch

from src.kernels import constants
from src.kernels.residual_pair import (
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_band,
    unpack_residual_pair_band,
    unpack_residual_pair_hi_band,
)
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import BandRing, HostGrid, band_bounds, ring_buffers
from src.runtime.resfold import BandStream

__all__ = ["ResidualPairStream"]

_C = constants.RESIDUAL_PAIR_CHANNELS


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
    ) -> None:
        if isinstance(n, bool) or n < 1:
            raise ValueError(f"n must be positive, got {n!r}")
        if isinstance(band_rows, bool) or band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {band_rows!r}")
        if fmt not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(f"residual pair fmt must be one of {tuple(RESIDUAL_PAIR_FORMATS)}, got {fmt!r}")
        if backend not in ("torch", "triton", "cute"):
            raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")
        if backend == "cute":
            raise NotImplementedError(
                "CUTLASS CuTe backend for ResidualPairStream is not yet implemented; "
                "use backend='triton' on CUDA or 'torch' on CPU"
            )
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if backend == "triton" and dev.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
            raise RuntimeError(f"ResidualPairStream(backend='triton') requires a CUDA device, got {dev}; no fallback")

        hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
        self._n = int(n)
        self.fmt = fmt
        self.backend = backend
        self.hi_bytes = hi_bytes
        self.lo_bytes = lo_bytes
        self.read_only_hi_bypass = (fmt == "mxfp8_i4lo") if read_only_hi_bypass is None else bool(read_only_hi_bypass)
        self.device = dev
        self.band_rows = int(band_rows)
        self.prefetch_depth = int(prefetch_depth)
        self.slabs = None
        self._active = False

        self.lo_grid = HostGrid(self._n, lo_bytes, torch.uint8, pin=(dev.type == "cuda"))
        try:
            self.z_hi: torch.Tensor | None = torch.empty((self._n, self._n, hi_bytes), dtype=torch.uint8, device=dev)
        except BaseException:
            self.lo_grid.close()
            raise

        self._lo_buffers: list[torch.Tensor] = []
        self._work_buf: torch.Tensor | None = None
        self._closed = False
        self.pcie_h2d_bands = 0
        self.pcie_d2h_bands = 0
        self.gpu_hi_only_read_bands = 0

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
        return self._closed or self.lo_grid.closed

    @property
    def gpu_z_nbytes(self) -> int:
        return 0 if self.z_hi is None else int(self.z_hi.nbytes)

    @property
    def host_z_nbytes(self) -> int:
        return int(self.lo_grid.nbytes)

    def _lo_pool(self, band_rows: int) -> list[torch.Tensor]:
        numel = min(band_rows, self._n) * self._n * self.lo_bytes
        if not self._lo_buffers or self._lo_buffers[0].numel() < numel:
            self._lo_buffers = []
            self._lo_buffers = [
                torch.empty(numel, dtype=torch.uint8, device=self.device)
                for _ in range(ring_buffers(write_back=True, prefetch_depth=self.prefetch_depth))
            ]
        return self._lo_buffers

    def _work_view(self, axis: str, start: int, stop: int) -> torch.Tensor:
        width = stop - start
        shape = (width, self._n, _C) if axis == "rows" else (self._n, width, _C)
        numel = width * self._n * _C
        if self._work_buf is None or self._work_buf.numel() < numel:
            self._work_buf = None
            self._work_buf = torch.empty(numel, dtype=torch.bfloat16, device=self.device)
        return self._work_buf[:numel].view(shape)

    def _hi_slice(self, axis: str, start: int, stop: int) -> torch.Tensor:
        assert self.z_hi is not None
        return self.z_hi[start:stop] if axis == "rows" else self.z_hi[:, start:stop]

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

        Read-only passes (``load=True, write_back=False``) unpack only GPU ``z_hi`` with zero
        PCIe traffic when ``read_only_hi_bypass`` is enabled unless ``include_residual=True``.
        """
        band_rows = self.band_rows if band_rows is None else band_rows
        if band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {band_rows}")
        if not (load or write_back):
            raise ValueError("a pass that neither loads nor writes back moves nothing")
        if self.closed or self.z_hi is None:
            raise RuntimeError("ResidualPairStream is closed")
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        self._active = True
        try:
            hi_only = bool(
                load
                and not write_back
                and (not include_residual if include_residual is not None else self.read_only_hi_bypass)
            )
            if hi_only:
                if axis not in ("rows", "columns"):
                    raise ValueError(f"axis must be 'rows' or 'columns', got {axis!r}")
                for start, stop in band_bounds(self._n, band_rows):
                    work = self._work_view(axis, start, stop)
                    unpack_residual_pair_hi_band(
                        self._hi_slice(axis, start, stop), out=work, fmt=self.fmt, backend=self.backend
                    )
                    self.gpu_hi_only_read_bands += 1
                    yield start, stop, work
                return

            if self.device.type == "cuda":
                ring = BandRing(
                    self.lo_grid,
                    axis,
                    band_rows,
                    self.device,
                    write_back=write_back,
                    load=load,
                    buffers=self._lo_pool(band_rows),
                    prefetch_depth=self.prefetch_depth,
                )
                ring_iter = iter(ring)
                try:
                    for start, stop, z_lo_band in ring_iter:
                        z_hi_slice = self._hi_slice(axis, start, stop)
                        work = self._work_view(axis, start, stop)
                        if load:
                            unpack_residual_pair_band(
                                z_hi_slice, z_lo_band, out=work, fmt=self.fmt, backend=self.backend
                            )
                            self.pcie_h2d_bands += 1
                        yield start, stop, work
                        if write_back:
                            pack_residual_pair_band(work, z_hi_slice, z_lo_band, fmt=self.fmt, backend=self.backend)
                            self.pcie_d2h_bands += 1
                finally:
                    ring_iter.close()
                return

            if self.device.type != "cpu":
                raise ValueError(f"a pair stream moves bands to the CPU or to a CUDA device, not {self.device}")
            for start, stop in band_bounds(self._n, band_rows):
                z_lo_band = torch.empty(self.lo_grid.band_shape(axis, start, stop), dtype=torch.uint8)
                z_hi_slice = self._hi_slice(axis, start, stop)
                work = self._work_view(axis, start, stop)
                if load:
                    self.lo_grid.load(axis, start, stop, z_lo_band)
                    unpack_residual_pair_band(z_hi_slice, z_lo_band, out=work, fmt=self.fmt, backend=self.backend)
                    self.pcie_h2d_bands += 1
                yield start, stop, work
                if write_back:
                    pack_residual_pair_band(work, z_hi_slice, z_lo_band, fmt=self.fmt, backend=self.backend)
                    self.lo_grid.store(axis, start, stop, z_lo_band)
                    self.pcie_d2h_bands += 1
        finally:
            self._active = False

    def read(self, band_rows: int | None = None, *, exact: bool = False):
        """Read every row band; set ``exact=True`` to force base+residual reconstruction."""
        return self.bands("rows", band_rows, write_back=False, include_residual=True if exact else None)

    @torch.no_grad()
    def read_band(self, axis: str, start: int, stop: int, *, exact: bool = True) -> torch.Tensor:
        """Read one band ``[start, stop)`` along ``axis`` into a fresh contiguous BF16 tensor on ``self.device``."""
        if self.closed or self.z_hi is None:
            raise RuntimeError("ResidualPairStream is closed")
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        band_shape = self.lo_grid.band_shape(axis, start, stop)
        out_shape = (stop - start, self._n, _C) if axis == "rows" else (self._n, stop - start, _C)
        out = torch.empty(out_shape, dtype=torch.bfloat16, device=self.device)
        z_hi_slice = self._hi_slice(axis, start, stop)
        if not exact and self.read_only_hi_bypass:
            unpack_residual_pair_hi_band(z_hi_slice, out=out, fmt=self.fmt, backend=self.backend)
            self.gpu_hi_only_read_bands += 1
            return out
        z_lo_band = torch.empty(band_shape, dtype=torch.uint8, device=self.device)
        done = self.lo_grid.load(axis, start, stop, z_lo_band)
        if done is not None:
            torch.cuda.current_stream(self.device).wait_event(done)
        unpack_residual_pair_band(z_hi_slice, z_lo_band, out=out, fmt=self.fmt, backend=self.backend)
        self.pcie_h2d_bands += 1
        return out

    def whole(self) -> torch.Tensor:
        """Reconstruct the full ``[N, N, 128]`` bfloat16 grid on ``self.device`` with exact residuals."""
        out = torch.empty((self._n, self._n, _C), dtype=torch.bfloat16, device=self.device)
        for start, stop, band in self.read(exact=True):
            out[start:stop].copy_(band)
        return out

    def blocks(self, blocks, *, load: bool = True, write_back: bool = True):
        raise NotImplementedError("ResidualPairStream does not support block or tile schedules")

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
            current = torch.cuda.current_stream(self.device) if cuda else None
            for start, stop, band in self.read(chunk_rows, exact=True):
                chunk = band if band.dtype == target_dtype else band.to(target_dtype).contiguous()
                done = grid.store_rows(start, stop, chunk)
                if done is not None and chunk is band:
                    # The next read band overwrites self._work_buf, so wait until D2H finishes reading it.
                    current.wait_event(done)
            if done is not None:
                done.synchronize()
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
            self.z_hi = None
            self._lo_buffers = []
            self._work_buf = None
            self._closed = True

    def __enter__(self) -> ResidualPairStream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
