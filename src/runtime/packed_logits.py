"""Packed low-bit diffusion pair-logit storage, row-band writer, and 3-way pipelined session.

Model-independent Layer 3 runtime for Gate 54 / Gate 54b / Gate 56:
  - ``"int4"``: GPU-resident signed symmetric ``INT4 (1x32)`` bases for every block (4.5 bits/entry),
    zero host memory, zero PCIe traffic, and zero host synchronization (compatible with CUDA graphs).
  - ``"u2max-3d"``: GPU-resident peak-anchored ``u2_max (1x32)`` bases (3.0 bits/entry) paired with
    pageable host ``16x16`` 4-bit INT4 residual tiles. High-noise steps (``sigma > sigma_cut``) and
    step 0 run base-only with zero PCIe; low-noise steps select active 3D-contact tiles within
    ``r_cut`` and stream only those ``K`` tiles per block through exact-size double-buffered pinned
    :class:`~src.runtime.host_grid.HostTensor` slabs overlapped with GPU attention.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch
import torch.nn.functional as F

from src.kernels.constants import PACKED_BIAS_BLOCK_K, PACKED_BIAS_GROUP, PACKED_BIAS_TILE
from src.kernels.packed_bias_attention import (
    PackedBlockBias,
    PackedInt4Bias,
    PackedU2MaxBias,
    SparseResidualTiles,
    pack_int4_bias_rows,
    pack_u2max_and_residual_rows,
    padded_size,
)
from src.runtime.host_grid import HostTensor
from src.runtime.offload_events import get_recorder

__all__ = [
    "DEFAULT_CONTACT_RADIUS",
    "DEFAULT_SIGMA_CUT",
    "PACKED_LOGIT_FORMATS",
    "PackedLogitCache",
    "PackedLogitSession",
    "PackedLogitWriter",
    "build_sparse_tile_tables",
    "compute_3d_contact_tiles",
]

PACKED_LOGIT_FORMATS = ("int4", "u2max-3d")
DEFAULT_CONTACT_RADIUS = 12.0
DEFAULT_SIGMA_CUT = 16.0
_CDIST_ROW_STRIP = 1024  # multiple of PACKED_BIAS_TILE; bounds pairwise distance peak at <= 48 MiB at N=12288


def _cuda_device(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def compute_3d_contact_tiles(
    centroids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    r_cut: float = DEFAULT_CONTACT_RADIUS,
    tile: int = PACKED_BIAS_TILE,
) -> torch.Tensor:
    """Sorted 1D CPU ``int64`` linear indices of ``tile x tile`` tiles with any valid pair within ``r_cut``.

    Accepts ``centroids`` of shape ``(N, 3)`` or ``(S, N, 3)`` (taking the union of contacts across
    samples) and ``valid_mask`` of shape ``(N,)``. Strip-chunked along rows so peak memory stays small
    even at ``N >= 8192`` while remaining bit-identical to full pairwise ``torch.cdist``.
    """
    if centroids.ndim == 2 and centroids.shape[1] == 3:
        batched = centroids.unsqueeze(0)
    elif centroids.ndim == 3 and centroids.shape[2] == 3:
        batched = centroids
    else:
        raise ValueError(f"centroids must be (N, 3) or (S, N, 3), got {tuple(centroids.shape)}")
    n = batched.shape[1]
    if valid_mask.ndim != 1 or valid_mask.shape[0] != n:
        raise ValueError(f"valid_mask must have shape ({n},), got {tuple(valid_mask.shape)}")
    if tile <= 0 or r_cut <= 0.0:
        raise ValueError(f"tile and r_cut must be positive, got tile={tile}, r_cut={r_cut}")

    device = batched.device
    tv = valid_mask.to(device=device, dtype=torch.bool)
    if not bool(tv.any()):
        return torch.empty((0,), dtype=torch.long)

    nt = math.ceil(n / tile)
    pad_k = nt * tile - n
    strip = max(tile, (_CDIST_ROW_STRIP // tile) * tile)
    active_grid = torch.zeros((nt, nt), dtype=torch.bool, device=device)
    r_cut_f = float(r_cut)

    for s in range(batched.shape[0]):
        c_s = torch.where(tv[:, None], batched[s].float(), torch.zeros((1, 3), device=device, dtype=torch.float32))
        for r0 in range(0, n, strip):
            r1 = min(n, r0 + strip)
            n_rt = math.ceil((r1 - r0) / tile)
            pad_r = n_rt * tile - (r1 - r0)
            dist = torch.cdist(c_s[r0:r1], c_s)
            v_strip = tv[r0:r1, None] & tv[None, :]
            dist = dist.masked_fill(~v_strip, float("inf"))
            if pad_k or pad_r:
                dist = F.pad(dist, (0, pad_k, 0, pad_r), value=float("inf"))
            tile_min = dist.reshape(n_rt, tile, nt, tile).amin(dim=(1, 3))
            ti0 = r0 // tile
            active_grid[ti0 : ti0 + n_rt] |= tile_min < r_cut_f

    return torch.nonzero(active_grid.reshape(-1), as_tuple=False).squeeze(-1).to(device="cpu", dtype=torch.long)


def build_sparse_tile_tables(
    active_ids: torch.Tensor,
    *,
    nt: int,
    tile: int = PACKED_BIAS_TILE,
    block_size: int = PACKED_BIAS_BLOCK_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CPU ``slot_map [NT, NT] int32`` and ``blk_has_res [ceil(NT/4), ceil(NT/4)] uint8``."""
    if nt <= 0 or tile <= 0 or block_size <= 0 or block_size % tile != 0:
        raise ValueError(f"invalid table geometry: nt={nt}, tile={tile}, block_size={block_size}")
    idx = active_ids.to(device="cpu", dtype=torch.long).reshape(-1)
    k = int(idx.numel())
    slot_flat = torch.full((nt * nt,), -1, dtype=torch.int32)
    if k > 0:
        slot_flat[idx] = torch.arange(k, dtype=torch.int32)
    slot_map = slot_flat.reshape(nt, nt).contiguous()

    sub = block_size // tile
    n_blk = math.ceil(nt / sub)
    nt_pad = n_blk * sub
    active_2d = slot_map >= 0
    if nt_pad > nt:
        active_2d = F.pad(active_2d, (0, nt_pad - nt, 0, nt_pad - nt), value=False)
    blk_has_res = active_2d.reshape(n_blk, sub, n_blk, sub).any(dim=(1, 3)).to(torch.uint8).contiguous()
    return slot_map, blk_has_res


class PackedLogitCache:
    """Packed pair-logit store for ``num_blocks`` transformer blocks.

    For ``fmt == "int4"``, holds GPU-resident :class:`PackedInt4Bias` bases only (zero host memory).
    For ``fmt == "u2max-3d"``, holds GPU-resident :class:`PackedU2MaxBias` bases plus pageable CPU
    ``16x16`` INT4 residual tiles (never pinning all blocks at once). :meth:`close` is idempotent and
    drops all GPU and host references cleanly.
    """

    def __init__(
        self,
        num_blocks: int,
        num_heads: int,
        n: int,
        fmt: str,
        device,
        bases: list[PackedInt4Bias | PackedU2MaxBias],
        *,
        host_res_codes: list[torch.Tensor] | None = None,
        host_res_scales: list[torch.Tensor] | None = None,
    ) -> None:
        if fmt not in PACKED_LOGIT_FORMATS:
            raise ValueError(f"fmt must be one of {PACKED_LOGIT_FORMATS}, got {fmt!r}")
        if len(bases) != num_blocks:
            raise ValueError(f"expected {num_blocks} packed bases, got {len(bases)}")
        if fmt == "u2max-3d":
            if host_res_codes is None or host_res_scales is None:
                raise ValueError("u2max-3d PackedLogitCache requires host_res_codes and host_res_scales")
            if len(host_res_codes) != num_blocks or len(host_res_scales) != num_blocks:
                raise ValueError("host residual lists must match num_blocks")
        elif host_res_codes is not None or host_res_scales is not None:
            raise ValueError("int4 PackedLogitCache takes no host residuals")

        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.n = int(n)
        self.nt = math.ceil(self.n / PACKED_BIAS_TILE)
        self.fmt = fmt
        self.device = _cuda_device(device)
        self.bases: list[PackedInt4Bias | PackedU2MaxBias] = list(bases)
        self.host_res_codes: list[torch.Tensor] | None = None if host_res_codes is None else list(host_res_codes)
        self.host_res_scales: list[torch.Tensor] | None = None if host_res_scales is None else list(host_res_scales)
        self._pinned: list[HostTensor] = []
        self._streams: list[torch.cuda.Stream] = []
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def gpu_nbytes(self) -> int:
        return sum(b.nbytes for b in self.bases)

    @property
    def host_nbytes(self) -> int:
        if self.host_res_codes is None or self.host_res_scales is None:
            return 0
        return sum(int(c.nbytes + s.nbytes) for c, s in zip(self.host_res_codes, self.host_res_scales, strict=True))

    def close(self) -> None:
        """Wait for any owned streams, unlock any owned pinned buffers, and release all references."""
        if self._closed:
            return
        for stream in self._streams:
            stream.synchronize()
        self._streams.clear()
        for host_buf in self._pinned:
            host_buf.close()
        self._pinned.clear()
        self.bases = []
        self.host_res_codes = None
        self.host_res_scales = None
        self._closed = True

    def __enter__(self) -> PackedLogitCache:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class PackedLogitWriter:
    """Row-band writer populating a :class:`PackedLogitCache` without materializing dense FP32 residuals.

    Mirrors :class:`~src.runtime.host_grid.SliceWriter`: allocates the packed base buffers up front and,
    for ``"u2max-3d"`` on CUDA, double-buffers band residual packing through two small GPU staging slabs
    and two exact-size pinned :class:`~src.runtime.host_grid.HostTensor` D2H staging buffers before
    storing into pageable host memory.
    """

    def __init__(
        self,
        num_blocks: int,
        num_heads: int,
        n: int,
        fmt: str,
        device,
        *,
        band_rows: int,
    ) -> None:
        if fmt not in PACKED_LOGIT_FORMATS:
            raise ValueError(f"fmt must be one of {PACKED_LOGIT_FORMATS}, got {fmt!r}")
        if num_blocks <= 0 or num_heads <= 0 or n <= 0 or band_rows <= 0:
            raise ValueError(
                f"num_blocks, num_heads, n and band_rows must be positive, got {(num_blocks, num_heads, n, band_rows)}"
            )
        if fmt == "u2max-3d" and band_rows < n and band_rows % PACKED_BIAS_TILE != 0:
            raise ValueError(
                f"u2max-3d writer needs band_rows to be a multiple of {PACKED_BIAS_TILE} (or >= n={n}), got {band_rows}"
            )
        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.n = int(n)
        self.fmt = fmt
        self.device = _cuda_device(device)
        self.band_rows = int(band_rows)
        self.n_pad = padded_size(self.n, PACKED_BIAS_GROUP)
        self.nt = math.ceil(self.n / PACKED_BIAS_TILE)
        self._written = [torch.zeros(self.n, dtype=torch.bool) for _ in range(self.num_blocks)]
        self._closed = False
        self._finished = False

        # Base GPU-resident tensors allocated once up front.
        if fmt == "int4":
            self._codes = [
                torch.zeros((self.num_heads, self.n_pad, self.n_pad // 2), dtype=torch.uint8, device=self.device)
                for _ in range(self.num_blocks)
            ]
            self._scale = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.float16,
                    device=self.device,
                )
                for _ in range(self.num_blocks)
            ]
            self._hi = self._step = None
            self._host_res_codes = self._host_res_scales = None
        else:
            self._codes = [
                torch.zeros((self.num_heads, self.n_pad, self.n_pad // 4), dtype=torch.uint8, device=self.device)
                for _ in range(self.num_blocks)
            ]
            self._hi = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for _ in range(self.num_blocks)
            ]
            self._step = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for _ in range(self.num_blocks)
            ]
            self._scale = None
            self._host_res_codes = [
                torch.empty(
                    (self.nt * self.nt, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                    dtype=torch.uint8,
                )
                for _ in range(self.num_blocks)
            ]
            self._host_res_scales = [
                torch.empty((self.nt * self.nt, self.num_heads, PACKED_BIAS_TILE), dtype=torch.float16)
                for _ in range(self.num_blocks)
            ]

        # Double-buffered GPU + exact-size pinned D2H staging for u2max-3d on CUDA.
        self._gpu_res_codes: list[torch.Tensor] = []
        self._gpu_res_scales: list[torch.Tensor] = []
        self._pin_res_codes: list[HostTensor] = []
        self._pin_res_scales: list[HostTensor] = []
        self._store_stream: torch.cuda.Stream | None = None
        self._d2h_done: list[torch.cuda.Event | None] = [None, None]
        self._pending: list[tuple[int, int, int, int] | None] = [None, None]
        self._next_slot = 0

        if fmt == "u2max-3d" and self.device.type == "cuda":
            max_row_tiles = math.ceil(min(self.band_rows, self.n) / PACKED_BIAS_TILE)
            self._max_band_tiles = max(1, max_row_tiles * self.nt)
            code_elems = self._max_band_tiles * self.num_heads * PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2)
            scale_elems = self._max_band_tiles * self.num_heads * PACKED_BIAS_TILE
            try:
                for _ in range(2):
                    self._pin_res_codes.append(HostTensor(code_elems, torch.uint8, pin=True))
                    self._pin_res_scales.append(HostTensor(scale_elems, torch.float16, pin=True))
                    gc = torch.empty(
                        (self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    gs = torch.empty(
                        (self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE),
                        dtype=torch.float16,
                        device=self.device,
                    )
                    self._gpu_res_codes.append(gc)
                    self._gpu_res_scales.append(gs)
                self._store_stream = self._pin_res_codes[0].stream("store", self.device)
                for gc, gs in zip(self._gpu_res_codes, self._gpu_res_scales, strict=True):
                    gc.record_stream(self._store_stream)
                    gs.record_stream(self._store_stream)
            except BaseException:
                self.close()
                raise
        else:
            self._max_band_tiles = 0

    def _flush_slot(self, slot: int) -> None:
        pending = self._pending[slot]
        if pending is None:
            return
        done = self._d2h_done[slot]
        if done is not None:
            done.synchronize()
            self._d2h_done[slot] = None
        blk_idx, t0, t1, n_tiles = pending
        pin_c = self._pin_res_codes[slot].data.view(
            self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2
        )
        pin_s = self._pin_res_scales[slot].data.view(self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE)
        assert self._host_res_codes is not None and self._host_res_scales is not None
        self._host_res_codes[blk_idx][t0:t1].copy_(pin_c[:n_tiles])
        self._host_res_scales[blk_idx][t0:t1].copy_(pin_s[:n_tiles])
        self._pending[slot] = None

    def write_band(
        self,
        block_idx: int,
        row_start: int,
        bias_rows: torch.Tensor,
        *,
        valid_k: torch.Tensor | None = None,
        backend: str = "torch",
    ) -> None:
        """Pack one row band ``bias_rows [H, R, N]`` of block ``block_idx`` starting at ``row_start``."""
        if self._closed or self._finished:
            raise RuntimeError("PackedLogitWriter is already finished or closed")
        if not 0 <= block_idx < self.num_blocks:
            raise ValueError(f"block_idx {block_idx} out of range [0, {self.num_blocks})")
        if bias_rows.ndim != 3 or bias_rows.shape[0] != self.num_heads or bias_rows.shape[2] != self.n:
            raise ValueError(
                f"bias_rows must be ({self.num_heads}, R, {self.n}), got {tuple(bias_rows.shape)}"
            )
        r = bias_rows.shape[1]
        row_stop = row_start + r
        if row_start < 0 or row_stop > self.n:
            raise ValueError(f"band [{row_start}, {row_stop}) outside [0, {self.n})")

        if self.fmt == "int4":
            assert self._scale is not None
            pack_int4_bias_rows(
                bias_rows,
                self._codes[block_idx],
                self._scale[block_idx],
                row_start,
                valid_k=valid_k,
                backend=backend,
            )
            self._written[block_idx][row_start:row_stop] = True
            return

        assert self._hi is not None and self._step is not None
        assert self._host_res_codes is not None and self._host_res_scales is not None
        if row_start % PACKED_BIAS_TILE != 0:
            raise ValueError(f"u2max-3d row_start must be a multiple of {PACKED_BIAS_TILE}, got {row_start}")
        if row_stop % PACKED_BIAS_TILE != 0 and row_stop != self.n:
            raise ValueError(
                f"u2max-3d row_stop ({row_stop}) must be a multiple of {PACKED_BIAS_TILE} or equal to N ({self.n})"
            )
        ti0 = row_start // PACKED_BIAS_TILE
        n_row_tiles = math.ceil(r / PACKED_BIAS_TILE)
        n_tiles = n_row_tiles * self.nt
        t0 = ti0 * self.nt
        t1 = t0 + n_tiles

        if self.device.type != "cuda":
            pack_u2max_and_residual_rows(
                bias_rows,
                self._codes[block_idx],
                self._hi[block_idx],
                self._step[block_idx],
                self._host_res_codes[block_idx][t0:t1],
                self._host_res_scales[block_idx][t0:t1],
                row_start,
                valid_k=valid_k,
                backend=backend,
            )
            self._written[block_idx][row_start:row_stop] = True
            return

        if n_tiles > self._max_band_tiles:
            raise ValueError(f"band tiles {n_tiles} exceed writer staging capacity {self._max_band_tiles}")
        slot = self._next_slot & 1
        self._next_slot += 1
        self._flush_slot(slot)

        current = torch.cuda.current_stream(self.device)
        assert self._store_stream is not None
        gpu_c = self._gpu_res_codes[slot][:n_tiles]
        gpu_s = self._gpu_res_scales[slot][:n_tiles]
        pack_u2max_and_residual_rows(
            bias_rows,
            self._codes[block_idx],
            self._hi[block_idx],
            self._step[block_idx],
            gpu_c,
            gpu_s,
            row_start,
            valid_k=valid_k,
            backend=backend,
        )
        pin_c = self._pin_res_codes[slot].data.view(
            self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2
        )[:n_tiles]
        pin_s = self._pin_res_scales[slot].data.view(self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE)[:n_tiles]

        self._store_stream.wait_stream(current)
        recorder = get_recorder()
        if recorder is not None and _capturing():
            recorder = None
        with torch.cuda.device(self.device), torch.cuda.stream(self._store_stream):
            if recorder is not None:
                start_ev = recorder.event(self._store_stream)
            pin_c.copy_(gpu_c, non_blocking=True)
            pin_s.copy_(gpu_s, non_blocking=True)
            done = torch.cuda.Event()
            done.record(self._store_stream)
            if recorder is not None:
                recorder.copy(
                    "store",
                    start_ev,
                    recorder.event(self._store_stream),
                    int(gpu_c.nbytes + gpu_s.nbytes),
                    item="slice",
                )
        self._d2h_done[slot] = done
        self._pending[slot] = (block_idx, t0, t1, n_tiles)
        self._written[block_idx][row_start:row_stop] = True

    def _release_staging(self) -> None:
        if self._store_stream is not None:
            self._store_stream.synchronize()
            self._store_stream = None
        for buf in self._pin_res_codes:
            buf.close()
        for buf in self._pin_res_scales:
            buf.close()
        self._pin_res_codes.clear()
        self._pin_res_scales.clear()
        self._gpu_res_codes.clear()
        self._gpu_res_scales.clear()
        self._d2h_done = [None, None]
        self._pending = [None, None]

    def finish(self) -> PackedLogitCache:
        """Finalize pending copies, verify every row of every block was written, and return :class:`PackedLogitCache`."""
        if self._closed or self._finished:
            raise RuntimeError("PackedLogitWriter is already finished or closed")
        try:
            for slot in (0, 1):
                self._flush_slot(slot)
            self._release_staging()
            for blk_idx, mask in enumerate(self._written):
                if not bool(mask.all()):
                    missing = int((~mask).sum().item())
                    raise ValueError(f"block {blk_idx} is incomplete: {missing} of {self.n} rows were not written")
            if self.fmt == "int4":
                assert self._scale is not None
                bases: list[PackedInt4Bias | PackedU2MaxBias] = [
                    PackedInt4Bias(codes=c, scale=s, n=self.n)
                    for c, s in zip(self._codes, self._scale, strict=True)
                ]
                cache = PackedLogitCache(self.num_blocks, self.num_heads, self.n, self.fmt, self.device, bases)
            else:
                assert self._hi is not None and self._step is not None
                bases = [
                    PackedU2MaxBias(codes=c, hi=h, step=st, n=self.n)
                    for c, h, st in zip(self._codes, self._hi, self._step, strict=True)
                ]
                cache = PackedLogitCache(
                    self.num_blocks,
                    self.num_heads,
                    self.n,
                    self.fmt,
                    self.device,
                    bases,
                    host_res_codes=self._host_res_codes,
                    host_res_scales=self._host_res_scales,
                )
        except BaseException:
            self.close()
            raise
        self._finished = True
        self._codes = []
        self._scale = self._hi = self._step = None
        self._host_res_codes = self._host_res_scales = None
        return cache

    def close(self) -> None:
        """Abort or release temporary staging and any unreturned buffers. Idempotent."""
        if self._closed:
            return
        self._release_staging()
        self._codes = []
        self._scale = self._hi = self._step = None
        self._host_res_codes = self._host_res_scales = None
        self._closed = True

    def __enter__(self) -> PackedLogitWriter:
        return self

    def __exit__(self, *exc) -> None:
        if not self._finished:
            self.close()


class PackedLogitSession:
    """Per-sampling-run session streaming :class:`PackedBlockBias` objects per block from :class:`PackedLogitCache`.

    For ``"int4"``, yields fixed GPU-resident :class:`PackedBlockBias` objects with zero host work or
    stream synchronization (compatible with CUDA graph capture).
    For ``"u2max-3d"``, tracks per-sample prior centroids, skips residuals for ``sigma > sigma_cut`` or
    step 0, and on CUDA overlaps CPU ``index_select`` into exact-size double-buffered pinned
    :class:`~src.runtime.host_grid.HostTensor` slabs with async H2D copies and GPU attention.
    """

    def __init__(
        self,
        cache: PackedLogitCache,
        *,
        r_cut: float = DEFAULT_CONTACT_RADIUS,
        sigma_cut: float = DEFAULT_SIGMA_CUT,
        tile: int = PACKED_BIAS_TILE,
    ) -> None:
        if cache.closed:
            raise RuntimeError("cannot open PackedLogitSession on a closed PackedLogitCache")
        if r_cut <= 0.0:
            raise ValueError(f"r_cut must be positive, got {r_cut}")
        if tile != PACKED_BIAS_TILE:
            raise ValueError(f"tile must be {PACKED_BIAS_TILE}, got {tile}")
        self.cache = cache
        self.r_cut = float(r_cut)
        self.sigma_cut = float(sigma_cut)
        self.tile = int(tile)
        self._closed = False
        self._prev_centroids: dict[int, torch.Tensor] = {}
        self._valid_mask: torch.Tensor | None = None

        # Static block wrappers for int4 (zero dynamic state, safe under CUDA graph capture).
        self._int4_blocks: tuple[PackedBlockBias, ...] = (
            tuple(PackedBlockBias(base, None) for base in cache.bases) if cache.fmt == "int4" else ()
        )

        # Lazy CUDA staging resources for u2max-3d (allocated only when a low-sigma step actually needs them).
        self._load_stream: torch.cuda.Stream | None = None
        self._pin_slot: HostTensor | None = None
        self._pin_blk: HostTensor | None = None
        self._gpu_slot: torch.Tensor | None = None
        self._gpu_blk: torch.Tensor | None = None
        self._tables_done: torch.cuda.Event | None = None

        self._slab_cap = 0
        self._pin_codes: list[HostTensor] = []
        self._pin_scales: list[HostTensor] = []
        self._gpu_codes: list[torch.Tensor] = []
        self._gpu_scales: list[torch.Tensor] = []
        self._pin_free: list[torch.cuda.Event | None] = [None, None]

    @property
    def closed(self) -> bool:
        return self._closed

    def update_centroids(self, centroids: torch.Tensor, valid_mask: torch.Tensor, *, slot: int = 0) -> None:
        """Record denoised 3D token centroids ``(N, 3)`` or ``(S, N, 3)`` for the next step's contact selection."""
        if self._closed:
            raise RuntimeError("PackedLogitSession is closed")
        if centroids.ndim not in (2, 3) or centroids.shape[-1] != 3 or centroids.shape[-2] != self.cache.n:
            raise ValueError(
                f"centroids must have shape ({self.cache.n}, 3) or (S, {self.cache.n}, 3), got {tuple(centroids.shape)}"
            )
        if valid_mask.ndim != 1 or valid_mask.shape[0] != self.cache.n:
            raise ValueError(f"valid_mask must have shape ({self.cache.n},), got {tuple(valid_mask.shape)}")
        self._prev_centroids[slot] = centroids.detach()
        self._valid_mask = valid_mask.detach().to(dtype=torch.bool)

    def active_tiles_for_step(
        self,
        sigma: float | torch.Tensor,
        *,
        slot: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return ``(active_ids, slot_map_cpu, blk_has_res_cpu)`` on low-noise steps with prior centroids, else None."""
        if self._closed:
            raise RuntimeError("PackedLogitSession is closed")
        if self.cache.fmt != "u2max-3d":
            return None
        sigma_val = float(sigma.item()) if isinstance(sigma, torch.Tensor) else float(sigma)
        if sigma_val > self.sigma_cut or slot not in self._prev_centroids or self._valid_mask is None:
            return None
        active_ids = compute_3d_contact_tiles(
            self._prev_centroids[slot], self._valid_mask, r_cut=self.r_cut, tile=self.tile
        )
        slot_cpu, blk_cpu = build_sparse_tile_tables(active_ids, nt=self.cache.nt, tile=self.tile)
        return active_ids, slot_cpu, blk_cpu

    def _ensure_cuda_tables(self) -> None:
        if self._pin_slot is not None:
            return
        nt = self.cache.nt
        n_blk = math.ceil(nt / (PACKED_BIAS_BLOCK_K // PACKED_BIAS_TILE))
        dev = self.cache.device
        self._pin_slot = HostTensor(nt * nt, torch.int32, pin=True)
        self._pin_blk = HostTensor(n_blk * n_blk, torch.uint8, pin=True)
        self._load_stream = self._pin_slot.stream("load", dev)
        self._gpu_slot = torch.empty((nt, nt), dtype=torch.int32, device=dev)
        self._gpu_blk = torch.empty((n_blk, n_blk), dtype=torch.uint8, device=dev)
        self._gpu_slot.record_stream(self._load_stream)
        self._gpu_blk.record_stream(self._load_stream)

    def _ensure_cuda_slabs(self, k_need: int) -> None:
        k_alloc = max(k_need, 1)
        if self._slab_cap >= k_alloc:
            return
        # Synchronize before replacing existing pinned slabs so no in-flight H2D reads freed pages.
        if self._load_stream is not None:
            self._load_stream.synchronize()
        if self._gpu_codes:
            torch.cuda.current_stream(self.cache.device).synchronize()
        for buf in self._pin_codes:
            buf.close()
        for buf in self._pin_scales:
            buf.close()
        self._pin_codes.clear()
        self._pin_scales.clear()
        self._gpu_codes.clear()
        self._gpu_scales.clear()
        self._pin_free = [None, None]
        self._slab_cap = 0

        max_tiles = self.cache.nt * self.cache.nt
        new_cap = min(max_tiles, max(k_alloc, int(k_alloc * 1.25) + 32))
        h = self.cache.num_heads
        dev = self.cache.device
        code_elems = new_cap * h * PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2)
        scale_elems = new_cap * h * PACKED_BIAS_TILE
        assert self._load_stream is not None
        for _ in range(2):
            self._pin_codes.append(HostTensor(code_elems, torch.uint8, pin=True))
            self._pin_scales.append(HostTensor(scale_elems, torch.float16, pin=True))
            gc = torch.empty((new_cap, h, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), dtype=torch.uint8, device=dev)
            gs = torch.empty((new_cap, h, PACKED_BIAS_TILE), dtype=torch.float16, device=dev)
            gc.record_stream(self._load_stream)
            gs.record_stream(self._load_stream)
            self._gpu_codes.append(gc)
            self._gpu_scales.append(gs)
        self._slab_cap = new_cap

    def blocks_for_step(self, sigma: float | torch.Tensor, *, slot: int = 0) -> Iterator[PackedBlockBias]:
        """Return an iterator yielding one :class:`PackedBlockBias` per transformer block for this step."""
        if self._closed:
            raise RuntimeError("PackedLogitSession is closed")
        if self.cache.closed:
            raise RuntimeError("PackedLogitCache is closed")
        if self.cache.fmt == "int4":
            return iter(self._int4_blocks)
        return self._iter_u2max_blocks(sigma, slot=slot)

    def _iter_u2max_blocks(self, sigma: float | torch.Tensor, *, slot: int = 0) -> Iterator[PackedBlockBias]:
        tables = self.active_tiles_for_step(sigma, slot=slot)
        if tables is None:
            for base in self.cache.bases:
                yield PackedBlockBias(base, None)
            return

        active_ids, slot_cpu, blk_cpu = tables
        k_act = int(active_ids.numel())
        if k_act == 0:
            for base in self.cache.bases:
                yield PackedBlockBias(base, None)
            return

        assert self.cache.host_res_codes is not None and self.cache.host_res_scales is not None
        if self.cache.device.type != "cuda":
            for blk_idx, base in enumerate(self.cache.bases):
                codes_slab = self.cache.host_res_codes[blk_idx].index_select(0, active_ids).contiguous()
                scales_slab = self.cache.host_res_scales[blk_idx].index_select(0, active_ids).contiguous()
                sp = SparseResidualTiles(
                    codes=codes_slab,
                    scales=scales_slab,
                    slot_map=slot_cpu,
                    blk_has_res=blk_cpu,
                    k_active=k_act,
                    nt=self.cache.nt,
                )
                yield PackedBlockBias(base, sp)
            return

        # CUDA 3-way pipeline: CPU index_select -> pinned HostTensor -> async H2D -> GPU attention.
        self._ensure_cuda_tables()
        self._ensure_cuda_slabs(k_act)
        assert self._load_stream is not None
        assert self._pin_slot is not None and self._pin_blk is not None
        assert self._gpu_slot is not None and self._gpu_blk is not None

        dev = self.cache.device
        h = self.cache.num_heads
        nt = self.cache.nt
        n_blk = blk_cpu.shape[0]
        compute_stream = torch.cuda.current_stream(dev)
        load_stream = self._load_stream
        recorder = get_recorder()
        if recorder is not None and _capturing():
            recorder = None

        if self._tables_done is not None:
            self._tables_done.synchronize()
        pin_slot_view = self._pin_slot.data.view(nt, nt)
        pin_blk_view = self._pin_blk.data.view(n_blk, n_blk)
        pin_slot_view.copy_(slot_cpu)
        pin_blk_view.copy_(blk_cpu)

        step_start = torch.cuda.Event()
        step_start.record(compute_stream)
        with torch.cuda.device(dev), torch.cuda.stream(load_stream):
            load_stream.wait_event(step_start)
            if recorder is not None:
                t_start = recorder.event(load_stream)
            self._gpu_slot.copy_(pin_slot_view, non_blocking=True)
            self._gpu_blk.copy_(pin_blk_view, non_blocking=True)
            tbl_done = torch.cuda.Event()
            tbl_done.record(load_stream)
            if recorder is not None:
                recorder.copy(
                    "load",
                    t_start,
                    recorder.event(load_stream),
                    int(self._gpu_slot.nbytes + self._gpu_blk.nbytes),
                    item="slice",
                )
        self._tables_done = tbl_done

        gpu_free: list[torch.cuda.Event] = [step_start, step_start]
        copy_done: list[torch.cuda.Event | None] = [None, None]
        host_codes = self.cache.host_res_codes
        host_scales = self.cache.host_res_scales

        def _stage(blk_i: int, buf_slot: int) -> None:
            prev_pin = self._pin_free[buf_slot]
            if prev_pin is not None:
                prev_pin.synchronize()
            pin_c = self._pin_codes[buf_slot].data.view(
                self._slab_cap, h, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2
            )[:k_act]
            pin_s = self._pin_scales[buf_slot].data.view(self._slab_cap, h, PACKED_BIAS_TILE)[:k_act]
            torch.index_select(host_codes[blk_i], 0, active_ids, out=pin_c)
            torch.index_select(host_scales[blk_i], 0, active_ids, out=pin_s)
            with torch.cuda.device(dev), torch.cuda.stream(load_stream):
                load_stream.wait_event(gpu_free[buf_slot])
                if recorder is not None:
                    c_start = recorder.event(load_stream)
                self._gpu_codes[buf_slot][:k_act].copy_(pin_c, non_blocking=True)
                self._gpu_scales[buf_slot][:k_act].copy_(pin_s, non_blocking=True)
                done = torch.cuda.Event()
                done.record(load_stream)
                if recorder is not None:
                    recorder.copy(
                        "load",
                        c_start,
                        recorder.event(load_stream),
                        int(pin_c.nbytes + pin_s.nbytes),
                        item="slice",
                    )
            self._pin_free[buf_slot] = done
            copy_done[buf_slot] = done

        num_blocks = len(self.cache.bases)
        try:
            _stage(0, 0)
            for blk_idx, base in enumerate(self.cache.bases):
                cur = blk_idx & 1
                nxt = cur ^ 1
                assert copy_done[cur] is not None
                compute_stream.wait_event(copy_done[cur])
                sp_gpu = SparseResidualTiles(
                    codes=self._gpu_codes[cur][:k_act],
                    scales=self._gpu_scales[cur][:k_act],
                    slot_map=self._gpu_slot,
                    blk_has_res=self._gpu_blk,
                    k_active=k_act,
                    nt=nt,
                )
                yield PackedBlockBias(base, sp_gpu)
                used = torch.cuda.Event()
                used.record(compute_stream)
                gpu_free[cur] = used
                if blk_idx + 1 < num_blocks:
                    _stage(blk_idx + 1, nxt)
        finally:
            compute_stream.wait_stream(load_stream)

    def close(self) -> None:
        """Synchronize streams, unlock and close all owned pinned staging slabs, and drop GPU buffers."""
        if self._closed:
            return
        if self._load_stream is not None:
            self._load_stream.synchronize()
            torch.cuda.current_stream(self.cache.device).synchronize()
            self._load_stream = None
        for buf in self._pin_codes:
            buf.close()
        for buf in self._pin_scales:
            buf.close()
        if self._pin_slot is not None:
            self._pin_slot.close()
            self._pin_slot = None
        if self._pin_blk is not None:
            self._pin_blk.close()
            self._pin_blk = None
        self._pin_codes.clear()
        self._pin_scales.clear()
        self._gpu_codes.clear()
        self._gpu_scales.clear()
        self._gpu_slot = None
        self._gpu_blk = None
        self._tables_done = None
        self._pin_free = [None, None]
        self._slab_cap = 0
        self._prev_centroids.clear()
        self._valid_mask = None
        self._int4_blocks = ()
        self._closed = True

    def __enter__(self) -> PackedLogitSession:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
