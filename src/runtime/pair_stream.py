"""Pair operations on a pair grid in host memory: one round trip of the grid per operation.

A :class:`PairStream` holds a :class:`~.host_grid.HostGrid`, the device that computes and the rows of a band.
Each operation of this module does what its counterpart of ``src.ops`` does to a pair grid on the
GPU, with the grid in host memory instead:

1. A read-only pass copies the grid in, one band of rows at a time, and builds the operation's whole-grid
   tensor on the device: operand ``b`` of triangle multiplication, the ``[H, N, N]`` bias of triangle
   attention, or the ``[H, N, N]`` pair logits. The bands are rows of the untransposed grid, as the in-place
   operation builds these tensors from the grid before its first update.
2. An update pass copies each band of rows, or of columns, in, adds the band's update into it on the device
   and copies it back. A :class:`~.host_grid.BandRing` loads the next band and stores the last one on two
   copy streams while the current band computes.

Why the values stay the same. A band's update reads only its own band and the whole-grid tensors built
before the first update, the rule that makes the in-place order of ``src.ops`` exact. A copy changes
no value. The update pass runs the bands of the in-place operation, in its order, with its kernel calls, so
each band gets the values of the in-place band. On the GPU a band is a contiguous tensor of the band view's
shape, and only its strides differ: ``[R, N, C]`` rows have the strides of the grid's rows, and ``[N, R, C]``
columns have an outer stride of ``R * C`` instead of ``N * C``. The Triton kernels address rows by strides, and
Triton compiles one kernel variant for every stride that is a multiple of 16, so each band runs the in-place
variant when ``C`` is a multiple of 16. The read-only pass runs the in-place kernel on fewer rows. Each
Triton kernel computes each token pair on its own row of its program, with sums of a fixed order, so a row gets
the same values in any launch whose integer arguments Triton specializes alike: with ``N`` and every band a
multiple of 16. The GPU tests check both claims bit for bit (``tests/core/models/af3/test_trunk_offload.py``).

The tile schedule of triangle multiplication (:func:`triangle_multiplication` with ``slabs``) keeps operand ``b`` in
page-locked host memory instead of on the device. It stores ``b`` slab by slab, then for each half of the axis of
operand ``a`` it holds that half's ``a`` on the device and updates the grid in tiles, the half by one slab, each loaded
beside its slab of ``b``. A tile reads only its own pairs, the held ``a`` and ``b``, each built before the tile's first
update, so the in-place values stay those of the bands. Each tile runs the band's kernel calls through the band's
transposes (``TriangleMultiplicationStages.tile``), so with ``N``, each half and each slab a multiple of 16 it gets the
band's bits.

The PyTorch backend is the verification path. Its in-place triangle multiplication, transition, bias and
logits compute on the whole grid at once (``kernels/triangle_multiplication.py``, ``kernels/fused_transition.py``,
``kernels/fused_linear.py``), and a CPU matrix product of other rows can round differently. So on this
backend those operations gather the whole grid on the device and run the in-place operation or kernel on it.
Its updates of triangle attention and of the outer product mean run in bands, as in place. It saves no memory,
and it keeps the in-place bits.
"""

from __future__ import annotations

import math
from collections.abc import Iterator

import torch

from src.kernels.constants import TRITON_DIVISIBILITY
from src.kernels.triangle_multiplication import TriangleMultiplicationStages
from src.ops import msa as msa_ops
from src.ops import transition as transition_ops
from src.ops import triangle as triangle_ops
from src.ops.attention import PairBiasAttentionBands, project_pair_logits
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH, GIB, STAGING_BUFFERS, TILE_HALVES
from src.runtime.host_grid import (
    BandRing,
    BlockRing,
    HostGrid,
    HostSlabs,
    band_bounds,
    lockstep,
    read_slabs,
    ring_buffers,
)
from src.runtime.offload_events import get_recorder
from src.runtime.resfold import BandStream

__all__ = ["PairLogits", "PairStream", "TriangleBias", "TriangleOperand", "WholeFromBands", "feed", "msa_attention",
           "outer_product_mean", "pair_bias_attention", "pair_logits", "tile_halves", "transition",
           "triangle_attention", "triangle_multiplication"]


class PairStream(BandStream):
    """A pair grid in host memory, moved through ``device`` in bands of ``band_rows`` rows.

    On a CUDA device each pass is a :class:`~.host_grid.BandRing` that loads ``prefetch_depth`` bands ahead, one
    by default. Every ring of the stream takes the same buffers, three at a depth of one band, one more for each
    further band, and one at a depth of 0, which turns the prefetch off (:func:`~.host_grid.ring_buffers`). They are made on first use and grown when a pass takes wider
    bands, so the passes of a whole stack allocate no band memory. Only one pass of a stream may run at a time: the passes share the buffers. On
    the CPU each band is a plain copy into a new tensor, with the geometry of the GPU copies. The loop body
    of every pass must run to the end of the loop, or the last band of an update is not stored.

    :meth:`blocks` moves a list of blocks of rows and columns instead of bands, on the same buffers.

    ``slabs``, an open :class:`~.host_grid.HostSlabs` of the grid's tokens, channels and dtype, holds operand ``b`` of
    each triangle multiplication of a stack on the stream in the tile schedule (``stacks.host.triangle_multiplication``,
    :func:`triangle_multiplication`). Without it every triangle multiplication runs its bands.

    The stream owns no host memory: the caller opens and closes the grid and the slabs.
    """

    def __init__(self, grid: HostGrid, device, band_rows: int, *, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
                 slabs: HostSlabs | None = None):
        if band_rows < 1:
            raise ValueError(f"band_rows must be positive, got {band_rows}")
        if slabs is not None and ((slabs.n, slabs.channels, slabs.dtype) != (grid.n, grid.channels, grid.dtype)
                                  or slabs.closed):
            raise ValueError(f"the slabs must be open and hold {grid.n} tokens of {grid.channels} {grid.dtype} "
                             f"channels, got {slabs.n} tokens of {slabs.channels} {slabs.dtype} channels, "
                             f"closed={slabs.closed}")
        self._count = ring_buffers(prefetch_depth=prefetch_depth)  # an update ring's, which a read-only ring covers
        self.prefetch_depth = prefetch_depth
        device = torch.device(device)
        if device.type == "cuda" and device.index is None:
            device = torch.device("cuda", torch.cuda.current_device())
        self.grid, self.device, self.band_rows, self.slabs = grid, device, band_rows, slabs
        self._buffers: list[torch.Tensor] = []
        self._active = False

    @property
    def n(self) -> int:
        return self.grid.n

    @property
    def channels(self) -> int:
        return self.grid.channels

    @property
    def dtype(self) -> torch.dtype:
        return self.grid.dtype

    def copy_stream(self, kind: str):
        """Return the asynchronous CUDA copy stream for ``'load'`` or ``'store'`` transfers."""
        return self.grid.stream(kind, self.device)

    def _pool(self, band_rows: int) -> list[torch.Tensor]:
        return self._values(min(band_rows, self.n) * self.n * self.channels)

    def _values(self, numel: int) -> list[torch.Tensor]:
        """The stream's buffers, grown to ``numel`` values each."""
        if not self._buffers or self._buffers[0].numel() < numel:
            self._buffers = []  # the old buffers go back to the allocator after the last ring's copies
            self._buffers = [torch.empty(numel, dtype=self.dtype, device=self.device)
                             for _ in range(self._count)]
        return self._buffers

    def bands(self, axis: str = "rows", band_rows: int | None = None, *, load: bool = True,
              write_back: bool = True) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Every band of ``axis``, ``(start, stop, band)``, in the grid's order: loaded unless ``load=False``,
        and stored after the loop body unless ``write_back=False``. ``band_rows`` defaults to the stream's."""
        band_rows = self.band_rows if band_rows is None else band_rows
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        self._active = True
        try:
            if self.device.type == "cuda":
                yield from BandRing(self.grid, axis, band_rows, self.device, write_back=write_back, load=load,
                                    buffers=self._pool(band_rows), prefetch_depth=self.prefetch_depth)
                return
            if self.device.type != "cpu":
                raise ValueError(f"a pair stream moves bands to the CPU or to a CUDA device, not {self.device}")
            for start, stop in band_bounds(self.n, band_rows):
                band = torch.empty(self.grid.band_shape(axis, start, stop), dtype=self.dtype)
                if load:
                    self.grid.load(axis, start, stop, band)
                yield start, stop, band
                if write_back:
                    self.grid.store(axis, start, stop, band)
        finally:
            self._active = False

    def blocks(self, blocks, *, load: bool = True, write_back: bool = True) -> Iterator[tuple]:
        """Every block of ``blocks``, ``(r0, r1, c0, c1)`` each, in order, as ``(r0, r1, c0, c1, block)`` with a
        ``[r1 - r0, c1 - c0, C]`` block: loaded unless ``load=False``, and stored after the loop body unless
        ``write_back=False``. On a GPU it is a :class:`~.host_grid.BlockRing` on the stream's buffers, which grow to the
        largest block. On the CPU each block is a plain copy into a new tensor, with the geometry of the GPU copies."""
        blocks = [tuple(block) for block in blocks]
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        self._active = True
        try:
            if self.device.type == "cuda":
                numel = max(math.prod(self.grid.block_shape(*block)) for block in blocks)
                yield from BlockRing(self.grid, blocks, self.device, write_back=write_back, load=load,
                                     buffers=self._values(numel), prefetch_depth=self.prefetch_depth)
                return
            if self.device.type != "cpu":
                raise ValueError(f"a pair stream moves blocks to the CPU or to a CUDA device, not {self.device}")
            for block in blocks:
                tensor = torch.empty(self.grid.block_shape(*block), dtype=self.dtype)
                if load:
                    self.grid.load_block(*block, tensor)
                yield (*block, tensor)
                if write_back:
                    self.grid.store_block(*block, tensor)
        finally:
            self._active = False

    def read(self, band_rows: int | None = None):
        """Every band of rows, for reading only."""
        return self.bands("rows", band_rows, write_back=False)

    def update(self, axis: str = "rows", band_rows: int | None = None):
        """Every band of ``axis``, loaded, updated in place by the loop body and stored."""
        return self.bands(axis, band_rows)

    def write(self, band_rows: int | None = None):
        """Every band of rows, not loaded: the loop body writes the whole band, and the pass stores it."""
        return self.bands("rows", band_rows, load=False)

    def whole(self) -> torch.Tensor:
        """The whole grid as one new tensor on the device, for the PyTorch backend."""
        out = torch.empty((self.n, self.n, self.channels), dtype=self.dtype, device=self.device)
        for start, stop, band in self.read():
            out[start:stop].copy_(band)
        return out

    def write_whole(self, values: torch.Tensor) -> None:
        """Store a whole ``[N, N, C]`` tensor on the device into the grid, band by band."""
        for start, stop, band in self.write():
            band.copy_(values[start:stop])


def _in_place_on_whole(stream: BandStream, operation, after_band=None) -> BandStream:
    """Run an in-place ``operation(act)`` of ``src.ops`` on the whole grid gathered on the device, and
    store the result band by band: the PyTorch backend of an operation that computes on the whole grid at once.
    ``after_band`` sees each stored band of rows, as after an update pass."""
    act = stream.whole()
    operation(act)
    for start, stop, band in stream.write():
        band.copy_(act[start:stop])
        if after_band is not None:
            after_band(start, stop, band, "rows")
    return stream


def triangle_multiplication(stream: PairStream, pair_mask, w: TriangleMultiplicationWeights, *, outgoing: bool,
                            band_rows: int | None, contraction: str, backend: str, fast_variance: bool,
                            operand=None, after_band=None, slabs: HostSlabs | None = None,
                            tile_a_budget_gib: float | None = None):
    """``act += TriangleMultiplication(act)`` (``ops.triangle.triangle_multiplication``) on a grid in host memory.

    The read-only pass builds operand ``b`` for the whole grid from bands of the stream's rows. The update
    pass then runs the in-place bands of ``band_rows`` rows (outgoing) or columns (incoming), ``None`` for one
    band. ``operand`` is ``b`` built already, ``[C, N, N]``, by an earlier pass (:class:`TriangleOperand`), and
    then no read-only pass runs. ``after_band(start, stop, band, axis)`` sees each band after its update and
    before its store. The PyTorch backend computes its operand from the whole grid and ignores ``operand``.
    ``fast_variance`` is that of ``ops.triangle.triangle_multiplication``.

    ``slabs``, a :class:`~.host_grid.HostSlabs` of the grid's size and dtype, runs the tile schedule instead
    (:func:`_tiles`), with chain none: it keeps ``b`` in ``slabs`` and needs no whole ``b`` on the device. It takes the
    Triton contraction only, and no ``operand`` and no ``after_band``, as a chained round trip builds a whole tensor on
    the device. ``band_rows`` is then ``None`` or the slabs' tokens. On the PyTorch backend it computes on the whole grid,
    as the bands do. ``tile_a_budget_gib`` splits the held operand ``a`` into enough aligned parts so ``a`` fits
    within the given GiB budget.
    """
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if contraction not in ("cublas", "triton"):
        raise ValueError("contraction must be 'cublas' or 'triton'")
    if band_rows is not None and band_rows < 1:
        raise ValueError("band_rows must be positive")
    if tile_a_budget_gib is not None and (
        isinstance(tile_a_budget_gib, bool)
        or not math.isfinite(float(tile_a_budget_gib))
        or float(tile_a_budget_gib) <= 0.0
    ):
        raise ValueError(f"tile_a_budget_gib must be finite and positive, got {tile_a_budget_gib!r}")
    tile_parts = TILE_HALVES
    if slabs is not None:
        _check_tiles(stream, slabs, band_rows=band_rows, contraction=contraction, operand=operand,
                     after_band=after_band)
        if tile_a_budget_gib is not None:
            elem_bytes = torch.empty(0, dtype=stream.dtype).element_size()
            total_a_bytes = stream.n * stream.n * stream.channels * elem_bytes
            tile_parts = max(TILE_HALVES, math.ceil(total_a_bytes / (float(tile_a_budget_gib) * GIB)))
    n, c = stream.n, stream.channels
    if backend == "torch":
        return _in_place_on_whole(stream, lambda act: triangle_ops.triangle_multiplication(
            act, pair_mask, w, outgoing=outgoing, band_rows=band_rows, contraction=contraction, backend=backend,
            fast_variance=fast_variance), after_band)
    if backend not in ("triton", "cute"):
        raise ValueError("backend must be 'torch', 'triton', or 'cute'")
    if contraction == "triton" and band_rows is not None and band_rows % TRITON_DIVISIBILITY:
        raise ValueError(f"with the Triton/CuTe contraction, band_rows must be a multiple of "
                         f"{TRITON_DIVISIBILITY}")
    stages = _stages(stream, w, contraction, fast_variance, backend)
    mask = pair_mask.to(stream.dtype)
    if slabs is not None:
        return _tiles(stream, mask, slabs, stages, outgoing=outgoing, tile_parts=tile_parts)
    b = operand
    if b is None:
        b = stages.new_operand(n, stream.device)
        if b.is_contiguous():
            for start, stop, band in stream.read():
                stages.operand(band, mask[start:stop], out=b.view(c, n * n)[:, start * n:stop * n])
            b = b.view(c, n, n)
        else:
            for start, stop, band in stream.read():
                share = stages.operand(band, mask[start:stop])
                b[:, start:stop, :].copy_(share.view(c, stop - start, n))
                del share
    elif tuple(b.shape) != (c, n, n):
        raise ValueError(f"the operand must be [{c}, {n}, {n}], got {tuple(b.shape)}")
    axis = "rows" if outgoing else "columns"
    for start, stop, band in stream.update(axis, n if band_rows is None else band_rows):
        stages.update(band, mask[start:stop] if outgoing else mask[:, start:stop], b, outgoing=outgoing)
        if after_band is not None:
            after_band(start, stop, band, axis)
    return stream


def tile_halves(n: int, *, parts: int = TILE_HALVES) -> list[tuple[int, int]]:
    """Partition ``n`` tokens into ``parts`` aligned intervals (each non-final interval a multiple of 16)."""
    if parts < 1:
        raise ValueError(f"parts must be positive, got {parts}")
    size = -(-n // parts)
    return band_bounds(n, -(-size // TRITON_DIVISIBILITY) * TRITON_DIVISIBILITY)


def _check_tiles(stream: PairStream, slabs: HostSlabs, *, band_rows, contraction: str, operand, after_band) -> None:
    """The refusals of the tile schedule, before any copy."""
    if contraction != "triton":
        raise ValueError("the tile schedule runs the Triton contraction only: cuBLAS picks its kernel from the shape, "
                         "so a tile could round otherwise than a band")
    if operand is not None or after_band is not None:
        raise ValueError("the tile schedule runs with chain none: it takes no operand and no after_band, as a chained "
                         "round trip builds the next whole operand on the device")
    if (slabs.n, slabs.channels, slabs.dtype) != (stream.n, stream.channels, stream.dtype) or slabs.closed:
        raise ValueError(f"the slabs must be open and hold {stream.n} tokens of {stream.channels} {stream.dtype} "
                         f"channels, got {slabs.n} tokens of {slabs.channels} {slabs.dtype} channels, "
                         f"closed={slabs.closed}")
    if band_rows is not None and band_rows != slabs.slab:
        raise ValueError(f"the tile schedule moves slabs of {slabs.slab} tokens, so band_rows must be None or "
                         f"{slabs.slab}, got {band_rows}")
    if slabs.slab % TRITON_DIVISIBILITY:
        raise ValueError(f"with the Triton contraction a slab must be a multiple of {TRITON_DIVISIBILITY} tokens, "
                         f"got {slabs.slab}")


def _tiles(stream: PairStream, mask, slabs: HostSlabs, stages: TriangleMultiplicationStages, *,
           outgoing: bool, tile_parts: int = TILE_HALVES) -> PairStream:
    """The tile schedule of one triangle multiplication (gate 25).

    1. The ``b`` pass reads every band of the slabs' width, of rows (outgoing) or columns (incoming), and stores the
       band's share of ``b`` into its slab. The share runs into one of two staging buffers, which takes a new share
       once its last store has ended.
    2. For each half of the axis of ``a`` (:func:`tile_halves`), rows (outgoing) or columns (incoming), the ``a`` pass
       reads the half's bands and projects ``a`` into one held tensor, ``[C, H, N]`` or ``[C, N, H]``. An incoming band's
       share runs into a staging buffer first, as a band of columns is no run of the held tensor.
    3. Each tile of the half, the half by one slab, then loads beside its slab, takes its update and stores. Tiles and
       slabs load on the grid's load stream, one after the other, with the stream's prefetch.

    The device holds the held ``a`` of one half, the mask, the stream's buffers, at least two slabs of staging and the
    contraction of one tile. Every copy moves bytes only, so each tile gets the values of its pairs in the bands.
    """
    n, c, width, device = stream.n, stream.channels, slabs.slab, stream.device
    cuda = device.type == "cuda"
    recorder = get_recorder() if cuda else None
    if recorder is not None and torch.cuda.is_available() and torch.cuda.is_current_stream_capturing():
        recorder = None
    current = torch.cuda.current_stream(device) if cuda else None
    load = stream.copy_stream("load") if cuda else None
    store = stream.copy_stream("store") if cuda else None
    count = max(STAGING_BUFFERS, ring_buffers(write_back=False, prefetch_depth=stream.prefetch_depth))
    staging = [torch.empty(c * min(width, n) * n, dtype=stream.dtype, device=device) for _ in range(count)]
    axis = "rows" if outgoing else "columns"
    stored = [None] * STAGING_BUFFERS
    for k, (start, stop, band) in enumerate(stream.bands(axis, width, write_back=False)):
        slot = k % STAGING_BUFFERS
        if stored[slot] is not None:
            if recorder is None:
                current.wait_event(stored[slot])   # the buffer's last share has gone to host memory
            else:
                before = recorder.event(current)
                current.wait_event(stored[slot])
                recorder.stall("update", "inner", before, recorder.event(current))
        share = staging[slot][:c * (stop - start) * n].view(c, (stop - start) * n)
        stages.operand(band, mask[start:stop] if outgoing else mask[:, start:stop], out=share)
        stored[slot] = slabs.store(start, stop, share, stream=store)
    if cuda:
        if recorder is None:
            current.wait_stream(store)   # every slab is in host memory before the first slab loads
        else:
            before = recorder.event(current)
            current.wait_stream(store)
            recorder.stall("update", "end", before, recorder.event(current))
    for h0, h1 in tile_halves(n, parts=tile_parts):
        size = h1 - h0
        a = torch.empty((c, size, n) if outgoing else (c, n, size), dtype=stream.dtype, device=device)
        bands = [(h0 + start, h0 + stop) for start, stop in band_bounds(size, width)]
        for r0, r1, c0, c1, band in stream.blocks([(start, stop, 0, n) if outgoing else (0, n, start, stop)
                                                   for start, stop in bands], write_back=False):
            if outgoing:
                stages.operand_a(band, mask[r0:r1], out=a.view(c, size * n)[:, (r0 - h0) * n:(r1 - h0) * n])
            else:
                share = stages.operand_a(band, mask[:, c0:c1], out=staging[0][:c * n * (c1 - c0)].view(c, -1))
                a[:, :, c0 - h0:c1 - h0].copy_(share.view(c, n, c1 - c0))
        tiles = [(h0, h1, start, stop) if outgoing else (start, stop, h0, h1) for start, stop in slabs.bounds]
        for (*_, tile), (*_, slab) in lockstep(
                stream.blocks(tiles),
                read_slabs(slabs, device, outgoing=outgoing, buffers=staging, stream=load,
                           prefetch_depth=stream.prefetch_depth)):
            stages.tile(tile, a, slab, outgoing=outgoing)
        del a
    return stream


def _stages(stream: PairStream, w: TriangleMultiplicationWeights, contraction: str,
            fast_variance: bool, backend: str = "triton") -> TriangleMultiplicationStages:
    return TriangleMultiplicationStages(w, torch.empty(0, dtype=stream.dtype, device=stream.device),
                                        contraction=contraction, fast_variance=fast_variance, backend=backend)


def triangle_attention(stream: PairStream, pair_mask, w: TriangleAttentionWeights, *, transpose: bool,
                       band_rows: int, backend: str, fast_variance: bool, key_mask_swapped: bool,
                       bias_from_untransposed: bool, mask_mode: str, bias=None, after_band=None,
                       cute_fp16: str | dict | None = None):
    """``act += TriangleAttention(act)`` (``ops.triangle.triangle_attention``) on a grid in host memory.

    The read-only pass builds the pair bias from the untransposed grid. The update pass runs the in-place bands
    of ``band_rows`` rows, or columns when ``transpose``. ``bias`` is the ``[H, N, N]`` bias built already by an
    earlier pass (:class:`TriangleBias`), and then no read-only pass runs. ``after_band`` is that of
    :func:`triangle_multiplication`.
    """
    attn = triangle_ops.TriangleAttentionBands(pair_mask, w, dtype=stream.dtype, backend=backend,
                                               fast_variance=fast_variance, key_mask_swapped=key_mask_swapped,
                                               bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode,
                                               cute_fp16=cute_fp16)
    if bias is None:
        bias = attn.new_bias(stream.n, stream.device)
        if backend == "torch":
            act = stream.whole()
            attn.bias_rows(act, bias, 0)
            del act
        else:
            for start, _, band in stream.read():
                attn.bias_rows(band, bias, start)
    bias = attn.prepare_bias(bias, transpose=transpose)
    axis = "columns" if transpose else "rows"
    try:
        for start, stop, band in stream.update(axis, band_rows):
            attn.update(band, start, bias, transpose=transpose)
            if after_band is not None:
                after_band(start, stop, band, axis)
    finally:
        attn.finish()
    return stream


def transition(stream: PairStream, w: TransitionWeights, *, backend: str, fast_variance: bool, update_mask,
               band_rows: int | None, after_band=None):
    """``act += Transition(act)`` (``ops.transition.transition``) on a grid in host memory, one pass of row
    bands. The Triton kernel acts on each token pair on its own. ``after_band`` is that of
    :func:`triangle_multiplication`. ``band_rows`` is that of ``ops.transition.transition`` within each band.

    ``update_mask`` must be ``None``: a pair grid's update mask is all ones on real tokens in both models, so
    no pair transition takes one."""
    if update_mask is not None:
        raise NotImplementedError("the pair transition of a grid in host memory takes no update mask "
                                  "(update_mask=None)")
    if backend == "torch":
        return _in_place_on_whole(stream, lambda act: transition_ops.transition(act, w, backend=backend,
                                                                               fast_variance=fast_variance,
                                                                               update_mask=None,
                                                                               band_rows=band_rows),
                                  after_band)
    for start, stop, band in stream.update("rows"):
        transition_ops.transition(band, w, backend=backend, fast_variance=fast_variance, update_mask=None,
                                  band_rows=band_rows)
        if after_band is not None:
            after_band(start, stop, band, "rows")
    return stream


def pair_logits(stream: PairStream, w: PairLogitsWeights, *, backend: str, fast_variance: bool,
                dtype=None) -> torch.Tensor:
    """``LayerNorm(act) @ projection`` as ``[H, N, N]`` (``ops.attention.project_pair_logits``), from a grid in
    host memory, one read-only pass of row bands. ``dtype`` is that of :class:`PairLogits`."""
    if backend == "torch" and dtype in (None, stream.dtype):
        return project_pair_logits(stream.whole(), w, backend=backend, fast_variance=fast_variance)
    logits = PairLogits(stream, w, backend=backend, fast_variance=fast_variance, dtype=dtype)
    for start, stop, band in stream.read():
        logits.add(start, stop, band, "rows")
    return logits.finish()


def pair_bias_attention(
    w: PairBiasAttentionWeights,
    single: torch.Tensor,
    seq_mask: torch.Tensor,
    stream: BandStream,
    w_logits: PairLogitsWeights,
    *,
    backend: str,
    logits_fast_variance: bool,
    attention_fast_variance: bool,
    mask_mode: str,
    extra_logit_bias=None,
) -> torch.Tensor:
    """Apply single-track pair-biased attention by streaming pair logits row band by row band."""
    if extra_logit_bias is not None and tuple(extra_logit_bias.shape) != (stream.n, stream.n):
        raise ValueError(
            f"extra_logit_bias must be {(stream.n, stream.n)}, the token pairs of the stream, "
            f"got {tuple(extra_logit_bias.shape)}"
        )
    attn = PairBiasAttentionBands(
        single, seq_mask, w, backend=backend, fast_variance=attention_fast_variance, mask_mode=mask_mode
    )
    for start, stop, band in stream.read():
        band_in = band if band.dtype == single.dtype else band.to(single.dtype)
        logits_band = project_pair_logits(band_in, w_logits, backend=backend, fast_variance=logits_fast_variance)
        if extra_logit_bias is not None:
            logits_band = logits_band + extra_logit_bias[start:stop].to(logits_band.dtype)
        attn.add(start, stop, logits_band)
        del logits_band
    return attn.finish()


def outer_product_mean(msa_act, msa_mask, stream: PairStream, w: OuterProductMeanWeights, *, band_rows: int,
                       fast_variance: bool, normalization: str, after_band=None, seq_chunk: int | None = None):
    """``pair_act += OuterProductMean(msa_act)`` (``ops.msa.outer_product_mean``) on a grid in host memory: the
    in-place bands of ``band_rows`` rows, one update pass. ``after_band`` is that of
    :func:`triangle_multiplication`."""
    opm = msa_ops.OuterProductMeanBands(msa_act, msa_mask, w, dtype=stream.dtype, fast_variance=fast_variance,
                                        normalization=normalization, seq_chunk=seq_chunk)
    for start, stop, band in stream.update("rows", band_rows):
        opm.add(band, start)
        if after_band is not None:
            after_band(start, stop, band, "rows")
    return stream


def msa_attention(msa_act, msa_mask, stream: PairStream, w: MSAAttentionWeights, *, backend: str,
                  fast_variance: bool, mask_mode: str, pair_logits_built=None, pair_mask=None,
                  stream_logits: bool = False, seq_chunk: int | None = None, inplace: bool = False):
    """The update of ``ops.msa.msa_attention`` with the pair in host memory: the pair logits come from one
    read-only pass (:func:`pair_logits`), or are ``pair_logits_built`` already by an earlier pass
    (:class:`PairLogits`), and the rest runs on the MSA as in place. When ``stream_logits=True`` and
    ``pair_logits_built is None``, projects and consumes logits one row band at a time. With ``inplace=True``,
    adds the update into ``msa_act`` in place and returns ``msa_act``."""
    if stream_logits and pair_logits_built is None:
        attn = msa_ops.MSAAttentionBands(
            msa_act, msa_mask, pair_mask, w, fast_variance=fast_variance, mask_mode=mask_mode, seq_chunk=seq_chunk
        )
        for start, stop, band in stream.read():
            band_in = band if band.dtype == msa_act.dtype else band.to(msa_act.dtype)
            logits_band = project_pair_logits(
                band_in, w.pair_logits, backend=backend, fast_variance=fast_variance
            )
            attn.add(start, stop, logits_band)
            del logits_band
        out = attn.finish()
        if inplace:
            msa_act.add_(out)
            del out
            return msa_act
        return out
    logits = pair_logits_built
    if logits is None:
        logits = pair_logits(stream, w.pair_logits, backend=backend, fast_variance=fast_variance, dtype=msa_act.dtype)
    return msa_ops.msa_attention(msa_act, msa_mask, None, w, backend=backend, fast_variance=fast_variance,
                                 mask_mode=mask_mode, pair_logits=logits, pair_mask=pair_mask,
                                 seq_chunk=seq_chunk, inplace=inplace)


# ------------------------------------------------------------------ chained round trips (step 5)


class WholeFromBands:
    """A whole-grid tensor built band by band inside another operation's pass: a chained round trip.

    Step 5 of the bands-with-offload gate. A band that an update pass has just updated is still on the device,
    so before it goes back the next operation's kernel reads it and writes the band's share of that operation's
    whole-grid tensor: the triangle attention bias, the pair logits or operand ``b``. Pass :meth:`add` as the
    update pass's ``after_band``, then :meth:`finish` gives the tensor. The kernels act on each token pair on
    their own, so a share from a band of rows or of columns has the values of the same share of a read-only pass,
    under the conditions of the module docstring.

    On the PyTorch backend the in-place operation builds these tensors from the whole grid at once, so the bands
    are gathered into a whole grid on the device and :meth:`finish` runs the whole-grid kernel on it.

    A builder allocates its tensor at its first band, so a builder made before an earlier pass holds no memory
    during that pass.
    """

    def __init__(self, stream: PairStream, backend: str):
        if backend not in ("torch", "triton", "cute"):
            raise ValueError("backend must be 'torch', 'triton', or 'cute'")
        self.stream, self.backend = stream, backend
        self._gathered: torch.Tensor | None = None
        self._pairs = 0

    def add(self, start: int, stop: int, band: torch.Tensor, axis: str) -> None:
        """Add the share of a band of ``axis``, rows or columns ``[start, stop)``, after its update."""
        n = self.stream.n
        self._pairs += (stop - start) * n
        if self.backend == "torch":
            if self._gathered is None:
                self._gathered = torch.empty((n, n, self.stream.channels), dtype=self.stream.dtype,
                                             device=self.stream.device)
            (self._gathered[start:stop] if axis == "rows" else self._gathered[:, start:stop]).copy_(band)
            return
        self._add(start, stop, band, axis)

    def finish(self):
        """The whole-grid tensor, once every token pair's band has been added. The builder then drops it, so the
        tensor lives only as long as its caller holds it."""
        if self._pairs != self.stream.n ** 2:
            raise RuntimeError(f"the bands covered {self._pairs} of {self.stream.n ** 2} token pairs")
        if self.backend == "torch":
            act, self._gathered = self._gathered, None
            return self._from_whole(act)
        return self._result()

    def _add(self, start, stop, band, axis):
        raise NotImplementedError

    def _result(self):
        raise NotImplementedError

    def _from_whole(self, act):
        raise NotImplementedError


class TriangleOperand(WholeFromBands):
    """Operand ``b`` of a triangle multiplication, ``[C, N, N]``, for its ``operand``. A band of columns writes its
    share through a band-sized copy. The PyTorch backend's triangle multiplication builds its own operand from the
    whole grid, so there this gathers nothing and gives ``None``. ``fast_variance`` is that of the triangle
    multiplication that reads the operand."""

    def __init__(self, stream: PairStream, w: TriangleMultiplicationWeights, pair_mask, *, contraction: str,
                 backend: str, fast_variance: bool):
        super().__init__(stream, backend)
        self.b = None
        if backend in ("triton", "cute"):
            self.stages = _stages(stream, w, contraction, fast_variance, backend)
            self.mask = pair_mask.to(stream.dtype)

    def add(self, start, stop, band, axis):
        if self.backend == "torch":
            self._pairs += (stop - start) * self.stream.n
            return
        super().add(start, stop, band, axis)

    def _add(self, start, stop, band, axis):
        c, n = self.stream.channels, self.stream.n
        if self.b is None:
            self.b = self.stages.new_operand(n, self.stream.device)
        if axis == "rows":
            if self.b.is_contiguous():
                self.stages.operand(band, self.mask[start:stop], out=self.b.view(c, n * n)[:, start * n:stop * n])
            else:
                share = self.stages.operand(band, self.mask[start:stop])
                self.b[:, start:stop, :].copy_(share.view(c, stop - start, n))
                del share
            return
        share = self.stages.operand(band, self.mask[:, start:stop])  # [C, N * width], the band's own layout
        self.b[:, :, start:stop].copy_(share.view(c, n, stop - start))

    def _result(self):
        b, self.b = self.b, None
        return b

    def _from_whole(self, act):
        return None


class TriangleBias(WholeFromBands):
    """The ``[H, N, N]`` pair bias of a triangle attention, for its ``bias``. ``w`` are its weights."""

    def __init__(self, stream: PairStream, pair_mask, w: TriangleAttentionWeights, *, backend: str,
                 fast_variance: bool, key_mask_swapped: bool, bias_from_untransposed: bool, mask_mode: str,
                 cute_fp16: str | dict | None = None):
        super().__init__(stream, backend)
        self.attn = triangle_ops.TriangleAttentionBands(
            pair_mask, w, dtype=stream.dtype, backend=backend, fast_variance=fast_variance,
            key_mask_swapped=key_mask_swapped, bias_from_untransposed=bias_from_untransposed, mask_mode=mask_mode,
            cute_fp16=cute_fp16)
        self.bias = None

    def _add(self, start, stop, band, axis):
        if self.bias is None:
            self.bias = self.attn.new_bias(self.stream.n, self.stream.device)
        if axis == "rows":
            self.attn.bias_rows(band, self.bias, start)
        else:
            self.attn.bias_columns(band, self.bias, start)

    def _result(self):
        bias, self.bias = self.bias, None
        return bias

    def _from_whole(self, act):
        self.bias = self.attn.new_bias(self.stream.n, self.stream.device)
        self.attn.bias_rows(act, self.bias, 0)
        return self._result()


class PairLogits(WholeFromBands):
    """``LayerNorm(act) @ projection`` as ``[H, N, N]`` (``ops.attention.project_pair_logits``).

    ``dtype`` is the dtype of the logits, and ``None`` that of the grid. Another dtype upcasts each band to it
    before the projection, as a float32 single track reads a BF16 pair (``FastPolicy.single_dtype``)."""

    def __init__(self, stream: PairStream, w: PairLogitsWeights, *, backend: str, fast_variance: bool,
                 dtype=None):
        super().__init__(stream, backend)
        self.w, self.fast_variance = w, fast_variance
        self.dtype = stream.dtype if dtype is None else dtype
        self.logits = None

    def _add(self, start, stop, band, axis):
        if self.logits is None:
            n = self.stream.n
            self.logits = torch.empty((self.w.projection.shape[1], n, n), dtype=self.dtype,
                                      device=self.stream.device)
        out = self.logits[:, start:stop] if axis == "rows" else self.logits[:, :, start:stop]
        if band.dtype != self.dtype:
            band = band.to(self.dtype)
        project_pair_logits(band, self.w, backend=self.backend, fast_variance=self.fast_variance, out=out)

    def _result(self):
        logits, self.logits = self.logits, None
        return logits

    def _from_whole(self, act):
        if act.dtype == self.dtype:
            return project_pair_logits(act, self.w, backend=self.backend, fast_variance=self.fast_variance)
        for start in range(0, self.stream.n, self.stream.band_rows):
            stop = min(start + self.stream.band_rows, self.stream.n)
            self._add(start, stop, act[start:stop], "rows")
        return self._result()


def feed(*builders):
    """One ``after_band`` that adds each band to every builder that is not ``None``, or ``None`` for none."""
    builders = [b for b in builders if b is not None]
    if not builders:
        return None

    def after_band(start, stop, band, axis):
        for builder in builders:
            builder.add(start, stop, band, axis)

    return after_band
