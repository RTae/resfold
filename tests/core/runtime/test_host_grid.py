"""The host pair grid: exact size, band geometry, and bit-for-bit band round trips.

The CPU tests run the same copy segments as the GPU through strided views, so they check the geometry of
every layout. The CUDA tests check the page lock, the asynchronous copies on the grid's streams and the
prefetch at each depth. Values are compared by their bits, so NaN payloads count too.

The pair helpers of ``src/runtime/memory.py`` move a GPU trunk pair into a page-locked grid
(``pair_to_host_grid``) and unlock it after its last read (``close_pair``). ``read_bands`` reads every band
of one axis, the read of the heads with the pair in host memory. ``pair_bands`` reads the row bands of a pair
wherever it is. A ring may also take buffers from its caller and write bands without loading them, and ``lockstep``
runs band loops side by side, each to its end. A block of rows and columns, a tile of the tile schedule, copies as one
pitched copy of the row layout, and a band is the block of its whole rows or columns. Stand-ins of the GPU path log a
ring's schedule on the CPU, of bands and of blocks: the order of its copies, the buffer of each band and the event that
each copy and each compute waits for.

A whole host tensor (``HostWhole``) moves a tensor of any shape in one copy each way. Its store returns after the copy,
so the caller can free the tensor at once.
"""

import pytest
import torch

from src.runtime.host_grid import (
    BandRing,
    BlockRing,
    HostGrid,
    HostWhole,
    Segment,
    band_bounds,
    lockstep,
    read_bands,
    ring_buffers,
)
from src.runtime.memory import close_pair, offload_pair_to_host, pair_to_host_grid, restore_pair
from src.runtime.pair_stream import PairStream

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def random_bits(shape, seed, device="cpu"):
    """A BF16 tensor of random bit patterns, NaN and infinity included."""
    g = torch.Generator(device=device).manual_seed(seed)
    return torch.randint(-2**15, 2**15, shape, dtype=torch.int16, generator=g, device=device).view(torch.bfloat16)


def same_bits(a, b):
    return a.shape == b.shape and torch.equal(a.view(torch.int16), b.view(torch.int16))


def test_band_bounds_end_with_a_tail_band():
    assert band_bounds(208, 128) == [(0, 128), (128, 208)]
    assert band_bounds(256, 128) == [(0, 128), (128, 256)]
    assert band_bounds(100, 128) == [(0, 100)]
    with pytest.raises(ValueError):
        band_bounds(208, 0)


@pytest.mark.parametrize(("band_rows", "n", "layout"), [pytest.param(128, 208, "rows", id="128-208-rows")])
def test_bands_round_trip_bit_for_bit_on_the_cpu(layout, n, band_rows):
    c = 8
    grid = HostGrid(n, c, layout=layout, tile=64, pin=False)
    first, second = random_bits((n, n, c), 1), random_bits((n, n, c), 2)
    for start, stop in band_bounds(n, band_rows):
        grid.store_rows(start, stop, first[start:stop].clone())
    assert same_bits(grid.to_dense(), first)
    for start, stop in band_bounds(n, band_rows):
        out = torch.empty(n, stop - start, c, dtype=torch.bfloat16)
        grid.load_columns(start, stop, out)
        assert same_bits(out, first[:, start:stop])
        grid.store_columns(start, stop, second[:, start:stop].contiguous())
    for start, stop in band_bounds(n, band_rows):
        out = torch.empty(stop - start, n, c, dtype=torch.bfloat16)
        grid.load_rows(start, stop, out)
        assert same_bits(out, second[start:stop])


@pytest.mark.parametrize(("n", "band_rows", "axis", "layout"), [
    pytest.param(208, 128, "columns", "rows", id="208-128-columns-rows"),
])
def test_read_bands_on_the_cpu_equal_the_slices(layout, axis, n, band_rows):
    dense = random_bits((n, n, 8), 11)
    grid = HostGrid(n, 8, layout=layout, tile=64, pin=False)
    grid.copy_from_dense(dense)
    seen = []
    for start, stop, band in read_bands(grid, axis, band_rows, "cpu"):
        assert same_bits(band, dense[start:stop] if axis == "rows" else dense[:, start:stop])
        seen.append((start, stop))
    assert seen == band_bounds(n, band_rows)  # the tail band of 208 = 128 + 80 included


def _blocks(n, rows, cols):
    """The blocks of ``rows`` by ``cols`` pairs that cover an ``n x n`` grid, with tail blocks."""
    return [(r0, r1, c0, c1) for r0, r1 in band_bounds(n, rows) for c0, c1 in band_bounds(n, cols)]


@pytest.mark.parametrize(("layout", "rows", "cols"), [
    pytest.param("rows", 48, 32, id="rows-48-32"),   # a half of 48 rows by slabs of 32 columns, with tails
    pytest.param("rows", 32, 80, id="rows-32-80"),   # slabs of 32 rows by a half of 48 columns, by whole rows
    pytest.param("tiles", 16, 32, id="tiles-16-32"),
])
def test_blocks_round_trip_bit_for_bit_on_the_cpu(layout, rows, cols):
    n, c = 80, 4
    dense, second = random_bits((n, n, c), 21), random_bits((n, n, c), 22)
    grid = HostGrid(n, c, layout=layout, tile=16, pin=False)
    grid.copy_from_dense(dense)
    for r0, r1, c0, c1 in _blocks(n, rows, cols):
        out = torch.empty(grid.block_shape(r0, r1, c0, c1), dtype=torch.bfloat16)
        grid.load_block(r0, r1, c0, c1, out)
        assert same_bits(out, dense[r0:r1, c0:c1])
        grid.store_block(r0, r1, c0, c1, second[r0:r1, c0:c1].contiguous())
    assert same_bits(grid.to_dense(), second)


def test_a_tile_is_one_pitched_copy_and_a_band_is_its_block():
    """The tiles of the tile schedule (gate 25, Method): half the rows by a slab of columns is ``N / 2`` lines of the
    slab's width, and a slab of rows by half the columns is the slab's lines of half the width."""
    n, c = 96, 4
    s = c * 2
    grid = HostGrid(n, c, pin=False)
    assert grid.block_segments(48, 96, 32, 64) == (Segment((48 * n + 32) * s, n * s, 0, 32 * s, 32 * s, 48),)
    assert grid.block_segments(32, 64, 0, 48) == (Segment(32 * n * s, n * s, 0, 48 * s, 48 * s, 32),)
    assert grid.block_segments(5, 6, 16, 48) == (Segment((5 * n + 16) * s, 32 * s, 0, 32 * s, 32 * s, 1),)
    assert grid.block_segments(32, 64, 0, n) == grid.segments("rows", 32, 64) == (Segment(32 * n * s, 32 * n * s, 0,
                                                                                         32 * n * s, 32 * n * s, 1),)
    assert grid.block_segments(0, n, 32, 64) == grid.segments("columns", 32, 64)
    tiled = HostGrid(n, c, layout="tiles", tile=16, pin=False)
    for start, stop in ((0, 32), (80, 96)):
        assert tiled.block_segments(start, stop, 0, n) == tiled.segments("rows", start, stop)
        assert tiled.block_segments(0, n, start, stop) == tiled.segments("columns", start, stop)
    with pytest.raises(ValueError, match="outside the grid"):
        grid.block_shape(0, 97, 0, 16)
    with pytest.raises(ValueError, match="outside the grid"):
        grid.block_shape(16, 16, 0, 16)
    with pytest.raises(ValueError, match="whole tiles"):
        tiled.block_shape(0, 16, 8, 32)
    with pytest.raises(ValueError, match="contiguous"):
        grid.load_block(0, 16, 0, 32, torch.empty(16, 16, c, dtype=torch.bfloat16))


# CUDA -------------------------------------------------------------------------------------------------


@needs_cuda
@pytest.mark.parametrize(("rows", "depth", "axis", "layout"), [
    pytest.param(32, 1, "rows", "rows", id="32-1-rows-rows"),
    pytest.param(32, 3, "columns", "rows", id="32-3-columns-rows"),
])
def test_the_ring_updates_every_band_in_place(layout, axis, rows, depth):
    """Bands of 32 rows: seven, the last a tail of 16, more than the buffers of any prefetch depth."""
    n, c, device = 208, 16, torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(7)
    pair = torch.randn(n, n, c, generator=g, device=device).to(torch.bfloat16)
    expected = pair * 3 + 1  # an update of each value on its own, so bands give the same bits
    with HostGrid(n, c, layout=layout, tile=rows, pin=True) as grid:
        for start, stop in band_bounds(n, rows):
            grid.store_rows(start, stop, pair[start:stop])
        torch.cuda.synchronize()
        seen = []
        ring = BandRing(grid, axis, rows, device, prefetch_depth=depth)
        assert len(ring.buffers) == ring_buffers(True, depth)
        for start, stop, band in ring:
            torch.cuda._sleep(2_000_000)  # a slow update: a load that overtook a store would show here
            band.mul_(3).add_(1)
            seen.append((start, stop))
        assert seen == band_bounds(n, rows)
        torch.cuda.current_stream().synchronize()
        assert same_bits(grid.to_dense(), expected.cpu())


@needs_cuda
@pytest.mark.parametrize(("rows", "depth", "axis"), [
    pytest.param(32, 0, "rows", id="32-0-rows"),
    pytest.param(32, 3, "columns", id="32-3-columns"),
])
def test_a_read_only_ring_sees_every_band(axis, rows, depth):
    n, c, device = 208, 8, torch.device("cuda")
    pair = random_bits((n, n, c), 8, device)
    with HostGrid(n, c, pin=True) as grid:
        grid.store_rows(0, n, pair)
        torch.cuda.synchronize()
        ring = BandRing(grid, axis, rows, device, write_back=False, prefetch_depth=depth)
        assert len(ring.buffers) == ring_buffers(False, depth)
        for start, stop, band in ring:
            torch.cuda._sleep(2_000_000)
            ref = pair[start:stop] if axis == "rows" else pair[:, start:stop]
            assert same_bits(band, ref)
            band.zero_()  # a read-only ring never writes a band back
        torch.cuda.synchronize()
        assert same_bits(grid.to_dense(), pair.cpu())


@needs_cuda
@pytest.mark.parametrize("depth", [3])
def test_the_ring_waits_for_its_copies_after_an_early_break(depth):
    n, c, device = 208, 8, torch.device("cuda")
    pair = random_bits((n, n, c), 9, device)
    with HostGrid(n, c, pin=True) as grid:
        grid.store_rows(0, n, pair)
        torch.cuda.synchronize()
        for start, _, band in BandRing(grid, "rows", 64, device, prefetch_depth=depth):
            band.fill_(0)
            if start == 64:
                break
        torch.cuda.current_stream().synchronize()
        dense = grid.to_dense()
        # the first band stored its zeros. The loop left before the second band's store
        assert (dense[:64].float() == 0).all()
        assert same_bits(dense[64:], pair[64:].cpu())


@needs_cuda
@pytest.mark.parametrize(("n", "axis", "layout"), [
    pytest.param(208, "columns", "rows", id="208-columns-rows"),
    pytest.param(1024, "rows", "rows", id="1024-rows-rows"),
])
def test_read_bands_through_the_gpu_equal_the_slices(layout, axis, n):
    """The read of the heads with the pair in host memory, against the in-place slice, tail band included."""
    c, device = 128, torch.device("cuda")
    pair = random_bits((n, n, c), 12, device)
    with HostGrid(n, c, layout=layout, pin=True) as grid:
        grid.store_rows(0, n, pair).synchronize()
        seen = []
        for start, stop, band in read_bands(grid, axis, 128, device):
            torch.cuda._sleep(1_000_000)  # a slow consumer: a load that overtook its buffer's last read shows here
            ref = pair[start:stop] if axis == "rows" else pair[:, start:stop]
            assert band.is_cuda and same_bits(band, ref)
            seen.append((start, stop))
        assert seen == band_bounds(n, 128)


@needs_cuda
@pytest.mark.parametrize("dtype", [pytest.param(torch.bfloat16, id="dtype0")])
def test_the_pair_moves_to_an_exact_page_locked_grid_and_frees_the_gpu(dtype):
    n, c = 208, 128
    pair = torch.randn(n, n, c, device="cuda").to(dtype)
    want = pair.cpu()
    embeddings = {"pair": pair}
    del pair
    torch.cuda.synchronize()
    before = torch.cuda.memory_allocated()
    pair_to_host_grid(embeddings)
    grid = embeddings["pair"]
    assert isinstance(grid, HostGrid) and grid.pinned and grid.dtype == dtype
    assert grid.registered_bytes == grid.nbytes == n * n * c * want.element_size()
    # the GPU pair is freed: its block, which the allocator may round up past the pair's bytes
    assert before - torch.cuda.memory_allocated() >= grid.nbytes
    assert torch.equal(grid.to_dense(), want)
    pair_to_host_grid(embeddings)  # a grid stays
    assert embeddings["pair"] is grid
    restore_pair(embeddings, "cuda")
    assert embeddings["pair"] is grid
    view = grid.data[:8]
    close_pair(embeddings)
    assert not view.is_pinned() and grid.data is None
    # The offload of a tensor pair is unchanged: pageable host memory.
    embeddings = {"pair": torch.ones(4, 4, 2, device="cuda")}
    offload_pair_to_host(embeddings)
    assert embeddings["pair"].device.type == "cpu" and not embeddings["pair"].is_pinned()


@needs_cuda
def test_release_waits_for_the_stores_and_unlocks_the_pages():
    n, device = 208, torch.device("cuda")
    values = torch.randn(n, n, 1, device=device)
    grid = HostGrid(n, 1, torch.float32, pin=True)
    for start, stop in band_bounds(n, 64):
        torch.cuda._sleep(2_000_000)  # the store of each band waits for this slow work on the current stream
        grid.store_rows(start, stop, values[start:stop])
    host = grid.release()
    assert not host.is_pinned() and torch.equal(host, values.cpu()) and not grid.pinned


@needs_cuda
@pytest.mark.parametrize("layout", [pytest.param("rows", id="rows")])
def test_a_gpu_tensor_copies_into_the_grid_after_the_current_stream_and_the_call_waits(layout):
    """``copy_from_dense`` of a GPU tensor: the copy follows slow work on the current stream, and the call
    returns only after the copy, so the caller may free the tensor and reuse the grid at once."""
    n, device = 1024, torch.device("cuda")
    source = random_bits((n, n, 16), 17, device)
    want = source.cpu()
    pair = torch.empty_like(source)
    grid = HostGrid(n, 16, layout=layout, pin=True)
    torch.cuda._sleep(50_000_000)
    pair.copy_(source)  # queued behind the sleep, so a copy that did not wait would read the pair too early
    grid.copy_from_dense(pair)
    assert all(stream.query() for stream in grid._streams.values())
    del pair
    assert same_bits(grid.to_dense(), want)
    grid.copy_from_dense(torch.zeros(n, n, 16, dtype=torch.bfloat16, device=device))  # the grid takes new values
    assert not grid.to_dense().any()
    grid.close()


def test_a_whole_tensor_comes_back_bit_for_bit_on_the_cpu():
    want = random_bits((5, 7, 3), 23)
    whole = HostWhole(want.shape, torch.bfloat16, pin=False)
    stored = want.clone()
    whole.store(stored)
    stored.zero_()   # the values live in host memory, not in the stored tensor
    got = whole.load("cpu")
    assert got is not stored and got.is_contiguous() and same_bits(got, want)
    whole.close()
    assert whole.closed
    with pytest.raises(RuntimeError, match="closed"):
        whole.load("cpu")


@pytest.mark.parametrize("tensor", [
    pytest.param(lambda: torch.zeros(5, 7, 4, dtype=torch.bfloat16), id="shape"),
    pytest.param(lambda: torch.zeros(5, 7, 3), id="dtype"),
    pytest.param(lambda: torch.zeros(5, 3, 7, dtype=torch.bfloat16).transpose(1, 2), id="not-contiguous"),
])
def test_a_whole_tensor_refuses_another_shape_dtype_or_layout(tensor):
    whole = HostWhole((5, 7, 3), torch.bfloat16, pin=False)
    with pytest.raises(ValueError, match="contiguous torch.bfloat16 tensor of shape \\(5, 7, 3\\)"):
        whole.store(tensor())
    whole.close()


def test_a_pinned_whole_tensor_locks_its_exact_bytes_and_close_frees_it(fake_page_lock):
    whole = HostWhole((4, 6, 2), torch.bfloat16)
    assert fake_page_lock == [whole] and whole.pinned and whole.registered_bytes == whole.nbytes == 4 * 6 * 2 * 2
    whole.close()
    assert whole.closed and whole.data is None


@needs_cuda
def test_a_whole_tensor_on_the_gpu_keeps_every_bit_and_its_store_returns_after_the_copy():
    """The store follows slow work on the current stream and returns with its stream idle, so the caller may free the
    tensor at once. The load hands the current stream a tensor that it may read at once. The page lock is real."""
    device = torch.device("cuda")
    source = random_bits((64, 1024, 64), 29, device)
    want = source.cpu()
    whole = HostWhole(source.shape, torch.bfloat16)
    assert whole.pinned and whole.registered_bytes == whole.nbytes == source.numel() * 2
    msa = torch.empty_like(source)
    torch.cuda._sleep(50_000_000)
    msa.copy_(source)   # queued behind the sleep, so a store that did not wait would read the tensor too early
    whole.store(msa)
    assert whole.stream("store", device).query()
    del msa
    got = whole.load(device)
    assert got.device.type == "cuda" and same_bits(got.cpu(), want)
    whole.close()
    assert whole.closed and not whole.pinned


def test_lockstep_runs_every_loop_to_its_end():
    ended = []

    def loop(name, count):
        try:
            yield from range(count)
        finally:
            ended.append(name)

    assert list(lockstep(loop("a", 3), loop("b", 3))) == [(0, 0), (1, 1), (2, 2)]
    assert ended == ["a", "b"]  # zip would never resume b after a ends
    for _ in lockstep(loop("c", 3), loop("d", 3)):
        break
    assert ended == ["a", "b", "c", "d"]
    with pytest.raises(ValueError, match="same number of bands"):
        list(lockstep(range(2), range(3)))


# ---- the ring's schedule on stand-ins of the GPU path ------------------------------------------------------------
#
# Stand-in streams, events and bands run the GPU path of a ring on the CPU and log each step in the order that the
# ring issues it: each load and store with its band, its buffer and the event that it waits for, each wait of the
# compute stream, and each band that computes. A copy runs at once as the CPU copy of its band, so the values check
# that no load fills a buffer whose band is still in use.


class TracedBand:
    """A CPU tensor that reports the device cuda:0, so ``BandRing`` takes its GPU path."""

    device = torch.device("cuda", 0)

    def __init__(self, t):
        self.t = t

    shape = property(lambda self: self.t.shape)
    dtype = property(lambda self: self.t.dtype)
    ndim = property(lambda self: self.t.ndim)

    def numel(self):
        return self.t.numel()

    def __getitem__(self, key):
        return TracedBand(self.t[key])

    def view(self, *shape):
        return TracedBand(self.t.view(*shape))

    def record_stream(self, stream):
        pass


class TracedEvent:
    """A CUDA event named by what it follows: ``begin``, ``computed K``, ``loaded K`` or ``stored K``."""

    def __init__(self, name=None):
        self.name = name

    def record(self, stream):
        self.name = "begin" if stream.band is None else f"computed {stream.band}"


class TracedStream:
    def __init__(self, name, log):
        self.name, self.log, self.band = name, log, None

    def wait_event(self, event):
        self.log.append(f"wait {event.name}")

    def wait_stream(self, stream):
        self.log.append(f"wait {stream.name} stream")


@pytest.fixture
def traced(monkeypatch):
    """``run(n, rows, ...)`` runs one ring over a BF16 ``n x n x 2`` grid on the stand-ins. Each band computes
    ``2 * x + 1``. It returns the log, the grid's values and the values that the pass must leave."""
    log = []
    streams = {name: TracedStream(name, log) for name in ("load", "store", "compute")}
    real_load, real_store = HostGrid.load, HostGrid.store
    real_load_block, real_store_block = HostGrid.load_block, HostGrid.store_block
    state = {}

    def band(start):
        return [b[0] for b in state["bounds"]].index(start)

    def slot(tensor):
        return [buf.t.data_ptr() for buf in state["buffers"]].index(tensor.t.data_ptr())

    def load(self, axis, start, stop, out, *, stream=None, after=None):
        if not isinstance(out, TracedBand):  # a copy of the test's own on the CPU, outside the ring
            return real_load(self, axis, start, stop, out)
        log.append(f"load {band(start)} into {slot(out)} after {', '.join(e.name for e in after)}")
        real_load(self, axis, start, stop, out.t)
        return TracedEvent(f"loaded {band(start)}")

    def store(self, axis, start, stop, out, *, stream=None, after=None):
        if not isinstance(out, TracedBand):
            return real_store(self, axis, start, stop, out)
        log.append(f"store {band(start)} from {slot(out)} after {', '.join(e.name for e in after)}")
        real_store(self, axis, start, stop, out.t)
        return TracedEvent(f"stored {band(start)}")

    def load_block(self, r0, r1, c0, c1, out, *, stream=None, after=None):
        k = state["bounds"].index((r0, r1, c0, c1))
        log.append(f"load {k} into {slot(out)} after {', '.join(e.name for e in after)}")
        real_load_block(self, r0, r1, c0, c1, out.t)
        return TracedEvent(f"loaded {k}")

    def store_block(self, r0, r1, c0, c1, out, *, stream=None, after=None):
        k = state["bounds"].index((r0, r1, c0, c1))
        log.append(f"store {k} from {slot(out)} after {', '.join(e.name for e in after)}")
        real_store_block(self, r0, r1, c0, c1, out.t)
        return TracedEvent(f"stored {k}")

    monkeypatch.setattr(torch.cuda, "Event", TracedEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: streams["compute"])
    monkeypatch.setattr(HostGrid, "stream", lambda self, direction, device=None: streams[direction])
    monkeypatch.setattr(HostGrid, "load", load)
    monkeypatch.setattr(HostGrid, "store", store)
    monkeypatch.setattr(HostGrid, "load_block", load_block)
    monkeypatch.setattr(HostGrid, "store_block", store_block)
    real_empty = torch.empty

    def empty(*shape, dtype=None, device=None, **kw):
        """A ring's own buffers, made on the stand-in device, join the buffers that the log names."""
        if device is not None and torch.device(device).type == "cuda":
            state["buffers"].append(TracedBand(real_empty(*shape, dtype=dtype).zero_()))
            return state["buffers"][-1]
        return real_empty(*shape, dtype=dtype, device=device, **kw)

    monkeypatch.setattr(torch, "empty", empty)

    def run(n, rows, *, axis="rows", layout="rows", write_back=True, load=True, buffers=None, stop_after=None,
            prefetch_depth=1, through_stream=False, through_read_bands=False, blocks=None):
        """With ``through_stream`` the pass is one of a :class:`PairStream` on the same buffers. With
        ``through_read_bands`` it is :func:`read_bands` at ``prefetch_depth``, unless that is None, on its own buffers.
        With ``blocks`` it is a :class:`BlockRing` of those blocks, or with ``through_stream`` the stream's pass of them,
        and ``rows`` sizes no buffer."""
        grid = HostGrid(n, 2, torch.bfloat16, layout=layout, tile=8, pin=False)
        start = random_bits((n, n, 2), 3)
        start[start.isnan()] = 0   # 2 * x + 1 keeps NaN payloads only by luck
        grid.copy_from_dense(start)
        state["bounds"] = band_bounds(n, rows) if blocks is None else list(blocks)
        count = ring_buffers(write_back, 1 if prefetch_depth is None else prefetch_depth) if buffers is None else buffers
        numel = rows * n * 2 if blocks is None else max((r1 - r0) * (c1 - c0) * 2 for r0, r1, c0, c1 in blocks)
        state["buffers"] = [TracedBand(torch.zeros(numel, dtype=torch.bfloat16)) for _ in range(count)]
        log.clear()
        want = start.clone()
        if through_read_bands:
            state["buffers"] = []
            kw = {} if prefetch_depth is None else {"prefetch_depth": prefetch_depth}
            ring = read_bands(grid, axis, rows, "cuda:0", **kw)
        elif blocks is not None and through_stream:
            stream = PairStream(grid, "cuda:0", rows, prefetch_depth=prefetch_depth)
            stream._values = lambda numel: state["buffers"]
            ring = stream.blocks(blocks, write_back=write_back, load=load)
        elif blocks is not None:
            ring = BlockRing(grid, blocks, "cuda:0", write_back=write_back, load=load, buffers=state["buffers"],
                             prefetch_depth=prefetch_depth)
        elif through_stream:
            stream = PairStream(grid, "cuda:0", rows, prefetch_depth=prefetch_depth)
            stream._pool = lambda band_rows: state["buffers"]
            ring = stream.bands(axis, write_back=write_back, load=load)
        else:
            ring = BandRing(grid, axis, rows, "cuda:0", write_back=write_back, load=load, buffers=state["buffers"],
                            prefetch_depth=prefetch_depth)
        for k, (*key, piece) in enumerate(ring):
            streams["compute"].band = k
            log.append(f"compute {k}")
            if not load:
                piece.t.zero_()
            piece.t.mul_(2).add_(1)
            if write_back and k != stop_after:
                if blocks is not None:
                    r0, r1, c0, c1 = key
                    want[r0:r1, c0:c1].copy_(piece.t)
                    continue
                lo, hi = key
                region = want[lo:hi] if axis == "rows" else want[:, lo:hi]
                region.copy_(piece.t.view(region.shape) if axis == "rows" else piece.t)
            if k == stop_after:
                break
        streams["compute"].band = None
        return list(log), grid.release(), want

    return run


def check_schedule(log, bands, depth, *, write_back, load, stop_after=None):
    """The rules of a ring's schedule at a prefetch of ``depth`` bands, read from its log.

    - The bands load in order, and as band ``k`` computes, bands ``k + 1`` to ``k + depth`` have loads issued and no
      band beyond them.
    - A load fills a buffer only after the band that last held it has stored (with ``write_back``) or computed. Its
      copy waits for that event, so no load overwrites a band in use. At most :func:`ring_buffers` buffers are used.
    - Band ``k`` computes after the wait for its own load, or for its buffer's last store when the ring writes only.
      It stores right after it computes, from its own buffer, unless the loop left there.
    - The ring ends with the wait for each copy stream that it used.
    """
    count = ring_buffers(write_back, depth)
    issued, holder, released, slot_of = [], {}, set(), {}
    last = bands - 1 if stop_after is None else stop_after
    for i, line in enumerate(log):
        words = line.split()
        if words[0] == "load":
            band, slot, after = int(words[1]), int(words[3]), " ".join(words[5:])
            assert load and band == len(issued) and 0 <= slot < count, line
            before = holder.get(slot)
            assert after == ("begin" if before is None else f"{'stored' if write_back else 'computed'} {before}"), line
            assert before is None or before in released, line
            holder[slot], slot_of[band] = band, slot
            issued.append(band)
        elif words[0] == "compute":
            k = int(words[1])
            if load:
                assert issued == list(range(min(k + depth, bands - 1) + 1)), (line, issued)
                assert log[i - 1] == f"wait loaded {k}", line
            else:
                slot_of[k] = k % count
                assert log[i - 1] == ("wait begin" if k < count else f"wait stored {k - count}"), line
            if k != stop_after:
                if write_back:
                    assert log[i + 1] == f"store {k} from {slot_of[k]} after computed {k}", line
                released.add(k)
    computed = [int(line.split()[1]) for line in log if line.startswith("compute")]
    assert computed == list(range(last + 1))
    assert log[-2 if load and write_back else -1:] == (["wait load stream"] if load else []) + (
        ["wait store stream"] if write_back else [])


RING_KINDS = {"update": dict(write_back=True, load=True), "read-only": dict(write_back=False, load=True),
              "write-only": dict(write_back=True, load=False)}


@pytest.mark.parametrize(("n", "rows", "layout", "axis", "kind", "depth"), [
    pytest.param(64, 8, "rows", "rows", "update", 0, id="64-8-rows-rows-update-0"),
    pytest.param(64, 8, "rows", "rows", "update", 1, id="64-8-rows-rows-update-1"),
    pytest.param(64, 8, "rows", "columns", "update", 3, id="64-8-rows-columns-update-3"),
    pytest.param(64, 8, "rows", "columns", "read-only", 0, id="64-8-rows-columns-read-only-0"),
    pytest.param(64, 8, "rows", "columns", "read-only", 1, id="64-8-rows-columns-read-only-1"),
    pytest.param(40, 16, "rows", "rows", "write-only", 1, id="40-16-rows-rows-write-only-1"),
])
def test_each_prefetch_depth_keeps_the_rules_of_the_schedule_and_every_bit(traced, depth, kind, axis, layout, n, rows):
    log, values, want = traced(n, rows, axis=axis, layout=layout, prefetch_depth=depth, **RING_KINDS[kind])
    check_schedule(log, len(band_bounds(n, rows)), depth, **RING_KINDS[kind])
    assert same_bits(values, want)


@pytest.mark.parametrize("depth", [1, 3])
def test_each_prefetch_depth_ends_an_early_break_after_its_copies(traced, depth):
    log, values, want = traced(64, 8, prefetch_depth=depth, stop_after=1)
    check_schedule(log, 8, depth, write_back=True, load=True, stop_after=1)
    assert sum(line.startswith("load") for line in log) == 2 + depth   # bands 0 to 1 + depth had loads issued
    assert same_bits(values, want)   # band 0 stored, and band 1 left before its store


@pytest.mark.parametrize(("kind", "depth"), [
    pytest.param("update", 1, id="update-1"),
    pytest.param("write-only", 3, id="write-only-3"),
])
def test_a_pass_of_a_pair_stream_runs_the_ring_of_its_prefetch_depth(traced, depth, kind):
    ring, _, _ = traced(64, 8, prefetch_depth=depth, **RING_KINDS[kind])
    stream, values, want = traced(64, 8, prefetch_depth=depth, through_stream=True, **RING_KINDS[kind])
    assert stream == ring
    assert same_bits(values, want)




@pytest.mark.parametrize(("layout", "kind", "depth", "rows", "cols"), [
    pytest.param("rows", "update", 1, 24, 16, id="rows-update-1"),       # a half of 24 rows by slabs of 16, with tails
    pytest.param("rows", "read-only", 1, 16, 24, id="rows-read-only-1"),
    pytest.param("tiles", "update", 3, 16, 24, id="tiles-update-3"),
    pytest.param("rows", "write-only", 0, 40, 16, id="rows-write-only-0"),
])
def test_a_block_ring_keeps_the_rules_of_the_schedule_and_every_bit(traced, depth, cols, rows, kind, layout):
    blocks = _blocks(40, rows, cols)   # whole tiles of 8 in the tiled layout
    log, values, want = traced(40, rows, layout=layout, prefetch_depth=depth, blocks=blocks, **RING_KINDS[kind])
    check_schedule(log, len(blocks), depth, **RING_KINDS[kind])
    assert same_bits(values, want)
    stream, values, want = traced(40, rows, layout=layout, prefetch_depth=depth, blocks=blocks, through_stream=True,
                                  **RING_KINDS[kind])
    assert stream == log and same_bits(values, want)
