"""The host stack: square slices in page-locked host memory, written in bands of rows and read in groups of slices.

``HostStack`` keeps ``count`` slices of ``[side, side]`` values one after another. A store copies a band of rows of a
run of slices in one pitched copy, one line per slice, and a load copies whole slices in one plain copy. ``SliceWriter``
stores bands from any tensor through two staging buffers, and ``read_slices`` reads every group of slices through two
buffers of ``slice_buffers``, one group ahead. A copy changes no value, so every comparison is of bits.

The CPU tests run the copy segments through strided views, as the GPU copies use them, with tail bands of rows and of
slices. Stand-ins of the GPU path log the schedule of the reads and the writer on the CPU: the rules of
``check_schedule`` of ``test_host_grid.py`` for a ring that only reads, the staging waits of the writer, and the close
that waits for the current stream. The CUDA tests store and load asynchronously, and capture ``read_slices`` in a
CUDA graph through ``graphed_denoiser``: the replays equal the plain reads, read the host memory at each replay, and
end before ``close`` unlocks the pages.
"""

import pytest
import torch

from src.runtime import host_grid as hg
from src.runtime.constants import READ_ONLY_RING_BUFFERS, STAGING_BUFFERS
from src.runtime.cuda_graph import graphed_denoiser
from src.runtime.host_grid import HostStack, SliceWriter, band_bounds, read_slices, slice_buffers
from tests.core.runtime.test_host_grid import (
    TracedBand,
    TracedEvent,
    TracedStream,
    check_schedule,
    random_bits,
    same_bits,
)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
BF16 = torch.bfloat16


def _filled(count, side, dtype=BF16, seed=1):
    """A stack on the CPU with random bits, and those bits."""
    stack = HostStack(count, side, dtype, pin=False)
    want = random_bits((count, side, side), seed) if dtype == BF16 else torch.randn(count, side, side, dtype=dtype)
    stack.values().copy_(want)
    return stack, want


# ------------------------------------------------------------------ on the CPU


@pytest.mark.parametrize(("count", "side", "group", "rows", "dtype"), [
    pytest.param(6, 13, 4, 5, BF16, id="6-13-4-5-bf16"),
    pytest.param(5, 9, 5, 9, torch.float32, id="5-9-5-9-float32"),
])
def test_bands_of_rows_go_in_and_whole_slices_come_out_bit_for_bit(count, side, group, rows, dtype):
    """Bands of 5 rows over 13 (5 + 5 + 3) and groups of 4 slices over 6 (4 + 2): both tails."""
    want = random_bits((count, side, side), 2) if dtype == BF16 else torch.randn(count, side, side, dtype=dtype)
    stack = HostStack(count, side, dtype, pin=False)
    assert stack.nbytes == count * side * side * want.element_size() and not stack.pinned
    for start, end in band_bounds(side, rows):
        for first, stop in band_bounds(count, group):
            stack.store_rows(first, stop, start, end, want[first:stop, start:end].contiguous())
    assert same_bits(stack.values(), want) if dtype == BF16 else torch.equal(stack.values(), want)
    for first, stop in band_bounds(count, group):
        out = torch.empty(stop - first, side, side, dtype=dtype)
        assert stack.load(first, stop, out) is None  # a CPU copy runs at once
        assert torch.equal(out.view(torch.uint8), want[first:stop].contiguous().view(torch.uint8))
    stack.close()
    assert stack.closed
    stack.close()  # twice is a no-op


def test_a_store_is_one_pitched_copy_and_a_load_one_plain_copy(monkeypatch):
    stack = HostStack(6, 13, BF16, pin=False)
    row, plane = 13 * 2, 13 * 13 * 2
    # rows [5, 10) of slices [2, 6): one line of 5 rows per slice, a slice apart on the host, packed on the device
    assert stack.segments(2, 6, 5, 10) == (hg.Segment(2 * plane + 5 * row, plane, 0, 5 * row, 5 * row, 4),)
    assert stack.segments(1, 4) == (hg.Segment(plane, 3 * plane, 0, 3 * plane, 3 * plane, 1),)  # whole slices
    assert stack.segments(1, 4, 0, 13) == stack.segments(1, 4)
    # A slice of 2**31 bytes or more needs a pitch above the limit: one plain copy per slice instead.
    monkeypatch.setattr(hg, "_MAX_PITCH", plane)
    fresh, want = _filled(6, 13)
    segs = fresh.segments(2, 6, 5, 10)
    assert segs == tuple(hg.Segment(i * plane + 5 * row, 5 * row, (i - 2) * 5 * row, 5 * row, 5 * row, 1)
                         for i in range(2, 6))
    band = random_bits((4, 5, 13), 3)
    fresh.store_rows(2, 6, 5, 10, band.clone())
    want[2:6, 5:10] = band
    assert same_bits(fresh.values(), want)


def test_the_stack_refuses_what_it_does_not_copy():
    stack = HostStack(4, 8, BF16, pin=False)
    with pytest.raises(ValueError, match="count and side must be positive"):
        HostStack(0, 8, pin=False)
    with pytest.raises(ValueError, match="outside the stack"):
        stack.segments(2, 5)
    with pytest.raises(ValueError, match="outside a slice"):
        stack.segments(0, 1, 4, 9)
    with pytest.raises(ValueError, match="contiguous"):
        stack.load(0, 2, torch.empty(2, 8, 8, dtype=torch.float32))
    with pytest.raises(ValueError, match="contiguous"):
        stack.store_rows(0, 2, 0, 4, torch.empty(4, 8, 2, dtype=BF16).permute(2, 0, 1))
    with pytest.raises(ValueError, match="contiguous"):
        stack.store_rows(0, 2, 0, 4, torch.empty(2, 3, 8, dtype=BF16))
    with pytest.raises(ValueError, match="slice_buffers"):
        next(read_slices(stack, 2, "cpu", buffers=slice_buffers(stack, 1, "cpu")))
    with pytest.raises(ValueError, match="a group holds"):
        slice_buffers(stack, 5, "cpu")
    with pytest.raises(ValueError, match="do not fill"):
        SliceWriter(stack, 2, 4, "cpu").store(0, 2, 0, 4, torch.empty(2, 4, 7, dtype=BF16))
    stack.close()
    with pytest.raises(RuntimeError, match="closed"):
        stack.values()
    with pytest.raises(RuntimeError, match="closed"):
        stack.load(0, 2, torch.empty(2, 8, 8, dtype=BF16))


def test_read_slices_on_the_cpu_equal_the_slices_through_two_buffers():
    stack, want = _filled(7, 9)
    buffers = slice_buffers(stack, 3, "cpu")
    assert len(buffers) == READ_ONLY_RING_BUFFERS and all(b.shape == (3 * 81,) and b.dtype == BF16 for b in buffers)
    seen = []
    for k, (first, stop, slices) in enumerate(read_slices(stack, 3, "cpu", buffers=buffers)):
        assert slices.shape == (stop - first, 9, 9) and slices.is_contiguous()
        assert slices.data_ptr() == buffers[k % 2].data_ptr()  # the groups take turns on the two buffers
        assert same_bits(slices, want[first:stop])
        seen.append((first, stop))
    assert seen == [(0, 3), (3, 6), (6, 7)]  # a tail group of one slice


def test_the_writer_on_the_cpu_stores_any_layout():
    """A projection lays its slices out last, ``[rows, side, count]``: the writer takes the permuted view."""
    count, side = 6, 13
    projection = random_bits((side, side, count), 4)
    stack = HostStack(count, side, BF16, pin=False)
    writer = SliceWriter(stack, 4, 5, "cpu")
    for start, end in band_bounds(side, 5):
        for first, stop in band_bounds(count, 4):
            writer.store(first, stop, start, end, projection[start:end, :, first:stop].permute(2, 0, 1))
    writer.close()
    assert writer.buffers == []  # the CPU needs no staging
    assert same_bits(stack.values(), projection.permute(2, 0, 1).contiguous())


# ---- the schedule on stand-ins of the GPU path -------------------------------------------------------------------
#
# The stand-ins of test_host_grid.py: bands and buffers that report the device cuda:0, events named by what they
# follow, and streams that log each wait. A copy runs at once as its CPU copy, so the values check that no load
# fills a buffer whose group is still in use and that no staging buffer takes new rows before its store.


class StackBand(TracedBand):
    """A stand-in buffer of the device that also takes a staging copy, logged as ``stage``."""

    log = None

    def __getitem__(self, key):
        return StackBand(self.t[key])

    def view(self, *shape):
        return StackBand(self.t.view(*shape))

    def is_contiguous(self):
        return self.t.is_contiguous()

    def copy_(self, source):
        StackBand.log.append(f"stage into {StackBand.slot(self)}")
        self.t.copy_(source)
        return self


class SyncStream(TracedStream):
    def synchronize(self):
        self.log.append(f"synchronize {self.name}")


@pytest.fixture
def traced_stack(monkeypatch):
    """Stand-ins for the GPU path of the stack. Returns the log, the streams and the buffers that the stack made."""
    log = []
    streams = {name: SyncStream(name, log) for name in ("load", "store", "compute")}
    buffers = []
    real_load, real_store = HostStack.load, HostStack.store_rows
    StackBand.log = log
    StackBand.slot = staticmethod(lambda t: next(i for i, b in enumerate(buffers)
                                                 if b.t.data_ptr() <= t.t.data_ptr() < b.t.data_ptr() + b.t.nbytes))

    def group(self, first):
        return first // self.traced_group

    def load(self, first, stop, out, *, stream=None, after=None, record_stream=True):
        assert stream is streams["load"] and not record_stream  # read_slices marks its buffers once
        log.append(f"load {group(self, first)} into {StackBand.slot(out)} after {', '.join(e.name for e in after)}")
        real_load(self, first, stop, out.t)
        return TracedEvent(f"loaded {group(self, first)}")

    def store_rows(self, first, stop, start, end, band, *, stream=None, after=None, record_stream=True):
        assert stream is streams["store"] and not record_stream  # the writer marks its buffers once
        number = sum(line.startswith("store") for line in log)
        log.append(f"store {number} from {StackBand.slot(band)} after {', '.join(s.name for s in after)}")
        real_store(self, first, stop, start, end, band.t)
        return TracedEvent(f"stored {number}")

    def stream(self, direction, device=None):
        self._streams[(direction, 0)] = streams[direction]  # as HostTensor.stream keeps it
        return streams[direction]

    real_empty = torch.empty

    def empty(*shape, dtype=None, device=None, **kw):
        if device is not None and torch.device(device).type == "cuda":
            buffers.append(StackBand(real_empty(*shape, dtype=dtype).zero_()))
            return buffers[-1]
        return real_empty(*shape, dtype=dtype, device=device, **kw)

    monkeypatch.setattr(torch.cuda, "Event", TracedEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: streams["compute"])
    monkeypatch.setattr(HostStack, "load", load)
    monkeypatch.setattr(HostStack, "store_rows", store_rows)
    monkeypatch.setattr(HostStack, "stream", stream)
    monkeypatch.setattr(torch, "empty", empty)
    return log, streams, buffers


@pytest.mark.parametrize(("count", "group", "stop_after"), [
    pytest.param(7, 2, None, id="7-2-to-the-end"),
    pytest.param(6, 6, None, id="6-6-one-group"),
    pytest.param(7, 2, 1, id="7-2-break-after-1"),
])
def test_read_slices_keep_the_schedule_of_a_read_only_ring(traced_stack, count, group, stop_after):
    log, streams, buffers = traced_stack
    stack, want = _filled(count, 5)
    stack.traced_group = group
    ring_buffers = slice_buffers(stack, group, "cuda:0")
    assert ring_buffers == buffers and len(buffers) == READ_ONLY_RING_BUFFERS
    log.clear()
    groups = read_slices(stack, group, "cuda:0", buffers=ring_buffers)
    for k, (first, stop, slices) in enumerate(groups):
        streams["compute"].band = k
        log.append(f"compute {k}")
        assert same_bits(slices.t, want[first:stop])  # no load overtook the last read of its buffer
        slices.t.zero_()  # a later read of this buffer must load again
        if k == stop_after:
            break
    groups.close()  # an early break joins the load stream too
    streams["compute"].band = None
    check_schedule(log, len(band_bounds(count, group)), 1, write_back=False, load=True, stop_after=stop_after)
    stack.close()
    assert log[-2:] == ["synchronize compute", "synchronize load"]  # a graph's replay ends before the unlock


def test_the_writer_waits_for_the_last_store_of_each_staging_buffer(traced_stack):
    log, streams, buffers = traced_stack
    count, side, group, rows = 6, 13, 4, 5
    projection = random_bits((side, side, count), 5)
    stack = HostStack(count, side, BF16, pin=False)
    writer = SliceWriter(stack, group, rows, "cuda:0")
    assert writer.buffers == buffers and len(buffers) == STAGING_BUFFERS
    assert all(b.numel() == group * rows * side for b in buffers)
    for start, end in band_bounds(side, rows):
        for first, stop in band_bounds(count, group):
            writer.store(first, stop, start, end, projection[start:end, :, first:stop].permute(2, 0, 1))
    writer.close()
    stores = len(band_bounds(side, rows)) * len(band_bounds(count, group))
    want = []
    for k in range(stores):
        if k >= STAGING_BUFFERS:
            want.append(f"wait stored {k - STAGING_BUFFERS}")  # the store that last read this buffer
        want += [f"stage into {k % STAGING_BUFFERS}", f"store {k} from {k % STAGING_BUFFERS} after compute"]
    assert log == want + ["wait store stream"]
    assert same_bits(stack.values(), projection.permute(2, 0, 1).contiguous())


# ------------------------------------------------------------------ on a GPU


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("side", "dtype"), [
    pytest.param(208, BF16, id="208-bf16"),
    pytest.param(1024, torch.float32, id="1024-float32"),
])
def test_asynchronous_stores_then_loads_keep_every_bit(side, dtype):
    """Bands of 128 rows (208 = 128 + 80) and groups of 4 slices (6 = 4 + 2), after slow work on the current stream:
    a store that did not wait for it would read its rows too early."""
    count, device = 6, torch.device("cuda")
    g = torch.Generator(device=device).manual_seed(6)
    projection = torch.randn(side, side, count, generator=g, device=device).to(dtype)
    want = projection.permute(2, 0, 1).contiguous()
    with HostStack(count, side, dtype) as stack:
        assert stack.pinned and stack.registered_bytes == stack.nbytes == want.numel() * want.element_size()
        for start, end in band_bounds(side, 128):  # store_rows marks each band itself
            torch.cuda._sleep(1_000_000)
            stack.store_rows(0, count, start, end, want[:, start:end].contiguous())
        torch.cuda.current_stream().wait_stream(stack.stream("store"))
        out = torch.empty_like(want)
        stack.load(0, count, out).synchronize()
        assert torch.equal(out.view(torch.uint8), want.view(torch.uint8))
        stack.values().zero_()
        writer = SliceWriter(stack, 4, 128, device)
        try:
            for start, end in band_bounds(side, 128):
                for first, stop in band_bounds(count, 4):
                    torch.cuda._sleep(1_000_000)
                    writer.store(first, stop, start, end, projection[start:end, :, first:stop].permute(2, 0, 1))
        finally:
            writer.close()
        torch.cuda.current_stream().synchronize()
        assert torch.equal(stack.values().view(torch.uint8), want.cpu().view(torch.uint8))
    assert stack.closed


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("side", [pytest.param(208, id="208"), pytest.param(1024, id="1024")])
def test_read_slices_captured_in_a_cuda_graph_equal_the_plain_reads(side):
    """The main risk of the logits stream: host-to-device copies on a second stream inside a CUDA graph. The replay
    equals the plain reads bit for bit, reads the host memory again at each replay, and ends before close unlocks
    the pages."""
    count, group, device = 7, 2, torch.device("cuda")  # groups of 2 over 7 slices: a tail group of 1
    g = torch.Generator(device=device).manual_seed(7)
    first_values = torch.randn(count, side, side, generator=g, device=device).to(BF16)
    second_values = torch.randn(count, side, side, generator=g, device=device).to(BF16)
    stack = HostStack(count, side, BF16)
    stack.values().copy_(first_values.cpu())
    buffers = slice_buffers(stack, group, device)

    def step(positions, level):
        out = positions * level
        for _, _, slices in read_slices(stack, group, device, buffers=buffers):
            torch.cuda._sleep(200_000)  # a slow consumer: a load that overtook the last read of its buffer shows
            out = out + slices.float().sum(0)
        return out

    def want(values, positions, level):
        out = positions * level
        for first, stop in band_bounds(count, group):
            out = out + values[first:stop].float().sum(0)
        return out

    positions = torch.randn(side, side, generator=g, device=device)
    level = torch.tensor(1.5, device=device)
    plain = step(positions, level)
    graphed = graphed_denoiser(step, (side, side), device)
    replayed = graphed(positions, level)
    torch.cuda.synchronize()
    assert torch.equal(plain, want(first_values, positions, level))
    assert torch.equal(replayed, plain)
    stack.values().copy_(second_values.cpu())  # no copy is in flight after the synchronize
    replayed = graphed(positions, level)
    torch.cuda.synchronize()
    assert torch.equal(replayed, want(second_values, positions, level))
    graphed(positions, level)
    stack.close()  # it waits for the replay, which still reads the pages
    assert torch.cuda.current_stream().query() and stack.closed
