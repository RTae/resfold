"""The copy and wait events of the host grid (``src/runtime/offload_events.py``), item 4 of the speed gate.

Without a recorder the host grid makes no timing event and calls no timer. Stand-in streams and bands run the GPU path
of the copies and the ring on the CPU, in both orientations and both layouts, with a tail band and a ring of one band.
The summary's sums and its union of copy intervals, and each item's copies and rates, are checked on fake events with
set times. A block ring names its blocks as tiles, and the blocks of whole rows as bands. The CUDA tests skip without
CUDA.
"""


import pytest
import torch

from src.runtime import host_grid as hg
from src.runtime.offload_events import (
    BANDS,
    RING_KINDS,
    Recorder,
    band_position,
    get_recorder,
    set_recorder,
)
from tests.conftest import REPO as ROOT

BITS = ROOT / "benchmarks" / "accuracy" / "bits.sh"
CUDA = torch.cuda.is_available()


class FakeEvent:
    """A timing event whose time, in ms, the test's clock sets when it is recorded. ``made`` counts every event and
    ``timed`` the timing events only: the host grid's GPU path makes plain events whether a recorder is set or not."""

    clock = [0.0]
    made = 0
    timed = 0

    def __init__(self, enable_timing=False):
        FakeEvent.made += 1
        FakeEvent.timed += bool(enable_timing)
        self.enable_timing, self.t = enable_timing, None

    def record(self, stream=None):
        self.t = FakeEvent.clock[0]

    def elapsed_time(self, end):
        return end.t - self.t


def at(ms):
    FakeEvent.clock[0] = ms
    event = FakeEvent(enable_timing=True)
    event.record()
    return event


@pytest.fixture(autouse=True)
def no_recorder():
    """Each test starts and ends without a recorder."""
    set_recorder(None)
    FakeEvent.made = FakeEvent.timed = 0
    FakeEvent.clock[0] = 0.0
    yield
    set_recorder(None)


def test_the_recorder_is_off_by_default():
    assert get_recorder() is None
    recorder = Recorder(FakeEvent)
    assert set_recorder(recorder) is None and get_recorder() is recorder
    assert set_recorder(None) is recorder and get_recorder() is None


@pytest.mark.parametrize(("k", "count", "band"), [(0, 1, "first"), (1, 4, "inner"), (3, 4, "last")])
def test_each_band_has_its_position(k, count, band):
    assert band_position(k, count) == band


def test_the_summary_sums_each_phase_on_fake_events():
    FakeEvent.clock[0] = 0.0
    recorder = Recorder(FakeEvent)
    recorder.phase("trunk")                                   # the origin, at 0 ms
    gib = 2**30
    recorder.copy("load", at(0.0), at(1000.0), gib)          # loads 0-1 s and 0.5-2 s overlap
    recorder.copy("load", at(500.0), at(2000.0), gib)
    recorder.copy("store", at(1500.0), at(2500.0), gib // 2)  # a store 1.5-2.5 s overlaps the second load
    recorder.stall("read_only", "first", at(0.0), at(100.0))
    recorder.stall("update", "inner", at(200.0), at(250.0))
    recorder.stall("update", "inner", at(300.0), at(310.0))
    recorder.stall("update", "last", at(400.0), at(420.0))
    recorder.stall("update", "end", at(2500.0), at(2600.0))
    recorder.host_wait(0.25)
    recorder.page_lock(0.75)
    recorder.phase("diffusion")
    recorder.copy("load", at(3000.0), at(3200.0), gib)
    recorder.phase("confidence")
    out = recorder.summary()
    assert list(out) == ["trunk", "diffusion", "confidence"]
    trunk = out["trunk"]
    assert trunk["copy_s"] == pytest.approx(2.5)               # the union of 0-1, 0.5-2 and 1.5-2.5 s
    assert trunk["load_s"] == pytest.approx(2.0) and trunk["store_s"] == pytest.approx(1.0)
    assert trunk["stall"] == {"read_only": {"first": pytest.approx(0.1), "inner": 0.0, "last": 0.0},
                              "update": {"first": 0.0, "inner": pytest.approx(0.06), "last": pytest.approx(0.02)}}
    assert trunk["stall_s"] == pytest.approx(0.18)
    assert trunk["ring_end_wait_s"] == pytest.approx(0.1)
    assert (trunk["host_wait_s"], trunk["page_lock_s"]) == (0.25, 0.75)
    assert (trunk["loads"], trunk["stores"]) == (2, 1)
    assert (trunk["gib_loaded"], trunk["gib_stored"]) == (2.0, 0.5)
    assert out["diffusion"]["copy_s"] == pytest.approx(0.2) and out["diffusion"]["loads"] == 1
    empty = out["confidence"]
    assert empty["copy_s"] == 0.0 and empty["loads"] == 0 and empty["stall_s"] == 0.0
    assert set(empty) == {"copy_s", "load_s", "store_s", "stall_s", "stall", "ring_end_wait_s", "host_wait_s",
                          "page_lock_s", "loads", "stores", "gib_loaded", "gib_stored"}
    assert set(empty["stall"]) == set(RING_KINDS) and all(set(v) == set(BANDS) for v in empty["stall"].values())


def test_each_item_and_kind_has_its_own_copies_and_rates_on_fake_events():
    recorder = Recorder(FakeEvent)
    recorder.phase("trimul")
    gib = 2**30
    recorder.copy("load", at(0.0), at(1000.0), gib, item="tile")       # 1 GiB/s
    recorder.copy("load", at(500.0), at(1000.0), gib, item="tile")     # 2 GiB/s, inside the first copy
    recorder.copy("load", at(1000.0), at(1250.0), gib, item="slab")    # 4 GiB/s
    recorder.copy("store", at(1000.0), at(2000.0), 2 * gib)            # a band by default, 2 GiB/s
    items = recorder.items()["trimul"]
    assert set(items) == {("tile", "load"), ("slab", "load"), ("band", "store")}
    tile = items[("tile", "load")]
    assert (tile["copies"], tile["gib"]) == (2, 2.0)
    assert tile["copy_s"] == pytest.approx(1.0) and tile["gib_per_s"] == pytest.approx(2.0)
    assert tile["min_gib_per_s"] == pytest.approx(1.0) and tile["median_gib_per_s"] == pytest.approx(1.5)
    assert items[("slab", "load")]["min_gib_per_s"] == pytest.approx(4.0)
    assert items[("band", "store")]["gib_per_s"] == pytest.approx(2.0)
    assert recorder.summary()["trimul"]["gib_loaded"] == pytest.approx(3.0)   # the summary counts every item
    with pytest.raises(ValueError, match="moves one of"):
        recorder.copy("load", at(0.0), at(1.0), gib, item="grid")


# ---- the GPU path on the CPU: stand-in streams and bands ------------------------------------------------------


class FakeStream:
    """A CUDA stream stand-in. Each wait moves the fake clock by 1 ms, so a recorded wait lasts 1 ms."""

    def wait_event(self, event):
        FakeEvent.clock[0] += 1.0

    def wait_stream(self, stream):
        FakeEvent.clock[0] += 1.0

    def synchronize(self):
        pass


class CudaBand:
    """A CPU tensor that reports the device cuda:0, so ``HostGrid._copy`` and ``BandRing`` take their GPU path."""

    device = torch.device("cuda", 0)

    def __init__(self, t):
        self.t = t

    shape = property(lambda self: self.t.shape)
    dtype = property(lambda self: self.t.dtype)
    ndim = property(lambda self: self.t.ndim)

    def numel(self):
        return self.t.numel()

    def is_contiguous(self):
        return self.t.is_contiguous()

    def __getitem__(self, key):
        return CudaBand(self.t[key])

    def view(self, *shape):
        return CudaBand(self.t.view(*shape))

    def record_stream(self, stream):
        pass


@pytest.fixture
def gpu_path(monkeypatch):
    """Run the host grid's GPU path on the CPU: fake events and streams, and each GPU copy as the CPU copy of the same
    segments (``_run_cpu``, which checks the geometry of the GPU copies). A copy lasts 0.5 ms on the fake clock."""
    streams = {"load": FakeStream(), "store": FakeStream(), "compute": FakeStream()}
    run_cpu, as_bytes = hg._run_cpu, hg._bytes

    def run_cuda(host, band, segments, to_band, stream):
        FakeEvent.clock[0] += 0.5
        run_cpu(host, band, segments, to_band)

    monkeypatch.setattr(torch.cuda, "Event", FakeEvent)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: streams["compute"])
    monkeypatch.setattr(hg.HostGrid, "stream", lambda self, direction, device=None: streams[direction])
    monkeypatch.setattr(hg, "_bytes", lambda band: as_bytes(band.t if isinstance(band, CudaBand) else band))
    monkeypatch.setattr(hg, "_run_cuda", run_cuda)
    return streams


N, CHANNELS = 64, 4


def stand_in_ring(layout, axis, rows, write_back, depth=1):
    """One ``BandRing`` pass on the stand-ins over a bf16 grid of ``N`` rows, ``depth`` bands of prefetch. Each band
    computes ``2 * x + 1``. It returns the grid's values, the values the pass must leave, and the ring's band bounds."""
    grid = hg.HostGrid(N, CHANNELS, torch.bfloat16, layout=layout, tile=8, pin=False)
    start = torch.randn(N, N, CHANNELS, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    grid.copy_from_dense(start)
    numel = rows * N * CHANNELS
    count = hg.ring_buffers(write_back, depth)
    buffers = [CudaBand(torch.zeros(numel, dtype=torch.bfloat16)) for _ in range(count)]
    ring = hg.BandRing(grid, axis, rows, "cuda:0", write_back=write_back, buffers=buffers, prefetch_depth=depth)
    for _, _, band in ring:
        band.t.mul_(2).add_(1)
    want = start * 2 + 1 if write_back else start
    return grid.release(), want, ring.bounds


@pytest.mark.parametrize(("depth", "layout", "axis", "rows", "write_back"), [
    pytest.param(0, "rows", "columns", 16, False, id="0-rows-columns-16-False"),
    pytest.param(1, "rows", "rows", 24, True, id="1-rows-rows-24-True"),
])
def test_without_a_recorder_the_gpu_path_makes_no_timing_event(gpu_path, layout, axis, rows, write_back, depth):
    values, want, _ = stand_in_ring(layout, axis, rows, write_back, depth)
    assert torch.equal(values.view(torch.int16), want.view(torch.int16))
    assert FakeEvent.made > 0          # the GPU path ran: its plain events of each copy and each computed band
    assert FakeEvent.timed == 0        # and it made no timing event


@pytest.mark.parametrize(("depth", "layout", "axis", "rows", "write_back"), [
    pytest.param(1, "rows", "rows", 24, True, id="1-rows-rows-24-True"),
    pytest.param(3, "rows", "columns", 64, False, id="3-rows-columns-64-False"),
])
def test_with_a_recorder_the_gpu_path_records_each_copy_and_wait(gpu_path, layout, axis, rows, write_back, depth):
    recorder = Recorder(FakeEvent)
    set_recorder(recorder)
    recorder.phase("trunk")
    values, want, bounds = stand_in_ring(layout, axis, rows, write_back, depth)
    assert torch.equal(values.view(torch.int16), want.view(torch.int16))   # the recorder changes no byte
    trunk = recorder.summary()["trunk"]
    count, grid_gib = len(bounds), N * N * CHANNELS * 2 / 2**30
    assert trunk["loads"] == count and trunk["gib_loaded"] == pytest.approx(grid_gib)
    assert trunk["stores"] == (count if write_back else 0)
    assert trunk["gib_stored"] == pytest.approx(grid_gib if write_back else 0.0)
    assert trunk["load_s"] == pytest.approx(0.5e-3 * count)              # each copy lasts 0.5 ms on the fake clock
    kind = "update" if write_back else "read_only"
    positions = [band for _, ring, band, _, _ in recorder._stalls if ring == kind]
    assert positions == [band_position(k, count) for k in range(count)] + ["end"]
    stall = trunk["stall"][kind]
    assert stall["first"] == pytest.approx(1e-3) and stall["inner"] == pytest.approx(1e-3 * max(count - 2, 0))
    assert stall["last"] == pytest.approx(1e-3 if count > 1 else 0.0)
    assert trunk["ring_end_wait_s"] == pytest.approx(1e-3 * (1 + write_back))   # its load stream, and its store's


def test_a_block_ring_names_its_tiles_and_its_bands(gpu_path):
    recorder = Recorder(FakeEvent)
    set_recorder(recorder)
    recorder.phase("trimul")
    grid = hg.HostGrid(N, CHANNELS, torch.bfloat16, pin=False)
    start = torch.randn(N, N, CHANNELS, generator=torch.Generator().manual_seed(4)).to(torch.bfloat16)
    grid.copy_from_dense(start)
    tiles = [(r0, r1, c0, c1) for r0, r1 in ((0, 32), (32, 64)) for c0, c1 in ((0, 16), (16, 64))]
    for blocks in (tiles, [(0, 16, 0, N), (16, 64, 0, N)]):
        buffers = [CudaBand(torch.zeros(48 * N * CHANNELS, dtype=torch.bfloat16)) for _ in range(3)]
        for *_, block in hg.BlockRing(grid, blocks, "cuda:0", buffers=buffers):
            block.t.mul_(2).add_(1)
    assert torch.equal(grid.release().view(torch.int16), ((start * 2 + 1) * 2 + 1).view(torch.int16))
    items = recorder.items()["trimul"]
    grid_gib = N * N * CHANNELS * 2 / 2**30
    assert items[("tile", "load")]["copies"] == 4 and items[("tile", "store")]["gib"] == pytest.approx(grid_gib)
    assert items[("band", "load")]["copies"] == 2 and items[("band", "store")]["gib"] == pytest.approx(grid_gib)


# ---- CUDA: the recorder changes no byte -------------------------------------------------------------------------


class TimingCounter:
    """torch.cuda.Event that counts the timing events made."""

    made = 0
    real = torch.cuda.Event

    def __new__(cls, *args, enable_timing=False, **kwargs):
        if enable_timing:
            TimingCounter.made += 1
        return TimingCounter.real(*args, enable_timing=enable_timing, **kwargs)


def ring_pass(axis, rows, write_back):
    """One ``BandRing`` pass on the GPU over a bf16 grid of ``N`` rows: its values and its band bounds."""
    grid = hg.HostGrid(N, CHANNELS, torch.bfloat16)
    start = torch.randn(N, N, CHANNELS, generator=torch.Generator().manual_seed(1)).to(torch.bfloat16)
    grid.copy_from_dense(start)
    ring = hg.BandRing(grid, axis, rows, "cuda", write_back=write_back)
    for _, _, band in ring:
        band.mul_(2).add_(1)
    torch.cuda.synchronize()
    return grid.release(), ring.bounds


@pytest.mark.cuda
@pytest.mark.skipif(not CUDA, reason="needs CUDA")
@pytest.mark.parametrize(("axis", "rows", "write_back"), [
    pytest.param("rows", 24, True, id="rows-24-True"),
    pytest.param("columns", 16, False, id="columns-16-False"),
])
def test_a_band_ring_gives_the_same_bytes_with_and_without_the_recorder(monkeypatch, axis, rows, write_back):
    monkeypatch.setattr(torch.cuda, "Event", TimingCounter)
    TimingCounter.made = 0
    plain, bounds = ring_pass(axis, rows, write_back)
    assert TimingCounter.made == 0           # no recorder: no timing event
    recorder = Recorder()
    set_recorder(recorder)
    recorder.phase("trunk")
    timed, _ = ring_pass(axis, rows, write_back)
    torch.cuda.synchronize()
    set_recorder(None)
    assert torch.equal(plain.view(torch.int16), timed.view(torch.int16))
    assert TimingCounter.made > 0
    trunk = recorder.summary()["trunk"]
    count, grid_gib = len(bounds), N * N * CHANNELS * 2 / 2**30
    assert trunk["loads"] == count and trunk["gib_loaded"] == pytest.approx(grid_gib)
    assert trunk["stores"] == (count if write_back else 0)
    assert trunk["gib_stored"] == pytest.approx(grid_gib if write_back else 0.0)
    kind = "update" if write_back else "read_only"
    positions = [band for _, ring, band, _, _ in recorder._stalls if ring == kind]
    assert positions == [band_position(k, count) for k in range(count)] + ["end"]
    assert trunk["stall"][kind]["first"] >= 0.0 and trunk["ring_end_wait_s"] >= 0.0


def test_overhead_tracks_kernel_pack_unpack_and_cpu_staging():
    class _MsEvent:
        def __init__(self, ms: float = 0.0, enable_timing: bool = True) -> None:
            del enable_timing
            self.ms = ms

        def record(self, _stream=None) -> None:
            return None

        def elapsed_time(self, other: "_MsEvent") -> float:
            return other.ms - self.ms

    rec = Recorder(_MsEvent)
    rec.phase("trunk")
    rec.kernel("pack", _MsEvent(1.0), _MsEvent(5.5))
    rec.kernel("unpack", _MsEvent(10.0), _MsEvent(12.25))
    rec.kernel("unpack_hi", _MsEvent(20.0), _MsEvent(21.25))
    rec.phase("diffusion")
    rec.cpu_pack(0.015)
    rec.cpu_pack(0.025)
    rec.cpu_pack(-1.0)  # negative durations are clamped at zero

    with pytest.raises(ValueError, match="a kernel is one of"):
        rec.kernel("bogus", _MsEvent(0.0), _MsEvent(1.0))

    summary_keys = set(rec.summary()["trunk"].keys())
    assert summary_keys == {
        "copy_s",
        "load_s",
        "store_s",
        "stall_s",
        "stall",
        "ring_end_wait_s",
        "host_wait_s",
        "page_lock_s",
        "loads",
        "stores",
        "gib_loaded",
        "gib_stored",
    }

    ov = rec.overhead()
    assert ov["trunk"]["pack_s"] == pytest.approx(0.0045)
    assert ov["trunk"]["unpack_s"] == pytest.approx(0.00225)
    assert ov["trunk"]["unpack_hi_s"] == pytest.approx(0.00125)
    assert ov["trunk"]["quant_s"] == pytest.approx(0.008)
    assert ov["trunk"]["pack_calls"] == 1
    assert ov["trunk"]["unpack_calls"] == 1
    assert ov["trunk"]["unpack_hi_calls"] == 1
    assert ov["trunk"]["cpu_pack_s"] == 0.0

    assert ov["diffusion"]["cpu_pack_s"] == pytest.approx(0.04)
    assert ov["diffusion"]["quant_s"] == 0.0

    tl = rec.timeline({"trunk": "trunk_mapped", "diffusion": "diff_mapped"})
    assert len(tl["copies"]) == 0
    assert len(tl["kernels"]) == 3
    assert [k["phase"] for k in tl["kernels"]] == ["trunk_mapped", "trunk_mapped", "trunk_mapped"]
    assert [k["kind"] for k in tl["kernels"]] == ["pack", "unpack", "unpack_hi"]
    assert tl["kernels"][0]["start_s"] == pytest.approx(0.001)
    assert tl["kernels"][0]["end_s"] == pytest.approx(0.0055)
    assert tl["stalls"] == []
    assert tl["computes"] == []

    rec.phase("trunk")
    rec.compute("band", _MsEvent(12.5), _MsEvent(19.5))
    rec.phase("diffusion")
    rec.compute("diffusion", _MsEvent(30.0), _MsEvent(45.0))
    with pytest.raises(ValueError, match="a compute interval is one of"):
        rec.compute("bogus", _MsEvent(0.0), _MsEvent(1.0))

    tl2 = rec.timeline({"trunk": "trunk_mapped", "diffusion": "diff_mapped"})
    assert len(tl2["computes"]) == 2
    assert [(c["phase"], c["kind"]) for c in tl2["computes"]] == [
        ("trunk_mapped", "band"),
        ("diff_mapped", "diffusion"),
    ]
    assert tl2["computes"][0]["start_s"] == pytest.approx(0.0125)
    assert tl2["computes"][0]["end_s"] == pytest.approx(0.0195)


def test_band_ring_records_compute_spans_when_enabled_and_skips_when_disabled(gpu_path):
    recorder = Recorder(FakeEvent)
    set_recorder(recorder)
    recorder.phase("trunk")
    grid = hg.HostGrid(N, CHANNELS, torch.bfloat16, pin=False)
    grid.copy_from_dense(torch.zeros(N, N, CHANNELS, dtype=torch.bfloat16))
    buffers = [CudaBand(torch.zeros(32 * N * CHANNELS, dtype=torch.bfloat16)) for _ in range(3)]
    for _, _, band in hg.BandRing(grid, "rows", 32, "cuda:0", write_back=True, buffers=buffers):
        FakeEvent.clock[0] += 2.0
        band.t.add_(1)
    tl = recorder.timeline()
    assert len(tl["computes"]) == 2
    assert all(c["kind"] == "band" and c["end_s"] - c["start_s"] == pytest.approx(2e-3) for c in tl["computes"])

    rec_off = Recorder(FakeEvent)
    set_recorder(rec_off)
    rec_off.phase("trunk")
    for _, _, band in hg.BandRing(
        grid, "rows", 32, "cuda:0", write_back=True, buffers=buffers, record_compute=False
    ):
        FakeEvent.clock[0] += 2.0
        band.t.add_(1)
    assert rec_off.timeline()["computes"] == []
    grid.close()
