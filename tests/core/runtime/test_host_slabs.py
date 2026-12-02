"""The slabs of operand ``b`` in host memory (``HostSlabs``), for the tile schedule of triangle multiplication.

A slab of tokens holds its share of ``b`` as one run of memory, after the slab before it, and copies as one plain copy.
The CPU tests check the geometry, the round trip of both orientations' shapes with a tail slab, and the refusals.
Stand-ins of the GPU path check that a slab ring loads every slab on the stream that the caller passes, and that the
slabs then wait for that stream when they close.
"""

import pytest
import torch

from src.runtime import host_grid as hg

N, C, SLAB = 40, 4, 16   # three slabs: 16, 16 and a tail of 8


def _values(seed):
    return torch.randn(C, N, N, generator=torch.Generator().manual_seed(seed)).to(torch.bfloat16)


def _filled(b, outgoing):
    """Slabs that hold ``b``: each slab's share as a band of rows (outgoing) or of columns (incoming) builds it."""
    slabs = hg.HostSlabs(N, C, slab=SLAB, pin=False)
    for start, stop in slabs.bounds:
        share = b[:, start:stop] if outgoing else b[:, :, start:stop]
        slabs.store(start, stop, share.contiguous().view(C, -1))
    return slabs


def test_each_slab_is_one_plain_copy_after_the_slab_before_it():
    slabs = hg.HostSlabs(N, C, slab=SLAB, pin=False)
    token = C * N * 2
    assert slabs.bounds == [(0, 16), (16, 32), (32, 40)]
    assert slabs.nbytes == C * N * N * 2
    assert slabs.segments(16, 32) == (hg.Segment(16 * token, 16 * token, 0, 16 * token, 16 * token, 1),)
    assert slabs.segments(32, 40) == (hg.Segment(32 * token, 8 * token, 0, 8 * token, 8 * token, 1),)
    assert slabs.slab_shape(32, 40, outgoing=True) == (C, 8, N)
    assert slabs.slab_shape(32, 40, outgoing=False) == (C, N, 8)
    for start, stop in ((8, 24), (16, 30), (40, 48), (-16, 0)):
        with pytest.raises(ValueError, match="no slab"):
            slabs.segments(start, stop)
    with pytest.raises(ValueError, match="contiguous"):
        slabs.load(0, 16, torch.empty(C, 16, N + 1, dtype=torch.bfloat16))
    with pytest.raises(ValueError, match="contiguous"):
        slabs.load(0, 16, torch.empty(C, N, 16, dtype=torch.bfloat16).transpose(1, 2))
    slabs.close()
    with pytest.raises(RuntimeError, match="closed"):
        slabs.load(0, 16, torch.empty(C, 16, N, dtype=torch.bfloat16))


@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
def test_the_slabs_hold_each_share_and_read_back_in_order(outgoing):
    b = _values(1)
    slabs = _filled(b, outgoing)
    flat = slabs.data.view(-1)
    buffers = [torch.zeros(C * SLAB * N, dtype=torch.bfloat16) for _ in range(2)]
    seen = []
    for start, stop, slab in hg.read_slabs(slabs, "cpu", outgoing=outgoing, buffers=buffers):
        want = b[:, start:stop] if outgoing else b[:, :, start:stop]
        assert torch.equal(slab, want)
        assert torch.equal(flat[C * N * start:C * N * stop], want.reshape(-1))   # slab after slab, one run each
        seen.append((start, stop))
    assert seen == [(0, 16), (16, 32), (32, 40)]
    slabs.close()


# ---- the GPU path on the CPU ---------------------------------------------------------------------------------


class Event:
    def record(self, stream=None):
        pass


class Stream:
    def __init__(self, name, log):
        self.name, self.log = name, log

    def wait_event(self, event):
        pass

    def wait_stream(self, stream):
        pass

    def synchronize(self):
        self.log.append(f"synchronize {self.name}")


class CudaBand:
    """A CPU tensor that reports the device cuda:0, so the copies and the ring take their GPU path."""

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


@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
def test_a_slab_ring_loads_on_the_stream_it_is_given_and_close_waits_for_it(monkeypatch, outgoing):
    log = []
    own = {"load": Stream("own-load", log), "store": Stream("own-store", log)}
    grid_load = Stream("grid-load", log)
    run_cpu, as_bytes = hg._run_cpu, hg._bytes

    def run_cuda(host, band, segments, to_band, stream):
        log.append(f"copy on {stream.name}")
        run_cpu(host, band, segments, to_band)

    monkeypatch.setattr(torch.cuda, "Event", Event)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda device=None: Stream("compute", log))
    monkeypatch.setattr(hg.HostTensor, "stream", lambda self, direction, device=None: own[direction])
    monkeypatch.setattr(hg, "_bytes", lambda band: as_bytes(band.t if isinstance(band, CudaBand) else band))
    monkeypatch.setattr(hg, "_run_cuda", run_cuda)
    b = _values(2)
    slabs = _filled(b, outgoing)
    buffers = [CudaBand(torch.zeros(C * SLAB * N, dtype=torch.bfloat16)) for _ in range(2)]
    for start, stop, slab in hg.read_slabs(slabs, "cuda:0", outgoing=outgoing, buffers=buffers, stream=grid_load):
        assert torch.equal(slab.t, b[:, start:stop] if outgoing else b[:, :, start:stop])
    assert log == ["copy on grid-load"] * 3
    slabs._finalizer = None   # the slabs were never page-locked
    slabs.close()
    assert log[3:] == ["synchronize grid-load"]   # the stand-in streams of the slabs' own are not in their list
