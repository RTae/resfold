"""The pair stream: passes of bands through a host grid.

A ``PairStream`` (``src/runtime/pair_stream.py``) moves a host grid through a device one pass at a time:
a read-only pass, an update pass that stores each band back, and a write-only pass that stores bands without
loading them. On a GPU every pass is a ``BandRing`` on the stream's own buffers, three at a prefetch of one band,
one more for each further band, and one without a prefetch. The CPU tests check the
band order, the values and the write-back with plain copies. The CUDA tests check the shared buffers and the
order of passes on the page-locked grid. The operations on a stream are tested against the
in-place operations in ``tests/core/models/af3/test_trunk_offload.py`` with AF3's conventions, and below with
the conventions of the Boltz-2, OpenFold3 and OpenDDE ports.

The tile schedule of triangle multiplication must give the values of the band schedule. On the CPU both run the
real stages' entries and transposes on an exact stand-in of the kernels (``tests/helpers/exact_trimul.py``), with a
tail slab, halves of two sizes and a mask with zeros, in both orientations. On a GPU both run the Triton kernels, and
the tile schedule must give the band schedule's bits at 1,024 and 2,048 tokens.
"""

import pytest
import torch

from src.kernels.triangle_multiplication import TriangleMultiplicationStages, TriangleMultiplicationWeights
from src.kernels.triattn_cute import CHAMPION_PRESET
from src.ops import triangle as triangle_ops
from src.ops.weights import (
    MSAAttentionWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TriangleAttentionWeights,
)
from src.runtime import pair_stream as pair_stream_ops
from src.runtime.host_grid import HostGrid, HostSlabs, band_bounds
from src.runtime.pair_stream import PairStream, tile_halves, triangle_multiplication
from tests.helpers.exact_trimul import exact_inputs, exact_stages  # noqa: F401  (fixture)

needs_cuda = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")


def _grid(values, *, pin):
    grid = HostGrid(values.shape[0], values.shape[2], values.dtype, pin=pin)
    grid.copy_from_dense(values)
    return grid


def _values(n, c=8, seed=0, dtype=torch.bfloat16):
    return torch.randn(n, n, c, generator=torch.Generator().manual_seed(seed)).to(dtype)


# ------------------------------------------------------------------ on the CPU


@pytest.mark.parametrize(("n", "band_rows"), [(13, 4)])
def test_a_stream_reads_updates_and_writes_every_band_on_the_cpu(n, band_rows):
    values = _values(n)
    grid = _grid(values, pin=False)
    stream = PairStream(grid, "cpu", band_rows)
    seen = [(start, stop) for start, stop, band in stream.read() if torch.equal(band, values[start:stop])]
    assert seen == band_bounds(n, band_rows)
    assert torch.equal(stream.whole(), values)
    for start, _, band in stream.update("columns"):
        band.add_(1.0 + start)  # each column band gets its own offset
    want = values.clone()
    for start, stop in band_bounds(n, band_rows):
        want[:, start:stop] += 1.0 + start
    assert torch.equal(grid.to_dense(), want)
    for start, stop, band in stream.write():
        band.fill_(float(start))
    want = torch.cat([torch.full((stop - start, n, 8), float(start)) for start, stop in band_bounds(n, band_rows)])
    assert torch.equal(grid.to_dense(), want.to(values.dtype))
    stream.write_whole(values)
    assert torch.equal(grid.to_dense(), values)
    grid.close()


def test_a_stream_updates_every_block_in_place_on_the_cpu():
    n = 40
    values = _values(n)
    grid = _grid(values, pin=False)
    stream = PairStream(grid, "cpu", 16)
    blocks = [(r0, r1, c0, c1) for r0, r1 in ((0, 24), (24, 40)) for c0, c1 in band_bounds(n, 16)]
    want = values.clone()
    for k, (r0, r1, c0, c1, block) in enumerate(stream.blocks(blocks)):
        assert torch.equal(block, values[r0:r1, c0:c1])
        block.add_(1.0 + k)
        want[r0:r1, c0:c1] += 1.0 + k
    assert torch.equal(grid.to_dense(), want)
    seen = [(r0, c0) for r0, _, c0, _, _ in stream.blocks(blocks[:2], write_back=False)]
    assert seen == [(0, 0), (0, 16)] and torch.equal(grid.to_dense(), want)
    grid.close()


def test_the_passes_of_a_stream_cannot_nest():
    grid = _grid(_values(9), pin=False)
    stream = PairStream(grid, "cpu", 4)
    with pytest.raises(RuntimeError, match="already running"):
        for _ in stream.read():
            for _ in stream.read():
                pass
    for _ in stream.read():  # the failed pass ended, so a new pass may start
        pass
    grid.close()
    with pytest.raises(ValueError, match="band_rows must be positive"):
        PairStream(grid, "cpu", 0)


def test_the_halves_of_the_tile_schedule_are_multiples_of_16():
    assert tile_halves(16384) == [(0, 8192), (8192, 16384)]
    assert tile_halves(80) == [(0, 48), (48, 80)]
    assert tile_halves(16) == [(0, 16)]


@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
def test_the_tile_schedule_gives_the_values_of_the_band_schedule_on_the_cpu(exact_stages, outgoing):  # noqa: F811
    """80 tokens: slabs of 32 and a tail slab of 16, halves of 48 and 32, and the band schedule in bands of 32."""
    n, c = 80, 16
    act, mask, w = exact_inputs(n, c, seed=3)
    kw = dict(outgoing=outgoing, contraction="triton", backend="triton", fast_variance=True)
    bands = _grid(act, pin=False)
    triangle_multiplication(PairStream(bands, "cpu", 16), mask, w, band_rows=32, **kw)
    tiles = _grid(act, pin=False)
    slabs = HostSlabs(n, c, act.dtype, slab=32, pin=False)
    triangle_multiplication(PairStream(tiles, "cpu", 16), mask, w, band_rows=None, slabs=slabs, **kw)
    stages = TriangleMultiplicationStages(w, act, fast_variance=True)
    whole = stages.update(act.clone(), mask, stages.operand(act, mask).view(c, n, n), outgoing=outgoing)
    assert torch.equal(bands.to_dense(), whole) and not torch.equal(whole, act)
    assert torch.equal(tiles.to_dense(), whole)
    b = stages.operand(act, mask).view(c, n, n)   # the slabs hold b, outgoing by rows j and incoming by columns i
    assert torch.equal(slabs.data[c * n * 32:c * n * 64], (b[:, 32:64] if outgoing else b[:, :, 32:64]).reshape(-1))
    slabs.close()


def test_the_tile_schedule_refuses_cublas_and_the_chained_round_trips(exact_stages):  # noqa: F811
    n, c = 32, 16
    act, mask, w = exact_inputs(n, c)
    grid = _grid(act, pin=False)
    stream = PairStream(grid, "cpu", 16)
    slabs = HostSlabs(n, c, act.dtype, slab=16, pin=False)
    kw = dict(outgoing=True, band_rows=None, contraction="triton", backend="triton", fast_variance=True, slabs=slabs)
    for change, match in ((dict(contraction="cublas"), "Triton contraction only"),
                          (dict(operand=torch.empty(c, n, n, dtype=act.dtype)), "chain none"),
                          (dict(after_band=lambda *band: None), "chain none"),
                          (dict(band_rows=32), "band_rows must be None or 16"),
                          (dict(slabs=HostSlabs(n + 16, c, act.dtype, slab=16, pin=False)), "must be open and hold"),
                          (dict(slabs=HostSlabs(n, c, act.dtype, slab=24, pin=False)), "multiple of 16")):
        with pytest.raises(ValueError, match=match):
            triangle_multiplication(stream, mask, w, **{**kw, **change})
    with pytest.raises(ValueError, match="Triton contraction only"):   # the PyTorch backend too
        triangle_multiplication(stream, mask, w, **{**kw, "backend": "torch", "contraction": "cublas"})
    assert torch.equal(grid.to_dense(), act)   # no refusal copied a band
    slabs.close()
    with pytest.raises(ValueError, match="must be open"):
        triangle_multiplication(stream, mask, w, **kw)


def test_the_stream_refuses_slabs_of_another_size_or_dtype_and_closed_slabs():
    n, c = 32, 16
    grid = HostGrid(n, c, torch.float32, pin=False)
    closed = HostSlabs(n, c, torch.float32, slab=16, pin=False)
    closed.close()
    try:
        for slabs in (HostSlabs(n + 16, c, torch.float32, slab=16, pin=False),
                      HostSlabs(n, 2 * c, torch.float32, slab=16, pin=False),
                      HostSlabs(n, c, torch.bfloat16, slab=16, pin=False), closed):
            with pytest.raises(ValueError, match="the slabs must be open and hold"):
                PairStream(grid, "cpu", 16, slabs=slabs)
            slabs.close()
        with HostSlabs(n, c, torch.float32, slab=16, pin=False) as slabs:
            assert PairStream(grid, "cpu", 16, slabs=slabs).slabs is slabs
    finally:
        grid.close()


# ------------------------------------------------------------------ on a GPU


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("rows", "depth", "axis"), [
    pytest.param(32, 1, "rows", id="32-1-rows"),
    pytest.param(32, 3, "columns", id="32-3-columns"),
])
def test_rings_on_shared_buffers_update_the_grid_in_order(axis, rows, depth):
    """Bands of 32 rows: seven, more than the buffers of any prefetch depth."""
    n, c = 208, 16
    values = _values(n, c, seed=2)
    grid = _grid(values, pin=True)
    stream = PairStream(grid, "cuda", rows, prefetch_depth=depth)
    for step in range(3):  # three passes on one set of buffers: each must see the stores of the last
        for start, _, band in stream.update(axis):
            band.mul_(2).add_(start + step)
    torch.cuda.synchronize()
    want = values.cuda()
    for step in range(3):
        for start, stop in band_bounds(n, rows):
            view = want[start:stop] if axis == "rows" else want[:, start:stop]
            view.mul_(2).add_(start + step)
    assert torch.equal(grid.to_dense(), want.cpu())
    buffers = [buf.data_ptr() for buf in stream._buffers]
    assert len(buffers) == (depth + 2 if depth else 1)
    assert torch.equal(stream.whole(), want)
    assert [buf.data_ptr() for buf in stream._buffers] == buffers  # no pass made new buffers
    for start, stop, band in stream.update("rows", 208):  # a wider band grows the buffers once
        band.zero_()
    torch.cuda.synchronize()
    assert stream._buffers[0].numel() == n * n * c and not grid.to_dense().any()
    grid.close()


def _trimul_weights(c, seed):
    """Random weights in the stored layouts, rounded to BF16, with unit LayerNorm scales and zero offsets."""
    g = torch.Generator().manual_seed(seed)

    def matrix(rows, cols):
        return (torch.randn(rows, cols, generator=g) * 0.2).to(torch.bfloat16).cuda().float()

    ones, zeros = torch.ones(c, device="cuda"), torch.zeros(c, device="cuda")
    return TriangleMultiplicationWeights(ones, zeros, matrix(c, 2 * c), matrix(c, 2 * c), ones, zeros, matrix(c, c),
                                         matrix(c, c))


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("n", "outgoing"), [
    pytest.param(1024, True, id="1024-outgoing"),
    pytest.param(1024, False, id="1024-incoming"),
    pytest.param(2048, True, id="2048-outgoing"),
    pytest.param(2048, False, id="2048-incoming"),
])
def test_the_tile_schedule_gives_the_bits_of_the_band_schedule(n, outgoing):
    """AF3's 128 channels in BF16, slabs of 256 tokens, the band schedule in bands of 256, and a mask with zeros."""
    c = 128
    values = _values(n, c, seed=5)
    mask = (torch.rand(n, n, generator=torch.Generator().manual_seed(6)) > 0.1).to(torch.bfloat16).cuda()
    w = _trimul_weights(c, seed=7)
    kw = dict(outgoing=outgoing, contraction="triton", backend="triton", fast_variance=True)
    bands = _grid(values, pin=True)
    triangle_multiplication(PairStream(bands, "cuda", 128), mask, w, band_rows=256, **kw)
    tiles = _grid(values, pin=True)
    with HostSlabs(n, c) as slabs:
        triangle_multiplication(PairStream(tiles, "cuda", 128), mask, w, band_rows=None, slabs=slabs, **kw)
        torch.cuda.synchronize()
    want = bands.release()
    assert not torch.equal(want.view(torch.int16), values.view(torch.int16))
    assert torch.equal(tiles.release().view(torch.int16), want.view(torch.int16))


def test_tile_halves_parts_and_copy_stream_on_cpu():
    parts = tile_halves(32768, parts=22)
    assert len(parts) >= 22
    assert all((stop - start) <= 1504 for start, stop in parts)
    assert all((stop - start) % 16 == 0 for start, stop in parts[:-1])
    assert parts[0][0] == 0 and parts[-1][1] == 32768

    grid = _grid(_values(12), pin=False)
    try:
        stream = PairStream(grid, "cpu", 4)
        assert callable(stream.copy_stream)
    finally:
        grid.close()


def test_streamed_pair_logits_and_cute_single_dispatch_prepare_finish_on_cpu(monkeypatch):
    g = torch.Generator().manual_seed(91)
    n, cz, cs, heads, dim = 10, 16, 16, 2, 8
    hd = heads * dim
    pair0 = torch.randn(n, n, cz, generator=g) * 0.3
    single = torch.randn(n, cs, generator=g) * 0.3
    msa = torch.randn(3, n, cs, generator=g) * 0.3
    msa_mask = torch.ones(3, n)
    pair_mask = torch.ones(n, n)
    seq_mask = torch.ones(n)
    grid = _grid(pair0.to(torch.bfloat16), pin=False)
    stream = PairStream(grid, "cpu", 4)
    try:
        w_logits = PairLogitsWeights(torch.ones(cz), torch.zeros(cz), torch.randn(cz, heads, generator=g) * 0.2)
        w_attn = PairBiasAttentionWeights(
            norm_scale=torch.ones(cs),
            norm_offset=torch.zeros(cs),
            q=torch.randn(cs, hd, generator=g) * 0.2,
            q_bias=torch.randn(hd, generator=g) * 0.1,
            k=torch.randn(cs, hd, generator=g) * 0.2,
            v=torch.randn(cs, hd, generator=g) * 0.2,
            gate=torch.randn(cs, hd, generator=g) * 0.2,
            output=torch.randn(hd, cs, generator=g) * 0.2,
            num_heads=heads,
        )
        logits_full = pair_stream_ops.pair_logits(
            stream, w_logits, backend="torch", fast_variance=False, dtype=single.dtype
        )
        from src.ops import attention as attention_ops

        want_single = attention_ops.pair_bias_attention(
            single.clone(), seq_mask, logits_full, w_attn, backend="torch", fast_variance=False, mask_mode="additive"
        )
        got_single = pair_stream_ops.pair_bias_attention(
            w_attn, single.clone(), seq_mask, stream, w_logits,
            backend="torch", logits_fast_variance=False, attention_fast_variance=False, mask_mode="additive",
        )
        torch.testing.assert_close(got_single, want_single, atol=1e-5, rtol=1e-5)

        w_msa = MSAAttentionWeights(
            norm_scale=torch.ones(cs), norm_offset=torch.zeros(cs), pair_logits=w_logits,
            v=torch.randn(cs, heads, dim, generator=g) * 0.2, gate=torch.randn(cs, hd, generator=g) * 0.2,
            output=torch.randn(hd, cs, generator=g) * 0.2,
        )
        want_msa = pair_stream_ops.msa_attention(
            msa, msa_mask, stream, w_msa, backend="torch", fast_variance=True, mask_mode="max_additive",
            stream_logits=False,
        )
        got_msa = pair_stream_ops.msa_attention(
            msa, msa_mask, stream, w_msa, backend="torch", fast_variance=True, mask_mode="max_additive",
            stream_logits=True,
        )
        torch.testing.assert_close(got_msa, want_msa, atol=1e-5, rtol=1e-5)

        # Verify single prepare_bias + single finish per triangle_attention call even across multiple bands.
        calls = {"prepare": 0, "update": 0, "finish": 0, "cute_arg": None}

        class FakeBands:
            def __init__(self, pair_mask, w, *, cute_fp16=None, **kw):
                calls["cute_arg"] = cute_fp16

            def new_bias(self, n_, dev):
                return torch.zeros(heads, n_, n_)

            def bias_rows(self, band, bias, start):
                pass

            def prepare_bias(self, bias, *, transpose=False):
                calls["prepare"] += 1
                calls["transpose"] = transpose
                return {"staged": True}

            def update(self, band, start, bias, *, transpose):
                assert isinstance(bias, dict) and bias["staged"]
                calls["update"] += 1

            def finish(self):
                calls["finish"] += 1

        monkeypatch.setattr(triangle_ops, "TriangleAttentionBands", FakeBands)
        w_tri = TriangleAttentionWeights(
            torch.ones(cz), torch.zeros(cz), torch.randn(cz, heads, generator=g),
            torch.randn(cz, hd, generator=g), torch.randn(cz, hd, generator=g),
            torch.randn(cz, hd, generator=g), torch.randn(cz, hd, generator=g),
            torch.randn(hd, cz, generator=g), heads,
        )
        pair_stream_ops.triangle_attention(
            stream, pair_mask, w_tri, transpose=False, band_rows=4, backend="torch",
            fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True,
            mask_mode="where", cute_fp16=CHAMPION_PRESET,
        )
        assert calls == {"prepare": 1, "transpose": False, "update": 3, "finish": 1, "cute_arg": CHAMPION_PRESET}
    finally:
        grid.close()


@pytest.mark.parametrize("outgoing", [True, False], ids=["outgoing", "incoming"])
def test_pair_stream_padded_operand_parity_on_cpu(exact_stages, monkeypatch, outgoing):  # noqa: F811
    """Non-contiguous ceil8-padded ``new_operand`` views match dense operand parity across stream & chain."""
    n, c = 22, 16  # 22 % 8 != 0
    act, mask, w = exact_inputs(n, c, seed=11)

    def _padded_new_operand(self, n_, device):
        n_pad = ((n_ + 7) // 8) * 8
        buf = torch.empty((self.w.ln_scale.shape[0], n_, n_pad), device=device, dtype=self._dtype)
        buf[:, :, n_:].zero_()
        return buf[:, :, :n_]

    kw = dict(outgoing=outgoing, contraction="triton", backend="triton", fast_variance=True)
    ref_grid = _grid(act, pin=False)
    triangle_multiplication(PairStream(ref_grid, "cpu", 8), mask, w, band_rows=16, **kw)

    monkeypatch.setattr(TriangleMultiplicationStages, "new_operand", _padded_new_operand)
    pad_grid = _grid(act, pin=False)
    chain_stream = PairStream(pad_grid, "cpu", 8)
    builder = pair_stream_ops.TriangleOperand(chain_stream, w, mask, contraction="triton", backend="triton", fast_variance=True)
    for start, stop, band in chain_stream.read():
        builder.add(start, stop, band, "rows")
    operand_b = builder.finish()
    assert not operand_b.is_contiguous() and operand_b.stride(1) == 24
    triangle_multiplication(chain_stream, mask, w, band_rows=16, operand=operand_b, **kw)

    pad_auto_grid = _grid(act, pin=False)
    triangle_multiplication(PairStream(pad_auto_grid, "cpu", 8), mask, w, band_rows=16, **kw)

    try:
        assert torch.equal(pad_grid.to_dense(), ref_grid.to_dense())
        assert torch.equal(pad_auto_grid.to_dense(), ref_grid.to_dense())
    finally:
        ref_grid.close()
        pad_grid.close()
        pad_auto_grid.close()
