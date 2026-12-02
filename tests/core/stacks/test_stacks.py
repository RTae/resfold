"""The shared trunk stacks of ``src/stacks/``: the block orders on random typed weights, with no model package.

``stacks.gpu`` must run the operations of a block in their order with the values of a ``TrunkConventions``, and
``stacks.host`` must give the same values with the pair grid in host memory. AF3's own trunk tests
(``tests/core/models/af3/test_fast_trunk.py``, ``test_trunk_offload.py``) check the stacks with AF3's weights and
conventions. These tests use OpenFold3's conventions too: two-pass LayerNorms, the unswapped key mask, the additive
masks, the MSA averaging by the pair mask, the masked MSA transition and the last block without its MSA update.
They also use Boltz-2's. One test checks that each copy here equals its model's constant.

``host.msa_stack`` with ``msa_placement="pinned"`` keeps each MSA block's MSA in page-locked host memory during the
block's pair updates. It must give the same values, leave no MSA on the GPU during the pair updates, and free the MSA's
GPU memory for the next allocation.

A stream with slabs (``PairStream.slabs``) must hand them to every triangle multiplication of each stack, refuse the
chained round trips and give the same values. A stream without slabs hands none.
"""

import contextlib
import dataclasses
import importlib.util
import weakref

import pytest
import torch

from src.ops import attention as attention_ops
from src.ops import msa as msa_ops
from src.ops import transition as transition_ops
from src.ops import triangle as triangle_ops
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from src.runtime import pair_stream as stream_ops
from src.runtime.constants import DEFAULT_BAND_ROWS
from src.runtime.host_grid import HostGrid, HostSlabs, HostWhole
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.stacks import gpu, host
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

_CZ, _CS, _CM, _HEADS, _DIM, _OPM = 16, 24, 8, 2, 4, 4


@dataclasses.dataclass(frozen=True)
class Widths:
    """The channels of the random weights: the pair, single and MSA tracks, the heads and head width of the
    triangle attention, the single attention and the MSA attention, the outer product mean's width, and the
    transitions' factor."""

    cz: int
    cs: int
    cm: int
    triangle: tuple[int, int]
    single: tuple[int, int]
    msa: tuple[int, int]
    opm: int
    factor: int


SMALL = Widths(cz=_CZ, cs=_CS, cm=_CM, triangle=(_HEADS, _DIM), single=(_HEADS, _DIM), msa=(_HEADS, _DIM), opm=_OPM,
               factor=2)
# AF3's widths, which the three ports share: pair 128, single 384, MSA 64, triangle attention 4 heads of 32, single
# attention 16 of 24, MSA attention 8 of 8, outer product mean 32, transitions 4 times wide.
GPU_WIDTHS = Widths(cz=128, cs=384, cm=64, triangle=(4, 32), single=(16, 24), msa=(8, 8), opm=32, factor=4)

AF3_LIKE = TrunkConventions(
    triangle_multiplication_fast_variance=True, triangle_attention_fast_variance=True, key_mask_swapped=True,
    bias_from_untransposed=True, triangle_mask_mode="where", transition_fast_variance=True,
    single_logits_fast_variance=True, single_attention_fast_variance=False, single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=True, outer_product_mean_normalization="bias_then_divide",
    msa_attention_fast_variance=True, msa_mask_mode="max_additive", msa_transition_masked=False,
    skip_last_msa_update=False, msa_block_order="opm_first")
OPENFOLD3_LIKE = TrunkConventions(
    triangle_multiplication_fast_variance=False, triangle_attention_fast_variance=False, key_mask_swapped=False,
    bias_from_untransposed=True, triangle_mask_mode="additive", transition_fast_variance=False,
    single_logits_fast_variance=False, single_attention_fast_variance=False, single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=False, outer_product_mean_normalization="bias_then_divide",
    msa_attention_fast_variance=False, msa_mask_mode="pair_additive", msa_transition_masked=True,
    skip_last_msa_update=True, msa_block_order="opm_first")
# Boltz-2 v2.2.1's: the ending-node bias from the transposed grid (S-B1), the outer product mean divided before its
# bias (S-B2), and the MSA block that updates the MSA before the outer product mean (S-B3).
BOLTZ2_LIKE = TrunkConventions(
    triangle_multiplication_fast_variance=False, triangle_attention_fast_variance=False, key_mask_swapped=False,
    bias_from_untransposed=False, triangle_mask_mode="additive", transition_fast_variance=False,
    single_logits_fast_variance=False, single_attention_fast_variance=False, single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=False, outer_product_mean_normalization="divide_then_bias",
    msa_attention_fast_variance=False, msa_mask_mode="pair_additive", msa_transition_masked=False,
    skip_last_msa_update=False, msa_block_order="opm_after_msa")
# The OpenFold3 port's benchmark arms run the preview2 weights in 0.4.3's conventions: the ending-node bias from the
# transposed grid (src/models/openfold3/config.py:46-55).
OPENFOLD3_P2_LIKE = dataclasses.replace(OPENFOLD3_LIKE, bias_from_untransposed=False)
POLICY = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)
needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")


class _Random:
    """Random weights of ``widths`` on ``device``, from one seed. ``scale`` scales every projection."""

    def __init__(self, seed, widths: Widths = SMALL, *, device="cpu", scale=0.3):
        self.g = torch.Generator().manual_seed(seed)
        self.widths, self.device, self.scale = widths, device, scale

    def __call__(self, *shape, scale=None):
        return (torch.randn(*shape, generator=self.g) * (self.scale if scale is None else scale)).to(self.device)

    def norm(self, c):
        return 1.0 + self(c, scale=0.1), self(c, scale=0.1)

    def transition(self, c):
        hidden = self.widths.factor * c
        return TransitionWeights(*self.norm(c), self(c, 2, hidden), self(hidden, c))


def _pair_updates(r: _Random) -> PairUpdateWeights:
    cz, (heads, dim) = r.widths.cz, r.widths.triangle

    def trimul():
        return TriangleMultiplicationWeights(*r.norm(cz), r(cz, 2 * cz), r(cz, 2 * cz), *r.norm(cz), r(cz, cz),
                                             r(cz, cz))

    def attention():
        hd = heads * dim
        return TriangleAttentionWeights(*r.norm(cz), r(cz, heads), q=r(cz, hd), k=r(cz, hd), v=r(cz, hd),
                                        gate=r(cz, hd), output=r(hd, cz), num_heads=heads)

    return PairUpdateWeights(trimul(), trimul(), attention(), attention(), r.transition(cz))


def _pairformer_block(r: _Random) -> PairformerBlockWeights:
    cz, cs, (heads, dim) = r.widths.cz, r.widths.cs, r.widths.single
    hd = heads * dim
    single = PairBiasAttentionWeights(*r.norm(cs), q=r(cs, hd), q_bias=r(hd), k=r(cs, hd), v=r(cs, hd),
                                      gate=r(cs, hd), output=r(hd, cs), num_heads=heads)
    return PairformerBlockWeights(_pair_updates(r), PairLogitsWeights(*r.norm(cz), r(cz, heads)), single,
                                  r.transition(cs))


def _msa_block(r: _Random, *, msa_update=True) -> MSABlockWeights:
    cz, cm, c, (heads, dim) = r.widths.cz, r.widths.cm, r.widths.opm, r.widths.msa
    opm = OuterProductMeanWeights(*r.norm(cm), r(cm, c), r(cm, c), r(c, c, cz), r(cz))
    attention = MSAAttentionWeights(*r.norm(cm), PairLogitsWeights(*r.norm(cz), r(cz, heads)), r(cm, heads, dim),
                                    r(cm, heads * dim), r(heads * dim, cm))
    if not msa_update:
        return MSABlockWeights(opm, None, None, _pair_updates(r))
    return MSABlockWeights(opm, attention, r.transition(cm), _pair_updates(r))


def _inputs(seed, n=10, s=5, widths: Widths = SMALL):
    """A pair grid, a single track, an MSA and masks. The pair mask is not symmetric, and the MSA mask has gaps
    inside the real tokens, so every mask convention changes the values."""
    r = _Random(seed, widths)
    pair, single, msa = r(n, n, widths.cz, scale=1.0), r(n, widths.cs, scale=1.0), r(s, n, widths.cm, scale=1.0)
    pair_mask = (torch.rand(n, n, generator=r.g) > 0.2).float()
    pair_mask.fill_diagonal_(1.0)
    msa_mask = (torch.rand(s, n, generator=r.g) > 0.3).float()
    msa_mask[0] = 1.0
    return pair, single, msa, pair_mask, msa_mask, torch.ones(n)


def _by_hand_pair_updates(w: PairUpdateWeights, act, pair_mask, c: TrunkConventions):
    for tm, outgoing in ((w.triangle_multiplication_outgoing, True), (w.triangle_multiplication_incoming, False)):
        triangle_ops.triangle_multiplication(act, pair_mask, tm, outgoing=outgoing, band_rows=None,
                                             contraction="triton", backend="torch",
                                             fast_variance=c.triangle_multiplication_fast_variance)
    for ta, transpose in ((w.triangle_attention_starting, False), (w.triangle_attention_ending, True)):
        triangle_ops.triangle_attention(act, pair_mask, ta, transpose=transpose, band_rows=4, backend="torch",
                                        fast_variance=c.triangle_attention_fast_variance,
                                        key_mask_swapped=c.key_mask_swapped,
                                        bias_from_untransposed=c.bias_from_untransposed, mask_mode=c.triangle_mask_mode)
    transition_ops.transition(act, w.pair_transition, backend="torch", fast_variance=c.transition_fast_variance,
                              update_mask=None, band_rows=None)


@pytest.mark.parametrize("conventions", [BOLTZ2_LIKE], ids=["boltz2"])
def test_a_pairformer_block_runs_its_operations_in_order(conventions):
    pair, single, _, pair_mask, _, seq_mask = _inputs(1)
    w = _pairformer_block(_Random(2))
    got_pair, got_single = gpu.pairformer_iteration(w, pair, pair_mask, single, seq_mask, policy=POLICY,
                                                    conventions=conventions)
    want_pair, want_single = pair.clone(), single.clone()
    _by_hand_pair_updates(w.pair, want_pair, pair_mask, conventions)
    logits = attention_ops.project_pair_logits(want_pair, w.single_pair_logits, backend="torch",
                                               fast_variance=conventions.single_logits_fast_variance)
    attention_ops.pair_bias_attention(want_single, seq_mask, logits, w.single_attention, backend="torch",
                                      fast_variance=conventions.single_attention_fast_variance,
                                      mask_mode=conventions.single_attention_mask_mode)
    transition_ops.transition(want_single, w.single_transition, backend="torch",
                              fast_variance=conventions.transition_fast_variance, update_mask=None, band_rows=None)
    assert torch.equal(got_pair, want_pair) and torch.equal(got_single, want_single)


@pytest.mark.parametrize("conventions", [BOLTZ2_LIKE], ids=["boltz2"])
def test_an_msa_block_runs_its_operations_in_order(conventions):
    pair, _, msa, pair_mask, msa_mask, _ = _inputs(3)
    w = _msa_block(_Random(4))
    got_msa, got_pair = gpu.msa_iteration(w, msa, pair, msa_mask, pair_mask, policy=POLICY, conventions=conventions)
    want_pair, want_msa = pair.clone(), msa

    def opm():
        msa_ops.outer_product_mean(want_msa, msa_mask, want_pair, w.outer_product_mean, band_rows=4,
                                   fast_variance=conventions.outer_product_mean_fast_variance,
                                   normalization=conventions.outer_product_mean_normalization)

    if conventions.msa_block_order == "opm_first":
        opm()
    update = msa_ops.msa_attention(msa, msa_mask, want_pair, w.msa_attention, backend="torch",
                                   fast_variance=conventions.msa_attention_fast_variance,
                                   mask_mode=conventions.msa_mask_mode,
                                   pair_mask=pair_mask if conventions.msa_mask_mode == "pair_additive" else None)
    want_msa = (msa + update).contiguous()
    transition_ops.transition(want_msa, w.msa_transition, backend="torch",
                              fast_variance=conventions.transition_fast_variance,
                              update_mask=msa_mask if conventions.msa_transition_masked else None, band_rows=None)
    if conventions.msa_block_order == "opm_after_msa":
        opm()
    _by_hand_pair_updates(w.pair, want_pair, pair_mask, conventions)
    assert torch.equal(got_msa, want_msa) and torch.equal(got_pair, want_pair)


@pytest.mark.parametrize("order", [None])
def test_s_b3_an_unknown_msa_block_order_is_refused(order):
    pair, _, msa, pair_mask, msa_mask, _ = _inputs(11)
    with pytest.raises(NotImplementedError, match="msa_block_order"):
        gpu.msa_iteration(_msa_block(_Random(12)), msa, pair, msa_mask, pair_mask, policy=POLICY,
                          conventions=dataclasses.replace(BOLTZ2_LIKE, msa_block_order=order))


def _on_stream(pair, fn, band_rows=4):
    """``fn(stream)`` on a host grid that holds a copy of ``pair``, page-locked for a GPU pair, in bands of
    ``band_rows``. Returns the grid's values on the pair's device and the result."""
    grid = HostGrid(pair.shape[0], pair.shape[2], pair.dtype, pin=pair.is_cuda)
    grid.copy_from_dense(pair.contiguous())
    try:
        out = fn(PairStream(grid, pair.device, band_rows))
        if pair.is_cuda:
            torch.cuda.synchronize()
        return grid.to_dense().to(pair.device), out
    finally:
        grid.close()


def test_the_conventions_here_are_those_of_the_models():
    from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
    from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
    from src.models.openfold3.config import PREVIEW2
    from src.models.openfold3.trunk import OPENFOLD3_TRUNK_CONVENTIONS, trunk_conventions

    assert AF3_LIKE == AF3_TRUNK_CONVENTIONS and OPENFOLD3_LIKE == OPENFOLD3_TRUNK_CONVENTIONS
    assert OPENFOLD3_P2_LIKE == trunk_conventions(PREVIEW2)
    assert BOLTZ2_LIKE == BOLTZ2_TRUNK_CONVENTIONS


PORTS = {"boltz2": BOLTZ2_LIKE, "openfold3": OPENFOLD3_LIKE, "openfold3-p2": OPENFOLD3_P2_LIKE}


def port_policy(port: str, dtype: torch.dtype, trimul_band_rows: int | None = None) -> FastPolicy:
    """A port's ``FastPolicy`` on the PyTorch backend in bands of 4 rows. In BF16, Boltz-2 runs a float32
    single track (``src/models/boltz2/model.py:112-116``). OpenFold3 runs every track in
    the pair's dtype (``benchmarks/run/openfold3_model.py:308-317``)."""
    single = torch.float32 if dtype == torch.bfloat16 and not port.startswith("openfold3") else None
    return FastPolicy(backend="torch", dtype=dtype, band_rows=4, trimul_band_rows=trimul_band_rows,
                      single_dtype=single)


def _same(got, want, label):
    assert got.shape == want.shape and got.dtype == want.dtype, label
    if not torch.equal(got, want):
        diff = (got.float() - want.float()).abs().max().item()
        pytest.fail(f"{label}: max abs difference {diff:.3e}, scale {want.float().abs().max().item():.3e}")


def _check_port_stacks(port, policy, *, n, band_rows, chained, widths=SMALL, device="cpu", seed=41,
                       msa_placement="device"):
    """Two MSA blocks, then two pairformer blocks, in place and with the pair in host memory, with a port's
    conventions. In Boltz-2's block order only the pairformer stack chains its round trips. ``msa_placement`` is that
    of ``host.msa_stack``. Returns a label of the case."""
    conventions = PORTS[port]
    pair, single, msa, pair_mask, msa_mask, seq_mask = (t.to(device) for t in _inputs(seed, n=n, widths=widths))
    pair = pair.to(policy.dtype)
    r = _Random(seed + 1, widths, device=device, scale=0.3 if widths == SMALL else 0.05)
    pairformer = [_pairformer_block(r) for _ in range(2)]
    msa_blocks = [_msa_block(r), _msa_block(r, msa_update=not conventions.skip_last_msa_update)]
    extra = None
    msa_chained = chained and conventions.msa_block_order == "opm_first"

    want_msa, want_pair = gpu.msa_stack(msa_blocks, msa, pair, msa_mask, pair_mask, policy=policy,
                                        conventions=conventions)
    want_pair, want_single = gpu.pairformer_stack(pairformer, want_pair, single, pair_mask, seq_mask, policy=policy,
                                                  conventions=conventions, extra_logit_bias=extra)

    def run(stream):
        got_msa, _ = host.msa_stack(msa_blocks, msa, stream, msa_mask, pair_mask, policy=policy,
                                    conventions=conventions, chained=msa_chained, msa_placement=msa_placement)
        _, got_single = host.pairformer_stack(pairformer, stream, single, pair_mask, seq_mask, policy=policy,
                                              conventions=conventions, chained=chained, extra_logit_bias=extra)
        return got_msa, got_single

    got_pair, (got_msa, got_single) = _on_stream(pair, run, band_rows)
    label = (f"{port} N={n} {policy.dtype} trimul_band_rows={policy.trimul_band_rows} chained={chained} "
             f"msa_placement={msa_placement}")
    assert got_single.dtype == (policy.single_dtype or policy.dtype), label
    _same(got_msa, want_msa, f"MSA {label}")
    _same(got_pair, want_pair, f"pair {label}")
    _same(got_single, want_single, f"single {label}")
    return label


@pytest.mark.parametrize(("chained", "trimul_band_rows", "dtype", "port", "msa_placement"), [
    pytest.param(False, None, torch.float32, "boltz2", "device", id="False-trimul-one-band-float32-boltz2"),
    pytest.param(True, 4, torch.bfloat16, "boltz2", "device", id="True-trimul-bands-bf16-boltz2"),
    # the MSA in host memory in both block orders: OpenFold3's chained, with its last block's MSA update skipped
    pytest.param(False, None, torch.float32, "boltz2", "pinned", id="False-trimul-one-band-float32-boltz2-pinned"),
    pytest.param(True, 4, torch.bfloat16, "openfold3", "pinned", id="True-trimul-bands-bf16-openfold3-pinned"),
])
def test_the_host_stacks_give_the_values_of_the_gpu_stacks_with_each_ports_conventions(port, dtype,
                                                                                      trimul_band_rows, chained,
                                                                                      msa_placement, fake_page_lock):
    # 10 tokens in bands of 4 leave a tail band of 2 in both orientations.
    _check_port_stacks(port, port_policy(port, dtype, trimul_band_rows), n=10, band_rows=4, chained=chained,
                       msa_placement=msa_placement)
    assert [(type(t), t.closed) for t in fake_page_lock] == [(HostWhole, True)] * (msa_placement == "pinned")


@pytest.mark.parametrize(("port", "chained", "msa_placement", "live"), [
    pytest.param("openfold3", True, "pinned", 0, id="opm-first-chained-pinned"),
    pytest.param("boltz2", False, "pinned", 0, id="opm-after-msa-pinned"),
    pytest.param("boltz2", False, "device", 1, id="opm-after-msa-device"),
    pytest.param("af3", True, "pinned", 0, id="af3-chained-pinned"),
    pytest.param("af3", False, "pinned", 0, id="af3-pinned"),
])
def test_no_msa_lives_on_the_gpu_during_the_pair_updates_with_the_msa_in_host_memory(monkeypatch, fake_page_lock,
                                                                                    port, chained, msa_placement,
                                                                                    live):
    """At each pair update of an MSA block, every MSA that an MSA operation saw is gone, and the MSA lives in the one
    page-locked host tensor of the stack. The device control keeps the block's new MSA, which proves that the spies
    see it. Each ``torch.no_grad`` wrapper keeps its arguments until its call returns, so the stack takes the MSA out
    of a list."""
    conventions = {**PORTS, "af3": AF3_LIKE}[port]
    policy = port_policy(port, torch.bfloat16, 4 if chained else None)
    pair, _, msa, pair_mask, msa_mask, _ = _inputs(43)
    r = _Random(44)
    blocks = [_msa_block(r), _msa_block(r, msa_update=not conventions.skip_last_msa_update)]
    seen, values, alive, parked = [], [], [], []   # the MSAs seen and their values after each read; at each update

    def msa_read(real, position):   # the outer product mean and the MSA transition read the MSA of a block
        def wrapper(*args, **kwargs):
            out = real(*args, **kwargs)
            seen.append(weakref.ref(args[position]))
            values.append(args[position].clone())
            return out
        return wrapper

    def pair_updates(real):
        def wrapper(*args, **kwargs):
            alive.append(len({id(ref()) for ref in seen if ref() is not None}))
            parked.extend((t.pinned, t.registered_bytes, torch.equal(t.data.view(t.shape), values[-1]))
                          for t in fake_page_lock if not t.closed)
            return real(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(stream_ops, "outer_product_mean", msa_read(stream_ops.outer_product_mean, 0))
    monkeypatch.setattr(gpu, "transition", msa_read(gpu.transition, 1))
    for name in ("_pair_updates", "_pair_updates_chained"):
        monkeypatch.setattr(host, name, pair_updates(getattr(host, name)))
    held = [msa]
    del msa
    _on_stream(pair.to(policy.dtype), lambda stream: host.msa_stack(
        blocks, held, stream, msa_mask, pair_mask, policy=policy, conventions=conventions, chained=chained,
        msa_placement=msa_placement))
    assert alive == [live] * len(blocks), f"the live MSAs at each MSA block's pair updates: {alive}"
    msa_bytes = values[-1].numel() * values[-1].element_size()
    assert parked == [(True, msa_bytes, True)] * len(blocks) * (live == 0), parked
    assert [(type(t), t.closed) for t in fake_page_lock] == [(HostWhole, True)] * (live == 0)
    with pytest.raises(NotImplementedError, match="not 'pageable'"):
        _on_stream(pair.to(policy.dtype), lambda stream: host.msa_stack(
            blocks, [values[-1]], stream, msa_mask, pair_mask, policy=policy, conventions=conventions,
            msa_placement="pageable"))


@pytest.mark.parametrize("slabbed", [True, False], ids=["slabs", "no-slabs"])
def test_a_stream_hands_its_slabs_to_every_triangle_multiplication_of_each_stack(monkeypatch, slabbed):
    """Two MSA blocks, two pairformer blocks and one pair-only block. On the PyTorch backend each triangle
    multiplication with slabs checks them and then computes on the whole grid, so the values are those of the GPU
    stacks. Each stack refuses the chained round trips with slabs before any pass."""
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)   # one band, the Triton contraction
    pair, single, msa, pair_mask, msa_mask, seq_mask = _inputs(45)
    r = _Random(46)
    msa_blocks, pairformer = [_msa_block(r), _msa_block(r)], [_pairformer_block(r) for _ in range(2)]
    pair_only = _pairformer_block(r)
    kw = dict(policy=policy, conventions=AF3_LIKE)
    want_msa, want_pair = gpu.msa_stack(msa_blocks, msa, pair, msa_mask, pair_mask, **kw)
    want_pair, want_single = gpu.pairformer_stack(pairformer, want_pair, single, pair_mask, seq_mask, **kw)
    want_pair = gpu.pairformer_iteration(pair_only, want_pair, pair_mask, **kw)
    seen, real = [], stream_ops.triangle_multiplication

    def spy(stream, *args, slabs=None, **kwargs):
        seen.append(slabs)
        return real(stream, *args, slabs=slabs, **kwargs)

    monkeypatch.setattr(stream_ops, "triangle_multiplication", spy)
    n, c = pair.shape[0], pair.shape[2]
    grid = HostGrid(n, c, torch.float32, pin=False)
    slabs = HostSlabs(n, c, torch.float32, slab=16, pin=False) if slabbed else None
    try:
        grid.copy_from_dense(pair)
        stream = PairStream(grid, "cpu", 4, slabs=slabs)
        got_msa, _ = host.msa_stack(msa_blocks, msa, stream, msa_mask, pair_mask, **kw)
        _, got_single = host.pairformer_stack(pairformer, stream, single, pair_mask, seq_mask, **kw)
        host.pairformer_iteration(pair_only, stream, pair_mask, **kw)
        got_pair = grid.to_dense()
        assert seen == [slabs] * 2 * (len(msa_blocks) + len(pairformer) + 1)
        _same(got_msa, want_msa, "MSA")
        _same(got_pair, want_pair, "pair")
        _same(got_single, want_single, "single")
        if not slabbed:
            return
        seen.clear()
        for run in (lambda: host.msa_stack(msa_blocks, msa, stream, msa_mask, pair_mask, chained=True, **kw),
                    lambda: host.msa_iteration(msa_blocks[0], msa, stream, msa_mask, pair_mask, chained=True, **kw),
                    lambda: host.pairformer_stack(pairformer, stream, single, pair_mask, seq_mask, chained=True, **kw),
                    lambda: host.pairformer_iteration(pair_only, stream, pair_mask, chained=True, **kw)):
            with pytest.raises(ValueError, match="takes no chained round trips"):
                run()
        assert seen == [] and torch.equal(grid.to_dense(), got_pair)
    finally:
        grid.close()
        if slabs is not None:
            slabs.close()


@contextlib.contextmanager
def _float32_matmul_precision(value):
    saved = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(value)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(saved)


def gpu_port_policy(port: str, trimul_band_rows: int | None) -> FastPolicy:
    """A port's ``FastPolicy`` at the precision of its benchmark arms, on the Triton kernels in bands of 128 rows:
    BF16 with a float32 single track for Boltz-2, and float32 for OpenFold3's ``--precision native``
    (``benchmarks/run/openfold3_model.py:308-317``)."""
    if port.startswith("openfold3"):
        return FastPolicy(backend="triton", dtype=torch.float32, band_rows=DEFAULT_BAND_ROWS,
                          trimul_band_rows=trimul_band_rows)
    return FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=DEFAULT_BAND_ROWS,
                      trimul_band_rows=trimul_band_rows, single_dtype=torch.float32)


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("chained", "n", "port", "msa_placement"), [
    pytest.param(False, 208, "boltz2", "device", id="False-208-boltz2"),
    pytest.param(True, 1040, "boltz2", "device", id="True-1040-boltz2"),
    pytest.param(False, 208, "boltz2", "pinned", id="False-208-boltz2-pinned"),
    pytest.param(True, 1040, "openfold3", "pinned", id="True-1040-openfold3-pinned"),
])
def test_the_host_stacks_keep_every_bit_with_each_ports_conventions_on_a_gpu(port, n, chained, msa_placement):
    # AF3's widths in bands of 128 rows: N=208 leaves a tail band of 80. Triangle multiplication runs in bands of
    # 256 rows, as the ports' trunk phase will. N=1040 leaves a tail band of 16 in both band sizes, so it also
    # checks the short last band of triangle multiplication. OpenFold3's native precision takes TF32 products, and
    # Boltz-2's driver turns TF32 off (benchmarks/run/openfold3_model.py:373, boltz2_model.py:411).
    with _float32_matmul_precision("high" if port.startswith("openfold3") else "highest"):
        label = _check_port_stacks(port, gpu_port_policy(port, 256), n=n, band_rows=DEFAULT_BAND_ROWS,
                                   chained=chained, widths=GPU_WIDTHS, device="cuda", seed=n,
                                   msa_placement=msa_placement)
    print(f"{torch.cuda.get_device_name()} {label}: the streamed stacks are bit-identical")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("conventions", "chained"), [
    pytest.param(BOLTZ2_LIKE, False, id="opm-after-msa"),
    pytest.param(AF3_LIKE, False, id="af3"),
    pytest.param(AF3_LIKE, True, id="af3-chained"),
])
def test_the_msa_in_host_memory_frees_its_gpu_block_for_the_first_pair_update(monkeypatch, conventions, chained):
    """The store waits for its copy and does not mark the MSA as used on the copy stream, so at the first pair update
    the allocator holds the MSA's block as free (``torch.cuda.memory_snapshot``): neither allocated nor waiting for an
    event of the copy stream. A tensor of the MSA's size and dtype then takes the block, or the cache does not grow.
    The allocated counter cannot show this: it falls at the free, before any reuse. The MSA, about 27 MB, takes a
    segment of its own, as the allocator gives every request of 10 MB or more. The host tensor holds a real page lock
    of the MSA's bytes. The probe runs Boltz-2's block order, and AF3's without and with the chain."""
    stores, probes = [], []

    class Recorded(HostWhole):
        def store(self, t):
            stores.append((t.data_ptr(), t.shape, t.dtype, torch.cuda.memory_reserved(t.device), self))
            super().store(t)

    def block_state(ptr):
        """The allocator's state of the block that holds ``ptr``: active_allocated, active_pending_free or inactive."""
        for segment in torch.cuda.memory_snapshot():
            address = segment["address"]
            for block in segment["blocks"]:
                address = block.get("address", address)
                if address <= ptr < address + block["size"]:
                    return block["state"]
                address += block["size"]
        return "unmapped"

    def pair_updates(real):
        def wrapper(*args, **kwargs):
            if not probes:
                ptr, shape, dtype, reserved, whole = stores[-1]
                state = block_state(ptr)
                probe = torch.empty(shape, dtype=dtype, device="cuda")
                probes.append((state, probe.data_ptr() == ptr or torch.cuda.memory_reserved() <= reserved,
                               whole.pinned, whole.registered_bytes == probe.numel() * probe.element_size()))
                del probe
            return real(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(host, "HostWhole", Recorded)
    for name in ("_pair_updates", "_pair_updates_chained"):
        monkeypatch.setattr(host, name, pair_updates(getattr(host, name)))
    policy = gpu_port_policy("boltz2", 256)
    pair, _, msa, pair_mask, msa_mask, _ = (t.cuda() for t in _inputs(7, n=208, s=1024, widths=GPU_WIDTHS))
    r = _Random(8, GPU_WIDTHS, device="cuda", scale=0.05)
    blocks = [_msa_block(r), _msa_block(r)]
    held = [msa]
    del msa
    _on_stream(pair.to(policy.dtype), lambda stream: host.msa_stack(
        blocks, held, stream, msa_mask, pair_mask, policy=policy, conventions=conventions, chained=chained,
        msa_placement="pinned"))
    assert probes == [("inactive", True, True, True)] and len(stores) == len(blocks), (probes, len(stores))


# ------------------------------------------------------------------ S-B4: a float32 single track beside a BF16 pair

MIXED = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=4, single_dtype=torch.float32)


