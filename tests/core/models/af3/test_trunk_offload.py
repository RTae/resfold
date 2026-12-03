"""The pair grid in host memory for the whole trunk: steps 4 and 5 of the bands-with-offload gate.

With ``TrunkOps.offload_whole_trunk`` the pair grid lives in a page-locked ``HostGrid``. Each pair operation is
one round trip (``src/runtime/pair_stream.py``): a read-only pass builds its whole-grid tensor (operand
``b`` of triangle multiplication, the triangle attention bias, the single attention's pair logits, the MSA
attention's logits), then an update pass moves each band in, updates it and moves it back. The input
embedding writes the pair's bands over the recycled pair in the same grid, the template activations and the
confidence pair live in host grids too, and the diffusion pair conditioning reads host row bands. Every test
compares by the bits (``same_bits``, ``torch.equal`` of the bit patterns), so no tolerance applies:

1. Each streamed operation gives the pair, and the logits or MSA update, of the in-place operation: both
   triangle multiplications, both triangle attentions, the pair transition, the pair logits, the outer
   product mean and the MSA attention.
2. The streamed MSA stack, pairformer and template module (2 layers each, one and two template slots) give the
   in-place stacks' results. A trunk pass and the recycling loop give those of the in-place trunk, and the loop
   serves every pass from one grid. The confidence head and the pair conditioning read the trunk pair from host
   memory with the values of the GPU pair. The confidence head's pair build leaves no band alive for its pairformer
   and its output heads. Neither pass of its output heads makes a tensor of the whole left logits' size, N·N·64.
3. ``Model`` with the pair in host memory gives every output of ``Model`` without it (steps 1 to 3 only), in
   recompute mode with the whole-run offload of the sampler and in store mode.
4. The chained round trips of step 5 (``stream_trunk``, ``chained=True``) give the same results as claims 2 and 3:
   the stacks, three pairformer layers so that two layers pass their operand on, the template module, a trunk
   pass, the confidence head and the model. On a GPU the chained MSA stack starts each MSA attention with the
   device memory of one round trip per operation, and each of its triangle multiplications peaks at the same
   allocated bytes: outgoing triangle multiplication's operand is not on the GPU during the attention, and the
   starting-node bias is not on the GPU during incoming triangle multiplication.
5. During an MSA block's pair updates the block's new MSA is the only MSA that lives, in place and in host memory:
   the MSA stack's input and the block's input are gone. With the MSA in host memory (``msa_placement="pinned"``)
   no MSA lives on the GPU then, and a trunk pass gives the values of the in-place pass.

The CPU tests run the PyTorch backend with unpinned grids and tail bands. There the parts that the in-place
operations compute on the whole grid run on the whole grid gathered from host memory, so the CPU checks the
band loops, the copies and the wiring. The CUDA tests run the Triton kernels of recompute mode in BF16 at N=208
(bands of 128 rows and a tail band of 80, and triangle multiplication in one band of 208 or in bands of 128)
and N=1024 (bands of 128, triangle multiplication in bands of 128 or 256). There every band is a contiguous
copy of the band view, and the read-only passes run the kernels on fewer rows. Their bits rest on the Triton
kernels computing each token pair alike in both launches, which these tests check on the GPU that runs them.
"""

import dataclasses
import importlib.util
import types
import weakref

import pytest
import torch
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_leaves

from src.models.af3 import (
    OfficialAF3Config,
    OfficialParams,
    ParamScope,
    PrecisionPolicy,
    bind,
    random_official_params,
)
from src.models.af3 import diffusion as dh
from src.models.af3 import evoformer as ev
from src.models.af3 import fast_trunk as ft
from src.models.af3 import heads as hd
from src.models.af3 import model as md
from src.models.af3 import stream_trunk as st
from src.models.af3 import templates as tm
from src.models.af3.fast_trunk import fast_msa_stack, fast_pairformer_stack, fast_trunk_ops
from src.models.af3.features import MSA
from src.models.af3.model import Model, recycle_trunk
from src.models.af3.trunk import MSA_STACK_SCOPE, TRUNK_PAIRFORMER_SCOPE, TrunkOps, stack_depth
from src.ops import attention as attention_ops
from src.runtime import pair_stream as stream_ops
from src.runtime.host_grid import HostGrid, HostSlabs
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.stacks import gpu, host
from tests.core.models.af3.test_evoformer import synthetic_trunk_batch
from tests.core.models.af3.test_heads_offload import (
    _assert_same_outputs,
    _flat,
    _inputs,
    _model_batch,
    float32_matmul_precision,
    same_bits,
)
from tests.core.models.af3.test_template_offload import _template_inputs
from tests.helpers.af3_stand_ins import synthetic_model_batch

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")
OPERATIONS = ("triangle_multiplication_outgoing", "triangle_multiplication_incoming", "pair_attention1",
              "pair_attention2", "pair_transition", "pair_logits", "outer_product_mean", "msa_attention")


@pytest.fixture(scope="module")
def params():
    return random_official_params(seed=4, scale=0.05)


def _check(got, want, label):
    assert got.shape == want.shape and got.dtype == want.dtype, label
    if not same_bits(got, want):
        diff = (got.float().cpu() - want.float().cpu()).abs().max().item()
        pytest.fail(f"{label}: max abs difference {diff:.3e}, scale {want.float().abs().max().item():.3e}")


def _grid(pair):
    """A host grid holding ``pair``, page-locked on a GPU."""
    grid = HostGrid(pair.shape[0], pair.shape[2], pair.dtype, pin=pair.is_cuda)
    grid.copy_from_dense(pair.contiguous())
    return grid


def _on_stream(pair, band_rows, run, prefetch_depth=1):
    """``run(stream)`` on a host grid that holds a copy of ``pair``, its rings ``prefetch_depth`` bands ahead on a
    GPU. Returns the grid's values and the result."""
    grid = _grid(pair)
    try:
        result = run(PairStream(grid, pair.device, band_rows, prefetch_depth=prefetch_depth))
        if pair.is_cuda:
            torch.cuda.synchronize()
        return grid.to_dense().to(pair.device), result
    finally:
        grid.close()


def _operation_inputs(n, *, dtype, device, seed=0, num_seq=5):
    gen = torch.Generator().manual_seed(seed)
    pair = torch.randn(n, n, 128, generator=gen).to(dtype)
    seq_mask = torch.ones(n)
    seq_mask[-3:] = 0
    pair_mask = (seq_mask[:, None] * seq_mask[None, :]).to(dtype)
    msa = torch.randn(num_seq, n, 64, generator=gen).to(dtype)
    msa_mask = (torch.rand(num_seq, n, generator=gen) > 0.2).to(dtype) * seq_mask.to(dtype)
    msa_mask[0] = seq_mask.to(dtype)
    return [t.to(device) for t in (pair, pair_mask, msa, msa_mask)]


def _in_place(name, params, act, pair_mask, msa, msa_mask, policy):
    """The in-place operation ``name`` on ``act``. Returns its other output: the logits or the MSA update."""
    p = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer=0)
    q = ParamScope(params, MSA_STACK_SCOPE, layer=0)
    if name.startswith("triangle_multiplication"):
        ft._triangle_multiplication(p.child(name), act, pair_mask, outgoing=name.endswith("outgoing"), policy=policy)
    elif name.startswith("pair_attention"):
        ft._grid_self_attention(p.child(name), act, pair_mask, transpose=name.endswith("2"), policy=policy)
    elif name == "pair_transition":
        ft._transition(p.child(name), act, policy)
    elif name == "pair_logits":
        return attention_ops.project_pair_logits(
            act, bind.pair_logits(p, "single_pair_logits_norm", "single_pair_logits_projection"),
            backend=policy.backend, fast_variance=True)
    elif name == "outer_product_mean":
        ft._outer_product_mean(q.child(name), msa, msa_mask, act, policy)
    else:
        return ft._msa_attention(q.child("msa_attention1"), msa, msa_mask, act, policy)
    return None


def _streamed(name, params, stream, pair_mask, msa, msa_mask, policy):
    """The streamed operation ``name`` on ``stream``, as :func:`_in_place` runs it."""
    p = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer=0)
    q = ParamScope(params, MSA_STACK_SCOPE, layer=0)
    if name.startswith("triangle_multiplication"):
        st._triangle_multiplication(p.child(name), stream, pair_mask, outgoing=name.endswith("outgoing"),
                                    policy=policy)
    elif name.startswith("pair_attention"):
        st._grid_self_attention(p.child(name), stream, pair_mask, transpose=name.endswith("2"), policy=policy)
    elif name == "pair_transition":
        st._pair_transition(p.child(name), stream, policy)
    elif name == "pair_logits":
        return stream_ops.pair_logits(
            stream, bind.pair_logits(p, "single_pair_logits_norm", "single_pair_logits_projection"),
            backend=policy.backend, fast_variance=True)
    elif name == "outer_product_mean":
        stream_ops.outer_product_mean(msa, msa_mask, stream, bind.outer_product_mean(q.child(name)),
                                      band_rows=policy.band_rows, fast_variance=True, normalization="bias_then_divide")
    else:
        return stream_ops.msa_attention(msa, msa_mask, stream, bind.msa_attention(q.child("msa_attention1")),
                                        backend=policy.backend, fast_variance=True, mask_mode="max_additive")
    return None


def _check_operation(name, params, n, policy, device, seed=0, prefetch_depth=1):
    pair, pair_mask, msa, msa_mask = _operation_inputs(n, dtype=policy.dtype, device=device, seed=seed)
    want_pair = pair.clone()
    want_other = _in_place(name, params, want_pair, pair_mask, msa, msa_mask, policy)
    got_pair, got_other = _on_stream(pair, policy.band_rows,
                                     lambda s: _streamed(name, params, s, pair_mask, msa, msa_mask, policy),
                                     prefetch_depth)
    label = (f"{name} N={n} band_rows={policy.band_rows} trimul_band_rows={policy.trimul_band_rows} {policy.dtype} "
             f"prefetch_depth={prefetch_depth}")
    _check(got_pair, want_pair, label)
    if want_other is not None:
        _check(got_other, want_other, f"{label}, its output")
    if name not in ("pair_logits", "msa_attention"):
        assert not torch.equal(want_pair, pair), f"{label}: the operation changed nothing"
    return label


# ------------------------------------------------------------------ on the CPU


def _cpu_policy(dtype, band_rows):
    return FastPolicy(backend="torch", dtype=dtype, band_rows=band_rows, trimul_band_rows=band_rows)


def _one_band(dtype):
    """The CPU policy with triangle multiplication in one band, which a stream with slabs takes."""
    return FastPolicy(backend="torch", dtype=dtype, band_rows=4)


def _check_stacks(params, n, policy, device, *, chained, band_rows, seed, prefetch_depth=1):
    """The streamed pairformer (3 layers), MSA stack (2 layers) and one pair-only layer against the in-place
    stacks."""
    pair, pair_mask, msa, msa_mask = _operation_inputs(n, dtype=policy.dtype, device=device, seed=seed)
    single = torch.randn(n, 384, generator=torch.Generator().manual_seed(seed + 1)).to(device)
    seq_mask = pair_mask[0].clone()
    label = f"N={n} chained={chained} {policy.dtype} prefetch_depth={prefetch_depth}"
    want_pair, want_single = fast_pairformer_stack(params, pair, single, pair_mask, seq_mask, num_layers=3,
                                                   policy=policy)
    got_pair, (stream, got_single) = _on_stream(pair, band_rows, lambda s: st.stream_pairformer_stack(
        params, s, single, pair_mask, seq_mask, num_layers=3, policy=policy, chained=chained), prefetch_depth)
    assert isinstance(stream, PairStream)
    _check(got_pair, want_pair, f"pairformer pair {label}")
    _check(got_single, want_single, f"pairformer single {label}")
    want_msa, want_pair = fast_msa_stack(params, msa, pair, msa_mask, pair_mask, num_layers=2, policy=policy)
    got_pair, (got_msa, _) = _on_stream(pair, band_rows, lambda s: st.stream_msa_stack(
        params, msa, s, msa_mask, pair_mask, num_layers=2, policy=policy, chained=chained), prefetch_depth)
    _check(got_pair, want_pair, f"MSA stack pair {label}")
    _check(got_msa, want_msa, f"MSA stack MSA {label}")
    p = ParamScope(params, TRUNK_PAIRFORMER_SCOPE, layer=1)
    want = ft.fast_pairformer_iteration(p, pair, pair_mask, policy=policy)
    got, _ = _on_stream(pair, band_rows, lambda s: st.stream_pairformer_iteration(p, s, pair_mask, policy=policy,
                                                                                  chained=chained), prefetch_depth)
    _check(got, want, f"one pair-only layer {label}")
    return label


@pytest.mark.parametrize(("dtype", "chained"), [
    pytest.param(torch.float32, False, id="dtype0-False"),
    pytest.param(torch.bfloat16, True, id="dtype1-True"),
])
def test_the_streamed_stacks_equal_the_in_place_stacks_on_the_cpu(params, dtype, chained):
    params = params.to(dtype=dtype)
    _check_stacks(params, 14, _cpu_policy(dtype, 5), "cpu", chained=chained, band_rows=5, seed=3)
    pair, pair_mask, _, _ = _operation_inputs(6, dtype=dtype, device="cpu")
    with pytest.raises(TypeError, match="BandStream"):
        st.stream_pairformer_stack(params, pair, pair[:, 0, :], pair_mask, pair_mask[0], num_layers=1,
                                   policy=_cpu_policy(dtype, 5))


def test_a_builder_needs_every_band(params):
    pair, pair_mask, _, _ = _operation_inputs(9, dtype=torch.float32, device="cpu")
    grid = _grid(pair)
    stream = PairStream(grid, "cpu", 4)
    w = bind.pair_logits(ParamScope(params.to(dtype=torch.float32), TRUNK_PAIRFORMER_SCOPE, layer=0),
                         "single_pair_logits_norm", "single_pair_logits_projection")
    logits = stream_ops.PairLogits(stream, w, backend="torch", fast_variance=True)
    for start, stop, band in stream.read():
        if start == 0:
            logits.add(start, stop, band, "rows")
    with pytest.raises(RuntimeError, match="covered 36 of 81"):
        logits.finish()
    grid.close()


@pytest.fixture(scope="module")
def evoformer_params(params):
    return OfficialParams({s: v for s, v in params.tree.items() if s.startswith(ev.EVOFORMER_SCOPE + "/")})


def _trunk_ops(policy, *, streamed, chained=False, prefetch_depth=1, msa_placement="device", sum_in_host=False):
    if not streamed:
        return fast_trunk_ops(policy)
    return fast_trunk_ops(policy, offload_whole_trunk=True, offload_whole_chained=chained,
                          prefetch_depth=prefetch_depth, msa_placement=msa_placement,
                          template_sum_in_host=sum_in_host)


def _template_module(p, batch, pair, pair_mask, policy, *, streamed, chained=False, prefetch_depth=1,
                     sum_in_host=False):
    if not streamed:
        return ev.embed_template_pair(p, batch, pair.clone(), pair_mask, ops=_trunk_ops(policy, streamed=False),
                                      inplace=True)
    got, _ = _on_stream(pair, policy.band_rows, lambda s: ev.embed_template_pair(
        p, batch, s, pair_mask, ops=_trunk_ops(policy, streamed=True, chained=chained, prefetch_depth=prefetch_depth,
                                               sum_in_host=sum_in_host)), prefetch_depth)
    return got


def _no_template(batch):
    """``batch`` with no template slot: the module adds the output product of a zero sum."""
    return {key: value[:0] if key.startswith("template_") else value for key, value in batch.items()}


@pytest.mark.parametrize(("output_in_bands", "chained", "dtype", "num_templates", "sum_in_host"), [
    pytest.param(True, False, torch.float32, 1, False, id="True-False-dtype0-1"),
    pytest.param(False, True, torch.bfloat16, 2, False, id="False-True-dtype1-2"),
    # the template sum in host memory, with the output product in bands
    pytest.param(True, True, torch.bfloat16, 2, True, id="sum-in-host-bf16-2"),
    pytest.param(True, False, torch.float32, 0, True, id="sum-in-host-no-template"),
])
def test_the_streamed_template_module_equals_the_in_place_module_on_the_cpu(evoformer_params, monkeypatch,
                                                                            num_templates, dtype, output_in_bands,
                                                                            chained, sum_in_host):
    from src.models.af3 import templates as tm

    monkeypatch.setattr(tm, "TEMPLATE_OUTPUT_IN_BANDS", output_in_bands)
    p = ParamScope(evoformer_params.to(dtype=dtype), ev.EVOFORMER_SCOPE)
    batch, pair, pair_mask = _template_inputs(13, max(num_templates, 1), dtype=dtype, seed=num_templates)
    if not num_templates:
        batch = _no_template(batch)
    policy = _cpu_policy(dtype, 4)
    want = _template_module(p, batch, pair, pair_mask, policy, streamed=False)
    got = _template_module(p, batch, pair, pair_mask, policy, streamed=True, chained=chained, sum_in_host=sum_in_host)
    _check(got, want, f"template module, {num_templates} slots, {dtype}, output_in_bands={output_in_bands}, "
                      f"chained={chained}, sum_in_host={sum_in_host}")


def test_the_template_sum_in_host_memory_starts_from_zeros_and_refuses_the_whole_product(evoformer_params,
                                                                                        monkeypatch):
    """A slot whose output is -0.0 everywhere adds into zeros, so the sum holds +0.0, as the sum on the GPU does: the
    write pass of zeros runs before the first slot. A given sum grid stays open for the next pass. The whole output
    product, a sum grid without the switch and a sum grid of another size or dtype are refused."""
    from src.models.af3 import templates as tm

    dtype = torch.bfloat16
    p = ParamScope(evoformer_params.to(dtype=dtype), ev.EVOFORMER_SCOPE)
    batch, pair, pair_mask = _template_inputs(13, 1, dtype=dtype, seed=3)
    policy = _cpu_policy(dtype, 4)
    monkeypatch.setattr(tm, "_output_layer_norm", lambda p, x: torch.full((*x.shape[:2], 64), -0.0, dtype=x.dtype))
    sums = HostGrid(13, 64, dtype, pin=False)
    sums.data.fill_(-1.0)   # what the grid's memory held before
    in_host = _trunk_ops(policy, streamed=True, sum_in_host=True)
    try:
        _on_stream(pair, 4, lambda s: ev.embed_template_pair(p, batch, s, pair_mask, ops=in_host,
                                                             template_sum_grid=sums))
        assert not sums.closed and not torch.signbit(sums.to_dense()).any()
        with pytest.raises(ValueError, match="needs TrunkOps.template_sum_in_host"):
            _on_stream(pair, 4, lambda s: ev.embed_template_pair(p, batch, s, pair_mask,
                                                                 ops=_trunk_ops(policy, streamed=True),
                                                                 template_sum_grid=sums))
        for wrong in (HostGrid(12, 64, dtype, pin=False), HostGrid(13, 64, torch.float32, pin=False)):
            with pytest.raises(ValueError, match="the template sum grid must be"):
                _on_stream(pair, 4, lambda s: ev.embed_template_pair(p, batch, s, pair_mask, ops=in_host,
                                                                     template_sum_grid=wrong))
            wrong.close()
    finally:
        sums.close()
    monkeypatch.setattr(tm, "TEMPLATE_OUTPUT_IN_BANDS", False)
    with pytest.raises(ValueError, match="needs the output product in bands"):
        _on_stream(pair, 4, lambda s: ev.embed_template_pair(p, batch, s, pair_mask, ops=in_host))
    with pytest.raises(ValueError, match="template_sum_in_host keeps the sum"):
        fast_trunk_ops(policy, template_sum_in_host=True)


class _Recorder:
    """Records the host grids that a module makes."""

    def __init__(self, monkeypatch, module):
        grids = self.grids = []

        class Recording(HostGrid):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                grids.append(self)

        monkeypatch.setattr(module, "HostGrid", Recording)


@pytest.mark.parametrize(("chained", "msa_placement"), [(True, "device"), (True, "pinned")],
                         ids=["chained", "chained-msa-pinned"])
def test_a_streamed_trunk_pass_equals_the_in_place_pass_on_the_cpu(evoformer_params, fake_page_lock, chained,
                                                                   msa_placement):
    batch = synthetic_trunk_batch(seed=4)  # 10 tokens: bands of 4 rows leave a tail band of 2
    n = batch["aatype"].shape[0]
    p = ParamScope(evoformer_params.to(dtype=torch.float32), ev.EVOFORMER_SCOPE)
    gen = torch.Generator().manual_seed(5)
    target_feat = torch.randn(n, 447, generator=gen)
    prev = {"pair": torch.randn(n, n, 128, generator=gen), "single": torch.randn(n, 384, generator=gen)}
    policy = _cpu_policy(torch.float32, 4)
    kwargs = dict(permutation=torch.arange(7), num_msa=6, num_pairformer_layers=2)
    want = ev.evoformer(p, batch, dict(prev), target_feat, ops=_trunk_ops(policy, streamed=False), **kwargs)
    streamed = _trunk_ops(policy, streamed=True, chained=chained, msa_placement=msa_placement)
    got = ev.evoformer(p, batch, dict(prev), target_feat, ops=streamed, **kwargs)
    assert isinstance(got["pair"], HostGrid) and got["pair"].data is not None  # the caller closes the pass's grid
    _check(got["pair"].to_dense(), want["pair"], "trunk pass pair")
    _check(got["single"], want["single"], "trunk pass single")
    got["pair"].close()
    zero = {"pair": torch.zeros(n, n, 128), "single": prev["single"]}
    want = ev.evoformer(p, batch, dict(zero), target_feat, ops=_trunk_ops(policy, streamed=False), **kwargs)
    given = HostGrid(n, 128, torch.float32, pin=False)
    got = ev.evoformer(p, batch, dict(zero, pair=None), target_feat, ops=streamed, host_grid=given, **kwargs)
    assert got["pair"] is given
    _check(given.to_dense(), want["pair"], "first pass pair, from a zero band")
    given.close()
    assert [type(t).__name__ for t in fake_page_lock] == ["HostWhole"] * 2 * (msa_placement == "pinned")


@pytest.mark.parametrize(("streamed", "chained", "msa_placement"), [
    (False, False, "device"), (True, False, "device"), (True, True, "device"), (True, False, "pinned"),
    (True, True, "pinned")], ids=["in-place", "streamed", "chained", "streamed-msa-pinned", "chained-msa-pinned"])
def test_only_the_new_msa_lives_during_the_pair_updates_of_an_msa_block(evoformer_params, monkeypatch,
                                                                         fake_page_lock, streamed, chained,
                                                                         msa_placement):
    """The MSA embedding's output and each MSA block's input are gone when the block starts its pair updates: a weak
    reference to each of them is dead there. Each ``torch.no_grad`` wrapper keeps its arguments until its call
    returns, so only an MSA that the callee takes out of a list can go. The block's new MSA, which its MSA transition
    updates, lives on the GPU then, unless it waits in host memory (``msa_placement="pinned"``)."""
    batch = synthetic_trunk_batch(seed=7)
    n = batch["aatype"].shape[0]
    p = ParamScope(evoformer_params.to(dtype=torch.float32), ev.EVOFORMER_SCOPE)
    gen = torch.Generator().manual_seed(8)
    target_feat = torch.randn(n, 447, generator=gen)
    pair = torch.randn(n, n, 128, generator=gen)
    mask = batch["seq_mask"]
    pair_mask = (mask[:, None] & mask[None, :]).float()
    inputs, alive = [], []  # a weak reference to each MSA input; the live ones at each block's pair updates
    new, alive_new = [], []  # the same for each block's new MSA
    embed_msa = ev.embed_msa

    def embedded(*args, **kwargs):
        msa, msa_mask = embed_msa(*args, **kwargs)
        inputs.append(weakref.ref(msa))
        return msa, msa_mask

    def block_input(real, position):  # the outer product mean reads each block's MSA input first
        def wrapper(*args, **kwargs):
            inputs.append(weakref.ref(args[position]))
            return real(*args, **kwargs)
        return wrapper

    def new_msa(real):  # the MSA transition updates each block's new MSA in place, the in-place stack's the pair too
        def wrapper(*args, **kwargs):
            if args[1].shape != pair.shape:
                new.append(weakref.ref(args[1]))
            return real(*args, **kwargs)
        return wrapper

    def pair_updates(real):
        def wrapper(*args, **kwargs):
            alive.append(sum(ref() is not None for ref in inputs))
            alive_new.append(sum(ref() is not None for ref in new))
            return real(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(ev, "embed_msa", embedded)
    monkeypatch.setattr(stream_ops, "outer_product_mean", block_input(stream_ops.outer_product_mean, 0))
    monkeypatch.setattr(gpu, "outer_product_mean", block_input(gpu.outer_product_mean, 1))
    monkeypatch.setattr(gpu, "transition", new_msa(gpu.transition))
    for module, name in ((gpu, "pair_updates"), (host, "_pair_updates"), (host, "_pair_updates_chained")):
        monkeypatch.setattr(module, name, pair_updates(getattr(module, name)))
    policy = _cpu_policy(torch.float32, 4)
    kwargs = dict(permutation=torch.arange(7), num_msa=6,
                  ops=_trunk_ops(policy, streamed=streamed, chained=chained, msa_placement=msa_placement))
    if streamed:
        _on_stream(pair, policy.band_rows, lambda s: ev.embed_process_msa(p, MSA.from_batch(batch), s, pair_mask,
                                                                          target_feat, **kwargs))
    else:
        ev.embed_process_msa(p, MSA.from_batch(batch), pair, pair_mask, target_feat, **kwargs)
    blocks = len(inputs) - 1
    assert blocks >= 2 and len(alive) == blocks, f"{len(inputs)} MSA inputs, pair updates at {alive}"
    assert alive == [0] * blocks, f"the live MSA inputs at each MSA block's pair updates: {alive}"
    live = 0 if msa_placement == "pinned" else 1
    assert alive_new == [live] * blocks, f"the live new MSAs at each MSA block's pair updates: {alive_new}"
    assert [type(t).__name__ for t in fake_page_lock] == ["HostWhole"] * (msa_placement == "pinned")


def test_the_streamed_recycling_loop_serves_every_pass_from_one_grid(evoformer_params, monkeypatch):
    batch = synthetic_trunk_batch(seed=6)
    n = batch["aatype"].shape[0]
    p = ParamScope(evoformer_params.to(dtype=torch.float32), ev.EVOFORMER_SCOPE)
    target_feat = torch.randn(n, 447, generator=torch.Generator().manual_seed(7))
    perms = [torch.arange(7), torch.tensor([3, 1, 0, 2, 4, 6, 5])]
    policy = _cpu_policy(torch.float32, 4)
    want = recycle_trunk(p, batch, target_feat, perms, num_msa=6, ops=_trunk_ops(policy, streamed=False))
    recorder = _Recorder(monkeypatch, md)
    seen = []
    got = recycle_trunk(p, batch, target_feat, perms, num_msa=6, ops=_trunk_ops(policy, streamed=True),
                        on_pass=lambda i, emb: seen.append((i, emb["pair"])))
    pair_grid, template_grid = recorder.grids
    assert [i for i, _ in seen] == [0, 1] and all(pair is pair_grid for _, pair in seen)
    assert got["pair"] is pair_grid and pair_grid.data is not None and template_grid.data is None
    assert (template_grid.n, template_grid.channels) == (n, 64)
    _check(pair_grid.to_dense(), want["pair"], "recycled pair")
    _check(got["single"], want["single"], "recycled single")
    pair_grid.close()


def _slab_spies(monkeypatch, *, fail_at=None):
    """The slabs that the model module opens, and each streamed triangle multiplication's stream channels, slabs and
    whether they were open. ``fail_at`` raises at that call with slabs, as an error inside a stack would."""
    opened, calls, real = [], [], stream_ops.triangle_multiplication

    class Recording(HostSlabs):
        def __init__(self, *args, **kwargs):
            super().__init__(*args, **kwargs)
            opened.append(self)

    def spy(stream, *args, slabs=None, **kwargs):
        calls.append((stream.channels, slabs, slabs is not None and not slabs.closed))
        if fail_at is not None and sum(slab is not None for _, slab, _ in calls) == fail_at:
            raise RuntimeError("a failure inside the stack")
        return real(stream, *args, slabs=slabs, **kwargs)

    monkeypatch.setattr(md, "HostSlabs", Recording)
    monkeypatch.setattr(stream_ops, "triangle_multiplication", spy)
    return opened, calls


def test_the_trunk_loop_holds_one_template_sum_grid_for_every_pass(evoformer_params, monkeypatch):
    """With ``template_sum_in_host`` the loop opens one more host grid, of the template activations' size, for both
    passes, and closes it with the template grid before it returns. The values are those of the sum on the GPU."""
    batch = synthetic_trunk_batch(seed=6)
    n = batch["aatype"].shape[0]
    p = ParamScope(evoformer_params.to(dtype=torch.float32), ev.EVOFORMER_SCOPE)
    target_feat = torch.randn(n, 447, generator=torch.Generator().manual_seed(7))
    perms = [torch.arange(7), torch.tensor([3, 1, 0, 2, 4, 6, 5])]
    policy = _cpu_policy(torch.float32, 4)
    want = recycle_trunk(p, batch, target_feat, perms, num_msa=6, ops=_trunk_ops(policy, streamed=True))
    recorder = _Recorder(monkeypatch, md)
    given = []
    real = tm.template_embedding_streamed

    def spy(*args, sum_grid=None, **kwargs):
        given.append(sum_grid)
        return real(*args, sum_grid=sum_grid, **kwargs)

    monkeypatch.setattr(ev, "template_embedding_streamed", spy)
    got = recycle_trunk(p, batch, target_feat, perms, num_msa=6,
                        ops=_trunk_ops(policy, streamed=True, sum_in_host=True))
    pair_grid, template_grid, sum_grid = recorder.grids
    assert given == [sum_grid] * len(perms) and (sum_grid.n, sum_grid.channels) == (n, 64)
    assert template_grid.closed and sum_grid.closed and got["pair"] is pair_grid
    _check(pair_grid.to_dense(), want["pair"].to_dense(), "recycled pair")
    _check(got["single"], want["single"], "recycled single")
    pair_grid.close()
    want["pair"].close()


def test_the_trunk_loop_holds_one_slabs_tensor_and_closes_it_before_it_returns(evoformer_params, monkeypatch):
    """With ``trimul_tiles`` the loop opens one :class:`HostSlabs` of the pair grid's size for both passes, and every
    triangle multiplication of the MSA stack and the pairformer gets it open, none of the template module's. The loop
    closes it before it returns, so the diffusion phase holds none, and also when an error unwinds the loop. On the
    PyTorch backend a triangle multiplication with slabs checks them and computes on the whole grid, so the values are
    those of the loop without slabs. The embedding refuses slabs without the pair stream of the whole-trunk offload."""
    batch = synthetic_trunk_batch(seed=6)
    n = batch["aatype"].shape[0]
    p = ParamScope(evoformer_params.to(dtype=torch.float32), ev.EVOFORMER_SCOPE)
    target_feat = torch.randn(n, 447, generator=torch.Generator().manual_seed(7))
    perms = [torch.arange(7), torch.tensor([3, 1, 0, 2, 4, 6, 5])]
    banded = _trunk_ops(_one_band(torch.float32), streamed=True)
    tiled = dataclasses.replace(banded, trimul_tiles=True)
    want = recycle_trunk(p, batch, target_feat, perms, num_msa=6, ops=banded)
    opened, calls = _slab_spies(monkeypatch)
    got = recycle_trunk(p, batch, target_feat, perms, num_msa=6, ops=tiled)
    (slabs,) = opened
    assert (slabs.n, slabs.channels, slabs.dtype, slabs.closed) == (n, 128, torch.float32, True)
    trunk = [(slab, live) for channels, slab, live in calls if channels == 128]
    template = [slab for channels, slab, _ in calls if channels == 64]
    layers = sum(stack_depth(p.params, p.full_scope(scope)) for scope in (ev.MSA_STACK_SUBSCOPE,
                                                                          ev.PAIRFORMER_SUBSCOPE))
    assert trunk == [(slabs, True)] * 2 * layers * len(perms) and template and set(template) == {None}
    _check(got["pair"].to_dense(), want["pair"].to_dense(), "recycled pair")
    _check(got["single"], want["single"], "recycled single")
    got["pair"].close()
    want["pair"].close()
    opened.clear()
    calls.clear()
    monkeypatch.undo()
    opened, calls = _slab_spies(monkeypatch, fail_at=3)
    with pytest.raises(RuntimeError, match="a failure inside the stack"):
        recycle_trunk(p, batch, target_feat, perms, num_msa=6, ops=tiled)
    assert [s.closed for s in opened] == [True]
    monkeypatch.undo()
    with HostSlabs(n, 128, torch.float32, slab=16, pin=False) as slabs:
        with pytest.raises(ValueError, match="the slabs of operand b ride on the pair stream"):
            ev.evoformer_embedding(p, batch, {}, target_feat, permutation=perms[0], num_msa=6,
                                   ops=_trunk_ops(_one_band(torch.float32), streamed=False), slabs=slabs)


@pytest.mark.parametrize("trimul_tiles", [True, False], ids=["slabs", "no-slabs"])
def test_the_confidence_heads_hold_one_slabs_tensor_for_every_sample(params, monkeypatch, trimul_tiles):
    """``Model.confidence_heads`` opens one :class:`HostSlabs` beside the confidence grid for every sample, hands it to
    each sample's head and closes it after the last, also when an error unwinds the heads. Without ``trimul_tiles`` the
    heads take no slabs. The spy stands for ``heads.confidence_head``, so ``Model.confidence_head`` passes them on."""
    model = Model(params, fast_policy=_one_band(torch.float32), offload_whole_trunk=True)
    model.trunk_ops = dataclasses.replace(model.trunk_ops, trimul_tiles=trimul_tiles)
    opened, _ = _slab_spies(monkeypatch)
    seen = []

    def head(p, positions, embeddings, *args, **kwargs):
        slabs = kwargs.get("slabs")
        seen.append((kwargs["host_grid"], slabs, slabs is not None and not slabs.closed))
        if positions is None:
            raise RuntimeError("a failure in a head")
        return dict.fromkeys(md.CONFIDENCE_OUTPUT_KEYS, torch.zeros(1))

    monkeypatch.setattr(hd, "confidence_head", head)
    monkeypatch.setattr(md, "GatherInfo", types.SimpleNamespace(from_batch=lambda batch, name: None))
    grid = HostGrid(12, 128, torch.float32, pin=False)
    embeddings = {"pair": grid, "single": torch.zeros(12, 384)}
    batch = {"seq_mask": None, "asym_id": None}
    try:
        out = model.confidence_heads(batch, embeddings, [torch.zeros(1)] * 3)
        assert {key: value.shape for key, value in out.items()} == dict.fromkeys(md.CONFIDENCE_OUTPUT_KEYS, (3, 1))
        slabs = opened[0] if trimul_tiles else None
        assert len(opened) == int(trimul_tiles) and [s.closed for s in opened] == [True] * trimul_tiles
        assert {(slab, live) for _, slab, live in seen} == {(slabs, trimul_tiles)} and len(seen) == 3
        assert len({id(host_grid) for host_grid, *_ in seen}) == 1 and seen[0][0] is not grid
        with pytest.raises(RuntimeError, match="a failure in a head"):
            model.confidence_heads(batch, embeddings, [torch.zeros(1), None])
        assert [s.closed for s in opened] == [True] * (2 * trimul_tiles)
    finally:
        grid.close()


@pytest.fixture(scope="module")
def head_params(params):
    keep = (hd.CONFIDENCE_HEAD_SCOPE, hd.DISTOGRAM_HEAD_SCOPE)
    return OfficialParams({s: v for s, v in params.tree.items() if s.startswith(keep)})


def _confidence(p, embeddings, positions, seq_mask, asym_id, pseudo_beta, *, dtype, ops, host_grid=None):
    return hd.confidence_head(p, positions, embeddings, seq_mask, pseudo_beta, asym_id, dtype=dtype, num_layers=2,
                              ops=ops, host_grid=host_grid)


@pytest.mark.parametrize(("dtype", "chained"), [pytest.param(torch.bfloat16, True, id="dtype1-True")])
def test_the_streamed_confidence_pairformer_equals_the_gpu_pair_path_on_the_cpu(head_params, monkeypatch, dtype,
                                                                               chained):
    embeddings, positions, seq_mask, asym_id, pseudo_beta = _inputs(13, 3, pair_dtype=dtype, seed=2)
    p = ParamScope(head_params, hd.CONFIDENCE_HEAD_SCOPE)
    policy = _cpu_policy(dtype, 4)
    want = _confidence(p, embeddings, positions, seq_mask, asym_id, pseudo_beta, dtype=dtype,
                       ops=_trunk_ops(policy, streamed=False))
    grid = _grid(embeddings["pair"])
    hosted = dict(embeddings, pair=grid)
    ops = _trunk_ops(policy, streamed=True, chained=chained)
    got = _confidence(p, hosted, positions, seq_mask, asym_id, pseudo_beta, dtype=dtype, ops=ops)
    confidence_grid = HostGrid(13, 128, dtype, pin=False)
    again = _confidence(p, hosted, positions, seq_mask, asym_id, pseudo_beta, dtype=dtype, ops=ops,
                        host_grid=confidence_grid)
    assert confidence_grid.data is not None  # a given grid stays open for the next sample
    for key in want:
        _check(got[key], want[key], key)
        _check(again[key], want[key], f"{key}, given grid")
    with pytest.raises(ValueError, match="HostGrid"):
        _confidence(p, embeddings, positions, seq_mask, asym_id, pseudo_beta, dtype=dtype, ops=ops)
    confidence_grid.close()
    # With slabs the streamed pairformer's triangle multiplications check them and, on the PyTorch backend, compute on
    # the whole grid, so the values stay. Only the streamed head carries slabs, to each triangle multiplication of
    # the pairformer's stream.
    unbanded = _trunk_ops(_one_band(dtype), streamed=True)
    with HostSlabs(13, 128, dtype, slab=16, pin=False) as slabs:
        _, calls = _slab_spies(monkeypatch)
        tiled = hd.confidence_head(p, positions, hosted, seq_mask, pseudo_beta, asym_id, dtype=dtype, num_layers=2,
                                   ops=dataclasses.replace(unbanded, trimul_tiles=True), slabs=slabs)
        monkeypatch.undo()
        assert calls == [(128, slabs, True)] * 2 * 2   # two blocks of two triangle multiplications
        for key in want:
            _check(tiled[key], want[key], f"{key}, slabs")
        for pair in (embeddings["pair"], grid):   # the GPU path, and the trunk pair in host memory after the trunk
            with pytest.raises(ValueError, match="the slabs of operand b ride on the confidence pair"):
                hd.confidence_head(p, positions, dict(embeddings, pair=pair), seq_mask, pseudo_beta, asym_id,
                                   dtype=dtype, num_layers=2, ops=_trunk_ops(policy, streamed=False), slabs=slabs)
    grid.close()


@pytest.mark.parametrize("whole_trunk", [pytest.param(True, id="whole-trunk"), pytest.param(False, id="after-trunk")])
def test_the_confidence_head_frees_the_bands_of_its_pair_build_on_the_cpu(head_params, monkeypatch, whole_trunk):
    """On a GPU the bands of the pair build are ring buffers: the read bands of the trunk pair, and with the whole-trunk
    offload the write bands of the confidence pair. No name may keep a band alive after the build. On a GPU the
    pairformer starts without the last read band only: the last write band is a view of the stream's pool, freed when
    block 1's triangle multiplication grows the pool. On the CPU no band storage may live at the pairformer or heads."""
    embeddings, positions, seq_mask, asym_id, pseudo_beta = _inputs(13, 3, pair_dtype=torch.bfloat16, seed=2)
    p = ParamScope(head_params, hd.CONFIDENCE_HEAD_SCOPE)
    ops = _trunk_ops(_cpu_policy(torch.bfloat16, 4), streamed=whole_trunk)
    built, live = [], {}
    name = "lockstep" if whole_trunk else "read_bands"  # the loop of the pair build in each branch
    build = getattr(hd, name)

    def recorded_build(*args, **kwargs):
        for items in build(*args, **kwargs):
            bands = items if whole_trunk else (items,)
            built.extend(weakref.ref(band.untyped_storage()) for _, _, band in bands)
            yield items

    def counted(stage, run):
        def wrapper(*args, **kwargs):
            live[stage] = sum(ref() is not None for ref in built)
            return run(*args, **kwargs)
        return wrapper

    monkeypatch.setattr(hd, name, recorded_build)
    monkeypatch.setattr(hd, "_row_outputs_to_host", counted("heads", hd._row_outputs_to_host))
    ops = dataclasses.replace(ops, pairformer_stack=counted("pairformer", ops.pairformer_stack))
    grid = _grid(embeddings["pair"])
    try:
        _confidence(p, dict(embeddings, pair=grid), positions, seq_mask, asym_id, pseudo_beta, dtype=torch.bfloat16,
                    ops=ops)
    finally:
        grid.close()
    assert len(built) == (8 if whole_trunk else 4)  # a read band, and a write band, for each of 4 bands of 13 rows
    assert live == {"pairformer": 0, "heads": 0}


@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float32])
def test_the_confidence_head_after_the_trunk_equals_the_gpu_pair_path_on_the_cpu(head_params, dtype):
    """The trunk pair in host memory and the confidence pair whole on the device, 13 tokens in bands of 4 rows with a
    tail of 1 row. In float32 the column bands of the confidence pair are views of it, not copies."""
    embeddings, positions, seq_mask, asym_id, pseudo_beta = _inputs(13, 3, pair_dtype=dtype, seed=2)
    p = ParamScope(head_params, hd.CONFIDENCE_HEAD_SCOPE)
    ops = _trunk_ops(_cpu_policy(dtype, 4), streamed=False)
    want = _confidence(p, embeddings, positions, seq_mask, asym_id, pseudo_beta, dtype=dtype, ops=ops)
    grid = _grid(embeddings["pair"])
    try:
        got = _confidence(p, dict(embeddings, pair=grid), positions, seq_mask, asym_id, pseudo_beta, dtype=dtype,
                          ops=ops)
    finally:
        grid.close()
    assert set(got) == set(want)
    for key in want:
        _check(got[key], want[key], key)


class _NewTensors(TorchDispatchMode):
    """The operations that run under the mode and the most elements of a tensor that one of them makes: an output
    that shares no storage with an input. Views and in-place results, such as the byte views of a host grid's copies,
    make no tensor."""

    def __init__(self):
        super().__init__()
        self.operations, self.largest = 0, 0

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        out = func(*args, **(kwargs or {}))
        inputs = {t.untyped_storage().data_ptr() for t in tree_leaves((args, kwargs)) if isinstance(t, torch.Tensor)}
        for t in tree_leaves(out):
            if isinstance(t, torch.Tensor) and t.untyped_storage().data_ptr() not in inputs:
                self.largest = max(self.largest, t.numel())
        self.operations += 1
        return out


@pytest.mark.parametrize("whole_trunk", [pytest.param(True, id="whole-trunk"), pytest.param(False, id="after-trunk")])
def test_no_pass_of_the_output_heads_makes_whole_left_logits_on_the_cpu(head_params, monkeypatch, whole_trunk):
    """The left half distance logits are ``[N, N, 64]``. Each pass of the output heads of a host pair builds them one
    band of rows or of columns at a time, so no tensor that a pass makes holds ``N·N·64`` elements. The guard watches
    the two passes only, as the confidence pair itself holds ``N·N·128``. At 30 tokens in bands of 4 rows, with a tail
    of 2 rows, a float32 band of the pair holds about 27% of ``N·N·64`` elements."""
    n, band_rows = 30, 4
    embeddings, positions, seq_mask, asym_id, pseudo_beta = _inputs(n, 3, pair_dtype=torch.bfloat16, seed=3)
    p = ParamScope(head_params, hd.CONFIDENCE_HEAD_SCOPE)
    ops = _trunk_ops(_cpu_policy(torch.bfloat16, band_rows), streamed=whole_trunk)
    made = {}

    def watched(stage, run):
        def wrapper(*args, **kwargs):
            with _NewTensors() as mode:
                out = run(*args, **kwargs)
            made[stage] = mode
            return out
        return wrapper

    monkeypatch.setattr(hd, "_row_outputs_to_host", watched("first pass", hd._row_outputs_to_host))
    monkeypatch.setattr(hd, "_pde_by_rows", watched("PDE pass", hd._pde_by_rows))
    grid = _grid(embeddings["pair"])
    try:
        _confidence(p, dict(embeddings, pair=grid), positions, seq_mask, asym_id, pseudo_beta, dtype=torch.bfloat16,
                    ops=ops)
    finally:
        grid.close()
    assert set(made) == {"first pass", "PDE pass"}
    for stage, mode in made.items():
        assert mode.largest < n * n * 64, f"the {stage} made a tensor of {mode.largest} elements, N·N·64 or more"
    for stage, mode in made.items():  # the mode saw the band work: a float32 band of the pair, 128 channels
        assert mode.operations > 0 and mode.largest >= band_rows * n * 128, (stage, mode.operations, mode.largest)


@pytest.mark.slow
def test_the_model_hands_its_prefetch_depth_to_each_stream_on_the_cpu(monkeypatch, random_af3_params):
    """The pair grid of each pass, the template activations and the confidence pair: each stream takes the model's
    depth, and so does each read of the trunk pair by the sampler and the heads. On the CPU a stream copies its bands plainly, so the outputs are those of one band of prefetch."""
    batch, _ = synthetic_model_batch(seed=6)
    params = random_af3_params.to(dtype=torch.float32)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=6, trimul_band_rows=6)
    kwargs = {"num_recycles": 1, "return_embeddings": True, "sampling": {"num_steps": 1, "num_samples": 2}}
    config = OfficialAF3Config(num_msa=4)
    want = Model(params, config, fast_policy=policy, offload_whole_trunk=True)(
        batch, generator=torch.Generator().manual_seed(7), **kwargs)
    made, init = [], PairStream.__init__

    def spy(self, grid, device, band_rows, **kw):
        made.append((grid.channels, kw.get("prefetch_depth")))
        init(self, grid, device, band_rows, **kw)

    monkeypatch.setattr(PairStream, "__init__", spy)
    reads = []
    for module in (dh, hd):
        def read(*args, _real=module.read_bands, **kw):
            reads.append(kw.get("prefetch_depth"))
            return _real(*args, **kw)

        monkeypatch.setattr(module, "read_bands", read)
    for depth in (0, 3):
        made.clear()
        reads.clear()
        model = Model(params, config, fast_policy=policy, offload_whole_trunk=True, prefetch_depth=depth)
        assert model.trunk_ops.prefetch_depth == depth
        got = model(batch, generator=torch.Generator().manual_seed(7), **kwargs)
        _assert_same_outputs(_flat(got), _flat(want))
        assert {d for _, d in made} == {depth}
        assert reads and set(reads) == {depth}   # the pair conditioning, the confidence input and the distogram
    assert {channels for channels, _ in made} == {128, 64}   # the pair and confidence grids, the template grid


def test_the_trunk_in_host_memory_needs_the_fused_stacks_and_bands(params):
    with pytest.raises(ValueError, match="offload_whole_trunk needs a fast_policy"):
        Model(params, offload_whole_trunk=True)
    with pytest.raises(ValueError, match="implies offload_whole_template"):
        TrunkOps(band_rows=4, offload_whole_trunk=True)
    with pytest.raises(ValueError, match="offload_whole_chained chains"):
        fast_trunk_ops(_cpu_policy(torch.float32, 4), offload_whole_chained=True)
    with pytest.raises(ValueError, match="trimul_tiles runs the tile schedule"):
        TrunkOps(band_rows=4, offload_whole_template=True, trimul_tiles=True)
    triton = FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=128)
    every = {"offload_whole_trunk": True}
    for policy, keywords in ((triton, {}), (triton, {**every, "offload_whole_chained": True}),
                             (_one_band(torch.float32), every),
                             (dataclasses.replace(triton, trimul_contraction="cublas"), every),
                             (dataclasses.replace(triton, trimul_band_rows=128), every)):
        with pytest.raises(ValueError, match="trimul_tiles"):
            fast_trunk_ops(policy, trimul_tiles=True, **keywords)
    assert fast_trunk_ops(dataclasses.replace(triton, trimul_band_rows=256), offload_whole_trunk=True,
                          trimul_tiles=True).trimul_tiles
    ops = fast_trunk_ops(_cpu_policy(torch.float32, 4), offload_whole_trunk=True)
    assert ops.pairformer_stack.func is st.stream_pairformer_stack
    assert ops.msa_stack.func is st.stream_msa_stack and ops.template_iteration.func is st.stream_pairformer_iteration
    assert ops.prefetch_depth == 1
    assert fast_trunk_ops(_cpu_policy(torch.float32, 4), offload_whole_trunk=True, prefetch_depth=2).prefetch_depth == 2


# ------------------------------------------------------------------ on a GPU


def _gpu_policy(trimul_band_rows):
    """Recompute mode's fused stacks at the official precision: Triton, BF16, bands of 128 rows."""
    return dataclasses.replace(FastPolicy(), band_rows=128, trimul_band_rows=trimul_band_rows)


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("prefetch_depth", "n", "trimul_band_rows", "name"), [
    pytest.param(1, 208, 128, "triangle_multiplication_incoming", id="1-208-128-triangle_multiplication_incoming"),
    pytest.param(3, 208, 128, "triangle_multiplication_outgoing", id="3-208-128-triangle_multiplication_outgoing"),
])
def test_each_streamed_operation_keeps_every_bit_on_a_gpu(params, name, n, trimul_band_rows, prefetch_depth):
    if trimul_band_rows != 128 and not name.startswith("triangle_multiplication"):
        pytest.skip("only triangle multiplication reads trimul_band_rows")
    gpu_params = params.to(device="cuda")
    with float32_matmul_precision("high"):
        label = _check_operation(name, gpu_params, n, _gpu_policy(trimul_band_rows), "cuda", seed=n,
                                 prefetch_depth=prefetch_depth)
    print(f"{torch.cuda.get_device_name()} {label}: bit-identical")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("prefetch_depth", "n", "trimul_band_rows", "chained"), [
    pytest.param(0, 208, 256, False, id="0-208-256-False"),
    pytest.param(1, 1024, 128, True, id="1-1024-128-True"),
    pytest.param(2, 208, 256, True, id="2-208-256-True"),
    pytest.param(3, 1024, 256, True, id="3-1024-256-True"),
])
def test_the_streamed_stacks_keep_every_bit_on_a_gpu(params, n, trimul_band_rows, chained, prefetch_depth):
    with float32_matmul_precision("high"):
        label = _check_stacks(params.to(device="cuda"), n, _gpu_policy(trimul_band_rows), "cuda", chained=chained,
                              band_rows=128, seed=n, prefetch_depth=prefetch_depth)
    print(f"{torch.cuda.get_device_name()} trimul_band_rows={trimul_band_rows} {label}: the streamed stacks are "
          f"bit-identical")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("prefetch_depth", "num_templates", "n", "chained", "output_in_bands", "sum_in_host"), [
    pytest.param(0, 1, 208, False, False, False, id="0-1-208-False"),
    pytest.param(3, 2, 1024, True, False, False, id="3-2-1024-True"),
    pytest.param(0, 1, 208, False, True, False, id="0-1-208-False-bands"),   # a tail band of 80 rows
    pytest.param(3, 2, 1024, True, True, False, id="3-2-1024-True-bands"),
    pytest.param(1, 1, 2048, True, True, False, id="1-1-2048-True-bands"),
    # the template sum in host memory, with the output product in bands
    pytest.param(1, 4, 1024, False, True, True, id="1-4-1024-False-bands-sum-in-host"),
    pytest.param(1, 4, 2048, False, True, True, id="1-4-2048-False-bands-sum-in-host"),
])
def test_the_streamed_template_module_keeps_every_bit_on_a_gpu(evoformer_params, monkeypatch, n, num_templates,
                                                               chained, prefetch_depth, output_in_bands, sum_in_host):
    """With ``output_in_bands`` the switch runs the template output product in bands of 128 rows, against the
    whole product of the in-place module. With ``sum_in_host`` the template sum adds into a host grid of zeros."""
    from src.models.af3 import templates as tm

    monkeypatch.setattr(tm, "TEMPLATE_OUTPUT_IN_BANDS", output_in_bands)
    p = ParamScope(evoformer_params.to(device="cuda"), ev.EVOFORMER_SCOPE)
    batch, pair, pair_mask = _template_inputs(n, num_templates, dtype=torch.bfloat16, seed=n, device="cuda")
    policy = _gpu_policy(256)
    with float32_matmul_precision("high"):
        want = _template_module(p, batch, pair, pair_mask, policy, streamed=False)
        got = _template_module(p, batch, pair, pair_mask, policy, streamed=True, chained=chained,
                               prefetch_depth=prefetch_depth, sum_in_host=sum_in_host)
    _check(got, want, f"template module N={n}, {num_templates} slots, chained={chained}, depth {prefetch_depth}, "
                      f"output_in_bands={output_in_bands}, sum_in_host={sum_in_host}")
    print(f"{torch.cuda.get_device_name()} template module N={n} slots={num_templates} chained={chained} "
          f"prefetch_depth={prefetch_depth} output_in_bands={output_in_bands} sum_in_host={sum_in_host}: "
          "bit-identical")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("prefetch_depth", "n", "chained"), [
    pytest.param(1, 208, True, id="1-208-True"),
    pytest.param(3, 1024, False, id="3-1024-False"),
])
def test_a_streamed_trunk_pass_and_the_confidence_head_keep_every_bit_on_a_gpu(params, n, chained, prefetch_depth):
    gpu_params = params.to(device="cuda")
    batch = {k: v.to("cuda") for k, v in _model_batch(n).items()}
    p = ParamScope(gpu_params, ev.EVOFORMER_SCOPE)
    gen = torch.Generator().manual_seed(5)
    target_feat = torch.randn(n, 447, generator=gen).to("cuda", torch.bfloat16)
    prev = {"pair": torch.randn(n, n, 128, generator=gen).to("cuda", torch.bfloat16),
            "single": torch.randn(n, 384, generator=gen).cuda()}
    policy = _gpu_policy(256)
    kwargs = dict(permutation=torch.arange(6, device="cuda"), num_msa=4, num_pairformer_layers=2)
    with float32_matmul_precision("high"):
        want = ev.evoformer(p, batch, dict(prev), target_feat, ops=_trunk_ops(policy, streamed=False), **kwargs)
        streamed_ops = _trunk_ops(policy, streamed=True, chained=chained, prefetch_depth=prefetch_depth)
        got = ev.evoformer(p, batch, dict(prev), target_feat, ops=streamed_ops, **kwargs)
        torch.cuda.synchronize()
        grid = got["pair"]
        _check(grid.to_dense().cuda(), want["pair"], f"trunk pass pair N={n}")
        _check(got["single"], want["single"], f"trunk pass single N={n}")
        head = ParamScope(gpu_params, hd.CONFIDENCE_HEAD_SCOPE)
        embeddings = {"pair": want["pair"], "single": want["single"].float(), "target_feat": target_feat}
        positions = 6.0 * torch.randn(n, 24, 3, generator=gen).cuda()
        pseudo_beta = hd.GatherInfo.from_batch(batch, "token_atoms_to_pseudo_beta")
        want_confidence = _confidence(head, embeddings, positions, batch["seq_mask"], batch["asym_id"], pseudo_beta,
                                      dtype=torch.bfloat16, ops=_trunk_ops(policy, streamed=False))
        got_confidence = _confidence(head, dict(embeddings, pair=grid), positions, batch["seq_mask"],
                                     batch["asym_id"], pseudo_beta, dtype=torch.bfloat16, ops=streamed_ops)
        for key in want_confidence:
            _check(got_confidence[key], want_confidence[key].to(got_confidence[key].device), f"{key} N={n}")
        diffusion_head = ParamScope(gpu_params, dh.HEAD_SCOPE)
        _check(dh.pair_conditioning(diffusion_head, batch, grid, band_rows=128),
               dh.pair_conditioning(diffusion_head, batch, want["pair"], band_rows=128), f"pair conditioning N={n}")
    grid.close()
    print(f"{torch.cuda.get_device_name()} N={n} chained={chained} prefetch_depth={prefetch_depth}: the trunk pass, "
          f"the confidence head and the pair conditioning are bit-identical")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("prefetch_depth", "mode", "chained"), [
    pytest.param(0, "store", False, id="0-store-False"),
    pytest.param(1, "recompute", True, id="1-recompute-True"),
])
def test_the_model_with_the_trunk_pair_in_host_memory_keeps_every_bit(mode, chained, prefetch_depth, random_af3_params):
    """Step 4 against steps 1 to 3 (recompute mode), or against the model without the offload (store mode)."""
    num_tokens = 208
    batch = {k: v.to("cuda") for k, v in _model_batch(num_tokens).items()}
    params = random_af3_params.to(device="cuda")
    policy = _gpu_policy(256)
    config = OfficialAF3Config(num_msa=4)
    sampling = dict(num_steps=3, num_samples=2, batch_samples=True, cuda_graph=True)
    sampling.update(dict(cache_pair_logits=False, offload_whole=True) if mode == "recompute" else {})

    def run(offload_whole_trunk):
        model = Model(params, config, PrecisionPolicy("official"), fast_policy=policy,
                      offload_whole_template=mode == "recompute", offload_whole_trunk=offload_whole_trunk,
                      offload_whole_chained=offload_whole_trunk and chained,
                      prefetch_depth=prefetch_depth if offload_whole_trunk else 1)
        generator = torch.Generator(device="cuda").manual_seed(0)
        return _flat(model(batch, num_recycles=1, generator=generator, sampling=sampling, return_embeddings=True))

    with float32_matmul_precision("high"):
        want = run(False)
        got = run(True)
    _assert_same_outputs(got, want)
    assert torch.isfinite(want["atom_positions"]).all()
    print(f"{torch.cuda.get_device_name()} model N={num_tokens} {mode} mode chained={chained} "
          f"prefetch_depth={prefetch_depth}: every output bit-identical")
