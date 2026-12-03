"""Store mode's pair logits in host memory: the cache streamed into each denoiser call one block ahead.

Store mode with the whole-run offload builds its cache of the 24 blocks' pair logits in bands of token rows
(``diffusion_static``'s ``cache_in_bands``). With ``host_logits`` the same build stores the same bytes in page-locked
host memory, a ``HostStack`` of 384 slices of ``N x N``, block by block. Each denoiser call reads each block's
``[16, N, N]`` logits into one of two GPU buffers, one block ahead (``read_slices``), and the flash kernel reads the
buffer with the shape, strides and dtype of a block of the GPU cache. The claims:

1. The stack holds the bytes of the GPU cache, and the reads give each block's logits. The GPU then holds two
   buffers of one block, not the cache.
2. The samples equal those of store mode with the whole-run offload bit for bit, on any backend, with one denoiser
   call per sample and one for all. Against recompute mode only closeness holds on the PyTorch backend.
3. The sampler closes the stack when it ends or fails, and the build closes it when it fails. The flags refuse what
   they do not build, and a call without the flag is unchanged.

The CPU tests run the PyTorch backend with random weights at 28 tokens, 4 of them masked, as
``test_diffusion_bf16_cache.py``. The CUDA tests run the Triton backend at N=208 (bands of 128 rows, a tail band of 80)
and N=1024, with TF32 and IEEE float32 products, and compare with ``torch.equal``:

- H-a. The stack holds the bits of the banded GPU cache, with the BF16 trunk pair on the GPU and in a host grid.
- H-b. The samples equal store mode with the whole-run offload, with and without the CUDA graph, one denoiser call
  per sample and one for all, with the BF16 and the float32 cache.
- H-c. With the BF16 cache the samples equal recompute mode with the whole-run offload and plain store mode.
- H-d. ``Model`` in store mode with every phase of the whole-run offload and the logits in host memory, and with the
  control's phases, equals plain store mode in every output.
"""

import dataclasses
import importlib.util

import pytest
import torch

from src.models.af3 import OfficialAF3Config, ParamScope, PrecisionPolicy
from src.models.af3 import diffusion as dh
from src.models.af3.model import Model
from src.models.af3.offload_rules import RULES
from src.models.af3.residency import residency_from_offload
from src.runtime.host_grid import HostStack, read_slices
from src.runtime.legacy.offload_list import parse
from src.runtime.memory import close_pair
from src.runtime.policy import FastPolicy
from tests.core.models.af3.test_diffusion_bf16_cache import _bf16_pair_case, _case, _sampler_case, _static
from tests.core.models.af3.test_diffusion_offload import assert_same_leaves, float32_matmul_precision
from tests.core.models.af3.test_heads_offload import _assert_same_outputs, _flat, _model_batch

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")
BF16 = torch.bfloat16
NUM_TOKENS = 28
SUPER_BLOCKS = dh.NUM_BLOCKS // dh.SUPER_BLOCK_SIZE
HEADS = 16


@pytest.fixture(scope="module")
def random_head(random_af3_params):
    return ParamScope(random_af3_params, dh.HEAD_SCOPE)


def same_bytes(a, b):
    return a.shape == b.shape and a.dtype == b.dtype and torch.equal(a.contiguous().view(torch.uint8),
                                                                     b.contiguous().view(torch.uint8))


def _check_stack(got, cache, n):
    """``got`` holds the logits of ``cache``, the GPU cache of the same build, in host memory, and two buffers."""
    stack = got.token_logits_host
    assert got.token_pair_logits is None and got.token_pair_act is None and got.pair_cond is None
    assert (stack.count, stack.side, stack.dtype) == (dh.NUM_BLOCKS * HEADS, n, cache.token_pair_logits[0].dtype)
    want = torch.stack(cache.token_pair_logits).cpu()  # [6, 4, 16, N, N]
    assert same_bytes(stack.values().view(want.shape), want)
    buffers = got.token_logits_buffers  # the GPU holds two blocks of logits, not the cache
    assert len(buffers) == 2 and all(b.numel() == HEADS * n * n and b.dtype == stack.dtype for b in buffers)
    assert_same_leaves(got.atoms, cache.atoms)


# ------------------------------------------------------------------ on the CPU


@pytest.mark.parametrize(("band_rows", "host", "cache_dtype"), [
    pytest.param(5, True, BF16, id="5-True-bf16"),
    pytest.param(13, False, torch.float32, id="13-False-float32"),
])
def test_the_stack_holds_the_bytes_of_the_banded_cache(random_head, band_rows, host, cache_dtype):
    """Bands of 5 rows (28 = 5 x 5 + 3) and 13 rows (28 = 2 x 13 + 2), with the trunk pair in a host grid or not."""
    batch, emb = _case(BF16)
    common = dict(band_rows=band_rows, attention_backend="torch", cache_dtype=cache_dtype, cache_in_bands=True)
    cache = _static(random_head, batch, emb, host=host, **common)
    got = _static(random_head, batch, emb, host=host, host_logits=True, **common)
    stack = got.token_logits_host
    try:
        assert not stack.pinned  # page-locking needs CUDA
        _check_stack(got, cache, NUM_TOKENS)
        seen = []
        for first, stop, logits in read_slices(stack, HEADS, "cpu", buffers=got.token_logits_buffers):
            block = first // HEADS
            assert torch.equal(logits, cache.token_pair_logits[block // 4][block % 4]), block
            assert logits.stride() == cache.token_pair_logits[0][0].stride()
            seen.append((first, stop))
        assert seen == [(HEADS * k, HEADS * (k + 1)) for k in range(dh.NUM_BLOCKS)]
    finally:
        stack.close()


@pytest.mark.parametrize(("batch_samples", "cache_dtype"), [
    pytest.param(True, BF16, id="True-bf16"),
    pytest.param(False, torch.float32, id="False-float32"),
])
def test_the_samples_equal_store_mode_with_the_whole_run_offload(random_head, batch_samples, cache_dtype):
    batch, emb, kwargs = _sampler_case()
    kwargs.update(cache_pair_logits=True, offload_whole=True, batch_samples=batch_samples, cache_dtype=cache_dtype)
    want = dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    got = dh.sample_diffusion(random_head, batch, dict(emb), host_logits=True, **kwargs)
    assert torch.isfinite(want["atom_positions"]).all()
    assert torch.equal(got["atom_positions"], want["atom_positions"])


def test_the_samples_follow_recompute_mode_within_the_backends_tolerance(random_head):
    batch, emb, kwargs = _sampler_case()
    kwargs.update(offload_whole=True, batch_samples=True, cache_dtype=BF16)
    got = dh.sample_diffusion(random_head, batch, dict(emb), cache_pair_logits=True, host_logits=True, **kwargs)
    recompute = dh.sample_diffusion(random_head, batch, dict(emb), cache_pair_logits=False, **kwargs)
    # The PyTorch backend's products claim no band identity, so a logit may move by one BF16 step.
    torch.testing.assert_close(got["atom_positions"], recompute["atom_positions"], atol=1e-2, rtol=1e-3)


def test_the_sampler_and_the_build_close_the_stack(random_head, monkeypatch):
    batch, emb, kwargs = _sampler_case()
    kwargs.update(cache_pair_logits=True, offload_whole=True, host_logits=True, cache_dtype=BF16)
    stacks = []

    class Recorded(HostStack):
        def __init__(self, *args, **kw):
            super().__init__(*args, **kw)
            stacks.append(self)

    monkeypatch.setattr(dh, "HostStack", Recorded)
    dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    assert len(stacks) == 1 and stacks[-1].closed

    def failed(*args, **kw):
        raise RuntimeError("the sampler failed")

    with monkeypatch.context() as patch:
        patch.setattr(dh, "sample", failed)
        with pytest.raises(RuntimeError, match="the sampler failed"):
            dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    assert len(stacks) == 2 and stacks[-1].closed
    real, calls = dh.super_block_projection, []

    def fails_in_the_build(*args, **kw):
        calls.append(None)
        if len(calls) == 8:  # the second band's second super-block
            raise RuntimeError("out of memory in the build")
        return real(*args, **kw)

    monkeypatch.setattr(dh, "super_block_projection", fails_in_the_build)
    with pytest.raises(RuntimeError, match="out of memory in the build"):
        dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    assert len(stacks) == 3 and stacks[-1].closed


def test_the_host_logits_refuse_what_they_do_not_build(random_head):
    batch, emb = _case()
    with pytest.raises(ValueError, match="needs cache_in_bands"):
        dh.diffusion_static(random_head, batch, emb, keep_pair_cond=False, band_rows=5, attention_backend="torch",
                            host_logits=True)
    _, _, sampling = _sampler_case()
    sampling.update(host_logits=True)
    for kwargs in (dict(sampling, cache_pair_logits=False, offload_whole=True), dict(sampling, offload_whole=False)):
        with pytest.raises(ValueError, match="needs cache_pair_logits and offload_whole"):
            dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    # The static parts of a run must hold the token transformer's logits in some form.
    static = _static(random_head, batch, emb, band_rows=5, attention_backend="torch", cache_in_bands=True)
    empty = dataclasses.replace(static, token_pair_logits=None)
    positions = torch.zeros(*batch["pred_dense_atom_mask"].shape, 3)
    with pytest.raises(ValueError, match="hold no pair logits"):
        dh.diffusion_head(random_head, positions, 1.0, batch, emb, static=empty, attention_backend="torch")


def test_the_transformer_reads_every_block_of_the_logits_in_order(random_head):
    gen = torch.Generator().manual_seed(3)
    act, single_cond = torch.randn(NUM_TOKENS, 768, generator=gen), torch.randn(NUM_TOKENS, 384, generator=gen)
    mask, logits = torch.ones(NUM_TOKENS), torch.randn(HEADS, NUM_TOKENS, NUM_TOKENS, generator=gen)
    transformer = random_head.child("transformer")

    def run(blocks, **kwargs):
        return dh.diffusion_transformer(transformer, act, mask, single_cond, None, attention_backend="torch",
                                        pair_logit_blocks=blocks, **kwargs)

    def blocks(count, shift=0):
        return iter([(HEADS * (k + shift), HEADS * (k + shift + 1), logits) for k in range(count)])

    pair_logits = [logits.expand(dh.SUPER_BLOCK_SIZE, *logits.shape)] * SUPER_BLOCKS
    want = dh.diffusion_transformer(transformer, act, mask, single_cond, None, attention_backend="torch",
                                    pair_logits=pair_logits)
    assert torch.equal(run(blocks(dh.NUM_BLOCKS)), want)
    with pytest.raises(ValueError, match="ended before block 3"):
        run(blocks(3))
    with pytest.raises(ValueError, match=r"more than 24 blocks"):
        run(blocks(dh.NUM_BLOCKS + 1))
    with pytest.raises(ValueError, match=r"block 0 reads slices \[0, 16\)"):
        run(blocks(dh.NUM_BLOCKS, shift=1))
    for clash in (dict(pair_logits=pair_logits), dict(pair_act=torch.zeros(NUM_TOKENS, NUM_TOKENS, 128)),
                  dict(query_band_rows=8)):
        with pytest.raises(ValueError, match="takes no pair_logits, pair_act or query_band_rows"):
            run(blocks(dh.NUM_BLOCKS), **clash)


# ------------------------------------------------------------------ bit identity on a GPU


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "host", "precision", "cache_dtype"), [
    pytest.param(208, True, "high", BF16, id="208-True-high-bf16"),
    pytest.param(208, False, "highest", torch.float32, id="208-False-highest-float32"),
    pytest.param(1024, False, "highest", BF16, id="1024-False-highest-bf16"),
    pytest.param(1024, True, "high", torch.float32, id="1024-True-high-float32"),
])
def test_h_a_the_stack_holds_the_bits_of_the_banded_cache(num_tokens, host, precision, cache_dtype):
    head, batch, emb, _ = _bf16_pair_case(num_tokens)
    common = dict(band_rows=128, attention_backend="triton", cache_dtype=cache_dtype, cache_in_bands=True)
    with float32_matmul_precision(precision):
        cache = _static(head, batch, emb, host=host, **common)
        got = _static(head, batch, emb, host=host, host_logits=True, **common)
    stack = got.token_logits_host
    try:
        torch.cuda.synchronize()
        assert stack.pinned and stack.registered_bytes == stack.nbytes
        assert all(b.is_cuda for b in got.token_logits_buffers)
        _check_stack(got, cache, num_tokens)
    finally:
        stack.close()
    print(f"{torch.cuda.get_device_name()} H-a N={num_tokens} host={host} {precision} {cache_dtype}: the stack holds "
          f"the bits of the banded cache")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision", "cuda_graph", "batch_samples", "cache_dtype"), [
    pytest.param(208, "high", True, True, BF16, id="208-high-True-True-bf16"),
    pytest.param(208, "highest", True, False, torch.float32, id="208-highest-True-False-float32"),
    pytest.param(1024, "highest", False, True, torch.float32, id="1024-highest-False-True-float32"),
    pytest.param(1024, "high", False, False, BF16, id="1024-high-False-False-bf16"),
])
def test_h_b_the_samples_equal_store_mode_with_the_whole_run_offload(num_tokens, precision, cuda_graph, batch_samples,
                                                                     cache_dtype):
    head, batch, emb, gen = _bf16_pair_case(num_tokens)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=3, num_samples=2, draws=draws, cache_pair_logits=True, band_rows=128,
                  attention_backend="triton", cuda_graph=cuda_graph, batch_samples=batch_samples,
                  cache_dtype=cache_dtype, offload_whole=True)
    cached, hosted = dict(emb), dict(emb)
    with float32_matmul_precision(precision):
        want = dh.sample_diffusion(head, batch, cached, **kwargs)
        got = dh.sample_diffusion(head, batch, hosted, host_logits=True, **kwargs)
    close_pair(cached)
    close_pair(hosted)
    assert torch.isfinite(want["atom_positions"]).all()
    assert torch.equal(got["atom_positions"], want["atom_positions"])


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision", "cuda_graph"), [
    pytest.param(208, "high", True, id="208-high-True"),
    pytest.param(1024, "highest", False, id="1024-highest-False"),
])
def test_h_c_the_samples_equal_recompute_mode_and_plain_store_mode(num_tokens, precision, cuda_graph):
    head, batch, emb, gen = _bf16_pair_case(num_tokens)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=3, num_samples=2, draws=draws, band_rows=128, attention_backend="triton",
                  cuda_graph=cuda_graph, batch_samples=True, cache_dtype=BF16)
    hosted, recomputed = dict(emb), dict(emb)
    with float32_matmul_precision(precision):
        got = dh.sample_diffusion(head, batch, hosted, cache_pair_logits=True, offload_whole=True, host_logits=True,
                                  **kwargs)
        recompute = dh.sample_diffusion(head, batch, recomputed, cache_pair_logits=False, offload_whole=True, **kwargs)
        store = dh.sample_diffusion(head, batch, dict(emb), cache_pair_logits=True, **kwargs)
    close_pair(hosted)
    close_pair(recomputed)
    assert torch.isfinite(store["atom_positions"]).all()
    assert torch.equal(got["atom_positions"], recompute["atom_positions"])
    assert torch.equal(got["atom_positions"], store["atom_positions"])


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "phases"), [
    pytest.param(208, "the control", id="208-the control"),
    pytest.param(1024, "every phase", id="1024-every phase"),
    pytest.param(2048, "every phase", id="2048-every phase"),
])
def test_h_d_the_model_with_the_logits_in_host_memory_keeps_every_bit(num_tokens, phases, random_af3_params):
    """As G4 of ``test_store_offload.py``, with the logits in host memory."""
    batch = {k: v.to("cuda") for k, v in _model_batch(num_tokens).items()}
    params = random_af3_params.to(device="cuda")
    config = OfficialAF3Config(num_msa=4)
    pair = "pair:trunk+diffusion+confidence" if phases == "every phase" else "pair:diffusion+confidence"
    text = f"{pair},logits:diffusion"
    residency = residency_from_offload(parse(text, RULES, mode="store"))
    band = (256 if num_tokens >= 1024 else 64) if residency.pinned("pair", "trunk") else None

    def run(trimul_band_rows, residency):
        policy = dataclasses.replace(FastPolicy(), band_rows=128, trimul_band_rows=trimul_band_rows)
        model = Model(params, config, PrecisionPolicy("official"), fast_policy=policy, residency=residency)
        generator = torch.Generator(device="cuda").manual_seed(0)
        sampling = dict(num_steps=3, num_samples=2, batch_samples=True, cuda_graph=True)
        return _flat(model(batch, num_recycles=1, generator=generator, sampling=sampling, return_embeddings=True))

    with float32_matmul_precision("high"):
        want = run(None, None)  # plain store mode, one band of triangle multiplication
        got = run(band, residency)
    _assert_same_outputs(got, want)
    assert torch.isfinite(want["atom_positions"]).all()
    print(f"{torch.cuda.get_device_name()} H-d model N={num_tokens} store mode, {phases} (--offload {text}), "
          f"trimul band {band}: every output bit-identical")
