"""The BF16 diffusion cache: the token transformer's cache in BF16, in both modes.

Recompute mode caches the normalized pair conditioning, store mode the pair logits of the 24 blocks. With
``cache_dtype=torch.bfloat16`` both modes round at the same points: the normalized conditioning rounds to BF16 band
by band, the fixed-tile projection converts it back to float32 as it loads it and rounds each logit to BF16, and the
flash kernel adds the BF16 logit to its float32 scores. A run asks for it with ``--diffusion-cache bf16``, and
the float32 cache stays the default. The claims:

1. Recompute mode builds its BF16 cache in one banded pass. The cache equals the float32 cache of the same bands
   rounded to BF16, bit for bit, and the atom parts equal those of today's build. No float32 ``[N, N, 128]``
   conditioning exists during the build: each band rounds to BF16 before the next band exists.
2. Store mode rounds the conditioning before its projections, so its logits are not the float32 logits rounded.
   Each BF16 super-block equals ``super_block_logits`` of the rounded conditioning, bit for bit. The banded store
   build follows the whole build: the atom parts bit for bit, the logits within one BF16 step, as the PyTorch
   backend's reference products claim no band identity.
3. In both modes the N^2 cache holds half the bytes of the float32 cache.
4. The sampler's two modes give the same bits with the BF16 cache. The whole-run offload follows each mode.
5. The BF16 cache refuses what it does not build, and the float32 path is unchanged.

The CPU tests run the PyTorch backend with random weights at 28 tokens, 4 of them masked. The CUDA tests run the
Triton backend at N=208 (a tail band of 80) and N=1024, with TF32 and IEEE float32 products:

- G-a. Recompute mode's BF16 cache equals the float32 cache rounded to BF16.
- G-b. The banded store build equals the whole store build in all six super-blocks and every atom part.
- G-c. Store and recompute samples are equal, with and without the CUDA graph, one denoiser call per sample and one
  for all.
- G-d. Each mode with the whole-run offload equals the same mode without it, with bands of 128 rows, and of 192
  rows in recompute mode.
"""

import importlib.util

import pytest
import torch

from src.models.af3 import ParamScope
from src.models.af3 import diffusion as dh
from src.runtime.host_grid import HostGrid
from src.runtime.memory import close_pair
from tests.core.models.af3.test_diffusion import _random_embeddings, _token_batch
from tests.core.models.af3.test_diffusion_offload import (
    _gpu_case,
    assert_same_leaves,
    float32_matmul_precision,
)
from tests.core.models.af3.test_store_offload import _host_grid

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")
BF16 = torch.bfloat16
GIB = 2**30
NUM_TOKENS = 28


@pytest.fixture(scope="module")
def random_head(random_af3_params):
    return ParamScope(random_af3_params, dh.HEAD_SCOPE)


def _case(pair_dtype=torch.float32):
    batch, _, _ = _token_batch(NUM_TOKENS)
    emb = _random_embeddings(NUM_TOKENS, torch.Generator().manual_seed(1))
    emb["pair"] = emb["pair"].to(pair_dtype)
    return batch, emb


def _static(head, batch, emb, *, host=False, **kwargs):
    """``diffusion_static`` with the trunk pair on the device, or in a host grid closed after the build."""
    hosted = dict(emb, pair=_host_grid(emb["pair"])) if host else dict(emb)
    try:
        return dh.diffusion_static(head, batch, hosted, keep_pair_cond=False, **kwargs)
    finally:
        if host:
            hosted["pair"].close()


def _cache_bytes(static):
    if static.token_pair_logits is not None:
        return sum(t.nbytes for t in static.token_pair_logits)
    return static.token_pair_act.nbytes


# ------------------------------------------------------------------ on the CPU


@pytest.mark.parametrize(("band_rows", "host", "pair_dtype"), [
    pytest.param(5, True, torch.bfloat16, id="5-True-pair_dtype1"),
    pytest.param(13, False, torch.float32, id="13-False-pair_dtype0"),
])
def test_recompute_mode_rounds_the_float32_cache_in_one_banded_pass(random_head, band_rows, host, pair_dtype):
    batch, emb = _case(pair_dtype)
    common = dict(cache_pair_logits=False, band_rows=band_rows, attention_backend="torch")
    want = _static(random_head, batch, emb, **common)
    got = _static(random_head, batch, emb, host=host, cache_dtype=BF16, **common)
    assert got.pair_cond is None and got.token_pair_logits is None
    act = got.token_pair_act
    assert act.dtype == BF16 and act.shape == (NUM_TOKENS, NUM_TOKENS, 128) and act.is_contiguous()
    assert torch.equal(act, want.token_pair_act.to(BF16))
    assert_same_leaves(got.atoms, want.atoms)
    assert got.atoms.encoder_blocks is None and got.atoms.decoder_blocks is None  # recompute mode's atom parts
    assert 2 * _cache_bytes(got) == _cache_bytes(want)


@pytest.mark.parametrize(("band_rows", "pair_dtype"), [pytest.param(5, torch.bfloat16, id="5-pair_dtype1")])
def test_store_mode_projects_the_rounded_conditioning(random_head, band_rows, pair_dtype):
    batch, emb = _case(pair_dtype)
    common = dict(band_rows=band_rows, attention_backend="torch")
    rounded = _static(random_head, batch, emb, cache_pair_logits=False, **common).token_pair_act.to(BF16)
    float32 = _static(random_head, batch, emb, **common)
    got = _static(random_head, batch, emb, cache_dtype=BF16, **common)
    transformer = random_head.child("transformer")
    assert len(got.token_pair_logits) == dh.NUM_BLOCKS // dh.SUPER_BLOCK_SIZE
    for index, logits in enumerate(got.token_pair_logits):
        assert logits.dtype == BF16 and logits.is_contiguous(), index
        assert logits.shape == (dh.SUPER_BLOCK_SIZE, 16, NUM_TOKENS, NUM_TOKENS), index
        want = dh.super_block_logits(transformer, rounded, index, backend="torch")
        assert torch.equal(logits, want), index
    assert_same_leaves(got.atoms, float32.atoms)
    assert 2 * _cache_bytes(got) == _cache_bytes(float32)


@pytest.mark.parametrize("host", [True])
@pytest.mark.parametrize("band_rows", [5])
def test_the_banded_store_build_follows_the_whole_build(random_head, band_rows, host):
    batch, emb = _case(torch.bfloat16)
    common = dict(band_rows=band_rows, attention_backend="torch", cache_dtype=BF16)
    whole = _static(random_head, batch, emb, **common)
    banded = _static(random_head, batch, emb, host=host, cache_in_bands=True, **common)
    assert_same_leaves(banded.atoms, whole.atoms)
    for index, (a, b) in enumerate(zip(banded.token_pair_logits, whole.token_pair_logits, strict=True)):
        assert a.dtype == b.dtype == BF16 and a.shape == b.shape and a.is_contiguous(), index
        # one BF16 step at most: 2**-7 of the value
        torch.testing.assert_close(a.float(), b.float(), atol=1e-6, rtol=2**-7, msg=f"super-block {index}")


def _sampler_case():
    batch, emb = _case()
    gen = torch.Generator().manual_seed(2)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    return batch, emb, dict(num_steps=3, num_samples=2, draws=draws, band_rows=5, attention_backend="torch")


@pytest.mark.parametrize("batch_samples", [True])
def test_the_two_modes_keep_equal_bits_with_the_bf16_cache(random_head, batch_samples):
    batch, emb, kwargs = _sampler_case()
    kwargs.update(cache_dtype=BF16, batch_samples=batch_samples)
    store = dh.sample_diffusion(random_head, batch, dict(emb), cache_pair_logits=True, **kwargs)
    recompute = dh.sample_diffusion(random_head, batch, dict(emb), cache_pair_logits=False, **kwargs)
    assert torch.isfinite(store["atom_positions"]).all()
    assert torch.equal(store["atom_positions"], recompute["atom_positions"])
    float32 = dh.sample_diffusion(random_head, batch, dict(emb), cache_pair_logits=False,
                                  **dict(kwargs, cache_dtype=torch.float32))
    assert not torch.equal(float32["atom_positions"], recompute["atom_positions"])  # the cache did round
    torch.testing.assert_close(recompute["atom_positions"], float32["atom_positions"], atol=1e-2, rtol=1e-5)


@pytest.mark.parametrize("cache_pair_logits", [True])
def test_the_whole_run_offload_follows_each_mode_with_the_bf16_cache(random_head, cache_pair_logits):
    batch, emb, kwargs = _sampler_case()
    kwargs.update(cache_dtype=BF16, cache_pair_logits=cache_pair_logits)
    plain = dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    banded = dh.sample_diffusion(random_head, batch, dict(emb), offload_whole=True, **kwargs)
    # The PyTorch backend's products claim no band identity, so a logit may move by one BF16 step.
    torch.testing.assert_close(banded["atom_positions"], plain["atom_positions"], atol=1e-2, rtol=1e-3)


def test_the_bf16_cache_refuses_what_it_does_not_build(random_head):
    batch, emb = _case()
    recompute = dict(cache_pair_logits=False, keep_pair_cond=False, band_rows=4, attention_backend="torch",
                     cache_dtype=BF16)
    cases = [
        (dict(recompute, cache_dtype=torch.float16), "cache_dtype must be one of"),
        (dict(recompute, attention_backend=None), "token_bias_projection must be 'triton'"),
        (dict(recompute, token_bias_projection="cublas"), "token_bias_projection must be 'triton'"),
        (dict(recompute, band_rows=None), "needs band_rows"),
        (dict(recompute, keep_pair_cond=True), "keep_pair_cond=False"),
        (dict(recompute, pair_cond=torch.zeros(NUM_TOKENS, NUM_TOKENS, 128)), "no pair_cond"),
        (dict(recompute, after_pair_cond=lambda: None), "no after_pair_cond"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            dh.diffusion_static(random_head, batch, emb, **kwargs)
    with pytest.raises(ValueError, match="cuBLAS would multiply in BF16"):
        dh.super_block_projection(random_head.child("transformer"), torch.zeros(4, 4, 128, dtype=BF16), 0,
                                  token_bias_projection="cublas")
    _, _, sampling = _sampler_case()
    sampling.update(cache_dtype=BF16)
    cases = [
        (dict(sampling, cache_dtype=torch.float16), "cache_dtype must be one of"),
        (dict(sampling, attention_backend=None), "flash attention backend"),
        (dict(sampling, token_bias_projection="cublas"), "token_bias_projection must be 'triton'"),
        (dict(sampling, cache_static=False), "cache_pair_cond and cache_static"),
        (dict(sampling, cache_pair_cond=False), "cache_pair_cond and cache_static"),
        (dict(sampling, band_rows=None), "needs band_rows"),
    ]
    for kwargs, match in cases:
        with pytest.raises(ValueError, match=match):
            dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)


# ------------------------------------------------------------------ bit identity on a GPU


def _bf16_pair_case(num_tokens):
    """``_gpu_case`` with the trunk pair in BF16, as the official precision keeps it."""
    head, batch, emb, gen = _gpu_case(num_tokens)
    emb["pair"] = emb["pair"].to(torch.bfloat16)
    return head, batch, emb, gen


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "host", "precision"), [
    pytest.param(208, True, "high", id="208-True-high"),
    pytest.param(1024, False, "highest", id="1024-False-highest"),
])
def test_g_a_recompute_modes_bf16_cache_is_the_float32_cache_rounded(num_tokens, host, precision):
    head, batch, emb, _ = _bf16_pair_case(num_tokens)
    common = dict(cache_pair_logits=False, band_rows=128, attention_backend="triton")
    with float32_matmul_precision(precision):
        want = _static(head, batch, emb, **common)
        got = _static(head, batch, emb, host=host, cache_dtype=BF16, **common)
    torch.cuda.synchronize()
    assert torch.equal(got.token_pair_act, want.token_pair_act.to(BF16))
    assert_same_leaves(got.atoms, want.atoms)
    print(f"{torch.cuda.get_device_name()} G-a N={num_tokens} host={host} {precision}: the BF16 cache is the "
          f"float32 cache rounded")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "host", "precision"), [
    pytest.param(208, True, "high", id="208-True-high"),
    pytest.param(1024, False, "highest", id="1024-False-highest"),
])
def test_g_b_the_banded_store_build_keeps_every_bit(num_tokens, host, precision):
    head, batch, emb, _ = _bf16_pair_case(num_tokens)
    common = dict(band_rows=128, attention_backend="triton", cache_dtype=BF16)
    with float32_matmul_precision(precision):
        whole = _static(head, batch, emb, **common)
        banded = _static(head, batch, emb, host=host, cache_in_bands=True, **common)
        rounded = _static(head, batch, emb, cache_pair_logits=False, **common).token_pair_act
        transformer = head.child("transformer")
        projected = [dh.super_block_logits(transformer, rounded, index, backend="triton")
                     for index in range(dh.NUM_BLOCKS // dh.SUPER_BLOCK_SIZE)]
    torch.cuda.synchronize()
    assert_same_leaves(banded.atoms, whole.atoms)
    for index, (a, b, c) in enumerate(zip(banded.token_pair_logits, whole.token_pair_logits, projected,
                                          strict=True)):
        assert a.dtype == b.dtype == BF16 and torch.equal(a, b) and torch.equal(b, c), f"super-block {index}"
    print(f"{torch.cuda.get_device_name()} G-b N={num_tokens} host={host} {precision}: the banded BF16 store build "
          f"is bit-identical")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision", "cuda_graph", "batch_samples"), [
    pytest.param(208, "high", True, True, id="208-high-True-True"),
    pytest.param(1024, "highest", False, False, id="1024-highest-False-False"),
])
def test_g_c_the_two_modes_keep_equal_bits_with_the_bf16_cache(num_tokens, precision, cuda_graph, batch_samples):
    head, batch, emb, gen = _bf16_pair_case(num_tokens)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=3, num_samples=2, draws=draws, band_rows=128, attention_backend="triton",
                  cuda_graph=cuda_graph, batch_samples=batch_samples, cache_dtype=BF16)
    with float32_matmul_precision(precision):
        store = dh.sample_diffusion(head, batch, dict(emb), cache_pair_logits=True, **kwargs)
        recompute = dh.sample_diffusion(head, batch, dict(emb), cache_pair_logits=False, **kwargs)
    assert torch.isfinite(store["atom_positions"]).all()
    assert torch.equal(store["atom_positions"], recompute["atom_positions"])


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("cache_pair_logits", "num_tokens", "band_rows", "precision", "cuda_graph"), [
    pytest.param(False, 1024, 192, "highest", False, id="False-1024-192-highest-False"),
    pytest.param(True, 208, 128, "high", True, id="True-208-128-high-True"),
])
def test_g_d_the_whole_run_offload_keeps_the_bits_of_each_mode(cache_pair_logits, num_tokens, band_rows, precision,
                                                                cuda_graph):
    head, batch, emb, gen = _bf16_pair_case(num_tokens)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=3, num_samples=2, draws=draws, cache_pair_logits=cache_pair_logits, band_rows=band_rows,
                  attention_backend="triton", cuda_graph=cuda_graph, batch_samples=True, cache_dtype=BF16)
    moved = dict(emb)
    with float32_matmul_precision(precision):
        plain = dh.sample_diffusion(head, batch, dict(emb), **kwargs)
        banded = dh.sample_diffusion(head, batch, moved, offload_whole=True, **kwargs)
    assert isinstance(moved["pair"], HostGrid)
    close_pair(moved)
    assert torch.isfinite(plain["atom_positions"]).all()
    assert torch.equal(banded["atom_positions"], plain["atom_positions"])


