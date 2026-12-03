"""Store mode with the whole-run offload: the banded cache build.

Store mode keeps the token transformer's pair logits of the whole sampling run, the cache. The banded cache build
(``diffusion_static``'s ``cache_in_bands``) makes the cache one band of token rows at a time, from a trunk pair on
the device or in a host grid, so no whole pair conditioning and no whole projection exists. The gate is
gate 08, ``git show 7e341655:note/3-experiments/streamfold/08-store-offload-whole-gate.md``.
The claims:

1. The atom parts of the banded build equal those of today's build bit for bit, on any device.
2. The cache has today's layout. On the PyTorch backend its values follow today's within float32 tolerance: that
   backend's reference products claim no band identity.
3. ``sample_diffusion`` takes store mode with ``offload_whole``: the static build makes the cache in bands, and no
   denoiser call projects query bands. ``Model`` in store mode with every phase of the whole-run offload follows
   plain store mode.

The CUDA tests (G2 to G4 of the gate; G1 is in ``tests/core/kernels/test_projection.py``) compare with ``torch.equal``
on the Triton backend, bands of 128 rows:

- G2. The banded cache build equals today's build in all six super-blocks and every atom part, with the BF16 trunk
  pair on the GPU and in a host grid, at N=208 (a tail band of 80) and N=1024.
- G3. Store-mode samples with ``offload_whole`` equal plain store-mode samples, with and without the CUDA graph,
  one denoiser call per sample and one for all, at N=208 and N=1024, with TF32 and IEEE float32 products.
- G4. ``Model`` in store mode with every phase of the whole-run offload, and with the control's phases (diffusion
  and confidence), equals plain store mode with one band of triangle multiplication in every output. With every
  phase the trunk runs bands of 256 rows at N=1024 and N=2048 and of 64 rows at N=208, where 256 rows make one
  band.

The CUDA tests use random weights and the synthetic batches of ``test_af3_diffusion_offload.py`` and
``test_af3_heads_offload.py``.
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
from src.runtime.host_grid import HostGrid
from src.runtime.legacy.offload_list import parse
from src.runtime.memory import close_pair
from src.runtime.policy import FastPolicy
from tests.core.models.af3.test_diffusion_offload import (
    _gpu_case,
    assert_same_leaves,
    float32_matmul_precision,
)
from tests.core.models.af3.test_heads_offload import _assert_same_outputs, _flat, _model_batch

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")
GIB = 2**30


@pytest.fixture(scope="module")
def random_head(random_af3_params):
    return ParamScope(random_af3_params, dh.HEAD_SCOPE)


def _host_grid(pair):
    """A host grid with the values of ``pair``, page-locked on a GPU."""
    grid = HostGrid(pair.shape[0], pair.shape[2], pair.dtype, pin=pair.is_cuda)
    grid.copy_from_dense(pair.contiguous())
    return grid


def assert_same_cache_layout(got, want):
    assert len(got) == len(want) == dh.NUM_BLOCKS // dh.SUPER_BLOCK_SIZE
    for index, (a, b) in enumerate(zip(got, want, strict=True)):
        n = b.shape[-1]
        assert a.shape == b.shape == (dh.SUPER_BLOCK_SIZE, 16, n, n), index
        assert a.dtype == b.dtype == torch.float32 and a.is_contiguous() and b.is_contiguous(), index


# ------------------------------------------------------------------ on the CPU


# ------------------------------------------------------------------ bit identity on a GPU


def _bf16_case(num_tokens):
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
def test_g2_the_banded_cache_build_keeps_every_bit(num_tokens, host, precision):
    head, batch, emb, _ = _bf16_case(num_tokens)
    common = dict(keep_pair_cond=False, band_rows=128, attention_backend="triton")
    hosted = dict(emb, pair=_host_grid(emb["pair"])) if host else dict(emb)
    try:
        with float32_matmul_precision(precision):
            want = dh.diffusion_static(head, batch, emb, **common)
            got = dh.diffusion_static(head, batch, hosted, cache_in_bands=True, **common)
        torch.cuda.synchronize()
    finally:
        if host:
            hosted["pair"].close()
    assert_same_leaves(got.atoms, want.atoms)
    assert_same_cache_layout(got.token_pair_logits, want.token_pair_logits)
    for index, (a, b) in enumerate(zip(got.token_pair_logits, want.token_pair_logits, strict=True)):
        assert torch.equal(a, b), f"super-block {index}"
    assert all(torch.isfinite(t).all() for t in want.token_pair_logits)
    print(f"{torch.cuda.get_device_name()} G2 N={num_tokens} host={host} {precision}: the banded cache build is "
          f"bit-identical")


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision", "cuda_graph", "batch_samples"), [
    pytest.param(208, "high", True, True, id="208-high-True-True"),
    pytest.param(1024, "highest", False, False, id="1024-highest-False-False"),
])
def test_g3_store_mode_with_the_whole_run_offload_keeps_the_samples(num_tokens, precision, cuda_graph,
                                                                    batch_samples):
    head, batch, emb, gen = _bf16_case(num_tokens)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=3, num_samples=2, draws=draws, cache_pair_logits=True, band_rows=128,
                  attention_backend="triton", cuda_graph=cuda_graph, batch_samples=batch_samples)
    moved = dict(emb)
    with float32_matmul_precision(precision):
        plain = dh.sample_diffusion(head, batch, dict(emb), **kwargs)
        banded = dh.sample_diffusion(head, batch, moved, offload_whole=True, **kwargs)
    assert isinstance(moved["pair"], HostGrid) and moved["pair"].pinned  # host_pair follows offload_whole
    close_pair(moved)
    assert torch.isfinite(plain["atom_positions"]).all()
    assert torch.equal(banded["atom_positions"], plain["atom_positions"])


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "phases"), [
    pytest.param(208, "the control", id="208-the control"),
    pytest.param(1024, "every phase", id="1024-every phase"),
    pytest.param(2048, "every phase", id="2048-every phase"),
])
def test_g4_the_model_in_store_mode_with_the_whole_run_offload_keeps_every_bit(num_tokens, phases, random_af3_params):
    batch = {k: v.to("cuda") for k, v in _model_batch(num_tokens).items()}
    params = random_af3_params.to(device="cuda")
    config = OfficialAF3Config(num_msa=4)
    text = "pair:trunk+diffusion+confidence" if phases == "every phase" else "pair:diffusion+confidence"
    residency = residency_from_offload(parse(text, RULES, mode="store"))
    # 256 rows would make one band at 208 tokens, which shows no difference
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
    print(f"{torch.cuda.get_device_name()} G4 model N={num_tokens} store mode, {phases} (--offload {text}), "
          f"trimul band {band}: every output bit-identical")


