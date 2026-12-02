"""The denoiser's pair logits on the fixed-tile product, and the whole-run offload in the diffusion sampler.

With a flash attention backend, every mode projects the token transformer's pair logits on the fixed-tile
projection by default (``src/models/af3/diffusion.py``, ``TOKEN_BIAS_PROJECTIONS``). Without a backend,
the reference path, the product is ``primitives.linear``, which the tests call ``"cublas"``. The tests pass
``"cublas"`` explicitly only as the reference. With ``offload_whole``, each denoiser call projects each block's
pair logits for one band of query rows at a time on the fixed-tile projection, and the static build gathers
the atom encoder's pair conditioning one band of token rows at a time (``sample_diffusion``). Four claims:

1. The default product follows the attention backend: the fixed-tile product with a flash backend, in both
   modes, and cuBLAS without one.
2. The whole-run offload gives the samples of the default path without bands, bit for bit (``torch.equal``),
   with and without the CUDA graph, with one denoiser call per sample and with one call for all samples.
   The CUDA tests check this with TF32 products at N=208 (bands of 128 rows and a tail band of 80) and at
   N=1024 (bands of 128 rows, and of 192 rows with a tail band of 64). With IEEE float32 products they
   check bands of 192 rows at both lengths (208 = 192 + 16). Bands must be a multiple of the flash
   kernel's 64-row query block (``sample_diffusion``). The banded atom gather is bit-identical on any
   device.
3. Store mode and recompute mode give the same bits, with the default product and with cuBLAS.
4. Against the cuBLAS reference, the fixed-tile product differs only in the last bits. The CUDA test prints the
   largest absolute difference of one denoiser call and of a 3-step sampler run (run with ``-s``).

Step 2 (``host_pair``, on with ``offload_whole``) moves a GPU trunk pair to a page-locked host grid once the pair
conditioning is built. It changes no sample, and the grid holds the pair's values. The heads that read it
are tested in ``test_af3_heads_offload.py``.

The CUDA tests use random weights and a synthetic batch whose real tokens fill all but 3 of the ``N``.
"""

import contextlib
import dataclasses
import importlib.util

import numpy as np
import pytest
import torch

from src.models.af3 import ParamScope, random_official_params
from src.models.af3 import diffusion as dh
from src.models.af3.features import (
    atom_cross_att_gathers,
    batch_from_arrays,
    padded_num_atoms,
)
from src.runtime.host_grid import HostGrid
from src.runtime.memory import close_pair
from tests.core.models.af3.test_diffusion import _random_embeddings
from tests.core.models.af3.test_features import synthetic_layout

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")


@contextlib.contextmanager
def float32_matmul_precision(value):
    saved = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(value)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(saved)


def _long_batch(num_tokens, seed=0):
    """A synthetic batch whose real tokens fill all but 3 of ``num_tokens``: residues, then 8 ligand atoms."""
    (chain, res, name), rng = synthetic_layout(num_residues=num_tokens - 11, num_ligand_atoms=8, seed=seed)
    real = chain.shape[0]
    gathers = atom_cross_att_gathers(chain, res, name, num_tokens=num_tokens,
                                     num_atoms=padded_num_atoms(num_tokens))
    mask = name.astype(bool)
    token = np.arange(real) + 1
    asym = np.where(chain[:, 0] == "L", 2, 1)
    arrays = {
        "ref_pos": rng.standard_normal((real, 24, 3)) * 3 * mask[..., None],
        "ref_mask": mask, "ref_element": rng.integers(1, 20, (real, 24)) * mask,
        "ref_charge": rng.standard_normal((real, 24)) * mask,
        "ref_atom_name_chars": rng.integers(0, 64, (real, 24, 4)) * mask[..., None],
        "ref_space_uid": (res + 100 * (chain == "L")) * mask, "pred_dense_atom_mask": mask,
        "aatype": rng.integers(0, 20, real), "profile": rng.random((real, 31)), "deletion_mean": rng.random(real),
        "token_index": token, "residue_index": np.where(asym == 2, 1, token), "asym_id": asym,
        "entity_id": asym.copy(), "sym_id": np.ones(real, np.int64), "seq_mask": np.ones(real, bool),
    }
    arrays = {k: np.pad(v, [(0, num_tokens - real)] + [(0, 0)] * (v.ndim - 1)) for k, v in arrays.items()}
    batch = batch_from_arrays(arrays)
    batch.update(gathers.as_batch())
    return batch


@pytest.fixture(scope="module")
def random_head(random_af3_params):
    return ParamScope(random_af3_params, dh.HEAD_SCOPE)


# ------------------------------------------------------------------ the banded gather, on any device


def _leaves(value, path=""):
    """Every tensor of a static part, a dataclass or a list of them, with its path."""
    if isinstance(value, torch.Tensor):
        return [(path, value)]
    if dataclasses.is_dataclass(value):
        return [leaf for field in dataclasses.fields(value)
                for leaf in _leaves(getattr(value, field.name), f"{path}.{field.name}")]
    if isinstance(value, (list, tuple)):
        return [leaf for i, item in enumerate(value) for leaf in _leaves(item, f"{path}[{i}]")]
    assert value is None, (path, type(value))
    return []


def assert_same_leaves(got, want):
    got, want = _leaves(got), _leaves(want)
    assert [path for path, _ in got] == [path for path, _ in want]
    for (path, a), (_, b) in zip(got, want, strict=True):
        assert a.dtype == b.dtype and torch.equal(a, b), path


# ------------------------------------------------------------------ the settings


# ------------------------------------------------------------------ bit identity on a GPU


def _gpu_case(num_tokens, seed=8):
    head = ParamScope(random_official_params(seed=5).to(device="cuda"), dh.HEAD_SCOPE)
    batch = {k: v.to("cuda") for k, v in _long_batch(num_tokens).items()}
    gen = torch.Generator().manual_seed(seed)
    emb = {k: v.to("cuda") for k, v in _random_embeddings(num_tokens, gen).items()}
    return head, batch, emb, gen


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "band_rows", "precision", "cuda_graph", "batch_samples"), [
    pytest.param(208, 128, "high", True, True, id="208-128-high-True-True"),
    pytest.param(1024, 192, "highest", False, False, id="1024-192-highest-False-False"),
])
def test_the_whole_run_offload_keeps_the_bits_of_the_default_product(num_tokens, band_rows, precision, cuda_graph,
                                                                      batch_samples):
    head, batch, emb, gen = _gpu_case(num_tokens)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=3, num_samples=2, draws=draws, cache_pair_logits=False, band_rows=band_rows,
                  attention_backend="triton", cuda_graph=cuda_graph, batch_samples=batch_samples)
    with float32_matmul_precision(precision):
        default = dh.sample_diffusion(head, batch, emb, **kwargs)  # the fixed-tile product, without bands
        banded = dh.sample_diffusion(head, batch, emb, offload_whole=True, **kwargs)
    assert torch.isfinite(default["atom_positions"]).all()
    assert torch.equal(banded["atom_positions"], default["atom_positions"])


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision", "token_bias_projection"), [
    pytest.param(208, "high", None, id="208-high-None"),
    pytest.param(1024, "highest", None, id="1024-highest-None"),
])
def test_the_two_modes_keep_equal_bits_with_either_product(num_tokens, precision, token_bias_projection):
    head, batch, emb, gen = _gpu_case(num_tokens)
    draws = dh.SamplerDraws.draw(2, 1, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=2, num_samples=1, draws=draws, band_rows=128, attention_backend="triton",
                  cuda_graph=True, token_bias_projection=token_bias_projection)
    with float32_matmul_precision(precision):
        store = dh.sample_diffusion(head, batch, emb, cache_pair_logits=True, **kwargs)
        recompute = dh.sample_diffusion(head, batch, emb, cache_pair_logits=False, **kwargs)
    assert torch.equal(store["atom_positions"], recompute["atom_positions"])


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision"), [
    pytest.param(208, "highest", id="208-highest"),
    pytest.param(1024, "high", id="1024-high"),
])
def test_the_fixed_tile_product_differs_from_cublas_only_in_the_last_bits(num_tokens, precision):
    head, batch, emb, gen = _gpu_case(num_tokens)
    positions = torch.randn(num_tokens, 24, 3, generator=gen).cuda() * 20
    common = dict(cache_pair_logits=False, keep_pair_cond=False, band_rows=128, attention_backend="triton")
    with float32_matmul_precision(precision):
        reference = dh.diffusion_static(head, batch, emb, token_bias_projection="cublas", **common)
        want = dh.diffusion_head(head, positions, 30.0, batch, emb, static=reference, attention_backend="triton",
                                 token_bias_projection="cublas")
        del reference
        banded = dh.diffusion_static(head, batch, emb, gather_in_bands=True, **common)
        got = dh.diffusion_head(head, positions, 30.0, batch, emb, static=banded, attention_backend="triton",
                                query_band_rows=128)
        del banded
        draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
        kwargs = dict(num_steps=3, num_samples=2, draws=draws, cache_pair_logits=False, band_rows=128,
                      attention_backend="triton", cuda_graph=True, batch_samples=True)
        sampled_cublas = dh.sample_diffusion(head, batch, emb, token_bias_projection="cublas",
                                             **kwargs)["atom_positions"]
        sampled_banded = dh.sample_diffusion(head, batch, emb, offload_whole=True, **kwargs)["atom_positions"]
    call_diff = (got - want).abs().max().item()
    sample_diff = (sampled_banded - sampled_cublas).abs().max().item()
    print(f"N={num_tokens} {precision}: the fixed-tile product in bands against cuBLAS, one denoiser call max abs "
          f"difference {call_diff:.3e} (output scale {want.abs().max().item():.3e}); 3 steps, 2 samples max abs "
          f"difference {sample_diff:.3e} (scale {sampled_cublas.abs().max().item():.3e})")
    tolerance = 1e-4 if precision == "highest" else 1e-2
    torch.testing.assert_close(got, want, atol=tolerance * want.abs().max().item(), rtol=0)
    torch.testing.assert_close(sampled_banded, sampled_cublas, atol=10 * tolerance * sampled_cublas.abs().max().item(),
                               rtol=0)


# ------------------------------------------------------------------ step 2: the trunk pair in host memory


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("offload_pair", [False])
def test_the_whole_run_offload_leaves_the_trunk_pair_in_a_page_locked_grid(offload_pair):
    head, batch, emb, gen = _gpu_case(208)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = dict(num_steps=3, num_samples=2, draws=draws, cache_pair_logits=False, band_rows=128,
                  attention_backend="triton", cuda_graph=True, batch_samples=True, offload_whole=True,
                  offload_pair=offload_pair)
    kept, moved = dict(emb), dict(emb)
    step1 = dh.sample_diffusion(head, batch, kept, host_pair=False, **kwargs)
    step2 = dh.sample_diffusion(head, batch, moved, **kwargs)  # host_pair follows offload_whole
    assert torch.equal(step2["atom_positions"], step1["atom_positions"])
    grid = moved["pair"]
    assert isinstance(grid, HostGrid) and grid.pinned and grid.registered_bytes == grid.nbytes
    assert torch.equal(grid.to_dense(), emb["pair"].cpu())
    assert kept["pair"].device.type == ("cpu" if offload_pair else "cuda")  # step 1 keeps today's offload
    close_pair(moved)
    assert not grid.pinned
    # Step 2 alone: the pair in host memory under the default product and without the query bands.
    alone = dict(emb)
    plain = dh.sample_diffusion(head, batch, dict(emb), **dict(kwargs, offload_whole=False))
    hosted = dh.sample_diffusion(head, batch, alone, **dict(kwargs, offload_whole=False, host_pair=True))
    assert torch.equal(hosted["atom_positions"], plain["atom_positions"]) and isinstance(alone["pair"], HostGrid)
    close_pair(alone)
