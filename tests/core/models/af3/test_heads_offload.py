"""The heads with the trunk pair in host memory: step 2 of the bands-with-offload gate, with the left logits in bands.

With the whole-run offload the sampler leaves the trunk pair in a page-locked ``HostGrid``
(``diffusion.sample_diffusion``'s ``host_pair``). The confidence head then builds its pair on the GPU from
host row bands and runs its pairformer as before. Its output heads read the confidence pair in two passes.
The first writes each band of the PAE and of both TM-adjusted PAEs to host memory. The second makes the left
half distance logits of each band of rows and of the same band of columns, so no whole ``[N, N, 64]`` logits
exist, and keeps the PDE whole on the GPU for its average. The distogram reads a band of rows and the same
band of columns for each band of its output (``src/models/af3/heads.py``). Four claims:

1. Every output equals the output of the same heads on a GPU pair bit for bit (``torch.equal``), the
   average PDE included. The CPU tests in ``test_trunk_offload.py`` check the reads and the arithmetic with
   unpinned grids and the reference pairformer, with tail bands, with and without the whole-trunk offload.
   The CUDA tests check the page-locked grid, the fused pairformer of the official precision and TF32 and
   IEEE float32 products, at N=208 (bands of 128 rows and a tail band of 80) and N=1024.
2. The ``[N, N]`` confidence outputs come back in host memory. The scalars and the per-token outputs stay
   on the pair's device.
3. The whole model with the pair in host memory gives every output of the model without it, the whole-run
   offload on in both runs (CUDA, N=208, 2 trunk passes, 2 samples, 3 steps).
4. The confidence head's left logits of each band of rows and of columns equal the same rows and columns of
   the banded path's whole logits bit for bit, with TF32 and IEEE float32 products (CUDA, N=1000 with a tail
   band of 104 rows, and N=8192). Neither pass of the output heads makes a tensor of ``N·N·64`` elements: the
   CPU guard in ``test_trunk_offload.py`` records the largest tensor that each pass makes.

Each logit of a column band, of the distogram and of the PDE, comes from a cuBLAS product of the shape that
computes it in the banded path: a tail column band is padded to a whole band, and the rows of the tail row
band come from that band's own product. The PDE's LayerNorm gets that shape too, ``128·N`` pairs of 128
channels for a row band and for a padded column band. The logit then sits at another row of the product and
of the LayerNorm. Its bits rest on cuBLAS and the reduction kernels giving each row of one shape the same sums
wherever the row sits. The CUDA tests check that on the GPU that runs them. A CPU test checks the shapes: a
stand-in projection writes the rows of its product into each logit, so a wrong tail rule fails it.
"""

import contextlib
import dataclasses
import importlib.util

import pytest
import torch

from src.kernels.primitives import linear
from src.models.af3 import (
    OfficialAF3Config,
    OfficialParams,
    ParamScope,
    PrecisionPolicy,
)
from src.models.af3 import heads as hd
from src.models.af3.features import GatherInfo
from src.models.af3.model import Model
from src.ops.bands import rowwise
from src.runtime.host_grid import HostGrid, band_bounds
from src.runtime.memory import close_pair, pair_to_host_grid
from src.runtime.policy import FastPolicy
from tests.core.models.af3.test_diffusion_offload import _long_batch

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")
ROW_KEYS = ("full_pde", "full_pae", "tmscore_adjusted_pae_global", "tmscore_adjusted_pae_interface")


@contextlib.contextmanager
def float32_matmul_precision(value):
    saved = torch.get_float32_matmul_precision()
    torch.set_float32_matmul_precision(value)
    try:
        yield
    finally:
        torch.set_float32_matmul_precision(saved)


@pytest.fixture(scope="module")
def head_params(random_af3_params):
    """Random weights of the two heads, the confidence pairformer included, in their stored dtypes."""
    params = random_af3_params
    keep = (hd.CONFIDENCE_HEAD_SCOPE, hd.DISTOGRAM_HEAD_SCOPE)
    return OfficialParams({s: v for s, v in params.tree.items() if s.startswith(keep)})


def _inputs(n, pad, *, pair_dtype, seed=0, device="cpu"):
    """Trunk embeddings, one sample's positions and the gathers for ``n`` tokens in three chains, ``pad`` of
    them padding. The pair is ``pair_dtype``, the target features BF16 as under the official policy."""
    gen = torch.Generator().manual_seed(seed)
    real = n - pad
    seq_mask = torch.arange(n) < real
    atom = torch.randint(0, 24, (n,), generator=gen)
    pseudo_beta = GatherInfo(torch.where(seq_mask, torch.arange(n) * 24 + atom, 0), seq_mask.clone(), (n, 24))
    chain = 1 + (torch.arange(n) >= real // 2).long() + (torch.arange(n) >= real - 3).long()
    asym_id = torch.where(seq_mask, chain, 0)
    embeddings = {"pair": torch.randn(n, n, 128, generator=gen).to(pair_dtype),
                  "single": torch.randn(n, 384, generator=gen),
                  "target_feat": torch.randn(n, 447, generator=gen).to(torch.bfloat16)}
    positions = 6.0 * torch.randn(n, 24, 3, generator=gen)
    moved = [t.to(device) for t in (positions, seq_mask, asym_id)]
    pseudo_beta = GatherInfo(pseudo_beta.gather_idxs.to(device), pseudo_beta.gather_mask.to(device),
                             pseudo_beta.input_shape)
    return {k: v.to(device) for k, v in embeddings.items()}, *moved, pseudo_beta


_BITS = {torch.float64: torch.int64, torch.float32: torch.int32, torch.bfloat16: torch.int16,
         torch.float16: torch.int16}


def same_bits(got, want):
    """``torch.equal`` of the bit patterns, so a NaN, such as the chain-pair ipTM of a chain without frames,
    equals the same NaN, and -0.0 differs from 0.0."""
    got, want = got.cpu(), want.cpu()
    if got.dtype != want.dtype or got.shape != want.shape:
        return False
    if got.dtype in _BITS:
        return torch.equal(got.contiguous().view(_BITS[got.dtype]), want.contiguous().view(_BITS[want.dtype]))
    return torch.equal(got, want)


def _assert_same_outputs(got, want):
    assert set(got) == set(want)
    for key in want:
        assert same_bits(got[key], want[key]), key


def _flat(out):
    """Every array of a model output, keyed by its name."""
    flat = {"atom_positions": out["diffusion_samples"]["atom_positions"], "mask": out["diffusion_samples"]["mask"],
            "contact_probs": out["distogram"]["contact_probs"], "bin_edges": out["distogram"]["bin_edges"]}
    flat.update({k: v for k, v in out.items() if isinstance(v, torch.Tensor)})
    return flat


# ------------------------------------------------------------------ on the CPU


@pytest.mark.parametrize("source", ["tensor", "grid"])
@pytest.mark.parametrize("n", [13, 30])
def test_each_left_logit_comes_from_a_product_of_its_row_band_shape(n, source):
    """The tail rule of the left logit bands, by the shape of each product, with no cuBLAS. A stand-in projection
    writes into each logit the pair rows of the product that made it. The banded path makes the logit of pair
    ``(i, j)`` in the product of the row band of ``i``, so the logit of row ``i`` must hold that band's rows times
    ``N``, in the band of rows and in the band of columns. Bands of 4 rows leave a tail of 1 row at 13 tokens and
    of 2 rows at 30."""
    band_rows = 4
    pair = torch.randn(n, n, 8, generator=torch.Generator().manual_seed(n)).to(torch.bfloat16)
    want = torch.empty(n)
    for start, stop in band_bounds(n, band_rows):
        want[start:stop] = (stop - start) * n

    def project(x):   # the pair rows of the product, in each of 4 logits of a pair
        return torch.full((*x.shape[:-1], 4), float(x.shape[0] * x.shape[1]))

    values = pair
    if source == "grid":
        values = HostGrid(n, 8, torch.bfloat16, pin=False)
        values.copy_from_dense(pair)
    bands = 0
    try:
        for start, stop, left_rows, left_columns in hd._left_logit_bands(values, project, band_rows, "cpu"):
            width = stop - start
            assert torch.equal(left_rows, want[start:stop, None, None].expand(width, n, 4)), ("rows", start)
            assert torch.equal(left_columns, want[:, None, None].expand(n, width, 4)), ("columns", start)
            bands += 1
    finally:
        if source == "grid":
            values.close()
    assert bands == -(-n // band_rows)


# ------------------------------------------------------------------ on a GPU


def _gpu_ops():
    """The fused stacks of recompute mode at the official precision: bands of 128 rows, triangle
    multiplication in bands of 256 rows on the Triton contraction."""
    from src.models.af3.fast_trunk import fast_trunk_ops

    return fast_trunk_ops(FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=128, trimul_band_rows=256))


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision"), [
    pytest.param(208, "high", id="208-high"),
    pytest.param(1024, "highest", id="1024-highest"),
])
def test_the_heads_read_a_page_locked_pair_bit_for_bit_on_a_gpu(head_params, num_tokens, precision):
    params = head_params.to(device="cuda")
    embeddings, positions, seq_mask, asym_id, pseudo_beta = _inputs(num_tokens, 3, pair_dtype=torch.bfloat16,
                                                                    seed=num_tokens, device="cuda")
    confidence = ParamScope(params, hd.CONFIDENCE_HEAD_SCOPE)
    distogram = ParamScope(params, hd.DISTOGRAM_HEAD_SCOPE)
    ops = _gpu_ops()
    kwargs = dict(dtype=torch.bfloat16, ops=ops)
    with float32_matmul_precision(precision):
        want = hd.confidence_head(confidence, positions, embeddings, seq_mask, pseudo_beta, asym_id, **kwargs)
        want_distogram = hd.distogram_head(distogram, embeddings["pair"], seq_mask, band_rows=ops.band_rows)
        host = dict(embeddings)
        pair_to_host_grid(host)
        assert isinstance(host["pair"], HostGrid) and host["pair"].pinned
        got = hd.confidence_head(confidence, positions, host, seq_mask, pseudo_beta, asym_id, **kwargs)
        got_distogram = hd.distogram_head(distogram, host["pair"], seq_mask, band_rows=ops.band_rows)
        close_pair(host)
    _assert_same_outputs(got, want)
    _assert_same_outputs(got_distogram, want_distogram)
    for key in ROW_KEYS:  # the [N, N] outputs come back in ordinary host memory
        assert got[key].device.type == "cpu" and not got[key].is_pinned(), key
    for key in ("average_pde", "predicted_lddt", "predicted_experimentally_resolved"):
        assert got[key].is_cuda, key
    assert got_distogram["contact_probs"].is_cuda
    assert torch.isfinite(want["average_pde"]) and torch.isfinite(want["full_pae"]).all()


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "precision"), [
    pytest.param(1000, "high", id="1000-high"),
    pytest.param(1000, "highest", id="1000-highest"),
    pytest.param(8192, "high", id="8192-high"),
    pytest.param(8192, "highest", id="8192-highest"),
])
def test_the_left_logits_of_each_band_keep_every_bit_on_a_gpu(head_params, num_tokens, precision):
    """Claim 4: the confidence head's left half distance logits of each band of rows and of columns, by the LayerNorm
    and the product of the PDE pass, against the same rows and columns of the banded path's whole logits. At 1000
    tokens the tail band holds 104 rows, and the bands come from the pair on the GPU and from a page-locked grid. The
    bands compare on the GPU, so no large copy to the host runs."""
    n, band_rows = num_tokens, 128
    needs = 512 * n * n + 4 * 2**30   # the BF16 pair and the whole float32 logits, 256 B per pair each
    if torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory < needs:
        pytest.skip(f"the banded product at N={n} needs {needs / 2**30:.1f} GiB")
    torch.cuda.empty_cache()
    p = ParamScope(head_params.to(device="cuda"), hd.CONFIDENCE_HEAD_SCOPE)
    weights = p.get("left_half_distance_logits", "weights")

    def project(x):
        return linear(hd._ln(p, "logits_ln", x), weights)

    pair = torch.randn(n, n, 128, dtype=torch.bfloat16, device="cuda", generator=torch.Generator("cuda").manual_seed(n))
    sources = {"device": pair}
    if n <= 1024:
        sources["host"] = HostGrid(n, 128, torch.bfloat16, pin=True)
        sources["host"].copy_from_dense(pair)
    try:
        with float32_matmul_precision(precision):
            whole = rowwise(lambda x: project(x.to(torch.float32)), pair, band_rows)   # as _confidence_outputs_banded
            for source, values in sources.items():
                bands = 0
                for start, stop, left_rows, left_columns in hd._left_logit_bands(values, project, band_rows, "cuda"):
                    for axis, got, want in (("rows", left_rows, whole[start:stop]),
                                            ("columns", left_columns, whole[:, start:stop])):
                        if not torch.equal(got.view(torch.int32), want.view(torch.int32)):
                            diff = (got - want).abs().max().item()
                            pytest.fail(f"N={n}, {precision}, {source}: the band of {axis} {start} to {stop} differs "
                                        f"from the whole logits by up to {diff:.3e}")
                    bands += 1
                assert bands == -(-n // band_rows), source
    finally:
        if "host" in sources:
            sources["host"].close()
    print(f"{torch.cuda.get_device_name()} left logits N={n} {precision}: {-(-n // band_rows)} bands of {band_rows} "
          f"rows and columns bit-identical from {' and '.join(sources)}")


def _model_batch(num_tokens, seed=0):
    """The whole forward's batch: the long diffusion batch, whose real tokens fill all but 3 (residues, then 8
    ligand atoms), with the MSA, template, bond, pseudo-beta and score keys of ``synthetic_model_batch``."""
    batch = _long_batch(num_tokens, seed=seed)
    seq_mask = batch["seq_mask"]
    real = int(seq_mask.sum())
    residues = real - 8
    gen = torch.Generator().manual_seed(seed)
    msa_mask = (torch.rand(6, num_tokens, generator=gen) > 0.2) & seq_mask
    msa_mask[0] = seq_mask
    msa_mask[-1] = False
    template_mask = torch.zeros(2, num_tokens, 24, dtype=torch.bool)
    template_mask[0, :residues, :5] = True
    residue = torch.arange(num_tokens) < residues
    batch.update({
        "msa": (torch.randint(0, 31, (6, num_tokens), generator=gen) * msa_mask).to(torch.int8),
        "msa_mask": msa_mask,
        "deletion_matrix": (torch.randint(0, 3, (6, num_tokens), generator=gen) * msa_mask).to(torch.int8),
        "template_aatype": torch.randint(0, 20, (2, num_tokens), generator=gen),
        "template_atom_positions": 5 * torch.randn(2, num_tokens, 24, 3, generator=gen),
        "template_atom_mask": template_mask,
        "tokens_to_polymer_ligand_bonds:gather_idxs": torch.tensor([[3, residues]]),
        "tokens_to_polymer_ligand_bonds:gather_mask": torch.tensor([[True, True]]),
        "tokens_to_ligand_ligand_bonds:gather_idxs": torch.tensor([[residues, residues + 1]]),
        "tokens_to_ligand_ligand_bonds:gather_mask": torch.tensor([[True, True]]),
        "token_atoms_to_pseudo_beta:gather_idxs": torch.where(seq_mask, torch.arange(num_tokens) * 24 + 1, 0),
        "token_atoms_to_pseudo_beta:gather_mask": seq_mask.clone(),
        "token_atoms_to_pseudo_beta:input_shape": torch.tensor([num_tokens, 24]),
        "seq_length": torch.tensor(real),
        "frames_mask": seq_mask & residue,
    })
    return batch


@pytest.mark.cuda
@needs_cuda
def test_the_model_with_the_pair_in_host_memory_keeps_every_bit(random_af3_params):
    """Step 2 against step 1: the whole-run offload in both runs, the trunk pair on the GPU or in host memory."""
    num_tokens = 208
    batch = {k: v.to("cuda") for k, v in _model_batch(num_tokens).items()}
    params = random_af3_params.to(device="cuda")
    policy = dataclasses.replace(FastPolicy(), band_rows=128, trimul_band_rows=256)
    model = Model(params, OfficialAF3Config(num_msa=4), PrecisionPolicy("official"), fast_policy=policy)
    sampling = dict(num_steps=3, num_samples=2, batch_samples=True, cuda_graph=True, cache_pair_logits=False,
                    offload_whole=True)

    def run(host_pair):
        generator = torch.Generator(device="cuda").manual_seed(0)
        return model(batch, num_recycles=1, generator=generator, sampling=dict(sampling, host_pair=host_pair),
                     return_embeddings=True)

    with float32_matmul_precision("high"):
        on_gpu = _flat(run(False))
        in_host = _flat(run(True))
    _assert_same_outputs(in_host, on_gpu)
    assert in_host["full_pae"].device.type == "cpu" and on_gpu["full_pae"].is_cuda
    assert in_host["pair_embeddings"].device.type == "cpu"
    assert torch.isfinite(on_gpu["atom_positions"]).all()
