"""The template module with the pair in host memory: step 3 of the bands-with-offload gate.

With ``TrunkOps.offload_whole_template`` the pass's pair waits in a ``HostGrid`` while the template module runs
(``src/models/af3/evoformer.py``, ``evoformer_embedding``). Each template slot builds its stack input
from row bands of the pair read from host memory, the template layers update their activations in place,
and each slot's output adds into the template sum in place. The division, the ReLU and ``output_linear``
then run on one band of rows at a time with ``templates.TEMPLATE_OUTPUT_IN_BANDS``, the default, or on the whole
grid without it, and each band adds into the pair's band on its way back from host memory
(``templates.template_embedding_from_host``). Three claims:

1. The module from host memory gives the pair of the in-place module (``embed_template_pair`` with ``inplace``) bit
   for bit, with the banded ``output_linear`` and with the whole product. The CPU test checks both on the PyTorch
   backend with an unpinned grid, two template slots, and bands of 4 rows with a tail band of 1.
2. The whole model with steps 2 and 3 gives every output of the model with step 2 only (CUDA, 2 trunk passes,
   2 samples, 3 steps): at N=208 with the whole product, and at N=208 (a tail band of 80) and N=1024 with the
   banded one.
3. Each band of 128 rows of ``output_linear`` gives the bits of the same rows of the whole product (CUDA, BF16, at
   N=1024, 2048, 8192 and 12288). It skips a length whose two grids do not fit the card.

The streamed module of the whole-run offload reads the switch too. Its CUDA test with the switch is
``test_the_streamed_template_module_keeps_every_bit_on_a_gpu`` in ``test_trunk_offload.py``.

A band of ``output_linear`` is a matrix product of another shape than the whole product, and cuBLAS picks
its kernel by shape. So the banded claim holds only on a GPU where the CUDA tests pass. The whole product
has the shape of the in-place module's product, so its claim holds by construction.
"""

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
from src.models.af3 import evoformer as ev
from src.models.af3 import templates as tm
from src.models.af3.fast_trunk import fast_trunk_ops
from src.models.af3.model import Model
from src.runtime.host_grid import HostGrid
from src.runtime.policy import FastPolicy
from tests.core.models.af3.test_heads_offload import (
    _assert_same_outputs,
    _flat,
    _model_batch,
    float32_matmul_precision,
    same_bits,
)

needs_cuda = pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")),
                                reason="needs CUDA and Triton")


@pytest.fixture(scope="module")
def evoformer_params(random_af3_params):
    """Random weights of the Evoformer, the template module and its 2-layer stack included."""
    params = random_af3_params
    return OfficialParams({s: v for s, v in params.tree.items() if s.startswith(ev.EVOFORMER_SCOPE + "/")})


def _template_inputs(n, num_templates, *, dtype, seed=0, device="cpu"):
    """A pair, its mask and the template keys of the batch for ``n`` tokens in two chains, 3 of them padding.

    The first slot fills every real token with 5 atoms, the second fills the first chain with 4 atoms."""
    gen = torch.Generator().manual_seed(seed)
    real = n - 3
    seq_mask = torch.arange(n) < real
    asym_id = torch.where(seq_mask, 1 + (torch.arange(n) >= real // 2).long(), 0)
    atom_mask = torch.zeros(num_templates, n, 24, dtype=torch.bool)
    atom_mask[0, :real, :5] = True
    if num_templates > 1:
        atom_mask[1, :real // 2, :4] = True
    batch = {"asym_id": asym_id,
             "template_aatype": torch.randint(0, 20, (num_templates, n), generator=gen),
             "template_atom_positions": 5 * torch.randn(num_templates, n, 24, 3, generator=gen),
             "template_atom_mask": atom_mask}
    pair = torch.randn(n, n, 128, generator=gen).to(dtype)
    pair_mask = (seq_mask[:, None] & seq_mask[None, :]).to(dtype)
    return {k: v.to(device) for k, v in batch.items()}, pair.to(device), pair_mask.to(device)


def _check(got, want, label):
    assert got.shape == want.shape and got.dtype == want.dtype and got.device == want.device, label
    diff = (got.float() - want.float()).abs().max().item()
    assert same_bits(got, want), f"{label}: max abs difference {diff:.3e}, scale {want.abs().max().item():.3e}"


# ------------------------------------------------------------------ on the CPU


class _Recorder:
    """Records the host grids that a module makes, through a subclass of ``HostGrid``."""

    def __init__(self, monkeypatch, module):
        grids = self.grids = []

        class Recording(HostGrid):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                grids.append(self)

        monkeypatch.setattr(module, "HostGrid", Recording)


def _trunk_ops(offload_whole_template):
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4, trimul_band_rows=4)
    return fast_trunk_ops(policy, offload_whole_template=offload_whole_template)


@pytest.mark.parametrize("output_in_bands", [True, False])
def test_the_template_module_from_host_memory_equals_the_in_place_module_on_the_cpu(evoformer_params, monkeypatch,
                                                                                    output_in_bands):
    """13 tokens in bands of 4 rows leave a tail band of 1. The switch picks the banded or the whole product."""
    p = ParamScope(evoformer_params.to(dtype=torch.float32), ev.EVOFORMER_SCOPE)
    batch, pair, pair_mask = _template_inputs(13, 2, dtype=torch.float32, seed=2)
    want = ev.embed_template_pair(p, batch, pair.clone(), pair_mask, ops=_trunk_ops(False), inplace=True)
    weights = p.child("template_embedding").get("output_linear", "weights")
    rows = []

    def recording_linear(x, weight, *args, **kwargs):
        if weight is weights:
            rows.append(x.shape[0])
        return linear(x, weight, *args, **kwargs)

    linear = tm.linear
    monkeypatch.setattr(tm, "linear", recording_linear)
    monkeypatch.setattr(tm, "TEMPLATE_OUTPUT_IN_BANDS", output_in_bands)
    grid = HostGrid(13, 128, torch.float32, pin=False)
    try:
        grid.copy_from_dense(pair)
        got = ev.embed_template_pair(p, batch, grid, pair_mask, ops=_trunk_ops(True))
    finally:
        grid.close()
    assert rows == ([4, 4, 4, 1] if output_in_bands else [13])
    _check(got, want, f"TEMPLATE_OUTPUT_IN_BANDS={output_in_bands}")


# ------------------------------------------------------------------ on a GPU


def _gpu_ops(band_rows, *, offload_whole_template):
    """The fused stacks of recompute mode at the official precision: triangle multiplication in bands of 256
    rows on the Triton contraction."""
    policy = FastPolicy(backend="triton", dtype=torch.bfloat16, band_rows=band_rows, trimul_band_rows=256)
    return fast_trunk_ops(policy, offload_whole_template=offload_whole_template)


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize(("num_tokens", "output_in_bands"), [
    pytest.param(208, False, id="208"),
    pytest.param(208, True, id="208-bands"),
    pytest.param(1024, True, id="1024-bands"),
])
def test_the_model_with_the_template_module_from_host_memory_keeps_every_bit(random_af3_params, monkeypatch, num_tokens,
                                                                             output_in_bands):
    """Step 3 against step 2: the whole-run offload and the trunk pair in host memory in both runs. With
    ``output_in_bands`` step 3 runs the template output product in bands of 128 rows, and step 2 the whole one."""
    monkeypatch.setattr(tm, "TEMPLATE_OUTPUT_IN_BANDS", output_in_bands)
    batch = {k: v.to("cuda") for k, v in _model_batch(num_tokens).items()}
    params = random_af3_params.to(device="cuda")
    policy = dataclasses.replace(FastPolicy(), band_rows=128, trimul_band_rows=256)
    config = OfficialAF3Config(num_msa=4)
    sampling = dict(num_steps=3, num_samples=2, batch_samples=True, cuda_graph=True, cache_pair_logits=False,
                    offload_whole=True)

    def run(offload_whole_template):
        model = Model(params, config, PrecisionPolicy("official"), fast_policy=policy,
                      offload_whole_template=offload_whole_template)
        generator = torch.Generator(device="cuda").manual_seed(0)
        return _flat(model(batch, num_recycles=1, generator=generator, sampling=sampling, return_embeddings=True))

    with float32_matmul_precision("high"):
        step2 = run(False)
        step3 = run(True)
    _assert_same_outputs(step3, step2)
    assert torch.isfinite(step2["atom_positions"]).all()


@pytest.mark.cuda
@needs_cuda
@pytest.mark.parametrize("n", [1024, 2048, 8192, 12288])
def test_the_banded_template_output_product_keeps_every_bit_on_a_gpu(n):
    """``output_linear`` of the template module, from the ReLU output of 64 channels to the 128 channels of the pair,
    in bands of 128 rows against the same rows of the whole product. A band is a product of another shape, and cuBLAS
    picks its kernel by shape. The bands compare on the GPU, so no large copy to the host runs."""
    needs = 384 * n * n + 4 * 2**30   # the ReLU output (128 B per pair) and the whole product (256 B per pair), BF16
    if torch.cuda.get_device_properties(torch.cuda.current_device()).total_memory < needs:
        pytest.skip(f"the banded product at N={n} needs {needs / 2**30:.1f} GiB")
    torch.cuda.empty_cache()
    gen = torch.Generator(device="cuda").manual_seed(n)
    x = torch.randn(n, n, 64, dtype=torch.bfloat16, device="cuda", generator=gen).relu_()
    weights = torch.randn(64, 128, dtype=torch.bfloat16, device="cuda", generator=gen)
    whole = linear(x, weights)
    band_rows = 128
    for start in range(0, n, band_rows):
        rows = slice(start, min(start + band_rows, n))
        band = linear(x[rows], weights)
        if not torch.equal(band.view(torch.int16), whole[rows].view(torch.int16)):
            diff = (band.float() - whole[rows].float()).abs().max().item()
            pytest.fail(f"N={n}: the band of rows {start} to {rows.stop} differs from the whole product by up to "
                        f"{diff:.3e}")
    print(f"{torch.cuda.get_device_name()} template output product N={n}: {-(-n // band_rows)} bands of {band_rows} "
          "rows bit-identical")
