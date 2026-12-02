"""The OpenFold3 port runs every matrix product over the pair grid in row bands, in store and in recompute mode
(owner decision 419). A cuBLAS product of other rows can round differently, so the modes of the whole-run offload
give the bits of store and recompute mode only when every mode runs the same bands.

The fold here is reduced: two blocks per stack, two trunk passes, three steps and two samples. ``N`` = 40 in bands of
16 leaves a tail band of 8.
"""


import pytest
import torch

from src.models.openfold3.config import PREVIEW2
from src.models.openfold3.model import fold
from src.models.openfold3.trunk import Draws
from src.runtime.policy import FastPolicy
from tests.ports.models.openfold3.products import ProductSpy
from tests.ports.models.openfold3.synthetic import fold_batch, reduced_params

N, BAND = 40, 16


def run_fold(params, batch, mode, band_rows=BAND, **kwargs):
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=band_rows)
    return fold(params, batch, policy=policy, mode=mode, num_recycles=1, num_samples=2, steps=3,
                draws=Draws(generator=torch.Generator().manual_seed(0)), **kwargs)


@pytest.mark.parametrize("release", [pytest.param(PREVIEW2, id="preview2")])
def test_band_spy_every_pair_product_runs_in_row_bands(monkeypatch, release):
    params, batch = reduced_params(release=release), fold_batch(N)
    spy = ProductSpy(monkeypatch, N)
    outs = {}
    for mode in ("store", "recompute"):
        outs[mode] = run_fold(params, batch, mode)
        calls = spy.take()
        assert spy.whole_grid(calls) == [], f"{mode}: products over the whole [N, N, C] grid"
        rows = {shape[0] for _, shape, *_ in calls}
        assert {BAND, N % BAND} <= rows, f"{mode}: no product in bands of {BAND} rows and a tail of {N % BAND}"
    for key, value in outs["store"].items():
        assert torch.equal(value, outs["recompute"][key]), key


@pytest.mark.parametrize("release", [pytest.param(PREVIEW2, id="preview2")])
def test_the_bands_change_only_the_rounding(release):
    """Each band computes the rows of the whole product: the fold in bands of 16 rows stays within float32 rounding of
    the fold in one band, so no band reads another band's rows. The sampler amplifies the rounding, and the random
    weights give positions of about 2000, so the margin of each output scales with its largest value."""
    params, batch = reduced_params(release=release), fold_batch(N, varied=True)
    got, want = run_fold(params, batch, "recompute"), run_fold(params, batch, "recompute", band_rows=N)
    for key, value in want.items():
        scale = max(1.0, value.abs().max().item())
        torch.testing.assert_close(got[key], value, rtol=1e-4, atol=1e-5 * scale, msg=key)


