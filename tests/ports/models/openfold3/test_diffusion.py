"""Parity of the OpenFold3 diffusion module and sampler against native, and store against recompute mode.

``diffusion/<batch>_denoise.npz`` holds one denoiser call at three noise levels on the native trunk outputs.
``diffusion/<batch>_sampler.npz`` holds an 8-step run with 2 samples, its draws in call order and each stage of the
first denoiser call.
"""

import pytest
import torch

from src.models.openfold3 import random_params
from src.models.openfold3.diffusion import DiffusionCache, denoise, noise_schedule, sample
from src.models.openfold3.trunk import Draws, unbatch
from tests.ports.models.openfold3.parity import STACK_LIMIT, check, load_dump
from tests.ports.models.openfold3.synthetic import fake_inputs

BATCHES = ("peptide", "protein")


def _batch(case):
    return unbatch(load_dump("batch", case, weights=False)[0])


def _trunk(arrays, prefix="trunk"):
    return (arrays[f"{prefix}/s_input"][0], arrays[f"{prefix}/s"][0], arrays[f"{prefix}/z"][0])


@pytest.mark.parametrize(("case", "mode"), [pytest.param("protein", "store", id="protein-store")])
def test_denoise(of3_params, case, mode):
    arrays, _ = load_dump("diffusion", f"{case}_denoise")
    cache = DiffusionCache(of3_params, _batch(case), *_trunk(arrays), mode=mode)
    for level in range(3):
        got = denoise(cache, arrays[f"level/{level}/xl_noisy"][0], arrays[f"level/{level}/t"])
        check(f"denoise_{case}_{mode}_{level}", got, arrays[f"level/{level}/out"][0])


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_sampler(of3_params, case):
    arrays, meta = load_dump("diffusion", f"{case}_sampler")
    cache = DiffusionCache(of3_params, _batch(case), *_trunk(arrays))
    draws = [arrays[key] for key in sorted(k for k in arrays if k.startswith("draw/"))]
    got = sample(cache, num_samples=meta["samples"], steps=meta["steps"], draws=Draws(iter(draws)))
    check(f"sampler_{case}_schedule", noise_schedule(meta["steps"]), arrays["schedule"])
    check(f"sampler_{case}", got, arrays["out"][0], per_vector=STACK_LIMIT)


def test_store_and_recompute_give_the_same_bits():
    params = random_params(seed=3)
    batch, s_input, s, z = fake_inputs()
    xl = torch.randn(2, batch["atom_mask"].shape[0], 3, generator=torch.Generator().manual_seed(1))
    out = [denoise(DiffusionCache(params, batch, s_input, s, z, mode=mode), xl, 3.5) for mode in ("store", "recompute")]
    assert torch.equal(out[0], out[1])
