"""Tests of bucket padding parity and bit identity in ``src/models/af3/buckets.py``."""

import importlib

import numpy as np
import pytest
import torch

from src.models.af3 import OfficialAF3Config
from src.models.af3.buckets import crop_outputs, pad_inputs
from src.models.af3.features import batch_from_arrays
from src.models.af3.model import Model
from src.runtime.policy import FastPolicy
from tests.helpers.af3_stand_ins import synthetic_model_batch

TRITON = importlib.util.find_spec("triton") is not None


def flatten(tree, prefix=""):
    out = {}
    for key, value in tree.items():
        if isinstance(value, dict):
            out.update(flatten(value, f"{prefix}{key}/"))
        else:
            out[f"{prefix}{key}"] = torch.as_tensor(value).detach().to(torch.float32).cpu().numpy()
    return out


@pytest.fixture(scope="module")
def params(random_af3_params):
    return random_af3_params.to(dtype=torch.float32)


def fold(params, batch, *, store, trimul_band_rows, draw_tokens=None):
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=6, trimul_band_rows=trimul_band_rows)
    sampling = {"num_steps": 2, "num_samples": 2, "batch_samples": True, "cache_pair_logits": store}
    if draw_tokens is not None:
        sampling["draw_tokens"] = draw_tokens
    model = Model(params, OfficialAF3Config(num_msa=4), fast_policy=policy)
    out = model(
        batch,
        num_recycles=1,
        generator=torch.Generator().manual_seed(4),
        sampling=sampling,
        return_embeddings=True,
    )
    return flatten(out)


def real_part(value, bucket, real):
    """``value`` with every axis of size ``bucket`` cut to the first ``real`` tokens."""
    return value[tuple(slice(0, real) if m == bucket else slice(None) for m in value.shape)]


@pytest.mark.slow
@pytest.mark.parametrize("all_real", [True], ids=["all-real"])
@pytest.mark.parametrize(("store", "trimul_band_rows"), [(False, 16)], ids=["recompute"])
def test_a_padded_fold_keeps_the_real_tokens_of_the_unpadded_fold(params, store, trimul_band_rows, all_real):
    """Unpadded bucket 37 vs padded bucket 48 with bucket 37 draws agrees on real tokens."""
    batch, real = synthetic_model_batch(num_tokens=37)
    if all_real:
        batch["seq_mask"] = torch.ones_like(batch["seq_mask"])
        real = 37
    arrays = {key: value.numpy() for key, value in batch.items()}
    padded = batch_from_arrays(pad_inputs(arrays, 37, 48))
    assert padded["seq_mask"].shape == (48,) and int(padded["seq_mask"].sum()) == real
    want = fold(params, batch, store=store, trimul_band_rows=trimul_band_rows)
    got = crop_outputs(fold(params, padded, store=store, trimul_band_rows=trimul_band_rows, draw_tokens=37), 48, 37)
    assert set(got) == set(want)
    for key, value in want.items():
        assert got[key].shape == value.shape, key
        np.testing.assert_allclose(
            real_part(got[key], 37, real),
            real_part(value, 37, real),
            atol=1e-4,
            rtol=1e-4,
            err_msg=key,
        )


@pytest.mark.cuda
@pytest.mark.skipif(not (TRITON and torch.cuda.is_available()), reason="needs a GPU with Triton")
def test_store_and_recompute_mode_fold_to_the_same_bits_at_a_padded_bucket_on_triton(random_af3_params):
    """The bands of recompute mode give store mode's bits on the Triton contraction at a padded 48-token bucket."""
    batch, _ = synthetic_model_batch(num_tokens=37)
    padded = batch_from_arrays(
        pad_inputs({key: value.numpy() for key, value in batch.items()}, 37, 48),
        device="cuda",
    )
    params = random_af3_params.to(dtype=torch.float32).to(device="cuda")
    outs = []
    for store, rows in ((True, None), (False, 16)):
        policy = FastPolicy(backend="triton", dtype=torch.float32, trimul_band_rows=rows, trimul_contraction="triton")
        model = Model(params, OfficialAF3Config(num_msa=4), fast_policy=policy)
        sampling = {
            "num_steps": 2,
            "num_samples": 2,
            "batch_samples": True,
            "cache_pair_logits": store,
            "draw_tokens": 37,
        }
        outs.append(
            flatten({
                k: v.cpu() if isinstance(v, torch.Tensor) else v
                for k, v in model(
                    padded,
                    num_recycles=1,
                    generator=torch.Generator(device="cuda").manual_seed(4),
                    sampling=sampling,
                    return_embeddings=True,
                ).items()
            })
        )
    for key in outs[0]:
        assert np.array_equal(outs[0][key], outs[1][key], equal_nan=True), key
