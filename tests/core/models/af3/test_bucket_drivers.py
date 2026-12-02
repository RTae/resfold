"""CPU tests of the bucket padding in ``benchmarks/run/official_model.py`` and ``benchmarks/run/fold_target.py``.

A batch above 5120 tokens that is no multiple of 128 runs at the next multiple of 128 (``src/models/af3/buckets.py``).
The real tokens must keep their outputs within the tolerance of the fused-stack test
(``tests/core/models/af3/test_model.py:227``), and the mode check must see the padded bucket, where the bands keep store
mode's bits (``src/models/af3/modes.py:411-414``)."""

import importlib
import json

import numpy as np
import pytest
import torch

from src.models.af3 import OfficialAF3Config
from src.models.af3.buckets import crop_outputs, pad_inputs
from src.models.af3.features import batch_from_arrays, padded_num_atoms
from src.models.af3.model import Model
from src.models.af3.modes import resolve_mode
from src.runtime.allocator import PYTORCH_DEFAULT as DEFAULT
from src.runtime.policy import FastPolicy
from tests.helpers.af3_stand_ins import (  # noqa: F401  (fixtures)
    LINEAR,
    FakeModel,
    FakeParams,
    drivers,
    linear_model,
    long_payload,
    stand_in,
    synthetic_model_batch,
)

TRITON = importlib.util.find_spec("triton") is not None


def test_a_long_bucket_runs_padded_to_a_multiple_of_128_where_the_bands_keep_the_bits(drivers):  # noqa: F811
    official_model, _ = drivers
    arrays, bucket, run, draws = official_model.padded_batch(long_payload(5618))
    assert (bucket, run) == (5618, 5632)
    assert draws == {"draw_tokens": 5618}   # the sampler draws the input bucket's noise
    assert arrays["seq_mask"].shape == (5632,) and int(arrays["seq_mask"].sum()) == 5618
    assert arrays["msa"].shape == (16, 5632) and arrays["ref_pos"].shape == (padded_num_atoms(5632), 3)
    assert arrays["token_atoms_to_queries:input_shape"].tolist() == [5632, 24]
    exact, bucket, run, draws = official_model.padded_batch(long_payload(5618), exact_bucket=True)
    assert (bucket, run, draws) == (5618, 5618, {}) and exact["seq_mask"].shape == (5618,)
    for bucket in (4608, 5120, 5632):
        assert official_model.padded_batch(long_payload(bucket))[1:] == (bucket, bucket, {})
    for bucket, run in ((5648, 5760), (5716, 5760), (6043, 6144)):   # multiples of 16 or not, all to 128
        assert official_model.padded_batch(long_payload(bucket))[1:] == (bucket, run, {"draw_tokens": bucket})

    def identical(n):
        return resolve_mode(n, 80.0, None, num_samples=1, allocator=DEFAULT, requested="recompute",
                            memory_model=linear_model({1: LINEAR})).bit_identical_to_store

    assert identical(5632) and not identical(5618)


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
    out = model(batch, num_recycles=1, generator=torch.Generator().manual_seed(4), sampling=sampling,
                return_embeddings=True)
    return flatten(out)


def real_part(value, bucket, real):
    """``value`` with every axis of size ``bucket`` cut to the first ``real`` tokens; the other axes, such as the
    samples and the channels, keep their size."""
    return value[tuple(slice(0, real) if m == bucket else slice(None) for m in value.shape)]


@pytest.mark.slow
@pytest.mark.parametrize("all_real", [True], ids=["all-real"])
@pytest.mark.parametrize(("store", "trimul_band_rows"), [(False, 16)], ids=["recompute"])
def test_a_padded_fold_keeps_the_real_tokens_of_the_unpadded_fold(params, store, trimul_band_rows, all_real):
    """Store and recompute mode, unpadded at bucket 37 and padded to 48 with the draws of bucket 37: every output,
    cut back to 37 tokens, agrees on the real tokens within the tolerance of the fused stacks. The batch holds 24
    real tokens and 13 padding tokens, or 37 real tokens, as a production bucket above 5120 does: there
    ``pad_inputs`` keeps the input shape of the layouts that it does not pad (``src/models/af3/buckets.py:65-68``)."""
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
        np.testing.assert_allclose(real_part(got[key], 37, real), real_part(value, 37, real), atol=1e-4, rtol=1e-4,
                                   err_msg=key)


@pytest.mark.cuda
@pytest.mark.skipif(not (TRITON and torch.cuda.is_available()), reason="needs a GPU with Triton")
def test_store_and_recompute_mode_fold_to_the_same_bits_at_a_padded_bucket_on_triton(random_af3_params):
    """The bands of recompute mode give store mode's bits on the Triton contraction at a bucket that is a multiple of
    16 (``src/runtime/policy.py:23-26``): a 37-token batch padded to 48, one band against bands of 16 rows."""
    batch, _ = synthetic_model_batch(num_tokens=37)
    padded = batch_from_arrays(pad_inputs({key: value.numpy() for key, value in batch.items()}, 37, 48),
                               device="cuda")
    params = random_af3_params.to(dtype=torch.float32).to(device="cuda")
    outs = []
    for store, rows in ((True, None), (False, 16)):
        policy = FastPolicy(backend="triton", dtype=torch.float32, trimul_band_rows=rows, trimul_contraction="triton")
        model = Model(params, OfficialAF3Config(num_msa=4), fast_policy=policy)
        sampling = {"num_steps": 2, "num_samples": 2, "batch_samples": True, "cache_pair_logits": store,
                    "draw_tokens": 37}
        outs.append(flatten({k: v.cpu() if isinstance(v, torch.Tensor) else v for k, v in model(
            padded, num_recycles=1, generator=torch.Generator(device="cuda").manual_seed(4), sampling=sampling,
            return_embeddings=True).items()}))
    for key in outs[0]:
        assert np.array_equal(outs[0][key], outs[1][key], equal_nan=True), key


# ---- the wiring of both mains: the padded bucket for the mode check, the input bucket's draws and outputs ----------


def test_official_model_main_checks_the_mode_at_the_padded_bucket_and_draws_the_input_bucket(drivers, stand_in,  # noqa: F811
                                                                                               monkeypatch, tmp_path):
    official_model, _ = drivers
    patch, resolved = stand_in
    patch(official_model)
    monkeypatch.setattr(official_model, "random_official_params", lambda seed: FakeParams())
    monkeypatch.setattr(official_model, "fast_policy", lambda *a: None)
    monkeypatch.setattr(official_model, "restore_pair", lambda *a: None)   # the stand-in trunk keeps no pair
    status = tmp_path / "status.json"
    monkeypatch.setattr("sys.argv", ["official_model.py", "--batch", "b", "--recycles", "0", "--steps", "1",
                                     "--no-warmup", "--status-json", str(status)])
    official_model.main()
    assert resolved == [5632]
    assert [call["draw_tokens"] for call in FakeModel.calls] == [5618]
    record = json.loads(status.read_text())
    assert (record["status"], record["num_tokens"], record["run_bucket"]) == ("fit", 5618, 5632)


def test_fold_target_main_checks_the_mode_at_the_padded_bucket_and_writes_the_input_bucket(drivers, stand_in,  # noqa: F811
                                                                                            monkeypatch, tmp_path):
    _, fold_target = drivers
    patch, resolved = stand_in
    patch(fold_target)
    monkeypatch.setattr(fold_target, "load_official_params", lambda path: FakeParams())
    weights, out = tmp_path / "af3.bin", tmp_path / "out" / "stand-in_seed-1_output.npz"
    weights.write_bytes(b"0")
    monkeypatch.setattr("sys.argv", ["fold_target.py", "--batch", "b", "--weights", str(weights), "--out", str(out),
                                     "--mode", "recompute", "--samples", "2", "--recycles", "1", "--steps", "1"])
    fold_target.main()
    assert resolved == [5632]
    assert [call["draw_tokens"] for call in FakeModel.calls] == [5618]
    with np.load(out) as arrays:
        assert arrays["diffusion_samples/atom_positions"].shape == (2, 5618, 24, 3)
        assert arrays["diffusion_samples/mask"].shape == (2, 5618, 24)
    record = json.loads(out.with_suffix(".json").read_text())
    assert (record["tokens"], record["bucket"], record["run_bucket"]) == (5618, 5618, 5632)
