"""CPU tests of ``src/models/af3/buckets.py``: the run bucket above 5120 tokens, the zero padding that must equal
``benchmarks/inputs/prep_target.py pad`` array for array, and the crop of the outputs back to the input bucket."""

import importlib.util

import numpy as np
import pytest

from src.kernels.constants import FLASH_BLOCK_K, TRITON_DIVISIBILITY
from src.models.af3.buckets import RUN_BUCKET_MULTIPLE, bucket_sizes, crop_outputs, pad_inputs, run_bucket
from src.runtime.constants import DEFAULT_BAND_ROWS
from tests.conftest import REPO
from tests.helpers.af3_stand_ins import fake_batch, layout_batch

SCRIPT = REPO / "benchmarks" / "inputs" / "prep_target.py"


@pytest.fixture(scope="module")
def prep():
    spec = importlib.util.spec_from_file_location("prep_target_for_buckets", SCRIPT)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize(("bucket", "run"), [(5120, 5120), (5121, 5248)])
def test_a_bucket_above_5120_runs_at_the_next_multiple_of_128(bucket, run):
    assert run_bucket(bucket) == run


def test_the_run_multiple_keeps_the_aligned_kernels_and_the_bit_rule():
    """The multiple keeps Triton's divisibility hint, the flash kernel's EVEN_K variant and whole bands of the default
    band size, and it meets the bit rule of the bands."""
    for divisor in (TRITON_DIVISIBILITY, FLASH_BLOCK_K, DEFAULT_BAND_ROWS):
        assert RUN_BUCKET_MULTIPLE % divisor == 0, divisor


@pytest.mark.parametrize("bucket", [5618, 5632])
def test_the_run_buckets_of_the_long_targets_meet_no_fixed_axis(prep, bucket):
    assert bucket_sizes(bucket) == prep.bucket_sizes(bucket)


@pytest.mark.parametrize("num_tokens", [37, 40])
def test_the_pad_equals_the_pad_of_prep_target(prep, num_tokens):
    for batch in (fake_batch(40, num_tokens), layout_batch(40, num_tokens)):
        want = prep.pad_batch(batch, prep.bucket_sizes(40), prep.bucket_sizes(48))
        got = pad_inputs(batch, 40, 48)
        assert set(got) == set(want)
        for key in want:
            assert got[key].dtype == want[key].dtype and np.array_equal(got[key], want[key]), key
        assert prep.compare_on_real_tokens(batch, got, prep.bucket_sizes(40), prep.bucket_sizes(48)) == []
        assert not got["seq_mask"][40:].any() and not got["pred_dense_atom_mask"][40:].any()


def test_the_crop_returns_the_outputs_of_the_input_bucket():
    rng = np.random.default_rng(0)
    samples, bucket, run = 2, 37, 48
    outputs = {
        "diffusion_samples/atom_positions": rng.normal(size=(samples, bucket, 24, 3)).astype(np.float32),
        "diffusion_samples/mask": rng.random((samples, bucket, 24)) < 0.5,
        "full_pae": rng.random((samples, bucket, bucket)).astype(np.float32),
        "distogram/contact_probs": rng.random((bucket, bucket)).astype(np.float32),
        "pair_embeddings": rng.random((bucket, bucket, 64)).astype(np.float32),
        "chain_pair_iptm": rng.random((samples, 3, 3)).astype(np.float32),
        "ptm": rng.random(samples).astype(np.float32),
    }
    padded = {k: np.pad(v, [(0, run - m if m == bucket else 0) for m in v.shape]) for k, v in outputs.items()}
    assert padded["diffusion_samples/mask"].shape == (samples, run, 24)
    cropped = crop_outputs(padded, run, bucket)
    assert set(cropped) == set(outputs)
    for key, value in outputs.items():
        assert cropped[key].shape == value.shape and np.array_equal(cropped[key], value), key
    assert crop_outputs(outputs, bucket, bucket) == outputs
    with pytest.raises(ValueError, match="larger bucket"):
        crop_outputs(outputs, bucket, run)
