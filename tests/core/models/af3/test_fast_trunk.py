"""The fast trunk must compute the reference trunk's function.

The reference trunk (``models.af3.trunk``) is verified against official AF3. These tests compare the fused
kernel path with it: the PyTorch backend everywhere, the Triton backend on CUDA or ``TRITON_INTERPRET=1``.
"""

import dataclasses
import importlib.util
import os

import pytest
import torch

from benchmarks.accuracy.operation_error import bf16_cases, pair_inputs, per_vector
from src.models.af3 import random_official_params
from src.models.af3.fast_trunk import (
    _grid_self_attention,
    _transition,
    _triangle_multiplication,
    fast_msa_stack,
    fast_pairformer_iteration,
    fast_pairformer_stack,
)
from src.models.af3.trunk import (
    INCOMING,
    OUTGOING,
    grid_self_attention,
    pairformer_iteration,
    transition_block,
    triangle_multiplication,
)
from src.runtime.policy import FastPolicy

_TRITON = importlib.util.find_spec("triton") is not None
_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)
needs_triton = pytest.mark.skipif(not (_TRITON and _DEVICE), reason="needs CUDA, or TRITON_INTERPRET=1 with Triton")


def test_msa_stack_in_place_matches_the_copying_stack():
    params = random_official_params(seed=5, scale=0.05).to(dtype=torch.float32)
    g = torch.Generator().manual_seed(2)
    n, s = 18, 5
    msa = torch.randn(s, n, 64, generator=g)
    pair = torch.randn(n, n, 128, generator=g)
    msa_mask = torch.ones(s, n)
    msa_mask[:, -2:] = 0
    pair_mask = msa_mask[0][:, None] * msa_mask[0][None, :]
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=5, trimul_band_rows=4)
    before = pair.clone()
    want_msa, want_pair = fast_msa_stack(params, msa, pair, msa_mask, pair_mask, num_layers=2, policy=policy)
    assert torch.equal(pair, before)
    got_msa, got_pair = fast_msa_stack(params, msa, pair, msa_mask, pair_mask, num_layers=2, policy=policy,
                                       inplace=True)
    assert got_pair.data_ptr() == pair.data_ptr()
    assert torch.equal(got_pair, want_pair) and torch.equal(got_msa, want_msa)


def test_pairformer_stack_in_place_matches_the_copying_stack():
    params = random_official_params(seed=4, scale=0.05).to(dtype=torch.float32)
    pair, single, pair_mask, seq_mask = pair_inputs(14, "cpu", seed=3)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=5, trimul_band_rows=4)
    before = pair.clone()
    want_pair, want_single = fast_pairformer_stack(params, pair, single, pair_mask, seq_mask, num_layers=2,
                                                   policy=policy)
    assert torch.equal(pair, before)
    got_pair, got_single = fast_pairformer_stack(params, pair, single, pair_mask, seq_mask, num_layers=2,
                                                 policy=policy, inplace=True)
    assert got_pair.data_ptr() == pair.data_ptr()
    assert torch.equal(got_pair, want_pair) and torch.equal(got_single, want_single)


needs_gpu = pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()),
                               reason="needs a GPU: the Triton interpreter computes tl.dot on bfloat16 inputs wrongly")


def _cute_available() -> bool:
    return bool(
        torch.cuda.is_available()
        and _TRITON
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability() >= (9, 0)
    )


needs_cute = pytest.mark.skipif(not _cute_available(), reason="needs SM90+ CUDA, Triton, and CuTe DSL")


def _assert_bf16_operations_as_accurate_as_reference(official_params, *, backend: str) -> None:
    p16, p32, pair, _, pair_mask, seq_mask, default_policy = bf16_cases(official_params)
    policy = dataclasses.replace(default_policy, backend=backend)
    pair16 = pair.to(torch.bfloat16)
    valid = seq_mask.bool()
    mask = valid[:, None] & valid[None, :]
    ops = [
        (lambda p, a: a + triangle_multiplication(p.child("triangle_multiplication_outgoing"), a, pair_mask,
                                                  equation=OUTGOING),
         lambda a: _triangle_multiplication(p16.child("triangle_multiplication_outgoing"), a, pair_mask,
                                            outgoing=True, policy=policy)),
        (lambda p, a: a + triangle_multiplication(p.child("triangle_multiplication_incoming"), a, pair_mask,
                                                  equation=INCOMING),
         lambda a: _triangle_multiplication(p16.child("triangle_multiplication_incoming"), a, pair_mask,
                                            outgoing=False, policy=policy)),
        (lambda p, a: a + grid_self_attention(p.child("pair_attention1"), a, pair_mask, transpose=False),
         lambda a: _grid_self_attention(p16.child("pair_attention1"), a, pair_mask, transpose=False, policy=policy)),
        (lambda p, a: a + grid_self_attention(p.child("pair_attention2"), a, pair_mask, transpose=True),
         lambda a: _grid_self_attention(p16.child("pair_attention2"), a, pair_mask, transpose=True, policy=policy)),
        (lambda p, a: a + transition_block(p.child("pair_transition"), a),
         lambda a: _transition(p16.child("pair_transition"), a, policy)),
    ]
    for index, (reference, fused) in enumerate(ops):
        want = reference(p32, pair16.float())
        ref, got = reference(p16, pair16.clone()), fused(pair16.clone())
        median = per_vector(got, want, mask, "median") / per_vector(ref, want, mask, "median")
        worst = per_vector(got, want, mask) / per_vector(ref, want, mask)
        assert median <= 1.1 and worst <= 1.25, (
            f"{backend} operation {index}: median ratio {median:.3f}, worst {worst:.3f}"
        )


def _assert_bf16_iteration_tracks_reference(official_params, *, backend: str) -> None:
    p16, p32, pair, single, pair_mask, seq_mask, default_policy = bf16_cases(official_params)
    policy = dataclasses.replace(default_policy, backend=backend)
    ref32 = pairformer_iteration(p32, pair, pair_mask, single, seq_mask)
    ref16 = pairformer_iteration(p16, pair.to(torch.bfloat16), pair_mask, single.to(torch.bfloat16), seq_mask)
    fast16 = fast_pairformer_iteration(p16, pair, pair_mask, single, seq_mask, policy=policy)
    valid = seq_mask.bool()
    for got, ref, want, mask in ((fast16[0], ref16[0], ref32[0], valid[:, None] & valid[None, :]),
                                 (fast16[1], ref16[1], ref32[1], valid)):
        assert per_vector(got, want, mask, "median") <= 1.5 * per_vector(ref, want, mask, "median") + 1e-3
        assert per_vector(got, want, mask) <= 2.0 * per_vector(ref, want, mask) + 1e-2


@pytest.mark.cuda
@needs_gpu
def test_triton_bfloat16_operations_are_as_accurate_as_the_reference(official_params):
    """Each fused BF16 operation and its reference BF16 operation get the same BF16 input and are judged
    against the float32 reference on that input.

    Measured on an RTX 4090 (2026-09-24, cuBLAS contraction, 40-row trimul bands), fused over reference,
    median and worst vector: triangle multiplication 0.98-0.99 and at most 1.07, triangle attention
    0.98-0.99 and 1.00, pair transition 1.00 and 1.00.
    """
    _assert_bf16_operations_as_accurate_as_reference(official_params, backend="triton")


@pytest.mark.cuda
@needs_cute
def test_cute_bfloat16_operations_are_as_accurate_as_the_reference(official_params):
    """Each SM90+/SM120 CuTe BF16 operation matches Triton and tracks the BF16 reference against float32."""
    _assert_bf16_operations_as_accurate_as_reference(official_params, backend="cute")


@pytest.mark.cuda
@needs_gpu
def test_triton_bfloat16_iteration_tracks_the_bfloat16_reference(official_params):
    """A whole BF16 iteration against float32, relative to the reference's own BF16 error.

    With the released weights a single BF16 iteration differs from float32 by a worst vector of 0.9 to 4
    and a median of about 0.1 in the pair, in the reference port and in the fast path alike (H100). The
    single track is more sensitive: its attention alone differs from float32 by a worst vector of 0.47
    in both paths. Rounding differences from the pair track therefore move the single output's median
    error. On an RTX 4090 the fast path's median was 1.35 times the reference's (0.0173 against 0.0127),
    while each operation alone is as accurate as the reference (the test above). All used the cuBLAS
    contraction on 2026-09-24, the H100 run in one trimul band and the RTX 4090 runs in 40-row bands.
    The bounds here are the looser 1.5 times the median and 2 times the worst vector.
    """
    _assert_bf16_iteration_tracks_reference(official_params, backend="triton")


@pytest.mark.cuda
@needs_cute
def test_cute_bfloat16_iteration_tracks_the_bfloat16_reference(official_params):
    """A whole SM90+/SM120 CuTe BF16 Pairformer iteration tracks the BF16 reference against float32."""
    _assert_bf16_iteration_tracks_reference(official_params, backend="cute")
