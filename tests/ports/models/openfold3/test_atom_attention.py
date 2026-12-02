"""Parity of the OpenFold3 atom encoder of the input embedder against native: ``s_input`` holds its token output
in its first 384 channels (``benchmarks-models/openfold3/openfold3/core/model/feature_embedders/input_embedders.py:129-150``)."""

import pytest
import torch

from src.models.openfold3.atom_attention import atom_encoder, mean_to_tokens
from src.models.openfold3.trunk import s_input_features, unbatch
from tests.ports.models.openfold3.parity import check, load_dump

CASES = ("peptide", "protein", "complex")


def _token_mean_inputs(device="cpu"):
    g = torch.Generator().manual_seed(0)
    num_atoms = torch.randint(1, 24, (300,), generator=g)
    n_atom = int(num_atoms.sum())
    feat = torch.randn(2, n_atom, 64, generator=g)
    mask = (torch.rand(n_atom, generator=g) > 0.1).float()
    return feat.to(device), num_atoms.to(device), mask.to(device)


def test_the_token_mean_adds_in_the_order_of_index_add():
    """The slot sum gives the bits of the CPU ``index_add_`` that native uses, so the CPU parity does not move."""
    feat, num_atoms, mask = _token_mean_inputs()
    index = torch.repeat_interleave(torch.arange(num_atoms.shape[0]), num_atoms)
    want = torch.zeros(2, num_atoms.shape[0], 64).index_add_(-2, index, feat * mask[:, None])
    count = torch.zeros(num_atoms.shape[0]).index_add_(0, index, mask)
    assert torch.equal(mean_to_tokens(feat, num_atoms, mask), want / (count[:, None] + 1e-9))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_the_token_mean_gives_the_same_bits_every_run_on_cuda():
    """A CUDA ``index_add_`` adds with atomics. The slot sum must give the same bits every run, so that store and
    recompute mode can match bit for bit."""
    feat, num_atoms, mask = _token_mean_inputs("cuda")
    first = mean_to_tokens(feat, num_atoms, mask)
    assert all(torch.equal(first, mean_to_tokens(feat, num_atoms, mask)) for _ in range(5))


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_input_embedder_s_input(of3_params, case):
    arrays, _ = load_dump("trunk", case)
    batch = unbatch(load_dump("batch", case, weights=False)[0])
    ai = atom_encoder(of3_params.scope("input_embedder.atom_attn_enc"), batch)[0]
    check(f"input_embedder_{case}_atom_encoder", ai, arrays["input_embedder/0/out/0"][0, :, :ai.shape[-1]])
    check(f"input_embedder_{case}_s_input", s_input_features(ai, batch), arrays["input_embedder/0/out/0"][0])
