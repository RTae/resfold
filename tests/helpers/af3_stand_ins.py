"""Stand-ins and small batches that the AF3 tests of several groups share: the two drivers on a CPU stand-in for
the GPU, the weights and the model, a linear memory model for the mode resolver, featurised batches at a bucket, and
the batch of every key of the forward."""

import importlib
import types

import numpy as np
import pytest
import torch

from src.models.af3.features import padded_num_atoms
from src.models.af3.modes import PROTOCOL, resolve_mode
from src.runtime.allocator import PYTORCH_DEFAULT as DEFAULT
from tests.conftest import REPO
from tests.core.models.af3.test_diffusion import _token_batch


@pytest.fixture
def drivers(monkeypatch):
    # importing official_model sets the allocator default when no variable is set; keep it inside the test
    monkeypatch.setenv("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:False")
    monkeypatch.syspath_prepend(str(REPO / "benchmarks" / "run"))
    return importlib.import_module("official_model"), importlib.import_module("fold_target")


def long_payload(bucket):
    """The token, atom and subset axes of a featurised batch whose real tokens fill ``bucket``, as 9Q1E's do."""
    atoms = padded_num_atoms(bucket)
    return {
        "seq_mask": np.ones(bucket, bool),
        "pred_dense_atom_mask": np.ones((bucket, 24), bool),
        "msa": np.ones((16, bucket), np.int8),
        "ref_pos": np.ones((atoms, 3), np.float32),
        "token_atoms_to_queries:gather_idxs": np.ones((atoms // 32, 32), np.int64),
        "token_atoms_to_queries:input_shape": np.asarray([bucket, 24]),
        "seq_length": np.asarray(bucket, np.int32),
    }


class FakeParams:
    identifier = b"fake"

    def to(self, **_):
        return self


class FakeModel:
    """Records the sampling keywords of the run and returns positions at the bucket of the batch it gets."""

    calls = []

    def __init__(self, *args, atom_layout="padded", **kwargs):
        self.atom_layout = atom_layout

    def atom_gathers(self, batch):   # both drivers: none in the padded layout, as Model.atom_gathers
        if getattr(self, "atom_layout", "padded") == "padded":   # a subclass may keep its own __init__
            return None
        return types.SimpleNamespace(token_atoms_to_queries=torch.zeros(5, 32))

    def _positions(self, batch, samples):
        return torch.zeros(samples, batch["seq_mask"].shape[0], 24, 3)

    def __call__(self, batch, *, num_recycles, generator, sampling):   # fold_target.py
        FakeModel.calls.append(dict(sampling))
        samples = sampling["num_samples"]
        return {"diffusion_samples": {"atom_positions": self._positions(batch, samples),
                                      "mask": torch.ones(samples, batch["seq_mask"].shape[0], 24, dtype=torch.bool)},
                "ranking_confidence": torch.zeros(samples), "ptm": torch.zeros(samples),
                "iptm": torch.zeros(samples)}

    def run_trunk(self, batch, **_):   # official_model.py
        return {}

    def sample_diffusion(self, batch, embeddings, *, num_samples, **sampling):
        FakeModel.calls.append(dict(sampling))
        return {"atom_positions": self._positions(batch, num_samples)}

    def confidence_heads(self, *_):
        return {}

    def distogram_head(self, *_):
        return {}

    def confidence_scores(self, *_):
        return {}


@pytest.fixture
def stand_in(monkeypatch):
    """A CPU stand-in for the GPU, the weights and the model, and the run buckets that the mode check gets."""
    generator = torch.Generator
    monkeypatch.setattr(torch, "Generator", lambda device=None: generator())
    for name, value in (("is_available", True), ("get_device_name", "stand-in"), ("synchronize", None),
                        ("reset_peak_memory_stats", None), ("max_memory_allocated", 0), ("max_memory_reserved", 0),
                        ("memory_allocated", 0), ("empty_cache", None), ("current_device", 0)):
        monkeypatch.setattr(torch.cuda, name, lambda *a, _v=value, **k: _v)
    FakeModel.calls = []
    resolved = []

    def resolve_on_device(request, num_tokens, num_samples, **_):
        resolved.append(num_tokens)
        return resolve_mode(num_tokens, 80.0, None, num_samples=1, allocator=DEFAULT, requested=request.requested,
                            device_nontorch_gib=0.0, memory_model=linear_model({1: LINEAR}))

    memory = {"total_gib": 80.0, "free_gib": 70.0, "nontorch_gib": 0.5}

    def patch(module):
        payload = {"batch": long_payload(5618), "seed": 1, "num_tokens": 5618, "name": "stand-in"}
        monkeypatch.setattr(module, "load_batch", lambda path: payload)
        monkeypatch.setattr(module, "batch_from_arrays", lambda arrays, device=None: dict(arrays))
        monkeypatch.setattr(module, "resolve_on_device", resolve_on_device)
        monkeypatch.setattr(module, "Model", FakeModel)
        monkeypatch.setattr(module, "device_memory_gib", lambda *a: memory)
    return patch, resolved


def linear_table(rungs, *, gpu="H100 PCIe", samples=1, largest=10**6, allocator=DEFAULT):
    """A table whose rungs need ``k * N / 1024`` GiB, so the boundaries are exact in binary."""
    return {"gpu": gpu, "samples": samples, "allocator": allocator, "calibration_id": f"test-{gpu}-{samples}-{allocator}",
            "rungs": {name: {"reserved": {"a": 0.0, "b": k / 1024, "c": 0.0}, "allocated": None,
                             "largest_calibrated_n": largest} for name, k in rungs.items()}}


def linear_model(tables, **kwargs):
    """A memory model of :func:`linear_table` tables, one per sample count."""
    return {"format_version": 3, "calibration_id": "test", "fallback_gpu": "H100 PCIe", "protocol": dict(PROTOCOL),
            "tables": [linear_table(rungs, samples=s, **kwargs) for s, rungs in tables.items()]}


# store needs N/1024 GiB, store with the diffusion offload 3/4 of that, recompute 1/2, recompute with it 1/4
LINEAR = {"store": 1.0, "store+offload-diffusion": 0.75, "recompute": 0.5, "recompute+offload-diffusion": 0.25}


def fake_batch(bucket, num_tokens=37, seed=0):
    """A batch of ``num_tokens`` real tokens at ``bucket``: zeros beyond the real tokens, as the featuriser pads."""
    tokens, atoms = bucket, int(np.ceil(bucket * 24 / 32) * 32)
    subsets = atoms // 32
    rng = np.random.default_rng(seed)
    batch = {
        "msa": np.zeros((16, tokens), np.int32),
        "seq_mask": np.zeros(tokens, bool),
        "token_index": np.zeros(tokens, np.int32),
        "seq_length": np.asarray(num_tokens, np.int32),
        "bond_pair": np.zeros((tokens, tokens), bool),
        "ref_pos": np.zeros((atoms, 3), np.float32),
        "template_aatype": np.zeros((4, tokens), np.int32),
        "token_atoms_to_queries:gather_idxs": np.zeros((subsets, 32), np.int64),
        "token_atoms_to_queries:gather_mask": np.zeros((subsets, 32), bool),
        "token_atoms_to_queries:input_shape": np.asarray([tokens, 24]),
        "queries_to_keys:input_shape": np.asarray([subsets, 32]),
        "pred_dense_atom_mask": np.zeros((tokens, 24), bool),
    }
    batch["msa"][:, :num_tokens] = rng.integers(0, 31, (16, num_tokens))
    batch["seq_mask"][:num_tokens] = True
    batch["token_index"][:num_tokens] = np.arange(1, num_tokens + 1)
    batch["bond_pair"][:num_tokens, :num_tokens] = rng.random((num_tokens, num_tokens)) < 0.1
    real_atoms = num_tokens * 20
    batch["ref_pos"][:real_atoms] = rng.normal(size=(real_atoms, 3))
    batch["pred_dense_atom_mask"][:num_tokens, :20] = True
    batch["token_atoms_to_queries:gather_idxs"].ravel()[:real_atoms] = np.flatnonzero(batch["pred_dense_atom_mask"])
    batch["token_atoms_to_queries:gather_mask"].ravel()[:real_atoms] = True
    return batch


def layout_batch(bucket, num_tokens, seed=0):
    """A batch whose gathers the featuriser's own code builds (``src/models/af3/features.py:275-325``): token t holds
    1 + t % 24 atoms and the last token one atom, the bonds axis is tokens x 10, the pseudo-beta gather reads the real
    tokens, and the polymer-ligand bond gather, with no bond, reads the bucket (official ``features.py:1199-1208``)."""
    from src.models.af3.features import atom_cross_att_gathers, padded_num_atoms

    counts = [1 + t % 24 for t in range(num_tokens - 1)] + [1]
    names = np.full((num_tokens, 24), "", object)
    for t, n in enumerate(counts):
        names[t, :n] = [f"A{a}" for a in range(n)]
    chain = np.where(names != "", "A", "")
    res = np.where(names != "", np.arange(1, num_tokens + 1)[:, None], 0)
    gathers = atom_cross_att_gathers(chain, res, names, num_tokens=bucket, num_atoms=padded_num_atoms(bucket))
    batch = {k: v.numpy() for k, v in gathers.as_batch().items()}
    rng = np.random.default_rng(seed)
    batch["msa"] = np.zeros((16, bucket), np.int32)
    batch["msa"][:, :num_tokens] = rng.integers(0, 31, (16, num_tokens))
    batch["seq_mask"] = np.arange(bucket) < num_tokens
    batch["pred_dense_atom_mask"] = np.zeros((bucket, 24), bool)
    batch["pred_dense_atom_mask"][:num_tokens] = names != ""
    batch["tokens_to_ligand_ligand_bonds:gather_idxs"] = np.zeros((bucket * 10, 2), np.int64)
    batch["tokens_to_ligand_ligand_bonds:gather_idxs"][0] = [num_tokens - 2, num_tokens - 1]
    batch["tokens_to_ligand_ligand_bonds:gather_mask"] = np.zeros((bucket * 10, 2), bool)
    batch["tokens_to_ligand_ligand_bonds:gather_mask"][0] = True
    batch["tokens_to_ligand_ligand_bonds:input_shape"] = np.asarray([num_tokens])
    batch["token_atoms_to_pseudo_beta:gather_idxs"] = np.zeros(bucket, np.int64)
    batch["token_atoms_to_pseudo_beta:gather_idxs"][:num_tokens] = np.arange(num_tokens) * 24
    batch["token_atoms_to_pseudo_beta:gather_mask"] = batch["seq_mask"].copy()
    batch["token_atoms_to_pseudo_beta:input_shape"] = np.asarray([num_tokens, 24])
    batch["token_atoms_to_polymer_ligand_bonds:gather_idxs"] = np.zeros((bucket, 2), np.int64)
    batch["token_atoms_to_polymer_ligand_bonds:gather_mask"] = np.zeros((bucket, 2), bool)
    batch["token_atoms_to_polymer_ligand_bonds:input_shape"] = np.asarray([bucket, 24])
    return batch


def synthetic_model_batch(num_tokens=28, seed=0):
    """Every batch key of the forward: the token and atom features of the diffusion tests (16 residues
    and 8 ligand atoms in two chains, 4 padding tokens), a small MSA with an empty row, one filled
    and one empty template, one polymer-ligand and one ligand-ligand bond, the pseudo-beta gather,
    and the frames mask and sequence length of the confidence scores."""
    batch, real, _ = _token_batch(num_tokens, seed=seed)
    gen = torch.Generator().manual_seed(seed)
    seq_mask = batch["seq_mask"]
    num_rows = 6
    msa_mask = (torch.rand(num_rows, num_tokens, generator=gen) > 0.2) & seq_mask
    msa_mask[0] = seq_mask
    msa_mask[-1] = False
    template_mask = torch.zeros(2, num_tokens, 24, dtype=torch.bool)
    template_mask[0, :16, :5] = True
    residue = torch.arange(num_tokens) < 16
    pseudo_beta = torch.where(seq_mask, torch.arange(num_tokens) * 24 + residue.long(), 0)
    batch.update({
        "msa": (torch.randint(0, 31, (num_rows, num_tokens), generator=gen) * msa_mask).to(torch.int8),
        "msa_mask": msa_mask,
        "deletion_matrix": (torch.randint(0, 3, (num_rows, num_tokens), generator=gen) * msa_mask).to(torch.int8),
        "template_aatype": torch.randint(0, 20, (2, num_tokens), generator=gen),
        "template_atom_positions": 5 * torch.randn(2, num_tokens, 24, 3, generator=gen),
        "template_atom_mask": template_mask,
        "tokens_to_polymer_ligand_bonds:gather_idxs": torch.tensor([[3, 16]]),
        "tokens_to_polymer_ligand_bonds:gather_mask": torch.tensor([[True, True]]),
        "tokens_to_ligand_ligand_bonds:gather_idxs": torch.tensor([[16, 17]]),
        "tokens_to_ligand_ligand_bonds:gather_mask": torch.tensor([[True, True]]),
        "token_atoms_to_pseudo_beta:gather_idxs": pseudo_beta,
        "token_atoms_to_pseudo_beta:gather_mask": seq_mask.clone(),
        "token_atoms_to_pseudo_beta:input_shape": torch.tensor([num_tokens, 24]),
        "seq_length": torch.tensor(real),
        "frames_mask": seq_mask & residue,
    })
    return batch, real
