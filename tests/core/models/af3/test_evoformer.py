"""Evoformer group: the trunk input embedding, one trunk pass and the recycling loop against AF3.

Reference tests read the ``.npz`` files of ``tools/parity/af3/evoformer.py``: the official
Evoformer embedding stage by stage, and three recycled trunk passes, for the ``protein`` and
``complex`` batches that the official featurisation built. The official MSA shuffle draws Gumbel
noise from JAX's random stream. The reference tool records that noise for every pass, and the port
replays it.

The criterion is per vector over valid tokens: ``max_v ||port_v - ref_v||_inf / ||ref_v||_inf``,
where ``v`` runs over the channel vectors of the pair entries ``(i, j)`` or the single rows ``i``
of real tokens. The limits sit near the measured errors: ``1e-4`` for one module, ``1e-5`` for the
template and MSA stages of the embedding (measured up to ``4.0e-7`` and ``2.2e-6``), and, for every
float32 trunk pass, ``1e-3`` on the pair and ``1e-4`` on the single (measured up to ``4.2e-5`` and
``1.3e-6``). Each check also prints the maximum absolute difference over all entries, padding
included, and the output scale. Run with ``-s`` to see them.

The other tests use random weights of the official shapes and need neither weights nor references.
"""

import numpy as np
import pytest
import torch

from src.kernels.primitives import linear
from src.models.af3 import (
    OfficialAF3Config,
    OfficialParams,
    ParamScope,
)
from src.models.af3 import evoformer as ev
from src.models.af3.features import MSA, batch_from_arrays, embed_bonds, embed_relative_encoding
from src.models.af3.model import Model, msa_pass_permutations

REFERENCE_GROUP = "evoformer"

MODULE_LIMIT = 1e-4  # one Linear, LayerNorm or atom encoder
STAGE_LIMIT = 1e-5  # the pair after the 2-layer template stack and after the 4-layer MSA stack
TRUNK_PAIR_LIMIT = 1e-3  # the pair after a whole float32 trunk pass, 48 pairformer layers included
TRUNK_SINGLE_LIMIT = 1e-4  # the single after a whole float32 trunk pass

EMBEDDING_CASES = {
    "protein_embedding": "protein",
    "complex_embedding": "complex",
    "protein_embedding_msa16": "protein",
    "protein_embedding_templates_eager": "protein",
}
TRUNK_CASES = {
    "protein_trunk": "protein",
    "complex_trunk": "complex",
    "protein_trunk_msa16": "protein",
    "complex_trunk_msa4": "complex",
}
TEMPLATE_KEYS = ("template_aatype", "template_atom_positions", "template_atom_mask")


def per_vector_check(case, got, want, valid, limit):
    """Assert the per-vector criterion and print it with the global maximum absolute difference."""
    got = got.detach().cpu().double()
    want = torch.as_tensor(np.asarray(want)).double()
    assert tuple(got.shape) == tuple(want.shape), f"{case}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    diff = (got - want).abs()
    vector_scale = want.abs().amax(-1)[valid]
    assert bool((vector_scale > 0).all()), f"{case}: a valid reference vector is zero"
    rel = (diff.amax(-1)[valid] / vector_scale).max().item()
    max_abs, scale = diff.max().item(), want.abs().max().item()
    print(f"PARITY {case} per_vector_rel={rel:.3e} max_abs_diff={max_abs:.3e} output_scale={scale:.6g} "
          f"limit={limit:.0e}")
    assert rel <= limit, f"{case}: per-vector relative difference {rel:.3e} above {limit:.0e}"
    return rel


def _load(reference_dir, name):
    path = reference_dir / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"no reference {path.name}")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _batch(reference_dir, kind, ref=None):
    """The official batch, with the reference case's template arrays when it injected some."""
    arrays = _load(reference_dir, f"{kind}_batch")
    if ref is not None:
        arrays.update({k: ref[f"in_{k}"] for k in TEMPLATE_KEYS if f"in_{k}" in ref})
    return batch_from_arrays(arrays)


def _masks(batch):
    seq = batch["seq_mask"].to(torch.bool)
    return seq, seq[:, None] & seq[None, :]


def _nonempty_rows(ref, index):
    return int((ref["shuffle_logits"][index] > -1.0).sum())


def _replayed_permutations(batch, ref):
    """The permutations that the recorded Gumbel noise gives, checked against the official ones."""
    gumbel = torch.from_numpy(ref["shuffle_gumbel"])
    perms = msa_pass_permutations(batch["msa_mask"], gumbel.shape[0], gumbel=gumbel)
    for i, perm in enumerate(perms):
        # Empty rows tie near -1e6 and the official sort is unstable, so only the non-empty rows
        # have a defined order. The empty rows are identical, so their order changes nothing.
        num_rows = _nonempty_rows(ref, i)
        official = torch.from_numpy(ref["shuffle_perm"][i].astype(np.int64))
        assert torch.equal(perm[:num_rows], official[:num_rows]), f"draw {i}: replayed order differs"
    return perms


@pytest.fixture(scope="module")
def params32(official_params):
    return official_params.to(dtype=torch.float32)


# ------------------------------------------------------------------ reference: embedding


@pytest.mark.parametrize("case", [
    pytest.param("complex_embedding", id="complex_embedding"),
    pytest.param("protein_embedding_msa16", id="protein_embedding_msa16"),
    pytest.param("protein_embedding_templates_eager", id="protein_embedding_templates_eager"),
])
def test_evoformer_embedding_matches_official(case, params32, reference_dir):
    ref = _load(reference_dir, case)
    batch = _batch(reference_dir, EMBEDDING_CASES[case], ref)
    seq, pair_valid = _masks(batch)
    p = ParamScope(params32, ev.EVOFORMER_SCOPE)
    target_feat = torch.from_numpy(ref["out_target_feat"])
    prev = {"pair": torch.from_numpy(ref["in_prev_pair"]), "single": torch.from_numpy(ref["in_prev_single"])}
    num_msa = int(ref["num_msa"])
    (permutation,) = _replayed_permutations(batch, ref)

    pair, pair_mask = ev.seq_pair_embedding(p, target_feat, batch["seq_mask"])
    assert torch.equal(pair_mask, torch.from_numpy(ref["out_pair_mask"]))
    per_vector_check(f"{case}/pair_seq", pair, ref["out_pair_seq"], pair_valid, MODULE_LIMIT)
    pair = ev.embed_prev_pair(p, pair, prev["pair"])
    per_vector_check(f"{case}/pair_prev", pair, ref["out_pair_prev"], pair_valid, MODULE_LIMIT)
    pair = embed_relative_encoding(p, batch, pair)
    per_vector_check(f"{case}/pair_relative", pair, ref["out_pair_relative"], pair_valid, MODULE_LIMIT)
    pair = embed_bonds(p, batch, pair)
    per_vector_check(f"{case}/pair_bonds", pair, ref["out_pair_bonds"], pair_valid, MODULE_LIMIT)
    pair = ev.embed_template_pair(p, batch, pair, pair_mask)
    per_vector_check(f"{case}/pair_template", pair, ref["out_pair_template"], pair_valid, STAGE_LIMIT)
    pair = ev.embed_process_msa(p, MSA.from_batch(batch), pair, pair_mask, target_feat,
                                permutation=permutation, num_msa=num_msa)
    per_vector_check(f"{case}/pair_msa", pair, ref["out_pair_msa"], pair_valid, STAGE_LIMIT)
    single_target = linear(target_feat, p.get("single_activations", "weights"))
    per_vector_check(f"{case}/single_target", single_target, ref["out_single_target"], seq, MODULE_LIMIT)
    single = ev.embed_single(p, target_feat, prev["single"])
    per_vector_check(f"{case}/single", single, ref["out_single"], seq, MODULE_LIMIT)

    whole = ev.evoformer_embedding(p, batch, prev, target_feat, permutation=permutation, num_msa=num_msa)
    assert torch.equal(whole.pair, pair) and torch.equal(whole.single, single)
    assert torch.equal(whole.pair_mask, pair_mask) and torch.equal(whole.seq_mask, batch["seq_mask"].float())


# ------------------------------------------------------------------ reference: recycled trunk


@pytest.mark.parametrize("case", [
    pytest.param("complex_trunk", id="complex_trunk"),
    pytest.param("complex_trunk_msa4", id="complex_trunk_msa4"),
])
def test_recycled_trunk_matches_official(case, params32, reference_dir):
    ref = _load(reference_dir, case)
    batch = _batch(reference_dir, TRUNK_CASES[case])
    seq, pair_valid = _masks(batch)
    model = Model(params32, OfficialAF3Config(num_msa=int(ref["num_msa"])))
    target_feat = model.create_target_feat(batch)
    per_vector_check(f"{case}/target_feat", target_feat, ref["out_target_feat"], seq, MODULE_LIMIT)
    _replayed_permutations(batch, ref)

    num_recycles = int(ref["num_recycles"])
    passes = []
    out = model.run_trunk(batch, target_feat, num_recycles=num_recycles,
                          msa_gumbel=torch.from_numpy(ref["shuffle_gumbel"]),
                          on_pass=lambda index, emb: passes.append((index, emb["pair"], emb["single"])))
    assert [index for index, _, _ in passes] == list(range(num_recycles + 1))
    for index, pair, single in passes:
        assert pair.dtype == torch.float32 and single.dtype == torch.float32
        name = f"{case}/pass{index}"
        per_vector_check(f"{name}/pair", pair, ref["out_pass_pair"][index], pair_valid, TRUNK_PAIR_LIMIT)
        per_vector_check(f"{name}/single", single, ref["out_pass_single"][index], seq, TRUNK_SINGLE_LIMIT)
    assert out["pair"] is passes[-1][1] and out["target_feat"] is target_feat


# ------------------------------------------------------------------ random weights


@pytest.fixture(scope="module")
def random_params(random_af3_params):
    params = random_af3_params
    return OfficialParams({s: v for s, v in params.tree.items() if s.startswith(ev.EVOFORMER_SCOPE + "/")})


def synthetic_trunk_batch(n=10, pad=2, num_rows=7, seed=0):
    """The batch keys the Evoformer reads: two chains, a bond, one template, a small MSA."""
    gen = torch.Generator().manual_seed(seed)
    real = n - pad
    split = real // 2 + 1  # chain A holds tokens [0, split), chain B the other real tokens
    seq_mask = torch.zeros(n, dtype=torch.bool)
    seq_mask[:real] = True
    asym = torch.zeros(n, dtype=torch.int64)
    asym[:split], asym[split:real] = 1, 2
    msa_mask = torch.rand(num_rows, n, generator=gen) > 0.2
    msa_mask &= seq_mask
    msa_mask[0] = seq_mask
    msa_mask[-2:] = False  # empty rows sort last
    template_mask = torch.zeros(2, n, 24, dtype=torch.bool)
    template_mask[0, :real, :5] = True
    return {
        "aatype": torch.randint(0, 20, (n,), generator=gen) * seq_mask,
        "seq_mask": seq_mask,
        "token_index": torch.arange(n) + 1,
        "residue_index": torch.cat([torch.arange(split), torch.arange(n - split)]) + 1,
        "asym_id": asym,
        "entity_id": asym,
        "sym_id": torch.ones(n, dtype=torch.int64),
        "msa": torch.randint(0, 31, (num_rows, n), generator=gen) * msa_mask,
        "msa_mask": msa_mask,
        "deletion_matrix": torch.randint(0, 3, (num_rows, n), generator=gen) * msa_mask,
        "template_aatype": torch.randint(0, 20, (2, n), generator=gen),
        "template_atom_positions": 5 * torch.randn(2, n, 24, 3, generator=gen),
        "template_atom_mask": template_mask,
        "tokens_to_polymer_ligand_bonds:gather_idxs": torch.tensor([[1, real - 2], [0, 0]]),
        "tokens_to_polymer_ligand_bonds:gather_mask": torch.tensor([[True, True], [False, False]]),
        "tokens_to_ligand_ligand_bonds:gather_idxs": torch.tensor([[real - 2, real - 1]]),
        "tokens_to_ligand_ligand_bonds:gather_mask": torch.tensor([[True, True]]),
    }


def test_banded_bonds_and_a_released_previous_pair_change_no_value(random_params):
    batch = synthetic_trunk_batch(seed=2)
    n = batch["aatype"].shape[0]
    p = ParamScope(random_params, ev.EVOFORMER_SCOPE)
    gen = torch.Generator().manual_seed(5)
    pair = torch.randn(n, n, 128, generator=gen)
    whole = embed_bonds(p, batch, pair)
    # One input channel: each value is one product, so bands of 3 rows (with a tail band) are exact.
    assert torch.equal(embed_bonds(p, batch, pair.clone(), band_rows=3), whole)
    target_feat = torch.randn(n, 447, generator=gen)
    prev = {"pair": torch.randn(n, n, 128, generator=gen), "single": torch.randn(n, 384, generator=gen)}
    kept = ev.evoformer(p, batch, prev, target_feat, permutation=torch.arange(7), num_msa=6, num_pairformer_layers=1)
    own = dict(prev)
    released = ev.evoformer(p, batch, own, target_feat, permutation=torch.arange(7), num_msa=6,
                            num_pairformer_layers=1, release_prev=True)
    assert "pair" not in own and "pair" in prev
    assert torch.equal(released["pair"], kept["pair"]) and torch.equal(released["single"], kept["single"])


