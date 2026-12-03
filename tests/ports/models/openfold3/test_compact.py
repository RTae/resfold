"""Tests for compact zero-template, sparse token_bonds, and uint8 msa_index batches in OpenFold3."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from src.models.openfold3 import model, trunk
from src.runtime.policy import FastPolicy
from src.runtime.resfold import ResFoldConfig
from tests.ports.models.openfold3.synthetic import fold_batch, reduced_params
from tools.parity.openfold3 import batch as parity_batch
from tools.parity.openfold3 import target_batch as of3_target_batch


def _dense_and_compact_batches(seed: int = 4) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor]]:
    n_tok, n_msa, n_templ = 12, 9, 2
    g = torch.Generator().manual_seed(seed)
    dense = fold_batch(n_tok, n_msa=n_msa, n_templ=n_templ, seed=seed, varied=False)

    # Two chains so asym masking runs across chains
    chain = (torch.arange(n_tok) >= 6).int()
    dense["asym_id"] = chain + 1
    dense["entity_id"] = chain + 1
    dense["residue_index"] = torch.arange(n_tok).int() - chain * 6 + 1

    # Non-zero symmetric sparse token bonds
    bonds = torch.zeros(n_tok, n_tok, dtype=torch.int32)
    for u, v in ((0, 3), (3, 0), (2, 7), (7, 2), (8, 10), (10, 8)):
        bonds[u, v] = 1
    dense["token_bonds"] = bonds

    # Valid non-zero template_restype (all GAP=31), with zero masks & zero distogram/unit_vector (--use-templates false)
    gap_restype = torch.nn.functional.one_hot(torch.full((n_templ, n_tok), 31, dtype=torch.long), 32).float()
    dense["template_restype"] = gap_restype
    dense["template_distogram"] = torch.zeros(n_templ, n_tok, n_tok, 39, dtype=torch.float32)
    dense["template_unit_vector"] = torch.zeros(n_templ, n_tok, n_tok, 3, dtype=torch.float32)

    # First MSA row matches restype for check_query_rows & target_batch.batch_facts; varied deletions & remaining rows
    msa_idx = torch.randint(0, 32, (n_msa, n_tok), generator=g, dtype=torch.long)
    msa_idx[0] = dense["restype"].argmax(-1)
    dense["msa"] = torch.nn.functional.one_hot(msa_idx, 32).int()
    dense["has_deletion"] = (torch.rand(n_msa, n_tok, generator=g) < 0.25).float()
    dense["deletion_value"] = torch.rand(n_msa, n_tok, generator=g) * dense["has_deletion"]

    compact = dict(dense)
    compact.pop("template_distogram")
    compact.pop("template_unit_vector")
    compact.pop("token_bonds")
    compact.pop("msa")
    nz = bonds.nonzero(as_tuple=False)
    compact["template_pair_zero"] = torch.tensor(True, dtype=torch.bool)
    compact["token_bond_edges"] = nz.to(torch.int32)
    compact["token_bond_values"] = bonds[nz[:, 0], nz[:, 1]].float()
    compact["msa_index"] = msa_idx.to(torch.uint8)
    return dense, compact


@pytest.fixture(scope="module")
def params():
    return reduced_params(blocks=2)


def test_openfold3_unbatch_handles_compact_shapes():
    _, compact = _dense_and_compact_batches()
    collated = {k: v.unsqueeze(0) for k, v in compact.items()}
    collated["empty_edges"] = torch.zeros((1, 0, 2), dtype=torch.int32)
    collated["empty_vals"] = torch.zeros((1, 0), dtype=torch.float32)
    unbatched = trunk.unbatch(collated)

    assert unbatched["template_pair_zero"].shape == () and bool(unbatched["template_pair_zero"].item())
    assert unbatched["token_bond_edges"].shape == compact["token_bond_edges"].shape
    assert unbatched["token_bond_values"].shape == compact["token_bond_values"].shape
    assert unbatched["msa_index"].shape == compact["msa_index"].shape
    assert unbatched["empty_edges"].shape == (0, 2)
    assert unbatched["empty_vals"].shape == (0,)


def test_compact_openfold3_ops_and_folds_are_bit_identical(params):
    dense, compact = _dense_and_compact_batches(seed=6)
    g = torch.Generator().manual_seed(21)
    n = int(dense["token_mask"].shape[0])
    s_input = torch.randn(n, 449, generator=g)
    z = torch.randn(n, n, 128, generator=g)
    pair_mask = dense["token_mask"][:, None] * dense["token_mask"][None, :]

    # token_pair_rows (full and banded) with token_bond_values, without token_bond_values (default 1), and empty edges
    fn_d = trunk.token_pair_rows(params, s_input, dense)
    fn_c = trunk.token_pair_rows(params, s_input, compact)
    no_val = {k: v for k, v in compact.items() if k != "token_bond_values"}
    fn_no_val = trunk.token_pair_rows(params, s_input, no_val)
    for rows in (slice(None), slice(3, 9)):
        assert torch.equal(fn_c(rows), fn_d(rows))
        assert torch.equal(fn_no_val(rows), fn_d(rows))

    empty_c = dict(compact)
    empty_c["token_bond_edges"] = torch.zeros((0, 2), dtype=torch.int32)
    empty_c["token_bond_values"] = torch.zeros((0,), dtype=torch.float32)
    empty_d = dict(dense)
    empty_d["token_bonds"] = torch.zeros_like(dense["token_bonds"])
    assert torch.equal(
        trunk.token_pair_rows(params, s_input, empty_c)(slice(None)),
        trunk.token_pair_rows(params, s_input, empty_d)(slice(None)),
    )

    # template_pair_features (full and banded) & template_embedding
    for rows in (None, slice(2, 8)):
        assert torch.equal(
            trunk.template_pair_features(params, compact, 0, rows=rows),
            trunk.template_pair_features(params, dense, 0, rows=rows),
        )
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)
    assert torch.equal(
        trunk.template_embedding(params, compact, z, pair_mask, policy=policy),
        trunk.template_embedding(params, dense, z, pair_mask, policy=policy),
    )

    # msa_embedding
    rows = trunk.msa_rows(compact["msa_mask"], 4, trunk.Draws(generator=torch.Generator().manual_seed(3)))
    m_c, mm_c = trunk.msa_embedding(params, compact, s_input, rows)
    m_d, mm_d = trunk.msa_embedding(params, dense, s_input, rows)
    assert torch.equal(m_c, m_d)
    assert torch.equal(mm_c, mm_d)

    # Full openfold3.model.fold (0-ULP bit-identical)
    fold_c = model.fold(
        params, compact, policy=policy, num_recycles=1, num_samples=1, steps=3,
        draws=trunk.Draws(generator=torch.Generator().manual_seed(42)), heads=True,
    )
    fold_d = model.fold(
        params, dense, policy=policy, num_recycles=1, num_samples=1, steps=3,
        draws=trunk.Draws(generator=torch.Generator().manual_seed(42)), heads=True,
    )
    for key in ("si_trunk", "zij_trunk", "atom_positions_predicted", "plddt_logits", "distogram_logits",
                "experimentally_resolved_logits", "pae_logits", "pde_logits"):
        assert torch.equal(fold_c[key], fold_d[key]), f"fold[{key}] differed"

    # Full openfold3.model.resfold_fold on CPU ResFoldConfig (0-ULP bit-identical)
    cfg = ResFoldConfig(
        residual_pair_format="mxfp8_i4lo",
        packed_cache="u2max-3d-tiered",
        r_cut=25.0,
        band_rows=16,
        trimul_band_rows=16,
        backend="torch",
    )
    res_c = model.resfold_fold(
        params, compact, cfg, num_recycles=0, num_samples=1, steps=3,
        draws=trunk.Draws(generator=torch.Generator().manual_seed(9)), heads=True,
    )
    res_d = model.resfold_fold(
        params, dense, cfg, num_recycles=0, num_samples=1, steps=3,
        draws=trunk.Draws(generator=torch.Generator().manual_seed(9)), heads=True,
    )
    for key in ("si_trunk", "atom_positions_predicted", "plddt_logits", "distogram_logits",
                "experimentally_resolved_logits", "pae_logits", "pde_logits"):
        assert res_c[key].isfinite().all()
        assert torch.equal(res_c[key], res_d[key]), f"resfold_fold[{key}] differed"


def test_template_pair_features_missing_requires_flag(params):
    _, compact = _dense_and_compact_batches()
    for bad_flag in (None, torch.tensor(False, dtype=torch.bool)):
        bad = dict(compact)
        bad.pop("template_pair_zero", None)
        if bad_flag is not None:
            bad["template_pair_zero"] = bad_flag
        with pytest.raises(KeyError, match="template_distogram"):
            trunk.template_pair_features(params, bad, 0)


def test_openfold3_parity_checks_accept_msa_index():
    dense, compact = _dense_and_compact_batches()
    dense_arr = {k: v[None].numpy() for k, v in dense.items()}
    compact_arr = {k: v[None].numpy() for k, v in compact.items()}

    parity_batch.check_query_rows("synth_dense", dense_arr)
    parity_batch.check_query_rows("synth_compact", compact_arr)

    assert of3_target_batch.batch_facts(compact_arr, 31) == of3_target_batch.batch_facts(dense_arr, 31)

    broken = dict(compact_arr)
    broken["msa_index"] = broken["msa_index"].copy()
    broken["msa_index"][0, 0, 0] = np.uint8((int(broken["msa_index"][0, 0, 0]) + 1) % 20)
    with pytest.raises(RuntimeError, match="first MSA row differs"):
        parity_batch.check_query_rows("synth_broken", broken)


def _openfold_collate(sample: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Mirror openfold_batch_collator's pad_sequence + squeeze(-1) (data_module.py:717-720)."""
    return {
        k: torch.nn.utils.rnn.pad_sequence([v], batch_first=True, padding_value=0).squeeze(-1)
        for k, v in sample.items()
    }


def test_compact_openfold3_survives_native_pad_sequence_collator(params):
    dense, compact = _dense_and_compact_batches(seed=11)
    n_tok = int(dense["token_mask"].shape[0])
    s_input = torch.randn(n_tok, 449, generator=torch.Generator().manual_seed(29))

    for bond_pairs in ((), ((1, 4),), ((0, 3), (2, 7), (8, 10))):
        d_case = dict(dense)
        bonds = torch.zeros(n_tok, n_tok, dtype=torch.int32)
        for u, v in bond_pairs:
            bonds[u, v] = 1
            bonds[v, u] = 1
        # Include an asymmetric single directed bond when len == 1 to hit E == 1 directly.
        if len(bond_pairs) == 1:
            bonds.zero_()
            bonds[bond_pairs[0][0], bond_pairs[0][1]] = 2
        d_case["token_bonds"] = bonds

        c_case = dict(compact)
        # Native OpenFold3 emits 1-D [n_rows_paired] for num_paired_seqs (batch.py:233).
        c_case["num_paired_seqs"] = torch.tensor([0], dtype=torch.int32)
        nz = bonds.nonzero(as_tuple=False)
        c_case["template_pair_zero"] = torch.tensor([True], dtype=torch.bool)
        c_case["token_bond_edges"] = nz.to(torch.int32)
        c_case["token_bond_values"] = (
            bonds[nz[:, 0], nz[:, 1]].float() if nz.numel() > 0 else torch.zeros((0,), dtype=torch.float32)
        )

        collated = _openfold_collate(c_case)
        unbatched = trunk.unbatch(collated)

        assert unbatched["template_pair_zero"].shape == ()
        assert bool(unbatched["template_pair_zero"].item()) is True
        assert unbatched["token_bond_edges"].shape == (nz.shape[0], 2)
        assert torch.equal(
            trunk.token_pair_rows(params, s_input, unbatched)(slice(None)),
            trunk.token_pair_rows(params, s_input, d_case)(slice(None)),
        )
        assert torch.equal(
            trunk.template_pair_features(params, unbatched, 0),
            trunk.template_pair_features(params, d_case, 0),
        )

