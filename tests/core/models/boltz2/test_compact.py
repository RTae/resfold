"""Tests for compact 1D-index, sparse-bond, and uint8 inference batches in Boltz-2."""

from __future__ import annotations

import numpy as np
import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from benchmarks.run.resfold_benchmark import _extract_model_structure_payload
from benchmarks.run.resfold_e2e import _load_boltz2_input
from src.models.boltz2 import atom_attention as aa
from src.models.boltz2 import compact as cmp
from src.models.boltz2 import diffusion as dm
from src.models.boltz2 import embedders as em
from src.models.boltz2 import heads as hd
from src.models.boltz2 import model
from src.models.boltz2.config import Boltz2Config
from src.runtime.resfold import ResFoldConfig
from tests.core.models.boltz2._parity import check
from tests.helpers.boltz2_batch import SMALL_CONFIG, small_params, tiny_batch, vary_bonds
from tools.port_accuracy import rank, write_samples


def _multi_chain_dense_batch(seed: int = 2) -> dict[str, torch.Tensor]:
    """Build a dense 2-chain Boltz-2 batch: 5 protein tokens (5 atoms each) + 5 nonpolymer tokens (1 atom each) + 2 pad."""
    g = torch.Generator().manual_seed(seed)
    n, prot_n, real, atoms, msa_rows = 10, 5, 30, 32, 6
    base = tiny_batch(tokens=n, atoms_per_token=5, msa_rows=msa_rows, seed=seed)

    tok_of_atom = torch.cat([
        torch.arange(prot_n).repeat_interleave(5),
        torch.arange(prot_n, n),
    ])
    atom_to_token = torch.zeros(1, atoms, n, dtype=torch.long)
    atom_to_token[0, torch.arange(real), tok_of_atom] = 1
    atom_mask = torch.zeros(1, atoms, dtype=torch.float32)
    atom_mask[0, :real] = 1.0
    rep = torch.zeros(1, n, atoms, dtype=torch.long)
    rep_indices = torch.cat([torch.arange(prot_n) * 5 + 1, torch.arange(prot_n * 5, real)])
    rep[0, torch.arange(n), rep_indices] = 1

    first = torch.cat([torch.arange(prot_n) * 5, torch.arange(prot_n * 5, real)])
    second = torch.cat([torch.arange(prot_n) * 5 + 1, torch.arange(prot_n * 5, real)])
    third = torch.cat([torch.arange(prot_n) * 5 + 2, torch.arange(prot_n * 5, real)])

    chain = (torch.arange(n) >= prot_n).long()
    mol_type = torch.where(chain == 1, torch.tensor(hd.NONPOLYMER), torch.tensor(hd.PROTEIN))

    feats = dict(base)
    feats.update({
        "asym_id": chain[None],
        "entity_id": chain[None],
        "residue_index": torch.cat([torch.arange(prot_n), torch.arange(n - prot_n)])[None],
        "mol_type": mol_type[None],
        "ref_pos": torch.randn(1, atoms, 3, generator=g) * atom_mask[..., None],
        "ref_charge": torch.zeros(1, atoms),
        "ref_element": F.one_hot(torch.randint(1, 10, (1, atoms), generator=g), 128) * atom_mask[..., None].long(),
        "ref_atom_name_chars": F.one_hot(torch.randint(0, 64, (1, atoms, 4), generator=g), 64),
        "ref_space_uid": torch.cat([tok_of_atom, torch.full((atoms - real,), n)])[None],
        "atom_pad_mask": atom_mask,
        "atom_to_token": atom_to_token,
        "token_to_rep_atom": rep,
        "frames_idx": torch.stack([first, second, third], dim=-1)[None, None],
        "msa": torch.randint(0, 22, (1, msa_rows, n), generator=g, dtype=torch.long),
        "msa_paired": torch.randint(0, 2, (1, msa_rows, n), generator=g, dtype=torch.long),
        "msa_mask": torch.ones(1, msa_rows, n, dtype=torch.long),
        # Dead training/unused keys emitted by native Boltz2Featurizer
        "disto_target": torch.zeros(1, n, n, 1, 64),
        "r_set_to_rep_atom": rep.clone(),
        "token_to_center_atom": rep.clone(),
    })
    return vary_bonds(feats, seed=seed + 1)


@pytest.fixture(scope="module")
def small():
    return small_params()


def test_compact_boltz2_feats_conversion_and_edge_cases():
    dense = _multi_chain_dense_batch()
    compact = cmp.compact_boltz2_feats(dense)

    for removed in (
        "disto_target",
        "r_set_to_rep_atom",
        "token_to_center_atom",
        "atom_to_token",
        "token_to_rep_atom",
        "contact_conditioning",
        "contact_threshold",
        "token_bonds",
        "type_bonds",
    ):
        assert removed not in compact

    assert compact["atom_to_token_idx"].dtype == torch.int32
    assert tuple(compact["atom_to_token_idx"].shape) == (1, 32)
    assert (compact["atom_to_token_idx"][0, 30:] == -1).all()
    assert (compact["atom_to_token_idx"][0, :30] == dense["atom_to_token"][0, :30].argmax(-1)).all()

    assert compact["token_to_rep_atom_idx"].dtype == torch.int32
    assert (compact["token_to_rep_atom_idx"][0] == dense["token_to_rep_atom"][0].argmax(-1)).all()

    assert compact["contact_unspecified"].dtype == torch.bool
    assert bool(compact["contact_unspecified"].all())

    assert compact["token_bond_edges"].dtype == torch.int32
    assert compact["token_bond_edges"].ndim == 3 and compact["token_bond_edges"].shape[0] == 1
    assert compact["token_bond_edges"].shape[2] == 3

    for key in ("ref_element", "ref_atom_name_chars", "msa", "msa_mask", "msa_paired"):
        assert compact[key].dtype == torch.uint8

    # Edge case: non-zero type_bonds where token_bonds == 0 must NOT drop dense bonds.
    weird = _multi_chain_dense_batch()
    weird["token_bonds"] = torch.zeros_like(weird["token_bonds"])
    weird["type_bonds"] = weird["type_bonds"].clone()
    weird["type_bonds"][0, 0, 1] = 2
    kept = cmp.compact_boltz2_feats(weird)
    assert "token_bonds" in kept and "type_bonds" in kept and "token_bond_edges" not in kept


def test_compact_helpers_and_embedders_match_dense_exactly(small):
    dense = _multi_chain_dense_batch()
    compact = cmp.compact_boltz2_feats(dense)

    g = torch.Generator().manual_seed(11)
    n = int(dense["token_pad_mask"].shape[1])
    atoms = int(dense["atom_pad_mask"].shape[1])

    # gather_tokens_to_atoms & padding values strictly +0.0 (even with NaN in unused positions if valid mask is false)
    x_tok = torch.randn(2, n, 17, generator=g)
    got_g = cmp.gather_tokens_to_atoms(compact, x_tok, multiplicity=2)
    want_g = torch.bmm(dense["atom_to_token"].float().repeat_interleave(2, 0), x_tok)
    assert torch.equal(got_g, want_g)
    assert (got_g[:, 30:, :] == 0).all() and not torch.signbit(got_g[:, 30:, :]).any()

    # gather_rep_atoms
    x_pred = torch.randn(1, atoms, 3, generator=g)
    assert torch.equal(cmp.gather_rep_atoms(compact, x_pred), cmp.gather_rep_atoms(dense, x_pred))

    # token_bonds & contact_conditioning (full & sliced)
    root = small.scope("")
    cc = root.child("contact_conditioning")
    for rows in (None, slice(2, 7)):
        assert torch.equal(em.token_bonds(root, compact, rows=rows), em.token_bonds(root, dense, rows=rows))
        assert torch.equal(
            em.contact_conditioning(cc, compact, rows=rows),
            em.contact_conditioning(cc, dense, rows=rows),
        )

    # PairInit rows and whole
    s_inputs = torch.randn(1, n, Boltz2Config().token_s, generator=g)
    init_c = em.PairInit(small, s_inputs, compact)
    init_d = em.PairInit(small, s_inputs, dense)
    assert torch.equal(init_c.rows(slice(0, 4)), init_d.rows(slice(0, 4)))
    assert torch.equal(init_c.whole(4), init_d.whole(4))

    # msa_embedding with uint8 msa / msa_mask / msa_paired
    msa_p = small.scope("msa_module")
    indices = torch.tensor([0, 2, 4, 5])
    m_c, mask_c = em.msa_embedding(msa_p, s_inputs, compact, indices)
    m_d, mask_d = em.msa_embedding(msa_p, s_inputs, dense, indices)
    assert torch.equal(m_c, m_d)
    assert torch.equal(mask_c.float(), mask_d.float())

    # heads.frame_mask on multi-chain polymer + nonpolymer batch
    coords = torch.randn(2, atoms, 3, generator=g) * 5.0
    assert torch.equal(
        hd.frame_mask(coords, compact, multiplicity=2),
        hd.frame_mask(coords, dense, multiplicity=2),
    )

    # atom_encoder with structure_prediction=True
    s_trunk = torch.randn(1, n, Boltz2Config().token_s, generator=g)
    z = torch.randn(1, n, n, Boltz2Config().token_z, generator=g)
    enc_p = small.scope("diffusion_conditioning.atom_encoder")
    enc_c = aa.atom_encoder(enc_p, compact, s_trunk=s_trunk, z=z, structure_prediction=True)
    enc_d = aa.atom_encoder(enc_p, dense, s_trunk=s_trunk, z=z, structure_prediction=True)
    assert torch.equal(enc_c.q, enc_d.q)
    assert torch.equal(enc_c.c, enc_d.c)
    assert torch.equal(enc_c.p, enc_d.p)


def test_compact_atom_attention_centroids_and_folds_match_dense(small):
    dense = _multi_chain_dense_batch(seed=5)
    compact = cmp.compact_boltz2_feats(dense)

    g = torch.Generator().manual_seed(17)
    n = int(dense["token_pad_mask"].shape[1])
    atoms = int(dense["atom_pad_mask"].shape[1])
    s_trunk = torch.randn(1, n, Boltz2Config().token_s, generator=g)
    z = torch.randn(1, n, n, Boltz2Config().token_z, generator=g)
    cond_p = small.scope("diffusion_conditioning")
    score = small.scope("structure_module.score_model")

    enc_c = aa.atom_encoder(cond_p.child("atom_encoder"), compact, s_trunk=s_trunk, z=z,
                            structure_prediction=True)
    enc_d = aa.atom_encoder(cond_p.child("atom_encoder"), dense, s_trunk=s_trunk, z=z,
                            structure_prediction=True)
    bias = dm._projected(cond_p.child("atom_enc_proj_z"), enc_d.p, Boltz2Config().atom_encoder_depth)
    r = torch.randn(2, atoms, 3, generator=g)
    a_c, q_c, c_c = aa.atom_attention_encoder(score.child("atom_attention_encoder"), compact, enc_c.q, enc_c.c, bias,
                                              enc_c.windows, r=r, multiplicity=2)
    a_d, q_d, c_d = aa.atom_attention_encoder(score.child("atom_attention_encoder"), dense, enc_d.q, enc_d.c, bias,
                                              enc_d.windows, r=r, multiplicity=2)
    assert (a_c - a_d).abs().max().item() <= 1e-5
    assert (q_c - q_d).abs().max().item() <= 1e-5
    assert torch.equal(c_c, c_d)

    dec_c = aa.atom_attention_decoder(score.child("atom_attention_decoder"), a_c, q_c, c_c, bias, compact,
                                      enc_c.windows, multiplicity=2)
    dec_d = aa.atom_attention_decoder(score.child("atom_attention_decoder"), a_d, q_d, c_d, bias, dense,
                                      enc_d.windows, multiplicity=2)
    assert (dec_c - dec_d).abs().max().item() <= 1e-5

    # token_centroids_3d in 2D and 3D
    pos2 = torch.randn(atoms, 3, generator=g)
    cent2_c, val2_c = dm.token_centroids_3d(pos2, compact)
    cent2_d, val2_d = dm.token_centroids_3d(pos2, dense)
    assert torch.equal(val2_c, val2_d)
    assert (cent2_c - cent2_d).abs().max().item() <= 1e-6

    pos3 = torch.randn(2, atoms, 3, generator=g)
    cent3_c, val3_c = dm.token_centroids_3d(pos3, compact)
    cent3_d, val3_d = dm.token_centroids_3d(pos3, dense)
    assert torch.equal(val3_c, val3_d)
    assert (cent3_c - cent3_d).abs().max().item() <= 1e-6

    # Full Boltz-2 fp32 fold
    g_c, g_d = torch.Generator().manual_seed(9), torch.Generator().manual_seed(9)
    out_c = model.fold(
        small, compact, recycling_steps=1, sampling_steps=3, samples=2, config=SMALL_CONFIG,
        msa_indices=model.msa_indices_for_passes(compact, 2, g_c),
        draws=dm.SamplerDraws(generator=g_c),
    )
    out_d = model.fold(
        small, dense, recycling_steps=1, sampling_steps=3, samples=2, config=SMALL_CONFIG,
        msa_indices=model.msa_indices_for_passes(dense, 2, g_d),
        draws=dm.SamplerDraws(generator=g_d),
    )
    for key in ("s", "z", "pdistogram", "plddt", "confidence_score", "pbfactor"):
        diff = (out_c[key] - out_d[key]).abs().max().item()
        assert diff <= 1e-5, f"{key} max_abs={diff}"
    check(
        "compact_fold/sample_atom_coords",
        out_c["sample_atom_coords"],
        out_d["sample_atom_coords"],
        rtol=1e-4,
        per_vector=1e-4,
    )

    # Full Boltz-2 resfold_fold on CPU ResFoldConfig (bfloat16 residual pair)
    cfg = ResFoldConfig(
        residual_pair_format="mxfp8_i4lo",
        packed_cache="u2max-3d-tiered",
        r_cut=25.0,
        band_rows=16,
        trimul_band_rows=16,
        backend="torch",
    )
    rg_c, rg_d = torch.Generator().manual_seed(13), torch.Generator().manual_seed(13)
    res_c = model.resfold_fold(
        small, compact, cfg, config=SMALL_CONFIG, recycling_steps=0, sampling_steps=3, samples=1,
        msa_indices=model.msa_indices_for_passes(compact, 1, rg_c),
        draws=dm.SamplerDraws(generator=rg_c),
    )
    res_d = model.resfold_fold(
        small, dense, cfg, config=SMALL_CONFIG, recycling_steps=0, sampling_steps=3, samples=1,
        msa_indices=model.msa_indices_for_passes(dense, 1, rg_d),
        draws=dm.SamplerDraws(generator=rg_d),
    )
    for key in ("sample_atom_coords", "s", "plddt", "confidence_score"):
        assert res_c[key].isfinite().all()
        check(f"compact_resfold/{key}", res_c[key], res_d[key], rtol=1e-4, per_vector=1e-4)


def test_compact_refusal_and_missing_contact_guards(small):
    compact = cmp.compact_boltz2_feats(_multi_chain_dense_batch())
    compact["contact_pair_index"] = torch.zeros(1, 2, 1, dtype=torch.long)
    with pytest.raises(NotImplementedError, match="constraints"):
        model.check_supported(compact)

    cc = small.scope("contact_conditioning")
    for bad_flag in (None, torch.tensor([False], dtype=torch.bool)):
        feats = dict(compact)
        feats.pop("contact_unspecified", None)
        if bad_flag is not None:
            feats["contact_unspecified"] = bad_flag
        with pytest.raises(KeyError, match="contact_conditioning"):
            em.has_constraints(feats)
        with pytest.raises(KeyError, match="contact_conditioning"):
            em.contact_conditioning(cc, feats)


def test_compact_boltz2_readers_and_rankers(tmp_path):
    dense = _multi_chain_dense_batch(seed=7)
    compact = cmp.compact_boltz2_feats(dense)

    dense_npz = tmp_path / "dense.npz"
    compact_npz = tmp_path / "compact.npz"
    np.savez(dense_npz, **{f"feat/{k}": v.numpy() for k, v in dense.items()})
    np.savez(compact_npz, **{f"feat/{k}": v.numpy() for k, v in compact.items()})

    # _load_boltz2_input compacts dense .npz and reads compact .npz identically
    loaded_d = _load_boltz2_input(dense_npz, torch.device("cpu"))
    loaded_c = _load_boltz2_input(compact_npz, torch.device("cpu"))
    assert set(loaded_d) == set(loaded_c)
    for key in loaded_d:
        assert torch.equal(loaded_d[key], loaded_c[key]), key

    # _extract_model_structure_payload works identically
    n = int(dense["token_pad_mask"].shape[1])
    atoms = int(dense["atom_pad_mask"].shape[1])
    g = torch.Generator().manual_seed(19)
    fake_out = {
        "sample_atom_coords": torch.randn(2, atoms, 3, generator=g),
        "plddt": torch.rand(2, n, generator=g),
        "confidence_score": torch.tensor([0.75, 0.80]),
    }
    pay_d = _extract_model_structure_payload("boltz2", dense, fake_out)
    pay_c = _extract_model_structure_payload("boltz2", compact, fake_out)
    assert np.array_equal(pay_d["xyz"], pay_c["xyz"])
    assert np.array_equal(pay_d["plddt"], pay_c["plddt"])
    assert pay_d["atom_names"] == pay_c["atom_names"]
    assert np.array_equal(pay_d["tok_idx"], pay_c["tok_idx"])

    # write_samples.batch_atoms & rank.rank_boltz2 match between dense and compact .npz
    names_d, tok_d, asym_d = write_samples.batch_atoms("boltz2", dense_npz)
    names_c, tok_c, asym_c = write_samples.batch_atoms("boltz2", compact_npz)
    assert names_d == names_c
    assert np.array_equal(tok_d, tok_c)
    assert np.array_equal(asym_d, asym_c)

    outputs_npz = tmp_path / "outputs.npz"
    c_plddt = np.array([0.7, 0.8], dtype=np.float32)
    iptm = np.array([0.4, 0.6], dtype=np.float32)
    ptm = np.array([0.5, 0.7], dtype=np.float32)
    np.savez(
        outputs_npz,
        complex_plddt=c_plddt,
        iptm=iptm,
        ptm=ptm,
        confidence_score=rank.boltz2_score(c_plddt, iptm, ptm).astype(np.float32),
        plddt=fake_out["plddt"].numpy(),
    )
    rec_d = rank.rank_boltz2(outputs_npz, dense_npz, tmp_path / "rank_d.json")
    rec_c = rank.rank_boltz2(outputs_npz, compact_npz, tmp_path / "rank_c.json")
    assert rec_d["samples"] == rec_c["samples"]
    assert np.array_equal(rank.read_ranking(tmp_path / "rank_d.json")[1],
                          rank.read_ranking(tmp_path / "rank_c.json")[1])
