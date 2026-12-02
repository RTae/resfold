"""Features and atom cross-attention against official AlphaFold 3.

Reference tests read the ``.npz`` files of ``tools/parity/af3/features.py``: four batches
built by the official featurisation pipeline, and the official outputs for them. ``protein`` and
``complex`` are padded to buckets of 48 and 56 tokens. ``short`` pads 37 tokens to 39, a count that
is not a multiple of 4, and holds 79 real atoms, fewer than one 128-key window. ``nopad`` has no
token padding. They need ``STREAMFOLD_AF3_WEIGHTS`` and ``STREAMFOLD_AF3_REFERENCE_DIR``. The other
tests use random weights and a synthetic layout, and need neither.

Float32 outputs pass two criteria. The maximum absolute difference stays below ``1e-4`` times the
maximum absolute official output. Per vector, the vector being the last axis at one position,
``||port_v - ref_v||_inf / ||ref_v||_inf`` stays below ``1e-4`` for one module and ``1e-3`` for the
chained encoder and decoder, and a zero official vector must be zero in the port. Masked atoms and
padded tokens give such zero vectors. The BF16 case has its own limit, stated at ``BF16_LIMIT``.

Run with ``-s`` to print the maximum absolute difference and the output scale of every reference case.
"""

import dataclasses
import math
import sys

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.kernels import primitives
from src.models.af3 import ParamScope, random_official_params
from src.models.af3.atom_attention import (
    AtomCrossAttEncoderOutput,
    atom_cross_att_decoder,
    atom_cross_att_encoder,
    create_target_feat_embedding,
    per_atom_conditioning,
)
from src.models.af3.buckets import pad_inputs
from src.models.af3.features import (
    MSA,
    AtomCrossAtt,
    GatherInfo,
    atom_cross_att_gathers,
    batch_from_arrays,
    contact_matrix,
    create_msa_feat,
    create_relative_encoding,
    create_target_feat,
    embed_bonds,
    embed_msa,
    embed_relative_encoding,
    gumbel_argsort_sample_idx,
    pack_atom_gathers,
    padded_num_atoms,
    shuffle_msa,
    shuffle_msa_logits,
    truncate_msa_batch,
)

REFERENCE_GROUP = "features"

KINDS = ("complex", "short")  # the reference files also hold "protein" and "nopad"
RTOL = 1e-4  # relative to the output's maximum absolute value, and the per-vector limit of one module
HEAD_LIMIT = 1e-3  # per-vector limit of the chained encoder and decoder, six transformer blocks
DIFFUSER = "diffuser"
EVOFORMER = "diffuser/evoformer"
HEAD = "diffuser/~/diffusion_head"
SIGMA_DATA = 16.0


def per_vector_error(got, want, select=None):
    """``max_v ||got_v - want_v||_inf / ||want_v||_inf`` over the last-axis vectors ``select`` picks.

    A zero official vector counts as exact only when the port gives zero too.
    """
    diff = (got.double() - want.double()).abs().amax(-1)
    norm = want.double().abs().amax(-1)
    if select is not None:
        diff, norm = diff[select], norm[select]
    rel = torch.where(norm > 0, diff / norm.clamp_min(1e-300), torch.where(diff > 0, torch.inf, 0.0))
    return rel.max().item() if rel.numel() else 0.0


def check(case, got, want, rtol=RTOL, per_vector=RTOL):
    want = torch.as_tensor(np.asarray(want))
    got = got.detach().cpu()
    assert tuple(got.shape) == tuple(want.shape), f"{case}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    if want.dtype == torch.bool or not want.is_floating_point():
        assert torch.equal(got.to(want.dtype), want), f"{case}: not identical"
        print(f"PARITY {case} max_abs_diff=0 scale=exact")
        return
    diff = (got.double() - want.double()).abs().max().item()
    scale = want.double().abs().max().item()
    rel = per_vector_error(got, want)
    print(f"PARITY {case} per_vector_rel={rel:.3e} max_abs_diff={diff:.3e} scale={scale:.4g} "
          f"rel={diff / max(scale, 1e-30):.2e}")
    assert diff <= rtol * scale, f"{case}: max abs diff {diff:.3e} above {rtol} x scale {scale:.4g}"
    assert rel <= per_vector, f"{case}: per-vector relative error {rel:.3e} above {per_vector}"


def _load(reference_dir, name):
    path = reference_dir / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"missing reference {path}")
    return np.load(path)


@pytest.fixture(scope="module")
def params32(official_params):
    return official_params.to(dtype=torch.float32)


@pytest.fixture(scope="module", params=KINDS)
def kind(request):
    return request.param


@pytest.fixture(scope="module")
def ref_batch(reference_dir, kind):
    arrays = _load(reference_dir, f"{kind}_batch")
    return kind, arrays, batch_from_arrays(arrays)


# ------------------------------------------------------------------ reference: features


def test_relative_encoding_matches_official(params32, reference_dir, ref_batch):
    kind, _, batch = ref_batch
    ref = _load(reference_dir, f"{kind}_relative_encoding")
    rel = create_relative_encoding(batch)
    check(f"{kind}/relative_encoding/rel_feat", rel, ref["out_rel_feat"])
    n = rel.shape[0]
    pair = embed_relative_encoding(ParamScope(params32, EVOFORMER), batch, torch.zeros(n, n, 128))
    check(f"{kind}/relative_encoding/position_activations", pair, ref["out_pair"])


def test_target_feat_matches_official(reference_dir, ref_batch):
    kind, _, batch = ref_batch
    ref = _load(reference_dir, f"{kind}_target_feat")
    check(f"{kind}/target_feat", create_target_feat(batch), ref["out_target_feat"])
    check(f"{kind}/target_feat_with_atoms", create_target_feat(batch, append_per_atom_features=True),
          ref["out_target_feat_atoms"])


def test_bond_contact_matches_official(params32, reference_dir, ref_batch):
    kind, _, batch = ref_batch
    ref = _load(reference_dir, f"{kind}_bonds")
    contact = contact_matrix(batch)
    check(f"{kind}/bonds/contact", contact, ref["out_contact"])
    n = contact.shape[0]
    pair = embed_bonds(ParamScope(params32, EVOFORMER), batch, torch.zeros(n, n, 128))
    check(f"{kind}/bonds/bond_embedding", pair, ref["out_pair"])
    if kind == "complex":
        assert contact.sum() > 0 and contact[0, 0] == 0


def test_msa_features_with_the_official_permutation(params32, reference_dir, ref_batch):
    kind, _, batch = ref_batch
    ref = _load(reference_dir, f"{kind}_msa")
    msa = MSA.from_batch(batch)
    # The two (16384, num_tokens) arrays keep the int8 of the official batch.
    assert msa.rows.dtype == torch.int8 and msa.deletion_matrix.dtype == torch.int8
    logits = shuffle_msa_logits(msa.mask)
    check(f"{kind}/msa/logits", logits, ref["out_logits"])
    perm = torch.from_numpy(ref["out_perm"].astype(np.int64))
    truncated = truncate_msa_batch(shuffle_msa(msa, perm), 1024)
    check(f"{kind}/msa/msa_feat", create_msa_feat(truncated), ref["out_msa_feat"])
    target_feat = torch.from_numpy(ref["in_target_feat"])
    act, mask = embed_msa(ParamScope(params32, EVOFORMER), msa, target_feat, permutation=perm)
    check(f"{kind}/msa/msa_mask", mask, ref["out_msa_mask"])
    check(f"{kind}/msa/msa_activations", act, ref["out_msa_act"])

    # The same Gumbel noise gives the same order of the non-empty rows. Empty rows can tie near -1e6,
    # and their order does not matter: they are all identical.
    ours = gumbel_argsort_sample_idx(logits, torch.from_numpy(ref["out_gumbel"]))
    num_rows = int(msa.mask.any(-1).sum())
    assert torch.equal(ours[:num_rows], perm[:num_rows])
    from_noise = create_msa_feat(truncate_msa_batch(shuffle_msa(msa, ours), 1024))
    check(f"{kind}/msa/msa_feat_from_gumbel_noise", from_noise, ref["out_msa_feat"])


def test_atom_gathers_match_the_official_pipeline(ref_batch):
    kind, arrays, batch = ref_batch
    num_tokens = int(arrays["padded_num_tokens"])
    num_atoms = int(arrays["padded_num_atoms"])
    assert padded_num_atoms(num_tokens) == num_atoms
    layout = arrays["layout_chain_id"], arrays["layout_res_id"], arrays["layout_atom_name"]
    ours = atom_cross_att_gathers(*layout, num_tokens=num_tokens, num_atoms=num_atoms)
    official = AtomCrossAtt.from_batch(batch)
    for name in AtomCrossAtt.__dataclass_fields__:
        a, b = getattr(ours, name), getattr(official, name)
        assert a.input_shape == b.input_shape, name
        check(f"{kind}/gathers/{name}/idxs", a.gather_idxs, b.gather_idxs.numpy())
        check(f"{kind}/gathers/{name}/mask", a.gather_mask, b.gather_mask.numpy())


# ------------------------------------------------------------------ reference: atom attention


def _enc_fields(ref, prefix="out_"):
    return {k: ref[f"{prefix}{k}"] for k in AtomCrossAttEncoderOutput.__dataclass_fields__}


def _check_enc(case, enc, ref):
    for field, want in _enc_fields(ref).items():
        check(f"{case}/{field}", getattr(enc, field), want)


def test_evoformer_conditioning_encoder_matches_official(params32, reference_dir, ref_batch):
    kind, _, batch = ref_batch
    ref = _load(reference_dir, f"{kind}_evoformer_conditioning")
    p = ParamScope(params32, DIFFUSER)
    enc = atom_cross_att_encoder(p, batch, "evoformer_conditioning")
    assert enc.token_act.shape[-1] == 384
    _check_enc(f"{kind}/evoformer_conditioning", enc, ref)
    target_feat = create_target_feat_embedding(p, batch)
    assert target_feat.shape[-1] == 447
    check(f"{kind}/evoformer_conditioning/target_feat_447", target_feat, ref["out_target_feat"])


def test_diffusion_encoder_matches_official(params32, reference_dir, ref_batch):
    kind, _, batch = ref_batch
    ref = _load(reference_dir, f"{kind}_diffusion_encoder")
    # diffusion_head.py:235-236, the input scaling of the noisy positions.
    positions = torch.from_numpy(ref["in_positions_noisy"])
    noise_level = float(ref["in_noise_level"])
    act = positions * batch["pred_dense_atom_mask"][..., None] / math.sqrt(noise_level**2 + SIGMA_DATA**2)
    check(f"{kind}/diffusion_encoder/token_atoms_act", act, ref["out_token_atoms_act"])
    enc = atom_cross_att_encoder(
        ParamScope(params32, HEAD), batch, "diffusion",
        token_atoms_act=torch.from_numpy(ref["out_token_atoms_act"]),
        trunk_single_cond=torch.from_numpy(ref["in_trunk_single"]),
        trunk_pair_cond=torch.from_numpy(ref["in_trunk_pair_cond"]))
    assert enc.token_act.shape[-1] == 768
    _check_enc(f"{kind}/diffusion_encoder", enc, ref)


def test_diffusion_decoder_matches_official(params32, reference_dir, ref_batch):
    kind, _, batch = ref_batch
    ref = _load(reference_dir, f"{kind}_diffusion_decoder")
    p = ParamScope(params32, HEAD)
    token_act = torch.from_numpy(ref["in_token_act"])
    fields = _enc_fields(ref, "in_enc_")
    enc = AtomCrossAttEncoderOutput(**{k: torch.from_numpy(v) for k, v in fields.items()})
    update = atom_cross_att_decoder(p, token_act, enc, batch, "diffusion")
    check(f"{kind}/diffusion_decoder/position_update", update, ref["out_position_update"])

    # Chained: our own encoder output feeds the decoder.
    enc_ref = _load(reference_dir, f"{kind}_diffusion_encoder")
    ours = atom_cross_att_encoder(
        p, batch, "diffusion", token_atoms_act=torch.from_numpy(enc_ref["out_token_atoms_act"]),
        trunk_single_cond=torch.from_numpy(enc_ref["in_trunk_single"]),
        trunk_pair_cond=torch.from_numpy(enc_ref["in_trunk_pair_cond"]))
    chained = atom_cross_att_decoder(p, token_act, ours, batch, "diffusion")
    check(f"{kind}/diffusion_decoder/position_update_chained", chained, ref["out_position_update"],
          per_vector=HEAD_LIMIT)


# ------------------------------------------------------------------ reference: BF16 policy

# BF16 keeps 8 significant bits, so one unit in the last place is at most 2**-7 of a value. The
# official model and the port each round a Linear output to BF16 and then round its sum with the
# pair or MSA term. Each rounding can land one unit apart, so two units at the vector's largest
# magnitude bound the difference. The 447 target channels round once, from float32.
BF16_LIMIT = 2.0**-6


def check_bf16(case, got, want, valid):
    """Per-vector BF16 check over the vectors ``valid`` picks, and a scale check over the rest."""
    want = torch.as_tensor(np.asarray(want))
    assert got.dtype == torch.bfloat16, f"{case}: dtype {got.dtype}"
    assert tuple(got.shape) == tuple(want.shape), f"{case}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    got = got.float()
    rel = per_vector_error(got, want, valid)
    diff = (got.double() - want.double()).abs()
    scale = want.abs().max().item()
    padded = diff.amax(-1)[~valid]
    padded_diff = padded.max().item() if padded.numel() else 0.0
    identical = (got == want).double().mean().item()
    print(f"PARITY {case} per_vector_rel={rel:.3e} limit={BF16_LIMIT:.3e} max_abs_diff={diff.max().item():.3e} "
          f"scale={scale:.4g} padded_max_abs_diff={padded_diff:.3e} identical={identical:.4%}")
    assert rel <= BF16_LIMIT, f"{case}: per-vector relative error {rel:.3e} above {BF16_LIMIT:.3e}"
    assert padded_diff <= BF16_LIMIT * scale, f"{case}: padded max abs diff {padded_diff:.3e} at scale {scale:.4g}"


@pytest.mark.parametrize("bf16_kind", ["short"])
def test_bf16_embeddings_match_official(params32, reference_dir, bf16_kind):
    """``create_target_feat_embedding`` and the ``embed_*`` Linears under official ``bfloat16='all'``.

    The port runs the target embedding with ``dtype=torch.bfloat16`` and the embeddings on a BF16
    pair, as ``Evoformer.__call__`` does. The MSA embedding takes the official BF16 target features,
    so each check covers one function. Each embedding is checked against the compiled official run,
    where XLA may keep a Linear output in float32 up to the sum, and against the op-by-op run
    (``eager_``), where every operation rounds to BF16 as the port does.
    """
    batch = batch_from_arrays(_load(reference_dir, f"{bf16_kind}_batch"))
    ref = _load(reference_dir, f"{bf16_kind}_bf16")
    bf16 = torch.bfloat16
    tokens = batch["seq_mask"].bool()
    pair_valid = tokens[:, None] & tokens[None, :]

    target_feat = create_target_feat_embedding(ParamScope(params32, DIFFUSER), batch, dtype=bf16)
    check_bf16(f"{bf16_kind}/bf16/target_feat_447", target_feat, ref["out_target_feat"], tokens)

    evo = ParamScope(params32, EVOFORMER)
    pair = torch.from_numpy(ref["in_pair"]).to(bf16)
    assert torch.equal(pair.float(), torch.from_numpy(ref["in_pair"]))  # saved exactly
    rel = embed_relative_encoding(evo, batch, pair)
    bonds = embed_bonds(evo, batch, pair)
    perm = torch.from_numpy(ref["out_perm"].astype(np.int64))
    official_target = torch.from_numpy(ref["out_target_feat"]).to(bf16)
    act, mask = embed_msa(evo, MSA.from_batch(batch), official_target, permutation=perm)
    assert mask.dtype == bf16 and torch.equal(mask.float(), torch.from_numpy(ref["out_msa_mask"]))
    for run in ("", "eager_"):
        check_bf16(f"{bf16_kind}/bf16/{run}relative_encoding", rel, ref[f"out_{run}relative_encoding"], pair_valid)
        check_bf16(f"{bf16_kind}/bf16/{run}bonds", bonds, ref[f"out_{run}bonds"], pair_valid)
        check_bf16(f"{bf16_kind}/bf16/{run}msa_activations", act, ref[f"out_{run}msa_act"],
                   tokens[None, :].expand(act.shape[0], -1))


# ------------------------------------------------------------------ random weights, synthetic layout


def synthetic_layout(num_residues=16, num_ligand_atoms=8, seed=0):
    """A token-atom layout like ``features.tokenizer`` builds: residue tokens with 5-14 atoms and an
    empty-slot tail, then one token per ligand atom."""
    rng = np.random.default_rng(seed)
    chain, res, name = [], [], []
    for r in range(num_residues):
        count = 5 + r % 10
        chain.append(["A"] * 24)
        res.append([r + 1] * 24)
        name.append([f"X{a}" for a in range(count)] + [""] * (24 - count))
    for a in range(num_ligand_atoms):
        chain.append(["L"] * 24)
        res.append([1] * 24)
        name.append([f"C{a}"] + [""] * 23)
    layout = np.array(chain), np.array(res), np.array(name)
    return layout, rng


def synthetic_batch(num_tokens, seed=0, num_ligand_atoms=8):
    """Features drawn for the real tokens only, then zero-padded to ``num_tokens``."""
    (chain, res, name), rng = synthetic_layout(num_ligand_atoms=num_ligand_atoms, seed=seed)
    real = chain.shape[0]
    num_atoms = padded_num_atoms(num_tokens)
    gathers = atom_cross_att_gathers(chain, res, name, num_tokens=num_tokens, num_atoms=num_atoms)
    mask = name.astype(bool)
    arrays = {
        "ref_pos": rng.standard_normal((real, 24, 3)) * 3 * mask[..., None],
        "ref_mask": mask,
        "ref_element": rng.integers(1, 20, (real, 24)) * mask,
        "ref_charge": rng.standard_normal((real, 24)) * mask,
        "ref_atom_name_chars": rng.integers(0, 64, (real, 24, 4)) * mask[..., None],
        "ref_space_uid": (res + 100 * (chain == "L")) * mask,
        "pred_dense_atom_mask": mask,
        "aatype": rng.integers(0, 20, real),
        "profile": rng.random((real, 31)),
        "deletion_mean": rng.random(real),
    }
    arrays = {k: np.pad(v, [(0, num_tokens - real)] + [(0, 0)] * (v.ndim - 1)) for k, v in arrays.items()}
    batch = batch_from_arrays(arrays)
    batch.update(gathers.as_batch())
    return batch, real, rng


@pytest.fixture(scope="module")
def random_params():
    return random_official_params(seed=3)


# (ligand atoms, tokens) of synthetic_layout's 16 residues: 148 real atoms in 768 padded slots, and 160, a multiple of
# 32, in 1152. With 160 the last kept slot is a real atom, where the padded list's padding tokens would land unmasked.
PACKED_LAYOUTS = [pytest.param(8, 32, id="148-atoms"), pytest.param(20, 48, id="160-atoms")]


@pytest.mark.parametrize("num_ligand_atoms, num_tokens", PACKED_LAYOUTS)
def test_the_packed_gathers_are_the_official_ones_of_the_real_subsets(num_ligand_atoms, num_tokens):
    """The cut equals the official gathers of a flat list of 32 x ceil(A / 32) slots on every entry outside the
    padding tokens, whose entries of queries_to_token_atoms it masks."""
    layout, _ = synthetic_layout(num_ligand_atoms=num_ligand_atoms)
    real_tokens = layout[2].shape[0]
    mask = torch.from_numpy(np.pad(layout[2].astype(bool), [(0, num_tokens - real_tokens), (0, 0)]))
    padded = atom_cross_att_gathers(*layout, num_tokens=num_tokens, num_atoms=padded_num_atoms(num_tokens))
    packed = pack_atom_gathers(padded, mask)
    subsets = math.ceil(int(mask.sum()) / 32)
    official = atom_cross_att_gathers(*layout, num_tokens=num_tokens, num_atoms=32 * subsets)
    assert subsets < padded.token_atoms_to_queries.shape[0]
    for name in AtomCrossAtt.__dataclass_fields__:
        got, want = getattr(packed, name), getattr(official, name)
        assert (got.input_shape, got.shape) == (want.input_shape, want.shape), name
        rows = slice(0, real_tokens) if name == "queries_to_token_atoms" else slice(None)
        assert torch.equal(got.gather_idxs[rows], want.gather_idxs[rows]), name
        assert torch.equal(got.gather_mask[rows], want.gather_mask[rows]), name
    # The padded list sends every slot of a padding token to its last padding slot. The packed list reads none.
    assert padded.queries_to_token_atoms.gather_mask[real_tokens:].all()
    assert not packed.queries_to_token_atoms.gather_mask[real_tokens:].any()


def test_the_cut_of_a_bucket_padded_batch_drops_the_subsets_of_the_bucket():
    """Bucket padding adds tokens and subsets of padding slots only. The cut of the padded batch keeps the subsets and
    the entries of the batch before the bucket padding, and masks the slots of the new tokens."""
    batch, _, _ = synthetic_batch(40)
    grown = batch_from_arrays(pad_inputs({k: v.numpy() for k, v in batch.items()}, 40, 56))
    want = pack_atom_gathers(AtomCrossAtt.from_batch(batch), batch["pred_dense_atom_mask"])
    got = pack_atom_gathers(AtomCrossAtt.from_batch(grown), grown["pred_dense_atom_mask"])
    assert AtomCrossAtt.from_batch(grown).token_atoms_to_queries.shape[0] == 42
    assert got.token_atoms_to_queries.shape[0] == want.token_atoms_to_queries.shape[0] == math.ceil(148 / 32)
    for name in AtomCrossAtt.__dataclass_fields__:
        a, b = getattr(got, name), getattr(want, name)
        rows = slice(0, 40) if name == "queries_to_token_atoms" else slice(None)
        assert torch.equal(a.gather_idxs[rows], b.gather_idxs) and torch.equal(a.gather_mask[rows], b.gather_mask), name
    assert not got.queries_to_token_atoms.gather_mask[40:].any()


def test_the_packed_gathers_refuse_what_the_cut_would_change():
    """Fewer than 128 real atoms, real atoms that do not come first, and a window that reads past them."""
    layout, _ = synthetic_layout(num_residues=6, num_ligand_atoms=4)   # 49 real atoms
    mask = torch.from_numpy(np.pad(layout[2].astype(bool), [(0, 6), (0, 0)]))
    small = atom_cross_att_gathers(*layout, num_tokens=16, num_atoms=padded_num_atoms(16))
    with pytest.raises(ValueError, match="128 real atoms or more, one window of keys, and the batch holds 49"):
        pack_atom_gathers(small, mask)
    batch, _, _ = synthetic_batch(32)
    gathers, mask = AtomCrossAtt.from_batch(batch), batch["pred_dense_atom_mask"]
    t2q, q2k = gathers.token_atoms_to_queries, gathers.queries_to_keys
    first_padding = dataclasses.replace(gathers, token_atoms_to_queries=GatherInfo(
        t2q.gather_idxs.roll(1, 0), t2q.gather_mask.roll(1, 0), t2q.input_shape))
    with pytest.raises(ValueError, match="do not form the head of the flat atom list"):
        pack_atom_gathers(first_padding, mask)
    idxs = q2k.gather_idxs.clone()
    idxs[0, -1] = 148   # the first padding slot
    with pytest.raises(ValueError, match="reads past the 148 real atoms"):
        pack_atom_gathers(dataclasses.replace(gathers, queries_to_keys=GatherInfo(idxs, q2k.gather_mask,
                                                                                  q2k.input_shape)), mask)


def test_truncation_repeats_the_last_row_as_official_af3_does():
    """The output of official ``truncate_msa_batch(msa, 5)`` for this 3-row MSA, recorded on fuse with
    JAX 0.10.2 on CPU. Op by op and compiled gave the same arrays."""
    rows = torch.tensor([[0, 3, 30], [5, 5, 5], [7, 8, 9]], dtype=torch.int8)
    mask = torch.tensor([[True, True, True], [True, False, False], [False, True, False]])
    deletions = torch.tensor([[0, 1, 4], [0, 0, 0], [2, 0, 1]], dtype=torch.int8)
    out = truncate_msa_batch(MSA(rows, mask, deletions), 5)
    official_rows = [[0, 3, 30], [5, 5, 5], [7, 8, 9], [7, 8, 9], [7, 8, 9]]
    official_mask = [[1, 1, 1], [1, 0, 0], [0, 1, 0], [0, 1, 0], [0, 1, 0]]
    official_deletions = [[0, 1, 4], [0, 0, 0], [2, 0, 1], [2, 0, 1], [2, 0, 1]]
    assert out.rows.tolist() == official_rows and out.mask.int().tolist() == official_mask
    assert out.deletion_matrix.tolist() == official_deletions
    assert (out.rows.dtype, out.mask.dtype, out.deletion_matrix.dtype) == (torch.int8, torch.bool, torch.int8)


# The seven official hm.Linear(precision='highest') layers of atom_cross_attention.py, without the
# "{name}_" prefix of the call. The first two are in _per_atom_conditioning, embed_pair_offsets in its
# dead pair branch (:51-53, :85-89), four are in the encoder (:156-161, :186-190, :226-231, :290-294)
# and one is in the decoder (:418-423).
HIGHEST_LINEARS = frozenset({
    "embed_ref_pos", "embed_pair_offsets", "embed_trunk_single_cond", "atom_positions_to_features",
    "embed_trunk_pair_cond", "embed_pair_offsets_1", "atom_features_to_position_update",
})
DEAD_BRANCH_LINEAR = "embed_pair_offsets"


def _record_linears(monkeypatch):
    """Record the parameter name and the ``highest`` flag of every Linear of the official modules.

    ``ParamScope.get`` is wrapped to name each weight tensor it hands out, and every module's
    ``linear`` is wrapped to look the name up. Returns the list of ``(name, highest)`` calls and the
    list of ``full_float32_matmul`` entries.
    """
    names, keep = {}, []
    original_get = ParamScope.get

    def naming_get(self, sub, name):
        tensor = original_get(self, sub, name)
        if name == "weights":
            names[id(tensor)] = sub
            keep.append(tensor)  # keeps the id unique while the test runs
        return tensor

    monkeypatch.setattr(ParamScope, "get", naming_get)
    calls, entries = [], []
    original_linear = primitives.linear

    def recording_linear(x, weight, *args, **kwargs):
        calls.append((names.get(id(weight), "<unnamed>"), bool(kwargs.get("highest", False))))
        return original_linear(x, weight, *args, **kwargs)

    for module_name, module in list(sys.modules.items()):
        if module_name.startswith("src.") and getattr(module, "linear", None) is original_linear:
            monkeypatch.setattr(module, "linear", recording_linear)
    original_block = primitives.full_float32_matmul

    def counting_block():
        entries.append(1)
        return original_block()

    monkeypatch.setattr(primitives, "full_float32_matmul", counting_block)
    return calls, entries


def test_highest_precision_linears_are_marked(random_params, monkeypatch):
    """Official ``precision='highest'`` Linears run in full float32, and no other Linear asks for it.

    The test records which Linears pass ``highest=True``, by parameter name, and requires the seven
    official names. The dead-branch name appears only when ``_per_atom_conditioning`` builds its pair.
    """
    calls, entries = _record_linears(monkeypatch)
    num_tokens = 28
    batch, _, _ = synthetic_batch(num_tokens)
    trunk, head = ParamScope(random_params, DIFFUSER), ParamScope(random_params, HEAD)

    def highest_names(fn, prefix):
        calls.clear()
        entries.clear()
        out = fn()
        highest = [name for name, flag in calls if flag]
        assert all(name.startswith(f"{prefix}_") for name in highest), highest
        assert len(entries) == len(highest), "a highest Linear skipped the full float32 block"
        assert len(set(highest)) == len(highest), f"a highest Linear ran twice: {highest}"
        assert not {name for name, flag in calls if not flag} & set(highest)
        return {name.removeprefix(f"{prefix}_") for name in highest}, out

    evo, diff = "evoformer_conditioning", "diffusion"
    with_pair, _ = highest_names(lambda: per_atom_conditioning(trunk, batch, evo), evo)
    assert with_pair == {"embed_ref_pos", DEAD_BRANCH_LINEAR}
    without_pair, _ = highest_names(lambda: per_atom_conditioning(trunk, batch, evo, with_pair=False), evo)
    assert without_pair == {"embed_ref_pos"}
    trunk_encoder, _ = highest_names(lambda: atom_cross_att_encoder(trunk, batch, evo), evo)
    assert trunk_encoder == {"embed_ref_pos", "embed_pair_offsets_1"}
    target_feat, _ = highest_names(lambda: create_target_feat_embedding(trunk, batch), evo)
    assert target_feat == trunk_encoder
    diffusion_encoder, enc = highest_names(lambda: atom_cross_att_encoder(
        head, batch, diff, token_atoms_act=torch.randn(num_tokens, 24, 3),
        trunk_single_cond=torch.randn(num_tokens, 384), trunk_pair_cond=torch.randn(num_tokens, num_tokens, 128)),
        diff)
    assert diffusion_encoder == {"embed_ref_pos", "embed_trunk_single_cond", "atom_positions_to_features",
                                 "embed_trunk_pair_cond", "embed_pair_offsets_1"}
    decoder, _ = highest_names(lambda: atom_cross_att_decoder(head, torch.randn(num_tokens, 768), enc, batch, diff),
                               diff)
    assert decoder == {"atom_features_to_position_update"}
    live = trunk_encoder | diffusion_encoder | decoder
    assert live | with_pair == HIGHEST_LINEARS and DEAD_BRANCH_LINEAR not in live


# A float32 product of contraction length K = 4096 in full float32 stays near 1e-6 of the output scale.
# TF32 keeps 10 mantissa bits of each input, which leaves an error near 4e-4 of the scale.
HIGHEST_TF32_LIMIT = 1e-5
TF32_MIN_ERROR = 1e-4


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA is required for TF32")
def test_highest_linear_escapes_a_global_tf32_setting():
    """With TF32 on for float32 products, ``linear(highest=True)`` still matches float64, and the
    same ``linear`` without the flag does not."""
    if torch.version.hip is not None or torch.cuda.get_device_capability() < (8, 0):
        pytest.skip("TF32 needs an NVIDIA GPU of compute capability 8.0 or later")
    gen = torch.Generator(device="cuda").manual_seed(0)
    x = torch.randn(64, 4096, device="cuda", generator=gen)
    w = torch.randn(4096, 32, device="cuda", generator=gen)
    reference = x.double() @ w.double()
    scale = reference.abs().max().item()
    backends = primitives._matmul_precision_backends()
    saved = torch.get_float32_matmul_precision(), [b.fp32_precision for b in backends]
    torch.set_float32_matmul_precision("high")  # TF32 for float32 products
    try:
        highest = primitives.linear(x, w, highest=True)
        tf32 = primitives.linear(x, w)
        after = torch.get_float32_matmul_precision(), [b.fp32_precision for b in backends]
    finally:
        torch.set_float32_matmul_precision(saved[0])
        for backend, value in zip(backends, saved[1], strict=True):
            backend.fp32_precision = value
    err_highest = (highest.double() - reference).abs().max().item() / scale
    err_tf32 = (tf32.double() - reference).abs().max().item() / scale
    print(f"PARITY tf32/K4096 highest_rel={err_highest:.3e} tf32_rel={err_tf32:.3e} scale={scale:.4g} "
          f"device={torch.cuda.get_device_name()}")
    assert after == ("high", ["tf32"] * len(backends))  # the block restored the TF32 setting
    assert err_highest <= HIGHEST_TF32_LIMIT, f"highest=True is {err_highest:.3e} from float64"
    assert err_tf32 >= TF32_MIN_ERROR, f"TF32 did not take effect: {err_tf32:.3e} from float64"


def test_real_token_outputs_do_not_depend_on_padding(random_params):
    trunk = ParamScope(random_params, DIFFUSER)
    head = ParamScope(random_params, HEAD)
    outs = []
    for num_tokens in (28, 32):
        batch, real, _ = synthetic_batch(num_tokens)
        gen = torch.Generator().manual_seed(0)
        single = torch.randn(real, 384, generator=gen)
        pair = torch.randn(real, real, 128, generator=gen)
        positions = torch.randn(real, 24, 3, generator=gen)
        pad = num_tokens - real
        # Padded tokens carry junk trunk values: nothing may read them.
        enc = atom_cross_att_encoder(
            head, batch, "diffusion", token_atoms_act=F.pad(positions, (0, 0, 0, 0, 0, pad)),
            trunk_single_cond=F.pad(single, (0, 0, 0, pad), value=7.0),
            trunk_pair_cond=F.pad(pair, (0, 0, 0, pad, 0, pad), value=-3.0))
        token_act = F.pad(torch.randn(real, 768, generator=gen), (0, 0, 0, pad))
        update = atom_cross_att_decoder(head, token_act, enc, batch, "diffusion")
        cond = atom_cross_att_encoder(trunk, batch, "evoformer_conditioning")
        outs.append((enc.token_act[:real], update[:real], cond.token_act[:real]))
    for a, b in zip(*outs):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)
