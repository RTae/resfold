"""Official AlphaFold 3 reference outputs for the features group.

This script builds input batches with the official featurisation pipeline, runs the official
feature code and atom cross-attention modules (revision c0f97ed, Apache 2.0) on CPU with the
float32 policy, and saves every batch array and every input and output as ``.npz`` files. It needs
the official ``alphafold3`` package and its weights, so it runs on fuse, from the repository root
(``_common.py`` holds the paths and the run order)::

    cd /home/tae/boltz-cp && JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \\
        /home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python tools/parity/af3/features.py [batch ...]

The batches are ``protein`` (40 residues, a small synthetic MSA, bucket 48), ``complex`` (a
6-residue homodimer, ATP bonded to a cysteine, and a two-residue acetate ligand, bucket 56),
``short`` (6 residues and a bonded ATP: 37 tokens in bucket 39, which is not a multiple of 4, and
fewer than 128 real atoms, so the 128-key windows reach past the real atoms) and ``nopad`` (17
residues and a two-residue acetate ligand with no token padding, ``buckets=None``). With no argument
it builds all four. For ``short`` and ``nopad`` it also saves a BF16 case, run with the official
policy ``bfloat16='all'``. Copy the files back with::

    scp 'fuse:/mnt/fuse4_data/tae/streamfold-reference/features/*.npz' <local reference dir>/features/

The outputs derive from DeepMind's weights. Never commit them.
"""

import json
import sys
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from _common import GC, raw_params, savez
from alphafold3.common import folding_input
from alphafold3.constants import chemical_components
from alphafold3.data import featurisation
from alphafold3.model import feat_batch, features, model, model_config
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import utils
from alphafold3.model.network import (
    atom_cross_attention,
    diffusion_head,
    diffusion_transformer,
    evoformer,
    featurization,
)

GROUP = "features"
GC_BF16 = model_config.GlobalConfig(bfloat16="all", flash_attention_implementation="xla")
BUCKETS = {"protein": [48], "complex": [56], "short": [39], "nopad": None}
EVO = evoformer.Evoformer.Config()
HEAD = diffusion_head.DiffusionHead.Config()
AMINO = "ACDEFGHIKLMNPQRSTVWY"


class Scope(hk.Module):
    """A named Haiku scope that runs ``fn`` inside it, so parameter names match the official tree."""

    def __init__(self, name, fn):
        super().__init__(name=name)
        self._fn = fn

    def __call__(self, *args):
        return self._fn(*args)


class HeadScope(hk.Module):
    """``diffuser`` with a ``diffusion_head`` child built in the constructor, as model.py:241-247 does.

    Haiku then names the child ``diffuser/~/diffusion_head``, like the released parameters.
    """

    def __init__(self, fn):
        super().__init__(name="diffuser")
        self.head = Scope("diffusion_head", fn)

    def __call__(self, *args):
        return self.head(*args)


def run(case, fn, *inputs, eager=False):
    """Apply ``fn`` with the official parameters it asks for, cast to float32.

    ``eager`` runs op by op under ``jax.disable_jit``. Each operation then rounds its output to its
    dtype, which a compiled run with XLA's default excess precision may skip inside a fusion.
    """
    f = hk.transform(fn)
    # Trace the inputs, as the official runner does. With concrete numpy inputs, atom_layout.convert
    # runs a shape check that traced inputs skip, and atom_cross_attention.py:279-283 fails it.
    wanted = jax.eval_shape(f.init, jax.random.PRNGKey(0), *inputs)
    raw = raw_params()
    params = {}
    for scope, leaves in wanted.items():
        if scope not in raw:
            raise KeyError(f"{case}: no official scope {scope}")
        params[scope] = {}
        for name, shape in leaves.items():
            value = np.asarray(raw[scope][name])
            if tuple(value.shape) != tuple(shape.shape):
                raise ValueError(f"{case}: {scope}/{name} has {value.shape}, module wants {shape.shape}")
            params[scope][name] = jnp.asarray(value.astype(np.float32))
    start = time.time()
    if eager:
        with jax.disable_jit():
            out = f.apply(params, None, *inputs)
    else:
        out = jax.jit(f.apply)(params, None, *inputs)
    out = jax.tree.map(np.asarray, out)
    count = sum(len(v) for v in params.values())
    print(f"{case}: {count} parameter tensors, {time.time() - start:.1f} s", flush=True)
    return out


def save(name, inputs, outputs, extra=None):
    arrays = {f"in_{k}": np.asarray(v) for k, v in inputs.items()}
    arrays.update({f"out_{k}": np.asarray(v) for k, v in outputs.items()})
    arrays.update(extra or {})
    savez(GROUP, name, **arrays)
    floats = [np.abs(v).max() for v in outputs.values() if np.asarray(v).dtype.kind == "f" and v.size]
    scale = max(floats) if floats else 0.0
    print(f"  saved {name}.npz, output max abs {scale:.4g}", flush=True)


def normal(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


# ------------------------------------------------------------------ input batches


def make_a3m(query, rng, num_seqs):
    """A synthetic A3M: substitutions, gaps and lowercase insertions (deletions in the matrix)."""
    lines = [">query", query]
    for i in range(num_seqs):
        row = []
        for c in query:
            r = rng.random()
            row.append("-" if r < 0.1 else rng.choice(list(AMINO)) if r < 0.35 else c)
            if rng.random() < 0.08:
                row.append("".join(rng.choice(list(AMINO.lower()), size=int(rng.integers(1, 4)))))
        lines += [f">seq{i}", "".join(row)]
    return "\n".join(lines) + "\n"


def fold_input(kind):
    rng = np.random.default_rng({"protein": 7, "complex": 11, "short": 13, "nopad": 17}[kind])
    if kind == "short":
        sequence = "MCKLVE"
        chain = {"id": "A", "sequence": sequence, "unpairedMsa": make_a3m(sequence, rng, 5), "pairedMsa": "",
                 "templates": []}
        payload = {
            "name": "features-short",
            "sequences": [{"protein": chain}, {"ligand": {"id": "L", "ccdCodes": ["ATP"]}}],
            "bondedAtomPairs": [[["A", 2, "SG"], ["L", 1, "PG"]]],
        }
    elif kind == "nopad":
        sequence = "".join(rng.permutation(list(AMINO)))[:17]
        chain = {"id": "A", "sequence": sequence, "unpairedMsa": make_a3m(sequence, rng, 9), "pairedMsa": "",
                 "templates": []}
        payload = {
            "name": "features-nopad",
            "sequences": [{"protein": chain}, {"ligand": {"id": "M", "ccdCodes": ["ACT", "ACT"]}}],
            "bondedAtomPairs": [[["M", 1, "C"], ["M", 2, "O"]]],
        }
    elif kind == "protein":
        sequence = "".join(rng.permutation(list(AMINO * 2)))
        chain = {"id": "A", "sequence": sequence, "unpairedMsa": make_a3m(sequence, rng, 23),
                 "pairedMsa": "", "templates": []}
        payload = {"name": "features-protein", "sequences": [{"protein": chain}]}
    else:
        sequence = "MCKLVE"
        chains = {"id": ["A", "B"], "sequence": sequence, "unpairedMsa": make_a3m(sequence, rng, 5),
                  "pairedMsa": "", "templates": []}
        payload = {
            "name": "features-complex",
            "sequences": [
                {"protein": chains},
                {"ligand": {"id": "L", "ccdCodes": ["ATP"]}},
                {"ligand": {"id": "M", "ccdCodes": ["ACT", "ACT"]}},
            ],
            "bondedAtomPairs": [[["A", 2, "SG"], ["L", 1, "PG"]], [["M", 1, "C"], ["M", 2, "O"]]],
        }
    payload.update({"modelSeeds": [1], "dialect": "alphafold3", "version": 4})
    return folding_input.Input.from_json(json.dumps(payload))


def make_batch(kind):
    """Featurise with the official pipeline and capture the token-atom layout it builds."""
    captured = {}
    original = features.AtomCrossAtt.compute_features

    def capture(cls, **kwargs):
        captured["layout"] = kwargs["all_token_atoms_layout"]
        captured["padding_shapes"] = kwargs["padding_shapes"]
        return original(**kwargs)

    features.AtomCrossAtt.compute_features = classmethod(capture)
    try:
        ccd = chemical_components.Ccd()
        examples = featurisation.featurise_input(fold_input(kind), ccd=ccd, buckets=BUCKETS[kind], verbose=False)
    finally:
        features.AtomCrossAtt.compute_features = original
    batch = utils.remove_invalidly_typed_feats(examples[0])
    layout = captured["layout"]
    extra = {
        "layout_chain_id": np.asarray(layout.chain_id.astype(str)),
        "layout_res_id": np.asarray(layout.res_id.astype(np.int64)),
        "layout_atom_name": np.asarray(layout.atom_name.astype(str)),
        "padded_num_atoms": np.array(captured["padding_shapes"].num_atoms),
        "padded_num_tokens": np.array(captured["padding_shapes"].num_tokens),
    }
    savez(GROUP, f"{kind}_batch", **batch, **extra)
    num_real = int(np.asarray(batch["seq_mask"]).sum())
    num_atoms = int(np.asarray(batch["pred_dense_atom_mask"]).sum())
    num_rows = int(np.asarray(batch["msa_mask"]).any(-1).sum())
    num_tokens = batch["seq_mask"].shape[0]
    print(f"{kind}: {num_real} tokens padded to {num_tokens}, {num_atoms} atoms padded to "
          f"{extra['padded_num_atoms']}, {num_rows} MSA rows", flush=True)
    if kind == "short" and not (num_tokens % 4 and num_real < num_tokens and num_atoms < 128):
        raise AssertionError("the short batch must pad a token count that is not a multiple of 4, "
                             "with fewer than 128 real atoms")
    if kind == "nopad" and num_real != num_tokens:
        raise AssertionError("the nopad batch must have no token padding")
    return batch


# ------------------------------------------------------------------ cases


def case_relative_encoding(kind, batch):
    def fn(batch):
        b = feat_batch.Batch.from_data_dict(batch)
        rel = featurization.create_relative_encoding(b.token_features, EVO.max_relative_idx,
                                                     EVO.max_relative_chain)

        def inner():
            n = b.num_res
            evo = evoformer.Evoformer(EVO, GC)
            return evo._relative_encoding(b, jnp.zeros((n, n, EVO.pair_channel), jnp.float32))

        return {"rel_feat": rel, "pair": Scope("diffuser", inner)()}

    save(f"{kind}_relative_encoding", {}, run("relative_encoding", fn, batch))


def case_target_feat(kind, batch):
    b = feat_batch.Batch.from_data_dict(jax.tree.map(jnp.asarray, batch))
    out = {
        "target_feat": featurization.create_target_feat(b, append_per_atom_features=False),
        "target_feat_atoms": featurization.create_target_feat(b, append_per_atom_features=True),
    }
    save(f"{kind}_target_feat", {}, jax.tree.map(np.asarray, out))


def case_bonds(kind, batch):
    def contact_matrix(b):
        # A copy of evoformer.py:136-172 without the Linear, to save the matrix itself.
        num_tokens = b.token_features.token_index.shape[0]
        contact = jnp.zeros((num_tokens, num_tokens))
        pl = b.polymer_ligand_bond_info.tokens_to_polymer_ligand_bonds
        pl_idxs = pl.gather_idxs * pl.gather_mask.prod(axis=1).astype(pl.gather_idxs.dtype)[:, None]
        ll = b.ligand_ligand_bond_info.tokens_to_ligand_ligand_bonds
        ll_idxs = ll.gather_idxs * ll.gather_mask.prod(axis=1).astype(ll.gather_idxs.dtype)[:, None]
        idxs = jnp.concatenate([pl_idxs, ll_idxs])
        contact = contact.at[idxs[:, 0], idxs[:, 1]].set(1.0)
        return contact.at[0, 0].set(0.0)

    def fn(batch):
        b = feat_batch.Batch.from_data_dict(batch)

        def inner():
            # _embed_bonds is hk.transparent, so it names its Linear in the calling scope. Inside
            # Evoformer.__call__ that scope is diffuser/evoformer, which the Scope below recreates.
            n = b.num_res
            evo = evoformer.Evoformer(EVO, GC)
            zeros = jnp.zeros((n, n, EVO.pair_channel), jnp.float32)
            return evo._embed_bonds(batch=b, pair_activations=zeros)

        pair = Scope("diffuser", lambda: Scope("evoformer", inner)())()
        return {"contact": contact_matrix(b), "pair": pair}

    out = run("bonds", fn, batch)
    print(f"  contact entries set: {int(out['contact'].sum())}", flush=True)
    save(f"{kind}_bonds", {}, out)


def case_per_atom_conditioning(kind, batch):
    def fn(batch):
        b = feat_batch.Batch.from_data_dict(batch)
        act, pair = Scope("diffuser", lambda: atom_cross_attention._per_atom_conditioning(
            EVO.per_atom_conditioning, b, "evoformer_conditioning"))()
        return {"act": act, "pair_act": pair}

    save(f"{kind}_per_atom_conditioning", {}, run("per_atom_conditioning", fn, batch))


def enc_dict(enc):
    return {
        "token_act": enc.token_act, "skip_connection": enc.skip_connection, "queries_mask": enc.queries_mask,
        "queries_single_cond": enc.queries_single_cond, "keys_mask": enc.keys_mask,
        "keys_single_cond": enc.keys_single_cond, "pair_cond": enc.pair_cond,
    }


def case_evoformer_conditioning(kind, batch):
    def fn_enc(batch):
        b = feat_batch.Batch.from_data_dict(batch)
        return enc_dict(Scope("diffuser", lambda: atom_cross_attention.atom_cross_att_encoder(
            None, None, None, EVO.per_atom_conditioning, GC, b, "evoformer_conditioning"))())

    def fn_target(batch):
        b = feat_batch.Batch.from_data_dict(batch)
        return Scope("diffuser", lambda: model.create_target_feat_embedding(b, EVO, GC))()

    out = run("evoformer_conditioning", fn_enc, batch)
    out["target_feat"] = run("create_target_feat_embedding", fn_target, batch)
    save(f"{kind}_evoformer_conditioning", {}, out)
    return out


def case_msa(kind, batch, target_feat, seed=5):
    def fn(batch, key, target_feat):
        b = feat_batch.Batch.from_data_dict(batch)
        msa = b.msa
        # featurization.py:272-275, repeated to expose the key, the noise and the permutation.
        _, sample_key = jax.random.split(key)
        logits = (jnp.clip(jnp.sum(msa.mask, axis=-1), 0.0, 1.0) - 1.0) * 1e6
        gumbel = featurization._padding_consistent_rng(jax.random.gumbel)(sample_key, logits.shape)
        perm = featurization.gumbel_argsort_sample_idx(sample_key, logits)
        shuffled, _ = featurization.shuffle_msa(key, msa)
        truncated = featurization.truncate_msa_batch(shuffled, EVO.num_msa)
        msa_feat = featurization.create_msa_feat(truncated).astype(jnp.float32)

        def inner():  # evoformer.py:223-230
            act = hm.Linear(EVO.msa_channel, name="msa_activations")(msa_feat)
            return act + hm.Linear(EVO.msa_channel, name="extra_msa_target_feat")(target_feat)[None]

        act = Scope("diffuser", lambda: Scope("evoformer", inner)())()
        return {
            "logits": logits, "gumbel": gumbel, "perm": perm, "shuffled_rows": shuffled.rows,
            "msa_feat": msa_feat, "msa_mask": truncated.mask.astype(jnp.float32), "msa_act": act,
        }

    key = jax.random.PRNGKey(seed)
    out = run("msa", fn, batch, key, target_feat)
    rows = np.asarray(batch["msa"])
    if not np.array_equal(rows[out["perm"]], out["shuffled_rows"]):
        raise AssertionError("the exposed permutation does not reproduce shuffle_msa")
    del out["shuffled_rows"]
    save(f"{kind}_msa", {"target_feat": target_feat, "key": np.asarray(key)}, out)


def case_diffusion_encoder(kind, batch, seed=3):
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]
    inputs = {
        "positions_noisy": normal(rng, n, 24, 3) * 12.0,
        "noise_level": np.array(9.5, np.float32),
        "trunk_single": normal(rng, n, EVO.seq_channel),
        "trunk_pair_cond": normal(rng, n, n, HEAD.conditioning.pair_channel),
    }

    def fn(batch, positions_noisy, noise_level, trunk_single, trunk_pair_cond):
        b = feat_batch.Batch.from_data_dict(batch)

        def inner():  # diffusion_head.py:231-246
            atom_mask = b.predicted_structure_info.atom_mask
            act = positions_noisy * atom_mask[..., None]
            act = act / jnp.sqrt(noise_level**2 + diffusion_head.SIGMA_DATA**2)
            enc = atom_cross_attention.atom_cross_att_encoder(act, trunk_single, trunk_pair_cond, HEAD, GC, b,
                                                              "diffusion")
            return act, enc_dict(enc)

        act, enc = HeadScope(inner)()
        return {"token_atoms_act": act, **enc}

    out = run("diffusion_encoder", fn, batch, *inputs.values())
    save(f"{kind}_diffusion_encoder", inputs, out)
    return out


def case_diffusion_decoder(kind, batch, enc, seed=4):
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]
    token_act = normal(rng, n, HEAD.per_token_channels)
    fields = {k: v for k, v in enc.items() if k != "token_atoms_act"}

    def fn(batch, token_act, fields):
        b = feat_batch.Batch.from_data_dict(batch)
        e = atom_cross_attention.AtomCrossAttEncoderOutput(**fields)
        return HeadScope(lambda: atom_cross_attention.atom_cross_att_decoder(token_act, e, HEAD, GC, b,
                                                                             "diffusion"))()

    out = run("diffusion_decoder", fn, batch, token_act, fields)
    save(f"{kind}_diffusion_decoder", {"token_act": token_act, **{f"enc_{k}": v for k, v in fields.items()}},
         {"position_update": out})


def case_atom_transformer(kind, batch, enc, which, seed=6):
    rng = np.random.default_rng(seed)
    queries_to_keys = atom_layout.GatherInfo.from_dict(batch, key_prefix="queries_to_keys")
    num_subsets, num_queries = enc["queries_mask"].shape
    num_keys = enc["keys_mask"].shape[1]
    queries_single_cond = normal(rng, num_subsets, num_queries, 128)
    inputs = {
        "queries_act": normal(rng, num_subsets, num_queries, 128),
        "queries_mask": enc["queries_mask"],
        "keys_mask": enc["keys_mask"],
        "queries_single_cond": queries_single_cond,
        "keys_single_cond": atom_layout.convert(queries_to_keys, queries_single_cond, layout_axes=(-3, -2)),
        "pair_cond": normal(rng, num_subsets, num_queries, num_keys, 16),
    }

    def fn(batch, queries_act, queries_mask, keys_mask, queries_single_cond, keys_single_cond, pair_cond):
        b = feat_batch.Batch.from_data_dict(batch)

        def transformer(cfg, name):
            return diffusion_transformer.CrossAttTransformer(cfg, GC, name=name)(
                queries_act=queries_act, queries_mask=queries_mask,
                queries_to_keys=b.atom_cross_att.queries_to_keys, keys_mask=keys_mask,
                queries_single_cond=queries_single_cond, keys_single_cond=keys_single_cond,
                pair_cond=pair_cond)

        if which == "evoformer_conditioning_encoder":
            cfg = EVO.per_atom_conditioning.atom_transformer
            return Scope("diffuser", lambda: transformer(
                cfg, "evoformer_conditioning_atom_transformer_encoder"))()
        return HeadScope(lambda: transformer(HEAD.atom_transformer, "diffusion_atom_transformer_decoder"))()

    out = run(f"atom_transformer_{which}", fn, batch, *inputs.values())
    save(f"{kind}_atom_transformer_{which}", inputs, {"queries_act": out})


class EmbedOnly(evoformer.Evoformer):
    """``Evoformer`` cut down to the feature embeddings of its ``__call__`` (``evoformer.py:284-302``).

    It runs in the ``diffuser/evoformer`` scope, as the official module does, so the relative
    encoding keeps its ``~_relative_encoding`` scope and the transparent bond and MSA Linears land
    directly under ``evoformer``.
    """

    def __call__(self, batch, pair, msa_feat, target_feat):
        rel = self._relative_encoding(batch, pair)  # evoformer.py:86-100
        bonds = self._embed_bonds(batch=batch, pair_activations=pair)  # evoformer.py:129-177
        act = hm.Linear(self.config.msa_channel, name="msa_activations")(msa_feat)  # evoformer.py:223-228
        act += hm.Linear(self.config.msa_channel, name="extra_msa_target_feat")(target_feat)[None]
        return rel, bonds, act


def _bf16_msa_feat(b, key):
    """The shuffled, truncated MSA features in BF16 and the row order (``evoformer.py:219-221``)."""
    msa = b.msa
    _, sample_key = jax.random.split(key)
    logits = (jnp.clip(jnp.sum(msa.mask, axis=-1), 0.0, 1.0) - 1.0) * 1e6
    perm = featurization.gumbel_argsort_sample_idx(sample_key, logits)
    shuffled, _ = featurization.shuffle_msa(key, msa)
    truncated = featurization.truncate_msa_batch(shuffled, EVO.num_msa)
    msa_feat = featurization.create_msa_feat(truncated).astype(jnp.bfloat16)
    return msa_feat, truncated.mask.astype(jnp.bfloat16), perm


def _widen(out):
    """BF16 outputs as float32, which holds them exactly, converted outside ``jit``.

    A float32 cast inside ``jit`` lets XLA drop the BF16 rounding of the value it casts.
    """
    dtypes = {k: str(v.dtype) for k, v in out.items()}
    if set(dtypes.values()) != {"bfloat16"}:
        raise AssertionError(f"expected BF16 outputs, got {dtypes}")
    return {k: np.asarray(v).astype(np.float32) for k, v in out.items()}


def case_bf16(kind, batch, seed=5):
    """``create_target_feat_embedding`` and the ``embed_*`` Linears under ``bfloat16='all'``.

    ``model.py:152-180`` runs the evoformer-conditioning encoder in float32 and casts the 447
    target channels to BF16. ``Evoformer.__call__`` then embeds the relative encoding, the bonds and
    the MSA inside ``utils.bfloat16_context()`` (``evoformer.py:265-302``), with BF16 pair
    activations, so those Linears run in BF16. The pair input is random, rounded to BF16, so each
    embedding also rounds a sum.

    The compiled run is the official model's behavior: XLA may keep a Linear output in float32 up
    to the sum inside a fusion. The ``eager_`` outputs repeat the embeddings op by op, with the
    compiled BF16 target features as input, so every operation rounds to BF16. The encoder cannot
    run eagerly: ``atom_cross_attention.py:279-283`` fails ``convert``'s shape check on concrete
    arrays.
    """
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]
    pair = jnp.asarray(normal(rng, n, n, EVO.pair_channel)).astype(jnp.bfloat16)
    key = jax.random.PRNGKey(seed)

    def compiled(batch, key, pair):
        b = feat_batch.Batch.from_data_dict(batch)
        msa_feat, msa_mask, perm = _bf16_msa_feat(b, key)

        def inner():
            target_feat = model.create_target_feat_embedding(b, EVO, GC_BF16)
            with utils.bfloat16_context():
                return (target_feat, *EmbedOnly(EVO, GC_BF16)(b, pair, msa_feat, target_feat))

        target_feat, rel, bond, msa_act = Scope("diffuser", inner)()
        return {"target_feat": target_feat, "relative_encoding": rel, "bonds": bond, "msa_act": msa_act,
                "msa_mask": msa_mask}, perm

    out, perm = run("bf16", compiled, batch, key, pair)
    out = _widen(out)
    target_feat = jnp.asarray(out["target_feat"]).astype(jnp.bfloat16)

    def eager(batch, key, pair, target_feat):
        b = feat_batch.Batch.from_data_dict(batch)
        msa_feat, _, _ = _bf16_msa_feat(b, key)

        def inner():
            with utils.bfloat16_context():
                return EmbedOnly(EVO, GC_BF16)(b, pair, msa_feat, target_feat)

        rel, bond, msa_act = Scope("diffuser", inner)()
        return {"relative_encoding": rel, "bonds": bond, "msa_act": msa_act}

    op_by_op = _widen(run("bf16_eager", eager, batch, key, pair, target_feat, eager=True))
    out.update({f"eager_{k}": v for k, v in op_by_op.items()})
    out["perm"] = perm
    save(f"{kind}_bf16", {"pair": np.asarray(pair).astype(np.float32), "key": np.asarray(key)}, out)


def main(kinds):
    for kind in kinds:
        batch = make_batch(kind)
        case_relative_encoding(kind, batch)
        case_target_feat(kind, batch)
        case_bonds(kind, batch)
        case_per_atom_conditioning(kind, batch)
        cond = case_evoformer_conditioning(kind, batch)
        case_msa(kind, batch, cond["target_feat"])
        enc = case_diffusion_encoder(kind, batch)
        case_diffusion_decoder(kind, batch, enc)
        case_atom_transformer(kind, batch, cond, "evoformer_conditioning_encoder")
        case_atom_transformer(kind, batch, enc, "diffusion_decoder")
        if kind in ("short", "nopad"):
            case_bf16(kind, batch)


if __name__ == "__main__":
    main(sys.argv[1:] or ["protein", "complex", "short", "nopad"])
