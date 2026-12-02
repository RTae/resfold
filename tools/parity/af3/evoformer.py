"""Official AlphaFold 3 reference outputs for the evoformer group.

This script runs the official Evoformer (``model/network/evoformer.py``) and the trunk recycling
loop of ``model/model.py:272-319`` (revision c0f97ed, Apache 2.0) on CPU with the float32 policy,
and saves inputs, outputs and every random draw as ``.npz`` files. It reads the official batches
that ``features.py`` saved, so run that tool first. It needs the official ``alphafold3`` package
and its weights, so it runs on fuse, from the repository root (``_common.py`` holds the paths and the
run order)::

    cd /home/tae/boltz-cp && JAX_PLATFORMS=cpu srun --partition=Star --cpus-per-task=16 \\
        --mem=64G --time=01:00:00 /home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python \\
        tools/parity/af3/evoformer.py [case ...]

With no argument it runs every case. Copy the files back with::

    scp 'fuse:/mnt/fuse4_data/tae/streamfold-reference/evoformer/*.npz' <local reference dir>/evoformer/

Randomness. The trunk draws one Gumbel vector per pass to shuffle the MSA
(``featurization.py:260-277``). JAX and PyTorch random streams differ, so the script wraps
``featurization.gumbel_argsort_sample_idx`` and records, with ``jax.debug.callback``, the exact
logits, Gumbel noise and permutation of every call. The wrapper draws the noise with the same key
and the same function as the official code, and returns the official permutation unchanged.

The outputs derive from DeepMind's weights. Never commit them.
"""

import sys
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from _common import GC, raw_params, reference_path, savez
from alphafold3.model import feat_batch, model
from alphafold3.model.components import haiku_modules as hm
from alphafold3.model.components import utils
from alphafold3.model.network import evoformer, featurization

GROUP = "evoformer"
EVO = evoformer.Evoformer.Config()

RECORDS = {"shuffle": [], "passes": []}


# ------------------------------------------------------------------ recorded randomness

_OFFICIAL_SAMPLE_IDX = featurization.gumbel_argsort_sample_idx


def _record_shuffle(logits, gumbel, perm):
    RECORDS["shuffle"].append((np.asarray(logits), np.asarray(gumbel), np.asarray(perm)))


def recorded_gumbel_argsort_sample_idx(key, logits):
    """``featurization.py:90-117``, unchanged, plus a record of its noise and its result."""
    gumbel = featurization._padding_consistent_rng(jax.random.gumbel)(key, logits.shape)
    perm = _OFFICIAL_SAMPLE_IDX(key, logits)
    jax.debug.callback(_record_shuffle, logits, gumbel, perm, ordered=True)
    return perm


# shuffle_msa looks the function up in the module at call time.
featurization.gumbel_argsort_sample_idx = recorded_gumbel_argsort_sample_idx


def _record_pass(pair, single):
    RECORDS["passes"].append((np.asarray(pair), np.asarray(single)))


def reset_records():
    RECORDS["shuffle"].clear()
    RECORDS["passes"].clear()


def shuffle_arrays():
    """The recorded draws, stacked by call, checked against the official sort."""
    logits, gumbel, perm = (np.stack(x) for x in zip(*RECORDS["shuffle"], strict=True))
    for i in range(perm.shape[0]):
        num_rows = int((logits[i] > -1.0).sum())
        ours = np.argsort(-(logits[i] + gumbel[i]), kind="stable")
        if not np.array_equal(ours[:num_rows], perm[i, :num_rows]):
            raise AssertionError(f"draw {i}: the recorded noise does not reproduce the official order")
    return {"shuffle_logits": logits, "shuffle_gumbel": gumbel, "shuffle_perm": perm}


# ------------------------------------------------------------------ modules


class Scope(hk.Module):
    """A named Haiku scope that runs ``fn`` inside it, so parameter names match the official tree."""

    def __init__(self, name, fn):
        super().__init__(name=name)
        self._fn = fn

    def __call__(self, *args):
        return self._fn(*args)


class EvoformerEmbedding(evoformer.Evoformer):
    """``Evoformer.__call__`` (``evoformer.py:252-317``) up to the pairformer stack, every stage kept.

    The body is the official code line by line. Only the stage captures are added. The module keeps
    the name ``evoformer``, so its parameters and the ``~_relative_encoding`` method scope match.
    """

    def __call__(self, batch, prev, target_feat, key):
        assert self.global_config.bfloat16 in {"all", "none"}
        stages = {}
        with utils.bfloat16_context():
            pair_activations, pair_mask = self._seq_pair_embedding(batch.token_features, target_feat)
            stages["pair_seq"], stages["pair_mask"] = pair_activations, pair_mask
            pair_activations += hm.Linear(
                pair_activations.shape[-1], name="prev_embedding", initializer=self.global_config.final_init
            )(hm.LayerNorm(name="prev_embedding_layer_norm")(prev["pair"].astype(pair_activations.dtype)))
            stages["pair_prev"] = pair_activations
            pair_activations = self._relative_encoding(batch, pair_activations)
            stages["pair_relative"] = pair_activations
            pair_activations = self._embed_bonds(batch=batch, pair_activations=pair_activations)
            stages["pair_bonds"] = pair_activations
            pair_activations, key = self._embed_template_pair(
                batch=batch, pair_activations=pair_activations, pair_mask=pair_mask, key=key)
            stages["pair_template"] = pair_activations
            pair_activations, key = self._embed_process_msa(
                msa_batch=batch.msa, pair_activations=pair_activations, pair_mask=pair_mask, key=key,
                target_feat=target_feat)
            stages["pair_msa"] = pair_activations
            del key
            single_activations = hm.Linear(self.config.seq_channel, name="single_activations")(target_feat)
            stages["single_target"] = single_activations
            single_activations += hm.Linear(
                single_activations.shape[-1], name="prev_single_embedding",
                initializer=self.global_config.final_init,
            )(hm.LayerNorm(name="prev_single_embedding_layer_norm")(
                prev["single"].astype(single_activations.dtype)))
            stages["single"] = single_activations
        return stages


class TrunkModel(model.Model):
    """``Model.__call__`` (``model.py:272-319``) up to the end of the recycling loop.

    The body is the official code line by line. Only the record of each pass is added, after the
    float32 casts of ``model.py:298-299``. It returns the embeddings of the last pass.
    """

    def __call__(self, batch, key):
        batch = feat_batch.Batch.from_data_dict(batch)
        embedding_module = evoformer.Evoformer(self.config.evoformer, self.global_config)
        target_feat = model.create_target_feat_embedding(
            batch=batch, config=embedding_module.config, global_config=self.global_config)

        def recycle_body(_, args):
            prev, key = args
            key, subkey = jax.random.split(key)
            embeddings = embedding_module(batch=batch, prev=prev, target_feat=target_feat, key=subkey)
            embeddings["pair"] = embeddings["pair"].astype(jnp.float32)
            embeddings["single"] = embeddings["single"].astype(jnp.float32)
            jax.debug.callback(_record_pass, embeddings["pair"], embeddings["single"], ordered=True)
            return embeddings, key

        num_res = batch.num_res
        embeddings = {
            "pair": jnp.zeros([num_res, num_res, self.config.evoformer.pair_channel], dtype=jnp.float32),
            "single": jnp.zeros([num_res, self.config.evoformer.seq_channel], dtype=jnp.float32),
            "target_feat": target_feat,
        }
        if hk.running_init():
            embeddings, _ = recycle_body(None, (embeddings, key))
        else:
            num_iter = self.config.num_recycles + 1
            embeddings, _ = hk.fori_loop(0, num_iter, recycle_body, (embeddings, key))
        return embeddings


# ------------------------------------------------------------------ running


def run(case, fn, *inputs, eager=False):
    """Apply ``fn`` with the official parameters it asks for, cast to float32."""
    f = hk.transform(fn)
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
    reset_records()
    start = time.time()
    if eager:
        # disable_jit also runs hk.scan, layer_stack and fori_loop bodies op by op.
        with jax.disable_jit():
            out = f.apply(params, None, *inputs)
    else:
        out = jax.jit(f.apply)(params, None, *inputs)
    out = jax.tree.map(np.asarray, out)
    jax.effects_barrier()
    count = sum(len(v) for v in params.values())
    print(f"{case}: {count} parameter tensors, {time.time() - start:.1f} s", flush=True)
    return out


def save(name, arrays):
    savez(GROUP, name, **{k: np.asarray(v) for k, v in arrays.items()})
    scale = max(float(np.abs(v).max()) for k, v in arrays.items()
                if k.startswith("out_") and np.asarray(v).dtype.kind == "f" and np.asarray(v).size)
    print(f"  saved {name}.npz, output max abs {scale:.4g}", flush=True)


def normal(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


def load_batch(kind):
    """The official batch that ``features.py`` featurised, without its saved layout extras."""
    with np.load(reference_path("features", f"{kind}_batch")) as data:
        return {k: data[k] for k in data.files if not k.startswith(("layout_", "padded_"))}


def synthetic_templates(rng, n, num_real):
    """Two filled template slots and two empty ones, shaped like ``features.Templates``.

    A copy of ``trunk.py``'s helper: template 1 mixes protein, unknown, gap and nucleic residue
    types, and masked atoms hold nonzero positions, so the official zeroing step matters.
    """
    aatype = np.zeros((4, n), np.int32)
    positions = np.zeros((4, n, 24, 3), np.float32)
    mask = np.zeros((4, n, 24), bool)
    for t in range(2):
        steps = rng.standard_normal((num_real, 3))
        steps *= 3.8 / np.linalg.norm(steps, axis=-1, keepdims=True)
        ca = np.cumsum(steps, axis=0)
        offsets = rng.standard_normal((num_real, 24, 3))
        offsets *= 1.5 / np.linalg.norm(offsets, axis=-1, keepdims=True)
        positions[t, :num_real] = ca[:, None, :] + offsets
        positions[t, :num_real, 1] = ca
        aatype[t, :num_real] = rng.integers(0, 20, num_real)
        mask[t, :num_real, :5] = True
        mask[t, :num_real, 5:] = rng.random((num_real, 19)) > 0.5
    mask[0, 5:7] = False
    mask[0, 9, 4] = False
    aatype[0, 9] = 3
    aatype[1, 2] = 20
    aatype[1, 3] = 21
    aatype[1, 16:num_real] = rng.integers(22, 30, num_real - 16)
    mask[1, 16:num_real, :22] = True
    mask[1, 20, 12] = False
    positions[:2] += (~mask[:2, ..., None]) * rng.standard_normal((2, n, 24, 3)).astype(np.float32)
    return aatype, positions, mask


# ------------------------------------------------------------------ cases


def case_embedding(name, kind, *, num_msa=EVO.num_msa, templates=False, eager=False, seed=0):
    """The Evoformer embedding with a random ``prev``, every stage before the pairformer stack."""
    batch = load_batch(kind)
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]
    extra = {}
    if templates:
        aatype, positions, mask = synthetic_templates(rng, n, int(batch["seq_mask"].sum()))
        batch.update(template_aatype=aatype, template_atom_positions=positions, template_atom_mask=mask)
        extra = {"in_template_aatype": aatype, "in_template_atom_positions": positions,
                 "in_template_atom_mask": mask}
    inputs = {
        "prev_pair": normal(rng, n, n, EVO.pair_channel) * 4.0,
        "prev_single": normal(rng, n, EVO.seq_channel) * 4.0,
        "key": np.asarray(jax.random.PRNGKey(seed + 17)),
    }
    config = evoformer.Evoformer.Config(num_msa=num_msa)

    def fn_target(batch):
        b = feat_batch.Batch.from_data_dict(batch)
        return Scope("diffuser", lambda: model.create_target_feat_embedding(b, config, GC))()

    def fn(batch, prev_pair, prev_single, target_feat, key):
        b = feat_batch.Batch.from_data_dict(batch)

        def inner():
            prev = {"pair": prev_pair, "single": prev_single}
            return EvoformerEmbedding(config, GC)(b, prev, target_feat, key)

        return Scope("diffuser", inner)()

    # Compiled always: with concrete inputs, atom_layout.convert runs a shape check that the
    # official traced model skips, and atom_cross_attention.py:279-283 fails it.
    target_feat = run(f"{name}/target_feat", fn_target, batch)
    out = run(name, fn, batch, inputs["prev_pair"], inputs["prev_single"], target_feat, inputs["key"],
              eager=eager)
    out["target_feat"] = target_feat
    arrays = {f"in_{k}": v for k, v in inputs.items()}
    arrays.update(extra)
    arrays.update({f"out_{k}": v for k, v in out.items()})
    arrays.update(shuffle_arrays())
    arrays["num_msa"] = np.array(num_msa)
    save(name, arrays)


def case_trunk(name, kind, *, num_recycles=2, num_msa=EVO.num_msa, eager=False, seed=0):
    """The recycling loop of ``model.py:289-319``, with every pass recorded."""
    batch = load_batch(kind)
    key = np.asarray(jax.random.PRNGKey(seed + 23))
    config = model.Model.Config(global_config=GC, num_recycles=num_recycles,
                                evoformer=evoformer.Evoformer.Config(num_msa=num_msa))

    def fn(batch, key):
        return TrunkModel(config)(batch, key)

    out = run(name, fn, batch, key, eager=eager)
    pair, single = (np.stack(x) for x in zip(*RECORDS["passes"], strict=True))
    if pair.shape[0] != num_recycles + 1:
        raise AssertionError(f"recorded {pair.shape[0]} passes, expected {num_recycles + 1}")
    if not (np.array_equal(pair[-1], out["pair"]) and np.array_equal(single[-1], out["single"])):
        raise AssertionError("the last recorded pass differs from the loop output")
    arrays = {"in_key": key, "num_recycles": np.array(num_recycles), "num_msa": np.array(num_msa)}
    arrays.update({"out_target_feat": out["target_feat"], "out_pass_pair": pair, "out_pass_single": single})
    arrays.update(shuffle_arrays())
    save(name, arrays)


def copy_batch(kind):
    savez(GROUP, f"{kind}_batch", **load_batch(kind))
    print(f"copied {kind}_batch.npz", flush=True)


def main():
    cases = {
        "protein_batch": lambda c: copy_batch("protein"),
        "complex_batch": lambda c: copy_batch("complex"),
        "protein_embedding": lambda c: case_embedding(c, "protein"),
        "complex_embedding": lambda c: case_embedding(c, "complex", seed=1),
        # 16 rows keep only part of the 24 MSA rows, so the permutation decides which rows remain.
        "protein_embedding_msa16": lambda c: case_embedding(c, "protein", num_msa=16, seed=2),
        # Op by op: compiled, the unit-vector features hold rounding noise on the diagonal
        # (template_modules.py:309-311), which the trunk group documented.
        "protein_embedding_templates_eager": lambda c: case_embedding(c, "protein", templates=True,
                                                                      eager=True, seed=3),
        "protein_trunk": lambda c: case_trunk(c, "protein"),
        "complex_trunk": lambda c: case_trunk(c, "complex", seed=1),
        # With 1024 rows every real MSA row survives truncation, and the row order changes only the
        # summation order of the outer product mean. Fewer rows make each pass's shuffle decide which
        # rows the pass sees: 16 of the protein's 25 rows, 4 of the complex's 7.
        "protein_trunk_msa16": lambda c: case_trunk(c, "protein", num_msa=16, seed=2),
        "complex_trunk_msa4": lambda c: case_trunk(c, "complex", num_msa=4, seed=3),
    }
    selected = sys.argv[1:] or list(cases)
    unknown = [c for c in selected if c not in cases]
    if unknown:
        raise SystemExit(f"unknown cases {unknown}; known: {list(cases)}")
    print(f"jax {jax.__version__}, devices {jax.devices()}", flush=True)
    for case in selected:
        cases[case](case)


if __name__ == "__main__":
    main()
