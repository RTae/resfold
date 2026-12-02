"""Official AlphaFold 3 reference outputs for the model group: the whole forward pass, end to end.

This script runs the complete official ``Model.__call__`` (``model/model.py:272-353``, revision c0f97ed,
Apache 2.0) on CPU with the float32 policy. It calls the model as the official runner does
(``run_alphafold.py:483-489`` and ``609-610``): ``hk.transform`` of ``Model(config)(batch)``, ``jax.jit`` of
``apply``, and ``jax.random.PRNGKey(seed)`` as the apply key. The config sets 1 recycle, 2 samples and
8 diffusion steps (``heads.diffusion.eval``), and returns the embeddings and the distogram logits.
It then derives pTM, ipTM, their average, the chain-pair ipTM and the ranking confidence with the
official helpers, as ``Model.get_inference_result`` does (``model.py:384-458``).

The batches are the ``protein`` and ``complex`` batches of the features group. The script copies
them next to its outputs, so the model tests need only this group. Run ``features.py`` first. It
needs the official ``alphafold3`` package and its weights, so it runs on fuse, from the repository root
(``_common.py`` holds the paths and the run order)::

    cd /home/tae/boltz-cp && JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \\
        /home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python tools/parity/af3/model.py [batch ...]

With no argument it runs both batches. Copy the files back with::

    scp 'fuse:/mnt/fuse4_data/tae/streamfold-reference/model/*.npz' <local reference dir>/model/

Randomness. The official model takes two keys from the apply key with ``hk.next_rng_key``: the
trunk key (``model.py:275-276``) and the sampler key (``model.py:267``). The trunk splits one subkey per
pass and draws Gumbel noise for the MSA shuffle from it. The script records that noise and the
official permutation of every pass, as ``evoformer.py`` of this folder does. It records the sampler
key with ``jax.debug.callback`` and derives the sampler's draws from it (initial positions, the
rotation and translation draws of every step and sample, and the step noise), as ``diffusion.py`` of
this folder does. The official code runs unchanged: the two wrappers only add the records. No other
part of the forward draws random numbers: the template key feeds no computation, and the heads
have no dropout at inference.

Proof of the draws. The script replays the sampler from the derived draws with the official
denoiser, compiled for single calls, on the model's own trunk outputs. The replay gives the model's
samples to float32 rounding. Wrong draws give differences of order 1.

Spread. JAX compiles the whole forward as one program, and XLA's fusion changes float32 rounding.
Official AF3 can not run the whole model op by op: under ``jax.disable_jit`` its first atom gather
(``atom_cross_attention.py:279``, called from ``model.py:167``) fails the shape check of
``atom_layout.convert`` (``atom_layout.py:962``) on concrete inputs, which traced inputs skip. The script measures the
spread with a second official run instead, the *piecewise* run: the trunk, the denoiser, the
confidence head and the distogram head each compiled on their own, chained, with the same trunk key
and the same sampler draws. Both runs are official AF3. Their difference is the float32 noise of the
official model itself, and the tests judge the port against it.

The outputs derive from DeepMind's weights. Never commit them.
"""

import os
import sys
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from _common import GC, raw_params, reference_path, savez
from alphafold3.model import feat_batch, model
from alphafold3.model.components import utils
from alphafold3.model.network import (
    confidence_head,
    diffusion_head,
    distogram_head,
    evoformer,
    featurization,
)

GROUP = "model"
EVO = evoformer.Evoformer.Config()
CONF = confidence_head.ConfidenceHead.Config()
DIST = distogram_head.DistogramHead.Config()
KINDS = ("protein", "complex")
SEEDS = {"protein": 11, "complex": 12}
NUM_RECYCLES = 1
NUM_SAMPLES = 2
NUM_STEPS = 8
# The replay of the sampler on the model's own trunk outputs must match the model's samples to this
# relative difference. Wrong draws give differences of order 1.
REPLAY_TOLERANCE = 1e-3
CONFIDENCE_KEYS = ("predicted_lddt", "predicted_experimentally_resolved", "full_pde", "average_pde",
                   "full_pae", "tmscore_adjusted_pae_global", "tmscore_adjusted_pae_interface")

RECORDS = {"shuffle": [], "sampler_key": []}


# ------------------------------------------------------------------ recorded randomness

_OFFICIAL_SAMPLE_IDX = featurization.gumbel_argsort_sample_idx
_OFFICIAL_SAMPLE = diffusion_head.sample


def _record_shuffle(logits, gumbel, perm):
    RECORDS["shuffle"].append((np.asarray(logits), np.asarray(gumbel), np.asarray(perm)))


def recorded_gumbel_argsort_sample_idx(key, logits):
    """``featurization.py:90-117``, unchanged, plus a record of its noise and its result."""
    gumbel = featurization._padding_consistent_rng(jax.random.gumbel)(key, logits.shape)
    perm = _OFFICIAL_SAMPLE_IDX(key, logits)
    jax.debug.callback(_record_shuffle, logits, gumbel, perm, ordered=True)
    return perm


def _key_data(key):
    return jax.random.key_data(key) if jnp.issubdtype(key.dtype, jax.dtypes.prng_key) else key


def recorded_sample(denoising_step, batch, key, config):
    """``diffusion_head.sample`` (``diffusion_head.py:306-381``), unchanged, plus a record of its key."""
    jax.debug.callback(lambda k: RECORDS["sampler_key"].append(np.asarray(k)), _key_data(key), ordered=True)
    return _OFFICIAL_SAMPLE(denoising_step=denoising_step, batch=batch, key=key, config=config)


# shuffle_msa and Model._sample_diffusion look these functions up in their modules at call time.
featurization.gumbel_argsort_sample_idx = recorded_gumbel_argsort_sample_idx
diffusion_head.sample = recorded_sample


def reset_records():
    RECORDS["shuffle"].clear()
    RECORDS["sampler_key"].clear()


def shuffle_arrays():
    """The recorded shuffle draws, stacked by pass, checked against the official sort."""
    logits, gumbel, perm = (np.stack(x) for x in zip(*RECORDS["shuffle"], strict=True))
    for i in range(perm.shape[0]):
        num_rows = int((logits[i] > -1.0).sum())
        ours = np.argsort(-(logits[i] + gumbel[i]), kind="stable")
        if not np.array_equal(ours[:num_rows], perm[i, :num_rows]):
            raise AssertionError(f"pass {i}: the recorded noise does not reproduce the official order")
    return {"shuffle_logits": logits, "shuffle_gumbel": gumbel, "shuffle_perm": perm}


def sampler_draws(key, num_steps, num_samples, mask_shape):
    """The random draws of ``diffusion_head.sample`` (``diffusion_head.py:333-376``), in order.

    A copy of ``sampler_draws`` in ``diffusion.py``. ``hk.vmap`` maps the step over the per-sample
    keys, so each sample splits its own key once per step into (key, key_noise, key_aug), and
    ``random_augmentation`` splits key_aug into the rotation and translation keys (``diffusion_head.py:68-74``).
    """
    key, noise_key = jax.random.split(key)
    initial = jax.random.normal(noise_key, (num_samples,) + tuple(mask_shape) + (3,))
    keys = list(jax.random.split(key, num_samples))
    rotation, translation, noise = [], [], []
    for _ in range(num_steps):
        rot, trans, eps = [], [], []
        for s in range(num_samples):
            keys[s], key_noise, key_aug = jax.random.split(keys[s], 3)
            rotation_key, translation_key = jax.random.split(key_aug)
            rot.append(jax.random.normal(rotation_key, shape=(2, 3)))
            trans.append(jax.random.normal(translation_key, shape=(3,)))
            eps.append(jax.random.normal(key_noise, tuple(mask_shape) + (3,)))
        rotation.append(jnp.stack(rot))
        translation.append(jnp.stack(trans))
        noise.append(jnp.stack(eps))
    return {k: np.asarray(v) for k, v in {
        "initial": initial, "rotation_draws": jnp.stack(rotation), "translation": jnp.stack(translation),
        "noise": jnp.stack(noise)}.items()}


# ------------------------------------------------------------------ modules


class Scope(hk.Module):
    """A named Haiku scope that runs ``fn`` inside it, so parameter names match the official tree."""

    def __init__(self, name, fn):
        super().__init__(name=name)
        self._fn = fn

    def __call__(self, *args):
        return self._fn(*args)


class Diffuser(hk.Module):
    """``diffuser`` with the head built in the constructor, as ``model.py:241-247`` does. Haiku then
    names the head ``diffuser/~/diffusion_head``, like the released parameters."""

    def __init__(self):
        super().__init__(name="diffuser")
        self.head = diffusion_head.DiffusionHead(diffusion_head.DiffusionHead.Config(), GC)

    def __call__(self, fn):
        return fn(self.head)


class TrunkModel(model.Model):
    """``Model.__call__`` (``model.py:272-319``) up to the end of the recycling loop, line by line.

    It draws its trunk key with ``hk.next_rng_key`` as the whole model does, so the same apply key
    gives the same Gumbel noise.
    """

    def __call__(self, batch, key=None):
        if key is None:
            key = hk.next_rng_key()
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
            embeddings, _ = hk.fori_loop(0, self.config.num_recycles + 1, recycle_body, (embeddings, key))
        return embeddings


def model_config_for(num_recycles=NUM_RECYCLES, num_samples=NUM_SAMPLES, num_steps=NUM_STEPS):
    """The official config with a short schedule: ``Model.Config`` (``model.py:233-239``)."""
    head = diffusion_head.DiffusionHead.Config(
        eval=diffusion_head.SampleConfig(steps=num_steps, num_samples=num_samples))
    return model.Model.Config(global_config=GC, num_recycles=num_recycles, return_embeddings=True,
                              return_distogram=True, heads=model.Model.HeadsConfig(diffusion=head))


# ------------------------------------------------------------------ running


def bind(case, fn, *example):
    """``fn`` under ``hk.transform``, compiled, with the official float32 parameters it asks for.

    The inputs are traced, as the official runner traces them. The returned function takes the
    apply key first, as ``forward_fn.apply`` does.
    """
    f = hk.transform(fn)
    wanted = jax.eval_shape(f.init, jax.random.PRNGKey(0), *example)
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
    apply = jax.jit(f.apply)
    count = sum(len(v) for v in params.values())

    def call(key, *inputs, quiet=False):
        start = time.time()
        out = jax.tree.map(np.asarray, apply(params, key, *inputs))
        jax.effects_barrier()
        if not quiet:
            print(f"{case}: {count} parameter tensors, {time.time() - start:.1f} s", flush=True)
        return out

    return call


def rel_diff(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.nanmax(np.abs(a - b)) / max(np.nanmax(np.abs(b)), 1e-30))


def load_batch(kind):
    """The features group's batch, copied next to these references, without its layout strings."""
    path = reference_path("features", f"{kind}_batch")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run tools/parity/af3/features.py first")
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    savez(GROUP, f"{kind}_batch", **arrays)
    return {k: v for k, v in arrays.items() if not k.startswith(("layout_", "padded_"))}


def scores(batch, confidence):
    """pTM, ipTM, their average, the ranking confidence and the chain-pair ipTM of every sample.

    ``Model.get_inference_result`` (``model.py:384-420`` and ``453-458``), with the official helpers.
    """
    num_tokens = int(batch["seq_length"])
    frames_mask = np.asarray(batch["frames_mask"])
    pae_single_mask = np.tile(frames_mask[:, None], [1, frames_mask.shape[0]])
    asym_id = np.asarray(batch["asym_id"])
    kwargs = {"result": confidence, "num_tokens": num_tokens, "asym_id": asym_id[:num_tokens],
              "pae_single_mask": pae_single_mask}
    ptm = model._compute_ptm(**kwargs, interface=False)
    iptm = model._compute_ptm(**kwargs, interface=True)
    ptm_iptm_average = 0.8 * iptm + 0.2 * ptm
    ranking_confidence = ptm_iptm_average if len(np.unique(asym_id[:num_tokens])) > 1 else ptm
    chain_pair_iptm = model._compute_chain_pair_iptm(
        num_tokens=num_tokens, asym_ids=asym_id, mask=pae_single_mask,
        tm_adjusted_pae=confidence["tmscore_adjusted_pae_interface"])
    return {"ptm": ptm, "iptm": iptm, "ptm_iptm_average": ptm_iptm_average,
            "ranking_confidence": ranking_confidence, "chain_pair_iptm": chain_pair_iptm}


def flatten(out):
    """The model output as flat arrays, keyed like the official result."""
    flat = {"atom_positions": out["diffusion_samples"]["atom_positions"],
            "mask": out["diffusion_samples"]["mask"],
            "single_embeddings": out["single_embeddings"], "pair_embeddings": out["pair_embeddings"]}
    flat.update({k: out[k] for k in CONFIDENCE_KEYS})
    flat.update({k: out["distogram"][k] for k in ("bin_edges", "contact_probs", "distogram")})
    return flat


# ------------------------------------------------------------------ the official sampler, replayed


def rotation_from_draws(v):
    """``random_rotation`` (``diffusion_head.py:42-50``) with the normal draws given."""
    v0, v1 = v[0], v[1]
    e0 = v0 / jnp.maximum(1e-10, jnp.linalg.norm(v0))
    v1 = v1 - e0 * jnp.dot(v1, e0, precision=jax.lax.Precision.HIGHEST)
    e1 = v1 / jnp.maximum(1e-10, jnp.linalg.norm(v1))
    e2 = jnp.cross(e0, e1)
    return jnp.stack([e0, e1, e2])


@jax.jit
def augmentation_from_draws(positions, mask, v, translation):
    """``random_augmentation`` (``diffusion_head.py:53-85``) with the draws given."""
    center = utils.mask_mean(mask[..., None], positions, axis=(-2, -3), keepdims=True, eps=1e-6)
    rot = rotation_from_draws(v)
    augmented = jnp.einsum("...i,ij->...j", positions - center, rot, precision=jax.lax.Precision.HIGHEST) \
        + translation
    return augmented * mask[..., None]


def replay_sampler(denoise, mask, draws, num_steps, num_samples):
    """``sample`` (``diffusion_head.py:333-376``) step by step from the given draws.

    ``denoise(positions_noisy, t_hat)`` is the official denoiser compiled for one call. Returns the
    positions after every step, ``(num_steps, num_samples, N, 24, 3)``.
    """
    config = diffusion_head.SampleConfig(steps=num_steps, num_samples=num_samples)
    levels = np.asarray(jax.jit(lambda: diffusion_head.noise_schedule(jnp.linspace(0, 1, num_steps + 1)))())
    positions = jnp.asarray(draws["initial"]) * levels[0]
    noise_level_prev = jnp.asarray(levels[0])
    trajectory = []
    for step in range(num_steps):
        noise_level = jnp.asarray(levels[step + 1])
        outs = []
        for s in range(num_samples):
            pos = augmentation_from_draws(positions[s], mask, draws["rotation_draws"][step, s],
                                          draws["translation"][step, s])
            gamma = config.gamma_0 * (noise_level > config.gamma_min)
            t_hat = noise_level_prev * (1 + gamma)
            noise_scale = config.noise_scale * jnp.sqrt(jnp.maximum(t_hat**2 - noise_level_prev**2, 0.0))
            positions_noisy = pos + noise_scale * draws["noise"][step, s]
            positions_denoised = denoise(np.asarray(positions_noisy), np.asarray(t_hat))
            grad = (positions_noisy - positions_denoised) / t_hat
            d_t = noise_level - t_hat
            outs.append(positions_noisy + config.step_scale * d_t * grad)
        positions = jnp.stack(outs)
        noise_level_prev = noise_level
        trajectory.append(np.asarray(positions))
    return np.stack(trajectory)


# ------------------------------------------------------------------ cases


class Pieces:
    """The official modules compiled one by one, for the piecewise run."""

    def __init__(self, batch, config):
        n = batch["seq_mask"].shape[0]
        emb = {"single": np.zeros((n, EVO.seq_channel), np.float32),
               "pair": np.zeros((n, n, EVO.pair_channel), np.float32),
               "target_feat": np.zeros((n, 447), np.float32)}
        positions = np.zeros((n, 24, 3), np.float32)

        def trunk(batch):
            return TrunkModel(config)(batch)

        def denoiser(batch, emb, positions_noisy, noise_level):
            b = feat_batch.Batch.from_data_dict(batch)
            return Diffuser()(lambda head: head(positions_noisy, noise_level, b, emb, True))

        def confidence(batch, positions, emb):
            b = feat_batch.Batch.from_data_dict(batch)
            return Scope("diffuser", lambda: confidence_head.ConfidenceHead(CONF, GC)(
                dense_atom_positions=positions, embeddings=emb, seq_mask=b.token_features.mask,
                token_atoms_to_pseudo_beta=b.pseudo_beta_info.token_atoms_to_pseudo_beta,
                asym_id=b.token_features.asym_id))()

        def distogram(batch, pair):
            b = feat_batch.Batch.from_data_dict(batch)
            return Scope("diffuser", lambda: distogram_head.DistogramHead(DIST, GC)(
                b, {"pair": pair}, return_distogram=True))()

        def target_feat(batch):
            b = feat_batch.Batch.from_data_dict(batch)
            return Scope("diffuser", lambda: model.create_target_feat_embedding(b, EVO, GC))()

        self.trunk = bind("piecewise/trunk", trunk, batch)
        self.denoiser = bind("piecewise/denoiser", denoiser, batch, emb, positions, np.float32(1.0))
        self.confidence = bind("piecewise/confidence_head", confidence, batch, positions, emb)
        self.distogram = bind("piecewise/distogram_head", distogram, batch, emb["pair"])
        self.target_feat = bind("piecewise/target_feat", target_feat, batch)


def case_model(kind, batch):
    seed = SEEDS[kind]
    rng = jax.random.PRNGKey(seed)
    config = model_config_for()
    mask = np.asarray(batch["pred_dense_atom_mask"])

    # The whole official forward, compiled, as the runner calls it.
    forward = bind(f"{kind}/model", lambda batch: model.Model(config)(batch), batch)
    reset_records()
    out = forward(rng, batch)
    shuffle = shuffle_arrays()
    if shuffle["shuffle_gumbel"].shape[0] != NUM_RECYCLES + 1 or len(RECORDS["sampler_key"]) != 1:
        raise AssertionError(f"recorded {shuffle['shuffle_gumbel'].shape[0]} shuffles and "
                             f"{len(RECORDS['sampler_key'])} sampler keys")
    sampler_key = RECORDS["sampler_key"][0]
    draws = sampler_draws(jnp.asarray(sampler_key), NUM_STEPS, NUM_SAMPLES, mask.shape)
    official = flatten(out)
    official.update(scores(batch, {k: out[k] for k in CONFIDENCE_KEYS}))

    pieces = Pieces(batch, config)
    target_feat = pieces.target_feat(rng, batch)
    denoise_calls = 0

    def denoiser_for(emb):
        def denoise(positions_noisy, t_hat):
            nonlocal denoise_calls
            denoise_calls += 1
            return pieces.denoiser(rng, batch, emb, positions_noisy, np.float32(t_hat), quiet=True)
        return denoise

    # Proof of the draws: the sampler replayed on the model's own trunk outputs.
    model_emb = {"single": out["single_embeddings"], "pair": out["pair_embeddings"], "target_feat": target_feat}
    replay = replay_sampler(denoiser_for(model_emb), mask, draws, NUM_STEPS, NUM_SAMPLES)
    replay_rel = rel_diff(replay[-1], official["atom_positions"])
    print(f"  {kind}: sampler replay on the model's trunk outputs vs the model: rel {replay_rel:.2e}", flush=True)
    if replay_rel > REPLAY_TOLERANCE:
        raise AssertionError("the derived sampler draws do not reproduce the official samples")

    # The piecewise run: every module compiled on its own, same trunk key, same sampler draws.
    reset_records()
    trunk = pieces.trunk(rng, batch)
    piece_shuffle = shuffle_arrays()
    if not np.array_equal(piece_shuffle["shuffle_gumbel"], shuffle["shuffle_gumbel"]):
        raise AssertionError("the piecewise trunk drew other Gumbel noise")
    emb = {"single": trunk["single"], "pair": trunk["pair"], "target_feat": trunk["target_feat"]}
    trajectory = replay_sampler(denoiser_for(emb), mask, draws, NUM_STEPS, NUM_SAMPLES)
    per_sample = [pieces.confidence(rng, batch, positions, emb) for positions in trajectory[-1]]
    confidence = {k: np.stack([c[k] for c in per_sample]) for k in CONFIDENCE_KEYS}
    distogram = pieces.distogram(rng, batch, trunk["pair"])
    piecewise = {"atom_positions": trajectory[-1], "mask": np.tile(mask[None], (NUM_SAMPLES, 1, 1)),
                 "single_embeddings": trunk["single"], "pair_embeddings": trunk["pair"], **confidence,
                 **{k: distogram[k] for k in ("bin_edges", "contact_probs", "distogram")}}
    piecewise.update(scores(batch, confidence))
    print(f"  {kind}: {denoise_calls} single denoiser calls", flush=True)
    for key in official:
        print(f"  {kind}: piecewise vs whole model {key}: rel {rel_diff(piecewise[key], official[key]):.2e}",
              flush=True)
    print(f"  {kind}: pTM {official['ptm']} ipTM {official['iptm']} ranking {official['ranking_confidence']}",
          flush=True)

    arrays = {"in_seed": np.array(seed), "in_rng_key": np.asarray(rng), "num_recycles": np.array(NUM_RECYCLES),
              "num_samples": np.array(NUM_SAMPLES), "num_steps": np.array(NUM_STEPS),
              "num_msa": np.array(EVO.num_msa), "draw_sampler_key": sampler_key}
    arrays.update({f"draw_{k}": v for k, v in shuffle.items()})
    arrays.update({f"draw_{k}": v for k, v in draws.items()})
    arrays.update({f"out_{k}": v for k, v in official.items()})
    arrays.update({f"piecewise_{k}": v for k, v in piecewise.items()})
    arrays["piecewise_trajectory"] = trajectory
    arrays["replay_model_trunk_trajectory"] = replay
    arrays["aux_target_feat"] = target_feat
    savez(GROUP, f"{kind}_model", **arrays)
    print(f"  saved {kind}_model.npz", flush=True)


def main(kinds):
    unknown = set(kinds) - set(KINDS)
    if unknown:
        raise SystemExit(f"unknown batches {sorted(unknown)}; known {KINDS}")
    print(f"jax {jax.__version__}, devices {jax.devices()}, batches {kinds}", flush=True)
    for kind in kinds:
        case_model(kind, load_batch(kind))


if __name__ == "__main__":
    main(sys.argv[1:] or list(KINDS))
