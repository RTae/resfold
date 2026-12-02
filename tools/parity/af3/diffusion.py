"""Official AlphaFold 3 reference outputs for the diffusion group.

This script runs the official diffusion head of ``model/network/diffusion_head.py``, its noise
embedding (``noise_level_embeddings.py``) and its transformer (``diffusion_transformer.py``) at
revision c0f97ed (Apache 2.0) on CPU with the float32 policy, and saves inputs and outputs as
``.npz`` files. It needs the official ``alphafold3`` package and its weights, so it runs on fuse,
from the repository root (``_common.py`` holds the paths and the run order)::

    cd /home/tae/boltz-cp && JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \\
        /home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python tools/parity/af3/diffusion.py [case ...]

The batches are the ``protein`` and ``complex`` batches that ``features.py`` built with the official
featurisation pipeline. This script reads them from the features folder under the reading root and
saves a copy in its own folder, so the diffusion tests need only this group. Run ``features.py``
first. Copy the files back with::

    scp 'fuse:/mnt/fuse4_data/tae/streamfold-reference/diffusion/*.npz' <local reference dir>/diffusion/

The sampler case draws its random numbers from a JAX key, as the official sampler does, and dumps
every draw: the initial positions, the rotation and translation draws of the augmentation, and the
step noise. It then replays the sampler from these draws with the official denoiser and checks that
the replay gives the official samples, which proves that the dumped draws are the ones used.

Two long cases run only when named, on the protein batch, best as a CPU Slurm step: ``sampler_full``
(the official 200 steps and 5 samples on the random trunk outputs) and ``sampler_full_real`` (the same
on the trunk outputs of the full official model, 10 recycles). They save the replay trajectory of
every step. Over 200 steps official AF3 does not reproduce its own replay to float32 rounding, so
these cases report that difference and do not assert it.

The outputs derive from DeepMind's weights. Never commit them.
"""

import functools
import os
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
from alphafold3.model.network import (
    atom_cross_attention,
    diffusion_head,
    diffusion_transformer,
    evoformer,
    noise_level_embeddings,
)

GROUP = "diffusion"
EVO = evoformer.Evoformer.Config()
HEAD = diffusion_head.DiffusionHead.Config()
SIGMA_DATA = diffusion_head.SIGMA_DATA
KINDS = ("protein", "complex")
# The noise levels of the single denoiser calls: one of a late sampler step and one of an early step.
NOISE_LEVELS = (3.0, 400.0)
SAMPLER_STEPS = 4
SAMPLER_SAMPLES = 2
SAMPLER_SEED = 42


class Head(diffusion_head.DiffusionHead):
    """The official head with extra entry points named like ``__call__``, so every parameter keeps
    its official name under ``diffuser/~/diffusion_head``."""

    @hk.name_like("__call__")
    def conditioning(self, batch, embeddings, noise_level):
        return self._conditioning(batch=batch, embeddings=embeddings, noise_level=noise_level,
                                  use_conditioning=True)

    @hk.name_like("__call__")
    def transformer(self, act, mask, single_cond, pair_cond):
        return diffusion_transformer.Transformer(self.config.transformer, self.global_config)(
            act=act, mask=mask, single_cond=single_cond, pair_cond=pair_cond)

    @hk.name_like("__call__")
    def traced(self, positions_noisy, noise_level, batch, embeddings):
        """A copy of ``DiffusionHead.__call__`` (diffusion_head.py:221-303) that keeps intermediates."""
        out = {}
        with utils.bfloat16_context():
            trunk_single_cond, trunk_pair_cond = self._conditioning(
                batch=batch, embeddings=embeddings, noise_level=noise_level, use_conditioning=True)
            out["single_cond"], out["pair_cond"] = trunk_single_cond, trunk_pair_cond
            sequence_mask = batch.token_features.mask
            atom_mask = batch.predicted_structure_info.atom_mask
            act = positions_noisy * atom_mask[..., None]
            act = act / jnp.sqrt(noise_level**2 + SIGMA_DATA**2)
            out["token_atoms_act"] = act
            enc = atom_cross_attention.atom_cross_att_encoder(
                token_atoms_act=act, trunk_single_cond=embeddings["single"], trunk_pair_cond=trunk_pair_cond,
                config=self.config, global_config=self.global_config, batch=batch, name="diffusion")
            act = enc.token_act
            out["enc_token_act"] = act
            act = jnp.asarray(act, dtype=jnp.float32)
            act += hm.Linear(act.shape[-1], precision="highest", initializer=self.global_config.final_init,
                             name="single_cond_embedding_projection")(
                hm.LayerNorm(use_fast_variance=False, create_offset=False,
                             name="single_cond_embedding_norm")(trunk_single_cond))
            out["transformer_input"] = act
            act = jnp.asarray(act, dtype=jnp.float32)
            trunk_single_cond = jnp.asarray(trunk_single_cond, dtype=jnp.float32)
            trunk_pair_cond = jnp.asarray(trunk_pair_cond, dtype=jnp.float32)
            sequence_mask = jnp.asarray(sequence_mask, dtype=jnp.float32)
            transformer = diffusion_transformer.Transformer(self.config.transformer, self.global_config)
            act = transformer(act=act, single_cond=trunk_single_cond, mask=sequence_mask, pair_cond=trunk_pair_cond)
            out["transformer_output"] = act
            act = hm.LayerNorm(use_fast_variance=False, create_offset=False, name="output_norm")(act)
            out["output_norm"] = act
            position_update = atom_cross_attention.atom_cross_att_decoder(
                token_act=act, enc=enc, config=self.config, global_config=self.global_config, batch=batch,
                name="diffusion")
            out["position_update"] = position_update
            skip_scaling = SIGMA_DATA**2 / (noise_level**2 + SIGMA_DATA**2)
            out_scaling = noise_level * SIGMA_DATA / jnp.sqrt(noise_level**2 + SIGMA_DATA**2)
        out["positions_denoised"] = (skip_scaling * positions_noisy + out_scaling * position_update) \
            * atom_mask[..., None]
        return out


class Diffuser(hk.Module):
    """``diffuser`` with the head built in the constructor, as model.py:241-247 does. Haiku then
    names the head ``diffuser/~/diffusion_head``, like the released parameters."""

    def __init__(self):
        super().__init__(name="diffuser")
        self.head = Head(HEAD, GC)

    def __call__(self, fn):
        return fn(self.head)


def bind(case, fn, *example, quiet=False):
    """``fn`` under ``hk.transform`` with the official float32 parameters it asks for, compiled.

    The inputs are traced, as the official runner traces them. With concrete inputs,
    atom_layout.convert runs a shape check that atom_cross_attention.py:279-283 fails.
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

    def call(*inputs):
        start = time.time()
        out = jax.tree.map(np.asarray, apply(params, jax.random.PRNGKey(0), *inputs))
        if not quiet:
            print(f"{case}: {count} parameter tensors, {time.time() - start:.1f} s", flush=True)
        return out

    return call


def save(name, inputs, outputs):
    arrays = {f"in_{k}": np.asarray(v) for k, v in inputs.items()}
    arrays.update({f"out_{k}": np.asarray(v) for k, v in outputs.items()})
    savez(GROUP, name, **arrays)
    floats = [np.abs(v).max() for v in outputs.values() if np.asarray(v).dtype.kind == "f" and np.asarray(v).size]
    scale = max(floats) if floats else 0.0
    print(f"  saved {name}.npz, output max abs {scale:.4g}", flush=True)


def normal(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


def rel_diff(a, b):
    a, b = np.asarray(a, np.float64), np.asarray(b, np.float64)
    return float(np.abs(a - b).max() / max(np.abs(b).max(), 1e-30))


# ------------------------------------------------------------------ batches and trunk embeddings


def load_batch(kind):
    """The official batch that ``features.py`` saved. The layout arrays it added stay in the copy."""
    path = reference_path("features", f"{kind}_batch")
    if not os.path.exists(path):
        raise SystemExit(f"missing {path}: run tools/parity/af3/features.py first")
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    savez(GROUP, f"{kind}_batch", **arrays)
    extras = ("layout_chain_id", "layout_res_id", "layout_atom_name", "padded_num_atoms", "padded_num_tokens")
    return {k: v for k, v in arrays.items() if k not in extras}


def trunk_embeddings(kind, batch, seed=0):
    """Random trunk outputs and the official 447-channel target features (model.py:283-313)."""
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]

    def fn(batch):
        b = feat_batch.Batch.from_data_dict(batch)
        return Diffuser()(lambda head: model.create_target_feat_embedding(b, EVO, GC))

    target_feat = bind("create_target_feat_embedding", fn, batch)(batch)
    return {
        "single": normal(rng, n, EVO.seq_channel) * 2.0,
        "pair": normal(rng, n, n, EVO.pair_channel) * 3.0,
        "target_feat": target_feat,
    }


def model_embeddings(kind, batch, emb):
    """The trunk outputs of the full official model (``model.py:272-353``, 10 recycles), in place of
    the random ones. The model also samples and scores structures, which this script discards."""
    config = model.Model.Config(global_config=GC, return_embeddings=True)

    def fn(batch):
        return model.Model(config)(batch)

    start = time.time()
    out = bind("model", fn, batch)(batch)
    print(f"  {kind}: official model forward in {time.time() - start:.0f} s", flush=True)
    return {"single": out["single_embeddings"], "pair": out["pair_embeddings"], "target_feat": emb["target_feat"]}


def noisy_positions(batch, noise_level, seed):
    """A compact chain of atoms plus noise of the given level. Noise also lands on masked atoms,
    as it does in the sampler (diffusion_head.py:348-349)."""
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]
    mask = np.asarray(batch["pred_dense_atom_mask"], bool)
    steps = rng.standard_normal((n, 3))
    steps *= 3.8 / np.linalg.norm(steps, axis=-1, keepdims=True)
    trace = np.cumsum(steps, axis=0)
    trace -= trace.mean(0)
    offsets = rng.standard_normal((n, 24, 3))
    offsets *= 1.5 / np.linalg.norm(offsets, axis=-1, keepdims=True)
    clean = (trace[:, None, :] + offsets) * mask[..., None]
    return (clean + noise_level * rng.standard_normal((n, 24, 3))).astype(np.float32)


# ------------------------------------------------------------------ sampler draws


def sampler_draws(key, num_steps, num_samples, mask_shape):
    """The random draws of ``diffusion_head.sample`` (diffusion_head.py:333-376), in order.

    ``hk.vmap`` maps the step over the per-sample keys, so each sample splits its own key once per
    step into (key, key_noise, key_aug), and ``random_augmentation`` splits key_aug into the rotation
    and translation keys (diffusion_head.py:68-74).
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


def rotation_from_draws(v):
    """``random_rotation`` (diffusion_head.py:42-50) with the normal draws given."""
    v0, v1 = v[0], v[1]
    e0 = v0 / jnp.maximum(1e-10, jnp.linalg.norm(v0))
    v1 = v1 - e0 * jnp.dot(v1, e0, precision=jax.lax.Precision.HIGHEST)
    e1 = v1 / jnp.maximum(1e-10, jnp.linalg.norm(v1))
    e2 = jnp.cross(e0, e1)
    return jnp.stack([e0, e1, e2])


def augmentation_from_draws(positions, mask, v, translation):
    """``random_augmentation`` (diffusion_head.py:53-85) with the draws given."""
    center = utils.mask_mean(mask[..., None], positions, axis=(-2, -3), keepdims=True, eps=1e-6)
    rot = rotation_from_draws(v)
    augmented = jnp.einsum("...i,ij->...j", positions - center, rot, precision=jax.lax.Precision.HIGHEST) \
        + translation
    return augmented * mask[..., None]


def noise_levels_for(num_steps):
    return np.asarray(jax.jit(lambda: diffusion_head.noise_schedule(jnp.linspace(0, 1, num_steps + 1)))())


# ------------------------------------------------------------------ cases


def case_noise():
    """Noise schedule, Fourier noise embedding, random rotation and augmentation."""
    levels = np.array([0.0064, 0.5, 1.0, 3.0, 16.0, 400.0, 2560.0, 4608.0], np.float32)
    embed = jax.jit(lambda x: noise_level_embeddings.noise_embeddings(sigma_scaled_noise_level=x / SIGMA_DATA))
    embeddings = np.stack([np.asarray(embed(jnp.asarray(level))) for level in levels])

    rng = np.random.default_rng(9)
    n = 12
    positions = normal(rng, n, 24, 3) * 20.0 + 5.0
    mask = rng.random((n, 24)) > 0.3
    mask[-3:] = False
    keys = jax.random.split(jax.random.PRNGKey(17), 6)
    draws, translations, rotations, augmented, replayed = [], [], [], [], []
    for key in keys:
        rotation_key, translation_key = jax.random.split(key)
        draws.append(np.asarray(jax.random.normal(rotation_key, shape=(2, 3))))
        translations.append(np.asarray(jax.random.normal(translation_key, shape=(3,))))
        rotations.append(np.asarray(jax.jit(diffusion_head.random_rotation)(rotation_key)))
        augmented.append(np.asarray(jax.jit(diffusion_head.random_augmentation)(key, positions, mask)))
        replayed.append(np.asarray(jax.jit(augmentation_from_draws)(positions, mask, draws[-1], translations[-1])))
    print(f"  augmentation replay vs official: rel {rel_diff(np.stack(replayed), np.stack(augmented)):.2e}")
    save("noise", {"noise_levels": levels, "positions": positions, "mask": mask,
                   "rotation_draws": np.stack(draws), "translation": np.stack(translations)},
         {"noise_embedding": embeddings, "schedule_200": noise_levels_for(200), "schedule_4": noise_levels_for(4),
          "rotation": np.stack(rotations), "augmented": np.stack(augmented)})


def case_conditioning(kind, batch, emb):
    def fn(batch, emb, noise_level):
        b = feat_batch.Batch.from_data_dict(batch)
        single_cond, pair_cond = Diffuser()(lambda head: head.conditioning(b, emb, noise_level))
        noise = noise_level_embeddings.noise_embeddings(sigma_scaled_noise_level=noise_level / SIGMA_DATA)
        return {"single_cond": single_cond, "pair_cond": pair_cond, "noise_embedding": noise}

    call = bind("conditioning", fn, batch, emb, np.float32(1.0))
    outs = [call(batch, emb, np.float32(level)) for level in NOISE_LEVELS]
    if not np.array_equal(outs[0]["pair_cond"], outs[1]["pair_cond"]):
        raise AssertionError("pair_cond depends on the noise level")
    save(f"{kind}_conditioning", {**{f"emb_{k}": v for k, v in emb.items()},
                                  "noise_level": np.array(NOISE_LEVELS, np.float32)},
         {"pair_cond": outs[0]["pair_cond"], "single_cond": np.stack([o["single_cond"] for o in outs]),
          "noise_embedding": np.stack([o["noise_embedding"] for o in outs])})


def case_transformer(kind, batch, seed=5):
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]
    inputs = {
        "act": normal(rng, n, HEAD.per_token_channels),
        "mask": np.asarray(batch["seq_mask"], np.float32),
        "single_cond": normal(rng, n, HEAD.conditioning.seq_channel),
        "pair_cond": normal(rng, n, n, HEAD.conditioning.pair_channel),
    }

    def fn(act, mask, single_cond, pair_cond):
        return Diffuser()(lambda head: head.transformer(act, mask, single_cond, pair_cond))

    out = bind("transformer", fn, *inputs.values())(*inputs.values())
    save(f"{kind}_transformer", inputs, {"act": out})


def denoiser(batch, emb):
    """The official ``DiffusionHead.__call__``, compiled once, for any positions and noise level."""
    def fn(batch, emb, positions_noisy, noise_level):
        b = feat_batch.Batch.from_data_dict(batch)
        return Diffuser()(lambda head: head(positions_noisy, noise_level, b, emb, True))

    n = batch["seq_mask"].shape[0]
    call = bind("denoiser", fn, batch, emb, np.zeros((n, 24, 3), np.float32), np.float32(1.0), quiet=True)
    return lambda positions_noisy, noise_level: call(batch, emb, positions_noisy, np.float32(noise_level))


def case_denoiser(kind, batch, emb, denoise):
    def fn(batch, emb, positions_noisy, noise_level):
        b = feat_batch.Batch.from_data_dict(batch)
        return Diffuser()(lambda head: head.traced(positions_noisy, noise_level, b, emb))

    n = batch["seq_mask"].shape[0]
    traced = bind("denoiser_traced", fn, batch, emb, np.zeros((n, 24, 3), np.float32), np.float32(1.0))
    positions, outs = [], []
    for i, level in enumerate(NOISE_LEVELS):
        positions.append(noisy_positions(batch, level, seed=20 + i))
        official = denoise(positions[-1], level)
        out = traced(batch, emb, positions[-1], np.float32(level))
        print(f"  noise level {level}: traced copy vs official rel {rel_diff(out['positions_denoised'], official):.2e}")
        out["positions_denoised"] = official
        outs.append(out)
    save(f"{kind}_denoiser", {**{f"emb_{k}": v for k, v in emb.items()},
                              "positions_noisy": np.stack(positions), "noise_level": np.array(NOISE_LEVELS, np.float32)},
         {k: np.stack([o[k] for o in outs]) for k in outs[0]})


def case_sampler(kind, batch, emb, denoise, num_steps=SAMPLER_STEPS, num_samples=SAMPLER_SAMPLES,
                 name="sampler", replay_tolerance=1e-3):
    key = jax.random.PRNGKey(SAMPLER_SEED)
    config = diffusion_head.SampleConfig(steps=num_steps, num_samples=num_samples)

    def fn(batch, emb, key):
        b = feat_batch.Batch.from_data_dict(batch)

        def inner(head):
            step = functools.partial(head, batch=b, embeddings=emb, use_conditioning=True)
            return diffusion_head.sample(denoising_step=step, batch=b, key=key, config=config)

        return Diffuser()(inner)

    official = bind(name, fn, batch, emb, key)(batch, emb, key)
    mask = np.asarray(batch["pred_dense_atom_mask"])
    draws = sampler_draws(key, num_steps, num_samples, mask.shape)
    levels = noise_levels_for(num_steps)

    # Replay diffusion_head.py:333-376 step by step from the dumped draws, with the official denoiser.
    positions = jnp.asarray(draws["initial"]) * levels[0]
    noise_level_prev = jnp.asarray(levels[0])
    trajectory, t_hats = [], []
    for step in range(num_steps):
        noise_level = jnp.asarray(levels[step + 1])
        outs = []
        for s in range(num_samples):
            pos = jax.jit(augmentation_from_draws)(positions[s], mask, draws["rotation_draws"][step, s],
                                                   draws["translation"][step, s])
            gamma = config.gamma_0 * (noise_level > config.gamma_min)
            t_hat = noise_level_prev * (1 + gamma)
            noise_scale = config.noise_scale * jnp.sqrt(jnp.maximum(t_hat**2 - noise_level_prev**2, 0.0))
            positions_noisy = pos + noise_scale * draws["noise"][step, s]
            positions_denoised = denoise(np.asarray(positions_noisy), np.asarray(t_hat))
            grad = (positions_noisy - positions_denoised) / t_hat
            d_t = noise_level - t_hat
            outs.append(positions_noisy + config.step_scale * d_t * grad)
        t_hats.append(np.asarray(t_hat))
        positions = jnp.stack(outs)
        noise_level_prev = noise_level
        trajectory.append(np.asarray(positions))
    replay = trajectory[-1]
    diff = rel_diff(replay, official["atom_positions"])
    print(f"  sampler replay vs official: rel {diff:.2e}", flush=True)
    # Wrong draws give differences of order 1. With replay_tolerance None the difference is only
    # reported: over 200 steps official AF3 drifts from its own replay (6.7e-2 relative, measured on the
    # random trunk outputs), as the scanned sampler and the single denoiser calls round differently.
    # The short case checks the draw derivation, which is the same code.
    if replay_tolerance is not None and diff > replay_tolerance:
        raise AssertionError("the dumped draws do not reproduce the official sampler")
    save(f"{kind}_{name}",
         {**{f"emb_{k}": v for k, v in emb.items()}, "key": np.asarray(key), "num_steps": np.array(num_steps),
          "num_samples": np.array(num_samples), **{f"draw_{k}": v for k, v in draws.items()}},
         {"atom_positions": official["atom_positions"], "mask": official["mask"], "noise_levels": levels,
          "t_hat": np.stack(t_hats), "replay_trajectory": np.stack(trajectory)})


def main(selected):
    """Cases and batches to run.

    The long cases run only when named, and only on the protein batch. ``sampler_full`` runs the
    official 200 steps and 5 samples (about 1000 denoiser calls) on the random trunk outputs.
    ``sampler_full_real`` first runs the full official model for real trunk outputs, then samples.
    """
    default = {"noise", "conditioning", "transformer", "denoiser", "sampler"}
    long_cases = {"sampler_full", "sampler_full_real"}
    known = default | long_cases
    unknown = set(selected) - known - set(KINDS)
    if unknown:
        raise SystemExit(f"unknown arguments {sorted(unknown)}; cases {sorted(known)}, batches {KINDS}")
    cases = [c for c in selected if c in known] or sorted(default)
    kinds = [k for k in selected if k in KINDS] or list(KINDS)
    print(f"jax {jax.__version__}, devices {jax.devices()}, cases {cases}, batches {kinds}", flush=True)
    if "noise" in cases:
        case_noise()
    full = {"num_steps": HEAD.eval.steps, "num_samples": HEAD.eval.num_samples, "replay_tolerance": None}
    for kind in kinds:
        short = set(cases) - {"noise"} - long_cases
        long = set(cases) & long_cases if kind == "protein" else set()
        if not short and not long:
            continue
        batch = load_batch(kind)
        emb = trunk_embeddings(kind, batch)
        if "conditioning" in short:
            case_conditioning(kind, batch, emb)
        if "transformer" in short:
            case_transformer(kind, batch)
        if {"denoiser", "sampler"} & short or "sampler_full" in long:
            denoise = denoiser(batch, emb)
            if "denoiser" in short:
                case_denoiser(kind, batch, emb, denoise)
            if "sampler" in short:
                case_sampler(kind, batch, emb, denoise)
            if "sampler_full" in long:
                case_sampler(kind, batch, emb, denoise, name="sampler_full", **full)
        if "sampler_full_real" in long:
            real = model_embeddings(kind, batch, emb)
            case_sampler(kind, batch, real, denoiser(batch, real), name="sampler_full_real", **full)


if __name__ == "__main__":
    main(sys.argv[1:])
