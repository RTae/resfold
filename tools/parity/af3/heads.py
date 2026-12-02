"""Official AlphaFold 3 reference outputs for the heads group.

This script runs the official ``ConfidenceHead`` and ``DistogramHead`` (``model/network/confidence_head.py``
and ``model/network/distogram_head.py``, revision c0f97ed, Apache 2.0) on CPU with the float32 policy,
and derives pTM, ipTM and the chain-pair ipTM with the official ``model._compute_ptm`` and
``model._compute_chain_pair_iptm``. It saves inputs, outputs and intermediates as ``.npz`` files.

The input batches are the ``protein`` and ``complex`` batches of the features group
(``tools/parity/af3/features.py``), read from its folder under the reading root and copied
next to these references. The trunk pair and single embeddings and the sample positions are
random. The target features come from the official ``create_target_feat_embedding`` for the batch.

It needs the official ``alphafold3`` package and its weights, so it runs on fuse, from the repository root
(``_common.py`` holds the paths and the run order)::

    cd /home/tae/boltz-cp && JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \\
        /home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python tools/parity/af3/heads.py [batch ...]

With no argument it runs both batches. Copy the files back with::

    scp 'fuse:/mnt/fuse4_data/tae/streamfold-reference/heads/*.npz' <local reference dir>/heads/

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
from alphafold3.model.atom_layout import atom_layout
from alphafold3.model.network import confidence_head, distogram_head, evoformer, template_modules

GROUP = "heads"
EVO = evoformer.Evoformer.Config()
CONF = confidence_head.ConfidenceHead.Config()
DIST = distogram_head.DistogramHead.Config()


class Scope(hk.Module):
    """A named Haiku scope that runs ``fn`` inside it, so parameter names match the official tree."""

    def __init__(self, name, fn):
        super().__init__(name=name)
        self._fn = fn

    def __call__(self, *args):
        return self._fn(*args)


def run(case, fn, *inputs, eager=False):
    """Apply ``fn`` with the official parameters it asks for, cast to float32.

    A copy of ``run`` in ``features.py``: compiled, the inputs are traced, as the official runner traces
    them. With ``eager`` it runs op by op, as ``run`` in ``trunk.py`` does.
    """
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
    start = time.time()
    if eager:
        # disable_jit also runs hk.scan and layer_stack bodies op by op.
        with jax.disable_jit():
            out = f.apply(params, None, *inputs)
    else:
        out = jax.jit(f.apply)(params, None, *inputs)
    out = jax.tree.map(np.asarray, out)
    count = sum(len(v) for v in params.values())
    print(f"{case}{' (eager)' if eager else ''}: {count} parameter tensors, {time.time() - start:.1f} s",
          flush=True)
    return out


def save(name, inputs, outputs, extra=None):
    arrays = {f"in_{k}": np.asarray(v) for k, v in inputs.items()}
    arrays.update({f"out_{k}": np.asarray(v) for k, v in outputs.items()})
    arrays.update(extra or {})
    savez(GROUP, name, **arrays)
    floats = [np.nanmax(np.abs(v)) for v in outputs.values()
              if np.asarray(v).dtype.kind == "f" and v.size and not np.isnan(v).all()]
    scale = max(floats) if floats else 0.0
    print(f"  saved {name}.npz, output max abs {scale:.4g}", flush=True)


def normal(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


def load_batch(kind):
    """The features group's batch, without the saved layout strings, copied next to these references."""
    with np.load(reference_path("features", f"{kind}_batch")) as data:
        arrays = {k: data[k] for k in data.files}
    savez(GROUP, f"{kind}_batch", **arrays)
    return {k: v for k, v in arrays.items() if not k.startswith(("layout_", "padded_"))}


def random_sample(rng, n):
    """A random-walk chain of token centres, 3.8 A apart, with atoms 1.5 A around each centre.

    Pseudo-beta distances then span every bin of the confidence head's distogram features.
    """
    steps = rng.standard_normal((n, 3))
    steps *= 3.8 / np.linalg.norm(steps, axis=-1, keepdims=True)
    centres = np.cumsum(steps, axis=0)
    offsets = rng.standard_normal((n, 24, 3))
    offsets *= 1.5 / np.linalg.norm(offsets, axis=-1, keepdims=True)
    return (centres[:, None, :] + offsets).astype(np.float32)


# ------------------------------------------------------------------ cases


def case_bins():
    """The bin tables the heads build, compiled like the heads build them."""

    def fn():
        # confidence_head.py:180-191
        breaks = jnp.linspace(0.0, CONF.max_error_bin, CONF.num_bins - 1)
        step = breaks[1] - breaks[0]
        centers = breaks + step / 2
        pde_centers = jnp.concatenate([centers, centers[-1:] + step], axis=0)
        # confidence_head.py:211-220
        breaks = jnp.linspace(0.0, CONF.pae.max_error_bin, CONF.pae.num_bins - 1)
        step = breaks[1] - breaks[0]
        centers = breaks + step / 2
        pae_centers = jnp.concatenate([centers, centers[-1:] + step], axis=0)
        bin_width = 1.0 / CONF.num_plddt_bins  # confidence_head.py:254-255
        plddt_centers = jnp.arange(0.5 * bin_width, 1.0, bin_width)
        # distogram_head.py:74-82
        dist_breaks = jnp.linspace(DIST.first_break, DIST.last_break, DIST.num_bins - 1)
        bin_tops = jnp.append(dist_breaks, dist_breaks[-1] + (dist_breaks[-1] - dist_breaks[-2]))
        threshold = distogram_head._CONTACT_THRESHOLD + distogram_head._CONTACT_EPSILON
        is_contact_bin = 1.0 * (bin_tops <= threshold)
        cfg = CONF.dgram_features  # template_modules.py:56
        dgram_lower = jnp.linspace(cfg.min_bin, cfg.max_bin, cfg.num_bins)
        return {"pde_bin_centers": pde_centers, "pae_bin_centers": pae_centers,
                "plddt_bin_centers": plddt_centers, "distogram_breaks": dist_breaks,
                "is_contact_bin": is_contact_bin, "dgram_lower_breaks": dgram_lower}

    # The heads run compiled. Compiled, XLA rounds some breaks differently from op by op, where the
    # values are the correctly rounded ones.
    out = jax.tree.map(np.asarray, jax.jit(fn)())
    eager = jax.tree.map(np.asarray, fn())
    out.update({f"{k}_eager": v for k, v in eager.items()})
    save("bins", {}, out)


def target_feat_embedding(kind, batch):
    def fn(batch):
        b = feat_batch.Batch.from_data_dict(batch)
        return Scope("diffuser", lambda: model.create_target_feat_embedding(b, EVO, GC))()

    return run(f"{kind}/create_target_feat_embedding", fn, batch)


def confidence_fn(batch, dense_atom_positions, pair, single, target_feat):
    """The official head on one sample, with the intermediates it computes on the way."""
    b = feat_batch.Batch.from_data_dict(batch)
    captured = {}

    # Record intermediates of modules outside the layer stack. Modules inside it run in a scan
    # body, so they pass through untouched and no tracer leaks.
    def interceptor(method, args, kwargs, context):
        out = method(*args, **kwargs)
        name = context.module.module_name
        if context.method_name == "_embed_features":
            captured["embed_features"] = out
        elif context.method_name == "__call__" and name == "diffuser/confidence_head/logits_ln":
            captured["pair_after_stack"] = args[0]
        elif context.method_name == "__call__" and name == "diffuser/confidence_head/plddt_logits_ln":
            captured["single_after_stack"] = args[0]
        elif context.method_name == "__call__" and name.startswith("diffuser/confidence_head/"):
            leaf = name.rsplit("/", 1)[-1]
            if leaf in ("left_half_distance_logits", "pae_logits", "plddt_logits",
                        "experimentally_resolved_logits"):
                captured[leaf] = out
        return out

    def inner():
        head = confidence_head.ConfidenceHead(CONF, GC)
        with hk.experimental.intercept_methods(interceptor):
            return head(
                dense_atom_positions=dense_atom_positions,
                embeddings={"pair": pair, "single": single, "target_feat": target_feat},
                seq_mask=b.token_features.mask,
                token_atoms_to_pseudo_beta=b.pseudo_beta_info.token_atoms_to_pseudo_beta,
                asym_id=b.token_features.asym_id,
            )

    out = Scope("diffuser", inner)()
    # confidence_head.py:136, in float32 under bfloat16='none'.
    captured["pair_init"] = pair + captured["embed_features"]
    # The pseudo-beta positions and their distogram, as confidence_head.py:86-94 builds them.
    positions = atom_layout.convert(b.pseudo_beta_info.token_atoms_to_pseudo_beta, dense_atom_positions,
                                    layout_axes=(-3, -2))
    captured["pseudo_beta"] = positions
    captured["dgram"] = template_modules.dgram_from_positions(positions, CONF.dgram_features)
    return {**out, **captured}


def derive_ptm(kind, batch, out):
    """pTM, ipTM and chain-pair ipTM of one sample, by the official helpers (model.py:384-404, 453-458)."""
    num_tokens = int(batch["seq_length"])
    frames_mask = np.asarray(batch["frames_mask"])
    pae_single_mask = np.tile(frames_mask[:, None], [1, frames_mask.shape[0]])
    asym_id = np.asarray(batch["asym_id"])
    result = {k: out[k][None] for k in ("tmscore_adjusted_pae_global", "tmscore_adjusted_pae_interface")}
    ptm = model._compute_ptm(result=result, num_tokens=num_tokens, asym_id=asym_id[:num_tokens],
                             pae_single_mask=pae_single_mask, interface=False)
    iptm = model._compute_ptm(result=result, num_tokens=num_tokens, asym_id=asym_id[:num_tokens],
                              pae_single_mask=pae_single_mask, interface=True)
    out["ptm"] = ptm[0]
    out["iptm"] = iptm[0]
    out["ptm_iptm_average"] = (0.8 * iptm + 0.2 * ptm)[0]
    out["chain_pair_iptm"] = model._compute_chain_pair_iptm(
        num_tokens=num_tokens, asym_ids=asym_id, mask=pae_single_mask,
        tm_adjusted_pae=result["tmscore_adjusted_pae_interface"])[0]
    print(f"  {kind}: pTM {out['ptm']:.6f} ipTM {out['iptm']:.6f} chain-pair ipTM\n{out['chain_pair_iptm']}",
          flush=True)
    return out


def case_confidence_head(kind, batch, seed):
    """The head compiled, as the model runs it, and op by op, to measure the official float32 noise."""
    rng = np.random.default_rng(seed)
    n = batch["seq_mask"].shape[0]
    inputs = {
        "dense_atom_positions": random_sample(rng, n),
        "pair": normal(rng, n, n, EVO.pair_channel),
        "single": normal(rng, n, EVO.seq_channel),
        "target_feat": target_feat_embedding(kind, batch),
    }
    out = run(f"{kind}/confidence_head", confidence_fn, batch, *inputs.values())
    save(f"{kind}_confidence_head", inputs, derive_ptm(kind, batch, out))
    out = run(f"{kind}/confidence_head", confidence_fn, batch, *inputs.values(), eager=True)
    save(f"{kind}_confidence_head_eager", inputs, derive_ptm(kind, batch, out))
    return inputs


def case_distogram_head(kind, batch, pair):
    def fn(batch, pair):
        b = feat_batch.Batch.from_data_dict(batch)
        return Scope("diffuser", lambda: distogram_head.DistogramHead(DIST, GC)(
            b, {"pair": pair}, return_distogram=True))()

    out = run(f"{kind}/distogram_head", fn, batch, pair)
    save(f"{kind}_distogram_head", {"pair": pair}, out)


def main(kinds):
    print(f"jax {jax.__version__}, devices {jax.devices()}", flush=True)
    case_bins()
    for i, kind in enumerate(kinds):
        batch = load_batch(kind)
        inputs = case_confidence_head(kind, batch, seed=21 + i)
        case_distogram_head(kind, batch, inputs["pair"])


if __name__ == "__main__":
    main(sys.argv[1:] or ["protein", "complex"])
