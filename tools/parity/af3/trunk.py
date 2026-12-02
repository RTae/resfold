"""Official AlphaFold 3 reference outputs for the trunk group.

This script runs the official Haiku modules of ``model/network/modules.py`` and
``model/network/template_modules.py`` (revision c0f97ed, Apache 2.0) on CPU with the float32 policy,
and saves their inputs and outputs as ``.npz`` files. It needs the official ``alphafold3`` package
and its weights, so it runs on fuse, from the repository root (``_common.py`` holds the paths and the
run order)::

    cd /home/tae/boltz-cp && JAX_PLATFORMS=cpu OMP_NUM_THREADS=4 \\
        /home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python tools/parity/af3/trunk.py [case ...]

With no argument it runs every case. Copy the files back with::

    scp 'fuse:/mnt/fuse4_data/tae/streamfold-reference/trunk/*.npz' <local reference dir>/trunk/

The outputs derive from DeepMind's weights. Never commit them.
"""

import sys
import time

import haiku as hk
import jax
import jax.numpy as jnp
import numpy as np
from _common import GC, raw_params, savez
from alphafold3.jax import geometry
from alphafold3.model import features, protein_data_processing
from alphafold3.model.network import confidence_head, evoformer, modules, template_modules
from alphafold3.model.scoring import scoring

GROUP = "trunk"
TRUNK = "diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer"
MSA = "diffuser/evoformer/__layer_stack_no_per_layer/msa_stack"
TEMPLATE = "diffuser/evoformer/template_embedding"
TEMPLATE_ITER = f"{TEMPLATE}/single_template_embedding/__layer_stack_no_per_layer/template_embedding_iteration"
CONF = "diffuser/confidence_head/__layer_stack_no_per_layer/confidence_pairformer"

EVO = evoformer.Evoformer.Config()
CONF_CFG = confidence_head.ConfidenceHead.Config()

_PARAMS = None


def all_params():
    global _PARAMS
    if _PARAMS is None:
        _PARAMS = {s: {n: np.asarray(v) for n, v in leaves.items()} for s, leaves in raw_params().items()}
    return _PARAMS


def subtree(official, local, layer=None):
    """Official parameters under ``official``, renamed to ``local``, one layer, float32."""
    out = {}
    for scope, leaves in all_params().items():
        if scope == official or scope.startswith(official + "/"):
            name = local + scope[len(official):]
            out[name] = {k: jnp.asarray((v if layer is None else v[layer]).astype(np.float32))
                         for k, v in leaves.items()}
    if not out:
        raise KeyError(official)
    return out


def run(case, fn, official, local, layer, inputs, eager=False):
    """Apply ``fn`` with the official weights, compiled, or op by op when ``eager`` is set."""
    f = hk.transform(fn)
    params = subtree(official, local, layer)
    expected = jax.eval_shape(lambda: f.init(jax.random.PRNGKey(0), **inputs))
    want = {(s, n): tuple(v.shape) for s, leaves in expected.items() for n, v in leaves.items()}
    got = {(s, n): tuple(v.shape) for s, leaves in params.items() for n, v in leaves.items()}
    if want != got:
        raise ValueError(f"{case}: parameter mismatch\n missing {sorted(set(want) - set(got))}\n"
                         f" extra {sorted(set(got) - set(want))}\n"
                         f" shapes {[(k, want[k], got[k]) for k in want if k in got and want[k] != got[k]]}")
    start = time.time()
    if eager:
        # disable_jit also runs hk.scan and layer_stack bodies op by op.
        with jax.disable_jit():
            out = f.apply(params, None, **inputs)
    else:
        out = jax.jit(f.apply)(params, None, **inputs)
    out = jax.tree.map(np.asarray, out)
    print(f"{case}: {time.time() - start:.1f} s", flush=True)
    return out


def save(case, scope, layer, inputs, outputs):
    arrays = {f"in_{k}": np.asarray(v) for k, v in inputs.items()}
    arrays.update({f"out_{k}": np.asarray(v) for k, v in outputs.items()})
    arrays["scope"] = np.array(scope)
    arrays["layer"] = np.array(-1 if layer is None else layer)
    savez(GROUP, case, **arrays)
    scale = max(float(np.abs(v).max()) for v in outputs.values())
    print(f"  saved {case}.npz, output max abs {scale:.4g}", flush=True)


def token_mask(n, pad):
    mask = np.ones(n, np.float32)
    if pad:
        mask[n - pad:] = 0.0
    return mask


def normal(rng, *shape):
    return rng.standard_normal(shape).astype(np.float32)


# ---------------------------------------------------------------- single modules


def case_transition(case, official, name, layer, cfg, act):
    inputs = {"act": act}
    out = run(case, lambda act: modules.TransitionBlock(cfg, GC, name=name)(act),
              f"{official}/{name}", name, layer, inputs)
    save(case, f"{official}/{name}", layer, inputs, {"act": out})


def asymmetric_pair_mask(rng, m):
    """The padding mask with random holes, and the valid diagonal kept.

    A mask read along the wrong axis, or transposed once too often, then changes the result.
    """
    n = m.shape[0]
    pair_mask = np.outer(m, m) * (rng.random((n, n)) > 0.3).astype(np.float32)
    pair_mask[np.arange(n), np.arange(n)] = m
    return pair_mask


def case_triangle(case, official, name, layer, cfg, n=32, pad=5, seed=0, asymmetric=False):
    rng = np.random.default_rng(seed)
    m = token_mask(n, pad)
    mask = asymmetric_pair_mask(rng, m) if asymmetric else np.outer(m, m)
    inputs = {"act": normal(rng, n, n, 128), "mask": mask}
    out = run(case, lambda act, mask: modules.TriangleMultiplication(cfg, GC, name=name)(act, mask),
              f"{official}/{name}", name, layer, inputs)
    save(case, f"{official}/{name}", layer, inputs, {"act": out})


def case_grid(case, official, name, layer, transpose, asymmetric=False, n=32, pad=5, seed=0):
    rng = np.random.default_rng(seed)
    m = token_mask(n, pad)
    pair_mask = asymmetric_pair_mask(rng, m) if asymmetric else np.outer(m, m)
    inputs = {"act": normal(rng, n, n, 128), "pair_mask": pair_mask}
    cfg = EVO.pairformer.pair_attention

    def fn(act, pair_mask):
        return modules.GridSelfAttention(cfg, GC, transpose=transpose, name=name)(act, pair_mask)

    out = run(case, fn, f"{official}/{name}", name, layer, inputs)
    save(case, f"{official}/{name}", layer, inputs, {"act": out})


def msa_inputs(rng, s, n, pad):
    m = token_mask(n, pad)
    msa_mask = (rng.random((s, n)) > 0.15).astype(np.float32) * m
    msa_mask[0] = m
    return m, msa_mask


def case_msa_attention(case, layer, s=12, n=32, pad=5, seed=0):
    rng = np.random.default_rng(seed)
    _, msa_mask = msa_inputs(rng, s, n, pad)
    msa_mask[:, 3] = 0.0  # a key column masked in every row
    inputs = {"act": normal(rng, s, n, 64), "mask": msa_mask, "pair_act": normal(rng, n, n, 128)}
    cfg = EVO.msa_stack.msa_attention

    def fn(act, mask, pair_act):
        return modules.MSAAttention(cfg, GC, name="msa_attention1")(act, mask, pair_act)

    out = run(case, fn, f"{MSA}/msa_attention1", "msa_attention1", layer, inputs)
    save(case, f"{MSA}/msa_attention1", layer, inputs, {"act": out})


def case_outer_product_mean(case, layer, s=12, n=32, pad=5, seed=0):
    rng = np.random.default_rng(seed)
    _, msa_mask = msa_inputs(rng, s, n, pad)
    inputs = {"act": normal(rng, s, n, 64), "mask": msa_mask}
    cfg = EVO.msa_stack.outer_product_mean

    def fn(act, mask):
        return modules.OuterProductMean(cfg, GC, num_output_channel=128, name="outer_product_mean")(act, mask)

    out = run(case, fn, f"{MSA}/outer_product_mean", "outer_product_mean", layer, inputs)
    save(case, f"{MSA}/outer_product_mean", layer, inputs, {"act": out})


# ---------------------------------------------------------------- iterations


def case_pairformer(case, official, name, layer, cfg, n=32, pad=5, seed=0):
    rng = np.random.default_rng(seed)
    m = token_mask(n, pad)
    inputs = {"act": normal(rng, n, n, 128), "pair_mask": np.outer(m, m), "single_act": normal(rng, n, 384),
              "seq_mask": m}

    def fn(act, pair_mask, single_act, seq_mask):
        return modules.PairFormerIteration(cfg, GC, with_single=True, name=name)(
            act=act, pair_mask=pair_mask, single_act=single_act, seq_mask=seq_mask)

    pair, single = run(case, fn, official, name, layer, inputs)
    save(case, official, layer, inputs, {"pair": pair, "single": single})


def case_template_iteration(case, layer, n=32, pad=5, seed=0):
    rng = np.random.default_rng(seed)
    m = token_mask(n, pad)
    inputs = {"act": normal(rng, n, n, 64), "pair_mask": np.outer(m, m)}
    cfg = EVO.template.template_stack

    def fn(act, pair_mask):
        return modules.PairFormerIteration(cfg, GC, name="template_embedding_iteration")(act=act, pair_mask=pair_mask)

    out = run(case, fn, TEMPLATE_ITER, "template_embedding_iteration", layer, inputs)
    save(case, TEMPLATE_ITER, layer, inputs, {"act": out})


def case_evoformer(case, layer, s=12, n=32, pad=5, seed=0):
    rng = np.random.default_rng(seed)
    m, msa_mask = msa_inputs(rng, s, n, pad)
    inputs = {"msa": normal(rng, s, n, 64), "pair": normal(rng, n, n, 128), "msa_mask": msa_mask,
              "pair_mask": np.outer(m, m)}

    def fn(msa, pair, msa_mask, pair_mask):
        out = modules.EvoformerIteration(EVO.msa_stack, GC, name="msa_stack")(
            {"msa": msa, "pair": pair}, {"msa": msa_mask, "pair": pair_mask})
        return out["msa"], out["pair"]

    msa, pair = run(case, fn, MSA, "msa_stack", layer, inputs)
    save(case, MSA, layer, inputs, {"msa": msa, "pair": pair})


# ---------------------------------------------------------------- stacks


def case_pairformer_stack(case, official, name, cfg, n=16, pad=3, seed=0):
    rng = np.random.default_rng(seed)
    m = token_mask(n, pad)
    inputs = {"act": normal(rng, n, n, 128), "pair_mask": np.outer(m, m), "single_act": normal(rng, n, 384),
              "seq_mask": m}

    def fn(act, pair_mask, single_act, seq_mask):
        def body(x):
            pair, single = x
            return modules.PairFormerIteration(cfg, GC, with_single=True, name=name)(
                act=pair, pair_mask=pair_mask, single_act=single, seq_mask=seq_mask)
        return hk.experimental.layer_stack(cfg.num_layer)(body)((act, single_act))

    pair, single = run(case, fn, official, f"__layer_stack_no_per_layer/{name}", None, inputs)
    save(case, official, None, inputs, {"pair": pair, "single": single})


def case_msa_stack(case, s=8, n=16, pad=3, seed=0):
    rng = np.random.default_rng(seed)
    m, msa_mask = msa_inputs(rng, s, n, pad)
    inputs = {"msa": normal(rng, s, n, 64), "pair": normal(rng, n, n, 128), "msa_mask": msa_mask,
              "pair_mask": np.outer(m, m)}

    def fn(msa, pair, msa_mask, pair_mask):
        masks = {"msa": msa_mask, "pair": pair_mask}

        def body(x):
            return modules.EvoformerIteration(EVO.msa_stack, GC, name="msa_stack")(activations=x, masks=masks)

        out = hk.experimental.layer_stack(EVO.msa_stack.num_layer)(body)({"msa": msa, "pair": pair})
        return out["msa"], out["pair"]

    msa, pair = run(case, fn, MSA, "__layer_stack_no_per_layer/msa_stack", None, inputs)
    save(case, MSA, None, inputs, {"msa": msa, "pair": pair})


# ---------------------------------------------------------------- templates


def synthetic_templates(rng, n, pad, variant=None):
    """Two valid templates and two empty slots, shaped like ``features.Templates``.

    Empty slots are zero-filled, as ``features.py`` pads the template axis. Template 1 mixes
    protein, unknown, gap and nucleic residue types to exercise every row of the index tables.

    ``variant='one_valid'`` empties template 1 too, which leaves one valid template and three empty
    slots. ``variant='shared_residue'`` gives tokens 10 and 11 (protein chain) and tokens 22 and 23
    (nucleic chain of template 1) the same template residue, as ``features.py:840-843`` repeats the
    template data of an expanded residue for each of its tokens.
    """
    num_real = n - pad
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
    # Template 0: two residues missing, one residue without its CB.
    mask[0, 5:7] = False
    mask[0, 9, 4] = False
    aatype[0, 9] = 3
    # Template 1: unknown and gap residues in chain A, nucleic residues in chain B.
    aatype[1, 2] = 20
    aatype[1, 3] = 21
    aatype[1, 16:num_real] = rng.integers(22, 30, num_real - 16)
    mask[1, 16:num_real, :22] = True
    mask[1, 20, 12] = False  # a nucleic residue that loses one backbone-frame atom
    # Positions of masked atoms are nonzero, so the official zeroing step matters.
    positions[:2] += (~mask[:2, ..., None]) * rng.standard_normal((2, n, 24, 3)).astype(np.float32)
    if variant == "one_valid":
        aatype[1], positions[1], mask[1] = 0, 0.0, False
    elif variant == "shared_residue":
        for source, target in ((10, 11), (22, 23)):
            aatype[:, target], positions[:, target], mask[:, target] = (
                aatype[:, source], positions[:, source], mask[:, source])
    elif variant is not None:
        raise ValueError(variant)
    return aatype, positions, mask


def template_inputs(n=32, pad=5, seed=0, variant=None):
    rng = np.random.default_rng(seed)
    m = token_mask(n, pad)
    asym = np.zeros(n, np.int32)
    asym[:16] = 1
    asym[16:n - pad] = 2
    aatype, positions, mask = synthetic_templates(rng, n, pad, variant)
    return {
        "query_embedding": normal(rng, n, n, 128),
        "aatype": aatype,
        "atom_positions": positions,
        "atom_mask": mask,
        "padding_mask_2d": np.outer(m, m),
        "multichain_mask_2d": (asym[:, None] == asym[None, :]).astype(np.float32),
    }


def case_template_features(case, variant=None):
    """The template feature maps of ``template_modules.py:264-324``, before the Linears, op by op."""
    inputs = template_inputs(variant=variant)
    out = {k: [] for k in ("pseudo_beta", "pseudo_beta_mask_2d", "dgram", "unit_vector", "backbone_mask_2d")}
    for t in range(inputs["aatype"].shape[0]):
        aatype = jnp.asarray(inputs["aatype"][t])
        mask = jnp.asarray(inputs["atom_mask"][t])
        positions = jnp.asarray(inputs["atom_positions"][t]) * mask[..., None]
        multichain = jnp.asarray(inputs["multichain_mask_2d"])
        pb, pb_mask = scoring.pseudo_beta_fn(aatype, positions, mask)
        pb_mask_2d = pb_mask[:, None] * pb_mask[None, :] * multichain
        dgram = template_modules.dgram_from_positions(pb, EVO.template.dgram_features) * pb_mask_2d[..., None]
        group = jnp.take(protein_data_processing.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX, aatype, axis=0)
        rigid, bb_mask = template_modules.make_backbone_rigid(
            geometry.Vec3Array.from_array(positions), mask, group.astype(jnp.int32))
        uv = rigid[:, None].inverse().apply_to_point(rigid.translation).normalized()
        bb_mask_2d = bb_mask[:, None] * bb_mask[None, :] * multichain
        out["pseudo_beta"].append(pb)
        out["pseudo_beta_mask_2d"].append(pb_mask_2d)
        out["dgram"].append(dgram)
        out["unit_vector"].append(jnp.stack([uv.x, uv.y, uv.z], -1) * bb_mask_2d[..., None])
        out["backbone_mask_2d"].append(bb_mask_2d)
    out = {k: np.stack([np.asarray(x) for x in v]) for k, v in out.items()}
    out["restype_pseudobeta_index"] = np.asarray(protein_data_processing.RESTYPE_PSEUDOBETA_INDEX)
    out["restype_rigidgroup_dense_atom_idx"] = np.asarray(protein_data_processing.RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX)
    save(case, "template_modules.py:264-324", None, inputs, out)


def template_fn(query_embedding, aatype, atom_positions, atom_mask, padding_mask_2d, multichain_mask_2d):
    templates = features.Templates(aatype=aatype, atom_positions=atom_positions, atom_mask=atom_mask)
    return template_modules.TemplateEmbedding(EVO.template, GC)(
        query_embedding=query_embedding, templates=templates, padding_mask_2d=padding_mask_2d,
        multichain_mask_2d=multichain_mask_2d, key=jax.random.PRNGKey(0))


def single_template_fn(query_embedding, aatype, atom_positions, atom_mask, padding_mask_2d, multichain_mask_2d):
    templates = features.Templates(aatype=aatype[0], atom_positions=atom_positions[0], atom_mask=atom_mask[0])
    return template_modules.SingleTemplateEmbedding(EVO.template, GC)(
        query_embedding, templates, padding_mask_2d, multichain_mask_2d, jax.random.PRNGKey(0))


def case_template_embedding(case, eager=False, variant=None):
    inputs = template_inputs(variant=variant)
    out = run(case, template_fn, TEMPLATE, "template_embedding", None, inputs, eager=eager)
    save(case, TEMPLATE, None, inputs, {"act": out})


def case_single_template_embedding(case, eager=False):
    inputs = template_inputs()
    official = f"{TEMPLATE}/single_template_embedding"
    out = run(case, single_template_fn, official, "single_template_embedding", None, inputs, eager=eager)
    save(case, official, None, inputs, {"act": out})


def main():
    rng = np.random.default_rng(1)
    pf = EVO.pairformer
    cases = {
        "transition_pair_l0": lambda c: case_transition(c, TRUNK, "pair_transition", 0, pf.pair_transition,
                                                        normal(rng, 32, 32, 128)),
        "transition_single_l47": lambda c: case_transition(c, TRUNK, "single_transition", 47,
                                                           pf.single_transition, normal(rng, 32, 384)),
        "transition_msa_l2": lambda c: case_transition(c, MSA, "msa_transition", 2, EVO.msa_stack.msa_transition,
                                                       normal(rng, 12, 32, 64)),
        "tri_out_l0": lambda c: case_triangle(c, TRUNK, "triangle_multiplication_outgoing", 0,
                                              pf.triangle_multiplication_outgoing),
        "tri_in_l0": lambda c: case_triangle(c, TRUNK, "triangle_multiplication_incoming", 0,
                                             pf.triangle_multiplication_incoming),
        "tri_out_l40": lambda c: case_triangle(c, TRUNK, "triangle_multiplication_outgoing", 40,
                                               pf.triangle_multiplication_outgoing, seed=4),
        "tri_in_l40": lambda c: case_triangle(c, TRUNK, "triangle_multiplication_incoming", 40,
                                              pf.triangle_multiplication_incoming, seed=4),
        "tri_out_asym_l7": lambda c: case_triangle(c, TRUNK, "triangle_multiplication_outgoing", 7,
                                                   pf.triangle_multiplication_outgoing, seed=7, asymmetric=True),
        "tri_in_asym_l7": lambda c: case_triangle(c, TRUNK, "triangle_multiplication_incoming", 7,
                                                  pf.triangle_multiplication_incoming, seed=7, asymmetric=True),
        "grid_start_l0": lambda c: case_grid(c, TRUNK, "pair_attention1", 0, False),
        "grid_end_l0": lambda c: case_grid(c, TRUNK, "pair_attention2", 0, True),
        "grid_start_l40": lambda c: case_grid(c, TRUNK, "pair_attention1", 40, False, seed=4),
        "grid_end_l40": lambda c: case_grid(c, TRUNK, "pair_attention2", 40, True, seed=4),
        "grid_start_asym_l7": lambda c: case_grid(c, TRUNK, "pair_attention1", 7, False, asymmetric=True, seed=7),
        "grid_end_asym_l7": lambda c: case_grid(c, TRUNK, "pair_attention2", 7, True, asymmetric=True, seed=7),
        "msa_attention_l0": lambda c: case_msa_attention(c, 0),
        # Layer 3 of the MSA stack keeps its MSA-track weights at initialization (zero output
        # projections), because the Evoformer discards the MSA after the last layer.
        "msa_attention_l2": lambda c: case_msa_attention(c, 2, seed=3),
        "opm_l0": lambda c: case_outer_product_mean(c, 0),
        "opm_l3": lambda c: case_outer_product_mean(c, 3, seed=3),
        "pairformer_l0": lambda c: case_pairformer(c, TRUNK, "trunk_pairformer", 0, pf),
        "pairformer_l47": lambda c: case_pairformer(c, TRUNK, "trunk_pairformer", 47, pf, seed=47),
        # 130 tokens: grid attention runs rows in shards of 128 (modules.py:230-246), and the outer
        # product mean runs token chunks of 128 (modules.py:408-415), each with a remainder of 2.
        "pairformer_n130_l12": lambda c: case_pairformer(c, TRUNK, "trunk_pairformer", 12, pf, n=130, pad=7,
                                                         seed=12),
        "confidence_pairformer_l3": lambda c: case_pairformer(c, CONF, "confidence_pairformer", 3,
                                                              CONF_CFG.pairformer, seed=3),
        "template_iteration_l1": lambda c: case_template_iteration(c, 1),
        "evoformer_l0": lambda c: case_evoformer(c, 0),
        "evoformer_l3": lambda c: case_evoformer(c, 3, seed=3),
        "evoformer_n130_msa1_l1": lambda c: case_evoformer(c, 1, s=1, n=130, pad=7, seed=1),
        "pairformer_stack": lambda c: case_pairformer_stack(c, TRUNK, "trunk_pairformer", pf),
        "confidence_pairformer_stack": lambda c: case_pairformer_stack(c, CONF, "confidence_pairformer",
                                                                       CONF_CFG.pairformer, seed=5),
        "msa_stack": lambda c: case_msa_stack(c),
        "template_features": case_template_features,
        "template_features_shared_residue": lambda c: case_template_features(c, variant="shared_residue"),
        # Compiled, the official unit-vector features hold rounding residue on the diagonal, which
        # normalized() scales up (template_modules.py:309-311). Op by op, the diagonal is exactly zero.
        "single_template_embedding": case_single_template_embedding,
        "template_embedding": case_template_embedding,
        "single_template_embedding_eager": lambda c: case_single_template_embedding(c, eager=True),
        "template_embedding_eager": lambda c: case_template_embedding(c, eager=True),
        "template_embedding_one_valid_eager": lambda c: case_template_embedding(c, eager=True,
                                                                                variant="one_valid"),
        "template_embedding_shared_residue_eager": lambda c: case_template_embedding(c, eager=True,
                                                                                     variant="shared_residue"),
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
