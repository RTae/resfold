"""Trunk group: pair and MSA modules, pairformer and Evoformer iterations, stacks and templates.

Reference tests compare the float32 PyTorch port with official AlphaFold 3 run in float32 on CPU
(``tools/parity/af3/trunk.py``). A vector is the channel axis at one position: one pair entry
``[i, j, :]``, one token ``[i, :]`` or one MSA entry ``[s, i, :]``. Over the vectors of valid tokens,
the test requires ``max_v ||port_v - ref_v||_inf / ||ref_v||_inf`` to stay below a staged limit:
``1e-4`` for one module, ``1e-3`` for one iteration, ``1e-2`` for a run of several layers. A further
global check covers every position, padded tokens included: the maximum absolute difference must stay
below ``1e-4`` times the maximum absolute official output. Each case names the layout of each output
(pair, single or MSA), which decides the vectors. Run with ``-s`` to print both numbers, the global
maximum absolute difference and the output scale of every case.

Smoke tests use random weights of the official shapes and need neither weights nor references.
"""

import numpy as np
import pytest
import torch

from src.models.af3 import OfficialParams, ParamScope, random_official_params, trunk
from src.models.af3 import templates as tm

REFERENCE_GROUP = "trunk"

MODULE, ITERATION, STACK = 1e-4, 1e-3, 1e-2  # per-vector limits over valid tokens
GLOBAL_LIMIT = 1e-4  # every position, padding included, relative to the maximum absolute official output
TOLERANCE = 1e-4  # template unit vectors, absolute: they have norm 1 or 0
# Output layouts: a pair [N, N, C], a single [N, C] or an MSA [S, N, C]. A vector is the last axis.
PAIR, SINGLE, MSA = "pair", "single", "msa"


# ---------------------------------------------------------------- reference parity


@pytest.fixture(scope="module")
def fp32_params(official_params):
    return official_params.to(dtype=torch.float32)


def _load(reference_dir, case):
    path = reference_dir / f"{case}.npz"
    if not path.exists():
        pytest.skip(f"no reference {path.name}")
    with np.load(path) as data:
        return {k: str(data[k]) if data[k].dtype.kind == "U" else torch.from_numpy(data[k]) for k in data.files}


def _scope(params, ref):
    layer = int(ref["layer"])
    return ParamScope(params, ref["scope"], None if layer < 0 else layer)


# Masks that mark padded tokens. The template multichain mask marks chain pairs, not padding.
_PADDING_MASKS = ("in_seq_mask", "in_pair_mask", "in_padding_mask_2d", "in_mask", "in_msa_mask")


def _valid_tokens(ref, num_tokens):
    """The valid tokens of a case, as a boolean ``[N]``.

    Every trunk case pads a suffix of tokens (``token_mask`` of the reference tool), and masks never
    mark a padded token valid. So the valid tokens are the prefix up to the last token that any
    padding mask marks. A key column masked in every MSA row stays valid. A case without a mask,
    such as a transition, has no padding.
    """
    marked = torch.zeros(num_tokens, dtype=torch.bool)
    masks = [ref[key] for key in _PADDING_MASKS if key in ref]
    if not masks:
        return ~marked
    for mask in masks:
        if mask.shape[-1] != num_tokens:
            raise ValueError(f"mask {tuple(mask.shape)} does not end in {num_tokens} tokens")
        marked |= (mask.reshape(-1, num_tokens) != 0).any(0)
    return torch.arange(num_tokens) <= int(marked.nonzero().max())


def _valid_vectors(layout, out, valid):
    """The vectors ``out[..., :]`` whose positions hold only valid tokens, for the case's ``layout``."""
    num_tokens = valid.shape[0]
    shapes = {SINGLE: (num_tokens,), PAIR: (num_tokens, num_tokens), MSA: (out.shape[0], num_tokens)}
    if layout not in shapes or tuple(out.shape[:-1]) != shapes[layout]:
        raise ValueError(f"an output of shape {tuple(out.shape)} is no {layout} of {num_tokens} tokens")
    if layout == SINGLE:
        return valid
    if layout == PAIR:
        return valid[:, None] & valid[None, :]
    return valid[None, :].expand(out.shape[0], -1)


def per_vector_error(got, want, select):
    """``max_v ||got_v - want_v||_inf / ||want_v||_inf`` over the vectors ``select`` picks.

    A zero reference vector counts as exact only when the port gives zero too.
    """
    diff = (got.double() - want.double()).abs().amax(-1)[select]
    norm = want.double().abs().amax(-1)[select]
    rel = torch.where(norm > 0, diff / norm.clamp_min(1e-300), torch.where(diff > 0, torch.inf, 0.0))
    return rel.max().item() if rel.numel() else 0.0


def _check(case, outputs, ref, limit, layouts):
    assert set(outputs) == set(layouts), f"{case}: outputs {sorted(outputs)} but layouts {sorted(layouts)}"
    for key, value in outputs.items():
        expected = ref[f"out_{key}"]
        assert value.shape == expected.shape, f"{case}/{key}: {tuple(value.shape)} vs {tuple(expected.shape)}"
        layout = layouts[key]
        valid = _valid_vectors(layout, expected, _valid_tokens(ref, expected.shape[-2]))
        rel = per_vector_error(value, expected, valid)
        diff = (value.double() - expected.double()).abs()
        max_abs = diff.max().item()
        scale = expected.abs().max().item()
        padded = diff.amax(-1)[~valid]
        padded_diff = padded.max().item() if padded.numel() else 0.0
        print(f"PARITY {case}/{key} per_vector_rel={rel:.3e} limit={limit:.0e} max_abs_diff={max_abs:.3e} "
              f"output_scale={scale:.6g} global_rel={max_abs / max(scale, 1e-30):.3e} "
              f"padded_max_abs_diff={padded_diff:.3e} valid_vectors={int(valid.sum())} layout={layout}")
        assert rel <= limit, f"{case}/{key}: per-vector relative error {rel:.3e} above {limit:.0e}"
        assert max_abs <= GLOBAL_LIMIT * scale, (
            f"{case}/{key}: max abs diff {max_abs:.3e} (padded positions {padded_diff:.3e}) above "
            f"{GLOBAL_LIMIT:.0e} x scale {scale:.4g}")


def _transition(params, ref):
    return {"act": trunk.transition_block(_scope(params, ref), ref["in_act"])}


def _triangle(equation):
    def run(params, ref):
        return {"act": trunk.triangle_multiplication(_scope(params, ref), ref["in_act"], ref["in_mask"],
                                                     equation=equation)}
    return run


def _grid(transpose):
    def run(params, ref):
        return {"act": trunk.grid_self_attention(_scope(params, ref), ref["in_act"], ref["in_pair_mask"],
                                                 transpose=transpose)}
    return run


def _msa_attention(params, ref):
    return {"act": trunk.msa_attention(_scope(params, ref), ref["in_act"], ref["in_mask"], ref["in_pair_act"])}


def _outer_product_mean(params, ref):
    return {"act": trunk.outer_product_mean(_scope(params, ref), ref["in_act"], ref["in_mask"])}


def _pairformer(params, ref):
    pair, single = trunk.pairformer_iteration(_scope(params, ref), ref["in_act"], ref["in_pair_mask"],
                                              ref["in_single_act"], ref["in_seq_mask"])
    return {"pair": pair, "single": single}


def _pair_only_iteration(params, ref):
    return {"act": trunk.pairformer_iteration(_scope(params, ref), ref["in_act"], ref["in_pair_mask"])}


def _evoformer(params, ref):
    msa, pair = trunk.evoformer_iteration(_scope(params, ref), ref["in_msa"], ref["in_pair"], ref["in_msa_mask"],
                                          ref["in_pair_mask"])
    return {"msa": msa, "pair": pair}


def _pairformer_stack(params, ref):
    pair, single = trunk.pairformer_stack(params, ref["in_act"], ref["in_single_act"], ref["in_pair_mask"],
                                          ref["in_seq_mask"], scope=ref["scope"])
    return {"pair": pair, "single": single}


def _confidence_pairformer_stack(params, ref):
    assert ref["scope"] == trunk.CONFIDENCE_PAIRFORMER_SCOPE
    pair, single = trunk.confidence_pairformer_stack(params, ref["in_act"], ref["in_single_act"],
                                                     ref["in_pair_mask"], ref["in_seq_mask"])
    return {"pair": pair, "single": single}


def _msa_stack(params, ref):
    assert ref["scope"] == trunk.MSA_STACK_SCOPE
    msa, pair = trunk.msa_stack(params, ref["in_msa"], ref["in_pair"], ref["in_msa_mask"], ref["in_pair_mask"])
    return {"msa": msa, "pair": pair}


def _template_args(ref):
    return (ref["in_query_embedding"], ref["in_aatype"], ref["in_atom_positions"], ref["in_atom_mask"],
            ref["in_padding_mask_2d"], ref["in_multichain_mask_2d"])


def _single_template(params, ref):
    query, aatype, positions, mask, padding, multichain = _template_args(ref)
    out = tm.single_template_embedding(ParamScope(params, ref["scope"]), query, aatype[0], positions[0], mask[0],
                                       padding, multichain)
    return {"act": out}


def _template_embedding(params, ref):
    assert ref["scope"] == tm.TEMPLATE_EMBEDDING_SCOPE
    return {"act": tm.template_embedding(ParamScope(params, ref["scope"]), *_template_args(ref))}


# Each case with its staged limit and the layout of each output. A template embedding runs the
# 2-layer template stack.
_PAIR_OUT, _SINGLE_OUT, _MSA_OUT = {"act": PAIR}, {"act": SINGLE}, {"act": MSA}
_PAIR_SINGLE, _MSA_PAIR = {"pair": PAIR, "single": SINGLE}, {"msa": MSA, "pair": PAIR}
CASES = {
    "transition_pair_l0": (_transition, MODULE, _PAIR_OUT),
    "transition_single_l47": (_transition, MODULE, _SINGLE_OUT),
    "transition_msa_l2": (_transition, MODULE, _MSA_OUT),
    "tri_out_l0": (_triangle(trunk.OUTGOING), MODULE, _PAIR_OUT),
    "tri_in_l0": (_triangle(trunk.INCOMING), MODULE, _PAIR_OUT),
    "tri_out_l40": (_triangle(trunk.OUTGOING), MODULE, _PAIR_OUT),
    "tri_in_l40": (_triangle(trunk.INCOMING), MODULE, _PAIR_OUT),
    "tri_out_asym_l7": (_triangle(trunk.OUTGOING), MODULE, _PAIR_OUT),
    "tri_in_asym_l7": (_triangle(trunk.INCOMING), MODULE, _PAIR_OUT),
    "grid_start_l0": (_grid(False), MODULE, _PAIR_OUT),
    "grid_end_l0": (_grid(True), MODULE, _PAIR_OUT),
    "grid_start_l40": (_grid(False), MODULE, _PAIR_OUT),
    "grid_end_l40": (_grid(True), MODULE, _PAIR_OUT),
    "grid_start_asym_l7": (_grid(False), MODULE, _PAIR_OUT),
    "grid_end_asym_l7": (_grid(True), MODULE, _PAIR_OUT),
    "msa_attention_l0": (_msa_attention, MODULE, _MSA_OUT),
    "msa_attention_l2": (_msa_attention, MODULE, _MSA_OUT),
    "opm_l0": (_outer_product_mean, MODULE, _PAIR_OUT),
    "opm_l3": (_outer_product_mean, MODULE, _PAIR_OUT),
    "pairformer_l0": (_pairformer, ITERATION, _PAIR_SINGLE),
    "pairformer_l47": (_pairformer, ITERATION, _PAIR_SINGLE),
    "pairformer_n130_l12": (_pairformer, ITERATION, _PAIR_SINGLE),
    "confidence_pairformer_l3": (_pairformer, ITERATION, _PAIR_SINGLE),
    "template_iteration_l1": (_pair_only_iteration, ITERATION, _PAIR_OUT),
    "evoformer_l0": (_evoformer, ITERATION, _MSA_PAIR),
    "evoformer_l3": (_evoformer, ITERATION, _MSA_PAIR),
    "evoformer_n130_msa1_l1": (_evoformer, ITERATION, _MSA_PAIR),
    "pairformer_stack": (_pairformer_stack, STACK, _PAIR_SINGLE),
    "confidence_pairformer_stack": (_confidence_pairformer_stack, STACK, _PAIR_SINGLE),
    "msa_stack": (_msa_stack, STACK, _MSA_PAIR),
    "single_template_embedding_eager": (_single_template, STACK, _PAIR_OUT),
    "template_embedding_eager": (_template_embedding, STACK, _PAIR_OUT),
    "template_embedding_one_valid_eager": (_template_embedding, STACK, _PAIR_OUT),
    "template_embedding_shared_residue_eager": (_template_embedding, STACK, _PAIR_OUT),
    "single_template_embedding": (_single_template, STACK, _PAIR_OUT),
    "template_embedding": (_template_embedding, STACK, _PAIR_OUT),
}

# Compiled by XLA, the official unit-vector features keep a rounding residue below 1e-6 on the
# diagonal, where the vector is exactly zero. normalized() divides it by its 1e-6 clip, so the
# compiled model sees noise of norm up to about 1 there (template_modules.py:309-311). Run op by op,
# the official code gives exactly zero, as the port does. The compiled cases stay as a record.
_COMPILED_DIAGONAL_NOISE = pytest.mark.xfail(
    strict=True, reason="compiled official template features hold normalized rounding noise on the diagonal")
_PARAMS = [pytest.param(case, marks=_COMPILED_DIAGONAL_NOISE)
           if case in ("single_template_embedding", "template_embedding") else case for case in CASES]


@pytest.mark.parametrize("case", [
    pytest.param("transition_pair_l0", id="transition_pair_l0"),
    pytest.param("tri_out_asym_l7", id="tri_out_asym_l7"),
    pytest.param("tri_in_asym_l7", id="tri_in_asym_l7"),
    pytest.param("grid_start_asym_l7", id="grid_start_asym_l7"),
    pytest.param("grid_end_asym_l7", id="grid_end_asym_l7"),
    pytest.param("msa_attention_l0", id="msa_attention_l0"),
    pytest.param("opm_l0", id="opm_l0"),
    pytest.param("pairformer_n130_l12", id="pairformer_n130_l12"),
    pytest.param("evoformer_n130_msa1_l1", id="evoformer_n130_msa1_l1"),
    pytest.param("template_embedding_one_valid_eager", id="template_embedding_one_valid_eager"),
    pytest.param("template_embedding_shared_residue_eager", id="template_embedding_shared_residue_eager"),
])
def test_matches_official_reference(case, fp32_params, reference_dir):
    ref = _load(reference_dir, case)
    run, limit, layouts = CASES[case]
    _check(case, run(fp32_params, ref), ref, limit, layouts)


# Token pairs that share one template residue in the shared_residue inputs of the reference tool.
_SHARED_RESIDUE_TOKENS = ((10, 11), (22, 23))


@pytest.mark.parametrize("case", ["template_features_shared_residue"])
def test_template_features_match_official(case, reference_dir):
    ref = _load(reference_dir, case)
    assert tm.RESTYPE_PSEUDOBETA_INDEX == tuple(ref["out_restype_pseudobeta_index"].tolist())
    assert tm.RESTYPE_BACKBONE_DENSE_ATOM_IDX == tuple(
        tuple(row) for row in ref["out_restype_rigidgroup_dense_atom_idx"][:, 0].tolist())
    for t in range(ref["in_aatype"].shape[0]):
        aatype, positions, mask = ref["in_aatype"][t], ref["in_atom_positions"][t], ref["in_atom_mask"][t]
        features = tm.template_pair_features(aatype, positions, mask, ref["in_multichain_mask_2d"])
        masked = positions * mask[..., None]
        pb, _ = tm.pseudo_beta(aatype, masked, mask)
        torch.testing.assert_close(pb, ref["out_pseudo_beta"][t], rtol=0, atol=0)
        assert torch.equal(features[0][0], ref["out_dgram"][t])
        assert torch.equal(features[1][0], ref["out_pseudo_beta_mask_2d"][t])
        unit = torch.stack([features[4][0], features[5][0], features[6][0]], dim=-1)
        diff = (unit - ref["out_unit_vector"][t]).abs().max().item()
        print(f"PARITY {case}/unit_vector[{t}] max_abs_diff={diff:.3e} output_scale=1")
        assert diff <= TOLERANCE
        assert torch.equal(features[7][0], ref["out_backbone_mask_2d"][t])
        if case.endswith("shared_residue"):
            # Two tokens on one residue: no distance bin, and a zero direction in both frames.
            for i, j in _SHARED_RESIDUE_TOKENS:
                assert torch.equal(aatype[i], aatype[j]) and torch.equal(positions[i], positions[j])
                for a, b in ((i, j), (j, i)):
                    assert ref["out_dgram"][t][a, b].abs().max() == 0 and features[0][0][a, b].abs().max() == 0
                    assert ref["out_unit_vector"][t][a, b].abs().max() == 0 and unit[a, b].abs().max() == 0


# ---------------------------------------------------------------- random-weight smoke tests


@pytest.fixture(scope="module")
def random_params():
    params = random_official_params(seed=3)
    keep = ("diffuser/evoformer/", "diffuser/confidence_head/__layer_stack_no_per_layer/")
    return OfficialParams({s: v for s, v in params.tree.items() if s.startswith(keep)}).to(dtype=torch.float32)


def _masks(n, pad):
    mask = torch.ones(n)
    mask[n - pad:] = 0
    return mask, mask[:, None] * mask[None, :]


def test_padded_tokens_do_not_reach_valid_outputs(random_params):
    torch.manual_seed(1)
    n, s, pad = 10, 6, 3
    seq_mask, pair_mask = _masks(n, pad)
    valid = seq_mask.bool()
    pair, single = torch.randn(n, n, 128), torch.randn(n, 384)
    msa, msa_mask = torch.randn(s, n, 64), (torch.rand(s, n) > 0.2).float() * seq_mask
    msa_mask[0] = seq_mask
    noisy_pair, noisy_single, noisy_msa = pair.clone(), single.clone(), msa.clone()
    noisy_pair[~valid] = 1e3 * torch.randn(pad, n, 128)
    noisy_pair[:, ~valid] = 1e3 * torch.randn(n, pad, 128)
    noisy_single[~valid] = 1e3 * torch.randn(pad, 384)
    noisy_msa[:, ~valid] = 1e3 * torch.randn(s, pad, 64)

    p = ParamScope(random_params, trunk.TRUNK_PAIRFORMER_SCOPE, layer=0)
    clean = trunk.pairformer_iteration(p, pair, pair_mask, single, seq_mask)
    noisy = trunk.pairformer_iteration(p, noisy_pair, pair_mask, noisy_single, seq_mask)
    torch.testing.assert_close(noisy[0][valid][:, valid], clean[0][valid][:, valid], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(noisy[1][valid], clean[1][valid], rtol=1e-5, atol=1e-5)

    q = ParamScope(random_params, trunk.MSA_STACK_SCOPE, layer=0)
    clean = trunk.evoformer_iteration(q, msa, pair, msa_mask, pair_mask)
    noisy = trunk.evoformer_iteration(q, noisy_msa, noisy_pair, msa_mask, pair_mask)
    torch.testing.assert_close(noisy[0][:, valid], clean[0][:, valid], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(noisy[1][valid][:, valid], clean[1][valid][:, valid], rtol=1e-5, atol=1e-5)


def _synthetic_template(n, seed):
    generator = torch.Generator().manual_seed(seed)
    steps = torch.randn(n, 3, generator=generator)
    ca = torch.cumsum(3.8 * steps / steps.norm(dim=-1, keepdim=True), dim=0)
    positions = ca[:, None, :] + 1.5 * torch.randn(n, 24, 3, generator=generator)
    positions[:, 1] = ca
    mask = torch.zeros(n, 24, dtype=torch.bool)
    mask[:, :5] = True
    aatype = torch.randint(0, 20, (n,), generator=generator)
    return aatype, positions, mask


def test_template_embedding_in_row_bands_matches(random_params):
    """Row bands, with a tail band, build the same template features, sum and output norm."""
    torch.manual_seed(9)
    n = 11
    _, pair_mask = _masks(n, 1)
    query = torch.randn(n, n, 128)
    aatype, positions, mask = _synthetic_template(n, seed=10)
    p = ParamScope(random_params, tm.TEMPLATE_EMBEDDING_SCOPE)
    multichain = torch.ones(n, n)
    multichain[:4, 4:] = 0
    multichain[4:, :4] = 0
    args = (p, query, aatype[None], positions[None], mask[None], pair_mask, multichain)
    whole = tm.template_embedding(*args)
    banded = tm.template_embedding(*args, ops=trunk.TrunkOps(band_rows=4))
    torch.testing.assert_close(banded, whole, rtol=1e-5, atol=1e-6)
