"""Heads group: the confidence head, the distogram head, and pTM and ipTM, against official AlphaFold 3.

Reference tests read the ``.npz`` files of ``tools/parity/af3/heads.py``: the ``protein`` and
``complex`` batches of the features group, random trunk embeddings and a random sample, and every
output of the official heads with the intermediates the script records. They need
``STREAMFOLD_AF3_WEIGHTS`` and ``STREAMFOLD_AF3_REFERENCE_DIR``. The other tests use random weights.

Parity is per vector over real tokens: ``max_v ||port_v - ref_v||_inf / ||ref_v||_inf``, where a vector is
the channels of one token pair for pair tensors, one row over real tokens for ``[N, N]`` maps, and
everything of one token for token tensors. Limits are staged: ``1e-4`` for single modules, ``1e-3`` for
a whole head, ``1e-2`` for multi-layer stacks. Run with ``-s`` to print every ``PARITY`` line.

The single track of the confidence pairformer is ill-conditioned in float32 with these random inputs:
its transitions reach ``1e5``, and official AlphaFold 3 compiled and official AlphaFold 3 run op by op
disagree by up to ``9e-4`` on the single and ``2e-2`` on the experimentally-resolved probabilities.
The outputs of that track, run end to end, are therefore judged against that measured noise floor.
Their heads alone, fed the official pairformer output, pass the ``1e-4`` module limit.
"""

import math

import numpy as np
import pytest
import torch

from src.models.af3 import OfficialParams, ParamScope, random_official_params
from src.models.af3 import heads as hd
from src.models.af3.features import GatherInfo, batch_from_arrays

REFERENCE_GROUP = "heads"

KINDS = ("complex",)  # two chains, so the interface terms run; test_model.py keeps "protein" and its NaN ipTM
MODULE_LIMIT = 1e-4
HEAD_LIMIT = 1e-3
STACK_LIMIT = 1e-2
# An end-to-end output of the single track passes when its difference from the compiled official head
# is within this factor of the float32 noise floor (see check_at_noise_floor).
FLOOR_FACTOR = 10.0

# How the per-vector criterion reads each output: the number of token axes, which are cut to the real
# tokens, and the number of leading axes that enumerate vectors. A pair tensor [N, N, C] gives one
# vector per pair (i, j). An [N, N] map gives one vector per row. A token tensor [N, ...] gives one
# vector per token. A scalar or a chain-pair matrix is one vector.
LAYOUT = {
    "embed_features": (2, 2), "pair_init": (2, 2), "pair_after_stack": (2, 2), "single_after_stack": (1, 1),
    "distance_logits": (2, 2), "pae_logits": (2, 2), "plddt_logits": (1, 1),
    "experimentally_resolved_logits": (1, 1), "predicted_lddt": (1, 1),
    "predicted_experimentally_resolved": (1, 1), "full_pde": (2, 1), "full_pae": (2, 1),
    "tmscore_adjusted_pae_global": (2, 1), "tmscore_adjusted_pae_interface": (2, 1), "average_pde": (0, 0),
    "contact_probs": (2, 1), "distogram": (2, 2),
    "ptm": (0, 0), "iptm": (0, 0), "ptm_iptm_average": (0, 0), "chain_pair_iptm": (0, 0),
}
# Official names of the logits the reference script records.
REF_NAME = {"distance_logits": "left_half_distance_logits"}
PAIR_TRACK = ("full_pde", "average_pde", "full_pae", "tmscore_adjusted_pae_global",
              "tmscore_adjusted_pae_interface", "pae_logits")
SINGLE_TRACK = ("predicted_lddt", "predicted_experimentally_resolved", "plddt_logits",
                "experimentally_resolved_logits")


def _as_double(x):
    x = torch.as_tensor(np.asarray(x) if not isinstance(x, torch.Tensor) else x).detach().cpu().double()
    return x


def per_vector(key, got, want, valid):
    """``max_v ||got_v - want_v||_inf / ||want_v||_inf`` over the real-token vectors of ``key``."""
    g, w = _as_double(got), _as_double(want)
    assert tuple(g.shape) == tuple(w.shape), f"{key}: shape {tuple(g.shape)} != {tuple(w.shape)}"
    nan = torch.isnan(w)
    if nan.any() or torch.isnan(g).any():
        assert torch.equal(torch.isnan(g), nan), f"{key}: NaN pattern differs"
        g, w = torch.nan_to_num(g), torch.nan_to_num(w)
    num_token_axes, num_lead = LAYOUT[key]
    for axis in range(num_token_axes):
        g, w = g.index_select(axis, valid), w.index_select(axis, valid)
    lead = math.prod(w.shape[:num_lead])
    g, w = g.reshape(lead, -1), w.reshape(lead, -1)
    num, den = (g - w).abs().amax(-1), w.abs().amax(-1)
    return torch.where((num == 0) & (den == 0), torch.zeros_like(num), num / den).max().item()


def _global(got, want):
    g, w = torch.nan_to_num(_as_double(got)), torch.nan_to_num(_as_double(want))
    return (g - w).abs().max().item(), w.abs().max().item()


def check(case, key, got, want, valid, limit):
    """Assert the per-vector criterion and print it with the global maximum difference and scale."""
    rel = per_vector(key, got, want, valid)
    diff, scale = _global(got, want)
    print(f"PARITY heads/{case}/{key} per_vector_rel={rel:.3e} max_abs_diff={diff:.3e} "
          f"output_scale={scale:.6g} limit={limit:.0e}")
    assert rel <= limit, f"{case}/{key}: per-vector relative difference {rel:.3e} above {limit:.0e}"
    return rel


def check_at_noise_floor(case, key, got, perturbed, ref_jit, ref_eager, valid):
    """Judge an ill-conditioned output against the float32 noise floor it is measured to have.

    The floor is the larger of two measured disagreements that float32 rounding alone causes: official
    compiled against official op by op, and the port against itself with a ``1e-7`` relative change of
    its inputs. The port passes when its difference from the compiled official output is within
    ``FLOOR_FACTOR`` times that floor.
    """
    rel = per_vector(key, got, ref_jit, valid)
    rel_eager = per_vector(key, got, ref_eager, valid)
    official = per_vector(key, ref_eager, ref_jit, valid)
    self_noise = per_vector(key, perturbed, got, valid)
    floor = max(official, self_noise)
    diff, scale = _global(got, ref_jit)
    print(f"PARITY heads/{case}/{key} per_vector_rel={rel:.3e} max_abs_diff={diff:.3e} "
          f"output_scale={scale:.6g} vs_official_eager={rel_eager:.3e} official_jit_vs_eager={official:.3e} "
          f"port_input_noise={self_noise:.3e} limit={FLOOR_FACTOR:g}x floor={FLOOR_FACTOR * floor:.3e}")
    assert rel <= FLOOR_FACTOR * floor, f"{case}/{key}: {rel:.3e} above {FLOOR_FACTOR:g} x floor {floor:.3e}"


def _load(reference_dir, name):
    path = reference_dir / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"missing reference {path}")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


@pytest.fixture(scope="module")
def params32(official_params):
    return official_params.to(dtype=torch.float32)


@pytest.fixture(scope="module", params=KINDS)
def kind(request):
    return request.param


@pytest.fixture(scope="module")
def case(reference_dir, kind):
    """The batch, the real token indices and the confidence head reference of one kind."""
    batch = batch_from_arrays(_load(reference_dir, f"{kind}_batch"))
    ref = _load(reference_dir, f"{kind}_confidence_head")
    valid = torch.nonzero(batch["seq_mask"]).squeeze(-1)
    return kind, batch, valid, ref


def _embeddings(ref):
    return {k: torch.from_numpy(ref[f"in_{k}"]) for k in ("pair", "single", "target_feat")}


def _head_args(batch):
    return (batch["seq_mask"], GatherInfo.from_batch(batch, "token_atoms_to_pseudo_beta"), batch["asym_id"])


def _ref(ref, key):
    return ref[f"out_{REF_NAME.get(key, key)}"]


def _ulps(a, b):
    """The distance of two float32 tensors in units in the last place."""
    ia = a.contiguous().view(torch.int32).long()
    ib = b.contiguous().view(torch.int32).long()
    return (ia - ib).abs()


# ------------------------------------------------------------------ reference: bin tables


# ------------------------------------------------------------------ reference: confidence head


def test_output_heads_from_the_official_pairformer_output(params32, case):
    """The heads after the pairformer, fed the official pairformer output: single-module limits."""
    kind, batch, valid, ref = case
    p = ParamScope(params32, hd.CONFIDENCE_HEAD_SCOPE)
    seq_mask, _, asym_id = _head_args(batch)
    pair_mask = seq_mask.float()[:, None] * seq_mask.float()[None, :]
    out = hd.confidence_outputs(p, torch.from_numpy(ref["out_pair_after_stack"]),
                                torch.from_numpy(ref["out_single_after_stack"]), seq_mask, asym_id, pair_mask,
                                return_intermediates=True)
    for key in (*PAIR_TRACK, *SINGLE_TRACK, "distance_logits"):
        want = _ref(ref, key)
        if key == "distance_logits":  # the reference records the half logits before symmetrisation
            want = want + np.swapaxes(want, 0, 1)
        check(f"{kind}/from_official_stack", key, out[key], want, valid, MODULE_LIMIT)


def test_confidence_head_matches_official(params32, reference_dir, case):
    kind, batch, valid, ref = case
    eager = _load(reference_dir, f"{kind}_confidence_head_eager")
    p = ParamScope(params32, hd.CONFIDENCE_HEAD_SCOPE)
    positions = torch.from_numpy(ref["in_dense_atom_positions"])
    embeddings = _embeddings(ref)
    out = hd.confidence_head(p, positions, embeddings, *_head_args(batch), return_intermediates=True)
    check(kind, "pair_init", out["pair_init"], ref["out_pair_init"], valid, MODULE_LIMIT)
    check(kind, "pair_after_stack", out["pair_after_stack"], ref["out_pair_after_stack"], valid, STACK_LIMIT)
    check(kind, "single_after_stack", out["single_after_stack"], ref["out_single_after_stack"], valid,
          STACK_LIMIT)
    for key in PAIR_TRACK:
        check(kind, key, out[key], _ref(ref, key), valid, HEAD_LIMIT)

    gen = torch.Generator().manual_seed(0)
    noisy = {k: v * (1 + 1e-7 * torch.randn(v.shape, generator=gen)) for k, v in embeddings.items()}
    perturbed = hd.confidence_head(p, positions, noisy, *_head_args(batch), return_intermediates=True)
    for key in ("single_after_stack", *SINGLE_TRACK):
        check_at_noise_floor(kind, key, out[key], perturbed[key], _ref(ref, key), _ref(eager, key), valid)
    # Symmetrised logits give an exactly symmetric PDE.
    assert torch.equal(out["full_pde"], out["full_pde"].t())


def test_ptm_and_iptm_match_official(params32, case):
    kind, batch, valid, ref = case
    args = (batch["asym_id"], batch["frames_mask"], int(batch["seq_length"]))
    # From the official TM-adjusted PAE: the reduction alone, in float64 as numpy runs it.
    ours = hd.ptm_iptm(torch.from_numpy(ref["out_tmscore_adjusted_pae_global"]),
                       torch.from_numpy(ref["out_tmscore_adjusted_pae_interface"]), *args)
    for key in ("ptm", "iptm", "ptm_iptm_average", "chain_pair_iptm"):
        check(f"{kind}/from_official_pae", key, ours[key], ref[f"out_{key}"], valid, MODULE_LIMIT)
    # Chained from the port's own head.
    p = ParamScope(params32, hd.CONFIDENCE_HEAD_SCOPE)
    head = hd.confidence_head(p, torch.from_numpy(ref["in_dense_atom_positions"]), _embeddings(ref),
                              *_head_args(batch))
    chained = hd.ptm_iptm(head["tmscore_adjusted_pae_global"], head["tmscore_adjusted_pae_interface"], *args)
    for key in ("ptm", "iptm", "ptm_iptm_average", "chain_pair_iptm"):
        check(f"{kind}/chained", key, chained[key], ref[f"out_{key}"], valid, HEAD_LIMIT)


# ------------------------------------------------------------------ reference: distogram head


def test_distogram_head_matches_official(params32, reference_dir, case):
    kind, batch, valid, _ = case
    ref = _load(reference_dir, f"{kind}_distogram_head")
    out = hd.distogram_head(ParamScope(params32, hd.DISTOGRAM_HEAD_SCOPE), torch.from_numpy(ref["in_pair"]),
                            batch["seq_mask"], return_distogram=True)
    # The compiled official head rounds 5 breaks one unit in the last place away (test_bin_tables).
    assert int(_ulps(out["bin_edges"], torch.from_numpy(ref["out_bin_edges"])).max()) <= 1
    check(kind, "distogram", out["distogram"], ref["out_distogram"], valid, MODULE_LIMIT)
    check(kind, "contact_probs", out["contact_probs"], ref["out_contact_probs"], valid, MODULE_LIMIT)
    assert torch.equal(out["contact_probs"], out["contact_probs"].t())


# ------------------------------------------------------------------ random weights


@pytest.fixture(scope="module")
def random_params(random_af3_params):
    params = random_af3_params
    keep = (hd.CONFIDENCE_HEAD_SCOPE, hd.DISTOGRAM_HEAD_SCOPE)
    tree = {s: v for s, v in params.tree.items() if s.startswith(keep)}
    return OfficialParams(tree).to(dtype=torch.float32)


def _synthetic(n, pad, seed=0):
    """Random embeddings, a sample and a pseudo-beta gather for ``n`` tokens, ``pad`` of them padding."""
    gen = torch.Generator().manual_seed(seed)
    real = n - pad
    seq_mask = torch.arange(n) < real
    atom = torch.randint(0, 24, (n,), generator=gen)
    idxs = torch.arange(n) * 24 + atom
    pseudo_beta = GatherInfo(torch.where(seq_mask, idxs, 0), seq_mask.clone(), (n, 24))
    positions = 6.0 * torch.randn(n, 24, 3, generator=gen)
    embeddings = {"pair": torch.randn(n, n, 128, generator=gen), "single": torch.randn(n, 384, generator=gen),
                  "target_feat": torch.randn(n, 447, generator=gen)}
    asym_id = torch.where(seq_mask, 1 + (torch.arange(n) >= real // 2).long(), 0)
    return embeddings, positions, seq_mask, pseudo_beta, asym_id


def test_real_token_outputs_do_not_depend_on_padding(random_params):
    n, pad = 11, 3
    embeddings, positions, seq_mask, pseudo_beta, asym_id = _synthetic(n, pad)
    p = ParamScope(random_params, hd.CONFIDENCE_HEAD_SCOPE)
    clean = hd.confidence_head(p, positions, embeddings, seq_mask, pseudo_beta, asym_id)
    noisy_emb = {k: v.clone() for k, v in embeddings.items()}
    noisy_emb["pair"][~seq_mask] = 1e3
    noisy_emb["pair"][:, ~seq_mask] = -1e3
    noisy_emb["single"][~seq_mask] = 50.0
    noisy_emb["target_feat"][~seq_mask] = 7.0
    noisy_pos = positions.clone()
    noisy_pos[~seq_mask] = 1e4
    noisy = hd.confidence_head(p, noisy_pos, noisy_emb, seq_mask, pseudo_beta, asym_id)
    valid = seq_mask
    for key in ("full_pde", "full_pae", "tmscore_adjusted_pae_global", "tmscore_adjusted_pae_interface"):
        torch.testing.assert_close(noisy[key][valid][:, valid], clean[key][valid][:, valid], rtol=1e-5,
                                   atol=1e-5)
    for key in ("predicted_lddt", "predicted_experimentally_resolved"):
        torch.testing.assert_close(noisy[key][valid], clean[key][valid], rtol=1e-5, atol=1e-5)
    torch.testing.assert_close(noisy["average_pde"], clean["average_pde"], rtol=1e-6, atol=1e-6)
    assert clean["full_pde"][~valid].abs().max() == 0 and clean["full_pae"][:, ~valid].abs().max() == 0


def test_distogram_contact_probabilities(random_params):
    n = 8
    pair = torch.randn(n, n, 128, generator=torch.Generator().manual_seed(2))
    seq_mask = torch.arange(n) < 6
    p = ParamScope(random_params, hd.DISTOGRAM_HEAD_SCOPE)
    out = hd.distogram_head(p, pair, seq_mask, return_distogram=True)
    probs = torch.softmax(out["distogram"], dim=-1)
    torch.testing.assert_close(out["contact_probs"][:6, :6], probs[:6, :6, :19].sum(-1))
    assert out["contact_probs"][6:].abs().max() == 0
    assert torch.equal(out["distogram"], out["distogram"].transpose(0, 1))
    assert out["bin_edges"].shape == (63,)
    # model.py:298 hands the head a float32 pair. A BF16 pair is cast to float32 on entry.
    half = pair.to(torch.bfloat16)
    from_half = hd.distogram_head(p, half, seq_mask, return_distogram=True)
    from_float = hd.distogram_head(p, half.float(), seq_mask, return_distogram=True)
    for key in ("distogram", "contact_probs"):
        assert from_half[key].dtype == torch.float32 and torch.equal(from_half[key], from_float[key])


def test_heads_in_row_bands_match():
    """Row bands, with a tail band, give the same confidence outputs, features and contact probabilities."""
    params = random_official_params(seed=12).to(dtype=torch.float32)
    head = ParamScope(params, hd.CONFIDENCE_HEAD_SCOPE)
    gen = torch.Generator().manual_seed(13)
    n = 13
    pair = torch.randn(n, n, 128, generator=gen)
    single = torch.randn(n, 384, generator=gen)
    seq_mask = torch.ones(n)
    seq_mask[-2:] = 0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    asym_id = (torch.arange(n) >= 6).long() + 1
    whole = hd.confidence_outputs(head, pair, single, seq_mask, asym_id, pair_mask)
    banded = hd.confidence_outputs(head, pair, single, seq_mask, asym_id, pair_mask, band_rows=4)
    assert set(banded) == set(whole)
    for key in whole:
        torch.testing.assert_close(banded[key], whole[key], rtol=1e-5, atol=1e-6)
    dist = ParamScope(params, hd.DISTOGRAM_HEAD_SCOPE)
    whole = hd.distogram_head(dist, pair, seq_mask)
    banded = hd.distogram_head(dist, pair, seq_mask, band_rows=4)
    torch.testing.assert_close(banded["contact_probs"], whole["contact_probs"], rtol=1e-5, atol=1e-6)
