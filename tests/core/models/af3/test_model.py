"""Model group: the whole official forward pass, end to end, against official AlphaFold 3.

Reference tests read the ``.npz`` files of ``tools/parity/af3/model.py``: the complete official
``Model.__call__``, compiled on CPU in float32 as the official runner calls it, on the ``protein`` and
``complex`` batches of the features group, with 1 recycle, 2 samples and 8 diffusion steps. The files
hold every random draw of the run: the Gumbel noise of each pass's MSA shuffle, and the sampler's
initial positions and the rotation, translation and noise draws of every step and sample. The port
replays these draws. The tests need ``STREAMFOLD_AF3_WEIGHTS`` and ``STREAMFOLD_AF3_REFERENCE_DIR``.

Criterion. Per vector over real tokens: ``max_v ||port_v - official_v||_inf / ||official_v||_inf``. A
vector is the channels of one token pair for pair tensors, one row over real tokens for ``[N, N]``
maps, and everything of one token for token tensors (the 24 atom slots of a sample's positions
included). A scalar per sample, such as pTM, is its own vector, and the chain-pair ipTM matrix of a
sample is one vector. Every output passes through the 48-layer trunk and the sampler, so the limit
is ``1e-2`` for all of them, the stack limit of the other groups. The mask must be equal, the
distogram bin edges within one unit in the last place (``test_heads.test_distogram_head_matches_official``),
and a NaN (ipTM of a single chain) must be NaN in both. Run with ``-s`` to print every ``PARITY`` line.

Spread. The reference tool also runs official AF3 *piecewise*: the trunk, the denoiser, the confidence
head and the distogram head each compiled on their own, chained, with the same draws. Official AF3
does not run op by op on these batches (its atom gathers fail a shape check on concrete inputs), so
this second compiled run measures its float32 noise. Measured per vector, piecewise against the whole
forward: the trunk embeddings, the distogram and the contact probabilities are bit-identical, the
positions differ by ``5.2e-5`` (protein) and ``2.3e-4`` (complex), and the confidence outputs and
scores by at most ``9.7e-7``. The spread is far below the limit, so the port is judged against the
limit alone. Each check prints the spread and the port's difference from both official runs.

Measured, port against the whole official forward, per vector, the larger of the two batches:

- positions after 8 steps, 2 samples: ``2.48e-4``
- pair and single embeddings after 2 passes: ``4.34e-5`` and ``1.26e-6``
- distogram logits and contact probabilities: ``6.51e-6`` and ``1.79e-6``
- pLDDT and experimentally resolved: ``1.72e-6`` and ``4.67e-6``
- PDE, PAE, TM-adjusted PAE global and interface: ``5.19e-6``, ``2.96e-6``, ``2.04e-6``, ``5.24e-6``
- average PDE, pTM, ipTM, ranking confidence, chain-pair ipTM: ``8.06e-7``, ``6.80e-7``, ``1.77e-7``,
  ``6.80e-7``, ``6.80e-7``

The port's positions differ from the whole official forward by about as much as official AF3 differs
from itself, and lie ten times closer to the piecewise run (``4.8e-6`` and ``2.4e-5``): the port calls
the denoiser once per step and sample, as the piecewise run does, while the whole forward compiles
the sampler as a scan unrolled 4 steps at a time (``diffusion_head.py:376``).

The other tests use random weights and a synthetic batch, and need neither weights nor references.
"""

import dataclasses
import importlib.util
import math

import numpy as np
import pytest
import torch

from src.models.af3 import OfficialAF3Config, PrecisionPolicy
from src.models.af3.diffusion import SamplerDraws
from src.models.af3.features import batch_from_arrays
from src.models.af3.model import (
    CONFIDENCE_OUTPUT_KEYS,
    Model,
)
from src.runtime.policy import FastPolicy
from tests.helpers.af3_stand_ins import synthetic_model_batch

REFERENCE_GROUP = "model"

KINDS = ("protein", "complex")
LIMIT = 1e-2  # every output passes through the 48-layer trunk and the sampler
DRAW_FIELDS = ("initial", "rotation_draws", "translation", "noise")
SCORE_KEYS = ("ptm", "iptm", "ptm_iptm_average", "ranking_confidence", "chain_pair_iptm")

# Per output: whether it has a leading sample axis, the number of token axes that are cut to the real
# tokens, and the number of axes after the sample axis that enumerate vectors.
LAYOUT = {
    "atom_positions": (True, 1, 1),
    "predicted_lddt": (True, 1, 1),
    "predicted_experimentally_resolved": (True, 1, 1),
    "full_pde": (True, 2, 1),
    "full_pae": (True, 2, 1),
    "tmscore_adjusted_pae_global": (True, 2, 1),
    "tmscore_adjusted_pae_interface": (True, 2, 1),
    "average_pde": (True, 0, 0),
    "ptm": (True, 0, 0),
    "iptm": (True, 0, 0),
    "ptm_iptm_average": (True, 0, 0),
    "ranking_confidence": (True, 0, 0),
    "chain_pair_iptm": (True, 0, 0),
    "single_embeddings": (False, 1, 1),
    "pair_embeddings": (False, 2, 2),
    "contact_probs": (False, 2, 1),
    "distogram": (False, 2, 2),
}


def _double(x):
    return torch.as_tensor(x if isinstance(x, torch.Tensor) else np.asarray(x)).detach().cpu().double()


def _per_vector_metrics(key, got, want, valid):
    """Return ``(median_rel, max_rel, rel_rmse, max_abs)`` over the real-token vectors of ``key``."""
    has_sample, token_axes, lead = LAYOUT[key]
    g, w = _double(got), _double(want)
    assert tuple(g.shape) == tuple(w.shape), f"{key}: shape {tuple(g.shape)} != {tuple(w.shape)}"
    nan = torch.isnan(w)
    if nan.any() or torch.isnan(g).any():
        assert torch.equal(torch.isnan(g), nan), f"{key}: NaN pattern differs"
        g, w = torch.nan_to_num(g), torch.nan_to_num(w)
    first = int(has_sample)
    for axis in range(first, first + token_axes):
        g, w = g.index_select(axis, valid), w.index_select(axis, valid)
    count = math.prod(w.shape[:first + lead])
    g, w = g.reshape(count, -1), w.reshape(count, -1)
    diff = (g - w).abs()
    num, den = diff.amax(-1), w.abs().amax(-1)
    rel = torch.where((num == 0) & (den == 0), torch.zeros_like(num), num / den)
    rel_rmse = float(diff.pow(2).mean().sqrt().item() / max(w.pow(2).mean().sqrt().item(), 1e-12))
    return float(rel.median().item()), float(rel.max().item()), rel_rmse, float(diff.max().item())


def per_vector(key, got, want, valid):
    """``max_v ||got_v - want_v||_inf / ||want_v||_inf`` over the real-token vectors of ``key``."""
    return _per_vector_metrics(key, got, want, valid)[1]


def _assert_equal_with_nan(got: torch.Tensor, want: torch.Tensor, label: str) -> None:
    """Verify exact bit-identity including NaN/Inf positions."""
    assert got.shape == want.shape and got.dtype == want.dtype, (
        f"{label}: {got.shape}/{got.dtype} != {want.shape}/{want.dtype}"
    )
    assert torch.equal(torch.isnan(got), torch.isnan(want)), f"{label}: NaN pattern differs"
    assert torch.equal(torch.isinf(got), torch.isinf(want)), f"{label}: Inf pattern differs"
    assert torch.equal(torch.nan_to_num(got), torch.nan_to_num(want)), f"{label}: values not bit-identical"


def _global(got, want):
    g, w = torch.nan_to_num(_double(got)), torch.nan_to_num(_double(want))
    return (g - w).abs().max().item(), w.abs().max().item()


def _load(reference_dir, name):
    path = reference_dir / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"missing reference {path}")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _draws(ref):
    return SamplerDraws(*(torch.from_numpy(ref[f"draw_{k}"]) for k in DRAW_FIELDS))


def flatten(out):
    """The model output as flat tensors, keyed like the reference arrays."""
    flat = {"atom_positions": out["diffusion_samples"]["atom_positions"], "mask": out["diffusion_samples"]["mask"],
            "single_embeddings": out["single_embeddings"], "pair_embeddings": out["pair_embeddings"]}
    flat.update({k: out[k] for k in (*CONFIDENCE_OUTPUT_KEYS, *SCORE_KEYS)})
    flat.update({k: out["distogram"][k] for k in ("bin_edges", "contact_probs", "distogram")})
    return flat


@pytest.fixture(scope="module")
def params32(official_params):
    return official_params.to(dtype=torch.float32)


@pytest.fixture(scope="module", params=KINDS)
def run(request, params32, reference_dir):
    """The port's forward on one batch with the official draws replayed, run once per module."""
    kind = request.param
    ref = _load(reference_dir, f"{kind}_model")
    batch = batch_from_arrays(_load(reference_dir, f"{kind}_batch"))
    model = Model(params32, OfficialAF3Config(num_msa=int(ref["num_msa"])))
    out = model(batch, num_recycles=int(ref["num_recycles"]), msa_gumbel=torch.from_numpy(ref["draw_shuffle_gumbel"]),
                sampling={"draws": _draws(ref)}, return_embeddings=True, return_distogram=True)
    valid = torch.nonzero(batch["seq_mask"]).squeeze(-1)
    return {"kind": kind, "ref": ref, "batch": batch, "model": model, "out": out, "flat": flatten(out),
            "valid": valid}


# ------------------------------------------------------------------ reference: the whole forward


def _cute_available() -> bool:
    return bool(
        torch.cuda.is_available()
        and importlib.util.find_spec("triton") is not None
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability() >= (9, 0)
    )


def _assert_fused_trunk_model_matches_official(kind, params32, reference_dir, *, backend: str, log_prefix: str):
    ref = _load(reference_dir, f"{kind}_model")
    batch = {k: v.to("cuda") for k, v in batch_from_arrays(_load(reference_dir, f"{kind}_batch")).items()}
    policy = FastPolicy(backend=backend, dtype=torch.float32, band_rows=24, trimul_band_rows=16)
    model = Model(params32.to(device="cuda"), OfficialAF3Config(num_msa=int(ref["num_msa"])), fast_policy=policy)
    sampling = {"draws": _draws(ref)} if backend == "triton" else {"draws": _draws(ref), "attention_backend": backend}
    out = model(
        batch,
        num_recycles=int(ref["num_recycles"]),
        msa_gumbel=torch.from_numpy(ref["draw_shuffle_gumbel"]),
        sampling=sampling,
        return_embeddings=True,
        return_distogram=True,
    )
    flat = {k: v.cpu() for k, v in flatten(out).items()}
    valid = torch.nonzero(batch["seq_mask"]).squeeze(-1).cpu()
    failures = []
    for key in LAYOUT:
        rel = per_vector(key, flat[key], ref[f"out_{key}"], valid)
        print(f"PARITY {log_prefix}/{kind}/{key} per_vector_rel={rel:.3e} limit={LIMIT:.0e}")
        if rel > LIMIT:
            failures.append(f"{key}: {rel:.3e}")
    assert not failures, f"{kind}: above {LIMIT:.0e}: {failures}"


@pytest.mark.cuda
@pytest.mark.skipif(not (importlib.util.find_spec("triton") and torch.cuda.is_available()), reason="needs a GPU")
@pytest.mark.parametrize("kind", KINDS)
def test_fused_trunk_model_matches_official(kind, params32, reference_dir):
    """The fused Triton stacks in float32, in bands with tail bands, against the whole official forward."""
    _assert_fused_trunk_model_matches_official(
        kind, params32, reference_dir, backend="triton", log_prefix="fused-model"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _cute_available(), reason="needs SM90+ CUDA, Triton, and CuTe DSL")
@pytest.mark.parametrize("kind", KINDS)
def test_fused_cute_trunk_model_matches_official(kind, params32, reference_dir):
    """The fused CuTe stacks in float32, in bands with tail bands, against the whole official forward."""
    _assert_fused_trunk_model_matches_official(
        kind, params32, reference_dir, backend="cute", log_prefix="fused-cute-model"
    )


@pytest.mark.cuda
@pytest.mark.skipif(not _cute_available(), reason="needs SM90+ CUDA, Triton, and CuTe DSL")
@pytest.mark.parametrize("kind", KINDS)
def test_bf16_offload_cute_matches_triton(kind, official_params, reference_dir):
    """The BF16 whole-offload CuTe path matches non-offload bit-for-bit and tracks Triton and official FP32."""
    ref = _load(reference_dir, f"{kind}_model")
    batch = {k: v.to("cuda") for k, v in batch_from_arrays(_load(reference_dir, f"{kind}_batch")).items()}
    params_gpu = official_params.to(device="cuda")
    cfg = OfficialAF3Config(num_msa=int(ref["num_msa"]))
    gumbel = torch.from_numpy(ref["draw_shuffle_gumbel"])
    num_recycles = int(ref["num_recycles"])
    draws = _draws(ref)
    valid = torch.nonzero(batch["seq_mask"]).squeeze(-1).cpu()
    compare_keys = (
        "pair_embeddings",
        "single_embeddings",
        "atom_positions",
        "predicted_lddt",
        "ptm",
        "iptm",
        "ranking_confidence",
    )

    def _run(bk: str, *, offload: bool) -> dict[str, torch.Tensor]:
        policy = FastPolicy(backend=bk, dtype=torch.bfloat16, band_rows=64, trimul_band_rows=256)
        model = Model(
            params_gpu,
            cfg,
            PrecisionPolicy("official"),
            fast_policy=policy,
            offload_whole_trunk=offload,
            offload_whole_chained=offload,
        )
        sampling = {
            "draws": draws,
            "attention_backend": bk,
            "token_bias_projection": "triton",
            "band_rows": 64,
            "offload_whole": offload,
            "cache_dtype": torch.bfloat16,
        }
        out = model(
            batch,
            num_recycles=num_recycles,
            msa_gumbel=gumbel,
            sampling=sampling,
            return_embeddings=True,
            return_distogram=False,
        )
        return {
            key: (out["diffusion_samples"]["atom_positions"] if key == "atom_positions" else out[key]).cpu()
            for key in compare_keys
        }

    triton_off = _run("triton", offload=True)
    cute_off = _run("cute", offload=True)
    if kind == "protein":
        cute_gpu = _run("cute", offload=False)
        for key in compare_keys:
            _assert_equal_with_nan(cute_off[key], cute_gpu[key], f"{kind}/{key}")

    failures = []
    for key in compare_keys:
        want = ref[f"out_{key}"]
        cu_med, cu_max, cu_rmse, _ = _per_vector_metrics(key, cute_off[key], want, valid)
        tr_med, tr_max, tr_rmse, _ = _per_vector_metrics(key, triton_off[key], want, valid)
        _, _, pair_rmse, pair_abs = _per_vector_metrics(key, cute_off[key], triton_off[key], valid)
        print(
            f"PARITY bf16-cute/{kind}/{key} cute_vs_off=({cu_med:.3e},{cu_max:.3e},rmse={cu_rmse:.3e}) "
            f"triton_vs_off=({tr_med:.3e},{tr_max:.3e},rmse={tr_rmse:.3e}) "
            f"cute_vs_triton=(rmse={pair_rmse:.3e},abs={pair_abs:.3e})"
        )
        if key in ("pair_embeddings", "single_embeddings"):
            if cu_med > 1.25 * tr_med + 1e-2:
                failures.append(f"{key} med vs off: {cu_med:.3e} > 1.25*{tr_med:.3e}+1e-2")
            if cu_max > 1.25 * tr_max + 1e-2:
                failures.append(f"{key} max vs off: {cu_max:.3e} > 1.25*{tr_max:.3e}+1e-2")
            if cu_rmse > 1.25 * tr_rmse + 1e-2:
                failures.append(f"{key} rmse vs off: {cu_rmse:.3e} > 1.25*{tr_rmse:.3e}+1e-2")
            if pair_rmse > 2e-2:
                failures.append(f"{key} cute vs triton rmse: {pair_rmse:.3e} > 2e-2")
        elif key in ("atom_positions", "predicted_lddt"):
            if cu_rmse > 1.5 * tr_rmse + 1e-2:
                failures.append(f"{key} rmse vs off: {cu_rmse:.3e} > 1.5*{tr_rmse:.3e}+1e-2")
            if pair_rmse > 2e-2:
                failures.append(f"{key} cute vs triton rmse: {pair_rmse:.3e} > 2e-2")
        elif pair_abs > 0.025:
            failures.append(f"{key} cute vs triton abs: {pair_abs:.3e} > 2.5e-2")
    assert not failures, f"{kind}: bf16 cute offload parity failed: {failures}"


def test_model_matches_official(run):
    kind, ref, flat, valid = run["kind"], run["ref"], run["flat"], run["valid"]
    assert torch.equal(flat["mask"], torch.from_numpy(ref["out_mask"]))
    ulps = (flat["bin_edges"].view(torch.int32).long()
            - torch.from_numpy(ref["out_bin_edges"]).view(torch.int32).long()).abs()
    assert int(ulps.max()) <= 1
    failures = []
    for key in LAYOUT:
        want = ref[f"out_{key}"]
        rel = per_vector(key, flat[key], want, valid)
        spread = per_vector(key, ref[f"piecewise_{key}"], want, valid)
        vs_piecewise = per_vector(key, flat[key], ref[f"piecewise_{key}"], valid)
        diff, scale = _global(flat[key], want)
        print(f"PARITY model/{kind}/{key} per_vector_rel={rel:.3e} max_abs_diff={diff:.3e} output_scale={scale:.6g} "
              f"official_spread={spread:.3e} vs_official_piecewise={vs_piecewise:.3e} limit={LIMIT:.0e}")
        assert spread <= LIMIT, f"{kind}/{key}: official AF3 disagrees with itself by {spread:.3e}"
        if rel > LIMIT:
            failures.append(f"{key}: {rel:.3e}")
    assert not failures, f"{kind}: above {LIMIT:.0e}: {failures}"


# ------------------------------------------------------------------ random weights


@pytest.fixture(scope="module")
def random_params(random_af3_params):
    return random_af3_params


def test_fused_trunk_ops_compute_the_reference_model(random_params):
    """The fused stacks on their PyTorch backend, in bands with tail bands, give the reference forward.

    This covers the wiring: the trunk, MSA, template and confidence pairformer stacks all dispatch."""
    batch, _ = synthetic_model_batch(seed=3)
    params = random_params.to(dtype=torch.float32)
    kwargs = {"num_recycles": 1, "sampling": {"num_steps": 2, "num_samples": 1}, "return_embeddings": True}
    want = Model(params, OfficialAF3Config(num_msa=4))(batch, generator=torch.Generator().manual_seed(4), **kwargs)
    policy = FastPolicy(backend="torch", dtype=torch.float32, band_rows=5, trimul_band_rows=6)
    got = Model(params, OfficialAF3Config(num_msa=4), fast_policy=policy)(
        batch, generator=torch.Generator().manual_seed(4), **kwargs)
    for key in ("pair_embeddings", "single_embeddings", "full_pae", "predicted_lddt"):
        torch.testing.assert_close(got[key], want[key], atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(got["diffusion_samples"]["atom_positions"],
                               want["diffusion_samples"]["atom_positions"], atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="trunk dtype"):
        Model(params, OfficialAF3Config(num_msa=4), fast_policy=FastPolicy(backend="torch"))


def test_the_packed_layout_builds_one_set_of_gathers_for_the_input_embedding_and_the_sampler(random_params,
                                                                                            monkeypatch):
    """A forward of the packed layout cuts the gathers once, and the trunk's input embedding and the sampler read that
    set. The padded layout passes none, so every atom module reads the batch's own gathers."""
    import src.models.af3.model as model_module

    batch, _ = synthetic_model_batch(seed=3)   # 148 real atoms
    params = random_params.to(dtype=torch.float32)
    kwargs = {"num_recycles": 0, "sampling": {"num_steps": 2, "num_samples": 1}}
    cuts, seen = [], {}
    original_pack, original_embed = model_module.pack_atom_gathers, model_module.create_target_feat_embedding
    original_sample = model_module.diffusion.sample_diffusion

    def pack(*args, **kw):
        cuts.append(original_pack(*args, **kw))
        return cuts[-1]

    def embed(*args, gathers=None, **kw):
        seen.setdefault("embedding", []).append(gathers)
        return original_embed(*args, gathers=gathers, **kw)

    def sample(*args, gathers=None, **kw):
        seen.setdefault("sampler", []).append(gathers)
        return original_sample(*args, gathers=gathers, **kw)

    monkeypatch.setattr(model_module, "pack_atom_gathers", pack)
    monkeypatch.setattr(model_module, "create_target_feat_embedding", embed)
    monkeypatch.setattr(model_module.diffusion, "sample_diffusion", sample)
    want = Model(params, OfficialAF3Config(num_msa=4))(batch, generator=torch.Generator().manual_seed(4), **kwargs)
    assert not cuts and seen == {"embedding": [None], "sampler": [None]}
    seen.clear()
    got = Model(params, OfficialAF3Config(num_msa=4), atom_layout="packed")(
        batch, generator=torch.Generator().manual_seed(4), **kwargs)
    assert len(cuts) == 1 and seen["embedding"][0] is cuts[0] and seen["sampler"][0] is cuts[0]
    torch.testing.assert_close(got["diffusion_samples"]["atom_positions"],
                               want["diffusion_samples"]["atom_positions"], atol=1e-4, rtol=1e-4)
    for key in ("full_pae", "predicted_lddt"):
        torch.testing.assert_close(got[key], want[key], atol=1e-4, rtol=1e-4)
    with pytest.raises(ValueError, match="atom_layout is one of padded, packed"):
        Model(params, atom_layout="flat")


@pytest.mark.slow
def test_a_16bit_recycled_pair_changes_nothing(random_params):
    """Keeping the BF16 trunk's pair in BF16 between passes, instead of the official float32 cast, gives
    bit-identical outputs: the cast adds no information and every consumer casts what it reads."""
    batch, _ = synthetic_model_batch(seed=4)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=6, trimul_band_rows=6)
    kwargs = {"num_recycles": 1, "sampling": {"num_steps": 1, "num_samples": 1}, "return_embeddings": True}
    lean = Model(random_params, OfficialAF3Config(num_msa=4), PrecisionPolicy("official"), fast_policy=policy)
    assert lean.trunk_ops.keep_16bit_pair
    cast = Model(random_params, OfficialAF3Config(num_msa=4), PrecisionPolicy("official"), fast_policy=policy)
    cast.trunk_ops = dataclasses.replace(cast.trunk_ops, keep_16bit_pair=False)
    got = lean(batch, generator=torch.Generator().manual_seed(5), **kwargs)
    want = cast(batch, generator=torch.Generator().manual_seed(5), **kwargs)
    assert got["pair_embeddings"].dtype == torch.float32
    for key in ("pair_embeddings", "single_embeddings", "full_pae", "predicted_lddt"):
        assert torch.equal(got[key], want[key]), key
    assert torch.equal(got["diffusion_samples"]["atom_positions"], want["diffusion_samples"]["atom_positions"])


