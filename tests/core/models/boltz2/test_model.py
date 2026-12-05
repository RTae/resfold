"""The Boltz-2 forward on random weights and against the native ``model`` dumps with the replayed draws."""

import pytest
import torch

from src.models.boltz2 import diffusion as dm
from src.models.boltz2 import embedders, heads, model
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.offload_rules import RULES
from src.models.boltz2.weights import native_boundaries
from src.runtime.legacy.offload_list import parse
from tests.core.models.boltz2._parity import (
    RTOL,
    STACK_LIMIT,
    case_path,
    check,
    load_batch,
    load_npz,
    per_vector_error,
)
from tests.helpers.boltz2_batch import SMALL_CONFIG, small_params, tiny_batch

REFERENCE_GROUP = "model"
PASSES, SAMPLES, STEPS = 2, 2, 8


def test_constraints_are_refused():
    feats = tiny_batch()
    feats["contact_pair_index"] = torch.zeros(1, 2, 1, dtype=torch.long)
    with pytest.raises(NotImplementedError, match="constraints"):
        model.check_supported(feats)
    feats = tiny_batch()
    feats["template_force"] = torch.ones(1, 1, dtype=torch.bool)
    with pytest.raises(NotImplementedError, match="forced template"):
        model.check_supported(feats)


@pytest.fixture(scope="module")
def small():
    return small_params()


def test_a_random_weight_fold_runs_and_store_equals_recompute(small):
    feats = tiny_batch()
    out = {}
    for mode in dm.TOKEN_BIAS_MODES:
        g = torch.Generator().manual_seed(0)
        out[mode] = model.fold(small, feats, recycling_steps=1, sampling_steps=3, samples=2, mode=mode,
                               msa_indices=model.msa_indices_for_passes(feats, 2, g),
                               draws=dm.SamplerDraws(generator=g), config=SMALL_CONFIG)
    got = out["store"]
    assert tuple(got["sample_atom_coords"].shape) == (2, 32, 3) and got["sample_atom_coords"].isfinite().all()
    assert tuple(got["pdistogram"].shape) == (1, 6, 6, 1, 64) and tuple(got["plddt"].shape) == (2, 6)
    assert tuple(got["confidence_score"].shape) == (2,)
    for key, value in got.items():
        if isinstance(value, torch.Tensor):
            assert torch.equal(value, out["recompute"][key]), key


DIFFUSION_STAGES = ("pairwise_input", "pairwise_transitions", "atom_encoder", "pair_norm")


@pytest.mark.parametrize(("mode", "extra"), [pytest.param("store", ("token_bias",), id="store-extra0")])
def test_the_diffusion_probe_marks_its_stages_in_order(small, mode, extra):
    feats = tiny_batch()
    phases, stages = [], []
    g = torch.Generator().manual_seed(0)
    model.fold(small, feats, recycling_steps=0, sampling_steps=3, samples=2, mode=mode,
               msa_indices=model.msa_indices_for_passes(feats, 1, g), draws=dm.SamplerDraws(generator=g),
               config=SMALL_CONFIG, phase_hook=lambda name: phases.append(name),
               diffusion_probe=lambda stage: stages.append((stage, len(phases))))
    assert stages == [(stage, 2) for stage in (*DIFFUSION_STAGES, *extra, "sampler_step0", "sampler")]
    assert phases == ["embedding", "trunk", "diffusion", "confidence"]


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("use_indices", [False, True])
def test_msa_embedding_chunked_matches_unchunked(small, dtype, use_indices):
    feats = tiny_batch()
    s_inputs = embedders.input_embedding(small, feats, SMALL_CONFIG)
    p = small.scope("msa_module")
    indices = torch.tensor([3, 1, 0]) if use_indices else None
    want_m, want_mask = embedders.msa_embedding(p, s_inputs, feats, indices)
    got_m, got_mask = embedders.msa_embedding(p, s_inputs, feats, indices, dtype=dtype, seq_chunk=2)
    assert got_m.dtype == dtype
    assert torch.equal(got_mask, want_mask)
    torch.testing.assert_close(got_m, want_m.to(dtype), atol=1e-5 if dtype == torch.float32 else 0.0, rtol=1e-5)


def test_default_fold_keeps_all_msa_rows_without_subsampling(small, monkeypatch):
    feats = tiny_batch()
    seen_rows = []
    real_embed = embedders.msa_embedding

    def spy(p, s_inputs, f, msa_indices=None, **kwargs):
        m, mask = real_embed(p, s_inputs, f, msa_indices, **kwargs)
        seen_rows.append((msa_indices, int(m.shape[1])))
        return m, mask

    monkeypatch.setattr(embedders, "msa_embedding", spy)
    total_rows = int(feats["msa"].shape[1])
    out_default = model.fold(
        small, feats, recycling_steps=1, sampling_steps=2, samples=1,
        draws=dm.SamplerDraws(generator=torch.Generator().manual_seed(0)), config=SMALL_CONFIG,
    )
    assert seen_rows == [(None, total_rows), (None, total_rows)]
    explicit = [torch.arange(total_rows), torch.arange(total_rows)]
    out_explicit = model.fold(
        small, feats, recycling_steps=1, sampling_steps=2, samples=1, msa_indices=explicit,
        draws=dm.SamplerDraws(generator=torch.Generator().manual_seed(0)), config=SMALL_CONFIG,
    )
    assert torch.equal(out_default["sample_atom_coords"], out_explicit["sample_atom_coords"])


@pytest.mark.cuda
def test_the_diffusion_offload_keeps_every_bit(small):
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    params = small.to("cuda")
    feats = {k: v.cuda() for k, v in tiny_batch().items()}
    out = []
    for text in ("none", "pair:diffusion"):   # the pair in ordinary host memory while the sampler runs
        listed = parse(text, RULES, mode="store")
        g = torch.Generator().manual_seed(0)
        out.append(model.fold(params, feats, recycling_steps=1, sampling_steps=3, samples=2,
                              offload=listed,
                              msa_indices=model.msa_indices_for_passes(feats, 2, g),
                              draws=dm.SamplerDraws(generator=torch.Generator("cuda").manual_seed(0)),
                              config=SMALL_CONFIG))
    for key in ("sample_atom_coords", "z", "pae", "plddt"):
        assert torch.equal(out[0][key], out[1][key]), key


# ---- parity with the native dumps (fuse0, the released weights) ----


FOLD_OUTPUTS = ("sample_atom_coords", "s", "z", "pdistogram", "pbfactor")


def _check_the_forward(case, params, reference_dir, *, device="cpu", precision=model.Boltz2Precision(),
                       heads_limit=RTOL, tag=""):
    """The fold with native's draws, checked in two parts. The fold's own outputs run free at the stack limit. The
    confidence outputs come from the confidence module on native's coordinates with the port's ``s``, ``z`` and
    distogram, with no pair left out. Run free, a float32 rounding of the coordinates can move a distance across a
    confidence distance bin (``confidencev2.py:196-199``), and the 8 pairformer blocks then carry that flip to every
    pair. So a case with a flip prints its free-running confidence errors as ``INFO`` lines only, and a case with
    none checks them at the stack limit."""
    dump = load_npz(case_path(reference_dir, case))
    feats = {k: v.to(device) for k, v in load_batch(reference_dir, case).items()}
    draws = sorted(k for k in dump if k.startswith("draw/"))
    perms = [dump[k][:1024] for k in draws if k.endswith("randperm")]
    normals = [dump[k] for k in draws if k.endswith("randn")]
    assert len(perms) == PASSES and len(normals) == 1 + 3 * STEPS
    out = model.fold(params, feats, recycling_steps=PASSES - 1, sampling_steps=STEPS, samples=SAMPLES,
                     msa_indices=perms, draws=dm.SamplerDraws(normals), precision=precision)
    native_coords = dump["out/sample_atom_coords"].to(device)
    s_inputs = embedders.input_embedding(params, feats)
    pairformer = heads.confidence_pairformer(params, num_blocks=Boltz2Config().confidence_pairformer_blocks,
                                             policy=precision.policy())
    conf = heads.confidence(params, s_inputs, out["s"], out["z"], native_coords, feats, out["pdistogram"][:, :, :, 0],
                            pairformer)
    conf["confidence_score"] = heads.confidence_score(conf)
    flat, conf_flat = _flatten(out), _flatten(conf)
    flips = _print_bin_flips(feats, out["sample_atom_coords"], native_coords, f"{tag}{case}")
    for key in sorted(k.removeprefix("out/") for k in dump if k.startswith("out/")):
        if key == "diff_token_repr":  # native returns None, saved as a scalar
            continue
        want = dump[f"out/{key}"]
        if key in FOLD_OUTPUTS:
            check(f"{tag}{case}/model/{key}", flat[key], want, rtol=STACK_LIMIT, per_vector=STACK_LIMIT)
            continue
        if flips == 0:
            check(f"{tag}{case}/model/free_running/{key}", flat[key], want, rtol=STACK_LIMIT, per_vector=STACK_LIMIT)
        elif want.is_floating_point():
            print(f"INFO {tag}{case}/model/free_running/{key} "
                  f"per_vector_rel={per_vector_error(flat[key].detach().cpu(), want):.3e}")
        check(f"{tag}{case}/model/heads_on_native_coords/{key}", conf_flat[key], want, rtol=heads_limit,
              per_vector=heads_limit)


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex"), pytest.param("template", id="template")])
def test_the_forward_matches_native_with_the_replayed_draws(case, boltz2_params, reference_dir):
    _check_the_forward(case, boltz2_params, reference_dir)


@pytest.mark.cuda
@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_triton_forward_matches_native_in_float32(case, boltz2_params, reference_dir):
    """Section 3.5's GPU row: the Triton kernels in float32 with TF32 off. The heads on native's coordinates take
    the model limit here, as their 8 pairformer blocks are a stack."""
    if not torch.cuda.is_available():
        pytest.skip("needs CUDA and Triton")
    tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    torch.backends.cuda.matmul.allow_tf32 = torch.backends.cudnn.allow_tf32 = False
    try:
        _check_the_forward(case, boltz2_params.to("cuda"), reference_dir, device="cuda",
                           precision=model.Boltz2Precision("fp32", "triton"), heads_limit=STACK_LIMIT, tag="cuda/")
    finally:
        torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32 = tf32


def _flatten(out: dict) -> dict:
    flat = {k: v for k, v in out.items() if k != "pair_chains_iptm"}
    for i, row in out["pair_chains_iptm"].items():
        flat |= {f"pair_chains_iptm/{i}/{j}": v for j, v in row.items()}
    return flat


def _print_bin_flips(feats, coords, native, name) -> int:
    """Prints and returns how many token pairs have another confidence distance bin (``confidencev2.py:196-199``)
    with the port's free-running coordinates than with native's, and prints how close the closest bin boundary is."""
    rep = feats["token_to_rep_atom"].float().expand(coords.shape[0], -1, -1)
    d_got = torch.cdist(torch.bmm(rep, coords), torch.bmm(rep, coords))
    d_want = torch.cdist(torch.bmm(rep, native), torch.bmm(rep, native))
    bounds = native_boundaries().to(coords.device)
    flips = (d_got[..., None] > bounds).sum(-1) != (d_want[..., None] > bounds).sum(-1)
    gap = (d_want[flips][:, None] - bounds).abs().amin(-1).max().item() if flips.any() else 0.0
    print(f"INFO {name}/model/confidence_bin_flips count={int(flips.sum())} max_edge_gap={gap:.2e}")
    return int(flips.sum())
