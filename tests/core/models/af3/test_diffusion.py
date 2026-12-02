"""Diffusion group: noise schedule, denoiser and sampler.

Reference tests read the ``.npz`` files of ``tools/parity/af3/diffusion.py``: official AF3 run
in float32 on CPU on the ``protein`` and ``complex`` batches of the features group. The tests read
the ``complex`` batch. They need ``STREAMFOLD_AF3_WEIGHTS`` and ``STREAMFOLD_AF3_REFERENCE_DIR``. The
sampler test replays the random draws that the JAX sampler used: 4 steps and 2 samples. The other
tests use random weights and a synthetic batch.

Parity is per vector over valid tokens (or valid token pairs): the largest
``||ours_v - official_v||_inf / ||official_v||_inf``. The limit is ``1e-4`` for single modules and
``1e-3`` for everything else: every stage of the denoiser, its conditioning included, and the 4-step
sampler. The largest measured errors are ``2.6e-4`` in the denoiser and ``2.2e-5`` in the 4-step
sampler. The sampler's noise level of every step equals the JAX replay's bit for bit. Run with ``-s``
to print every case with its global maximum absolute difference and output scale.
"""

import importlib.util
import os

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.models.af3 import ParamScope, random_official_params
from src.models.af3 import diffusion as dh
from src.models.af3.atom_attention import create_target_feat_embedding
from src.models.af3.blocks import self_attention
from src.models.af3.features import AtomCrossAtt, batch_from_arrays, pack_atom_gathers
from src.runtime.memory import restore_pair
from tests.core.models.af3.test_features import synthetic_batch

REFERENCE_GROUP = "diffusion"

KINDS = ("complex",)  # the reference files also hold "protein"; the two-chain batch covers its stages
MODULE, BLOCK = 1e-4, 1e-3


def parity(case, got, want, valid, limit):
    """Per-vector parity, printed and returned. The leading axes that ``valid`` covers index the vectors."""
    want = torch.as_tensor(np.asarray(want)).double()
    got = got.detach().cpu().double()
    assert tuple(got.shape) == tuple(want.shape), f"{case}: shape {tuple(got.shape)} != {tuple(want.shape)}"
    valid = torch.as_tensor(np.asarray(valid)).bool()
    assert tuple(got.shape[:valid.ndim]) == tuple(valid.shape), f"{case}: mask {tuple(valid.shape)}"
    ours = got.reshape(*valid.shape, -1)[valid]
    theirs = want.reshape(*valid.shape, -1)[valid]
    err = (ours - theirs).abs().amax(-1)
    norm = theirs.abs().amax(-1)
    rel = torch.where(norm > 0, err / norm.clamp_min(1e-300),
                      torch.where(err > 0, torch.full_like(err, float("inf")), torch.zeros_like(err)))
    per_vector = rel.max().item()
    diff = (got - want).abs().max().item()
    scale = want.abs().max().item()
    print(f"PARITY {case} per_vector_rel={per_vector:.3e} max_abs_diff={diff:.3e} output_scale={scale:.6g} "
          f"limit={limit:g}")
    return per_vector


def check(case, got, want, valid, limit):
    per_vector = parity(case, got, want, valid, limit)
    assert per_vector <= limit, f"{case}: per-vector relative error {per_vector:.3e} above {limit:g}"


def _load(reference_dir, name):
    path = reference_dir / f"{name}.npz"
    if not path.exists():
        pytest.skip(f"missing reference {path}")
    with np.load(path) as data:
        return {k: data[k] for k in data.files}


def _embeddings(ref):
    return {k[len("in_emb_"):]: torch.from_numpy(v) for k, v in ref.items() if k.startswith("in_emb_")}


@pytest.fixture(scope="module")
def head32(official_params):
    return ParamScope(official_params.to(dtype=torch.float32), dh.HEAD_SCOPE)


@pytest.fixture(scope="module", params=KINDS)
def ref_batch(request, reference_dir):
    kind = request.param
    batch = batch_from_arrays(_load(reference_dir, f"{kind}_batch"))
    seq_mask = batch["seq_mask"]
    return kind, batch, seq_mask, seq_mask[:, None] & seq_mask[None, :]


# ------------------------------------------------------------------ reference: noise


def test_noise_schedule_matches_official(reference_dir):
    ref = _load(reference_dir, "noise")
    for steps in (200, 4):
        want = ref[f"out_schedule_{steps}"]
        check(f"noise/schedule_{steps}", dh.noise_levels(steps), want, np.ones(want.shape, bool), MODULE)


# ------------------------------------------------------------------ reference: head


DENOISER_LIMITS = {
    "single_cond": BLOCK, "pair_cond": BLOCK, "token_atoms_act": MODULE, "enc_token_act": BLOCK,
    "transformer_input": BLOCK, "transformer_output": BLOCK, "output_norm": BLOCK, "position_update": BLOCK,
}


def test_denoiser_matches_official(head32, reference_dir, ref_batch):
    kind, batch, seq_mask, pair_mask = ref_batch
    ref = _load(reference_dir, f"{kind}_denoiser")
    emb = _embeddings(ref)
    pair_cond = dh.pair_conditioning(head32, batch, emb["pair"])
    for i, level in enumerate(ref["in_noise_level"]):
        positions = torch.from_numpy(ref["in_positions_noisy"][i])
        trace = {}
        out = dh.diffusion_head(head32, positions, float(level), batch, emb, trace=trace)
        case = f"{kind}/denoiser_sigma{level:g}"
        for name, limit in DENOISER_LIMITS.items():
            check(f"{case}/{name}", trace[name], ref[f"out_{name}"][i], pair_mask if name == "pair_cond" else seq_mask,
                  limit)
        check(f"{case}/positions_denoised", out, ref["out_positions_denoised"][i], seq_mask, BLOCK)
        assert out[~batch["pred_dense_atom_mask"]].abs().max() == 0
        # The cached pair conditioning, and every cached position-free part, give the same numbers as
        # the official rebuild.
        cached = dh.diffusion_head(head32, positions, float(level), batch, emb, pair_cond=pair_cond)
        assert torch.equal(cached, out)
        static = dh.diffusion_static(head32, batch, emb, pair_cond=pair_cond)
        assert torch.equal(dh.diffusion_head(head32, positions, float(level), batch, emb, static=static), out)


def test_sampler_matches_official_with_replayed_draws(head32, reference_dir, ref_batch):
    kind, batch, seq_mask, _ = ref_batch
    ref = _load(reference_dir, f"{kind}_sampler")
    num_steps, num_samples = int(ref["in_num_steps"]), int(ref["in_num_samples"])
    check(f"{kind}/sampler/noise_levels", dh.noise_levels(num_steps), ref["out_noise_levels"],
          np.ones(num_steps + 1, bool), MODULE)
    draws = dh.SamplerDraws(*(torch.from_numpy(ref[f"in_draw_{k}"])
                              for k in ("initial", "rotation_draws", "translation", "noise")))
    out = dh.sample_diffusion(head32, batch, _embeddings(ref), num_steps=num_steps, num_samples=num_samples,
                              draws=draws, return_trajectory=True)
    # The noise level of every denoiser call, against the JAX replay's t_hat.
    t_hat = torch.from_numpy(ref["out_t_hat"])
    t_hat_diff = (out["t_hat"].double() - t_hat.double()).abs().max().item()
    print(f"PARITY {kind}/sampler/t_hat max_abs_diff={t_hat_diff:.3e} output_scale={t_hat.abs().max().item():.6g} "
          f"identical={torch.equal(out['t_hat'], t_hat)}")
    assert out["t_hat"].dtype == torch.float32 and torch.equal(out["t_hat"], t_hat)
    valid = seq_mask[None].expand(num_samples, -1)
    for step in range(num_steps):
        check(f"{kind}/sampler/step{step + 1}_of_{num_steps}_vs_jax_replay", out["trajectory"][step],
              ref["out_replay_trajectory"][step], valid, BLOCK)
    check(f"{kind}/sampler/atom_positions_{num_steps}steps_{num_samples}samples", out["atom_positions"],
          ref["out_atom_positions"], valid, BLOCK)
    assert torch.equal(out["mask"], torch.from_numpy(ref["out_mask"]))


# ------------------------------------------------------------------ random weights, synthetic batch


def _token_batch(num_tokens, seed=0, num_ligand_atoms=8):
    """``synthetic_batch`` of the features tests plus the token features of the relative encoding."""
    batch, real, rng = synthetic_batch(num_tokens, seed=seed, num_ligand_atoms=num_ligand_atoms)
    token = np.zeros(num_tokens, np.int64)
    token[:real] = np.arange(real) + 1
    residue, asym = token.copy(), np.zeros(num_tokens, np.int64)
    asym[:real] = 1
    asym[16:real] = 2  # the ligand tokens of synthetic_layout form a second chain
    residue[16:real] = 1
    batch.update(batch_from_arrays({
        "token_index": token, "residue_index": residue, "asym_id": asym, "entity_id": asym.copy(),
        "sym_id": (asym > 0).astype(np.int64), "seq_mask": np.arange(num_tokens) < real,
    }))
    return batch, real, rng


@pytest.fixture(scope="module")
def random_head(random_af3_params):
    return ParamScope(random_af3_params, dh.HEAD_SCOPE)


def _random_embeddings(num_tokens, generator):
    return {
        "single": torch.randn(num_tokens, 384, generator=generator),
        "pair": torch.randn(num_tokens, num_tokens, 128, generator=generator),
        "target_feat": torch.randn(num_tokens, 447, generator=generator),
    }


@pytest.mark.parametrize("num_samples", [2])
@pytest.mark.parametrize("batch_samples", [False, True])
def test_draw_tokens_gives_the_real_atoms_of_a_padded_batch_the_unpadded_draws(num_samples, batch_samples):
    """A batch padded from 7 to 10 tokens, with ``draw_tokens=7``, draws the numbers of the 7-token batch in the
    same order, so a denoiser that treats each atom on its own returns the same real atoms."""
    mask = torch.rand(7, 24, generator=torch.Generator().manual_seed(1)) > 0.3
    padded_mask = F.pad(mask, (0, 0, 0, 3))
    inputs = []

    def denoiser(positions, noise_level):
        inputs.append(positions)
        return 0.5 * positions

    kwargs = {"num_steps": 3, "num_samples": num_samples, "batch_samples": batch_samples}
    want = dh.sample(denoiser, mask, generator=torch.Generator().manual_seed(0), **kwargs)
    unpadded = list(inputs)
    inputs.clear()
    got = dh.sample(denoiser, padded_mask, generator=torch.Generator().manual_seed(0), draw_tokens=7, **kwargs)
    assert got["atom_positions"].shape == (num_samples, 10, 24, 3)
    torch.testing.assert_close(got["atom_positions"][:, :7] * mask[..., None],
                               want["atom_positions"] * mask[..., None], atol=1e-6, rtol=1e-6)
    for a, b in zip(inputs, unpadded, strict=True):
        torch.testing.assert_close(a[..., :7, :, :] * mask[..., None], b * mask[..., None], atol=1e-6, rtol=1e-6)
    # Without draw_tokens the padded batch draws other numbers for its real atoms.
    other = dh.sample(denoiser, padded_mask, generator=torch.Generator().manual_seed(0), **kwargs)
    assert not torch.allclose(other["atom_positions"][:, :7] * mask[..., None], want["atom_positions"] * mask[..., None])


@pytest.mark.slow
def test_sampler_runs_and_pair_cond_cache_is_exact(random_head):
    num_tokens = 28
    batch, real, _ = _token_batch(num_tokens)
    gen = torch.Generator().manual_seed(1)
    emb = _random_embeddings(num_tokens, gen)
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    cached = dh.sample_diffusion(random_head, batch, emb, num_steps=3, num_samples=2, draws=draws)
    rebuilt = dh.sample_diffusion(random_head, batch, emb, num_steps=3, num_samples=2, draws=draws,
                                  cache_pair_cond=False)
    pair_cond_only = dh.sample_diffusion(random_head, batch, emb, num_steps=3, num_samples=2, draws=draws,
                                         cache_static=False)
    assert cached["atom_positions"].shape == (2, num_tokens, 24, 3)
    assert cached["mask"].shape == (2, num_tokens, 24)
    assert torch.isfinite(cached["atom_positions"]).all()
    # Every cached part is the tensor each call would rebuild, so the samples are bit-identical.
    assert torch.equal(cached["atom_positions"], rebuilt["atom_positions"])
    assert torch.equal(cached["atom_positions"], pair_cond_only["atom_positions"])
    # The returned mask is a new tensor, as the official jnp.tile is, not a view of the batch mask.
    atom_mask = batch["pred_dense_atom_mask"]
    assert torch.equal(cached["mask"], atom_mask[None].expand(2, -1, -1))
    assert cached["mask"].untyped_storage().data_ptr() != atom_mask.untyped_storage().data_ptr()
    # Draws of another floating dtype are read as float32: float64 draws that hold the same values
    # give the same samples, in float32.
    wide = dh.SamplerDraws(*(x.double() for x in (draws.initial, draws.rotation, draws.translation, draws.noise)))
    from_wide = dh.sample_diffusion(random_head, batch, emb, num_steps=3, num_samples=2, draws=wide)
    assert from_wide["atom_positions"].dtype == torch.float32
    assert torch.equal(from_wide["atom_positions"], cached["atom_positions"])
    # Projecting the token logits per call from the cached normalized pair gives the same numbers.
    per_call = dh.sample_diffusion(random_head, batch, emb, num_steps=3, num_samples=2, draws=draws,
                                   cache_pair_logits=False)
    assert torch.equal(per_call["atom_positions"], cached["atom_positions"])
    # Row bands change only the rounding of matrix products of another shape.
    banded = dh.sample_diffusion(random_head, batch, emb, num_steps=3, num_samples=2, draws=draws,
                                 cache_pair_logits=False, band_rows=5)
    torch.testing.assert_close(banded["atom_positions"], cached["atom_positions"], atol=1e-4, rtol=1e-5)
    # One batched denoiser call per step, as the official vmap runs the samples, gives the same samples
    # up to the rounding of larger matrix products.
    batched = dh.sample_diffusion(random_head, batch, emb, num_steps=3, num_samples=2, draws=draws,
                                  batch_samples=True)
    torch.testing.assert_close(batched["atom_positions"], cached["atom_positions"], atol=1e-4, rtol=1e-5)
    free_batched = dh.sample_diffusion(random_head, batch, emb, num_steps=2, num_samples=2, batch_samples=True,
                                       generator=torch.Generator().manual_seed(3))
    free_serial = dh.sample_diffusion(random_head, batch, emb, num_steps=2, num_samples=2,
                                      generator=torch.Generator().manual_seed(3))
    torch.testing.assert_close(free_batched["atom_positions"], free_serial["atom_positions"], atol=1e-4, rtol=1e-5)
    # Without draws the generator supplies them, and the argument counts are honored.
    free = dh.sample_diffusion(random_head, batch, emb, num_steps=2, num_samples=1,
                               generator=torch.Generator().manual_seed(2), return_trajectory=True)
    assert free["atom_positions"].shape == (1, num_tokens, 24, 3) and free["trajectory"].shape[:2] == (2, 1)


def test_in_place_normalization(random_head):
    num_tokens = 28
    batch, _, _ = _token_batch(num_tokens)
    emb = _random_embeddings(num_tokens, torch.Generator().manual_seed(1))
    kept = dh.diffusion_static(random_head, batch, emb, cache_pair_logits=False, band_rows=5)
    freed = dh.diffusion_static(random_head, batch, emb, cache_pair_logits=False, keep_pair_cond=False, band_rows=5)
    # keep_pair_cond keeps the conditioning apart; without it each band is normalized over its input.
    assert not torch.equal(kept.pair_cond, kept.token_pair_act)
    assert freed.pair_cond is None
    assert torch.equal(freed.token_pair_act, kept.token_pair_act)
    transformer = random_head.child("transformer")
    projection = dh.super_block_projection(transformer, kept.token_pair_act, 1)
    logits = dh.super_block_logits(transformer, kept.token_pair_act, 1)
    for block in range(4):
        one = dh.block_logits(projection, block)
        assert one.is_contiguous() and torch.equal(one, logits[block])
    cached = dh.diffusion_static(random_head, batch, emb, keep_pair_cond=False, band_rows=5)
    assert cached.token_pair_act is None and len(cached.token_pair_logits) == 6
    assert all(torch.equal(got, dh.super_block_logits(transformer, kept.token_pair_act, index))
               for index, got in enumerate(cached.token_pair_logits))


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("cache_pair_logits", [False])
def test_offloading_the_trunk_pair_changes_no_sample(cache_pair_logits, random_af3_params):
    head = ParamScope(random_af3_params.to(device="cuda"), dh.HEAD_SCOPE)
    num_tokens = 28
    batch, _, _ = _token_batch(num_tokens)
    batch = {k: v.to("cuda") for k, v in batch.items()}
    gen = torch.Generator().manual_seed(8)
    emb = {k: v.to("cuda") for k, v in _random_embeddings(num_tokens, gen).items()}
    draws = dh.SamplerDraws.draw(3, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = {"num_steps": 3, "num_samples": 2, "draws": draws, "cuda_graph": True, "band_rows": 5,
              "cache_pair_logits": cache_pair_logits}
    kept = dh.sample_diffusion(head, batch, emb, **kwargs)
    moved = dict(emb)
    offloaded = dh.sample_diffusion(head, batch, moved, offload_pair=True, **kwargs)
    assert moved["pair"].device.type == "cpu" and emb["pair"].is_cuda
    assert not moved["pair"].is_pinned()                   # ordinary pageable host memory
    assert torch.equal(offloaded["atom_positions"], kept["atom_positions"])
    restore_pair(moved, "cuda")
    assert moved["pair"].is_cuda and torch.equal(moved["pair"], emb["pair"])
    # The pair leaves the GPU before the rest of the static build: the hook sees the conditioning built.
    seen = []
    dh.diffusion_static(head, batch, emb, keep_pair_cond=False, band_rows=5, cache_pair_logits=cache_pair_logits,
                        after_pair_cond=lambda: seen.append(True))
    assert seen == [True]


def test_real_tokens_do_not_depend_on_padding(random_head):
    """Padded tokens carry junk trunk outputs and positions. Nothing real may read them."""
    outs = []
    for num_tokens in (28, 32):
        batch, real, _ = _token_batch(num_tokens)
        gen = torch.Generator().manual_seed(3)
        emb = _random_embeddings(real, gen)
        pad = num_tokens - real
        emb = {
            "single": F.pad(emb["single"], (0, 0, 0, pad), value=7.0),
            "pair": F.pad(emb["pair"], (0, 0, 0, pad, 0, pad), value=-3.0),
            "target_feat": F.pad(emb["target_feat"], (0, 0, 0, pad), value=2.0),
        }
        draws = dh.SamplerDraws.draw(2, 1, (real, 24), generator=gen)
        draws = dh.SamplerDraws(F.pad(draws.initial, (0, 0, 0, 0, 0, pad), value=5.0), draws.rotation,
                                draws.translation, F.pad(draws.noise, (0, 0, 0, 0, 0, pad), value=5.0))
        positions = F.pad(torch.randn(real, 24, 3, generator=gen) * 10, (0, 0, 0, 0, 0, pad), value=9.0)
        denoised = dh.diffusion_head(random_head, positions, 12.0, batch, emb)
        sampled = dh.sample_diffusion(random_head, batch, emb, num_steps=2, num_samples=1, draws=draws)
        mask = batch["pred_dense_atom_mask"][:real]
        outs.append((denoised[:real], sampled["atom_positions"][0, :real] * mask[..., None]))
    for a, b in zip(*outs, strict=True):
        torch.testing.assert_close(a, b, rtol=1e-5, atol=1e-5)


# The bounds of the packed layout against the padded one, relative to the output scale: P1 of gate 37, the atom packing
# gate. The products see fewer rows, so the bits may move with the thread count. The trunk's input embedding takes the
# float32 bound in every dtype: its atom encoder runs in float32 whatever the dtype (src/models/af3/atom_attention.py:509,
# :238-243), so its rounding moves with the CPU's math library.
PACKED_FLOAT32, PACKED_FLOAT64 = 1e-5, 1e-10


def _within_scale(got, want, valid, bound):
    """The largest difference of ``got`` and ``want`` where ``valid`` holds is at most ``bound`` of ``want``'s scale."""
    diff = ((got.double() - want.double()) * valid).abs().max().item()
    return diff <= bound * (want.double() * valid).abs().max().item()


@pytest.mark.parametrize("dtype, bound", [pytest.param(torch.float32, PACKED_FLOAT32, id="float32"),
                                          pytest.param(torch.float64, PACKED_FLOAT64, id="float64")])
@pytest.mark.parametrize("num_ligand_atoms, num_tokens", [pytest.param(8, 32, id="148-atoms"),
                                                          pytest.param(20, 48, id="160-atoms")])
def test_the_packed_layout_gives_the_padded_outputs(random_af3_params, num_ligand_atoms, num_tokens, dtype, bound):
    """The trunk's input embedding, and a denoiser call without the static parts, with them, with the banded store
    build and with recompute mode's static parts, on the real atoms. Empty slots read zero in both layouts."""
    params = random_af3_params.to(dtype=dtype)
    head = ParamScope(params, dh.HEAD_SCOPE)
    batch, real, _ = _token_batch(num_tokens, num_ligand_atoms=num_ligand_atoms)
    mask = batch["pred_dense_atom_mask"]
    packed = pack_atom_gathers(AtomCrossAtt.from_batch(batch), mask)
    assert packed.token_atoms_to_queries.shape[0] < AtomCrossAtt.from_batch(batch).token_atoms_to_queries.shape[0]
    gen = torch.Generator().manual_seed(7)
    emb = {k: v.to(dtype) for k, v in _random_embeddings(num_tokens, gen).items()}
    positions = (torch.randn(2, num_tokens, 24, 3, generator=gen) * 10 * mask[..., None]).to(dtype)

    def outputs(gathers):
        statics = {"store": {}, "banded store": {"keep_pair_cond": False, "band_rows": 8, "cache_in_bands": True},
                   "recompute": {"cache_pair_logits": False}}
        out = {"no static": dh.diffusion_head(head, positions, 12.0, batch, emb, gathers=gathers)}
        for name, kwargs in statics.items():
            static = dh.diffusion_static(head, batch, emb, gathers=gathers, **kwargs)
            out[name] = dh.diffusion_head(head, positions, 3.0, batch, emb, gathers=gathers, static=static)
        out["target_feat"] = create_target_feat_embedding(ParamScope(params, "diffuser"), batch, dtype=dtype,
                                                          gathers=gathers)
        return out

    want, got = outputs(None), outputs(packed)
    for name in want:
        assert want[name].dtype == dtype, name
        valid = batch["seq_mask"][:, None] if name == "target_feat" else mask[None, ..., None]
        limit = PACKED_FLOAT32 if name == "target_feat" else bound
        assert _within_scale(got[name], want[name], valid, limit), name
        if name != "target_feat":
            assert not (got[name] * ~valid).any() and not (want[name] * ~valid).any(), name


def test_the_packed_layout_gives_the_padded_samples_of_the_long_input_settings(random_head):
    """The settings of the long-input configuration on the CPU: the atom pair conditioning gathered in bands, the
    banded store build, the BF16 cache and the logits in host memory."""
    batch, _, _ = _token_batch(32)
    gen = torch.Generator().manual_seed(9)
    emb = _random_embeddings(32, gen)
    draws = dh.SamplerDraws.draw(2, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = {"num_steps": 2, "num_samples": 2, "draws": draws, "attention_backend": "torch", "band_rows": 8,
              "offload_whole": True, "host_logits": True, "cache_dtype": torch.bfloat16, "batch_samples": True}
    want = dh.sample_diffusion(random_head, batch, dict(emb), **kwargs)
    got = dh.sample_diffusion(random_head, batch, dict(emb), **kwargs,
                              gathers=pack_atom_gathers(AtomCrossAtt.from_batch(batch), batch["pred_dense_atom_mask"]))
    assert torch.isfinite(want["atom_positions"]).all()
    torch.testing.assert_close(got["atom_positions"], want["atom_positions"], atol=1e-4, rtol=1e-5)


def test_only_the_official_highest_precision_projections_are_pinned():
    """diffusion_head.py:161, 185, 194 and 254 pass precision='highest'; no other head Linear does."""
    import ast
    import inspect

    import src.models.af3.diffusion as dh_module

    pinned = set()
    for node in ast.walk(ast.parse(inspect.getsource(dh_module))):
        if isinstance(node, ast.Call) and getattr(node.func, "id", None) == "_linear":
            name = node.args[1].value if len(node.args) > 1 and isinstance(node.args[1], ast.Constant) else None
            if any(k.arg == "highest" and getattr(k.value, "value", False) is True for k in node.keywords):
                pinned.add(name)
    assert pinned == {"pair_cond_initial_projection", "single_cond_initial_projection",
                      "noise_embedding_initial_projection", "single_cond_embedding_projection"}


_TRITON_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)


@pytest.mark.parametrize("backend", ["torch", "triton"])
def test_flash_self_attention_matches_the_reference(random_head, backend):
    """The token transformer's attention through the flash kernel, with padded keys and pair logits."""
    if backend == "triton" and not (importlib.util.find_spec("triton") and _TRITON_DEVICE):
        pytest.skip("needs CUDA, or TRITON_INTERPRET=1 with Triton")
    device = _TRITON_DEVICE if backend == "triton" else "cpu"
    params = random_official_params(seed=6, scale=0.1).to(device=device, dtype=torch.float32)
    layer = ParamScope(params, dh.HEAD_SCOPE).child("transformer").child(
        "__layer_stack_with_per_layer/__layer_stack_with_per_layer", layer=(1, 2))
    gen = torch.Generator().manual_seed(7)
    tokens = 21
    x = torch.randn(tokens, 768, generator=gen).to(device)
    single_cond = torch.randn(tokens, 384, generator=gen).to(device)
    pair_logits = torch.randn(16, tokens, tokens, generator=gen).to(device)
    mask = torch.ones(tokens, device=device)
    mask[-4:] = 0
    kwargs = {"num_head": 16, "single_cond": single_cond, "name": "transformer"}
    # PyTorch's default float32 matmul precision is 'highest', so both paths use full float32 products.
    want = self_attention(layer, x, mask, pair_logits, **kwargs)
    got = self_attention(layer, x, mask, pair_logits, attention_backend=backend, **kwargs)
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
@pytest.mark.parametrize("attention_backend", ["triton"])
@pytest.mark.parametrize("batch_samples", [False, True])
def test_cuda_graph_replays_the_denoiser_exactly(attention_backend, batch_samples, random_af3_params):
    if attention_backend == "triton" and not importlib.util.find_spec("triton"):
        pytest.skip("needs Triton")
    head = ParamScope(random_af3_params.to(device="cuda"), dh.HEAD_SCOPE)
    num_tokens = 28
    batch, _, _ = _token_batch(num_tokens)
    batch = {k: v.to("cuda") for k, v in batch.items()}
    gen = torch.Generator().manual_seed(8)
    emb = {k: v.to("cuda") for k, v in _random_embeddings(num_tokens, gen).items()}
    draws = dh.SamplerDraws.draw(4, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = {"num_steps": 4, "num_samples": 2, "draws": draws, "attention_backend": attention_backend,
              "batch_samples": batch_samples}
    eager = dh.sample_diffusion(head, batch, emb, **kwargs)
    graphed = dh.sample_diffusion(head, batch, emb, cuda_graph=True, **kwargs)
    assert torch.equal(graphed["atom_positions"], eager["atom_positions"])


@pytest.mark.cuda
@pytest.mark.skipif(not (torch.cuda.is_available() and importlib.util.find_spec("triton")), reason="needs CUDA and Triton")
def test_cuda_graph_replays_the_packed_denoiser_exactly(random_af3_params):
    """The graph captures one call of the packed shapes and replays it, and the samples stay near the padded ones."""
    head = ParamScope(random_af3_params.to(device="cuda"), dh.HEAD_SCOPE)
    batch, _, _ = _token_batch(48, num_ligand_atoms=20)
    batch = {k: v.to("cuda") for k, v in batch.items()}
    packed = pack_atom_gathers(AtomCrossAtt.from_batch(batch), batch["pred_dense_atom_mask"])
    gen = torch.Generator().manual_seed(8)
    emb = {k: v.to("cuda") for k, v in _random_embeddings(48, gen).items()}
    draws = dh.SamplerDraws.draw(4, 2, batch["pred_dense_atom_mask"].shape, generator=gen)
    kwargs = {"num_steps": 4, "num_samples": 2, "draws": draws, "attention_backend": "triton", "batch_samples": True}
    eager = dh.sample_diffusion(head, batch, emb, gathers=packed, **kwargs)
    graphed = dh.sample_diffusion(head, batch, emb, gathers=packed, cuda_graph=True, **kwargs)
    assert torch.equal(graphed["atom_positions"], eager["atom_positions"])
    padded = dh.sample_diffusion(head, batch, emb, cuda_graph=True, **kwargs)
    assert _within_scale(graphed["atom_positions"], padded["atom_positions"],
                         batch["pred_dense_atom_mask"][None, ..., None], PACKED_FLOAT32)
