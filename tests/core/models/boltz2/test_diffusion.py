"""The Boltz-2 diffusion module and sampler on CPU checks and against the native dumps."""

import pytest
import torch

from src.models.boltz2 import diffusion as dm
from src.models.boltz2.weights import _committed_inventory, random_params
from tests.core.models.boltz2._parity import STACK_LIMIT, case_path, check, load_batch, load_npz

REFERENCE_GROUP = "diffusion"
LEVELS = (0, 3, 7)
STEPS, SAMPLES = 8, 2


@pytest.mark.parametrize("num_steps", [-1, 0, 1])
def test_sample_schedule_rejects_fewer_than_two_steps(num_steps):
    with pytest.raises(ValueError):
        dm.sample_schedule(num_steps)


# ---- the lifetimes of the pair-conditioning input ----

PAIRWISE = f"{dm.CONDITIONING}.pairwise_conditioner"


def _device(name):
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return torch.device(name)


def _pairwise_scope(device):
    inventory = {k: v for k, v in _committed_inventory().items() if k.startswith(PAIRWISE)}
    return random_params(0, expected=inventory).to(device).scope(PAIRWISE)


def _joined_expression(p, z, rel):
    """``PairwiseConditioning`` as one expression of the joined input, as the port wrote it before task 158."""
    joined = torch.cat((z, rel), dim=-1)
    return dm._transitions(p, dm._linear(p, "dim_pairwise_init_proj.1", dm._ln(p, "dim_pairwise_init_proj.0", joined)),
                           2, "torch")


def _pairwise_inputs(device, tokens):
    g = torch.Generator().manual_seed(tokens)
    return _pairwise_scope(device), *(torch.randn(1, tokens, tokens, 128, generator=g).to(device) for _ in range(2))


@pytest.mark.parametrize(("tokens", "device"), [pytest.param(37, "cuda", marks=pytest.mark.cuda, id="37-cuda")])
def test_the_pair_conditioning_keeps_the_bits_of_the_joined_expression(device, tokens):
    p, z, rel = _pairwise_inputs(_device(device), tokens)
    assert torch.equal(dm.pairwise_conditioning(p, z, rel), _joined_expression(p, z, rel))


@pytest.mark.parametrize("device", [pytest.param("cuda", marks=pytest.mark.cuda, id="cuda")])
def test_a_handed_over_encoding_leaves_its_list_empty_and_keeps_the_bits(device):
    p, z, rel = _pairwise_inputs(_device(device), 37)
    rels = [rel.clone()]
    assert torch.equal(dm.pairwise_conditioning(p, z, rels), _joined_expression(p, z, rel))
    assert rels == []


# ---- parity with the native dumps (fuse0, the released weights) ----


def _inputs(reference_dir, case):
    dump = load_npz(case_path(reference_dir, case))
    trunk = load_npz(case_path(reference_dir.parent / "trunk", case))
    return dump, trunk, load_batch(reference_dir, case)


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_conditioning_and_schedule_match_native(case, boltz2_params, reference_dir):
    dump, trunk, feats = _inputs(reference_dir, case)
    z = dm.pairwise_conditioning(boltz2_params.scope(f"{dm.CONDITIONING}.pairwise_conditioner"), trunk["out/z"],
                                 trunk["rel_pos"])
    check(f"{case}/pairwise_conditioner", z, dump["pairwise_conditioner/0/out"])
    cond = dm.diffusion_conditioning(boltz2_params, trunk["out/s"], trunk["out/z"], trunk["rel_pos"], feats)
    for key in ("q", "c", "atom_enc_bias", "atom_dec_bias"):
        check(f"{case}/cond/{key}", getattr(cond, key), dump[f"cond/{key}"])
    check(f"{case}/cond/token_trans_bias", cond.token_bias_with_constant(), dump["cond/token_trans_bias"])
    for steps in (STEPS, 200):
        check(f"{case}/schedule/{steps}", dm.sample_schedule(steps), dump[f"schedule/{steps}"], rtol=0, per_vector=0)


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_denoiser_matches_native_at_three_noise_levels(case, boltz2_params, reference_dir):
    dump, trunk, feats = _inputs(reference_dir, case)
    cond = dm.diffusion_conditioning(boltz2_params, trunk["out/s"], trunk["out/z"], trunk["rel_pos"], feats)
    score = boltz2_params.scope(dm.SCORE_MODEL)
    s_trunk, s_inputs = trunk["out/s"], trunk["s_inputs"]
    for level in LEVELS:
        key = f"level/{level}"
        sigma = float(dump[f"{key}/sigma"])
        times = dm.c_noise(torch.full((SAMPLES,), sigma))
        check(f"{case}/{key}/times", times, dump[f"{key}/times"])
        single, fourier = dm.single_conditioning(score.child("single_conditioner"), times,
                                                 s_trunk.repeat_interleave(SAMPLES, 0),
                                                 s_inputs.repeat_interleave(SAMPLES, 0))
        check(f"{case}/{key}/single", single, dump[f"{key}/single"])
        check(f"{case}/{key}/fourier", fourier, dump[f"{key}/fourier"])
        a = dump[f"{key}/atom_attention_encoder/0/out/0"] + dm._linear(
            score, "s_to_a_linear.1", dm._ln(score, "s_to_a_linear.0", dump[f"{key}/single"]))
        mask = feats["token_pad_mask"].repeat_interleave(SAMPLES, 0).float()
        a = dm.token_transformer(score.child("token_transformer"), a, dump[f"{key}/single"], cond, mask,
                                 multiplicity=SAMPLES)
        check(f"{case}/{key}/token_transformer", a, dump[f"{key}/token_transformer/0/out"])
        denoised = dm.denoise(boltz2_params, dump[f"{key}/noised"], sigma, s_inputs, s_trunk, feats, cond)
        check(f"{case}/{key}/denoised", denoised, dump[f"{key}/denoised"])


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_store_and_recompute_give_the_same_bits(case, boltz2_params, reference_dir):
    dump, trunk, feats = _inputs(reference_dir, case)
    out = {}
    for mode in dm.TOKEN_BIAS_MODES:
        cond = dm.diffusion_conditioning(boltz2_params, trunk["out/s"], trunk["out/z"], trunk["rel_pos"], feats,
                                         mode=mode)
        out[mode] = dm.denoise(boltz2_params, dump["level/3/noised"], float(dump["level/3/sigma"]),
                               trunk["s_inputs"], trunk["out/s"], feats, cond)
    assert torch.equal(out["store"], out["recompute"])


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_sampler_matches_native_with_the_replayed_draws(case, boltz2_params, reference_dir):
    dump, trunk, feats = _inputs(reference_dir, case)
    cond = dm.diffusion_conditioning(boltz2_params, trunk["out/s"], trunk["out/z"], trunk["rel_pos"], feats)
    draws = [dump[key] for key in sorted(k for k in dump if k.startswith("draw/"))]
    assert len(draws) == 1 + 3 * STEPS

    def denoiser(noised, t_hat):
        return dm.denoise(boltz2_params, noised, t_hat, trunk["s_inputs"], trunk["out/s"], feats, cond)

    coords = dm.sample(denoiser, feats["atom_pad_mask"].float(), num_steps=STEPS, multiplicity=SAMPLES,
                       draws=dm.SamplerDraws(draws))
    check(f"{case}/sample/coords", coords, dump["sample/coords"], rtol=STACK_LIMIT, per_vector=STACK_LIMIT)


def test_center_packed_bias_rows_preserves_softmax_and_improves_int4_accuracy():
    from src.kernels.flash_attention import reference_attention
    from src.kernels.packed_bias_attention import pack_int4_bias, unpack_int4_bias

    g = torch.Generator().manual_seed(29)
    h, n, d = 4, 48, 32
    q = torch.randn((1, h, n, d), generator=g)
    k = torch.randn((1, h, n, d), generator=g)
    v = torch.randn((1, h, n, d), generator=g)
    base_bias = torch.randn((h, n, n), generator=g) * 1.5 - 18.0
    base_bias[..., :6] -= 2.0

    # 1. All-valid exact softmax invariance (valid_mask=None).
    centered_all = dm._center_packed_bias_rows(base_bias.clone(), None, has_valid=True)
    ref_out = reference_attention(q, k, v, bias=base_bias[None], mask_mode="additive")
    ctr_out = reference_attention(q, k, v, bias=centered_all[None], mask_mode="additive")
    torch.testing.assert_close(ctr_out, ref_out, atol=1e-5, rtol=1e-5)

    # 2. Padded key mask preserves valid softmax and avoids empty-mask corruption.
    valid_k = torch.arange(n) < 40
    shifted = base_bias.clone()
    shifted[:, :, ~valid_k] = -1e4
    centered_masked = dm._center_packed_bias_rows(shifted.clone(), valid_k.view(1, 1, -1), has_valid=True)
    ref_masked = reference_attention(q, k, v, bias=shifted[None], key_mask=valid_k[None], mask_mode="additive")
    ctr_masked = reference_attention(q, k, v, bias=centered_masked[None], key_mask=valid_k[None], mask_mode="additive")
    torch.testing.assert_close(ctr_masked, ref_masked, atol=1e-5, rtol=1e-5)

    noop = dm._center_packed_bias_rows(base_bias.clone(), valid_k.view(1, 1, -1), has_valid=False)
    assert torch.equal(noop, base_bias)

    # 3. Centered DC-shifted bias produces strictly more accurate INT4-quantized attention than uncentered.
    raw_i4 = unpack_int4_bias(pack_int4_bias(base_bias, valid_k=valid_k, backend="torch"))
    ctr_i4 = unpack_int4_bias(pack_int4_bias(centered_all, valid_k=valid_k, backend="torch"))
    err_raw = (reference_attention(q, k, v, bias=raw_i4[None], key_mask=valid_k[None], mask_mode="additive") - ref_masked).abs().max()
    err_ctr = (reference_attention(q, k, v, bias=ctr_i4[None], key_mask=valid_k[None], mask_mode="additive") - ref_masked).abs().max()
    assert float(err_ctr) < float(err_raw) * 0.5
