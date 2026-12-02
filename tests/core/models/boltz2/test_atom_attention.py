"""The Boltz-2 atom transformer against a transcription of the native code and against the native dumps."""

import pytest
import torch
import torch.nn.functional as F  # noqa: N812

from src.models.boltz2 import atom_attention as aa
from src.models.boltz2.weights import _committed_inventory, random_params
from tests.core.models.boltz2._parity import case_path, check, load_batch, load_npz

REFERENCE_GROUP = "diffusion"
LEVELS = (0, 3, 7)
SCORE = "structure_module.score_model"


def _native_indexing_matrix(K, W, H):
    """``get_indexing_matrix`` (``benchmarks-models/boltz2/src/boltz/model/modules/encodersv2.py:220-233``)."""
    h = H // (W // 2)
    arange = torch.arange(2 * K)
    index = ((arange.unsqueeze(0) - arange.unsqueeze(1)) + h // 2).clamp(min=0, max=h + 1)
    index = index.view(K, 2, 2 * K)[:, 0, :]
    onehot = F.one_hot(index, num_classes=h + 2)[..., 1:-1].transpose(1, 0)
    return onehot.reshape(2 * K, h * K).float()


def _native_to_keys(single, matrix, W, H):
    """``single_to_keys`` (``encodersv2.py:236-242``)."""
    B, N, D = single.shape
    K = N // W
    single = single.view(B, 2 * K, W // 2, D)
    return torch.einsum("b j i d, j k -> b k i d", single, matrix).reshape(B, K, H, D)


@pytest.mark.parametrize("atoms", [32, 352, 1024])
def test_the_windows_equal_the_native_one_hot_product(atoms):
    windows = aa.atom_windows(atoms)
    x = torch.randn(2, atoms, 5, generator=torch.Generator().manual_seed(atoms))
    want = _native_to_keys(x, _native_indexing_matrix(atoms // 32, 32, 128), 32, 128)
    assert torch.equal(windows.to_keys(x), want)


def _scoped_params(*prefixes):
    """Random weights for the keys under ``prefixes`` only, so the test needs no 2 GB parameter set."""
    inventory = {k: v for k, v in _committed_inventory().items() if k.startswith(prefixes)}
    return random_params(0, expected=inventory)


# ---- the score tensors of the pair-bias attention ----

TOKEN_ATTENTION = f"{SCORE}.token_transformer.layers.0.pair_bias_attn"
ATOM_ATTENTION = f"{SCORE}.atom_attention_encoder.atom_encoder.diffusion_transformer.layers.0.pair_bias_attn"


def _base_attention_pair_bias(p, s, bias, key_mask, k_in, *, num_heads, multiplicity=1):
    """``attention_pair_bias`` as the port wrote it before task 158: a bias copy per sample and out-of-place adds."""
    batch, width = s.shape[0], s.shape[-1]
    head_dim = width // num_heads
    q = aa._linear(p, "proj_q", s, bias=True).view(batch, -1, num_heads, head_dim)
    k = aa._linear(p, "proj_k", k_in).view(batch, -1, num_heads, head_dim)
    v = aa._linear(p, "proj_v", k_in).view(batch, -1, num_heads, head_dim)
    bias = bias.permute(0, 3, 1, 2).repeat_interleave(multiplicity, 0)
    g = torch.sigmoid(aa._linear(p, "proj_g", s))
    attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
    attn = attn / (head_dim**0.5) + bias.float()
    attn = attn + (1 - key_mask[:, None, None].float()) * -aa.ATTENTION_MASK_VALUE
    attn = attn.softmax(dim=-1)
    o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype).reshape(batch, -1, width)
    return aa._linear(p, "proj_o", g * o)


def _attention_device(name):
    if name == "cuda" and not torch.cuda.is_available():
        pytest.skip("needs CUDA")
    return torch.device(name)


def _attention_inputs(shape, device, seed=0):
    """``(scope, s, bias, key_mask, k_in, num_heads, multiplicity)`` of a token layer (5 samples, an odd token count)
    or an atom layer (1 sample, windows of 32 queries and 128 keys)."""
    g = torch.Generator().manual_seed(seed)
    if shape == "token":
        prefix, n, heads, samples = TOKEN_ATTENTION, 37, 16, 5
        s = torch.randn(samples, n, 768, generator=g)
        k_in, bias = s, torch.randn(1, n, n, heads, generator=g)
        key_mask = torch.ones(samples, n)
    else:
        prefix, heads, samples = ATOM_ATTENTION, 4, 1
        s = torch.randn(6, 32, 128, generator=g)
        k_in, bias = torch.randn(6, 128, 128, generator=g), torch.randn(6, 32, 128, heads, generator=g)
        key_mask = torch.ones(6, 128)
    key_mask[:, -5:] = 0
    p = _scoped_params(prefix).to(device).scope(prefix)
    return p, s.to(device), bias.to(device), key_mask.to(device), k_in.to(device), heads, samples


@pytest.mark.parametrize(("shape", "device"), [
    pytest.param("token", "cuda", marks=pytest.mark.cuda, id="token-cuda"),
    pytest.param("atom", "cuda", marks=pytest.mark.cuda, id="atom-cuda"),
])
def test_the_pair_bias_attention_keeps_the_bits_of_the_copied_bias(device, shape):
    p, s, bias, key_mask, k_in, heads, samples = _attention_inputs(shape, _attention_device(device))
    got = aa.attention_pair_bias(p, s, bias, key_mask, k_in, num_heads=heads, multiplicity=samples)
    want = _base_attention_pair_bias(p, s, bias, key_mask, k_in, num_heads=heads, multiplicity=samples)
    assert torch.equal(got, want)


# ---- parity with the native dumps (fuse0, the released weights) ----


@pytest.mark.parametrize("case", [pytest.param("complex", id="complex")])
def test_the_atom_attention_encoder_and_decoder_match_native(case, boltz2_params, reference_dir):
    dump = load_npz(case_path(reference_dir, case))
    feats = load_batch(reference_dir, case)
    windows = aa.atom_windows(feats["atom_pad_mask"].shape[-1])
    score = boltz2_params.scope(SCORE)
    for level in LEVELS:
        key = f"level/{level}"
        noised = dump[f"{key}/noised"]
        samples = noised.shape[0]
        sigma = torch.full((samples,), float(dump[f"{key}/sigma"]))[:, None, None]
        r = 1 / torch.sqrt(sigma**2 + 16.0**2) * noised
        a, q, c = aa.atom_attention_encoder(score.child("atom_attention_encoder"), feats, dump["cond/q"],
                                            dump["cond/c"], dump["cond/atom_enc_bias"], windows, r=r,
                                            multiplicity=samples)
        check(f"{case}/{key}/encoder/a", a, dump[f"{key}/atom_attention_encoder/0/out/0"])
        check(f"{case}/{key}/encoder/q", q, dump[f"{key}/atom_attention_encoder/0/out/1"])
        check(f"{case}/{key}/encoder/c", c, dump[f"{key}/atom_attention_encoder/0/out/2"])
        token = dump[f"{key}/token_transformer/0/out"]
        token = F.layer_norm(token, token.shape[-1:], score.get("a_norm.weight"), score.get("a_norm.bias"))
        update = aa.atom_attention_decoder(score.child("atom_attention_decoder"), token,
                                           dump[f"{key}/atom_attention_encoder/0/out/1"],
                                           dump[f"{key}/atom_attention_encoder/0/out/2"], dump["cond/atom_dec_bias"],
                                           feats, windows, multiplicity=samples)
        check(f"{case}/{key}/decoder", update, dump[f"{key}/atom_attention_decoder/0/out"])
