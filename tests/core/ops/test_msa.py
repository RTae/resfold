"""The shared MSA operations: the conventions of AF3 and OpenFold3, and a refusal of any other.

The refusals run before any tensor is read, so their inputs are placeholders. OpenFold3's MSA pair-weighted
averaging and Boltz-2's outer product mean are checked against transcriptions of their modules.
"""

import pytest
import torch

from src.ops import attention as attention_ops
from src.ops import msa as msa_ops
from src.ops.weights import MSAAttentionWeights, OuterProductMeanWeights, PairLogitsWeights


@pytest.mark.parametrize("mask_mode", ["where"])
def test_msa_attention_refuses_an_unknown_mask(mask_mode):
    with pytest.raises(NotImplementedError, match="max_additive"):
        msa_ops.msa_attention(torch.zeros(3, 4, 8), torch.ones(3, 4), torch.zeros(4, 4, 8), None, backend="torch",
                              fast_variance=True, mask_mode=mask_mode)


@pytest.mark.parametrize("normalization", ["mean"])
def test_outer_product_mean_implements_only_two_normalizations(normalization):
    with pytest.raises(NotImplementedError, match="bias_then_divide"):
        msa_ops.outer_product_mean(torch.zeros(3, 4, 8), torch.ones(3, 4), torch.zeros(4, 4, 8), None, band_rows=2,
                                   fast_variance=True, normalization=normalization)


# ------------------------------------------------------------------ OpenFold3's MSA pair-weighted averaging

_CM, _CZ, _HEADS, _HIDDEN = 8, 12, 2, 4


def _averaging_case(seed, s=5, n=9, pad=2):
    """An MSA, a pair grid, an MSA mask with gaps and a token pair mask that masks some pairs of real tokens, which
    every MSA row holds, so ``max(msa_mask, axis=0)`` keeps them. The last ``pad`` tokens are padding."""
    g = torch.Generator().manual_seed(seed)
    msa, pair = torch.randn(s, n, _CM, generator=g), torch.randn(n, n, _CZ, generator=g)
    msa_mask = (torch.rand(s, n, generator=g) > 0.3).float()
    msa_mask[0] = 1.0  # the query row holds every real token
    msa_mask[:, n - pad:] = 0.0
    pair_mask = (torch.rand(n, n, generator=g) > 0.25).float()
    pair_mask.fill_diagonal_(1.0)
    pair_mask[n - pad:], pair_mask[:, n - pad:] = 0.0, 0.0
    return msa, pair, msa_mask, pair_mask, n - pad


# ------------------------------------------------------------------ S-B2: Boltz-2's outer product mean

_OPM = 4


def _opm_weights(seed):
    g = torch.Generator().manual_seed(seed)

    def matrix(*shape):
        return torch.randn(*shape, generator=g) * 0.3

    return OuterProductMeanWeights(1.0 + 0.1 * torch.randn(_CM, generator=g), 0.1 * torch.randn(_CM, generator=g),
                                   matrix(_CM, _OPM), matrix(_CM, _OPM), matrix(_OPM, _OPM, _CZ), matrix(_CZ))


def _boltz2_outer_product_mean(m, msa_mask, w):
    """``OuterProductMean`` of Boltz-2 v2.2.1 unchunked (``outer_product_mean.py:48-55,90-98``) in float64: the
    outer products divided by ``clamp(sum_s mask[s, i] mask[s, j], min=1)``, then the output projection and its
    bias. ``proj_o``'s input is flattened ``(c, d)``, c-major, as ``w.output`` is."""
    mask = msa_mask.double()[..., None]
    m = torch.nn.functional.layer_norm(m.double(), (_CM,), w.norm_scale.double(), w.norm_offset.double(), eps=1e-5)
    a, b = (m @ w.left.double()) * mask, (m @ w.right.double()) * mask
    num_mask = (mask[:, :, None, :] * mask[:, None, :, :]).sum(0).clamp(min=1)  # [N, N, 1]
    n = a.shape[1]
    z = torch.einsum("sic,sjd->ijcd", a, b).reshape(n, n, -1) / num_mask
    return z @ w.output.double().reshape(_OPM * _OPM, _CZ) + w.output_bias.double()


@pytest.mark.parametrize("band_rows", [4])
def test_s_b2_boltz2_outer_product_mean_matches_its_transcription(band_rows):
    # Bands of 4 leave a tail band of 1. The padded tokens hold no MSA row, so their count is 0 and the floor of 1
    # leaves them the bias alone: every pair is compared.
    msa, pair, msa_mask, _, _ = _averaging_case(seed=21)
    w = _opm_weights(22)
    got = pair.clone()
    msa_ops.outer_product_mean(msa, msa_mask, got, w, band_rows=band_rows, fast_variance=False,
                               normalization="divide_then_bias")
    want = pair.double() + _boltz2_outer_product_mean(msa, msa_mask, w)
    torch.testing.assert_close(got.double(), want, atol=1e-5, rtol=1e-5)


@pytest.mark.parametrize("mask_mode", ["max_additive", "pair_additive"])
def test_msa_attention_bands_matches_whole(mask_mode):
    msa, pair, msa_mask, pair_mask, _ = _averaging_case(seed=31)
    g = torch.Generator().manual_seed(32)
    hd = _HEADS * _HIDDEN
    w = MSAAttentionWeights(
        norm_scale=torch.ones(_CM),
        norm_offset=torch.zeros(_CM),
        pair_logits=PairLogitsWeights(
            norm_scale=torch.ones(_CZ),
            norm_offset=torch.zeros(_CZ),
            projection=torch.randn(_CZ, _HEADS, generator=g) * 0.2,
        ),
        v=torch.randn(_CM, _HEADS, _HIDDEN, generator=g) * 0.2,
        gate=torch.randn(_CM, hd, generator=g) * 0.2,
        output=torch.randn(hd, _CM, generator=g) * 0.2,
    )
    pm = None if mask_mode == "max_additive" else pair_mask
    want = msa_ops.msa_attention(
        msa, msa_mask, pair, w, backend="torch", fast_variance=True, mask_mode=mask_mode, pair_mask=pm
    )
    bands = msa_ops.MSAAttentionBands(
        msa, msa_mask, pm, w, fast_variance=True, mask_mode=mask_mode
    )
    n = pair.shape[0]
    for start in range(0, n, 4):
        stop = min(start + 4, n)
        logits_band = attention_ops.project_pair_logits(
            pair[start:stop], w.pair_logits, backend="torch", fast_variance=True
        )
        bands.add(start, stop, logits_band)
    got = bands.finish()
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


