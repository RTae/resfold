"""The shared attention operations refuse the mask conventions that they do not implement.

The checks run before any tensor is read, so the inputs here are placeholders.
"""

import pytest
import torch

from src.ops import attention as attention_ops
from src.ops.weights import PairBiasAttentionWeights


@pytest.mark.parametrize("mask_mode", ["where"])
def test_pair_bias_attention_implements_only_the_additive_mask(mask_mode):
    with pytest.raises(NotImplementedError, match="additive"):
        attention_ops.pair_bias_attention(torch.zeros(4, 8), torch.ones(4), torch.zeros(2, 4, 4), None,
                                          backend="torch", fast_variance=False, mask_mode=mask_mode)


@pytest.mark.parametrize("mask_mode", ["where"])
def test_flash_self_attention_implements_only_the_additive_mask(mask_mode):
    q = torch.zeros(4, 2, 8)
    with pytest.raises(NotImplementedError, match="additive"):
        attention_ops.flash_self_attention(q, q, q, torch.ones(4), None, "torch", mask_mode=mask_mode)


def test_pair_bias_attention_bands_matches_whole():
    g = torch.Generator().manual_seed(42)
    n, cs, heads, dim = 11, 16, 2, 8
    hd = heads * dim
    single = torch.randn(n, cs, generator=g)
    seq_mask = torch.tensor([1.0] * 9 + [0.0, 0.0])
    logits = torch.randn(heads, n, n, generator=g) * 0.5
    w = PairBiasAttentionWeights(
        norm_scale=torch.ones(cs),
        norm_offset=torch.zeros(cs),
        q=torch.randn(cs, hd, generator=g) * 0.2,
        k=torch.randn(cs, hd, generator=g) * 0.2,
        v=torch.randn(cs, hd, generator=g) * 0.2,
        gate=torch.randn(cs, hd, generator=g) * 0.2,
        q_bias=torch.randn(hd, generator=g) * 0.1,
        output=torch.randn(hd, cs, generator=g) * 0.2,
        num_heads=heads,
    )
    want = attention_ops.pair_bias_attention(
        single.clone(), seq_mask, logits, w, backend="torch", fast_variance=False, mask_mode="additive"
    )
    got_single = single.clone()
    bands = attention_ops.PairBiasAttentionBands(
        got_single, seq_mask, w, backend="torch", fast_variance=False, mask_mode="additive"
    )
    for start in range(0, n, 4):
        stop = min(start + 4, n)
        bands.add(start, stop, logits[:, start:stop, :])
    got = bands.finish()
    torch.testing.assert_close(got, want, atol=1e-5, rtol=1e-5)


def test_rowwise_gather_validates_band_rows_and_bounds():
    from src.ops.bands import rowwise_gather

    fn = lambda sl: torch.zeros(sl.stop - sl.start, 4, 2)  # noqa: E731
    for bad_band in (0, -2, True):
        with pytest.raises(ValueError, match="band_rows"):
            rowwise_gather(fn, 6, 4, torch.tensor([0]), bad_band)
    for bad_idx in (-1, 24):
        with pytest.raises(ValueError, match="out of bounds"):
            rowwise_gather(fn, 6, 4, torch.tensor([bad_idx]), 3)
