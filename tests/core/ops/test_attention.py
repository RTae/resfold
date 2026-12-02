"""The shared attention operations refuse the mask conventions that they do not implement.

The checks run before any tensor is read, so the inputs here are placeholders.
"""

import pytest
import torch

from src.ops import attention as attention_ops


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
