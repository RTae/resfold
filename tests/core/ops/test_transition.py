"""The in-place transition of ``src/ops/transition.py`` with AF3's whole update, OpenFold3's update mask and
OpenDDE's row bands.

OpenFold3 multiplies each row's update by its mask before the add (OpenFold3 v0.5.0,
``openfold3/core/model/layers/transition.py:267-276``). The MSA mask has zeros inside real tokens, so its MSA
transitions need the mask. AF3 adds the whole update.
"""

import pytest
import torch

from src.ops import transition as transition_ops
from src.ops.weights import TransitionWeights
from src.runtime import pair_stream as stream_ops

_C, _HIDDEN = 8, 16


def _weights(seed):
    g = torch.Generator().manual_seed(seed)
    return TransitionWeights(1.0 + 0.1 * torch.randn(_C, generator=g), 0.1 * torch.randn(_C, generator=g),
                             torch.randn(_C, 2, _HIDDEN, generator=g) * 0.3, torch.randn(_HIDDEN, _C, generator=g) * 0.3)


def _msa_case(seed, s=5, n=7):
    g = torch.Generator().manual_seed(seed)
    act = torch.randn(s, n, _C, generator=g)
    mask = (torch.rand(s, n, generator=g) > 0.4).float()
    assert 0 < mask.sum() < mask.numel()
    return act, mask


def test_the_update_mask_is_required_and_fits_the_rows():
    act, mask = _msa_case(7)
    w = _weights(8)
    with pytest.raises(TypeError, match="update_mask"):
        transition_ops.transition(act, w, backend="torch", fast_variance=False, band_rows=None)
    with pytest.raises(ValueError, match="update_mask"):
        transition_ops.transition(act, w, backend="torch", fast_variance=False, update_mask=mask[:, :-1],
                                  band_rows=None)
    with pytest.raises(NotImplementedError, match="update_mask=None"):
        stream_ops.transition(None, w, backend="torch", fast_variance=False, update_mask=mask, band_rows=None)


# ------------------------------------------------------------------ S-D2: the transition in row bands


@pytest.mark.parametrize("band_rows", [2])
def test_s_d2_the_transition_in_row_bands_equals_one_call(band_rows):
    # 5 rows of [5, 7, C] in bands of 2 or 3 leave a tail band. Each band is one in-place call on its rows.
    act, _ = _msa_case(9)
    w = _weights(10)
    whole = act.clone()
    transition_ops.transition(whole, w, backend="torch", fast_variance=False, update_mask=None, band_rows=None)
    banded = act.clone()
    assert transition_ops.transition(banded, w, backend="torch", fast_variance=False, update_mask=None,
                                     band_rows=band_rows) is banded
    torch.testing.assert_close(banded, whole, atol=1e-6, rtol=1e-6)


