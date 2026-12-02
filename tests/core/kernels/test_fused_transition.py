import importlib.util
import os

import pytest
import torch

from src.kernels.fused_transition import fused_transition, reference_transition

_TRITON = importlib.util.find_spec("triton") is not None
_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)
needs_triton = pytest.mark.skipif(not (_TRITON and _DEVICE), reason="needs CUDA, or TRITON_INTERPRET=1 with Triton")


def _weights(c, inter, seed, device, dtype):
    g = torch.Generator().manual_seed(seed)
    w1 = (torch.randn(c, 2, inter, generator=g) / c ** 0.5).to(device, dtype)
    w2 = (torch.randn(inter, c, generator=g) / inter ** 0.5).to(device, dtype)
    scale = (1 + 0.1 * torch.randn(c, generator=g)).to(device)
    offset = (0.1 * torch.randn(c, generator=g)).to(device)
    return w1, w2, scale, offset


@needs_triton
@pytest.mark.parametrize(("fast_variance", "c", "inter"), [
    pytest.param(True, 384, 1536, id="True-384-1536"),
    pytest.param(False, 64, 256, id="False-64-256"),
])
def test_triton_float32_matches_reference(c, inter, fast_variance):
    w1, w2, scale, offset = _weights(c, inter, c, _DEVICE, torch.float32)
    x = torch.randn(3, 23, c, generator=torch.Generator().manual_seed(1)).to(_DEVICE) * 2 + 0.5
    got = fused_transition(x, scale, offset, w1, w2, fast_variance=fast_variance, backend="triton", activation="swish")
    want = reference_transition(x, scale, offset, w1, w2, fast_variance=fast_variance, activation="swish")
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@pytest.mark.cuda
@pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()),
                    reason="needs a GPU: the Triton interpreter computes tl.dot on bfloat16 inputs wrongly")
def test_triton_bfloat16_tracks_the_reference():
    w1, w2, scale, offset = _weights(128, 512, 7, "cuda", torch.bfloat16)
    x = torch.randn(1000, 128, device="cuda").to(torch.bfloat16)
    got = fused_transition(x, scale, offset, w1, w2, backend="triton", activation="swish", fast_variance=True)
    want = reference_transition(x, scale, offset, w1, w2, activation="swish", fast_variance=True)
    torch.testing.assert_close(got.float(), want.float(), atol=3e-2, rtol=3e-2)
