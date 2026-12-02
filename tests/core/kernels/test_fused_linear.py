import importlib.util
import os

import pytest
import torch

from src.kernels.flash_attention import flash_attention
from src.kernels.fused_linear import gated_projection, layer_norm_linear
from src.kernels.fused_transition import fused_transition, reference_transition

_TRITON = importlib.util.find_spec("triton") is not None
_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)
needs_triton = pytest.mark.skipif(not (_TRITON and _DEVICE), reason="needs CUDA, or TRITON_INTERPRET=1 with Triton")
needs_gpu = pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()),
                               reason="needs a GPU: the Triton interpreter computes tl.dot on bfloat16 inputs wrongly")


def _norm(c, g, device):
    return (1 + 0.1 * torch.randn(c, generator=g)).to(device), (0.1 * torch.randn(c, generator=g)).to(device)


@needs_triton
@pytest.mark.parametrize(("fast_variance", "c", "n_out"), [
    pytest.param(True, 384, 1536, id="True-384-1536"),
    pytest.param(False, 128, 4, id="False-128-4"),
])
def test_triton_layer_norm_linear_float32(c, n_out, fast_variance):
    g = torch.Generator().manual_seed(c + n_out)
    x = (torch.randn(3, 29, c, generator=g) * 2 + 0.5).to(_DEVICE)
    scale, offset = _norm(c, g, _DEVICE)
    w = (torch.randn(c, n_out, generator=g) / c ** 0.5).to(_DEVICE)
    b = torch.randn(n_out, generator=g).to(_DEVICE)
    got = layer_norm_linear(x, scale, offset, w, bias=b, fast_variance=fast_variance, backend="triton")
    want = layer_norm_linear(x, scale, offset, w, bias=b, fast_variance=fast_variance)
    torch.testing.assert_close(got, want, atol=1e-4, rtol=1e-4)


@needs_triton
@pytest.mark.parametrize("transpose", [False, True])
def test_triton_layer_norm_linear_reads_a_band_and_writes_channel_major(transpose):
    g = torch.Generator().manual_seed(3)
    n, c, h = 11, 32, 5
    act = torch.randn(n, n, c, generator=g).to(_DEVICE)
    scale, offset = _norm(c, g, _DEVICE)
    w = torch.randn(c, h, generator=g).to(_DEVICE)
    band = act[:, 3:7] if transpose else act[3:7]
    out = torch.empty(h, *band.shape[:2], device=_DEVICE)
    layer_norm_linear(band, scale, offset, w, out=out.permute(1, 2, 0), backend="triton", fast_variance=True)
    want = layer_norm_linear(band.contiguous(), scale, offset, w, fast_variance=True).permute(2, 0, 1)
    torch.testing.assert_close(out, want, atol=1e-4, rtol=1e-4)


@needs_triton
@pytest.mark.parametrize("transpose", [False, True])
def test_triton_gated_projection_updates_a_band_in_place(transpose):
    g = torch.Generator().manual_seed(4)
    n, k, c = 13, 48, 32
    act = torch.randn(n, n, c, generator=g).to(_DEVICE)
    band = act[:, 2:9] if transpose else act[2:9]
    proj = torch.randn(*band.shape[:2], 2 * k, generator=g).to(_DEVICE)
    o, gate = proj[..., :k].contiguous(), proj[..., k:]
    w = (torch.randn(k, c, generator=g) / k ** 0.5).to(_DEVICE)
    want = act.clone()
    want_band = want[:, 2:9] if transpose else want[2:9]
    want_band += (o * torch.sigmoid(gate)) @ w
    got = gated_projection(o, gate, w, residual=band, out=band, backend="triton")
    assert got.data_ptr() == band.data_ptr()
    torch.testing.assert_close(act, want, atol=1e-4, rtol=1e-4)


@needs_triton
def test_triton_flash_writes_into_a_strided_buffer():
    g = torch.Generator().manual_seed(5)
    b, t, h, d = 3, 21, 4, 32
    proj = torch.randn(b, t, 3 * h * d, generator=g).to(_DEVICE)
    q, k, v = (x.unflatten(-1, (h, d)).permute(0, 2, 1, 3) for x in proj.split(h * d, dim=-1))
    bias = torch.randn(1, h, t, t, generator=g).to(_DEVICE)
    mask = torch.ones(b, t, dtype=torch.bool, device=_DEVICE)
    mask[:, -4:] = False
    out = torch.empty(b, t, h * d, device=_DEVICE)
    flash_attention(q, k, v, bias=bias.expand(b, h, t, t), key_mask=mask, backend="triton",
                    out=out.unflatten(-1, (h, d)).permute(0, 2, 1, 3), mask_mode="where")
    want = flash_attention(q, k, v, bias=bias.expand(b, h, t, t), key_mask=mask, mask_mode="where")
    torch.testing.assert_close(out, want.permute(0, 2, 1, 3).reshape(b, t, h * d), atol=1e-4, rtol=1e-4)


@needs_triton
@pytest.mark.parametrize("c", [128, 384])
def test_triton_transition_residual_is_in_place(c):
    g = torch.Generator().manual_seed(c)
    x = torch.randn(45, c, generator=g).to(_DEVICE)
    w1 = (torch.randn(c, 2, 2 * c, generator=g) / c ** 0.5).to(_DEVICE)
    w2 = (torch.randn(2 * c, c, generator=g) / c ** 0.5).to(_DEVICE)
    scale, offset = _norm(c, g, _DEVICE)
    want = x + reference_transition(x, scale, offset, w1, w2, activation="swish", fast_variance=True)
    got = fused_transition(x, scale, offset, w1, w2, backend="triton", residual=True, activation="swish", fast_variance=True)
    assert got is x
    torch.testing.assert_close(x, want, atol=1e-4, rtol=1e-4)


@needs_gpu
def test_triton_bfloat16_matches_the_unfused_rounding():
    g = torch.Generator().manual_seed(6)
    x = torch.randn(64, 257, 128, generator=g).to("cuda", torch.bfloat16)
    scale, offset = _norm(128, g, "cuda")
    w = (torch.randn(128, 512, generator=g) / 128 ** 0.5).to("cuda", torch.bfloat16)
    got = layer_norm_linear(x, scale, offset, w, backend="triton", fast_variance=True)
    want = layer_norm_linear(x, scale, offset, w, fast_variance=True)
    # Both round the normalized rows and the product to BF16; only the accumulation order differs.
    assert (got.float() - want.float()).abs().max() <= 2 ** -6 * want.float().abs().max()
    gate = torch.randn(64, 257, 128, generator=g).to("cuda", torch.bfloat16)
    w2 = (torch.randn(128, 128, generator=g) / 128 ** 0.5).to("cuda", torch.bfloat16)
    res = torch.randn(64, 257, 128, generator=g).to("cuda", torch.bfloat16)
    got = gated_projection(x, gate, w2, residual=res, backend="triton")
    want = gated_projection(x, gate, w2, residual=res)
    assert (got.float() - want.float()).abs().max() <= 2 ** -6 * want.float().abs().max()
