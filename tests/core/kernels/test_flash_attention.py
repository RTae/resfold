import importlib.util
import os

import pytest
import torch

from src.kernels.flash_attention import flash_attention, reference_attention

_TRITON = importlib.util.find_spec("triton") is not None
_DEVICE = "cuda" if torch.cuda.is_available() else ("cpu" if os.environ.get("TRITON_INTERPRET") == "1" else None)
needs_triton = pytest.mark.skipif(not (_TRITON and _DEVICE), reason="needs CUDA, or TRITON_INTERPRET=1 with Triton")


def _inputs(batch, heads, length, dim, dtype, device, seed=0):
    g = torch.Generator().manual_seed(seed)
    q, k, v = (torch.randn(batch, heads, length, dim, generator=g).to(device, dtype) for _ in range(3))
    bias = torch.randn(1, heads, length, length, generator=g).to(device, dtype)
    mask = torch.rand(batch, length, generator=g) > 0.25
    mask[:, 0] = True
    return q, k, v, bias, mask.to(device)


@pytest.mark.parametrize("backend", ["torch", "triton"])
@pytest.mark.parametrize("value_dim", [32, 128])
def test_flash_attention_rejects_unequal_value_width_before_dispatch(backend, value_dim):
    q = torch.zeros(1, 1, 2, 64)
    k = torch.zeros_like(q)
    v = torch.zeros(1, 1, 2, value_dim)
    with pytest.raises(ValueError):
        flash_attention(q, k, v, mask_mode="where", backend=backend)


@needs_triton
@pytest.mark.parametrize(("mask_mode", "dim"), [
    pytest.param("where", 16, id="where-16"),
    pytest.param("additive", 48, id="additive-48"),
])
def test_triton_float32_matches_reference(dim, mask_mode):
    q, k, v, bias, mask = _inputs(3, 4, 37, dim, torch.float32, _DEVICE, seed=dim)
    bias = bias.expand(3, -1, -1, -1)  # shared by every batch row, as in triangle attention
    got = flash_attention(q, k, v, bias=bias, key_mask=mask, mask_mode=mask_mode, backend="triton",
                          block_q=16, block_k=16)
    want = reference_attention(q, k, v, bias=bias, key_mask=mask, mask_mode=mask_mode)
    torch.testing.assert_close(got, want, atol=2e-5, rtol=2e-5)


@needs_triton
def test_triton_handles_strided_inputs_and_no_bias_or_mask():
    q, k, v, _, _ = _inputs(2, 3, 29, 32, torch.float32, _DEVICE, seed=5)
    qt, kt, vt = (x.transpose(0, 1).contiguous().transpose(0, 1) for x in (q, k, v))
    assert not qt.is_contiguous()
    got = flash_attention(qt, kt, vt, backend="triton", block_q=16, block_k=16, mask_mode="where")
    torch.testing.assert_close(got, reference_attention(q, k, v, mask_mode="where"), atol=2e-5, rtol=2e-5)


@pytest.mark.cuda
@pytest.mark.skipif(not (_TRITON and torch.cuda.is_available()),
                    reason="needs a GPU: the Triton interpreter computes tl.dot on bfloat16 inputs wrongly")
def test_triton_bfloat16_tracks_the_float32_reference():
    q, k, v, bias, mask = _inputs(2, 4, 33, 32, torch.bfloat16, _DEVICE, seed=9)
    got = flash_attention(q, k, v, bias=bias, key_mask=mask, backend="triton", block_q=16, block_k=16, mask_mode="where")
    want = reference_attention(q.float(), k.float(), v.float(), bias=bias.float(), key_mask=mask, mask_mode="where")
    assert got.dtype == torch.bfloat16
    torch.testing.assert_close(got.float(), want, atol=3e-2, rtol=3e-2)
