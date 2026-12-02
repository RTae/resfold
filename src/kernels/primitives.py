"""Reference primitives with the semantics of official AlphaFold 3's Haiku modules.

These follow ``alphafold3/model/components/haiku_modules.py`` and Haiku's ``LayerNorm`` at revision
c0f97ed (Apache 2.0). They are the FP32 reference path. The PyTorch backends of ``fused_linear``,
``fused_transition`` and ``triangle_multiplication`` compose them, and a model's reference port calls
them directly. Fused Triton kernels must match them within a stated tolerance. They never build an
autograd graph.

``layer_norm`` has no default variance. Each caller passes ``fast_variance``, so a model cannot take
Haiku's ``mean(x^2) - mean(x)^2`` by accident.
"""

from __future__ import annotations

import contextlib
import math

import torch
import torch.nn.functional as F

from src.kernels.constants import FLOAT32_MIN, LAYER_NORM_EPS

__all__ = ["attention", "full_float32_matmul", "gated_linear_unit", "layer_norm", "linear"]

_HALF = (torch.bfloat16, torch.float16)


def _matmul_precision_backends():
    """The matmul backends with a per-backend ``fp32_precision`` flag (PyTorch 2.9 and later)."""
    return [b for b in (torch.backends.cuda.matmul, getattr(torch.backends.mkldnn, "matmul", None))
            if b is not None and hasattr(b, "fp32_precision")]


@contextlib.contextmanager
def full_float32_matmul():
    """Compute float32 matrix products in full float32 inside the block: no TF32, no BF16 passes.

    This is what official ``precision='highest'`` asks of XLA. Inside the block both PyTorch
    precision APIs agree: ``torch.get_float32_matmul_precision()`` is ``'highest'``, and the CUDA and
    oneDNN matmul flags ``fp32_precision`` are ``'ieee'``. So a global TF32 setting does not reach
    these products. On exit the block restores the legacy value and every per-backend value.

    The legacy getter raises when the two APIs were mixed into a contradiction, for example
    ``set_float32_matmul_precision('high')`` and then a oneDNN flag of ``'bf16'``. The block
    therefore sets the backends to ``'ieee'`` before it reads the legacy value, and it restores that
    state exactly. Older PyTorch has no per-backend flags and uses the legacy API only. 16-bit inputs
    are not affected.
    """
    backends = _matmul_precision_backends()
    saved_backends = [b.fp32_precision for b in backends]
    for backend in backends:
        backend.fp32_precision = "ieee"
    try:
        saved_legacy = torch.get_float32_matmul_precision()
        torch.set_float32_matmul_precision("highest")
        try:
            yield
        finally:
            torch.set_float32_matmul_precision(saved_legacy)
    finally:
        for backend, value in zip(backends, saved_backends, strict=True):
            backend.fp32_precision = value


@torch.no_grad()
def layer_norm(x, scale=None, offset=None, *, eps: float = LAYER_NORM_EPS, fast_variance: bool,
               upcast: bool = True):
    """Official ``hm.LayerNorm`` over the last axis.

    With ``fast_variance`` the variance is ``mean(x^2) - mean(x)^2``, as Haiku computes it.
    Otherwise it is the two-pass ``mean((x - mean)^2)``. With ``upcast``, 16-bit inputs are
    normalized in float32 and cast back.
    """
    dtype = x.dtype
    if upcast and dtype in _HALF:
        x = x.float()
    mean = x.mean(-1, keepdim=True)
    if fast_variance:
        variance = (x * x).mean(-1, keepdim=True) - mean * mean
    else:
        variance = (x - mean).square().mean(-1, keepdim=True)
    inv = torch.rsqrt(variance + eps)
    if scale is not None:
        inv = inv * scale.to(inv.dtype)
    out = inv * (x - mean)
    if offset is not None:
        out = out + offset.to(out.dtype)
    if upcast and dtype in _HALF:
        out = out.to(dtype)
    return out


@torch.no_grad()
def linear(x, weight, bias=None, *, num_input_dims: int = 1, transpose: bool = False, highest: bool = False):
    """Official ``hm.Linear``.

    ``weight`` holds ``in_shape + out_shape``, or ``out_shape + in_shape`` when ``transpose``
    is set, exactly as stored in the released parameters. ``num_input_dims`` trailing input axes
    are contracted. With ``num_input_dims=0`` the input is scaled by the weight vector. The weight
    is cast to the input dtype, as Haiku requests parameters in the input dtype.

    ``highest`` marks an official ``hm.Linear(precision='highest')``. Its float32 matrix product
    then runs in :func:`full_float32_matmul`. On CPU and with PyTorch's default flags the result is
    the same, so the flag matters only when a caller enables TF32 or reduced float32 precision.
    """
    weight = weight.to(x.dtype)
    if num_input_dims == 0:
        out = x.reshape(*x.shape, *([1] * weight.ndim)) * weight
    else:
        in_shape = tuple(x.shape[x.ndim - num_input_dims:])
        num_in = math.prod(in_shape)
        if transpose:
            out_shape = tuple(weight.shape[:weight.ndim - num_input_dims])
            if tuple(weight.shape[weight.ndim - num_input_dims:]) != in_shape:
                raise ValueError(f"weight {tuple(weight.shape)} does not match input axes {in_shape}")
            matrix = weight.reshape(math.prod(out_shape), num_in).t()
        else:
            out_shape = tuple(weight.shape[num_input_dims:])
            if tuple(weight.shape[:num_input_dims]) != in_shape:
                raise ValueError(f"weight {tuple(weight.shape)} does not match input axes {in_shape}")
            matrix = weight.reshape(num_in, math.prod(out_shape))
        lead = x.shape[:x.ndim - num_input_dims]
        with full_float32_matmul() if highest else contextlib.nullcontext():
            out = (x.reshape(-1, num_in) @ matrix).reshape(*lead, *out_shape)
    if bias is not None:
        out = out + bias.to(out.dtype)
    return out


@torch.no_grad()
def gated_linear_unit(x, weight, activation: str):
    """Tokamax ``gated_linear_unit`` with weights ``[K, 2, N]``: index 0 is the gate.

    Returns ``act(x @ W[:, 0]) * (x @ W[:, 1])``. As in the Tokamax kernel, both products are
    rounded to the input dtype before the activation, which then runs in float32.
    """
    if weight.ndim != 3 or weight.shape[1] != 2:
        raise ValueError("GLU weights must have shape [K, 2, N]")
    weight = weight.to(x.dtype)
    lead = x.shape[:-1]
    flat = x.reshape(-1, x.shape[-1])
    gate = (flat @ weight[:, 0, :]).float()
    proj = (flat @ weight[:, 1, :]).float()
    if activation == "swish":
        gate = F.silu(gate)
    elif activation == "sigmoid":
        gate = torch.sigmoid(gate)
    else:
        raise ValueError(f"unsupported GLU activation {activation!r}")
    return (gate * proj).to(x.dtype).reshape(*lead, weight.shape[2])


@torch.no_grad()
def attention(q, k, v, *, bias=None, mask=None, scale: float | None = None):
    """Tokamax ``dot_product_attention`` semantics on ``[..., H, T, D]`` tensors.

    Logits and softmax run in float32. ``bias`` is added before the boolean ``mask``, and masked
    logits take the float32 minimum, as in the Tokamax Triton kernel. Probabilities are cast to the
    value dtype for the weighted sum, which accumulates in float32.
    """
    scale = 1.0 / math.sqrt(q.shape[-1]) if scale is None else scale
    logits = torch.einsum("...qd,...kd->...qk", q.float() * scale, k.float())
    if bias is not None:
        logits = logits + bias.float()
    if mask is not None:
        logits = logits.masked_fill(~mask, FLOAT32_MIN)
    weights = torch.softmax(logits, dim=-1).to(v.dtype)
    out = torch.einsum("...qk,...kd->...qd", weights.float(), v.float())
    return out.to(q.dtype)
