"""Fused LayerNorm and projection, and fused gate, projection and residual, for inference.

Official AlphaFold 3 runs these as separate XLA operations: a LayerNorm, then ``hm.Linear``; and a
sigmoid gate, then ``hm.Linear``, then the residual add. Each kernel here reads its rows once and
writes only its result:

    layer_norm_linear:  y = LayerNorm(x) @ W (+ b)
    gated_projection:   y = (o * sigmoid(g)) @ W (+ residual)

Rows may be a strided view with two leading axes, for example a band of columns of the pair grid,
and the result may be written into a strided view, for example the pair grid itself. Rounding follows
the official BF16 policy: LayerNorm statistics in float32, each unfused intermediate rounded to the
input dtype, and float32 accumulation.
"""

from __future__ import annotations

import torch

from src.kernels._cute_common import check_same_device, cute_launcher
from src.kernels._triton_common import triton_launcher
from src.kernels.constants import LAYER_NORM_EPS
from src.kernels.primitives import layer_norm, linear

__all__ = ["gated_projection", "layer_norm_linear"]


def _as_3d(t, name):
    if t.ndim == 2:
        return t[None]
    if t.ndim == 3:
        return t
    if t.ndim > 3:
        return t.view(-1, t.shape[-2], t.shape[-1])
    raise ValueError(f"{name} needs at least two axes, got {tuple(t.shape)}")


@torch.no_grad()
def layer_norm_linear(x, scale, offset, weight, *, bias=None, out=None, eps=LAYER_NORM_EPS,
                      fast_variance, backend="torch"):
    """``LayerNorm(x) @ weight (+ bias)``. ``x`` is ``[..., C]``, ``weight`` ``[C, Nout]``.

    ``out`` may be any strided tensor of shape ``[..., Nout]``, for example a permuted view that
    stores the result channel-major. The result is returned.
    """
    c = x.shape[-1]
    if weight.ndim != 2 or weight.shape[0] != c:
        raise ValueError(f"weight {tuple(weight.shape)} does not fit C={c}")
    shape = (*x.shape[:-1], weight.shape[1])
    if out is not None and tuple(out.shape) != shape:
        raise ValueError(f"out must have shape {shape}, got {tuple(out.shape)}")
    if backend == "torch":
        y = linear(layer_norm(x, scale, offset, eps=eps, fast_variance=fast_variance), weight, bias)
        return y if out is None else out.copy_(y)
    if backend not in ("triton", "cute"):
        raise ValueError("backend must be 'torch', 'triton', or 'cute'")
    check_same_device(x, scale=scale, offset=offset, weight=weight, bias=bias, out=out)
    kernels = cute_launcher("_linear_cute", x) if backend == "cute" else triton_launcher("_linear_triton", x)
    if out is None:
        out = torch.empty(shape, device=x.device, dtype=x.dtype)
    kernels.ln_linear(_as_3d(x, "x"), scale, offset, weight.to(x.dtype),
                      bias.to(x.dtype) if bias is not None else None, _as_3d(out, "out"), eps, fast_variance)
    return out


@torch.no_grad()
def gated_projection(o, gate, weight, *, residual=None, out=None, backend="torch"):
    """``(o * sigmoid(gate)) @ weight``, plus ``residual`` when given.

    ``o`` and ``gate`` are ``[..., K]`` and must flatten to ``[M, K]`` without a copy. ``gate`` may be
    ``None``. ``residual`` and ``out`` are ``[..., Nout]`` with any strides. Pass the same tensor as
    both to update it in place: every row is read before it is written.
    """
    k = o.shape[-1]
    if weight.ndim != 2 or weight.shape[0] != k:
        raise ValueError(f"weight {tuple(weight.shape)} does not fit K={k}")
    if gate is not None and gate.shape != o.shape:
        raise ValueError("gate must have the shape of o")
    shape = (*o.shape[:-1], weight.shape[1])
    for name, t in (("residual", residual), ("out", out)):
        if t is not None and tuple(t.shape) != shape:
            raise ValueError(f"{name} must have shape {shape}, got {tuple(t.shape)}")
    if backend == "torch":
        y = linear(o * torch.sigmoid(gate) if gate is not None else o, weight)
        if residual is not None:
            y = residual + y
        return y if out is None else out.copy_(y)
    if backend not in ("triton", "cute"):
        raise ValueError("backend must be 'torch', 'triton', or 'cute'")
    check_same_device(o, gate=gate, weight=weight, residual=residual, out=out)
    kernels = cute_launcher("_linear_cute", o) if backend == "cute" else triton_launcher("_linear_triton", o)
    if out is None:
        out = torch.empty(shape, device=o.device, dtype=o.dtype)
    kernels.gated_projection(o.view(-1, k), gate.view(-1, k) if gate is not None else None, weight.to(o.dtype),
                             _as_3d(residual, "residual") if residual is not None else None, _as_3d(out, "out"))
    return out
