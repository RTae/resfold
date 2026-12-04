"""A fused LayerNorm, gated linear unit and output projection, for inference.

This computes the official AlphaFold 3 ``TransitionBlock`` (``modules.py:50-93``) and the unconditioned
``transition_block`` of ``diffusion_transformer.py:87-120``:

    x = LayerNorm(act); h = act_fn(x @ W1[:, 0]) * (x @ W1[:, 1]); out = h @ W2

Official AF3 fuses only the GLU (Tokamax) and writes the expanded ``h`` of shape ``[M, I]`` to memory,
``I = 4C`` in the trunk. This kernel keeps ``h`` in registers one block of rows at a time, so it never
exists in memory. Rounding follows the official BF16 policy: LayerNorm statistics in float32, the
normalized input and both GLU products rounded to the input dtype, the activation in float32, and
float32 accumulation of the output projection.
"""

from __future__ import annotations

from src.kernels._cute_common import check_same_device, cute_launcher
from src.kernels._triton_common import triton_launcher
from src.kernels.constants import (
    LAYER_NORM_EPS,
    TRANSITION_BLOCK_C,
    TRANSITION_BLOCK_I,
    TRANSITION_BLOCK_M,
    TRANSITION_NUM_STAGES,
    TRANSITION_NUM_WARPS,
)
from src.kernels.primitives import gated_linear_unit, layer_norm, linear

__all__ = ["fused_transition", "reference_transition"]


def reference_transition(x, scale, offset, w1, w2, *, activation, eps=LAYER_NORM_EPS,
                         fast_variance):
    """The composition of ``primitives`` operations that the kernel fuses."""
    xn = layer_norm(x, scale, offset, eps=eps, fast_variance=fast_variance)
    return linear(gated_linear_unit(xn, w1, activation), w2)


def fused_transition(x, scale, offset, w1, w2, *, activation, eps=LAYER_NORM_EPS, fast_variance,
                     backend="torch", residual=False, block_m=TRANSITION_BLOCK_M, block_i=TRANSITION_BLOCK_I,
                     block_c=TRANSITION_BLOCK_C, num_warps=TRANSITION_NUM_WARPS,
                     num_stages=TRANSITION_NUM_STAGES):
    """``x`` is ``[..., C]``, ``w1`` is ``[C, 2, I]`` (gate first) and ``w2`` is ``[I, C]``.

    ``scale`` and ``offset`` may be ``None``. With ``residual`` the result is ``x + transition(x)``,
    written into ``x`` (which must be contiguous) and returned. ``backend="triton"`` needs CUDA, or
    ``TRITON_INTERPRET=1`` for CPU tensors in tests. No backend falls back silently.
    """
    c = x.shape[-1]
    if w1.ndim != 3 or w1.shape[0] != c or w1.shape[1] != 2 or w2.shape != (w1.shape[2], c):
        raise ValueError(f"w1 {tuple(w1.shape)} and w2 {tuple(w2.shape)} do not fit C={c}")
    if activation not in ("swish", "sigmoid"):
        raise ValueError("activation must be 'swish' or 'sigmoid'")
    if residual and not x.is_contiguous():
        raise ValueError("residual=True updates x in place and needs a contiguous x")
    if backend == "torch":
        update = reference_transition(x, scale, offset, w1, w2, activation=activation, eps=eps,
                                      fast_variance=fast_variance)
        return x.add_(update) if residual else update
    if backend not in ("triton", "cute"):
        raise ValueError("backend must be 'torch', 'triton', or 'cute'")
    check_same_device(x, scale=scale, offset=offset, w1=w1, w2=w2)
    kernels = cute_launcher("_transition_cute", x) if backend == "cute" else triton_launcher("_transition_triton", x)
    lead = x.shape[:-1]
    flat = x.reshape(-1, c)
    out = kernels.launch(flat, scale, offset, w1.to(x.dtype), w2.to(x.dtype), activation == "swish", eps,
                         fast_variance, block_m, block_i, block_c, residual=residual, num_warps=num_warps,
                         num_stages=num_stages)
    return x if residual else out.reshape(*lead, c)
