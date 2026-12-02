"""Shared transformer blocks of official AlphaFold 3.

Ports of ``adaptive_layernorm``, ``adaptive_zero_init``, ``transition_block`` and
``self_attention`` from ``alphafold3/model/network/diffusion_transformer.py:32-186`` at revision
c0f97ed (Apache 2.0). The pairformer's single-track attention, the diffusion transformer and the
atom transformers all use them.

Official modules name their parameters by a string prefix under the calling module's scope, so
each function takes the caller's ``ParamScope`` and that ``name`` prefix. Only ``use_bias=True``
Linears carry a bias. ``bias_init`` without ``use_bias`` creates nothing.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.primitives import gated_linear_unit, layer_norm, linear
from src.models.af3.weights import ParamScope
from src.ops import attention as attention_ops

__all__ = [
    "AdaptiveCoefficients", "TransitionStatic", "adaptive_coefficients", "adaptive_layernorm", "adaptive_zero_init",
    "self_attention", "transition_block", "transition_static", "zero_init_gate",
]


def _ln(p: ParamScope, sub: str, x, *, scale: bool = True, offset: bool = True):
    return layer_norm(
        x,
        p.get(sub, "scale") if scale else None,
        p.get(sub, "offset") if offset else None,
        fast_variance=False,
    )


@dataclass(frozen=True)
class AdaptiveCoefficients:
    """The conditioning terms of one adaptive LayerNorm, ``sigmoid(scale)`` and ``bias``. They depend on
    the single conditioning only, so a caller whose conditioning is fixed can build them once."""

    scale: torch.Tensor
    bias: torch.Tensor


@dataclass(frozen=True)
class TransitionStatic:
    """The conditioning terms of one conditioned :func:`transition_block`."""

    layer_norm: AdaptiveCoefficients
    gate: torch.Tensor


@torch.no_grad()
def adaptive_coefficients(p: ParamScope, single_cond, name: str) -> AdaptiveCoefficients:
    """The conditioning half of :func:`adaptive_layernorm` (``diffusion_transformer.py:44-58``)."""
    single_cond = _ln(p, f"{name}single_cond_layer_norm", single_cond, offset=False)
    single_scale = linear(single_cond, p.get(f"{name}single_cond_scale", "weights"),
                          p.get(f"{name}single_cond_scale", "bias"))
    single_bias = linear(single_cond, p.get(f"{name}single_cond_bias", "weights"))
    return AdaptiveCoefficients(torch.sigmoid(single_scale), single_bias)


@torch.no_grad()
def zero_init_gate(p: ParamScope, single_cond, name: str):
    """The gate of :func:`adaptive_zero_init` (``diffusion_transformer.py:76-83``), ``sigmoid(cond)``."""
    cond = linear(single_cond, p.get(f"{name}adaptive_zero_cond", "weights"),
                  p.get(f"{name}adaptive_zero_cond", "bias"))
    return torch.sigmoid(cond)


@torch.no_grad()
def transition_static(p: ParamScope, single_cond, name: str = "") -> TransitionStatic:
    return TransitionStatic(adaptive_coefficients(p, single_cond, f"{name}ffw_"),
                            zero_init_gate(p, single_cond, f"{name}ffw_"))


@torch.no_grad()
def adaptive_layernorm(p: ParamScope, x, single_cond, name: str, *, coefficients: AdaptiveCoefficients | None = None):
    """``diffusion_transformer.py:32-60``. All LayerNorms here use the two-pass variance.

    ``coefficients`` passes :func:`adaptive_coefficients` of ``single_cond`` already built.
    """
    if single_cond is None and coefficients is None:
        return _ln(p, f"{name}layer_norm", x)
    x = _ln(p, f"{name}layer_norm", x, scale=False, offset=False)
    if coefficients is None:
        coefficients = adaptive_coefficients(p, single_cond, name)
    return coefficients.scale * x + coefficients.bias


@torch.no_grad()
def adaptive_zero_init(p: ParamScope, x, single_cond, name: str, *, gate=None):
    """``diffusion_transformer.py:63-84``: the output projection, gated by AdaLN-zero if conditioned.

    ``gate`` passes :func:`zero_init_gate` of ``single_cond`` already built.
    """
    output = linear(x, p.get(f"{name}transition2", "weights"))
    if single_cond is None and gate is None:
        return output
    if gate is None:
        gate = zero_init_gate(p, single_cond, name)
    return gate * output


@torch.no_grad()
def transition_block(p: ParamScope, x, num_intermediate_factor: int, single_cond=None, name: str = "", *,
                     static: TransitionStatic | None = None):
    """``diffusion_transformer.py:87-120``: adaptive LN, swish GLU, adaptive zero init.

    ``ffw_transition1`` is stored ``[C, 2I]`` and read as ``[C, 2, I]``, gate first, as the
    Tokamax GLU call does. The GLU and the split-halves path compute the same function. ``static``
    passes :func:`transition_static` of ``single_cond`` already built.
    """
    num_channels = x.shape[-1]
    num_intermediates = num_intermediate_factor * num_channels
    x = adaptive_layernorm(p, x, single_cond, name=f"{name}ffw_",
                           coefficients=None if static is None else static.layer_norm)
    weights = p.get(f"{name}ffw_transition1", "weights")
    if tuple(weights.shape) != (num_channels, 2 * num_intermediates):
        raise ValueError(f"unexpected transition1 shape {tuple(weights.shape)}")
    c = gated_linear_unit(x, weights.reshape(num_channels, 2, num_intermediates), "swish")
    return adaptive_zero_init(p, c, single_cond, f"{name}ffw_", gate=None if static is None else static.gate)


@torch.no_grad()
def self_attention(p: ParamScope, x, mask, pair_logits=None, *, num_head: int, single_cond=None,
                   name: str = "", key_dim: int | None = None, value_dim: int | None = None,
                   attention_backend: str | None = None, bias_rows=None, query_band_rows: int | None = None):
    """``diffusion_transformer.py:129-186``.

    ``x`` is ``[..., T, C]``, ``mask`` is ``[..., T]`` and ``pair_logits`` is ``[H, T, T]``. The
    query projection has a bias. Queries, keys, the mask bias and the softmax run in float32, and
    the weights are cast back to the dtype of ``x``. Masked keys get ``-1e9``, not ``-inf``.

    ``attention_backend`` (``'torch'`` or ``'triton'``) runs the attention core through
    ``ops.attention.flash_self_attention`` on ``kernels.flash_attention``, which never stores the
    ``[H, T, T]`` logits. For float32 inputs it uses TF32 products when the global float32 matmul
    precision allows them, as cuBLAS does. The default ``None`` runs the reference computation.
    ``bias_rows`` and ``query_band_rows`` replace ``pair_logits`` there: the attention core runs one band
    of query rows at a time, and ``bias_rows(rows)`` builds that band's ``[H, rows, T]`` logits. The
    projections of ``x`` still run once for all tokens.
    """
    if mask.ndim != x.ndim - 1:
        raise ValueError(f"mask {tuple(mask.shape)} does not match x {tuple(x.shape)}")
    if (bias_rows is None) != (query_band_rows is None):
        raise ValueError("bias_rows and query_band_rows go together")
    if bias_rows is not None and attention_backend is None:
        raise ValueError("bias_rows needs the flash attention core: pass attention_backend")
    bias = (ADDITIVE_MASK_VALUE * (mask.to(torch.float32) - 1.0))[..., None, None, :]
    x = adaptive_layernorm(p, x, single_cond, name=name)
    num_channels = x.shape[-1]
    key_dim = (key_dim or num_channels) // num_head
    value_dim = (value_dim or num_channels) // num_head
    q = linear(x, p.get(f"{name}q_projection", "weights"), p.get(f"{name}q_projection", "bias"))
    k = linear(x, p.get(f"{name}k_projection", "weights"))
    if q.shape[-2:] != (num_head, key_dim):
        raise ValueError(f"unexpected query shape {tuple(q.shape)}")
    q, k = q.float(), k.float()
    v = linear(x, p.get(f"{name}v_projection", "weights"))
    if attention_backend is None:
        logits = torch.einsum("...qhc,...khc->...hqk", q * key_dim ** (-0.5), k) + bias
        if pair_logits is not None:
            logits = logits + pair_logits.float()
        weights = torch.softmax(logits, dim=-1).to(x.dtype)
        weighted_avg = torch.einsum("...hqk,...khc->...qhc", weights, v)
        weighted_avg = weighted_avg.reshape(*weighted_avg.shape[:-2], num_head * value_dim)
    else:
        weighted_avg = attention_ops.flash_self_attention(q * key_dim ** (-0.5), k, v, mask, pair_logits,
                                                          attention_backend, mask_mode="additive",
                                                          bias_rows=bias_rows, query_band_rows=query_band_rows)
    gate_logits = linear(x, p.get(f"{name}gating_query", "weights"))
    weighted_avg = weighted_avg * torch.sigmoid(gate_logits)
    return adaptive_zero_init(p, weighted_avg, single_cond, name)

