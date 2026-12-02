"""Boltz-2's checkpoint names bound to the typed weights of ``src.ops``.

Every Boltz ``nn.Linear`` stores ``[out, in]``, and every typed field is ``[in, out]``
(``src/ops/weights.py:3-5``), so most fields are ``.t()`` views. Head splits are head-major in every
Boltz module (``benchmarks-models/boltz2/src/boltz/model/layers/attentionv2.py:90-92``,
``benchmarks-models/boltz2/src/boltz/model/layers/pair_averaging.py:117,133``), as the typed layouts expect.

Three layouts need new tensors. :func:`repack` builds them once, when the weights load, and the binding
functions read them as views:

- triangle multiplication: Boltz splits ``p_in`` and ``g_in`` ``[2C, C]`` into ``a`` (rows ``0..C-1``) and
  ``b`` (rows ``C..2C-1``) (``benchmarks-models/boltz2/src/boltz/model/layers/triangular_mult.py:116,204``). The shared
  operation reads interleaved ``[C, 2C]`` columns, channel ``2c`` for its ``a``. Outgoing interleaves
  ``(a, b)``. Incoming interleaves ``(b, a)``, as Boltz sums ``a[k, i] b[k, j]`` (``triangular_mult.py:207``)
  and the shared operation ``a[k, j] b[k, i]`` (``src/kernels/triangle_multiplication.py:9``).
- transition: ``silu(fc1 x) * fc2 x`` (``benchmarks-models/boltz2/src/boltz/model/layers/transition.py:64``) becomes the GLU
  ``[C, 2, I]`` with the gate first.
- the 24 pair LayerNorms of the token transformer (``benchmarks-models/boltz2/src/boltz/model/modules/diffusion_conditioning.py:74-81,111-114``):
  ``LN_i(z) W_i = norm(z) diag(g_i) W_i + b_i W_i``. The fold keeps one projection ``[Cz, 24 H]`` over one
  unscaled ``norm(z)``. The second term is one constant per head, the same for every token pair, so the
  softmax removes it. :class:`TokenBiasFold` keeps it for the parity comparison.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
    glu_columns,
    interleave_columns,
)

if TYPE_CHECKING:
    from src.models.boltz2.weights import ParamScope

__all__ = [
    "TOKEN_BIAS_PREFIX", "TokenBiasFold", "msa_attention", "outer_product_mean", "pair_bias_attention",
    "pair_logits", "repack", "token_bias_fold", "transition", "triangle_attention", "triangle_multiplication",
]

TOKEN_BIAS_PREFIX = "diffusion_conditioning.token_trans_proj_z"
_TRIMUL = re.compile(r"^(?P<module>.+\.tri_mul_(?P<side>out|in))\.p_in\.weight$")
_TRANSITION = re.compile(r"^(?P<module>.+)\.fc1\.weight$")
_TOKEN_BIAS = re.compile(rf"^{re.escape(TOKEN_BIAS_PREFIX)}\.(?P<layer>\d+)\.1\.weight$")


@dataclass(frozen=True, eq=False)
class TokenBiasFold:
    """The token transformer's pair logits of all layers, folded at load."""

    projection: torch.Tensor  # [Cz, L*H]; layer l reads columns l*H .. l*H + H - 1
    constant: torch.Tensor  # [L*H]; b_l W_l of each head, which the softmax removes
    num_layers: int


def _repack_trimul(tensors, module: str, outgoing: bool) -> dict[str, torch.Tensor]:
    record = {}
    for name, leaf in (("p_in", "w_projection"), ("g_in", "w_gate")):
        a, b = torch.chunk(tensors[f"{module}.{name}.weight"], 2, dim=0)
        record[leaf] = interleave_columns(a, b) if outgoing else interleave_columns(b, a)
    return record


def _fold_token_bias(tensors) -> dict[str, torch.Tensor]:
    layers = sorted(int(m["layer"]) for key in tensors if (m := _TOKEN_BIAS.match(key)))
    if layers != list(range(len(layers))):
        raise KeyError(f"token transformer pair projections are not layers 0..L-1: {layers}")
    projections, constants = [], []
    for layer in layers:
        prefix = f"{TOKEN_BIAS_PREFIX}.{layer}"
        weight = tensors[f"{prefix}.1.weight"].t()  # [Cz, H]
        projections.append(tensors[f"{prefix}.0.weight"][:, None] * weight)
        constants.append(tensors[f"{prefix}.0.bias"] @ weight)
    return {"projection": torch.cat(projections, dim=1).contiguous(), "constant": torch.cat(constants)}


def repack(tensors: dict[str, torch.Tensor]) -> dict[str, dict[str, torch.Tensor]]:
    """The records that need new tensors, keyed by module prefix. It runs once per load."""
    packed: dict[str, dict[str, torch.Tensor]] = {}
    for key in tensors:
        if found := _TRIMUL.match(key):
            packed[found["module"]] = _repack_trimul(tensors, found["module"], found["side"] == "out")
        elif found := _TRANSITION.match(key):
            module = found["module"]
            packed[module] = {"glu": glu_columns(tensors[key], tensors[f"{module}.fc2.weight"])}
    if any(_TOKEN_BIAS.match(key) for key in tensors):
        packed[TOKEN_BIAS_PREFIX] = _fold_token_bias(tensors)
    return packed


def triangle_multiplication(p: ParamScope) -> TriangleMultiplicationWeights:
    """``TriangleMultiplicationOutgoing`` or ``Incoming`` at ``p``, e.g. ``pairformer_module.layers.0.tri_mul_in``."""
    return TriangleMultiplicationWeights(
        p.get("norm_in.weight"), p.get("norm_in.bias"), p.packed("w_projection"), p.packed("w_gate"),
        p.get("norm_out.weight"), p.get("norm_out.bias"), p.get("p_out.weight").t(), p.get("g_out.weight").t())


def triangle_attention(p: ParamScope) -> TriangleAttentionWeights:
    """``TriangleAttention`` at ``p``, e.g. ``....tri_att_start``. No gate or output bias is stored."""
    bias = p.get("linear.weight")  # [H, Cz]
    return TriangleAttentionWeights(
        p.get("layer_norm.weight"), p.get("layer_norm.bias"), bias.t(),
        q=p.get("mha.linear_q.weight").t(), k=p.get("mha.linear_k.weight").t(), v=p.get("mha.linear_v.weight").t(),
        gate=p.get("mha.linear_g.weight").t(), output=p.get("mha.linear_o.weight").t(), num_heads=bias.shape[0])


def transition(p: ParamScope) -> TransitionWeights:
    """``Transition`` at ``p``: LayerNorm ``norm``, then ``fc3(silu(fc1 x) * fc2 x)``."""
    return TransitionWeights(p.get("norm.weight"), p.get("norm.bias"), p.packed("glu"), p.get("fc3.weight").t())


def pair_logits(p: ParamScope) -> PairLogitsWeights:
    """A ``Sequential(LayerNorm, Linear)`` pair projection at ``p``, e.g. ``....attention.proj_z``."""
    return PairLogitsWeights(p.get("0.weight"), p.get("0.bias"), p.get("1.weight").t())


def pair_bias_attention(p: ParamScope) -> PairBiasAttentionWeights:
    """The single attention of a pairformer layer ``p``: ``pre_norm_s``, then ``attention`` (``AttentionPairBias``)."""
    a = p.child("attention")
    q = a.get("proj_q.weight")
    return PairBiasAttentionWeights(
        p.get("pre_norm_s.weight"), p.get("pre_norm_s.bias"), q=q.t(), q_bias=a.get("proj_q.bias"),
        k=a.get("proj_k.weight").t(), v=a.get("proj_v.weight").t(), gate=a.get("proj_g.weight").t(),
        output=a.get("proj_o.weight").t(), num_heads=a.get("proj_z.1.weight").shape[0])


def outer_product_mean(p: ParamScope) -> OuterProductMeanWeights:
    """``OuterProductMean`` at ``p``. ``proj_o`` reads the flattened ``(c, d)`` pairs
    (``benchmarks-models/boltz2/src/boltz/model/layers/outer_product_mean.py:92-93``)."""
    left = p.get("proj_a.weight")  # [c, Cm]
    c = left.shape[0]
    output = p.get("proj_o.weight").t()  # [c*c, Cz]
    return OuterProductMeanWeights(p.get("norm.weight"), p.get("norm.bias"), left.t(), p.get("proj_b.weight").t(),
                                   output.reshape(c, c, output.shape[1]), p.get("proj_o.bias"))


def msa_attention(p: ParamScope) -> MSAAttentionWeights:
    """``PairWeightedAveraging`` at ``p``. ``proj_m`` is read as ``[Cm, H, c]``, head-major."""
    logits = p.get("proj_z.weight")  # [H, Cz]
    heads = logits.shape[0]
    v = p.get("proj_m.weight").t()  # [Cm, H*c]
    return MSAAttentionWeights(
        p.get("norm_m.weight"), p.get("norm_m.bias"),
        PairLogitsWeights(p.get("norm_z.weight"), p.get("norm_z.bias"), logits.t()),
        v.reshape(v.shape[0], heads, v.shape[1] // heads), p.get("proj_g.weight").t(), p.get("proj_o.weight").t())


def token_bias_fold(p: ParamScope) -> TokenBiasFold:
    """The folded pair logits of the token transformer; ``p`` is the scope of the whole parameter set."""
    scope = p.child(TOKEN_BIAS_PREFIX)
    projection = scope.packed("projection")
    heads = p.get(f"{TOKEN_BIAS_PREFIX}.0.1.weight").shape[0]
    return TokenBiasFold(projection, scope.packed("constant"), projection.shape[1] // heads)
