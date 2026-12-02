"""OpenFold3's parameter names bound to the typed weights of ``src.ops`` and ``src.stacks``.

Native modules store ``torch.nn.Linear`` weights ``[out, in]``. The typed weights take projections ``[in, out]``, so
a binding returns transposed views. Two layouts differ from the typed ones, and ``repack`` builds them once, when the
weights load:

* triangle multiplication keeps four Linears ``linear_{a,b}_{p,g}``
  (``benchmarks-models/openfold3/openfold3/core/model/layers/triangular_multiplicative_update.py:662-682``). The typed weights take
  ``[C, 2C]`` with interleaved outputs, channel ``2c`` for operand ``a`` and ``2c + 1`` for ``b``. The incoming
  update contracts ``a[k, i] b[k, j]`` (``triangular_multiplicative_update.py:726-737``) where AF3 contracts
  ``a[k, j] b[k, i]``, so the incoming module interleaves ``(b, a)``;
* a SwiGLU keeps ``linear_a`` (the swish side) and ``linear_b`` (``benchmarks-models/openfold3/openfold3/core/model/primitives/activations.py:52-60``).
  The typed weights take ``glu [C, 2, I]`` with the gate first.

``repack`` drops the native tensors that it packs, so the model holds each weight once.
"""

from __future__ import annotations

import re

import torch

from src.models.openfold3.config import DEFAULT_RELEASE, OpenFold3Release
from src.models.openfold3.weights import OpenFold3Params, ParamScope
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
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

__all__ = ["msa_attention", "msa_block", "outer_product_mean", "pair_bias_attention", "pair_logits", "pair_updates",
           "pairformer_block", "repack", "transition", "triangle_attention", "triangle_multiplication"]

_TRIMUL = re.compile(r"^(?P<module>.+\.tri_mul_(?P<side>out|in))\.linear_a_p\.weight$")
_SWIGLU = re.compile(r"^(?P<module>.+)\.swiglu\.linear_a\.weight$")


def repack(tensors: dict[str, torch.Tensor], source_sha256: str | None = None,
           release: OpenFold3Release = DEFAULT_RELEASE) -> OpenFold3Params:
    """Pack the triangle multiplications and the SwiGLUs once, and drop their native tensors."""
    tensors = dict(tensors)
    packed: dict[str, dict[str, torch.Tensor]] = {}
    for key in [key for key in tensors if _TRIMUL.match(key)]:
        found = _TRIMUL.match(key)
        m = found["module"]
        a_p, a_g, b_p, b_g = (tensors.pop(f"{m}.linear_{n}.weight") for n in ("a_p", "a_g", "b_p", "b_g"))
        if found["side"] == "in":
            a_p, a_g, b_p, b_g = b_p, b_g, a_p, a_g
        packed[m] = {"projection": interleave_columns(a_p, b_p), "gate": interleave_columns(a_g, b_g)}
    for key in [key for key in tensors if _SWIGLU.match(key)]:
        m = _SWIGLU.match(key)["module"]
        a, b = tensors.pop(f"{m}.swiglu.linear_a.weight"), tensors.pop(f"{m}.swiglu.linear_b.weight")
        packed[m] = {"glu": glu_columns(a, b)}
    return OpenFold3Params(tensors, packed, source_sha256, release)


def _t(p: ParamScope, sub: str) -> torch.Tensor:
    return p.get(f"{sub}.weight").t()


def triangle_multiplication(p: ParamScope) -> TriangleMultiplicationWeights:
    """``TriangleMultiplicativeUpdate`` (``triangular_multiplicative_update.py:690-760``), outgoing or incoming."""
    return TriangleMultiplicationWeights(
        p.get("layer_norm_in.weight"), p.get("layer_norm_in.bias"), p.packed("projection"), p.packed("gate"),
        p.get("layer_norm_out.weight"), p.get("layer_norm_out.bias"), _t(p, "linear_z"), _t(p, "linear_g"))


def triangle_attention(p: ParamScope) -> TriangleAttentionWeights:
    """``TriangleAttention`` (``benchmarks-models/openfold3/openfold3/core/model/layers/triangular_attention.py:105-180``)."""
    bias = _t(p, "linear_z")
    return TriangleAttentionWeights(p.get("layer_norm.weight"), p.get("layer_norm.bias"), bias,
                                    q=_t(p, "mha.linear_q"), k=_t(p, "mha.linear_k"), v=_t(p, "mha.linear_v"),
                                    gate=_t(p, "mha.linear_g"), output=_t(p, "mha.linear_o"),
                                    num_heads=bias.shape[1])


def transition(p: ParamScope) -> TransitionWeights:
    """``SwiGLUTransition`` (``benchmarks-models/openfold3/openfold3/core/model/layers/transition.py:232-278``)."""
    return TransitionWeights(p.get("layer_norm.weight"), p.get("layer_norm.bias"), p.packed("glu"),
                             _t(p, "linear_out"))


def pair_logits(p: ParamScope, norm: str = "layer_norm_z", projection: str = "linear_z") -> PairLogitsWeights:
    """The pair LayerNorm ``norm`` and the ``[Cz, H]`` projection ``projection`` of the module ``p``."""
    return PairLogitsWeights(p.get(f"{norm}.weight"), p.get(f"{norm}.bias"), _t(p, projection))


def pair_bias_attention(p: ParamScope) -> PairBiasAttentionWeights:
    """``AttentionPairBias`` of the pairformer (``benchmarks-models/openfold3/openfold3/core/model/layers/attention_pair_bias.py:34-140``).
    Only q has a bias."""
    return PairBiasAttentionWeights(p.get("layer_norm_a.weight"), p.get("layer_norm_a.bias"),
                                    q=_t(p, "mha.linear_q"), q_bias=p.get("mha.linear_q.bias"),
                                    k=_t(p, "mha.linear_k"), v=_t(p, "mha.linear_v"), gate=_t(p, "mha.linear_g"),
                                    output=_t(p, "mha.linear_o"), num_heads=p.get("linear_z.weight").shape[0])


def outer_product_mean(p: ParamScope) -> OuterProductMeanWeights:
    """``OuterProductMean`` (``benchmarks-models/openfold3/openfold3/core/model/layers/outer_product_mean.py:56-63,141-148``).
    ``linear_out`` reads the outer product flattened left channel first."""
    left = _t(p, "linear_1")
    c = left.shape[1]
    out = _t(p, "linear_out")
    return OuterProductMeanWeights(p.get("layer_norm.weight"), p.get("layer_norm.bias"), left, _t(p, "linear_2"),
                                   out.reshape(c, c, out.shape[1]), p.get("linear_out.bias"))


def msa_attention(p: ParamScope) -> MSAAttentionWeights:
    """``MSAPairWeightedAveraging`` (``benchmarks-models/openfold3/openfold3/core/model/layers/msa.py:511-612``)."""
    logits = pair_logits(p, "layer_norm_z", "linear_z")
    heads = logits.projection.shape[1]
    v = _t(p, "linear_v")
    return MSAAttentionWeights(p.get("layer_norm_m.weight"), p.get("layer_norm_m.bias"), logits,
                               v.reshape(v.shape[0], heads, v.shape[1] // heads), _t(p, "linear_g"),
                               _t(p, "linear_o"))


def pair_updates(p: ParamScope) -> PairUpdateWeights:
    """The five pair updates of a ``PairBlock`` (``benchmarks-models/openfold3/openfold3/core/model/latent/base_blocks.py:413-467``)."""
    return PairUpdateWeights(triangle_multiplication(p.child("tri_mul_out")),
                             triangle_multiplication(p.child("tri_mul_in")),
                             triangle_attention(p.child("tri_att_start")), triangle_attention(p.child("tri_att_end")),
                             transition(p.child("pair_transition")))


def pairformer_block(p: ParamScope) -> PairformerBlockWeights:
    """A ``PairFormerBlock`` (``benchmarks-models/openfold3/openfold3/core/model/latent/pairformer.py:177-215``)."""
    attention = p.child("attn_pair_bias")
    return PairformerBlockWeights(pair_updates(p.child("pair_stack")), pair_logits(attention),
                                  pair_bias_attention(attention), transition(p.child("single_transition")))


def template_block(p: ParamScope) -> PairformerBlockWeights:
    """A template ``PairBlock``: the pair updates only."""
    return PairformerBlockWeights(pair_updates(p))


def msa_block(p: ParamScope) -> MSABlockWeights:
    """An ``MSAModuleBlock`` (``benchmarks-models/openfold3/openfold3/core/model/latent/msa_module.py:167-277``). The last block stores
    no MSA attention or transition (``msa_module.py:130-133``)."""
    has_msa = p.has("msa_att_row.linear_v.weight")
    return MSABlockWeights(outer_product_mean(p.child("outer_product_mean")),
                           msa_attention(p.child("msa_att_row")) if has_msa else None,
                           transition(p.child("msa_transition")) if has_msa else None,
                           pair_updates(p.child("pair_stack")))
