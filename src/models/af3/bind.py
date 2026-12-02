"""AF3's Haiku parameter names bound to the typed weights of ``src.ops``.

Each function takes the ``ParamScope`` of one Haiku module and returns views of its stored tensors:
reshapes of contiguous tensors, transposes and layer slices. A block that names its parameters by a
prefix under the calling module, as ``self_attention`` does, takes that module's scope and the prefix.
A binding never copies or casts, so every allocation stays inside the operation, in its original order.
"""

from __future__ import annotations

from src.models.af3.weights import ParamScope
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)

__all__ = ["msa_attention", "outer_product_mean", "pair_bias_attention", "pair_logits", "transition",
           "triangle_attention", "triangle_multiplication"]


def triangle_attention(p: ParamScope) -> TriangleAttentionWeights:
    """``GridSelfAttention`` (``modules.py:140-251``). q, k and the gate are stored [out, in]."""
    wq = p.get("q_projection", "weights")  # [H, D, C]
    heads, dim, c = wq.shape
    hd = heads * dim
    return TriangleAttentionWeights(
        p.get("act_norm", "scale"), p.get("act_norm", "offset"), p.get("pair_bias_projection", "weights"),
        q=wq.reshape(hd, c).t(), k=p.get("k_projection", "weights").reshape(hd, c).t(),
        v=p.get("v_projection", "weights").reshape(c, hd), gate=p.get("gating_query", "weights").t(),
        output=p.get("output_projection", "weights"), num_heads=heads)


def triangle_multiplication(p: ParamScope) -> TriangleMultiplicationWeights:
    """``TriangleMultiplication`` (``modules.py:254-340``), e.g. ``.../triangle_multiplication_outgoing``."""
    return TriangleMultiplicationWeights(
        p.get("left_norm_input", "scale"), p.get("left_norm_input", "offset"),
        p.get("projection", "weights"), p.get("gate", "weights"),
        p.get("center_norm", "scale"), p.get("center_norm", "offset"),
        p.get("output_projection", "weights"), p.get("gating_linear", "weights"))


def transition(p: ParamScope) -> TransitionWeights:
    """``TransitionBlock`` (``modules.py:50-93``). ``transition1`` ``[C, 2I]`` is read as ``[C, 2, I]``."""
    w1 = p.get("transition1", "weights")
    return TransitionWeights(p.get("input_layer_norm", "scale"), p.get("input_layer_norm", "offset"),
                             w1.reshape(w1.shape[0], 2, w1.shape[1] // 2), p.get("transition2", "weights"))


def pair_logits(p: ParamScope, norm: str, projection: str) -> PairLogitsWeights:
    """The LayerNorm ``norm`` and the ``[Cz, H]`` projection ``projection`` of the module ``p``."""
    return PairLogitsWeights(p.get(norm, "scale"), p.get(norm, "offset"), p.get(projection, "weights"))


def pair_bias_attention(p: ParamScope, name: str = "single_attention_") -> PairBiasAttentionWeights:
    """The unconditioned ``self_attention`` (``diffusion_transformer.py:129-186``), prefix ``name``.

    q, k and v are stored ``[C, H, D]``. Only q has a bias.
    """
    wq = p.get(f"{name}q_projection", "weights")  # [C, H, D]
    c, heads, dim = wq.shape
    hd = heads * dim
    return PairBiasAttentionWeights(
        p.get(f"{name}layer_norm", "scale"), p.get(f"{name}layer_norm", "offset"),
        q=wq.reshape(c, hd), q_bias=p.get(f"{name}q_projection", "bias").reshape(hd),
        k=p.get(f"{name}k_projection", "weights").reshape(c, hd),
        v=p.get(f"{name}v_projection", "weights").reshape(c, hd),
        gate=p.get(f"{name}gating_query", "weights"), output=p.get(f"{name}transition2", "weights"),
        num_heads=heads)


def outer_product_mean(p: ParamScope) -> OuterProductMeanWeights:
    """``OuterProductMean`` (``modules.py:343-419``). ``output_w`` and ``output_b`` belong to the module itself."""
    return OuterProductMeanWeights(p.get("layer_norm_input", "scale"), p.get("layer_norm_input", "offset"),
                                   p.get("left_projection", "weights"), p.get("right_projection", "weights"),
                                   p.get("", "output_w"), p.get("", "output_b"))


def msa_attention(p: ParamScope) -> MSAAttentionWeights:
    """``MSAAttention`` (``modules.py:96-137``). ``v_projection`` is stored ``[Cm, H, c]``."""
    return MSAAttentionWeights(p.get("act_norm", "scale"), p.get("act_norm", "offset"),
                               pair_logits(p, "pair_norm", "pair_logits"), p.get("v_projection", "weights"),
                               p.get("gating_query", "weights"), p.get("output_projection", "weights"))
