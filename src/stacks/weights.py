"""The typed weights of one trunk block, made of the typed weights of ``src.ops.weights``.

A model's binding fills them from its checkpoint with views only, so every allocation stays inside the operations.
"""

from __future__ import annotations

from dataclasses import dataclass

from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)

__all__ = ["MSABlockWeights", "PairUpdateWeights", "PairformerBlockWeights"]


@dataclass(frozen=True, eq=False)
class PairUpdateWeights:
    """The five pair updates of a pairformer or MSA block, in the order that they run."""

    triangle_multiplication_outgoing: TriangleMultiplicationWeights
    triangle_multiplication_incoming: TriangleMultiplicationWeights
    triangle_attention_starting: TriangleAttentionWeights
    triangle_attention_ending: TriangleAttentionWeights
    pair_transition: TransitionWeights


@dataclass(frozen=True, eq=False)
class PairformerBlockWeights:
    """A pairformer block: the pair updates, then the single track. A pair-only block, such as a template block,
    leaves the single track's fields ``None``."""

    pair: PairUpdateWeights
    single_pair_logits: PairLogitsWeights | None = None
    single_attention: PairBiasAttentionWeights | None = None
    single_transition: TransitionWeights | None = None


@dataclass(frozen=True, eq=False)
class MSABlockWeights:
    """An MSA block: the outer product mean, the MSA attention and transition, then the pair updates. A block that
    skips the MSA update (``TrunkConventions.skip_last_msa_update``) may leave the MSA fields ``None``."""

    outer_product_mean: OuterProductMeanWeights
    msa_attention: MSAAttentionWeights | None
    msa_transition: TransitionWeights | None
    pair: PairUpdateWeights
