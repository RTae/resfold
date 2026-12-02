"""Typed weights of the shared operations. A model's ``bind.py`` fills them from its checkpoint.

Conventions for every field: projections are ``[in, out]``. Tensors keep their stored dtype, and the
operation casts them to the activation dtype. A field may be a view of a stored tensor. A binding that
runs per call makes views only, so every allocation stays inside the operation.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

__all__ = [
    "MSAAttentionWeights", "OuterProductMeanWeights", "PairBiasAttentionWeights", "PairLogitsWeights",
    "TransitionWeights", "TriangleAttentionWeights", "TriangleMultiplicationWeights", "glu_columns", "interleave_columns",
]


@dataclass(frozen=True, eq=False)
class TriangleAttentionWeights:
    """Triangle attention around the starting or the ending node (AF3 Algorithms 14 and 15)."""

    norm_scale: torch.Tensor  # [Cz]
    norm_offset: torch.Tensor  # [Cz]
    pair_bias: torch.Tensor  # [Cz, H]
    q: torch.Tensor  # [Cz, H*D]
    k: torch.Tensor  # [Cz, H*D]
    v: torch.Tensor  # [Cz, H*D]
    gate: torch.Tensor  # [Cz, H*D]
    output: torch.Tensor  # [H*D, Cz]
    num_heads: int


@dataclass(frozen=True, eq=False)
class TransitionWeights:
    """The transition (AF3 Algorithm 11): LayerNorm, swish GLU and output projection."""

    norm_scale: torch.Tensor | None  # [C]
    norm_offset: torch.Tensor | None  # [C]
    glu: torch.Tensor  # [C, 2, I]; [:, 0] is the gate, [:, 1] the value
    output: torch.Tensor  # [I, C]


@dataclass(frozen=True, eq=False)
class PairLogitsWeights:
    """Per-head logits from the pair grid: a LayerNorm, then a projection to one channel per head."""

    norm_scale: torch.Tensor  # [Cz]
    norm_offset: torch.Tensor  # [Cz]
    projection: torch.Tensor  # [Cz, H]


@dataclass(frozen=True, eq=False)
class PairBiasAttentionWeights:
    """Self-attention with a pair bias, without conditioning (AF3 Algorithm 24, the pairformer single track)."""

    norm_scale: torch.Tensor  # [Cs]
    norm_offset: torch.Tensor  # [Cs]
    q: torch.Tensor  # [Cs, H*D]
    q_bias: torch.Tensor  # [H*D]
    k: torch.Tensor  # [Cs, H*D]
    v: torch.Tensor  # [Cs, H*D]
    gate: torch.Tensor  # [Cs, H*D]
    output: torch.Tensor  # [H*D, Cs]
    num_heads: int


@dataclass(frozen=True, eq=False)
class OuterProductMeanWeights:
    """The outer product mean (AF3 Algorithm 9): LayerNorm, left and right projections, output projection."""

    norm_scale: torch.Tensor  # [Cm]
    norm_offset: torch.Tensor  # [Cm]
    left: torch.Tensor  # [Cm, c]
    right: torch.Tensor  # [Cm, c]
    output: torch.Tensor  # [c, c, Cz]
    output_bias: torch.Tensor  # [Cz]


@dataclass(frozen=True, eq=False)
class MSAAttentionWeights:
    """MSA pair-weighted averaging (AF3 Algorithm 10): the attention weights come from the pair grid only."""

    norm_scale: torch.Tensor  # [Cm]
    norm_offset: torch.Tensor  # [Cm]
    pair_logits: PairLogitsWeights  # the pair LayerNorm and the [Cz, H] projection
    v: torch.Tensor  # [Cm, H, c]
    gate: torch.Tensor  # [Cm, H*c]
    output: torch.Tensor  # [H*c, Cm]


def interleave_columns(first: torch.Tensor, second: torch.Tensor) -> torch.Tensor:
    """The ``[C, 2C']`` layout of ``TriangleMultiplicationWeights.w_projection`` and ``w_gate`` from two stored
    ``[C', C]`` Linears: column ``2c`` from ``first[c]`` and column ``2c + 1`` from ``second[c]``. A ``bind.py``
    builds it once, when the weights load."""
    return torch.stack([first.t(), second.t()], dim=-1).reshape(first.shape[1], 2 * first.shape[0])


def glu_columns(gate: torch.Tensor, value: torch.Tensor) -> torch.Tensor:
    """The ``[C, 2, I]`` layout of ``TransitionWeights.glu`` from two stored ``[I, C]`` Linears, the gate first. A
    ``bind.py`` builds it once, when the weights load."""
    return torch.stack([gate.t(), value.t()], dim=1).contiguous()
