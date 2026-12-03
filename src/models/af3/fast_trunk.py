"""AF3's wiring of the shared trunk stacks of ``src.stacks``: the official AlphaFold 3 trunk, fused.

This computes the same functions as ``models.af3.trunk`` (``modules.py:50-633`` at c0f97ed). The block orders, the
in-place updates and their memory live in ``stacks.gpu``. This module binds the parameters of AF3's Haiku modules
to the typed block weights (``bind``) and names AF3's numerics and conventions (``AF3_TRUNK_CONVENTIONS``). Each
adapter binds one Haiku module and calls one shared operation: triangle multiplication and triangle attention, the
transitions, the single track's attention, and the outer product mean and the MSA attention. ``FastPolicy``
(``runtime.policy``) sets how they run: the backend, the dtype, the row bands and the triangle contraction. The
scope names, the stacks and ``fast_trunk_ops`` are AF3's.

``FastPolicy.dtype`` selects float32 (verification) or BF16, the official trunk policy.
"""

from __future__ import annotations

import functools

import torch

from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.models.af3 import bind
from src.models.af3.trunk import MSA_STACK_SCOPE, TRUNK_PAIRFORMER_SCOPE, TrunkOps, _layers
from src.models.af3.weights import OfficialParams, ParamScope
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH, TILE_SLAB_TOKENS
from src.runtime.legacy.residency import CopyPlan
from src.runtime.policy import FastPolicy
from src.stacks import gpu
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

__all__ = ["AF3_TRUNK_CONVENTIONS", "fast_evoformer_iteration", "fast_msa_stack", "fast_pairformer_iteration",
           "fast_pairformer_stack", "fast_trunk_ops", "msa_block", "pair_updates", "pairformer_block"]

# AF3's numerics and conventions of the trunk blocks. Every LayerNorm takes the fast variance except the single
# track's attention (diffusion_transformer.py:129-186). GridSelfAttention swaps the key mask and never swaps it
# back (modules.py:222), builds the bias from the untransposed act for both nodes (modules.py:225-228), and masks
# with the float32 minimum. The MSA attention masks a key only when every MSA row masks it, with an additive -1e9
# (max(mask, axis=0), modules.py:116). Every transition adds its whole update, and every MSA layer updates the MSA.
# The outer product mean runs first in each MSA layer (modules.py:580-593).
AF3_TRUNK_CONVENTIONS = TrunkConventions(
    triangle_multiplication_fast_variance=True, triangle_attention_fast_variance=True, key_mask_swapped=True,
    bias_from_untransposed=True, triangle_mask_mode="where", transition_fast_variance=True,
    single_logits_fast_variance=True, single_attention_fast_variance=False, single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=True, outer_product_mean_normalization="bias_then_divide",
    msa_attention_fast_variance=True, msa_mask_mode="max_additive", msa_transition_masked=False,
    skip_last_msa_update=False, msa_block_order="opm_first")


def pair_updates(p: ParamScope) -> PairUpdateWeights:
    """The five pair updates of the layer ``p`` (``modules.py:422-539`` and ``542-633``)."""
    return PairUpdateWeights(bind.triangle_multiplication(p.child("triangle_multiplication_outgoing")),
                             bind.triangle_multiplication(p.child("triangle_multiplication_incoming")),
                             bind.triangle_attention(p.child("pair_attention1")),
                             bind.triangle_attention(p.child("pair_attention2")),
                             bind.transition(p.child("pair_transition")))


def pairformer_block(p: ParamScope, *, single: bool) -> PairformerBlockWeights:
    """``PairFormerIteration`` (``modules.py:422-539``), with its single track when ``single``. A template layer has
    none."""
    if not single:
        return PairformerBlockWeights(pair_updates(p))
    return PairformerBlockWeights(pair_updates(p),
                                  bind.pair_logits(p, "single_pair_logits_norm", "single_pair_logits_projection"),
                                  bind.pair_bias_attention(p), bind.transition(p.child("single_transition")))


def msa_block(p: ParamScope) -> MSABlockWeights:
    """``EvoformerIteration`` (``modules.py:542-633``)."""
    return MSABlockWeights(bind.outer_product_mean(p.child("outer_product_mean")),
                           bind.msa_attention(p.child("msa_attention1")), bind.transition(p.child("msa_transition")),
                           pair_updates(p))


def _transition(p: ParamScope, act, policy: FastPolicy):
    """``act += TransitionBlock(act)`` (``modules.py:50-93``) through the fused kernel."""
    return gpu.transition(bind.transition(p), act, policy, AF3_TRUNK_CONVENTIONS)


def _grid_self_attention(p: ParamScope, act, pair_mask, *, transpose: bool, policy: FastPolicy):
    """``act += GridSelfAttention(act)`` (``modules.py:140-251``), in bands of rows or columns."""
    return gpu.triangle_attention(bind.triangle_attention(p), act, pair_mask, transpose=transpose, policy=policy,
                                  conventions=AF3_TRUNK_CONVENTIONS)


def _triangle_multiplication(p: ParamScope, act, pair_mask, *, outgoing: bool, policy: FastPolicy):
    """``act += TriangleMultiplication(act)`` (``modules.py:254-340``)."""
    return gpu.triangle_multiplication(bind.triangle_multiplication(p), act, pair_mask, outgoing=outgoing,
                                       policy=policy, conventions=AF3_TRUNK_CONVENTIONS)


def _single_attention(p: ParamScope, single, seq_mask, pair_logits, policy: FastPolicy):
    """``single += self_attention(single)`` without conditioning (``diffusion_transformer.py:129-186``)."""
    return gpu.single_attention(bind.pair_bias_attention(p), single, seq_mask, pair_logits, policy,
                                AF3_TRUNK_CONVENTIONS)


def _outer_product_mean(p: ParamScope, msa_act, msa_mask, pair_act, policy: FastPolicy):
    """``pair_act += OuterProductMean(msa_act)`` (``modules.py:343-419``), in bands of rows.

    Official AF3 computes 128 output rows at a time (``modules.py:408-415``). The operations and their
    rounding are those of ``trunk.outer_product_mean``, with AF3's fast-variance LayerNorm.
    """
    return gpu.outer_product_mean(bind.outer_product_mean(p), msa_act, msa_mask, pair_act, policy,
                                  AF3_TRUNK_CONVENTIONS)


def _msa_attention(p: ParamScope, msa_act, msa_mask, pair_act, policy: FastPolicy):
    """``MSAAttention`` (``modules.py:96-137``), the pair logits from the fused LayerNorm projection."""
    return gpu.msa_attention(bind.msa_attention(p), msa_act, msa_mask, pair_act, None, policy, AF3_TRUNK_CONVENTIONS)


@torch.no_grad()
def fast_pairformer_iteration(p: ParamScope, act, pair_mask, single_act=None, seq_mask=None, *,
                              policy: FastPolicy = FastPolicy(), inplace: bool = False):
    """``PairFormerIteration`` (``modules.py:422-539``) on the fused kernels (``stacks.gpu.pairformer_iteration``).

    The inputs are not modified, except that ``inplace`` updates ``act`` itself when it is contiguous in
    the policy's dtype, for a caller that does not read it again. The single track is always copied.
    """
    return gpu.pairformer_iteration(pairformer_block(p, single=single_act is not None), act, pair_mask, single_act,
                                    seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS, inplace=inplace)


@torch.no_grad()
def fast_evoformer_iteration(p: ParamScope, msa_act, pair_act, msa_mask, pair_mask, *,
                             policy: FastPolicy = FastPolicy(), inplace: bool = False):
    """``EvoformerIteration`` (``modules.py:542-633``) on the fused kernels (``stacks.gpu.msa_iteration``). The
    inputs are not modified, except that ``inplace`` updates ``pair_act`` itself when it is contiguous in the
    policy's dtype."""
    return gpu.msa_iteration(msa_block(p), msa_act, pair_act, msa_mask, pair_mask, policy=policy,
                             conventions=AF3_TRUNK_CONVENTIONS, inplace=inplace)


@torch.no_grad()
def fast_pairformer_stack(params: OfficialParams, pair, single, pair_mask, seq_mask, *,
                          scope: str = TRUNK_PAIRFORMER_SCOPE, num_layers: int | None = None,
                          policy: FastPolicy = FastPolicy(), inplace: bool = False):
    """The 48-layer trunk pairformer (``evoformer.py:319-340``) on the fused kernels.

    The inputs are copied once. The layers then update the copies in place. ``inplace`` updates
    ``pair`` itself when it is contiguous in the policy's dtype, for a caller that does not read it again.
    """
    blocks = [pairformer_block(ParamScope(params, scope, layer), single=True)
              for layer in _layers(params, scope, num_layers)]
    return gpu.pairformer_stack(blocks, pair, single, pair_mask, seq_mask, policy=policy,
                                conventions=AF3_TRUNK_CONVENTIONS, inplace=inplace)


@torch.no_grad()
def fast_msa_stack(params: OfficialParams, msa, pair, msa_mask, pair_mask, *, scope: str = MSA_STACK_SCOPE,
                   num_layers: int | None = None, policy: FastPolicy = FastPolicy(), inplace: bool = False):
    """The 4-layer MSA stack (``evoformer.py:232-250``) on the fused kernels. Returns ``(msa, pair)``.

    The pair is copied once and the layers update the copy in place. ``inplace`` updates ``pair``
    itself when it is contiguous in the policy's dtype, for a caller that does not read it again.
    ``msa`` is the MSA or the list of ``stacks.gpu.msa_holder``, which the stack empties.
    """
    blocks = [msa_block(ParamScope(params, scope, layer)) for layer in _layers(params, scope, num_layers)]
    return gpu.msa_stack(blocks, msa, pair, msa_mask, pair_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
                         inplace=inplace)


def fast_trunk_ops(policy: FastPolicy, *, offload_whole_template: bool = False, offload_whole_trunk: bool = False,
                   offload_whole_chained: bool | None = None, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
                   copy: CopyPlan | None = None, msa_placement: str = "device",
                   trimul_tiles: bool = False, template_trimul_tiles: bool = False,
                   template_sum_in_host: bool = False,
                   residual_pair_format: str | None = None,
                   residual_read_only_hi_bypass: bool | None = None,
                   residual_pair_hi_placement: str = "gpu",
                   residual_pair_backend: str | None = None) -> TrunkOps:
    """The fused stacks for ``Model``: trunk and confidence pairformer, MSA stack, and template layers.

    The pair stacks update their input pair in place. Each caller passes a pair that it built itself and
    reads only the result: ``evoformer.embed_process_msa`` and ``evoformer.evoformer`` the pass's own pair,
    and ``heads.confidence_head`` the sum of the trunk pair and the feature embedding.

    ``offload_whole_template`` keeps the pass's pair in host memory while the template module runs
    (``TrunkOps.offload_whole_template``). The template layers then update the template activations in place,
    without a working copy: the module from host memory builds them itself and reads only the result
    (``templates.template_embedding_from_host``).

    ``offload_whole_trunk`` keeps the pair grid in host memory for the whole trunk and the confidence
    pairformer (``TrunkOps.offload_whole_trunk``): the stacks and the template layers are those of
    ``stream_trunk``, which take a :class:`~src.runtime.pair_stream.PairStream`. ``offload_whole_chained``
    runs them as chained round trips, step 5 of the bands-with-offload gate (``stream_trunk``). It needs
    ``offload_whole_trunk``. ``prefetch_depth`` is the number of bands that each pass loads ahead
    (``TrunkOps.prefetch_depth``), or ``copy`` a copy plan with a depth per stage (``TrunkOps.copy``). Either needs
    ``offload_whole_trunk`` too. ``msa_placement`` is where each MSA block's MSA lives during the block's pair updates
    (``stacks.host.msa_stack``): ``"pinned"`` keeps it in page-locked host memory, and needs ``offload_whole_trunk``.

    ``trimul_tiles`` runs the triangle multiplications of the trunk and of the confidence pairformer in the tile
    schedule (``TrunkOps.trimul_tiles``). It needs ``offload_whole_trunk`` without ``offload_whole_chained``, and a
    policy whose run holds the tiles: the Triton backend, as the PyTorch backend computes on the whole grid, the Triton
    contraction, and one band or bands of the slabs' ``TILE_SLAB_TOKENS`` rows. ``template_sum_in_host`` keeps the
    template module's sum in host memory (``TrunkOps.template_sum_in_host``), and needs ``offload_whole_trunk``.
    """
    if residual_pair_format is not None:
        if residual_pair_format not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(f"residual_pair_format must be one of {tuple(RESIDUAL_PAIR_FORMATS)}, "
                             f"got {residual_pair_format!r}")
        if policy.dtype != torch.bfloat16:
            raise ValueError(f"residual_pair_format requires BF16 policy, got {policy.dtype}")
        offload_whole_trunk = True
        offload_whole_template = True
        chained_flag = (not trimul_tiles) if offload_whole_chained is None else offload_whole_chained
    else:
        chained_flag = bool(offload_whole_chained)
    if chained_flag and not offload_whole_trunk:
        raise ValueError("offload_whole_chained chains the round trips of offload_whole_trunk, which is not set")
    if msa_placement != "device" and not offload_whole_trunk:
        raise ValueError(f"msa_placement {msa_placement!r} moves the MSA in the MSA stack of offload_whole_trunk, "
                         "which is not set")
    if trimul_tiles or template_trimul_tiles:
        if not offload_whole_trunk or chained_flag:
            raise ValueError("trimul_tiles runs the tile schedule on the pair streams of offload_whole_trunk with no "
                             "chained round trips: a chained round trip builds the next whole operand b on the device")
        if policy.backend not in ("triton", "cute"):
            raise ValueError(f"trimul_tiles needs the Triton or CuTe backend: the {policy.backend} backend computes "
                             "each triangle multiplication on the whole grid, so the run would keep no operand b in host "
                             "memory")
        if policy.trimul_contraction != "triton" or policy.trimul_band_rows not in (None, TILE_SLAB_TOKENS):
            raise ValueError(f"trimul_tiles needs the Triton contraction and one band or bands of {TILE_SLAB_TOKENS} "
                             f"rows, the slabs of the tile schedule, got the {policy.trimul_contraction} contraction "
                             f"and bands of {policy.trimul_band_rows} rows")
    if template_sum_in_host and not offload_whole_trunk:
        raise ValueError("template_sum_in_host keeps the sum of the streamed template module of offload_whole_trunk, "
                         "which is not set")
    staged = copy is not None and not copy.default
    if (prefetch_depth != DEFAULT_PREFETCH_DEPTH or staged) and not offload_whole_trunk:
        raise ValueError("prefetch_depth sets the band rings of offload_whole_trunk, which is not set")
    if offload_whole_trunk:
        from src.models.af3.stream_trunk import (
            stream_msa_stack,
            stream_pairformer_iteration,
            stream_pairformer_stack,
        )

        chained = chained_flag
        # the MSA stack takes a placement only off the device, so the stack of every other run stays as it was
        placed = {} if msa_placement == "device" else {"msa_placement": msa_placement}
        return TrunkOps(pairformer_stack=functools.partial(stream_pairformer_stack, policy=policy, chained=chained),
                        msa_stack=functools.partial(stream_msa_stack, policy=policy, chained=chained, **placed),
                        template_iteration=functools.partial(stream_pairformer_iteration, policy=policy,
                                                             chained=chained),
                        band_rows=policy.band_rows, keep_16bit_pair=True, offload_whole_template=True,
                        offload_whole_trunk=True, prefetch_depth=prefetch_depth, copy=copy, trimul_tiles=trimul_tiles,
                        template_trimul_tiles=template_trimul_tiles,
                        template_sum_in_host=template_sum_in_host, residual_pair_format=residual_pair_format,
                        residual_pair_backend=residual_pair_backend or policy.backend,
                        residual_read_only_hi_bypass=residual_read_only_hi_bypass,
                        residual_pair_hi_placement=residual_pair_hi_placement)
    return TrunkOps(pairformer_stack=functools.partial(fast_pairformer_stack, policy=policy, inplace=True),
                    msa_stack=functools.partial(fast_msa_stack, policy=policy, inplace=True),
                    template_iteration=functools.partial(fast_pairformer_iteration, policy=policy,
                                                         inplace=offload_whole_template),
                    band_rows=policy.band_rows, keep_16bit_pair=True, offload_whole_template=offload_whole_template)
