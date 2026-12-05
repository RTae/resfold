"""The trunk blocks and stacks on a pair grid on the GPU, fused, with every update added in place.

Each function calls one shared operation, or runs a block of them in a fixed order, with the conventions of a
:class:`~src.stacks.conventions.TrunkConventions` and the execution of a ``FastPolicy`` (``runtime.policy``): the
backend, the dtype, the row bands and the triangle contraction. The orders are AF3's (``modules.py:422-633`` at
c0f97ed), which OpenFold3 v0.5.0 shares (``base_blocks.py:413-467``, ``pairformer.py:177-215`` and
``msa_module.py:167-277``):

* a pairformer block: outgoing and incoming triangle multiplication, starting-node and ending-node triangle
  attention and the pair transition, then the single track's attention with the pair logits and its transition;
* an MSA block: the outer product mean, the MSA attention and the MSA transition, then the same pair updates.
  Boltz-2's block runs the outer product mean after the MSA transition (``TrunkConventions.msa_block_order``).

A band's update depends only on that band of the grid, and the shared pair bias is computed before the first
band, so the in-place order is exact. Besides the pair grid, the only channel-wide ``[N, N, C]`` tensors are the
triangle operands and the contraction result, and with ``trimul_band_rows`` only one operand. Blocks also build
per-head ``[H, N, N]`` tensors for the whole grid: the triangle attention pair bias, the single attention's pair
logits in a pairformer block, and in an MSA block the MSA attention's logits with two copies.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from src.ops import attention as attention_ops
from src.ops import msa as msa_ops
from src.ops import transition as transition_ops
from src.ops import triangle as triangle_ops
from src.ops.weights import (
    MSAAttentionWeights,
    OuterProductMeanWeights,
    PairBiasAttentionWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from src.runtime.memory import working_copy
from src.runtime.policy import FastPolicy
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

__all__ = ["add_extra_logit_bias", "check_extra_logit_bias", "check_msa_block_order", "msa_attention", "msa_holder", "msa_iteration", "msa_stack", "outer_product_mean", "pair_updates",
           "pairformer_iteration", "pairformer_stack", "single_attention", "transition", "triangle_attention",
           "triangle_multiplication"]


def transition(w: TransitionWeights, act, policy: FastPolicy, conventions: TrunkConventions, *, update_mask=None,
               band_rows: int | None = None):
    """``act += Transition(act)`` through the fused kernel, in bands of ``policy.transition_band_rows`` rows.
    ``update_mask`` is that of ``ops.transition``."""
    rows = policy.transition_band_rows if band_rows is None else band_rows
    return transition_ops.transition(act, w, backend=policy.backend,
                                     fast_variance=conventions.transition_fast_variance, update_mask=update_mask,
                                     band_rows=rows)


def triangle_attention(w: TriangleAttentionWeights, act, pair_mask, *, transpose: bool, policy: FastPolicy,
                       conventions: TrunkConventions):
    """``act += TriangleAttention(act)``, in bands of rows, or of columns when ``transpose``."""
    return triangle_ops.triangle_attention(act, pair_mask, w, transpose=transpose, band_rows=policy.band_rows,
                                           backend=policy.backend, cute_fp16=policy.triangle_attention_cute,
                                           **conventions.triangle_attention())


def triangle_multiplication(w: TriangleMultiplicationWeights, act, pair_mask, *, outgoing: bool, policy: FastPolicy,
                            conventions: TrunkConventions):
    """``act += TriangleMultiplication(act)``, outgoing or incoming."""
    return triangle_ops.triangle_multiplication(act, pair_mask, w, outgoing=outgoing,
                                                band_rows=policy.trimul_band_rows,
                                                contraction=policy.trimul_contraction, backend=policy.backend,
                                                fast_variance=conventions.triangle_multiplication_fast_variance)


def single_attention(w: PairBiasAttentionWeights, single, seq_mask, pair_logits, policy: FastPolicy,
                     conventions: TrunkConventions):
    """``single += self_attention(single)`` without conditioning, with the pair logits ``[H, N, N]``."""
    return attention_ops.pair_bias_attention(single, seq_mask, pair_logits, w, backend=policy.backend,
                                             fast_variance=conventions.single_attention_fast_variance,
                                             mask_mode=conventions.single_attention_mask_mode)


def outer_product_mean(w: OuterProductMeanWeights, msa_act, msa_mask, pair_act, policy: FastPolicy,
                       conventions: TrunkConventions):
    """``pair_act += OuterProductMean(msa_act)``, in bands of rows."""
    return msa_ops.outer_product_mean(msa_act, msa_mask, pair_act, w, band_rows=policy.band_rows,
                                      fast_variance=conventions.outer_product_mean_fast_variance,
                                      normalization=conventions.outer_product_mean_normalization)


def msa_attention(w: MSAAttentionWeights, msa_act, msa_mask, pair_act, pair_mask, policy: FastPolicy,
                  conventions: TrunkConventions, *, inplace: bool = False):
    """The update of the MSA attention, the pair logits from the fused LayerNorm projection."""
    pair_mask_arg = conventions.msa_pair_mask(pair_mask)
    if policy.stream_pair_logits:
        attn = msa_ops.MSAAttentionBands(
            msa_act,
            msa_mask,
            pair_mask_arg,
            w,
            fast_variance=conventions.msa_attention_fast_variance,
            mask_mode=conventions.msa_mask_mode,
        )
        n = pair_act.shape[0]
        for start in range(0, n, policy.band_rows):
            stop = min(start + policy.band_rows, n)
            logits_band = attention_ops.project_pair_logits(
                pair_act[start:stop],
                w.pair_logits,
                backend=policy.backend,
                fast_variance=conventions.msa_attention_fast_variance,
            )
            attn.add(start, stop, logits_band)
            del logits_band
        out = attn.finish()
        if inplace:
            msa_act.add_(out)
            del out
            return msa_act
        return out
    return msa_ops.msa_attention(msa_act, msa_mask, pair_act, w, backend=policy.backend,
                                 fast_variance=conventions.msa_attention_fast_variance,
                                 mask_mode=conventions.msa_mask_mode, pair_mask=pair_mask_arg, inplace=inplace)


def pair_updates(w: PairUpdateWeights, act, pair_mask, policy: FastPolicy, conventions: TrunkConventions) -> None:
    """The five pair updates of a block, in place, in their order."""
    triangle_multiplication(w.triangle_multiplication_outgoing, act, pair_mask, outgoing=True, policy=policy,
                            conventions=conventions)
    triangle_multiplication(w.triangle_multiplication_incoming, act, pair_mask, outgoing=False, policy=policy,
                            conventions=conventions)
    triangle_attention(w.triangle_attention_starting, act, pair_mask, transpose=False, policy=policy,
                       conventions=conventions)
    triangle_attention(w.triangle_attention_ending, act, pair_mask, transpose=True, policy=policy,
                       conventions=conventions)
    transition(w.pair_transition, act, policy, conventions)


def _single_pair_logits(w: PairformerBlockWeights, act, policy: FastPolicy, conventions: TrunkConventions):
    """The single attention's pair logits ``[H, N, N]`` in the single track's dtype. A pair in another dtype is
    upcast one band of ``policy.band_rows`` rows at a time (``FastPolicy.single_dtype``)."""
    dtype = policy.single_track_dtype
    fast_variance = conventions.single_logits_fast_variance
    if act.dtype == dtype:
        return attention_ops.project_pair_logits(act, w.single_pair_logits, backend=policy.backend,
                                                 fast_variance=fast_variance)
    n = act.shape[0]
    logits = torch.empty((w.single_pair_logits.projection.shape[1], n, act.shape[1]), device=act.device, dtype=dtype)
    for r0 in range(0, n, policy.band_rows):
        rows = slice(r0, r0 + policy.band_rows)
        attention_ops.project_pair_logits(act[rows].to(dtype), w.single_pair_logits, backend=policy.backend,
                                          fast_variance=fast_variance, out=logits[:, rows])
    return logits


def add_extra_logit_bias(pair_logits, extra_logit_bias):
    """Add the head-shared ``extra_logit_bias`` ``[N, N]`` into the single attention's ``pair_logits``
    ``[H, N, N]`` in place, unless it is ``None``."""
    if extra_logit_bias is None:
        return pair_logits
    if tuple(extra_logit_bias.shape) != tuple(pair_logits.shape[1:]):
        raise ValueError(f"extra_logit_bias must be {tuple(pair_logits.shape[1:])}, the token pairs of the "
                         f"logits, got {tuple(extra_logit_bias.shape)}")
    return pair_logits.add_(extra_logit_bias.to(pair_logits.dtype))


def check_extra_logit_bias(single_act, extra_logit_bias) -> None:
    """Refuse an ``extra_logit_bias`` without a single track: only the single attention reads it."""
    if extra_logit_bias is not None and single_act is None:
        raise ValueError("extra_logit_bias biases the single attention and needs a single track")


def _pairformer_iteration(w: PairformerBlockWeights, act, pair_mask, single_act, seq_mask, policy: FastPolicy,
                          conventions: TrunkConventions, extra_logit_bias=None):
    """One block on working copies: every update is added in place."""
    pair_updates(w.pair, act, pair_mask, policy, conventions)
    if single_act is None:
        return act
    if policy.stream_pair_logits:
        attn = attention_ops.PairBiasAttentionBands(
            single_act,
            seq_mask,
            w.single_attention,
            backend=policy.backend,
            fast_variance=conventions.single_attention_fast_variance,
            mask_mode=conventions.single_attention_mask_mode,
        )
        n = act.shape[0]
        dtype = policy.single_track_dtype
        for start in range(0, n, policy.band_rows):
            stop = min(start + policy.band_rows, n)
            band_in = act[start:stop] if act.dtype == dtype else act[start:stop].to(dtype)
            logits_band = attention_ops.project_pair_logits(
                band_in,
                w.single_pair_logits,
                backend=policy.backend,
                fast_variance=conventions.single_logits_fast_variance,
            )
            if extra_logit_bias is not None:
                logits_band = logits_band + extra_logit_bias[start:stop].to(logits_band.dtype)
            attn.add(start, stop, logits_band)
            del logits_band
        attn.finish()
    else:
        pair_logits = add_extra_logit_bias(_single_pair_logits(w, act, policy, conventions), extra_logit_bias)
        single_attention(w.single_attention, single_act, seq_mask, pair_logits, policy, conventions)
        del pair_logits
    transition(w.single_transition, single_act, policy, conventions)
    return act, single_act


@torch.no_grad()
def pairformer_iteration(w: PairformerBlockWeights, act, pair_mask, single_act=None, seq_mask=None, *,
                         policy: FastPolicy, conventions: TrunkConventions, inplace: bool = False,
                         extra_logit_bias=None):
    """One pairformer block on the fused kernels. Returns ``act``, or ``(act, single)`` with a single track.

    The inputs are not modified, except that ``inplace`` updates ``act`` itself when it is contiguous in the
    policy's dtype, for a caller that does not read it again. The single track is always copied, into
    ``policy.single_track_dtype``. ``extra_logit_bias`` ``[N, N]``, OpenDDE's refiner bias, joins the single
    attention's pair logits of every head. ``None`` adds nothing.
    """
    if single_act is not None and seq_mask is None:
        raise ValueError("the single track needs seq_mask")
    check_extra_logit_bias(single_act, extra_logit_bias)
    act = working_copy(act, policy.dtype, inplace=inplace)
    if single_act is not None:
        single_act = working_copy(single_act, policy.single_track_dtype, inplace=False)
    return _pairformer_iteration(w, act, pair_mask, single_act, seq_mask, policy, conventions, extra_logit_bias)


def check_msa_block_order(conventions: TrunkConventions, skip_msa_update: bool) -> None:
    """Refuse an MSA block order that is not implemented, and the skip of the MSA update in Boltz-2's order, whose
    outer product mean reads the updated MSA."""
    order = conventions.msa_block_order
    if order not in ("opm_first", "opm_after_msa"):
        raise NotImplementedError(f"the msa_block_order is AF3's ('opm_first') or Boltz-2's ('opm_after_msa'), "
                                  f"got {order!r}")
    if skip_msa_update and order == "opm_after_msa":
        raise NotImplementedError("msa_block_order='opm_after_msa' feeds the outer product mean with the updated MSA, "
                                  "so no block may skip its MSA update")


def msa_holder(msa) -> list:
    """The MSA of an MSA stack in a one-item list, which the stack empties. ``msa`` is the MSA, or such a list that
    the caller hands over. Each ``torch.no_grad`` wrapper keeps its arguments until its call returns, so only an MSA
    that the stack takes out of a list can go before the stack returns."""
    if not isinstance(msa, list):
        return [msa]
    if len(msa) != 1:
        raise ValueError(f"an MSA holder holds one MSA, got {len(msa)} items")
    return msa


def _msa_transition_band_rows(msa_act, policy: FastPolicy, conventions: TrunkConventions) -> int | None:
    """Chunk unmasked MSA transition along S when S * N exceeds the MSA chunk budget."""
    if conventions.msa_transition_masked or policy.transition_band_rows is not None:
        return None
    s, n = msa_act.shape[:2]
    chunk = msa_ops.resolve_seq_chunk(s, n)
    return chunk if chunk < s else None


def _msa_iteration(w: MSABlockWeights, held: list, pair_act, msa_mask, pair_mask, policy: FastPolicy,
                   conventions: TrunkConventions, skip_msa_update: bool):
    """:func:`msa_iteration` on the working pair, which it updates in place. It takes the MSA out of ``held``, so no
    frame keeps the block's input past the MSA update: only the new MSA lives during the pair updates. Returns the
    new MSA."""
    check_msa_block_order(conventions, skip_msa_update)
    opm_first = conventions.msa_block_order == "opm_first"
    msa_act = working_copy(held.pop(), policy.dtype, inplace=True)
    if opm_first:
        outer_product_mean(w.outer_product_mean, msa_act, msa_mask, pair_act, policy, conventions)
    if not skip_msa_update:
        chunk = msa_ops.resolve_seq_chunk(msa_act.shape[0], msa_act.shape[1])
        if chunk < msa_act.shape[0]:
            msa_act = msa_attention(w.msa_attention, msa_act, msa_mask, pair_act, pair_mask, policy, conventions,
                                    inplace=True)
        else:
            update = msa_attention(w.msa_attention, msa_act, msa_mask, pair_act, pair_mask, policy, conventions)
            msa_act = (msa_act + update).contiguous()
            del update
        transition(w.msa_transition, msa_act, policy, conventions,
                   update_mask=msa_mask if conventions.msa_transition_masked else None,
                   band_rows=_msa_transition_band_rows(msa_act, policy, conventions))
    if not opm_first:
        outer_product_mean(w.outer_product_mean, msa_act, msa_mask, pair_act, policy, conventions)
    pair_updates(w.pair, pair_act, pair_mask, policy, conventions)
    return msa_act


@torch.no_grad()
def msa_iteration(w: MSABlockWeights, msa_act, pair_act, msa_mask, pair_mask, *, policy: FastPolicy,
                  conventions: TrunkConventions, inplace: bool = False, skip_msa_update: bool = False):
    """One MSA block on the fused kernels. Returns ``(msa, pair)``. The inputs are not modified, except that
    ``inplace`` updates ``pair_act`` itself when it is contiguous in the policy's dtype.

    The outer product mean runs in bands of rows. The MSA attention takes its pair logits from the fused LayerNorm
    projection and otherwise runs the reference code. ``skip_msa_update`` runs neither the MSA attention nor the
    MSA transition, and the MSA comes back unchanged. ``conventions.msa_block_order`` places the outer product mean.
    """
    pair_act = working_copy(pair_act, policy.dtype, inplace=inplace)
    msa_act = working_copy(msa_act, policy.dtype, inplace=False)
    msa_act = _msa_iteration(w, [msa_act], pair_act, msa_mask, pair_mask, policy, conventions, skip_msa_update)
    return msa_act, pair_act


@torch.no_grad()
def pairformer_stack(blocks: Sequence[PairformerBlockWeights], pair, single, pair_mask, seq_mask, *,
                     policy: FastPolicy, conventions: TrunkConventions, inplace: bool = False,
                     extra_logit_bias=None):
    """A pairformer stack with a single track on the fused kernels. Returns ``(pair, single)``.

    The inputs are copied once. The blocks then update the copies in place. ``inplace`` updates ``pair`` itself
    when it is contiguous in the policy's dtype, for a caller that does not read it again. Every block takes the
    ``extra_logit_bias`` of :func:`pairformer_iteration`.
    """
    pair = working_copy(pair, policy.dtype, inplace=inplace)
    single = working_copy(single, policy.single_track_dtype, inplace=False)
    for w in blocks:
        pair, single = _pairformer_iteration(w, pair, pair_mask, single, seq_mask, policy, conventions,
                                             extra_logit_bias)
    return pair, single


@torch.no_grad()
def msa_stack(blocks: Sequence[MSABlockWeights], msa, pair, msa_mask, pair_mask, *, policy: FastPolicy,
              conventions: TrunkConventions, inplace: bool = False):
    """An MSA stack on the fused kernels. Returns ``(msa, pair)``.

    The pair is copied once and the blocks update the copy in place. ``inplace`` updates ``pair`` itself when it
    is contiguous in the policy's dtype, for a caller that does not read it again. With
    ``conventions.skip_last_msa_update`` the last block skips its MSA update. ``msa`` is the MSA or the list of
    :func:`msa_holder`. Each block takes its input out of the list, so only the new MSA lives during its pair updates.
    """
    pair = working_copy(pair, policy.dtype, inplace=inplace)
    owned = isinstance(msa, list)
    held = msa_holder(msa)
    if not owned:
        held = [working_copy(held.pop(), policy.dtype, inplace=False)]
    for k, w in enumerate(blocks):
        skip = conventions.skip_last_msa_update and k == len(blocks) - 1
        held.append(_msa_iteration(w, held, pair, msa_mask, pair_mask, policy, conventions, skip))
    return held.pop(), pair
