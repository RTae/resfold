"""The trunk blocks and stacks of ``stacks.gpu`` with the pair grid in host memory: steps 4 and 5 of the
bands-with-offload gate.

The blocks run on a :class:`~src.runtime.pair_stream.PairStream` instead of a pair grid on the GPU. The block
order, the weights, the bands and the order of the bands are those of ``stacks.gpu``, so every update adds the same
values into the same band. The single track, the MSA and the masks stay on the GPU as there, except an MSA that
waits in host memory (below). Two schedules move the grid:

- One round trip per operation (step 4). A read-only pass builds the operation's whole-grid tensor, then an
  update pass moves each band in, updates it and moves it back (``runtime/pair_stream.py``). A pairformer block
  makes 5 read-only passes and 5 update passes.
- Chained round trips (step 5, ``chained=True``). A band stays on the GPU after its update, and before it goes
  back the next operation's kernels build the band's share of the next whole-grid tensor
  (``pair_stream.WholeFromBands``). Incoming triangle multiplication's update of a band of columns builds that
  band's share of the starting-node attention bias. The starting-node attention's band of rows builds its share
  of the ending-node bias. The ending-node attention's band of columns runs the pair transition on the band,
  then builds its share of the single track's pair logits and of the next block's operand ``b``. An MSA block's
  outer product mean builds the MSA attention's logits. The read-only pass of incoming triangle multiplication
  stays: its operand comes from the grid after outgoing triangle multiplication, whose own operand is on the GPU
  until its last band, so building both at once would hold two operands. A pairformer block then makes 1
  read-only pass and 4 update passes. Each share is the in-place kernel on the band's token pairs, read at the
  same point of the block as the in-place read, so the values are those of step 4.

  An MSA block holds the MSA beside the pair operations, so in step 4 its stages sit above a pairformer block's and
  set the trunk's peak, unless the MSA waits in host memory (below). It chains the MSA logits into the outer product
  mean's pass, the ending-node bias into the starting-node attention's pass and the pair transition into the
  ending-node attention's pass, and makes 3 read-only passes and 5 update passes. Its outgoing operand keeps its
  read-only pass: built in the outer product mean's pass, it would stay on the GPU through the MSA attention and the
  MSA transition, which do not read it, and add 256 bytes per token pair to the attention's peak. The starting-node
  bias keeps its read-only pass too: built in incoming triangle multiplication's pass, it would add 8 bytes per
  token pair, and its key mask 1, to that operation's peak.

An MSA block in Boltz-2's order (``TrunkConventions.msa_block_order="opm_after_msa"``) runs the MSA attention
with its read-only pass of the pair logits, then the MSA transition, then the outer product mean of the updated
MSA as an update pass, then the pair updates. It runs one round trip per operation only.

``msa_stack(..., msa_placement="pinned")`` keeps each MSA block's MSA in page-locked host memory from the block's
last MSA read to the end of its pair updates, which read no MSA (:class:`~src.runtime.host_grid.HostWhole`). The MSA
goes out whole after the MSA transition, or after the outer product mean in Boltz-2's order. The host waits for the
copy, so the MSA's memory is free for the next allocation, outgoing triangle multiplication's operand. The MSA comes
back after the pair updates. A copy keeps every byte, so every value is that of ``"device"``, the default.

A stream with slabs (``PairStream.slabs``) runs each triangle multiplication in the tile schedule, with operand ``b``
in page-locked host memory (``pair_stream.triangle_multiplication``). It runs one round trip per operation only: a
chained round trip builds the next whole operand on the device. A stream without slabs runs every triangle
multiplication in its bands, as above.

``pairformer_stack`` serves a trunk pairformer and a confidence pairformer, ``msa_stack`` an MSA stack, and
``pairformer_iteration`` each pair-only template block.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from src.ops import msa as msa_ops
from src.ops import transition as transition_ops
from src.ops.weights import TransitionWeights, TriangleAttentionWeights, TriangleMultiplicationWeights
from src.runtime import pair_stream as stream_ops
from src.runtime.host_grid import HostWhole
from src.runtime.memory import working_copy
from src.runtime.policy import FastPolicy
from src.runtime.resfold import BandStream
from src.stacks import gpu
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

__all__ = ["MSA_PLACEMENTS", "msa_iteration", "msa_stack", "pair_transition", "pairformer_iteration",
           "pairformer_stack", "triangle_attention", "triangle_multiplication"]

# Where an MSA block's MSA lives during the block's pair updates (msa_stack): on the GPU, or in page-locked host
# memory. The pageable host memory of runtime.residency.PLACEMENTS has no copy here.
MSA_PLACEMENTS = ("device", "pinned")


def _check(stream: BandStream, policy: FastPolicy, chained: bool = False) -> None:
    if not isinstance(stream, BandStream):
        raise TypeError(f"the streamed stacks take a BandStream, the pair grid streamed in bands, not {type(stream)}")
    if stream.dtype != policy.dtype:
        raise ValueError(f"the pair grid in host memory is {stream.dtype}, the policy computes in {policy.dtype}")
    if chained and stream.slabs is not None:
        raise ValueError("a stream with slabs runs the tile schedule of triangle multiplication, which takes no "
                         "chained round trips: a chained round trip builds the next whole operand b on the device")


def pair_transition(w: TransitionWeights, stream: BandStream, policy: FastPolicy, conventions: TrunkConventions, *,
                    after_band=None):
    """``gpu.transition`` on the pair: the whole update."""
    stream_ops.transition(stream, w, backend=policy.backend, fast_variance=conventions.transition_fast_variance,
                          update_mask=None, band_rows=policy.transition_band_rows, after_band=after_band)


def triangle_attention(w: TriangleAttentionWeights, stream: BandStream, pair_mask, *, transpose: bool,
                       policy: FastPolicy, conventions: TrunkConventions, bias=None, after_band=None):
    """``gpu.triangle_attention`` with the pair in host memory."""
    stream_ops.triangle_attention(stream, pair_mask, w, transpose=transpose, band_rows=policy.band_rows,
                                  backend=policy.backend, bias=bias, after_band=after_band,
                                  cute_fp16=policy.triangle_attention_cute, **conventions.triangle_attention())


def triangle_multiplication(w: TriangleMultiplicationWeights, stream: BandStream, pair_mask, *, outgoing: bool,
                            policy: FastPolicy, conventions: TrunkConventions, operand=None, after_band=None):
    """``gpu.triangle_multiplication`` with the pair in host memory, in the tile schedule when the stream has slabs."""
    stream_ops.triangle_multiplication(stream, pair_mask, w, outgoing=outgoing, band_rows=policy.trimul_band_rows,
                                       contraction=policy.trimul_contraction, backend=policy.backend,
                                       fast_variance=conventions.triangle_multiplication_fast_variance,
                                       operand=operand, after_band=after_band, slabs=stream.slabs,
                                       tile_a_budget_gib=policy.trimul_tile_a_budget_gib)


def _pair_updates(w: PairUpdateWeights, stream: BandStream, pair_mask, policy: FastPolicy,
                  conventions: TrunkConventions) -> None:
    """The five pair updates of a block, in ``gpu.pair_updates``'s order, one round trip each."""
    triangle_multiplication(w.triangle_multiplication_outgoing, stream, pair_mask, outgoing=True, policy=policy,
                            conventions=conventions)
    triangle_multiplication(w.triangle_multiplication_incoming, stream, pair_mask, outgoing=False, policy=policy,
                            conventions=conventions)
    triangle_attention(w.triangle_attention_starting, stream, pair_mask, transpose=False, policy=policy,
                       conventions=conventions)
    triangle_attention(w.triangle_attention_ending, stream, pair_mask, transpose=True, policy=policy,
                       conventions=conventions)
    pair_transition(w.pair_transition, stream, policy, conventions)


def _operand_builder(w: PairUpdateWeights | None, stream: BandStream, pair_mask, policy: FastPolicy,
                     conventions: TrunkConventions):
    """The builder of outgoing triangle multiplication's operand of the block ``w``, or ``None``."""
    if w is None:
        return None
    return stream_ops.TriangleOperand(stream, w.triangle_multiplication_outgoing, pair_mask,
                                      contraction=policy.trimul_contraction, backend=policy.backend,
                                      fast_variance=conventions.triangle_multiplication_fast_variance)


def _pair_updates_chained(w: PairUpdateWeights, stream: BandStream, pair_mask, policy: FastPolicy,
                          conventions: TrunkConventions, *, operand, after_last,
                          chain_starting_bias: bool = True) -> None:
    """The five pair updates of a block as chained round trips (step 5): the passes of the module docstring.

    ``operand`` is outgoing triangle multiplication's operand, built by the pass before, or ``None`` for a
    read-only pass. The caller keeps no reference to it, so it is freed after its last band, before incoming
    triangle multiplication builds its own. ``chain_starting_bias=False`` builds the starting-node attention's
    bias in its own read-only pass, not in incoming triangle multiplication's pass. ``after_last`` sees each band
    after the pair transition, the block's last update. On the PyTorch backend the pair transition keeps its own
    pass: its in-place update computes on the whole grid.
    """
    backend = policy.backend
    attention = dict(
        backend=backend, cute_fp16=policy.triangle_attention_cute, **conventions.triangle_attention()
    )
    triangle_multiplication(w.triangle_multiplication_outgoing, stream, pair_mask, outgoing=True, policy=policy,
                            conventions=conventions, operand=operand)
    del operand
    bias1 = None
    if chain_starting_bias:
        bias1 = stream_ops.TriangleBias(stream, pair_mask, w.triangle_attention_starting, **attention)
    triangle_multiplication(w.triangle_multiplication_incoming, stream, pair_mask, outgoing=False, policy=policy,
                            conventions=conventions, after_band=stream_ops.feed(bias1))
    bias2 = stream_ops.TriangleBias(stream, pair_mask, w.triangle_attention_ending, **attention)
    triangle_attention(w.triangle_attention_starting, stream, pair_mask, transpose=False, policy=policy,
                       conventions=conventions, bias=None if bias1 is None else bias1.finish(),
                       after_band=bias2.add)
    del bias1
    transition_w = w.pair_transition
    if backend == "torch":
        triangle_attention(w.triangle_attention_ending, stream, pair_mask, transpose=True, policy=policy,
                           conventions=conventions, bias=bias2.finish())
        pair_transition(transition_w, stream, policy, conventions, after_band=after_last)
        return

    def transition_then(start, stop, band, axis):
        transition_ops.transition(band, transition_w, backend=backend,
                                  fast_variance=conventions.transition_fast_variance, update_mask=None,
                                  band_rows=policy.transition_band_rows)
        if after_last is not None:
            after_last(start, stop, band, axis)

    triangle_attention(w.triangle_attention_ending, stream, pair_mask, transpose=True, policy=policy,
                       conventions=conventions, bias=bias2.finish(), after_band=transition_then)


def _pairformer_iteration(w: PairformerBlockWeights, stream: BandStream, pair_mask, single_act, seq_mask,
                          policy: FastPolicy, conventions: TrunkConventions, extra_logit_bias=None):
    """``gpu.pairformer_iteration`` with the pair in host memory. The single track is updated in place."""
    _pair_updates(w.pair, stream, pair_mask, policy, conventions)
    if single_act is None:
        return None
    if policy.stream_pair_logits:
        stream_ops.pair_bias_attention(
            w.single_attention,
            single_act,
            seq_mask,
            stream,
            w.single_pair_logits,
            backend=policy.backend,
            logits_fast_variance=conventions.single_logits_fast_variance,
            attention_fast_variance=conventions.single_attention_fast_variance,
            mask_mode=conventions.single_attention_mask_mode,
            extra_logit_bias=extra_logit_bias,
        )
    else:
        pair_logits = stream_ops.pair_logits(stream, w.single_pair_logits, backend=policy.backend,
                                             fast_variance=conventions.single_logits_fast_variance,
                                             dtype=policy.single_track_dtype)
        gpu.add_extra_logit_bias(pair_logits, extra_logit_bias)
        gpu.single_attention(w.single_attention, single_act, seq_mask, pair_logits, policy, conventions)
        del pair_logits
    gpu.transition(w.single_transition, single_act, policy, conventions)
    return single_act


def _pairformer_iteration_chained(w: PairformerBlockWeights, stream: BandStream, pair_mask, single_act, seq_mask,
                                  policy: FastPolicy, conventions: TrunkConventions, *, operands: list,
                                  next_w: PairformerBlockWeights | None = None, extra_logit_bias=None):
    """:func:`_pairformer_iteration` as chained round trips. ``operands`` holds this block's operand, built by the
    pass before, or nothing. The block takes it out, so no frame keeps it past its last read. ``next_w`` is the
    next block, whose operand the last pass builds and appends to ``operands``. Returns the single track."""
    logits = None
    if single_act is not None and not policy.stream_pair_logits:
        logits = stream_ops.PairLogits(stream, w.single_pair_logits, backend=policy.backend,
                                       fast_variance=conventions.single_logits_fast_variance,
                                       dtype=policy.single_track_dtype)
    next_operand = _operand_builder(None if next_w is None else next_w.pair, stream, pair_mask, policy, conventions)
    _pair_updates_chained(w.pair, stream, pair_mask, policy, conventions,
                          operand=operands.pop() if operands else None,
                          after_last=stream_ops.feed(logits, next_operand))
    if single_act is not None:
        if logits is not None:
            pair_logits = gpu.add_extra_logit_bias(logits.finish(), extra_logit_bias)
            del logits
            gpu.single_attention(w.single_attention, single_act, seq_mask, pair_logits, policy, conventions)
            del pair_logits
        else:
            stream_ops.pair_bias_attention(
                w.single_attention,
                single_act,
                seq_mask,
                stream,
                w.single_pair_logits,
                backend=policy.backend,
                logits_fast_variance=conventions.single_logits_fast_variance,
                attention_fast_variance=conventions.single_attention_fast_variance,
                mask_mode=conventions.single_attention_mask_mode,
                extra_logit_bias=extra_logit_bias,
            )
        gpu.transition(w.single_transition, single_act, policy, conventions)
    if next_operand is not None:
        operands.append(next_operand.finish())
    return single_act


@torch.no_grad()
def pairformer_iteration(w: PairformerBlockWeights, stream: BandStream, pair_mask, single_act=None, seq_mask=None,
                         *, policy: FastPolicy, conventions: TrunkConventions, chained: bool = False,
                         extra_logit_bias=None):
    """One pairformer block with the pair in host memory, as ``gpu.pairformer_iteration`` computes it. The pair is
    updated in its grid. Returns the stream, or ``(stream, single)`` with a single track, which is copied first.
    ``chained`` runs the chained round trips of the module docstring within the block. ``extra_logit_bias`` is
    that of ``gpu.pairformer_iteration``."""
    _check(stream, policy, chained)
    if single_act is not None and seq_mask is None:
        raise ValueError("the single track needs seq_mask")
    gpu.check_extra_logit_bias(single_act, extra_logit_bias)
    if single_act is not None:
        single_act = working_copy(single_act, policy.single_track_dtype, inplace=False)
    if chained:
        single_act = _pairformer_iteration_chained(w, stream, pair_mask, single_act, seq_mask, policy, conventions,
                                                   operands=[], extra_logit_bias=extra_logit_bias)
    else:
        single_act = _pairformer_iteration(w, stream, pair_mask, single_act, seq_mask, policy, conventions,
                                           extra_logit_bias)
    return stream if single_act is None else (stream, single_act)


@torch.no_grad()
def pairformer_stack(blocks: Sequence[PairformerBlockWeights], stream: BandStream, single, pair_mask, seq_mask, *,
                     policy: FastPolicy, conventions: TrunkConventions, chained: bool = False,
                     extra_logit_bias=None):
    """``gpu.pairformer_stack`` with the pair in host memory. Returns ``(stream, single)``.

    ``chained`` runs the chained round trips of the module docstring. Each block's last pass also builds the next
    block's operand, so only the first block runs the read-only pass of outgoing triangle multiplication. Every
    block takes the ``extra_logit_bias`` of ``gpu.pairformer_iteration``."""
    _check(stream, policy, chained)
    single = working_copy(single, policy.single_track_dtype, inplace=False)
    operands = []  # the next block's operand, built by the last pass of the block before
    for k, w in enumerate(blocks):
        if not chained:
            single = _pairformer_iteration(w, stream, pair_mask, single, seq_mask, policy, conventions,
                                           extra_logit_bias)
            continue
        next_w = blocks[k + 1] if k + 1 < len(blocks) else None
        single = _pairformer_iteration_chained(w, stream, pair_mask, single, seq_mask, policy, conventions,
                                               operands=operands, next_w=next_w, extra_logit_bias=extra_logit_bias)
    return stream, single


def _msa_iteration(w: MSABlockWeights, held: list, stream: BandStream, msa_mask, pair_mask, policy: FastPolicy,
                   conventions: TrunkConventions, chained: bool, skip_msa_update: bool, host: HostWhole | None = None):
    """:func:`msa_iteration` on the MSA in ``held``. It takes the MSA out, so no frame keeps the block's input past
    the MSA update: only the new MSA lives during the pair updates. With ``host`` the new MSA waits there during the
    pair updates, so no MSA lives on the GPU then. Returns the new MSA."""
    gpu.check_msa_block_order(conventions, skip_msa_update)
    opm_first = conventions.msa_block_order == "opm_first"
    if chained and not opm_first:
        raise NotImplementedError("the chained round trips of an MSA block need msa_block_order='opm_first', got "
                                  f"{conventions.msa_block_order!r}: run that MSA stack with chained=False")
    msa_act = working_copy(held.pop(), policy.dtype, inplace=True)
    fast_variance = conventions.msa_attention_fast_variance
    opm = dict(band_rows=policy.band_rows, fast_variance=conventions.outer_product_mean_fast_variance,
               normalization=conventions.outer_product_mean_normalization)
    logits = None
    if chained and not skip_msa_update and not policy.stream_pair_logits:
        logits = stream_ops.PairLogits(stream, w.msa_attention.pair_logits, backend=policy.backend,
                                       fast_variance=fast_variance)
    if opm_first:
        stream_ops.outer_product_mean(msa_act, msa_mask, stream, w.outer_product_mean,
                                      after_band=stream_ops.feed(logits), **opm)
    if not skip_msa_update:
        pair_mask_arg = conventions.msa_pair_mask(pair_mask)
        chunk = msa_ops.resolve_seq_chunk(msa_act.shape[0], msa_act.shape[1])
        chunked = chunk < msa_act.shape[0]
        if logits is not None:
            res = msa_ops.msa_attention(msa_act, msa_mask, None, w.msa_attention, backend=policy.backend,
                                        fast_variance=fast_variance, mask_mode=conventions.msa_mask_mode,
                                        pair_logits=logits.finish(), pair_mask=pair_mask_arg, inplace=chunked)
        else:
            res = stream_ops.msa_attention(msa_act, msa_mask, stream, w.msa_attention, backend=policy.backend,
                                           fast_variance=fast_variance, mask_mode=conventions.msa_mask_mode,
                                           pair_mask=pair_mask_arg, stream_logits=policy.stream_pair_logits,
                                           inplace=chunked)
        del logits
        if chunked:
            msa_act = res
        else:
            msa_act = (msa_act + res).contiguous()
        del res
        msa_band = chunk if (chunked and not conventions.msa_transition_masked and policy.transition_band_rows is None) else None
        gpu.transition(w.msa_transition, msa_act, policy, conventions,
                       update_mask=msa_mask if conventions.msa_transition_masked else None,
                       band_rows=msa_band)
    if not opm_first:
        stream_ops.outer_product_mean(msa_act, msa_mask, stream, w.outer_product_mean, **opm)
    if host is not None:   # the block's last MSA read is done, and the pair updates read no MSA
        device = msa_act.device
        host.store(msa_act)
        del msa_act
    if chained:
        _pair_updates_chained(w.pair, stream, pair_mask, policy, conventions, operand=None, after_last=None,
                              chain_starting_bias=False)
    else:
        _pair_updates(w.pair, stream, pair_mask, policy, conventions)
    if host is not None:
        msa_act = host.load(device)
    return msa_act


@torch.no_grad()
def msa_iteration(w: MSABlockWeights, msa_act, stream: BandStream, msa_mask, pair_mask, *, policy: FastPolicy,
                  conventions: TrunkConventions, chained: bool = False, skip_msa_update: bool = False):
    """One MSA block with the pair in host memory, as ``gpu.msa_iteration`` computes it. Returns the new MSA. The
    pair is updated in its grid.

    ``chained`` runs the chained round trips of the module docstring: the outer product mean's pass builds the
    MSA attention's logits. Outgoing triangle multiplication's operand and the starting-node bias keep their
    read-only passes, so neither shares the GPU with the MSA attention or with a triangle multiplication.
    ``skip_msa_update`` is that of ``gpu.msa_iteration``. ``conventions.msa_block_order`` places the outer product
    mean, as there. Boltz-2's order, ``"opm_after_msa"``, runs without ``chained`` only."""
    _check(stream, policy, chained)
    msa_act = working_copy(msa_act, policy.dtype, inplace=False)
    return _msa_iteration(w, [msa_act], stream, msa_mask, pair_mask, policy, conventions, chained, skip_msa_update)


@torch.no_grad()
def msa_stack(blocks: Sequence[MSABlockWeights], msa, stream: BandStream, msa_mask, pair_mask, *,
              policy: FastPolicy, conventions: TrunkConventions, chained: bool = False,
              msa_placement: str = "device"):
    """``gpu.msa_stack`` with the pair in host memory. Returns ``(msa, stream)``. ``chained`` is that of
    :func:`msa_iteration`. ``msa`` is the MSA or the list of ``gpu.msa_holder``, as there.

    ``msa_placement`` is one of :data:`MSA_PLACEMENTS`, where each block's MSA lives during the block's pair updates.
    ``"pinned"`` page-locks one host tensor of the MSA's size before the first block and closes it after the last,
    also when an error unwinds the stack. Raises ``NotImplementedError`` for another placement."""
    _check(stream, policy, chained)
    if msa_placement not in MSA_PLACEMENTS:
        raise NotImplementedError(f"the MSA lives on the device or in pinned host memory during the pair updates "
                                  f"(one of {', '.join(MSA_PLACEMENTS)}), not {msa_placement!r}")
    owned = isinstance(msa, list)
    held = gpu.msa_holder(msa)
    if not owned:
        held = [working_copy(held.pop(), policy.dtype, inplace=False)]
    # No name of this frame holds the MSA: held[0] only gives the host tensor its shape.
    host = HostWhole(held[0].shape, policy.dtype) if msa_placement == "pinned" else None
    try:
        for k, w in enumerate(blocks):
            skip = conventions.skip_last_msa_update and k == len(blocks) - 1
            held.append(_msa_iteration(w, held, stream, msa_mask, pair_mask, policy, conventions, chained, skip,
                                       host))
    finally:
        if host is not None:
            host.close()
    return held.pop(), stream
