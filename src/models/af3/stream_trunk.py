"""AF3's fused trunk with the pair grid in host memory: steps 4 and 5 of the bands-with-offload gate.

The blocks of ``stacks.host`` run on a :class:`~src.runtime.pair_stream.PairStream` instead of a pair grid on the
GPU, with the weights and the conventions of ``fast_trunk`` (``AF3_TRUNK_CONVENTIONS``). ``stacks/host.py`` holds the
schedules that move the grid: one round trip per operation (step 4), or chained round trips (step 5,
``chained=True``). The scope names and the weights are those of ``fast_trunk``, so every update adds the same values
into the same band.

``stream_pairformer_stack`` serves the trunk pairformer and the confidence pairformer, ``stream_msa_stack`` the
MSA stack, and ``stream_pairformer_iteration`` the pair-only template layers. ``fast_trunk.fast_trunk_ops`` with
``offload_whole_trunk`` hands them to the model.
"""

from __future__ import annotations

import torch

from src.models.af3 import bind
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, msa_block, pairformer_block
from src.models.af3.trunk import MSA_STACK_SCOPE, TRUNK_PAIRFORMER_SCOPE, _layers
from src.models.af3.weights import OfficialParams, ParamScope
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.stacks import host

__all__ = ["stream_evoformer_iteration", "stream_msa_stack", "stream_pairformer_iteration",
           "stream_pairformer_stack"]


def _pair_transition(p: ParamScope, stream: PairStream, policy: FastPolicy, *, after_band=None):
    """``fast_trunk._transition`` on the pair (``modules.py:50-93``)."""
    host.pair_transition(bind.transition(p), stream, policy, AF3_TRUNK_CONVENTIONS, after_band=after_band)


def _grid_self_attention(p: ParamScope, stream: PairStream, pair_mask, *, transpose: bool, policy: FastPolicy,
                         bias=None, after_band=None):
    """``fast_trunk._grid_self_attention`` (``modules.py:140-251``) with AF3's conventions."""
    host.triangle_attention(bind.triangle_attention(p), stream, pair_mask, transpose=transpose, policy=policy,
                            conventions=AF3_TRUNK_CONVENTIONS, bias=bias, after_band=after_band)


def _triangle_multiplication(p: ParamScope, stream: PairStream, pair_mask, *, outgoing: bool, policy: FastPolicy,
                             operand=None, after_band=None):
    """``fast_trunk._triangle_multiplication`` (``modules.py:254-340``)."""
    host.triangle_multiplication(bind.triangle_multiplication(p), stream, pair_mask, outgoing=outgoing,
                                 policy=policy, conventions=AF3_TRUNK_CONVENTIONS, operand=operand,
                                 after_band=after_band)


@torch.no_grad()
def stream_pairformer_iteration(p: ParamScope, stream: PairStream, pair_mask, single_act=None, seq_mask=None, *,
                                policy: FastPolicy = FastPolicy(), chained: bool = False):
    """``PairFormerIteration`` (``modules.py:422-539``) with the pair in host memory, as
    ``fast_trunk.fast_pairformer_iteration`` computes it (``stacks.host.pairformer_iteration``). Returns the stream,
    or ``(stream, single)`` with a single track."""
    return host.pairformer_iteration(pairformer_block(p, single=single_act is not None), stream, pair_mask,
                                     single_act, seq_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
                                     chained=chained)


@torch.no_grad()
def stream_pairformer_stack(params: OfficialParams, stream: PairStream, single, pair_mask, seq_mask, *,
                            scope: str = TRUNK_PAIRFORMER_SCOPE, num_layers: int | None = None,
                            policy: FastPolicy = FastPolicy(), chained: bool = False):
    """``fast_trunk.fast_pairformer_stack`` with the pair in host memory (``stacks.host.pairformer_stack``).
    Returns ``(stream, single)``."""
    blocks = [pairformer_block(ParamScope(params, scope, layer), single=True)
              for layer in _layers(params, scope, num_layers)]
    return host.pairformer_stack(blocks, stream, single, pair_mask, seq_mask, policy=policy,
                                 conventions=AF3_TRUNK_CONVENTIONS, chained=chained)


@torch.no_grad()
def stream_evoformer_iteration(p: ParamScope, msa_act, stream: PairStream, msa_mask, pair_mask, *,
                               policy: FastPolicy = FastPolicy(), chained: bool = False):
    """``EvoformerIteration`` (``modules.py:542-633``) with the pair in host memory, as
    ``fast_trunk.fast_evoformer_iteration`` computes it (``stacks.host.msa_iteration``). Returns the new MSA."""
    return host.msa_iteration(msa_block(p), msa_act, stream, msa_mask, pair_mask, policy=policy,
                              conventions=AF3_TRUNK_CONVENTIONS, chained=chained)


@torch.no_grad()
def stream_msa_stack(params: OfficialParams, msa, stream: PairStream, msa_mask, pair_mask, *,
                     scope: str = MSA_STACK_SCOPE, num_layers: int | None = None, policy: FastPolicy = FastPolicy(),
                     chained: bool = False, msa_placement: str = "device"):
    """``fast_trunk.fast_msa_stack`` with the pair in host memory (``stacks.host.msa_stack``). Returns
    ``(msa, stream)``. ``msa`` is the MSA or the list of ``stacks.gpu.msa_holder``, which the stack empties.
    ``msa_placement`` is where each block's MSA lives during the block's pair updates, as there."""
    blocks = [msa_block(ParamScope(params, scope, layer)) for layer in _layers(params, scope, num_layers)]
    return host.msa_stack(blocks, msa, stream, msa_mask, pair_mask, policy=policy, conventions=AF3_TRUNK_CONVENTIONS,
                          chained=chained, msa_placement=msa_placement)
