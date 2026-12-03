"""Trunk modules of official AlphaFold 3: pair and MSA operations and the stacks built from them.

Ports of ``alphafold3/model/network/modules.py:50-633`` at revision c0f97ed (Apache 2.0), with the
stack wiring of ``network/evoformer.py:232-340`` and ``network/confidence_head.py:144-162``. Each
function takes the ``ParamScope`` of its official module and mirrors the Haiku code line by line.
Parameter names and layouts are the stored ones.

These are the float32 reference path. They follow the dtype of their inputs, and they apply the
official casts only where the official code applies them. They build no autograd graph.

Official chunking does not change results, so the reference path computes each module in one
piece. ``GridSelfAttention`` runs its rows through ``inference_subbatch`` with the shard size of
``pair_attention_chunk_size`` (``modules.py:232-246``). The pair transition runs through
``sharded_apply`` with ``pair_transition_shard_spec`` (``modules.py:504-511``). The outer product
mean runs its output rows in chunks of 128 (``modules.py:408-415``). Every one of these splits a
free row axis, so no reduction changes order.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import torch

from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.primitives import attention, gated_linear_unit, layer_norm, linear
from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.models.af3.blocks import self_attention
from src.models.af3.weights import OfficialParams, ParamScope
from src.ops.constants import OUTER_PRODUCT_MEAN_EPS
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.legacy.residency import CopyPlan
from src.stacks.gpu import msa_holder

__all__ = [
    "CONFIDENCE_PAIRFORMER_SCOPE", "MSA_STACK_SCOPE", "REFERENCE_TRUNK_OPS", "TEMPLATE_SLOTS", "TRUNK_PAIRFORMER_SCOPE",
    "TrunkOps",
    "confidence_pairformer_stack",
    "evoformer_iteration", "grid_self_attention", "msa_attention", "msa_stack", "outer_product_mean",
    "pairformer_iteration", "pairformer_stack", "stack_depth", "transition_block", "triangle_multiplication",
]

TRUNK_PAIRFORMER_SCOPE = "diffuser/evoformer/__layer_stack_no_per_layer_1/trunk_pairformer"
MSA_STACK_SCOPE = "diffuser/evoformer/__layer_stack_no_per_layer/msa_stack"
CONFIDENCE_PAIRFORMER_SCOPE = "diffuser/confidence_head/__layer_stack_no_per_layer/confidence_pairformer"
# TrunkOps.template_slots: embed every template slot, the reference, or each run of equal slots once.
TEMPLATE_SLOTS = ("each", "once")

OUTGOING = "ikc,jkc->ijc"
INCOMING = "kjc,kic->ijc"
# modules.py:280-283: the channel-first einsum that runs for each configured equation.
_CHANNEL_FIRST = {OUTGOING: "cik,cjk->cij", INCOMING: "ckj,cki->cij"}
# The smallest head width of GridSelfAttention, which Triton's attention needs (modules.py:169).
MIN_HEAD_WIDTH = 16


def _ln(p: ParamScope, sub: str, x):
    """``hm.LayerNorm`` with its defaults: scale, offset, fast variance, 16-bit upcast."""
    return layer_norm(x, p.get(sub, "scale"), p.get(sub, "offset"), fast_variance=True)


@torch.no_grad()
def transition_block(p: ParamScope, act):
    """``TransitionBlock``, ``modules.py:50-93``, with the GLU kernel path.

    ``transition1`` is stored ``[C, 2I]`` and read as ``[C, 2, I]``, gate first
    (``modules.py:72-81``). The intermediate width ``I`` comes from the stored shape, so the
    factor 4 of the trunk and the factor 2 of the template stack need no argument.
    """
    num_channels = act.shape[-1]
    act = _ln(p, "input_layer_norm", act)
    weights = p.get("transition1", "weights")
    if weights.ndim != 2 or weights.shape[0] != num_channels or weights.shape[1] % 2:
        raise ValueError(f"unexpected transition1 shape {tuple(weights.shape)} for {num_channels} channels")
    num_intermediate = weights.shape[1] // 2
    c = gated_linear_unit(act, weights.reshape(num_channels, 2, num_intermediate), "swish")
    return linear(c, p.get("transition2", "weights"))


@torch.no_grad()
def msa_attention(p: ParamScope, act, mask, pair_act):
    """``MSAAttention``, ``modules.py:96-137``: pair-weighted averaging of the MSA.

    ``act`` is ``[S, N, C]``, ``mask`` is ``[S, N]`` and ``pair_act`` is ``[N, N, Cz]``. The
    attention weights come from the pair only. A key is masked only when every MSA row masks it,
    through ``max(mask, axis=0)``, with a ``1e9`` bias rather than a boolean mask.
    """
    act = _ln(p, "act_norm", act)
    pair_act = _ln(p, "pair_norm", pair_act)
    logits = linear(pair_act, p.get("pair_logits", "weights"))
    logits = logits.permute(2, 0, 1)
    logits = logits + ADDITIVE_MASK_VALUE * (mask.to(logits.dtype).amax(dim=0) - 1.0)
    weights = torch.softmax(logits, dim=-1)
    num_channels = act.shape[-1]
    v = linear(act, p.get("v_projection", "weights"))
    num_head, value_dim = v.shape[-2:]
    if value_dim != num_channels // num_head:
        raise ValueError(f"unexpected v_projection shape {tuple(v.shape[-2:])} for {num_channels} channels")
    v_avg = torch.einsum("hqk,bkhc->bqhc", weights, v)
    v_avg = v_avg.reshape(*v_avg.shape[:-2], -1)
    gate_values = linear(act, p.get("gating_query", "weights"))
    v_avg = v_avg * torch.sigmoid(gate_values)
    return linear(v_avg, p.get("output_projection", "weights"))


def _grid_attention(p: ParamScope, act, mask, bias):
    """``GridSelfAttention._attention``, ``modules.py:159-206``, over the rows of ``act``."""
    num_channels = act.shape[-1]
    q_weights = p.get("q_projection", "weights")
    num_head, qkv_dim = q_weights.shape[:2]
    # modules.py:169: Triton needs a head width of at least MIN_HEAD_WIDTH.
    if num_channels % num_head or qkv_dim != max(num_channels // num_head, MIN_HEAD_WIDTH):
        raise ValueError(f"unexpected q_projection shape {tuple(q_weights.shape)} for {num_channels} channels")
    # q, k and the gate are stored [out, in] (transpose_weights=True), v is stored [in, out].
    q = linear(act, q_weights, transpose=True)
    k = linear(act, p.get("k_projection", "weights"), transpose=True)
    v = linear(act, p.get("v_projection", "weights"))
    # Tokamax takes [B, T, H, D]. The primitive takes [B, H, T, D].
    weighted_avg = attention(q.transpose(-2, -3), k.transpose(-2, -3), v.transpose(-2, -3),
                             bias=bias[None], mask=mask).transpose(-2, -3)
    weighted_avg = weighted_avg.reshape(*weighted_avg.shape[:-2], -1)
    gate_values = linear(act, p.get("gating_query", "weights"), transpose=True)
    weighted_avg = weighted_avg * torch.sigmoid(gate_values)
    return linear(weighted_avg, p.get("output_projection", "weights"))


@torch.no_grad()
def grid_self_attention(p: ParamScope, act, pair_mask, *, transpose: bool):
    """``GridSelfAttention``, ``modules.py:140-251``: triangle attention around a node.

    ``transpose=False`` is the starting node (``pair_attention1``) and ``transpose=True`` the
    ending node (``pair_attention2``). Two details differ from AlphaFold 2 and are kept:

    * the pair bias comes from the normalized, untransposed ``act`` for both nodes
      (``modules.py:225-228``), so the ending node's bias for query ``i`` and key ``k`` is
      ``act[i, k]``;
    * the mask is always swapped (``modules.py:222``) and never swapped back, so row ``b`` masks
      key ``k`` with ``pair_mask[k, b]``. A symmetric pair mask hides both details.
    """
    if act.ndim != 3 or pair_mask.ndim != 2:
        raise ValueError("grid self attention takes act [N, N, C] and pair_mask [N, N]")
    pair_mask = pair_mask.transpose(-1, -2)
    act = _ln(p, "act_norm", act)
    bias = linear(act, p.get("pair_bias_projection", "weights")).permute(2, 0, 1)
    if transpose:
        act = act.transpose(-2, -3)
    mask = pair_mask[:, None, None, :].to(torch.bool)
    # modules.py:241-246 splits these rows with inference_subbatch. Rows are independent.
    act = _grid_attention(p, act, mask, bias)
    if transpose:
        act = act.transpose(-2, -3)
    return act


@torch.no_grad()
def triangle_multiplication(p: ParamScope, act, mask, *, equation: str):
    """``TriangleMultiplication``, ``modules.py:254-340``, with the GLU kernel path.

    ``equation`` is ``OUTGOING`` (``'ikc,jkc->ijc'``) or ``INCOMING`` (``'kjc,kic->ijc'``). The
    sigmoid GLU stacks ``gate`` and ``projection`` as ``[C, 2, 2C]``, gate first. Its ``2C``
    outputs hold the two operands interleaved: channel ``2c`` feeds ``a`` and ``2c + 1`` feeds
    ``b`` (``modules.py:319-321``). ``center_norm`` normalizes over channels.
    """
    if equation not in _CHANNEL_FIRST:
        raise ValueError(f"unknown triangle equation {equation!r}")
    mask = mask[None, ...]
    num_channels = act.shape[-1]
    act = _ln(p, "left_norm_input", act)
    input_act = act
    weights_glu = torch.stack([p.get("gate", "weights"), p.get("projection", "weights")], dim=1)
    projection = gated_linear_unit(act, weights_glu, "sigmoid")
    projection = projection.permute(2, 0, 1)
    projection = projection * mask.to(projection.dtype)
    projection = projection.reshape(num_channels, 2, *projection.shape[1:])
    a, b = projection[:, 0], projection[:, 1]
    act = torch.einsum(_CHANNEL_FIRST[equation], a, b)
    # modules.py:323-325: LayerNorm over axis 0 with a [C] scale, then channels last. Normalizing
    # the last axis after the transpose computes the same values.
    act = _ln(p, "center_norm", act.permute(1, 2, 0))
    act = linear(act, p.get("output_projection", "weights"))
    gate_out = linear(input_act, p.get("gating_linear", "weights"))
    return act * torch.sigmoid(gate_out)


@torch.no_grad()
def outer_product_mean(p: ParamScope, act, mask):
    """``OuterProductMean``, ``modules.py:343-419``.

    ``act`` is ``[S, N, Cm]`` and ``mask`` is ``[S, N]``. The output bias is added before the
    division by ``1e-3 + sum_s mask[s, i] mask[s, j]`` (``modules.py:405-419``), so the bias is
    scaled by the same count.
    """
    mask = mask[..., None].to(act.dtype)
    act = _ln(p, "layer_norm_input", act)
    left_act = mask * linear(act, p.get("left_projection", "weights"))
    right_act = mask * linear(act, p.get("right_projection", "weights"))
    output_w = p.get("", "output_w").to(act.dtype)
    output_b = p.get("", "output_b").to(act.dtype)
    num_left, num_right, num_out = output_w.shape
    # einsum('abc,ade,cef->bdf'): the MSA axis a contracts first, then the channel pair (c, e).
    outer = torch.einsum("abc,ade->bdce", left_act, right_act)
    out = outer.reshape(*outer.shape[:2], num_left * num_right) @ output_w.reshape(num_left * num_right, num_out)
    out = out + output_b
    epsilon = OUTER_PRODUCT_MEAN_EPS
    norm = torch.einsum("abc,adc->bdc", mask, mask)
    return out / (epsilon + norm)


@torch.no_grad()
def pairformer_iteration(p: ParamScope, act, pair_mask, single_act=None, seq_mask=None):
    """``PairFormerIteration``, ``modules.py:422-539``.

    With ``single_act`` it runs as ``with_single=True`` and returns ``(pair, single)``. The single
    track attends with ``blocks.self_attention`` under the ``single_attention_`` prefix, biased by
    ``single_pair_logits_projection`` of the updated pair. Without ``single_act`` it returns the
    pair only, as in the template stack.
    """
    act = act + triangle_multiplication(p.child("triangle_multiplication_outgoing"), act, pair_mask,
                                        equation=OUTGOING)
    act += triangle_multiplication(p.child("triangle_multiplication_incoming"), act, pair_mask, equation=INCOMING)
    act += grid_self_attention(p.child("pair_attention1"), act, pair_mask, transpose=False)
    act += grid_self_attention(p.child("pair_attention2"), act, pair_mask, transpose=True)
    act += transition_block(p.child("pair_transition"), act)
    if single_act is None:
        return act
    if seq_mask is None:
        raise ValueError("the single track needs seq_mask")
    pair_logits = linear(_ln(p, "single_pair_logits_norm", act), p.get("single_pair_logits_projection", "weights"))
    pair_logits = pair_logits.permute(2, 0, 1)
    num_head = pair_logits.shape[0]
    single_act = single_act + self_attention(p, single_act, seq_mask, pair_logits, num_head=num_head,
                                             name="single_attention_")
    single_act += transition_block(p.child("single_transition"), single_act)
    return act, single_act


@torch.no_grad()
def evoformer_iteration(p: ParamScope, msa_act, pair_act, msa_mask, pair_mask):
    """``EvoformerIteration``, ``modules.py:542-633``. Returns ``(msa, pair)``."""
    pair_act = pair_act + outer_product_mean(p.child("outer_product_mean"), msa_act, msa_mask)
    msa_act = msa_act + msa_attention(p.child("msa_attention1"), msa_act, msa_mask, pair_act)
    msa_act += transition_block(p.child("msa_transition"), msa_act)
    pair_act += triangle_multiplication(p.child("triangle_multiplication_outgoing"), pair_act, pair_mask,
                                        equation=OUTGOING)
    pair_act += triangle_multiplication(p.child("triangle_multiplication_incoming"), pair_act, pair_mask,
                                        equation=INCOMING)
    pair_act += grid_self_attention(p.child("pair_attention1"), pair_act, pair_mask, transpose=False)
    pair_act += grid_self_attention(p.child("pair_attention2"), pair_act, pair_mask, transpose=True)
    pair_act += transition_block(p.child("pair_transition"), pair_act)
    return msa_act, pair_act


def stack_depth(params: OfficialParams, scope: str) -> int:
    """The number of layers of a ``layer_stack`` scope, read from its pair transition."""
    return int(params.get(f"{scope}/pair_transition/transition1", "weights").shape[0])


def _layers(params: OfficialParams, scope: str, num_layers: int | None) -> range:
    depth = stack_depth(params, scope)
    if num_layers is None:
        num_layers = depth
    if not 0 <= num_layers <= depth:
        raise ValueError(f"{scope} holds {depth} layers, asked for {num_layers}")
    return range(num_layers)


@torch.no_grad()
def pairformer_stack(params: OfficialParams, pair, single, pair_mask, seq_mask, *,
                     scope: str = TRUNK_PAIRFORMER_SCOPE, num_layers: int | None = None):
    """The trunk pairformer, ``evoformer.py:319-340``: 48 ``PairFormerIteration`` with single.

    ``pair_mask`` is ``mask[:, None] * mask[None, :]`` and ``seq_mask`` the token mask, both in
    the activation dtype. ``num_layers`` runs only the first layers, for tests.
    """
    for layer in _layers(params, scope, num_layers):
        pair, single = pairformer_iteration(ParamScope(params, scope, layer), pair, pair_mask, single, seq_mask)
    return pair, single


@torch.no_grad()
def confidence_pairformer_stack(params: OfficialParams, pair, single, pair_mask, seq_mask, *,
                                num_layers: int | None = None):
    """The confidence head's 4-layer pairformer, ``confidence_head.py:144-162``."""
    return pairformer_stack(params, pair, single, pair_mask, seq_mask, scope=CONFIDENCE_PAIRFORMER_SCOPE,
                            num_layers=num_layers)


@torch.no_grad()
def msa_stack(params: OfficialParams, msa, pair, msa_mask, pair_mask, *, scope: str = MSA_STACK_SCOPE,
              num_layers: int | None = None):
    """The 4-layer MSA stack, ``evoformer.py:232-250``. Returns ``(msa, pair)``.

    The official Evoformer keeps only the pair. The MSA-track weights of the last layer
    (``msa_attention1`` and ``msa_transition``) are therefore untrained, and their output
    projections are all zeros in the released parameters. ``msa`` is the MSA or the list of
    ``stacks.gpu.msa_holder``, which this reference empties at its start.
    """
    msa = msa_holder(msa).pop()
    for layer in _layers(params, scope, num_layers):
        msa, pair = evoformer_iteration(ParamScope(params, scope, layer), msa, pair, msa_mask, pair_mask)
    return msa, pair


@dataclass(frozen=True)
class TrunkOps:
    """The pair stacks a model runs: this module's reference code, or ``fast_trunk.fast_trunk_ops``.

    ``pairformer_stack`` serves the trunk and the confidence head, whose ``scope`` selects the weights.
    ``msa_stack`` serves the MSA stack, and ``template_iteration`` each pair-only layer of the template
    stack. Each has the signature of the reference function it replaces, and ``msa_stack`` takes its MSA in
    the list of ``stacks.gpu.msa_holder`` (``evoformer.embed_process_msa``). ``band_rows`` computes the
    row-wise pair embeddings of each pass (``evoformer.evoformer_embedding``) in bands of rows.
    ``keep_16bit_pair`` keeps a BF16 trunk's pair in BF16 between passes instead of casting it to
    float32 (``model.recycle_trunk``).

    ``offload_whole_template`` is step 3 of the bands-with-offload gate. The pass's pair waits in a
    :class:`~src.runtime.host_grid.HostGrid` while the template module runs, and the module adds its
    output into the pair one band of ``band_rows`` rows at a time as the pair comes back
    (``evoformer.evoformer_embedding``, ``templates.template_embedding_from_host``). It needs ``band_rows``.
    ``template_iteration`` may then update its input in place, because the module reads only its result.

    ``offload_whole_trunk`` is step 4. The pair grid lives in a host grid for the whole trunk: the input
    embedding writes it band by band over the recycled pair, and the template module, the MSA stack and the
    pairformer update it there. The stacks and ``template_iteration`` then take and return a
    :class:`~src.runtime.pair_stream.PairStream` in place of the pair tensor
    (``stream_trunk``), and the template activations and the confidence pair live in host grids too
    (``templates.template_embedding_streamed``, ``heads.confidence_head``). It needs ``band_rows`` and
    implies ``offload_whole_template``.

    ``prefetch_depth`` is the number of bands that each pass of those host grids loads ahead of the band that
    computes (:class:`~src.runtime.pair_stream.PairStream`), one by default, and 0 turns the prefetch off. Every depth
    keeps the bands and their order, so it changes no value. Each further band costs one more band buffer on the GPU,
    and a depth of 0 holds one. It needs ``offload_whole_trunk``. ``copy`` is the copy plan of a residency
    (``src/runtime/residency.py``), whose depth can differ per stage: each call site reads the depth of its own stage
    (``residency.STAGES``), and ``prefetch_depth`` is then the plan's default. Without ``copy`` every stage takes
    ``prefetch_depth``.

    ``trimul_tiles`` runs each triangle multiplication of the MSA stack, the trunk pairformer and the confidence
    pairformer in the tile schedule, with operand ``b`` in page-locked host memory. The trunk loop opens one
    :class:`~src.runtime.host_grid.HostSlabs` for all its passes, and the confidence heads one for all their samples,
    and each pair stream of those stacks carries it (``model.recycle_trunk``, ``Model.confidence_heads``). The
    template module's triangle multiplications keep their bands, and the diffusion phase holds no slabs. It needs
    ``offload_whole_trunk``.

    ``template_sum_in_host`` keeps the template module's sum over its slots in a page-locked host grid instead of whole
    on the GPU (``templates.template_embedding_streamed``). The trunk loop opens one grid for all its passes
    (``model.recycle_trunk``). It needs ``offload_whole_trunk`` and the output product in bands.

    ``template_slots`` is one of :data:`TEMPLATE_SLOTS`. ``each``, the default and the reference, embeds every template
    slot. ``once`` embeds the first slot of each run of equal consecutive slots and adds its output once for each slot of
    the run, in slot order (``templates.template_slot_runs``). Equal slots through the same operations give equal
    outputs, so it keeps every bit. It reads the runs from the device once in each pass.
    """

    pairformer_stack: Callable = pairformer_stack
    msa_stack: Callable = msa_stack
    template_iteration: Callable = pairformer_iteration
    band_rows: int | None = None
    keep_16bit_pair: bool = False
    offload_whole_template: bool = False
    offload_whole_trunk: bool = False
    prefetch_depth: int = DEFAULT_PREFETCH_DEPTH
    copy: CopyPlan | None = None
    trimul_tiles: bool = False
    template_trimul_tiles: bool = False
    template_sum_in_host: bool = False
    template_slots: str = "each"
    residual_pair_format: str | None = None
    residual_pair_backend: str = "triton"
    residual_read_only_hi_bypass: bool | None = None
    residual_pair_hi_placement: str = "gpu"

    def __post_init__(self):
        if self.template_slots not in TEMPLATE_SLOTS:
            raise ValueError(f"template_slots is one of {', '.join(TEMPLATE_SLOTS)}, got {self.template_slots!r}")
        if self.offload_whole_template and self.band_rows is None:
            raise ValueError("offload_whole_template needs band_rows: the pair comes back from host memory in bands")
        if self.offload_whole_trunk and not self.offload_whole_template:
            raise ValueError("offload_whole_trunk implies offload_whole_template: the template module reads the "
                             "pair from host memory")
        if self.prefetch_depth < 0:
            raise ValueError(f"prefetch_depth is a number of bands of 0 or more, got {self.prefetch_depth}")
        if self.copy is None:
            object.__setattr__(self, "copy", CopyPlan(self.prefetch_depth))
        elif self.prefetch_depth not in (DEFAULT_PREFETCH_DEPTH, self.copy.prefetch_depth):
            raise ValueError("pass the prefetch depth in copy or in prefetch_depth, not in both")
        object.__setattr__(self, "prefetch_depth", self.copy.prefetch_depth)
        if not self.copy.default and not self.offload_whole_trunk:
            raise ValueError("prefetch_depth sets the band rings of offload_whole_trunk, which is not set")
        if self.trimul_tiles and not self.offload_whole_trunk:
            raise ValueError("trimul_tiles runs the tile schedule on the pair streams of offload_whole_trunk, which "
                             "is not set")
        if self.template_trimul_tiles and not self.offload_whole_trunk:
            raise ValueError(
                "template_trimul_tiles runs the tile schedule on the template stream of offload_whole_trunk, "
                "which is not set"
            )
        if self.template_sum_in_host and not self.offload_whole_trunk:
            raise ValueError("template_sum_in_host keeps the sum of the streamed template module of "
                             "offload_whole_trunk, which is not set")
        if self.residual_pair_hi_placement not in ("gpu", "host"):
            raise ValueError(
                f"residual_pair_hi_placement must be 'gpu' or 'host', got {self.residual_pair_hi_placement!r}"
            )
        if self.residual_pair_format is not None:
            if self.residual_pair_format not in RESIDUAL_PAIR_FORMATS:
                raise ValueError(f"residual_pair_format must be one of {tuple(RESIDUAL_PAIR_FORMATS)}, "
                                 f"got {self.residual_pair_format!r}")
            if not self.offload_whole_trunk:
                raise ValueError("residual_pair_format streams trunk bands via offload_whole_trunk, which is not set")
            if self.residual_pair_backend not in ("torch", "triton", "cute"):
                raise ValueError(f"residual_pair_backend must be 'torch', 'triton', or 'cute', "
                                 f"got {self.residual_pair_backend!r}")


REFERENCE_TRUNK_OPS = TrunkOps()
