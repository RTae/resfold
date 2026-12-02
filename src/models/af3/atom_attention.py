"""Atom cross-attention of official AlphaFold 3.

Ports, at revision c0f97ed (Apache 2.0):

- ``alphafold3/model/network/atom_cross_attention.py``: the per-atom conditioning, the encoder from
  atoms to tokens, and the decoder from tokens to atom position updates.
- ``alphafold3/model/network/diffusion_transformer.py:266-411``: ``cross_attention`` and
  ``CrossAttTransformer``, the atom transformer that runs on 32-query / 128-key atom subsets.
- ``alphafold3/model/model.py:152-180``: ``create_target_feat_embedding``, the 447-channel target
  features.

Official AF3 calls the encoder twice. As ``evoformer_conditioning`` it builds the per-token atom
features of the trunk input, with no trunk conditioning and no positions. As ``diffusion`` it
encodes the noisy positions with the trunk single and pair conditioning. The parameters of each
call sit under the calling module's scope, ``diffuser`` and ``diffuser/~/diffusion_head``, with the
call name as a prefix. Pass that scope as ``p`` and the call name as ``name``.

Official ``hm.Linear(precision='highest')`` layers pass ``highest=True`` to
:func:`~src.kernels.primitives.linear`, which keeps their float32 products out of TF32:

- ``_per_atom_conditioning``: ``{name}_embed_ref_pos`` (``atom_cross_attention.py:51-53``) and
  ``{name}_embed_pair_offsets`` (``:85-89``);
- the encoder: ``{name}_embed_trunk_single_cond`` (``:156-161``),
  ``{name}_atom_positions_to_features`` (``:186-190``), ``{name}_embed_trunk_pair_cond``
  (``:226-231``) and ``{name}_embed_pair_offsets_1`` (``:290-294``);
- the decoder: ``{name}_atom_features_to_position_update`` (``:418-423``).

Inference only, float32 reference path, no autograd graph.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.primitives import layer_norm, linear
from src.models.af3.blocks import (
    AdaptiveCoefficients,
    TransitionStatic,
    adaptive_coefficients,
    adaptive_layernorm,
    adaptive_zero_init,
    transition_block,
    transition_static,
    zero_init_gate,
)
from src.models.af3.features import (
    NUM_ELEMENTS,
    AtomCrossAtt,
    GatherInfo,
    convert,
    convert_rowwise,
    create_target_feat,
    mask_mean,
    one_hot,
)
from src.models.af3.weights import ParamScope
from src.ops.bands import rowwise

# The classes of one character of an atom name: ASCII codes minus 32 (atom_cross_attention.py:65-67).
NUM_ATOM_NAME_CHARS = 64

__all__ = [
    "AtomCrossAttEncoderOutput", "AtomCrossAttStatic", "atom_cross_att_decoder", "atom_cross_att_encoder",
    "atom_encoder_static", "atom_pair_logits", "create_target_feat_embedding", "cross_att_transformer",
    "cross_attention", "per_atom_conditioning",
]


def _linear(p: ParamScope, sub: str, x, bias: bool = False, *, highest: bool = False):
    return linear(x, p.get(sub, "weights"), p.get(sub, "bias") if bias else None, highest=highest)


def _ln(p: ParamScope, sub: str, x):
    """``hm.LayerNorm(use_fast_variance=False, create_offset=False)``, used throughout these modules."""
    return layer_norm(x, p.get(sub, "scale"), None, fast_variance=False)


# ------------------------------------------------------------------ atom transformer


@dataclass(frozen=True)
class CrossAttentionStatic:
    """The conditioning terms and the mask bias of one :func:`cross_attention`, fixed within a run."""

    q: AdaptiveCoefficients
    k: AdaptiveCoefficients
    gate: torch.Tensor
    bias: torch.Tensor


def _mask_bias(mask_q, mask_k):
    """``1e9 (mask_q - 1) (mask_k - 1)`` over ``[..., 1, Q, K]`` (``diffusion_transformer.py:302-305``)."""
    mask_q, mask_k = mask_q.to(torch.float32), mask_k.to(torch.float32)
    return ADDITIVE_MASK_VALUE * (mask_q - 1.0)[..., None, :, None] * (mask_k - 1.0)[..., None, None, :]


@torch.no_grad()
def cross_attention_static(p: ParamScope, mask_q, mask_k, single_cond_q, single_cond_k, *,
                           name: str = "", bias=None) -> CrossAttentionStatic:
    """The position-free part of :func:`cross_attention`, for fixed conditioning and masks. ``bias``
    passes the mask bias already built, which every block with the same masks shares."""
    return CrossAttentionStatic(adaptive_coefficients(p, single_cond_q, f"{name}q"),
                                adaptive_coefficients(p, single_cond_k, f"{name}k"),
                                zero_init_gate(p, single_cond_q, name),
                                _mask_bias(mask_q, mask_k) if bias is None else bias)


@torch.no_grad()
def cross_attention(p: ParamScope, x_q, x_k, mask_q, mask_k, *, pair_logits=None, single_cond_q=None,
                    single_cond_k=None, name: str = "", num_head: int = 4, key_dim: int = 128,
                    value_dim: int = 128, static: CrossAttentionStatic | None = None):
    """``cross_attention`` (``diffusion_transformer.py:272-337``).

    ``x_q`` is ``[..., Q, C]`` and ``x_k`` is ``[..., K, C]``. The mask bias is
    ``1e9 * (mask_q - 1) * (mask_k - 1)``: it is ``+1e9`` where both the query and the key are
    masked, and 0 elsewhere. So a valid query is not kept from masked keys, and a masked query
    attends only to masked keys when there are any. The pair logits are added after the bias, in
    float32, in the official order. ``static`` passes :func:`cross_attention_static` already built.
    """
    # A mask may lack the activations' leading sample axes, which then broadcast.
    for mask, x in ((mask_q, x_q), (mask_k, x_k)):
        if mask.ndim > x.ndim - 1 or tuple(mask.shape) != tuple(x.shape[x.ndim - 1 - mask.ndim:-1]):
            raise ValueError(f"mask {tuple(mask.shape)} does not match activations {tuple(x.shape)}")
    bias = _mask_bias(mask_q, mask_k) if static is None else static.bias

    x_q = adaptive_layernorm(p, x_q, single_cond_q, name=f"{name}q", coefficients=None if static is None else static.q)
    x_k = adaptive_layernorm(p, x_k, single_cond_k, name=f"{name}k", coefficients=None if static is None else static.k)
    key_dim, value_dim = key_dim // num_head, value_dim // num_head

    # The released weights saturate the evoformer-conditioning atom attention: its logits reach 1.86e6.
    # So every path, fast or not, keeps these logits in float32.
    q = _linear(p, f"{name}q_projection", x_q, bias=True).to(torch.float32)
    k = _linear(p, f"{name}k_projection", x_k).to(torch.float32)
    logits = torch.einsum("...qhc,...khc->...hqk", q * key_dim ** (-0.5), k) + bias
    if pair_logits is not None:
        logits = logits + pair_logits
    weights = torch.softmax(logits, dim=-1).to(x_q.dtype)

    v = _linear(p, f"{name}v_projection", x_k)
    weighted_avg = torch.einsum("...hqk,...khc->...qhc", weights, v)
    weighted_avg = weighted_avg.reshape(*weighted_avg.shape[:-2], num_head * value_dim)
    gate_logits = _linear(p, f"{name}gating_query", x_q)
    weighted_avg = weighted_avg * torch.sigmoid(gate_logits)
    return adaptive_zero_init(p, weighted_avg, single_cond_q, name, gate=None if static is None else static.gate)


@dataclass(frozen=True)
class AtomBlockStatic:
    """The fixed conditioning of one atom-transformer block: its attention and its transition."""

    attention: CrossAttentionStatic
    transition: TransitionStatic


@torch.no_grad()
def atom_transformer_static(p: ParamScope, queries_mask, keys_mask, queries_single_cond, keys_single_cond, *,
                            num_blocks: int = 3) -> list:
    """Every block's :class:`AtomBlockStatic` of a :func:`cross_att_transformer` with fixed conditioning."""
    name = p.scope.rsplit("/", 1)[-1]
    bias = _mask_bias(queries_mask, keys_mask)
    blocks = []
    for block in range(num_blocks):
        layer = p.child("__layer_stack_with_per_layer", layer=block)
        blocks.append(AtomBlockStatic(
            cross_attention_static(layer, queries_mask, keys_mask, queries_single_cond, keys_single_cond, name=name,
                                   bias=bias),
            transition_static(layer, queries_single_cond, name=name)))
    return blocks


@torch.no_grad()
def atom_pair_logits(p: ParamScope, pair_cond, *, num_blocks: int = 3, num_head: int = 4):
    """The pair logits of every block of a ``CrossAttTransformer`` (``diffusion_transformer.py:370-384``).

    ``p`` is the transformer's scope. Returns ``(blocks, subsets, heads, queries, keys)``. They depend
    only on the pair conditioning, so a caller may build them once and pass them to
    :func:`cross_att_transformer`.
    """
    pair_act = _ln(p, "pair_input_layer_norm", pair_cond)
    # (subsets, queries, keys, blocks, heads) -> (blocks, subsets, heads, queries, keys)
    pair_logits = linear(pair_act, p.get("pair_logits_projection", "weights"))
    if pair_logits.shape[-2:] != (num_blocks, num_head):
        raise ValueError(f"unexpected pair logits shape {tuple(pair_logits.shape)}")
    return pair_logits.permute(3, 0, 4, 1, 2).contiguous()


@torch.no_grad()
def cross_att_transformer(p: ParamScope, queries_act, queries_mask, queries_to_keys: GatherInfo, keys_mask,
                          queries_single_cond, keys_single_cond, pair_cond, *, num_blocks: int = 3,
                          num_head: int = 4, num_intermediate_factor: int = 2, pair_logits=None,
                          block_statics: list | None = None):
    """``CrossAttTransformer`` (``diffusion_transformer.py:340-411``).

    ``p`` is the transformer's own scope, for example
    ``diffuser/evoformer_conditioning_atom_transformer_encoder``. Its last path component is the
    transformer name, which prefixes the per-block parameters under ``__layer_stack_with_per_layer``.
    The pair logits of all blocks come from one projection of the normalized pair conditioning, as
    the official code precomputes them (:func:`atom_pair_logits`). ``pair_logits`` passes them in
    already built, and ``pair_cond`` is then unused. ``block_statics`` passes every block's fixed
    conditioning (:func:`atom_transformer_static`). Every block gathers the keys from the current
    queries.
    """
    name = p.scope.rsplit("/", 1)[-1]
    if pair_logits is None:
        pair_logits = atom_pair_logits(p, pair_cond, num_blocks=num_blocks, num_head=num_head)
    for block in range(num_blocks):
        layer = p.child("__layer_stack_with_per_layer", layer=block)
        keys_act = convert(queries_to_keys, queries_act, layout_axes=(-3, -2))
        static = None if block_statics is None else block_statics[block]
        queries_act = queries_act + cross_attention(
            layer, queries_act, keys_act, queries_mask, keys_mask, pair_logits=pair_logits[block],
            single_cond_q=queries_single_cond, single_cond_k=keys_single_cond, name=name, num_head=num_head,
            static=None if static is None else static.attention)
        queries_act = queries_act + transition_block(layer, queries_act, num_intermediate_factor,
                                                     queries_single_cond, name=name,
                                                     static=None if static is None else static.transition)
    return queries_act


# ------------------------------------------------------------------ per-atom conditioning


@torch.no_grad()
def per_atom_conditioning(p: ParamScope, batch: Mapping, name: str, *, per_atom_channels: int = 128,
                          with_pair: bool = True):
    """``_per_atom_conditioning`` (``atom_cross_attention.py:43-105``).

    Returns the per-atom single conditioning ``(num_tokens, 24, 128)`` and a pair conditioning
    ``(num_tokens, 24, 24, 16)`` within each token. The encoder discards the pair part (``_`` at
    ``atom_cross_attention.py:141``). Its Linears are therefore dead in the model: the live ones are
    the ``_1``-suffixed ones that the encoder creates under the same names. ``with_pair=False``
    skips that dead branch and returns ``None`` in its place. The single part does not change.
    """
    ref_pos = batch["ref_pos"].to(torch.float32)
    ref_mask = batch["ref_mask"].to(torch.float32)
    act = _linear(p, f"{name}_embed_ref_pos", ref_pos, highest=True)
    act = act + _linear(p, f"{name}_embed_ref_mask", ref_mask[:, :, None])
    act = act + _linear(p, f"{name}_embed_ref_element", one_hot(batch["ref_element"], NUM_ELEMENTS))
    charge = torch.asinh(batch["ref_charge"].to(torch.float32))
    act = act + _linear(p, f"{name}_embed_ref_charge", charge[:, :, None])
    # Atom name characters are ASCII codes minus 32, so 64 classes cover the four characters.
    num_token, num_dense, _ = act.shape
    chars = one_hot(batch["ref_atom_name_chars"], NUM_ATOM_NAME_CHARS).reshape(num_token, num_dense, -1)
    act = act + _linear(p, f"{name}_embed_ref_atom_name", chars)
    act = act * ref_mask[:, :, None]
    if act.shape[-1] != per_atom_channels:
        raise ValueError(f"unexpected per-atom width {act.shape[-1]}")
    if not with_pair:
        return act, None

    row_act = _linear(p, f"{name}_single_to_pair_cond_row", torch.relu(act))
    col_act = _linear(p, f"{name}_single_to_pair_cond_col", torch.relu(act))
    pair_act = row_act[:, :, None, :] + col_act[:, None, :, :]
    offsets = ref_pos[:, :, None, :] - ref_pos[:, None, :, :]
    pair_act = pair_act + _linear(p, f"{name}_embed_pair_offsets", offsets, highest=True)
    sq_dists = offsets.square().sum(-1)
    pair_act = pair_act + _linear(p, f"{name}_embed_pair_distances", 1.0 / (1 + sq_dists[:, :, :, None]))
    return act, pair_act


# ------------------------------------------------------------------ encoder and decoder


@dataclass(frozen=True)
class AtomCrossAttEncoderOutput:
    """``AtomCrossAttEncoderOutput`` (``atom_cross_attention.py:108-116``)."""

    token_act: torch.Tensor  # (num_tokens, per_token_channels)
    skip_connection: torch.Tensor  # (num_subsets, num_queries, 128)
    queries_mask: torch.Tensor  # (num_subsets, num_queries) bool
    queries_single_cond: torch.Tensor  # (num_subsets, num_queries, 128)
    keys_mask: torch.Tensor  # (num_subsets, num_keys) bool
    keys_single_cond: torch.Tensor  # (num_subsets, num_keys, 128)
    pair_cond: torch.Tensor  # (num_subsets, num_queries, num_keys, 16)


@torch.no_grad()
def atom_cross_att_encoder(p: ParamScope, batch: Mapping, name: str, *, token_atoms_act=None,
                           trunk_single_cond=None, trunk_pair_cond=None, gathers: AtomCrossAtt | None = None,
                           num_blocks: int = 3, num_head: int = 4,
                           static: AtomCrossAttStatic | None = None) -> AtomCrossAttEncoderOutput:
    """``atom_cross_att_encoder`` (``atom_cross_attention.py:126-360``).

    ``p`` is the calling module's scope (``diffuser`` for ``evoformer_conditioning``,
    ``diffuser/~/diffusion_head`` for ``diffusion``). The per-token output width follows the
    ``project_atom_features_for_aggr`` weights: 384 for the trunk, 768 for diffusion.

    Caller contract. The trunk call (``model.py:152-180``) passes no ``token_atoms_act``, no
    ``trunk_single_cond`` and no ``trunk_pair_cond``. The diffusion head (``diffusion_head.py:231-246``)
    passes all three, in float32:

    - ``token_atoms_act`` ``(num_tokens, 24, 3)``: the noisy positions times the atom mask, divided
      by ``sqrt(noise_level**2 + 16**2)``;
    - ``trunk_single_cond`` ``(num_tokens, 384)``: the trunk single embedding ``embeddings['single']``
      itself. It is not the 384-channel single conditioning that ``DiffusionHead._conditioning``
      returns under the same local name, and it is not multiplied by ``use_conditioning``;
    - ``trunk_pair_cond`` ``(num_tokens, num_tokens, 128)``: the pair conditioning that
      ``DiffusionHead._conditioning`` returns (``diffusion_head.py:143-173``), not the trunk pair
      embedding.

    The encoder normalizes and projects both conditionings itself. Values at padded tokens do not
    reach the output: every gather from tokens is masked by the token-atom mask.

    Official quirk, kept: the keys' reference-space identifiers gather the token-atom array
    ``ref_space_uid`` with query-layout indices (``atom_cross_attention.py:279-283``), where the
    keys' positions use the query-layout copy. Most keys therefore read the identifier of another
    atom, which decides where the pair offsets count as valid.

    Only ``token_atoms_act`` changes between the denoiser calls of a sampling run. ``static`` holds
    everything else, from :func:`atom_encoder_static` with the same conditioning. Without it, the
    encoder builds it, as official AF3 does in every call.
    """
    g = AtomCrossAtt.from_batch(batch) if gathers is None else gathers
    if static is None:
        static = atom_encoder_static(p, batch, name, trunk_single_cond=trunk_single_cond,
                                     trunk_pair_cond=trunk_pair_cond, gathers=g, num_blocks=num_blocks,
                                     num_head=num_head, with_pair_logits=False)
    if token_atoms_act is None:
        queries_act = static.queries_single_cond
    else:
        queries_act = convert(g.token_atoms_to_queries, token_atoms_act, layout_axes=(-3, -2))
        queries_act = _linear(p, f"{name}_atom_positions_to_features", queries_act, highest=True)
        queries_act = queries_act * static.queries_mask[..., None]
        queries_act = queries_act + static.queries_single_cond

    queries_act = cross_att_transformer(
        p.child(f"{name}_atom_transformer_encoder"), queries_act, static.queries_mask, g.queries_to_keys,
        static.keys_mask, static.queries_single_cond, static.keys_single_cond, static.pair_cond,
        num_blocks=num_blocks, num_head=num_head, pair_logits=static.encoder_pair_logits,
        block_statics=static.encoder_blocks)
    queries_act = queries_act * static.queries_mask[..., None]
    skip_connection = queries_act

    queries_act = _linear(p, f"{name}_project_atom_features_for_aggr", queries_act)
    token_atoms_act = convert(g.queries_to_token_atoms, queries_act, layout_axes=(-3, -2))
    mask = batch["pred_dense_atom_mask"][..., None]
    mask = mask.reshape((1,) * (token_atoms_act.ndim - mask.ndim) + tuple(mask.shape))  # leading sample axes
    token_act = mask_mean(mask, torch.relu(token_atoms_act), axis=-2)
    return AtomCrossAttEncoderOutput(token_act, skip_connection, static.queries_mask, static.queries_single_cond,
                                     static.keys_mask, static.keys_single_cond, static.pair_cond)


@dataclass(frozen=True)
class AtomCrossAttStatic:
    """The encoder's inputs to its atom transformer that do not depend on the atom positions.

    ``encoder_pair_logits`` and ``decoder_pair_logits`` are the pair logits of the encoder's and the
    decoder's atom transformers, ``(blocks, subsets, heads, queries, keys)``, or ``None`` to build
    them in each call. ``encoder_blocks`` and ``decoder_blocks`` hold each block's fixed conditioning
    terms and mask bias (:func:`atom_transformer_static`).
    """

    queries_single_cond: torch.Tensor  # (num_subsets, num_queries, 128)
    queries_mask: torch.Tensor  # (num_subsets, num_queries) bool
    keys_single_cond: torch.Tensor  # (num_subsets, num_keys, 128)
    keys_mask: torch.Tensor  # (num_subsets, num_keys) bool
    pair_cond: torch.Tensor  # (num_subsets, num_queries, num_keys, 16)
    encoder_pair_logits: torch.Tensor | None = None
    decoder_pair_logits: torch.Tensor | None = None
    encoder_blocks: list | None = None
    decoder_blocks: list | None = None


@torch.no_grad()
def atom_encoder_static(p: ParamScope, batch: Mapping, name: str, *, trunk_single_cond=None, trunk_pair_cond=None,
                        gathers: AtomCrossAtt | None = None, num_blocks: int = 3, num_head: int = 4,
                        with_pair_logits: bool = True, with_block_statics: bool = True,
                        band_rows: int | None = None, gather_in_bands: bool = False) -> AtomCrossAttStatic:
    """The position-independent part of :func:`atom_cross_att_encoder` (``atom_cross_attention.py:139-339``).

    It depends only on the batch and the trunk conditioning, so a sampling run can build it once.
    ``with_pair_logits`` also builds the pair logits of the encoder's and the decoder's atom
    transformers, from the same pair conditioning. ``with_block_statics`` also builds
    each block's conditioning terms (:func:`atom_transformer_static`), about four key-window tensors
    per block. ``band_rows`` normalizes and projects the token pair conditioning in bands of rows.
    ``gather_in_bands`` also gathers the atom pairs of each band before the next band is projected
    (:func:`.features.convert_rowwise`), so the whole ``(N, N, 16)`` projection never exists. The
    values do not change.

    ``trunk_pair_cond`` is the ``(N, N, 128)`` token pair conditioning. With ``gather_in_bands`` it is a
    function of a slice of token rows instead, which returns those rows of it, ``(rows, N, 128)``, on the
    batch's device. The bands then need no whole conditioning: a caller may build each band's rows when they
    are asked for. The bands are asked for in order, from row 0.
    """
    g = AtomCrossAtt.from_batch(batch) if gathers is None else gathers
    token_atoms_single_cond, _ = per_atom_conditioning(p, batch, name, with_pair=False)
    token_atoms_mask = batch["pred_dense_atom_mask"]
    queries_single_cond = convert(g.token_atoms_to_queries, token_atoms_single_cond, layout_axes=(-3, -2))
    queries_mask = convert(g.token_atoms_to_queries, token_atoms_mask, layout_axes=(-2, -1))

    if trunk_single_cond is not None:
        trunk_single_cond = _linear(p, f"{name}_embed_trunk_single_cond",
                                    _ln(p, f"{name}_lnorm_trunk_single_cond", trunk_single_cond), highest=True)
        queries_single_cond = queries_single_cond + convert(g.tokens_to_queries, trunk_single_cond,
                                                            layout_axes=(-2,))

    keys_single_cond = convert(g.queries_to_keys, queries_single_cond, layout_axes=(-3, -2))
    keys_mask = convert(g.queries_to_keys, queries_mask, layout_axes=(-2, -1))

    # The live pair Linears carry the Haiku '_1' suffix: _per_atom_conditioning took the plain names.
    row_act = _linear(p, f"{name}_single_to_pair_cond_row_1", torch.relu(queries_single_cond))
    pair_cond_keys_input = convert(g.queries_to_keys, queries_single_cond, layout_axes=(-3, -2))
    col_act = _linear(p, f"{name}_single_to_pair_cond_col_1", torch.relu(pair_cond_keys_input))
    pair_act = row_act[:, :, None, :] + col_act[:, None, :, :]

    if trunk_pair_cond is not None:
        def project(x):
            return _linear(p, f"{name}_embed_trunk_pair_cond", _ln(p, f"{name}_lnorm_trunk_pair_cond", x),
                           highest=True)

        if gather_in_bands:
            if not callable(trunk_pair_cond):
                raise TypeError("with gather_in_bands, trunk_pair_cond is a function of a slice of token rows")
            num_tokens = token_atoms_mask.shape[0]
        else:
            trunk_pair_cond = rowwise(project, trunk_pair_cond, band_rows)
            num_tokens = trunk_pair_cond.shape[0]
        tq, tk = g.tokens_to_queries, g.tokens_to_keys
        trunk_pair_to_atom_pair = GatherInfo(
            num_tokens * tq.gather_idxs[:, :, None] + tk.gather_idxs[:, None, :],
            tq.gather_mask[:, :, None] & tk.gather_mask[:, None, :],
            (num_tokens, num_tokens),
        )
        if gather_in_bands:
            rows_of = trunk_pair_cond
            gathered = convert_rowwise(trunk_pair_to_atom_pair, lambda rows: project(rows_of(rows)), band_rows)
        else:
            gathered = convert(trunk_pair_to_atom_pair, trunk_pair_cond, layout_axes=(-3, -2))
        pair_act = pair_act + gathered
        del gathered

    ref_pos = batch["ref_pos"].to(torch.float32)
    ref_space_uid = batch["ref_space_uid"]
    queries_ref_pos = convert(g.token_atoms_to_queries, ref_pos, layout_axes=(-3, -2))
    queries_ref_space_uid = convert(g.token_atoms_to_queries, ref_space_uid, layout_axes=(-2, -1))
    keys_ref_pos = convert(g.queries_to_keys, queries_ref_pos, layout_axes=(-3, -2))
    keys_ref_space_uid = convert(g.queries_to_keys, ref_space_uid, layout_axes=(-2, -1))  # official quirk

    offsets_valid = (queries_ref_space_uid[:, :, None] == keys_ref_space_uid[:, None, :])[..., None]
    offsets = queries_ref_pos[:, :, None, :] - keys_ref_pos[:, None, :, :]
    pair_act = pair_act + _linear(p, f"{name}_embed_pair_offsets_1", offsets, highest=True) * offsets_valid
    sq_dists = offsets.square().sum(-1)
    pair_act = pair_act + _linear(p, f"{name}_embed_pair_distances_1", 1.0 / (1 + sq_dists[:, :, :, None])) \
        * offsets_valid
    pair_act = pair_act + _linear(p, f"{name}_embed_pair_offsets_valid", offsets_valid.to(torch.float32))

    pair_act2 = _linear(p, f"{name}_pair_mlp_1", torch.relu(pair_act))
    pair_act2 = _linear(p, f"{name}_pair_mlp_2", torch.relu(pair_act2))
    pair_act = pair_act + _linear(p, f"{name}_pair_mlp_3", torch.relu(pair_act2))

    encoder_logits = decoder_logits = encoder_blocks = decoder_blocks = None
    if with_pair_logits:
        conditioning = (queries_mask, keys_mask, queries_single_cond, keys_single_cond)
        encoder = p.child(f"{name}_atom_transformer_encoder")
        encoder_logits = atom_pair_logits(encoder, pair_act, num_blocks=num_blocks, num_head=num_head)
        if with_block_statics:
            encoder_blocks = atom_transformer_static(encoder, *conditioning, num_blocks=num_blocks)
        decoder = p.child(f"{name}_atom_transformer_decoder")
        decoder_logits = atom_pair_logits(decoder, pair_act, num_blocks=num_blocks, num_head=num_head)
        if with_block_statics:
            decoder_blocks = atom_transformer_static(decoder, *conditioning, num_blocks=num_blocks)
    return AtomCrossAttStatic(queries_single_cond, queries_mask, keys_single_cond, keys_mask, pair_act,
                              encoder_logits, decoder_logits, encoder_blocks, decoder_blocks)


@torch.no_grad()
def atom_cross_att_decoder(p: ParamScope, token_act, enc: AtomCrossAttEncoderOutput, batch: Mapping,
                           name: str, *, gathers: AtomCrossAtt | None = None, num_blocks: int = 3,
                           num_head: int = 4, pair_logits=None, block_statics: list | None = None):
    """``atom_cross_att_decoder`` (``atom_cross_attention.py:370-429``).

    ``token_act`` is ``(..., num_tokens, 768)``, with optional leading sample axes. Returns the position
    update ``(..., num_tokens, 24, 3)``.
    ``p`` is ``diffuser/~/diffusion_head`` and ``name`` is ``diffusion`` in official AF3.
    ``pair_logits`` and ``block_statics`` pass the atom transformer's pair logits and fixed block
    conditioning already built (``AtomCrossAttStatic.decoder_pair_logits`` and ``decoder_blocks``).
    """
    g = AtomCrossAtt.from_batch(batch) if gathers is None else gathers
    token_act = _linear(p, f"{name}_project_token_features_for_broadcast", token_act)
    num_token, max_atoms_per_token = g.queries_to_token_atoms.shape
    token_atom_act = token_act[..., None, :].expand(*token_act.shape[:-1], max_atoms_per_token, token_act.shape[-1])
    queries_act = convert(g.token_atoms_to_queries, token_atom_act, layout_axes=(-3, -2))
    queries_act = queries_act + enc.skip_connection
    queries_act = queries_act * enc.queries_mask[..., None]

    queries_act = cross_att_transformer(
        p.child(f"{name}_atom_transformer_decoder"), queries_act, enc.queries_mask, g.queries_to_keys,
        enc.keys_mask, enc.queries_single_cond, enc.keys_single_cond, enc.pair_cond, num_blocks=num_blocks,
        num_head=num_head, pair_logits=pair_logits, block_statics=block_statics)
    queries_act = queries_act * enc.queries_mask[..., None]
    queries_act = _ln(p, f"{name}_atom_features_layer_norm", queries_act)
    queries_position_update = _linear(p, f"{name}_atom_features_to_position_update", queries_act, highest=True)
    return convert(g.queries_to_token_atoms, queries_position_update, layout_axes=(-3, -2))


@torch.no_grad()
def create_target_feat_embedding(p: ParamScope, batch: Mapping, *, dtype=torch.float32,
                                 gathers: AtomCrossAtt | None = None) -> torch.Tensor:
    """``create_target_feat_embedding`` (``model.py:152-180``), 447 channels.

    The target features (63) followed by the per-token output of the ``evoformer_conditioning``
    encoder (384). ``p`` is ``diffuser``.
    """
    target_feat = create_target_feat(batch, append_per_atom_features=False).to(dtype)
    enc = atom_cross_att_encoder(p, batch, "evoformer_conditioning", gathers=gathers)
    return torch.cat([target_feat, enc.token_act], dim=-1).to(dtype)
