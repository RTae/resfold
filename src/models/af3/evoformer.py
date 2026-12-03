"""The Evoformer of official AlphaFold 3: the trunk input embedding and one trunk pass.

A port of ``alphafold3/model/network/evoformer.py:86-356`` at revision c0f97ed (Apache 2.0). One pass
builds the pair and single activations from the 447-channel target features and the previous
pass, adds the relative encoding, the bonds, the templates and the MSA stack to the pair, and then
runs the 48-layer pairformer. The pieces it calls are ported and verified elsewhere:
``features`` (relative encoding, bonds, MSA features), ``templates`` and ``trunk`` (the MSA stack and
the pairformer).

Every function takes the ``ParamScope`` of ``diffuser/evoformer`` and follows the dtype of the target
features. With float32 inputs this is the verification path of ``GlobalConfig.bfloat16='none'``.
BF16 target features run the same code in BF16, as ``bfloat16='all'`` does: Linears cast their
weights to the activation dtype and LayerNorms compute their statistics in float32. Only the float32
path is verified against official AF3. The functions build no autograd graph.

The MSA shuffle is random in official AF3. Here the caller passes the row permutation of the pass,
as ``features.shuffle_msa`` explains.

With ``TrunkOps.offload_whole_trunk`` (step 4 of the bands-with-offload gate) the pass's pair grid lives in a
page-locked host grid. The input embedding builds it one band of rows at a time and stores each band over
the recycled pair's band, and the template module, the MSA stack and the pairformer update it there. The pass
returns the grid as its pair.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass

import torch

from src.kernels.primitives import layer_norm, linear
from src.models.af3.features import (
    MSA,
    contact_matrix,
    create_relative_encoding,
    embed_bonds,
    embed_msa,
    embed_relative_encoding,
)
from src.models.af3.templates import (
    template_embedding,
    template_embedding_from_host,
    template_embedding_streamed,
)
from src.models.af3.trunk import REFERENCE_TRUNK_OPS, TrunkOps
from src.models.af3.weights import ParamScope
from src.runtime.host_grid import HostGrid, HostSlabs
from src.runtime.pair_stream import PairStream
from src.runtime.resfold import BandStream
from src.runtime.residual_pair_stream import ResidualPairStream

__all__ = [
    "EVOFORMER_SCOPE", "EvoformerEmbedding", "embed_pair_to_host", "embed_prev_pair", "embed_process_msa",
    "embed_single", "embed_template_pair", "evoformer", "evoformer_embedding", "seq_pair_embedding",
]

EVOFORMER_SCOPE = "diffuser/evoformer"
# Sub-scopes of the two layer stacks under diffuser/evoformer (evoformer.py:244-246, 334-336).
MSA_STACK_SUBSCOPE = "__layer_stack_no_per_layer/msa_stack"
PAIRFORMER_SUBSCOPE = "__layer_stack_no_per_layer_1/trunk_pairformer"


def _ln(p: ParamScope, sub: str, x):
    """``hm.LayerNorm`` with its defaults: scale, offset, fast variance, 16-bit upcast."""
    return layer_norm(x, p.get(sub, "scale"), p.get(sub, "offset"), fast_variance=True)


@torch.no_grad()
def seq_pair_embedding(p: ParamScope, target_feat, seq_mask):
    """``Evoformer._seq_pair_embedding`` (``evoformer.py:102-126``).

    Returns the pair ``left_single(target_feat)[:, None] + right_single(target_feat)[None]`` and the
    pair mask ``mask[:, None] * mask[None, :]``, both in the dtype of ``target_feat``.
    """
    left_single = linear(target_feat, p.get("left_single", "weights"))[:, None]
    right_single = linear(target_feat, p.get("right_single", "weights"))[None]
    dtype = left_single.dtype
    pair_activations = left_single + right_single
    mask = seq_mask.to(torch.bool)
    pair_mask = (mask[:, None] & mask[None, :]).to(dtype)
    return pair_activations, pair_mask


@torch.no_grad()
def embed_prev_pair(p: ParamScope, pair_activations, prev_pair, *, band_rows: int | None = None):
    """The recycled pair, ``evoformer.py:274-282``: ``prev_embedding(LN(prev_pair))`` is added.

    ``band_rows`` normalizes one band of rows at a time and adds it into ``pair_activations`` in place,
    so the float32 LayerNorm temporaries cover one band, not the grid.
    """
    weights = p.get("prev_embedding", "weights")
    if band_rows is None:
        prev = _ln(p, "prev_embedding_layer_norm", prev_pair.to(pair_activations.dtype))
        return pair_activations + linear(prev, weights)
    for r0 in range(0, pair_activations.shape[0], band_rows):
        rows = slice(r0, r0 + band_rows)
        prev = _ln(p, "prev_embedding_layer_norm", prev_pair[rows].to(pair_activations.dtype))
        pair_activations[rows] += linear(prev, weights)
    return pair_activations


@torch.no_grad()
def embed_pair_to_host(p: ParamScope, batch: Mapping, target_feat, stream: PairStream, *, recycled: bool,
                       max_relative_idx: int = 32, max_relative_chain: int = 2) -> PairStream:
    """The pair of :func:`seq_pair_embedding`, :func:`embed_prev_pair`, ``embed_relative_encoding`` and
    ``embed_bonds``, built one band of rows at a time into the host grid of ``stream``.

    With ``recycled`` the grid holds the recycled pair: each band is loaded, its new values are computed and
    they are stored over it. Without it the recycled pair is zeros, as in the first pass (``model.py:124-128``),
    and a zero band on the device stands for it. Each band adds the terms in the order and with the operations
    of the in-place embedding with bands of ``stream.band_rows`` rows, so it gets the same values.
    """
    n = target_feat.shape[0]
    left = linear(target_feat, p.get("left_single", "weights"))[:, None]
    right = linear(target_feat, p.get("right_single", "weights"))[None]
    dtype = left.dtype
    prev_weights = p.get("prev_embedding", "weights")
    relative_weights = p.get("~_relative_encoding/position_activations", "weights")
    bond_weights = p.get("bond_embedding", "weights")
    contact = contact_matrix(batch, n).to(stream.device, dtype)  # as embed_bonds builds it
    zeros = None
    if not recycled:
        zeros = torch.zeros((min(stream.band_rows, n), n, stream.channels), dtype=stream.dtype, device=stream.device)
    for start, stop, band in stream.update("rows") if recycled else stream.write():
        rows = slice(start, stop)
        prev = band if zeros is None else zeros[:stop - start]
        pair = left[rows] + right
        pair += linear(_ln(p, "prev_embedding_layer_norm", prev.to(dtype)), prev_weights)
        del prev
        pair += linear(create_relative_encoding(batch, max_relative_idx, max_relative_chain, rows=rows).to(dtype),
                       relative_weights)
        pair += linear(contact[rows, :, None], bond_weights)
        band.copy_(pair)
        del pair
    return stream


@torch.no_grad()
def embed_template_pair(p: ParamScope, batch: Mapping, pair_activations, pair_mask, *,
                        ops: TrunkOps = REFERENCE_TRUNK_OPS, inplace: bool = False,
                        template_grid: HostGrid | None = None, template_sum_grid: HostGrid | None = None):
    """``Evoformer._embed_template_pair`` (``evoformer.py:179-206``).

    Templates embed only within a chain: ``multichain_mask`` is ``asym_id[:, None] == asym_id[None, :]``.
    The official PRNG key of this step feeds no computation, so there is none here. ``inplace`` adds
    the template embedding into ``pair_activations``, the same sum without a third pair grid.

    ``pair_activations`` may be a :class:`~src.runtime.host_grid.HostGrid`: the pair then waits in
    host memory while the template module runs, and the result is a new pair on the device of
    ``pair_mask``, with the same values (:func:`.templates.template_embedding_from_host`). It needs
    ``ops.band_rows``. It may also be a :class:`~src.runtime.pair_stream.PairStream` of the streamed
    stacks (``ops.offload_whole_trunk``): the embedding is then added into its grid, ``template_grid``
    holds the template activations and ``template_sum_grid`` the template sum with ``ops.template_sum_in_host``
    (:func:`.templates.template_embedding_streamed`).
    """
    dtype = pair_activations.dtype
    asym_id = batch["asym_id"]
    multichain_mask = (asym_id[:, None] == asym_id[None, :]).to(dtype)
    if isinstance(pair_activations, BandStream):
        return template_embedding_streamed(
            p.child("template_embedding"), pair_activations, batch["template_aatype"],
            batch["template_atom_positions"], batch["template_atom_mask"], pair_mask, multichain_mask, ops=ops,
            act_grid=template_grid, sum_grid=template_sum_grid)
    if isinstance(pair_activations, HostGrid):
        return template_embedding_from_host(
            p.child("template_embedding"), pair_activations, batch["template_aatype"],
            batch["template_atom_positions"], batch["template_atom_mask"], pair_mask, multichain_mask, ops=ops)
    template_act = template_embedding(
        p.child("template_embedding"), pair_activations, batch["template_aatype"],
        batch["template_atom_positions"], batch["template_atom_mask"], pair_mask, multichain_mask, ops=ops)
    return pair_activations.add_(template_act) if inplace else pair_activations + template_act


@torch.no_grad()
def embed_process_msa(p: ParamScope, msa: MSA, pair_activations, pair_mask, target_feat, *,
                      permutation, num_msa: int = 1024, ops: TrunkOps = REFERENCE_TRUNK_OPS):
    """``Evoformer._embed_process_msa`` (``evoformer.py:208-250``). Returns the pair only.

    The MSA is shuffled with ``permutation``, truncated to ``num_msa`` rows and embedded
    (``features.embed_msa``), then the 4-layer MSA stack updates the pair. The stack's MSA output is
    discarded, as in the official model. The stack takes the MSA out of a list (``stacks.gpu.msa_holder``), so
    only each block's new MSA lives during its pair updates.
    """
    msa_activations, msa_mask = embed_msa(p, msa, target_feat, permutation=permutation, num_msa=num_msa)
    held = [msa_activations]  # a tensor argument would live in each torch.no_grad wrapper until the stack returns
    del msa_activations
    _, pair_activations = ops.msa_stack(p.params, held, pair_activations, msa_mask, pair_mask,
                                        scope=p.full_scope(MSA_STACK_SUBSCOPE))
    return pair_activations


@torch.no_grad()
def embed_single(p: ParamScope, target_feat, prev_single):
    """The single activations, ``evoformer.py:305-317``.

    ``single_activations(target_feat) + prev_single_embedding(LN(prev_single))``.
    """
    single_activations = linear(target_feat, p.get("single_activations", "weights"))
    prev = _ln(p, "prev_single_embedding_layer_norm", prev_single.to(single_activations.dtype))
    return single_activations + linear(prev, p.get("prev_single_embedding", "weights"))


@dataclass(frozen=True)
class EvoformerEmbedding:
    """The pairformer's inputs, as ``Evoformer.__call__`` builds them before ``evoformer.py:319``."""

    pair: torch.Tensor | BandStream  # (N, N, 128), or the stream of its host grid / residual pair stream
    single: torch.Tensor  # (N, 384)
    pair_mask: torch.Tensor  # (N, N), activation dtype
    seq_mask: torch.Tensor  # (N,), activation dtype


@torch.no_grad()
def evoformer_embedding(p: ParamScope, batch: Mapping, prev: Mapping, target_feat, *, permutation,
                        num_msa: int = 1024, max_relative_idx: int = 32, max_relative_chain: int = 2,
                        ops: TrunkOps = REFERENCE_TRUNK_OPS, release_prev: bool = False,
                        host_grid: HostGrid | None = None, template_grid: HostGrid | None = None,
                        template_sum_grid: HostGrid | None = None,
                        slabs: HostSlabs | None = None,
                        pair_stream: ResidualPairStream | None = None) -> EvoformerEmbedding:
    """``Evoformer.__call__`` up to the pairformer stack (``evoformer.py:252-317``).

    ``prev`` holds the previous pass's ``pair`` ``(N, N, 128)`` and ``single`` ``(N, 384)``, zeros
    in the first pass. ``permutation`` is the MSA row order of this pass. The order of the steps
    is the official one: sequence pair, recycled pair, relative encoding, bonds, templates, MSA
    stack, then the single activations. ``release_prev`` removes ``pair`` from ``prev`` once it is
    embedded, so the rest of the pass does not keep it. The caller then passes a dict of its own.

    With ``ops.offload_whole_template`` the pair moves into a host grid before the template module and comes back
    from it with the template embedding added (:func:`embed_template_pair`). The pair's device memory is
    free while the module runs. ``host_grid`` is an open ``[N, N, 128]`` grid of the pair's dtype that the
    caller reuses over the passes (``model.recycle_trunk``). Without it the call makes its own and closes it.

    With ``ops.offload_whole_trunk`` the pair lives in ``host_grid`` (:func:`_evoformer_embedding_to_host`), and
    the embedding's pair is a :class:`~src.runtime.pair_stream.PairStream` of it. ``template_grid`` then
    holds the template activations, ``template_sum_grid`` the template sum (``ops.template_sum_in_host``), and
    ``slabs``, a :class:`~src.runtime.host_grid.HostSlabs` of the grid's size, operand ``b`` of the tile schedule: the
    stream carries it to every triangle multiplication of the MSA stack and the pairformer (``stacks.host``), and the
    template module's stream carries none.
    """
    num_residues = target_feat.shape[0]
    if tuple(batch["aatype"].shape) != (num_residues,):
        raise ValueError(f"aatype {tuple(batch['aatype'].shape)} does not match {num_residues} tokens")
    if slabs is not None and not ops.offload_whole_trunk:
        raise ValueError("the slabs of operand b ride on the pair stream of ops.offload_whole_trunk, which is not set")
    if ops.offload_whole_trunk:
        return _evoformer_embedding_to_host(p, batch, prev, target_feat, permutation=permutation, num_msa=num_msa,
                                            max_relative_idx=max_relative_idx,
                                            max_relative_chain=max_relative_chain, ops=ops,
                                            release_prev=release_prev, host_grid=host_grid,
                                            template_grid=template_grid, template_sum_grid=template_sum_grid,
                                            slabs=slabs, pair_stream=pair_stream)
    dtype = target_feat.dtype
    pair, pair_mask = seq_pair_embedding(p, target_feat, batch["seq_mask"])
    # seq_pair_embedding made pair, so the banded embeddings may add into it in place.
    pair = embed_prev_pair(p, pair, prev.pop("pair") if release_prev else prev["pair"], band_rows=ops.band_rows)
    pair = embed_relative_encoding(p, batch, pair, max_relative_idx=max_relative_idx,
                                   max_relative_chain=max_relative_chain, band_rows=ops.band_rows)
    pair = embed_bonds(p, batch, pair, band_rows=ops.band_rows)
    if ops.offload_whole_template:
        grid = host_grid if host_grid is not None else HostGrid(num_residues, pair.shape[-1], pair.dtype,
                                                                pin=pair.is_cuda)
        try:
            grid.copy_from_dense(pair)  # returns after the copy, so the pair's device memory is free below
            del pair
            pair = embed_template_pair(p, batch, grid, pair_mask, ops=ops)
        finally:
            if host_grid is None:
                grid.close()
    else:
        pair = embed_template_pair(p, batch, pair, pair_mask, ops=ops, inplace=ops.band_rows is not None)
    pair = embed_process_msa(p, MSA.from_batch(batch), pair, pair_mask, target_feat, permutation=permutation,
                             num_msa=num_msa, ops=ops)
    single = embed_single(p, target_feat, prev["single"])
    return EvoformerEmbedding(pair, single, pair_mask, batch["seq_mask"].to(dtype))


@torch.no_grad()
def _evoformer_embedding_to_host(p: ParamScope, batch: Mapping, prev: Mapping, target_feat, *, permutation,
                                 num_msa: int, max_relative_idx: int, max_relative_chain: int, ops: TrunkOps,
                                 release_prev: bool, host_grid: HostGrid | None, template_grid: HostGrid | None,
                                 template_sum_grid: HostGrid | None = None,
                                 slabs: HostSlabs | None = None,
                                 pair_stream: ResidualPairStream | None = None) -> EvoformerEmbedding:
    """:func:`evoformer_embedding` with the pair grid in host memory (``ops.offload_whole_trunk``).

    ``host_grid`` is the pass's ``[N, N, 128]`` grid of the target features' dtype. ``prev['pair']`` is that
    grid, which then holds the recycled pair, or ``None`` for a recycled pair of zeros, or a tensor, which is
    first written into the grid. The input embedding stores its bands over the recycled pair
    (:func:`embed_pair_to_host`). The template module, with ``template_grid`` for its activations, and the MSA
    stack then update the grid. Without ``host_grid`` the call makes a grid, and the embedding's pair holds it:
    the caller closes it. When ``pair_stream`` (:class:`~src.runtime.residual_pair_stream.ResidualPairStream`) is
    supplied, it holds the pair across passes directly instead of a ``HostGrid``.
    """
    n, dtype, device = target_feat.shape[0], target_feat.dtype, target_feat.device
    pair_channels = p.get("left_single", "weights").shape[-1]
    if pair_stream is not None:
        if (pair_stream.n, pair_stream.channels, pair_stream.dtype) != (n, pair_channels, dtype):
            raise ValueError(f"the pair stream must be [{n}, {n}, {pair_channels}] {dtype}, got "
                             f"[{pair_stream.n}, {pair_stream.n}, {pair_stream.channels}] {pair_stream.dtype}")
        prev_pair = prev.pop("pair") if release_prev else prev["pair"]
        if isinstance(prev_pair, ResidualPairStream) and prev_pair is not pair_stream:
            raise ValueError("a recycled residual stream must be the pass's own stream")
        if isinstance(prev_pair, torch.Tensor):
            pair_stream.initialize_from_tensor(prev_pair, band_rows=ops.band_rows)
        recycled = prev_pair is not None
        del prev_pair
        stream = pair_stream
        embed_pair_to_host(p, batch, target_feat, stream, recycled=recycled, max_relative_idx=max_relative_idx,
                           max_relative_chain=max_relative_chain)
        mask = batch["seq_mask"].to(torch.bool)
        pair_mask = (mask[:, None] & mask[None, :]).to(dtype)
        embed_template_pair(p, batch, stream, pair_mask, ops=ops, template_grid=template_grid,
                            template_sum_grid=template_sum_grid)
        embed_process_msa(p, MSA.from_batch(batch), stream, pair_mask, target_feat, permutation=permutation,
                          num_msa=num_msa, ops=ops)
        single = embed_single(p, target_feat, prev["single"])
        return EvoformerEmbedding(stream, single, pair_mask, batch["seq_mask"].to(dtype))
    grid = host_grid if host_grid is not None else HostGrid(n, pair_channels, dtype, pin=device.type == "cuda")
    try:
        if (grid.n, grid.channels, grid.dtype) != (n, pair_channels, dtype):
            raise ValueError(f"the pair grid must be [{n}, {n}, {pair_channels}] {dtype}, got "
                             f"[{grid.n}, {grid.n}, {grid.channels}] {grid.dtype}")
        prev_pair = prev.pop("pair") if release_prev else prev["pair"]
        if isinstance(prev_pair, HostGrid) and prev_pair is not grid:
            raise ValueError("a recycled pair in host memory must be the pass's own grid")
        if isinstance(prev_pair, torch.Tensor):
            # The in-place embedding casts the recycled rows to the pair's dtype, so the grid takes that cast.
            grid.copy_from_dense(prev_pair.to(dtype).contiguous())
        recycled = prev_pair is not None
        del prev_pair
        stream = PairStream(grid, device, ops.band_rows, prefetch_depth=ops.copy.depth("trunk"), slabs=slabs)
        embed_pair_to_host(p, batch, target_feat, stream, recycled=recycled, max_relative_idx=max_relative_idx,
                           max_relative_chain=max_relative_chain)
        mask = batch["seq_mask"].to(torch.bool)
        pair_mask = (mask[:, None] & mask[None, :]).to(dtype)  # as seq_pair_embedding builds it
        embed_template_pair(p, batch, stream, pair_mask, ops=ops, template_grid=template_grid,
                            template_sum_grid=template_sum_grid)
        embed_process_msa(p, MSA.from_batch(batch), stream, pair_mask, target_feat, permutation=permutation,
                          num_msa=num_msa, ops=ops)
        single = embed_single(p, target_feat, prev["single"])
    except BaseException:
        if host_grid is None:
            grid.close()
        raise
    return EvoformerEmbedding(stream, single, pair_mask, batch["seq_mask"].to(dtype))


@torch.no_grad()
def evoformer(p: ParamScope, batch: Mapping, prev: Mapping, target_feat, *, permutation, num_msa: int = 1024,
              max_relative_idx: int = 32, max_relative_chain: int = 2,
              num_pairformer_layers: int | None = None, ops: TrunkOps = REFERENCE_TRUNK_OPS,
              release_prev: bool = False, host_grid: HostGrid | None = None, template_grid: HostGrid | None = None,
              template_sum_grid: HostGrid | None = None, slabs: HostSlabs | None = None,
              pair_stream: ResidualPairStream | None = None) -> dict[str, torch.Tensor]:
    """``Evoformer.__call__`` (``evoformer.py:252-356``): one trunk pass.

    Returns ``{'single', 'pair', 'target_feat'}`` in the activation dtype. ``p`` is the
    ``diffuser/evoformer`` scope. ``num_pairformer_layers`` runs only the first layers, for tests.
    ``release_prev``, ``host_grid``, ``template_grid``, ``template_sum_grid`` and ``slabs`` are those of
    :func:`evoformer_embedding`. With ``ops.offload_whole_trunk`` the pair is the pass's
    :class:`~src.runtime.host_grid.HostGrid` (or ``pair_stream`` when given).
    """
    emb = evoformer_embedding(p, batch, prev, target_feat, permutation=permutation, num_msa=num_msa,
                              max_relative_idx=max_relative_idx, max_relative_chain=max_relative_chain, ops=ops,
                              release_prev=release_prev, host_grid=host_grid, template_grid=template_grid,
                              template_sum_grid=template_sum_grid, slabs=slabs, pair_stream=pair_stream)
    try:
        pair, single = ops.pairformer_stack(p.params, emb.pair, emb.single, emb.pair_mask, emb.seq_mask,
                                            scope=p.full_scope(PAIRFORMER_SUBSCOPE), num_layers=num_pairformer_layers)
    except BaseException:
        if isinstance(emb.pair, ResidualPairStream):
            if pair_stream is None:
                emb.pair.close()
        elif isinstance(emb.pair, PairStream) and host_grid is None:
            emb.pair.grid.close()
        raise
    if isinstance(pair, PairStream) and not isinstance(pair, ResidualPairStream):
        pair = pair.grid  # the stream's ring buffers go with the stream
    num_residues = target_feat.shape[0]
    shape = (pair.n, pair.n) if isinstance(pair, (HostGrid, ResidualPairStream)) else tuple(pair.shape[:2])
    if shape != (num_residues, num_residues) or single.shape[0] != num_residues:
        raise ValueError(f"unexpected trunk shapes {shape} and {tuple(single.shape)}")
    return {"single": single, "pair": pair, "target_feat": target_feat}
