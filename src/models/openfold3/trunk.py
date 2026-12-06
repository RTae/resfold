"""The OpenFold3 v0.5.0 trunk on the shared stacks of ``src.stacks``: the token embedding, the template module, the
MSA module, the pairformer and the recycling (``benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:175-325``).

The block orders, the in-place updates and their memory live in ``stacks.gpu``. This module names OpenFold3's
conventions (``OPENFOLD3_TRUNK_CONVENTIONS``) and wires the parts that only OpenFold3 has. Every tensor here is one
example without a batch axis: tokens ``[N, ...]``, the pair ``[N, N, C]``, the MSA ``[S, N, C]``.

Inference has no padded token, so the token mask is all ones and the native transition masks of the pair, single and
template stacks change nothing. Only the MSA transition takes its mask (``msa_module.py:167,219-228``). ``trunk``
refuses a batch with a padded token.

Every matrix product over the pair grid runs in bands of ``policy.band_rows`` rows, in every mode (``bands``).
"""

from __future__ import annotations

from collections.abc import Callable, Iterator

import torch
import torch.nn.functional as F

from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.models.openfold3 import bind
from src.models.openfold3.atom_attention import _linear
from src.models.openfold3.atom_attention import layer_norm as _layer_norm
from src.models.openfold3.bands import banded, row_bands
from src.models.openfold3.config import V050, OpenFold3Config, OpenFold3Release
from src.models.openfold3.offload import PairRows
from src.models.openfold3.weights import OpenFold3Params, ParamScope
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid, HostSlabs, lockstep
from src.runtime.memory import release_cached_blocks
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.runtime.residual_pair_stream import ResidualPairStream
from src.stacks import gpu, host
from src.stacks.conventions import TrunkConventions

__all__ = ["OPENFOLD3_TRUNK_CONVENTIONS", "Draws", "trunk_conventions", "embed_tokens", "input_rows", "msa_embedding", "msa_rows",
           "relative_encoding", "template_embedding", "token_pair_rows", "trunk", "unbatch"]

def trunk_conventions(release: OpenFold3Release) -> TrunkConventions:
    """OpenFold3's numerics and conventions of the trunk blocks for ``release``. Only the ending node's bias differs
    between the releases (``config.OpenFold3Release``). ``bias_from_untransposed=False`` needs the shared change S-B1.
    """
    return TrunkConventions(
        triangle_multiplication_fast_variance=False, triangle_attention_fast_variance=False, key_mask_swapped=False,
        bias_from_untransposed=release.ending_bias_from_untransposed, triangle_mask_mode="additive",
        transition_fast_variance=False, single_logits_fast_variance=False, single_attention_fast_variance=False,
        single_attention_mask_mode="additive", outer_product_mean_fast_variance=False,
        outer_product_mean_normalization="bias_then_divide", msa_attention_fast_variance=False,
        msa_mask_mode="pair_additive", msa_transition_masked=True, skip_last_msa_update=True,
        msa_block_order="opm_first")


# The conventions of v0.5.0. Every LayerNorm is torch's two-pass LayerNorm
# (benchmarks-models/openfold3/openfold3/core/model/primitives/normalization.py:54-78). Triangle attention keeps the key mask
# unswapped and adds -1e9 at a masked key (benchmarks-models/openfold3/openfold3/core/model/layers/triangular_attention.py:163); in
# v0.5.0 the ending node takes its bias from the untransposed grid (triangular_attention.py:166-169). The MSA averaging masks
# key j of query i with the token pair mask (benchmarks-models/openfold3/openfold3/core/model/layers/msa.py:578). The MSA transition
# multiplies its update by the MSA mask, and the last MSA block skips the MSA update
# (benchmarks-models/openfold3/openfold3/core/model/latent/msa_module.py:130-133,167,191).
OPENFOLD3_TRUNK_CONVENTIONS = trunk_conventions(V050)

FLOAT32_POLICY = FastPolicy(backend="torch", dtype=torch.float32)


def unbatch(batch: dict) -> dict:
    """The batch of one example without its leading batch axis of size 1."""
    out = {}
    for key, value in batch.items():
        if isinstance(value, torch.Tensor) and value.ndim >= 1:
            if value.shape[0] != 1:
                raise ValueError(f"batch[{key!r}] has batch size {value.shape[0]}, the port folds one example")
            value = value[0]
        out[key] = value
    return out


def _one_hot_offsets(offset, condition, clip: int):
    """``relpos`` of ``benchmarks-models/openfold3/openfold3/core/utils/relpos.py:132-175`` without cyclic offsets."""
    clipped = torch.clamp(offset + clip, min=0, max=2 * clip)
    final = torch.where(condition, clipped, torch.full_like(clipped, 2 * clip + 1))
    return F.one_hot(final.long(), 2 * clip + 2)


def relative_encoding(batch: dict, max_relative_idx: int = 32, max_relative_chain: int = 2, *,
                      rows: slice | None = None) -> torch.Tensor:
    """``relpos_complex`` (``benchmarks-models/openfold3/openfold3/core/utils/relpos.py:108-204``): ``[N, N, 139]`` float32,
    or its ``rows`` only.

    A batch that marks a cyclic token is refused: the port does not implement the cyclic offsets (``relpos.py:20-105``).
    """
    cyclic = batch.get("cyclic_mask")
    if cyclic is not None and bool(cyclic.any()):
        raise NotImplementedError("cyclic peptides (cyclic_mask) are not ported")
    rows = slice(None) if rows is None else rows
    res, asym, entity, sym, tok = (batch[k].long() for k in ("residue_index", "asym_id", "entity_id", "sym_id",
                                                              "token_index"))
    same_chain = asym[rows, None] == asym[None, :]
    same_res = res[rows, None] == res[None, :]
    same_entity = entity[rows, None] == entity[None, :]
    rel_pos = _one_hot_offsets(res[rows, None] - res[None, :], same_chain, max_relative_idx)
    rel_token = _one_hot_offsets(tok[rows, None] - tok[None, :], same_chain & same_res, max_relative_idx)
    rel_chain = _one_hot_offsets(sym[rows, None] - sym[None, :], same_entity, max_relative_chain)
    return torch.cat([rel_pos, rel_token, same_entity[..., None], rel_chain], dim=-1).float()


def s_input_features(a: torch.Tensor, batch: dict) -> torch.Tensor:
    """``s_input`` ``[N, 449]``: the atom encoder's token output, then restype, profile and the deletion mean
    (``benchmarks-models/openfold3/openfold3/core/model/feature_embedders/input_embedders.py:142-150``)."""
    return torch.cat([a, batch["restype"].to(a.dtype), batch["profile"].to(a.dtype),
                      batch["deletion_mean"].to(a.dtype)[:, None]], dim=-1)


def input_rows(value: torch.Tensor, rows: slice, device) -> torch.Tensor:
    """Rows ``rows`` of a batch input over the token pairs (``offload.PAIR_INPUTS``) as a new tensor on ``device``.
    With the trunk phase the input stays in host memory (``offload.place_batch``). Every mode copies the band, also
    from the device, so every product reads a new band with the same shape, strides and alignment."""
    return value[rows].to(device, copy=True)


def token_pair_rows(params: OpenFold3Params, s_input: torch.Tensor, batch: dict):
    """The rows of ``z_init`` of ``InputEmbedderAllAtom`` (``input_embedders.py:153-174``): a function of a slice of
    rows, each row computed on its own."""
    p = params.scope("input_embedder")
    z_i, z_j = _linear(s_input, p, "linear_z_i"), _linear(s_input, p, "linear_z_j")
    if "token_bonds" in batch:
        bonds = batch["token_bonds"]

        def rows_of(rows: slice) -> torch.Tensor:
            z = z_i[rows, None, :] + z_j[None, :, :]
            z = z + _linear(relative_encoding(batch, rows=rows).to(z.dtype), p, "linear_relpos")
            return z + _linear(input_rows(bonds, rows, z.device)[:, :, None].to(z.dtype), p, "linear_token_bonds")

        return rows_of

    edges = batch["token_bond_edges"]
    values = batch.get("token_bond_values")
    if values is not None and values.ndim == 0:
        # Restores shape (1,) when openfold_batch_collator's squeeze(-1) + unbatch collapses E=1 bonds to 0-D.
        values = values.reshape(1)
    n = s_input.shape[0]

    def rows_of_sparse(rows: slice) -> torch.Tensor:
        z = z_i[rows, None, :] + z_j[None, :, :]
        z = z + _linear(relative_encoding(batch, rows=rows).to(z.dtype), p, "linear_relpos")
        start, stop, step = rows.indices(n)
        if step != 1:
            raise ValueError("strided row slices are not supported for sparse token_bond_edges")
        r = max(0, stop - start)
        bond_band = torch.zeros((r, n), dtype=z.dtype, device=z.device)
        if edges.numel() > 0 and r > 0:
            u = edges[:, 0].long()
            sel = (u >= start) & (u < stop)
            if bool(sel.any()):
                u_sub = (u[sel] - start).to(z.device)
                v_sub = edges[sel, 1].long().to(z.device)
                val = (
                    torch.ones(u_sub.shape[0], dtype=z.dtype, device=z.device)
                    if values is None
                    else values[sel].to(device=z.device, dtype=z.dtype)
                )
                bond_band[u_sub, v_sub] = val
        return z + _linear(bond_band[:, :, None], p, "linear_token_bonds")

    return rows_of_sparse


def embed_tokens(params: OpenFold3Params, s_input: torch.Tensor, batch: dict, *,
                 band_rows: int | None = None) -> tuple[torch.Tensor, torch.Tensor]:
    """``s_init`` and ``z_init`` of ``InputEmbedderAllAtom`` from ``s_input`` (``input_embedders.py:153-174``), the
    pair in bands of ``band_rows`` rows."""
    s = _linear(s_input, params.scope("input_embedder"), "linear_s")
    return s, banded(token_pair_rows(params, s_input, batch), s_input.shape[0], band_rows)


def template_pair_features(params: OpenFold3Params, batch: dict, index: int, rows: slice | None = None) -> torch.Tensor:
    """``TemplatePairEmbedderAllAtom._embed_feats`` of template ``index``: ``[N, N, c_t]``, or its ``rows`` only
    (``benchmarks-models/openfold3/openfold3/core/model/feature_embedders/template_embedders.py:70-114``)."""
    p = params.scope("template_embedder.template_pair_embedder")
    rows = slice(None) if rows is None else rows
    asym = batch["asym_id"]
    same_chain = (asym[rows, None] == asym[None, :])[..., None]
    beta = batch["template_pseudo_beta_mask"][index]
    frame = batch["template_backbone_frame_mask"][index]
    beta_pair = (beta[rows, None] * beta[None, :])[..., None] * same_chain
    frame_pair = (frame[rows, None] * frame[None, :])[..., None] * same_chain
    if "template_distogram" not in batch and "template_unit_vector" not in batch:
        flag = batch.get("template_pair_zero")
        if flag is None or flag.numel() == 0 or not bool(flag.bool().all().item()):
            raise KeyError("template_distogram")
        dtype = torch.float32
        restype = batch["template_restype"][index].to(dtype)
        n = restype.shape[0]
        start, stop, step = rows.indices(n)
        if step != 1:
            raise ValueError("strided row slices are not supported for compact template_pair_features")
        r = max(0, stop - start)
        a = _linear(beta_pair.to(dtype), p, "pseudo_beta_mask_linear")
        a = a + _linear(restype[rows, None, :].expand(r, n, -1), p, "aatype_linear_1")
        a = a + _linear(restype[None, :, :].expand(r, n, -1), p, "aatype_linear_2")
        return a + _linear(frame_pair.to(dtype), p, "backbone_mask_linear")

    dtype = batch["template_unit_vector"].dtype
    unit = input_rows(batch["template_unit_vector"][index], rows, asym.device)
    restype = batch["template_restype"][index].to(dtype)
    n = restype.shape[0]
    r = unit.shape[0]
    a = _linear(input_rows(batch["template_distogram"][index], rows, asym.device), p, "dgram_linear")
    a = a + _linear(beta_pair.to(dtype), p, "pseudo_beta_mask_linear")
    a = a + _linear(restype[rows, None, :].expand(r, n, -1), p, "aatype_linear_1")
    a = a + _linear(restype[None, :, :].expand(r, n, -1), p, "aatype_linear_2")
    for axis, name in enumerate(("x_linear", "y_linear", "z_linear")):
        a = a + _linear(unit[..., axis:axis + 1], p, name)
    return a + _linear(frame_pair.to(dtype), p, "backbone_mask_linear")


def _template_scopes(params: OpenFold3Params):
    """The template module's scope, its pair embedder, its stack and the stack's blocks."""
    p = params.scope("template_embedder")
    stack = p.child("template_pair_stack")
    return p, p.child("template_pair_embedder"), stack, [bind.template_block(stack.child(f"blocks.{k}"))
                                                          for k in range(stack.count("blocks"))]


def _template_input(params: OpenFold3Params, batch: dict, embedder: ParamScope, index: int, z_rows, rows: slice):
    """Rows ``rows`` of template ``index``'s stack input from the same rows ``z_rows`` of the pair: the projected pair
    plus the template features (``template_module.py:601-712``)."""
    return (_linear(_layer_norm(z_rows, embedder, "layer_norm_z"), embedder, "linear_z")
            + template_pair_features(params, batch, index, rows))


def template_embedding(params: OpenFold3Params, batch: dict, z, pair_mask: torch.Tensor, *,
                       policy: FastPolicy = FLOAT32_POLICY) -> torch.Tensor:
    """``TemplateEmbedderAllAtom`` (``benchmarks-models/openfold3/openfold3/core/model/latent/template_module.py:601-712``).

    Every template slot counts, also an empty one: native averages over all of them without a template mask
    (``template_module.py:678,708``). The templates run one at a time and their sum accumulates. The products over
    the pair grid run in bands of ``policy.band_rows`` rows. Each slot builds its stack input from the bands of the
    pair ``z``, on the device or in a ``HostGrid`` (the offload's ``template`` phase).
    """
    conventions = trunk_conventions(params.release)
    p, embedder, stack, blocks = _template_scopes(params)
    n, band_rows, device = pair_mask.shape[0], policy.band_rows, pair_mask.device
    count = batch["template_restype"].shape[0]
    total = None
    for index in range(count):
        with PairRows(z, band_rows, device) as z_rows:
            t = banded(lambda rows: _template_input(params, batch, embedder, index, z_rows(rows), rows), n, band_rows)
        t = t.to(policy.dtype).contiguous()
        for w in blocks:
            t = gpu.pairformer_iteration(w, t, pair_mask, policy=policy, conventions=conventions, inplace=True)
        t = _layer_norm(t.float(), stack, "layer_norm")
        total = t if total is None else total + t
        del t
    return banded(lambda rows: _linear(torch.relu(total[rows] / count), p, "linear_t"), n, band_rows)


def _template_embedding_streamed(params: OpenFold3Params, batch: dict, pair: PairStream, pair_mask, *,
                                 policy: FastPolicy, act: PairStream, total: PairStream, chained: bool) -> None:
    """:func:`template_embedding` with the pair and the template activations in host memory (the offload's ``trunk``
    phase), added into the pair's grid. ``act`` streams a ``[N, N, c_t]`` grid of the stack's dtype and ``total`` a
    float32 one, the slots' sum. Each band runs the operations of :func:`template_embedding` on the same rows, and
    the template stack runs on the streamed stacks, so the pair gets the same values."""
    conventions = trunk_conventions(params.release)
    p, embedder, stack, blocks = _template_scopes(params)
    count = batch["template_restype"].shape[0]
    for index in range(count):
        for (start, stop, z_band), (_, _, t_band) in lockstep(pair.read(), act.write()):
            t_band.copy_(_template_input(params, batch, embedder, index, z_band.float(), slice(start, stop)))
        for w in blocks:
            host.pairformer_iteration(w, act, pair_mask, policy=policy, conventions=conventions, chained=chained)
        for (_, _, t_band), (_, _, s_band) in lockstep(act.read(), total.write() if index == 0 else total.update()):
            normed = _layer_norm(t_band.float(), stack, "layer_norm")
            if index == 0:
                s_band.copy_(normed)
            else:
                torch.add(s_band, normed, out=s_band)
            del normed
    for (_, _, s_band), (_, _, z_band) in lockstep(total.read(), pair.update()):
        z_band.copy_(z_band.float() + _linear(torch.relu(s_band / count), p, "linear_t"))


class Draws:
    """The random draws of the MSA row selection and of the sampler: replayed from a native record, or new.

    ``replay`` is an iterator of the native draws in call order (``_common.Draws`` of the parity tools). Without it,
    each draw comes from ``generator``, as native draws from the global generator.
    """

    def __init__(self, replay: Iterator[torch.Tensor] | None = None, generator: torch.Generator | None = None):
        self.replay, self.generator = replay, generator

    def _next(self, expected_shape) -> torch.Tensor:
        value = next(self.replay)
        if tuple(value.shape) != tuple(expected_shape):
            raise ValueError(f"the replayed draw has shape {tuple(value.shape)}, expected {tuple(expected_shape)}")
        return value

    def randint(self, low: int, high: int) -> int:
        if self.replay is not None:
            return int(self._next((1,))[0])
        device = None if self.generator is None else self.generator.device
        return int(torch.randint(low, high, (1,), generator=self.generator, device=device)[0])

    def randperm(self, n: int) -> torch.Tensor:
        if self.replay is not None:
            return self._next((n,)).long()
        device = None if self.generator is None else self.generator.device
        return torch.randperm(n, generator=self.generator, device=device)

    def randn(self, shape, *, device=None) -> torch.Tensor:
        """A normal draw of ``shape``. A replayed draw keeps its float32 values and moves to ``device``."""
        if self.replay is not None:
            return self._next(tuple(shape)).float().to(device)
        if self.generator is None:
            return torch.randn(tuple(shape), device=device)
        return torch.randn(tuple(shape), generator=self.generator, device=self.generator.device).to(device)


def msa_rows(msa_mask: torch.Tensor, num: int, draws: Draws) -> torch.Tensor:
    """The rows that ``MSAModuleEmbedder._subsample_all_msa`` keeps (``input_embedders.py:354-419,541-563``).

    Native draws the row count first, ``randint(num, num + 1)`` with the config's minimum and maximum 1024
    (``model_config.py:259-261``), then a permutation of the valid rows when there are enough of them, or of the
    invalid rows that fill up the count.
    """
    count = draws.randint(num, num + 1)
    valid = msa_mask.sum(dim=-1) > 0
    valid_idx, invalid_idx = valid.nonzero().reshape(-1), (~valid).nonzero().reshape(-1)
    if valid_idx.numel() >= count:
        return valid_idx[draws.randperm(valid_idx.numel()).to(valid_idx.device)][:count]
    if invalid_idx.numel() > 0:
        take = count - valid_idx.numel()
        return torch.cat([valid_idx, invalid_idx[draws.randperm(invalid_idx.numel()).to(invalid_idx.device)][:take]])
    return valid_idx


def msa_embedding(params: OpenFold3Params, batch: dict, s_input: torch.Tensor, rows: torch.Tensor):
    """``MSAModuleEmbedder.forward`` (``input_embedders.py:489-570``) on the selected ``rows``: ``(m, msa_mask)``."""
    p = params.scope("msa_module_embedder")
    dev = s_input.device
    if "msa" in batch:
        msa_t = batch["msa"]
        msa = msa_t.index_select(0, rows.to(msa_t.device)).to(device=dev, dtype=s_input.dtype)
    else:
        msa_idx_t = batch["msa_index"]
        idx_rows = msa_idx_t.index_select(0, rows.to(msa_idx_t.device)).to(device=dev, dtype=torch.long)
        msa = F.one_hot(idx_rows, 32).to(s_input.dtype)
    hd_t = batch["has_deletion"]
    dv_t = batch["deletion_value"]
    mm_t = batch["msa_mask"]
    has_del = hd_t.index_select(0, rows.to(hd_t.device)).to(device=dev, dtype=s_input.dtype)[..., None]
    del_val = dv_t.index_select(0, rows.to(dv_t.device)).to(device=dev, dtype=s_input.dtype)[..., None]
    feat = torch.cat([msa, has_del, del_val], dim=-1)
    m = _linear(feat, p, "linear_m") + _linear(s_input, p, "linear_s_input")[None]
    return m, mm_t.index_select(0, rows.to(mm_t.device)).to(device=dev, dtype=s_input.dtype)


def msa_blocks(params: OpenFold3Params):
    stack = params.scope("msa_module")
    return [bind.msa_block(stack.child(f"blocks.{k}")) for k in range(stack.count("blocks"))]


def pairformer_blocks(params: OpenFold3Params, scope: str = "pairformer_stack"):
    stack = params.scope(scope)
    return [bind.pairformer_block(stack.child(f"blocks.{k}")) for k in range(stack.count("blocks"))]


def trunk(params: OpenFold3Params, batch: dict, s_input: torch.Tensor, *, num_passes: int | None = None,
          draws: Draws | None = None, policy: FastPolicy = FLOAT32_POLICY, config: OpenFold3Config = OpenFold3Config(),
          on_stage: Callable[[str, int, object], None] | None = None, offload: tuple = (),
          prefetch_depth: int = DEFAULT_PREFETCH_DEPTH, residual_pair_format: str | None = None,
          residual_read_only_hi_bypass: bool | None = None, residual_pair_hi_placement: str = "gpu",
          residual_pair_backend: str | None = None, trimul_tiles: bool = False) -> tuple:
    """``OpenFold3.run_trunk`` after the input embedder (``model.py:208-325``). Returns ``(s, z)`` in float32.

    ``num_passes`` is ``num_recycles + 1`` by default (``model.py:226``, ``model_config.py:178``). ``on_stage`` sees
    each stage's output, for the parity tests. ``offload`` holds phases of the whole-run offload (``offload``): with
    ``"template"`` each pass's pair waits in a ``HostGrid`` while the template module runs. With ``"trunk"`` the pair
    lives in a ``HostGrid`` for the whole trunk, and ``z`` is that open grid, which the caller closes; ``"chained"``
    then chains the round trips of the pairformer stacks, and each pass over a grid loads ``prefetch_depth`` bands
    ahead (:class:`~src.runtime.pair_stream.PairStream`), which keeps every value.
    """
    token_mask = batch["token_mask"]
    if not bool((token_mask == 1).all()):
        raise ValueError("the port folds unpadded batches only: token_mask must be all ones")
    num_passes = config.num_recycles + 1 if num_passes is None else num_passes
    draws = draws or Draws()
    conventions = trunk_conventions(params.release)
    pair_mask = (token_mask[:, None] * token_mask[None, :]).float()
    if "trunk" in offload or residual_pair_format is not None:
        if on_stage:
            raise NotImplementedError("on_stage reads whole pairs, which the trunk phase keeps in host memory")
        return _trunk_in_host_memory(
            params, batch, s_input, pair_mask, num_passes=num_passes, draws=draws, policy=policy,
            config=config, chained=((residual_pair_format is not None) or ("chained" in offload)) and not trimul_tiles,
            prefetch_depth=prefetch_depth, residual_pair_format=residual_pair_format,
            residual_read_only_hi_bypass=residual_read_only_hi_bypass,
            residual_pair_hi_placement=residual_pair_hi_placement,
            residual_pair_backend=residual_pair_backend,
            trimul_tiles=trimul_tiles,
        )
    s_init, z_init = embed_tokens(params, s_input, batch, band_rows=policy.band_rows)
    if on_stage:
        on_stage("input_embedder", 0, (s_init, z_init))
    blocks_msa, blocks_pf = msa_blocks(params), pairformer_blocks(params)
    root = params.scope("")
    n, band_rows = z_init.shape[0], policy.band_rows
    held = HostGrid(n, z_init.shape[-1], torch.float32, pin=z_init.is_cuda) if "template" in offload else None
    try:
        s, z = torch.zeros_like(s_init), torch.zeros_like(z_init)
        for cycle in range(num_passes):
            z = banded(lambda rows: z_init[rows] + _linear(_layer_norm(z[rows], root, "layer_norm_z"), root,
                                                           "linear_z"), n, band_rows)
            if held is None:
                z = z + template_embedding(params, batch, z, pair_mask, policy=policy)
            else:
                held.copy_from_dense(z)  # the pair waits in host memory while the template module runs
                del z
                z = template_embedding(params, batch, held, pair_mask, policy=policy)
                with PairRows(held, band_rows, z.device) as z_rows:
                    for rows in row_bands(n, band_rows):
                        torch.add(z_rows(rows), z[rows], out=z[rows])  # the pair plus the embedding, as above
            if on_stage:
                on_stage("template", cycle, z.clone())  # the MSA stack then updates z in place
            m, msa_mask = msa_embedding(params, batch, s_input, msa_rows(batch["msa_mask"], config.num_msa, draws))
            _, z = gpu.msa_stack(blocks_msa, m, z, msa_mask, pair_mask, policy=policy, conventions=conventions,
                                 inplace=True)
            del m
            z = z.float()
            if on_stage:
                on_stage("msa_module", cycle, z.clone())
            s = s_init + _linear(_layer_norm(s, root, "layer_norm_s"), root, "linear_s")
            z, s = gpu.pairformer_stack(blocks_pf, z, s, pair_mask, token_mask.float(), policy=policy,
                                        conventions=conventions, inplace=True)
            s, z = s.float(), z.float()
            if on_stage:
                on_stage("pairformer", cycle, (s.clone(), z.clone()))
    finally:
        if held is not None:
            held.close()
    return s, z


def _trunk_in_host_memory(params: OpenFold3Params, batch: dict, s_input: torch.Tensor, pair_mask, *, num_passes: int,
                          draws: Draws, policy: FastPolicy, config: OpenFold3Config, chained: bool,
                          prefetch_depth: int = DEFAULT_PREFETCH_DEPTH, residual_pair_format: str | None = None,
                          residual_read_only_hi_bypass: bool | None = None,
                          residual_pair_hi_placement: str = "gpu", residual_pair_backend: str | None = None,
                          trimul_tiles: bool = False):
    """:func:`trunk` with the pair in a ``HostGrid`` or ``ResidualPairStream`` for the whole trunk. Returns
    ``(s, grid)``; the caller closes the grid.

    Each pass loads each band of the recycled pair, builds the band's ``z_init`` again (``token_pair_rows``) and
    stores the band's new pair over it. The first pass reads a band of zeros, as :func:`trunk` reads its zero pair.
    The template module, the MSA stack and the pairformer then update the grid on the streamed stacks
    (``src/stacks/host.py``). Each band runs the operations of :func:`trunk` on the same rows, so the pair gets the
    same values. Without ``residual_pair_format`` it keeps the trunk grid in ``policy.dtype`` (``float32`` or
    ``bfloat16``); with ``bfloat16`` or ``residual_pair_format`` it exports a float32 ``HostGrid`` at trunk end.
    """
    if residual_pair_hi_placement not in ("gpu", "host"):
        raise ValueError(
            f"residual_pair_hi_placement must be 'gpu' or 'host', got {residual_pair_hi_placement!r}"
        )
    if residual_pair_format is None:
        if policy.dtype not in (torch.float32, torch.bfloat16):
            raise NotImplementedError(
                f"the trunk phase supports float32 or bfloat16 in host memory, got {policy.dtype}"
            )
    else:
        if residual_pair_format not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(
                f"unsupported residual_pair_format {residual_pair_format!r}: expected one of "
                f"{sorted(RESIDUAL_PAIR_FORMATS)}"
            )
        if policy.dtype != torch.bfloat16:
            raise ValueError(f"ResidualPairStream requires torch.bfloat16 policy.dtype, got {policy.dtype}")
    conventions = trunk_conventions(params.release)
    token_mask = batch["token_mask"]
    root = params.scope("")
    p = params.scope("input_embedder")
    s_init = _linear(s_input, p, "linear_s")
    z_init_rows = token_pair_rows(params, s_input, batch)
    blocks_msa, blocks_pf = msa_blocks(params), pairformer_blocks(params)
    _, embedder, _, _ = _template_scopes(params)
    n, device, band_rows = s_input.shape[0], s_input.device, policy.band_rows
    pin = device.type == "cuda"
    channels, template_channels = p.get("linear_z_i.weight").shape[0], embedder.get("linear_z.weight").shape[0]
    grid = None
    work_grid = None
    pair = None
    trunk_slabs = tmpl_slabs = None
    returned, held = False, []
    try:
        held.append(HostGrid(n, template_channels, policy.dtype, pin=pin))  # one slot's activations
        held.append(HostGrid(n, template_channels, torch.float32, pin=pin))  # the slots' sum
        if trimul_tiles and policy.backend in ("triton", "cute"):
            trunk_slabs = HostSlabs(n, channels, policy.dtype, pin=pin)
            tmpl_slabs = HostSlabs(n, template_channels, policy.dtype, pin=pin)
        if residual_pair_format is not None:
            pair = ResidualPairStream(
                n,
                device,
                band_rows,
                fmt=residual_pair_format,
                backend=residual_pair_backend or policy.backend,
                prefetch_depth=prefetch_depth,
                read_only_hi_bypass=residual_read_only_hi_bypass,
                hi_placement=residual_pair_hi_placement,
                slabs=trunk_slabs,
            )
            if pair.channels != channels:
                raise ValueError(f"ResidualPairStream requires {pair.channels} channels, got {channels}")
        elif policy.dtype == torch.bfloat16:
            work_grid = HostGrid(n, channels, policy.dtype, pin=pin)
            pair = PairStream(work_grid, device, band_rows, prefetch_depth=prefetch_depth, slabs=trunk_slabs)
        else:
            grid = HostGrid(n, channels, torch.float32, pin=pin)
            pair = PairStream(grid, device, band_rows, prefetch_depth=prefetch_depth, slabs=trunk_slabs)
        act = PairStream(held[0], device, band_rows, prefetch_depth=prefetch_depth, slabs=tmpl_slabs)
        total = PairStream(held[1], device, band_rows, prefetch_depth=prefetch_depth)
        s = torch.zeros_like(s_init)
        zeros = torch.zeros((min(band_rows, n), n, channels), dtype=torch.float32, device=device)
        msa_placed = {"msa_placement": "pinned"} if (trimul_tiles and pin) else {}
        for cycle in range(num_passes):
            for start, stop, band in pair.write() if cycle == 0 else pair.update():
                prev = zeros[:stop - start] if cycle == 0 else band.float()
                band.copy_(z_init_rows(slice(start, stop))
                           + _linear(_layer_norm(prev, root, "layer_norm_z"), root, "linear_z"))
                del prev
            zeros = None
            _template_embedding_streamed(params, batch, pair, pair_mask, policy=policy, act=act, total=total,
                                         chained=chained)
            m, msa_mask = msa_embedding(params, batch, s_input, msa_rows(batch["msa_mask"], config.num_msa, draws))
            held_m = [m]
            del m
            host.msa_stack(blocks_msa, held_m, pair, msa_mask, pair_mask, policy=policy, conventions=conventions,
                           **msa_placed)
            del held_m
            s = s_init + _linear(_layer_norm(s, root, "layer_norm_s"), root, "linear_s")
            _, s = host.pairformer_stack(blocks_pf, pair, s, pair_mask, token_mask.float(), policy=policy,
                                         conventions=conventions, chained=chained)
            s = s.float()
        for sl in (tmpl_slabs, trunk_slabs):
            if sl is not None:
                sl.close()
        tmpl_slabs = trunk_slabs = None
        for g in held:
            g.close()
        held = []
        if residual_pair_format is not None:
            grid = pair.export_to_host_grid(dtype=torch.float32, band_rows=band_rows, pin=pin)
        elif work_grid is not None:
            grid = HostGrid(n, channels, torch.float32, pin=pin)
            out_stream = PairStream(grid, device, band_rows, prefetch_depth=prefetch_depth)
            for (_, _, src_band), (_, _, dst_band) in lockstep(pair.read(), out_stream.write()):
                dst_band.copy_(src_band.float())
            work_grid.close()
            work_grid = None
        returned = True
    finally:
        for sl in (tmpl_slabs, trunk_slabs):
            if sl is not None:
                sl.close()
        for g in held:
            g.close()
        if residual_pair_format is not None and pair is not None:
            pair.close()
            release_cached_blocks(device)
        if work_grid is not None:
            work_grid.close()
            release_cached_blocks(device)
        if not returned and grid is not None:
            grid.close()
    return s, grid
