"""The trunk of Boltz-2 on the shared stacks: the template module, the MSA module, the 64-block pairformer and the
recycling loop.

Ports, at Boltz v2.2.1 (cb04aec, MIT):

- ``benchmarks-models/boltz2/src/boltz/model/layers/pairformer.py``: ``PairformerLayer`` and ``PairformerNoSeqLayer`` in AF3's order,
  without a post LayerNorm;
- ``benchmarks-models/boltz2/src/boltz/model/modules/trunkv2.py:361-758``: ``TemplateV2Module`` and ``MSAModule``;
- ``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:432-491``: the passes of the trunk.

The blocks run on ``src/stacks`` with :data:`BOLTZ2_TRUNK_CONVENTIONS`. Two doubled residuals stay as native has
them. The MSA module returns the updated pair, and the model adds it to the pair again, so ``z_out = 2 z_in + Σδ``
(``trunkv2.py:669``, ``boltz2.py:473-475``). The template stack returns ``v + Σδ`` and the module adds it to ``v``
(``trunkv2.py:498``, ``pairformer.py:329-335``). Each keeps its input ``z_in`` or ``v`` beside the updated copy.

Native draws ``torch.randperm(S)`` for the MSA subsample on every pass (``trunkv2.py:630-634``). The trunk takes
those rows as ``msa_indices``, one entry per pass, so a parity run replays native's draws.

The port's own products over the pair, the recycling step and the template module's input and output, run in bands
of the policy's ``band_rows`` rows (``src/models/boltz2/embedders.py``). Without a template the trunk adds nothing
for the template module: native adds exact zeros there, which change no value.

:func:`trunk_in_host_memory` runs the same passes with the pair grid in host memory, the trunk phase of the whole-run
offload. The MSA module and the pairformer stream the grid through the GPU in bands (``src/stacks/host.py``), and
the port's own steps run on the same bands as :func:`trunk`, so every value is kept.
"""

from __future__ import annotations

from collections.abc import Sequence

import torch

from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.models.boltz2 import bind, embedders
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.weights import ParamScope
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH, GIB
from src.runtime.host_grid import HostGrid, HostSlabs, lockstep
from src.runtime.memory import release_cached_blocks
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.runtime.resfold import BandStream
from src.runtime.residual_pair_stream import ResidualPairStream
from src.stacks import gpu, host
from src.stacks.conventions import TrunkConventions
from src.stacks.weights import MSABlockWeights, PairformerBlockWeights, PairUpdateWeights

__all__ = [
    "BOLTZ2_TRUNK_CONVENTIONS", "PARITY_POLICY", "msa_block", "msa_module", "msa_subsample", "pair_update_weights",
    "pairformer", "pairformer_block", "streamed_pairformer", "template_module", "trunk", "trunk_in_host_memory",
]

# Boltz-2's numerics: every LayerNorm two-pass (layers/transition.py:33, triangular_mult.py:53,57,108,122,
# outer_product_mean.py:25, pair_averaging.py:41-42, attentionv2.py:51-53); triangle attention with the key mask
# not swapped, an additive 1e9 mask and the ending node's bias from the transposed grid
# (triangular_attention/attention.py:140-152,176-177); the MSA averaging masked by the token pair mask
# (pair_averaging.py:114-135); the outer product mean divided before its bias (outer_product_mean.py:90-98);
# no update mask on any transition; the outer product mean after the MSA transition (trunkv2.py:744-756).
BOLTZ2_TRUNK_CONVENTIONS = TrunkConventions(
    triangle_multiplication_fast_variance=False, triangle_attention_fast_variance=False, key_mask_swapped=False,
    bias_from_untransposed=False, triangle_mask_mode="additive", transition_fast_variance=False,
    single_logits_fast_variance=False, single_attention_fast_variance=False, single_attention_mask_mode="additive",
    outer_product_mean_fast_variance=False, outer_product_mean_normalization="divide_then_bias",
    msa_attention_fast_variance=False, msa_mask_mode="pair_additive", msa_transition_masked=False,
    skip_last_msa_update=False, msa_block_order="opm_after_msa")

# The parity path: PyTorch reference kernels in float32 (section 3.5 of the port's plan).
PARITY_POLICY = FastPolicy(backend="torch", dtype=torch.float32)

PAIRFORMER = "pairformer_module"
MSA_MODULE = "msa_module"
TEMPLATE_MODULE = "template_module"
# Offload MSA activations to pinned host memory during the 4 MSA blocks' pair updates once they exceed 4 GiB
# (keeps N <= 4k full-MSA on GPU with zero PCIe copy while preventing VRAM spikes at N = 8k-32k).
_PINNED_MSA_THRESHOLD_BYTES = 4 * GIB


def pair_update_weights(p: ParamScope) -> PairUpdateWeights:
    """The five pair updates of a Boltz-2 layer at ``p`` (``pairformer.py:76-101``)."""
    return PairUpdateWeights(
        bind.triangle_multiplication(p.child("tri_mul_out")), bind.triangle_multiplication(p.child("tri_mul_in")),
        bind.triangle_attention(p.child("tri_att_start")), bind.triangle_attention(p.child("tri_att_end")),
        bind.transition(p.child("transition_z")))


def pairformer_block(p: ParamScope, *, single: bool = True) -> PairformerBlockWeights:
    """A ``PairformerLayer`` at ``p``, or a ``PairformerNoSeqLayer`` without ``single``."""
    if not single:
        return PairformerBlockWeights(pair_update_weights(p))
    return PairformerBlockWeights(pair_update_weights(p), bind.pair_logits(p.child("attention.proj_z")),
                                  bind.pair_bias_attention(p), bind.transition(p.child("transition_s")))


def msa_block(p: ParamScope) -> MSABlockWeights:
    """An ``MSALayer`` at ``p`` (``trunkv2.py:672-758``)."""
    return MSABlockWeights(bind.outer_product_mean(p.child("outer_product_mean")),
                           bind.msa_attention(p.child("pair_weighted_averaging")),
                           bind.transition(p.child("msa_transition")), pair_update_weights(p.child("pairformer_layer")))


def _blocks(params, scope: str, count: int, **kwargs) -> list:
    return [pairformer_block(params.scope(f"{scope}.layers.{i}"), **kwargs) for i in range(count)]


@torch.no_grad()
def pairformer(params, s, z, mask, pair_mask, *, scope: str = PAIRFORMER, num_blocks: int = 64,
               policy: FastPolicy = PARITY_POLICY, inplace: bool = False):
    """``PairformerModule.forward``: ``num_blocks`` layers on ``[1, N, C]`` and ``[1, N, N, C]``. Returns ``(s, z)``
    in the policy's dtypes. The confidence module runs it with ``scope="confidence_module.pairformer_stack"`` and
    8 blocks. ``inplace`` updates ``z`` itself when it already has the policy's dtype (``src/stacks/gpu.py:237-246``)."""
    pair, single = gpu.pairformer_stack(_blocks(params, scope, num_blocks), z[0], s[0], pair_mask[0].float(),
                                        mask[0].float(), policy=policy, conventions=BOLTZ2_TRUNK_CONVENTIONS,
                                        inplace=inplace)
    return single[None], pair[None]


@torch.no_grad()
def streamed_pairformer(params, s, stream: PairStream, mask, pair_mask, *, scope: str = PAIRFORMER,
                        num_blocks: int = 64, policy: FastPolicy = PARITY_POLICY, chained: bool = False):
    """:func:`pairformer` with the pair in host memory, a :class:`~src.runtime.pair_stream.PairStream` whose grid the
    blocks update (``src/stacks/host.py``, ``pairformer_stack``). ``chained`` runs the chained round trips. Returns
    ``(s, stream)``, ``s`` in the policy's single dtype."""
    stream, single = host.pairformer_stack(_blocks(params, scope, num_blocks), stream, s[0], pair_mask[0].float(),
                                           mask[0].float(), policy=policy, conventions=BOLTZ2_TRUNK_CONVENTIONS,
                                           chained=chained)
    return single[None], stream


def _pair_only_stack(blocks: Sequence[PairformerBlockWeights], act, pair_mask, policy: FastPolicy):
    for w in blocks:
        act = gpu.pairformer_iteration(w, act, pair_mask, policy=policy, conventions=BOLTZ2_TRUNK_CONVENTIONS,
                                       inplace=True)
    return act


@torch.no_grad()
def template_module(params, z, feats, pair_mask, *, num_blocks: int = 2, policy: FastPolicy = PARITY_POLICY):
    """``TemplateV2Module.forward`` (``trunkv2.py:411-509``), ``[1, N, N, Cz]``. Without a template it returns the
    exact zeros that native computes (every template mask is 0, ``trunkv2.py:444-446,503-508``)."""
    if not embedders.has_template(feats):
        return torch.zeros_like(z)
    p = params.scope(TEMPLATE_MODULE)
    v = embedders.template_features(p, z, feats, band_rows=policy.band_rows)
    blocks = _blocks(params, f"{TEMPLATE_MODULE}.pairformer", num_blocks, single=False)
    mask = pair_mask[0].float()
    out = torch.empty_like(v)
    for t in range(v.shape[0]):
        stacked = _pair_only_stack(blocks, v[t].to(policy.dtype).contiguous().clone(), mask, policy)
        out[t] = v[t] + stacked.to(v.dtype)  # the doubled residual: v + (v + Σδ)
    return embedders.template_output(p, out, feats, band_rows=policy.band_rows)


def msa_subsample(num_rows: int, generator: torch.Generator | None = None, keep: int = 1024) -> torch.Tensor:
    """``torch.randperm(S)[:keep]`` on the CPU generator, as native draws the rows of each pass
    (``trunkv2.py:630-634``)."""
    return torch.randperm(num_rows, generator=generator)[:keep]


@torch.no_grad()
def msa_module(params, z, s_inputs, feats, msa_indices=None, *, num_blocks: int = 4, policy: FastPolicy = PARITY_POLICY,
               msa_placement: str = "device"):
    """``MSAModule.forward`` (``trunkv2.py:567-669``): returns the updated pair ``z + Σδ`` ``[1, N, N, Cz]``, which the
    caller adds to ``z`` again. ``z`` may be a :class:`~src.runtime.pair_stream.PairStream` of the pair's working copy
    in the policy's dtype instead, which the blocks update in host memory and which is returned."""
    m, msa_mask = embedders.msa_embedding(params.scope(MSA_MODULE), s_inputs, feats, msa_indices, dtype=policy.dtype)
    token = feats["token_pad_mask"].float()
    pair_mask = token[:, :, None] * token[:, None, :]
    blocks = [msa_block(params.scope(f"{MSA_MODULE}.layers.{i}")) for i in range(num_blocks)]
    held_m = [m[0]]
    del m
    if isinstance(z, BandStream):
        # The MSA stack keeps one round trip per operation: Boltz-2's block order does not chain (src/stacks/host.py).
        placed = {} if msa_placement == "device" else {"msa_placement": msa_placement}
        _, stream = host.msa_stack(blocks, held_m, z, msa_mask[0].float(), pair_mask[0], policy=policy,
                                   conventions=BOLTZ2_TRUNK_CONVENTIONS, **placed)
        del held_m
        return stream
    _, pair = gpu.msa_stack(blocks, held_m, z[0], msa_mask[0].float(), pair_mask[0], policy=policy,
                            conventions=BOLTZ2_TRUNK_CONVENTIONS)
    del held_m
    return pair[None]


@torch.no_grad()
def trunk(params, feats, s_inputs, s_init, z_init, msa_indices: Sequence[torch.Tensor | None], *,
          policy: FastPolicy = PARITY_POLICY, config: Boltz2Config = Boltz2Config()):
    """The passes of ``Boltz2.forward`` (``boltz2.py:432-484``), one per entry of ``msa_indices``. Returns ``(s, z)``
    in float32."""
    mask = feats["token_pad_mask"].float()
    pair_mask = mask[:, :, None] * mask[:, None, :]
    s, z = torch.zeros_like(s_init), torch.zeros_like(z_init)
    template = embedders.has_template(feats)
    for indices in msa_indices:
        s, z = embedders.recycle(params, s_init, z_init, s, z, band_rows=policy.band_rows)
        if template:
            z = z + template_module(params, z, feats, pair_mask, num_blocks=config.template_blocks, policy=policy)
        z = z + msa_module(params, z, s_inputs, feats, indices, num_blocks=config.msa_blocks, policy=policy).to(z)
        z = z.to(policy.dtype)  # the stack updates this copy in place, so no float32 pair stays beside it
        s, z = pairformer(params, s, z, mask, pair_mask, num_blocks=config.pairformer_blocks, policy=policy,
                          inplace=True)
        s, z = s.float(), z.float()
    return s, z


@torch.no_grad()
def trunk_in_host_memory(params, feats, s_inputs, init: embedders.PairInit,
                         msa_indices: Sequence[torch.Tensor | None], *,
                         policy: FastPolicy = PARITY_POLICY, config: Boltz2Config = Boltz2Config(),
                         chained: bool = False, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
                         residual_pair_format: str | None = None,
                         residual_read_only_hi_bypass: bool | None = None,
                         residual_pair_hi_placement: str = "gpu",
                         residual_pair_backend: str | None = None,
                         trimul_tiles: bool = False):
    """The passes of :func:`trunk` with the pair grid in host memory: the trunk phase of the whole-run offload.

    Two host grids, page-locked on a GPU, hold the pair. Grid A keeps each pass's pair before the MSA module in
    float32, as :func:`trunk` keeps ``z`` for the MSA module's doubled residual. Grid B holds the pair in the policy's
    dtype: the MSA module's working copy, then the pairformer's, then the recycled pair of the next pass. The
    recycled pair leaves the pairformer in that dtype, so it is exact there. Each pass:

    1. one band pass builds the recycled pair ``z_init + z_recycle(z_norm(z))`` into A and its working copy into B,
       with ``z_init`` computed again for each band (``init``, :class:`~src.models.boltz2.embedders.PairInit`) and
       zeros for ``z`` in the first pass;
    2. the MSA module streams B;
    3. one band pass forms the doubled residual ``z + (z + Σδ)`` of A and B into B, in the policy's dtype;
    4. the pairformer streams B, with chained round trips when ``chained``.

    Every band runs the operations of :func:`trunk` on the same rows, so every value is kept. A template input is
    refused: the streamed template module is not ported (decision D5). Returns ``(s, grid)``: the single in float32
    and the trunk pair in grid B, open; the caller closes it. Each pass over A and B loads ``prefetch_depth`` bands
    ahead (:class:`~src.runtime.pair_stream.PairStream`), which keeps every value."""
    if embedders.has_template(feats):
        raise NotImplementedError("the trunk in host memory runs no template module: a template input needs the "
                                  "streamed template module, which the port defers (decision D5)")
    if residual_pair_hi_placement not in ("gpu", "host"):
        raise ValueError(
            f"residual_pair_hi_placement must be 'gpu' or 'host', got {residual_pair_hi_placement!r}"
        )
    if residual_pair_format is not None:
        if residual_pair_format not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(
                f"unsupported residual_pair_format {residual_pair_format!r}: expected one of "
                f"{sorted(RESIDUAL_PAIR_FORMATS)}"
            )
        if policy.dtype != torch.bfloat16:
            raise ValueError(f"ResidualPairStream requires torch.bfloat16 policy.dtype, got {policy.dtype}")
    mask = feats["token_pad_mask"].float()
    pair_mask = mask[:, :, None] * mask[:, None, :]
    device, n, band = s_inputs.device, init.n, policy.band_rows
    pin = device.type == "cuda"
    pair = None
    stream = None
    before = None
    slabs = None
    max_msa_rows = max(
        (int(feats["msa"].shape[1]) if idx is None else int(idx.shape[0]) for idx in msa_indices),
        default=0,
    )
    msa_bytes = max_msa_rows * n * config.msa_s * torch.empty(0, dtype=policy.dtype).element_size()
    msa_placement = "pinned" if (pin and (trimul_tiles or msa_bytes > _PINNED_MSA_THRESHOLD_BYTES)) else "device"
    try:
        if trimul_tiles and policy.backend in ("triton", "cute"):
            slabs = HostSlabs(n, config.token_z, policy.dtype, pin=pin)
        if residual_pair_format is not None:
            stream = ResidualPairStream(
                n,
                device,
                band,
                fmt=residual_pair_format,
                backend=residual_pair_backend or policy.backend,
                prefetch_depth=prefetch_depth,
                read_only_hi_bypass=residual_read_only_hi_bypass,
                hi_placement=residual_pair_hi_placement,
                slabs=slabs,
            )
            if stream.channels != config.token_z:
                raise ValueError(f"ResidualPairStream requires {stream.channels} channels, got {config.token_z}")
        else:
            pair = HostGrid(n, config.token_z, policy.dtype, pin=pin)
            stream = PairStream(pair, device, band, prefetch_depth=prefetch_depth, slabs=slabs)
        before = HostGrid(n, config.token_z, torch.float32, pin=pin)
        kept = PairStream(before, device, band, prefetch_depth=prefetch_depth)
        s = torch.zeros_like(init.s_init)
        zeros = torch.zeros((min(band, n), n, config.token_z), dtype=torch.float32, device=device)
        for index, indices in enumerate(msa_indices):
            s = embedders.recycle_single(params, init.s_init, s)
            for (start, stop, working), (_, _, kept_band) in lockstep(stream.update() if index else stream.write(),
                                                                       kept.write()):
                previous = working.float() if index else zeros[:stop - start]
                z = embedders.recycle_rows(params, init.rows(slice(start, stop)), previous)
                del previous
                kept_band.copy_(z)
                working.copy_(z)
                del z
            zeros = None
            stream = msa_module(params, stream, s_inputs, feats, indices, num_blocks=config.msa_blocks,
                                policy=policy, msa_placement=msa_placement)
            for (_, _, working), (_, _, kept_band) in lockstep(stream.update(), kept.read()):
                working.copy_(kept_band + working.float())
            s, stream = streamed_pairformer(params, s, stream, mask, pair_mask, num_blocks=config.pairformer_blocks,
                                            policy=policy, chained=chained)
            s = s.float()
        if residual_pair_format is not None:
            pair = stream.export_to_host_grid(pin=pin)
        return s, pair
    except BaseException:
        if pair is not None:
            pair.close()
        raise
    finally:
        if before is not None:
            before.close()
        if stream is not None and residual_pair_format is not None:
            stream.close()
            release_cached_blocks(device)
        if slabs is not None:
            slabs.close()
