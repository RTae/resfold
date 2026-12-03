"""The official AlphaFold 3 model: target features, the recycled trunk, the diffusion sampler and the heads.

A port of ``alphafold3/model/model.py:152-458`` at revision c0f97ed (Apache 2.0). :class:`Model` runs
the official order of work:

1. ``create_target_feat_embedding`` (``model.py:152-180``): the 447 target feature channels, with the
   ``evoformer_conditioning`` atom encoder.
2. The recycling loop (``model.py:289-319``): ``num_recycles + 1`` Evoformer passes. Each pass
   reads the previous pass's pair and single, draws a fresh MSA shuffle, and ends with float32 casts
   of the pair and the single.
3. The diffusion sampler (``model.py:249-270`` and ``321-325``, :func:`.diffusion.sample_diffusion`).
4. The confidence head once per sample (``model.py:327-339``). The official ``mapping.sharded_map``
   runs one sample per shard, and its outputs are stacked along a leading sample axis.
5. The distogram head on the trunk pair (``model.py:341-343``).
6. pTM, ipTM, their weighted average, the ranking confidence and the chain-pair ipTM of every
   sample. Official AF3 derives these outside the forward, in ``Model.get_inference_result``
   (``model.py:384-420`` and ``453-458``). The port returns them with the forward's outputs.

Randomness. Official AF3 splits one PRNG key per pass and draws Gumbel noise for the MSA shuffle
(``featurization.py:260-277``), and the sampler draws its initial positions, augmentations and step
noise from a second key (``diffusion_head.py:333-376``). JAX and PyTorch random streams differ, so the
model takes the draws as explicit arguments: the row permutation or the Gumbel noise of every pass,
and the sampler's :class:`.diffusion.SamplerDraws`. Given the draws of an official run, the port
reproduces its outputs. Without them, a ``torch.Generator`` supplies valid draws, which are not the
draws of any official run.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Callable, Mapping, Sequence

import torch

from src.models.af3 import diffusion, heads
from src.models.af3.atom_attention import create_target_feat_embedding
from src.models.af3.config import OfficialAF3Config, PrecisionPolicy
from src.models.af3.evoformer import evoformer
from src.models.af3.features import (
    ATOM_LAYOUTS,
    AtomCrossAtt,
    GatherInfo,
    check_permutation,
    gumbel_argsort_sample_idx,
    pack_atom_gathers,
    shuffle_msa_logits,
)
from src.models.af3.residency import BANDED, PLANS, STAGES, sampling_keywords
from src.models.af3.templates import template_channels
from src.models.af3.trunk import REFERENCE_TRUNK_OPS, TrunkOps
from src.models.af3.weights import OfficialParams, ParamScope
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid, HostSlabs
from src.runtime.legacy.residency import Residency
from src.runtime.memory import close_pair, release_cached_blocks, restore_pair
from src.runtime.resfold import ResFoldConfig
from src.runtime.residual_pair_stream import ResidualPairStream

__all__ = [
    "CONFIDENCE_OUTPUT_KEYS", "MODEL_SCOPE", "Model", "gumbel_noise", "msa_pass_permutations", "recycle_trunk",
    "resfold_fold", "stack_samples",
]

MODEL_SCOPE = "diffuser"
# The outputs of ConfidenceHead.__call__ (confidence_head.py:273-279), the keys that
# Model.confidence_head returns.
CONFIDENCE_OUTPUT_KEYS = heads.OFFICIAL_CONFIDENCE_KEYS
# Called with the pass index and the pass's embeddings, after the float32 casts.
PassCallback = Callable[[int, dict[str, torch.Tensor]], None]


def gumbel_noise(shape, *, generator: torch.Generator | None = None, device=None) -> torch.Tensor:
    """Standard Gumbel noise as ``jax.random.gumbel`` computes it: ``-log(-log(u))``.

    ``u`` is uniform on ``[tiny, 1)``, with ``tiny`` the smallest normal float32. The values follow
    the PyTorch stream, never JAX's.
    """
    gen_device = generator.device if generator is not None else device
    u = torch.rand(shape, generator=generator, dtype=torch.float32, device=gen_device)
    u = u.clamp_min(torch.finfo(torch.float32).tiny)
    noise = -torch.log(-torch.log(u))
    return noise.to(device) if device is not None else noise


def msa_pass_permutations(msa_mask: torch.Tensor, num_passes: int, *, permutations=None, gumbel=None,
                          generator: torch.Generator | None = None) -> list[torch.Tensor]:
    """The MSA row order of each trunk pass (``featurization.py:260-277``).

    Give at most one of ``permutations`` (one index vector per pass) or ``gumbel`` (one noise
    vector per pass, shape ``(num_passes, num_rows)``). Each given permutation must hold every row
    index exactly once, as integers (:func:`.features.check_permutation`). With ``gumbel``, rows are
    sorted by ``logits + gumbel``, largest first, with ``logits`` 0 for a row with any unmasked
    position and ``-1e6`` for an empty row. Otherwise the noise comes from ``generator``.
    """
    if permutations is not None and gumbel is not None:
        raise ValueError("give MSA permutations or Gumbel noise, not both")
    num_rows = msa_mask.shape[0]
    if permutations is not None:
        perms = [torch.as_tensor(perm) for perm in permutations]
        if len(perms) != num_passes:
            raise ValueError(f"{len(perms)} MSA permutations for {num_passes} passes")
        for index, perm in enumerate(perms):
            try:
                check_permutation(perm, num_rows)  # before the int64 cast, so float indices raise
            except (TypeError, ValueError) as exc:
                raise type(exc)(f"MSA permutation {index}: {exc}") from exc
        return [perm.to(msa_mask.device, torch.int64) for perm in perms]
    if gumbel is None:
        gumbel = gumbel_noise((num_passes, num_rows), generator=generator, device=msa_mask.device)
    gumbel = torch.as_tensor(gumbel).to(msa_mask.device, torch.float32)
    if tuple(gumbel.shape) != (num_passes, num_rows):
        raise ValueError(f"Gumbel noise {tuple(gumbel.shape)} does not match {num_passes} passes of "
                         f"{num_rows} rows")
    logits = shuffle_msa_logits(msa_mask)
    return [gumbel_argsort_sample_idx(logits, gumbel[i]) for i in range(num_passes)]


@torch.no_grad()
def recycle_trunk(p: ParamScope, batch: Mapping, target_feat, permutations: Sequence[torch.Tensor], *,
                  pair_channel: int = 128, seq_channel: int = 384, num_msa: int = 1024,
                  max_relative_idx: int = 32, max_relative_chain: int = 2,
                  on_pass: PassCallback | None = None, ops: TrunkOps = REFERENCE_TRUNK_OPS) -> dict[str, torch.Tensor]:
    """The recycling loop of ``model.py:289-319``, one pass per permutation.

    ``p`` is the ``diffuser/evoformer`` scope. The first pass reads zero float32 ``pair`` and
    ``single``. After every pass the pair and the single are cast to float32 (``model.py:298-299``)
    and become the next pass's ``prev``. With ``ops.keep_16bit_pair`` a 16-bit pair stays 16-bit: the
    cast adds no information, since every value of a BF16 tensor is exact in float32, and every
    consumer casts the rows it reads. That halves the largest tensor kept between passes.
    ``on_pass(index, embeddings)`` sees each pass's result.
    Returns ``{'pair', 'single', 'target_feat'}`` of the last pass. The official loop always runs at
    least one pass, so an empty ``permutations`` is an error.

    With ``ops.offload_whole_template`` every pass's pair waits in one host grid while the template module runs
    (:func:`.evoformer.evoformer_embedding`). On a GPU the grid is page-locked once for the whole loop, and
    the loop closes it at its end.

    With ``ops.offload_whole_trunk`` the pair lives in that host grid for the whole loop, and the recycled pair
    is the grid itself: each pass loads a band of it, embeds it and stores the new band over it. The first pass
    reads zeros, as here, without a grid read. A second host grid holds the template activations. The loop
    returns the pair as the open grid, and the caller closes it after its last read
    (:func:`~src.runtime.memory.close_pair`). A pair in host memory keeps its dtype between passes.

    With ``ops.trimul_tiles`` one :class:`~src.runtime.host_grid.HostSlabs` of the pair grid's size holds operand ``b``
    of the trunk's triangle multiplications in the tile schedule, for every pass. The loop closes it before it
    returns, also when an error unwinds it, so the diffusion phase holds no slabs. With ``ops.template_sum_in_host``
    one more host grid of the template activations' size holds the template module's sum, for every pass.
    """
    permutations = list(permutations)
    if not permutations:
        raise ValueError("the trunk needs at least one pass, got no MSA permutation")
    num_res = target_feat.shape[0]
    device = target_feat.device
    pin = device.type == "cuda"
    pair_dtype = target_feat.dtype if ops.keep_16bit_pair else torch.float32
    embeddings = {
        "pair": (None if ops.offload_whole_trunk
                 else torch.zeros(num_res, num_res, pair_channel, dtype=pair_dtype, device=device)),
        "single": torch.zeros(num_res, seq_channel, dtype=torch.float32, device=device),
        "target_feat": target_feat,
    }
    residual_stream = template_grid = sum_grid = slabs = None
    grid = HostGrid(num_res, pair_channel, target_feat.dtype, pin=pin) if (
        ops.offload_whole_template and ops.residual_pair_format is None
    ) else None
    returned = False
    try:
        if ops.trimul_tiles:
            slabs = HostSlabs(num_res, pair_channel, target_feat.dtype, pin=pin)
        if ops.residual_pair_format is not None:
            residual_stream = ResidualPairStream(
                num_res,
                device,
                ops.band_rows,
                fmt=ops.residual_pair_format,
                backend=ops.residual_pair_backend,
                prefetch_depth=ops.copy.depth("trunk"),
                read_only_hi_bypass=ops.residual_read_only_hi_bypass,
                hi_placement=ops.residual_pair_hi_placement,
                slabs=slabs,
            )
        if ops.offload_whole_trunk:
            template_grid = HostGrid(num_res, template_channels(p.child("template_embedding")), target_feat.dtype,
                                     pin=pin)
        if ops.template_sum_in_host:
            sum_grid = HostGrid(num_res, template_grid.channels, target_feat.dtype, pin=pin)
        for index, permutation in enumerate(permutations):
            # The pass takes the previous pair out of its own dict once embedded, so the pass does not keep it.
            prev, embeddings = dict(embeddings), None
            embeddings = evoformer(p, batch, prev, target_feat, permutation=permutation, num_msa=num_msa,
                                   max_relative_idx=max_relative_idx, max_relative_chain=max_relative_chain,
                                   ops=ops, release_prev=True, host_grid=grid, template_grid=template_grid,
                                   template_sum_grid=sum_grid, slabs=slabs, pair_stream=residual_stream)
            del prev
            pair = embeddings["pair"]
            if not isinstance(pair, (HostGrid, ResidualPairStream)) and not (
                    ops.keep_16bit_pair and pair.dtype in (torch.bfloat16, torch.float16)):
                embeddings["pair"] = pair.to(torch.float32)
            del pair
            embeddings["single"] = embeddings["single"].to(torch.float32)
            if on_pass is not None:
                on_pass(index, embeddings)
        if residual_stream is not None:
            embeddings["pair"] = residual_stream.export_to_host_grid(pin=pin)
            residual_stream.close()
            residual_stream = None
            release_cached_blocks(device)
        returned = ops.offload_whole_trunk
    finally:
        if slabs is not None:
            slabs.close()
        if sum_grid is not None:
            sum_grid.close()
        if template_grid is not None:
            template_grid.close()
        if residual_stream is not None:
            residual_stream.close()
        if grid is not None and not returned:
            grid.close()  # waits for its copies, then unlocks its pages
    return embeddings


def stack_samples(per_sample: Sequence):
    """Stack per-sample outputs along a new leading axis, leaf by leaf, as ``sharded_map`` does.

    ``per_sample`` holds one pytree per sample: nested dicts, lists or tuples of tensors, all with the
    same structure.
    """
    first = per_sample[0]
    if isinstance(first, Mapping):
        if any(set(out) != set(first) for out in per_sample):
            raise ValueError("per-sample outputs have different keys")
        return {key: stack_samples([out[key] for out in per_sample]) for key in first}
    if isinstance(first, (list, tuple)):
        return type(first)(stack_samples(list(leaves)) for leaves in zip(*per_sample, strict=True))
    return torch.stack(list(per_sample))


class Model:
    """``Model`` of ``model.py:225-458``, inference only.

    ``params`` are the official parameters. Linears cast their weights to the activation dtype, so
    the stored BF16 weights serve the float32 path unchanged. Casting them once with
    ``params.to(dtype=torch.float32)`` saves the repeated casts.

    Precision. The default ``policy`` is ``PrecisionPolicy('fp32')``: everything in float32, which is
    ``GlobalConfig(bfloat16='none')``. Official AF3 defaults to ``bfloat16='all'``
    (``model_config.py:34``), which ``PrecisionPolicy('official')`` selects: the target features, the trunk
    and the confidence pairformer then run in BF16. Only the float32 policy is verified against
    official AF3.

    Kernels. Without ``fast_policy`` the pair stacks run the reference code of ``trunk``. With a
    ``runtime.policy.FastPolicy`` the trunk, MSA, template and confidence pairformer stacks run the fused
    kernels of ``fast_trunk``, and the diffusion transformer's attention runs the flash kernel on the
    policy's backend, with its pair logits on the fixed-tile projection (``diffusion.TOKEN_BIAS_PROJECTIONS``).
    Its dtype must be the policy's trunk dtype.

    ``offload_whole_template`` keeps each trunk pass's pair in page-locked host memory while the template
    module runs, step 3 of the bands-with-offload gate (``TrunkOps.offload_whole_template``), the trunk's part of
    the whole-run offload. It needs ``fast_policy``. By default it runs the module's output product in bands of rows
    (``templates.TEMPLATE_OUTPUT_IN_BANDS``), which keeps every value where the band tests pass: on the H100, in
    bands of 128 rows. It changes no other value.

    ``offload_whole_trunk`` is step 4 (``TrunkOps.offload_whole_trunk``). The pair grid lives in page-locked host
    memory for the whole trunk, and each pair operation copies it through the GPU in bands. The confidence pair
    lives there too, and the trunk pair stays there for the sampler and the heads. It needs ``fast_policy``,
    implies ``offload_whole_template``, with the scope of its output product, and changes no other value.
    ``offload_whole_chained`` is step 5: the same with chained round trips, fewer copies of the grid
    (``stream_trunk``). It needs ``offload_whole_trunk``.
    ``prefetch_depth`` is the number of bands that each pass of the host grids loads ahead, one by default, and 0
    turns the prefetch off (``TrunkOps.prefetch_depth``). It changes no value and needs ``offload_whole_trunk``.

    ``residency`` is a preset of ``residency.py`` in place of those keywords: the pair pinned in the template and the
    trunk phases sets ``offload_whole_template`` and ``offload_whole_trunk``, its chain sets
    ``offload_whole_chained``, its copy plan the depth of each stage (``TrunkOps.copy``), and the MSA pinned in the
    trunk the MSA stack's placement (``fast_trunk.fast_trunk_ops``'s ``msa_placement``), and operand ``b`` pinned in
    the trunk and the confidence phases the tile schedule of triangle multiplication (``TrunkOps.trimul_tiles``), and
    the template sum pinned the sum in host memory (``TrunkOps.template_sum_in_host``). The sampler then takes the residency's sampling keywords (:meth:`sample_diffusion`). Built from the keywords, the Model
    has no residency and the caller passes the sampling keywords itself.

    ``atom_layout`` names the flat atom list of the atom modules (``features.ATOM_LAYOUTS``). ``"padded"``, the
    default and the reference path, reads the batch's gathers: 24 slots per token, as official AF3 sizes the list.
    ``"packed"`` cuts them to the subsets that hold real atoms (:meth:`atom_gathers`). A run builds one set of them,
    which the trunk's input embedding and the sampler both read. The matrix products then see fewer rows, so the
    outputs need not keep the padded layout's bits. The confidence head reads no atom gathers.

    ``template_slots`` sets ``TrunkOps.template_slots`` on the trunk ops, with or without ``fast_policy`` and the
    residency: ``each``, the default, embeds every template slot, and ``once`` each run of equal slots once, with the
    same bits.

    ``batch`` maps the official batch keys to tensors (``features.batch_from_arrays``).
    """

    def __init__(self, params: OfficialParams, config: OfficialAF3Config | None = None,
                 policy: PrecisionPolicy | None = None, fast_policy=None, *, offload_whole_template: bool = False,
                 offload_whole_trunk: bool = False, offload_whole_chained: bool | None = None,
                 prefetch_depth: int = DEFAULT_PREFETCH_DEPTH, residency: Residency | None = None,
                 atom_layout: str = ATOM_LAYOUTS[0], template_slots: str = "each",
                 msa_placement: str = "device", trimul_tiles: bool = False,
                 template_trimul_tiles: bool = False,
                 template_sum_in_host: bool = False, residual_pair_format: str | None = None,
                 residual_read_only_hi_bypass: bool | None = None,
                 residual_pair_hi_placement: str = "gpu", residual_pair_backend: str | None = None):
        if atom_layout not in ATOM_LAYOUTS:
            raise ValueError(f"atom_layout is one of {', '.join(ATOM_LAYOUTS)}, not {atom_layout!r}")
        self.atom_layout = atom_layout
        copy = None
        if residency is not None:
            if (offload_whole_template or offload_whole_trunk or offload_whole_chained
                    or prefetch_depth != DEFAULT_PREFETCH_DEPTH
                    or msa_placement != "device" or trimul_tiles or template_trimul_tiles or template_sum_in_host):
                raise ValueError("pass the residency or the offload keywords, not both")
            residency.check(PLANS, banded=BANDED, stages=STAGES)
            offload_whole_template = residency.pinned("pair", "template")
            offload_whole_trunk = residency.pinned("pair", "trunk")
            offload_whole_chained = residency.chain == "all"
            copy = residency.copy
            msa_placement = residency.placement("msa", "trunk")
            trimul_tiles = residency.pinned("trimul_operand", "trunk")
            if trimul_tiles != residency.pinned("trimul_operand", "confidence"):
                raise ValueError("operand b lives in page-locked host memory in the trunk and the confidence phases "
                                 "together: the residency places it in one of them")
            template_sum_in_host = residency.pinned("template_sum", "template")
            if template_sum_in_host and "template_output" not in residency.banded:
                raise ValueError("the template sum in host memory needs the template output product in bands: the "
                                 "whole product reads the whole sum on the GPU")
        self.residency = residency
        self.params = params
        self.config = config or OfficialAF3Config()
        self.policy = policy or PrecisionPolicy()
        self.scope = ParamScope(params, MODEL_SCOPE)
        self.trunk_ops = REFERENCE_TRUNK_OPS
        self.fast_policy = fast_policy
        if residual_pair_format is not None:
            if fast_policy is None:
                raise ValueError("residual_pair_format needs a fast_policy: the streamed stacks are the fused ones")
            offload_whole_trunk = True
            offload_whole_template = True
            if offload_whole_chained is None:
                offload_whole_chained = not trimul_tiles
        else:
            offload_whole_chained = bool(offload_whole_chained)
        if offload_whole_template and fast_policy is None:
            raise ValueError("offload_whole_template needs a fast_policy: the template module runs in its bands")
        if (offload_whole_trunk or offload_whole_chained) and fast_policy is None:
            raise ValueError("offload_whole_trunk needs a fast_policy: the streamed stacks are the fused ones")
        if (prefetch_depth != DEFAULT_PREFETCH_DEPTH or (copy is not None and not copy.default)) and not offload_whole_trunk:
            raise ValueError("prefetch_depth sets the band rings of offload_whole_trunk, which is not set")
        if msa_placement != "device" and not offload_whole_trunk:
            raise ValueError("the MSA in host memory during its pair updates needs the pair in host memory in the "
                             "trunk: only its MSA stack moves the MSA")
        if trimul_tiles and not offload_whole_trunk:
            raise ValueError("operand b in host memory needs the pair in host memory in the trunk: the slabs ride on "
                             "its pair streams")
        if template_trimul_tiles and not offload_whole_trunk:
            raise ValueError("template_trimul_tiles needs the pair in host memory in the trunk: the slabs ride on "
                             "its template stream")
        if template_sum_in_host and not offload_whole_trunk:
            raise ValueError("the template sum in host memory needs the pair in host memory in the trunk: only the "
                             "streamed template module keeps it there")
        if fast_policy is not None:
            from src.models.af3.fast_trunk import fast_trunk_ops

            if fast_policy.dtype != self.policy.trunk_dtype:
                raise ValueError(f"fast_policy dtype {fast_policy.dtype} differs from the trunk dtype "
                                 f"{self.policy.trunk_dtype}")
            self.trunk_ops = fast_trunk_ops(fast_policy, offload_whole_template=offload_whole_template,
                                            offload_whole_trunk=offload_whole_trunk,
                                            offload_whole_chained=offload_whole_chained,
                                            prefetch_depth=prefetch_depth, copy=copy, msa_placement=msa_placement,
                                            trimul_tiles=trimul_tiles, template_trimul_tiles=template_trimul_tiles,
                                            template_sum_in_host=template_sum_in_host,
                                            residual_pair_format=residual_pair_format,
                                            residual_read_only_hi_bypass=residual_read_only_hi_bypass,
                                            residual_pair_hi_placement=residual_pair_hi_placement,
                                            residual_pair_backend=residual_pair_backend)
        if template_slots != self.trunk_ops.template_slots:
            self.trunk_ops = dataclasses.replace(self.trunk_ops, template_slots=template_slots)

    @property
    def evoformer_scope(self) -> ParamScope:
        return self.scope.child("evoformer")

    @property
    def diffusion_scope(self) -> ParamScope:
        return ParamScope(self.params, diffusion.HEAD_SCOPE)

    @property
    def confidence_scope(self) -> ParamScope:
        return ParamScope(self.params, heads.CONFIDENCE_HEAD_SCOPE)

    @property
    def distogram_scope(self) -> ParamScope:
        return ParamScope(self.params, heads.DISTOGRAM_HEAD_SCOPE)

    def atom_gathers(self, batch: Mapping) -> AtomCrossAtt | None:
        """The gathers of the atom modules in the model's ``atom_layout``: None for the padded layout, so each module
        reads the batch's own gathers, and the batch's gathers cut to the real subsets for the packed layout
        (:func:`.features.pack_atom_gathers`). The cut comes after any bucket padding of the batch
        (:mod:`.buckets`), so it also drops the subsets that the bucket adds. A run builds them once and passes them
        to :meth:`run_trunk` and :meth:`sample_diffusion`. Raises ValueError where the packed layout refuses the
        batch, such as for fewer than ``features.MIN_PACKED_ATOMS`` real atoms."""
        if self.atom_layout == ATOM_LAYOUTS[0]:
            return None
        return pack_atom_gathers(AtomCrossAtt.from_batch(batch), batch["pred_dense_atom_mask"])

    @torch.no_grad()
    def create_target_feat(self, batch: Mapping, gathers: AtomCrossAtt | None = None) -> torch.Tensor:
        """``create_target_feat_embedding`` (``model.py:152-180``), in the trunk dtype. ``gathers`` are the run's
        atom gathers (:meth:`atom_gathers`), which the call builds when none are given."""
        if gathers is None:
            gathers = self.atom_gathers(batch)
        return create_target_feat_embedding(self.scope, batch, dtype=self.policy.trunk_dtype, gathers=gathers)

    @torch.no_grad()
    def run_trunk(self, batch: Mapping, target_feat: torch.Tensor | None = None, *,
                  num_recycles: int | None = None, msa_permutations=None, msa_gumbel=None,
                  generator: torch.Generator | None = None,
                  on_pass: PassCallback | None = None, gathers: AtomCrossAtt | None = None) -> dict[str, torch.Tensor]:
        """The target features, if not given, and the recycled trunk (``model.py:280-319``).

        ``num_recycles`` defaults to the config's 10, so the trunk runs 11 passes. The MSA shuffle
        of the passes comes from ``msa_permutations``, ``msa_gumbel`` or ``generator``, as
        :func:`msa_pass_permutations` describes. ``gathers`` are the run's atom gathers for the target features
        (:meth:`create_target_feat`).
        """
        if target_feat is None:
            target_feat = self.create_target_feat(batch, gathers)
        num_recycles = self.config.num_recycles if num_recycles is None else num_recycles
        if num_recycles < 0:
            raise ValueError(f"num_recycles must be at least 0, got {num_recycles}")
        permutations = msa_pass_permutations(batch["msa_mask"], num_recycles + 1,
                                             permutations=msa_permutations, gumbel=msa_gumbel,
                                             generator=generator)
        cfg = self.config
        return recycle_trunk(self.evoformer_scope, batch, target_feat, permutations,
                             pair_channel=cfg.pair_channel, seq_channel=cfg.seq_channel, num_msa=cfg.num_msa,
                             max_relative_idx=cfg.max_relative_idx,
                             max_relative_chain=cfg.max_relative_chain, on_pass=on_pass, ops=self.trunk_ops)

    # ------------------------------------------------------------------ heads

    @torch.no_grad()
    def sample_diffusion(self, batch: Mapping, embeddings: Mapping, *, num_steps: int | None = None,
                         num_samples: int | None = None, draws: diffusion.SamplerDraws | None = None,
                         generator: torch.Generator | None = None, cache_pair_cond: bool = True,
                         cache_static: bool = True,
                         **sample_kwargs) -> dict[str, torch.Tensor]:
        """``Model._sample_diffusion`` (``model.py:249-270``) with ``heads.diffusion.eval``.

        ``num_steps`` and ``num_samples`` default to the draws' shape when ``draws`` is given, and to
        the config's 200 steps and 5 samples otherwise. Without ``draws`` the sampler draws from
        ``generator``. ``cache_pair_cond`` builds the pair conditioning once for the run, and
        ``cache_static`` every other part that does not depend on the positions or the noise level. Both
        give the same numbers as the official rebuild in every denoiser call. With a fast policy the
        token attention runs the flash kernel, the token transformer's pair logits run on the fixed-tile
        product in both modes (``token_bias_projection``), and the pair conditioning is built in bands of the
        policy's ``band_rows``, unless the keywords say otherwise. ``offload_whole=True`` gathers the atom pair
        conditioning in bands of those rows. In recompute mode (``cache_pair_logits=False``) it also projects the
        token transformer's pair logits in bands of those rows, and in store mode it builds their cache in bands of
        those rows (:func:`.diffusion.sample_diffusion`). It also leaves the trunk pair in ``embeddings`` as a
        page-locked host grid, which the heads read in bands. ``cache_dtype=torch.bfloat16`` keeps the token
        transformer's cache in BF16, in either mode (:func:`.diffusion.sample_diffusion`). Further
        keywords, such as ``gamma_0``, ``return_trajectory`` or ``draw_tokens``, go to :func:`.diffusion.sample`.
        ``draw_tokens`` gives a batch padded to a larger bucket the draws of its input bucket (:mod:`.buckets`).
        A Model with a residency adds the residency's sampling keywords (``residency.sampling_keywords``) where the
        call names none, and the sampler's reads take the depth of the ``diffusion`` stage. The keyword ``gathers``
        takes the run's atom gathers, and the packed layout builds them when the call gives none
        (:meth:`atom_gathers`).

        Returns ``{'atom_positions': (num_samples, N, 24, 3), 'mask': (num_samples, N, 24)}``.
        """
        if num_steps is None:
            num_steps = draws.num_steps if draws is not None else self.config.diffusion_steps
        if num_samples is None:
            num_samples = draws.num_samples if draws is not None else self.config.num_samples
        if self.atom_layout != ATOM_LAYOUTS[0] and sample_kwargs.get("gathers") is None:
            sample_kwargs["gathers"] = self.atom_gathers(batch)
        if self.residency is not None:
            for key, value in sampling_keywords(self.residency).items():
                sample_kwargs.setdefault(key, value)
        if self.fast_policy is not None:
            sample_kwargs.setdefault("attention_backend", self.fast_policy.backend)
            sample_kwargs.setdefault("band_rows", self.fast_policy.band_rows)
            sample_kwargs.setdefault("prefetch_depth", self.trunk_ops.copy.depth("diffusion"))
        return diffusion.sample_diffusion(self.diffusion_scope, batch, embeddings, num_steps=num_steps,
                                          num_samples=num_samples, draws=draws, generator=generator,
                                          cache_pair_cond=cache_pair_cond, cache_static=cache_static,
                                          **sample_kwargs)

    @torch.no_grad()
    def confidence_head(self, batch: Mapping, embeddings: Mapping, dense_atom_positions: torch.Tensor, *,
                        host_grid: HostGrid | None = None, slabs: HostSlabs | None = None) -> dict[str, torch.Tensor]:
        """``ConfidenceHead`` for one sample (``model.py:329-337``), the official output keys only.

        The pairformer runs in the trunk dtype of the policy (``confidence_head.py:121-131``). With
        ``offload_whole_trunk``, ``host_grid`` may hold the confidence pair and ``slabs`` operand ``b`` of the tile
        schedule (:func:`.heads.confidence_head`).
        """
        out = heads.confidence_head(
            self.confidence_scope, dense_atom_positions, embeddings, batch["seq_mask"],
            GatherInfo.from_batch(batch, "token_atoms_to_pseudo_beta"), batch["asym_id"],
            dtype=self.policy.trunk_dtype, ops=self.trunk_ops, host_grid=host_grid, slabs=slabs)
        # A guard: the head adds logits and intermediates only with return_intermediates, not passed here.
        return {key: out[key] for key in CONFIDENCE_OUTPUT_KEYS}

    @torch.no_grad()
    def confidence_heads(self, batch: Mapping, embeddings: Mapping, atom_positions) -> dict[str, torch.Tensor]:
        """:meth:`confidence_head` for every sample of ``atom_positions`` ``(samples, N, 24, 3)``, stacked along
        a leading sample axis, as ``model.py:328-339`` maps it.

        With ``offload_whole_trunk`` and the trunk pair in host memory, one page-locked host grid holds the
        confidence pair of every sample in turn, so the pages are locked once. With ``TrunkOps.trimul_tiles`` one
        :class:`~src.runtime.host_grid.HostSlabs` beside it holds operand ``b`` of the tile schedule for every sample.
        """
        pair = embeddings["pair"]
        grid = slabs = None
        if self.trunk_ops.offload_whole_trunk and isinstance(pair, HostGrid):
            grid = HostGrid(pair.n, pair.channels, self.policy.trunk_dtype,
                            pin=embeddings["single"].device.type == "cuda")
        kwargs = {} if grid is None else {"host_grid": grid}
        try:
            if grid is not None and self.trunk_ops.trimul_tiles:
                slabs = kwargs["slabs"] = HostSlabs(pair.n, pair.channels, self.policy.trunk_dtype,
                                                    pin=embeddings["single"].device.type == "cuda")
            return stack_samples([self.confidence_head(batch, embeddings, positions, **kwargs)
                                  for positions in atom_positions])
        finally:
            if slabs is not None:
                slabs.close()
            if grid is not None:
                grid.close()

    @torch.no_grad()
    def distogram_head(self, batch: Mapping, embeddings: Mapping, *,
                       return_distogram: bool = False) -> dict[str, torch.Tensor]:
        """``DistogramHead`` (``model.py:341-343``) on the float32 trunk pair."""
        return heads.distogram_head(self.distogram_scope, embeddings["pair"], batch["seq_mask"],
                                    return_distogram=return_distogram, band_rows=self.trunk_ops.band_rows,
                                    prefetch_depth=self.trunk_ops.copy.depth("distogram"))

    @torch.no_grad()
    def confidence_scores(self, batch: Mapping, confidence: Mapping) -> dict[str, torch.Tensor]:
        """pTM, ipTM, their average, the ranking confidence and the chain-pair ipTM of every sample.

        ``Model.get_inference_result`` (``model.py:384-420`` and ``453-458``), in float64 on the host as
        numpy computes them there. ``confidence`` holds the stacked TM-score-adjusted PAE of the
        samples. The ranking confidence is ``0.8 ipTM + 0.2 pTM`` when the first ``seq_length``
        tokens hold more than one chain, and pTM otherwise. Each output has the sample axis first.
        """
        num_tokens = int(batch["seq_length"])
        asym_id = batch["asym_id"].cpu()
        frames_mask = batch["frames_mask"].cpu()
        per_sample = [
            heads.ptm_iptm(tm_global, tm_interface, asym_id, frames_mask, num_tokens)
            for tm_global, tm_interface in zip(confidence["tmscore_adjusted_pae_global"].cpu(),
                                               confidence["tmscore_adjusted_pae_interface"].cpu(), strict=True)
        ]
        scores = stack_samples(per_sample)
        multichain = torch.unique(asym_id[:num_tokens]).numel() > 1
        scores["ranking_confidence"] = scores["ptm_iptm_average"] if multichain else scores["ptm"]
        return scores

    # ------------------------------------------------------------------ the whole forward

    @torch.no_grad()
    def _forward(self, batch: Mapping, *, num_recycles: int | None = None, msa_permutations=None,
                 msa_gumbel=None, generator: torch.Generator | None = None, sampling: Mapping | None = None,
                 return_embeddings: bool = False, return_distogram: bool = False,
                 on_phase: Callable[[str], None] | None = None) -> dict:
        mark = on_phase or (lambda name: None)
        gathers = self.atom_gathers(batch)
        embeddings = self.run_trunk(batch, num_recycles=num_recycles, msa_permutations=msa_permutations,
                                    msa_gumbel=msa_gumbel, generator=generator, gathers=gathers)
        mark("trunk")
        sampling = dict(sampling or {})
        if gathers is not None:
            sampling.setdefault("gathers", gathers)
        if sampling.get("draws") is None and sampling.get("generator") is None:
            sampling["generator"] = generator
        try:
            samples = self.sample_diffusion(batch, embeddings, **sampling)
            mark("diffusion")
            # With sampling["offload_pair"], the diffusion offload, the sampler moved the trunk pair to the host,
            # and it comes back here. With the whole-run offload (sampling["offload_whole"]) it stays in page-locked
            # host memory, a HostGrid, and the heads read it in bands.
            restore_pair(embeddings, embeddings["single"].device)
            # model.py:328-339 maps the confidence head over the sample axis, one sample per shard.
            confidence = self.confidence_heads(batch, embeddings, samples["atom_positions"])
            distogram = self.distogram_head(batch, embeddings, return_distogram=return_distogram)
            output = {"diffusion_samples": samples, "distogram": distogram, **confidence}
            output.update(self.confidence_scores(batch, confidence))
            mark("heads")
            if return_embeddings:
                pair = embeddings["pair"]
                output["single_embeddings"] = embeddings["single"]
                # A pair in host memory returns as a host tensor.
                output["pair_embeddings"] = (pair.to_dense() if isinstance(pair, HostGrid) else pair).to(torch.float32)
        finally:
            close_pair(embeddings)  # a HostGrid pair: wait for its copies and unlock its pages
        return output

    @torch.no_grad()
    def __call__(self, batch: Mapping, *, num_recycles: int | None = None, msa_permutations=None,
                 msa_gumbel=None, generator: torch.Generator | None = None, sampling: Mapping | None = None,
                 return_embeddings: bool = False, return_distogram: bool = False) -> dict:
        """``Model.__call__`` (``model.py:272-353``) plus the confidence scores of ``model.py:384-458``.

        ``sampling`` holds the keywords of :meth:`sample_diffusion`, for example ``draws`` or
        ``num_steps``. Without sampler draws in ``sampling``, the sampler draws from ``sampling``'s
        ``generator`` or else from ``generator``, after the trunk has drawn its MSA shuffle from it.

        Returns the official output dictionary: ``diffusion_samples``, ``distogram``, the confidence
        head outputs stacked over samples, and with ``return_embeddings`` the trunk's
        ``single_embeddings`` and ``pair_embeddings``. It adds ``ptm``, ``iptm``, ``ptm_iptm_average``,
        ``ranking_confidence`` and ``chain_pair_iptm`` (:meth:`confidence_scores`).

        With ``sampling["offload_whole"]`` the sampler moves the trunk pair to host memory, in either mode, and it
        stays there, so the ``[N, N]`` confidence outputs and ``pair_embeddings`` are host tensors, with the values
        of the run without the host pair. With ``offload_whole_trunk`` the trunk leaves its pair in host memory,
        with the same result.

        The forward builds one set of atom gathers (:meth:`atom_gathers`), which the trunk's input embedding and the
        sampler both read: none in the padded layout.
        """
        return self._forward(
            batch,
            num_recycles=num_recycles,
            msa_permutations=msa_permutations,
            msa_gumbel=msa_gumbel,
            generator=generator,
            sampling=sampling,
            return_embeddings=return_embeddings,
            return_distogram=return_distogram,
        )


@torch.no_grad()
def resfold_fold(
    params: OfficialParams,
    batch: Mapping,
    cfg: ResFoldConfig = ResFoldConfig(),
    *,
    config: OfficialAF3Config | None = None,
    num_recycles: int = 0,
    num_samples: int = 1,
    steps: int = 20,
    generator: torch.Generator | None = None,
    on_phase: Callable[[str], None] | None = None,
    packed_telemetry_out: dict | None = None,
) -> dict:
    """Run AF3 inference under a CPU-GPU split-precision ``ResFoldConfig`` without legacy offload planners."""
    n = int(batch["seq_mask"].shape[0])
    device = batch["seq_mask"].device
    plan = cfg.resolve_plan(n, device, channels=128, diffusion_blocks=24, diffusion_heads=16)
    policy = cfg.fast_policy(dtype=torch.bfloat16, device=device, plan=plan)
    use_trimul_tiles = plan.trimul_tiles and policy.backend in ("triton", "cute")
    msa_placement = "pinned" if use_trimul_tiles and torch.device(device).type == "cuda" else "device"
    model = Model(
        params,
        config,
        PrecisionPolicy("official"),
        fast_policy=policy,
        offload_whole_trunk=True,
        offload_whole_template=True,
        offload_whole_chained=not use_trimul_tiles,
        msa_placement=msa_placement,
        trimul_tiles=use_trimul_tiles,
        template_trimul_tiles=use_trimul_tiles,
        template_sum_in_host=use_trimul_tiles,
        residual_pair_format=cfg.residual_pair_format,
        residual_read_only_hi_bypass=cfg.read_only_hi_bypass,
        residual_pair_hi_placement="host" if plan.pair_hi_on_host else "gpu",
        residual_pair_backend=cfg.backend,
    )
    sampling: dict[str, object] = {
        "num_steps": steps,
        "num_samples": num_samples,
        "attention_backend": policy.backend,
        "token_bias_projection": "triton",
        "band_rows": cfg.band_rows,
        "offload_whole": True,
        "packed_cache": cfg.packed_cache,
        "packed_r_cut": cfg.r_cut,
        "packed_sigma_cut": cfg.sigma_cut,
        "packed_res_keep_frac": cfg.res_keep_frac,
        "packed_tier_int4_frac": cfg.tier_int4_frac,
        "packed_tier_u2_3d_frac": cfg.tier_u2_3d_frac,
        "packed_host_bases": plan.packed_bases_on_host,
        "packed_telemetry_out": packed_telemetry_out,
        "generator": generator,
    }
    return model._forward(batch, num_recycles=num_recycles, generator=generator, sampling=sampling, on_phase=on_phase)
