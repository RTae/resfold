"""The OpenFold3 inference forward on StreamFold: input embedder, trunk, diffusion sampler and heads
(``OpenFold3.forward`` and ``_rollout``, ``benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:175-441,515-560``).

``fold`` takes one featurized native batch without its batch axis (``trunk.unbatch``). The trunk stacks run with
the ``FastPolicy`` given: float32 on the reference backend for parity, or the fused GPU kernels with row bands. The
diffusion module and the heads run in float32. Every matrix product over the pair grid runs in bands of
``policy.band_rows`` rows (``bands``). ``mode`` keeps the token transformer's pair input as the diffusion
module's ``"store"`` or ``"recompute"`` mode. ``offload``, an offload list (``src/runtime/offload_list.py``), moves
the pair grid to host memory and changes no value (``offload.residency_from_offload``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import replace

import torch

from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.models.openfold3.atom_attention import atom_encoder
from src.models.openfold3.config import OpenFold3Config
from src.models.openfold3.diffusion import DiffusionCache, sample
from src.models.openfold3.heads import check_supported, confidence_heads
from src.models.openfold3.offload import PLANS, STAGES, residency_from_offload, to_host_grid
from src.models.openfold3.trunk import FLOAT32_POLICY, Draws, s_input_features, trunk
from src.models.openfold3.weights import OpenFold3Params
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid
from src.runtime.legacy.offload_list import Offload
from src.runtime.legacy.residency import CopyPlan, Residency
from src.runtime.memory import release_cached_blocks
from src.runtime.packed_logits import (
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
)
from src.runtime.policy import FastPolicy
from src.runtime.resfold import ResFoldConfig

__all__ = ["REFUSED_BATCH_KEYS", "fold", "input_embedding", "resfold_fold"]

# Batch features that the port does not implement: pocket sampling (benchmarks-models/openfold3/openfold3/core/model/structure/
# diffusion_module.py:424-480). A true cyclic_mask is refused in trunk.relative_encoding.
REFUSED_BATCH_KEYS = ("pocket_sampling_ligand_atom_mask", "pocket_sampling_start_frac",
                      "pocket_sampling_ligand_jitter")


def input_embedding(params: OpenFold3Params, batch: dict, config: OpenFold3Config = OpenFold3Config()):
    """``s_input`` ``[N, 449]`` of ``InputEmbedderAllAtom`` (``input_embedders.py:107-150``)."""
    ai = atom_encoder(params.scope("input_embedder.atom_attn_enc"), batch)[0]
    return s_input_features(ai, batch)


# The switches of a fold, named as AF3's phases (offload.py's docstring)
SWITCHES = ("diffusion", "confidence", "template", "trunk", "chained")


def _switches(residency: Residency) -> tuple[str, ...]:
    """The switches of :data:`SWITCHES` that a fold with ``residency`` runs: the sampler in bands, the pair in
    page-locked host memory in the confidence, template and trunk phases, and the chain."""
    on = {"diffusion": "sampler" in residency.banded, "confidence": residency.pinned("pair", "confidence"),
          "template": residency.pinned("pair", "template"), "trunk": residency.pinned("pair", "trunk"),
          "chained": residency.chain == "all"}
    return tuple(name for name in SWITCHES if on[name])


@torch.no_grad()
def fold(params: OpenFold3Params, batch: dict, *, policy: FastPolicy = FLOAT32_POLICY, mode: str = "store",
         num_recycles: int | None = None, num_samples: int | None = None, steps: int | None = None,
         draws: Draws | None = None, config: OpenFold3Config = OpenFold3Config(), heads: bool = True,
         on_phase=None, confidence_probe=None, offload: Offload = Offload(),
         copy_plan: CopyPlan = CopyPlan(), residual_pair_format: str | None = None,
         residual_read_only_hi_bypass: bool | None = None,
         packed_cache: str | None = None,
         packed_r_cut: float = DEFAULT_CONTACT_RADIUS,
         packed_sigma_cut: float = DEFAULT_SIGMA_CUT,
         packed_res_keep_frac: float | None = None,
         packed_tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
         packed_tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
         packed_tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
         packed_telemetry_out: dict | None = None) -> dict:
    """One inference forward. Returns the native output names: ``si_trunk``, ``zij_trunk``,
    ``atom_positions_predicted`` and, with ``heads``, the head logits. ``on_phase(name)`` marks each phase's end, and
    ``confidence_probe`` each stage of the heads (``heads.confidence_heads``).

    ``offload`` is the offload list, which the fold reads as the switches of :func:`_switches`. With ``"confidence"``
    the trunk pair moves to a ``HostGrid`` after the trunk, ``zij_trunk`` and the distogram come back in host memory,
    and the grid is closed before ``fold`` returns. With ``"diffusion"`` the diffusion cache of store mode never holds the whole
    conditioned pair. Recompute mode still keeps it on the device as the token transformer's pair input,
    ``[N, N, 128]`` float32, 512 bytes per token pair.
    ``"template"``, ``"trunk"`` and ``"chained"`` keep the pair in host memory in the trunk too (``trunk.trunk``),
    and ``"trunk"`` runs the confidence pairformer there. The trunk phase supports float32 or bfloat16 trunk pair
    grids (exporting a float32 ``HostGrid`` when running in bfloat16) and triangle multiplication in bands
    (``policy.trimul_band_rows``): one band would copy the whole grid to the device.
    ``copy_plan`` sets the bands that each pair stream loads ahead, per stage of ``offload.STAGES``
    (``src/runtime/residency.py``); every depth keeps every bit.
    """
    refused = [key for key in REFUSED_BATCH_KEYS if key in batch]
    if refused:
        raise NotImplementedError(f"the port does not implement pocket sampling: {refused}")
    residency = residency_from_offload(offload)
    replace(residency, copy=copy_plan).check(PLANS, banded=("sampler",), stages=STAGES)   # the copy plan's stages
    on = _switches(residency)
    use_residual = residual_pair_format is not None
    if use_residual:
        if residual_pair_format not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(
                f"unsupported residual_pair_format {residual_pair_format!r}: expected one of "
                f"{sorted(RESIDUAL_PAIR_FORMATS)}"
            )
        if policy.dtype != torch.bfloat16:
            raise ValueError(f"ResidualPairStream requires torch.bfloat16 policy.dtype, got {policy.dtype}")
    if (use_residual or "trunk" in on) and policy.trimul_band_rows is None:
        raise ValueError("the trunk phase streams triangle multiplication in bands: set FastPolicy.trimul_band_rows")
    return _fold_body(
        params,
        batch,
        policy=policy,
        mode=mode,
        num_recycles=num_recycles,
        num_samples=num_samples,
        steps=steps,
        draws=draws,
        config=config,
        heads=heads,
        on=on,
        use_residual=use_residual,
        trunk_depth=copy_plan.depth("trunk"),
        confidence_depth=copy_plan.depth("confidence"),
        on_phase=on_phase,
        confidence_probe=confidence_probe,
        residual_pair_format=residual_pair_format,
        residual_read_only_hi_bypass=residual_read_only_hi_bypass,
        packed_cache=packed_cache,
        packed_r_cut=packed_r_cut,
        packed_sigma_cut=packed_sigma_cut,
        packed_res_keep_frac=packed_res_keep_frac,
        packed_tier_int4_frac=packed_tier_int4_frac,
        packed_tier_u2_3d_frac=packed_tier_u2_3d_frac,
        packed_tier_scores=packed_tier_scores,
        packed_telemetry_out=packed_telemetry_out,
    )


@torch.no_grad()
def _fold_body(
    params: OpenFold3Params,
    batch: dict,
    *,
    policy: FastPolicy,
    mode: str,
    num_recycles: int | None,
    num_samples: int | None,
    steps: int | None,
    draws: Draws | None,
    config: OpenFold3Config,
    heads: bool,
    on: tuple[str, ...],
    use_residual: bool,
    trunk_depth: int,
    confidence_depth: int,
    on_phase=None,
    confidence_probe=None,
    residual_pair_format: str | None = None,
    residual_read_only_hi_bypass: bool | None = None,
    packed_cache: str | None = None,
    packed_r_cut: float = DEFAULT_CONTACT_RADIUS,
    packed_sigma_cut: float = DEFAULT_SIGMA_CUT,
    packed_res_keep_frac: float | None = None,
    packed_tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
    packed_tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
    packed_tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
    packed_host_bases: bool = False,
    residual_pair_hi_placement: str = "gpu",
    residual_pair_backend: str | None = None,
    trimul_tiles: bool = False,
    packed_telemetry_out: dict | None = None,
) -> dict:
    if heads:
        check_supported(params.release, batch)  # before the trunk and the sampler spend the run's GPU time
    draws = draws or Draws()
    num_recycles = config.num_recycles if num_recycles is None else num_recycles
    trunk_chained = (use_residual or ("chained" in on)) and not trimul_tiles
    if use_residual:
        trunk_flags = [*on, "trunk"]
        if trunk_chained:
            trunk_flags.append("chained")
        on_trunk = tuple(dict.fromkeys(trunk_flags))
    else:
        on_trunk = tuple(x for x in on if not (trimul_tiles and x == "chained"))
    s_input = input_embedding(params, batch, config)
    s, z = trunk(
        params,
        batch,
        s_input,
        num_passes=num_recycles + 1,
        draws=draws,
        policy=policy,
        config=config,
        offload=on_trunk,
        prefetch_depth=trunk_depth,
        residual_pair_format=residual_pair_format,
        residual_read_only_hi_bypass=residual_read_only_hi_bypass,
        residual_pair_hi_placement=residual_pair_hi_placement,
        residual_pair_backend=residual_pair_backend,
        trimul_tiles=trimul_tiles,
    )
    if on_phase:
        on_phase("trunk")
    host = z if isinstance(z, HostGrid) else None  # the trunk phase's grid
    try:
        if "confidence" in on and host is None:
            host = to_host_grid(z)
            z = host
            release_cached_blocks(s.device)  # the trunk pair's blocks, so the sampler can reserve them
        cache = DiffusionCache(
            params, batch, s_input, s, z, mode=mode, config=config, band_rows=policy.band_rows,
            in_bands=use_residual or (packed_cache is not None) or ("diffusion" in on),
            packed_cache=packed_cache, attention_backend=policy.backend,
            packed_tier_int4_frac=packed_tier_int4_frac, packed_tier_u2_3d_frac=packed_tier_u2_3d_frac,
            packed_tier_scores=packed_tier_scores, packed_host_bases=packed_host_bases,
        )
        try:
            x = sample(
                cache, num_samples=num_samples, steps=steps, draws=draws,
                packed_r_cut=packed_r_cut, packed_sigma_cut=packed_sigma_cut,
                packed_res_keep_frac=packed_res_keep_frac, packed_telemetry_out=packed_telemetry_out,
            )
        finally:
            cache.close()
        del cache
        if on_phase:
            on_phase("diffusion")
        head_out = {}
        if heads:
            head_out = confidence_heads(params, batch, s_input, s, z, x, policy=policy, probe=confidence_probe,
                                        stream_pairformer=use_residual or ("trunk" in on),
                                        chained=trunk_chained,
                                        prefetch_depth=confidence_depth,
                                        trimul_tiles=trimul_tiles)
            if on_phase:
                on_phase("heads")
        if host is not None:
            z = host.release()  # the pair output, as a CPU tensor
    finally:
        if host is not None:
            host.close()
    return {"si_trunk": s, "zij_trunk": z, "atom_positions_predicted": x, **head_out}


@torch.no_grad()
def resfold_fold(
    params: OpenFold3Params,
    batch: dict,
    cfg: ResFoldConfig = ResFoldConfig(),
    *,
    config: OpenFold3Config = OpenFold3Config(),
    num_recycles: int | None = None,
    num_samples: int | None = None,
    steps: int | None = None,
    draws: Draws | None = None,
    heads: bool = True,
    on_phase=None,
    packed_telemetry_out: dict | None = None,
) -> dict:
    """Run OpenFold3 inference under a CPU-GPU split-precision ``ResFoldConfig`` without legacy offload planners."""
    refused = [key for key in REFUSED_BATCH_KEYS if key in batch]
    if refused:
        raise NotImplementedError(f"the port does not implement pocket sampling: {refused}")
    n = int(batch["token_mask"].shape[0])
    device = batch["token_mask"].device
    plan = cfg.resolve_plan(n, device, channels=config.c_z, diffusion_blocks=24, diffusion_heads=16)
    # Hopper SM90 FP16-acc triangle attention implements AF3 conventions only; OpenFold3 uses _flash_cute.
    policy = cfg.fast_policy(dtype=torch.bfloat16, device=device, plan=plan, allow_sm90_cute_fp16=False)
    use_trimul_tiles = plan.trimul_tiles and policy.backend in ("triton", "cute")
    return _fold_body(
        params,
        batch,
        policy=policy,
        mode="store",
        num_recycles=num_recycles,
        num_samples=num_samples,
        steps=steps,
        draws=draws,
        config=config,
        heads=heads,
        on=(),
        use_residual=True,
        trunk_depth=DEFAULT_PREFETCH_DEPTH,
        confidence_depth=DEFAULT_PREFETCH_DEPTH,
        on_phase=on_phase,
        residual_pair_format=cfg.residual_pair_format,
        residual_read_only_hi_bypass=cfg.read_only_hi_bypass,
        residual_pair_hi_placement="host" if plan.pair_hi_on_host else "gpu",
        residual_pair_backend=cfg.backend,
        trimul_tiles=use_trimul_tiles,
        packed_cache=cfg.packed_cache,
        packed_r_cut=cfg.r_cut,
        packed_sigma_cut=cfg.sigma_cut,
        packed_res_keep_frac=cfg.res_keep_frac,
        packed_tier_int4_frac=cfg.tier_int4_frac,
        packed_tier_u2_3d_frac=cfg.tier_u2_3d_frac,
        packed_host_bases=plan.packed_bases_on_host,
        packed_telemetry_out=packed_telemetry_out,
    )
