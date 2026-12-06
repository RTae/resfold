"""One Boltz-2 forward on a featurized native batch: the trunk, the diffusion sampler and the confidence module.

The forward follows ``Boltz2.forward`` at ``boltz predict``'s settings (``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:400-584``
at v2.2.1, cb04aec, MIT): the input embedding, ``recycling_steps + 1`` trunk passes, the distogram, the diffusion
conditioning built once, the sampler with every sample in one denoiser call, the B-factor head, and the
confidence module one sample at a time. ``confidence_score`` ranks the samples (``boltz2.py:1085-1094``).

The port refuses what it defers (owner decision 97): contact or pocket constraints, a forced template, and FK
steering or physical guidance, which the default ``boltz predict`` leaves off. Affinity needs the second checkpoint
and is not part of this forward.

:class:`Boltz2Precision` names the numerics: ``"fp32"``, the parity path on the PyTorch kernels, or ``"native"``,
the GPU path on the Triton kernels with a BF16 pair grid in the stacks and a float32 single track, as native runs
its pairformer under ``bf16-mixed`` with the single track in float32 (``pairformer.py:105-111``). In both, the
diffusion conditioning, the denoiser and the sampler run in float32, as native's sampler does
(``boltz2.py:532-543``). Native's BF16 conditioning Linears are not mirrored.

Every product of the port's own code over the pair grid runs on one band of the policy's ``band_rows`` rows at a
time, in every mode: the pair init, the recycling step, the template module's input and output, the distogram, the
diffusion conditioning and the token logits, the confidence pair init and the PAE and PDE heads. A band's product
can round differently from the same rows of a whole-grid product, because cuBLAS picks its kernel from the shape.
With the same bands in every mode, every mode issues the same products, so the modes give the same bits. The
shared stacks run on kernels that act on each token pair on their own (``src/runtime/pair_stream.py:14-25``).

The pair in host memory (an offload list, ``src/runtime/offload_list.py``) keeps the pair grid there, after the
trunk or for the whole run. The pair stages then read it one band at a time from a host grid instead of the device. A
copy changes no value, and every stage runs the bands of the device path, so each phase keeps every bit of the fold
without it. With the trunk phase, triangle multiplication runs in bands of :data:`TRUNK_TRIMUL_BAND_ROWS` rows: one
band would copy the whole grid to the GPU in each of them. The Triton contraction gives such bands the bits of one
band when the token count is a multiple of 16 (``src/runtime/policy.py``, ``FastPolicy``).
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, replace

import torch

from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.models.boltz2 import bands, embedders, heads, trunk
from src.models.boltz2 import diffusion as dm
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.offload_rules import RULES as OFFLOAD_RULES
from src.runtime.constants import DEFAULT_BAND_ROWS, DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid
from src.runtime.legacy.offload_list import Offload, parse, run_id
from src.runtime.legacy.residency import CopyPlan, Residency, TensorPlan
from src.runtime.memory import offload_pair_to_host, release_cached_blocks, restore_pair, to_host_grid
from src.runtime.packed_logits import (
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
    DYNAMIC_3D_FORMATS,
    PackedLogitSession,
)
from src.runtime.policy import FastPolicy
from src.runtime.resfold import ResFoldConfig

__all__ = ["PLANS", "PRESETS", "STAGES", "TRUNK_TRIMUL_BAND_ROWS", "Boltz2Precision", "check_supported", "fold",
           "msa_indices_for_passes", "resfold_fold", "residency_from_offload", "trimul_band_rows"]

PRECISIONS = ("fp32", "native")
# The switches of a fold, read from the residency of its offload list (_switches), named as AF3's phases:
#   diffusion   the trunk pair moves to a host grid at the trunk's end, page-locked on a GPU, and the distogram and
#               the diffusion conditioning read it there one band at a time
#   confidence  the confidence module reads the trunk pair from that host grid
#   template    the template module with the pair in host memory. Without a template input the module does no work;
#               a template input is refused, as the streamed template module is not ported (decision D5).
#   trunk       the pair grid lives in host grids for the whole trunk, and the confidence pair for the confidence
#               pairformer (trunk.trunk_in_host_memory, heads.confidence_pairformer)
#   chained     the pairformer stacks chain their round trips (src/stacks/host.py); the MSA stack keeps one round
#               trip per operation, as Boltz-2's block order does not chain
# With a switch that moves the pair, the distogram's logits go to pageable host memory band by band, and the fold
# returns the trunk pair "z" in host memory.
SWITCHES = ("diffusion", "confidence", "template", "trunk", "chained")
TRUNK_TRIMUL_BAND_ROWS = 256  # the rows of one band of triangle multiplication with the trunk phase, in both modes
# The port's large tensors and their access in each phase of a fold, if they lived in host memory
# (src/runtime/residency.py). The distogram reads the pair's rows and the same columns (bands.rows_and_columns).
PLANS = (
    TensorPlan("pair", "trunk", "rows+columns", "update"),           # trunk.trunk_in_host_memory, PairStream
    TensorPlan("pair", "template", "rows", "update"),
    TensorPlan("pair", "distogram", "rows+columns", "read"),         # _distogram
    TensorPlan("pair", "diffusion", "rows", "read"),                 # diffusion.diffusion_conditioning
    TensorPlan("pair", "confidence", "rows", "read"),                # heads.confidence_init
    TensorPlan("distogram_logits", "distogram", "rows", "write"),    # _distogram's host logits
    TensorPlan("confidence_pair", "confidence", "rows+columns", "update"),   # heads.confidence, PairStream
)
# The call sites that make their own pair streams, each a stage of the copy plan: the trunk's two streams
# (trunk.trunk_in_host_memory) and the confidence pair's (heads.confidence).
STAGES = ("trunk", "confidence")
def _configuration(mode: str, text: str = "none") -> tuple[str, tuple[str, Offload]]:
    offload = parse(text, OFFLOAD_RULES, mode=mode)
    return run_id("Boltz2", mode, offload), (mode, offload)


# The presets of the offload list (src/runtime/offload_list.py), as (mode, offload list) keyed by run ID
PRESETS = dict((
    _configuration("store"),
    _configuration("recompute"),
    _configuration("store", "pair:diffusion"),
    _configuration("recompute", "pair:diffusion"),
    _configuration("store", "pair:diffusion+confidence"),
    _configuration("store", "pair:trunk+diffusion+confidence"),
    _configuration("recompute", "pair:trunk+diffusion+confidence"),
))


@dataclass(frozen=True)
class Boltz2Precision:
    """The numerics of a fold. ``backend`` overrides the kernels, for example ``"torch"`` for ``"native"`` on a CPU.
    ``band_rows`` is the rows of each band of the pair products, and of triangle attention in the stacks."""

    name: str = "fp32"
    backend: str | None = None
    band_rows: int = DEFAULT_BAND_ROWS
    trimul_band_rows: int | None = None

    def __post_init__(self):
        if self.name not in PRECISIONS:
            raise ValueError(f"precision must be one of {PRECISIONS}, got {self.name!r}")

    def policy(self) -> FastPolicy:
        if self.name == "fp32":
            return FastPolicy(backend=self.backend or "torch", dtype=torch.float32, band_rows=self.band_rows,
                              trimul_band_rows=self.trimul_band_rows)
        return FastPolicy(backend=self.backend or "triton", dtype=torch.bfloat16, single_dtype=torch.float32,
                          band_rows=self.band_rows, trimul_band_rows=self.trimul_band_rows)


def check_supported(feats) -> None:
    """Refuse the inputs whose features the port defers (decision 97)."""
    pairs = feats.get("contact_pair_index")
    if embedders.has_constraints(feats) or (pairs is not None and pairs.numel()):
        raise NotImplementedError("contact and pocket constraints need Boltz-2's steering potentials, which the "
                                  "port defers")
    force = feats.get("template_force")
    if force is not None and bool(force.any()):
        raise NotImplementedError("a forced template needs Boltz-2's template potential, which the port defers")


def msa_indices_for_passes(feats, passes: int, generator: torch.Generator | None = None,
                           keep: int = 1024) -> list[torch.Tensor]:
    """One native MSA subsample per pass, ``torch.randperm(S)[:keep]`` on the CPU generator."""
    rows = feats["msa"].shape[1]
    return [trunk.msa_subsample(rows, generator, keep) for _ in range(passes)]


def trimul_band_rows(offload: Offload) -> int | None:
    """The rows of each band of triangle multiplication of a fold with ``offload``: ``None``, one band, without the
    pair in host memory in the trunk."""
    return TRUNK_TRIMUL_BAND_ROWS if "trunk" in _checked(offload) else None


def _checked(offload: Offload) -> tuple[str, ...]:
    """The phases of an offload list's pair item. Raises ``ValueError`` for an item that the port does not run."""
    unknown = [item.text for item in offload.items if item.text not in OFFLOAD_RULES.items]
    if unknown:
        raise ValueError(f"the port runs no offload item {', '.join(unknown)}")
    return offload.phases("pair")


def residency_from_offload(offload: Offload) -> Residency:
    """The residency of an offload list (``src/runtime/offload_list.py``).

    - ``pair:diffusion``: the trunk pair in ordinary host memory while the sampler runs
      (``src/runtime/memory.py``).
    - ``pair:diffusion+confidence``: the trunk pair in page-locked host memory from the trunk's end. The distogram, the
      diffusion conditioning and the confidence module read it there, and the distogram's logits go to ordinary host
      memory.
    - ``pair:trunk+diffusion+confidence``: the same, and the pair in host grids for the whole trunk and the template
      module, and the confidence pair for the confidence pairformer, with the chain of ``--chain``.

    Raises ``ValueError`` for an item that the port does not run, and for a residency that :data:`PLANS` refuses.
    """
    pair = _checked(offload)
    placements = {}
    if pair == ("diffusion",):
        placements[("pair", "diffusion")] = "pageable"
    elif pair:
        placements.update({("pair", "distogram"): "pinned", ("pair", "diffusion"): "pinned",
                           ("pair", "confidence"): "pinned", ("distogram_logits", "distogram"): "pageable"})
    if "trunk" in pair:
        placements.update({("pair", "template"): "pinned", ("pair", "trunk"): "pinned",
                           ("confidence_pair", "confidence"): "pinned"})
    residency = Residency(placements, chain=offload.chain or "none", copy=CopyPlan(offload.prefetch))
    residency.check(PLANS, stages=STAGES)
    return residency


def _switches(residency: Residency) -> tuple[str, ...]:
    """The switches of :data:`SWITCHES` that a fold with ``residency`` runs: the pair in page-locked host memory in the
    diffusion, confidence, template and trunk phases, and the chain."""
    on = {"diffusion": residency.pinned("pair", "diffusion"), "confidence": residency.pinned("pair", "confidence"),
          "template": residency.pinned("pair", "template"), "trunk": residency.pinned("pair", "trunk"),
          "chained": residency.chain == "all"}
    return tuple(name for name in SWITCHES if on[name])


def _distogram(params, pair, band_rows: int | None, device, *, host: bool = False):
    """The distogram logits ``[1, N, N, 1, bins]`` and the contact mass ``[1, N, N]`` that the confidence heads read,
    one band of rows and the same columns of the trunk pair at a time (``embedders.distogram_rows``). With ``host`` the
    logits go to pageable host memory band by band; the contact mass stays on ``device``."""
    p = params.scope("distogram_module")
    n = bands.size(pair)
    logits = contact = None
    for start, stop, rows, columns in bands.rows_and_columns(pair, band_rows, device):
        part = embedders.distogram_rows(p, rows.float(), columns.float())
        del rows, columns
        if logits is None:
            logits = torch.empty((n, n, part.shape[-1]), dtype=part.dtype, device="cpu" if host else device)
            contact = torch.empty((1, n, n), dtype=part.dtype, device=device)
        contact[0, start:stop] = heads.contact_mass(part)
        logits[start:stop] = part
        del part
    return logits.view(1, n, n, 1, -1), contact


def _first_call_marked(fn, mark):
    """``fn`` that calls ``mark()`` once, after its first call returns."""
    calls = []

    def wrapped(*args):
        out = fn(*args)
        if not calls:
            calls.append(None)
            mark()
        return out
    return wrapped


@torch.no_grad()
def fold(params, feats, *, recycling_steps: int = 3, sampling_steps: int = 200, samples: int = 1,
         msa_indices: Sequence[torch.Tensor | None] | None = None, draws: dm.SamplerDraws | None = None,
         mode: str = "store", precision: Boltz2Precision = Boltz2Precision(), config: Boltz2Config = Boltz2Config(),
         offload: Offload = Offload(), phase_hook=None, confidence_probe=None, diffusion_probe=None,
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
    """One forward on ``feats``, a native batch with a batch axis of 1. Returns native's output names.

    ``msa_indices`` holds the MSA rows of each of the ``recycling_steps + 1`` passes, or ``None`` to keep all
    MSA rows in native order (matching ``boltz predict``'s Click ``--subsample_msa`` default ``False`` and
    BioIR Boltz-2); pass :func:`msa_indices_for_passes` for opt-in random subsampling. ``draws`` holds the
    sampler's normal draws (defaults to fresh draws). ``mode`` is the diffusion conditioning's ``"store"`` or
    ``"recompute"``. ``offload`` is the offload list (:func:`residency_from_offload`). ``pair:diffusion`` keeps the
    trunk pair in host memory while the sampler runs and brings it back for the confidence module
    (``src/runtime/memory.py``); the copies keep every byte. The other pair items keep the pair in page-locked host
    memory after the trunk or for the whole run (:data:`SWITCHES`), which keeps every bit too. With a pair item in
    page-locked memory, ``"pdistogram"`` and ``"z"`` come back in host memory. A template input refuses the pair in
    host memory in the trunk before any work. ``phase_hook(name)``,
    when given, is called at the end of each phase, and ``confidence_probe`` at each stage of the confidence
    module (:func:`heads.confidence`). ``diffusion_probe(stage)`` is called at each stage of the diffusion
    conditioning (:func:`dm.diffusion_conditioning`), after the first denoiser call (``"sampler_step0"``) and after
    the sampler (``"sampler"``). ``copy_plan`` sets the bands that each pair stream loads ahead, per stage of
    :data:`STAGES` (``src/runtime/residency.py``); every depth keeps every bit."""
    check_supported(feats)
    if residual_pair_format is not None and residual_pair_format not in RESIDUAL_PAIR_FORMATS:
        raise ValueError(
            f"unsupported residual_pair_format {residual_pair_format!r}: expected one of "
            f"{sorted(RESIDUAL_PAIR_FORMATS)}"
        )
    residency = residency_from_offload(offload)
    replace(residency, copy=copy_plan).check(PLANS, stages=STAGES)   # the stages of the copy plan
    on = _switches(residency)
    use_residual = residual_pair_format is not None
    trunk_streamed = use_residual or ("trunk" in on)
    trunk_chained = use_residual or ("chained" in on)
    offload_diffusion = residency.placement("pair", "diffusion") == "pageable"   # pair:diffusion
    if ("template" in on or use_residual) and embedders.has_template(feats):
        raise NotImplementedError("the pair in host memory in the template module needs the streamed template "
                                  "module, which the port defers (decision D5): run a template input without "
                                  "pair:trunk+diffusion+confidence")
    moved = use_residual or bool({"diffusion", "confidence"} & set(on))  # the switches that move the pair to host memory
    policy = precision.policy()
    if use_residual and policy.dtype != torch.bfloat16:
        raise ValueError(f"ResidualPairStream requires torch.bfloat16 policy.dtype, got {policy.dtype}")
    if trunk_streamed:
        policy = replace(policy, trimul_band_rows=policy.trimul_band_rows or trimul_band_rows(offload) or TRUNK_TRIMUL_BAND_ROWS)
    return _fold_body(
        params,
        feats,
        recycling_steps=recycling_steps,
        sampling_steps=sampling_steps,
        samples=samples,
        msa_indices=msa_indices,
        draws=draws,
        mode=mode,
        policy=policy,
        config=config,
        on=on,
        trunk_streamed=trunk_streamed,
        trunk_chained=trunk_chained,
        offload_diffusion=offload_diffusion,
        moved=moved,
        trunk_depth=copy_plan.depth("trunk"),
        confidence_depth=copy_plan.depth("confidence"),
        phase_hook=phase_hook,
        confidence_probe=confidence_probe,
        diffusion_probe=diffusion_probe,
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
    params,
    feats,
    *,
    recycling_steps: int,
    sampling_steps: int,
    samples: int,
    msa_indices: Sequence[torch.Tensor | None] | None,
    draws: dm.SamplerDraws | None,
    mode: str,
    policy: FastPolicy,
    config: Boltz2Config,
    on: tuple[str, ...],
    trunk_streamed: bool,
    trunk_chained: bool,
    offload_diffusion: bool,
    moved: bool,
    trunk_depth: int,
    confidence_depth: int,
    phase_hook=None,
    confidence_probe=None,
    diffusion_probe=None,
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
    hook = phase_hook or (lambda name: None)
    passes = recycling_steps + 1
    if msa_indices is None:
        # Both ``boltz predict`` (Click --subsample_msa is_flag=True -> False) and BioIR Boltz-2 keep all MSA rows.
        msa_indices = [None] * passes
    if len(msa_indices) != passes:
        raise ValueError(f"{passes} passes need {passes} MSA subsamples, got {len(msa_indices)}")

    band = policy.band_rows
    s_inputs = embedders.input_embedding(params, feats, config)
    init = embedders.PairInit(params, s_inputs, feats)
    device, grids = s_inputs.device, []
    try:
        if trunk_streamed:
            hook("embedding")
            s, pair = trunk.trunk_in_host_memory(
                params, feats, s_inputs, init, msa_indices, policy=policy, config=config,
                chained=trunk_chained, prefetch_depth=trunk_depth,
                residual_pair_format=residual_pair_format,
                residual_read_only_hi_bypass=residual_read_only_hi_bypass,
                residual_pair_hi_placement=residual_pair_hi_placement,
                residual_pair_backend=residual_pair_backend,
                trimul_tiles=trimul_tiles,
            )
            grids.append(pair)
        else:
            s_init, z_init = init.s_init, init.whole(band)
            hook("embedding")
            s, z = trunk.trunk(params, feats, s_inputs, s_init, z_init, msa_indices, policy=policy, config=config)
            del s_init, z_init
            pair = z[0]
            del z
        if "diffusion" in on and not isinstance(pair, HostGrid):
            pair = to_host_grid(pair)
            grids.append(pair)
            release_cached_blocks(device)
        pdistogram, contact = _distogram(params, pair, band, device, host=moved)
        hook("trunk")

        # The conditioning computes each band of the relative encoding again, so no encoding waits through the trunk.
        cond = dm.diffusion_conditioning(
            params, s, pair, init.rel, feats, mode=mode, backend=policy.backend,
            config=config, probe=diffusion_probe, band_rows=band,
            packed_cache=packed_cache, packed_tier_int4_frac=packed_tier_int4_frac,
            packed_tier_u2_3d_frac=packed_tier_u2_3d_frac, packed_tier_scores=packed_tier_scores,
            packed_host_bases=packed_host_bases,
        )
        session: PackedLogitSession | None = None
        try:
            if "confidence" in on and not isinstance(pair, HostGrid):
                pair = to_host_grid(pair)
                grids.append(pair)
                release_cached_blocks(device)
            store = {"pair": pair}
            del pair
            if offload_diffusion:
                offload_pair_to_host(store)

            if cond.token_logits_packed is not None:
                session = PackedLogitSession(
                    cond.token_logits_packed, r_cut=packed_r_cut, sigma_cut=packed_sigma_cut,
                    res_keep_frac=packed_res_keep_frac,
                )

                def denoiser(noised, t_hat):
                    denoised = dm.denoise(
                        params, noised, t_hat, s_inputs, s, feats, cond, config=config,
                        packed_logit_blocks=session.blocks_for_step(t_hat),
                    )
                    if cond.token_logits_packed is not None and cond.token_logits_packed.fmt in DYNAMIC_3D_FORMATS:
                        centroids, tok_valid = dm.token_centroids_3d(denoised, feats)
                        session.update_centroids(centroids, tok_valid)
                    return denoised
            else:
                def denoiser(noised, t_hat):
                    return dm.denoise(params, noised, t_hat, s_inputs, s, feats, cond, config=config)

            if diffusion_probe is not None:
                denoiser = _first_call_marked(denoiser, lambda: diffusion_probe("sampler_step0"))
            if draws is None:
                draws = dm.SamplerDraws()
            coords = dm.sample(denoiser, feats["atom_pad_mask"].float(), num_steps=sampling_steps,
                               multiplicity=samples, draws=draws, config=config)
            if diffusion_probe is not None:
                diffusion_probe("sampler")
        finally:
            if session is not None:
                if packed_telemetry_out is not None:
                    packed_telemetry_out.update(session.telemetry())
                session.close()
            cond.close()
        cond = None  # frees the conditioning cache before the confidence module
        restore_pair(store, device)
        pair = store.pop("pair")
        hook("diffusion")
        out = {"pdistogram": pdistogram, "s": s, "z": None, "sample_atom_coords": coords,
               "pbfactor": embedders.bfactor(params.scope("bfactor_module"), s)}
        pairformer = heads.confidence_pairformer(params, num_blocks=config.confidence_pairformer_blocks,
                                                 policy=policy, streamed=trunk_streamed,
                                                 chained=trunk_chained)
        out |= heads.confidence(params, s_inputs, s, pair, coords, feats, None, pairformer, probe=confidence_probe,
                                contact=contact, band_rows=band, prefetch_depth=confidence_depth,
                                trimul_tiles=trimul_tiles)
        out["z"] = pair.release().float()[None] if isinstance(pair, HostGrid) else pair[None]
    finally:
        for grid in grids:
            grid.close()  # waits for the grid's copies and unlocks its pages; a released grid is closed already
    out["confidence_score"] = heads.confidence_score(out)
    hook("confidence")
    return out


@torch.no_grad()
def resfold_fold(
    params,
    feats,
    cfg: ResFoldConfig = ResFoldConfig(),
    *,
    config: Boltz2Config = Boltz2Config(),
    recycling_steps: int = 0,
    sampling_steps: int = 20,
    samples: int = 1,
    msa_indices: Sequence[torch.Tensor | None] | None = None,
    draws: dm.SamplerDraws | None = None,
    phase_hook=None,
    packed_telemetry_out: dict | None = None,
) -> dict:
    """Run Boltz-2 inference under a CPU-GPU split-precision ``ResFoldConfig`` without legacy offload planners."""
    check_supported(feats)
    if embedders.has_template(feats):
        raise NotImplementedError(
            "the pair in host memory in the template module needs the streamed template "
            "module, which the port defers (decision D5): run a template input without residual offload"
        )
    n = int(feats["token_pad_mask"].shape[1])
    device = feats["token_pad_mask"].device
    plan = cfg.resolve_plan(
        n,
        device,
        channels=config.token_z,
        diffusion_blocks=config.token_transformer_depth,
        diffusion_heads=config.token_transformer_heads,
    )
    # Hopper SM90 FP16-acc triangle attention implements AF3 conventions only; Boltz-2 uses _flash_cute.
    fast = cfg.fast_policy(dtype=torch.bfloat16, device=device, plan=plan, allow_sm90_cute_fp16=False)
    policy = replace(fast, single_dtype=torch.float32)
    use_trimul_tiles = plan.trimul_tiles and policy.backend in ("triton", "cute")
    return _fold_body(
        params,
        feats,
        recycling_steps=recycling_steps,
        sampling_steps=sampling_steps,
        samples=samples,
        msa_indices=msa_indices,
        draws=draws,
        mode="store",
        policy=policy,
        config=config,
        on=(),
        trunk_streamed=True,
        trunk_chained=not use_trimul_tiles,
        offload_diffusion=False,
        moved=True,
        trunk_depth=DEFAULT_PREFETCH_DEPTH,
        confidence_depth=DEFAULT_PREFETCH_DEPTH,
        phase_hook=phase_hook,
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
