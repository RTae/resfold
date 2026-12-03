"""AF3's host memory plan: its table of large tensors, its copy stages, keep or rebuild, and its offload lists.

The offload list (``ModeRequest.offload``, ``src/runtime/offload_list.py``) names the tensors in host memory, and
:func:`residency_from_offload` builds its :class:`~src.runtime.residency.Residency`. ``Model`` takes the residency in
place of its offload keywords (``model.Model``'s ``residency``) and gives the sampler its sampling keywords
(:func:`sampling_keywords`). The items and settings and what they place:

- ``pair:diffusion``, or an offload rung of ``--mode auto``: the trunk pair in ordinary host memory while the sampler
  runs (``sample_diffusion``'s ``offload_pair``). The mode's decision sets it (:func:`with_decision`).
- ``pair:diffusion+confidence``: the trunk pair in page-locked host memory from the pair conditioning on, for the
  sampler and the heads, and the sampler's pair conditioning and logits in bands (``sampler``).
- ``pair:trunk+diffusion+confidence``: the same, and the pair grid in page-locked host memory for the whole trunk, with
  each trunk pass's pair while the template module runs, and the template activations and the confidence pair there
  too. ``--chain`` sets whether every builder rides on the update pass before it (``src/stacks/host.py``), and
  ``--template-output`` whether the template module's output product runs in bands (``template_output``).
- ``logits:diffusion``: store mode's pair logits in page-locked host memory for the sampling run.
- ``msa:trunk``: each MSA block's MSA in page-locked host memory during the block's pair updates, which read no MSA
  (``stacks.host.msa_stack``'s ``msa_placement``). It needs the pair in host memory in the trunk.
- ``operand:trunk+confidence``: operand ``b`` of the triangle multiplications of the trunk and of the confidence
  pairformer in page-locked host memory, in the tile schedule (``TrunkOps.trimul_tiles``). It needs the pair in host
  memory in the trunk and chain none.
- ``template-sum:trunk``: the template module's sum in page-locked host memory (``TrunkOps.template_sum_in_host``). It
  needs the pair in host memory in the trunk and the template module's output product in bands.
- ``--sampler-bands on``: the sampler's pair conditioning and logits in bands, with no host move.
- ``--prefetch``: the bands that each copy loads ahead (the copy plan).

``--diffusion-cache`` sets the dtype of the sampler's cache, not where it lives, so :func:`run_keywords` takes it from
the mode request.

:data:`PRESETS` holds the configurations of the rename's name table, each a mode and a list, keyed by its run ID.
"""

from __future__ import annotations

from dataclasses import replace

from src.models.af3.modes import DIFFUSION_CACHES, ModeRequest, run_settings
from src.models.af3.offload_rules import OPERAND, TEMPLATE_SUM
from src.models.af3.offload_rules import RULES as OFFLOAD_RULES
from src.runtime.legacy.modes import ModeDecision
from src.runtime.legacy.offload_list import Offload, parse, run_id
from src.runtime.legacy.residency import CopyPlan, Residency, TensorPlan
from src.runtime.packed_logits import PACKED_LOGIT_FORMATS

__all__ = ["BANDED", "PLANS", "PRESETS", "STAGES", "mode_residency", "residency_from_offload", "sampling_keywords",
           "run_keywords", "template_output_in_bands", "with_decision"]

# The large tensors of AF3 and their access in each phase of a run, if they lived in host memory. Operand b of
# triangle multiplication moves in the slabs of the tile schedule (tiles), in the trunk and the confidence pairformer.
# The biases of triangle attention are read whole by every band, so they stay on the device (TensorPlan, broadcast).
PLANS = (
    TensorPlan("pair", "trunk", "rows+columns", "update"),        # evoformer.py, PairStream
    TensorPlan("pair", "template", "rows", "update"),             # templates.template_embedding_from_host
    TensorPlan("pair", "diffusion", "rows", "read"),              # diffusion.py, the banded static build
    TensorPlan("pair", "confidence", "rows+columns", "read"),     # heads.py, the confidence head and the distogram
    TensorPlan("template_activations", "template", "rows+columns", "update"),   # templates.py, PairStream
    TensorPlan("template_sum", "template", "rows", "update"),     # templates.template_embedding_streamed, sum_grid
    TensorPlan("confidence_pair", "confidence", "rows+columns", "update"),      # heads.confidence_head, PairStream
    TensorPlan("logits", "diffusion", "slices", "read"),          # diffusion.py, host_logits, read_slices
    TensorPlan("msa", "trunk", "whole", "read"),                  # stacks.host.msa_stack, HostWhole
    TensorPlan("trimul_operand", "trunk", "tiles", "write"),      # pair_stream.triangle_multiplication, HostSlabs
    TensorPlan("trimul_operand", "confidence", "tiles", "write"),
    TensorPlan("triangle_bias", "trunk", "broadcast", "read"),    # pair_stream.TriangleBias
)
# The outputs that AF3 builds in bands with no host move: the sampler's pair conditioning and logits
# (sample_diffusion's offload_whole), and the template module's output product (templates.TEMPLATE_OUTPUT_IN_BANDS).
BANDED = ("sampler", "template_output")
# The call sites that make their own band rings, each a stage of the copy plan: the trunk pass's pair stream
# (evoformer.py), the template module's reads and stream (templates.py), the confidence head's reads and stream and the
# distogram's reads (heads.py), and the sampler's reads (diffusion.py).
STAGES = ("trunk", "template", "confidence", "distogram", "diffusion")


def residency_from_offload(offload: Offload) -> Residency:
    """The residency of an offload list (``ModeRequest.offload``).

    - ``pair:diffusion``: the pair in ordinary host memory in the diffusion phase, one copy out and one copy back.
    - ``pair:diffusion+confidence``: the pair in page-locked host memory in the diffusion and confidence phases. The
      pinned pair takes the place of ``pair:diffusion`` (``diffusion.py:1227-1230``).
    - ``pair:trunk+diffusion+confidence``: the same, and the pair, the template module's pair grid and the confidence
      pair in page-locked host memory in the trunk, with the chain of ``--chain`` and the template module's output
      product of ``--template-output``.
    - ``logits:diffusion``: store mode's pair logits in page-locked host memory.
    - ``msa:trunk``: each MSA block's MSA in page-locked host memory during the block's pair updates.
    - ``operand:trunk+confidence``: operand ``b`` of the triangle multiplications in page-locked host memory in the
      trunk and the confidence phases, the tile schedule.
    - ``template-sum:trunk``: the template module's sum in page-locked host memory in the template phase.

    The sampler runs in bands with ``Offload.sampler_bands``, and the copy plan loads ``Offload.prefetch`` bands ahead.
    Raises ``ValueError`` for an item that AF3 does not run, for the MSA, operand ``b`` or the template sum in host
    memory without the pair in host memory in the trunk, for the template sum with the whole output product, and for
    a residency that the table refuses, such as operand ``b`` with a chain.
    """
    unknown = [item.text for item in offload.items if item.text not in OFFLOAD_RULES.items]
    if unknown:
        raise ValueError(f"AF3 runs no offload item {', '.join(unknown)}")
    pair = offload.phases("pair")
    if offload.has("msa:trunk") and "trunk" not in pair:
        raise ValueError("msa:trunk needs pair:trunk+diffusion+confidence: only the MSA stack with the pair in host "
                         "memory in the trunk moves the MSA")
    if offload.has(OPERAND) and "trunk" not in pair:
        raise ValueError(f"{OPERAND} needs pair:trunk+diffusion+confidence: the slabs of operand b ride on the pair "
                         "streams of the trunk and the confidence head")
    if offload.has(TEMPLATE_SUM) and ("trunk" not in pair or offload.template_output != "bands"):
        raise ValueError(f"{TEMPLATE_SUM} needs pair:trunk+diffusion+confidence and --template-output bands: only the "
                         "streamed template module keeps its sum in host memory, and the whole output product reads "
                         "the whole sum on the GPU")
    placements = {}
    if pair == ("diffusion",):
        placements[("pair", "diffusion")] = "pageable"
    elif pair:
        placements[("pair", "diffusion")] = placements[("pair", "confidence")] = "pinned"
    if "trunk" in pair:
        placements.update({("pair", "trunk"): "pinned", ("pair", "template"): "pinned",
                           ("template_activations", "template"): "pinned", ("confidence_pair", "confidence"): "pinned"})
    if offload.has("logits:diffusion"):
        placements[("logits", "diffusion")] = "pinned"
    if offload.has("msa:trunk"):
        placements[("msa", "trunk")] = "pinned"
    if offload.has(OPERAND):
        placements[("trimul_operand", "trunk")] = placements[("trimul_operand", "confidence")] = "pinned"
    if offload.has(TEMPLATE_SUM):
        placements[("template_sum", "template")] = "pinned"
    banded = {"sampler"} if offload.sampler_bands else set()
    if offload.template_output == "bands":
        banded.add("template_output")
    residency = Residency(placements, chain=offload.chain or "none", banded=banded, copy=CopyPlan(offload.prefetch))
    residency.check(PLANS, banded=BANDED, stages=STAGES)
    return residency


def _configuration(mode: str, text: str = "none", **settings) -> tuple[str, tuple[str, Offload]]:
    offload = parse(text, OFFLOAD_RULES, mode=mode, **settings)
    return run_id("", mode, offload), (mode, offload)


_EVERY = "pair:trunk+diffusion+confidence"
# The presets of the rename's name table, as (mode, offload list) keyed by run ID. Store mode with the pair in the
# trunk also runs --trimul-band 256 (modes.mode_request), which is a setting of the mode, not of the list.
PRESETS = dict((
    _configuration("store"),
    _configuration("recompute"),
    _configuration("store", "pair:diffusion"),
    _configuration("recompute", "pair:diffusion"),
    _configuration("recompute", sampler_bands="on"),
    _configuration("store", "pair:diffusion+confidence"),
    _configuration("store", _EVERY),
    _configuration("recompute", _EVERY),
    _configuration("store", _EVERY, template_output="whole"),
    _configuration("recompute", _EVERY, prefetch=0),
    _configuration("recompute", _EVERY, prefetch=2),
    _configuration("store", f"{_EVERY},logits:diffusion"),
    _configuration("store", f"{_EVERY},logits:diffusion", chain="none"),
))


def mode_residency(decision: ModeDecision) -> Residency:
    """The residency of a decision's mode, keep or rebuild (decision 286 a). Store mode keeps the pair logits of the
    diffusion phase, and recompute mode rebuilds them in each denoiser call and keeps them nowhere (the rung's
    ``cache_pair_logits``). The copy plan holds the rung's band of triangle multiplication, by default 256 rows in
    recompute mode and one band in store mode (``modes.LADDER``, ``modes.resolve_mode``)."""
    rebuilt = () if decision.settings["cache_pair_logits"] else (("logits", "diffusion"),)
    residency = Residency(rebuilt=rebuilt, copy=CopyPlan(trimul_band_rows=decision.settings["trimul_band_rows"]))
    residency.check(PLANS, banded=BANDED, stages=STAGES)
    return residency


def with_decision(residency: Residency, decision: ModeDecision) -> Residency:
    """``residency`` with the pair of the mode's ``decision`` in host memory: a rung with the offload keeps the trunk
    pair in ordinary host memory while the sampler runs, unless the residency keeps it in page-locked memory then."""
    if not decision.offload or residency.in_host("pair", "diffusion"):
        return residency
    return replace(residency, placements=(*residency.placements, (("pair", "diffusion"), "pageable")))


def _pinned_or_banded(residency: Residency) -> bool:
    """True when the residency keeps a tensor in page-locked host memory or runs the sampler in bands."""
    return "sampler" in residency.banded or any(placement == "pinned" for _, placement in residency.placements)


def sampling_keywords(residency: Residency) -> dict:
    """The sampling keywords of ``residency`` (``Model.sample_diffusion``), without those of the mode: ``host_pair``,
    and ``offload_whole`` with the sampler in bands or else the fixed-tile ``token_bias_projection`` of step 1a, with a
    tensor in page-locked host memory or the sampler in bands, and ``host_logits`` with the logits in host memory."""
    keywords = {}
    if _pinned_or_banded(residency):
        keywords["host_pair"] = residency.pinned("pair", "diffusion")
        if "sampler" in residency.banded:
            keywords["offload_whole"] = True
        else:
            keywords["token_bias_projection"] = "triton"   # step 1a, the bits of every later step
    if residency.pinned("logits", "diffusion"):
        keywords["host_logits"] = True
    return keywords


def run_keywords(decision: ModeDecision, request: ModeRequest, residency: Residency) -> tuple[int | None, dict, str]:
    """``FastPolicy.trimul_band_rows``, the sampling keywords of the mode (``Model.sample_diffusion``) and the name of
    the cache of a run: the mode's keywords (``modes.run_settings``) and the cache dtype of ``--diffusion-cache``. A
    ``Model`` with ``residency`` adds the residency's own (:func:`sampling_keywords`).

    Raises ``ValueError`` when the mode's pair in ordinary host memory and ``residency`` disagree.
    """
    if decision.offload and not residency.in_host("pair", "diffusion"):
        raise ValueError("the mode moves the pair to host memory for the sampler, and the residency keeps it on the "
                         "device")
    trimul_band_rows, sampling = run_settings(decision)
    cache = request.diffusion_cache
    if cache in PACKED_LOGIT_FORMATS:
        if residency.pinned("logits", "diffusion"):
            raise ValueError(f"--diffusion-cache {cache} cannot be combined with logits:diffusion in residency")
        if not sampling["cache_pair_logits"]:
            raise ValueError(f"--diffusion-cache {cache} requires store mode (cache_pair_logits=True)")
        sampling["packed_cache"] = cache
    elif cache != "float32":
        sampling["cache_dtype"] = DIFFUSION_CACHES[cache]
    return trimul_band_rows, sampling, cache


def template_output_in_bands(residency: Residency) -> bool | None:
    """Whether the template module from host memory runs its output product in bands, or ``None`` without the
    template phase, which runs the whole product."""
    if not residency.pinned("pair", "template"):
        return None
    return "template_output" in residency.banded
