"""Confidence and distogram heads of official AlphaFold 3.

Ports, at revision c0f97ed (Apache 2.0):

- ``alphafold3/model/network/confidence_head.py:34-329``: the pair initialisation from the trunk
  pair, the target features and the distogram of one sample's pseudo-beta atoms, the 4-layer
  confidence pairformer, and the PDE, PAE, pLDDT and experimentally-resolved heads with the
  TM-score-adjusted PAE.
- ``alphafold3/model/network/distogram_head.py:33-92``: the symmetric distogram logits and the
  contact probabilities.
- ``alphafold3/model/confidences.py:579-672`` and their call in ``model.py:183-221`` and
  ``model.py:384-404``: pTM, ipTM and the chain-pair ipTM matrix that the official runner derives
  from the TM-score-adjusted PAE.

The confidence head runs once per diffusion sample: ``model.py:328-339`` maps it over the sample
axis with ``mapping.sharded_map``. :func:`confidence_head` takes one sample.

These are the float32 reference path. The pair, single and target features are cast to ``dtype``
(``confidence_head.py:121-131``), float32 unless the caller asks for the official BF16 policy, and
the pair returns to float32 after the pairformer (``confidence_head.py:163``). The output heads
always run in float32. No function builds an autograd graph.

A trunk pair in host memory. With the whole-run offload the sampler leaves the trunk pair in a page-locked
:class:`~src.runtime.host_grid.HostGrid` (``diffusion.sample_diffusion``'s ``host_pair``). Both heads
then read it one band at a time, with the operations and the shapes of their bands of rows. The confidence
head builds its pair on the GPU from row bands, and its output heads write each band of the PAE and of both
TM-adjusted PAEs to host memory. The PDE and the distogram read a band of rows and the same band of columns
for each band of their output, so no whole logits exist. The PDE stays whole on the GPU until its average,
one reduction as in the banded path, and then goes to host memory too. With the pair grid in host memory for
the whole trunk (``TrunkOps.offload_whole_trunk``), the confidence pair lives in a host grid too: its bands
are built there, the confidence pairformer updates it there, and the output heads read its bands.
"""

from __future__ import annotations

import math
from collections.abc import Mapping

import torch

from src.kernels.primitives import full_float32_matmul, layer_norm, linear
from src.models.af3.features import GatherInfo, convert
from src.models.af3.templates import dgram_from_positions
from src.models.af3.trunk import CONFIDENCE_PAIRFORMER_SCOPE, REFERENCE_TRUNK_OPS, TrunkOps
from src.models.af3.weights import ParamScope
from src.ops.bands import rowwise, rowwise_slices
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid, HostSlabs, band_bounds, lockstep, read_bands
from src.runtime.memory import to_host_grid
from src.runtime.pair_stream import PairStream
from src.runtime.resfold import BandStream

__all__ = [
    "CONFIDENCE_HEAD_SCOPE", "DISTOGRAM_HEAD_SCOPE", "EMBED_FEATURES_SUBSCOPE", "OFFICIAL_CONFIDENCE_KEYS",
    "PORT_LOGIT_KEYS",
    "chain_pairwise_predicted_tm_scores", "confidence_head", "confidence_outputs", "contact_bin_mask",
    "distogram_bin_edges", "distogram_head", "embed_features", "error_bin_centers", "linspace32",
    "plddt_bin_centers", "predicted_tm_score", "ptm_iptm", "tmscore_adjusted_pae",
]

CONFIDENCE_HEAD_SCOPE = "diffuser/confidence_head"
DISTOGRAM_HEAD_SCOPE = "diffuser/distogram_head"
# _embed_features is a plain method of the Haiku module, so Haiku names its Linears under "~_embed_features".
EMBED_FEATURES_SUBSCOPE = "~_embed_features"
# The keys of the official confidence head output (confidence_head.py:273-279).
OFFICIAL_CONFIDENCE_KEYS = (
    "predicted_lddt", "predicted_experimentally_resolved", "full_pde", "average_pde", "full_pae",
    "tmscore_adjusted_pae_global", "tmscore_adjusted_pae_interface",
)
# The logits that the port adds on request. distance_logits is symmetrised. The pair logits are
# [N, N, 64] each, so they are not kept by default.
PORT_LOGIT_KEYS = ("distance_logits", "pae_logits", "plddt_logits", "experimentally_resolved_logits")

# ConfidenceHead.Config and PAEConfig (confidence_head.py:41-60).
MAX_ERROR_BIN = 31.0
NUM_ERROR_BINS = 64
NUM_PLDDT_BINS = 50
# DistogramHead.Config (distogram_head.py:33-43).
DISTOGRAM_FIRST_BREAK = 2.3125
DISTOGRAM_LAST_BREAK = 21.6875
DISTOGRAM_NUM_BINS = 64
CONTACT_THRESHOLD = 8.0
CONTACT_EPSILON = 1e-3
# The TM-score scale d0 = TM_D0_SCALE * (n - TM_D0_RES_OFFSET) ** (1/3) - TM_D0_OFFSET for n residues, with n
# clipped from below at TM_MIN_NUM_RES so that d0 stays positive (confidence_head.py:290-297, TM-score eq. 5).
TM_MIN_NUM_RES = 19
TM_D0_SCALE = 1.24
TM_D0_RES_OFFSET = 15
TM_D0_OFFSET = 1.8
# pLDDT in percent (confidence_head.py:259).
PLDDT_SCALE = 100.0
# The epsilon of the normalized pair mask of the pTM (confidences.py:627-629).
PTM_MASK_EPS = 1e-8
# The ranking score 0.8 ipTM + 0.2 pTM (model.py:404, confidences.py:57).
IPTM_WEIGHT = 0.8
PTM_WEIGHT = 0.2


def _ln(p: ParamScope, sub: str, x):
    """``hm.LayerNorm`` with its defaults: scale, offset, fast variance, 16-bit upcast."""
    return layer_norm(x, p.get(sub, "scale"), p.get(sub, "offset"), fast_variance=True)


# ------------------------------------------------------------------ bin tables


def linspace32(start: float, stop: float, num: int, device=None) -> torch.Tensor:
    """``jnp.linspace(start, stop, num)`` in float32, computed in float64 and rounded once.

    For the bin tables of these heads, JAX run op by op gives exactly these correctly rounded values.
    Compiled by XLA, as the official heads run, 5 of the 63 distogram breaks and 5 of the 39 lower
    breaks of ``dgram_from_positions`` are one unit in the last place away (``xla`` on CPU, recorded by
    the reference tests).
    """
    return torch.linspace(start, stop, num, dtype=torch.float64).to(device=device, dtype=torch.float32)


def error_bin_centers(max_error_bin: float = MAX_ERROR_BIN, num_bins: int = NUM_ERROR_BINS, device=None):
    """The PDE and PAE bin centres, ``confidence_head.py:180-191`` and ``211-220``.

    ``num_bins - 1`` breaks from 0 to ``max_error_bin``, shifted by half a step, and a catch-all bin one
    step beyond the last break.
    """
    breaks = linspace32(0.0, max_error_bin, num_bins - 1, device=device)
    step = breaks[1] - breaks[0]
    centers = breaks + step / 2
    return torch.cat([centers, centers[-1:] + step])


def plddt_bin_centers(num_bins: int = NUM_PLDDT_BINS, device=None):
    """``jnp.arange(0.5 * w, 1.0, w)`` with ``w = 1 / num_bins`` (``confidence_head.py:254-255``).

    JAX evaluates it as ``float32(start) + float32(step) * iota``.
    """
    width = 1.0 / num_bins
    count = max(0, math.ceil((1.0 - 0.5 * width) / width))
    start = torch.tensor(0.5 * width, dtype=torch.float32, device=device)
    step = torch.tensor(width, dtype=torch.float32, device=device)
    return start + step * torch.arange(count, dtype=torch.float32, device=device)


def distogram_bin_edges(first_break: float = DISTOGRAM_FIRST_BREAK, last_break: float = DISTOGRAM_LAST_BREAK,
                        num_bins: int = DISTOGRAM_NUM_BINS, device=None):
    """``bin_edges`` of the distogram head (``distogram_head.py:74-78``): ``num_bins - 1`` breaks."""
    return linspace32(first_break, last_break, num_bins - 1, device=device)


def contact_bin_mask(breaks: torch.Tensor) -> torch.Tensor:
    """``distogram_head.py:80-82``: 1 for the bins whose top edge is at most ``8 + 1e-3`` angstrom."""
    bin_tops = torch.cat([breaks, breaks[-1:] + (breaks[-1] - breaks[-2])])
    threshold = CONTACT_THRESHOLD + CONTACT_EPSILON
    return (bin_tops <= threshold).to(torch.float32)


# ------------------------------------------------------------------ confidence head


@torch.no_grad()
def embed_features(p: ParamScope, dense_atom_positions, token_atoms_to_pseudo_beta: GatherInfo, pair_mask,
                   pair_act, target_feat, *, band_rows: int | None = None):
    """``ConfidenceHead._embed_features``, ``confidence_head.py:72-99``. ``p`` is the head's scope.

    The left projection broadcasts along the second pair axis and the right projection along the
    first: ``out[i, j] = left(target_feat[j]) + right(target_feat[i]) + distogram_feat_project(dgram[i, j])``.
    The distogram of the pseudo-beta positions is masked by the token pair mask only. ``band_rows``
    builds the distogram and the sum one band of rows at a time, with the same operations.
    """
    embed = _feature_rows(p, dense_atom_positions, token_atoms_to_pseudo_beta, pair_mask, target_feat, pair_act.dtype)
    return rowwise_slices(embed, pair_act.shape[0], band_rows)


def _feature_rows(p: ParamScope, dense_atom_positions, token_atoms_to_pseudo_beta: GatherInfo, pair_mask,
                  target_feat, dtype):
    """``embed(rows)``: those rows of :func:`embed_features` in ``dtype``, each band with its own operations."""
    q = p.child(EMBED_FEATURES_SUBSCOPE)
    left = linear(target_feat, q.get("left_target_feat_project", "weights")).to(dtype)
    right = linear(target_feat, q.get("right_target_feat_project", "weights")).to(dtype)
    positions = convert(token_atoms_to_pseudo_beta, dense_atom_positions, layout_axes=(-3, -2))

    def embed(rows):
        dgram = dgram_from_positions(positions, rows=rows) * pair_mask[rows, :, None]
        part = left + right[rows, None]
        return part + linear(dgram.to(dtype), q.get("distogram_feat_project", "weights"))

    return embed


@torch.no_grad()
def tmscore_adjusted_pae(asym_id, seq_mask, pair_mask, bin_centers, pae_probs):
    """``ConfidenceHead._get_tmscore_adjusted_pae``, ``confidence_head.py:281-329``.

    Returns ``(global, interface)``: the expected TM-score term ``sum_b p_ij(b) / (1 + (c_b / d0)^2)``
    per token pair. ``d0 = 1.24 (max(n, 19) - 15)^(1/3) - 1.8`` takes ``n`` as the number of real
    tokens for the global version and, for the interface version, as the token count of the chains
    of ``i`` and ``j`` (one chain counted once). ``pair_mask`` is boolean.
    """
    num_global_tokens, num_interface_tokens = _tm_token_counts(asym_id, seq_mask, pair_mask)
    return _tm_adjusted(num_global_tokens, bin_centers, pae_probs), _tm_adjusted(num_interface_tokens, bin_centers,
                                                                                   pae_probs)


def _tm_adjusted(num_tokens, bin_centers, pae_probs):
    clipped_num_res = num_tokens.clamp_min(TM_MIN_NUM_RES)
    d0 = TM_D0_SCALE * (clipped_num_res - TM_D0_RES_OFFSET).to(torch.float32) ** (1.0 / 3) - TM_D0_OFFSET
    d0 = d0[:, :, None]
    tm_per_bin = 1.0 / (1 + bin_centers[None, None, :].square() / d0.square())
    return (pae_probs * tm_per_bin).sum(-1)


def _tm_token_counts(asym_id, seq_mask, pair_mask):
    """The token counts of :func:`tmscore_adjusted_pae`: global and interface, per token pair."""
    pair_mask = pair_mask.to(torch.bool)
    x = asym_id[None, :] == asym_id[:, None]
    num_chain_tokens = (x & pair_mask).sum(-1)
    num_interface_tokens = num_chain_tokens[None, :] + num_chain_tokens[:, None]
    # Don't double-count within a single chain (confidence_head.py:313-314).
    half = torch.div(num_interface_tokens, 2, rounding_mode="floor")
    num_interface_tokens = num_interface_tokens - x * half
    num_interface_tokens = num_interface_tokens * pair_mask
    num_real = int(seq_mask.to(torch.bool).sum())
    num_global_tokens = torch.full(pair_mask.shape, num_real, device=pair_mask.device)
    return num_global_tokens, num_interface_tokens


def _chain_token_counts(asym_id, seq_mask, bounds):
    """``num_chain_tokens`` of :func:`_tm_token_counts` for the pair mask of the boolean ``seq_mask``, one
    band of rows at a time. The counts are sums of integers, so they equal the count of the whole grid."""
    counts = torch.empty(seq_mask.shape[0], dtype=torch.int64, device=seq_mask.device)
    for start, stop in bounds:
        rows = slice(start, stop)
        same_chain = asym_id[None, :] == asym_id[rows, None]
        counts[rows] = (same_chain & (seq_mask[rows, None] & seq_mask[None, :])).sum(-1)
    return counts


def _tm_token_counts_rows(asym_id, pair_mask_rows, num_chain_tokens, num_real: int, rows: slice):
    """The ``rows`` of :func:`_tm_token_counts`, from the chain counts of :func:`_chain_token_counts`. They are
    integers, so each band equals those rows of the whole count."""
    same_chain = asym_id[None, :] == asym_id[rows, None]
    num_interface_tokens = num_chain_tokens[None, :] + num_chain_tokens[rows, None]
    half = torch.div(num_interface_tokens, 2, rounding_mode="floor")
    num_interface_tokens = (num_interface_tokens - same_chain * half) * pair_mask_rows
    num_global_tokens = torch.full(pair_mask_rows.shape, num_real, device=pair_mask_rows.device)
    return num_global_tokens, num_interface_tokens


@torch.no_grad()
def confidence_outputs(p: ParamScope, pair_act, single_act, seq_mask, asym_id, pair_mask, *,
                       return_intermediates: bool = False, band_rows: int | None = None):
    """The output heads after the pairformer, ``confidence_head.py:163-279``.

    ``pair_act`` and ``single_act`` are the pairformer outputs, and ``pair_mask`` is the pair mask in the
    activation dtype. The pair and single are cast to float32 here, as the official head does.
    Returns the official output dictionary (:data:`OFFICIAL_CONFIDENCE_KEYS`). With
    ``return_intermediates`` it also holds the four logits of :data:`PORT_LOGIT_KEYS`, the distance
    logits after symmetrisation.

    ``band_rows`` computes the pair outputs in bands of rows, so only one band of the 64-bin logits and
    probabilities exists at a time. The half distance logits stay whole, since the symmetrisation
    reads them by columns. The operations per token pair are the same.
    """
    num_residues = seq_mask.shape[0]
    if pair_act.shape[:2] != (num_residues, num_residues):
        raise ValueError(f"pair {tuple(pair_act.shape)} does not match {num_residues} tokens")
    if band_rows is not None and not return_intermediates:
        return _confidence_outputs_banded(p, pair_act, single_act, seq_mask, asym_id, pair_mask, band_rows)
    pair_act = pair_act.to(torch.float32)

    # Predicted distance error, symmetrised (confidence_head.py:166-200).
    left_distance_logits = linear(_ln(p, "logits_ln", pair_act),
                                  p.get("left_half_distance_logits", "weights"))
    distance_logits = left_distance_logits + left_distance_logits.transpose(-2, -3)
    bin_centers = error_bin_centers(MAX_ERROR_BIN, left_distance_logits.shape[-1], device=pair_act.device)
    distance_probs = torch.softmax(distance_logits, dim=-1)
    pred_distance_error = (distance_probs * bin_centers).sum(-1) * pair_mask
    average_pred_distance_error = pred_distance_error.sum(dim=(-2, -1)) / pair_mask.sum(dim=(-2, -1))

    # Predicted aligned error, not symmetrised (confidence_head.py:202-228).
    pae_logits = linear(_ln(p, "pae_logits_ln", pair_act), p.get("pae_logits", "weights"))
    bin_centers = error_bin_centers(MAX_ERROR_BIN, pae_logits.shape[-1], device=pair_act.device)
    pae_probs = torch.softmax(pae_logits, dim=-1)
    seq_mask_bool = seq_mask.to(torch.bool)
    pair_mask_bool = seq_mask_bool[:, None] & seq_mask_bool[None, :]
    pae = (pae_probs * bin_centers).sum(-1) * pair_mask_bool

    # confidence_head.py:230-243, outside the bfloat16 context.
    tm_global, tm_interface = tmscore_adjusted_pae(asym_id, seq_mask, pair_mask_bool, bin_centers, pae_probs)
    if return_intermediates:
        # pLDDT per dense atom (confidence_head.py:246-259), experimentally resolved (:261-271).
        single32 = single_act.to(torch.float32)
        plddt_logits = linear(_ln(p, "plddt_logits_ln", single32), p.get("plddt_logits", "weights"))
        resolved_logits = linear(_ln(p, "experimentally_resolved_ln", single32),
                                 p.get("experimentally_resolved_logits", "weights"))

    out = {
        **_single_outputs(p, single_act),
        "full_pde": pred_distance_error,
        "average_pde": average_pred_distance_error,
        "full_pae": pae,
        "tmscore_adjusted_pae_global": tm_global,
        "tmscore_adjusted_pae_interface": tm_interface,
    }
    if return_intermediates:
        out.update(distance_logits=distance_logits, pae_logits=pae_logits, plddt_logits=plddt_logits,
                   experimentally_resolved_logits=resolved_logits)
    return out


def _single_outputs(p: ParamScope, single_act):
    """pLDDT and experimentally resolved (``confidence_head.py:246-271``) from the float32 single."""
    single_act = single_act.to(torch.float32)
    plddt_logits = linear(_ln(p, "plddt_logits_ln", single_act), p.get("plddt_logits", "weights"))
    centers = plddt_bin_centers(plddt_logits.shape[-1], device=single_act.device)
    resolved_logits = linear(_ln(p, "experimentally_resolved_ln", single_act),
                             p.get("experimentally_resolved_logits", "weights"))
    return {"predicted_lddt": (torch.softmax(plddt_logits, dim=-1) * centers).sum(-1) * PLDDT_SCALE,
            "predicted_experimentally_resolved": torch.softmax(resolved_logits, dim=-1)[..., 1]}


def _confidence_outputs_banded(p: ParamScope, pair_act, single_act, seq_mask, asym_id, pair_mask, band_rows: int):
    """:func:`confidence_outputs` with the pair outputs in bands of rows."""
    n = pair_act.shape[0]
    left = rowwise(lambda x: linear(_ln(p, "logits_ln", x.to(torch.float32)),
                                    p.get("left_half_distance_logits", "weights")), pair_act, band_rows)
    pde_centers = error_bin_centers(MAX_ERROR_BIN, left.shape[-1], device=left.device)
    seq_mask_bool = seq_mask.to(torch.bool)
    pair_mask_bool = seq_mask_bool[:, None] & seq_mask_bool[None, :]
    num_global, num_interface = _tm_token_counts(asym_id, seq_mask, pair_mask_bool)
    pde, pae = left.new_empty((n, n)), left.new_empty((n, n))
    tm_global, tm_interface = left.new_empty((n, n)), left.new_empty((n, n))
    for r0 in range(0, n, band_rows):
        rows = slice(r0, r0 + band_rows)
        distance_probs = torch.softmax(left[rows] + left[:, rows].transpose(0, 1), dim=-1)
        pde[rows] = (distance_probs * pde_centers).sum(-1) * pair_mask[rows]
        del distance_probs
        pae_logits = linear(_ln(p, "pae_logits_ln", pair_act[rows].to(torch.float32)), p.get("pae_logits", "weights"))
        pae_centers = error_bin_centers(MAX_ERROR_BIN, pae_logits.shape[-1], device=left.device)
        pae_probs = torch.softmax(pae_logits, dim=-1)
        pae[rows] = (pae_probs * pae_centers).sum(-1) * pair_mask_bool[rows]
        tm_global[rows] = _tm_adjusted(num_global[rows], pae_centers, pae_probs)
        tm_interface[rows] = _tm_adjusted(num_interface[rows], pae_centers, pae_probs)
    return {**_single_outputs(p, single_act), "full_pde": pde,
            "average_pde": pde.sum(dim=(-2, -1)) / pair_mask.sum(dim=(-2, -1)), "full_pae": pae,
            "tmscore_adjusted_pae_global": tm_global, "tmscore_adjusted_pae_interface": tm_interface}


# The [N, N] outputs that the heads of a host pair write to host memory band by band.
_HOST_ROW_KEYS = ("full_pae", "tmscore_adjusted_pae_global", "tmscore_adjusted_pae_interface")


def _host_outputs(keys, n: int, device) -> dict[str, HostGrid]:
    """One ``[N, N, 1]`` float32 host grid per key, page-locked when its bands come from a GPU."""
    return {key: HostGrid(n, 1, torch.float32, pin=torch.device(device).type == "cuda") for key in keys}


def _to_host(values):
    """A GPU ``[N, N]`` float32 tensor moved to host memory through a page-locked grid. A CPU tensor stays."""
    if not values.is_cuda:
        return values
    grid = to_host_grid(values[..., None])
    try:
        return grid.release()[..., 0]
    finally:
        grid.close()


def _confidence_rows(pair_act, band_rows: int):
    """The bands of rows of the confidence pair, ``(start, stop, rows)``: slices of a tensor, or the bands of a
    :class:`PairStream` read from host memory."""
    if isinstance(pair_act, BandStream):
        yield from pair_act.read(band_rows)
        return
    for start, stop in band_bounds(pair_act.shape[0], band_rows):
        yield start, stop, pair_act[start:stop]


def _row_outputs_to_host(p: ParamScope, pair_act, seq_mask, asym_id, band_rows: int):
    """The first loop of the output heads of a host pair, over bands of rows of the confidence pair.

    Each band writes its rows of the PAE and of both TM-adjusted PAEs to host memory, with the operations of
    :func:`_confidence_outputs_banded`. It makes no left half distance logits: :func:`_pde_by_rows` makes them
    band by band. Returns the three outputs as ``[N, N]`` host tensors. ``pair_act`` is the confidence pair on
    the device, or a :class:`PairStream` of it in host memory.
    """
    n, device = pair_act.shape[0] if isinstance(pair_act, torch.Tensor) else pair_act.n, pair_act.device
    bounds = band_bounds(n, band_rows)
    seq_mask = seq_mask.to(torch.bool)
    num_real = int(seq_mask.sum())
    num_chain_tokens = _chain_token_counts(asym_id, seq_mask, bounds)
    grids = _host_outputs(_HOST_ROW_KEYS, n, device)
    try:
        for start, stop, pair_rows in _confidence_rows(pair_act, band_rows):
            rows = slice(start, stop)
            x = pair_rows.to(torch.float32)
            del pair_rows
            pae_logits = linear(_ln(p, "pae_logits_ln", x), p.get("pae_logits", "weights"))
            del x
            pae_centers = error_bin_centers(MAX_ERROR_BIN, pae_logits.shape[-1], device=device)
            pae_probs = torch.softmax(pae_logits, dim=-1)
            del pae_logits
            pair_mask_rows = seq_mask[rows, None] & seq_mask[None, :]
            num_global, num_interface = _tm_token_counts_rows(asym_id, pair_mask_rows, num_chain_tokens, num_real,
                                                              rows)
            bands = {"full_pae": (pae_probs * pae_centers).sum(-1) * pair_mask_rows,
                     "tmscore_adjusted_pae_global": _tm_adjusted(num_global, pae_centers, pae_probs),
                     "tmscore_adjusted_pae_interface": _tm_adjusted(num_interface, pae_centers, pae_probs)}
            for key, band in bands.items():
                grids[key].store_rows(start, stop, band[..., None])
            del bands, pae_probs
        return {key: grids[key].release()[..., 0] for key in _HOST_ROW_KEYS}
    finally:
        for grid in grids.values():
            grid.close()


def _pair_bands(pair, axis: str, band_rows: int, device, prefetch_depth: int):
    """The bands of ``axis`` of a pair, ``(start, stop, band)``: slices of a tensor on the device, or the bands of a
    :class:`HostGrid` that a read ring of their own moves to ``device``."""
    if isinstance(pair, HostGrid):
        yield from read_bands(pair, axis, band_rows, device, prefetch_depth=prefetch_depth)
        return
    for start, stop in band_bounds(pair.shape[0], band_rows):
        yield start, stop, pair[start:stop] if axis == "rows" else pair[:, start:stop]


def _rows_of(pair, start: int, stop: int, device):
    """Rows ``start`` to ``stop`` of a pair on the device: a slice of a tensor, or a copy from a :class:`HostGrid`."""
    if not isinstance(pair, HostGrid):
        return pair[start:stop]
    rows = torch.empty(pair.band_shape("rows", start, stop), dtype=pair.dtype, device=device)
    loaded = pair.load("rows", start, stop, rows)
    if loaded is not None:
        torch.cuda.current_stream(device).wait_event(loaded)
    return rows


def _left_logit_bands(pair, project, band_rows: int, device, *, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH):
    """The left half logits of each band ``r`` of a pair, ``(start, stop, rows, columns)``: ``project`` of rows ``r``,
    ``[rows, N, bins]``, and of columns ``r``, ``[N, rows, bins]``. ``project`` maps a contiguous float32 band of
    the pair to its logits, one pair at a time. ``pair`` is an ``[N, N, C]`` tensor on ``device`` or a
    :class:`HostGrid`, so only bands of the logits exist on the device.

    Each logit comes from a ``project`` of the shape that computes it in the banded path, ``N`` times the rows of its
    row band, with the tail rule of :func:`_distogram_from_host`:

    - The row band is the banded path's ``project`` of band ``r``.
    - The column band is one ``project`` of ``N`` times a whole band's rows. A tail column band is padded with zeros
      to a whole band before ``project``.
    - The column band's rows in the tail row band come from the tail row band's own ``project``, which runs once
      before the first band.

    A logit of a column band sits at another row of the same shape, which changes no sum unless a kernel splits its
    sums by the place of the row.
    """
    n = pair.n if isinstance(pair, HostGrid) else pair.shape[0]
    channels = pair.channels if isinstance(pair, HostGrid) else pair.shape[-1]
    bounds = band_bounds(n, band_rows)
    whole = bounds[0][1] - bounds[0][0]
    tail_start, tail_stop = bounds[-1]
    tail_left = None
    if tail_stop - tail_start < whole:
        tail = _rows_of(pair, tail_start, tail_stop, device)
        tail_left = project(tail.to(torch.float32))
        del tail
    bands = zip(_pair_bands(pair, "rows", band_rows, device, prefetch_depth),
                _pair_bands(pair, "columns", band_rows, device, prefetch_depth), strict=True)
    for (start, stop, row_band), (_, _, column_band) in bands:
        is_tail = tail_left is not None and start == tail_start
        left_rows = tail_left if is_tail else project(row_band.to(torch.float32))
        columns = column_band.to(torch.float32)
        if is_tail:
            padded = columns.new_zeros((n, whole, channels))
            padded[:, :stop - start] = columns
            columns = padded
        left_columns = project(columns.contiguous())[:, :stop - start]  # a band of a tensor is a strided view
        del columns
        if tail_left is not None:
            left_columns[tail_start:] = tail_left[:, start:stop]
        yield start, stop, left_rows, left_columns
        del left_rows, left_columns


def _pde_by_rows(p: ParamScope, pair_act, pair_mask, band_rows: int, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH):
    """The PDE of the confidence pair, one band of rows at a time, and its average.

    Band ``r`` makes the left half distance logits of rows ``r`` and of columns ``r`` of the confidence pair
    (:func:`_left_logit_bands`), so no whole logits exist. ``pair_act`` is the confidence pair on the device, or
    its :class:`HostGrid`, whose bands two read rings of ``prefetch_depth`` bands move to the device.

    The PDE stays whole on the device, so its average is one reduction over it, as in
    :func:`_confidence_outputs_banded`. A sum over bands, or on the host, would add in another order.
    """
    weights = p.get("left_half_distance_logits", "weights")
    device = pair_mask.device
    n = pair_mask.shape[0]
    pde_centers = error_bin_centers(MAX_ERROR_BIN, weights.shape[-1], device=device)
    pde = torch.empty((n, n), dtype=torch.float32, device=device)
    for start, stop, left_rows, left_columns in _left_logit_bands(
            pair_act, lambda x: linear(_ln(p, "logits_ln", x), weights), band_rows, device,
            prefetch_depth=prefetch_depth):
        rows = slice(start, stop)
        distance_probs = torch.softmax(left_rows + left_columns.transpose(0, 1), dim=-1)
        del left_rows, left_columns
        pde[rows] = (distance_probs * pde_centers).sum(-1) * pair_mask[rows]
        del distance_probs
    return pde, pde.sum(dim=(-2, -1)) / pair_mask.sum(dim=(-2, -1))


def _confidence_head_from_host(p: ParamScope, dense_atom_positions, embeddings: Mapping, seq_mask, pair_mask,
                               token_atoms_to_pseudo_beta: GatherInfo, asym_id, *, dtype, num_layers,
                               return_intermediates: bool, ops: TrunkOps, host_grid: HostGrid | None = None,
                               slabs: HostSlabs | None = None):
    """:func:`confidence_head` with the trunk pair in host memory, a :class:`HostGrid`.

    Each band of the confidence pair is that band of the trunk pair plus the same band of the feature
    embedding: the sum of the GPU path, in bands of ``ops.band_rows``. The pairformer runs on the whole
    confidence pair on the GPU. The output heads then read it in two passes and free it. The first pass reads
    its bands of rows and writes the PAE and both TM-adjusted PAEs to host memory one band at a time. The
    second pass reads each band of rows and the same band of columns for the left half distance logits of that
    band, so no whole logits exist. The PDE stays whole on the GPU for its average and then goes to host memory.
    The values are those of the GPU path with the same ``ops``.

    With ``ops.offload_whole_trunk`` the confidence pair lives in ``host_grid``, an ``[N, N, 128]`` host grid
    of ``dtype``: each band is built on the device and stored there, the streamed pairformer updates it there,
    and the output heads read its bands: the first pass through the pair stream, the second pass through two
    read rings of its own. Without ``host_grid`` the head makes one and closes it. A caller that runs the head
    for several samples passes one grid to each (``Model.confidence_heads``). ``slabs``, a
    :class:`~src.runtime.host_grid.HostSlabs` of the confidence pair's size, then holds operand ``b`` of the streamed
    pairformer's triangle multiplications in the tile schedule: the pair stream carries it (``stacks.host``).
    """
    grid = embeddings["pair"]
    if slabs is not None and not ops.offload_whole_trunk:
        raise ValueError("the slabs of operand b ride on the confidence pair's stream of ops.offload_whole_trunk, "
                         "which is not set")
    if return_intermediates:
        raise ValueError("a trunk pair in host memory gives no intermediates: they are whole pair tensors")
    band_rows = ops.band_rows
    if band_rows is None:
        raise ValueError("a trunk pair in host memory needs ops.band_rows, the rows of one band")
    single_act = embeddings["single"].to(dtype)
    target_feat = embeddings["target_feat"].to(dtype)
    device, n = single_act.device, grid.n
    embed = _feature_rows(p, dense_atom_positions, token_atoms_to_pseudo_beta, pair_mask, target_feat, dtype)
    if not ops.offload_whole_trunk:
        pair_act = torch.empty((n, n, grid.channels), dtype=dtype, device=device)
        for start, stop, band in read_bands(grid, "rows", band_rows, device,
                                            prefetch_depth=ops.copy.depth("confidence")):
            rows = slice(start, stop)
            torch.add(band.to(dtype), embed(rows), out=pair_act[rows])
        del band  # the last band's ring buffer, which would live until the head returns
        pair_act, single_act = ops.pairformer_stack(p.params, pair_act, single_act, pair_mask, seq_mask,
                                                    scope=CONFIDENCE_PAIRFORMER_SCOPE, num_layers=num_layers)
        row_outputs = _row_outputs_to_host(p, pair_act, seq_mask, asym_id, band_rows)
        pde, average_pde = _pde_by_rows(p, pair_act, pair_mask, band_rows)
        del pair_act
    else:
        own = host_grid is None
        if own:
            host_grid = HostGrid(n, grid.channels, dtype, pin=device.type == "cuda")
        elif (host_grid.n, host_grid.channels, host_grid.dtype) != (n, grid.channels, dtype):
            raise ValueError(f"the confidence grid must be [{n}, {n}, {grid.channels}] {dtype}, got "
                             f"[{host_grid.n}, {host_grid.n}, {host_grid.channels}] {host_grid.dtype}")
        try:
            depth = ops.copy.depth("confidence")
            confidence = PairStream(host_grid, device, band_rows, prefetch_depth=depth, slabs=slabs)
            for (start, stop, band), (_, _, pair_rows) in lockstep(read_bands(grid, "rows", band_rows, device,
                                                                              prefetch_depth=depth),
                                                                   confidence.write()):
                torch.add(band.to(dtype), embed(slice(start, stop)), out=pair_rows)
            del band, pair_rows  # the last band's ring buffers, which would live until the head returns
            confidence, single_act = ops.pairformer_stack(p.params, confidence, single_act, pair_mask, seq_mask,
                                                          scope=CONFIDENCE_PAIRFORMER_SCOPE, num_layers=num_layers)
            row_outputs = _row_outputs_to_host(p, confidence, seq_mask, asym_id, band_rows)
            del confidence  # the stream's pool: the PDE reads the grid with read rings of its own
            pde, average_pde = _pde_by_rows(p, host_grid, pair_mask, band_rows, depth)
        finally:
            if own:
                host_grid.close()
    return {**_single_outputs(p, single_act), "full_pde": _to_host(pde), "average_pde": average_pde,
            **row_outputs}


@torch.no_grad()
def confidence_head(p: ParamScope, dense_atom_positions, embeddings: Mapping[str, torch.Tensor], seq_mask,
                    token_atoms_to_pseudo_beta: GatherInfo, asym_id, *, dtype=torch.float32,
                    num_layers: int | None = None, return_intermediates: bool = False,
                    ops: TrunkOps = REFERENCE_TRUNK_OPS, host_grid: HostGrid | None = None,
                    slabs: HostSlabs | None = None):
    """``ConfidenceHead.__call__``, ``confidence_head.py:101-279``, for one sample.

    ``dense_atom_positions`` is ``[N, 24, 3]``. ``embeddings`` holds the trunk ``pair`` ``[N, N, 128]``,
    ``single`` ``[N, 384]`` and ``target_feat`` ``[N, 447]``. ``seq_mask`` is the token mask, boolean
    in the official batch. ``dtype`` is float32, or BF16 for ``GlobalConfig.bfloat16='all'``.

    The pairformer gets the uncast ``seq_mask`` (``confidence_head.py:155``). ``p`` must be the
    head's own scope, :data:`CONFIDENCE_HEAD_SCOPE`, as the pairformer runs under
    ``trunk.CONFIDENCE_PAIRFORMER_SCOPE``. The result is the official output dictionary. With
    ``return_intermediates`` it also holds the four logits of :func:`confidence_outputs`,
    ``pair_init`` (the pair after the feature embedding), and ``pair_after_stack`` and
    ``single_after_stack`` in float32.

    The trunk ``pair`` may be a :class:`HostGrid` in host memory. The head then reads it in bands of
    ``ops.band_rows`` rows and returns the ``[N, N]`` outputs in host memory, with the same values
    (:func:`_confidence_head_from_host`). It returns no intermediates then. With ``ops.offload_whole_trunk``
    the trunk pair must be in host memory, ``host_grid`` may hold the confidence pair and ``slabs`` operand ``b`` of
    the tile schedule.
    """
    if p.scope != CONFIDENCE_HEAD_SCOPE or p.layer is not None:
        raise ValueError(f"the confidence head runs under {CONFIDENCE_HEAD_SCOPE!r}, got {p.scope!r}")
    seq_mask_cast = seq_mask.to(dtype)
    pair_mask = (seq_mask_cast[:, None] * seq_mask_cast[None, :]).to(dtype)
    if isinstance(embeddings["pair"], HostGrid):
        return _confidence_head_from_host(p, dense_atom_positions, embeddings, seq_mask, pair_mask,
                                          token_atoms_to_pseudo_beta, asym_id, dtype=dtype, num_layers=num_layers,
                                          return_intermediates=return_intermediates, ops=ops, host_grid=host_grid,
                                          slabs=slabs)
    if slabs is not None:
        raise ValueError("the slabs of operand b ride on the confidence pair's stream, which needs the trunk pair in "
                         "host memory")
    if ops.offload_whole_trunk:
        raise ValueError("the streamed confidence pairformer (ops.offload_whole_trunk) reads the trunk pair from "
                         "host memory: pass it as a HostGrid")
    pair_act = embeddings["pair"].to(dtype)
    single_act = embeddings["single"].to(dtype)
    target_feat = embeddings["target_feat"].to(dtype)

    # A new tensor, not the trunk pair, so a stack that updates its input in place leaves the trunk pair alone.
    pair_act = pair_act + embed_features(p, dense_atom_positions, token_atoms_to_pseudo_beta, pair_mask,
                                         pair_act, target_feat, band_rows=ops.band_rows)
    pair_init = pair_act.to(torch.float32, copy=True) if return_intermediates else None
    pair_act, single_act = ops.pairformer_stack(p.params, pair_act, single_act, pair_mask, seq_mask,
                                                scope=CONFIDENCE_PAIRFORMER_SCOPE, num_layers=num_layers)
    out = confidence_outputs(p, pair_act, single_act, seq_mask, asym_id, pair_mask,
                             return_intermediates=return_intermediates, band_rows=ops.band_rows)
    if return_intermediates:
        out.update(pair_init=pair_init, pair_after_stack=pair_act.to(torch.float32),
                   single_after_stack=single_act.to(torch.float32))
    return out


# ------------------------------------------------------------------ distogram head


@torch.no_grad()
def distogram_head(p: ParamScope, pair_act, seq_mask, *, return_distogram: bool = False,
                   band_rows: int | None = None, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH):
    """``DistogramHead.__call__``, ``distogram_head.py:55-92``.

    ``pair_act`` is the trunk pair. ``model.py:298`` casts it to float32 after every trunk pass, so the
    official head always computes in float32. The head casts it to float32 here too, so a BF16 pair
    gets the same float32 head. The logits are symmetrised. ``contact_probs`` sums the probability of
    the bins whose top edge is at most ``8.001`` angstrom, the first 19 bins, over real token pairs.
    ``band_rows`` symmetrises and reduces one band of rows at a time, unless the logits are returned.
    ``pair_act`` may be a :class:`HostGrid`, the trunk pair in host memory. Each band then reads its rows and
    the same band of columns (:func:`_distogram_from_host`), and the head returns no logits.
    """
    if isinstance(pair_act, HostGrid):
        return _distogram_from_host(p, pair_act, seq_mask, return_distogram=return_distogram, band_rows=band_rows,
                                    prefetch_depth=prefetch_depth)
    seq_mask = seq_mask.to(torch.bool)
    pair_mask = seq_mask[:, None] & seq_mask[None, :]
    if band_rows is not None and not return_distogram:
        left = rowwise(lambda x: linear(x.to(torch.float32), p.get("half_logits", "weights")), pair_act, band_rows)
        breaks = distogram_bin_edges(num_bins=left.shape[-1], device=left.device)
        is_contact_bin = contact_bin_mask(breaks).to(left.dtype)
        contact_probs = left.new_empty(pair_mask.shape)
        for r0 in range(0, pair_mask.shape[0], band_rows):
            rows = slice(r0, r0 + band_rows)
            probs = torch.softmax(left[rows] + left[:, rows].transpose(0, 1), dim=-1)
            with full_float32_matmul():  # distogram_head.py:84, Precision.HIGHEST
                contact_probs[rows] = torch.einsum("ijk,k->ij", probs, is_contact_bin)
        return {"bin_edges": breaks, "contact_probs": pair_mask * contact_probs}
    pair_act = pair_act.to(torch.float32)
    left_half_logits = linear(pair_act, p.get("half_logits", "weights"))
    logits = left_half_logits + left_half_logits.transpose(-2, -3)
    probs = torch.softmax(logits, dim=-1)
    breaks = distogram_bin_edges(num_bins=logits.shape[-1], device=pair_act.device)
    is_contact_bin = contact_bin_mask(breaks)
    with full_float32_matmul():  # distogram_head.py:84, Precision.HIGHEST
        contact_probs = torch.einsum("ijk,k->ij", probs, is_contact_bin.to(probs.dtype))
    contact_probs = pair_mask * contact_probs
    out = {"bin_edges": breaks, "contact_probs": contact_probs}
    if return_distogram:
        out["distogram"] = logits
    return out


def _distogram_from_host(p: ParamScope, grid: HostGrid, seq_mask, *, return_distogram: bool, band_rows,
                         prefetch_depth: int = DEFAULT_PREFETCH_DEPTH):
    """:func:`distogram_head` in bands, from the trunk pair in host memory.

    Band ``r`` reads rows ``r`` and columns ``r`` of the grid and projects both to the left half logits, so
    only bands of the logits exist on the GPU. Each logit comes from a matrix product of the shape that
    computes it in the banded path, ``N`` times the rows of its row band:

    - The row band is the banded path's product of band ``r``.
    - The column band is one product of ``N`` times a whole band's rows. A tail column band is padded with
      zeros to a whole band.
    - The column band's rows in the tail row band come from the tail row band's own product, which runs once
      before the first band.

    cuBLAS picks its kernel by shape, so each logit gets the kernel of the banded path. A logit of a column
    band sits at another row of that product, which changes no sum unless the kernel splits its sums.
    """
    if return_distogram:
        raise ValueError("a trunk pair in host memory gives no distogram logits: they are a whole pair tensor")
    if band_rows is None:
        raise ValueError("a trunk pair in host memory needs band_rows, the rows of one band")
    device = seq_mask.device
    seq_mask = seq_mask.to(torch.bool)
    pair_mask = seq_mask[:, None] & seq_mask[None, :]
    weights = p.get("half_logits", "weights")
    breaks = distogram_bin_edges(num_bins=weights.shape[-1], device=device)
    is_contact_bin = contact_bin_mask(breaks)
    contact_probs = torch.empty(pair_mask.shape, dtype=torch.float32, device=device)
    bounds = band_bounds(grid.n, band_rows)
    whole = bounds[0][1] - bounds[0][0]
    tail_start, tail_stop = bounds[-1]
    tail_left = None
    if tail_stop - tail_start < whole:
        tail = torch.empty(grid.band_shape("rows", tail_start, tail_stop), dtype=grid.dtype, device=device)
        loaded = grid.load("rows", tail_start, tail_stop, tail)
        if loaded is not None:
            torch.cuda.current_stream(device).wait_event(loaded)
        tail_left = linear(tail.to(torch.float32), weights)
        del tail
    bands = zip(read_bands(grid, "rows", band_rows, device, prefetch_depth=prefetch_depth),
                read_bands(grid, "columns", band_rows, device, prefetch_depth=prefetch_depth), strict=True)
    for (start, stop, row_band), (_, _, column_band) in bands:
        is_tail = tail_left is not None and start == tail_start
        left_rows = tail_left if is_tail else linear(row_band.to(torch.float32), weights)
        columns = column_band.to(torch.float32)
        if is_tail:
            padded = columns.new_zeros((grid.n, whole, grid.channels))
            padded[:, :stop - start] = columns
            columns = padded
        left_columns = linear(columns, weights)[:, :stop - start]
        del columns
        if tail_left is not None:
            left_columns[tail_start:] = tail_left[:, start:stop]
        probs = torch.softmax(left_rows + left_columns.transpose(0, 1), dim=-1)
        del left_rows, left_columns
        with full_float32_matmul():  # distogram_head.py:84, Precision.HIGHEST
            contact_probs[start:stop] = torch.einsum("ijk,k->ij", probs, is_contact_bin)
        del probs
    return {"bin_edges": breaks, "contact_probs": pair_mask * contact_probs}


# ------------------------------------------------------------------ pTM and ipTM


@torch.no_grad()
def predicted_tm_score(tm_adjusted_pae, pair_mask, asym_id, interface: bool = False):
    """``confidences.predicted_tm_score``, ``confidences.py:579-631``, in float64 as numpy runs it.

    Returns a 0-d float64 tensor on the input's device, NaN when no pair is left (a single chain for
    ipTM).
    """
    num_tokens = tm_adjusted_pae.shape[0]
    square = (num_tokens, num_tokens)
    if tuple(tm_adjusted_pae.shape) != square or tuple(pair_mask.shape) != square:
        raise ValueError(f"expected {list(square)} inputs, got {tuple(tm_adjusted_pae.shape)} and "
                         f"{tuple(pair_mask.shape)}")
    if pair_mask.dtype != torch.bool:
        raise TypeError(f"expected a boolean pair mask, got {pair_mask.dtype}")
    if asym_id.shape[0] != num_tokens:
        raise ValueError(f"expected asym_id of length {num_tokens}, got {tuple(asym_id.shape)}")
    if interface:
        pair_mask = pair_mask & (asym_id[:, None] != asym_id[None, :])
    if not bool(pair_mask.any()):
        return torch.tensor(float("nan"), dtype=torch.float64, device=tm_adjusted_pae.device)
    mask = pair_mask.to(torch.float64)
    normed_residue_mask = mask / (PTM_MASK_EPS + mask.sum(-1, keepdim=True))
    per_alignment = (tm_adjusted_pae.to(torch.float64) * normed_residue_mask).sum(-1)
    return per_alignment.max()


@torch.no_grad()
def chain_pairwise_predicted_tm_scores(tm_adjusted_pae, pair_mask, asym_id):
    """``confidences.chain_pairwise_predicted_tm_scores``, ``confidences.py:634-672``.

    Entry ``[a, b]`` is the pTM of chains ``a`` and ``b`` together, restricted to cross-chain pairs
    when ``a != b``. Chains follow the sorted unique ``asym_id``.
    """
    chains = torch.unique(asym_id).tolist()
    out = torch.zeros(len(chains), len(chains), dtype=torch.float64, device=tm_adjusted_pae.device)
    for i, chain_i in enumerate(chains):
        for j in range(i, len(chains)):
            chain_j = chains[j]
            (indices,) = torch.where((asym_id == chain_i) | (asym_id == chain_j))
            sub = torch.meshgrid(indices, indices, indexing="ij")
            iptm = predicted_tm_score(tm_adjusted_pae[sub], pair_mask[sub], asym_id[indices],
                                      interface=chain_i != chain_j)
            out[i, j] = out[j, i] = iptm
    return out


@torch.no_grad()
def ptm_iptm(tmscore_adjusted_pae_global, tmscore_adjusted_pae_interface, asym_id, frames_mask,
             num_tokens: int):
    """pTM, ipTM, their ``0.8 ipTM + 0.2 pTM`` average and the chain-pair ipTM of one sample.

    As in ``model.py:384-404`` and ``model.py:453-458``: tokens beyond ``num_tokens`` (``seq_length``) are
    dropped, and the pair mask ``[i, j]`` is ``frames_mask[i]``, so a token without a valid frame is never
    an alignment row. pTM and ipTM both read the *global* TM-adjusted PAE (``model.py:199``, the
    ``interface`` flag only restricts the mask). The chain-pair matrix reads the interface version.
    """
    frames_mask = frames_mask.to(torch.bool)
    pae_single_mask = frames_mask[:, None].expand(-1, frames_mask.shape[0])
    mask = pae_single_mask[:num_tokens, :num_tokens]
    asym = asym_id[:num_tokens]
    tm_global = tmscore_adjusted_pae_global[:num_tokens, :num_tokens]
    ptm = predicted_tm_score(tm_global, mask, asym, interface=False)
    iptm = predicted_tm_score(tm_global, mask, asym, interface=True)
    tm_interface = tmscore_adjusted_pae_interface[:num_tokens, :num_tokens]
    chain_pair_iptm = chain_pairwise_predicted_tm_scores(tm_interface, mask, asym)
    return {"ptm": ptm, "iptm": iptm, "ptm_iptm_average": IPTM_WEIGHT * iptm + PTM_WEIGHT * ptm,
            "chain_pair_iptm": chain_pair_iptm}
