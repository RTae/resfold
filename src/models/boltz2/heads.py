"""The confidence module of Boltz-2 around its pairformer: the pair init, the heads and the scores.

Ports, at Boltz v2.2.1 (cb04aec, MIT):

- ``benchmarks-models/boltz2/src/boltz/model/modules/confidencev2.py:109-495``: ``ConfidenceModule.forward`` and ``ConfidenceHeads``
  with separate intra- and inter-chain PAE and PDE heads and token-level pLDDT;
- ``benchmarks-models/boltz2/src/boltz/model/layers/confidence_utils.py``: the aggregated metrics, the predicted frames of
  ligand chains, pTM, ipTM and the chain-pair ipTM;
- ``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:1085-1094``: ``confidence_score``, which ranks the samples.

The confidence module has its own pair-init weights: ``rel_pos``, the bonds and the contact conditioning under
``confidence_module`` (``confidencev2.py:75-93``). Native runs one sample at a time (``run_confidence_sequentially``,
``confidencev2.py:121-154``), and so does :func:`confidence`. Native returns zeros when pTM fails
(``confidencev2.py:487-493``); the port raises instead.

The pair stages run one band of ``band_rows`` rows at a time (``None``: one band), so that every mode of the fold
runs the same products (``src/models/boltz2/model.py``): the confidence pair init, written straight into the
pairformer's dtype, and the PAE and PDE heads, which read the pairformer's pair in float32 one band of rows and
columns at a time. The PAE and PDE logits of each band go where the caller asks, for example straight to host memory.
With a streamed pairformer (the trunk phase of the whole-run offload) the confidence pair lives in a host grid: the
pair init writes its bands there, the pairformer streams it, and the heads read their bands from it.

Inference only, float32, no autograd graph. ``params`` is the whole parameter set.
"""

from __future__ import annotations

from collections.abc import Callable

import torch
import torch.nn.functional as F  # noqa: N812

from src.models.boltz2 import bands
from src.models.boltz2.atom_attention import _linear, _ln
from src.models.boltz2.embedders import contact_conditioning, relative_position_encoding, token_bonds
from src.models.boltz2.trunk import PARITY_POLICY, pairformer, streamed_pairformer
from src.models.boltz2.weights import native_boundaries
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid, HostSlabs, lockstep
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy

__all__ = [
    "CONFIDENCE", "aggregated_metric", "compute_ptms", "confidence", "confidence_heads", "confidence_init",
    "confidence_pairformer", "confidence_score", "contact_mass", "frame_mask",
]

CONFIDENCE = "confidence_module"
NONPOLYMER, PROTEIN = 3, 0  # boltz.data.const.chain_type_ids
LIGAND_WEIGHT, NON_INTERFACE_WEIGHT, INTERFACE_WEIGHT = 20, 1, 10  # confidencev2.py:317-319
CONTACT_DISTANCE = 8  # confidencev2.py:332
CONTACT_BINS = 20  # the distogram bins below 8 A that count as contact (confidencev2.py:437-441)
PAE_PDE_END = 32.0


@torch.no_grad()
def confidence_init(params, s_inputs, s, z, x_pred, feats, *, band_rows: int | None = None, dtype=None, out=None):
    """``ConfidenceModule.forward`` before its pairformer, for one sample (``confidencev2.py:156-203``).

    ``z`` is the trunk pair ``[1, N, N, Cz]`` in any float dtype, or a host grid of it, which is read one band of
    ``band_rows`` rows at a time in float32. Each band of the new pair is computed in float32 and written into a pair
    of ``dtype`` (float32 by default), so no float32 pair of the whole grid sits beside the pairformer's copy.
    ``out``, a :class:`~src.runtime.pair_stream.PairStream` in bands of ``band_rows`` rows, receives the bands in its
    host grid instead, in the grid's dtype. Returns ``(s, z, mask, pair_mask, d)``: the pairformer inputs, ``z`` the
    new pair or ``out``, and the distances ``[1, N, N]`` between the representative atoms."""
    p = params.scope(CONFIDENCE)
    s_inputs = _ln(p, "s_inputs_norm", s_inputs)
    s = _ln(p, "s_norm", s) + _linear(p, "s_input_to_s", s_inputs)
    rep_mat = feats["token_to_rep_atom"]
    n_tok = rep_mat.shape[1]
    x_repr = torch.empty(
        (rep_mat.shape[0], n_tok, x_pred.shape[-1]),
        dtype=torch.promote_types(torch.float32, x_pred.dtype),
        device=x_pred.device,
    )
    for t0 in range(0, n_tok, 256):
        t1 = min(t0 + 256, n_tok)
        x_repr[:, t0:t1, :] = torch.bmm(rep_mat[:, t0:t1, :].float(), x_pred)
    d = torch.cdist(x_repr, x_repr)
    boundaries = native_boundaries().to(d.device)
    to_z = _linear(p, "s_to_z", s_inputs)[0]
    to_z_transpose = _linear(p, "s_to_z_transpose", s_inputs)[0]
    prod_in1 = _linear(p, "s_to_z_prod_in1", s_inputs)[0]
    prod_in2 = _linear(p, "s_to_z_prod_in2", s_inputs)[0]

    def rows_of(rows, z_rows):
        # The layer norm makes a new band, so each float32 term adds into it in place, in native's order: the same
        # elementwise sums without a second band at each add.
        out = _ln(p, "z_norm", z_rows.float())
        out.add_(relative_position_encoding(p.child("rel_pos"), feats, rows=rows)[0])
        out.add_(token_bonds(p, feats, rows)[0])
        out.add_(contact_conditioning(p.child("contact_conditioning"), feats, rows=rows)[0])
        out.add_(to_z[rows, None])
        out.add_(to_z_transpose[None])
        out.add_(_linear(p, "s_to_z_prod_out", prod_in1[rows, None] * prod_in2[None]))
        out.add_(F.embedding((d[0, rows].unsqueeze(-1) > boundaries).sum(dim=-1).long(),
                             p.get("dist_bin_pairwise_embed.weight")))
        return out

    n = bands.size(z)
    mask = feats["token_pad_mask"]
    pair_mask = mask[:, :, None] * mask[:, None, :]
    if out is not None:
        for (start, stop, band), (_, _, target) in lockstep(bands.rows(z, band_rows, s.device), out.write()):
            target.copy_(rows_of(slice(start, stop), band))
            del band
        return s, out, mask, pair_mask, d
    pair = None
    for start, stop, band in bands.rows(z, band_rows, s.device):
        rows = slice(start, stop)
        values = rows_of(rows, band)
        del band
        if pair is None:
            pair = torch.empty((n, n, values.shape[-1]), dtype=dtype or values.dtype, device=values.device)
        pair[rows] = values
        del values
    return s, pair[None], mask, pair_mask, d


def aggregated_metric(logits, end: float = 1.0):
    """``compute_aggregated_metric`` (``confidence_utils.py:115-127``): the expected bin centre."""
    num_bins = logits.shape[-1]
    bin_width = end / num_bins
    bounds = torch.arange(start=0.5 * bin_width, end=end, step=bin_width, device=logits.device)
    probs = F.softmax(logits, dim=-1)
    return torch.sum(probs * bounds.view(*((1,) * len(probs.shape[:-1])), *bounds.shape), dim=-1)


def _collinear_mask(v1, v2):
    """``compute_collinear_mask`` (``confidence_utils.py:7-15``)."""
    norm1 = torch.norm(v1, dim=1, keepdim=True)
    norm2 = torch.norm(v2, dim=1, keepdim=True)
    v1, v2 = v1 / (norm1 + 1e-6), v2 / (norm2 + 1e-6)
    mask_angle = torch.abs(torch.sum(v1 * v2, dim=1)) < 0.9063
    return mask_angle & (norm1.reshape(-1) > 1e-2) & (norm2.reshape(-1) > 1e-2)


def frame_mask(pred_atom_coords, feats, multiplicity: int = 1):
    """The valid frames of ``compute_frame_pred`` at inference (``confidence_utils.py:18-112``): a nonpolymer
    chain of 3 or more atoms takes each atom's two nearest atoms as its frame. Returns ``[B, M, N]``."""
    frames_idx_true = feats["frames_idx"]
    asym_id_token = feats["asym_id"]
    a2t = feats["atom_to_token"]
    n_atoms = a2t.shape[1]
    asym_tok_f = asym_id_token.unsqueeze(-1).float()
    asym_id_atom = torch.empty((a2t.shape[0], n_atoms), dtype=torch.float32, device=a2t.device)
    for a0 in range(0, n_atoms, 2048):
        a1 = min(a0 + 2048, n_atoms)
        asym_id_atom[:, a0:a1] = torch.bmm(a2t[:, a0:a1, :].float(), asym_tok_f).squeeze(-1)
    count, _, _ = pred_atom_coords.shape
    coords = pred_atom_coords.reshape(count // multiplicity, multiplicity, -1, 3)
    frames = frames_idx_true.clone().repeat_interleave(multiplicity, 0).reshape(count // multiplicity, multiplicity,
                                                                                -1, 3)
    for i, coord in enumerate(coords):
        token_idx = atom_idx = 0
        for chain in torch.unique(asym_id_token[i]):
            chain_tokens = (asym_id_token[i] == chain) * feats["token_pad_mask"][i]
            chain_atoms = (asym_id_atom[i] == chain) * feats["atom_pad_mask"][i]
            num_tokens, num_atoms = int(chain_tokens.sum().item()), int(chain_atoms.sum().item())
            if feats["mol_type"][i, token_idx] != NONPOLYMER or num_atoms < 3:
                token_idx += num_tokens
                atom_idx += num_atoms
                continue
            selected = chain_atoms.bool()
            dist = ((coord[:, selected][:, None, :, :] - coord[:, selected][:, :, None, :]) ** 2).sum(-1) ** 0.5
            pad = feats["atom_pad_mask"][i][selected]
            resolved_pair = 1 - (pad[None, :] * pad[:, None]).to(torch.float32)
            resolved_pair[resolved_pair == 1] = torch.inf
            indices = torch.sort(dist + resolved_pair, axis=2).indices
            chain_frames = torch.cat([indices[:, :, 1:2], indices[:, :, 0:1], indices[:, :, 2:3]], dim=2) + atom_idx
            frames[i, :, token_idx:token_idx + num_atoms, :] = chain_frames
            token_idx += num_tokens
            atom_idx += num_atoms
    expanded = coords[torch.arange(0, count // multiplicity, 1)[:, None, None, None].to(frames.device),
                      torch.arange(0, multiplicity, 1)[None, :, None, None].to(frames.device), frames].reshape(-1, 3, 3)
    collinear = _collinear_mask(expanded[:, 1] - expanded[:, 0], expanded[:, 1] - expanded[:, 2])
    return collinear.reshape(count // multiplicity, multiplicity, -1) * feats["token_pad_mask"][:, None, :]


def _masked_max(tm_expected, pair_mask):
    return torch.max(torch.sum(tm_expected * pair_mask, dim=-1) / (torch.sum(pair_mask, dim=-1) + 1e-5), dim=1).values


def _tm_value(feats, num_bins: int, device, multiplicity: int = 1):
    """The TM-score term of each PAE bin, ``[B * M, 1, 1, bins]`` (``confidence_utils.py:174-183``)."""
    mask_pad = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
    bin_width = PAE_PDE_END / num_bins
    pae_value = torch.arange(start=0.5 * bin_width, end=PAE_PDE_END, step=bin_width, device=device)[None]
    n_res = mask_pad.sum(dim=-1, keepdim=True)
    d0 = 1.24 * (torch.clip(n_res, min=19) - 15) ** (1 / 3) - 1.8
    return (1 / (1 + (pae_value / d0) ** 2)).unsqueeze(1).unsqueeze(2)


def compute_ptms(logits, x_preds, feats, multiplicity: int = 1, *, tm_expected=None):
    """``compute_ptms`` (``confidence_utils.py:135-231``): ``(ptm, iptm, ligand_iptm, protein_iptm,
    pair_chains_iptm)``, the last a dict of dicts keyed by chain id. ``tm_expected`` ``[B * M, N, N]``, when given,
    is the expected TM term of the logits already, which :func:`confidence_heads` builds band by band, and
    ``logits`` is then not read."""
    maski = frame_mask(x_preds, feats, multiplicity)
    maski = maski.reshape(-1, maski.shape[-1])
    mask_pad = feats["token_pad_mask"].repeat_interleave(multiplicity, 0)
    asym_id = feats["asym_id"].repeat_interleave(multiplicity, 0)
    if tm_expected is None:
        tm_value = _tm_value(feats, logits.shape[-1], logits.device, multiplicity)
        tm_expected = torch.sum(F.softmax(logits, dim=-1) * tm_value, dim=-1)
    _, n, _ = tm_expected.shape
    row_chunk = min(1024, max(1, n))
    token_type = feats["mol_type"].repeat_interleave(multiplicity, 0)
    ligand = (token_type == NONPOLYMER).float()
    protein = (token_type == PROTEIN).float()
    chains = torch.unique(asym_id).tolist()

    def _max_band(best: torch.Tensor | None, tm_band: torch.Tensor, mask_band: torch.Tensor) -> torch.Tensor:
        row_vals = torch.sum(tm_band * mask_band, dim=-1) / (torch.sum(mask_band, dim=-1) + 1e-5)
        chunk_best = row_vals.amax(dim=1)
        return chunk_best if best is None else torch.maximum(best, chunk_best)

    ptm = iptm = ligand_iptm = protein_iptm = None
    pair_chains: dict = {idx1: {idx2: None for idx2 in chains} for idx1 in chains}
    for r0 in range(0, n, row_chunk):
        r1 = min(r0 + row_chunk, n)
        tm_b = tm_expected[:, r0:r1, :]
        mi_b = maski[:, r0:r1, None]
        mp_b = mask_pad[:, r0:r1, None] * mask_pad[:, None, :]
        asym_r = asym_id[:, r0:r1, None]
        other_b = asym_r != asym_id[:, None, :]
        ptm = _max_band(ptm, tm_b, mi_b * mp_b)
        iptm_mask_b = mi_b * other_b * mp_b
        iptm = _max_band(iptm, tm_b, iptm_mask_b)
        lig_col_b = ligand[:, r0:r1, None] * protein[:, None, :] + protein[:, r0:r1, None] * ligand[:, None, :]
        ligand_iptm = _max_band(ligand_iptm, tm_b, iptm_mask_b * lig_col_b)
        prot_col_b = protein[:, r0:r1, None] * protein[:, None, :]
        protein_iptm = _max_band(protein_iptm, tm_b, iptm_mask_b * prot_col_b)
        for idx1 in chains:
            base_1 = mi_b * (asym_r == idx1) * mp_b
            for idx2 in chains:
                pair_chains[idx1][idx2] = _max_band(
                    pair_chains[idx1][idx2], tm_b, base_1 * (asym_id[:, None, :] == idx2)
                )
    return ptm, iptm, ligand_iptm, protein_iptm, pair_chains


def contact_mass(logits):
    """The distogram's probability of a contact below 8 A for each token pair, ``logits.shape[:-1]``: the softmax of
    the logits summed over the first ``CONTACT_BINS`` bins (``confidencev2.py:437-441``). Each pair is computed on its
    own, so a band of rows gives the values of the whole grid."""
    prob = F.softmax(logits, dim=-1)
    contacts = torch.zeros(prob.shape[-1], dtype=prob.dtype, device=prob.device)
    contacts[:CONTACT_BINS] = 1.0
    return (prob * contacts).sum(-1)


@torch.no_grad()
def confidence_heads(params, s, z, x_pred, d, feats, pred_distogram_logits=None, *, contact=None,
                     band_rows: int | None = None, logits_out: dict | None = None):
    """``ConfidenceHeads.forward`` (``confidencev2.py:274-495``) for one sample, token-level.

    ``z`` is the pairformer's pair ``[1, N, N, Cz]`` in any float dtype, or a host grid of it. The PAE and PDE heads
    read it one band of ``band_rows`` rows, and the same columns, at a time in float32. ``contact`` is the
    distogram's contact mass ``[1, N, N]`` (:func:`contact_mass`), or it is computed from ``pred_distogram_logits``.
    ``logits_out``, when given, maps ``"pae_logits"`` and ``"pde_logits"`` to ``[1, N, N, bins]`` tensors, for example
    rows of host memory, that receive the logits band by band; without it they are made on the device."""
    p = params.scope(f"{CONFIDENCE}.confidence_heads")
    asym = feats["asym_id"][0]
    n, device = bands.size(z), s.device
    num_bins = p.get("to_pae_inter_logits.weight").shape[0]
    tm_value = _tm_value(feats, num_bins, device)[0, 0, 0]
    pae, pde, tm_expected = (torch.empty((1, n, n), device=device) for _ in range(3))
    logits = logits_out if logits_out is not None else {
        key: torch.empty((1, n, n, num_bins), device=device) for key in HOST_KEYS}
    for start, stop, rows, columns in bands.rows_and_columns(z, band_rows, device):
        band = slice(start, stop)
        same_b = (asym[band, None] == asym[None, :]).float().unsqueeze(-1)
        other_b = 1.0 - same_b
        rows, columns = rows.float(), columns.float()
        pae_logits = (_linear(p, "to_pae_inter_logits", rows) * other_b
                      + _linear(p, "to_pae_intra_logits", rows) * same_b)
        zz = (rows + columns.transpose(0, 1)).contiguous()
        del rows, columns
        pde_logits = (_linear(p, "to_pde_inter_logits", zz) * other_b
                      + _linear(p, "to_pde_intra_logits", zz) * same_b)
        del zz, same_b, other_b
        pae[0, band] = aggregated_metric(pae_logits, end=PAE_PDE_END)
        pde[0, band] = aggregated_metric(pde_logits, end=PAE_PDE_END)
        tm_expected[0, band] = torch.sum(F.softmax(pae_logits, dim=-1) * tm_value, dim=-1)
        logits["pae_logits"][0, band] = pae_logits
        logits["pde_logits"][0, band] = pde_logits
        del pae_logits, pde_logits
    pae_logits, pde_logits = logits["pae_logits"], logits["pde_logits"]
    resolved_logits = _linear(p, "to_resolved_logits", s)
    plddt_logits = _linear(p, "to_plddt_logits", s)
    is_ligand = (feats["mol_type"] == NONPOLYMER).float()
    plddt = aggregated_metric(plddt_logits)
    pad = feats["token_pad_mask"]
    complex_plddt = (plddt * pad).sum(dim=-1) / pad.sum(dim=-1)
    prob_contact = contact_mass(pred_distogram_logits) if contact is None else contact
    asym_full = feats["asym_id"]
    step = band_rows or min(1024, max(1, n))
    interface = torch.empty((1, n), device=device, dtype=torch.float32)
    c_idx = torch.arange(n, device=device)[None, :]
    pde_num = torch.zeros(1, device=device, dtype=pde.dtype)
    pde_den = torch.zeros(1, device=device, dtype=pde.dtype)
    ipde_num = torch.zeros(1, device=device, dtype=pde.dtype)
    ipde_den = torch.zeros(1, device=device, dtype=pde.dtype)
    for r0 in range(0, n, step):
        r1 = min(r0 + step, n)
        asym_diff_b = (asym_full[:, r0:r1, None] != asym_full[:, None, :]).float()
        interface[:, r0:r1] = (
            (d[:, r0:r1] < CONTACT_DISTANCE).float() * asym_diff_b * (1 - is_ligand)[:, r0:r1, None]
        ).amax(dim=-1)
        r_idx = torch.arange(r0, r1, device=device)[:, None]
        off_diag = (r_idx != c_idx).to(pad.dtype)[None]
        pad_b = pad[:, r0:r1, None] * pad[:, None, :] * off_diag
        pm_b = pad_b * prob_contact[:, r0:r1]
        pde_num = pde_num + (pde[:, r0:r1] * pm_b).sum(dim=(1, 2))
        pde_den = pde_den + pm_b.sum(dim=(1, 2))
        ip_b = pm_b * asym_diff_b
        ipde_num = ipde_num + (pde[:, r0:r1] * ip_b).sum(dim=(1, 2))
        ipde_den = ipde_den + ip_b.sum(dim=(1, 2))
    non_interface = (1 - interface) * (1 - is_ligand)
    weight = is_ligand * LIGAND_WEIGHT + interface * INTERFACE_WEIGHT + non_interface * NON_INTERFACE_WEIGHT
    complex_iplddt = (plddt * pad * weight).sum(dim=-1) / torch.sum(pad * weight, dim=-1)
    complex_pde = pde_num / pde_den
    complex_ipde = ipde_num / (ipde_den + 1e-5)
    out = dict(pde_logits=pde_logits, plddt_logits=plddt_logits, resolved_logits=resolved_logits, pde=pde,
               plddt=plddt, complex_plddt=complex_plddt, complex_iplddt=complex_iplddt, complex_pde=complex_pde,
               complex_ipde=complex_ipde, pae_logits=pae_logits, pae=pae)
    ptm, iptm, ligand_iptm, protein_iptm, pair_chains = compute_ptms(None, x_pred, feats, tm_expected=tm_expected)
    return out | dict(ptm=ptm, iptm=iptm, ligand_iptm=ligand_iptm, protein_iptm=protein_iptm,
                      pair_chains_iptm=pair_chains)


# The [1, N, N, 64] logits of each sample, which :func:`confidence` gathers in host memory.
HOST_KEYS = ("pae_logits", "pde_logits")


def _concat(outs: list[dict], keys, host: dict) -> dict:
    """``torch.cat`` over samples in the order of ``keys``, with the chain-pair dict kept nested
    (``confidencev2.py:139-154``). The keys of ``host`` take its gathered tensors."""
    merged = {}
    for key in keys:
        if key in host:
            merged[key] = host[key]
        elif key == "pair_chains_iptm":
            merged[key] = {i: {j: torch.cat([o[key][i][j] for o in outs]) for j in outs[0][key][i]}
                           for i in outs[0][key]}
        else:
            merged[key] = torch.cat([o[key] for o in outs], dim=0)
    return merged


@torch.no_grad()
def confidence(params, s_inputs, s, z, x_pred, feats, pred_distogram_logits, pairformer: Callable, probe=None, *,
               contact=None, band_rows: int | None = None, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
               trimul_tiles: bool = False):
    """The confidence module one sample at a time. ``pairformer(s, z, mask, pair_mask)`` runs its 8 blocks and
    returns ``(s, z)``. ``x_pred`` is ``[M, A, 3]`` and ``pred_distogram_logits`` ``[1, N, N, bins]``, or ``None``
    with ``contact``, the distogram's contact mass ``[1, N, N]`` (:func:`contact_mass`). ``z`` is the trunk pair
    ``[1, N, N, Cz]`` or a host grid of it. A ``pairformer.dtype`` gets the pair in that dtype, which the pairformer
    may update in place, so no float32 pair stays beside its working copy, as in the trunk
    (``src/models/boltz2/trunk.py``). The pair stages run in bands of ``band_rows`` rows (:func:`confidence_init`,
    :func:`confidence_heads`). ``probe(stage, sample)``, when given, is called after the ``"init"``,
    ``"pairformer"`` and ``"heads"`` of each sample, and ``probe("gather", None)`` after the outputs are joined, for a
    memory probe. A confidence pair in host memory loads ``prefetch_depth`` bands ahead
    (:class:`~src.runtime.pair_stream.PairStream`).

    The PAE and PDE logits of every sample, ``[M, N, N, 64]`` each, come back in pageable host memory: each band of
    them goes there as the heads compute it, so the device never holds a whole grid of them. Native keeps them on the
    device (``confidencev2.py:139-154``). Every other output stays on the device."""
    mark = probe or (lambda stage, sample: None)
    samples = x_pred.shape[0]
    if contact is None:
        contact = contact_mass(pred_distogram_logits)
    n = bands.size(z)
    num_bins = params.scope(f"{CONFIDENCE}.confidence_heads").get("to_pae_inter_logits.weight").shape[0]
    host = {key: torch.empty((samples, n, n, num_bins), device="cpu") for key in HOST_KEYS}
    outs, keys, grid, slabs = [], None, None, None
    try:
        if getattr(pairformer, "streamed", False):
            # One host grid holds every sample's confidence pair in turn, so its pages are locked once.
            grid = HostGrid(n, bands.channels(z), pairformer.dtype, pin=s.device.type == "cuda")
            if trimul_tiles and getattr(pairformer, "backend", "triton") == "triton":
                slabs = HostSlabs(n, bands.channels(z), pairformer.dtype, pin=s.device.type == "cuda")
        for sample in range(samples):
            x = x_pred[sample:sample + 1]
            stream = None if grid is None else PairStream(
                grid, s.device, band_rows or n, prefetch_depth=prefetch_depth, slabs=slabs
            )
            s_c, z_c, mask, pair_mask, d = confidence_init(params, s_inputs, s, z, x, feats, band_rows=band_rows,
                                                           dtype=getattr(pairformer, "dtype", None), out=stream)
            mark("init", sample)
            s_c, z_c = pairformer(s_c, z_c, mask, pair_mask)
            mark("pairformer", sample)
            out = confidence_heads(params, s_c, z_c, x, d, feats, contact=contact, band_rows=band_rows,
                                   logits_out={key: host[key][sample:sample + 1] for key in HOST_KEYS})
            del s_c, z_c, d, stream  # so the next sample's init does not run beside this sample's pair
            keys = keys or list(out)
            outs.append(out)
            mark("heads", sample)
    finally:
        if slabs is not None:
            slabs.close()
        if grid is not None:
            grid.close()
    merged = _concat(outs, keys, host)
    mark("gather", None)
    return merged


def confidence_pairformer(params, *, num_blocks: int = 8, policy: FastPolicy = PARITY_POLICY, streamed: bool = False,
                          chained: bool = False) -> Callable:
    """The confidence module's own pairformer of ``num_blocks`` layers with the trunk's conventions
    (``confidencev2.py:94-99,205-211``), as the ``pairformer`` argument of :func:`confidence`. It updates a pair in
    the policy's dtype in place, and ``run.dtype`` names that dtype. It returns the single track in float32 and the
    pair in that dtype, which the heads read in float32 one band at a time.

    ``streamed`` runs it on a pair in host memory (``run.streamed``): it takes the
    :class:`~src.runtime.pair_stream.PairStream` of :func:`confidence_init` and returns the stream's grid, with chained
    round trips when ``chained`` (:func:`~src.models.boltz2.trunk.streamed_pairformer`)."""
    scope = f"{CONFIDENCE}.pairformer_stack"

    def run(s, z, mask, pair_mask):
        if streamed:
            s, stream = streamed_pairformer(params, s, z, mask, pair_mask, scope=scope, num_blocks=num_blocks,
                                            policy=policy, chained=chained)
            return s.float(), stream.grid
        s, z = pairformer(params, s, z, mask, pair_mask, scope=scope, num_blocks=num_blocks, policy=policy,
                          inplace=True)
        return s.float(), z
    run.dtype, run.streamed, run.backend = policy.dtype, streamed, policy.backend
    return run


def confidence_score(out: dict) -> torch.Tensor:
    """``(4 complex_plddt + ipTM) / 5``, with pTM when every ipTM is zero (``boltz2.py:1085-1094``)."""
    iptm = out["iptm"]
    chosen = iptm if not torch.allclose(iptm, torch.zeros_like(iptm)) else out["ptm"]
    return (4 * out["complex_plddt"] + chosen) / 5
