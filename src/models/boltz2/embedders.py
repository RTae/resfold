"""The input embeddings of Boltz-2 and the trunk's small heads.

Ports, at Boltz v2.2.1 (cb04aec, MIT):

- ``benchmarks-models/boltz2/src/boltz/model/modules/trunkv2.py:21-208``: ``ContactConditioning`` and ``InputEmbedder``, whose
  ``s_inputs`` is a 384-wide sum of the atom encoder's tokens, the residue type, the MSA profile and four
  conditioning embeddings;
- ``benchmarks-models/boltz2/src/boltz/model/modules/encodersv2.py:36-120``: ``RelativePositionEncoder`` with ``fix_sym_check`` and the
  cyclic branch, as the checkpoint sets them;
- ``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:414-439``: ``s_init``, ``z_init``, the bonds and the recycling;
- ``trunkv2.py:435-509,615-638``: the template features and the MSA embedding with the injected subsample;
- ``trunkv2.py:761-828``: the distogram and B-factor heads.

Exact shortcuts, each tested against the full path: without contact constraints every pair takes
``encoding_unspecified`` (``trunkv2.py:56-64``), and without a template the template module adds exact zeros
(``trunkv2.py:444-509``).

Every product over the pair grid can run on one band of rows at a time: ``rows`` takes a slice of the query tokens,
and ``band_rows`` computes a whole grid in bands of that many rows, ``None`` in one band. A band's product has
``R * N`` rows instead of ``N * N``, so cuBLAS may pick another kernel and round differently. The fold therefore runs
every product in the same bands in every mode (``src/models/boltz2/model.py``).

Inference only, float32, no autograd graph. ``params`` is the whole parameter set; ``p`` a module's scope.
"""

from __future__ import annotations

from math import pi

import torch
import torch.nn.functional as F  # noqa: N812

from src.models.boltz2.atom_attention import _linear, _ln, atom_attention_encoder, atom_encoder
from src.models.boltz2.compact import token_bonds_rows
from src.models.boltz2.config import Boltz2Config
from src.models.boltz2.weights import ParamScope
from src.ops.bands import rowwise_slices
from src.ops.msa import resolve_seq_chunk

__all__ = [
    "CONTACT_CUTOFF_MAX", "CONTACT_CUTOFF_MIN", "PairInit", "bfactor", "contact_conditioning", "distogram",
    "distogram_rows", "has_constraints", "has_template", "input_embedding", "msa_embedding", "pair_init", "recycle",
    "recycle_rows", "recycle_single", "relative_position_encoding", "template_features", "template_output",
    "token_bonds",
]

R_MAX, S_MAX = 32, 2  # RelativePositionEncoder defaults (encodersv2.py:39-41)
CYCLIC_PERIOD_UNSET = 10000  # encodersv2.py:65-69
CONTACT_CUTOFF_MIN, CONTACT_CUTOFF_MAX = 4.0, 20.0  # conditioning_cutoff_min and _max of the checkpoint
NUM_TOKENS = 33  # boltz.data.const.num_tokens
TEMPLATE_MIN_DIST, TEMPLATE_MAX_DIST, TEMPLATE_BINS = 3.25, 50.75, 38  # TemplateV2Module (trunkv2.py:374-376)


def _all(rows):
    return slice(None) if rows is None else rows


def relative_position_encoding(p: ParamScope, feats, *, fix_sym_check: bool = True, cyclic_pos_enc: bool = True,
                               rows: slice | None = None):
    """``RelativePositionEncoder.forward`` (``encodersv2.py:49-120``), ``[B, N, N, Cz]``, or ``[B, R, N, Cz]`` for
    the query tokens ``rows``. ``p`` is ``rel_pos`` of the trunk or of the confidence module."""
    rows = _all(rows)

    def query(key):
        return feats[key][:, rows, None]

    same_chain = query("asym_id") == feats["asym_id"][:, None, :]
    same_residue = query("residue_index") == feats["residue_index"][:, None, :]
    same_entity = query("entity_id") == feats["entity_id"][:, None, :]
    d_residue = query("residue_index") - feats["residue_index"][:, None, :]
    if cyclic_pos_enc and torch.any(feats["cyclic_period"] > 0):
        period = torch.where(feats["cyclic_period"] > 0, feats["cyclic_period"],
                             torch.zeros_like(feats["cyclic_period"]) + CYCLIC_PERIOD_UNSET)
        d_residue = (d_residue - period * torch.round(d_residue / period)).long()
    d_residue = torch.clip(d_residue + R_MAX, 0, 2 * R_MAX)
    d_residue = torch.where(same_chain, d_residue, torch.zeros_like(d_residue) + 2 * R_MAX + 1)
    d_token = torch.clip(query("token_index") - feats["token_index"][:, None, :] + R_MAX, 0, 2 * R_MAX)
    d_token = torch.where(same_chain & same_residue, d_token, torch.zeros_like(d_token) + 2 * R_MAX + 1)
    d_chain = torch.clip(query("sym_id") - feats["sym_id"][:, None, :] + S_MAX, 0, 2 * S_MAX)
    d_chain = torch.where((~same_entity) if fix_sym_check else same_chain,
                          torch.zeros_like(d_chain) + 2 * S_MAX + 1, d_chain)
    encoding = torch.cat([F.one_hot(d_residue, 2 * R_MAX + 2).float(), F.one_hot(d_token, 2 * R_MAX + 2).float(),
                          same_entity.unsqueeze(-1).float(), F.one_hot(d_chain, 2 * S_MAX + 2).float()], dim=-1)
    return _linear(p, "linear_layer", encoding)


def has_constraints(feats) -> bool:
    """Whether any token pair carries a contact class other than ``UNSPECIFIED`` (class 0)."""
    if "contact_conditioning" not in feats:
        flag = feats.get("contact_unspecified")
        if flag is not None and flag.numel() > 0 and bool(flag.bool().all().item()):
            return False
        raise KeyError("contact_conditioning")
    return bool(feats["contact_conditioning"][..., 1:].any())


def contact_conditioning(p: ParamScope, feats, *, shortcut: bool = True, rows: slice | None = None):
    """``ContactConditioning.forward`` (``trunkv2.py:34-65``), ``[B, N, N, Cz]``, or ``[B, R, N, Cz]`` for the query
    tokens ``rows``. With every pair ``UNSPECIFIED`` the result is exactly ``encoding_unspecified``, which
    ``shortcut`` returns without the encoder."""
    rows = _all(rows)
    if "contact_conditioning" not in feats:
        has_constraints(feats)
        b, n = feats["token_pad_mask"].shape[:2]
        start, stop, step = rows.indices(n)
        r = len(range(start, stop, step))
        return p.get("encoding_unspecified").expand(b, r, n, -1).clone()
    classes = feats["contact_conditioning"][:, rows]
    if shortcut and not has_constraints(feats):
        return p.get("encoding_unspecified").expand(*classes.shape[:-1], -1).clone()
    threshold = feats["contact_threshold"][:, rows]
    threshold = (threshold - CONTACT_CUTOFF_MIN) / (CONTACT_CUTOFF_MAX - CONTACT_CUTOFF_MIN)
    fourier = torch.cos(2 * pi * _linear(p, "fourier_embedding.proj", threshold.flatten()[:, None], bias=True))
    encoded = _linear(p, "encoder", torch.cat([classes[..., 2:], threshold.unsqueeze(-1),
                                               fourier.reshape(threshold.shape + (-1,))], dim=-1), bias=True)
    return (encoded * (1 - classes[..., 0:2].sum(dim=-1, keepdim=True))
            + p.get("encoding_unspecified") * classes[..., 0:1]
            + p.get("encoding_unselected") * classes[..., 1:2])


@torch.no_grad()
def input_embedding(params, feats, config: Boltz2Config = Boltz2Config()):
    """``InputEmbedder.forward`` (``trunkv2.py:158-208``): ``s_inputs`` ``[B, N, token_s]``."""
    p = params.scope("input_embedder")
    enc = atom_encoder(p.child("atom_encoder"), feats, structure_prediction=False,
                       queries=config.atoms_per_window_queries, keys=config.atoms_per_window_keys)
    bias = _linear(p, "atom_enc_proj_z.1", _ln(p, "atom_enc_proj_z.0", enc.p))
    a, _, _ = atom_attention_encoder(p.child("atom_attention_encoder"), feats, enc.q, enc.c, bias, enc.windows,
                                     depth=config.atom_encoder_depth, num_heads=config.atom_heads)
    profile = torch.cat([feats["profile"], feats["deletion_mean"].unsqueeze(-1)], dim=-1)
    s = a + _linear(p, "res_type_encoding", feats["res_type"].float()) + _linear(p, "msa_profile_encoding", profile)
    s = s + F.embedding(feats["method_feature"], p.get("method_conditioning_init.weight"))
    s = s + F.embedding(feats["modified"], p.get("modified_conditioning_init.weight"))
    s = s + _linear(p, "cyclic_conditioning_init", feats["cyclic_period"].clamp(max=1.0).unsqueeze(-1))
    return s + F.embedding(feats["mol_type"], p.get("mol_type_conditioning_init.weight"))


def token_bonds(p: ParamScope, feats, rows: slice | None = None):
    """The bond terms of the pair init: ``token_bonds`` and ``token_bonds_type`` (``boltz2.py:426-428``), for the
    query tokens ``rows`` or all of them."""
    rows = _all(rows)
    if "token_bonds" not in feats and "token_bond_edges" in feats:
        device = p.get("token_bonds.weight").device
        b_rows, t_rows = token_bonds_rows(feats, rows, device)
        return _linear(p, "token_bonds", b_rows) + F.embedding(t_rows, p.get("token_bonds_type.weight"))
    bonds = _linear(p, "token_bonds", feats["token_bonds"][:, rows].float())
    return bonds + F.embedding(feats["type_bonds"][:, rows].long(), p.get("token_bonds_type.weight"))


class PairInit:
    """``s_init`` and the pair init ``z_init`` of ``boltz2.py:417-429``, one band of rows at a time.

    :meth:`rows` returns rows ``[R, N, Cz]`` of ``z_init``: the two single projections, the relative encoding, the
    bonds and the contact conditioning, added in native's order. A band runs its products on its own rows, so it gets
    the same bits wherever it is computed: in a ``z_init`` kept for the whole trunk, or again in each pass of a trunk
    whose pair waits in host memory. :meth:`rel` is a band of the relative encoding alone, which the diffusion
    conditioning reads again instead of keeping the encoding through the trunk."""

    def __init__(self, params, s_inputs, feats, *, shortcut: bool = True):
        self.p, self.feats, self.shortcut = params.scope(""), feats, shortcut
        self.n = s_inputs.shape[1]
        self.s_init = _linear(self.p, "s_init", s_inputs)
        self.left = _linear(self.p, "z_init_1", s_inputs)[0]
        self.right = _linear(self.p, "z_init_2", s_inputs)[0]

    def rel(self, rows: slice):
        """Rows ``[R, N, Cz]`` of the relative encoding."""
        return relative_position_encoding(self.p.child("rel_pos"), self.feats, rows=rows)[0]

    def rows(self, rows: slice, rel=None):
        """Rows ``[R, N, Cz]`` of ``z_init``, with ``rel`` the same rows of the relative encoding when given."""
        z = self.left[rows, None] + self.right[None]
        z = z + (self.rel(rows) if rel is None else rel)
        z = z + token_bonds(self.p, self.feats, rows)[0]
        return z + contact_conditioning(self.p.child("contact_conditioning"), self.feats, shortcut=self.shortcut,
                                        rows=rows)[0]

    def whole(self, band_rows: int | None):
        """``z_init`` ``[1, N, N, Cz]``, computed in bands of ``band_rows`` rows."""
        return rowwise_slices(self.rows, self.n, band_rows)[None]


@torch.no_grad()
def pair_init(params, s_inputs, feats, *, shortcut: bool = True, band_rows: int | None = None):
    """``s_init``, ``z_init`` and the relative encoding (``boltz2.py:417-429``), the pair terms in bands of
    ``band_rows`` rows (:class:`PairInit`). Returns ``(s_init, z_init, relative_position_encoding)``."""
    init = PairInit(params, s_inputs, feats, shortcut=shortcut)
    rel = rowwise_slices(init.rel, init.n, band_rows)
    z_init = rowwise_slices(lambda rows: init.rows(rows, rel[rows]), init.n, band_rows)
    return init.s_init, z_init[None], rel[None]


def recycle_rows(params, z_init_rows, z_rows):
    """The pair's recycling step on rows ``[R, N, Cz]`` of float32: ``z_init + z_recycle(z_norm(z))``."""
    p = params.scope("")
    return z_init_rows + _linear(p, "z_recycle", _ln(p, "z_norm", z_rows))


def recycle_single(params, s_init, s):
    """The single's recycling step: ``s_init + s_recycle(s_norm(s))``."""
    p = params.scope("")
    return s_init + _linear(p, "s_recycle", _ln(p, "s_norm", s))


def recycle(params, s_init, z_init, s, z, *, band_rows: int | None = None):
    """One recycling step (``boltz2.py:454-455``): ``s_init + s_recycle(s_norm(s))`` and the same for ``z``, the pair in
    bands of ``band_rows`` rows (:func:`recycle_rows`)."""
    z = rowwise_slices(lambda rows: recycle_rows(params, z_init[0, rows], z[0, rows]), z.shape[1], band_rows)
    return recycle_single(params, s_init, s), z[None]


@torch.no_grad()
def msa_embedding(p: ParamScope, s_inputs, feats, msa_indices=None, *, dtype: torch.dtype | None = None,
                  seq_chunk: int | None = None):
    """The MSA embedding of ``MSAModule.forward`` (``trunkv2.py:615-638``): ``msa_proj`` of the one-hot rows,
    the deletion features and the paired flag, plus ``s_proj(s_inputs)``. ``msa_indices`` selects kept MSA rows,
    or ``None`` keeps all rows in native order. Chunked along the sequence axis so full ``S = 8,192`` MSAs
    never materialize an int64 one-hot tensor or float32 copy at long lengths. Returns ``(m, msa_mask)``."""
    def _take(x, sel):
        if sel is None:
            return x
        if isinstance(sel, slice):
            return x[:, sel]
        return x[:, sel.to(x.device)]

    s_proj = _linear(p, "s_proj", s_inputs)
    dev = s_proj.device
    out_dtype = s_proj.dtype if dtype is None else dtype
    msa = feats["msa"]
    b, total_seq, n = msa.shape
    num_seq = total_seq if msa_indices is None else int(msa_indices.shape[0])
    chunk = resolve_seq_chunk(num_seq, n, seq_chunk)
    if chunk >= num_seq and dtype is None:
        m = torch.cat([
            F.one_hot(_take(msa, msa_indices).to(device=dev, dtype=torch.long), num_classes=NUM_TOKENS),
            _take(feats["has_deletion"], msa_indices).to(dev).unsqueeze(-1),
            _take(feats["deletion_value"], msa_indices).to(dev).unsqueeze(-1),
            _take(feats["msa_paired"], msa_indices).to(dev).unsqueeze(-1),
        ], dim=-1)
        return _linear(p, "msa_proj", m.float()) + s_proj.unsqueeze(1), _take(feats["msa_mask"], msa_indices).to(dev)

    out = torch.empty((b, num_seq, n, s_proj.shape[-1]), dtype=out_dtype, device=dev)
    if num_seq > 0:
        buf = torch.zeros((b, min(chunk, num_seq), n, NUM_TOKENS + 3), dtype=torch.float32, device=dev)
        for s0 in range(0, num_seq, chunk):
            s1 = min(s0 + chunk, num_seq)
            work = buf[:, :s1 - s0]
            work.zero_()
            sel = slice(s0, s1) if msa_indices is None else msa_indices[s0:s1]
            msa_tok = _take(msa, sel).to(device=dev, dtype=torch.long)
            work[..., :NUM_TOKENS].scatter_(-1, msa_tok.unsqueeze(-1), 1.0)
            del msa_tok
            work[..., NUM_TOKENS] = _take(feats["has_deletion"], sel).to(device=dev, dtype=torch.float32)
            work[..., NUM_TOKENS + 1] = _take(feats["deletion_value"], sel).to(device=dev, dtype=torch.float32)
            work[..., NUM_TOKENS + 2] = _take(feats["msa_paired"], sel).to(device=dev, dtype=torch.float32)
            proj = _linear(p, "msa_proj", work) + s_proj.unsqueeze(1)
            out[:, s0:s1] = proj.to(out_dtype)
            del proj
        del buf
    return out, _take(feats["msa_mask"], msa_indices).to(dev)


def has_template(feats) -> bool:
    """Whether any template has a valid token (``TemplateV2Module``'s ``template_mask``, ``trunkv2.py:444``)."""
    return bool(feats["template_mask"].any())


@torch.no_grad()
def template_features(p: ParamScope, z, feats, *, band_rows: int | None = None):
    """The template input of ``TemplateV2Module.forward`` before its pair stack (``trunkv2.py:435-497``):
    ``v = z_proj(z_norm(z)) + a_proj(a_tij)``, ``[B * T, N, N, template_dim]``, with the pair mask ``[B * T, N, N]``
    applied by the caller. ``p`` is ``template_module``. The products run in bands of ``band_rows`` query rows. The
    template distances stay whole, ``[B, T, N, N]``, so every band bins the distances of the whole computation."""
    res_type = feats["template_restype"]
    frame_mask = feats["template_mask_frame"]
    cb_mask = feats["template_mask_cb"]
    visibility = feats["visibility_ids"]
    batch, templates = res_type.shape[:2]
    cb = feats["template_cb"]
    cb_dists = torch.cdist(cb, cb)
    boundaries = torch.linspace(TEMPLATE_MIN_DIST, TEMPLATE_MAX_DIST, TEMPLATE_BINS - 1).to(cb_dists.device)
    frame_rot = feats["template_frame_rot"].unsqueeze(2).transpose(-1, -2)
    frame_t = feats["template_frame_t"].unsqueeze(2).unsqueeze(-1)
    n = res_type.size(2)

    def rows_of(rows):  # [B * T, R, N, template_dim]
        b_cb_mask = (cb_mask[:, :, rows, None] * cb_mask[:, :, None, :])[..., None]
        b_frame_mask = (frame_mask[:, :, rows, None] * frame_mask[:, :, None, :])[..., None]
        tmlp_pair_mask = (visibility[:, :, rows, None] == visibility[:, :, None, :]).float()
        distogram = F.one_hot((cb_dists[:, :, rows, :, None] > boundaries).sum(dim=-1).long(),
                              num_classes=TEMPLATE_BINS)
        ca = feats["template_ca"][:, :, rows].unsqueeze(3).unsqueeze(-1)
        vector = torch.matmul(frame_rot, ca - frame_t)
        norm = torch.norm(vector, dim=-1, keepdim=True)
        unit_vector = torch.where(norm > 0, vector / norm, torch.zeros_like(vector)).squeeze(-1)
        a_tij = torch.cat([distogram, b_cb_mask, unit_vector, b_frame_mask], dim=-1) * tmlp_pair_mask.unsqueeze(-1)
        count = a_tij.shape[2]
        res_i = res_type[:, :, rows, None].expand(-1, -1, -1, n, -1)
        res_j = res_type[:, :, None, :].expand(-1, -1, count, -1, -1)
        a_tij = _linear(p, "a_proj", torch.cat([a_tij, res_i, res_j], dim=-1))
        v = _linear(p, "z_proj", _ln(p, "z_norm", z[:, None, rows])) + a_tij
        return v.view(batch * templates, *v.shape[2:])

    if band_rows is None or band_rows >= n:
        return rows_of(slice(0, n))
    out = None
    for r0 in range(0, n, band_rows):
        rows = slice(r0, min(r0 + band_rows, n))
        part = rows_of(rows)
        if out is None:
            out = part.new_empty((part.shape[0], n, *part.shape[2:]))
        out[:, rows] = part
    return out


def template_output(p: ParamScope, v, feats, *, band_rows: int | None = None):
    """The end of ``TemplateV2Module.forward`` (``trunkv2.py:498-509``) after the pair stack's doubled residual:
    ``v_norm``, the mean over valid templates, ReLU and ``u_proj``, in bands of ``band_rows`` rows. ``v`` is
    ``[B * T, N, N, template_dim]`` with ``B = 1``."""
    template_mask = feats["template_mask"].any(dim=2).float()
    num_templates = template_mask.sum(dim=1).clamp(min=1)
    batch, templates = template_mask.shape
    if batch != 1:
        raise NotImplementedError(f"the port folds a batch of one, got {batch}")

    def rows_of(rows):  # [R, N, Cz]
        vr = _ln(p, "v_norm", v[:, rows])
        vr = vr.view(batch, templates, *vr.shape[1:])
        u = (vr * template_mask[:, :, None, None, None]).sum(dim=1) / num_templates[:, None, None, None].to(vr)
        return _linear(p, "u_proj", F.relu(u))[0]

    return rowwise_slices(rows_of, v.shape[1], band_rows)[None]


def distogram_rows(p: ParamScope, rows, columns):
    """One band of ``DistogramModule`` (``trunkv2.py:811-828``): ``Linear(z + zᵀ)`` with a bias, ``[R, N, bins]``,
    from rows ``[R, N, Cz]`` of the float32 pair and the same columns ``[N, R, Cz]``. The sum is made contiguous before
    the product, so a column view of a device grid and a column band copied from host memory give the product the
    same strides."""
    return _linear(p, "distogram", (rows + columns.transpose(0, 1)).contiguous(), bias=True)


def distogram(p: ParamScope, z, *, band_rows: int | None = None):
    """``DistogramModule`` (``trunkv2.py:811-828``) with one distogram: ``Linear(z + zᵀ)`` with a bias,
    ``[1, N, N, 1, bins]``, in bands of ``band_rows`` rows (:func:`distogram_rows`)."""
    n = z.shape[1]
    logits = rowwise_slices(lambda rows: distogram_rows(p, z[0, rows], z[0, :, rows]), n, band_rows)
    return logits.reshape(1, n, n, 1, logits.shape[-1])


def bfactor(p: ParamScope, s):
    """``BFactorModule`` (``trunkv2.py:777-791``): ``[B, N, bins]``."""
    return _linear(p, "bfactor", s, bias=True)
