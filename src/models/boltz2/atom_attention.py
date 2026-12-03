"""The atom transformer of Boltz-2: the atom encoder, the windowed atom attention, and the encoder and decoder
between atoms and tokens.

Ports, at Boltz v2.2.1 (cb04aec, MIT):

- ``benchmarks-models/boltz2/src/boltz/model/modules/encodersv2.py:220-565``: the key windows, ``AtomEncoder``,
  ``AtomAttentionEncoder`` and ``AtomAttentionDecoder``;
- ``benchmarks-models/boltz2/src/boltz/model/modules/transformersv2.py``: ``AdaLN``, ``ConditionedTransitionBlock``,
  ``DiffusionTransformer`` and its layer, and ``AtomTransformer``;
- ``benchmarks-models/boltz2/src/boltz/model/layers/attentionv2.py``: ``AttentionPairBias`` as the atom and token layers call it.

Boltz-2 pads the flat atoms to a multiple of 32. Window ``k`` takes queries ``32k .. 32k + 31`` and 128 keys:
the 8 half-windows of 16 atoms from ``2k - 3`` to ``2k + 4``. Key slots outside ``0 .. A - 1`` hold zeros and a
zero key mask, with no shift at the edges (``encodersv2.py:220-242``). :class:`AtomWindows` gathers them, which
gives the bits of the native one-hot product. Atom pair features read ``key - query``, and an atom pair is valid
when both atoms are real and share ``ref_space_uid`` (``encodersv2.py:357-383``). The atom queries leave out the
trunk single: ``q = c`` before ``c += s_to_c`` (``encodersv2.py:385-393``).

Inference only, float32, no autograd graph. ``p`` is the scope of the calling module, for example
``diffusion_conditioning.atom_encoder``.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F  # noqa: N812

from src.kernels.packed_bias_attention import PackedBlockBias, packed_bias_attention
from src.models.boltz2.compact import (
    atom_to_token_indices,
    gather_tokens_to_atoms,
    scatter_atoms_to_tokens_mean,
)
from src.models.boltz2.weights import ParamScope
from src.ops.bands import rowwise_gather

__all__ = [
    "AtomEncoderOutput", "AtomWindows", "adaln", "atom_attention_decoder", "atom_attention_encoder", "atom_encoder",
    "atom_transformer", "atom_windows", "attention_pair_bias", "conditioned_transition", "diffusion_transformer_layer",
]

ATTENTION_MASK_VALUE = 1e6  # AttentionPairBias.inf (attentionv2.py:18)
ATOM_TO_TOKEN_EPS = 1e-6  # the atom-to-token mean of AtomAttentionEncoder (encodersv2.py:485-487)


def _linear(p: ParamScope, sub: str, x, bias: bool = False):
    return F.linear(x, p.get(f"{sub}.weight"), p.get(f"{sub}.bias") if bias else None)


def _ln(p: ParamScope, sub: str, x, bias: bool = True):
    return F.layer_norm(x, x.shape[-1:], p.get(f"{sub}.weight"), p.get(f"{sub}.bias") if bias else None)


def _tf32_allowed() -> bool:
    try:
        return torch.get_float32_matmul_precision() != "highest"
    except RuntimeError:
        return False


@dataclass(frozen=True, eq=False)
class AtomWindows:
    """The key slots of each window of 32 queries. ``key_index[k, j]`` is the flat atom of slot ``j`` of window
    ``k``, or 0 where ``key_valid`` is ``False``."""

    key_index: torch.Tensor  # [K, H] long
    key_valid: torch.Tensor  # [K, H] bool
    queries: int
    keys: int

    @property
    def count(self) -> int:
        return self.key_index.shape[0]

    def to_keys(self, x):
        """``single_to_keys`` (``encodersv2.py:236-242``): ``[B, A, D]`` to ``[B, K, H, D]``, zeros outside."""
        keys = x[:, self.key_index.reshape(-1)].reshape(x.shape[0], *self.key_index.shape, x.shape[-1])
        return keys * self.key_valid[None, :, :, None].to(keys.dtype)


def atom_windows(num_atoms: int, queries: int = 32, keys: int = 128, device=None) -> AtomWindows:
    """The windows of ``get_indexing_matrix`` (``encodersv2.py:220-233``) as gather indices."""
    if num_atoms % queries or queries % 2 or keys % (queries // 2) or (keys // (queries // 2)) % 2:
        raise ValueError(f"{num_atoms} atoms do not fit windows of {queries} queries and {keys} keys")
    half = queries // 2
    per_window = keys // half
    windows = num_atoms // queries
    k = torch.arange(windows, device=device)[:, None, None]
    c = torch.arange(per_window, device=device)[None, :, None]
    i = torch.arange(half, device=device)[None, None, :]
    half_window = 2 * k + c + 1 - per_window // 2
    valid = (half_window >= 0) & (half_window < 2 * windows)
    index = torch.where(valid, half_window * half + i, torch.zeros_like(half_window))
    return AtomWindows(index.reshape(windows, keys), valid.expand(-1, -1, half).reshape(windows, keys), queries, keys)


@dataclass(frozen=True, eq=False)
class AtomEncoderOutput:
    """``AtomEncoder``'s ``q``, ``c`` and pair features ``p`` ``[B, K, W, H, atom_z]``, with its windows."""

    q: torch.Tensor
    c: torch.Tensor
    p: torch.Tensor
    windows: AtomWindows


def _token_of_atom(atom_to_token):
    """The token of each atom and whether the atom has one, from the one-hot ``[B, A, N]``."""
    return atom_to_token.argmax(-1), atom_to_token.sum(-1) > 0


@torch.no_grad()
def atom_encoder(p: ParamScope, feats, *, s_trunk=None, z=None, structure_prediction: bool,
                 queries: int = 32, keys: int = 128, z_rows=None, band_rows: int | None = None) -> AtomEncoderOutput:
    """``AtomEncoder.forward`` (``encodersv2.py:306-411``). ``structure_prediction`` adds the trunk single to
    ``c`` and the conditioned pair ``z`` to ``p``, as the diffusion conditioning does; the input embedder runs
    without them. The ``z`` gather equals native's one-hot product over the windows (``:395-406``).

    The pair projection ``z_to_p`` runs one band of ``band_rows`` token rows at a time, and the gather takes each
    band's atom pairs before the next band (``src/ops/bands.py``, ``rowwise_gather``). The pair is ``z``
    ``[1, N, N, Cz]``, or ``z_rows(rows)``, a function that returns its rows ``[R, N, Cz]`` and that the gather calls
    once per band, in order. The conditioning builds its bands there (``src/models/boltz2/diffusion.py``)."""
    atom_mask = feats["atom_pad_mask"].bool()
    ref_pos = feats["ref_pos"]
    batch, num_atoms, _ = ref_pos.shape
    atom_feats = torch.cat([ref_pos, feats["ref_charge"].unsqueeze(-1), feats["ref_element"],
                            feats["ref_atom_name_chars"].reshape(batch, num_atoms, 4 * 64)], dim=-1)
    c = _linear(p, "embed_atom_features", atom_feats, bias=True)
    windows = atom_windows(num_atoms, queries, keys, device=c.device)
    count = windows.count

    pos_q = ref_pos.view(batch, count, queries, 1, 3)
    pos_k = windows.to_keys(ref_pos).view(batch, count, 1, keys, 3)
    d = pos_k - pos_q
    d_norm = 1 / (1 + torch.sum(d * d, dim=-1, keepdim=True))
    mask_q = atom_mask.view(batch, count, queries, 1)
    mask_k = windows.to_keys(atom_mask.unsqueeze(-1).float()).view(batch, count, 1, keys).bool()
    uid = feats["ref_space_uid"]
    uid_q = uid.view(batch, count, queries, 1)
    uid_k = windows.to_keys(uid.unsqueeze(-1).float()).view(batch, count, 1, keys).long()
    v = (mask_q & mask_k & (uid_q == uid_k)).float().unsqueeze(-1)
    pair = _linear(p, "embed_atompair_ref_pos", d) * v
    pair = pair + _linear(p, "embed_atompair_ref_dist", d_norm) * v
    pair = pair + _linear(p, "embed_atompair_mask", v) * v

    q = c
    if structure_prediction:
        s_to_c = _linear(p, "s_to_c_trans.1", _ln(p, "s_to_c_trans.0", s_trunk.float()))
        if "atom_to_token_idx" in feats:
            c = c + gather_tokens_to_atoms(feats, s_to_c).to(c)
            token, has_token, n = atom_to_token_indices(feats)
            token = token.to(c.device)
            has_token = has_token.to(c.device)
        else:
            atom_to_token = feats["atom_to_token"].float()
            c = c + torch.bmm(atom_to_token, s_to_c).to(c)
            n = atom_to_token.shape[-1]
            token, has_token = _token_of_atom(atom_to_token)
        if (z is None) == (z_rows is None):
            raise ValueError("the conditioned pair is z or z_rows, one of them")
        if batch != 1:
            raise NotImplementedError(f"the banded pair gather takes a batch of one, got {batch}")

        def z_to_p(rows):  # [R, N, atom_z]
            band = z[0, rows] if z_rows is None else z_rows(rows)
            return _linear(p, "z_to_p_trans.1", _ln(p, "z_to_p_trans.0", band.float()))

        token_q = token.view(batch, count, queries)
        token_k = windows.to_keys(token.unsqueeze(-1)).view(batch, count, keys)
        valid = (has_token.view(batch, count, queries)[..., None]
                 & (windows.to_keys(has_token.unsqueeze(-1).float()).view(batch, count, keys) > 0)[..., None, :])
        gathered = rowwise_gather(z_to_p, n, n, token_q[..., :, None] * n + token_k[..., None, :], band_rows)
        pair = pair + (gathered * valid[..., None].to(gathered.dtype)).to(pair)

    pair = pair + _linear(p, "c_to_p_trans_q.1", F.relu(c.view(batch, count, queries, 1, c.shape[-1])))
    pair = pair + _linear(p, "c_to_p_trans_k.1", F.relu(windows.to_keys(c).view(batch, count, 1, keys, c.shape[-1])))
    hidden = _linear(p, "p_mlp.1", F.relu(pair))
    hidden = _linear(p, "p_mlp.3", F.relu(hidden))
    pair = pair + _linear(p, "p_mlp.5", F.relu(hidden))
    return AtomEncoderOutput(q, c, pair, windows)


def adaln(p: ParamScope, a, s):
    """``AdaLN`` (``transformersv2.py:17-31``): ``sigmoid(s_scale(s')) * norm(a) + s_bias(s')``, with
    ``s' = s_norm(s)`` without an offset."""
    a = F.layer_norm(a, a.shape[-1:])
    s = _ln(p, "s_norm", s, bias=False)
    return torch.sigmoid(_linear(p, "s_scale", s, bias=True)) * a + _linear(p, "s_bias", s)


def conditioned_transition(p: ParamScope, a, s):
    """``ConditionedTransitionBlock`` (``transformersv2.py:34-65``): three projections, and the SwiGLU gates
    the second half (``modules/utils.py:29-35``)."""
    a = adaln(p.child("adaln"), a, s)
    x, gates = _linear(p, "swish_gate.0", a).chunk(2, dim=-1)
    b = F.silu(gates) * x * _linear(p, "a_to_b", a)
    return torch.sigmoid(_linear(p, "output_projection.0", s, bias=True)) * _linear(p, "b_to_a", b)


def attention_pair_bias(p: ParamScope, s, bias, key_mask, k_in, *, num_heads: int, multiplicity: int = 1,
                        attention_backend: str = "torch"):
    """``AttentionPairBias.forward`` with ``compute_pair_bias=False`` (``attentionv2.py:62-111``).

    ``bias`` is ``[B, Q, K, H]`` before the repeat over samples (or a :class:`PackedBlockBias`), ``key_mask``
    ``[B * M, K]``. The scale follows the product, and masked keys get ``-1e6``. The scale, the bias and the mask
    go into the scores in place, and the bias reaches the ``M`` samples of its input by broadcast, not by a copy per
    sample. Each score gets the same float32 operations on the same operands as native's ``repeat_interleave`` and
    out-of-place adds, so every bit is kept."""
    batch, width = s.shape[0], s.shape[-1]
    head_dim = width // num_heads
    q = _linear(p, "proj_q", s, bias=True).view(batch, -1, num_heads, head_dim)
    k = _linear(p, "proj_k", k_in).view(batch, -1, num_heads, head_dim)
    v = _linear(p, "proj_v", k_in).view(batch, -1, num_heads, head_dim)
    g = torch.sigmoid(_linear(p, "proj_g", s))
    if isinstance(bias, PackedBlockBias):
        qh, kh, vh = q.permute(0, 2, 1, 3), k.permute(0, 2, 1, 3), v.permute(0, 2, 1, 3)
        o = packed_bias_attention(
            qh, kh, vh, bias, key_mask=(key_mask != 0), mask_mode="additive",
            scale=head_dim**-0.5, mask_value=ATTENTION_MASK_VALUE, allow_tf32=_tf32_allowed(),
            rows=1, backend=attention_backend,
        ).permute(0, 2, 1, 3).to(v.dtype).reshape(batch, -1, width)
        return _linear(p, "proj_o", g * o)
    attn = torch.einsum("bihd,bjhd->bhij", q.float(), k.float())
    attn.div_(head_dim**0.5)
    attn.unflatten(0, (bias.shape[0], multiplicity)).add_(bias.permute(0, 3, 1, 2).unsqueeze(1).float())
    attn.add_((1 - key_mask[:, None, None].float()) * -ATTENTION_MASK_VALUE)
    attn = attn.softmax(dim=-1)
    o = torch.einsum("bhij,bjhd->bihd", attn, v.float()).to(v.dtype).reshape(batch, -1, width)
    return _linear(p, "proj_o", g * o)


def diffusion_transformer_layer(p: ParamScope, a, s, bias, mask, *, num_heads: int, to_keys=None,
                                multiplicity: int = 1, attention_backend: str = "torch"):
    """``DiffusionTransformerLayer.forward`` (``transformersv2.py:175-208``) without a post LayerNorm. The AdaLN-zero
    gate reads ``output_projection_linear``, the twin of ``output_projection.0``."""
    b = adaln(p.child("adaln"), a, s)
    k_in, key_mask = b, mask
    if to_keys is not None:
        k_in = to_keys(b)
        key_mask = to_keys(mask.unsqueeze(-1)).squeeze(-1)
    b = attention_pair_bias(p.child("pair_bias_attn"), b, bias, key_mask, k_in, num_heads=num_heads,
                            multiplicity=multiplicity, attention_backend=attention_backend)
    b = torch.sigmoid(_linear(p, "output_projection_linear", s, bias=True)) * b
    a = a + b
    return a + conditioned_transition(p.child("transition"), a, s)


@torch.no_grad()
def atom_transformer(p: ParamScope, q, c, bias, mask, windows: AtomWindows, *, depth: int = 3, num_heads: int = 4,
                     multiplicity: int = 1):
    """``AtomTransformer.forward`` (``transformersv2.py:227-262``): the layers on windows of 32 queries.

    ``q`` and ``c`` are ``[B * M, A, D]``, ``bias`` ``[B, K, W, H, depth * heads]`` and ``mask`` ``[B * M, A]``.
    ``p`` is the scope of the ``AtomTransformer``, whose layers sit under ``diffusion_transformer.layers``."""
    batch, num_atoms, width = q.shape
    count, queries, keys = windows.count, windows.queries, windows.keys
    q = q.view(batch * count, queries, -1)
    c = c.view(batch * count, queries, -1)
    mask = mask.float().view(batch * count, queries)
    bias = bias.repeat_interleave(multiplicity, 0)
    bias = bias.view(bias.shape[0] * count, queries, keys, depth, -1)

    def to_keys(x):
        return windows.to_keys(x.view(batch, count * queries, -1)).view(batch * count, keys, -1)

    layers = p.child("diffusion_transformer.layers")
    for i in range(depth):
        q = diffusion_transformer_layer(layers.child(str(i)), q, c, bias[:, :, :, i], mask, num_heads=num_heads,
                                        to_keys=to_keys)
    return q.view(batch, num_atoms, width)


def _atom_to_token_mean(atom_to_token):
    """The per-token mean weights ``[B, A, N]`` of ``AtomAttentionEncoder`` (``encodersv2.py:483-487``)."""
    atom_to_token = atom_to_token.float()
    return atom_to_token / (atom_to_token.sum(dim=1, keepdim=True) + ATOM_TO_TOKEN_EPS)


@torch.no_grad()
def atom_attention_encoder(p: ParamScope, feats, q, c, atom_enc_bias, windows: AtomWindows, *, r=None,
                           multiplicity: int = 1, depth: int = 3, num_heads: int = 4):
    """``AtomAttentionEncoder.forward`` (``encodersv2.py:450-492``). With positions ``r`` ``[B * M, A, 3]`` it is
    the diffusion module's encoder (``structure_prediction``). Returns ``(a, q, c)``: the tokens and the atom
    activations for the decoder's skip."""
    atom_mask = feats["atom_pad_mask"].bool()
    if r is not None:
        q = q.repeat_interleave(multiplicity, 0) + _linear(p, "r_to_q_trans", r)
    c = c.repeat_interleave(multiplicity, 0)
    atom_mask = atom_mask.repeat_interleave(multiplicity, 0)
    q = atom_transformer(p.child("atom_encoder"), q, c, atom_enc_bias, atom_mask, windows, depth=depth,
                         num_heads=num_heads, multiplicity=multiplicity)
    q_to_a = F.relu(_linear(p, "atom_to_token_trans.0", q)).float()
    if "atom_to_token_idx" in feats:
        a = scatter_atoms_to_tokens_mean(feats, q_to_a, eps=ATOM_TO_TOKEN_EPS, multiplicity=multiplicity).to(q)
    else:
        mean = _atom_to_token_mean(feats["atom_to_token"]).repeat_interleave(multiplicity, 0)
        a = torch.bmm(mean.transpose(1, 2), q_to_a).to(q)
    return a, q, c


@torch.no_grad()
def atom_attention_decoder(p: ParamScope, a, q, c, atom_dec_bias, feats, windows: AtomWindows, *,
                           multiplicity: int = 1, depth: int = 3, num_heads: int = 4):
    """``AtomAttentionDecoder.forward`` (``encodersv2.py:534-565``): tokens back to atoms, then the position
    update ``[B * M, A, 3]``."""
    a_proj = _linear(p, "a_to_q_trans", a.float())
    if "atom_to_token_idx" in feats:
        q = q + gather_tokens_to_atoms(feats, a_proj, multiplicity=multiplicity).to(q)
    else:
        atom_to_token = feats["atom_to_token"].float().repeat_interleave(multiplicity, 0)
        q = q + torch.bmm(atom_to_token, a_proj).to(q)
    atom_mask = feats["atom_pad_mask"].repeat_interleave(multiplicity, 0)
    q = atom_transformer(p.child("atom_decoder"), q, c, atom_dec_bias, atom_mask, windows, depth=depth,
                         num_heads=num_heads, multiplicity=multiplicity)
    return _linear(p, "atom_feat_to_atom_pos_update.1", _ln(p, "atom_feat_to_atom_pos_update.0", q))
