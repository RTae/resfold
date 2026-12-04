"""OpenFold3's atom transformer and the attention blocks of its diffusion transformers (upstream OpenFold3, Apache
2.0): sequence-local atom windows, the atom encoder and decoder, AdaLN, the conditioned transition and the pair-biased
attentions (AF3 Algorithms 5-7 and 23-26 as OpenFold3 writes them).

Every tensor is one example without a batch axis. Atom tensors may carry leading sample axes ``[..., n_atom, C]``,
which broadcast against the atom features of the example. Weights are the native ``[out, in]`` Linears of a
``ParamScope``, and a SwiGLU is the ``glu [C, 2, I]`` that ``bind.repack`` packed.

Native files, all under ``benchmarks-models/openfold3/openfold3/core/``: ``utils/atom_attention_block_utils.py`` (the windows),
``model/layers/sequence_local_atom_attention.py`` (the encoder and decoder), ``model/layers/diffusion_transformer.py``,
``model/layers/attention_pair_bias.py``, ``model/layers/transition.py``, ``model/primitives/normalization.py`` and
``model/primitives/attention.py``.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import torch
import torch.nn.functional as F

from src.kernels.constants import PACKED_BIAS_TILE
from src.kernels.packed_bias_attention import PackedBlockBias, packed_bias_attention
from src.models.openfold3.bands import row_bands
from src.models.openfold3.weights import ParamScope
from src.ops.bands import rowwise_gather
from src.runtime.packed_logits import (
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
    DYNAMIC_3D_FORMATS,
    PACKED_LOGIT_FORMATS,
    PackedLogitCache,
    PackedLogitWriter,
)

__all__ = ["AtomFeatures", "AtomWindows", "adaln", "atom_decoder", "atom_encoder", "atom_features", "attention", "broadcast_to_atoms",
           "conditioned_transition", "diffusion_transformer", "MAX_ATOMS_PER_TOKEN", "mean_to_tokens",
           "pack_token_pair_biases", "token_pair_bias_blocks", "token_pair_biases"]

INF = 1e9
MAX_ATOMS_PER_TOKEN = 23  # benchmarks-models/openfold3/openfold3/projects/of3_all_atom/config/model_config.py:54


def _linear(x, p: ParamScope, name: str):
    bias = p.get(f"{name}.bias") if p.has(f"{name}.bias") else None
    return F.linear(x, p.get(f"{name}.weight"), bias)


def _tf32_allowed() -> bool:
    try:
        return torch.get_float32_matmul_precision() != "highest"
    except RuntimeError:
        return False


def layer_norm(x, p: ParamScope | None = None, name: str = ""):
    """Torch's two-pass LayerNorm, eps 1e-5, with the scale and the offset that ``p`` stores under ``name``
    (``model/primitives/normalization.py:28-78``)."""
    weight = p.get(f"{name}.weight") if p is not None and p.has(f"{name}.weight") else None
    bias = p.get(f"{name}.bias") if p is not None and p.has(f"{name}.bias") else None
    return F.layer_norm(x, x.shape[-1:], weight, bias, eps=1e-5)


def swiglu(x, glu):
    """``SwiGLU`` (``model/primitives/activations.py:56-60``): ``silu(x W_a) * (x W_b)`` from ``glu [C, 2, I]``."""
    return F.silu(x @ glu[:, 0].to(x.dtype)) * (x @ glu[:, 1].to(x.dtype))


class AtomWindows:
    """The sequence-local windows of ``utils/atom_attention_block_utils.py:20-379``: ``n_query`` atoms per query
    block, ``n_key`` keys around its centre, shifted inside ``[0, n_atom)`` of the real atoms."""

    def __init__(self, atom_mask: torch.Tensor, n_query: int = 32, n_key: int = 128):
        self.n_query, self.n_key = n_query, n_key
        self.n_atom = atom_mask.shape[-1]
        self.num_blocks = math.ceil(self.n_atom / n_query)
        self.pad = (-self.n_atom) % n_query
        device = atom_mask.device
        centers = n_query // 2 + torch.arange(self.num_blocks, device=device) * n_query
        initial = (centers[:, None] + torch.arange(-n_key // 2, n_key // 2, device=device)[None, :]).int()
        real = atom_mask.sum().to(torch.int64)
        underflow = torch.relu(-initial[:, 0])
        overflow = torch.relu(initial[:, -1] - (real - 1))
        final = initial + torch.where(underflow > 0, underflow, -overflow)[:, None]
        self.invalid = (final < 0) | (final >= real)                                   # [B, n_key]
        self.key_index = torch.clamp(final, torch.zeros_like(real), real - 1).long()  # [B, n_key]
        mask_q = F.pad(atom_mask, (0, self.pad)).reshape(self.num_blocks, n_query)
        mask_k = atom_mask[self.key_index].masked_fill(self.invalid, 0)
        self.pair_mask = mask_q[:, :, None] * mask_k[:, None, :]                       # [B, n_query, n_key]

    def queries(self, x):
        """``[..., n_atom, C]`` as query blocks ``[..., B, n_query, C]``."""
        x = F.pad(x, (0, 0, 0, self.pad))
        return x.reshape(*x.shape[:-2], self.num_blocks, self.n_query, x.shape[-1])

    def keys(self, x):
        """``[..., n_atom, C]`` as key blocks ``[..., B, n_key, C]``, zero at an invalid key."""
        out = x[..., self.key_index, :]
        return out.masked_fill(self.invalid[..., None], 0)

    def pair_from_tokens(self, z, atom_to_token):
        """``convert_pair_rep_to_blocks`` (``atom_attention_block_utils.py:268-379``): the token pair ``[N, N, C]``
        read at each atom pair of the windows, ``[B, n_query, n_key, C]``."""
        q_tok = F.pad(atom_to_token, (0, self.pad)).reshape(self.num_blocks, self.n_query).long()
        k_tok = atom_to_token.long()[self.key_index]
        plm = z[q_tok[:, :, None], k_tok[:, None, :]]
        plm = plm.masked_fill(self.invalid[:, None, :, None], 0)
        return plm * self.pair_mask[..., None]

    def pair_from_token_rows(self, z_rows, n: int, atom_to_token, band_rows: int | None):
        """:meth:`pair_from_tokens` of the ``[N, N, C]`` pair whose rows ``z_rows(rows)`` builds, in bands of
        ``band_rows`` rows, so the whole pair never exists (``ops.bands.rowwise_gather``). A gather copies values,
        so the result equals :meth:`pair_from_tokens` of the pair built in the same bands."""
        q_tok = F.pad(atom_to_token, (0, self.pad)).reshape(self.num_blocks, self.n_query).long()
        k_tok = atom_to_token.long()[self.key_index]
        plm = rowwise_gather(z_rows, n, n, q_tok[:, :, None] * n + k_tok[:, None, :], band_rows)
        plm = plm.masked_fill(self.invalid[:, None, :, None], 0)
        return plm * self.pair_mask[..., None]

    def unblock(self, x):
        """Query blocks ``[..., B, n_query, C]`` back to ``[..., n_atom, C]``."""
        return x.reshape(*x.shape[:-3], -1, x.shape[-1])[..., :self.n_atom, :]


def broadcast_to_atoms(token_feat, num_atoms_per_token):
    """``broadcast_token_feat_to_atoms`` (``utils/atomize_utils.py:29-114``) on an unpadded batch: each token's
    feature repeated for its atoms, along axis ``-2``."""
    return torch.repeat_interleave(token_feat, num_atoms_per_token.long(), dim=-2)


def mean_to_tokens(atom_feat, num_atoms_per_token, atom_mask, eps: float = 1e-9):
    """``aggregate_atom_feat_to_tokens`` with ``"mean"`` (``utils/atomize_utils.py:117-205``) along axis ``-2``, on an
    unpadded batch whose atoms are contiguous per token, as ``broadcast_to_atoms`` reads them.

    It adds each token's atoms slot by slot in atom order, the order of the CPU ``index_add_``. A CUDA ``index_add_``
    adds with atomics, so two runs can differ in their last bits. The gathers here give the same bits every run.
    """
    num_atoms = num_atoms_per_token.long()
    start = torch.cumsum(num_atoms, 0) - num_atoms
    atom_feat = atom_feat * atom_mask[:, None]
    mask = atom_mask.to(atom_feat.dtype)
    last = max(atom_feat.shape[-2] - 1, 0)
    out = atom_feat.new_zeros(*atom_feat.shape[:-2], num_atoms.shape[0], atom_feat.shape[-1])
    count = atom_feat.new_zeros(num_atoms.shape[0])
    for slot in range(MAX_ATOMS_PER_TOKEN):
        valid = slot < num_atoms
        index = (start + slot).clamp(max=last)
        out = out + torch.where(valid[:, None], atom_feat[..., index, :], 0.0)
        count = count + torch.where(valid, mask[index], 0.0)
    return out / (count[:, None] + eps)


def adaln(a, s, p: ParamScope):
    """``AdaLN`` (``model/primitives/normalization.py:81-132``)."""
    a = F.layer_norm(a, a.shape[-1:], eps=1e-5)
    s = layer_norm(s, p, "layer_norm_s")
    return torch.sigmoid(_linear(s, p, "linear_g")) * a + _linear(s, p, "linear_s")


def attention(p: ParamScope, q_x, kv_x, biases, num_heads: int):
    """``Attention`` (``model/primitives/attention.py:236-471``) in float32: q scaled by ``1/sqrt(c)``, a sigmoid gate
    from ``q_x`` and the output projection."""
    q, k, v = _linear(q_x, p, "linear_q"), _linear(kv_x, p, "linear_k"), _linear(kv_x, p, "linear_v")
    split = lambda t: t.unflatten(-1, (num_heads, -1)).transpose(-2, -3)  # noqa: E731
    q, k, v = split(q), split(k), split(v)
    q = q / math.sqrt(q.shape[-1])
    scores = q @ k.transpose(-1, -2)
    for bias in biases:
        scores = scores + bias
    o = torch.softmax(scores, dim=-1) @ v
    o = o.transpose(-2, -3).flatten(-2)
    o = o * torch.sigmoid(_linear(q_x, p, "linear_g"))
    return _linear(o, p, "linear_o")


def conditioned_transition(p: ParamScope, a, s, mask):
    """``ConditionedTransitionBlock`` (``model/layers/transition.py:281-387``): the update, times ``mask``."""
    b = swiglu(adaln(a, s, p.child("layer_norm")), p.packed("glu"))
    return torch.sigmoid(_linear(s, p, "linear_g")) * _linear(b, p, "linear_out") * mask[..., None]


def token_attention(p: ParamScope, a, s, bias, mask, num_heads: int, *, attention_backend: str = "torch"):
    """``DiffusionAttentionPairBias`` (``model/layers/attention_pair_bias.py:212-394``) with its pair bias
    ``[H, N, N]`` already projected, or a :class:`PackedBlockBias`."""
    x = adaln(a, s, p.child("layer_norm_a"))
    if isinstance(bias, PackedBlockBias):
        mha = p.child("mha")
        q, k, v = _linear(x, mha, "linear_q"), _linear(x, mha, "linear_k"), _linear(x, mha, "linear_v")
        split = lambda t: t.unflatten(-1, (num_heads, -1)).transpose(-2, -3)  # noqa: E731
        qh, kh, vh = split(q), split(k), split(v)
        lead = qh.shape[:-3]
        n, d = qh.shape[-2], qh.shape[-1]
        qh_4 = qh.reshape(-1, num_heads, n, d)
        kh_4 = kh.reshape(-1, num_heads, n, d)
        vh_4 = vh.reshape(-1, num_heads, n, d)
        key_mask = (mask != 0).reshape(-1, n).expand(qh_4.shape[0], n)
        o = packed_bias_attention(
            qh_4, kh_4, vh_4, bias, key_mask=key_mask, mask_mode="additive",
            scale=1.0 / math.sqrt(d), mask_value=INF, allow_tf32=_tf32_allowed(),
            rows=1, backend=attention_backend,
        )
        o = o.reshape(*lead, num_heads, n, d).transpose(-2, -3).flatten(-2)
        o = o * torch.sigmoid(_linear(x, mha, "linear_g"))
        out = _linear(o, mha, "linear_o")
        return torch.sigmoid(_linear(s, p, "linear_ada_out")) * out
    mask_bias = (INF * (mask - 1))[None, None, :]
    out = attention(p.child("mha"), x, x, [mask_bias, bias], num_heads)
    return torch.sigmoid(_linear(s, p, "linear_ada_out")) * out


def window_attention(p: ParamScope, a, s, z_blocks, windows: AtomWindows, num_heads: int):
    """``CrossAttentionPairBias`` (``model/layers/attention_pair_bias.py:397-579``) over the atom windows."""
    a_q, a_k = windows.queries(a), windows.keys(a)
    s_q, s_k = windows.queries(s), windows.keys(s)
    a_q = adaln(a_q, s_q, p.child("layer_norm_a_q"))
    a_k = adaln(a_k, s_k, p.child("layer_norm_a_k"))
    mask_bias = (INF * (windows.pair_mask - 1))[:, None]                        # [B, 1, n_query, n_key]
    pair_bias = _linear(z_blocks, p, "linear_z").permute(*range(z_blocks.ndim - 4), -4, -1, -3, -2)
    out = windows.unblock(attention(p.child("mha"), a_q, a_k, [mask_bias, pair_bias], num_heads))
    return torch.sigmoid(_linear(s, p, "linear_ada_out")) * out


def num_heads(p: ParamScope) -> int:
    return p.get("blocks.0.attention_pair_bias.linear_z.weight").shape[0]


def diffusion_transformer(p: ParamScope, a, s, z, mask, *, windows: AtomWindows | None = None,
                          biases=None, attention_backend: str = "torch"):
    """``DiffusionTransformer`` (``model/layers/diffusion_transformer.py:187-332``).

    With ``windows`` it is an atom transformer over ``z`` ``[B, n_query, n_key, C]``. Without, it is the token
    transformer over ``z`` ``[N, N, C]``, or over the per-block pair biases ``biases`` (``token_pair_biases``) when
    the caller cached them. ``biases`` is any iterable in block order, so a generator can build each block's bias
    when the block needs it. The pair LayerNorm is the transformer's own when the checkpoint stores one (v0.5.0, and
    every atom transformer), else each block's (preview2's token transformer).
    """
    heads = num_heads(p)
    count = p.count("blocks")
    if biases is None and windows is None:
        biases = token_pair_biases(p, lambda rows: z[rows], z.shape[0])
    if windows is not None and p.has("layer_norm_z.weight"):
        z = layer_norm(z, p, "layer_norm_z")
    biases = iter(biases) if windows is None else None
    try:
        for k in range(count):
            b = p.child(f"blocks.{k}")
            attn = b.child("attention_pair_bias")
            if windows is not None:
                a = a + window_attention(attn, a, s, z, windows, heads)
            else:
                a = a + token_attention(attn, a, s, next(biases), mask, heads, attention_backend=attention_backend)
            a = a + conditioned_transition(b.child("conditioned_transition"), a, s, mask)
    finally:
        close = getattr(biases, "close", None)
        if callable(close):
            close()
    return a


def _bias_band(out, k: int, n: int, rows: slice, zn, attn: ParamScope):
    """Project the band ``rows`` of the normalized pair ``zn`` ``[R, N, C]`` into rows ``rows`` of block ``k``'s bias
    ``[H, N, N]``, which the first band allocates in ``out[k]``."""
    band = _linear(zn, attn, "linear_z")
    if out[k] is None:
        out[k] = band.new_empty((band.shape[-1], n, n))
    out[k][:, rows] = band.permute(2, 0, 1)


def token_pair_biases(p: ParamScope, z_rows, n: int, band_rows: int | None = None) -> list:
    """The pair bias ``[H, N, N]`` of each block of a token transformer, from the conditioned pair whose rows
    ``z_rows(rows)`` gives. One pass over its bands of ``band_rows`` rows normalizes each band and projects it for
    every block, so the whole conditioned pair need not exist."""
    shared = p.has("layer_norm_z.weight")
    attns = [p.child(f"blocks.{k}.attention_pair_bias") for k in range(p.count("blocks"))]
    out = [None] * len(attns)
    for rows in row_bands(n, band_rows):
        z = z_rows(rows)
        zn = layer_norm(z, p, "layer_norm_z") if shared else None
        for k, attn in enumerate(attns):
            _bias_band(out, k, n, rows, zn if shared else layer_norm(z, attn, "layer_norm_z"), attn)
        del z, zn
    return out


def token_pair_bias_blocks(p: ParamScope, pair, band_rows: int | None = None):
    """The biases of :func:`token_pair_biases` one block at a time, each from the conditioned pair ``pair``
    ``[N, N, C]`` that the caller keeps, already normalized when the transformer shares one pair LayerNorm. Each
    band runs the operations of :func:`token_pair_biases` on the same rows, so each bias gets the same bits, and
    only one block's bias exists at a time."""
    shared = p.has("layer_norm_z.weight")
    n = pair.shape[0]
    for k in range(p.count("blocks")):
        attn = p.child(f"blocks.{k}.attention_pair_bias")
        out = [None]
        for rows in row_bands(n, band_rows):
            _bias_band(out, 0, n, rows, pair[rows] if shared else layer_norm(pair[rows], attn, "layer_norm_z"), attn)
        yield out.pop()


def pack_token_pair_biases(
    p: ParamScope,
    z_rows,
    n: int,
    *,
    fmt: str,
    device,
    band_rows: int | None = None,
    valid_k: torch.Tensor | None = None,
    backend: str = "torch",
    tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
    tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
    tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
    host_bases: bool = False,
) -> PackedLogitCache:
    """Pack token-transformer pair biases row-band by row-band into :class:`PackedLogitCache`."""
    if fmt not in PACKED_LOGIT_FORMATS:
        raise ValueError(f"packed_cache must be one of {PACKED_LOGIT_FORMATS}, got {fmt!r}")
    if backend not in ("torch", "triton", "cute"):
        raise ValueError(f"packed_cache requires attention_backend 'triton', 'cute', or 'torch', got {backend!r}")
    writer_band_rows = band_rows if band_rows is not None else n
    if writer_band_rows < 1:
        raise ValueError(f"band_rows must be positive, got {writer_band_rows}")
    if fmt in DYNAMIC_3D_FORMATS and writer_band_rows < n and writer_band_rows % PACKED_BIAS_TILE != 0:
        raise ValueError(
            f"packed_cache={fmt!r} needs band_rows to be a multiple of {PACKED_BIAS_TILE} "
            f"(or >= N={n}), got {writer_band_rows}"
        )
    shared = p.has("layer_norm_z.weight")
    attns = [p.child(f"blocks.{k}.attention_pair_bias") for k in range(p.count("blocks"))]
    heads = num_heads(p)
    writer = PackedLogitWriter(
        len(attns), heads, n, fmt, device, band_rows=writer_band_rows, host_bases=host_bases,
        tier_int4_frac=tier_int4_frac, tier_u2_3d_frac=tier_u2_3d_frac, tier_scores=tier_scores,
    )
    try:
        for rows in row_bands(n, writer_band_rows):
            z = z_rows(rows)
            zn = layer_norm(z, p, "layer_norm_z") if shared else None
            for k, attn in enumerate(attns):
                band = _linear(zn if shared else layer_norm(z, attn, "layer_norm_z"), attn, "linear_z")
                writer.write_band(k, rows.start, band.permute(2, 0, 1), valid_k=valid_k, backend=backend)
                del band
            del z, zn
        return writer.finish()
    except BaseException:
        writer.close()
        raise


def ref_atom_features(p: ParamScope, batch: dict, windows: AtomWindows):
    """``RefAtomFeatureEmbedder`` (``model/layers/sequence_local_atom_attention.py:40-163``): ``(cl, plm)``."""
    dtype = batch["ref_pos"].dtype
    cl = _linear(batch["ref_pos"], p, "linear_ref_pos")
    cl = cl + _linear(torch.arcsinh(batch["ref_charge"])[:, None], p, "linear_ref_charge")
    cl = cl + _linear(batch["ref_mask"][:, None].to(dtype), p, "linear_ref_mask")
    cl = cl + _linear(batch["ref_element"].to(dtype), p, "linear_ref_element")
    cl = cl + _linear(batch["ref_atom_name_chars"].flatten(-2).to(dtype), p, "linear_ref_atom_chars")
    d_l, d_m = windows.queries(batch["ref_pos"]), windows.keys(batch["ref_pos"])
    uid = batch["ref_space_uid"][:, None].to(dtype)
    v_l, v_m = windows.queries(uid), windows.keys(uid)
    mask = windows.pair_mask[..., None]
    dlm = (d_l[:, :, None] - d_m[:, None, :]) * mask
    vlm = (v_l[:, :, None] == v_m[:, None, :]).to(dlm.dtype) * mask
    plm = _linear(dlm, p, "linear_ref_offset") * vlm
    plm = plm + _linear(1.0 / (1 + (dlm ** 2).sum(dim=-1, keepdim=True)), p, "linear_inv_sq_dists") * vlm
    return cl, plm + _linear(vlm, p, "linear_valid_mask") * vlm


class AtomFeatures:
    """The atom features of an encoder that no noise level changes: ``cl``, ``plm`` and the windows. The diffusion
    module builds them once per sampling run."""

    def __init__(self, cl, plm, windows: AtomWindows):
        self.cl, self.plm, self.windows = cl, plm, windows


def atom_features(p: ParamScope, batch: dict, *, s_trunk=None, z_trunk=None, n_query: int = 32,
                  n_key: int = 128, band_rows: int | None = None) -> AtomFeatures:
    """``AtomAttentionEncoder.get_atom_reps`` (``model/layers/sequence_local_atom_attention.py:395-468``) without the
    noisy positions. With ``s_trunk`` and ``z_trunk`` it adds the trunk as the diffusion module's encoder does
    (``NoisyPositionEmbedder``, ``sequence_local_atom_attention.py:166-264``). ``z_trunk`` is the conditioned pair
    ``[N, N, C]``, or a function that builds a slice of its rows. Its projection runs in bands of ``band_rows`` rows,
    and the windows gather each band before the next exists."""
    atom_mask = batch["atom_mask"].float()
    windows = AtomWindows(atom_mask, n_query, n_key)
    cl, plm = ref_atom_features(p.child("ref_atom_feature_embedder"), batch, windows)
    if s_trunk is not None:
        e = p.child("noisy_position_embedder")
        s = _linear(layer_norm(s_trunk, e, "layer_norm_s"), e, "linear_s")
        cl = cl + broadcast_to_atoms(s * batch["token_mask"][:, None], batch["num_atoms_per_token"])
        z_rows = z_trunk if callable(z_trunk) else (lambda rows: z_trunk[rows])
        n = s_trunk.shape[0]
        plm = plm + windows.pair_from_token_rows(
            lambda rows: _linear(layer_norm(z_rows(rows), e, "layer_norm_z"), e, "linear_z"), n,
            batch["atom_to_token_index"], band_rows)
    c_l, c_m = windows.queries(cl), windows.keys(cl)
    mask = windows.pair_mask[..., None]
    plm = plm + (_linear(torch.relu(c_l[:, :, None]), p, "linear_l") + _linear(torch.relu(c_m[:, None, :]), p,
                                                                              "linear_m")) * mask
    mlp = plm
    for k in (1, 3, 5):
        mlp = _linear(torch.relu(mlp), p, f"pair_mlp.{k}")
    return AtomFeatures(cl, (plm + mlp) * mask, windows)


def atom_encoder(p: ParamScope, batch: dict, features: AtomFeatures | None = None, *, rl=None):
    """``AtomAttentionEncoder`` (``model/layers/sequence_local_atom_attention.py:267-556``): ``(ai, ql, features)``.
    With ``rl`` it adds the noisy positions, as the diffusion module's encoder (``:262``)."""
    features = features or atom_features(p, batch)
    atom_mask = batch["atom_mask"].float()
    ql = features.cl + _linear(rl, p.child("noisy_position_embedder"), "linear_r") if rl is not None else features.cl
    ql = diffusion_transformer(p.child("atom_transformer"), ql, features.cl, features.plm, atom_mask,
                               windows=features.windows)
    ql = ql * atom_mask[:, None]
    ai = mean_to_tokens(torch.relu(_linear(ql, p, "linear_q.0")), batch["num_atoms_per_token"], atom_mask)
    return ai, ql, features


def atom_decoder(p: ParamScope, batch: dict, ai, ql, features: AtomFeatures):
    """``AtomAttentionDecoder`` (``model/layers/sequence_local_atom_attention.py:559-690``): the position update."""
    ql = ql + broadcast_to_atoms(_linear(ai, p, "linear_q_in") * batch["token_mask"][:, None],
                                 batch["num_atoms_per_token"])
    ql = diffusion_transformer(p.child("atom_transformer"), ql, features.cl, features.plm, batch["atom_mask"].float(),
                               windows=features.windows)
    return _linear(layer_norm(ql, p, "layer_norm"), p, "linear_q_out")
