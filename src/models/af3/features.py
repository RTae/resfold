"""Model-side input features of official AlphaFold 3, and the atom layout gathers.

Ports, at revision c0f97ed (Apache 2.0):

- ``alphafold3/model/network/featurization.py``: the target features, the relative encoding, the
  MSA features and the Gumbel row shuffle.
- ``alphafold3/model/network/evoformer.py``: the bond contact matrix and the Linears that embed these
  features (relative encoding, bonds, MSA).
- ``alphafold3/model/atom_layout/atom_layout.py`` and ``alphafold3/model/features.py``: the gather
  indices between the token-atom layout and the flat 32-query / 128-key atom subsets, and
  ``atom_layout.convert``.

A batch is a mapping from the official batch keys (``features.py`` ``as_data_dict``) to tensors.
:func:`batch_from_arrays` converts the arrays of an official batch. All functions follow the float32
reference path and never build an autograd graph. Random parts take their randomness as an argument:
the MSA shuffle takes the permutation, or the Gumbel noise, that the caller draws.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import torch

from src.kernels.primitives import linear
from src.models.af3.weights import ParamScope
from src.ops.bands import rowwise_gather

__all__ = [
    "ATOM_LAYOUTS", "AtomCrossAtt", "GatherInfo", "MIN_PACKED_ATOMS", "MSA", "NUM_ELEMENTS",
    "POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP", "atom_cross_att_gathers",
    "batch_from_arrays", "check_permutation", "compute_gather_idxs", "contact_matrix", "convert",
    "convert_rowwise", "create_msa_feat", "create_relative_encoding", "create_target_feat", "embed_bonds", "embed_msa",
    "embed_relative_encoding", "gumbel_argsort_sample_idx", "mask_mean", "one_hot", "pack_atom_gathers",
    "padded_num_atoms", "shuffle_msa", "shuffle_msa_logits", "truncate_msa_batch",
]

# residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP: 20 amino acids + UNK, 4 RNA + UNK, 4 DNA + UNK, gap.
POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP = 31
# The classes of the one-hot element of a reference atom, by atomic number (featurization.py:164,
# atom_cross_attention.py:60).
NUM_ELEMENTS = 128
# The epsilon of the masked mean of the element one-hot over the atoms of a token (featurization.py:166).
ELEMENT_MEAN_EPS = 1e-6
# An MSA row without an unmasked position gets the sampling logit -EMPTY_MSA_ROW_PENALTY, so the shuffle puts
# it last (featurization.py:274).
EMPTY_MSA_ROW_PENALTY = 1e6
# The deletion count that arctan(deletions / DELETION_SCALE) * 2 / pi maps to 0.5 (featurization.py:127).
DELETION_SCALE = 3.0
# The flat atom lists of the atom modules: "padded", official AF3's 24 slots per token and the reference, and
# "packed", the real atoms only (pack_atom_gathers).
ATOM_LAYOUTS = ("padded", "packed")
# The fewest real atoms that the packed list takes: one window of keys. With fewer, a window of the official rule
# reaches past the real atoms into padding slots, which the cut drops.
MIN_PACKED_ATOMS = 128

# The largest batch arrays, (msa_crop_size, num_tokens) = (16384, num_tokens) int8 in an official
# batch. They keep their stored integer type, as JAX keeps it: the model only compares and casts them.
_MSA_INTEGER_KEYS = frozenset({"msa", "deletion_matrix"})


# ------------------------------------------------------------------ batch and helpers


def batch_from_arrays(arrays: Mapping, device=None) -> dict[str, torch.Tensor]:
    """Tensors for an official batch (numpy arrays or tensors, keyed as in ``as_data_dict``).

    Floating arrays become float32, as JAX without x64 stores them (``deletion_mean`` is float64 in
    the numpy batch). Integer arrays become int64, except ``msa`` and ``deletion_matrix``, which
    keep their stored integer type (int8 in an official batch). Boolean arrays stay boolean. String
    arrays, such as a saved atom layout, are skipped.
    """
    out = {}
    for key, value in arrays.items():
        if isinstance(value, torch.Tensor):
            tensor = value
        else:
            value = np.asarray(value)
            if value.dtype.kind not in "biuf":
                continue
            tensor = torch.from_numpy(np.ascontiguousarray(value))
        if tensor.is_floating_point():
            tensor = tensor.to(torch.float32)
        elif tensor.dtype != torch.bool and key not in _MSA_INTEGER_KEYS:
            tensor = tensor.to(torch.int64)
        out[key] = tensor.to(device) if device is not None else tensor
    return out


def one_hot(x: torch.Tensor, num_classes: int, dtype=torch.float32) -> torch.Tensor:
    """``jax.nn.one_hot``: an index outside ``[0, num_classes)`` gives an all-zero row."""
    return (x[..., None] == torch.arange(num_classes, device=x.device)).to(dtype)


def mask_mean(mask, value, axis, eps: float = 1e-10):
    """``utils.mask_mean`` of ``model/components/utils.py:60-110``.

    ``mask`` has the rank of ``value``. A mask axis of size 1 that is reduced counts as the full
    value axis, as the official ``broadcast_factor`` does.
    """
    axes = [axis] if isinstance(axis, int) else list(axis)
    if mask.ndim != value.ndim:
        raise ValueError(f"incompatible shapes {tuple(mask.shape)} and {tuple(value.shape)}")
    factor = 1.0
    for a in axes:
        if mask.shape[a] == 1:
            factor *= value.shape[a]
        elif mask.shape[a] != value.shape[a]:
            raise ValueError(f"incompatible shapes {tuple(mask.shape)} and {tuple(value.shape)}")
    mask = mask.to(value.dtype) if mask.dtype == torch.bool else mask
    num = (mask * value).sum(dim=axes)
    den = (mask.sum(dim=axes) * factor).clamp_min(eps)
    return num / den


# ------------------------------------------------------------------ atom layout gathers


@dataclass(frozen=True)
class GatherInfo:
    """``atom_layout.GatherInfo`` (``atom_layout.py:313-384``): flat gather indices into a layout."""

    gather_idxs: torch.Tensor  # int64, the output layout shape
    gather_mask: torch.Tensor  # bool, the output layout shape
    input_shape: tuple[int, ...]

    def __post_init__(self):
        if tuple(self.gather_mask.shape) != tuple(self.gather_idxs.shape):
            raise ValueError(f"gather_idxs {tuple(self.gather_idxs.shape)} and gather_mask "
                             f"{tuple(self.gather_mask.shape)} differ")

    @property
    def shape(self) -> tuple[int, ...]:
        return tuple(self.gather_idxs.shape)

    @classmethod
    def from_batch(cls, batch: Mapping, prefix: str) -> GatherInfo:
        """``GatherInfo.from_dict`` with ``key_prefix``."""
        shape = batch[f"{prefix}:input_shape"]
        shape = shape.tolist() if isinstance(shape, torch.Tensor) else np.asarray(shape).tolist()
        idxs = torch.as_tensor(batch[f"{prefix}:gather_idxs"]).to(torch.int64)
        mask = torch.as_tensor(batch[f"{prefix}:gather_mask"]).to(torch.bool)
        return cls(idxs, mask, tuple(int(s) for s in shape))

    @classmethod
    def from_numpy(cls, idxs, mask, input_shape) -> GatherInfo:
        idxs = torch.from_numpy(np.asarray(idxs, dtype=np.int64))
        return cls(idxs, torch.from_numpy(np.asarray(mask, bool)), tuple(int(s) for s in input_shape))

    def to(self, device) -> GatherInfo:
        return GatherInfo(self.gather_idxs.to(device), self.gather_mask.to(device), self.input_shape)


def convert(gather_info: GatherInfo, arr: torch.Tensor, *, layout_axes: tuple[int, ...] = (0,)):
    """``atom_layout.convert`` (``atom_layout.py:934-1001``) with JAX gather semantics.

    The layout axes of ``arr`` are flattened and gathered, and entries whose ``gather_mask`` is
    false are multiplied by zero (boolean and integer arrays keep their dtype). The official model
    runs under ``jit``, where the layout-shape check of ``convert`` is skipped because the input shape
    is traced. So only the number of layout axes is checked here, and indices outside the flattened
    layout are clamped, as a JAX gather clamps them. ``atom_cross_attention.py:279-283`` relies on
    this: it gathers a token-atom array with query indices.
    """
    layout_axes = tuple(i if i >= 0 else i + arr.ndim for i in layout_axes)
    begin, end = layout_axes[0], layout_axes[-1] + 1
    if layout_axes != tuple(range(begin, end)):
        raise ValueError(f"layout_axes must be continuous. Got {layout_axes}.")
    layout_shape = tuple(arr.shape[begin:end])
    if len(layout_shape) != len(gather_info.input_shape):
        raise ValueError(f"layout axes {layout_axes} of an array of shape {tuple(arr.shape)} do not match "
                         f"the gather input shape {gather_info.input_shape}")
    batch_shape, features_shape = tuple(arr.shape[:begin]), tuple(arr.shape[end:])
    size = math.prod(layout_shape)
    flat = arr.reshape(*batch_shape, size, *features_shape)
    idxs = gather_info.gather_idxs.to(arr.device)
    idxs = torch.where(idxs < 0, idxs + size, idxs).clamp(0, size - 1)
    out = flat.index_select(begin, idxs.reshape(-1)).reshape(*batch_shape, *idxs.shape, *features_shape)
    mask = gather_info.gather_mask.to(arr.device)
    mask = mask.reshape((1,) * len(batch_shape) + tuple(mask.shape) + (1,) * len(features_shape))
    return out * mask


def convert_rowwise(gather_info: GatherInfo, fn, band_rows: int | None):
    """``convert(gather_info, whole, layout_axes=(0, 1))`` of the ``whole`` that ``fn(rows)`` builds one slice of
    rows at a time, in bands of ``band_rows`` rows.

    ``fn(rows)`` returns the rows ``rows`` of ``whole``, ``[rows.stop - rows.start, cols, ...]``, each row on its
    own, and the result lives on their device. The gather's input shape ``(n, cols)`` gives the layout axes. Only
    one band of ``fn``'s output exists at a time: each band's gathered entries are copied out before the next band
    is built (:func:`~src.ops.bands.rowwise_gather`). The indices are wrapped, clamped and masked as
    :func:`convert` does, so the result equals it bit for bit.
    """
    if len(gather_info.input_shape) != 2:
        raise ValueError(f"the gather input shape {gather_info.input_shape} does not have two layout axes")
    n, cols = (int(size) for size in gather_info.input_shape)
    size = n * cols
    idxs = gather_info.gather_idxs
    idxs = torch.where(idxs < 0, idxs + size, idxs).clamp(0, size - 1)
    out = rowwise_gather(fn, n, cols, idxs, band_rows)
    mask = gather_info.gather_mask.to(out.device)
    mask = mask.reshape(tuple(mask.shape) + (1,) * (out.ndim - mask.ndim))
    return out * mask


def compute_gather_idxs(source_uids, target_uids, *, fill_value: int = 0):
    """``atom_layout.compute_gather_idxs`` (``atom_layout.py:894-931``) on atom identifiers.

    ``source_uids`` and ``target_uids`` are ``(chain_id, res_id, atom_name)`` arrays, each of the
    layout's shape. Every target atom takes the flat index of the source atom with the same
    identifier. When several source slots share an identifier (padding shares ``('', 0, '')``), the
    last one wins, as in the official dictionary. Returns numpy ``(idxs, mask, input_shape)``.
    """
    src_chain, src_res, src_name = (np.asarray(a) for a in source_uids)
    trg_chain, trg_res, trg_name = (np.asarray(a) for a in target_uids)

    def uids(chain, res, name):
        return zip(chain.ravel().tolist(), res.ravel().tolist(), name.ravel().tolist(), strict=True)

    lookup = {uid: idx for idx, uid in enumerate(uids(src_chain, src_res, src_name))}
    idxs, mask = [], []
    for uid in uids(trg_chain, trg_res, trg_name):
        found = lookup.get(uid)
        idxs.append(fill_value if found is None else found)
        mask.append(found is not None)
    shape = trg_name.shape
    return (np.array(idxs, dtype=np.int64).reshape(shape), np.array(mask, dtype=bool).reshape(shape),
            tuple(src_name.shape))


def padded_num_atoms(num_tokens: int, average_num_atoms_per_token: int = 24,
                     queries_subset_size: int = 32) -> int:
    """The flat atom padding of ``pipeline/pipeline.py:280-285``: tokens x 24, up to a multiple of 32."""
    num_atoms = num_tokens * average_num_atoms_per_token
    return int(math.ceil(num_atoms / queries_subset_size) * queries_subset_size)


def _pad(arr, shape, value):
    arr = np.asarray(arr, dtype=object if value == "" else np.int64)
    widths = [(0, new - old) for old, new in zip(arr.shape, shape, strict=True)]
    if any(w < 0 for _, w in widths):
        raise ValueError(f"can not pad {arr.shape} to the smaller shape {shape}")
    return np.pad(arr, widths, constant_values=value)


@dataclass(frozen=True)
class AtomCrossAtt:
    """``features.AtomCrossAtt`` (``features.py:1909-2050``): the gathers of the atom modules."""

    token_atoms_to_queries: GatherInfo  # (num_subsets, 32) from (num_tokens, 24)
    tokens_to_queries: GatherInfo  # (num_subsets, 32) from (num_tokens,)
    tokens_to_keys: GatherInfo  # (num_subsets, 128) from (num_tokens,)
    queries_to_keys: GatherInfo  # (num_subsets, 128) from (num_subsets, 32)
    queries_to_token_atoms: GatherInfo  # (num_tokens, 24) from (num_subsets, 32)

    @classmethod
    def from_batch(cls, batch: Mapping) -> AtomCrossAtt:
        return cls(**{name: GatherInfo.from_batch(batch, name) for name in cls.__dataclass_fields__})

    def as_batch(self) -> dict[str, torch.Tensor]:
        out = {}
        for name in self.__dataclass_fields__:
            info = getattr(self, name)
            out[f"{name}:gather_idxs"] = info.gather_idxs
            out[f"{name}:gather_mask"] = info.gather_mask
            out[f"{name}:input_shape"] = torch.tensor(info.input_shape, dtype=torch.int64)
        return out

    def to(self, device) -> AtomCrossAtt:
        return AtomCrossAtt(**{name: getattr(self, name).to(device) for name in self.__dataclass_fields__})


def atom_cross_att_gathers(chain_id, res_id, atom_name, *, num_tokens: int, num_atoms: int,
                           queries_subset_size: int = 32, keys_subset_size: int = 128) -> AtomCrossAtt:
    """``AtomCrossAtt.compute_features`` (``features.py:1919-2017``).

    ``chain_id``, ``res_id`` and ``atom_name`` describe the token-atom layout of the real tokens,
    ``(num_real_tokens, max_atoms_per_token)``, as ``features.tokenizer`` builds it: an empty atom
    name marks an empty slot. ``num_tokens`` is the padded token count and ``num_atoms`` the padded
    flat atom count (:func:`padded_num_atoms`). The flat atoms are split into subsets of 32 queries.
    Each subset reads 128 keys centred on it, shifted to stay inside the real atoms. The shift uses
    the real atom count, so padded subsets read keys from the last real atoms.
    """
    shape = (num_tokens, np.asarray(atom_name).shape[1])
    tok_chain, tok_res = _pad(chain_id, shape, ""), _pad(res_id, shape, 0)
    tok_name = _pad(atom_name, shape, "")
    token_atoms_mask = tok_name.astype(bool)
    flat = [a[token_atoms_mask] for a in (tok_chain, tok_res, tok_name)]
    real_atoms = flat[0].shape[0]
    flat = [_pad(flat[0], (num_atoms,), ""), _pad(flat[1], (num_atoms,), 0), _pad(flat[2], (num_atoms,), "")]

    num_subsets = num_atoms // queries_subset_size
    queries = [a.reshape(num_subsets, queries_subset_size) for a in flat]
    centers = np.arange(queries_subset_size / 2, num_atoms, queries_subset_size)
    window = np.arange(-keys_subset_size / 2, keys_subset_size / 2)
    key_gathers = (centers[:, None] + window[None, :]).astype(int)
    for row in range(key_gathers.shape[0]):
        if key_gathers[row, 0] < 0:
            key_gathers[row, :] -= key_gathers[row, 0]
        elif key_gathers[row, -1] > real_atoms - 1:
            key_gathers[row, :] -= key_gathers[row, -1] - (real_atoms - 1)
    keys = [a[key_gathers] for a in flat]  # numpy indexing, so a negative index wraps as in the official code

    token_atoms = (tok_chain, tok_res, tok_name)
    t2q = compute_gather_idxs(token_atoms, queries)
    t2k = compute_gather_idxs(token_atoms, keys)
    q2k = compute_gather_idxs(queries, keys)
    q2t = compute_gather_idxs(queries, token_atoms)

    token_idxs = np.broadcast_to(np.arange(num_tokens, dtype=np.int64)[:, None], shape)

    def tokens_to(gather):
        idxs, mask, _ = gather
        return GatherInfo.from_numpy(token_idxs.ravel()[idxs] * mask, token_atoms_mask.ravel()[idxs] & mask,
                                     (num_tokens,))

    return AtomCrossAtt(
        token_atoms_to_queries=GatherInfo.from_numpy(*t2q),
        tokens_to_queries=tokens_to(t2q),
        tokens_to_keys=tokens_to(t2k),
        queries_to_keys=GatherInfo.from_numpy(*q2k),
        queries_to_token_atoms=GatherInfo.from_numpy(*q2t),
    )


def pack_atom_gathers(gathers: AtomCrossAtt, token_atoms_mask: torch.Tensor, *,
                      queries_subset_size: int = 32) -> AtomCrossAtt:
    """``gathers`` cut to the subsets that hold real atoms: the packed flat atom list.

    The official flat list puts the real atoms first, and each window of keys shifts by the real atom count to stay
    inside them (:func:`atom_cross_att_gathers`). So with ``A`` real atoms, ``A`` of :data:`MIN_PACKED_ATOMS` or more,
    no real query reads a slot past ``A``, and every subset after the first ``ceil(A / 32)`` holds padding slots only.
    The cut keeps those first subsets of the four gathers with a subset axis, and sets the input shape of the two
    gathers that read the queries. It masks each entry of ``queries_to_token_atoms`` at a slot without a real atom:
    in an official batch, the slots of padding tokens read the last padding slot, which the cut can drop. Every other
    entry equals :func:`atom_cross_att_gathers` at ``32 * ceil(A / 32)`` flat atoms. The arithmetic of the atom modules
    is unchanged: each shape follows the gathers. ``token_atoms_mask`` is the batch's ``pred_dense_atom_mask``.

    Raises ValueError for fewer than :data:`MIN_PACKED_ATOMS` real atoms, whose windows hold padding slots, and when
    the real atoms do not form the head of the flat list or a kept window reads past them.
    """
    real = token_atoms_mask.to(torch.bool)
    num_atoms = int(real.sum())
    if num_atoms < MIN_PACKED_ATOMS:
        raise ValueError(f"the packed atom layout needs {MIN_PACKED_ATOMS} real atoms or more, one window of keys, "
                         f"and the batch holds {num_atoms}: run the padded layout")
    t2q, q2k, q2t = gathers.token_atoms_to_queries, gathers.queries_to_keys, gathers.queries_to_token_atoms
    subsets = -(-num_atoms // queries_subset_size)
    queries_real = convert(t2q, real.to(t2q.gather_idxs.device), layout_axes=(-2, -1)).reshape(-1)
    head = torch.arange(queries_real.numel(), device=queries_real.device) < num_atoms
    if not torch.equal(queries_real, head):
        raise ValueError(f"the {num_atoms} real atoms do not form the head of the flat atom list of "
                         f"{queries_real.numel()} slots, so its cut would drop real atoms")
    windows, inside = q2k.gather_idxs[:subsets], q2k.gather_mask[:subsets]
    real = real.to(q2t.gather_idxs.device)
    if not (bool(inside.all()) and int(windows.min()) >= 0 and int(windows.max()) < num_atoms
            and int(q2t.gather_idxs[real].max()) < num_atoms):
        raise ValueError(f"a window of keys or a real atom of the {subsets} kept subsets reads past the "
                         f"{num_atoms} real atoms, so its cut would change a real output")

    def cut(info):
        return GatherInfo(info.gather_idxs[:subsets], info.gather_mask[:subsets], info.input_shape)

    queries = (subsets, queries_subset_size)
    return AtomCrossAtt(
        token_atoms_to_queries=cut(t2q),
        tokens_to_queries=cut(gathers.tokens_to_queries),
        tokens_to_keys=cut(gathers.tokens_to_keys),
        queries_to_keys=GatherInfo(windows, inside, queries),
        queries_to_token_atoms=GatherInfo(torch.where(real, q2t.gather_idxs, 0), q2t.gather_mask & real, queries),
    )


# ------------------------------------------------------------------ token features


@torch.no_grad()
def create_target_feat(batch: Mapping, append_per_atom_features: bool = False) -> torch.Tensor:
    """``featurization.create_target_feat`` (``featurization.py:145-174``).

    The residue type one-hot (31), the MSA profile (31) and the mean deletion (1). With
    ``append_per_atom_features``, the masked mean element one-hot (128), the flattened reference
    positions (72) and the reference mask (24) follow. The model calls it without them
    (``model.py:162-165``).
    """
    feats = [
        one_hot(batch["aatype"], POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP),
        batch["profile"].to(torch.float32),
        batch["deletion_mean"].to(torch.float32)[..., None],
    ]
    if append_per_atom_features:
        ref_mask = batch["ref_mask"]
        element = one_hot(batch["ref_element"], NUM_ELEMENTS)
        feats.append(mask_mean(ref_mask[..., None], element, axis=-2, eps=ELEMENT_MEAN_EPS))
        pos = batch["ref_pos"].to(torch.float32)
        feats.append(pos.reshape(pos.shape[0], -1))
        feats.append(ref_mask.to(torch.float32))
    return torch.cat(feats, dim=-1)


@torch.no_grad()
def create_relative_encoding(batch: Mapping, max_relative_idx: int = 32, max_relative_chain: int = 2, *,
                             rows: slice | None = None):
    """``featurization.create_relative_encoding`` (``featurization.py:177-257``), 139 channels.

    One-hot residue offset within a chain (66), one-hot token offset within a residue (66), same
    entity (1), and one-hot chain offset within an entity (6). Each one-hot keeps its last class for
    "not comparable". ``rows`` builds only those rows of the ``[N, N, 139]`` encoding.
    """
    rows = slice(None) if rows is None else rows
    token_index, residue_index = batch["token_index"], batch["residue_index"]
    asym_id, entity_id, sym_id = batch["asym_id"], batch["entity_id"], batch["sym_id"]
    asym_same = asym_id[rows, None] == asym_id[None, :]
    far = 2 * max_relative_idx + 1

    offset = residue_index[rows, None] - residue_index[None, :]
    clipped = torch.clamp(offset + max_relative_idx, 0, 2 * max_relative_idx)
    rel_pos = one_hot(torch.where(asym_same, clipped, torch.full_like(clipped, far)),
                      2 * max_relative_idx + 2)

    token_offset = token_index[rows, None] - token_index[None, :]
    clipped_token = torch.clamp(token_offset + max_relative_idx, 0, 2 * max_relative_idx)
    residue_same = asym_same & (residue_index[rows, None] == residue_index[None, :])
    rel_token = one_hot(torch.where(residue_same, clipped_token, torch.full_like(clipped_token, far)),
                        2 * max_relative_idx + 2)

    entity_same = entity_id[rows, None] == entity_id[None, :]
    rel_sym = sym_id[rows, None] - sym_id[None, :]
    clipped_chain = torch.clamp(rel_sym + max_relative_chain, 0, 2 * max_relative_chain)
    far_chain = torch.full_like(clipped_chain, 2 * max_relative_chain + 1)
    final_chain = torch.where(entity_same, clipped_chain, far_chain)
    rel_chain = one_hot(final_chain, 2 * max_relative_chain + 2)
    return torch.cat([rel_pos, rel_token, entity_same.to(rel_pos.dtype)[..., None], rel_chain], dim=-1)


@torch.no_grad()
def contact_matrix(batch: Mapping, num_tokens: int | None = None) -> torch.Tensor:
    """The bond contact matrix of ``Evoformer._embed_bonds`` (``evoformer.py:136-172``).

    Each bond sets ``[i, j]`` to 1 for its token pair ``(i, j)``, in that direction only. A bond with
    a masked end becomes ``(0, 0)``. Then ``[0, 0]`` is forced to 0, so padding sets nothing. It
    also clears a genuine bond of token 0 with itself, which cannot occur.
    """
    num_tokens = batch["token_index"].shape[0] if num_tokens is None else num_tokens
    idxs = []
    for prefix in ("tokens_to_polymer_ligand_bonds", "tokens_to_ligand_ligand_bonds"):
        gather = batch[f"{prefix}:gather_idxs"].to(torch.int64)
        valid = batch[f"{prefix}:gather_mask"].to(torch.int64).prod(dim=1)[:, None]
        idxs.append(gather * valid)
    idxs = torch.cat(idxs)
    contact = torch.zeros(num_tokens, num_tokens, device=idxs.device)
    contact[idxs[:, 0], idxs[:, 1]] = 1.0
    contact[0, 0] = 0.0
    return contact


# ------------------------------------------------------------------ MSA features


@dataclass(frozen=True)
class MSA:
    """``features.MSA`` (``features.py:412-716``) with the fields the model reads."""

    rows: torch.Tensor  # (num_seq, num_tokens) residue types
    mask: torch.Tensor  # (num_seq, num_tokens) bool
    deletion_matrix: torch.Tensor  # (num_seq, num_tokens) insertion counts
    profile: torch.Tensor | None = None
    deletion_mean: torch.Tensor | None = None

    @classmethod
    def from_batch(cls, batch: Mapping) -> MSA:
        return cls(batch["msa"], batch["msa_mask"], batch["deletion_matrix"], batch.get("profile"),
                   batch.get("deletion_mean"))

    def index_msa_rows(self, indices: torch.Tensor) -> MSA:
        """``MSA.index_msa_rows``, with a JAX gather: an index past the last row reads the last row."""
        if indices.ndim != 1:
            raise ValueError("indices must be one-dimensional")
        num = self.rows.shape[0]
        indices = torch.where(indices < 0, indices + num, indices).clamp(0, num - 1).to(self.rows.device)
        return MSA(self.rows[indices], self.mask[indices], self.deletion_matrix[indices], self.profile,
                   self.deletion_mean)


def shuffle_msa_logits(mask: torch.Tensor) -> torch.Tensor:
    """The sampling logits of ``shuffle_msa`` (``featurization.py:274``): 0 for a row with any
    unmasked position, -1e6 for an empty row."""
    return (mask.to(torch.int64).sum(dim=-1).clamp(0, 1).to(torch.float32) - 1.0) * EMPTY_MSA_ROW_PENALTY


def gumbel_argsort_sample_idx(logits: torch.Tensor, gumbel: torch.Tensor) -> torch.Tensor:
    """``gumbel_argsort_sample_idx`` (``featurization.py:90-117``) with the Gumbel noise given.

    The rows sorted by ``logits + gumbel``, largest first. The official sort is not stable, so rows
    with equal keys may come in another order. Only empty rows, whose keys are near -1e6, can tie.
    """
    return torch.argsort(logits + gumbel, dim=-1, descending=True)


def shuffle_msa(msa: MSA, permutation: torch.Tensor) -> MSA:
    """``shuffle_msa`` (``featurization.py:260-277``) with the sampled row order given.

    The official function draws the order with ``gumbel_argsort_sample_idx`` from a PRNG key. JAX and
    PyTorch random streams differ, so the caller passes the order, or builds it from Gumbel noise with
    :func:`gumbel_argsort_sample_idx` and :func:`shuffle_msa_logits`.
    """
    return msa.index_msa_rows(permutation)


def truncate_msa_batch(msa: MSA, num_msa: int, *, pad_missing: bool = False) -> MSA:
    """``truncate_msa_batch`` (``featurization.py:140-142``): exactly ``num_msa`` rows.

    The official function gathers the rows ``arange(num_msa)`` with ``MSA.index_msa_rows``
    (``features.py:676-686``). A JAX gather clamps an index past the end, so an MSA with fewer rows
    repeats its last row, mask and deletions included. Official AF3 at JAX 0.10.2 does this both
    op by op and compiled. This is the default here.

    The official pipeline pads the MSA to ``msa_crop_size`` rows (16384, ``pipeline.py:146``) with
    empty rows: residue 0, no deletions, masked out, int8 (``features.py:660-669``). On such a batch
    no index is past the end. ``pad_missing=True`` is for a caller that has removed that padding. It
    appends the same empty rows in place of the missing rows, which gives the official result for
    the MSA as the pipeline pads it. Every field keeps its dtype.
    """
    num_rows = msa.rows.shape[0]
    if num_rows >= num_msa:
        return MSA(msa.rows[:num_msa], msa.mask[:num_msa], msa.deletion_matrix[:num_msa], msa.profile,
                   msa.deletion_mean)
    if pad_missing:
        def pad(x):
            return torch.cat([x, x.new_zeros(num_msa - num_rows, *x.shape[1:])])

        return MSA(pad(msa.rows), pad(msa.mask), pad(msa.deletion_matrix), msa.profile, msa.deletion_mean)
    if num_rows == 0:
        raise ValueError("an MSA without rows has no last row to repeat. Pass pad_missing=True.")
    return msa.index_msa_rows(torch.arange(num_msa, device=msa.rows.device))


@torch.no_grad()
def create_msa_feat(msa: MSA) -> torch.Tensor:
    """``create_msa_feat`` (``featurization.py:120-137``), 34 channels.

    The residue one-hot with one extra class (32), whether a deletion precedes the position (1), and
    ``arctan(deletions / 3) * 2 / pi`` (1).
    """
    deletions = msa.deletion_matrix.to(torch.float32)
    has_deletion = torch.clamp(deletions, 0.0, 1.0)[..., None]
    deletion_value = (torch.atan(deletions / DELETION_SCALE) * (2.0 / math.pi))[..., None]
    msa_1hot = one_hot(msa.rows, POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP + 1)
    return torch.cat([msa_1hot, has_deletion, deletion_value], dim=-1)


# ------------------------------------------------------------------ embeddings of these features


@torch.no_grad()
def embed_relative_encoding(p: ParamScope, batch: Mapping, pair: torch.Tensor, *, max_relative_idx: int = 32,
                            max_relative_chain: int = 2, band_rows: int | None = None) -> torch.Tensor:
    """``Evoformer._relative_encoding`` (``evoformer.py:86-100``). ``p`` is ``diffuser/evoformer``.

    ``band_rows`` builds the 139-channel encoding one band of rows at a time and adds each band's
    projection into ``pair`` in place, with the same rounding.
    """
    weights = p.get("~_relative_encoding/position_activations", "weights")
    if band_rows is None:
        rel_feat = create_relative_encoding(batch, max_relative_idx, max_relative_chain).to(pair.dtype)
        return pair + linear(rel_feat, weights)
    for r0 in range(0, pair.shape[0], band_rows):
        rows = slice(r0, r0 + band_rows)
        rel_feat = create_relative_encoding(batch, max_relative_idx, max_relative_chain, rows=rows).to(pair.dtype)
        pair[rows] += linear(rel_feat, weights)
    return pair


@torch.no_grad()
def embed_bonds(p: ParamScope, batch: Mapping, pair: torch.Tensor, *, band_rows: int | None = None) -> torch.Tensor:
    """``Evoformer._embed_bonds`` (``evoformer.py:129-177``). ``p`` is ``diffuser/evoformer``.

    ``band_rows`` adds the projection into ``pair`` in place, one band of rows at a time. The
    projection has one input channel, so each value is one product, rounded the same in any band.
    """
    contact = contact_matrix(batch, pair.shape[0]).to(pair.device, pair.dtype)
    weights = p.get("bond_embedding", "weights")
    if band_rows is None:
        return pair + linear(contact[:, :, None], weights)
    for r0 in range(0, pair.shape[0], band_rows):
        rows = slice(r0, r0 + band_rows)
        pair[rows] += linear(contact[rows, :, None], weights)
    return pair


def check_permutation(permutation: torch.Tensor, num_rows: int) -> None:
    """Raise unless ``permutation`` holds every row index of an MSA of ``num_rows`` rows exactly once."""
    if permutation.ndim != 1 or permutation.shape[0] != num_rows:
        raise ValueError(f"the permutation {tuple(permutation.shape)} must order the {num_rows} rows of the MSA")
    if permutation.is_floating_point() or permutation.is_complex() or permutation.dtype == torch.bool:
        raise TypeError(f"the permutation must hold integer row indices, got {permutation.dtype}")
    rows = torch.arange(num_rows, device=permutation.device)
    if not torch.equal(torch.sort(permutation.to(torch.int64)).values, rows):
        raise ValueError(f"the permutation must hold each row index in [0, {num_rows}) exactly once")


@torch.no_grad()
def embed_msa(p: ParamScope, msa: MSA, target_feat: torch.Tensor, *, permutation: torch.Tensor,
              num_msa: int = 1024, pad_missing: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """The MSA inputs of ``Evoformer._embed_process_msa`` (``evoformer.py:218-230``).

    Shuffle with the given ``permutation``, keep ``num_msa`` rows, and embed the 34 MSA feature
    channels plus the projected target features. Returns the MSA activations
    ``(num_msa, num_tokens, 64)`` and the MSA mask. ``p`` is ``diffuser/evoformer``.

    ``permutation`` is the order of all the rows of ``msa``, as ``shuffle_msa`` draws it
    (``featurization.py:260-277``), and anything else raises. The shuffle and the truncation gather
    only the first ``num_msa`` rows of the order, which gives the same rows as shuffling all rows
    first. With fewer rows than ``num_msa``, the last shuffled row repeats, as in official AF3.
    ``pad_missing`` goes to :func:`truncate_msa_batch`. Official AF3 casts the MSA features to the
    pair dtype (``evoformer.py:221``). Here that is the dtype of ``target_feat``, the same in both
    policies.
    """
    permutation = torch.as_tensor(permutation)
    check_permutation(permutation, msa.rows.shape[0])
    dtype = target_feat.dtype
    msa = truncate_msa_batch(msa.index_msa_rows(permutation[:num_msa]), num_msa, pad_missing=pad_missing)
    msa_feat = create_msa_feat(msa).to(dtype)
    act = linear(msa_feat, p.get("msa_activations", "weights"))
    act = act + linear(target_feat, p.get("extra_msa_target_feat", "weights"))[None]
    return act, msa.mask.to(dtype)
