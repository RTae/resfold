"""The OpenFold3 output heads (upstream OpenFold3, Apache 2.0): the distogram head and the confidence heads after the
4-block confidence pairformer (``benchmarks-models/openfold3/openfold3/core/model/heads/head_modules.py:40-263`` and
``prediction_heads.py:29-697``).

The confidence pairformer runs once per sample, on the shared stacks with the trunk's conventions. Its single mask
is a release field (``config.OpenFold3Release.confidence_single_mask``): the token mask in v0.5.0
(``head_modules.py:179-206``), the representative-atom mask in 0.4.3. Native also multiplies the single transition by
that mask. The shared stack adds the whole update, so ``check_supported`` raises ``NotImplementedError`` for a real
token without its representative atom in 0.4.3, such as an unknown nucleotide. ``model.fold`` calls it before any
compute.

Every matrix product over the pair grid runs in bands of ``policy.band_rows`` rows (``bands``). A symmetric output
adds the transpose of the whole banded projection, so no product reads a band of columns. The trunk pair may be in
host memory (a ``HostGrid``, the offload's ``confidence`` phase): the heads then read it in bands, and the distogram
goes to host memory. In the offload's ``trunk`` phase each sample's confidence pairformer runs on a grid in host
memory too (``src/stacks/host.py``), and its PAE and PDE logits go to host memory band by band.
"""

from __future__ import annotations

import torch

from src.models.openfold3 import bind, offload
from src.models.openfold3.atom_attention import MAX_ATOMS_PER_TOKEN, _linear, layer_norm
from src.models.openfold3.bands import banded
from src.models.openfold3.offload import PairRows
from src.models.openfold3.trunk import FLOAT32_POLICY, trunk_conventions
from src.models.openfold3.weights import OpenFold3Params, ParamScope
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid, HostSlabs
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.stacks import gpu, host

__all__ = ["MAX_ATOMS_PER_TOKEN", "check_supported", "confidence_heads", "distogram_logits", "representative_atoms"]

DISTANCE_BINS = (3.25, 50.75, 39)  # min, max and count of the confidence distance bins (model_config.py:421-423)
INF = 1e9

# Representative atoms (benchmarks-models/openfold3/openfold3/core/utils/atomize_utils.py:513-727): the offset of CB, CA, C4 and C2 in
# each of the 32 residue types, and whether the type has that atom, from atom_name_to_index_by_restype
# (benchmarks-models/openfold3/openfold3/core/data/resources/token_atom_constants.py:142-145). Glycine is protein type 7; DA, DG, A, G
# are types 26, 27, 21, 22 and DC, DT, C, U types 28, 29, 23, 24 (resources/residues.py:97-124).
_NONE = [-1] * 11
_OFFSETS = {
    "CB": [4] * 7 + [-1] + [4] * 13 + _NONE,
    "CA": [1] * 21 + _NONE,
    "C4": [-1] * 21 + [21, 22, 16, 16, -1, 20, 21, 15, 15, -1, -1],
    "C2": [-1] * 21 + [19, 19, 13, 13, -1, 18, 18, 12, 12, -1, -1],
}
GLYCINE, PURINES, PYRIMIDINES = 7, (26, 27, 21, 22), (28, 29, 23, 24)


def representative_atoms(batch: dict, x):
    """``get_token_representative_atoms`` (``atomize_utils.py:621-727``): ``(rep_x [..., N, 3], rep_mask [N])``."""
    index, rep_mask = _representative_index(batch)
    return x[..., index, :], rep_mask.to(x.dtype)


def check_supported(release, batch: dict) -> None:
    """Refuse a batch that the confidence heads of ``release`` cannot fold as native does: in 0.4.3, a real token
    without its representative atom, such as an unknown nucleotide. Native multiplies the confidence single transition
    by the representative-atom mask (``head_modules.py:181-206`` of 0.4.3); the shared stack adds the whole update, so
    such a token would differ from native without an error. It reads the batch only, so ``fold`` calls it first."""
    if release.confidence_single_mask != "representative_atom":
        return
    token_mask = batch["token_mask"].float()
    if bool(((token_mask > 0) & (_representative_index(batch)[1] == 0)).any()):
        raise NotImplementedError("a real token without its representative atom: the shared pairformer stack has "
                                  "no single-transition update mask")


def _representative_index(batch: dict):
    """The atom index of each token's representative atom and its mask ``[N]``, from the batch alone."""
    restype = batch["restype"].float()
    device = restype.device

    def offset(name):
        table = torch.tensor(_OFFSETS[name], dtype=torch.float32, device=device)
        mask = (table >= 0).float()
        return (restype @ table).long(), (restype @ mask).long()

    atomized = batch["is_atomized"].long()
    protein = batch["is_protein"].long() * (1 - atomized)
    glycine = protein * restype[:, GLYCINE].long()
    purine = batch["is_dna"].long() * (1 - atomized) * restype[:, list(PURINES[:2])].sum(-1).long() + \
        batch["is_rna"].long() * (1 - atomized) * restype[:, list(PURINES[2:])].sum(-1).long()
    pyrimidine = batch["is_dna"].long() * (1 - atomized) * restype[:, list(PYRIMIDINES[:2])].sum(-1).long() + \
        batch["is_rna"].long() * (1 - atomized) * restype[:, list(PYRIMIDINES[2:])].sum(-1).long()
    start = batch["start_atom_index"].long()
    (cb, cb_m), (ca, ca_m), (c4, c4_m), (c2, c2_m) = (offset(n) for n in ("CB", "CA", "C4", "C2"))
    index = ((start + cb) * protein * (1 - glycine) + (start + ca) * glycine + (start + c4) * purine
             + (start + c2) * pyrimidine + start * atomized)
    token_atom_mask = cb_m * protein * (1 - glycine) + ca_m * glycine + c4_m * purine + c2_m * pyrimidine + atomized
    rep_mask = batch["atom_mask"][index].float() * batch["token_mask"].float() * token_atom_mask.float()
    return index, rep_mask


def distogram_logits(params: OpenFold3Params, z, band_rows: int | None = None, *, device=None):
    """``DistogramHead`` (``prediction_heads.py:649-697``): symmetric logits ``[N, N, 64]``, the product in bands of
    ``band_rows`` rows. A pair ``z`` in a ``HostGrid`` is read in bands on ``device``. Each band of logits then goes
    to host memory, and the symmetric sum adds there: one float32 addition per value, as on the device."""
    p = params.scope("aux_heads.distogram")
    if not isinstance(z, HostGrid):
        logits = banded(lambda rows: _linear(z[rows], p, "linear"), z.shape[0], band_rows)
        return logits + logits.transpose(0, 1)
    with PairRows(z, band_rows, device) as z_rows:
        logits = banded(lambda rows: _linear(z_rows(rows), p, "linear").cpu(), z.n, band_rows,
                        empty=offload.host_empty)
    return _symmetric_on_host(logits)


def _symmetric_on_host(logits):
    """``logits + logits.transpose(0, 1)`` of host logits, into a new tensor in host memory."""
    return torch.add(logits, logits.transpose(0, 1), out=offload.host_empty(logits.shape, logits.dtype))


def _pair_head(z, p: ParamScope, band_rows: int | None):
    """``linear(layer_norm(z))`` of a PAE or PDE head (``prediction_heads.py``), in bands of ``band_rows`` rows."""
    return banded(lambda rows: _linear(layer_norm(z[rows], p, "layer_norm"), p, "linear"), z.shape[0], band_rows)


def _pair_head_to_host(stream: PairStream, p: ParamScope, band_rows: int | None):
    """:func:`_pair_head` of the pair grid of ``stream``, each band read on the stream's device and its logits moved
    to host memory."""
    with PairRows(stream.grid, band_rows, stream.device) as z_rows:
        return banded(lambda rows: _linear(layer_norm(z_rows(rows).float(), p, "layer_norm"), p, "linear").cpu(),
                      stream.n, band_rows, empty=offload.host_empty)


def _per_atom(logits, num_atoms, channels: int):
    """``max_atom_per_token_masked_select`` (``atomize_utils.py:456-510``): the first ``num_atoms`` of each token's
    23 slots, ``[..., n_atom, channels]``."""
    n = num_atoms.shape[0]
    logits = logits.reshape(*logits.shape[:-2], n, MAX_ATOMS_PER_TOKEN, channels)
    keep = torch.arange(MAX_ATOMS_PER_TOKEN, device=num_atoms.device)[None, :] < num_atoms[:, None]
    return logits[..., keep, :]


def _distance_rows(e: ParamScope, x, sq, upper, base_rows, dtype):
    """The rows of one sample's pair init in :func:`confidence_heads`: a function of a slice of rows. The distance
    bins of the representative atoms ``x`` ``[N, 3]`` are projected by ``linear_distance`` and added to the rows of
    ``z_base`` that ``base_rows(rows)`` gives."""

    def rows_of(rows: slice):
        d = ((x[rows, None, :] - x[None, :, :]) ** 2).sum(-1, keepdim=True)
        return _linear(((d > sq) * (d < upper)).to(dtype), e, "linear_distance").add_(base_rows(rows))

    return rows_of


# The [S, N, N, 64] logits, which confidence_heads gathers in host memory one sample at a time.
HOST_KEYS = ("pae_logits", "pde_logits")


def _to_host_row(host: dict, key: str, logits, sample: int, samples: int) -> None:
    """Copy one sample's ``[N, N, 64]`` logits into row ``sample`` of ``host[key]``, a ``[samples, N, N, 64]`` tensor
    in pageable host memory, as ``src/runtime/memory.py`` keeps an offloaded pair. The copy keeps every byte."""
    if key not in host:
        host[key] = offload.host_empty((samples, *logits.shape), logits.dtype)
    host[key][sample].copy_(logits)


def confidence_heads(params: OpenFold3Params, batch: dict, s_input, s_trunk, z_trunk, x_pred, *,
                     policy: FastPolicy = FLOAT32_POLICY, probe=None, stream_pairformer: bool = False,
                     chained: bool = False, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
                     trimul_tiles: bool = False) -> dict:
    """``AuxiliaryHeadsAllAtom.forward`` (``head_modules.py:92-263``) for the samples ``x_pred`` ``[S, n_atom, 3]``.

    Returns the native output names, each sample on the first axis except the distogram. ``probe(stage, sample)``,
    when given, is called after the ``"init"``, ``"pairformer"`` and ``"heads"`` of each sample, and
    ``probe("gather", None)`` after the outputs are joined, for a memory probe.

    The PAE and PDE logits of ``HOST_KEYS`` come back in host memory. Each sample's logits move there after their last
    use on the device, so the device never holds those of more than one sample. Native keeps them on the device
    (``head_modules.py:92-263``). Every other output stays on the device, except the distogram of a trunk pair in a
    ``HostGrid``. Each sample then builds its pair init from the grid's bands, so no whole ``z_base`` stays on the
    device. ``stream_pairformer`` (the offload's ``trunk`` phase, a trunk pair in a ``HostGrid``) writes each sample's
    pair init into a second ``HostGrid`` and runs the confidence pairformer on it, ``chained`` as the streamed stacks
    chain their round trips. The values are those of the pairformer on the device. That grid loads ``prefetch_depth``
    bands ahead (:class:`~src.runtime.pair_stream.PairStream`).
    """
    if stream_pairformer and not isinstance(z_trunk, HostGrid):
        raise ValueError("stream_pairformer runs the confidence pairformer on a trunk pair in a HostGrid")
    mark = probe or (lambda stage, sample: None)
    band_rows = policy.band_rows
    p = params.scope("aux_heads")
    e = p.child("pairformer_embedding")
    conventions = trunk_conventions(params.release)
    token_mask = batch["token_mask"].float()
    pair_mask = token_mask[:, None] * token_mask[None, :]
    check_supported(params.release, batch)  # fold calls it before any compute; this covers a direct call
    rep_x, rep_mask = representative_atoms(batch, x_pred.to(s_trunk.dtype))
    single_mask = token_mask if params.release.confidence_single_mask == "token" else rep_mask
    stack = e.child("pairformer_stack")
    blocks = [bind.pairformer_block(stack.child(f"blocks.{k}")) for k in range(stack.count("blocks"))]
    lo, hi, count = DISTANCE_BINS
    device, dtype = s_trunk.device, z_trunk.dtype
    sq = torch.linspace(lo, hi, count, device=device, dtype=dtype) ** 2
    upper = torch.cat([sq[1:], sq.new_tensor([INF])])
    # Each pair-init term adds in place into the first sum or into the distance term, a new pair. The sums are the
    # same elementwise float32 additions, without a second [N, N, Cz] buffer at each add.
    z_i, z_j = _linear(s_input, e, "linear_i")[:, None, :], _linear(s_input, e, "linear_j")[None, :, :]
    z_base = None if isinstance(z_trunk, HostGrid) else (z_trunk + z_i).add_(z_j)
    num_atoms = batch["num_atoms_per_token"].long()
    out = {"distogram_logits": distogram_logits(params, z_trunk, band_rows, device=device)}
    per_sample = {key: [] for key in ("plddt_logits", "experimentally_resolved_logits")}
    samples, host_out = x_pred.shape[0], {}
    n = s_trunk.shape[0]
    grid = None
    slabs = None
    try:
        if stream_pairformer:
            grid = HostGrid(n, z_trunk.channels, policy.dtype, pin=device.type == "cuda")
            if trimul_tiles and policy.backend in ("triton", "cute"):
                slabs = HostSlabs(n, z_trunk.channels, policy.dtype, pin=device.type == "cuda")
        for sample in range(samples):
            with PairRows(z_trunk, band_rows, device) as z_rows:
                base_rows = (lambda rows: z_base[rows]) if z_base is not None else (
                    lambda rows: (z_rows(rows) + z_i[rows]).add_(z_j))
                init = _distance_rows(e, rep_x[sample], sq, upper, base_rows, dtype)
                if grid is None:
                    z = banded(init, n, band_rows)
                else:
                    stream = PairStream(grid, device, band_rows, prefetch_depth=prefetch_depth, slabs=slabs)
                    for start, stop, band in stream.write():
                        band.copy_(init(slice(start, stop)))
                del init, base_rows
            mark("init", sample)
            if grid is None:
                # The pair in the stack's dtype, which the stack updates in place, so no float32 pair stays beside its
                # working copy in a BF16 stack, as in the trunk (trunk.py:202). In float32 it is the same tensor.
                z = z.to(policy.dtype).contiguous()
                z, s = gpu.pairformer_stack(blocks, z, s_trunk, pair_mask, single_mask, policy=policy,
                                            conventions=conventions, inplace=True)
                s, z = s.to(s_trunk.dtype), z.to(dtype)
            else:
                _, s = host.pairformer_stack(blocks, stream, s_trunk, pair_mask, single_mask, policy=policy,
                                             conventions=conventions, chained=chained)
                s = s.to(s_trunk.dtype)
            mark("pairformer", sample)
            plddt = _linear(layer_norm(s, p.child("plddt"), "layer_norm"), p.child("plddt"), "linear")
            resolved = _linear(layer_norm(s, p.child("experimentally_resolved"), "layer_norm"),
                               p.child("experimentally_resolved"), "linear")
            per_sample["plddt_logits"].append(_per_atom(plddt, num_atoms, plddt.shape[-1] // MAX_ATOMS_PER_TOKEN))
            per_sample["experimentally_resolved_logits"].append(
                _per_atom(resolved, num_atoms, resolved.shape[-1] // MAX_ATOMS_PER_TOKEN))
            if grid is None:
                pde = _pair_head(z, p.child("pde"), band_rows)
                _to_host_row(host_out, "pde_logits", pde + pde.transpose(0, 1), sample, samples)
                del pde  # before the PAE head's layer norm of the pair
                _to_host_row(host_out, "pae_logits", _pair_head(z, p.child("pae"), band_rows), sample, samples)
                del z
            else:
                # The same float32 sum as on the device: each value adds its transpose's value once.
                pde = _symmetric_on_host(_pair_head_to_host(stream, p.child("pde"), band_rows))
                _to_host_row(host_out, "pde_logits", pde, sample, samples)
                del pde
                _to_host_row(host_out, "pae_logits", _pair_head_to_host(stream, p.child("pae"), band_rows), sample,
                             samples)
            del s
            mark("heads", sample)
    finally:
        if slabs is not None:
            slabs.close()
        if grid is not None:
            grid.close()
    out.update({key: torch.stack(values) for key, values in per_sample.items()})
    out.update({key: host_out[key] for key in HOST_KEYS})
    mark("gather", None)
    return out
