"""Template embedding of official AlphaFold 3.

Ports of ``alphafold3/model/network/template_modules.py:36-360`` at revision c0f97ed (Apache 2.0),
with the helpers it calls: ``scoring.pseudo_beta_fn`` (``model/scoring/scoring.py:30-77``) and the
frame algebra of ``jax/geometry`` (``Rot3Array.from_two_vectors``, ``Rigid3Array.inverse``,
``Vec3Array.normalized`` with ``epsilon=1e-6``).

Templates arrive as ``features.Templates`` holds them (``model/features.py:719-727``): ``aatype``
``[T, N]`` int, ``atom_positions`` ``[T, N, 24, 3]`` and ``atom_mask`` ``[T, N, 24]`` in the dense
24-atom layout. Empty template slots are zero-filled. They still pass through the embedding and
count in the average, as in the official model.

With ``TrunkOps.template_slots`` ``once`` the three loops over the slots embed each run of equal consecutive slots
once (:func:`template_slot_runs`) and add its output once for each slot of the run, in slot order, with the bits of
``each``. An input with no template fills its four slots with zeros, so it embeds one slot in four.

With the whole-run offload the pass's pair waits in page-locked host memory while the template module runs
(:func:`template_embedding_from_host`, step 3 of the bands-with-offload gate). The module reads the pair in
bands of rows and adds its output into each band as the pair comes back, with the values of
:func:`template_embedding`. With the pair in host memory for the whole trunk (step 4), the template
activations live in a host grid too, and the template layers update them there
(:func:`template_embedding_streamed`).
"""

from __future__ import annotations

import torch

from src.kernels.primitives import layer_norm, linear
from src.models.af3.trunk import REFERENCE_TRUNK_OPS, TrunkOps, stack_depth
from src.models.af3.weights import ParamScope
from src.ops.bands import rowwise, rowwise_slices
from src.runtime.host_grid import HostGrid, HostSlabs, lockstep, read_bands
from src.runtime.pair_stream import PairStream

__all__ = [
    "NUM_TEMPLATE_AATYPES", "RESTYPE_BACKBONE_DENSE_ATOM_IDX", "RESTYPE_PSEUDOBETA_INDEX", "TEMPLATE_EMBEDDING_SCOPE",
    "TEMPLATE_OUTPUT_IN_BANDS", "TEMPLATE_SLOT_KEYS", "backbone_frames", "dgram_from_positions", "pseudo_beta",
    "single_template_embedding", "template_channels", "template_embedding", "template_embedding_from_host",
    "template_embedding_streamed", "template_pair_features", "template_slot_runs",
]

TEMPLATE_EMBEDDING_SCOPE = "diffuser/evoformer/template_embedding"
# The 2-layer pair-only pairformer, under the single_template_embedding scope.
TEMPLATE_ITERATION_SUBSCOPE = "__layer_stack_no_per_layer/template_embedding_iteration"

# residue_names.POLYMER_TYPES_NUM_WITH_UNKNOWN_AND_GAP (constants/residue_names.py:419-421).
NUM_TEMPLATE_AATYPES = 31
# The upper edge of the last squared-distance bin of dgram_from_positions (template_modules.py:58-60).
DGRAM_LAST_UPPER_BREAK = 1e8
# The epsilon of the mean over templates: the summed embedding divides by TEMPLATE_COUNT_EPS plus the
# template count (template_modules.py:207).
TEMPLATE_COUNT_EPS = 1e-7
# The batch arrays of a template slot, in the argument order of template_slot_runs.
TEMPLATE_SLOT_KEYS = ("template_aatype", "template_atom_positions", "template_atom_mask")

# protein_data_processing.RESTYPE_PSEUDOBETA_INDEX (model/protein_data_processing.py:85-111):
# the dense atom that stands for C-beta, CA for glycine, C4 or C2 for nucleotides. The values were
# printed from the official module and are checked against it by the reference tests.
RESTYPE_PSEUDOBETA_INDEX = (
    4, 4, 4, 4, 4, 4, 4, 1, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 4, 0, 0, 22, 23, 14, 14, 21, 22, 13, 13, 0,
)

# RESTYPE_RIGIDGROUP_DENSE_ATOM_IDX[:, 0] (model/protein_data_processing.py:38-82): the backbone
# group's three dense atoms (C, CA, N) for proteins and (C1', C3', C4') for nucleotides.
RESTYPE_BACKBONE_DENSE_ATOM_IDX = (
    *((2, 1, 0),) * 20, (0, 0, 0), (0, 0, 0), *((12, 8, 6),) * 8, (0, 0, 0),
)


def _table(values, device):
    return torch.tensor(values, dtype=torch.long, device=device)


def dgram_from_positions(positions, *, min_bin: float = 3.25, max_bin: float = 50.75, num_bins: int = 39,
                         rows: slice | None = None):
    """``dgram_from_positions``, ``template_modules.py:36-73``: one-hot squared-distance bins.

    The default bins are those of ``DistogramFeaturesConfig`` (``template_modules.py:36-43``). Bins compare
    squared distances with squared edges, both strictly. The last bin ends at ``DGRAM_LAST_UPPER_BREAK``.
    Returns float32 ``[..., N, N, num_bins]``, or only the ``rows`` of the first ``N``.
    """
    rows = slice(None) if rows is None else rows
    lower_breaks = torch.linspace(min_bin, max_bin, num_bins, dtype=torch.float32, device=positions.device)
    lower_breaks = lower_breaks.square()
    upper_breaks = torch.cat([lower_breaks[1:], lower_breaks.new_tensor([DGRAM_LAST_UPPER_BREAK])])
    dist2 = (positions[..., rows, None, :] - positions[..., None, :, :]).square().sum(-1, keepdim=True)
    return (dist2 > lower_breaks).to(torch.float32) * (dist2 < upper_breaks).to(torch.float32)


def pseudo_beta(aatype, dense_atom_positions, dense_atom_mask):
    """``scoring.pseudo_beta_fn`` for polymers (``scoring.py:30-77``, ``is_ligand=None``).

    Returns the pseudo-beta positions ``[..., N, 3]`` and their float32 mask ``[..., N]``.
    """
    index = _table(RESTYPE_PSEUDOBETA_INDEX, aatype.device)[aatype.long()]
    positions = torch.gather(dense_atom_positions, -2,
                             index[..., None, None].expand(*index.shape, 1, 3)).squeeze(-2)
    mask = torch.gather(dense_atom_mask, -1, index[..., None]).squeeze(-1).to(torch.float32)
    return positions, mask


def _dot(u, v):
    """``Vec3Array.dot``: ``x*x' + y*y' + z*z'`` in that order."""
    return u[..., 0:1] * v[..., 0:1] + u[..., 1:2] * v[..., 1:2] + u[..., 2:3] * v[..., 2:3]


def _normalized(v, epsilon: float = 1e-6):
    """``Vec3Array.normalized``: divide by the norm clipped from below at ``epsilon``."""
    return v / torch.sqrt(torch.clamp(_dot(v, v), min=epsilon ** 2))


def _apply_inverse_rotation(rotation, point):
    """``Rot3Array.inverse().apply_to_point``: ``R^T p`` summed over rows in the official order."""
    return (rotation[..., 0, :] * point[..., 0:1] + rotation[..., 1, :] * point[..., 1:2]
            + rotation[..., 2, :] * point[..., 2:3])


def backbone_frames(aatype, dense_atom_positions, dense_atom_mask):
    """``make_backbone_rigid``, ``template_modules.py:76-115``, for one template.

    Returns ``rotation`` ``[N, 3, 3]`` whose columns are the frame axes ``e0, e1, e2``, the
    translation ``[N, 3]`` (the CA or C3' atom) and the float32 frame mask ``[N]``.
    ``Rot3Array.from_two_vectors(c - b, a - b)`` puts ``e0`` along ``c - b`` and ``e1`` in the
    plane of ``a - b``.
    """
    index = _table(RESTYPE_BACKBONE_DENSE_ATOM_IDX, aatype.device)[aatype.long()]
    c, b, a = index[..., 0], index[..., 1], index[..., 2]
    rows = torch.arange(aatype.shape[-1], device=aatype.device)
    mask = dense_atom_mask.to(torch.bool)
    frame_mask = (mask[rows, a] & mask[rows, b] & mask[rows, c]).to(torch.float32)
    pa, pb, pc = (dense_atom_positions[rows, i] for i in (a, b, c))
    e0 = _normalized(pc - pb)
    e1 = pa - pb
    e1 = _normalized(e1 - _dot(e1, e0) * e0)
    e2 = torch.linalg.cross(e0, e1, dim=-1)
    rotation = torch.stack([e0, e1, e2], dim=-1)
    return rotation, pb, frame_mask


def _backbone_unit_vectors(rotation, translation, rows=slice(None)):
    """``rigid[:, None].inverse().apply_to_point(points).normalized()``, ``template_modules.py:309-311``.

    Entry ``[i, j]`` is the direction of residue ``j``'s frame origin in residue ``i``'s frame.
    The inverse applies ``R^T`` to the point and adds ``R^T (-t)``, in that order. Both products
    use the same arithmetic, so the diagonal cancels to exactly zero and normalizes to zero. A
    matrix product here would leave rounding noise that ``normalized`` turns into a unit vector.
    """
    rotation, inv_translation = rotation[rows], _apply_inverse_rotation(rotation[rows], -translation[rows])
    local = _apply_inverse_rotation(rotation[:, None], translation[None, :, :]) + inv_translation[:, None, :]
    return _normalized(local)


def template_pair_features(aatype, atom_positions, atom_mask, multichain_mask_2d, dtype=torch.float32, *,
                           rows: slice | None = None):
    """The template features of ``construct_input``, ``template_modules.py:260-324``.

    Returns ``(feature, num_input_dims)`` pairs in the official order: distogram, pseudo-beta
    mask, aatype one-hot by column, aatype one-hot by row, the three unit-vector components and the
    backbone mask. Features broadcast against ``[N, N, ...]``, or against those ``rows`` of it.
    """
    rows = slice(None) if rows is None else rows
    multichain_mask_2d = multichain_mask_2d[rows]
    atom_mask_f = atom_mask.to(atom_positions.dtype)
    positions = atom_positions * atom_mask_f[..., None]
    pb_positions, pb_mask = pseudo_beta(aatype, positions, atom_mask)
    pb_mask_2d = pb_mask[rows, None] * pb_mask[None, :]
    pb_mask_2d = pb_mask_2d * multichain_mask_2d.to(pb_mask_2d.dtype)
    dgram = dgram_from_positions(pb_positions, rows=rows)
    dgram = dgram * pb_mask_2d[..., None]
    features = [(dgram.to(dtype), 1), (pb_mask_2d.to(dtype), 0)]

    one_hot = (aatype.long()[..., None] == torch.arange(NUM_TEMPLATE_AATYPES, device=aatype.device)).to(dtype)
    features.append((one_hot[None, :, :], 1))
    features.append((one_hot[rows, None, :], 1))

    rotation, translation, backbone_mask = backbone_frames(aatype, positions, atom_mask)
    unit_vector = _backbone_unit_vectors(rotation, translation, rows).to(dtype)
    backbone_mask = backbone_mask.to(dtype)
    backbone_mask_2d = backbone_mask[rows, None] * backbone_mask[None, :]
    backbone_mask_2d = backbone_mask_2d * multichain_mask_2d.to(dtype)
    features.extend((unit_vector[..., k] * backbone_mask_2d, 0) for k in range(3))
    features.append((backbone_mask_2d, 0))
    return features


def _embed_rows(p: ParamScope, query_rows, rows, aatype, atom_positions, atom_mask, multichain_mask_2d, dtype):
    """Rows ``rows`` of the template stack's input: the template features of those rows and the query
    embedding's rows ``query_rows`` after ``query_embedding_norm``, each through its
    ``template_pair_embedding_{i}`` Linear, summed in the official order."""
    features = template_pair_features(aatype, atom_positions, atom_mask, multichain_mask_2d, dtype, rows=rows)
    features.append((layer_norm(query_rows, p.get("query_embedding_norm", "scale"),
                                p.get("query_embedding_norm", "offset"), fast_variance=True), 1))
    act = 0
    for i, (x, num_input_dims) in enumerate(features):
        act = act + linear(x, p.get(f"template_pair_embedding_{i}", "weights"), num_input_dims=num_input_dims)
    return act


def template_channels(p: ParamScope) -> int:
    """The channels of the template activations, from the ``template_embedding`` scope ``p``: 64 in AF3."""
    return p.child("single_template_embedding").get("output_layer_norm", "scale").shape[0]


def _output_layer_norm(p: ParamScope, x):
    return layer_norm(x, p.get("output_layer_norm", "scale"), p.get("output_layer_norm", "offset"), fast_variance=True)


@torch.no_grad()
def single_template_embedding(p: ParamScope, query_embedding, aatype, atom_positions, atom_mask,
                              padding_mask_2d, multichain_mask_2d, *, ops: TrunkOps = REFERENCE_TRUNK_OPS):
    """``SingleTemplateEmbedding``, ``template_modules.py:217-360``, for one template.

    ``p`` is the ``single_template_embedding`` scope. The query embedding joins the features after
    ``query_embedding_norm``, the sum of ``template_pair_embedding_{i}`` Linears feeds the 2-layer
    pair-only pairformer, and ``output_layer_norm`` closes it. Returns ``[N, N, 64]``.
    """
    dtype = query_embedding.dtype

    def embed(rows):
        return _embed_rows(p, query_embedding[rows], rows, aatype, atom_positions, atom_mask, multichain_mask_2d,
                           dtype)

    # Every feature and the sum act on each token pair on its own, so ops.band_rows builds them in row
    # bands with the same operations.
    act = rowwise_slices(embed, query_embedding.shape[0], ops.band_rows)

    stack = p.full_scope(TEMPLATE_ITERATION_SUBSCOPE)
    for layer in range(stack_depth(p.params, stack)):
        act = ops.template_iteration(ParamScope(p.params, stack, layer), act, padding_mask_2d)
    return rowwise(lambda x: _output_layer_norm(p, x), act, ops.band_rows)


def template_slot_runs(aatype, atom_positions, atom_mask) -> list[int]:
    """The lengths of the runs of equal consecutive template slots, in slot order: ``[4]`` for four blank slots,
    ``[1, 3]`` for one template before three blank slots, and ``[]`` for no slot.

    Two slots are equal when their ``aatype``, ``atom_positions`` and ``atom_mask`` hold the same bits, so a ``-0.0``
    and a ``0.0`` differ. An aatype of 0 alone marks no blank slot, as a real alanine has it too. The comparison runs
    where the arrays are, tensors or numpy arrays, and one read brings its result to the host.
    """
    arrays = [torch.as_tensor(a) for a in (aatype, atom_positions, atom_mask)]
    num_slots = arrays[0].shape[0]
    if num_slots < 2:
        return [1] * num_slots
    same = None
    for array in arrays:
        bits = array.contiguous().view(torch.uint8) if array.is_floating_point() else array
        equal = (bits[1:] == bits[:-1]).flatten(1).all(dim=1)
        same = equal if same is None else same & equal
    runs = [1]
    for equal in same.tolist():   # the one read from the device
        if equal:
            runs[-1] += 1
        else:
            runs.append(1)
    return runs


def _slots(ops: TrunkOps, aatype, atom_positions, atom_mask):
    """``(slot, count)`` for each slot that a loop over the template slots embeds: every slot with a count of 1 for
    ``ops.template_slots`` ``each``, which reads nothing, or the first slot of each run of equal slots and the run's
    length for ``once``."""
    if ops.template_slots == "each":
        return [(t, 1) for t in range(aatype.shape[0])]
    slots, start = [], 0
    for count in template_slot_runs(aatype, atom_positions, atom_mask):
        slots.append((start, count))
        start += count
    return slots


def _add_slots(target, value, count):
    """Add ``value`` into ``target`` in place once for each of ``count`` equal slots, as each slot's own output adds."""
    for _ in range(count):
        target.add_(value)


@torch.no_grad()
def template_embedding(p: ParamScope, query_embedding, aatype, atom_positions, atom_mask, padding_mask_2d,
                       multichain_mask_2d, *, ops: TrunkOps = REFERENCE_TRUNK_OPS):
    """``TemplateEmbedding``, ``template_modules.py:118-214``.

    ``p`` is the ``template_embedding`` scope. Each template slot is embedded and summed as the
    official ``hk.scan`` does, or each run of equal slots once with ``ops.template_slots`` ``once``.
    The sum is divided by ``1e-7`` plus the number of slots, empty slots included, then passes a
    ReLU and ``output_linear``. Returns ``[N, N, Cz]``.
    ``padding_mask_2d`` is the pair mask and ``multichain_mask_2d`` is
    ``asym_id[:, None] == asym_id[None, :]`` in the activation dtype (``evoformer.py:193-205``).
    """
    num_templates = aatype.shape[0]
    single = p.child("single_template_embedding")
    num_channels = single.get("output_layer_norm", "scale").shape[0]
    summed = query_embedding.new_zeros(*query_embedding.shape[:2], num_channels)
    for t, count in _slots(ops, aatype, atom_positions, atom_mask):
        embedded = single_template_embedding(single, query_embedding, aatype[t], atom_positions[t], atom_mask[t],
                                             padding_mask_2d, multichain_mask_2d, ops=ops)
        for _ in range(count):   # each slot of the run adds its output, in slot order
            summed = summed + embedded
        del embedded
    embedding = summed / (TEMPLATE_COUNT_EPS + num_templates)
    embedding = torch.relu(embedding)
    return linear(embedding, p.get("output_linear", "weights"))


# Whether the module from host memory and the streamed module run output_linear on bands of rows by default.
# A band is a product of another shape, and cuBLAS picks its kernel by shape. Bands of 128 rows kept every bit
# on the H100 in the band tests of test_template_offload.py and test_trunk_offload.py (tests/core/models/af3).
# They lower the trunk's allocated peak but not its reserved memory, so they claim no gain in length.
TEMPLATE_OUTPUT_IN_BANDS = True


@torch.no_grad()
def template_embedding_from_host(p: ParamScope, grid: HostGrid, aatype, atom_positions, atom_mask, padding_mask_2d,
                                 multichain_mask_2d, *, ops: TrunkOps, output_in_bands: bool | None = None):
    """The pair plus :func:`template_embedding`, with the pair in host memory (step 3 of the bands-with-offload
    gate).

    ``grid`` holds the pass's ``[N, N, Cz]`` pair, the query embedding, and it stays in host memory while the
    template module runs on the device of ``padding_mask_2d``. Returns a new pair on that device. Its values
    are those of ``pair + template_embedding(p, pair, ...)`` under the same ``ops``, which must set
    ``band_rows``:

    - Each template slot builds its stack input from bands of the pair's rows read from host memory, in the
      bands and with the operations of :func:`single_template_embedding`.
    - The template layers run ``ops.template_iteration``, which may update the activations in place
      (``fast_trunk.fast_trunk_ops`` with ``offload_whole_template``). Nothing reads them afterwards.
    - Each slot's ``output_layer_norm`` adds into the template sum in place, in the bands of
      :func:`single_template_embedding`. The sum starts from zeros, as in :func:`template_embedding`.
    - With ``output_in_bands``, by default :data:`TEMPLATE_OUTPUT_IN_BANDS` (on), the division, the ReLU and
      ``output_linear`` run on one band of rows at a time, and each band adds into the pair's band on its way
      back from host memory. The banded ``output_linear`` is a matrix product of another shape, so its bits
      rest on the GPU bit tests, which hold for bands of 128 rows on the H100. Without it, the division and
      the ReLU run in place on the sum, ``output_linear`` runs on the whole grid as in
      :func:`template_embedding`, and each band of the pair adds into the product's band on its way back.

    The addition keeps the order of ``pair + template_embedding``. By the tensor shapes in BF16, the module
    ends with 384 bytes per token pair whole on the device either way: the returning pair (256) and the sum
    (128) with ``output_in_bands``, or the sum and the product (128 and 256) without it.
    """
    band_rows = ops.band_rows
    if band_rows is None:
        raise ValueError("a pair in host memory needs ops.band_rows, the rows of one band")
    if output_in_bands is None:
        output_in_bands = TEMPLATE_OUTPUT_IN_BANDS
    device, n, dtype = padding_mask_2d.device, grid.n, grid.dtype
    num_templates = aatype.shape[0]
    single = p.child("single_template_embedding")
    num_channels = single.get("output_layer_norm", "scale").shape[0]
    stack = single.full_scope(TEMPLATE_ITERATION_SUBSCOPE)
    summed = torch.zeros((n, n, num_channels), dtype=dtype, device=device)
    for t, count in _slots(ops, aatype, atom_positions, atom_mask):
        act = None
        for start, stop, query_rows in read_bands(grid, "rows", band_rows, device,
                                                  prefetch_depth=ops.copy.depth("template")):
            rows = slice(start, stop)
            part = _embed_rows(single, query_rows, rows, aatype[t], atom_positions[t], atom_mask[t],
                               multichain_mask_2d, dtype)
            if stop - start == n:  # one band: rowwise_slices returns it as it is
                act = part
            else:
                if act is None:
                    act = part.new_empty((n, *part.shape[1:]))
                act[rows] = part
            del part
        for layer in range(stack_depth(single.params, stack)):
            act = ops.template_iteration(ParamScope(single.params, stack, layer), act, padding_mask_2d)
        for start in range(0, n, band_rows):  # the bands of rowwise in single_template_embedding
            rows = slice(start, start + band_rows)
            _add_slots(summed[rows], _output_layer_norm(single, act[rows]), count)
        del act
    scale = TEMPLATE_COUNT_EPS + num_templates
    weights = p.get("output_linear", "weights")
    if output_in_bands:
        out = torch.empty((n, n, grid.channels), dtype=dtype, device=device)
        for start, stop, pair_rows in read_bands(grid, "rows", band_rows, device,
                                                 prefetch_depth=ops.copy.depth("template")):
            rows = slice(start, stop)
            embedding = torch.relu(summed[rows] / scale)
            torch.add(pair_rows, linear(embedding, weights), out=out[rows])
            del embedding
        return out
    embedding = torch.relu_(summed.div_(scale))
    del summed
    out = linear(embedding, weights)
    del embedding
    for start, stop, pair_rows in read_bands(grid, "rows", band_rows, device,
                                             prefetch_depth=ops.copy.depth("template")):
        rows = slice(start, stop)
        torch.add(pair_rows, out[rows], out=out[rows])
    return out


@torch.no_grad()
def template_embedding_streamed(p: ParamScope, pair: PairStream, aatype, atom_positions, atom_mask, padding_mask_2d,
                                multichain_mask_2d, *, ops: TrunkOps, act_grid: HostGrid | None = None,
                                sum_grid: HostGrid | None = None, output_in_bands: bool | None = None) -> PairStream:
    """:func:`template_embedding_from_host` with the template activations in host memory too (step 4 of the
    bands-with-offload gate). Adds the template embedding into the pair grid of ``pair`` and returns ``pair``.

    ``pair`` streams the pass's ``[N, N, Cz]`` pair grid, and ``ops`` are the streamed stacks
    (``TrunkOps.offload_whole_trunk``). The values are those of :func:`template_embedding_from_host`:

    - Each template slot builds its stack input from bands of the pair's rows, in the bands and with the
      operations of :func:`single_template_embedding`, and stores each band into ``act_grid``, an
      ``[N, N, 64]`` host grid of the pair's dtype. Without it the module makes one and closes it.
    - The template layers, ``ops.template_iteration``, update the activations in their host grid.
    - Each slot's ``output_layer_norm`` adds into the template sum on the GPU, in the same bands.
    - The division, the ReLU and ``output_linear`` then run as in :func:`template_embedding_from_host`, and
      one update pass adds the product's rows into the pair's rows. With ``output_in_bands``, by default
      :data:`TEMPLATE_OUTPUT_IN_BANDS` (on), each band runs its own product.

    With ``ops.template_sum_in_host`` the sum lives in ``sum_grid`` instead, a second ``[N, N, 64]`` host grid of the
    pair's dtype, or one that the module makes and closes. A write pass first stores zeros into every band, as the sum
    on the GPU starts from zeros: the grid's memory holds no values before (``HostTensor``), and a first slot that
    stored its rows as they are would keep a ``-0.0`` where ``0.0 + -0.0`` gives ``+0.0``. Each slot then adds its rows
    into the sum through an update pass, in the same bands and with the same addition, and the output pass reads the
    sum's rows beside the pair's. A copy changes no value, so every value stays. It needs ``output_in_bands``, as the
    whole product reads the whole sum on the GPU.

    By the tensor shapes in BF16, the module holds 128 bytes per token pair whole on the device while the slots
    run, the sum, and none with the sum in host memory. The template layers add their operand ``b`` of 128. The whole
    ``output_linear`` ends with the ReLU's output and the product, 384.
    """
    band_rows = ops.band_rows
    if band_rows is None or not ops.offload_whole_trunk:
        raise ValueError("the streamed template module needs the streamed stacks of TrunkOps.offload_whole_trunk")
    if output_in_bands is None:
        output_in_bands = TEMPLATE_OUTPUT_IN_BANDS
    in_host = ops.template_sum_in_host
    if sum_grid is not None and not in_host:
        raise ValueError("a template sum grid needs TrunkOps.template_sum_in_host")
    if in_host and not output_in_bands:
        raise ValueError("the template sum in host memory needs the output product in bands: the whole product reads "
                         "the whole sum on the GPU")
    device, n, dtype = padding_mask_2d.device, pair.n, pair.dtype
    num_templates = aatype.shape[0]
    single = p.child("single_template_embedding")
    num_channels = template_channels(p)
    stack = single.full_scope(TEMPLATE_ITERATION_SUBSCOPE)
    for name, grid in (("template", act_grid), ("template sum", sum_grid)):
        if grid is not None and (grid.n, grid.channels, grid.dtype) != (n, num_channels, dtype):
            raise ValueError(f"the {name} grid must be [{n}, {n}, {num_channels}] {dtype}, got "
                             f"[{grid.n}, {grid.n}, {grid.channels}] {grid.dtype}")
    own_sum = in_host and sum_grid is None
    if own_sum:
        sum_grid = HostGrid(n, num_channels, dtype, pin=device.type == "cuda")
    try:
        own = act_grid is None
        if own:
            act_grid = HostGrid(n, num_channels, dtype, pin=device.type == "cuda")
        sums = tmpl_slabs = None
        try:
            if ops.template_trimul_tiles:
                tmpl_slabs = HostSlabs(n, num_channels, dtype, pin=device.type == "cuda")
            act = PairStream(
                act_grid, device, band_rows, prefetch_depth=ops.copy.depth("template"), slabs=tmpl_slabs
            )
            if sum_grid is None:
                summed = torch.zeros((n, n, num_channels), dtype=dtype, device=device)
            else:
                sums = PairStream(sum_grid, device, band_rows, prefetch_depth=ops.copy.depth("template"))
                for _, _, sum_rows in sums.write():   # the zeros of the sum on the GPU
                    sum_rows.zero_()
            for t, count in _slots(ops, aatype, atom_positions, atom_mask):
                for (start, stop, query_rows), (_, _, act_rows) in lockstep(pair.read(), act.write()):
                    act_rows.copy_(_embed_rows(single, query_rows, slice(start, stop), aatype[t], atom_positions[t],
                                               atom_mask[t], multichain_mask_2d, dtype))
                for layer in range(stack_depth(single.params, stack)):
                    ops.template_iteration(ParamScope(single.params, stack, layer), act, padding_mask_2d)
                if sums is None:
                    for start, stop, act_rows in act.read():  # the bands of rowwise in single_template_embedding
                        _add_slots(summed[start:stop], _output_layer_norm(single, act_rows), count)
                    continue
                for (_, _, act_rows), (_, _, sum_rows) in lockstep(act.read(), sums.update()):
                    _add_slots(sum_rows, _output_layer_norm(single, act_rows), count)
            del act  # the ring buffers of the template grid
        finally:
            if tmpl_slabs is not None:
                tmpl_slabs.close()
            if own:
                act_grid.close()
        scale = TEMPLATE_COUNT_EPS + num_templates
        weights = p.get("output_linear", "weights")
        if output_in_bands and sums is not None:
            for (_, _, pair_rows), (_, _, sum_rows) in lockstep(pair.update("rows"), sums.read()):
                embedding = torch.relu(sum_rows / scale)
                torch.add(pair_rows, linear(embedding, weights), out=pair_rows)
                del embedding
            return pair
        if output_in_bands:
            for start, stop, pair_rows in pair.update("rows"):
                embedding = torch.relu(summed[start:stop] / scale)
                torch.add(pair_rows, linear(embedding, weights), out=pair_rows)
                del embedding
            return pair
        embedding = torch.relu_(summed.div_(scale))
        del summed
        out = linear(embedding, weights)
        del embedding
        for start, stop, pair_rows in pair.update("rows"):
            torch.add(pair_rows, out[start:stop], out=pair_rows)
        return pair
    finally:
        if own_sum:
            sum_grid.close()
