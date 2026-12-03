"""The bucket that StreamFold runs an input at, and the zero padding that takes a batch there and back.

Official AF3 pads a fold input to the first of its buckets that holds the tokens. Above its last bucket, 5120,
it keeps the exact token count (``run_alphafold.py:356-365``). StreamFold runs a bucket above 5120 at the next
multiple of ``RUN_BUCKET_MULTIPLE``, so the Triton kernels keep their aligned variants. Such a bucket is also a
multiple of ``TRITON_DIVISIBILITY`` (``src/kernels/constants.py:42-45``), so the bands keep store mode's bits there.
:func:`pad_inputs` adds masked padding tokens with the rule of ``benchmarks/inputs/prep_target.py pad``
(``prep_target.py:439-457``), and :func:`crop_outputs` cuts the outputs back to the input bucket. ``prep_target.py``
runs in official AF3's environment without torch, so it cannot import this module.
``tests/core/models/af3/test_buckets.py`` keeps the two copies of the rule equal.
"""

from __future__ import annotations

from collections.abc import Mapping

import numpy as np

from src.models.af3.features import padded_num_atoms

__all__ = ["LAST_OFFICIAL_BUCKET", "RUN_BUCKET_MULTIPLE", "bucket_sizes", "crop_outputs", "pad_inputs", "run_bucket"]

# The last bucket of official AF3 (run_alphafold.py:356-365). Every official bucket is a multiple of 256.
LAST_OFFICIAL_BUCKET = 5120

# The multiple that StreamFold pads a bucket above LAST_OFFICIAL_BUCKET to. Triton gives an integer argument its
# divisibility hint only when the argument is a multiple of 16, and the strides and bounds of the flash kernel and of
# the triangle-multiplication contraction scale with N. Without the hint their loads lose vectorization and the
# kernels spill registers. The flash kernel also needs N to be a multiple of FLASH_BLOCK_K, 64
# (src/kernels/constants.py:68), for its EVEN_K variant without the key bounds check
# (src/kernels/_flash_triton.py:298). A multiple of the default band of 128 rows (src/runtime/constants.py:17) meets
# both rules and keeps every tail band a multiple of 128 rows.
RUN_BUCKET_MULTIPLE = 128

# The fixed axes of an official batch (prep_target.py:163-166): atoms per token, the atom subsets' queries and
# keys, the template count, the chain padding and the MSA crop. A bucket whose sizes meet one of them is refused.
FIXED_AXES = (4, 24, 32, 128, 1000, 16384)

# The gathers of the atom modules and the source layout of each (prep_target.py:183-189). Their layouts take the
# bucket's sizes. The other gathers keep a size equal to the real tokens.
PADDED_LAYOUTS = frozenset({"token_atoms_to_queries", "tokens_to_queries", "tokens_to_keys", "queries_to_keys",
                            "queries_to_token_atoms"})


def run_bucket(bucket: int, multiple: int = RUN_BUCKET_MULTIPLE) -> int:
    """The bucket that StreamFold runs ``bucket`` at: ``bucket`` itself up to ``LAST_OFFICIAL_BUCKET`` or when it
    is a multiple of ``multiple``, else the next multiple of ``multiple``."""
    if bucket <= LAST_OFFICIAL_BUCKET:
        return bucket
    return -(-bucket // multiple) * multiple


def bucket_sizes(bucket: int) -> tuple[int, int, int, int]:
    """The four axis sizes that a bucket sets: tokens, flat atoms, atom subsets of 32 queries and ligand-ligand
    bonds (``prep_target.bucket_sizes``, ``prep_target.py:169-177``). Sizes that meet each other or a fixed axis
    raise ``ValueError``: the pad could not tell those axes apart."""
    atoms = padded_num_atoms(bucket)
    sizes = (bucket, atoms, atoms // 32, bucket * 10)
    if len(set(sizes)) < 4 or set(sizes) & set(FIXED_AXES):
        raise ValueError(f"bucket {bucket} gives the axis sizes {sizes}, which meet each other or a fixed axis "
                         f"{FIXED_AXES}")
    return sizes


def _mapped_shape(value, grow, num_tokens, padded):
    """An ``:input_shape`` array at the new sizes (``prep_target.mapped_shape``, ``prep_target.py:192-199``)."""
    out = [grow.get(int(v), int(v)) if padded or int(v) != num_tokens else int(v) for v in value.ravel()]
    return np.asarray(out, value.dtype).reshape(value.shape)


def pad_inputs(arrays: Mapping, bucket: int, new_bucket: int) -> dict:
    """The numpy batch ``arrays`` of ``bucket`` padded with zeros to ``new_bucket``, as ``prep_target.pad_batch``
    pads it (``prep_target.py:439-457``). Every axis of one of the bucket's sizes grows to the new bucket's size,
    and each ``:input_shape`` array maps to the new sizes. Zero padding masks the new tokens: their ``seq_mask``,
    atom masks and gather masks are false."""
    if new_bucket == bucket:
        return dict(arrays)
    if new_bucket < bucket:
        raise ValueError(f"can not pad bucket {bucket} to the smaller bucket {new_bucket}")
    grow = dict(zip(bucket_sizes(bucket), bucket_sizes(new_bucket), strict=True))
    num_tokens = int(np.asarray(arrays["seq_mask"]).sum()) if "seq_mask" in arrays else None
    out = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if key.endswith(":input_shape"):
            out[key] = _mapped_shape(array, grow, num_tokens, key.rpartition(":")[0] in PADDED_LAYOUTS)
        elif array.ndim == 0 or array.dtype.kind not in "biuf":
            out[key] = value
        else:
            out[key] = np.pad(array, [(0, grow.get(m, m) - m) for m in array.shape])
    return out


def crop_outputs(arrays: Mapping, run: int, bucket: int) -> dict:
    """The output arrays of a run at bucket ``run`` with every axis of that size cut back to ``bucket``: the token
    axes of the positions, the masks, the pair and confidence grids and the embeddings. Arrays without such an axis,
    such as the scores of each sample, stay as they are."""
    if run == bucket:
        return dict(arrays)
    if run < bucket:
        raise ValueError(f"can not crop bucket {run} to the larger bucket {bucket}")
    out = {}
    for key, value in arrays.items():
        array = np.asarray(value)
        if array.ndim and run in array.shape:
            out[key] = array[tuple(slice(0, bucket) if m == run else slice(None) for m in array.shape)]
        else:
            out[key] = value
    return out
