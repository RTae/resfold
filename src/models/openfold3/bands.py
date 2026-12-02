"""Row bands of the OpenFold3 port's matrix products over the pair grid.

Every such product runs in bands of rows, in every mode, so a mode that holds the pair in host memory runs the products
of a mode that holds it on the GPU: the same shapes and strides, so the same bits (owner decision 419). A cuBLAS
product of another shape can round differently.
"""

from __future__ import annotations

__all__ = ["banded", "row_bands"]


def row_bands(n: int, band_rows: int | None) -> list[slice]:
    """The slices of ``n`` rows in bands of ``band_rows`` rows, in order. ``None`` gives one band."""
    step = n if band_rows is None else band_rows
    return [slice(start, min(start + step, n)) for start in range(0, n, max(step, 1))]


def banded(fn, n: int, band_rows: int | None, out=None, *, empty=None):
    """The ``n`` rows of ``fn(rows)``, one band of ``band_rows`` rows at a time, written into ``out`` or a new tensor,
    which ``empty(shape, dtype)`` makes when given. ``fn`` acts on each row on its own, so only the shape of its matrix
    products depends on the band."""
    for rows in row_bands(n, band_rows):
        part = fn(rows)
        if out is None:
            shape = (n, *part.shape[1:])
            out = part.new_empty(shape) if empty is None else empty(shape, part.dtype)
        out[rows] = part
        del part
    return out
