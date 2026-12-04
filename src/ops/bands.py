"""Row-band helpers for a function that acts on each row of its input on its own.

The helpers compute such a function in bands of ``band_rows`` rows of the first axis. Only one band of
the function's temporaries exists at a time. The result still holds every row.
"""

from __future__ import annotations

import torch

__all__ = ["rowwise", "rowwise_gather", "rowwise_slices"]


def rowwise(fn, x, band_rows: int | None, *, out=None):
    """``fn(x)`` for a function that acts on each row of ``x`` (its first axis) on its own, computed in
    bands of ``band_rows`` rows, so only one band of ``fn``'s temporaries exists at a time. The result
    equals ``fn(x)`` up to the rounding of matrix products of another shape.

    ``out`` receives the result and may be ``x`` itself: a band is written only after it is computed,
    and no later band reads it. The input then needs no second tensor of its size."""
    if band_rows is None or band_rows >= x.shape[0]:
        return fn(x) if out is None else out.copy_(fn(x))
    for r0 in range(0, x.shape[0], band_rows):
        band = fn(x[r0:r0 + band_rows])
        if out is None:
            out = band.new_empty((x.shape[0], *band.shape[1:]))
        out[r0:r0 + band_rows] = band
    return out


def rowwise_slices(fn, n: int, band_rows: int | None):
    """The ``n`` rows of a result that ``fn(rows)`` builds for a slice of rows, each row on its own,
    computed in bands of ``band_rows`` rows. Unlike :func:`rowwise`, ``fn`` slices its inputs itself, so
    it may read several of them.

    One band that covers all ``n`` rows returns ``fn(slice(0, n))`` itself, with no second tensor of
    its size."""
    if band_rows is None or band_rows >= n:
        return fn(slice(0, n))
    out = None
    for r0 in range(0, n, band_rows):
        rows = slice(r0, min(r0 + band_rows, n))
        part = fn(rows)
        if out is None:
            out = part.new_empty((n, *part.shape[1:]))
        out[rows] = part
    return out


def rowwise_gather(fn, n: int, cols: int, index, band_rows: int | None):
    """The gather ``whole.flatten(0, 1)[index]`` of the ``[n, cols, ...]`` result that ``fn(rows)`` builds for a
    slice of rows, each row on its own, with only one band of ``fn``'s output at a time.

    As for :func:`rowwise_slices`, ``fn`` slices its inputs itself, so it may read several of them or build its rows
    from another source. ``fn(rows)`` returns ``[rows.stop - rows.start, cols, ...]``, and the bands follow each
    other from row 0. ``index`` holds flat indices into the first two axes, each in ``[0, n * cols)``, on any
    device. The result is ``[*index.shape, ...]`` on the device of ``fn``'s output. Each band's values are those of
    :func:`rowwise_slices` with the same ``band_rows``, and a gather copies them, so the result equals the gather of
    :func:`rowwise_slices` bit for bit. The entries are sorted once by the row they read, so each band gathers only
    its own entries.
    """
    if band_rows is not None and (isinstance(band_rows, bool) or band_rows < 1):
        raise ValueError(f"band_rows must be >= 1, got {band_rows!r}")
    flat = index.reshape(-1)
    total = n * cols
    if flat.numel() > 0:
        lo = int(flat.min().item())
        hi = int(flat.max().item())
        if lo < 0 or hi >= total:
            raise ValueError(f"rowwise_gather index out of bounds [0, {total}): min={lo}, max={hi}")
    if band_rows is None or band_rows >= n:
        whole = fn(slice(0, n))
        return whole.flatten(0, 1).index_select(0, flat.to(whole.device)).reshape(*index.shape, *whole.shape[2:])
    rows = torch.div(flat, cols, rounding_mode="floor")
    order = torch.argsort(rows, stable=True)
    starts = torch.arange(0, n, band_rows, device=flat.device, dtype=rows.dtype)
    bounds = torch.searchsorted(rows[order], starts).tolist() + [flat.numel()]
    del rows
    out = None
    for band, r0 in enumerate(range(0, n, band_rows)):
        part = fn(slice(r0, min(r0 + band_rows, n)))
        if out is None:
            out = part.new_empty((flat.numel(), *part.shape[2:]))
            flat, order = flat.to(part.device), order.to(part.device)
        take = order[bounds[band]:bounds[band + 1]]
        out[take] = part.flatten(0, 1).index_select(0, flat[take] - r0 * cols)
        del part, take
    return out.reshape(*index.shape, *out.shape[1:])
