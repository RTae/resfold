"""Bands of rows and columns of a Boltz-2 pair grid, wherever the grid lives.

A pair is a tensor ``[1, N, N, C]`` or ``[N, N, C]`` on any device, or a :class:`~src.runtime.host_grid.HostGrid` in
host memory. Every pair stage of the port reads its pair through these helpers, one band of ``band_rows`` rows at a
time, and ``None`` gives one band of all ``N`` rows. A band of a device tensor is a view, a band of a host tensor or
of a host grid is a copy (``src/runtime/memory.py``, ``pair_bands``). A copy keeps every value, so a stage computes
the same values from each kind of pair. The stages make a column band contiguous before any product reads it
(``src/models/boltz2/embedders.py``, ``distogram_rows``), so a strided view and a contiguous copy give the product
the same strides too.
"""

from __future__ import annotations

from src.runtime.host_grid import HostGrid
from src.runtime.memory import pair_bands, pair_row_and_column_bands
from src.runtime.residual_pair_stream import ResidualPairStream

__all__ = ["channels", "grid_of", "rows", "rows_and_columns", "size"]


def grid_of(pair):
    """The pair as a host grid or as a tensor ``[N, N, C]``, without the batch axis of one."""
    if isinstance(pair, (HostGrid, ResidualPairStream)):
        return pair
    if pair.ndim == 4:
        if pair.shape[0] != 1:
            raise NotImplementedError(f"the port folds a batch of one, got a pair of {tuple(pair.shape)}")
        return pair[0]
    if pair.ndim != 3:
        raise ValueError(f"a pair grid is [N, N, C] or [1, N, N, C], got {tuple(pair.shape)}")
    return pair


def size(pair) -> int:
    """The token count ``N`` of a pair."""
    pair = grid_of(pair)
    return pair.n if isinstance(pair, (HostGrid, ResidualPairStream)) else pair.shape[0]


def channels(pair) -> int:
    """The channel count ``C`` of a pair."""
    pair = grid_of(pair)
    return pair.channels if isinstance(pair, (HostGrid, ResidualPairStream)) else pair.shape[-1]


def rows(pair, band_rows: int | None, device):
    """Every band of rows of ``pair`` on ``device``, in order, as ``(start, stop, band)`` with ``band`` ``[R, N, C]``."""
    pair = grid_of(pair)
    bands = pair_bands(pair, band_rows or size(pair), device)
    try:
        yield from bands
    finally:
        bands.close()


def rows_and_columns(pair, band_rows: int | None, device):
    """Every band of rows of ``pair`` with the same band of columns, on ``device``, in order: ``(start, stop, rows,
    columns)`` with ``rows`` ``[R, N, C]`` and ``columns`` ``[N, R, C]`` (``src/runtime/memory.py``,
    ``pair_row_and_column_bands``)."""
    yield from pair_row_and_column_bands(grid_of(pair), band_rows, device)
