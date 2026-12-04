"""Memory lifetime: working copies of activations, and a pair grid moved to the host and back.

None of these helpers changes a value. They decide which tensor holds the data and on which device.
The pair helpers work on any dict of embeddings that holds the pair grid under ``"pair"``. That pair is a
GPU tensor, a host tensor (:func:`offload_pair_to_host`) or a page-locked :class:`~.host_grid.HostGrid`
(:func:`pair_to_host_grid`). :func:`pair_bands` reads such a pair one band of rows at a time. :func:`to_host_grid` is
the one whole move of a tensor to a host grid that every model shares.
"""

from __future__ import annotations

from collections.abc import MutableMapping

import torch

from src.runtime.constants import DEFAULT_PREFETCH_DEPTH
from src.runtime.host_grid import HostGrid, band_bounds, lockstep, read_bands
from src.runtime.residual_pair_stream import ResidualPairStream

__all__ = ["close_pair", "offload_pair_to_host", "pair_bands", "pair_row_and_column_bands", "pair_to_host_grid", "pair_tokens",
           "release_cached_blocks", "restore_pair", "to_host_grid", "working_copy"]


def working_copy(t, dtype, inplace: bool):
    """``t`` in ``dtype``, contiguous, and not the caller's tensor unless ``inplace``."""
    out = t.to(dtype).contiguous()
    return out if inplace or out is not t else out.clone()


def offload_pair_to_host(embeddings: MutableMapping) -> None:
    """Replace a GPU ``embeddings['pair']`` by a host copy, in the caller's dict, and return the freed blocks.
    A pair already in host memory, a tensor or a :class:`~.host_grid.HostGrid`, stays where it is. A
    :class:`~.residual_pair_stream.ResidualPairStream` exports its packed pair to a pageable :class:`HostGrid` and closes
    itself.

    The copy goes to ordinary pageable host memory. It is synchronous and keeps every byte. The GPU tensor
    is freed only if no other reference holds it. The cache release matters because reserved memory, not
    allocated memory, runs out.

    Pinned host memory makes the copy and the copy back faster, but locking the pages costs about as much
    as it saves in one run. So the offload uses pageable memory only.
    ``benchmarks/kernels/offload_copy_bench.py`` measures both kinds.
    """
    pair = embeddings["pair"]
    if isinstance(pair, ResidualPairStream):
        cuda = pair.device.type == "cuda"
        embeddings["pair"] = pair.export_to_host_grid(pin=False)
        pair.close()
        del pair
        if cuda:
            torch.cuda.empty_cache()
        return
    if isinstance(pair, HostGrid) or not pair.is_cuda:
        return
    embeddings["pair"] = pair.to("cpu")
    del pair
    torch.cuda.empty_cache()


def to_host_grid(pair: torch.Tensor, *, dtype: torch.dtype | None = None, band_rows: int | None = None,
                 layout: str = "rows") -> HostGrid:
    """A :class:`~.host_grid.HostGrid` with the values of ``pair`` ``[N, N, C]``, page-locked when ``pair`` is on a
    GPU. The copies have ended when this returns, so the caller may free ``pair``, and the allocator returns its cached
    blocks then. A failed copy closes the grid.

    Without ``band_rows`` one copy moves the whole contiguous pair, in its own dtype. With ``band_rows`` each band of
    rows is cast to ``dtype`` and copied on its own, so no cast of the whole pair exists. The cast must be exact, as
    OpenDDE's float32 trunk pair that holds the values of its BF16 stacks.
    """
    n = pair.shape[0]
    if pair.ndim != 3 or pair.shape[1] != n:
        raise ValueError(f"a pair grid is [N, N, C], got {tuple(pair.shape)}")
    dtype = pair.dtype if dtype is None else dtype
    if band_rows is None and dtype != pair.dtype:
        raise ValueError("a cast of the pair runs band by band: pass band_rows with dtype")
    grid = HostGrid(n, pair.shape[2], dtype, layout=layout, pin=pair.is_cuda)
    try:
        if band_rows is None:
            done = grid.store_rows(0, n, pair.contiguous())
            if done is not None:
                done.synchronize()
        elif pair.is_cuda and dtype != pair.dtype:
            buf_rows = min(band_rows, n)
            stage_bufs = [torch.empty((buf_rows, n, pair.shape[2]), device=pair.device, dtype=dtype) for _ in range(2)]
            events: list[torch.cuda.Event | None] = [None, None]
            current = torch.cuda.current_stream(pair.device)
            slot = 0
            for start, stop in band_bounds(n, band_rows):
                if events[slot] is not None:
                    current.wait_event(events[slot])
                dst = stage_bufs[slot][: stop - start]
                dst.copy_(pair[start:stop])
                events[slot] = grid.store_rows(start, stop, dst)
                slot ^= 1
            grid.stream("store", pair.device).synchronize()
            del stage_bufs
        else:
            for start, stop in band_bounds(n, band_rows):
                grid.store_rows(start, stop, pair[start:stop].to(dtype).contiguous())
            if pair.is_cuda:
                grid.stream("store", pair.device).synchronize()
    except BaseException:
        grid.close()
        raise
    return grid


def pair_to_host_grid(embeddings: MutableMapping, *, layout: str = "rows") -> None:
    """Replace a GPU ``embeddings['pair']`` by a :class:`~.host_grid.HostGrid`, in the caller's dict, and
    return the freed blocks.

    The grid is ordinary host memory, page-locked at its exact size, so the heads read the pair back one band
    at a time on a copy engine (``src/models/af3/heads.py``). The copy keeps every byte, and it ends
    before the GPU tensor is freed. A pair already in host memory, a tensor or a grid, stays where it is.
    :func:`close_pair` unlocks the pages after the pair's last read.
    """
    pair = embeddings["pair"]
    if isinstance(pair, ResidualPairStream):
        cuda = pair.device.type == "cuda"
        embeddings["pair"] = pair.export_to_host_grid(layout=layout, pin=cuda)
        pair.close()
        del pair
        if cuda:
            torch.cuda.empty_cache()
        return
    if isinstance(pair, HostGrid) or not pair.is_cuda:
        return
    embeddings["pair"] = to_host_grid(pair, layout=layout)
    del pair
    torch.cuda.empty_cache()


def pair_bands(pair, band_rows: int, device, *, prefetch_depth: int = DEFAULT_PREFETCH_DEPTH):
    """Every band of rows of a pair on ``device``, in order, as ``(start, stop, band)``: a view of a tensor
    on ``device``, a copy of a host tensor's band (the diffusion offload), or a copy of a host grid's band
    (:func:`~src.runtime.host_grid.read_bands`, ``prefetch_depth`` bands ahead). ``prefetch_depth`` acts on a
    host grid only."""
    if isinstance(pair, ResidualPairStream):
        for start, stop, band in pair.read(band_rows, exact=True):
            yield start, stop, band.to(device)
        return
    if isinstance(pair, HostGrid):
        yield from read_bands(pair, "rows", band_rows, device, prefetch_depth=prefetch_depth)
        return
    for start, stop in band_bounds(pair.shape[0], band_rows):
        yield start, stop, pair[start:stop].to(device)


def restore_pair(embeddings: MutableMapping, device) -> None:
    """Bring a host ``embeddings['pair']`` back to ``device``, in the caller's dict. A no-op if it is there.

    The allocator's cached blocks are returned first, so that the copy can take one free block of
    the whole pair's size. A :class:`~.host_grid.HostGrid` pair stays in host memory: the heads read it in
    bands.
    """
    if isinstance(embeddings["pair"], (HostGrid, ResidualPairStream)):
        return
    device = torch.device(device)
    if embeddings["pair"].device == device:
        return
    if device.type == "cuda":
        torch.cuda.empty_cache()
    embeddings["pair"] = embeddings["pair"].to(device)


def close_pair(embeddings: MutableMapping) -> None:
    """Close a :class:`~.host_grid.HostGrid` pair after its last read: wait for its copies and unlock its
    pages. A tensor pair, or none, stays as it is."""
    pair = embeddings.get("pair")
    if isinstance(pair, (HostGrid, ResidualPairStream)):
        pair.close()


def pair_tokens(pair) -> int:
    """The token count ``N`` of a pair ``[N, N, C]``, a tensor, :class:`~.host_grid.HostGrid`, or
    :class:`~.residual_pair_stream.ResidualPairStream`."""
    return pair.n if isinstance(pair, (HostGrid, ResidualPairStream)) else pair.shape[0]


def pair_row_and_column_bands(pair, band_rows: int | None, device):
    """Every band of rows of a pair ``[N, N, C]`` with the band of columns of the same tokens, on ``device``, in
    order, as ``(start, stop, rows, columns)`` with ``rows`` ``[R, N, C]`` and ``columns`` ``[N, R, C]``. ``None``
    gives one band of all ``N`` rows. A band of a tensor on ``device`` is a view, and any other band is a copy. A host
    grid moves both bands through rings that run side by side (:func:`~.host_grid.lockstep`)."""
    band = band_rows or pair_tokens(pair)
    if isinstance(pair, ResidualPairStream):
        for start, stop in band_bounds(pair.n, band):
            yield (
                start,
                stop,
                pair.read_band("rows", start, stop, exact=True).to(device),
                pair.read_band("columns", start, stop, exact=True).to(device),
            )
        return
    if isinstance(pair, HostGrid):
        both = lockstep(read_bands(pair, "rows", band, device), read_bands(pair, "columns", band, device))
        try:
            for (start, stop, row_band), (_, _, column_band) in both:
                yield start, stop, row_band, column_band
        finally:
            both.close()
        return
    device = torch.device(device)
    for start, stop in band_bounds(pair.shape[0], band):
        yield start, stop, pair[start:stop].to(device), pair[:, start:stop].to(device)


def release_cached_blocks(device) -> None:
    """Return the allocator's cached free blocks on a CUDA ``device``, once a pair has left it. Reserved memory, not
    allocated memory, runs out."""
    if torch.device(device).type == "cuda":
        torch.cuda.empty_cache()
