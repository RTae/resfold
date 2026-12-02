"""The numbers of the runtime layer, each named once with its meaning and its source.

The runtime reads its sizes, margins and buffer counts from here, so no such number appears bare in its
code. ``tests/core/kernels/test_constants.py`` pins every value. This module imports nothing. The codes and limits of a
CUDA or Linux interface stay beside the call that passes them: ``cudaMemcpyKind``,
``cudaHostRegisterPortable`` and the largest copy pitch in ``host_grid.py``, the cgroup v1 value for "no
limit" in ``modes.py``.
"""

# Bytes in a GiB, and in a KiB. /proc/meminfo counts its "kB" in KiB.
GIB = 2**30
KIB = 2**10

# The rows of one band of the banded pair operations when the caller sets none (FastPolicy.band_rows), for
# example triangle attention and the outer product mean. StreamFold's choice when the trunk first ran on the
# fused kernels (2026-09-24). The memory tables of models/af3/memory_model.json were measured with it.
DEFAULT_BAND_ROWS = 128

# The host memory that an offload keeps free beside the offloaded tensor: HOST_MARGIN_MIN_GIB, or
# HOST_MARGIN_FRACTION of the tensor's host need when that is more (modes.py, host_margin_gib). A Slurm
# cgroup that runs out kills the process without a Python error, so the margin covers the rest of the
# process. StreamFold's choice (2026-09-28), with no recorded measurement.
HOST_MARGIN_MIN_GIB = 4.0
HOST_MARGIN_FRACTION = 0.10

# The device buffers of a band ring (host_grid.py, BandRing): one band computes while the next band loads
# and the last band stores. A ring that only reads needs no buffer for the store. These are the counts at a
# prefetch depth of one band. Each further band of prefetch adds one buffer, and a depth of 0 runs on one buffer
# (host_grid.py, ring_buffers).
RING_BUFFERS = 3
READ_ONLY_RING_BUFFERS = 2

# The staging buffers of a writer of row bands to a host stack (host_grid.py, SliceWriter): one takes the next rows
# while the other stores. StreamFold's choice (2026-10-27).
STAGING_BUFFERS = 2

# The bands that a band ring loads ahead of the band that computes, when the caller sets none (BandRing,
# PairStream). The schedule of every run before gate 06, which tests 0, 2 and 3.
DEFAULT_PREFETCH_DEPTH = 1

# The side of one tile of the tiled layout of a host grid, in tokens (host_grid.py, HostGrid). StreamFold's
# choice (2026-09-29). A band of that layout covers whole tiles.
HOST_GRID_TILE = 128

# The tile schedule of triangle multiplication (pair_stream.py, triangle_multiplication with slabs): it holds operand a
# on the GPU for one of TILE_HALVES parts of a's axis at a time, and streams operand b from host memory in slabs of
# TILE_SLAB_TOKENS tokens (host_grid.py, HostSlabs). Gate 25 fixes both: a slab is today's band of triangle
# multiplication and the column count of the H100's contraction tile.
TILE_HALVES = 2
TILE_SLAB_TOKENS = 256
