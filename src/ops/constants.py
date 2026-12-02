"""The numbers of the ops layer, each named once with its meaning and its source.

The operations here read every number from this module or from ``kernels/constants.py``, so no number appears bare in
their code. A value that comes from official AlphaFold 3 cites its file at revision c0f97ed (Apache 2.0), under
``benchmarks-models/alphafold3/src/alphafold3/``. ``tests/core/kernels/test_constants.py`` pins every value. This module
imports nothing.
"""

# The epsilon of the outer product mean: the update divides by OUTER_PRODUCT_MEAN_EPS plus the count of
# MSA rows that hold both tokens (model/network/modules.py:417-419).
OUTER_PRODUCT_MEAN_EPS = 1e-3

# The floor of the count in Boltz-2's outer product mean (normalization="divide_then_bias"): the outer products
# divide by the count of MSA rows that hold both tokens, raised to at least this, and no epsilon is added
# (Boltz-2 v2.2.1, benchmarks-models/boltz2/src/boltz/model/layers/outer_product_mean.py:90-98).
OUTER_PRODUCT_MEAN_COUNT_FLOOR = 1

# The tile of the in-place transition (transition.py): 64 rows and 64 intermediate channels per program,
# twice the kernel's default on both axes. StreamFold's choice when the fast trunk began to update the pair
# grid in place (2026-09-24), with no recorded measurement.
INPLACE_TRANSITION_BLOCK_M = 64
INPLACE_TRANSITION_BLOCK_I = 64

# The rows of one band of the masked transition (transition.py, OpenFold3's update mask): the kernel computes the
# update of this many rows of [rows, C] at a time, about 8 MiB for C = 64 in BF16. StreamFold's choice for
# OpenFold3 (2026-10-11), with no recorded measurement.
MASKED_TRANSITION_BAND_ROWS = 65536
