"""The Triton program behind ``projection``. Import only through that module.

Rows are addressed in two levels, ``row = outer * INNER + inner``, as in ``_linear_triton``, so a band of
rows of the pair grid is read, and the result is written into any strided view, without a copy.
"""

from __future__ import annotations

import triton
import triton.language as tl

from src.kernels._triton_common import launch_kernel


@triton.jit
def _row_offsets(rows, INNER, s_outer, s_inner):
    rows64 = rows.to(tl.int64)
    return (rows64 // INNER) * s_outer + (rows64 % INNER) * s_inner


@triton.jit
def _projection_kernel(X, W, OUT, M, INNER, NOUT, sxo, sxi, sxc, swk, swn, soo, soi, son,
                       K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr,
                       IEEE: tl.constexpr):
    # Every program sums over k in the same order, one BLOCK_K slice after the next, whatever M, NOUT and
    # the strides are. So a band of rows whose tiles hold the same rows as tiles of the whole product, or
    # one block of BLOCK_N columns, gives the bits of the same outputs of the whole product (projection.py).
    # One axis of programs, column blocks fastest: the column blocks of one row tile are neighbours in the
    # launch order, so they share the tile in L2. A second grid axis would cap the row tiles at 65535.
    num_n = tl.cdiv(NOUT, BLOCK_N)
    pid = tl.program_id(0)
    pid_m = pid // num_n
    pid_n = pid % num_n
    rows = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    cols = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    row_ok = rows < M
    col_ok = cols < NOUT
    x_off = _row_offsets(rows, INNER, sxo, sxi)
    o_off = _row_offsets(rows, INNER, soo, soi)
    cols64 = cols.to(tl.int64)
    rk = tl.arange(0, BLOCK_K)
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + rk
        k_ok = kk < K
        kk64 = kk.to(tl.int64)
        # A BF16 x converts to float32 on the load, a no-op for float32. With IEEE products a BF16 x gives the bits
        # of its float32 copy. With TF32 products the last bits can differ (tests/core/kernels/test_projection.py).
        x = tl.load(X + x_off[:, None] + kk64[None, :] * sxc, mask=row_ok[:, None] & k_ok[None, :],
                    other=0.0).to(tl.float32)
        w = tl.load(W + kk64[:, None] * swk + cols64[None, :] * swn, mask=k_ok[:, None] & col_ok[None, :],
                    other=0.0)
        if IEEE:
            acc = tl.dot(x, w, acc, input_precision="ieee")
        else:
            acc = tl.dot(x, w, acc)
    tl.store(OUT + o_off[:, None] + cols64[None, :] * son, acc.to(OUT.dtype.element_ty),
             mask=row_ok[:, None] & col_ok[None, :])


def project(x, weight, out, allow_tf32, tile):
    """``x`` and ``out`` are ``[A, B, *]`` with any strides, float32 or BF16. ``weight`` is ``[K, Nout]``, float32.

    The kernel converts a BF16 ``x`` to float32 on the load, sums in float32 and rounds each output to the dtype of
    ``out`` on the store. ``allow_tf32`` alone picks TF32 or IEEE float32 products. ``tile`` is
    ``projection.TILE``: one tile for every shape, so that bands keep the bits.
    """
    a, b, k = x.shape
    n_out = weight.shape[1]
    m = a * b
    grid = (triton.cdiv(n_out, tile["block_n"]) * triton.cdiv(m, tile["block_m"]),)
    launch_kernel(_projection_kernel, grid, x.device, x, weight, out, m, b, n_out, *x.stride(), *weight.stride(),
                  *out.stride(), K=k, BLOCK_M=tile["block_m"], BLOCK_N=tile["block_n"], BLOCK_K=tile["block_k"],
                  IEEE=not allow_tf32, num_warps=tile["num_warps"],
                  num_stages=tile["num_stages"])
    return out
