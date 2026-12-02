"""The Triton stages behind ``triangle_multiplication``. Import only through that module.

Rows are addressed in two levels, ``row = outer * INNER + inner``, so a band of rows or a band of
columns of the pair grid is read, and its update written, without a copy.

A power of two of at most ``TRIMUL_CHANNEL_CHUNK`` (128) channels holds a whole row in one tile. A wider row,
a multiple of ``TRIMUL_CHANNEL_CHUNK`` such as OpenDDE's 384, runs the ``CHUNKED`` branch: the LayerNorm
statistics over chunks of 128 channels, then a normalize-and-dot per chunk into a float32 accumulator, as
``_linear_triton._ln_linear_kernel`` does. Each chunk has the shared memory of a 128-channel tile.
"""

from __future__ import annotations

import functools

import torch
import triton
import triton.language as tl

from src.kernels import constants
from src.kernels._triton_common import fp32_launch, launch_kernel, trimul_chunked

# The LayerNorm epsilon of the kernels, as a tl.constexpr global (kernels/constants.py says why).
LAYER_NORM_EPS = tl.constexpr(constants.LAYER_NORM_EPS)


@triton.jit
def _row_offsets(rows, INNER, s_outer, s_inner):
    rows64 = rows.to(tl.int64)
    return (rows64 // INNER) * s_outer + (rows64 % INNER) * s_inner


@triton.jit
def _layer_norm_rows(X, x_off, row_ok, sxc, SCALE, OFFSET, cc, C: tl.constexpr, FAST_VAR: tl.constexpr):
    """LayerNorm of a [BLOCK_M, C] tile, float32, with scale and offset (C a power of 2). ``FAST_VAR`` takes the
    fast variance ``mean(x^2) - mean(x)^2``, and otherwise the two-pass ``mean((x - mean)^2)``."""
    xv = tl.load(X + x_off[:, None] + cc[None, :] * sxc, mask=row_ok[:, None], other=0.0).to(tl.float32)
    mean = tl.sum(xv, 1) / C
    if FAST_VAR:
        var = tl.sum(xv * xv, 1) / C - mean * mean
    else:
        dev = xv - mean[:, None]
        var = tl.sum(dev * dev, 1) / C
    xn = (xv - mean[:, None]) / tl.sqrt(var + LAYER_NORM_EPS)[:, None]
    return xn * tl.load(SCALE + cc).to(tl.float32)[None, :] + tl.load(OFFSET + cc).to(tl.float32)[None, :]


@triton.jit
def _chunked_row_stats(P, row_off, row_ok, sc, C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_C: tl.constexpr,
                       FAST_VAR: tl.constexpr):
    """The mean and the standard deviation of the LayerNorm of [BLOCK_M, C] rows ``P + row_off + c * sc``, in
    float32, over chunks of BLOCK_C channels (C a multiple of BLOCK_C), with the variance of ``_layer_norm_rows``."""
    total = tl.zeros([BLOCK_M], tl.float32)
    total_sq = tl.zeros([BLOCK_M], tl.float32)
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        xv = tl.load(P + row_off[:, None] + cc[None, :].to(tl.int64) * sc, mask=row_ok[:, None],
                     other=0.0).to(tl.float32)
        total += tl.sum(xv, 1)
        total_sq += tl.sum(xv * xv, 1)
    mean = total / C
    if FAST_VAR:
        var = total_sq / C - mean * mean
    else:
        dev = tl.zeros([BLOCK_M], tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            xv = tl.load(P + row_off[:, None] + cc[None, :].to(tl.int64) * sc, mask=row_ok[:, None],
                         other=0.0).to(tl.float32)
            d = xv - mean[:, None]
            dev += tl.sum(d * d, 1)
        var = dev / C
    return mean, tl.sqrt(var + LAYER_NORM_EPS)


@triton.jit
def _chunk_normalized(P, row_off, row_ok, sc, cc, mean, std, SCALE, OFFSET):
    """The channels ``cc`` of the rows of :func:`_chunked_row_stats` after their LayerNorm, float32."""
    xv = tl.load(P + row_off[:, None] + cc[None, :].to(tl.int64) * sc, mask=row_ok[:, None],
                 other=0.0).to(tl.float32)
    xn = (xv - mean[:, None]) / std[:, None]
    return xn * tl.load(SCALE + cc).to(tl.float32)[None, :] + tl.load(OFFSET + cc).to(tl.float32)[None, :]


@triton.jit
def _project_kernel(X, SCALE, OFFSET, W, MASK, OUT, M, INNER, NOUT, sxo, sxi, sxc, smo, smi, swc, swg, swn, son,
                    C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
                    FAST_VAR: tl.constexpr, CHUNKED: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    rows64 = rows.to(tl.int64)
    x_off = _row_offsets(rows, INNER, sxo, sxi)
    if CHUNKED:
        mean, std = _chunked_row_stats(X, x_off, row_ok, sxc, C, BLOCK_M, BLOCK_C, FAST_VAR)
    else:
        cc = tl.arange(0, C)
        xn = _layer_norm_rows(X, x_off, row_ok, sxc, SCALE, OFFSET, cc, C, FAST_VAR).to(W.dtype.element_ty)
    keep = tl.load(MASK + _row_offsets(rows, INNER, smo, smi), mask=row_ok, other=0.0).to(tl.float32)
    # Without CHUNKED one normalized tile feeds every output block, so the rows are read once.
    for n0 in range(0, NOUT, BLOCK_N):
        nn = n0 + tl.arange(0, BLOCK_N)
        if CHUNKED:
            gate = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
            proj = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
            for c0 in range(0, C, BLOCK_C):
                kc = c0 + tl.arange(0, BLOCK_C)
                xc = _chunk_normalized(X, x_off, row_ok, sxc, kc, mean, std, SCALE, OFFSET).to(W.dtype.element_ty)
                wg = tl.load(W + kc[:, None] * swc + nn[None, :] * swn)
                wp = tl.load(W + kc[:, None] * swc + swg + nn[None, :] * swn)
                if IEEE:
                    gate = tl.dot(xc, wg, gate, input_precision="ieee")
                    proj = tl.dot(xc, wp, proj, input_precision="ieee")
                else:
                    gate = tl.dot(xc, wg, gate)
                    proj = tl.dot(xc, wp, proj)
        else:
            wg = tl.load(W + cc[:, None] * swc + nn[None, :] * swn)
            wp = tl.load(W + cc[:, None] * swc + swg + nn[None, :] * swn)
            if IEEE:
                gate = tl.dot(xn, wg, input_precision="ieee")
                proj = tl.dot(xn, wp, input_precision="ieee")
            else:
                gate = tl.dot(xn, wg)
                proj = tl.dot(xn, wp)
        gate = gate.to(W.dtype.element_ty).to(tl.float32)
        proj = proj.to(W.dtype.element_ty).to(tl.float32)
        value = tl.sigmoid(gate) * proj * keep[:, None]
        # Channel-major store: OUT[n, m], contiguous along m.
        tl.store(OUT + nn[None, :].to(tl.int64) * son + rows64[:, None], value.to(OUT.dtype.element_ty),
                 mask=row_ok[:, None])


@triton.jit
def _epilogue_kernel(CIJ, X, LN_SCALE, LN_OFFSET, CEN_SCALE, CEN_OFFSET, WOUT, WGATE, OUT, M, INNER,
                     scc, sxo, sxi, sxc, swo_i, swo_o, swg_i, swg_o, soo, soi, soc,
                     C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, IEEE: tl.constexpr,
                     HAS_RES: tl.constexpr, FAST_VAR: tl.constexpr, CHUNKED: tl.constexpr, BLOCK_C: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    rows64 = rows.to(tl.int64)
    x_off = _row_offsets(rows, INNER, sxo, sxi)
    o_off = _row_offsets(rows, INNER, soo, soi)
    if CHUNKED:
        # Both LayerNorms read their rows again, chunk by chunk, for every output block. With OUT = X the
        # caller writes into a scratch tensor (``epilogue``), so no program reads a row that it has updated.
        t_mean, t_std = _chunked_row_stats(CIJ, rows64, row_ok, scc, C, BLOCK_M, BLOCK_C, FAST_VAR)
        x_mean, x_std = _chunked_row_stats(X, x_off, row_ok, sxc, C, BLOCK_M, BLOCK_C, FAST_VAR)
    else:
        cc = tl.arange(0, C)
        # center_norm: LayerNorm over the channel axis of the contraction output, channel-major [C, M].
        t = tl.load(CIJ + cc[None, :].to(tl.int64) * scc + rows64[:, None], mask=row_ok[:, None],
                    other=0.0).to(tl.float32)
        mean = tl.sum(t, 1) / C
        if FAST_VAR:
            var = tl.sum(t * t, 1) / C - mean * mean
        else:
            dev = t - mean[:, None]
            var = tl.sum(dev * dev, 1) / C
        t = (t - mean[:, None]) / tl.sqrt(var + LAYER_NORM_EPS)[:, None]
        t = t * tl.load(CEN_SCALE + cc).to(tl.float32)[None, :] + tl.load(CEN_OFFSET + cc).to(tl.float32)[None, :]
        t = t.to(WOUT.dtype.element_ty)
        # The gate reads the normalized input again rather than a stored copy.
        xn = _layer_norm_rows(X, x_off, row_ok, sxc, LN_SCALE, LN_OFFSET, cc, C,
                              FAST_VAR).to(WGATE.dtype.element_ty)
    # Stream the output channels in blocks, so only [C, BLOCK_N] weight slices are resident.
    for n0 in range(0, C, BLOCK_N):
        nn = n0 + tl.arange(0, BLOCK_N)
        if CHUNKED:
            proj = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
            gate = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
            for c0 in range(0, C, BLOCK_C):
                kc = c0 + tl.arange(0, BLOCK_C)
                tc = _chunk_normalized(CIJ, rows64, row_ok, scc, kc, t_mean, t_std, CEN_SCALE,
                                       CEN_OFFSET).to(WOUT.dtype.element_ty)
                xc = _chunk_normalized(X, x_off, row_ok, sxc, kc, x_mean, x_std, LN_SCALE,
                                       LN_OFFSET).to(WGATE.dtype.element_ty)
                wo = tl.load(WOUT + kc[:, None] * swo_i + nn[None, :] * swo_o)
                wg = tl.load(WGATE + kc[:, None] * swg_i + nn[None, :] * swg_o)
                if IEEE:
                    proj = tl.dot(tc, wo, proj, input_precision="ieee")
                    gate = tl.dot(xc, wg, gate, input_precision="ieee")
                else:
                    proj = tl.dot(tc, wo, proj)
                    gate = tl.dot(xc, wg, gate)
        else:
            wo = tl.load(WOUT + cc[:, None] * swo_i + nn[None, :] * swo_o)
            wg = tl.load(WGATE + cc[:, None] * swg_i + nn[None, :] * swg_o)
            if IEEE:
                proj = tl.dot(t, wo, input_precision="ieee")
                gate = tl.dot(xn, wg, input_precision="ieee")
            else:
                proj = tl.dot(t, wo)
                gate = tl.dot(xn, wg)
        proj = proj.to(OUT.dtype.element_ty).to(tl.float32)
        gate = gate.to(OUT.dtype.element_ty).to(tl.float32)
        y = (proj * tl.sigmoid(gate)).to(OUT.dtype.element_ty)
        if HAS_RES:
            # OUT may be X. This program read its whole rows above, and no other program reads them.
            r = tl.load(X + x_off[:, None] + nn[None, :] * sxc, mask=row_ok[:, None], other=0.0)
            y = (r.to(tl.float32) + y.to(tl.float32)).to(OUT.dtype.element_ty)
        tl.store(OUT + o_off[:, None] + nn[None, :] * soc, y, mask=row_ok[:, None])


@triton.jit
def _contract_kernel(A, B, OUT, M, N, K, sab, sam, sak, sbb, sbk, sbn, sob, som, son,
                     BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr, BLOCK_K: tl.constexpr, GROUP_M: tl.constexpr,
                     IEEE: tl.constexpr):
    # Every program sums over k in the same order, one BLOCK_K slice after the next, whatever M and N
    # are. An element's value then depends only on its own row of A and column of B, so a band of rows
    # or columns gives the same bits as the whole product.
    pid = tl.program_id(0)
    batch = tl.program_id(1).to(tl.int64)
    num_m = tl.cdiv(M, BLOCK_M)
    num_n = tl.cdiv(N, BLOCK_N)
    group = GROUP_M * num_n
    first_m = (pid // group) * GROUP_M
    size_m = min(num_m - first_m, GROUP_M)
    pid_m = first_m + (pid % group) % size_m
    pid_n = (pid % group) // size_m
    rm = pid_m * BLOCK_M + tl.arange(0, BLOCK_M)
    rn = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    rk = tl.arange(0, BLOCK_K)
    a_ptr = A + batch * sab + rm[:, None].to(tl.int64) * sam + rk[None, :].to(tl.int64) * sak
    b_ptr = B + batch * sbb + rk[:, None].to(tl.int64) * sbk + rn[None, :].to(tl.int64) * sbn
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        kk = k0 + rk
        a = tl.load(a_ptr, mask=(rm[:, None] < M) & (kk[None, :] < K), other=0.0)
        b = tl.load(b_ptr, mask=(kk[:, None] < K) & (rn[None, :] < N), other=0.0)
        if IEEE:
            acc = tl.dot(a, b, acc, input_precision="ieee")
        else:
            acc = tl.dot(a, b, acc)
        a_ptr += BLOCK_K * sak
        b_ptr += BLOCK_K * sbk
    o_ptr = OUT + batch * sob + rm[:, None].to(tl.int64) * som + rn[None, :].to(tl.int64) * son
    tl.store(o_ptr, acc.to(OUT.dtype.element_ty), mask=(rm[:, None] < M) & (rn[None, :] < N))


def project(x, ln_scale, ln_offset, glu, mask, *, fast_variance, block_m=constants.TRIMUL_PROJECT_BLOCK_M,
            block_n=constants.TRIMUL_PROJECT_BLOCK_N, num_warps=constants.TRIMUL_NUM_WARPS, out=None):
    """``x`` [A, B, C] and ``mask`` [A, B], any strides; ``glu`` [C, 2, Nout] gate first. ``fast_variance`` selects
    the variance of the input LayerNorm (``_layer_norm_rows``).

    Returns the masked sigmoid GLU channel-major, ``[Nout, A * B]``, in ``out`` when given: a tensor of that
    shape with unit stride along its second axis, for example some columns of a wider operand.
    """
    a, b, c = x.shape
    n_out = glu.shape[2]
    block_m, block_n, num_stages = fp32_launch(x.dtype, block_m, block_n)
    chunked = trimul_chunked(c)
    if n_out % block_n:
        raise ValueError("Nout must be a multiple of block_n")
    m = a * b
    if out is None:
        out = torch.empty((n_out, m), device=x.device, dtype=x.dtype)
    elif tuple(out.shape) != (n_out, m) or out.stride(1) != 1 or out.dtype != x.dtype:
        raise ValueError(f"out must be a {x.dtype} tensor of shape {(n_out, m)} with unit stride along its rows, "
                         f"got {out.dtype} {tuple(out.shape)} with strides {out.stride()}")
    launch_kernel(_project_kernel, (triton.cdiv(m, block_m),), x.device, x, ln_scale.float().contiguous(),
                  ln_offset.float().contiguous(), glu, mask, out, m, b, n_out, *x.stride(), *mask.stride(),
                  *glu.stride(), out.stride(0), C=c, BLOCK_M=block_m, BLOCK_N=block_n,
                  IEEE=x.dtype == torch.float32, FAST_VAR=fast_variance, CHUNKED=chunked,
                  BLOCK_C=constants.TRIMUL_CHANNEL_CHUNK, num_warps=num_warps, num_stages=num_stages)
    return out


@functools.lru_cache(maxsize=None)
def contract_tiles(device: torch.device) -> dict:
    """The contraction's tile for 16-bit operands on ``device``: fixed per GPU, never per shape.

    A GPU with at least the shared memory of an RTX 4090 takes the large tile, and any other GPU the small
    tile. ``constants.py`` holds the tiles and their measurements (``TRIMUL_SMALL_TILES``)."""
    if device.type != "cuda":
        return constants.TRIMUL_SMALL_TILES
    smem = torch.cuda.get_device_properties(device).shared_memory_per_block_optin
    if smem >= constants.RTX_4090_SHARED_MEMORY:
        return constants.TRIMUL_LARGE_TILES
    return constants.TRIMUL_SMALL_TILES


def contract(a, b, out=None):
    """``out[z] = a[z] @ b[z]`` for ``a`` [Z, M, K] and ``b`` [Z, K, N], any strides, float32 sums.

    The order of the sum over K does not depend on M or N, so a band of rows of ``a`` or of columns
    of ``b`` gives the bits of the same rows or columns of the whole product.
    """
    z, m, k = a.shape
    n = b.shape[2]
    if b.shape[:2] != (z, k):
        raise ValueError(f"a {tuple(a.shape)} and b {tuple(b.shape)} do not chain")
    if out is None:
        out = torch.empty((z, m, n), device=a.device, dtype=a.dtype)
    ieee = a.dtype == torch.float32
    t = constants.TRIMUL_FP32_TILES if ieee else contract_tiles(a.device)
    grid = (triton.cdiv(m, t["block_m"]) * triton.cdiv(n, t["block_n"]), z)
    launch_kernel(_contract_kernel, grid, a.device, a, b, out, m, n, k, *a.stride(), *b.stride(),
                  *out.stride(), BLOCK_M=t["block_m"], BLOCK_N=t["block_n"], BLOCK_K=t["block_k"],
                  GROUP_M=constants.TRIMUL_GROUP_M, IEEE=ieee, num_warps=t["num_warps"],
                  num_stages=t["num_stages"])
    return out


def epilogue(cij, x, ln_scale, ln_offset, center_scale, center_offset, w_out, w_gate, out, residual, *,
             fast_variance, block_m=constants.TRIMUL_EPILOGUE_BLOCK_M, block_n=constants.TRIMUL_EPILOGUE_BLOCK_N,
             num_warps=constants.TRIMUL_NUM_WARPS):
    """``cij`` [C, A * B] channel-major; ``x`` and ``out`` [A, B, C], any strides.

    Writes the gated, projected update into ``out``, plus ``x`` when ``residual``. ``out`` may be ``x``.
    ``fast_variance`` selects the variance of both LayerNorms, the channel one and the input one.

    The chunked kernel (C above ``TRIMUL_CHANNEL_CHUNK``) reads each row of ``x`` again for every block of output
    channels. So when ``out`` shares ``x``'s memory, it writes ``TRIMUL_CHUNKED_EPILOGUE_ROWS`` rows at a time into
    a scratch tensor, and then copies them into ``out``.
    """
    c, m = cij.shape
    a, b = x.shape[:2]
    block_m, block_n, num_stages = fp32_launch(x.dtype, block_m, block_n)
    chunked = trimul_chunked(c)
    if c % block_n or cij.stride(1) != 1:
        raise ValueError("C must be a multiple of block_n, and cij contiguous along its rows")
    scales = (ln_scale.float().contiguous(), ln_offset.float().contiguous(), center_scale.float().contiguous(),
              center_offset.float().contiguous())

    def launch(cij_rows, x_rows, out_rows):
        launch_kernel(_epilogue_kernel, (triton.cdiv(cij_rows.shape[1], block_m),), x.device, cij_rows, x_rows,
                      *scales, w_out, w_gate, out_rows, cij_rows.shape[1], b, cij_rows.stride(0), *x_rows.stride(),
                      *w_out.stride(), *w_gate.stride(), *out_rows.stride(), C=c, BLOCK_M=block_m, BLOCK_N=block_n,
                      IEEE=x.dtype == torch.float32, HAS_RES=residual, FAST_VAR=fast_variance, CHUNKED=chunked,
                      BLOCK_C=constants.TRIMUL_CHANNEL_CHUNK, num_warps=num_warps, num_stages=num_stages)

    if not (chunked and out.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()):
        launch(cij, x, out)
        return out
    outer = max(1, constants.TRIMUL_CHUNKED_EPILOGUE_ROWS // b)
    scratch = torch.empty((min(outer, a), b, c), device=x.device, dtype=out.dtype)
    for a0 in range(0, a, outer):
        a1 = min(a0 + outer, a)
        launch(cij[:, a0 * b:a1 * b], x[a0:a1], scratch[:a1 - a0])
        out[a0:a1].copy_(scratch[:a1 - a0])
    del scratch
    return out

