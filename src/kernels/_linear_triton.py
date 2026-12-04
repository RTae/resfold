"""The Triton programs behind ``fused_linear``. Import only through that module.

Rows are addressed in two levels, ``row = outer * INNER + inner``, so a band of rows or a band of
columns of the pair grid is read and written in place without a copy.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl

from src.kernels import constants
from src.kernels._triton_common import fp32_launch, launch_kernel


@triton.jit
def _row_offsets(rows, INNER, s_outer, s_inner):
    rows64 = rows.to(tl.int64)
    return (rows64 // INNER) * s_outer + (rows64 % INNER) * s_inner


@triton.jit
def _normalized_chunk(X, x_off, row_ok, SCALE, OFFSET, mean, inv, c0, sxc,
                      C: tl.constexpr, BLOCK_C: tl.constexpr, DTYPE: tl.constexpr,
                      HAS_SCALE: tl.constexpr, HAS_OFFSET: tl.constexpr):
    cc = c0 + tl.arange(0, BLOCK_C)
    c_ok = cc < C
    x = tl.load(X + x_off[:, None] + cc[None, :] * sxc, mask=row_ok[:, None] & c_ok[None, :],
                other=0.0).to(tl.float32)
    xn = inv[:, None] * (x - mean[:, None])
    if HAS_SCALE:
        scale = tl.load(SCALE + cc, mask=c_ok, other=0.0)
        xn = xn * scale[None, :]
    if HAS_OFFSET:
        offset = tl.load(OFFSET + cc, mask=c_ok, other=0.0)
        xn = xn + offset[None, :]
    return tl.where(c_ok[None, :], xn, 0.0).to(DTYPE)


@triton.jit
def _ln_linear_kernel(X, SCALE, OFFSET, W, BIAS, OUT, M, INNER, NOUT, eps,
                      sxo, sxi, sxc, swk, swn, soo, soi, son,
                      C: tl.constexpr, BLOCK_C: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                      HAS_SCALE: tl.constexpr, HAS_OFFSET: tl.constexpr,
                      HAS_BIAS: tl.constexpr, FAST_VAR: tl.constexpr, IEEE: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    x_off = _row_offsets(rows, INNER, sxo, sxi)
    o_off = _row_offsets(rows, INNER, soo, soi)
    # LayerNorm statistics in float32, over chunks of BLOCK_C channels.
    total = tl.zeros([BLOCK_M], tl.float32)
    total_sq = tl.zeros([BLOCK_M], tl.float32)
    for c0 in range(0, C, BLOCK_C):
        cc = c0 + tl.arange(0, BLOCK_C)
        x = tl.load(X + x_off[:, None] + cc[None, :] * sxc, mask=row_ok[:, None] & (cc < C)[None, :],
                    other=0.0).to(tl.float32)
        total += tl.sum(x, 1)
        total_sq += tl.sum(x * x, 1)
    mean = total / C
    if FAST_VAR:
        var = total_sq / C - mean * mean
    else:
        dev = tl.zeros([BLOCK_M], tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            x = tl.load(X + x_off[:, None] + cc[None, :] * sxc, mask=row_ok[:, None] & (cc < C)[None, :],
                        other=0.0).to(tl.float32)
            d = tl.where((cc < C)[None, :], x - mean[:, None], 0.0)
            dev += tl.sum(d * d, 1)
        var = dev / C
    inv = tl.rsqrt(var + eps)
    if C <= BLOCK_C:
        # Narrow rows: one normalized tile feeds every output block.
        xn = _normalized_chunk(X, x_off, row_ok, SCALE, OFFSET, mean, inv, 0, sxc, C, BLOCK_C, W.dtype.element_ty,
                               HAS_SCALE=HAS_SCALE, HAS_OFFSET=HAS_OFFSET)
    for n0 in range(0, NOUT, BLOCK_N):
        nn = n0 + tl.arange(0, BLOCK_N)
        n_ok = nn < NOUT
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for c0 in range(0, C, BLOCK_C):
            cc = c0 + tl.arange(0, BLOCK_C)
            if C > BLOCK_C:
                xn = _normalized_chunk(X, x_off, row_ok, SCALE, OFFSET, mean, inv, c0, sxc, C, BLOCK_C,
                                       W.dtype.element_ty, HAS_SCALE=HAS_SCALE, HAS_OFFSET=HAS_OFFSET)
            w = tl.load(W + cc[:, None] * swk + nn[None, :] * swn, mask=(cc < C)[:, None] & n_ok[None, :],
                        other=0.0)
            if IEEE:
                acc += tl.dot(xn, w, input_precision="ieee")
            else:
                acc += tl.dot(xn, w)
        y = acc.to(OUT.dtype.element_ty)
        if HAS_BIAS:
            b = tl.load(BIAS + nn, mask=n_ok, other=0.0).to(tl.float32)
            y = (y.to(tl.float32) + b[None, :]).to(OUT.dtype.element_ty)
        tl.store(OUT + o_off[:, None] + nn[None, :].to(tl.int64) * son, y, mask=row_ok[:, None] & n_ok[None, :])


@triton.jit
def _gated_chunk(ACT, G, rows64, row_ok, k0, som, sok, sgm, sgk, K: tl.constexpr, BLOCK_K: tl.constexpr,
                 HAS_GATE: tl.constexpr):
    kk = k0 + tl.arange(0, BLOCK_K)
    tile_ok = row_ok[:, None] & (kk < K)[None, :]
    o = tl.load(ACT + rows64[:, None] * som + kk[None, :] * sok, mask=tile_ok, other=0.0)
    if HAS_GATE:
        # Round as the unfused path does: sigmoid to the input dtype, then the product.
        g = tl.load(G + rows64[:, None] * sgm + kk[None, :] * sgk, mask=tile_ok, other=0.0).to(tl.float32)
        s = tl.sigmoid(g).to(ACT.dtype.element_ty).to(tl.float32)
        o = (o.to(tl.float32) * s).to(ACT.dtype.element_ty)
    return o


@triton.jit
def _gated_projection_kernel(ACT, G, W, RES, OUT, M, INNER, NOUT,
                             som, sok, sgm, sgk, swk, swn, sro, sri, srn, soo, soi, son,
                             K: tl.constexpr, BLOCK_K: tl.constexpr, BLOCK_M: tl.constexpr, BLOCK_N: tl.constexpr,
                             HAS_GATE: tl.constexpr, HAS_RES: tl.constexpr, IEEE: tl.constexpr):
    rows = tl.program_id(0) * BLOCK_M + tl.arange(0, BLOCK_M)
    row_ok = rows < M
    rows64 = rows.to(tl.int64)
    r_off = _row_offsets(rows, INNER, sro, sri)
    o_off = _row_offsets(rows, INNER, soo, soi)
    if K <= BLOCK_K:
        o = _gated_chunk(ACT, G, rows64, row_ok, 0, som, sok, sgm, sgk, K, BLOCK_K, HAS_GATE)
    for n0 in range(0, NOUT, BLOCK_N):
        nn = n0 + tl.arange(0, BLOCK_N)
        n_ok = nn < NOUT
        acc = tl.zeros([BLOCK_M, BLOCK_N], tl.float32)
        for k0 in range(0, K, BLOCK_K):
            kk = k0 + tl.arange(0, BLOCK_K)
            if K > BLOCK_K:
                o = _gated_chunk(ACT, G, rows64, row_ok, k0, som, sok, sgm, sgk, K, BLOCK_K, HAS_GATE)
            w = tl.load(W + kk[:, None] * swk + nn[None, :] * swn, mask=(kk < K)[:, None] & n_ok[None, :],
                        other=0.0)
            if IEEE:
                acc += tl.dot(o, w, input_precision="ieee")
            else:
                acc += tl.dot(o, w)
        y = acc.to(OUT.dtype.element_ty)
        out_ok = row_ok[:, None] & n_ok[None, :]
        if HAS_RES:
            r = tl.load(RES + r_off[:, None] + nn[None, :] * srn, mask=out_ok, other=0.0).to(tl.float32)
            y = (r + y.to(tl.float32)).to(OUT.dtype.element_ty)
        tl.store(OUT + o_off[:, None] + nn[None, :].to(tl.int64) * son, y, mask=out_ok)


def _chunk(width):
    """The input channels of one step: ``width`` rounded up to a power of two, then clamped to the sizes
    that ``tl.dot`` takes and to ``LINEAR_MAX_CHUNK``."""
    return max(constants.DOT_MIN_SIZE, min(constants.LINEAR_MAX_CHUNK, triton.next_power_of_2(width)))


def ln_linear(x, scale, offset, weight, bias, out, eps, fast_variance, block_m=constants.LINEAR_BLOCK_M,
              block_n=constants.LINEAR_BLOCK_N, num_warps=constants.LINEAR_NUM_WARPS):
    """``x`` and ``out`` are ``[A, B, *]`` with any strides. ``weight`` is ``[C, Nout]``."""
    a, b, c = x.shape
    n_out = weight.shape[1]
    block_c = _chunk(c)
    block_m, block_n, num_stages = fp32_launch(x.dtype, block_m, block_n)
    block_n = max(constants.DOT_MIN_SIZE, min(block_n, triton.next_power_of_2(n_out)))
    m = a * b
    scale_arg = scale.float().contiguous() if scale is not None else x
    offset_arg = offset.float().contiguous() if offset is not None else x
    bias_arg = bias.contiguous() if bias is not None else weight
    args = (x, scale_arg, offset_arg, weight,
            bias_arg, out, m, b, n_out, float(eps),
            x.stride(0), x.stride(1), x.stride(2), *weight.stride(), out.stride(0), out.stride(1), out.stride(2))
    kwargs = dict(C=c, BLOCK_C=block_c, BLOCK_M=block_m, BLOCK_N=block_n,
                  HAS_SCALE=scale is not None, HAS_OFFSET=offset is not None, HAS_BIAS=bias is not None,
                  FAST_VAR=fast_variance, IEEE=x.dtype == torch.float32, num_warps=num_warps, num_stages=num_stages)
    launch_kernel(_ln_linear_kernel, (triton.cdiv(m, block_m),), x.device, *args, **kwargs)
    return out


def gated_projection(o, gate, weight, residual, out, block_m=constants.LINEAR_BLOCK_M,
                     block_n=constants.LINEAR_BLOCK_N, num_warps=constants.LINEAR_NUM_WARPS):
    """``o`` and ``gate`` are ``[M, K]``; ``residual`` and ``out`` are ``[A, B, Nout]`` with ``A * B = M``."""
    m, k = o.shape
    n_out = weight.shape[1]
    a, b, _ = out.shape
    block_k = _chunk(k)
    block_m, block_n, num_stages = fp32_launch(o.dtype, block_m, block_n)
    block_n = max(constants.DOT_MIN_SIZE, min(block_n, triton.next_power_of_2(n_out)))
    gate_arg = gate if gate is not None else o
    gate_strides = gate.stride() if gate is not None else (0, 0)
    res_arg = residual if residual is not None else out
    res_strides = residual.stride() if residual is not None else (0, 0, 0)
    args = (o, gate_arg, weight, res_arg, out, m, b, n_out, *o.stride(), *gate_strides, *weight.stride(),
            *res_strides, *out.stride())
    kwargs = dict(K=k, BLOCK_K=block_k, BLOCK_M=block_m, BLOCK_N=block_n, HAS_GATE=gate is not None,
                  HAS_RES=residual is not None, IEEE=o.dtype == torch.float32, num_warps=num_warps,
                  num_stages=num_stages)
    launch_kernel(_gated_projection_kernel, (triton.cdiv(m, block_m),), o.device, *args, **kwargs)
    return out
