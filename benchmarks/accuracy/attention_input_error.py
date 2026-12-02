"""Measure rounded attention inputs against recorded BF16 and captured float32 references.

Cells retain their masks, recorded arithmetic and per-vector error definition. Rule B bounds
the median and 99.9th percentile by 1.25 times the bias null; rule 7 bounds the median and
worst vector by 10 times the corresponding input null. Capture checks remain mandatory.
Rows identify the reference, input null, seed, record and reader revision.
Arms, null construction and commands: benchmarks/accuracy/README-numerical.md.
"""

from __future__ import annotations

import argparse
import csv
import fnmatch
import json
import math
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.accuracy.attention_inputs_verdict import (
    FTZ,
    LOG2E,
    _exp2,
    _f32,
    dump_cells,
    m2,
    reference,
    scores,
    staged_bias,
)
from benchmarks.accuracy.operation_error import per_vector_errors
from benchmarks.run.gate_status import commit
from benchmarks.run.update_margin_probe import NODES

F32 = torch.float32
KEY_GROUP, SLOT, TOKEN_BLOCK = 32, (128, 32), 64
# the INT4 codes' groups: keys of the bias, channels of q and k
INT4_GROUPS = (8, 16, 32)
INT8_TOP, INT4_TOP, E4M3_MAX, E5M2_MAX = 127.0, 7.0, 448.0, 57344.0
RULE_B_BAR, RULE_7_BAR = 1.25, 10.0
RULE_B_TAIL, RULE_7_TAIL = "p999", "worst"
TAILS = ("worst", "p999", "p99")
STATS = (*TAILS, "median")
EVERY_INPUT = "q+k+v+bias"
# each null's inputs and its seed count
NULLS = {"bias": 10, "q+k": 10, "q+k+v": 10, "v": 3, "k": 3, "bias+k": 3, EVERY_INPUT: 3}
INPUT_IDS = {"q": 0, "k": 1, "v": 2, "bias": 3}
# the files of benchmarks/accuracy/ whose code makes the rows (:func:`unclean_sources`)
SOURCES = ("attention_input_error.py", "attention_inputs_verdict.py", "operation_error.py")
CAPTURED = ("q", "k", "v", "bias")
# a row's reference: float32 attention on the stored BF16 inputs (the rules') or on the float32 capture
FROZEN, TRUE = "bf16", "float32"
# BF16's real error on a null's inputs, and gate 39's P19 band for it over the null's mean
REAL, REAL_BAND = "bf16_real", (0.8, 1.25)


def _scale_per(values, code=1.0):
    """Bytes per value of a code of ``code`` bytes, 8 bits by default, with one 4-byte scale or pair for each
    ``values(n, d)`` values."""
    return lambda n, d: code + 4.0 / values(n, d)


# the forms of q and k before a code: the text of an arm's encoder
QK_FORMS = {"C": "", "M": ", mean valid key removed from k", "H": ", Hadamard rotation",
            "MH": ", mean valid key removed and a Hadamard rotation"}


# name: (inputs, format, encoder, group, bytes per value at bucket n and d channels, the null that judges it)
ARMS = {
    "kept": ("none", "bf16", "M2 on the stored inputs", "", lambda n, d: 2.0, ""),
    "int8_r1": ("bias", "int8", "min-anchored, BF16 minimum and step rounded to nearest, masked keys in", "1x32",
                _scale_per(lambda n, d: 32), "bias"),
    "int8_directed": ("bias", "int8", "min-anchored, BF16 minimum and step by directed rounding, masked keys out",
                      "1x32", _scale_per(lambda n, d: 32), "bias"),
    "int8_directed_1x16": ("bias", "int8", "min-anchored, BF16 minimum and step by directed rounding, masked keys "
                           "out", "1x16", _scale_per(lambda n, d: 16), "bias"),
    "int8_fp32_pair": ("bias", "int8", "min-anchored, FP32 minimum and step, masked keys out", "1x32",
                       lambda n, d: 1.0 + 8.0 / 32, "bias"),
    "int8_max_anchored": ("bias", "int8", "max-anchored, BF16 maximum and step rounded up, masked keys out", "1x32",
                          _scale_per(lambda n, d: 32), "bias"),
    "e4m3_slot": ("bias", "e4m3", "FP32 scale at the group's largest magnitude", "128x32",
                  _scale_per(lambda n, d: 128 * 32), "bias"),
    "e4m3_1x32": ("bias", "e4m3", "FP32 scale at the group's largest magnitude", "1x32", _scale_per(lambda n, d: 32),
                  "bias"),
    "e5m2_slot": ("bias", "e5m2", "FP32 scale at the group's largest magnitude", "128x32",
                  _scale_per(lambda n, d: 128 * 32), "bias"),
    "e5m2_1x32": ("bias", "e5m2", "FP32 scale at the group's largest magnitude", "1x32", _scale_per(lambda n, d: 32),
                  "bias"),
    "bf16_staged": ("bias", "bf16", "the bias over the scale rounded to BF16", "", lambda n, d: 2.0, "bias"),
    "exact": ("q+k", "float32", "mean valid key removed and a Hadamard rotation, no rounding", "",
              lambda n, d: 4.0, ""),
    "C-int8": ("q+k", "int8", "symmetric, FP32 scale", "64 tokens x d", _scale_per(lambda n, d: 64 * d), "q+k"),
    "C-e4m3": ("q+k", "e4m3", "FP32 scale", "64 tokens x d", _scale_per(lambda n, d: 64 * d), "q+k"),
    "C-e4m3-row": ("q+k", "e4m3", "FP32 scale", "row and head", _scale_per(lambda n, d: n * d), "q+k"),
    "M-int8": ("q+k", "int8", "symmetric, FP32 scale, mean valid key removed from k", "64 tokens x d",
               _scale_per(lambda n, d: 64 * d), "q+k"),
    "M-e4m3": ("q+k", "e4m3", "FP32 scale, mean valid key removed from k", "64 tokens x d",
               _scale_per(lambda n, d: 64 * d), "q+k"),
    "H-int8": ("q+k", "int8", "symmetric, FP32 scale, Hadamard rotation", "64 tokens x d",
               _scale_per(lambda n, d: 64 * d), "q+k"),
    "H-e4m3": ("q+k", "e4m3", "FP32 scale, Hadamard rotation", "64 tokens x d", _scale_per(lambda n, d: 64 * d),
               "q+k"),
    "MH-int8": ("q+k", "int8", "symmetric, FP32 scale, mean valid key removed and a Hadamard rotation",
                "64 tokens x d", _scale_per(lambda n, d: 64 * d), "q+k"),
    "MH-e4m3": ("q+k", "e4m3", "FP32 scale, mean valid key removed and a Hadamard rotation", "64 tokens x d",
                _scale_per(lambda n, d: 64 * d), "q+k"),
    "B8": ("q+k+v+P", "e4m3", "FP32 scale; P times 448 in E4M3", "row and head", _scale_per(lambda n, d: n * d),
           "q+k+v"),
    "B8-bf16-P": ("q+k+v", "e4m3", "FP32 scale; P in BF16", "row and head", _scale_per(lambda n, d: n * d), "q+k+v"),
    "token-e4m3": ("q+k+v+P", "e4m3", "FP32 scale; P times 448 in E4M3", "token", _scale_per(lambda n, d: d),
                   "q+k+v"),
    "PV8": ("v+P", "e4m3", "FP32 scale; P times 448 in E4M3", "64 tokens x d", _scale_per(lambda n, d: 64 * d), "v"),
    "MH-int8+PV8": ("q+k+v+P", "int8 q k, e4m3 v P", "as MH-int8 and PV8", "64 tokens x d",
                    _scale_per(lambda n, d: 64 * d), "q+k+v"),
    "MH-e4m3+PV8": ("q+k+v+P", "e4m3", "as MH-e4m3 and PV8", "64 tokens x d", _scale_per(lambda n, d: 64 * d),
                    "q+k+v"),
    "k8": ("k", "int8", "symmetric, FP32 scale over the valid tokens", "64 tokens x d",
           _scale_per(lambda n, d: 64 * d), "k"),
    "S6a": ("bias+k", "int8", "int8_directed bias and k8", "1x32", _scale_per(lambda n, d: 32), "bias+k"),
    "S6a-max": ("bias+k", "int8", "int8_max_anchored bias and k8", "1x32", _scale_per(lambda n, d: 32), "bias+k"),
}
# INT4: the max-anchored bias in 16 codes, and q and k as the INT8 arms with codes -7 to 7, in groups of channels
ARMS.update({f"int4_max_anchored_1x{g}": ("bias", "int4", "max-anchored, 16 codes, BF16 maximum and step rounded up, "
                                          "masked keys out", f"1x{g}", _scale_per(lambda n, d, g=g: g, 0.5), "bias")
             for g in INT4_GROUPS})
ARMS.update({f"{form}-int4-64x{g}": ("q+k", "int4", f"symmetric, -7 to 7, FP32 scale{text}", f"64 tokens x {g} channels",
                                     _scale_per(lambda n, d, g=g: TOKEN_BLOCK * min(g, d), 0.5), "q+k")
             for form, text in QK_FORMS.items() for g in INT4_GROUPS})
# the arms that round the scores' q and k: (the form, the code or None, channels in a group or None for all)
QK_CODES = {"exact": ("MH", None, None), **{f"{form}-{code}": (form, code, None) for form in QK_FORMS
                                             for code in ("int8", "e4m3")},
            **{f"{form}-int4-64x{g}": (form, "int4", g) for form in QK_FORMS for g in INT4_GROUPS}}
# a combined arm's bias code, which rule B judges alone
BIAS_CODE = {"S6a": "int8_directed", "S6a-max": "int8_max_anchored"}
COLUMNS = ["target", "tokens", "bucket", "pass", "layer", "node", "arm", "inputs", "format", "encoder", "group",
           "bytes_per_value", "null_inputs", "seed", "worst", "p999", "p99", "median", "mean", "vectors", "job",
           "record_commit", "commit", "device", "basis", "reference"]


# ------------------------------------------------------------------ the codes


def round_float(x, mantissa_bits, min_exponent, largest):
    """``x`` rounded to the nearest value, ties to even, of a binary float with ``mantissa_bits`` stored bits, the
    smallest normal exponent ``min_exponent`` (subnormals below it) and the largest finite value ``largest``, at which
    it saturates. In float64, back in ``x``'s dtype."""
    xd = x.double()
    ax = xd.abs()
    e = torch.clamp(torch.floor(torch.log2(ax.clamp_min(1e-300))), min=min_exponent)
    ulp = torch.pow(2.0, e - mantissa_bits)
    r = torch.clamp(torch.round(ax / ulp) * ulp, max=largest)  # torch.round rounds half to even
    return (torch.sign(xd) * r).to(x.dtype)


def e4m3(x):
    return round_float(x, 3, -6, E4M3_MAX)


def e5m2(x):
    return round_float(x, 2, -14, E5M2_MAX)


FP8 = {"e4m3": (e4m3, E4M3_MAX), "e5m2": (e5m2, E5M2_MAX)}


def bf16_nearest(x):
    return x.to(torch.bfloat16).float()


def bf16_floor(x):
    """The largest BF16 value at most ``x``, by truncation of the float32 bits."""
    bits = x.contiguous().view(torch.int32)
    trunc = bits & torch.tensor(-65536, dtype=torch.int32)
    t = trunc.view(F32)
    return torch.where((x < 0) & (t != x), (trunc + 65536).view(F32), t)


def bf16_ceil(x):
    return -bf16_floor(-x)


def bf16_ulp(x):
    """The spacing of BF16 values at ``x``: ``2^(e - 8)`` for ``|x|`` in ``[2^(e - 1), 2^e)``, 0 at 0."""
    e = torch.frexp(x.abs().clamp_min(1e-30)).exponent
    return torch.where(x == 0, torch.zeros_like(x), torch.ldexp(torch.ones_like(x), e - 8))


def bf16_noise(x, seed):
    """``x + u ulp_BF16(x)``, ``u`` uniform on [-0.5, 0.5) from numpy's generator seeded with ``seed``."""
    u = torch.from_numpy(np.random.default_rng(seed).random(tuple(x.shape), dtype=np.float32)) - 0.5
    return x + u * bf16_ulp(x)


def groups(x, gq, gk):
    """``[H, N, M]`` as ``[H, N / gq, gq, M / gk, gk]``, zero padded, and the shape that :func:`ungroup` needs."""
    h, n, m = x.shape
    nq, nk = -(-n // gq) * gq, -(-m // gk) * gk
    return F.pad(x, (0, nk - m, 0, nq - n)).view(h, nq // gq, gq, nk // gk, gk), (h, n, m, nq, nk)


def ungroup(b, shape):
    h, n, m, nq, nk = shape
    return b.reshape(h, nq, nk)[:, :n, :m].contiguous()


def group_range(b, valid_k, m, gk):
    """Each group's minimum and maximum ``[H, Nq, 1, Nk, 1]`` of :func:`groups`'s ``b``. With ``valid_k`` ``[M]``, over
    the valid keys only, and 0 for a group with none."""
    if valid_k is None:
        return b.amin(dim=(2, 4), keepdim=True), b.amax(dim=(2, 4), keepdim=True)
    vk = F.pad(valid_k, (0, -(-m // gk) * gk - m), value=False).view(1, 1, 1, -1, gk)
    lo = torch.where(vk, b, torch.full_like(b, float("inf"))).amin(dim=(2, 4), keepdim=True)
    hi = torch.where(vk, b, torch.full_like(b, float("-inf"))).amax(dim=(2, 4), keepdim=True)
    none = torch.isinf(lo)
    return torch.where(none, torch.zeros_like(lo), lo), torch.where(none, torch.zeros_like(hi), hi)


def int8_min_anchored(x, gq, gk, pair, valid_k=None):
    """``x [H, N, M]`` in 256 codes for each group of ``gq`` by ``gk``: ``lo + code step``, back in float32.

    ``pair`` stores ``(lo, step)``: ``"r1"``, the first CPU reading's, BF16 to nearest after ``lo - |lo| 2^-8`` and
    ``step (1 + 2^-7)``; ``"directed"``, BF16 with ``lo`` rounded down and ``step`` up by exact directed rounding; or
    ``"fp32"``, float32 with ``step`` rounded up until it covers the group."""
    b, shape = groups(x, gq, gk)
    lo, hi = group_range(b, valid_k, x.shape[2], gk)
    if pair == "fp32":
        lo_s, step = lo, ((hi - lo) / 255.0).clamp_min(1e-30)
        step = torch.where(lo_s + 255.0 * step < hi, torch.nextafter(step, torch.full_like(step, math.inf)), step)
    elif pair == "r1":
        lo_s = bf16_nearest(lo - lo.abs() * 2.0 ** -8)
        step = bf16_nearest(((hi - lo_s) / 255.0).clamp_min(1e-30) * (1 + 2.0 ** -7))
    elif pair == "directed":
        lo_s = bf16_floor(lo)
        step = bf16_ceil(((hi - lo_s) / 255.0).clamp_min(1e-30))
        for _ in range(4):  # cover the group in float32 arithmetic
            short = lo_s + 255.0 * step < hi
            if not bool(short.any()):
                break
            step = torch.where(short, bf16_ceil(step * (1 + 2.0 ** -8)), step)
    else:
        raise NotImplementedError(f"no INT8 pair {pair!r}")
    if not (bool((lo_s <= lo).all()) and bool((lo_s + 255.0 * step >= hi - 1e-6 * (hi.abs() + lo.abs()) - 1e-30).all())):
        raise ValueError(f"the {pair} pair does not cover its groups")
    codes = torch.clamp(torch.round((b - lo_s) / step), 0, 255)
    return ungroup(codes * step + lo_s, shape)


def max_anchored(x, gq, gk, top, valid_k=None):
    """``x [H, N, M]`` of BF16 values in ``top + 1`` codes for each group, counted down from the group maximum, which
    BF16 keeps exactly: ``hi - code step``, with ``step`` in BF16 rounded up until it covers the group."""
    b, shape = groups(x, gq, gk)
    lo, hi = group_range(b, valid_k, x.shape[2], gk)
    if not bool((bf16_nearest(hi) == hi).all()):
        raise ValueError("the max-anchored code takes BF16 values")
    step = bf16_ceil(((hi - lo) / top).clamp_min(1e-30))
    for _ in range(4):
        short = hi - top * step > lo
        if not bool(short.any()):
            break
        step = torch.where(short, bf16_ceil(step * (1 + 2.0 ** -8)), step)
    codes = torch.clamp(torch.round((hi - b) / step), 0, top)
    return ungroup(hi - codes * step, shape)


def int8_max_anchored(x, gq, gk, valid_k=None):
    """:func:`max_anchored` in 256 codes."""
    return max_anchored(x, gq, gk, 255.0, valid_k)


def int4_max_anchored(x, gq, gk, valid_k=None):
    """:func:`max_anchored` in 16 codes."""
    return max_anchored(x, gq, gk, 15.0, valid_k)


def fp8_groups(x, gq, gk, fmt):
    """``x [H, N, M]`` in E4M3 or E5M2 with one scale for each group, its largest magnitude at the format's largest
    value, back in float32."""
    rnd, top = FP8[fmt]
    b, shape = groups(x, gq, gk)
    s = b.abs().amax(dim=(2, 4), keepdim=True).clamp_min(1e-30) / top
    return ungroup(rnd(b / s) * s, shape)


def token_blocks(x, block, code, valid_t=None, channels=None):
    """``x [b, H, N, D]`` with one scale for each block of ``block`` tokens by ``channels`` channels, all ``D`` by
    default and at most: symmetric INT8 (``code`` ``"int8"``, -127 to 127), symmetric INT4 (``"int4"``, -7 to 7) or
    E4M3. With ``valid_t`` ``[N]``, the scale reads the valid tokens only."""
    b, h, n, d = x.shape
    g = d if channels is None else min(channels, d)
    top = {"int8": INT8_TOP, "int4": INT4_TOP, "e4m3": E4M3_MAX}[code]
    npad = -(-n // block) * block
    xb = F.pad(x, (0, 0, 0, npad - n)).view(b, h, npad // block, block, d // g, g)
    ab = xb.abs()
    if valid_t is not None:
        ab = ab * F.pad(valid_t, (0, npad - n), value=False).view(1, 1, -1, block, 1, 1)
    s = ab.amax(dim=(3, 5), keepdim=True).clamp_min(1e-30) / top
    y = e4m3(xb / s) if code == "e4m3" else torch.clamp(torch.round(xb / s), -top, top)
    return (y * s).view(b, h, npad, d)[:, :, :n]


def e4m3_per(x, dims):
    """``x`` in E4M3 with one scale for each slice over ``dims``."""
    s = x.abs().amax(dim=dims, keepdim=True).clamp_min(1e-30) / E4M3_MAX
    return e4m3(x / s) * s


def hadamard(n):
    """The orthonormal Hadamard matrix of order ``n``, a power of 2."""
    h = torch.ones(1, 1)
    while h.shape[0] < n:
        h = torch.cat([torch.cat([h, h], 1), torch.cat([h, -h], 1)], 0)
    return h / math.sqrt(n)


def p_bf16(p):
    return p.to(torch.bfloat16).float()


def p_e4m3(p):
    return e4m3(p * E4M3_MAX) / E4M3_MAX


def m2_p(s, vf, c, chunk, p_round=p_bf16):
    """The reader's :func:`m2` with ``p_round`` in place of P's BF16 rounding."""
    kp = s.shape[-1]
    vf = F.pad(vf, (0, 0, 0, kp - vf.shape[2]))
    m_run = torch.full(s.shape[:-1], float("-inf"), dtype=F32)
    acc_o = torch.zeros(s.shape[:-1] + (vf.shape[-1],), dtype=F32)
    acc_l = torch.zeros(s.shape[:-1], dtype=F32)
    for c0 in range(0, kp, chunk):
        sc = s[..., c0:c0 + chunk]
        old, new = m_run, torch.maximum(m_run, sc.amax(-1))
        grow = (new - old) * c > 0.0
        alpha = torch.where(grow, _exp2((old - new) * c), torch.ones_like(old))
        m_run = torch.where(grow, new, old)
        acc_o, acc_l = acc_o * alpha[..., None], acc_l * alpha
        neg = torch.where(m_run == float("-inf"), torch.zeros_like(m_run), -m_run * c)
        x = (sc.double() * c + neg.double()[..., None]).float()
        p = _exp2(x)
        p = p_round(torch.where(p < FTZ, torch.zeros_like(p), p))
        acc_o = acc_o + torch.einsum("bhqk,bhkd->bhqd", p, vf[:, :, c0:c0 + chunk])
        acc_l = acc_l + p.sum(-1)
    return (acc_o * (1.0 / acc_l)[..., None]).to(torch.bfloat16).float()


# ------------------------------------------------------------------ one cell


def drawn(x, name, seed, row0):
    """:func:`bf16_noise` on each sampled row of ``x [b, H, N, D]``, seeded with ``(seed, input, row)``."""
    return torch.stack([bf16_noise(x[i], (seed, INPUT_IDS[name], row0 + i)) for i in range(x.shape[0])])


def summary(errors):
    e = errors.double()
    return dict(worst=float(e.max()), p999=float(torch.quantile(e, 0.999)), p99=float(torch.quantile(e, 0.99)),
                median=float(errors.median()), mean=float(e.mean()), vectors=int(e.numel()))


def selection(names=None):
    """The arms that a run reads, ``kept``, the arms of ``names`` (all of :data:`ARMS` by default) and a combined
    arm's bias code, and the nulls that judge them, ``{null: seeds}``. Every arm reads all of :data:`NULLS`."""
    if names is None:
        return set(ARMS), dict(NULLS)
    arms = {"kept", *names, *(BIAS_CODE[a] for a in names if a in BIAS_CODE)}
    return arms, {null: count for null, count in NULLS.items() if any(ARMS[a][5] == null for a in arms)}


def read_cell(q, k, v, bias, key_mask, seq_mask, *, chunk_keys, key_tile, rows_per_step=2, arms=None, wide=None):
    """The arms of :func:`selection` of ``arms`` and the seeds of their nulls in one cell. ``q``, ``k`` and ``v``
    ``[R, H, N, D]`` and ``bias`` ``[H, N, N]`` are BF16, ``key_mask`` ``[R, N]`` and ``seq_mask`` ``[N]`` bool.
    Returns ``({arm or (null, seed): summary}, steps)``, with ``steps`` the row steps whose ``kept`` arm kept the
    reader's ``m2`` bits. A null seed's draws do not depend on the arms.

    ``wide``, the float32 capture ``{input: tensor}`` of the same inputs, adds each key against the true reference,
    keyed ``(TRUE, key)``, and BF16's real error on each null's inputs, keyed ``(REAL, null)``: ``kept`` against
    float32 attention with those inputs from the capture and the others stored."""
    wanted, nulls = selection(arms)
    rows, heads, n, dims = q.shape
    scale = dims ** -0.5
    c = _f32(scale * LOG2E)
    biasf = bias.float()
    staged = staged_bias(biasf, scale)
    seq = seq_mask.to(torch.bool)
    codes = {
        "int8_r1": lambda: int8_min_anchored(staged, 1, KEY_GROUP, "r1"),
        "int8_directed": lambda: int8_min_anchored(staged, 1, KEY_GROUP, "directed", valid_k=seq),
        "int8_directed_1x16": lambda: int8_min_anchored(staged, 1, 16, "directed", valid_k=seq),
        "int8_fp32_pair": lambda: int8_min_anchored(staged, 1, KEY_GROUP, "fp32", valid_k=seq),
        "int8_max_anchored": lambda: staged_bias(int8_max_anchored(biasf, 1, KEY_GROUP, valid_k=seq), scale),
        "e4m3_slot": lambda: fp8_groups(staged, *SLOT, "e4m3"),
        "e4m3_1x32": lambda: fp8_groups(staged, 1, KEY_GROUP, "e4m3"),
        "e5m2_slot": lambda: fp8_groups(staged, *SLOT, "e5m2"),
        "e5m2_1x32": lambda: fp8_groups(staged, 1, KEY_GROUP, "e5m2"),
        "bf16_staged": lambda: bf16_nearest(staged),
        **{f"int4_max_anchored_1x{g}": (lambda g=g: staged_bias(int4_max_anchored(biasf, 1, g, valid_k=seq), scale))
           for g in INT4_GROUPS},
    }
    biases = {name: code() for name, code in codes.items() if name in wanted}
    bias_seeds = max((count for name, count in nulls.items() if "bias" in name.split("+")), default=0)
    noisy_bias = {seed: staged_bias(bf16_noise(biasf, (seed, INPUT_IDS["bias"])), scale) for seed in range(bias_seeds)}
    had = hadamard(dims)
    errors, steps = {}, 0
    for r0 in range(0, rows, rows_per_step):
        r1 = min(r0 + rows_per_step, rows)
        qf, kf, vf = q[r0:r1].float(), k[r0:r1].float(), v[r0:r1].float()
        keep = key_mask[r0:r1].to(torch.bool)
        want = reference(qf, kf, vf, biasf, keep, scale)
        refs = {}
        if wide is not None:  # float32 attention with each null's inputs from the capture, all of them for TRUE
            stored = {"q": qf, "k": kf, "v": vf, "bias": biasf}
            capture = {name: wide[name] if name == "bias" else wide[name][r0:r1] for name in CAPTURED}
            for null in dict.fromkeys((*nulls, EVERY_INPUT)):
                on = null.split("+")
                refs[null] = reference(*((capture if name in on else stored)[name] for name in CAPTURED), keep, scale)

        def run(qa, ka, st=staged, va=vf, p_round=p_bf16):
            return m2_p(scores(torch.einsum("bhqd,bhkd->bhqk", qa, ka), st, keep, key_tile), va, c, chunk_keys,
                        p_round)

        s = scores(torch.einsum("bhqd,bhkd->bhqk", qf, kf), staged, keep, key_tile)
        outs = {"kept": m2_p(s, vf, c, chunk_keys)}
        if not torch.equal(outs["kept"], m2(s, vf, c, chunk_keys)):
            raise AssertionError("m2_p with P in BF16 differs from the reader's m2")
        steps += 1
        v8 = token_blocks(vf, TOKEN_BLOCK, "e4m3") if wanted & {"PV8", "MH-int8+PV8", "MH-e4m3+PV8"} else None
        if "PV8" in wanted:
            outs["PV8"] = m2_p(s, v8, c, chunk_keys, p_e4m3)
        del s
        for name, st in biases.items():
            outs[name] = run(qf, kf, st)
        kc = kf - kf[:, :, seq].mean(dim=2, keepdim=True)
        q_h, k_h, kc_h = qf @ had, kf @ had, kc @ had
        forms = {"C": (qf, kf), "M": (qf, kc), "H": (q_h, k_h), "MH": (q_h, kc_h)}
        for name, (form, code, channels) in QK_CODES.items():
            if name not in wanted and f"{name}+PV8" not in wanted:
                continue
            qa, ka = forms[form]
            if code is not None:
                qa, ka = (token_blocks(t, TOKEN_BLOCK, code, channels=channels) for t in (qa, ka))
            sa = scores(torch.einsum("bhqd,bhkd->bhqk", qa, ka), staged, keep, key_tile)
            if name in wanted:
                outs[name] = m2_p(sa, vf, c, chunk_keys)
            if f"{name}+PV8" in wanted:
                outs[f"{name}+PV8"] = m2_p(sa, v8, c, chunk_keys, p_e4m3)
        if "C-e4m3-row" in wanted:
            outs["C-e4m3-row"] = run(e4m3_per(qf, (2, 3)), e4m3_per(kf, (2, 3)))
        if wanted & {"B8", "B8-bf16-P"}:
            q8, k8, v8r = (e4m3_per(t, (2, 3)) for t in (qf, kf, vf))
            s8 = scores(torch.einsum("bhqd,bhkd->bhqk", q8, k8), staged, keep, key_tile)
            if "B8" in wanted:
                outs["B8"] = m2_p(s8, v8r, c, chunk_keys, p_e4m3)
            if "B8-bf16-P" in wanted:
                outs["B8-bf16-P"] = m2_p(s8, v8r, c, chunk_keys)
            del s8
        if "token-e4m3" in wanted:
            outs["token-e4m3"] = run(e4m3_per(qf, (3,)), e4m3_per(kf, (3,)), va=e4m3_per(vf, (3,)), p_round=p_e4m3)
        k8 = token_blocks(kf, TOKEN_BLOCK, "int8", valid_t=seq)
        for name, st in (("k8", staged), ("S6a", biases.get("int8_directed")),
                         ("S6a-max", biases.get("int8_max_anchored"))):
            if name in wanted:
                outs[name] = run(qf, k8, st)
        for seed in range(max(nulls.values(), default=0)):
            noisy = {"q": drawn(qf, "q", seed, r0), "k": drawn(kf, "k", seed, r0), "v": drawn(vf, "v", seed, r0)}
            for null, count in nulls.items():
                if seed >= count:
                    continue
                on = null.split("+")
                outs[(null, seed)] = run(noisy["q"] if "q" in on else qf, noisy["k"] if "k" in on else kf,
                                         noisy_bias[seed] if "bias" in on else staged,
                                         noisy["v"] if "v" in on else vf)
        valid = seq[None].expand(r1 - r0, n)

        def error(got, ref):
            return per_vector_errors(got.transpose(1, 2).flatten(-2), ref.transpose(1, 2).flatten(-2), valid)

        for key, got in outs.items():
            errors.setdefault(key, []).append(error(got, want))
            if refs:
                errors.setdefault((TRUE, key), []).append(error(got, refs[EVERY_INPUT]))
        for null in nulls if refs else ():
            errors.setdefault((REAL, null), []).append(error(outs["kept"], refs[null]))
        del want, outs, refs
    return {key: summary(torch.cat(parts)) for key, parts in errors.items()}, steps


# ------------------------------------------------------------------ the records


def unclean_sources(paths=None):
    """The files of ``paths`` that git calls untracked or modified, or all of them outside a checkout. By default the
    files of :data:`SOURCES`, which make the rows: the commit that ``git describe --dirty`` names ignores an untracked
    file, so a run refuses while one of them is not committed."""
    paths = [Path(p) for p in paths] if paths is not None else [Path(__file__).resolve().parent / n for n in SOURCES]
    env = {key: value for key, value in os.environ.items() if key not in ("GIT_DIR", "GIT_WORK_TREE", "GIT_INDEX_FILE")}
    got = subprocess.run(["git", "-C", str(paths[0].parent), "status", "--porcelain", "--untracked-files=all", "--",
                          *map(str, paths)], capture_output=True, text=True, env=env)
    if got.returncode != 0:
        return [str(p) for p in paths]
    return [line[3:] for line in got.stdout.splitlines()]


def write_csv(path, rows):
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)


def capture_counts(capture, stored):
    """``(values, mismatches, finer)`` of the float32 ``capture`` of the BF16 tensor ``stored``: its values, those
    whose rounding to BF16 misses ``stored``'s bits, and those that differ from ``stored``, none for a plain
    upcast."""
    if capture.dtype != F32 or stored.dtype != torch.bfloat16 or capture.shape != stored.shape:
        raise ValueError(f"a float32 capture of a BF16 tensor of one shape, got {capture.dtype} "
                         f"{tuple(capture.shape)} and {stored.dtype} {tuple(stored.shape)}")
    mismatches = int((capture.to(torch.bfloat16).view(torch.int16) != stored.view(torch.int16)).sum())
    return capture.numel(), mismatches, int((capture != stored.float()).sum())


def read_records(folder, rows_per_step=2, out=None, emit=print, arms=None):
    """The rows of every record with a dump in ``folder``, written to ``out`` after each cell, and the run's checks:
    ``(rows, checks)`` with the cells read, the row steps whose ``kept`` arm kept the reader's ``m2`` bits and, for
    each cell with the float32 capture, its :func:`capture_counts` summed over the inputs. A capture that misses a
    stored bit stops the run with ``ValueError``. ``arms`` names the arms to read (:func:`selection`)."""
    paths = sorted(p for p in Path(folder).glob("*_record.json")
                   if "dump" in json.loads(p.read_text()).get("files", {}))
    if not paths:
        raise FileNotFoundError(f"no record with a dump in {folder}")
    rows, checks, here = [], {"cells": 0, "steps": 0, "capture": {}}, commit()
    for path in paths:
        entry, cells = dump_cells(path)
        target = entry.get("complex", path.stem)
        for (p, layer, node), cell in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1], NODES.index(kv[0][2]))):
            if isinstance(cell, float):
                emit(f"REFUSED {target} pass {p} layer {layer} {node}: the flash step on the dumped inputs differs "
                     f"from the node's output by {cell:g}")
                continue
            start = time.time()
            wide = {name: cell[f"{name}_float32"] for name in CAPTURED} if "q_float32" in cell else None
            if wide is not None:
                counts = [capture_counts(wide[name], cell[name]) for name in CAPTURED]
                checks["capture"][(target, p, layer, node)] = total = tuple(map(sum, zip(*counts, strict=True)))
                if total[1]:
                    raise ValueError(f"the float32 capture of {target} pass {p} layer {layer} {node} misses the "
                                     f"stored BF16 bits in {total[1]} of {total[0]} values")
            got, steps = read_cell(cell["q"], cell["k"], cell["v"], cell["bias"], cell["key_mask"], cell["seq_mask"],
                                   chunk_keys=entry["chunk_keys"], key_tile=entry["running_max_keys"],
                                   rows_per_step=rows_per_step, arms=arms, wide=wide)
            checks["cells"] += 1
            checks["steps"] += steps
            bucket, dims = cell["q"].shape[2], cell["q"].shape[3]
            base = dict(target=target, tokens=entry.get("tokens"), bucket=bucket, layer=layer, node=node,
                        job=entry.get("slurm_job", ""), record_commit=entry.get("commit", ""), commit=here,
                        device="cpu", basis="recomputed", **{"pass": p})
            for key, stats in got.items():
                frame = FROZEN
                if isinstance(key, tuple) and key[0] == TRUE:
                    frame, key = TRUE, key[1]
                if isinstance(key, tuple) and key[0] == REAL:
                    frame, null = TRUE, key[1]
                    row = dict(base, arm=REAL, inputs=null, format="bf16", encoder="kept against float32 attention "
                               "with these inputs from the float32 capture", group="", bytes_per_value="",
                               null_inputs=null, seed="", **stats)
                elif isinstance(key, tuple):
                    null, seed = key
                    row = dict(base, arm="null", inputs=null, format="bf16 noise", encoder="x + u ulp_BF16(x)",
                               group="", bytes_per_value="", null_inputs=null, seed=seed, **stats)
                else:
                    inputs, fmt, encoder, group, per_value, null = ARMS[key]
                    row = dict(base, arm=key, inputs=inputs, format=fmt, encoder=encoder, group=group,
                               bytes_per_value=round(per_value(bucket, dims), 6), null_inputs=null, seed="", **stats)
                rows.append(dict(row, reference=frame))
            if out is not None:
                write_csv(out, rows)
            emit(f"read {target} pass {p} layer {layer} {node}: {time.time() - start:.0f} s")
    return rows, checks


def load_rows(path):
    """The rows of a ``--rows`` file, with the statistics as numbers."""
    with open(path, newline="") as handle:
        rows = list(csv.DictReader(handle))
    for row in rows:
        for key in (*STATS, "mean"):
            row[key] = float(row[key])
        row["seed"] = int(row["seed"]) if row["seed"] != "" else ""
    return rows


# ------------------------------------------------------------------ the verdicts


def by_cell(rows, frame=FROZEN):
    """``{cell: {"arms": {arm: row}, "nulls": {null: {seed: row}}, "real": {null: row}}}`` of the rows whose
    reference is ``frame``, a cell keyed by target, pass, layer and node. A row of a file without the column
    ``reference`` reads the stored BF16 inputs."""
    cells = {}
    for row in rows:
        if row.get("reference", FROZEN) != frame:
            continue
        cell = cells.setdefault((row["target"], int(row["pass"]), int(row["layer"]), row["node"]),
                                {"arms": {}, "nulls": {}, "real": {}})
        if row["arm"] == "null":
            cell["nulls"].setdefault(row["inputs"], {})[int(row["seed"])] = row
        elif row["arm"] == REAL:
            cell["real"][row["inputs"]] = row
        else:
            cell["arms"][row["arm"]] = row
    return cells


def null_mean(cell, null, stat):
    return statistics.fmean(row[stat] for row in cell["nulls"][null].values())


def _span(values):
    return f"{min(values):.4g} to {max(values):.4g}"


def held_out(cells, null, bar):
    """Each seed of ``null`` against the mean of its other seeds: ``{stat: (over the bar, seed-cells, largest)}`` and
    the tail statistic that it selects, or None."""
    out = {}
    for stat in STATS:
        ratios = []
        for cell in cells.values():
            seeds = cell["nulls"][null]
            for seed, row in seeds.items():
                ratios.append(row[stat] / statistics.fmean(r[stat] for s, r in seeds.items() if s != seed))
        out[stat] = (sum(r > bar for r in ratios), len(ratios), max(ratios))
    return out, next((stat for stat in TAILS if out[stat][0] == 0), None)


def rule(cells, arm, null, tail, bar):
    """``(passes, cells, tail ratios, median ratios)`` of ``arm`` against the mean of ``null``'s seeds: a cell passes
    when both ratios are at most ``bar``."""
    tails = [cell["arms"][arm][tail] / null_mean(cell, null, tail) for cell in cells.values()]
    medians = [cell["arms"][arm]["median"] / null_mean(cell, null, "median") for cell in cells.values()]
    return sum(t <= bar and m <= bar for t, m in zip(tails, medians, strict=True)), len(tails), tails, medians


def verdicts(rows):
    """One dict for each line of the printout: :func:`frame_lines` of the rules' rows. Rows of the true reference
    add :func:`real_lines` and :func:`frame_lines` of their own, as context: each ``id`` and ``line`` then opens with
    ``context float32 reference``, and no dict holds a ``state``."""
    cells = by_cell(rows)
    out = frame_lines(cells)
    true = by_cell(rows, TRUE)
    if true:
        out += real_lines(cells, true)
        for got in frame_lines(true):
            got = {key: value for key, value in got.items() if key != "state"}
            out.append(dict(got, id=f"context float32 reference, {got['id']}",
                            line=f"context float32 reference, {got['line']}"))
    return out


def real_lines(frozen, true):
    """Gate 39's P19 reading: BF16's real error on each null's inputs over the null's mean, in each cell with both,
    at the median and, for the null on the bias, at the 99.9th percentile. ``inside`` counts the cells in
    :data:`REAL_BAND` at each statistic, and the line names the cells outside it."""
    lo, hi = REAL_BAND
    out = []
    for null in NULLS:
        keys = [key for key in frozen if key in true and null in true[key]["real"] and null in frozen[key]["nulls"]]
        if not keys:
            continue
        parts, inside = [], {}
        for stat in ("median", "p999") if null == "bias" else ("median",):
            ratios = {key: true[key]["real"][null][stat] / null_mean(frozen[key], null, stat) for key in keys}
            outside = [f"{' '.join(map(str, key))} at {r:.4g}" for key, r in ratios.items() if not lo <= r <= hi]
            inside[stat] = len(keys) - len(outside)
            parts.append(f"{stat} {_span(list(ratios.values()))}, inside {lo:g} to {hi:g} in {inside[stat]} of "
                         f"{len(keys)}" + (f" (outside: {'; '.join(outside)})" if outside else ""))
        id_ = f"real over null on {null}"
        out.append({"id": id_, "line": f"{id_}: " + ". ".join(parts), "inside": inside, "cells": len(keys)})
    return out


def frame_lines(cells):
    """One dict for each line of the printout of one reference's ``cells`` (:func:`by_cell`): ``id``, ``line`` and,
    for a rule, ``passes``, ``cells`` and ``state`` (``pass`` when the arm meets its bars in every cell, and a
    combined arm's bias code meets rule B in every cell, whose count ``passes_bias_code`` gives)."""
    arms = [a for a in ARMS if all(a in cell["arms"] for cell in cells.values())]
    out = []

    def add(id_, line, **extra):
        out.append({"id": id_, "line": f"{id_}: {line}", **extra})

    for null in NULLS:
        if not all(null in cell["nulls"] for cell in cells.values()):
            continue
        bar = RULE_B_BAR if null == "bias" else RULE_7_BAR
        frozen = RULE_B_TAIL if null == "bias" else RULE_7_TAIL
        got, selected = held_out(cells, null, bar)
        seeds = len(next(iter(cells.values()))["nulls"][null])
        parts = "; ".join(f"{stat} {got[stat][0]} of {got[stat][1]} over, largest {got[stat][2]:.4g}" for stat in STATS)
        add(f"held out, null on {null}", f"{seeds} seeds, each against the mean of the others, bar {bar:g}: {parts}. "
            f"It selects {selected or 'no quantile'}"
            + ("" if selected == frozen else f"; the gate decides at {frozen}"), selected=selected, counts=got)
    def present(null):
        return all(null in cell["nulls"] for cell in cells.values())

    for arm in arms:
        null = ARMS[arm][5]
        if not null or not present(null):
            continue
        if null == "bias":
            n, total, tails, medians = rule(cells, arm, "bias", RULE_B_TAIL, RULE_B_BAR)
            n99, _, tails99, _ = rule(cells, arm, "bias", "p99", RULE_B_BAR)
            n10, _, worst, _ = rule(cells, arm, "bias", "worst", RULE_7_BAR)
            per_value = next(iter(cells.values()))["arms"][arm]["bytes_per_value"]
            add(f"rule B {arm}", f"{ARMS[arm][1]}, {ARMS[arm][3] or 'whole'}, {per_value} bytes per value: p99.9 {_span(tails)}, median {_span(medians)} times the null on the bias, passes {n} of "
                f"{total}: {'pass' if n == total else 'fail'}. At p99: {_span(tails99)}, passes {n99} of {total}. "
                f"Worst {_span(worst)}. At rule 7's bar of 10 on worst and median: {n10} of {total}",
                passes=n, cells=total, state="pass" if n == total else "fail", passes_p99=n99, passes_bar10=n10)
        else:
            frames = [null] + [x for x in ("q+k+v", EVERY_INPUT)
                               if x != null and (arm == "PV8" or x == EVERY_INPUT) and present(x)]
            for i, frame in enumerate(frames):
                n, total, worst, medians = rule(cells, arm, frame, RULE_7_TAIL, RULE_7_BAR)
                alone = sum(w <= RULE_7_BAR for w in worst)
                text = (f"worst {_span(worst)}, median {_span(medians)} times the null on {frame}, passes {n} of "
                        f"{total} (worst alone {alone})")
                if i > 0:  # a context frame gives counts, and no verdict
                    add(f"context {arm} on {frame}", text, passes=n, cells=total, frame=frame, passes_worst=alone)
                    continue
                state, code = "pass" if n == total else "fail", {}
                if arm in BIAS_CODE and BIAS_CODE[arm] in arms and present("bias"):
                    # a combined arm passes when it meets rule 7 and its bias code alone meets rule B
                    code = {"passes_bias_code": rule(cells, BIAS_CODE[arm], "bias", RULE_B_TAIL, RULE_B_BAR)[0]}
                    state = "pass" if n == total and code["passes_bias_code"] == total else "fail"
                    text += f"; its bias code {BIAS_CODE[arm]} passes rule B in {code['passes_bias_code']} of {total}"
                add(f"rule 7 {arm}", f"{text}: {state}", passes=n, cells=total, state=state, frame=frame,
                    passes_worst=alone, **code)
    pairs = [(EVERY_INPUT, "q+k"), (EVERY_INPUT, "q+k+v"), ("q+k+v", "q+k")]
    for a, b in pairs:
        if all(a in cell["nulls"] and b in cell["nulls"] for cell in cells.values()):
            spans = {stat: _span([null_mean(cell, a, stat) / null_mean(cell, b, stat) for cell in cells.values()])
                     for stat in ("worst", "median")}
            add(f"null on {a} over null on {b}", f"worst {spans['worst']}, median {spans['median']}")
    if "kept" in arms and all(EVERY_INPUT in cell["nulls"] for cell in cells.values()):
        over = {key: null_mean(cell, EVERY_INPUT, "worst") / cell["arms"]["kept"]["worst"] for key, cell in cells.items()}
        top = max(over, key=over.get)
        seeds = [row["worst"] / cells[top]["arms"]["kept"]["worst"] for row in cells[top]["nulls"][EVERY_INPUT].values()]
        add("null on every input over kept", f"worst {_span(list(over.values()))}; in {' '.join(map(str, top))} the "
            f"seeds read {_span(seeds)}")
    if "exact" in arms:
        ratios = [cell["arms"]["exact"]["worst"] / cell["arms"]["kept"]["worst"] for cell in cells.values()]
        add("check exact", f"the rotation with no rounding over kept at the worst vector: {_span(ratios)}",
            largest=max(ratios))
    return out


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("records", nargs="?", help="the record job's records/ folder")
    parser.add_argument("--rows", help="write the rows here, after each cell")
    parser.add_argument("--from-rows", help="print the verdicts of a rows file and run nothing")
    parser.add_argument("--rows-per-step", type=int, default=2, help="sampled rows at a time, for the memory")
    parser.add_argument("--threads", type=int, help="torch's CPU threads")
    parser.add_argument("--arms", nargs="+", metavar="PATTERN",
                        help="read only the arms that these shell patterns match, and the nulls that judge them")
    parser.add_argument("--unclean", action="store_true",
                        help="run while git does not hold the code: the rows name an unclean commit, scratch only")
    args = parser.parse_args(argv)
    if (args.records is None) == (args.from_rows is None):
        parser.error("give RECORDS or --from-rows")
    arms = None
    if args.arms:
        arms = [a for a in ARMS if any(fnmatch.fnmatchcase(a, p) for p in args.arms)]
        if not all(any(fnmatch.fnmatchcase(a, p) for a in ARMS) for p in args.arms):
            parser.error(f"--arms {' '.join(args.arms)}: a pattern matches no arm")
    if args.threads:
        torch.set_num_threads(args.threads)
    if args.from_rows:
        rows, checks = load_rows(args.from_rows), None
    else:
        unclean = unclean_sources()
        if unclean and not args.unclean:
            print(f"refused: the rows would name a commit that does not hold {', '.join(unclean)} (untracked or "
                  "modified). Commit first.", file=sys.stderr)
            return 1
        if unclean:
            print(f"UNCLEAN RUN: the rows name commit {commit()}, which does not hold {', '.join(unclean)}. The rows "
                  "are scratch: rerun after the commit.", file=sys.stderr, flush=True)
        rows, checks = read_records(args.records, args.rows_per_step, out=args.rows,
                                    emit=lambda line: print(line, file=sys.stderr, flush=True), arms=arms)
    print("\n".join(v["line"] for v in verdicts(rows)))
    if checks is None and any(row.get("reference", FROZEN) == TRUE for row in rows):
        print("check capture: not run, as --from-rows reads no record")
    if checks is not None:
        print(f"check kept: m2_p kept the reader's m2 bits in all {checks['steps']} row steps of {checks['cells']} "
              "cells")
        if checks["capture"]:
            values, mismatches, finer = map(sum, zip(*checks["capture"].values(), strict=True))
            missed = [" ".join(map(str, key)) for key, (_, m, _) in checks["capture"].items() if m]
            share = min(f / v for v, _, f in checks["capture"].values())
            print(f"check capture: in {len(checks['capture'])} cells, {mismatches} of {values} float32 values miss the "
                  f"stored BF16 bits when rounded to BF16{' (' + '; '.join(missed) + ')' if missed else ''}, and "
                  f"{finer} differ from the stored values, at least {share:.4f} of each cell's")
    return 0


if __name__ == "__main__":
    sys.exit(main())
