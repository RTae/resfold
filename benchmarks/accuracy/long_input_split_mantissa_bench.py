"""Long-Input Peak Memory & Speed Scaling Benchmark (2k, 4k, 8k, 10k) for Trunk Z and Diffusion L.

Measures real GPU peak memory (``torch.cuda.max_memory_allocated`` primary, ``max_memory_reserved``
secondary) and wall-clock speed scaling across ``N in {2048, 4096, 8192, 10240}`` for accuracy-passing
formats only, with zero edits to ``src/``:

Part A — Trunk ``Z`` (real AF3 layer-0 ``pairformer_block``, ``FastPolicy(bf16, triton, 128, 256)``,
starting from real AF3 ``evoformer_embedding`` inputs on the same 4 PDB complexes as Part B):
  1. ``bf16_resident``     : GPU-resident BF16 ``Z`` via ``src.stacks.gpu.pairformer_iteration``
  2. ``bf16_host_offload`` : Pinned host BF16 ``Z`` via ``src.stacks.host.pairformer_stack(..., chained=True)``
  3. ``mxfp8_i4lo``        : ``SplitMantissaPairStream`` — GPU ``MXFP8 E4M3 1x32`` (132 B/pair) +
                             pinned host ``INT4 1x32`` (72 B/pair) + fused Triton pack/unpack
  4. ``int4_i8lo``         : ``SplitMantissaPairStream`` — GPU ``INT4 1x32`` (72 B/pair) +
                             pinned host ``INT8 1x32`` (136 B/pair) + fused Triton pack/unpack

Part B — Diffusion ``L`` (real production ``Model.sample_diffusion`` on the same 4 real PDB complexes
``L1`` 2048, ``9rvy`` 4096, ``9Z6Z`` padded to 8192, ``9QX1`` padded to 10240):
  1. ``bf16_resident``     : ``cache_dtype=torch.bfloat16, offload_whole=True, host_logits=False, cuda_graph=True``
                             (with clean OOM fallback to ``cuda_graph=False`` if capture OOMs)
  2. ``bf16_host_offload`` : ``cache_dtype=torch.bfloat16, offload_whole=True, host_logits=True, cuda_graph=True``
  3. ``packed_int4``       : ``packed_cache="int4", offload_whole=True, cuda_graph=True``
  4. ``packed_u2max_3d``   : ``packed_cache="u2max-3d", offload_whole=True, cuda_graph=False``
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from collections.abc import Iterator, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402

from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate53_cpu_gpu_coexec_probe import (  # noqa: E402
    configure_and_verify_cpu_threads,
    read_cpu_info,
    read_gpu_hw_state,
)
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.buckets import bucket_sizes, pad_inputs  # noqa: E402
from src.models.af3.evoformer import evoformer_embedding  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model, msa_pass_permutations  # noqa: E402
from src.models.af3.templates import template_channels  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.ops.weights import (  # noqa: E402
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH  # noqa: E402
from src.runtime.host_grid import BandRing, HostGrid, band_bounds, ring_buffers  # noqa: E402
from src.runtime.memory import close_pair  # noqa: E402
from src.runtime.packed_logits import PackedLogitSession  # noqa: E402
from src.runtime.pair_stream import PairStream  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as gpu_stacks  # noqa: E402
from src.stacks import host as host_stacks  # noqa: E402
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights  # noqa: E402

GIB = float(1024**3)
MIB = float(1024**2)

PAIR_CHANNELS = 128
GROUP_SIZE = 32
NUM_GROUPS = PAIR_CHANNELS // GROUP_SIZE  # 4
E4M3_MAX = 448.0
FP16_MAX = 65504.0
INT4_QMAX = 7.0
INT8_QMAX = 127.0
INT4_BIAS = 7
INT8_BIAS = 128
UE8M0_MIN = 1
UE8M0_MAX = 254
SCALE_FLOOR_LO = 1e-8
AMAX_FLOOR_MXFP8 = 1e-12
TRITON_BLOCK_P = 32

# Byte layouts per token pair (C = 128 = 4 groups of 32 channels).
SPLIT_FORMAT_BYTES: dict[str, tuple[int, int]] = {
    "mxfp8_i4lo": (132, 72),  # GPU: 128B E4M3 + 4B UE8M0 | Host: 64B INT4 + 8B (4x FP16) scales
    "int4_i8lo": (72, 136),   # GPU: 64B INT4 + 8B (4x FP16) | Host: 128B INT8 + 8B (4x FP16) scales
}

TRUNK_MODES = ("bf16_resident", "bf16_host_offload", "mxfp8_i4lo", "int4_i8lo")
DIFFUSION_ARMS = ("bf16_resident", "bf16_host_offload", "packed_int4", "packed_u2max_3d")


@dataclass(frozen=True)
class LongTargetSpec:
    """Real PDB complex input specification and padded run bucket shared by Part A and Part B."""

    key: str
    name: str
    path: str
    target_n: int


LONG_TARGETS: dict[str, LongTargetSpec] = {
    "2k": LongTargetSpec(
        key="2k",
        name="L1",
        path="run/accuracy_long_20260924/features/L1/7uxt-assembly1_seed-1_batch.pkl.zst",
        target_n=2048,
    ),
    "4k": LongTargetSpec(
        key="4k",
        name="9rvy",
        path="bench_v2/tier1_inputs_20261002/complexes/9rvy/9rvy_seed-1_batch.pkl.zst",
        target_n=4096,
    ),
    "8k": LongTargetSpec(
        key="8k",
        name="9Z6Z",
        path="long_input/run_whole/features/9Z6Z/9z6z_seed-1_batch.pkl.zst",
        target_n=8192,
    ),
    "10k": LongTargetSpec(
        key="10k",
        name="9QX1",
        path="long_input/run_whole/features/9QX1/9qx1_seed-1_batch.pkl.zst",
        target_n=10240,
    ),
}

_TRITON_KERNELS: dict[str, object] = {}


# ------------------------------------------------------------------ Split-mantissa band pack/unpack


def _check_split_mode(mode: str) -> tuple[int, int]:
    if mode not in SPLIT_FORMAT_BYTES:
        raise ValueError(f"mode must be one of {tuple(SPLIT_FORMAT_BYTES)}, got {mode!r}")
    return SPLIT_FORMAT_BYTES[mode]


def _check_backend(backend: str, tensor: torch.Tensor) -> None:
    if backend not in ("torch", "triton"):
        raise ValueError(f"backend must be 'torch' or 'triton', got {backend!r}")
    if backend == "triton" and tensor.device.type != "cuda":
        raise RuntimeError(
            f"backend='triton' requires CUDA tensors, got {tensor.device}; refusing silent fallback"
        )


def _check_band_tensors(
    band: torch.Tensor,
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    mode: str,
) -> tuple[int, int]:
    hi_bytes, lo_bytes = _check_split_mode(mode)
    if band.ndim != 3 or band.shape[2] != PAIR_CHANNELS or band.dtype != torch.bfloat16 or not band.is_contiguous():
        raise ValueError(
            f"band must be contiguous bfloat16 [D0, D1, {PAIR_CHANNELS}], "
            f"got {band.dtype} {tuple(band.shape)}, contiguous={band.is_contiguous()}"
        )
    d0, d1, _ = band.shape
    if d0 < 1 or d1 < 1:
        raise ValueError(f"band spatial dimensions must be positive, got {(d0, d1)}")
    if z_hi_slice.ndim != 3 or tuple(z_hi_slice.shape) != (d0, d1, hi_bytes) or z_hi_slice.dtype != torch.uint8:
        raise ValueError(
            f"z_hi_slice must be uint8 {(d0, d1, hi_bytes)}, got {z_hi_slice.dtype} {tuple(z_hi_slice.shape)}"
        )
    if z_hi_slice.stride(2) != 1:
        raise ValueError(f"z_hi_slice last-dim stride must be 1, got {z_hi_slice.stride()}")
    if (
        z_lo_band.ndim != 3
        or tuple(z_lo_band.shape) != (d0, d1, lo_bytes)
        or z_lo_band.dtype != torch.uint8
        or not z_lo_band.is_contiguous()
    ):
        raise ValueError(
            f"z_lo_band must be contiguous uint8 {(d0, d1, lo_bytes)}, "
            f"got {z_lo_band.dtype} {tuple(z_lo_band.shape)}, contiguous={z_lo_band.is_contiguous()}"
        )
    if not (band.device == z_hi_slice.device == z_lo_band.device):
        raise ValueError(
            f"band ({band.device}), z_hi_slice ({z_hi_slice.device}) and z_lo_band ({z_lo_band.device}) "
            "must share a device"
        )
    return d0, d1


def _get_triton_kernels() -> dict[str, object]:
    if _TRITON_KERNELS:
        return _TRITON_KERNELS
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError(
            "backend='triton' requires a working Triton installation; refusing silent fallback"
        ) from exc

    @triton.jit
    def _round_even(x, qmax):
        xc = tl.minimum(tl.maximum(x, -qmax), qmax)
        f = tl.floor(xc)
        frac = xc - f
        is_odd = (f.to(tl.int32) & 1) != 0
        return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)

    @triton.jit(do_not_specialize=[
        "sx0", "sx1", "sh0", "sh1", "sl0", "sl1", "slf0", "slf1", "D1", "M",
    ])
    def _pack_mxfp8_i4lo_kernel(
        X_ptr,
        ZHI_FP8_ptr,
        ZHI_U8_ptr,
        ZLO_U8_ptr,
        ZLO_F16_ptr,
        sx0, sx1,
        sh0, sh1,
        sl0, sl1,
        slf0, slf1,
        D1, M,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        pid_p = pid // 4
        g = pid % 4

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M
        i0 = p_offs // D1
        i1 = p_offs % D1

        offs_32 = tl.arange(0, 32).to(tl.int64)
        offs_16 = tl.arange(0, 16).to(tl.int64)

        x_row = i0 * sx0 + i1 * sx1
        x = tl.load(
            X_ptr + x_row[:, None] + (g * 32 + offs_32)[None, :],
            mask=p_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        # MXFP8 E4M3 1x32 high part: exact IEEE ceil(log2(max(amax, 1e-12) / 448)) + 127.
        amax = tl.max(tl.abs(x), axis=1)
        ratio = tl.div_rn(tl.maximum(amax, 1e-12), tl.full((), 448.0, tl.float32))
        bits = ratio.to(tl.int32, bitcast=True)
        exp_f = (bits >> 23) & 0xFF
        has_mant = ((bits & 0x7FFFFF) != 0).to(tl.int32)
        ue_i32 = tl.minimum(tl.maximum(exp_f + has_mant, 1), 254)
        scale_hi = (ue_i32 << 23).to(tl.float32, bitcast=True)

        x_scaled = tl.minimum(tl.maximum(tl.div_rn(x, scale_hi[:, None]), -448.0), 448.0)
        q_fp8 = x_scaled.to(tl.float8e4nv)
        x_hi = q_fp8.to(tl.float32) * scale_hi[:, None]

        hi_row = i0 * sh0 + i1 * sh1
        tl.store(
            ZHI_FP8_ptr + hi_row[:, None] + (g * 32 + offs_32)[None, :],
            q_fp8,
            mask=p_mask[:, None],
        )
        tl.store(
            ZHI_U8_ptr + hi_row + 128 + g,
            ue_i32.to(tl.uint8),
            mask=p_mask,
        )

        # Residual INT4 1x32 low part using stored FP16 scale.
        rem = x - x_hi
        r_amax = tl.max(tl.abs(rem), axis=1)
        raw_s = tl.minimum(tl.maximum(tl.div_rn(r_amax, tl.full((), 7.0, tl.float32)), 1e-8), 65504.0)
        s_lo_f16 = raw_s.to(tl.float16)
        s_lo = s_lo_f16.to(tl.float32)
        safe_s = tl.where(s_lo > 0.0, s_lo, 1.0)
        q_lo = tl.where(
            (s_lo > 0.0)[:, None],
            _round_even(tl.div_rn(rem, safe_s[:, None]), 7.0),
            0.0,
        )
        q_u4 = (q_lo + 7.0).to(tl.int32)
        qe, qo = tl.split(tl.reshape(q_u4, (BLOCK_P, 16, 2)))
        packed = (qe | (qo << 4)).to(tl.uint8)

        lo_row = i0 * sl0 + i1 * sl1
        tl.store(
            ZLO_U8_ptr + lo_row[:, None] + (g * 16 + offs_16)[None, :],
            packed,
            mask=p_mask[:, None],
        )
        lof_row = i0 * slf0 + i1 * slf1
        tl.store(
            ZLO_F16_ptr + lof_row + 32 + g,
            s_lo_f16,
            mask=p_mask,
        )

    @triton.jit(do_not_specialize=[
        "sh0", "sh1", "sl0", "sl1", "slf0", "slf1", "so0", "so1", "D1", "M",
    ])
    def _unpack_mxfp8_i4lo_kernel(
        ZHI_FP8_ptr,
        ZHI_U8_ptr,
        ZLO_U8_ptr,
        ZLO_F16_ptr,
        OUT_ptr,
        sh0, sh1,
        sl0, sl1,
        slf0, slf1,
        so0, so1,
        D1, M,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        pid_p = pid // 4
        g = pid % 4

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M
        i0 = p_offs // D1
        i1 = p_offs % D1

        offs_32 = tl.arange(0, 32).to(tl.int64)
        offs_16 = tl.arange(0, 16).to(tl.int64)

        hi_row = i0 * sh0 + i1 * sh1
        q_fp8 = tl.load(
            ZHI_FP8_ptr + hi_row[:, None] + (g * 32 + offs_32)[None, :],
            mask=p_mask[:, None],
            other=0.0,
        ).to(tl.float32)
        ue_i32 = tl.load(
            ZHI_U8_ptr + hi_row + 128 + g,
            mask=p_mask,
            other=127,
        ).to(tl.int32)
        scale_hi = (ue_i32 << 23).to(tl.float32, bitcast=True)

        lo_row = i0 * sl0 + i1 * sl1
        packed = tl.load(
            ZLO_U8_ptr + lo_row[:, None] + (g * 16 + offs_16)[None, :],
            mask=p_mask[:, None],
            other=0x77,
        ).to(tl.int32)
        q_even = ((packed & 0x0F) - 7).to(tl.float32)
        q_odd = (((packed >> 4) & 0x0F) - 7).to(tl.float32)
        q_lo = tl.interleave(q_even, q_odd)

        lof_row = i0 * slf0 + i1 * slf1
        s_lo = tl.load(
            ZLO_F16_ptr + lof_row + 32 + g,
            mask=p_mask,
            other=0.0,
        ).to(tl.float32)

        rec = (q_fp8 * scale_hi[:, None] + q_lo * s_lo[:, None]).to(tl.bfloat16)
        out_row = i0 * so0 + i1 * so1
        tl.store(
            OUT_ptr + out_row[:, None] + (g * 32 + offs_32)[None, :],
            rec,
            mask=p_mask[:, None],
        )

    @triton.jit(do_not_specialize=[
        "sx0", "sx1", "sh0", "sh1", "shf0", "shf1", "sl0", "sl1", "slf0", "slf1", "D1", "M",
    ])
    def _pack_int4_i8lo_kernel(
        X_ptr,
        ZHI_U8_ptr,
        ZHI_F16_ptr,
        ZLO_U8_ptr,
        ZLO_F16_ptr,
        sx0, sx1,
        sh0, sh1,
        shf0, shf1,
        sl0, sl1,
        slf0, slf1,
        D1, M,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        pid_p = pid // 4
        g = pid % 4

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M
        i0 = p_offs // D1
        i1 = p_offs % D1

        offs_32 = tl.arange(0, 32).to(tl.int64)
        offs_16 = tl.arange(0, 16).to(tl.int64)

        x_row = i0 * sx0 + i1 * sx1
        x = tl.load(
            X_ptr + x_row[:, None] + (g * 32 + offs_32)[None, :],
            mask=p_mask[:, None],
            other=0.0,
        ).to(tl.float32)

        # INT4 1x32 high part using stored FP16 scale.
        amax = tl.max(tl.abs(x), axis=1)
        raw_sh = tl.minimum(tl.maximum(tl.div_rn(amax, tl.full((), 7.0, tl.float32)), 1e-8), 65504.0)
        s_hi_f16 = raw_sh.to(tl.float16)
        s_hi = s_hi_f16.to(tl.float32)
        safe_sh = tl.where(s_hi > 0.0, s_hi, 1.0)
        q_hi = tl.where(
            (s_hi > 0.0)[:, None],
            _round_even(tl.div_rn(x, safe_sh[:, None]), 7.0),
            0.0,
        )
        q_u4 = (q_hi + 7.0).to(tl.int32)
        qe, qo = tl.split(tl.reshape(q_u4, (BLOCK_P, 16, 2)))
        packed_hi = (qe | (qo << 4)).to(tl.uint8)
        x_hi = q_hi * s_hi[:, None]

        hi_row = i0 * sh0 + i1 * sh1
        tl.store(
            ZHI_U8_ptr + hi_row[:, None] + (g * 16 + offs_16)[None, :],
            packed_hi,
            mask=p_mask[:, None],
        )
        hif_row = i0 * shf0 + i1 * shf1
        tl.store(
            ZHI_F16_ptr + hif_row + 32 + g,
            s_hi_f16,
            mask=p_mask,
        )

        # Residual INT8 1x32 low part stored biased +128 as uint8 + FP16 scale.
        rem = x - x_hi
        r_amax = tl.max(tl.abs(rem), axis=1)
        raw_sl = tl.minimum(tl.maximum(tl.div_rn(r_amax, tl.full((), 127.0, tl.float32)), 1e-8), 65504.0)
        s_lo_f16 = raw_sl.to(tl.float16)
        s_lo = s_lo_f16.to(tl.float32)
        safe_sl = tl.where(s_lo > 0.0, s_lo, 1.0)
        q_lo = tl.where(
            (s_lo > 0.0)[:, None],
            _round_even(tl.div_rn(rem, safe_sl[:, None]), 127.0),
            0.0,
        )
        q_lo_u8 = (q_lo.to(tl.int32) + 128).to(tl.uint8)

        lo_row = i0 * sl0 + i1 * sl1
        tl.store(
            ZLO_U8_ptr + lo_row[:, None] + (g * 32 + offs_32)[None, :],
            q_lo_u8,
            mask=p_mask[:, None],
        )
        lof_row = i0 * slf0 + i1 * slf1
        tl.store(
            ZLO_F16_ptr + lof_row + 64 + g,
            s_lo_f16,
            mask=p_mask,
        )

    @triton.jit(do_not_specialize=[
        "sh0", "sh1", "shf0", "shf1", "sl0", "sl1", "slf0", "slf1", "so0", "so1", "D1", "M",
    ])
    def _unpack_int4_i8lo_kernel(
        ZHI_U8_ptr,
        ZHI_F16_ptr,
        ZLO_U8_ptr,
        ZLO_F16_ptr,
        OUT_ptr,
        sh0, sh1,
        shf0, shf1,
        sl0, sl1,
        slf0, slf1,
        so0, so1,
        D1, M,
        BLOCK_P: tl.constexpr,
    ):
        pid = tl.program_id(0).to(tl.int64)
        pid_p = pid // 4
        g = pid % 4

        p_offs = pid_p * BLOCK_P + tl.arange(0, BLOCK_P).to(tl.int64)
        p_mask = p_offs < M
        i0 = p_offs // D1
        i1 = p_offs % D1

        offs_32 = tl.arange(0, 32).to(tl.int64)
        offs_16 = tl.arange(0, 16).to(tl.int64)

        hi_row = i0 * sh0 + i1 * sh1
        packed_hi = tl.load(
            ZHI_U8_ptr + hi_row[:, None] + (g * 16 + offs_16)[None, :],
            mask=p_mask[:, None],
            other=0x77,
        ).to(tl.int32)
        q_even = ((packed_hi & 0x0F) - 7).to(tl.float32)
        q_odd = (((packed_hi >> 4) & 0x0F) - 7).to(tl.float32)
        q_hi = tl.interleave(q_even, q_odd)

        hif_row = i0 * shf0 + i1 * shf1
        s_hi = tl.load(
            ZHI_F16_ptr + hif_row + 32 + g,
            mask=p_mask,
            other=0.0,
        ).to(tl.float32)

        lo_row = i0 * sl0 + i1 * sl1
        q_lo_u8 = tl.load(
            ZLO_U8_ptr + lo_row[:, None] + (g * 32 + offs_32)[None, :],
            mask=p_mask[:, None],
            other=128,
        ).to(tl.int32)
        q_lo = (q_lo_u8 - 128).to(tl.float32)

        lof_row = i0 * slf0 + i1 * slf1
        s_lo = tl.load(
            ZLO_F16_ptr + lof_row + 64 + g,
            mask=p_mask,
            other=0.0,
        ).to(tl.float32)

        rec = (q_hi * s_hi[:, None] + q_lo * s_lo[:, None]).to(tl.bfloat16)
        out_row = i0 * so0 + i1 * so1
        tl.store(
            OUT_ptr + out_row[:, None] + (g * 32 + offs_32)[None, :],
            rec,
            mask=p_mask[:, None],
        )

    _TRITON_KERNELS.update(
        {
            "pack_mxfp8_i4lo": _pack_mxfp8_i4lo_kernel,
            "unpack_mxfp8_i4lo": _unpack_mxfp8_i4lo_kernel,
            "pack_int4_i8lo": _pack_int4_i8lo_kernel,
            "unpack_int4_i8lo": _unpack_int4_i8lo_kernel,
        }
    )
    return _TRITON_KERNELS


def _ieee_div(x: torch.Tensor, divisor: float) -> torch.Tensor:
    return torch.div(x, torch.full((1,), divisor, device=x.device, dtype=x.dtype))


def _pack_z_split_band_torch(
    band: torch.Tensor,
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    mode: str,
) -> None:
    d0, d1, _ = band.shape
    xf = band.to(torch.float32).view(d0, d1, NUM_GROUPS, GROUP_SIZE)
    amax = xf.abs().amax(dim=-1)

    if mode == "mxfp8_i4lo":
        ratio = _ieee_div(amax.clamp_min(AMAX_FLOOR_MXFP8), E4M3_MAX)
        bits = ratio.view(torch.int32)
        exp_f = (bits >> 23) & 0xFF
        has_mant = ((bits & 0x7FFFFF) != 0).to(torch.int32)
        ue = (exp_f + has_mant).clamp(UE8M0_MIN, UE8M0_MAX)
        scale_hi = (ue << 23).view(torch.float32)

        q_fp8 = torch.div(xf, scale_hi.unsqueeze(-1)).clamp(-E4M3_MAX, E4M3_MAX).to(torch.float8_e4m3fn)
        x_hi = q_fp8.to(torch.float32) * scale_hi.unsqueeze(-1)

        z_hi_slice[..., :PAIR_CHANNELS].copy_(q_fp8.view(torch.uint8).reshape(d0, d1, PAIR_CHANNELS))
        z_hi_slice[..., PAIR_CHANNELS:PAIR_CHANNELS + NUM_GROUPS].copy_(ue.to(torch.uint8))

        rem = xf - x_hi
        r_amax = rem.abs().amax(dim=-1)
        s_lo_f16 = _ieee_div(r_amax, INT4_QMAX).clamp(min=SCALE_FLOOR_LO, max=FP16_MAX).to(torch.float16)
        s_lo = s_lo_f16.to(torch.float32)
        safe_s = torch.where(s_lo > 0.0, s_lo, torch.ones_like(s_lo))
        q_lo = torch.where(
            s_lo.unsqueeze(-1) > 0.0,
            torch.round(torch.div(rem, safe_s.unsqueeze(-1)).clamp(-INT4_QMAX, INT4_QMAX)),
            torch.zeros_like(rem),
        )
        q_u4 = (q_lo + INT4_BIAS).to(torch.int32).view(d0, d1, NUM_GROUPS, GROUP_SIZE // 2, 2)
        packed = (q_u4[..., 0] | (q_u4[..., 1] << 4)).to(torch.uint8).reshape(d0, d1, PAIR_CHANNELS // 2)
        z_lo_band[..., :PAIR_CHANNELS // 2].copy_(packed)
        z_lo_band.view(torch.float16)[..., PAIR_CHANNELS // 4:PAIR_CHANNELS // 4 + NUM_GROUPS].copy_(s_lo_f16)
        return

    # int4_i8lo
    s_hi_f16 = _ieee_div(amax, INT4_QMAX).clamp(min=SCALE_FLOOR_LO, max=FP16_MAX).to(torch.float16)
    s_hi = s_hi_f16.to(torch.float32)
    safe_sh = torch.where(s_hi > 0.0, s_hi, torch.ones_like(s_hi))
    q_hi = torch.where(
        s_hi.unsqueeze(-1) > 0.0,
        torch.round(torch.div(xf, safe_sh.unsqueeze(-1)).clamp(-INT4_QMAX, INT4_QMAX)),
        torch.zeros_like(xf),
    )
    q_hi_u4 = (q_hi + INT4_BIAS).to(torch.int32).view(d0, d1, NUM_GROUPS, GROUP_SIZE // 2, 2)
    packed_hi = (q_hi_u4[..., 0] | (q_hi_u4[..., 1] << 4)).to(torch.uint8).reshape(d0, d1, PAIR_CHANNELS // 2)
    z_hi_slice[..., :PAIR_CHANNELS // 2].copy_(packed_hi)
    z_hi_slice.view(torch.float16)[..., PAIR_CHANNELS // 4:PAIR_CHANNELS // 4 + NUM_GROUPS].copy_(s_hi_f16)

    x_hi = q_hi * s_hi.unsqueeze(-1)
    rem = xf - x_hi
    r_amax = rem.abs().amax(dim=-1)
    s_lo_f16 = _ieee_div(r_amax, INT8_QMAX).clamp(min=SCALE_FLOOR_LO, max=FP16_MAX).to(torch.float16)
    s_lo = s_lo_f16.to(torch.float32)
    safe_sl = torch.where(s_lo > 0.0, s_lo, torch.ones_like(s_lo))
    q_lo = torch.where(
        s_lo.unsqueeze(-1) > 0.0,
        torch.round(torch.div(rem, safe_sl.unsqueeze(-1)).clamp(-INT8_QMAX, INT8_QMAX)),
        torch.zeros_like(rem),
    )
    q_lo_u8 = (q_lo.to(torch.int32) + INT8_BIAS).to(torch.uint8).reshape(d0, d1, PAIR_CHANNELS)
    z_lo_band[..., :PAIR_CHANNELS].copy_(q_lo_u8)
    z_lo_band.view(torch.float16)[..., PAIR_CHANNELS // 2:PAIR_CHANNELS // 2 + NUM_GROUPS].copy_(s_lo_f16)


def _unpack_z_split_band_torch(
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    out: torch.Tensor,
    mode: str,
) -> torch.Tensor:
    d0, d1, _ = out.shape
    if mode == "mxfp8_i4lo":
        q_fp8 = z_hi_slice[..., :PAIR_CHANNELS].contiguous().view(torch.float8_e4m3fn).to(torch.float32)
        q_fp8 = q_fp8.view(d0, d1, NUM_GROUPS, GROUP_SIZE)
        ue = z_hi_slice[..., PAIR_CHANNELS:PAIR_CHANNELS + NUM_GROUPS].to(torch.int32)
        scale_hi = (ue << 23).view(torch.float32)

        packed = z_lo_band[..., :PAIR_CHANNELS // 2].to(torch.int32).view(d0, d1, NUM_GROUPS, GROUP_SIZE // 2)
        q_even = ((packed & 0x0F) - INT4_BIAS).to(torch.float32)
        q_odd = (((packed >> 4) & 0x0F) - INT4_BIAS).to(torch.float32)
        q_lo = torch.stack((q_even, q_odd), dim=-1).view(d0, d1, NUM_GROUPS, GROUP_SIZE)
        s_lo = z_lo_band.view(torch.float16)[..., PAIR_CHANNELS // 4:PAIR_CHANNELS // 4 + NUM_GROUPS].to(torch.float32)

        rec = (q_fp8 * scale_hi.unsqueeze(-1) + q_lo * s_lo.unsqueeze(-1)).reshape(d0, d1, PAIR_CHANNELS)
        out.copy_(rec.to(torch.bfloat16))
        return out

    # int4_i8lo
    packed_hi = z_hi_slice[..., :PAIR_CHANNELS // 2].to(torch.int32).view(d0, d1, NUM_GROUPS, GROUP_SIZE // 2)
    q_even = ((packed_hi & 0x0F) - INT4_BIAS).to(torch.float32)
    q_odd = (((packed_hi >> 4) & 0x0F) - INT4_BIAS).to(torch.float32)
    q_hi = torch.stack((q_even, q_odd), dim=-1).view(d0, d1, NUM_GROUPS, GROUP_SIZE)
    s_hi = z_hi_slice.view(torch.float16)[..., PAIR_CHANNELS // 4:PAIR_CHANNELS // 4 + NUM_GROUPS].to(torch.float32)

    q_lo = (z_lo_band[..., :PAIR_CHANNELS].to(torch.int32) - INT8_BIAS).to(torch.float32).view(
        d0, d1, NUM_GROUPS, GROUP_SIZE
    )
    s_lo = z_lo_band.view(torch.float16)[..., PAIR_CHANNELS // 2:PAIR_CHANNELS // 2 + NUM_GROUPS].to(torch.float32)

    rec = (q_hi * s_hi.unsqueeze(-1) + q_lo * s_lo.unsqueeze(-1)).reshape(d0, d1, PAIR_CHANNELS)
    out.copy_(rec.to(torch.bfloat16))
    return out


@torch.no_grad()
def pack_z_split_band(
    band: torch.Tensor,
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    *,
    mode: str,
    backend: str = "triton",
) -> None:
    """Pack a contiguous BF16 band ``[D0, D1, 128]`` in place into ``z_hi_slice`` and ``z_lo_band``."""
    d0, d1 = _check_band_tensors(band, z_hi_slice, z_lo_band, mode)
    _check_backend(backend, band)
    if backend == "torch":
        _pack_z_split_band_torch(band, z_hi_slice, z_lo_band, mode)
        return

    kernels = _get_triton_kernels()
    m = d0 * d1
    grid = (4 * ((m + TRITON_BLOCK_P - 1) // TRITON_BLOCK_P),)
    zlo_f16 = z_lo_band.view(torch.float16)
    with torch.cuda.device(band.device):
        if mode == "mxfp8_i4lo":
            zhi_fp8 = z_hi_slice.view(torch.float8_e4m3fn)
            kernels["pack_mxfp8_i4lo"][grid](
                band,
                zhi_fp8,
                z_hi_slice,
                z_lo_band,
                zlo_f16,
                band.stride(0),
                band.stride(1),
                z_hi_slice.stride(0),
                z_hi_slice.stride(1),
                z_lo_band.stride(0),
                z_lo_band.stride(1),
                zlo_f16.stride(0),
                zlo_f16.stride(1),
                d1,
                m,
                BLOCK_P=TRITON_BLOCK_P,
                num_warps=4,
            )
        else:
            zhi_f16 = z_hi_slice.view(torch.float16)
            kernels["pack_int4_i8lo"][grid](
                band,
                z_hi_slice,
                zhi_f16,
                z_lo_band,
                zlo_f16,
                band.stride(0),
                band.stride(1),
                z_hi_slice.stride(0),
                z_hi_slice.stride(1),
                zhi_f16.stride(0),
                zhi_f16.stride(1),
                z_lo_band.stride(0),
                z_lo_band.stride(1),
                zlo_f16.stride(0),
                zlo_f16.stride(1),
                d1,
                m,
                BLOCK_P=TRITON_BLOCK_P,
                num_warps=4,
            )


@torch.no_grad()
def unpack_z_split_band(
    z_hi_slice: torch.Tensor,
    z_lo_band: torch.Tensor,
    *,
    out: torch.Tensor,
    mode: str,
    backend: str = "triton",
) -> torch.Tensor:
    """Unpack ``z_hi_slice`` + ``z_lo_band`` into contiguous BF16 ``out [D0, D1, 128]``."""
    d0, d1 = _check_band_tensors(out, z_hi_slice, z_lo_band, mode)
    _check_backend(backend, out)
    if backend == "torch":
        return _unpack_z_split_band_torch(z_hi_slice, z_lo_band, out, mode)

    kernels = _get_triton_kernels()
    m = d0 * d1
    grid = (4 * ((m + TRITON_BLOCK_P - 1) // TRITON_BLOCK_P),)
    zlo_f16 = z_lo_band.view(torch.float16)
    with torch.cuda.device(out.device):
        if mode == "mxfp8_i4lo":
            zhi_fp8 = z_hi_slice.view(torch.float8_e4m3fn)
            kernels["unpack_mxfp8_i4lo"][grid](
                zhi_fp8,
                z_hi_slice,
                z_lo_band,
                zlo_f16,
                out,
                z_hi_slice.stride(0),
                z_hi_slice.stride(1),
                z_lo_band.stride(0),
                z_lo_band.stride(1),
                zlo_f16.stride(0),
                zlo_f16.stride(1),
                out.stride(0),
                out.stride(1),
                d1,
                m,
                BLOCK_P=TRITON_BLOCK_P,
                num_warps=4,
            )
        else:
            zhi_f16 = z_hi_slice.view(torch.float16)
            kernels["unpack_int4_i8lo"][grid](
                z_hi_slice,
                zhi_f16,
                z_lo_band,
                zlo_f16,
                out,
                z_hi_slice.stride(0),
                z_hi_slice.stride(1),
                zhi_f16.stride(0),
                zhi_f16.stride(1),
                z_lo_band.stride(0),
                z_lo_band.stride(1),
                zlo_f16.stride(0),
                zlo_f16.stride(1),
                out.stride(0),
                out.stride(1),
                d1,
                m,
                BLOCK_P=TRITON_BLOCK_P,
                num_warps=4,
            )
    return out


# ------------------------------------------------------------------ SplitMantissaPairStream


class SplitMantissaPairStream(PairStream):
    """``PairStream`` storing packed GPU ``Z_hi`` + pinned host ``Z_lo`` without a whole BF16 grid.

    Subclasses ``src.runtime.pair_stream.PairStream`` so ``src.stacks.host.pairformer_stack`` runs
    unchanged. Each band pass streams ``Z_lo`` through ``BandRing`` on ``self.lo_grid``, unpacks
    ``Z_hi + Z_lo`` into a single reusable contiguous BF16 working band, yields it for in-place
    Pairformer sub-operations, and packs the updated working band back into ``Z_hi`` (in place on
    GPU) and ``z_lo_band`` (in place before ``BandRing`` records its ``computed`` event and launches
    the asynchronous D2H store).
    """

    def __init__(
        self,
        n: int,
        device,
        band_rows: int,
        *,
        mode: str,
        backend: str = "triton",
        prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
    ) -> None:
        if n < 1:
            raise ValueError(f"n must be positive, got {n}")
        hi_bytes, lo_bytes = _check_split_mode(mode)
        dev = torch.device(device)
        if dev.type == "cuda" and dev.index is None:
            dev = torch.device("cuda", torch.cuda.current_device())
        if backend not in ("torch", "triton"):
            raise ValueError(f"backend must be 'torch' or 'triton', got {backend!r}")
        if backend == "triton" and dev.type != "cuda":
            raise RuntimeError(
                f"SplitMantissaPairStream(backend='triton') needs CUDA device, got {dev}; no fallback"
            )

        self._n = int(n)
        self.mode = mode
        self.backend = backend
        self.hi_bytes = hi_bytes
        self.lo_bytes = lo_bytes
        self.lo_grid = HostGrid(self._n, lo_bytes, torch.uint8, pin=(dev.type == "cuda"))
        try:
            super().__init__(self.lo_grid, dev, band_rows, prefetch_depth=prefetch_depth, slabs=None)
            self.z_hi: torch.Tensor | None = torch.empty((self._n, self._n, hi_bytes), dtype=torch.uint8, device=dev)
        except BaseException:
            self.lo_grid.close()
            raise
        self._lo_buffers: list[torch.Tensor] = []
        self._work_buf: torch.Tensor | None = None
        self._closed = False

    @property
    def n(self) -> int:
        return self._n

    @property
    def channels(self) -> int:
        return PAIR_CHANNELS

    @property
    def dtype(self) -> torch.dtype:
        return torch.bfloat16

    @property
    def closed(self) -> bool:
        return self._closed or self.lo_grid.closed

    @property
    def gpu_z_nbytes(self) -> int:
        return 0 if self.z_hi is None else int(self.z_hi.nbytes)

    @property
    def host_z_nbytes(self) -> int:
        return int(self.lo_grid.nbytes)

    def _lo_pool(self, band_rows: int) -> list[torch.Tensor]:
        numel = min(band_rows, self._n) * self._n * self.lo_bytes
        if not self._lo_buffers or self._lo_buffers[0].numel() < numel:
            self._lo_buffers = []
            self._lo_buffers = [
                torch.empty(numel, dtype=torch.uint8, device=self.device)
                for _ in range(ring_buffers(write_back=True, prefetch_depth=self.prefetch_depth))
            ]
        return self._lo_buffers

    def _work_view(self, axis: str, start: int, stop: int) -> torch.Tensor:
        width = stop - start
        shape = (width, self._n, PAIR_CHANNELS) if axis == "rows" else (self._n, width, PAIR_CHANNELS)
        numel = width * self._n * PAIR_CHANNELS
        if self._work_buf is None or self._work_buf.numel() < numel:
            self._work_buf = None
            self._work_buf = torch.empty(numel, dtype=torch.bfloat16, device=self.device)
        return self._work_buf[:numel].view(shape)

    def bands(
        self,
        axis: str = "rows",
        band_rows: int | None = None,
        *,
        load: bool = True,
        write_back: bool = True,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        band_rows = self.band_rows if band_rows is None else band_rows
        if self.closed or self.z_hi is None:
            raise RuntimeError("SplitMantissaPairStream is closed")
        if self._active:
            raise RuntimeError("a pass of this pair stream is already running: the passes share their buffers")
        self._active = True
        try:
            if self.device.type == "cuda":
                ring = BandRing(
                    self.lo_grid,
                    axis,
                    band_rows,
                    self.device,
                    write_back=write_back,
                    load=load,
                    buffers=self._lo_pool(band_rows),
                    prefetch_depth=self.prefetch_depth,
                )
                ring_iter = iter(ring)
                try:
                    for start, stop, z_lo_band in ring_iter:
                        z_hi_slice = self.z_hi[start:stop] if axis == "rows" else self.z_hi[:, start:stop]
                        work = self._work_view(axis, start, stop)
                        if load:
                            unpack_z_split_band(
                                z_hi_slice, z_lo_band, out=work, mode=self.mode, backend=self.backend
                            )
                        yield start, stop, work
                        if write_back:
                            pack_z_split_band(
                                work, z_hi_slice, z_lo_band, mode=self.mode, backend=self.backend
                            )
                finally:
                    ring_iter.close()
                return

            if self.device.type != "cpu":
                raise ValueError(f"a pair stream moves bands to the CPU or to a CUDA device, not {self.device}")
            for start, stop in band_bounds(self._n, band_rows):
                z_lo_band = torch.empty(self.lo_grid.band_shape(axis, start, stop), dtype=torch.uint8)
                if load:
                    self.lo_grid.load(axis, start, stop, z_lo_band)
                z_hi_slice = self.z_hi[start:stop] if axis == "rows" else self.z_hi[:, start:stop]
                work = self._work_view(axis, start, stop)
                if load:
                    unpack_z_split_band(z_hi_slice, z_lo_band, out=work, mode=self.mode, backend=self.backend)
                yield start, stop, work
                if write_back:
                    pack_z_split_band(work, z_hi_slice, z_lo_band, mode=self.mode, backend=self.backend)
                    self.lo_grid.store(axis, start, stop, z_lo_band)
        finally:
            self._active = False

    def blocks(self, blocks, *, load: bool = True, write_back: bool = True):
        raise NotImplementedError("SplitMantissaPairStream does not support block/tile schedules")

    @torch.no_grad()
    def initialize_from_zeros(self, band_rows: int | None = None) -> None:
        """Populate packed ``Z_hi`` + ``Z_lo`` with exact zeros band-by-band (no whole BF16 Z)."""
        for _, _, band in self.write(band_rows):
            band.zero_()

    @torch.no_grad()
    def initialize_from_cpu_tensor(self, z_cpu: torch.Tensor, *, band_rows: int | None = None) -> None:
        """Populate packed ``Z_hi`` + ``Z_lo`` band-by-band from a contiguous CPU BF16 ``[N, N, 128]`` tensor."""
        if z_cpu.device.type != "cpu":
            raise ValueError(f"z_cpu must be a CPU tensor, got {z_cpu.device}")
        if z_cpu.dtype != torch.bfloat16:
            raise ValueError(f"z_cpu must be bfloat16, got {z_cpu.dtype}")
        expected = (self._n, self._n, PAIR_CHANNELS)
        if tuple(z_cpu.shape) != expected:
            raise ValueError(f"z_cpu must have shape {expected}, got {tuple(z_cpu.shape)}")
        if not z_cpu.is_contiguous():
            raise ValueError("z_cpu must be contiguous")
        for start, stop, band in self.write(band_rows):
            band.copy_(z_cpu[start:stop])

    def close(self) -> None:
        """Wait for copies, unlock pinned ``Z_lo`` host pages, and release GPU tensors. Idempotent."""
        if self._closed:
            return
        try:
            self.lo_grid.close()
        finally:
            self.z_hi = None
            self._lo_buffers = []
            self._work_buf = None
            self._buffers = []
            self._closed = True

    def __enter__(self) -> SplitMantissaPairStream:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


# ------------------------------------------------------------------ Level-1 verification


@torch.no_grad()
def run_level1_trunk_kernel_checks(device: torch.device) -> dict:
    """Verify Triton vs PyTorch reference pack/unpack on row/col and non-power-of-two tail shapes."""
    if device.type != "cuda":
        raise RuntimeError(f"run_level1_trunk_kernel_checks requires CUDA device, got {device}")

    cases = (
        ("tail_small", 37, 0, 16),
        ("tail_rem", 37, 24, 37),
        ("non_pow2_large", 131, 64, 131),
    )
    results: dict[str, dict] = {}
    for mode in ("mxfp8_i4lo", "int4_i8lo"):
        hi_bytes, lo_bytes = SPLIT_FORMAT_BYTES[mode]
        mode_res: dict[str, dict] = {}
        for case_name, n, start, stop in cases:
            for axis in ("rows", "columns"):
                g = torch.Generator(device=device).manual_seed(1000 + n + start + (0 if axis == "rows" else 17))
                width = stop - start
                shape = (width, n, PAIR_CHANNELS) if axis == "rows" else (n, width, PAIR_CHANNELS)
                x = (torch.randn(shape, generator=g, device=device, dtype=torch.float32) * 1.5)
                x[..., 0] *= 10.0  # realistic outlier channel
                x[0, 0, :] = 0.0   # zero-scale edge case
                if shape[0] > 1 and shape[1] > 1:
                    x[1, 1, :] = 1e-6  # tiny-value FP16 underflow guard
                x_bf16 = x.to(torch.bfloat16).contiguous()

                sentinel = 0xA5
                z_hi_ref_full = torch.full((n, n, hi_bytes), sentinel, dtype=torch.uint8, device=device)
                z_hi_tri_full = torch.full((n, n, hi_bytes), sentinel, dtype=torch.uint8, device=device)
                z_hi_ref = z_hi_ref_full[start:stop] if axis == "rows" else z_hi_ref_full[:, start:stop]
                z_hi_tri = z_hi_tri_full[start:stop] if axis == "rows" else z_hi_tri_full[:, start:stop]

                lo_shape = (width, n, lo_bytes) if axis == "rows" else (n, width, lo_bytes)
                z_lo_ref = torch.empty(lo_shape, dtype=torch.uint8, device=device)
                z_lo_tri = torch.empty(lo_shape, dtype=torch.uint8, device=device)

                pack_z_split_band(x_bf16, z_hi_ref, z_lo_ref, mode=mode, backend="torch")
                pack_z_split_band(x_bf16, z_hi_tri, z_lo_tri, mode=mode, backend="triton")

                out_ref = torch.empty_like(x_bf16)
                out_tri = torch.empty_like(x_bf16)
                unpack_z_split_band(z_hi_ref, z_lo_ref, out=out_ref, mode=mode, backend="torch")
                unpack_z_split_band(z_hi_tri, z_lo_tri, out=out_tri, mode=mode, backend="triton")
                torch.cuda.synchronize(device)

                if not bool(torch.isfinite(out_tri).all().item()):
                    raise RuntimeError(f"Level-1 FAIL ({mode}/{case_name}/{axis}): non-finite Triton output")

                # Check out-of-slice sentinel bytes in z_hi_tri_full were not corrupted.
                mask_outside = torch.ones((n, n), dtype=torch.bool, device=device)
                if axis == "rows":
                    mask_outside[start:stop, :] = False
                else:
                    mask_outside[:, start:stop] = False
                if bool(mask_outside.any()) and not bool((z_hi_tri_full[mask_outside] == sentinel).all().item()):
                    raise RuntimeError(f"Level-1 FAIL ({mode}/{case_name}/{axis}): out-of-slice write in z_hi")

                denom = max(float(x_bf16.float().norm().item()), 1e-12)
                rel_l2_ref = float((out_ref.float() - x_bf16.float()).norm().item()) / denom
                rel_l2_tri = float((out_tri.float() - x_bf16.float()).norm().item()) / denom
                tri_vs_ref_rel = float((out_tri.float() - out_ref.float()).norm().item()) / denom
                tri_vs_ref_max = float((out_tri.float() - out_ref.float()).abs().max().item())
                hi_byte_mismatch = int((z_hi_tri != z_hi_ref).sum().item())
                lo_byte_mismatch = int((z_lo_tri != z_lo_ref).sum().item())

                if rel_l2_tri >= 0.005:
                    raise RuntimeError(
                        f"Level-1 FAIL ({mode}/{case_name}/{axis}): rel_l2={rel_l2_tri:.6f} >= 0.005"
                    )
                if tri_vs_ref_rel >= 1e-3:
                    raise RuntimeError(
                        f"Level-1 FAIL ({mode}/{case_name}/{axis}): Triton vs PyTorch rel_l2={tri_vs_ref_rel:.6f}"
                    )

                mode_res[f"{case_name}_{axis}"] = {
                    "shape": list(shape),
                    "rel_l2_torch": round(rel_l2_ref, 6),
                    "rel_l2_triton": round(rel_l2_tri, 6),
                    "triton_vs_torch_rel_l2": round(tri_vs_ref_rel, 6),
                    "triton_vs_torch_max_abs": round(tri_vs_ref_max, 6),
                    "hi_byte_mismatches": hi_byte_mismatch,
                    "lo_byte_mismatches": lo_byte_mismatch,
                    "status": "pass",
                }
        results[mode] = mode_res
    return results


# ------------------------------------------------------------------ Helpers (Part A & Part B)


def _write_json_atomic(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    tmp.replace(path)


def prepare_target_batch(arrays: Mapping, target_n: int) -> tuple[dict, int, int, dict]:
    """Pad raw batch ``arrays`` to ``target_n`` if needed and return ``(padded, orig_bucket, n_valid, draws)``."""
    orig_bucket = int(np.asarray(arrays["seq_mask"]).shape[0])
    n_valid = int(np.asarray(arrays["seq_mask"]).sum())
    if orig_bucket != target_n:
        padded = pad_inputs(arrays, orig_bucket, target_n)
        draws = {"draw_tokens": orig_bucket}
    else:
        padded = dict(arrays)
        draws = {}
    return padded, orig_bucket, n_valid, draws


def compute_paired_coordinate_rmsd(
    pos_arm: torch.Tensor,
    pos_ref: torch.Tensor,
) -> dict[str, object]:
    """Compute per-sample direct and Kabsch-aligned coordinate RMSD (Angstrom) over valid atoms ``[S, M, 3]``."""
    if pos_arm.shape != pos_ref.shape or pos_arm.ndim != 3 or pos_arm.shape[-1] != 3:
        raise ValueError(f"expected matching [S, M, 3] tensors, got {tuple(pos_arm.shape)} vs {tuple(pos_ref.shape)}")
    a64 = pos_arm.detach().cpu().to(torch.float64)
    r64 = pos_ref.detach().cpu().to(torch.float64)
    direct_list: list[float] = []
    kabsch_list: list[float] = []
    for s in range(a64.shape[0]):
        pa = a64[s]
        pr = r64[s]
        diff = pa - pr
        direct = math.sqrt(float((diff * diff).sum(dim=-1).mean().item()))
        direct_list.append(round(direct, 4))

        pa_c = pa - pa.mean(dim=0, keepdim=True)
        pr_c = pr - pr.mean(dim=0, keepdim=True)
        cov = pa_c.transpose(0, 1) @ pr_c
        u, _, vh = torch.linalg.svd(cov)
        rot = u @ vh
        if float(torch.linalg.det(rot).item()) < 0.0:
            u_fix = u.clone()
            u_fix[:, -1] *= -1.0
            rot = u_fix @ vh
        aligned = pa_c @ rot
        kdiff = aligned - pr_c
        kabsch = math.sqrt(float((kdiff * kdiff).sum(dim=-1).mean().item()))
        kabsch_list.append(round(kabsch, 4))

    return {
        "direct_mean_a": round(statistics.mean(direct_list), 4),
        "direct_per_sample_a": direct_list,
        "kabsch_mean_a": round(statistics.mean(kabsch_list), 4),
        "kabsch_per_sample_a": kabsch_list,
    }


def build_synthetic_pairformer_block(
    *,
    c_z: int = PAIR_CHANNELS,
    c_s: int = 64,
    tri_heads: int = 4,
    tri_dim: int = 16,
    single_heads: int = 4,
    single_dim: int = 16,
    factor: int = 2,
    seed: int = 0,
    dtype: torch.dtype = torch.bfloat16,
    device: torch.device | str = "cpu",
) -> PairformerBlockWeights:
    """Build a small deterministic ``PairformerBlockWeights`` for CPU dry-run and unit tests."""
    g = torch.Generator().manual_seed(seed)

    def rand(*shape: int, scale: float = 0.05) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(device=device, dtype=dtype)

    def norm(c: int) -> tuple[torch.Tensor, torch.Tensor]:
        return (1.0 + rand(c, scale=0.05)).to(dtype=dtype), rand(c, scale=0.05)

    def trans(c: int) -> TransitionWeights:
        hidden = factor * c
        return TransitionWeights(*norm(c), rand(c, 2, hidden), rand(hidden, c))

    def trimul() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            *norm(c_z), rand(c_z, 2 * c_z), rand(c_z, 2 * c_z), *norm(c_z), rand(c_z, c_z), rand(c_z, c_z)
        )

    def triattn() -> TriangleAttentionWeights:
        hd = tri_heads * tri_dim
        return TriangleAttentionWeights(
            *norm(c_z),
            rand(c_z, tri_heads),
            q=rand(c_z, hd),
            k=rand(c_z, hd),
            v=rand(c_z, hd),
            gate=rand(c_z, hd),
            output=rand(hd, c_z),
            num_heads=tri_heads,
        )

    hd_s = single_heads * single_dim
    single_attn = PairBiasAttentionWeights(
        *norm(c_s),
        q=rand(c_s, hd_s),
        q_bias=rand(hd_s),
        k=rand(c_s, hd_s),
        v=rand(c_s, hd_s),
        gate=rand(c_s, hd_s),
        output=rand(hd_s, c_s),
        num_heads=single_heads,
    )
    return PairformerBlockWeights(
        PairUpdateWeights(trimul(), trimul(), triattn(), triattn(), trans(c_z)),
        PairLogitsWeights(*norm(c_z), rand(c_z, single_heads)),
        single_attn,
        trans(c_s),
    )


# ------------------------------------------------------------------ Part A: Trunk Z Scaling


@torch.no_grad()
def _build_real_trunk_inputs(
    model: Model,
    *,
    batch_path: Path,
    target_n: int,
    seed: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, int, int, float]:
    """Run real AF3 ``evoformer_embedding`` on a featurized PDB batch to produce Pairformer layer-0 inputs.

    Returns ``(z_init_cpu, single_in, pair_mask, seq_mask, orig_bucket, n_valid, evo_embed_s)`` where
    ``z_init_cpu`` is a zero-copy released CPU ``[N, N, 128]`` BF16 tensor with pages unlocked and
    all temporary embedding GPU buffers freed before returning.
    """
    if not batch_path.is_file():
        raise FileNotFoundError(f"missing target batch: {batch_path}")

    raw_payload = load_af3_batch(batch_path)
    padded_arrays, orig_bucket, n_valid, _ = prepare_target_batch(raw_payload["batch"], target_n)
    del raw_payload
    batch = batch_from_arrays(padded_arrays, device=device)
    del padded_arrays

    cfg = model.config
    n = int(target_n)
    is_cuda = device.type == "cuda"
    init_grid: HostGrid | None = None
    template_grid: HostGrid | None = None
    gathers = None
    target_feat = None
    permutation = None
    prev = None
    emb = None

    if is_cuda:
        torch.cuda.synchronize(device)
    t0 = time.perf_counter()
    try:
        gathers = model.atom_gathers(batch)
        target_feat = model.create_target_feat(batch, gathers)
        g_emb = torch.Generator(device=device).manual_seed(seed)
        permutation = msa_pass_permutations(batch["msa_mask"], 1, generator=g_emb)[0]
        prev = {
            "pair": None,
            "single": torch.zeros(n, cfg.seq_channel, dtype=torch.float32, device=device),
        }
        init_grid = HostGrid(n, cfg.pair_channel, target_feat.dtype, pin=is_cuda)
        template_grid = HostGrid(
            n,
            template_channels(model.evoformer_scope.child("template_embedding")),
            target_feat.dtype,
            pin=is_cuda,
        )
        emb = evoformer_embedding(
            model.evoformer_scope,
            batch,
            prev,
            target_feat,
            permutation=permutation,
            num_msa=cfg.num_msa,
            max_relative_idx=cfg.max_relative_idx,
            max_relative_chain=cfg.max_relative_chain,
            ops=model.trunk_ops,
            release_prev=True,
            host_grid=init_grid,
            template_grid=template_grid,
        )
        single_in = emb.single.detach().contiguous()
        pair_mask = emb.pair_mask.detach().contiguous()
        seq_mask = emb.seq_mask.detach().contiguous()
        # Drop emb immediately so its PairStream ring buffers are released before grid release.
        emb = None
        if is_cuda:
            torch.cuda.synchronize(device)
        z_init_cpu = init_grid.release()
        evo_embed_s = round(time.perf_counter() - t0, 2)
    finally:
        if template_grid is not None and not template_grid.closed:
            template_grid.close()
        if init_grid is not None and not init_grid.closed:
            init_grid.close()
        batch = None
        target_feat = None
        gathers = None
        prev = None
        permutation = None
        emb = None
        init_grid = None
        template_grid = None
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    return z_init_cpu, single_in, pair_mask, seq_mask, orig_bucket, n_valid, evo_embed_s


@torch.no_grad()
def _run_trunk_mode(
    w_blk: PairformerBlockWeights,
    *,
    n: int,
    mode: str,
    z_init_cpu: torch.Tensor,
    single_in: torch.Tensor,
    pair_mask: torch.Tensor,
    seq_mask: torch.Tensor,
    policy: FastPolicy,
    repeats: int,
    device: torch.device,
) -> dict:
    """Measure one Part-A Trunk Z mode at length ``n`` starting from real ``z_init_cpu``."""
    is_cuda = device.type == "cuda"
    gc.collect()
    if is_cuda:
        torch.cuda.empty_cache()
        torch.cuda.synchronize(device)
        base_alloc_gib = round(torch.cuda.memory_allocated(device) / GIB, 3)
        torch.cuda.reset_peak_memory_stats(device)
    else:
        base_alloc_gib = 0.0

    z_gpu: torch.Tensor | None = None
    host_grid: HostGrid | None = None
    stream: PairStream | None = None
    split_stream: SplitMantissaPairStream | None = None
    step_fn = None

    persistent_z_gpu_bytes = 0
    host_z_bytes = 0
    times_s: list[float] = []
    status = "ok"
    error_msg: str | None = None
    out_finite = True

    try:
        if mode == "bf16_resident":
            z_gpu = torch.empty((n, n, PAIR_CHANNELS), dtype=torch.bfloat16, device=device)
            for start, stop in band_bounds(n, policy.band_rows):
                z_gpu[start:stop].copy_(z_init_cpu[start:stop])
            persistent_z_gpu_bytes = int(z_gpu.nbytes)
            host_z_bytes = 0

            def _step_resident(_z: torch.Tensor = z_gpu) -> torch.Tensor:
                _, single_out = gpu_stacks.pairformer_iteration(
                    w_blk,
                    _z,
                    pair_mask,
                    single_in,
                    seq_mask,
                    policy=policy,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    inplace=True,
                )
                return single_out

            step_fn = _step_resident

        elif mode == "bf16_host_offload":
            host_grid = HostGrid(n, PAIR_CHANNELS, torch.bfloat16, pin=is_cuda)
            if host_grid.layout != "rows":
                raise RuntimeError(f"expected HostGrid layout='rows', got {host_grid.layout!r}")
            host_grid.data.view(n, n, PAIR_CHANNELS).copy_(z_init_cpu)
            stream = PairStream(host_grid, device, band_rows=policy.band_rows)
            persistent_z_gpu_bytes = 0
            host_z_bytes = int(host_grid.nbytes)

            def _step_host(_stream: PairStream = stream) -> torch.Tensor:
                _, single_out = host_stacks.pairformer_stack(
                    [w_blk],
                    _stream,
                    single_in,
                    pair_mask,
                    seq_mask,
                    policy=policy,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    chained=True,
                )
                return single_out

            step_fn = _step_host

        elif mode in ("mxfp8_i4lo", "int4_i8lo"):
            split_stream = SplitMantissaPairStream(
                n,
                device,
                band_rows=policy.band_rows,
                mode=mode,
                backend=policy.backend,
            )
            split_stream.initialize_from_cpu_tensor(z_init_cpu, band_rows=policy.band_rows)
            persistent_z_gpu_bytes = split_stream.gpu_z_nbytes
            host_z_bytes = split_stream.host_z_nbytes

            def _step_split(_stream: SplitMantissaPairStream = split_stream) -> torch.Tensor:
                _, single_out = host_stacks.pairformer_stack(
                    [w_blk],
                    _stream,
                    single_in,
                    pair_mask,
                    seq_mask,
                    policy=policy,
                    conventions=AF3_TRUNK_CONVENTIONS,
                    chained=True,
                )
                return single_out

            step_fn = _step_split

        else:
            raise ValueError(f"unknown trunk mode {mode!r}")

        # 1 untimed warm-up block
        s_warm = step_fn()
        if is_cuda:
            torch.cuda.synchronize(device)
        out_finite = bool(torch.isfinite(s_warm).all().item())
        del s_warm

        for _ in range(repeats):
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            s_out = step_fn()
            if is_cuda:
                torch.cuda.synchronize(device)
            times_s.append(time.perf_counter() - t0)
            out_finite = out_finite and bool(torch.isfinite(s_out).all().item())
            del s_out

    except torch.OutOfMemoryError as exc:
        status = "oom"
        error_msg = str(exc)
        out_finite = False
    finally:
        if is_cuda:
            peak_alloc_gib = round(torch.cuda.max_memory_allocated(device) / GIB, 3)
            peak_res_gib = round(torch.cuda.max_memory_reserved(device) / GIB, 3)
        else:
            peak_alloc_gib = 0.0
            peak_res_gib = 0.0
        step_fn = None
        if split_stream is not None:
            split_stream.close()
        if host_grid is not None:
            host_grid.close()
        z_gpu = None
        stream = None
        split_stream = None
        host_grid = None
        gc.collect()
        if is_cuda:
            torch.cuda.empty_cache()

    rec: dict[str, object] = {
        "mode": mode,
        "n": n,
        "status": status,
        "persistent_z_gpu_gib": round(persistent_z_gpu_bytes / GIB, 3),
        "host_z_gib": round(host_z_bytes / GIB, 3),
        "base_allocated_gib": base_alloc_gib,
        "peak_allocated_gib": peak_alloc_gib,
        "peak_reserved_gib": peak_res_gib,
        "repeats": len(times_s),
        "out_finite": out_finite,
    }
    if times_s:
        med = statistics.median(times_s)
        mn, mx = min(times_s), max(times_s)
        rec.update(
            {
                "median_s": round(med, 4),
                "min_s": round(mn, 4),
                "max_s": round(mx, 4),
                "spread_pct": round(100.0 * (mx - mn) / max(med, 1e-12), 2),
                "times_s": [round(t, 4) for t in times_s],
            }
        )
    if error_msg is not None:
        rec["error"] = error_msg
    return rec


@torch.no_grad()
def run_part_a_trunk(
    params,
    *,
    data_dir: Path,
    target_keys: Sequence[str],
    repeats: int,
    band_rows: int,
    trimul_band_rows: int,
    seed: int,
    device: torch.device,
    payload: dict,
    out_json: Path,
    backend: str = "triton",
) -> None:
    """Run Part A (Trunk Z scaling on real ``evoformer_embedding`` inputs across ``target_keys``)."""
    policy = FastPolicy(
        dtype=torch.bfloat16,
        backend=backend,
        band_rows=band_rows,
        trimul_band_rows=trimul_band_rows,
    )
    model = Model(
        params,
        config=OfficialAF3Config(),
        policy=PrecisionPolicy("official"),
        fast_policy=policy,
        offload_whole_trunk=True,
        offload_whole_chained=True,
    )
    w_blk = pairformer_block(ParamScope(params, TRUNK_PAIRFORMER_SCOPE, 0), single=True)
    trunk_results: dict[str, dict] = payload.setdefault("part_a_trunk", {})

    for tkey in target_keys:
        spec = LONG_TARGETS[tkey]
        n = spec.target_n
        n_key = str(n)
        batch_path = data_dir / spec.path

        print(f"\n[Part A Trunk {tkey} ({spec.name}, N={n})] building real evoformer_embedding ...", flush=True)
        z_init_cpu, single_in, pair_mask, seq_mask, orig_bucket, n_valid, evo_s = _build_real_trunk_inputs(
            model,
            batch_path=batch_path,
            target_n=n,
            seed=seed,
            device=device,
        )
        print(
            f"[Part A Trunk {tkey} ({spec.name}, N={n})] evoformer_embedding done in {evo_s}s "
            f"(orig_bucket={orig_bucket}, n_valid={n_valid}, target_n={n})",
            flush=True,
        )

        size_rec: dict[str, object] = {
            "n": n,
            "target_key": tkey,
            "name": spec.name,
            "batch_path": str(batch_path),
            "orig_bucket": orig_bucket,
            "n_valid": n_valid,
            "target_n": n,
            "input_source": "real_evoformer_embedding",
            "evoformer_embed_s": evo_s,
            "modes": {},
        }
        trunk_results[n_key] = size_rec
        modes_dict: dict[str, dict] = size_rec["modes"]
        _write_json_atomic(out_json, payload)

        try:
            for mode in TRUNK_MODES:
                print(f"[Part A Trunk {tkey} ({spec.name}, N={n}) mode={mode}] starting ...", flush=True)
                rec = _run_trunk_mode(
                    w_blk,
                    n=n,
                    mode=mode,
                    z_init_cpu=z_init_cpu,
                    single_in=single_in,
                    pair_mask=pair_mask,
                    seq_mask=seq_mask,
                    policy=policy,
                    repeats=repeats,
                    device=device,
                )
                modes_dict[mode] = rec
                if rec["status"] == "ok":
                    print(
                        f"[Part A Trunk {tkey} ({spec.name}, N={n}) mode={mode:18s}] "
                        f"Z_gpu={rec['persistent_z_gpu_gib']:.3f}GiB Z_host={rec['host_z_gib']:.3f}GiB "
                        f"peak={rec['peak_allocated_gib']:.3f}/{rec['peak_reserved_gib']:.3f}GiB "
                        f"med={rec['median_s']:.4f}s (spread={rec['spread_pct']:.2f}%)",
                        flush=True,
                    )
                else:
                    print(
                        f"[Part A Trunk {tkey} ({spec.name}, N={n}) mode={mode:18s}] OOM "
                        f"peak={rec['peak_allocated_gib']:.3f}/{rec['peak_reserved_gib']:.3f}GiB",
                        flush=True,
                    )
                _write_json_atomic(out_json, payload)

            # Attach paired speedups vs bf16_host_offload and bf16_resident when available.
            host_med = modes_dict.get("bf16_host_offload", {}).get("median_s")
            res_med = modes_dict.get("bf16_resident", {}).get("median_s")
            for rec in modes_dict.values():
                if rec.get("status") == "ok" and rec.get("median_s"):
                    if host_med:
                        rec["speedup_vs_bf16_host_offload_x"] = round(host_med / rec["median_s"], 3)
                    if res_med:
                        rec["speedup_vs_bf16_resident_x"] = round(res_med / rec["median_s"], 3)
            _write_json_atomic(out_json, payload)
        finally:
            del z_init_cpu, single_in, seq_mask, pair_mask
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()


# ------------------------------------------------------------------ Part B: Diffusion L Scaling


def _diffusion_arm_config(arm_name: str) -> dict:
    if arm_name == "bf16_resident":
        return {
            "cache_dtype": torch.bfloat16,
            "offload_whole": True,
            "host_logits": False,
            "cuda_graph": True,
            "allow_eager_fallback": True,
        }
    if arm_name == "bf16_host_offload":
        return {
            "cache_dtype": torch.bfloat16,
            "offload_whole": True,
            "host_logits": True,
            "cuda_graph": True,
            "allow_eager_fallback": True,
        }
    if arm_name == "packed_int4":
        return {
            "packed_cache": "int4",
            "offload_whole": True,
            "cuda_graph": True,
            "allow_eager_fallback": True,
        }
    if arm_name == "packed_u2max_3d":
        return {
            "packed_cache": "u2max-3d",
            "offload_whole": True,
            "cuda_graph": False,
            "allow_eager_fallback": False,
        }
    raise ValueError(f"unknown diffusion arm {arm_name!r}; expected one of {DIFFUSION_ARMS}")


def _cache_bytes_from_static(static: af3_diffusion.DiffusionStatic) -> tuple[int, int]:
    gpu_bytes = 0
    host_bytes = 0
    if static.token_pair_logits is not None:
        gpu_bytes += sum(int(t.nbytes) for t in static.token_pair_logits)
    if static.token_pair_act is not None:
        gpu_bytes += int(static.token_pair_act.nbytes)
    if static.token_logits_packed is not None:
        gpu_bytes += int(static.token_logits_packed.gpu_nbytes)
        host_bytes += int(static.token_logits_packed.host_nbytes)
    if static.token_logits_host is not None:
        host_bytes += int(static.token_logits_host.nbytes)
        if static.token_logits_buffers is not None:
            gpu_bytes += sum(int(b.nbytes) for b in static.token_logits_buffers)
    return gpu_bytes, host_bytes


@contextlib.contextmanager
def _spy_u2max_session(stats: dict):
    """Lightweight benchmark-only spy on ``PackedLogitSession`` for active-tile and slab metrics."""
    orig_active = PackedLogitSession.active_tiles_for_step
    orig_close = PackedLogitSession.close

    def _wrapped_active(self_sess: PackedLogitSession, sigma, *, slot: int = 0):
        res = orig_active(self_sess, sigma, slot=slot)
        if res is not None:
            active_ids = res[0]
            k_act = int(active_ids.numel())
            total_tiles = int(self_sess.cache.nt * self_sess.cache.nt)
            stats["low_sigma_calls"] += 1
            stats["active_tile_fracs"].append(k_act / max(1, total_tiles))
            stats["max_active_tiles"] = max(stats["max_active_tiles"], k_act)
        return res

    def _wrapped_close(self_sess: PackedLogitSession):
        if not self_sess.closed:
            slab_bytes = (
                sum(int(t.nbytes) for t in self_sess._gpu_codes)
                + sum(int(t.nbytes) for t in self_sess._gpu_scales)
                + (int(self_sess._gpu_slot.nbytes) if self_sess._gpu_slot is not None else 0)
                + (int(self_sess._gpu_blk.nbytes) if self_sess._gpu_blk is not None else 0)
            )
            stats["slab_gpu_bytes"] = max(stats["slab_gpu_bytes"], slab_bytes)
            stats["slab_cap"] = max(stats["slab_cap"], int(self_sess._slab_cap))
        return orig_close(self_sess)

    PackedLogitSession.active_tiles_for_step = _wrapped_active
    PackedLogitSession.close = _wrapped_close
    try:
        yield
    finally:
        PackedLogitSession.active_tiles_for_step = orig_active
        PackedLogitSession.close = orig_close


@torch.no_grad()
def _run_diffusion_warmup(
    model: Model,
    batch: dict,
    embeddings: dict,
    gathers,
    *,
    draws: dict,
    num_samples: int,
    band_rows: int,
    device: torch.device,
) -> None:
    """Short untimed JIT warmup compiling bf16, int4, and u2max-3d (both high & low sigma) kernels."""
    warmup_specs = (
        ("bf16", 2, {"cache_dtype": torch.bfloat16, "offload_whole": True, "cuda_graph": False}),
        ("int4", 2, {"packed_cache": "int4", "offload_whole": True, "cuda_graph": False}),
        # 3 steps reaches sigma <= 16.0 on step 2 with prior centroids so HAS_RES=True also compiles.
        ("u2max-3d", 3, {"packed_cache": "u2max-3d", "offload_whole": True, "cuda_graph": False}),
    )
    print("[Part B warmup] compiling Triton kernels (bf16 + int4 + u2max-3d) ...", flush=True)
    for label, steps, kw in warmup_specs:
        g = torch.Generator(device=device).manual_seed(999)
        t0 = time.perf_counter()
        try:
            out = model.sample_diffusion(
                batch,
                dict(embeddings),
                num_samples=num_samples,
                batch_samples=True,
                num_steps=steps,
                band_rows=band_rows,
                gathers=gathers,
                generator=g,
                **kw,
                **draws,
            )
            torch.cuda.synchronize(device)
            del out
            print(f"[Part B warmup] {label} ({steps} steps) ready in {time.perf_counter() - t0:.2f}s", flush=True)
        except torch.OutOfMemoryError as exc:
            print(f"[Part B warmup] {label} skipped due to OOM: {str(exc)[:120]}", flush=True)
        finally:
            gc.collect()
            torch.cuda.empty_cache()


@torch.no_grad()
def _run_one_diffusion_attempt(
    model: Model,
    batch: dict,
    embeddings: dict,
    gathers,
    *,
    rng_state: torch.Tensor,
    draws: dict,
    num_samples: int,
    num_steps: int,
    band_rows: int,
    arm_name: str,
    sample_kw: dict,
    device: torch.device,
) -> tuple[torch.Tensor, dict]:
    """Execute one ``Model.sample_diffusion`` call with static/denoise peak split and session spy."""
    g_arm = torch.Generator(device=device)
    g_arm.set_state(rng_state)
    emb_arm = dict(embeddings)
    sampling = {
        "num_samples": num_samples,
        "batch_samples": True,
        "num_steps": num_steps,
        "cache_pair_logits": True,
        "cache_pair_cond": True,
        "cache_static": True,
        "band_rows": band_rows,
        "gathers": gathers,
        "generator": g_arm,
        **sample_kw,
        **draws,
    }

    static_info: dict[str, object] = {
        "static_build_s": 0.0,
        "cache_gpu_bytes": 0,
        "cache_host_bytes": 0,
        "static_peak_alloc_bytes": 0,
        "static_peak_res_bytes": 0,
        "packed_ref": None,
        "packed_closed": None,
    }
    u2_stats: dict[str, object] = {
        "low_sigma_calls": 0,
        "active_tile_fracs": [],
        "max_active_tiles": 0,
        "slab_gpu_bytes": 0,
        "slab_cap": 0,
    }

    orig_static = af3_diffusion.diffusion_static

    def _instrumented_static(*s_args, **s_kwargs):
        torch.cuda.synchronize(device)
        t0 = time.perf_counter()
        res = orig_static(*s_args, **s_kwargs)
        torch.cuda.synchronize(device)
        static_info["static_build_s"] = round(time.perf_counter() - t0, 3)
        gpu_b, host_b = _cache_bytes_from_static(res)
        static_info["cache_gpu_bytes"] = gpu_b
        static_info["cache_host_bytes"] = host_b
        static_info["packed_ref"] = res.token_logits_packed
        static_info["static_peak_alloc_bytes"] = int(torch.cuda.max_memory_allocated(device))
        static_info["static_peak_res_bytes"] = int(torch.cuda.max_memory_reserved(device))
        # Reset peaks right after diffusion_static to isolate pure steady-state denoising VRAM.
        torch.cuda.reset_peak_memory_stats(device)
        return res

    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize(device)
    torch.cuda.reset_peak_memory_stats(device)

    af3_diffusion.diffusion_static = _instrumented_static
    spy_ctx = _spy_u2max_session(u2_stats) if arm_name == "packed_u2max_3d" else contextlib.nullcontext()
    try:
        with spy_ctx:
            t_diff0 = time.perf_counter()
            samples = model.sample_diffusion(batch, emb_arm, **sampling)
            torch.cuda.synchronize(device)
            total_diff_s = round(time.perf_counter() - t_diff0, 3)
    finally:
        af3_diffusion.diffusion_static = orig_static
        packed_ref = static_info.pop("packed_ref", None)
        if packed_ref is not None:
            static_info["packed_closed"] = bool(packed_ref.closed)
            del packed_ref

    denoise_peak_alloc_b = int(torch.cuda.max_memory_allocated(device))
    denoise_peak_res_b = int(torch.cuda.max_memory_reserved(device))
    diff_peak_alloc_b = max(int(static_info["static_peak_alloc_bytes"]), denoise_peak_alloc_b)
    diff_peak_res_b = max(int(static_info["static_peak_res_bytes"]), denoise_peak_res_b)

    atom_mask = batch["pred_dense_atom_mask"].to(dtype=torch.bool)
    pos = samples["atom_positions"]
    valid_pos_cpu = pos[:, atom_mask].detach().cpu().float()
    coords_finite = bool(torch.isfinite(pos).all().item())
    del samples, pos

    static_s = float(static_info["static_build_s"])
    denoise_s = round(max(total_diff_s - static_s, 0.0), 3)
    metrics: dict[str, object] = {
        "static_build_s": static_s,
        "denoise_s": denoise_s,
        "diffusion_total_s": total_diff_s,
        "cache_gpu_gib": round(int(static_info["cache_gpu_bytes"]) / GIB, 3),
        "cache_host_gib": round(int(static_info["cache_host_bytes"]) / GIB, 3),
        "static_peak_allocated_gib": round(int(static_info["static_peak_alloc_bytes"]) / GIB, 3),
        "static_peak_reserved_gib": round(int(static_info["static_peak_res_bytes"]) / GIB, 3),
        "diff_peak_allocated_gib": round(diff_peak_alloc_b / GIB, 3),
        "diff_peak_reserved_gib": round(diff_peak_res_b / GIB, 3),
        "denoise_peak_allocated_gib": round(denoise_peak_alloc_b / GIB, 3),
        "denoise_peak_reserved_gib": round(denoise_peak_res_b / GIB, 3),
        "packed_closed": static_info["packed_closed"],
        "coords_finite": coords_finite,
    }
    if arm_name == "packed_u2max_3d":
        fracs: list[float] = u2_stats["active_tile_fracs"]
        metrics["u2max_3d_session"] = {
            "low_sigma_calls": int(u2_stats["low_sigma_calls"]),
            "mean_active_tile_frac": round(statistics.mean(fracs), 5) if fracs else 0.0,
            "max_active_tiles": int(u2_stats["max_active_tiles"]),
            "slab_gpu_mib": round(int(u2_stats["slab_gpu_bytes"]) / MIB, 3),
            "slab_cap": int(u2_stats["slab_cap"]),
        }
    return valid_pos_cpu, metrics


@torch.no_grad()
def run_part_b_diffusion(
    params,
    *,
    data_dir: Path,
    target_keys: Sequence[str],
    num_recycles: int,
    num_samples: int,
    num_steps: int,
    band_rows: int,
    trimul_band_rows: int,
    seed: int,
    device: torch.device,
    payload: dict,
    out_json: Path,
) -> None:
    """Run Part B (real production ``Model.sample_diffusion`` across long PDB complexes)."""
    fast_pol = FastPolicy(
        dtype=torch.bfloat16,
        backend="triton",
        band_rows=band_rows,
        trimul_band_rows=trimul_band_rows,
    )
    model = Model(
        params,
        config=OfficialAF3Config(),
        policy=PrecisionPolicy("official"),
        fast_policy=fast_pol,
        offload_whole_trunk=True,
        offload_whole_chained=True,
    )
    diff_results: dict[str, dict] = payload.setdefault("part_b_diffusion", {})
    warmed_up = False

    for tkey in target_keys:
        spec = LONG_TARGETS[tkey]
        batch_path = data_dir / spec.path
        if not batch_path.is_file():
            raise FileNotFoundError(f"missing target batch for {tkey} ({spec.name}): {batch_path}")

        print(f"\n[Part B {tkey} ({spec.name})] loading {batch_path} ...", flush=True)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, orig_bucket, n_valid, draws = prepare_target_batch(raw_payload["batch"], spec.target_n)
        del raw_payload
        batch = batch_from_arrays(padded_arrays, device=device)
        del padded_arrays

        gathers = model.atom_gathers(batch)
        g_trunk = torch.Generator(device=device).manual_seed(seed)

        torch.cuda.synchronize(device)
        t_trunk0 = time.perf_counter()
        embeddings = model.run_trunk(batch, num_recycles=num_recycles, generator=g_trunk, gathers=gathers)
        torch.cuda.synchronize(device)
        trunk_s = round(time.perf_counter() - t_trunk0, 2)
        rng_after_trunk = g_trunk.get_state().clone()
        print(
            f"[Part B {tkey} ({spec.name})] trunk ({num_recycles + 1} pass) done in {trunk_s}s "
            f"(orig_bucket={orig_bucket}, n_valid={n_valid}, target_n={spec.target_n})",
            flush=True,
        )

        target_rec: dict[str, object] = {
            "target_key": tkey,
            "name": spec.name,
            "batch_path": str(batch_path),
            "orig_bucket": orig_bucket,
            "n_valid": n_valid,
            "target_n": spec.target_n,
            "draws": draws,
            "trunk_passes": num_recycles + 1,
            "trunk_s": trunk_s,
            "arms": {},
        }
        diff_results[tkey] = target_rec
        arms_dict: dict[str, dict] = target_rec["arms"]
        ref_pos_cpu: torch.Tensor | None = None

        try:
            if not warmed_up:
                _run_diffusion_warmup(
                    model,
                    batch,
                    embeddings,
                    gathers,
                    draws=draws,
                    num_samples=num_samples,
                    band_rows=band_rows,
                    device=device,
                )
                warmed_up = True

            for arm_name in DIFFUSION_ARMS:
                cfg = _diffusion_arm_config(arm_name)
                allow_fallback = bool(cfg.pop("allow_eager_fallback"))
                req_cg = bool(cfg["cuda_graph"])
                print(
                    f"[Part B {tkey} ({spec.name}) arm={arm_name}] starting (cuda_graph={req_cg}) ...",
                    flush=True,
                )

                rec: dict[str, object] = {
                    "arm": arm_name,
                    "cuda_graph_requested": req_cg,
                    "cuda_graph_used": req_cg,
                    "cuda_graph_oom": False,
                }
                pos_cpu: torch.Tensor | None = None

                try:
                    pos_cpu, metrics = _run_one_diffusion_attempt(
                        model,
                        batch,
                        embeddings,
                        gathers,
                        rng_state=rng_after_trunk,
                        draws=draws,
                        num_samples=num_samples,
                        num_steps=num_steps,
                        band_rows=band_rows,
                        arm_name=arm_name,
                        sample_kw=cfg,
                        device=device,
                    )
                    rec["status"] = "ok"
                    rec.update(metrics)
                except torch.OutOfMemoryError as exc:
                    cg_oom_err: str | None = str(exc)
                    oom_alloc_gib = round(torch.cuda.max_memory_allocated(device) / GIB, 3)
                    oom_res_gib = round(torch.cuda.max_memory_reserved(device) / GIB, 3)
                else:
                    cg_oom_err = None
                    oom_alloc_gib = 0.0
                    oom_res_gib = 0.0

                # Run eager fallback strictly OUTSIDE the except block so Python releases
                # exc.__traceback__ and frees the failed attempt's GPU cache before retry.
                if cg_oom_err is not None:
                    gc.collect()
                    torch.cuda.empty_cache()
                    if req_cg and allow_fallback:
                        rec["cuda_graph_oom"] = True
                        rec["cuda_graph_oom_error"] = cg_oom_err
                        rec["cuda_graph_oom_allocated_gib"] = oom_alloc_gib
                        rec["cuda_graph_oom_reserved_gib"] = oom_res_gib
                        print(
                            f"  [Part B {tkey} {arm_name}] cuda_graph=True OOM; retrying with cuda_graph=False ...",
                            flush=True,
                        )
                        eager_cfg = {**cfg, "cuda_graph": False}
                        eager_oom_err: str | None = None
                        try:
                            pos_cpu, metrics = _run_one_diffusion_attempt(
                                model,
                                batch,
                                embeddings,
                                gathers,
                                rng_state=rng_after_trunk,
                                draws=draws,
                                num_samples=num_samples,
                                num_steps=num_steps,
                                band_rows=band_rows,
                                arm_name=arm_name,
                                sample_kw=eager_cfg,
                                device=device,
                            )
                            rec["status"] = "ok_eager_fallback"
                            rec["cuda_graph_used"] = False
                            rec.update(metrics)
                        except torch.OutOfMemoryError as exc2:
                            eager_oom_err = str(exc2)
                            rec["diff_peak_allocated_gib"] = round(torch.cuda.max_memory_allocated(device) / GIB, 3)
                            rec["diff_peak_reserved_gib"] = round(torch.cuda.max_memory_reserved(device) / GIB, 3)
                        if eager_oom_err is not None:
                            gc.collect()
                            torch.cuda.empty_cache()
                            rec["status"] = "oom"
                            rec["cuda_graph_used"] = False
                            rec["eager_oom"] = True
                            rec["error"] = eager_oom_err
                    else:
                        rec["status"] = "oom"
                        rec["diff_peak_allocated_gib"] = oom_alloc_gib
                        rec["diff_peak_reserved_gib"] = oom_res_gib
                        rec["error"] = cg_oom_err

                if pos_cpu is not None:
                    if arm_name == "bf16_resident":
                        ref_pos_cpu = pos_cpu
                    elif ref_pos_cpu is not None:
                        rec["rmsd_vs_bf16_resident"] = compute_paired_coordinate_rmsd(pos_cpu, ref_pos_cpu)
                    del pos_cpu

                arms_dict[arm_name] = rec
                if str(rec["status"]).startswith("ok"):
                    u2_extra = ""
                    if "u2max_3d_session" in rec:
                        u2 = rec["u2max_3d_session"]
                        u2_extra = (
                            f" active={u2['mean_active_tile_frac'] * 100:.2f}% "
                            f"maxK={u2['max_active_tiles']} slab={u2['slab_gpu_mib']:.1f}MiB"
                        )
                    rmsd_extra = ""
                    if "rmsd_vs_bf16_resident" in rec:
                        rm = rec["rmsd_vs_bf16_resident"]
                        rmsd_extra = f" rmsd={rm['direct_mean_a']}/{rm['kabsch_mean_a']}A"
                    print(
                        f"  [DONE {tkey} {arm_name:18s}] status={rec['status']} cg={rec['cuda_graph_used']} "
                        f"static={rec['static_build_s']}s denoise={rec['denoise_s']}s total={rec['diffusion_total_s']}s "
                        f"cache={rec['cache_gpu_gib']}GiB(GPU)/{rec['cache_host_gib']}GiB(Host) "
                        f"diffPeak={rec['diff_peak_allocated_gib']}/{rec['diff_peak_reserved_gib']}GiB "
                        f"denPeak={rec['denoise_peak_allocated_gib']}/{rec['denoise_peak_reserved_gib']}GiB "
                        f"closed={rec['packed_closed']} finite={rec['coords_finite']}{u2_extra}{rmsd_extra}",
                        flush=True,
                    )
                else:
                    print(f"  [OOM  {tkey} {arm_name:18s}] {rec.get('error', '')[:160]}", flush=True)

                gc.collect()
                torch.cuda.empty_cache()
                _write_json_atomic(out_json, payload)

            # Attach paired speedups vs bf16_host_offload and bf16_resident.
            host_den = arms_dict.get("bf16_host_offload", {}).get("denoise_s")
            host_tot = arms_dict.get("bf16_host_offload", {}).get("diffusion_total_s")
            res_den = arms_dict.get("bf16_resident", {}).get("denoise_s")
            res_tot = arms_dict.get("bf16_resident", {}).get("diffusion_total_s")
            for rec in arms_dict.values():
                if str(rec.get("status", "")).startswith("ok"):
                    if host_den and rec.get("denoise_s"):
                        rec["denoise_speedup_vs_bf16_host_x"] = round(host_den / rec["denoise_s"], 3)
                    if host_tot and rec.get("diffusion_total_s"):
                        rec["total_speedup_vs_bf16_host_x"] = round(host_tot / rec["diffusion_total_s"], 3)
                    if res_den and rec.get("denoise_s"):
                        rec["denoise_speedup_vs_bf16_resident_x"] = round(res_den / rec["denoise_s"], 3)
                    if res_tot and rec.get("diffusion_total_s"):
                        rec["total_speedup_vs_bf16_resident_x"] = round(res_tot / rec["diffusion_total_s"], 3)
            _write_json_atomic(out_json, payload)
        finally:
            close_pair(embeddings)
            del embeddings, batch, gathers, ref_pos_cpu
            gc.collect()
            torch.cuda.empty_cache()


# ------------------------------------------------------------------ Dry-Run & CLI


@torch.no_grad()
def run_cpu_dry_run(
    *,
    target_keys: Sequence[str],
    seed: int = 0,
) -> dict:
    """CPU dry-run validating ``SplitMantissaPairStream`` on a tiny Pairformer block + target catalog."""
    n, band_rows = 32, 16
    w_blk = build_synthetic_pairformer_block(c_z=PAIR_CHANNELS, c_s=64, seed=seed, dtype=torch.bfloat16, device="cpu")
    pol = FastPolicy(dtype=torch.bfloat16, backend="torch", band_rows=band_rows, trimul_band_rows=band_rows)

    g = torch.Generator().manual_seed(seed + 10)
    z_init = torch.randn((n, n, PAIR_CHANNELS), generator=g, dtype=torch.bfloat16).contiguous()
    single_in = torch.randn((n, 64), generator=g, dtype=torch.bfloat16)
    seq_mask = torch.ones((n,), dtype=torch.bfloat16)
    pair_mask = torch.ones((n, n), dtype=torch.bfloat16)

    z_ctrl, s_ctrl = gpu_stacks.pairformer_iteration(
        w_blk,
        z_init.clone(),
        pair_mask,
        single_in,
        seq_mask,
        policy=pol,
        conventions=AF3_TRUNK_CONVENTIONS,
        inplace=True,
    )

    split_checks: dict[str, dict] = {}
    for mode in ("mxfp8_i4lo", "int4_i8lo"):
        stream = SplitMantissaPairStream(n, "cpu", band_rows=band_rows, mode=mode, backend="torch")
        try:
            stream.initialize_from_cpu_tensor(z_init, band_rows=band_rows)
            _, s_out = host_stacks.pairformer_stack(
                [w_blk],
                stream,
                single_in,
                pair_mask,
                seq_mask,
                policy=pol,
                conventions=AF3_TRUNK_CONVENTIONS,
                chained=True,
            )
            z_out = stream.whole()
            z_rel = float((z_out.float() - z_ctrl.float()).norm().item()) / max(float(z_ctrl.float().norm().item()), 1e-12)
            s_rel = float((s_out.float() - s_ctrl.float()).norm().item()) / max(float(s_ctrl.float().norm().item()), 1e-12)
            z_finite = bool(torch.isfinite(z_out).all().item())
            s_finite = bool(torch.isfinite(s_out).all().item())
            gpu_b, host_b = stream.gpu_z_nbytes, stream.host_z_nbytes
        finally:
            stream.close()

        split_checks[mode] = {
            "n": n,
            "band_rows": band_rows,
            "gpu_bytes_per_pair": gpu_b // (n * n),
            "host_bytes_per_pair": host_b // (n * n),
            "z_finite": z_finite,
            "single_finite": s_finite,
            "z_rel_l2_vs_bf16": round(z_rel, 6),
            "single_rel_l2_vs_bf16": round(s_rel, 6),
            "closed_after_cleanup": bool(stream.closed and stream.lo_grid.closed),
        }

    # Validate LONG_TARGETS catalog and bucket_sizes compatibility.
    catalog_checks: dict[str, dict] = {}
    for tkey in target_keys:
        spec = LONG_TARGETS[tkey]
        catalog_checks[tkey] = {
            "name": spec.name,
            "path": spec.path,
            "target_n": spec.target_n,
            "bucket_sizes": list(bucket_sizes(spec.target_n)),
        }

    return {
        "trunk_input_source": "real_evoformer_embedding",
        "split_mantissa_cpu_checks": split_checks,
        "target_catalog": catalog_checks,
    }


def _parse_csv_list(raw: str) -> list[str]:
    return [tok.strip() for tok in raw.replace(":", ",").split(",") if tok.strip()]


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--part", choices=("all", "trunk", "diffusion"), default="all")
    ap.add_argument("--targets", type=str, default="2k,4k,8k,10k")
    ap.add_argument("--trunk-repeats", type=int, default=3)
    ap.add_argument("--num-recycles", type=int, default=0)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--band-rows", type=int, default=128)
    ap.add_argument("--trimul-band-rows", type=int, default=256)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--matmul-precision", choices=("high", "highest"), default="high")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--out-json", type=Path, required=True)
    args = ap.parse_args(argv)

    target_keys = _parse_csv_list(args.targets)
    for tk in target_keys:
        if tk not in LONG_TARGETS:
            raise ValueError(f"unknown target {tk!r}; expected one of {tuple(LONG_TARGETS)}")
    if args.trunk_repeats < 1:
        raise ValueError(f"trunk-repeats must be >= 1, got {args.trunk_repeats}")

    commit, dirty = _repo_clean_state()

    if args.mode == "dry-run":
        dry = run_cpu_dry_run(target_keys=target_keys, seed=args.seed)
        payload = {
            "benchmark": "long_input_split_mantissa_scaling",
            "mode": "dry-run",
            "part": args.part,
            "commit": commit,
            "unclean": dirty,
            "torch": torch.__version__,
            "dry_run": dry,
        }
        _write_json_atomic(args.out_json, payload)
        print(f"[long_input_split_mantissa dry-run] ok wrote {args.out_json}")
        return 0

    if not torch.cuda.is_available():
        raise RuntimeError("mode='run' requires a CUDA GPU")

    device = torch.device("cuda")
    torch.set_float32_matmul_precision(args.matmul_precision)
    thr_info = configure_and_verify_cpu_threads(None)
    cpu_info = read_cpu_info()
    gpu_info = read_gpu_hw_state()

    payload: dict[str, object] = {
        "benchmark": "long_input_split_mantissa_scaling",
        "mode": "run",
        "part": args.part,
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "allocator": allocator_in_effect(),
        "matmul_precision": args.matmul_precision,
        "torch": torch.__version__,
        "cpu_info": cpu_info,
        "gpu_hw_state": gpu_info,
        "thread_audit": thr_info,
        "config": {
            "targets": target_keys,
            "trunk_input_source": "real_evoformer_embedding",
            "trunk_repeats": args.trunk_repeats,
            "num_recycles": args.num_recycles,
            "num_samples": args.num_samples,
            "num_steps": args.num_steps,
            "band_rows": args.band_rows,
            "trimul_band_rows": args.trimul_band_rows,
            "seed": args.seed,
            "weights": str(args.weights),
            "data": str(args.data),
        },
    }
    _write_json_atomic(args.out_json, payload)

    if args.part in ("all", "trunk"):
        print("=== Level-1 Triton vs PyTorch Split-Mantissa Kernel Checks ===", flush=True)
        payload["level1_trunk_kernel_checks"] = run_level1_trunk_kernel_checks(device)
        _write_json_atomic(args.out_json, payload)
        print("=== Level-1 Kernel Checks PASSED ===", flush=True)

    t_load0 = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    torch.cuda.synchronize(device)
    load_s = round(time.perf_counter() - t_load0, 2)
    payload["weights_load_s"] = load_s
    print(f"[long_input_split_mantissa] loaded AF3 weights in {load_s}s", flush=True)
    _write_json_atomic(args.out_json, payload)

    if args.part in ("all", "trunk"):
        print("\n=== Part A: Trunk Z Real AF3 Pairformer Block Scaling ===", flush=True)
        run_part_a_trunk(
            params,
            data_dir=args.data,
            target_keys=target_keys,
            repeats=args.trunk_repeats,
            band_rows=args.band_rows,
            trimul_band_rows=args.trimul_band_rows,
            seed=args.seed,
            device=device,
            payload=payload,
            out_json=args.out_json,
        )

    if args.part in ("all", "diffusion"):
        print("\n=== Part B: Diffusion L Real Production Model.sample_diffusion Scaling ===", flush=True)
        run_part_b_diffusion(
            params,
            data_dir=args.data,
            target_keys=target_keys,
            num_recycles=args.num_recycles,
            num_samples=args.num_samples,
            num_steps=args.num_steps,
            band_rows=args.band_rows,
            trimul_band_rows=args.trimul_band_rows,
            seed=args.seed,
            device=device,
            payload=payload,
            out_json=args.out_json,
        )

    print(f"\n=== long_input_split_mantissa DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
