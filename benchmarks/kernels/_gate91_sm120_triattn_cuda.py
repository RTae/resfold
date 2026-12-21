"""Gate 91: Standalone Blackwell ``sm_120a`` TriAttn Breakout CUDA C++20 Kernels & CPU References.

Strictly outside ``src/``. Compiles via ``benchmarks.kernels._gate75_sm120a_ext.compile_sm120a_cuda_extension``
using a two-file ``(.cu, .cpp)`` split so ``nvcc`` never parses PyTorch headers.

Architecture (``D = 32``, ``H = 4``, ``BQ = 64``, ``BK = 64``, 4 warps = 128 threads, static SMEM
``32,384 B`` bulk / ``48,768 B`` DiagTile, strictly ``<= 49,152 B`` and ``<= 101,376 B``):
  1. Degree-3 FP32 minimax FMA polynomial ``exp2`` (``fma_poly_exp2_f32``, max rel err ``1.03e-4 < 1.5e-4``,
     exact ``p(0) = 1``, ``p(1) = 2``), with compile-time ``exp_mode``:
       - ``0``: 100% ``MUFU exp2f``
       - ``1``: 50/50 interleaved hybrid (``exp2f`` + ``fma_poly_exp2_f32`` across the 8 ``kb`` pairs)
       - ``2``: 100% ``fma_poly_exp2_f32``
  2. FlashAttention-4 exact conditional rescaling (``tau = 7.0f``): skips ``acc``/``l`` rescaling
     whenever ``tile_m - m_running <= tau``, keeping ``2^(s - m_running) <= 128.0`` with zero approximation.
  3. Warp-uniform online dead-tile skipping (``skip_thresh = 16.0f``, ``<= 0`` disables): evaluates
     ``__all_sync(0xFFFFFFFFu, row_dead)`` after ``QK^T + bias + mask`` and skips ``exp2``, ``P`` quant,
     and ``P @ V`` MMA completely with zero CTA barrier deadlock.
  4. Zero-``MUFU.RCP`` pre-``exp2`` power-of-2 ``UE4M3`` logit-shifted ``Direct-NVFP4 P`` (``mode = 1``):
     computes ``sh = clamp(floor(m_running - sg_max), -7, 6)``, packs exact power-of-2 ``UE4M3`` byte
     ``(7 - sh) << 3``, evaluates ``exp2((s - m_running) + sh + log2(6))`` directly into ``E2M1`` via
     ``cvt.rn.satfinite.e2m1x2.f32``, and executes 4x ``mma.sync...m16n8k64...e2m1.e2m1...ue4m3``.
  5. Constant-scale ``+1.0`` zero-``MUFU.RCP`` ``FP8 P`` (``mode = 0``) and ``DiagTile`` exact ``BF16``
     ``HMMA.16816`` protection on ``qt == kt`` (``hp_mode = 1``), double-buffered via ``cp.async.cg``.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from benchmarks.kernels import _gate75_sm120a_ext as sm120a_ext

# ------------------------------------------------------------------ Geometry, Math & SMEM Constants

TRIATTN_D = 32
TRIATTN_H = 4
TRIATTN_BQ = 64
TRIATTN_BK = 64
TRIATTN_NUM_WARPS = 4
TRIATTN_THREADS = TRIATTN_NUM_WARPS * 32  # 128

MODE_FP8_QKVP = 0
MODE_FP8QK_NVFP4PV = 1

HP_MODE_BULK = 0
HP_MODE_DIAGTILE = 1

EXP_MODE_MUFU = 0
EXP_MODE_HYBRID = 1
EXP_MODE_FMA_POLY = 2

DEFAULT_TAU = 7.0
DEFAULT_SKIP_THRESH = 16.0

FP8_E4M3_MAX = 448.0
NVFP4_E2M1_MAX = 6.0
NVFP4_UE4M3_TARGET = 64.0
NVFP4_UE4M3_MIN_POS = 0.001953125  # 2^-9
SCALE_FLOOR = 1e-12
MASKED_LOGIT_THRESHOLD = -1e20
MASKED_LOGIT_FILL = -1e30

LOG2_E = 1.4426950408889634
LOG2_SIX = math.log2(6.0)  # 2.584962500721156
INV_SIX = 1.0 / 6.0

# Minimax degree-3 polynomial on [0, 1] constrained to p(0) = 1.0, p(1) = 2.0 (C0-continuous at integers):
# max relative error over [0, 1] is 1.031e-4 (< 1.5e-4).
POLY_EXP2_C1 = 0.69542447
POLY_EXP2_C2 = 0.22630762
POLY_EXP2_C3 = 0.07826791

MAX_STATIC_SMEM_BYTES = 48 * 1024  # 49,152 B target budget
RTX_4090_SHARED_MEMORY = 101_376

# Verified E2M1 positive codebook: indices 0..7.
_E2M1_POS_VALUES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def compute_gate91_smem_bytes() -> dict[str, int]:
    """Return exact static shared-memory byte counts for Gate 91 SM120a kernels."""
    bq, bk, d = TRIATTN_BQ, TRIATTN_BK, TRIATTN_D
    stages = 2

    # Shared double-buffered bulk state (all arrays 16-byte aligned, zero struct padding):
    bulk_smem = (
        stages * bq * bk * 2  # bias_bf16[2][64][64] uint16 = 16,384 B
        + bq * bk  # p_q[64][64] uint8 = 4,096 B
        + bq * d  # q_fp8[64][32] uint8 = 2,048 B
        + stages * bk * d  # k_fp8[2][64][32] uint8 = 4,096 B
        + stages * d * bk  # v_q[2][32][64] uint8 = 4,096 B
        + bq * 4  # q_sf[64] float = 256 B
        + stages * bk * 4  # k_sf[2][64] float = 512 B
        + stages * d * 4  # v_sf[2][32] float = 256 B
        + stages * d * 4  # v_ue[2][32][4] uint8 = 256 B
        + bq * 4  # p_ue[64][4] uint8 = 256 B
        + stages * bk  # kmask[2][64] uint8 = 128 B
    )  # 32,384 B -> fits 3 CTAs/SM on SM120 (97,152 B <= 101,376 B)

    # DiagTile HP adds q_bf16, k_bf16, v_bf16 and expands p_stage union from 4,096 B to 8,192 B:
    diagtile_smem = (
        bulk_smem
        + bq * d * 2  # q_bf16[64][32] uint16 = 4,096 B
        + bk * d * 2  # k_bf16[64][32] uint16 = 4,096 B
        + d * bk * 2  # v_bf16[32][64] uint16 = 4,096 B
        + (bq * bk * 2 - bq * bk)  # p_stage union (bf16[64][64] vs q[64][64]) delta = +4,096 B
    )  # 48,768 B -> fits 2 CTAs/SM on SM120 (97,536 B <= 101,376 B)

    max_smem = max(bulk_smem, diagtile_smem)
    assert bulk_smem <= MAX_STATIC_SMEM_BYTES and bulk_smem <= RTX_4090_SHARED_MEMORY
    assert diagtile_smem <= MAX_STATIC_SMEM_BYTES and diagtile_smem <= RTX_4090_SHARED_MEMORY

    return {
        "triattn_prequant_breakout_kernel": 0,
        "triattn_breakout_bulk_smem_bytes": int(bulk_smem),
        "triattn_breakout_diagtile_smem_bytes": int(diagtile_smem),
        "max_kernel_smem_bytes": int(max_smem),
        "budget_48kib_bytes": MAX_STATIC_SMEM_BYTES,
        "rtx4090_limit_bytes": RTX_4090_SHARED_MEMORY,
        "bulk_ctas_per_sm120": int(RTX_4090_SHARED_MEMORY // bulk_smem),
        "diagtile_ctas_per_sm120": int(RTX_4090_SHARED_MEMORY // diagtile_smem),
    }


# ------------------------------------------------------------------ CUDA Source (.cu, no PyTorch headers)

GATE91_TRIATTN_SM120A_CU = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>
#include <cstring>

#ifndef RF_LAUNCH_KERNEL
#ifdef __CUDACC__
#define RF_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \
    kern<<<grid, block, smem, stream>>>(__VA_ARGS__)
#else
#define RF_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \
    do { (void)(grid); (void)(block); (void)(smem); (void)(stream); kern(__VA_ARGS__); } while (0)
#endif
#endif

namespace {

static constexpr int kD = 32;
static constexpr int kBQ = 64;
static constexpr int kBK = 64;
static constexpr int kThreads = 128;

static constexpr float kFp8Max = 448.0f;
static constexpr float kNvfp4Max = 6.0f;
static constexpr float kUeTarget = 64.0f;
static constexpr float kUeMinPos = 0.001953125f;
static constexpr float kScaleFloor = 1e-12f;
static constexpr float kMaskThresh = -1e20f;
static constexpr float kMaskFill = -1e30f;

static constexpr float kLog2E = 1.4426950408889634f;
static constexpr float kLog2Six = 2.584962500721156f;
static constexpr float kInvSix = 1.0f / 6.0f;
static constexpr float kFp8PShift = 1.0f;  // tau <= 7.0 -> 2^(s - m + 1.0) <= 256.0 <= 448.0

// Degree-3 minimax polynomial for 2^f on [0, 1] with exact p(0) = 1.0, p(1) = 2.0 (max rel err 1.031e-4).
static constexpr float kPolyExp2C1 = 0.69542447f;
static constexpr float kPolyExp2C2 = 0.22630762f;
static constexpr float kPolyExp2C3 = 0.07826791f;

__device__ __forceinline__ float bf16_u16_to_f32(uint16_t u) {
    return __bfloat162float(__ushort_as_bfloat16(u));
}

__device__ __forceinline__ uint16_t f32_to_bf16_u16(float x) {
    return __bfloat16_as_ushort(__float2bfloat16_rn(x));
}

__device__ __forceinline__ uint8_t f32_to_fp8_e4m3_u8(float x) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(x, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float fp8_e4m3_u8_to_f32(uint8_t u) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(static_cast<__nv_fp8_storage_t>(u), __NV_E4M3);
    return __half2float(__ushort_as_half(hr.x));
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_u8(float x) {
    if (!(x > 0.0f)) return 0u;
    const float clamped = fminf(fmaxf(x, kUeMinPos), kFp8Max);
    return static_cast<uint8_t>(f32_to_fp8_e4m3_u8(clamped) & 0x7Fu);
}

__device__ __forceinline__ float fma_poly_exp2_f32(float x) {
    const float z = fmaxf(x, -126.0f);
    const float kf = floorf(z);
    int k = static_cast<int>(kf);
    if (k <= -126) return 0.0f;
    float f = z - kf;
    if (k >= 127) {
        k = 127;
        f = 0.0f;
    }
    const float p = fmaf(fmaf(fmaf(kPolyExp2C3, f, kPolyExp2C2), f, kPolyExp2C1), f, 1.0f);
    const uint32_t exp_bits = static_cast<uint32_t>(k + 127) << 23;
    return p * __uint_as_float(exp_bits);
}

template <int kExpMode, int kSlot>
__device__ __forceinline__ float eval_exp2(float x) {
    if constexpr (kExpMode == 0) {
        return exp2f(x);
    } else if constexpr (kExpMode == 1) {
        if constexpr ((kSlot & 1) == 0) {
            return exp2f(x);
        } else {
            return fma_poly_exp2_f32(x);
        }
    } else {
        return fma_poly_exp2_f32(x);
    }
}

__device__ __forceinline__ bool warp_all_sync(bool pred) {
#ifdef __CUDACC__
    return __all_sync(0xFFFFFFFFu, pred ? 1 : 0) != 0;
#else
    return __ballot_sync(0xFFFFFFFFu, pred ? 1 : 0) == 0xFFFFFFFFu;
#endif
}

__device__ __forceinline__ void atomic_add_i64(int64_t* addr, int64_t val) {
#ifdef __CUDACC__
    atomicAdd(reinterpret_cast<unsigned long long*>(addr), static_cast<unsigned long long>(val));
#else
    *addr += val;
#endif
}

__device__ __forceinline__ void cp_async_cg_16b(void* smem_ptr, const void* gmem_ptr) {
#ifdef __CUDACC__
    const uint32_t smem_addr = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
    asm volatile(
        "cp.async.cg.shared.global [%0], [%1], 16;\n"
        :: "r"(smem_addr), "l"(gmem_ptr)
        : "memory"
    );
#else
    std::memcpy(smem_ptr, gmem_ptr, 16);
#endif
}

__device__ __forceinline__ void cp_async_commit() {
#ifdef __CUDACC__
    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_group_1() {
#ifdef __CUDACC__
    asm volatile("cp.async.wait_group 1;\n" ::: "memory");
#endif
}

__device__ __forceinline__ void cp_async_wait_all() {
#ifdef __CUDACC__
    asm volatile("cp.async.wait_group 0;\n" ::: "memory");
#endif
}

// Verified SM120a: first_arg -> HIGH nibble [7:4], second_arg -> LOW nibble [3:0].
__device__ __forceinline__ uint8_t ptx_cvt_e2m1x2_f32(float hi_val, float lo_val) {
#ifdef __CUDACC__
    uint16_t packed_u16 = 0u;
    asm volatile(
        "{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "mov.b16 %0, {b0, b0};\n\t"
        "}\n"
        : "=h"(packed_u16)
        : "f"(hi_val), "f"(lo_val)
    );
    return static_cast<uint8_t>(packed_u16 & 0xFFu);
#else
    (void)hi_val;
    (void)lo_val;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t load_u32_le_bytes(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint32_t load_u32_le_u16x2(const uint16_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
}

__device__ __forceinline__ void ptx_mma_nvfp4_m16n8k64(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4], uint32_t sfa, uint32_t sfb
) {
#ifdef __CUDACC__
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "r"(sfb)
    );
#else
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
    (void)a; (void)b; (void)sfa; (void)sfb;
#endif
}

__device__ __forceinline__ void ptx_mma_fp8_m16n8k32(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]
) {
#ifdef __CUDACC__
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#else
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
    (void)a; (void)b;
#endif
}

__device__ __forceinline__ void ptx_mma_bf16_m16n8k16(
    float d[4], const uint32_t a[4], const uint32_t b[2], const float c[4]
) {
#ifdef __CUDACC__
    asm volatile(
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3])
    );
#else
    d[0] = c[0]; d[1] = c[1]; d[2] = c[2]; d[3] = c[3];
    (void)a; (void)b;
#endif
}

__device__ __forceinline__ uint32_t pack_sfa_word(
    const uint8_t ue[64][4], int row_base, int group_id, int tid, int sf_layout
) {
    if (sf_layout == 0) {
        return static_cast<uint32_t>(ue[row_base + group_id][tid]) |
               (static_cast<uint32_t>(ue[row_base + group_id + 8][tid]) << 8);
    }
    if (tid == 0) return load_u32_le_bytes(ue[row_base + group_id]);
    if (tid == 1) return load_u32_le_bytes(ue[row_base + group_id + 8]);
    return 0u;
}

__device__ __forceinline__ uint32_t pack_sfb_word_v(
    const uint8_t ue[32][4], int col_base, int group_id, int tid, int sf_layout
) {
    if (sf_layout == 0) {
        return static_cast<uint32_t>(ue[col_base + group_id][tid]);
    }
    if (tid == 0) return load_u32_le_bytes(ue[col_base + group_id]);
    return 0u;
}

__device__ __forceinline__ float warp_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 16));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 8));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 4));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float quad_reduce_max(float v) {
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 2));
    v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, 1));
    return v;
}

__device__ __forceinline__ float quad_reduce_sum(float v) {
    v += __shfl_xor_sync(0xffffffffu, v, 2);
    v += __shfl_xor_sync(0xffffffffu, v, 1);
    return v;
}

// ------------------------------------------------------------------ Static SMEM Layouts (<= 48 KiB)

template <int kHpMode>
struct Gate91Smem;

template <>
struct alignas(16) Gate91Smem<0> {
    alignas(16) uint16_t bias_bf16[2][kBQ][kBK];
    alignas(16) uint8_t p_q[kBQ][kBK];
    alignas(16) uint8_t q_fp8[kBQ][kD];
    alignas(16) uint8_t k_fp8[2][kBK][kD];
    alignas(16) uint8_t v_q[2][kD][kBK];
    alignas(16) float q_sf[kBQ];
    alignas(16) float k_sf[2][kBK];
    alignas(16) float v_sf[2][kD];
    alignas(16) uint8_t v_ue[2][kD][4];
    alignas(16) uint8_t p_ue[kBQ][4];
    alignas(16) uint8_t kmask[2][kBK];
};
static_assert(sizeof(Gate91Smem<0>) == 32384 && sizeof(Gate91Smem<0>) <= 49152, "Bulk SMEM must fit 48 KiB");

template <>
struct alignas(16) Gate91Smem<1> {
    alignas(16) uint16_t bias_bf16[2][kBQ][kBK];
    alignas(16) uint16_t q_bf16[kBQ][kD];
    alignas(16) uint16_t k_bf16[kBK][kD];
    alignas(16) uint16_t v_bf16[kD][kBK];
    union alignas(16) {
        uint16_t bf16[kBQ][kBK];
        uint8_t q[kBQ][kBK];
    } p_stage;
    alignas(16) uint8_t q_fp8[kBQ][kD];
    alignas(16) uint8_t k_fp8[2][kBK][kD];
    alignas(16) uint8_t v_q[2][kD][kBK];
    alignas(16) float q_sf[kBQ];
    alignas(16) float k_sf[2][kBK];
    alignas(16) float v_sf[2][kD];
    alignas(16) uint8_t v_ue[2][kD][4];
    alignas(16) uint8_t p_ue[kBQ][4];
    alignas(16) uint8_t kmask[2][kBK];
};
static_assert(sizeof(Gate91Smem<1>) == 48768 && sizeof(Gate91Smem<1>) <= 49152, "DiagTile SMEM must fit 48 KiB");

template <int kHpMode>
__device__ __forceinline__ uint8_t (*get_smem_p_q(Gate91Smem<kHpMode>& smem))[kBK] {
    if constexpr (kHpMode == 0) {
        return smem.p_q;
    } else {
        return smem.p_stage.q;
    }
}

template <int kMode, int kHpMode>
__device__ __forceinline__ void stage_kv_bias_tile(
    Gate91Smem<kHpMode>& smem,
    int stage,
    int tid,
    int64_t b,
    int64_t bh,
    int64_t q0,
    int64_t kt,
    int64_t n_tok,
    int64_t n_ktiles,
    const uint8_t* __restrict__ k_q,
    const float* __restrict__ k_sf,
    const uint8_t* __restrict__ v_q_t,
    const float* __restrict__ v_sf_t,
    const uint8_t* __restrict__ v_ue_t,
    const uint16_t* __restrict__ bias_h,
    int64_t bias_stride_q,
    int64_t bias_stride_k,
    const uint8_t* __restrict__ key_mask,
    int64_t kmask_stride_b
) {
    const int64_t k0 = kt * kBK;
    const int64_t bh_vec_base = bh * n_tok * kD;

    // 1. Key mask & K/V scale factors (small, coalesced).
    if (tid < kBK) {
        const int64_t gk = k0 + tid;
        smem.kmask[stage][tid] = (gk < n_tok) ? key_mask[b * kmask_stride_b + gk] : 0u;
        smem.k_sf[stage][tid] = (gk < n_tok) ? k_sf[bh * n_tok + gk] : 0.0f;
    }
    if (tid < kD) {
        smem.v_sf[stage][tid] = v_sf_t[(bh * n_ktiles + kt) * kD + tid];
        if constexpr (kMode == 1) {
            const int64_t ue_off = ((bh * n_ktiles + kt) * kD + tid) * 4;
            smem.v_ue[stage][tid][0] = v_ue_t[ue_off + 0];
            smem.v_ue[stage][tid][1] = v_ue_t[ue_off + 1];
            smem.v_ue[stage][tid][2] = v_ue_t[ue_off + 2];
            smem.v_ue[stage][tid][3] = v_ue_t[ue_off + 3];
        }
    }

    // 2. K FP8 [64, 32] = 2,048 B (128 chunks of 16B = 1 per thread).
    const bool k_full_aligned =
        (k0 + kBK <= n_tok) && ((reinterpret_cast<uintptr_t>(k_q) & 15u) == 0u);
    if (k_full_aligned) {
        const int kr = tid >> 1;
        const int half16 = (tid & 1) * 16;
        cp_async_cg_16b(&smem.k_fp8[stage][kr][half16], &k_q[bh_vec_base + (k0 + kr) * kD + half16]);
    } else {
        for (int idx = tid; idx < kBK * kD; idx += kThreads) {
            const int kr = idx >> 5;
            const int dc = idx & 31;
            const int64_t gk = k0 + kr;
            smem.k_fp8[stage][kr][dc] = (gk < n_tok) ? k_q[bh_vec_base + gk * kD + dc] : 0u;
        }
    }

    // 3. V quantized tile: mode 0 = [32, 64] = 2,048 B (128 x 16B); mode 1 = [32, 32] = 1,024 B (64 x 16B).
    constexpr int kVCols = (kMode == 0) ? kBK : 32;
    constexpr int kVChunks = (kD * kVCols) / 16;
    const int64_t vt_base = (bh * n_ktiles + kt) * (kD * kVCols);
    if ((reinterpret_cast<uintptr_t>(v_q_t) & 15u) == 0u) {
        if (tid < kVChunks) {
            const int dc = (tid * 16) / kVCols;
            const int kc = (tid * 16) % kVCols;
            cp_async_cg_16b(&smem.v_q[stage][dc][kc], &v_q_t[vt_base + tid * 16]);
        }
    } else {
        for (int idx = tid; idx < kD * kVCols; idx += kThreads) {
            const int dc = idx / kVCols;
            const int kc = idx % kVCols;
            smem.v_q[stage][dc][kc] = v_q_t[vt_base + idx];
        }
    }

    // 4. Bias BF16 [64, 64] = 8,192 B (512 chunks of 16B = 4 per thread).
    const bool bias_aligned =
        (bias_stride_k == 1) &&
        (q0 + kBQ <= n_tok) &&
        (k0 + kBK <= n_tok) &&
        ((reinterpret_cast<uintptr_t>(bias_h) & 15u) == 0u) &&
        (((bias_stride_q * 2) & 15) == 0);
    if (bias_aligned) {
        #pragma unroll
        for (int pass = 0; pass < 4; ++pass) {
            const int chunk = pass * kThreads + tid;  // 0..511
            const int qr = chunk >> 3;                // 0..63
            const int kc = (chunk & 7) * 8;           // 0, 8, ..., 56
            cp_async_cg_16b(
                &smem.bias_bf16[stage][qr][kc],
                &bias_h[(q0 + qr) * bias_stride_q + (k0 + kc)]
            );
        }
    } else {
        for (int idx = tid; idx < kBQ * kBK; idx += kThreads) {
            const int qr = idx >> 6;
            const int kc = idx & 63;
            const int64_t gq = q0 + qr;
            const int64_t gk = k0 + kc;
            smem.bias_bf16[stage][qr][kc] =
                (gq < n_tok && gk < n_tok) ? bias_h[gq * bias_stride_q + gk * bias_stride_k] : 0u;
        }
    }

    cp_async_commit();
}

}  // namespace

// ------------------------------------------------------------------ 0. 1-Warp NVFP4 Scale-Layout Probe

__global__ void gate91_probe_nvfp4_sf_layout_kernel(float* __restrict__ out_two) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= 32) return;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    const uint32_t a[4] = {0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u};
    const uint32_t b0 = (group_id == 0 && tid >= 2) ? 0x22222222u : 0u;
    const uint32_t b[2] = {b0, 0u};
    const float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t one_ue = 0x38u;
    const uint8_t two_ue = 0x40u;
    for (int layout = 0; layout < 2; ++layout) {
        uint32_t sfa = 0u;
        uint32_t sfb = 0u;
        if (layout == 0) {
            const uint8_t lo = (group_id == 0 && tid == 1) ? two_ue : one_ue;
            sfa = static_cast<uint32_t>(lo) | (static_cast<uint32_t>(one_ue) << 8);
            sfb = static_cast<uint32_t>(one_ue);
        } else {
            if (tid == 0) {
                sfa = static_cast<uint32_t>(one_ue) |
                      (static_cast<uint32_t>((group_id == 0) ? two_ue : one_ue) << 8) |
                      (static_cast<uint32_t>(one_ue) << 16) |
                      (static_cast<uint32_t>(one_ue) << 24);
                sfb = 0x38383838u;
            } else if (tid == 1) {
                sfa = 0x38383838u;
            }
        }
        float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        ptx_mma_nvfp4_m16n8k64(d, a, b, c, sfa, sfb);
        if (lane == 0) out_two[layout] = d[0];
    }
}

// ------------------------------------------------------------------ 1. Single-Pass Strided Pre-Quant Kernel

__global__ void triattn_prequant_breakout_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    int64_t q_sb, int64_t q_sh, int64_t q_st,
    int64_t k_sb, int64_t k_sh, int64_t k_st,
    int64_t v_sb, int64_t v_sh, int64_t v_st,
    uint8_t* __restrict__ q_fp8,
    float* __restrict__ q_sf,
    uint8_t* __restrict__ k_fp8,
    float* __restrict__ k_sf,
    uint8_t* __restrict__ v_q_t,
    float* __restrict__ v_sf_t,
    uint8_t* __restrict__ v_ue_t,
    int64_t b_rows,
    int64_t heads,
    int64_t n_tok,
    int64_t n_ktiles,
    int v_mode
) {
    // Grid: x = n_ktiles, y = b_rows * heads; Block: 128 threads (4 warps).
    const int64_t kt = static_cast<int64_t>(blockIdx.x);
    const int64_t bh = static_cast<int64_t>(blockIdx.y);
    if (kt >= n_ktiles || bh >= b_rows * heads) return;
    const int64_t b = bh / heads;
    const int64_t h = bh % heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t k0 = kt * kBK;
    const int64_t out_bh_vec = bh * n_tok * kD;

    const uint16_t* q_bh = q_bf16 + b * q_sb + h * q_sh;
    const uint16_t* k_bh = k_bf16 + b * k_sb + h * k_sh;
    const uint16_t* v_bh = v_bf16 + b * v_sb + h * v_sh;

    // Quantize 64 Q rows and 64 K rows to FP8 E4M3FN + per-vector FP32 scale.
    for (int r = warp; r < kBK; r += 4) {
        const int64_t tok = k0 + r;
        if (tok < n_tok) {
            const float qv = bf16_u16_to_f32(q_bh[tok * q_st + lane]);
            const float q_amax = warp_reduce_max(fabsf(qv));
            const float q_scale = fmaxf(q_amax / kFp8Max, kScaleFloor);
            q_fp8[out_bh_vec + tok * kD + lane] = f32_to_fp8_e4m3_u8(qv / q_scale);
            if (lane == 0) q_sf[bh * n_tok + tok] = q_scale;

            const float kv = bf16_u16_to_f32(k_bh[tok * k_st + lane]);
            const float k_amax = warp_reduce_max(fabsf(kv));
            const float k_scale = fmaxf(k_amax / kFp8Max, kScaleFloor);
            k_fp8[out_bh_vec + tok * kD + lane] = f32_to_fp8_e4m3_u8(kv / k_scale);
            if (lane == 0) k_sf[bh * n_tok + tok] = k_scale;
        }
    }

    // Tile-transposed V: v_mode == 0 -> FP8 [bh, n_ktiles, 32, 64]; v_mode == 1 -> NVFP4 [bh, n_ktiles, 32, 32].
    if (v_mode == 0) {
        const int64_t vt_base = (bh * n_ktiles + kt) * (kD * kBK);
        const int64_t vs_base = (bh * n_ktiles + kt) * kD;
        for (int d = warp; d < kD; d += 4) {
            const int64_t k_a = k0 + lane;
            const int64_t k_b = k0 + lane + 32;
            const float va = (k_a < n_tok) ? bf16_u16_to_f32(v_bh[k_a * v_st + d]) : 0.0f;
            const float vb = (k_b < n_tok) ? bf16_u16_to_f32(v_bh[k_b * v_st + d]) : 0.0f;
            const float amax = warp_reduce_max(fmaxf(fabsf(va), fabsf(vb)));
            const float v_scale = fmaxf(amax / kFp8Max, kScaleFloor);
            const float inv_v = 1.0f / v_scale;
            v_q_t[vt_base + d * kBK + lane] = f32_to_fp8_e4m3_u8(va * inv_v);
            v_q_t[vt_base + d * kBK + lane + 32] = f32_to_fp8_e4m3_u8(vb * inv_v);
            if (lane == 0) v_sf_t[vs_base + d] = v_scale;
        }
    } else {
        const int64_t vt_base = (bh * n_ktiles + kt) * (kD * 32);
        const int64_t vue_base = (bh * n_ktiles + kt) * (kD * 4);
        const int64_t vgs_base = (bh * n_ktiles + kt) * kD;
        for (int d = warp; d < kD; d += 4) {
            const int64_t k_even = k0 + lane * 2;
            const int64_t k_odd = k_even + 1;
            const float v0 = (k_even < n_tok) ? bf16_u16_to_f32(v_bh[k_even * v_st + d]) : 0.0f;
            const float v1 = (k_odd < n_tok) ? bf16_u16_to_f32(v_bh[k_odd * v_st + d]) : 0.0f;
            const float pair_max = fmaxf(fabsf(v0), fabsf(v1));
            const float full_max = warp_reduce_max(pair_max);
            const float gs = fmaxf(full_max / (kNvfp4Max * kUeTarget), kScaleFloor);

            float sub_max = pair_max;
            sub_max = fmaxf(sub_max, __shfl_xor_sync(0xffffffffu, sub_max, 4));
            sub_max = fmaxf(sub_max, __shfl_xor_sync(0xffffffffu, sub_max, 2));
            sub_max = fmaxf(sub_max, __shfl_xor_sync(0xffffffffu, sub_max, 1));
            const uint8_t ue_b = f32_to_ue4m3_u8(sub_max / (kNvfp4Max * gs));
            const float ue_f = fp8_e4m3_u8_to_f32(ue_b);
            const float inv = (ue_f > 0.0f) ? (1.0f / (gs * ue_f)) : 0.0f;
            v_q_t[vt_base + d * 32 + lane] = ptx_cvt_e2m1x2_f32(v1 * inv, v0 * inv);
            if ((lane & 7) == 0) v_ue_t[vue_base + d * 4 + (lane >> 3)] = ue_b;
            if (lane == 0) v_sf_t[vgs_base + d] = gs;
        }
    }
}

// ------------------------------------------------------------------ 2. Gate 91 Breakout Flash-TriAttn Kernel

template <int kMode, int kHpMode, int kExpMode>
__global__ void __launch_bounds__(kThreads) triattn_breakout_sm120a_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    int64_t q_sb, int64_t q_sh, int64_t q_st,
    int64_t k_sb, int64_t k_sh, int64_t k_st,
    int64_t v_sb, int64_t v_sh, int64_t v_st,
    const uint8_t* __restrict__ q_q,
    const float* __restrict__ q_sf,
    const uint8_t* __restrict__ k_q,
    const float* __restrict__ k_sf,
    const uint8_t* __restrict__ v_q_t,
    const float* __restrict__ v_sf_t,
    const uint8_t* __restrict__ v_ue_t,
    const uint16_t* __restrict__ bias_bf16,
    const uint8_t* __restrict__ key_mask,
    int64_t kmask_stride_b,
    uint16_t* __restrict__ out_bf16,
    int64_t out_sb, int64_t out_sh, int64_t out_st,
    int64_t* __restrict__ stats_out,
    int64_t stats_len,
    int64_t b_rows,
    int64_t heads,
    int64_t n_tok,
    int64_t n_qtiles,
    int64_t n_ktiles,
    int64_t bias_stride_h,
    int64_t bias_stride_q,
    int64_t bias_stride_k,
    float attn_scale,
    float tau,
    float skip_thresh,
    int bias_prescaled_log2,
    int sf_layout
) {
    const int64_t qt = static_cast<int64_t>(blockIdx.x);
    const int64_t bh = static_cast<int64_t>(blockIdx.y);
    if (qt >= n_qtiles || bh >= b_rows * heads) return;
    if (n_ktiles <= 0) return;

    const int64_t b = bh / heads;
    const int64_t h = bh % heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int group_id = lane >> 2;
    const int t_in_g = lane & 3;
    const int q_warp_base = warp * 16;
    const int64_t q0 = qt * kBQ;
    const int64_t bh_vec_base = bh * n_tok * kD;
    const uint16_t* bias_h = bias_bf16 + h * bias_stride_h;

    if constexpr (kHpMode == 0) {
        (void)q_bf16; (void)k_bf16; (void)v_bf16;
        (void)q_sb; (void)q_sh; (void)q_st;
        (void)k_sb; (void)k_sh; (void)k_st;
        (void)v_sb; (void)v_sh; (void)v_st;
    }
    if constexpr (kMode == 0) {
        (void)sf_layout;
    }

    __shared__ Gate91Smem<kHpMode> smem;
    uint8_t (*smem_p_q)[kBK] = get_smem_p_q<kHpMode>(smem);

    // Load Q FP8 (and Q BF16 when kHpMode == 1) once into SMEM, then promote Q FP8 to registers.
    for (int idx = tid; idx < kBQ * kD; idx += kThreads) {
        const int qr = idx >> 5;
        const int dc = idx & 31;
        const int64_t gq = q0 + qr;
        if (gq < n_tok) {
            smem.q_fp8[qr][dc] = q_q[bh_vec_base + gq * kD + dc];
            if constexpr (kHpMode == 1) {
                smem.q_bf16[qr][dc] = q_bf16[b * q_sb + h * q_sh + gq * q_st + dc];
            }
        } else {
            smem.q_fp8[qr][dc] = 0u;
            if constexpr (kHpMode == 1) {
                smem.q_bf16[qr][dc] = 0u;
            }
        }
    }
    if (tid < kBQ) {
        const int64_t gq = q0 + tid;
        smem.q_sf[tid] = (gq < n_tok) ? q_sf[bh * n_tok + gq] : 0.0f;
    }

    // Prologue: prefetch kt = 0 into stage 0 while Q finishes loading.
    stage_kv_bias_tile<kMode, kHpMode>(
        smem, 0, tid, b, bh, q0, 0, n_tok, n_ktiles,
        k_q, k_sf, v_q_t, v_sf_t, v_ue_t,
        bias_h, bias_stride_q, bias_stride_k, key_mask, kmask_stride_b
    );
    __syncthreads();

    const int r_lo = q_warp_base + group_id;
    const int r_hi = r_lo + 8;
    const int64_t gq_lo = q0 + r_lo;
    const int64_t gq_hi = q0 + r_hi;
    const bool warp_has_valid_q = (q0 + q_warp_base) < n_tok;

    // Hold warp's Q FP8 fragment permanently in registers (4 uint32 + 2 floats).
    const float scale_log2 = attn_scale * kLog2E;
    const float bias_scale = (bias_prescaled_log2 != 0) ? 1.0f : kLog2E;
    const float tau_eff = fminf(fmaxf(tau, 0.0f), 7.0f);
    const uint32_t q_reg[4] = {
        load_u32_le_bytes(&smem.q_fp8[r_lo][t_in_g * 4]),
        load_u32_le_bytes(&smem.q_fp8[r_hi][t_in_g * 4]),
        load_u32_le_bytes(&smem.q_fp8[r_lo][16 + t_in_g * 4]),
        load_u32_le_bytes(&smem.q_fp8[r_hi][16 + t_in_g * 4]),
    };
    const float q_sf_lo_sc = smem.q_sf[r_lo] * scale_log2;
    const float q_sf_hi_sc = smem.q_sf[r_hi] * scale_log2;

    float m_lo = kMaskFill;
    float m_hi = kMaskFill;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    float acc[4][4];
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        acc[db][0] = 0.0f; acc[db][1] = 0.0f; acc[db][2] = 0.0f; acc[db][3] = 0.0f;
    }

    for (int64_t kt = 0; kt < n_ktiles; ++kt) {
        const int cur = static_cast<int>(kt & 1);
        const int nxt = cur ^ 1;
        const bool use_hp = (kHpMode == 1) && (qt == kt);

        // Issue next K/V/bias stage asynchronously while waiting on current stage.
        if (kt + 1 < n_ktiles) {
            stage_kv_bias_tile<kMode, kHpMode>(
                smem, nxt, tid, b, bh, q0, kt + 1, n_tok, n_ktiles,
                k_q, k_sf, v_q_t, v_sf_t, v_ue_t,
                bias_h, bias_stride_q, bias_stride_k, key_mask, kmask_stride_b
            );
            cp_async_wait_group_1();
        } else {
            cp_async_wait_all();
        }

        if constexpr (kHpMode == 1) {
            if (use_hp) {
                const int64_t k0 = kt * kBK;
                const uint16_t* k_bh = k_bf16 + b * k_sb + h * k_sh;
                const uint16_t* v_bh = v_bf16 + b * v_sb + h * v_sh;
                for (int idx = tid; idx < kBK * kD; idx += kThreads) {
                    const int kr = idx >> 5;
                    const int dc = idx & 31;
                    const int64_t gk = k0 + kr;
                    smem.k_bf16[kr][dc] = (gk < n_tok) ? k_bh[gk * k_st + dc] : 0u;
                    smem.v_bf16[dc][kr] = (gk < n_tok) ? v_bh[gk * v_st + dc] : 0u;
                }
            }
        }
        __syncthreads();

        // 1) Compute log2 logits S = Q @ K^T * (scale * log2e) + bias_log2 + mask -> s_reg[8][4].
        float s_reg[8][4];
        float tile_m_lo = kMaskFill;
        float tile_m_hi = kMaskFill;
        const int64_t k0 = kt * kBK;

        #pragma unroll
        for (int kb = 0; kb < 8; ++kb) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int k_base = kb * 8;
            const int c0 = k_base + t_in_g * 2;
            const int c1 = c0 + 1;

            if constexpr (kHpMode == 1) {
                if (use_hp) {
                    #pragma unroll
                    for (int ks = 0; ks < 2; ++ks) {
                        const int ko = ks * 16;
                        uint32_t a[4];
                        a[0] = load_u32_le_u16x2(&smem.q_bf16[r_lo][ko + t_in_g * 2]);
                        a[1] = load_u32_le_u16x2(&smem.q_bf16[r_hi][ko + t_in_g * 2]);
                        a[2] = load_u32_le_u16x2(&smem.q_bf16[r_lo][ko + 8 + t_in_g * 2]);
                        a[3] = load_u32_le_u16x2(&smem.q_bf16[r_hi][ko + 8 + t_in_g * 2]);
                        uint32_t bv[2];
                        bv[0] = load_u32_le_u16x2(&smem.k_bf16[k_base + group_id][ko + t_in_g * 2]);
                        bv[1] = load_u32_le_u16x2(&smem.k_bf16[k_base + group_id][ko + 8 + t_in_g * 2]);
                        ptx_mma_bf16_m16n8k16(d, a, bv, d);
                    }
                    d[0] *= scale_log2;
                    d[1] *= scale_log2;
                    d[2] *= scale_log2;
                    d[3] *= scale_log2;
                } else {
                    uint32_t bv[2];
                    bv[0] = load_u32_le_bytes(&smem.k_fp8[cur][k_base + group_id][t_in_g * 4]);
                    bv[1] = load_u32_le_bytes(&smem.k_fp8[cur][k_base + group_id][16 + t_in_g * 4]);
                    ptx_mma_fp8_m16n8k32(d, q_reg, bv, d);
                    const float ks0 = smem.k_sf[cur][c0];
                    const float ks1 = smem.k_sf[cur][c1];
                    d[0] *= q_sf_lo_sc * ks0;
                    d[1] *= q_sf_lo_sc * ks1;
                    d[2] *= q_sf_hi_sc * ks0;
                    d[3] *= q_sf_hi_sc * ks1;
                }
            } else {
                uint32_t bv[2];
                bv[0] = load_u32_le_bytes(&smem.k_fp8[cur][k_base + group_id][t_in_g * 4]);
                bv[1] = load_u32_le_bytes(&smem.k_fp8[cur][k_base + group_id][16 + t_in_g * 4]);
                ptx_mma_fp8_m16n8k32(d, q_reg, bv, d);
                const float ks0 = smem.k_sf[cur][c0];
                const float ks1 = smem.k_sf[cur][c1];
                d[0] *= q_sf_lo_sc * ks0;
                d[1] *= q_sf_lo_sc * ks1;
                d[2] *= q_sf_hi_sc * ks0;
                d[3] *= q_sf_hi_sc * ks1;
            }

            const bool v0 = (k0 + c0 < n_tok) && (smem.kmask[cur][c0] != 0u);
            const bool v1 = (k0 + c1 < n_tok) && (smem.kmask[cur][c1] != 0u);

            const float b00 = bf16_u16_to_f32(smem.bias_bf16[cur][r_lo][c0]) * bias_scale;
            const float b01 = bf16_u16_to_f32(smem.bias_bf16[cur][r_lo][c1]) * bias_scale;
            const float b10 = bf16_u16_to_f32(smem.bias_bf16[cur][r_hi][c0]) * bias_scale;
            const float b11 = bf16_u16_to_f32(smem.bias_bf16[cur][r_hi][c1]) * bias_scale;

            s_reg[kb][0] = v0 ? (d[0] + b00) : kMaskFill;
            s_reg[kb][1] = v1 ? (d[1] + b01) : kMaskFill;
            s_reg[kb][2] = v0 ? (d[2] + b10) : kMaskFill;
            s_reg[kb][3] = v1 ? (d[3] + b11) : kMaskFill;

            tile_m_lo = fmaxf(tile_m_lo, fmaxf(s_reg[kb][0], s_reg[kb][1]));
            tile_m_hi = fmaxf(tile_m_hi, fmaxf(s_reg[kb][2], s_reg[kb][3]));
        }

        tile_m_lo = quad_reduce_max(tile_m_lo);
        tile_m_hi = quad_reduce_max(tile_m_hi);

        // 2) Warp-uniform online dead-tile skipping (skip_thresh <= 0 disables; DiagTile never skipped).
        bool warp_skip = false;
        if (!use_hp && skip_thresh > 0.0f) {
            const bool lo_dead = (gq_lo >= n_tok) || ((m_lo > kMaskThresh) && (tile_m_lo <= m_lo - skip_thresh));
            const bool hi_dead = (gq_hi >= n_tok) || ((m_hi > kMaskThresh) && (tile_m_hi <= m_hi - skip_thresh));
            warp_skip = warp_all_sync(lo_dead && hi_dead);
        }
        if (stats_out != nullptr && lane == 0 && warp_has_valid_q) {
            atomic_add_i64(&stats_out[0], 1);
            if (warp_skip) atomic_add_i64(&stats_out[1], 1);
        }

        if (!warp_skip) {
            // 3) FlashAttention-4 exact conditional rescaling (tau = 7.0f).
            if (tile_m_lo > kMaskThresh) {
                if (m_lo <= kMaskThresh) {
                    m_lo = tile_m_lo;
                } else {
                    if (stats_out != nullptr && stats_len >= 4 && t_in_g == 0 && gq_lo < n_tok) {
                        atomic_add_i64(&stats_out[2], 1);
                    }
                    if ((tile_m_lo - m_lo) > tau_eff) {
                        const float alpha_lo = eval_exp2<kExpMode, 0>(m_lo - tile_m_lo);
                        #pragma unroll
                        for (int db = 0; db < 4; ++db) {
                            acc[db][0] *= alpha_lo;
                            acc[db][1] *= alpha_lo;
                        }
                        l_lo *= alpha_lo;
                        m_lo = tile_m_lo;
                        if (stats_out != nullptr && stats_len >= 4 && t_in_g == 0 && gq_lo < n_tok) {
                            atomic_add_i64(&stats_out[3], 1);
                        }
                    }
                }
            }
            if (tile_m_hi > kMaskThresh) {
                if (m_hi <= kMaskThresh) {
                    m_hi = tile_m_hi;
                } else {
                    if (stats_out != nullptr && stats_len >= 4 && t_in_g == 0 && gq_hi < n_tok) {
                        atomic_add_i64(&stats_out[2], 1);
                    }
                    if ((tile_m_hi - m_hi) > tau_eff) {
                        const float alpha_hi = eval_exp2<kExpMode, 0>(m_hi - tile_m_hi);
                        #pragma unroll
                        for (int db = 0; db < 4; ++db) {
                            acc[db][2] *= alpha_hi;
                            acc[db][3] *= alpha_hi;
                        }
                        l_hi *= alpha_hi;
                        m_hi = tile_m_hi;
                        if (stats_out != nullptr && stats_len >= 4 && t_in_g == 0 && gq_hi < n_tok) {
                            atomic_add_i64(&stats_out[3], 1);
                        }
                    }
                }
            }

            // 4) Softmax exp2 + P quantization into warp-private SMEM + P @ V MMA.
            if constexpr (kHpMode == 1) {
                if (use_hp) {
                    float p_sum_lo = 0.0f;
                    float p_sum_hi = 0.0f;
                    #pragma unroll
                    for (int kb = 0; kb < 8; ++kb) {
                        const float p0 = (s_reg[kb][0] > kMaskThresh) ? exp2f(s_reg[kb][0] - m_lo) : 0.0f;
                        const float p1 = (s_reg[kb][1] > kMaskThresh) ? exp2f(s_reg[kb][1] - m_lo) : 0.0f;
                        const float p2 = (s_reg[kb][2] > kMaskThresh) ? exp2f(s_reg[kb][2] - m_hi) : 0.0f;
                        const float p3 = (s_reg[kb][3] > kMaskThresh) ? exp2f(s_reg[kb][3] - m_hi) : 0.0f;
                        p_sum_lo += p0 + p1;
                        p_sum_hi += p2 + p3;
                        const int c0 = kb * 8 + t_in_g * 2;
                        smem.p_stage.bf16[r_lo][c0] = f32_to_bf16_u16(p0);
                        smem.p_stage.bf16[r_lo][c0 + 1] = f32_to_bf16_u16(p1);
                        smem.p_stage.bf16[r_hi][c0] = f32_to_bf16_u16(p2);
                        smem.p_stage.bf16[r_hi][c0 + 1] = f32_to_bf16_u16(p3);
                    }
                    l_lo += quad_reduce_sum(p_sum_lo);
                    l_hi += quad_reduce_sum(p_sum_hi);
                    __syncwarp();

                    #pragma unroll
                    for (int db = 0; db < 4; ++db) {
                        const int d_base = db * 8;
                        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (int ks = 0; ks < 4; ++ks) {
                            const int ko = ks * 16;
                            uint32_t a[4];
                            a[0] = load_u32_le_u16x2(&smem.p_stage.bf16[r_lo][ko + t_in_g * 2]);
                            a[1] = load_u32_le_u16x2(&smem.p_stage.bf16[r_hi][ko + t_in_g * 2]);
                            a[2] = load_u32_le_u16x2(&smem.p_stage.bf16[r_lo][ko + 8 + t_in_g * 2]);
                            a[3] = load_u32_le_u16x2(&smem.p_stage.bf16[r_hi][ko + 8 + t_in_g * 2]);
                            uint32_t bv[2];
                            bv[0] = load_u32_le_u16x2(&smem.v_bf16[d_base + group_id][ko + t_in_g * 2]);
                            bv[1] = load_u32_le_u16x2(&smem.v_bf16[d_base + group_id][ko + 8 + t_in_g * 2]);
                            ptx_mma_bf16_m16n8k16(ov, a, bv, ov);
                        }
                        acc[db][0] += ov[0]; acc[db][1] += ov[1];
                        acc[db][2] += ov[2]; acc[db][3] += ov[3];
                    }
                }
            }

            if (!use_hp) {
                if constexpr (kMode == 0) {
                    // Constant-scale zero-MUFU.RCP FP8 P via +1.0 shift (2^(tau+1) <= 256 <= 448).
                    // Unrolled by 2 (sg=0..3): even kb -> slot 0 (exp2f), odd kb -> slot 1 (fma_poly_exp2_f32) in hybrid mode.
                    float p_sum_lo = 0.0f;
                    float p_sum_hi = 0.0f;
                    #pragma unroll
                    for (int sg = 0; sg < 4; ++sg) {
                        const int kb0 = sg * 2;
                        const int kb1 = sg * 2 + 1;
                        const float p00 = (s_reg[kb0][0] > kMaskThresh)
                            ? eval_exp2<kExpMode, 0>((s_reg[kb0][0] - m_lo) + kFp8PShift) : 0.0f;
                        const float p01 = (s_reg[kb0][1] > kMaskThresh)
                            ? eval_exp2<kExpMode, 0>((s_reg[kb0][1] - m_lo) + kFp8PShift) : 0.0f;
                        const float p02 = (s_reg[kb0][2] > kMaskThresh)
                            ? eval_exp2<kExpMode, 0>((s_reg[kb0][2] - m_hi) + kFp8PShift) : 0.0f;
                        const float p03 = (s_reg[kb0][3] > kMaskThresh)
                            ? eval_exp2<kExpMode, 0>((s_reg[kb0][3] - m_hi) + kFp8PShift) : 0.0f;

                        const float p10 = (s_reg[kb1][0] > kMaskThresh)
                            ? eval_exp2<kExpMode, 1>((s_reg[kb1][0] - m_lo) + kFp8PShift) : 0.0f;
                        const float p11 = (s_reg[kb1][1] > kMaskThresh)
                            ? eval_exp2<kExpMode, 1>((s_reg[kb1][1] - m_lo) + kFp8PShift) : 0.0f;
                        const float p12 = (s_reg[kb1][2] > kMaskThresh)
                            ? eval_exp2<kExpMode, 1>((s_reg[kb1][2] - m_hi) + kFp8PShift) : 0.0f;
                        const float p13 = (s_reg[kb1][3] > kMaskThresh)
                            ? eval_exp2<kExpMode, 1>((s_reg[kb1][3] - m_hi) + kFp8PShift) : 0.0f;

                        p_sum_lo += (p00 + p01) + (p10 + p11);
                        p_sum_hi += (p02 + p03) + (p12 + p13);
                        const int c0 = kb0 * 8 + t_in_g * 2;
                        const int c1 = kb1 * 8 + t_in_g * 2;
                        smem_p_q[r_lo][c0] = f32_to_fp8_e4m3_u8(p00);
                        smem_p_q[r_lo][c0 + 1] = f32_to_fp8_e4m3_u8(p01);
                        smem_p_q[r_hi][c0] = f32_to_fp8_e4m3_u8(p02);
                        smem_p_q[r_hi][c0 + 1] = f32_to_fp8_e4m3_u8(p03);
                        smem_p_q[r_lo][c1] = f32_to_fp8_e4m3_u8(p10);
                        smem_p_q[r_lo][c1 + 1] = f32_to_fp8_e4m3_u8(p11);
                        smem_p_q[r_hi][c1] = f32_to_fp8_e4m3_u8(p12);
                        smem_p_q[r_hi][c1 + 1] = f32_to_fp8_e4m3_u8(p13);
                    }
                    l_lo += quad_reduce_sum(p_sum_lo) * 0.5f;
                    l_hi += quad_reduce_sum(p_sum_hi) * 0.5f;
                    __syncwarp();

                    #pragma unroll
                    for (int db = 0; db < 4; ++db) {
                        const int d_base = db * 8;
                        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        #pragma unroll
                        for (int ks = 0; ks < 2; ++ks) {
                            const int ko = ks * 32;
                            uint32_t a[4];
                            a[0] = load_u32_le_bytes(&smem_p_q[r_lo][ko + t_in_g * 4]);
                            a[1] = load_u32_le_bytes(&smem_p_q[r_hi][ko + t_in_g * 4]);
                            a[2] = load_u32_le_bytes(&smem_p_q[r_lo][ko + 16 + t_in_g * 4]);
                            a[3] = load_u32_le_bytes(&smem_p_q[r_hi][ko + 16 + t_in_g * 4]);
                            uint32_t bv[2];
                            bv[0] = load_u32_le_bytes(&smem.v_q[cur][d_base + group_id][ko + t_in_g * 4]);
                            bv[1] = load_u32_le_bytes(&smem.v_q[cur][d_base + group_id][ko + 16 + t_in_g * 4]);
                            ptx_mma_fp8_m16n8k32(ov, a, bv, ov);
                        }
                        const int d0 = d_base + t_in_g * 2;
                        const int d1 = d0 + 1;
                        const float s0 = 0.5f * smem.v_sf[cur][d0];
                        const float s1 = 0.5f * smem.v_sf[cur][d1];
                        acc[db][0] += ov[0] * s0;
                        acc[db][1] += ov[1] * s1;
                        acc[db][2] += ov[2] * s0;
                        acc[db][3] += ov[3] * s1;
                    }
                } else {
                    // Zero-MUFU.RCP pre-exp2 power-of-2 UE4M3 logit-shifted Direct-NVFP4 P (m16n8k64).
                    float tile_l6_lo = 0.0f;
                    float tile_l6_hi = 0.0f;
                    #pragma unroll
                    for (int sg = 0; sg < 4; ++sg) {
                        const int kb0 = sg * 2;
                        const int kb1 = sg * 2 + 1;
                        const int b0 = kb0 * 4 + t_in_g;
                        const int b1 = kb1 * 4 + t_in_g;

                        // Lo row sub-group sg (16 keys across quad)
                        const float sg_max_lo = quad_reduce_max(
                            fmaxf(fmaxf(s_reg[kb0][0], s_reg[kb0][1]), fmaxf(s_reg[kb1][0], s_reg[kb1][1]))
                        );
                        float p_sum_sg_lo = 0.0f;
                        float pow2_lo = 0.0f;
                        if (sg_max_lo <= kMaskThresh) {
                            if (t_in_g == 0) smem.p_ue[r_lo][sg] = 0u;
                            smem_p_q[r_lo][b0] = 0u;
                            smem_p_q[r_lo][b1] = 0u;
                        } else {
                            int sh_lo = static_cast<int>(floorf(m_lo - sg_max_lo));
                            sh_lo = (sh_lo < -7) ? -7 : ((sh_lo > 6) ? 6 : sh_lo);
                            const uint8_t ue_lo = static_cast<uint8_t>((7 - sh_lo) << 3);
                            if (t_in_g == 0) smem.p_ue[r_lo][sg] = ue_lo;
                            const float shift_lo = static_cast<float>(sh_lo) + kLog2Six;
                            const float pq0 = (s_reg[kb0][0] > kMaskThresh)
                                ? eval_exp2<kExpMode, 0>((s_reg[kb0][0] - m_lo) + shift_lo) : 0.0f;
                            const float pq1 = (s_reg[kb0][1] > kMaskThresh)
                                ? eval_exp2<kExpMode, 0>((s_reg[kb0][1] - m_lo) + shift_lo) : 0.0f;
                            const float pq2 = (s_reg[kb1][0] > kMaskThresh)
                                ? eval_exp2<kExpMode, 1>((s_reg[kb1][0] - m_lo) + shift_lo) : 0.0f;
                            const float pq3 = (s_reg[kb1][1] > kMaskThresh)
                                ? eval_exp2<kExpMode, 1>((s_reg[kb1][1] - m_lo) + shift_lo) : 0.0f;
                            smem_p_q[r_lo][b0] = ptx_cvt_e2m1x2_f32(pq1, pq0);
                            smem_p_q[r_lo][b1] = ptx_cvt_e2m1x2_f32(pq3, pq2);
                            p_sum_sg_lo = pq0 + pq1 + pq2 + pq3;
                            pow2_lo = __uint_as_float(static_cast<uint32_t>(127 - sh_lo) << 23);
                        }
                        tile_l6_lo += quad_reduce_sum(p_sum_sg_lo) * pow2_lo;

                        // Hi row sub-group sg (16 keys across quad)
                        const float sg_max_hi = quad_reduce_max(
                            fmaxf(fmaxf(s_reg[kb0][2], s_reg[kb0][3]), fmaxf(s_reg[kb1][2], s_reg[kb1][3]))
                        );
                        float p_sum_sg_hi = 0.0f;
                        float pow2_hi = 0.0f;
                        if (sg_max_hi <= kMaskThresh) {
                            if (t_in_g == 0) smem.p_ue[r_hi][sg] = 0u;
                            smem_p_q[r_hi][b0] = 0u;
                            smem_p_q[r_hi][b1] = 0u;
                        } else {
                            int sh_hi = static_cast<int>(floorf(m_hi - sg_max_hi));
                            sh_hi = (sh_hi < -7) ? -7 : ((sh_hi > 6) ? 6 : sh_hi);
                            const uint8_t ue_hi = static_cast<uint8_t>((7 - sh_hi) << 3);
                            if (t_in_g == 0) smem.p_ue[r_hi][sg] = ue_hi;
                            const float shift_hi = static_cast<float>(sh_hi) + kLog2Six;
                            const float pq0 = (s_reg[kb0][2] > kMaskThresh)
                                ? eval_exp2<kExpMode, 0>((s_reg[kb0][2] - m_hi) + shift_hi) : 0.0f;
                            const float pq1 = (s_reg[kb0][3] > kMaskThresh)
                                ? eval_exp2<kExpMode, 0>((s_reg[kb0][3] - m_hi) + shift_hi) : 0.0f;
                            const float pq2 = (s_reg[kb1][2] > kMaskThresh)
                                ? eval_exp2<kExpMode, 1>((s_reg[kb1][2] - m_hi) + shift_hi) : 0.0f;
                            const float pq3 = (s_reg[kb1][3] > kMaskThresh)
                                ? eval_exp2<kExpMode, 1>((s_reg[kb1][3] - m_hi) + shift_hi) : 0.0f;
                            smem_p_q[r_hi][b0] = ptx_cvt_e2m1x2_f32(pq1, pq0);
                            smem_p_q[r_hi][b1] = ptx_cvt_e2m1x2_f32(pq3, pq2);
                            p_sum_sg_hi = pq0 + pq1 + pq2 + pq3;
                            pow2_hi = __uint_as_float(static_cast<uint32_t>(127 - sh_hi) << 23);
                        }
                        tile_l6_hi += quad_reduce_sum(p_sum_sg_hi) * pow2_hi;
                    }
                    l_lo += tile_l6_lo * kInvSix;
                    l_hi += tile_l6_hi * kInvSix;
                    __syncwarp();

                    uint32_t pa[4];
                    pa[0] = load_u32_le_bytes(&smem_p_q[r_lo][t_in_g * 4]);
                    pa[1] = load_u32_le_bytes(&smem_p_q[r_hi][t_in_g * 4]);
                    pa[2] = load_u32_le_bytes(&smem_p_q[r_lo][16 + t_in_g * 4]);
                    pa[3] = load_u32_le_bytes(&smem_p_q[r_hi][16 + t_in_g * 4]);
                    const uint32_t sfa = pack_sfa_word(smem.p_ue, q_warp_base, group_id, t_in_g, sf_layout);

                    #pragma unroll
                    for (int db = 0; db < 4; ++db) {
                        const int d_base = db * 8;
                        float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                        uint32_t bv[2];
                        bv[0] = load_u32_le_bytes(&smem.v_q[cur][d_base + group_id][t_in_g * 4]);
                        bv[1] = load_u32_le_bytes(&smem.v_q[cur][d_base + group_id][16 + t_in_g * 4]);
                        const uint32_t sfb = pack_sfb_word_v(smem.v_ue[cur], d_base, group_id, t_in_g, sf_layout);
                        ptx_mma_nvfp4_m16n8k64(ov, pa, bv, ov, sfa, sfb);
                        const int d0 = d_base + t_in_g * 2;
                        const int d1 = d0 + 1;
                        const float s0 = kInvSix * smem.v_sf[cur][d0];
                        const float s1 = kInvSix * smem.v_sf[cur][d1];
                        acc[db][0] += ov[0] * s0;
                        acc[db][1] += ov[1] * s1;
                        acc[db][2] += ov[2] * s0;
                        acc[db][3] += ov[3] * s1;
                    }
                }
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l (all-masked rows -> exact 0.0) and store directly via output strides.
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    uint16_t* out_bh = out_bf16 + b * out_sb + h * out_sh;
    #pragma unroll
    for (int db = 0; db < 4; ++db) {
        const int d0 = db * 8 + t_in_g * 2;
        if (gq_lo < n_tok) {
            out_bh[gq_lo * out_st + d0] = f32_to_bf16_u16(acc[db][0] * inv_l_lo);
            out_bh[gq_lo * out_st + d0 + 1] = f32_to_bf16_u16(acc[db][1] * inv_l_lo);
        }
        if (gq_hi < n_tok) {
            out_bh[gq_hi * out_st + d0] = f32_to_bf16_u16(acc[db][2] * inv_l_hi);
            out_bh[gq_hi * out_st + d0 + 1] = f32_to_bf16_u16(acc[db][3] * inv_l_hi);
        }
    }
}

template <int kMode, int kHpMode, int kExpMode>
inline void dispatch_gate91_triattn_kernel(
    dim3 grid,
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    int64_t q_sb, int64_t q_sh, int64_t q_st,
    int64_t k_sb, int64_t k_sh, int64_t k_st,
    int64_t v_sb, int64_t v_sh, int64_t v_st,
    const uint8_t* q_q, const float* q_sf,
    const uint8_t* k_q, const float* k_sf,
    const uint8_t* v_q_t, const float* v_sf_t, const uint8_t* v_ue_t,
    const uint16_t* bias_bf16, const uint8_t* key_mask, int64_t kmask_stride_b,
    uint16_t* out_bf16, int64_t out_sb, int64_t out_sh, int64_t out_st,
    int64_t* stats_out, int64_t stats_len,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_qtiles, int64_t n_ktiles,
    int64_t bias_stride_h, int64_t bias_stride_q, int64_t bias_stride_k,
    float attn_scale, float tau, float skip_thresh,
    int bias_prescaled_log2, int sf_layout,
    cudaStream_t stream
) {
#ifdef __CUDACC__
    triattn_breakout_sm120a_kernel<kMode, kHpMode, kExpMode><<<grid, dim3(kThreads), 0, stream>>>(
        q_bf16, k_bf16, v_bf16, q_sb, q_sh, q_st, k_sb, k_sh, k_st, v_sb, v_sh, v_st,
        q_q, q_sf, k_q, k_sf, v_q_t, v_sf_t, v_ue_t,
        bias_bf16, key_mask, kmask_stride_b, out_bf16, out_sb, out_sh, out_st,
        stats_out, stats_len, b_rows, heads, n_tok, n_qtiles, n_ktiles,
        bias_stride_h, bias_stride_q, bias_stride_k,
        attn_scale, tau, skip_thresh, bias_prescaled_log2, sf_layout
    );
#else
    (void)grid;
    (void)stream;
    triattn_breakout_sm120a_kernel<kMode, kHpMode, kExpMode>(
        q_bf16, k_bf16, v_bf16, q_sb, q_sh, q_st, k_sb, k_sh, k_st, v_sb, v_sh, v_st,
        q_q, q_sf, k_q, k_sf, v_q_t, v_sf_t, v_ue_t,
        bias_bf16, key_mask, kmask_stride_b, out_bf16, out_sb, out_sh, out_st,
        stats_out, stats_len, b_rows, heads, n_tok, n_qtiles, n_ktiles,
        bias_stride_h, bias_stride_q, bias_stride_k,
        attn_scale, tau, skip_thresh, bias_prescaled_log2, sf_layout
    );
#endif
}

// ------------------------------------------------------------------ C Entry Launchers

extern "C" {

void launch_gate91_probe_nvfp4_sf_layout(float* out_two, cudaStream_t stream) {
    RF_LAUNCH_KERNEL(gate91_probe_nvfp4_sf_layout_kernel, dim3(1), dim3(32), 0, stream, out_two);
}

void launch_gate91_prequant_breakout(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    int64_t q_sb, int64_t q_sh, int64_t q_st,
    int64_t k_sb, int64_t k_sh, int64_t k_st,
    int64_t v_sb, int64_t v_sh, int64_t v_st,
    uint8_t* q_fp8, float* q_sf, uint8_t* k_fp8, float* k_sf,
    uint8_t* v_q_t, float* v_sf_t, uint8_t* v_ue_t,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_ktiles, int v_mode, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>(n_ktiles), static_cast<unsigned int>(b_rows * heads), 1u);
    RF_LAUNCH_KERNEL(
        triattn_prequant_breakout_kernel, grid, dim3(kThreads), 0, stream,
        q_bf16, k_bf16, v_bf16, q_sb, q_sh, q_st, k_sb, k_sh, k_st, v_sb, v_sh, v_st,
        q_fp8, q_sf, k_fp8, k_sf, v_q_t, v_sf_t, v_ue_t,
        b_rows, heads, n_tok, n_ktiles, v_mode
    );
}

void launch_gate91_triattn_breakout(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    int64_t q_sb, int64_t q_sh, int64_t q_st,
    int64_t k_sb, int64_t k_sh, int64_t k_st,
    int64_t v_sb, int64_t v_sh, int64_t v_st,
    const uint8_t* q_q, const float* q_sf,
    const uint8_t* k_q, const float* k_sf,
    const uint8_t* v_q_t, const float* v_sf_t, const uint8_t* v_ue_t,
    const uint16_t* bias_bf16, const uint8_t* key_mask, int64_t kmask_stride_b,
    uint16_t* out_bf16, int64_t out_sb, int64_t out_sh, int64_t out_st,
    int64_t* stats_out, int64_t stats_len,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_qtiles, int64_t n_ktiles,
    int64_t bias_stride_h, int64_t bias_stride_q, int64_t bias_stride_k,
    float attn_scale, float tau, float skip_thresh,
    int mode, int hp_mode, int exp_mode, int bias_prescaled_log2, int sf_layout,
    cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>(n_qtiles), static_cast<unsigned int>(b_rows * heads), 1u);

#define RF_DISPATCH_G91(M, HP, EM) \
    dispatch_gate91_triattn_kernel<M, HP, EM>( \
        grid, q_bf16, k_bf16, v_bf16, q_sb, q_sh, q_st, k_sb, k_sh, k_st, v_sb, v_sh, v_st, \
        q_q, q_sf, k_q, k_sf, v_q_t, v_sf_t, v_ue_t, \
        bias_bf16, key_mask, kmask_stride_b, out_bf16, out_sb, out_sh, out_st, \
        stats_out, stats_len, b_rows, heads, n_tok, n_qtiles, n_ktiles, \
        bias_stride_h, bias_stride_q, bias_stride_k, \
        attn_scale, tau, skip_thresh, bias_prescaled_log2, sf_layout, stream \
    )

    const int key = ((mode & 1) << 3) | ((hp_mode & 1) << 2) | (exp_mode & 3);
    switch (key) {
        case 0:  RF_DISPATCH_G91(0, 0, 0); break;
        case 1:  RF_DISPATCH_G91(0, 0, 1); break;
        case 2:  RF_DISPATCH_G91(0, 0, 2); break;
        case 4:  RF_DISPATCH_G91(0, 1, 0); break;
        case 5:  RF_DISPATCH_G91(0, 1, 1); break;
        case 6:  RF_DISPATCH_G91(0, 1, 2); break;
        case 8:  RF_DISPATCH_G91(1, 0, 0); break;
        case 9:  RF_DISPATCH_G91(1, 0, 1); break;
        case 10: RF_DISPATCH_G91(1, 0, 2); break;
        case 12: RF_DISPATCH_G91(1, 1, 0); break;
        case 13: RF_DISPATCH_G91(1, 1, 1); break;
        case 14: RF_DISPATCH_G91(1, 1, 2); break;
        default: RF_DISPATCH_G91(0, 0, 1); break;
    }

#undef RF_DISPATCH_G91
}

}  // extern "C"
"""

# ------------------------------------------------------------------ C++ PyTorch Binding (.cpp)

GATE91_TRIATTN_SM120A_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

extern "C" {
void launch_gate91_probe_nvfp4_sf_layout(float* out_two, cudaStream_t stream);
void launch_gate91_prequant_breakout(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    int64_t q_sb, int64_t q_sh, int64_t q_st,
    int64_t k_sb, int64_t k_sh, int64_t k_st,
    int64_t v_sb, int64_t v_sh, int64_t v_st,
    uint8_t* q_fp8, float* q_sf, uint8_t* k_fp8, float* k_sf,
    uint8_t* v_q_t, float* v_sf_t, uint8_t* v_ue_t,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_ktiles, int v_mode, cudaStream_t stream
);
void launch_gate91_triattn_breakout(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    int64_t q_sb, int64_t q_sh, int64_t q_st,
    int64_t k_sb, int64_t k_sh, int64_t k_st,
    int64_t v_sb, int64_t v_sh, int64_t v_st,
    const uint8_t* q_q, const float* q_sf,
    const uint8_t* k_q, const float* k_sf,
    const uint8_t* v_q_t, const float* v_sf_t, const uint8_t* v_ue_t,
    const uint16_t* bias_bf16, const uint8_t* key_mask, int64_t kmask_stride_b,
    uint16_t* out_bf16, int64_t out_sb, int64_t out_sh, int64_t out_st,
    int64_t* stats_out, int64_t stats_len,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_qtiles, int64_t n_ktiles,
    int64_t bias_stride_h, int64_t bias_stride_q, int64_t bias_stride_k,
    float attn_scale, float tau, float skip_thresh,
    int mode, int hp_mode, int exp_mode, int bias_prescaled_log2, int sf_layout,
    cudaStream_t stream
);
}

static void check_bf16_4d_d32(const torch::Tensor& t, const char* name) {
    (void)name;
    TORCH_CHECK(t.is_cuda(), name, " must be on CUDA");
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16 && t.dim() == 4 && t.size(3) == 32 && t.stride(3) == 1,
                name, " must be [B,H,N,32] bf16 with stride(3)==1");
}

torch::Tensor probe_nvfp4_sf_layout_cpp(torch::Tensor out_two) {
    TORCH_CHECK(out_two.is_cuda() && out_two.is_contiguous() && out_two.scalar_type() == torch::kFloat32 && out_two.numel() == 2);
    launch_gate91_probe_nvfp4_sf_layout(out_two.data_ptr<float>(), at::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_two;
}

void triattn_prequant_breakout_cpp(
    torch::Tensor q_bf16, torch::Tensor k_bf16, torch::Tensor v_bf16,
    torch::Tensor q_fp8, torch::Tensor q_sf, torch::Tensor k_fp8, torch::Tensor k_sf,
    torch::Tensor v_q_t, torch::Tensor v_sf_t, torch::Tensor v_ue_t, int64_t v_mode
) {
    check_bf16_4d_d32(q_bf16, "q_bf16");
    check_bf16_4d_d32(k_bf16, "k_bf16");
    check_bf16_4d_d32(v_bf16, "v_bf16");
    TORCH_CHECK(v_mode == 0 || v_mode == 1, "v_mode must be 0 (FP8) or 1 (NVFP4)");
    const int64_t b_rows = q_bf16.size(0);
    const int64_t heads = q_bf16.size(1);
    const int64_t n_tok = q_bf16.size(2);
    if (b_rows == 0 || heads == 0 || n_tok == 0) return;
    const int64_t n_ktiles = (n_tok + 63) / 64;
    uint8_t* vue_ptr = (v_mode == 1) ? v_ue_t.data_ptr<uint8_t>() : nullptr;
    launch_gate91_prequant_breakout(
        static_cast<const uint16_t*>(q_bf16.data_ptr()),
        static_cast<const uint16_t*>(k_bf16.data_ptr()),
        static_cast<const uint16_t*>(v_bf16.data_ptr()),
        q_bf16.stride(0), q_bf16.stride(1), q_bf16.stride(2),
        k_bf16.stride(0), k_bf16.stride(1), k_bf16.stride(2),
        v_bf16.stride(0), v_bf16.stride(1), v_bf16.stride(2),
        q_fp8.data_ptr<uint8_t>(), q_sf.data_ptr<float>(),
        k_fp8.data_ptr<uint8_t>(), k_sf.data_ptr<float>(),
        v_q_t.data_ptr<uint8_t>(), v_sf_t.data_ptr<float>(), vue_ptr,
        b_rows, heads, n_tok, n_ktiles, static_cast<int>(v_mode),
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void triattn_breakout_sm120a_cpp(
    torch::Tensor q_bf16, torch::Tensor k_bf16, torch::Tensor v_bf16,
    torch::Tensor q_q, torch::Tensor q_sf,
    torch::Tensor k_q, torch::Tensor k_sf,
    torch::Tensor v_q_t, torch::Tensor v_sf_t, torch::Tensor v_ue_t,
    torch::Tensor bias_bf16, torch::Tensor key_mask,
    torch::Tensor out_bf16, torch::Tensor stats_out,
    double attn_scale, double tau, double skip_thresh,
    int64_t mode, int64_t hp_mode, int64_t exp_mode,
    int64_t bias_prescaled_log2, int64_t sf_layout
) {
    check_bf16_4d_d32(q_bf16, "q_bf16");
    check_bf16_4d_d32(k_bf16, "k_bf16");
    check_bf16_4d_d32(v_bf16, "v_bf16");
    check_bf16_4d_d32(out_bf16, "out_bf16");
    TORCH_CHECK(bias_bf16.is_cuda() && bias_bf16.scalar_type() == torch::kBFloat16 && bias_bf16.dim() == 3);
    TORCH_CHECK(key_mask.is_cuda() && key_mask.scalar_type() == torch::kUInt8 && key_mask.dim() == 2 && key_mask.stride(1) == 1);
    TORCH_CHECK(mode == 0 || mode == 1, "mode must be 0 or 1");
    TORCH_CHECK(hp_mode == 0 || hp_mode == 1, "hp_mode must be 0 or 1");
    TORCH_CHECK(exp_mode >= 0 && exp_mode <= 2, "exp_mode must be 0, 1, or 2");
    const int64_t b_rows = q_bf16.size(0);
    const int64_t heads = q_bf16.size(1);
    const int64_t n_tok = q_bf16.size(2);
    if (b_rows == 0 || heads == 0 || n_tok == 0) return;
    const int64_t n_qtiles = (n_tok + 63) / 64;
    const int64_t n_ktiles = n_qtiles;
    int64_t* stats_ptr = nullptr;
    int64_t stats_len = 0;
    if (stats_out.numel() >= 2) {
        TORCH_CHECK(stats_out.is_cuda() && stats_out.is_contiguous() && stats_out.scalar_type() == torch::kInt64);
        stats_ptr = stats_out.data_ptr<int64_t>();
        stats_len = stats_out.numel();
    }
    const uint8_t* vue_ptr = (mode == 1) ? v_ue_t.data_ptr<uint8_t>() : nullptr;
    launch_gate91_triattn_breakout(
        static_cast<const uint16_t*>(q_bf16.data_ptr()),
        static_cast<const uint16_t*>(k_bf16.data_ptr()),
        static_cast<const uint16_t*>(v_bf16.data_ptr()),
        q_bf16.stride(0), q_bf16.stride(1), q_bf16.stride(2),
        k_bf16.stride(0), k_bf16.stride(1), k_bf16.stride(2),
        v_bf16.stride(0), v_bf16.stride(1), v_bf16.stride(2),
        q_q.data_ptr<uint8_t>(), q_sf.data_ptr<float>(),
        k_q.data_ptr<uint8_t>(), k_sf.data_ptr<float>(),
        v_q_t.data_ptr<uint8_t>(), v_sf_t.data_ptr<float>(), vue_ptr,
        static_cast<const uint16_t*>(bias_bf16.data_ptr()),
        key_mask.data_ptr<uint8_t>(), key_mask.stride(0),
        static_cast<uint16_t*>(out_bf16.data_ptr()),
        out_bf16.stride(0), out_bf16.stride(1), out_bf16.stride(2),
        stats_ptr, stats_len,
        b_rows, heads, n_tok, n_qtiles, n_ktiles,
        bias_bf16.stride(0), bias_bf16.stride(1), bias_bf16.stride(2),
        static_cast<float>(attn_scale), static_cast<float>(tau), static_cast<float>(skip_thresh),
        static_cast<int>(mode), static_cast<int>(hp_mode), static_cast<int>(exp_mode),
        static_cast<int>(bias_prescaled_log2), static_cast<int>(sf_layout),
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_nvfp4_sf_layout", &probe_nvfp4_sf_layout_cpp, "Probe sm_120a NVFP4 scale_vec::4X lane map");
    m.def("triattn_prequant_breakout", &triattn_prequant_breakout_cpp, "Single-pass strided FP8/NVFP4 pre-quantizer");
    m.def("triattn_breakout_sm120a", &triattn_breakout_sm120a_cpp, "Gate 91 sm_120a Breakout Flash-TriAttn");
}
"""

# ------------------------------------------------------------------ Syntax Check & Compilation Helpers


def check_gate91_cuda_syntax(
    *,
    cu_source: str | None = None,
    cpp_source: str | None = None,
) -> dict[str, Any]:
    """Run ``clang++ -std=c++20 -fsyntax-only -Wall -Wextra`` on both Gate 91 ``.cu`` and ``.cpp`` sources."""
    cu = GATE91_TRIATTN_SM120A_CU if cu_source is None else cu_source
    cpp = GATE91_TRIATTN_SM120A_CPP if cpp_source is None else cpp_source
    cu_res = sm120a_ext.check_cuda_source_syntax(
        cu,
        filename="gate91_sm120_triattn_breakout.cu",
        required_tokens=(
            "kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3",
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "cvt.rn.satfinite.e2m1x2.f32",
            "cp.async.cg.shared.global",
            "__all_sync",
            "fma_poly_exp2_f32",
            "triattn_prequant_breakout_kernel",
            "triattn_breakout_sm120a_kernel",
        ),
    )
    cpp_res = sm120a_ext.check_cuda_source_syntax(
        cpp,
        filename="gate91_sm120_triattn_breakout.cpp",
        required_tokens=(
            "PYBIND11_MODULE",
            "probe_nvfp4_sf_layout",
            "triattn_prequant_breakout",
            "triattn_breakout_sm120a",
        ),
    )
    smem = compute_gate91_smem_bytes()
    smem_ok = (
        smem["max_kernel_smem_bytes"] <= MAX_STATIC_SMEM_BYTES
        and smem["max_kernel_smem_bytes"] <= RTX_4090_SHARED_MEMORY
    )
    zero_warnings = (not cu_res["compiler_warnings"]) and (not cpp_res["compiler_warnings"])
    return {
        "passed": bool(cu_res["passed"] and cpp_res["passed"] and zero_warnings and smem_ok),
        "zero_warnings": zero_warnings,
        "smem_ok": smem_ok,
        "smem_bytes": smem,
        "cu": cu_res,
        "cpp": cpp_res,
    }


def compile_gate91_sm120a_extension(
    *,
    arch: str = sm120a_ext.DEFAULT_ARCH,
    cache_dir: Path | str | None = None,
    force_rebuild: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Compile/load the Gate 91 ``sm_120a`` CUDA extension, audit SASS, and calibrate NVFP4 scale layout."""
    ext, meta = sm120a_ext.compile_sm120a_cuda_extension(
        name="resfold_gate91_sm120_triattn_breakout",
        cu_source=GATE91_TRIATTN_SM120A_CU,
        cpp_source=GATE91_TRIATTN_SM120A_CPP,
        arch=arch,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
        require_cuda_device=True,
    )
    probe_out = torch.zeros(2, device="cuda", dtype=torch.float32)
    ext.probe_nvfp4_sf_layout(probe_out)
    torch.cuda.synchronize()
    vals = [float(probe_out[0].item()), float(probe_out[1].item())]
    if abs(vals[0] - 32.0) < 1e-3:
        sf_layout = 0
    elif abs(vals[1] - 32.0) < 1e-3:
        sf_layout = 1
    else:
        raise RuntimeError(f"Gate 91 NVFP4 scale_vec::4X layout probe failed: got {vals}, expected 32.0")
    meta = dict(meta)
    meta["nvfp4_sf_layout"] = sf_layout
    meta["nvfp4_sf_probe_values"] = vals
    meta["smem_bytes"] = compute_gate91_smem_bytes()
    meta["sass_audit"] = sm120a_ext.audit_so_sass_kernels(meta["so_path"])
    return ext, meta


# ------------------------------------------------------------------ Pure-PyTorch CPU Reference Simulations


def fma_poly_exp2_torch(x: torch.Tensor) -> torch.Tensor:
    """Bit-faithful FP32 PyTorch mirror of CUDA ``fma_poly_exp2_f32``."""
    z = x.float().clamp(min=-126.0)
    kf = torch.floor(z)
    k = kf.to(torch.int32)
    underflow = k <= -126
    overflow = k >= 127
    f = torch.where(overflow, torch.zeros_like(z), z - kf)
    k_safe = k.clamp(-125, 127)
    p = ((POLY_EXP2_C3 * f + POLY_EXP2_C2) * f + POLY_EXP2_C1) * f + 1.0
    exp_bits = ((k_safe + 127) << 23).to(torch.int32)
    scale = exp_bits.view(torch.float32)
    return torch.where(underflow, torch.zeros_like(z), p * scale)


def encode_ue4m3_pow2(sh: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Encode integer shift ``sh`` (clamped to ``[-7, 6]``) as exact normal ``UE4M3`` byte & FP32 ``2^(-sh)``."""
    sh_c = sh.to(torch.int32).clamp(-7, 6)
    e = 7 - sh_c  # [1, 14] -> strictly normal UE4M3 powers of 2
    ue_byte = (e << 3).to(torch.uint8)
    scale_f32 = (((127 - sh_c) << 23).to(torch.int32)).view(torch.float32)
    return ue_byte, scale_f32


def quantize_e2m1_torch(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 tensor to exact NVFP4 ``E2M1`` levels ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}`` (ties-to-even)."""
    xf = x.float()
    sign = torch.where(xf < 0.0, -1.0, 1.0)
    ax = xf.abs().clamp(max=NVFP4_E2M1_MAX)
    levels = torch.tensor(_E2M1_POS_VALUES, dtype=torch.float32, device=xf.device)
    diffs = (ax.unsqueeze(-1) - levels).abs()
    min_d = diffs.amin(dim=-1, keepdim=True)
    is_min = diffs <= (min_d + 1e-7)
    even_bonus = torch.tensor([0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0], dtype=torch.float32, device=xf.device)
    idx = (is_min.float() * (1.0 + even_bonus)).argmax(dim=-1)
    return sign * levels[idx]


def _qdq_fp8_e4m3_vec(x: torch.Tensor, *, mul_inv: bool = False) -> torch.Tensor:
    """Per-last-dim FP8 E4M3FN quantize-dequantize matching ``triattn_prequant_breakout_kernel``.

    CUDA uses direct division ``x / sf`` for Q/K and hoisted reciprocal multiply ``x * (1 / sf)``
    for tile-transposed V; set ``mul_inv=True`` for V so tie-boundary rounding matches bit-for-bit.
    """
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    sf = (amax / FP8_E4M3_MAX).clamp(min=SCALE_FLOOR)
    scaled = (xf * (1.0 / sf)) if mul_inv else (xf / sf)
    q = scaled.clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.float() * sf


def _qdq_nvfp4_vec(x: torch.Tensor, *, block_size: int = 16, mul_inv: bool = True) -> torch.Tensor:
    """Per-vector global FP32 + 1x16 UE4M3 + E2M1 quantize-dequantize matching CUDA V NVFP4 prequant."""
    xf = x.float()
    orig_shape = xf.shape
    last = orig_shape[-1]
    pad = (block_size - (last % block_size)) % block_size
    if pad:
        xf = torch.nn.functional.pad(xf, (0, pad))
    amax = xf.abs().amax(dim=-1, keepdim=True)
    gsf = (amax / (NVFP4_E2M1_MAX * NVFP4_UE4M3_TARGET)).clamp(min=SCALE_FLOOR)
    blocks = xf.view(*orig_shape[:-1], -1, block_size)
    sub_amax = blocks.abs().amax(dim=-1, keepdim=True)
    raw_ue = sub_amax / (NVFP4_E2M1_MAX * gsf.unsqueeze(-1))
    pos_ue = raw_ue.clamp(min=NVFP4_UE4M3_MIN_POS, max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
    ue = torch.where(sub_amax > 0.0, pos_ue, torch.zeros_like(pos_ue))
    denom = gsf.unsqueeze(-1) * ue
    if mul_inv:
        inv = torch.where(denom > 0.0, 1.0 / denom.clamp(min=1e-30), torch.zeros_like(denom))
        norm = blocks * inv
    else:
        norm = torch.where(denom > 0.0, blocks / denom.clamp(min=1e-30), torch.zeros_like(blocks))
    q = quantize_e2m1_torch(norm)
    out = (q * denom).reshape(*orig_shape[:-1], -1)
    return out[..., :last]


def _eval_exp2_tile_torch(x: torch.Tensor, *, exp_mode: int) -> torch.Tensor:
    """Evaluate ``exp2`` over a ``[..., BK=64]`` tile with exact ``exp_mode`` (0=MUFU, 1=hybrid, 2=poly)."""
    if exp_mode == EXP_MODE_MUFU:
        return torch.exp2(x)
    if exp_mode == EXP_MODE_FMA_POLY:
        return fma_poly_exp2_torch(x)
    if exp_mode == EXP_MODE_HYBRID:
        # Interleaved by kb = col // 8 (even kb -> exact exp2, odd kb -> fma_poly_exp2).
        k_len = int(x.shape[-1])
        kb_idx = torch.arange(k_len, device=x.device) // 8
        use_mufu = (kb_idx % 2) == 0
        return torch.where(use_mufu, torch.exp2(x), fma_poly_exp2_torch(x))
    raise ValueError(f"unsupported exp_mode: {exp_mode}")


@torch.no_grad()
def direct_nvfp4_p_block_ref(
    logits: torch.Tensor,
    m_running: torch.Tensor,
    *,
    skip_thresh: float = DEFAULT_SKIP_THRESH,
    exp_mode: int = EXP_MODE_MUFU,
) -> dict[str, torch.Tensor]:
    """Simulate zero-``MUFU.RCP`` pre-``exp2`` power-of-2 ``UE4M3`` logit-shifted ``Direct-NVFP4 P``.

    Args:
        logits: ``[..., BK]`` base-2 logits (masked positions ``<= MASKED_LOGIT_THRESHOLD``),
            ``BK`` divisible by 16.
        m_running: ``[..., 1]`` running base-2 baseline ``m`` (valid rows ``> MASKED_LOGIT_THRESHOLD``).
        skip_thresh: dead-tile skip threshold in log2 units (``<= 0`` disables).
        exp_mode: ``0`` = exact ``exp2``, ``1`` = 50/50 hybrid, ``2`` = FMA poly ``exp2``.

    Returns:
        Dict with ``p_direct``, ``p_naive`` (unshifted NVFP4 P comparison), ``p_true``,
        ``ue_byte``, ``scale_f32``, ``sh``, ``row_sum_direct``, and ``skipped_mask``.
    """
    lg = logits.float()
    mr = m_running.float()
    if mr.ndim == lg.ndim - 1:
        mr = mr.unsqueeze(-1)
    bk = int(lg.shape[-1])
    if bk == 0 or (bk % 16) != 0:
        raise ValueError(f"logits last dim must be a positive multiple of 16, got {bk}")

    valid = lg > MASKED_LOGIT_THRESHOLD
    p_true = torch.where(valid, torch.exp2(lg - mr), torch.zeros_like(lg))

    # Naive unshifted NVFP4 P (fixed scale 1/6, no per-sub-group logit shift):
    p_naive = quantize_e2m1_torch(p_true * NVFP4_E2M1_MAX) * INV_SIX

    # Pre-exp2 power-of-2 UE4M3 logit-shifted Direct-NVFP4 P:
    n_sg = bk // 16
    blocks = lg.view(*lg.shape[:-1], n_sg, 16)
    valid_b = valid.view(*lg.shape[:-1], n_sg, 16)
    sg_max = blocks.amax(dim=-1, keepdim=True)  # [..., n_sg, 1]
    sg_active = sg_max > MASKED_LOGIT_THRESHOLD

    sh_raw = torch.floor(mr.unsqueeze(-1) - sg_max)
    sh = torch.where(sg_active, sh_raw, torch.zeros_like(sh_raw)).to(torch.int32).clamp(-7, 6)
    ue_byte, scale_f32 = encode_ue4m3_pow2(sh)
    ue_byte = torch.where(sg_active, ue_byte, torch.zeros_like(ue_byte))
    scale_f32 = torch.where(sg_active, scale_f32, torch.zeros_like(scale_f32))

    shifted_arg = (blocks - mr.unsqueeze(-1)) + sh.float() + LOG2_SIX
    shifted_flat = shifted_arg.reshape(*lg.shape[:-1], bk)
    pq_flat = torch.where(valid, _eval_exp2_tile_torch(shifted_flat, exp_mode=exp_mode), torch.zeros_like(shifted_flat))
    pq_blocks = pq_flat.view(*lg.shape[:-1], n_sg, 16)
    pq_blocks = torch.where(valid_b & sg_active, pq_blocks, torch.zeros_like(pq_blocks))

    e2m1_blocks = quantize_e2m1_torch(pq_blocks)
    p_direct = (e2m1_blocks * scale_f32 * INV_SIX).reshape(*lg.shape[:-1], bk)
    row_sum_direct = (pq_blocks.sum(dim=-1, keepdim=True) * scale_f32).sum(dim=-2) * INV_SIX  # [..., 1]

    tile_m = lg.amax(dim=-1, keepdim=True)
    if skip_thresh > 0.0:
        skipped = (mr > MASKED_LOGIT_THRESHOLD) & (tile_m <= (mr - float(skip_thresh)))
    else:
        skipped = torch.zeros_like(mr, dtype=torch.bool)

    return {
        "p_direct": p_direct,
        "p_naive": p_naive,
        "p_true": p_true,
        "ue_byte": ue_byte.squeeze(-1),
        "scale_f32": scale_f32.squeeze(-1),
        "sh": sh.squeeze(-1),
        "row_sum_direct": row_sum_direct,
        "skipped_mask": skipped,
    }


@torch.no_grad()
def triattn_breakout_cpu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    mode: int = MODE_FP8_QKVP,
    hp_mode: int = HP_MODE_BULK,
    exp_mode: int = EXP_MODE_HYBRID,
    tau: float = DEFAULT_TAU,
    skip_thresh: float = DEFAULT_SKIP_THRESH,
    scale: float | None = None,
    bias_prescaled_log2: bool = False,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact CPU reference matching ``triattn_breakout_sm120a_kernel`` (returns ``(out_bf16, stats_dict)``)."""
    if mode not in (MODE_FP8_QKVP, MODE_FP8QK_NVFP4PV):
        raise ValueError(f"unsupported mode: {mode}")
    if hp_mode not in (HP_MODE_BULK, HP_MODE_DIAGTILE):
        raise ValueError(f"unsupported hp_mode: {hp_mode}")
    if exp_mode not in (EXP_MODE_MUFU, EXP_MODE_HYBRID, EXP_MODE_FMA_POLY):
        raise ValueError(f"unsupported exp_mode: {exp_mode}")

    b_rows, heads, n_tok, dim = (int(x) for x in q.shape)
    if b_rows == 0 or heads == 0 or n_tok == 0:
        empty = torch.zeros((b_rows, heads, n_tok, dim), dtype=torch.bfloat16)
        return empty, {
            "total_warp_tiles": 0,
            "skipped_warp_tiles": 0,
            "tile_skip_frac": 0.0,
            "eligible_row_tiles": 0,
            "rescale_events": 0,
            "rescale_frac": 0.0,
        }

    sc = (1.0 / math.sqrt(dim)) if scale is None else float(scale)
    scale_log2 = sc * LOG2_E
    tau_eff = min(max(float(tau), 0.0), 7.0)
    skip_eff = float(skip_thresh)

    qf = q.detach().to(torch.bfloat16).float().cpu()
    kf = k.detach().to(torch.bfloat16).float().cpu()
    vf = v.detach().to(torch.bfloat16).float().cpu()
    bf = bias.detach().to(torch.bfloat16).float().cpu()
    if not bias_prescaled_log2:
        bf = bf * LOG2_E
    km = key_mask.detach().cpu() != 0

    q_bulk = _qdq_fp8_e4m3_vec(qf)
    k_bulk = _qdq_fp8_e4m3_vec(kf)

    n_qtiles = (n_tok + TRIATTN_BQ - 1) // TRIATTN_BQ
    n_ktiles = n_qtiles

    total_warp_tiles = 0
    skipped_warp_tiles = 0
    eligible_row_tiles = 0
    rescale_events = 0

    out = torch.zeros((b_rows, heads, n_tok, dim), dtype=torch.float32)

    for b in range(b_rows):
        for h in range(heads):
            for qt in range(n_qtiles):
                qs = qt * TRIATTN_BQ
                qe = min(n_tok, qs + TRIATTN_BQ)
                rq = qe - qs
                m_row = torch.full((rq, 1), MASKED_LOGIT_FILL, dtype=torch.float32)
                l_row = torch.zeros((rq, 1), dtype=torch.float32)
                acc = torch.zeros((rq, dim), dtype=torch.float32)

                for kt in range(n_ktiles):
                    ks = kt * TRIATTN_BK
                    ke = min(n_tok, ks + TRIATTN_BK)
                    rk = ke - ks
                    use_hp = (hp_mode == HP_MODE_DIAGTILE) and (qt == kt)

                    if use_hp:
                        s_tile = (qf[b, h, qs:qe] @ kf[b, h, ks:ke].t()) * scale_log2 + bf[h, qs:qe, ks:ke]
                    else:
                        s_tile = (q_bulk[b, h, qs:qe] @ k_bulk[b, h, ks:ke].t()) * scale_log2 + bf[h, qs:qe, ks:ke]

                    valid_k = km[b, ks:ke].unsqueeze(0)  # [1, rk]
                    s_tile = torch.where(valid_k, s_tile, torch.full_like(s_tile, MASKED_LOGIT_FILL))
                    if rk < TRIATTN_BK:
                        s_pad = torch.full((rq, TRIATTN_BK), MASKED_LOGIT_FILL, dtype=torch.float32)
                        s_pad[:, :rk] = s_tile
                    else:
                        s_pad = s_tile

                    tile_m = s_pad.amax(dim=-1, keepdim=True)  # [rq, 1]

                    # Warp-level dead-tile skip check (16 Q rows per warp, matching CUDA warps 0..3).
                    n_active_warps = (rq + 15) // 16
                    warp_skipped = [False] * n_active_warps
                    for w_idx in range(n_active_warps):
                        total_warp_tiles += 1
                        ws = w_idx * 16
                        we = min(rq, ws + 16)
                        if (not use_hp) and (skip_eff > 0.0):
                            m_w = m_row[ws:we]
                            tm_w = tile_m[ws:we]
                            if bool(((m_w > MASKED_LOGIT_THRESHOLD) & (tm_w <= (m_w - skip_eff))).all().item()):
                                warp_skipped[w_idx] = True
                                skipped_warp_tiles += 1

                    # Prepare tile-quantized V once for all active warps in this tile.
                    if use_hp:
                        v_eff = vf[b, h, ks:ke]
                    else:
                        v_pad = torch.nn.functional.pad(vf[b, h, ks:ke].t(), (0, TRIATTN_BK - rk))  # [32, 64]
                        if mode == MODE_FP8_QKVP:
                            v_eff = _qdq_fp8_e4m3_vec(v_pad, mul_inv=True)[:, :rk].t()
                        else:
                            v_eff = _qdq_nvfp4_vec(v_pad, block_size=16, mul_inv=True)[:, :rk].t()

                    for w_idx in range(n_active_warps):
                        if warp_skipped[w_idx]:
                            continue
                        ws = w_idx * 16
                        we = min(rq, ws + 16)

                        m_w = m_row[ws:we]
                        l_w = l_row[ws:we]
                        acc_w = acc[ws:we]
                        tm_w = tile_m[ws:we]
                        s_w = s_pad[ws:we]

                        has_valid_tile = tm_w > MASKED_LOGIT_THRESHOLD
                        first_valid = has_valid_tile & (m_w <= MASKED_LOGIT_THRESHOLD)
                        subsequent = has_valid_tile & (m_w > MASKED_LOGIT_THRESHOLD)
                        do_rescale = subsequent & ((tm_w - m_w) > tau_eff)

                        eligible_row_tiles += int(subsequent.sum().item())
                        rescale_events += int(do_rescale.sum().item())

                        if bool(do_rescale.any().item()):
                            alpha_arg = torch.where(do_rescale, m_w - tm_w, torch.zeros_like(m_w))
                            alpha = torch.where(
                                do_rescale,
                                fma_poly_exp2_torch(alpha_arg) if exp_mode == EXP_MODE_FMA_POLY else torch.exp2(alpha_arg),
                                torch.ones_like(m_w),
                            )
                            acc_w = acc_w * alpha
                            l_w = l_w * alpha
                        m_w = torch.where(first_valid | do_rescale, tm_w, m_w)

                        valid_s = s_w > MASKED_LOGIT_THRESHOLD
                        if use_hp:
                            p_full = torch.where(valid_s, torch.exp2(s_w - m_w), torch.zeros_like(s_w))
                            l_w = l_w + p_full.sum(dim=-1, keepdim=True)
                            p_eff = p_full[:, :rk].to(torch.bfloat16).float()
                        elif mode == MODE_FP8_QKVP:
                            p_scaled = torch.where(
                                valid_s,
                                _eval_exp2_tile_torch((s_w - m_w) + 1.0, exp_mode=exp_mode),
                                torch.zeros_like(s_w),
                            )
                            l_w = l_w + p_scaled.sum(dim=-1, keepdim=True) * 0.5
                            p_fp8 = p_scaled.clamp(0.0, FP8_E4M3_MAX).to(torch.float8_e4m3fn).float()
                            p_eff = p_fp8[:, :rk] * 0.5
                        else:
                            nv_res = direct_nvfp4_p_block_ref(s_w, m_w, skip_thresh=0.0, exp_mode=exp_mode)
                            l_w = l_w + nv_res["row_sum_direct"]
                            p_eff = nv_res["p_direct"][:, :rk]

                        acc_w = acc_w + p_eff @ v_eff
                        m_row[ws:we] = m_w
                        l_row[ws:we] = l_w
                        acc[ws:we] = acc_w

                inv_l = torch.where(l_row > 0.0, 1.0 / l_row.clamp(min=1e-30), torch.zeros_like(l_row))
                out[b, h, qs:qe] = (acc * inv_l).to(torch.bfloat16).float()

    stats = {
        "total_warp_tiles": int(total_warp_tiles),
        "skipped_warp_tiles": int(skipped_warp_tiles),
        "tile_skip_frac": round(skipped_warp_tiles / max(total_warp_tiles, 1), 6),
        "eligible_row_tiles": int(eligible_row_tiles),
        "rescale_events": int(rescale_events),
        "rescale_frac": round(rescale_events / max(eligible_row_tiles, 1), 6),
    }
    return out.to(torch.bfloat16), stats
