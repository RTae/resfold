"""Blackwell ``sm_120a`` NVFP4/FP8/BF16 Flash-TriAttn CUDA C++20 kernels and CPU references (Gate 75 Trial B2).

Strictly outside ``src/``. Compiles via ``benchmarks.kernels._gate75_sm120a_ext.compile_sm120a_cuda_extension``
using a two-file ``(.cu, .cpp)`` split so ``nvcc`` never parses PyTorch headers.

Kernels (``D = 32``, ``H = 4``, ``BQ = 64``, ``BK = 64``, 4 warps = 128 threads, static SMEM ``<= 48 KiB``):
  1. ``triattn_prequant_fp8_kernel``: quantizes ``Q, K`` to FP8 E4M3FN + per-vector FP32 scale (with optional
     ``SmoothK`` masked mean subtraction) and packs tile-transposed ``V`` ``[B, H, nkt, 32, 64]`` FP8 + scale.
  2. ``triattn_prequant_nvfp4_kernel``: packs ``Q, K`` (``D = 32`` zero-padded to ``K = 64``) and ``V``
     (``BK = 64`` tiles) into NVFP4 E2M1 + UE4M3 micro-scales + FP32 global scale.
  3. ``triattn_flash_sm120a_kernel``: fused online-softmax Flash-TriAttn supporting:
     - ``mode = 0`` (``fp8_qkvp``): FP8 ``QMMA.16832`` for both ``QK^T`` and ``P @ V``;
     - ``mode = 1`` (``hybrid_fp8qk_nvfp4pv``): FP8 ``QMMA.16832`` for ``QK^T`` + NVFP4 ``OMMA.SF.16864`` for ``P @ V``;
     - ``mode = 2`` (``nvfp4_qkvp``): NVFP4 ``OMMA.SF.16864`` for both ``QK^T`` and ``P @ V``;
     - ``hp_mode = 0`` (bulk), ``hp_mode = 1`` (DiagTile exact BF16 ``HMMA.16816`` on ``qt == kt``),
       ``hp_mode = 2`` (arbitrary ``uint32_t`` tile bitmask for exact BF16 ``HMMA.16816`` with zero warp divergence).
  4. ``triattn_coarse_router_kernel``: 16x-pooled ``coarse_k20`` tile router emitting a ``uint32_t`` tile bitmask.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import torch

from benchmarks.kernels import _gate75_sm120a_ext as sm120a_ext

# ------------------------------------------------------------------ Geometry & SMEM Constants

TRIATTN_D = 32
TRIATTN_H = 4
TRIATTN_BQ = 64
TRIATTN_BK = 64
TRIATTN_NUM_WARPS = 4
TRIATTN_THREADS = TRIATTN_NUM_WARPS * 32  # 128
TRIATTN_COARSE_POOL = 16
TRIATTN_MAX_COARSE_KTILES = 1024  # covers N <= 65,536

MODE_FP8_QKVP = 0
MODE_HYBRID_FP8QK_NVFP4PV = 1
MODE_NVFP4_QKVP = 2

HP_MODE_BULK = 0
HP_MODE_DIAGTILE = 1
HP_MODE_BITMASK = 2

FP8_E4M3_MAX = 448.0
NVFP4_E2M1_MAX = 6.0
NVFP4_UE4M3_TARGET = 64.0
NVFP4_UE4M3_MIN_POS = 0.001953125  # 2^-9, smallest positive E4M3FN subnormal
SCALE_FLOOR = 1e-12
MASKED_LOGIT_THRESHOLD = -1e20
MASKED_LOGIT_FILL = -1e30

RTX_4090_SHARED_MEMORY = 101_376
MAX_STATIC_SMEM_BYTES = 48 * 1024  # 49,152 B target budget

# Verified E2M1 codebook: index 0..7 = positive, 8..15 = negative.
_E2M1_POS_VALUES: tuple[float, ...] = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def compute_triattn_smem_bytes() -> dict[str, int]:
    """Return exact static shared-memory byte counts for every Trial B2 CUDA kernel."""
    bq, bk, d = TRIATTN_BQ, TRIATTN_BK, TRIATTN_D
    flash_smem = (
        bq * d * 2  # smem_q_bf16 [64][32] uint16
        + bk * d * 2  # smem_k_bf16 [64][32] uint16
        + d * bk * 2  # smem_v_bf16 [32][64] uint16
        + bq * bk * 2  # smem_p_bf16 [64][64] uint16
        + bq * 32  # smem_q_q [64][32] uint8
        + bk * 32  # smem_k_q [64][32] uint8
        + d * bk  # smem_v_q [32][64] uint8
        + bq * bk  # smem_p_q [64][64] uint8
        + bq * 4  # smem_q_sf [64] float
        + bk * 4  # smem_k_sf [64] float
        + d * 4  # smem_v_sf [32] float
        + bq * 4  # smem_p_sf [64] float
        + bq * 4  # smem_q_ue [64][4] uint8
        + bk * 4  # smem_k_ue [64][4] uint8
        + d * 4  # smem_v_ue [32][4] uint8
        + bq * 4  # smem_p_ue [64][4] uint8
        + bk  # smem_kmask [64] uint8
    )
    coarse_router_smem = (
        TRIATTN_MAX_COARSE_KTILES * 4  # smem_scores [1024] float
        + 4 * d * 4  # smem_q16 [4][32] float
        + TRIATTN_NUM_WARPS * 8  # smem_best_val/idx
    )
    return {
        "triattn_prequant_fp8_kernel": 0,
        "triattn_prequant_nvfp4_kernel": 0,
        "triattn_flash_sm120a_kernel": int(flash_smem),
        "triattn_coarse_router_kernel": int(coarse_router_smem),
        "max_kernel_smem_bytes": int(max(flash_smem, coarse_router_smem)),
        "budget_48kib_bytes": MAX_STATIC_SMEM_BYTES,
        "rtx4090_limit_bytes": RTX_4090_SHARED_MEMORY,
    }


# ------------------------------------------------------------------ CUDA Source (.cu, no PyTorch headers)

TRIATTN_SM120A_CU = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cfloat>
#include <cmath>
#include <cstdint>

#ifndef RF_LAUNCH_KERNEL
#define RF_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \
    kern<<<grid, block, smem, stream>>>(__VA_ARGS__)
#endif

namespace {

static constexpr int kD = 32;
static constexpr int kBQ = 64;
static constexpr int kBK = 64;
static constexpr int kThreads = 128;
static constexpr int kMaxCoarseKTiles = 1024;
static constexpr float kFp8Max = 448.0f;
static constexpr float kNvfp4Max = 6.0f;
static constexpr float kUeTarget = 64.0f;
static constexpr float kUeMinPos = 0.001953125f;
static constexpr float kScaleFloor = 1e-12f;
static constexpr float kMaskThresh = -1e20f;
static constexpr float kMaskFill = -1e30f;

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

// Verified Job 35686: first_arg -> HIGH nibble [7:4], second_arg -> LOW nibble [3:0].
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

__device__ __forceinline__ uint32_t pack_sfb_word_k(
    const uint8_t ue[64][4], int col_base, int group_id, int tid, int sf_layout
) {
    if (sf_layout == 0) {
        return static_cast<uint32_t>(ue[col_base + group_id][tid]);
    }
    if (tid == 0) return load_u32_le_bytes(ue[col_base + group_id]);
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

}  // namespace

// ------------------------------------------------------------------ 0. 1-Warp NVFP4 Scale-Layout Probe

__global__ void probe_nvfp4_sf_layout_kernel(float* __restrict__ out_two) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= 32) return;
    const int group_id = lane >> 2;
    const int tid = lane & 3;
    // A = all +1.0 (0x22 bytes), B = +1.0 only in k_grp=1 (k=16..31) for col=0, else 0.
    const uint32_t a[4] = {0x22222222u, 0x22222222u, 0x22222222u, 0x22222222u};
    const uint32_t b0 = (group_id == 0 && tid >= 2) ? 0x22222222u : 0u;
    const uint32_t b[2] = {b0, 0u};
    const float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    const uint8_t one_ue = 0x38u;   // 1.0 in UE4M3
    const uint8_t two_ue = 0x40u;   // 2.0 in UE4M3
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

// ------------------------------------------------------------------ 1. Pre-Quantize FP8 Kernel

__global__ void triattn_prequant_fp8_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const uint8_t* __restrict__ key_mask,
    uint8_t* __restrict__ q_fp8,
    float* __restrict__ q_sf,
    uint8_t* __restrict__ k_fp8,
    float* __restrict__ k_sf,
    uint8_t* __restrict__ v_fp8_t,
    float* __restrict__ v_sf_t,
    int64_t b_rows,
    int64_t heads,
    int64_t n_tok,
    int64_t n_ktiles,
    int smooth_k,
    int pack_v
) {
    // Grid: x = n_ktiles, y = b_rows * heads; Block: 128 threads (4 warps).
    const int64_t kt = static_cast<int64_t>(blockIdx.x);
    const int64_t bh = static_cast<int64_t>(blockIdx.y);
    if (kt >= n_ktiles || bh >= b_rows * heads) return;
    const int64_t b = bh / heads;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t bh_base = bh * n_tok * kD;
    const int64_t k0 = kt * kBK;

    // Optional SmoothK mean across valid keys for this (b, h) (one value per lane=d in 0..31).
    float k_mean_d = 0.0f;
    if (smooth_k != 0) {
        float acc = 0.0f;
        int64_t cnt = 0;
        const uint8_t* km_row = key_mask + b * n_tok;
        for (int64_t t = 0; t < n_tok; ++t) {
            if (km_row[t] != 0u) {
                acc += bf16_u16_to_f32(k_bf16[bh_base + t * kD + lane]);
                ++cnt;
            }
        }
        k_mean_d = (cnt > 0) ? (acc / static_cast<float>(cnt)) : 0.0f;
    }

    // Quantize 64 Q rows and 64 K rows in this tile (16 rows per warp, 1 lane per d=0..31).
    for (int r = warp; r < kBK; r += 4) {
        const int64_t tok = k0 + r;
        if (tok < n_tok) {
            const int64_t vec_off = bh_base + tok * kD;
            const float qv = bf16_u16_to_f32(q_bf16[vec_off + lane]);
            const float q_amax = warp_reduce_max(fabsf(qv));
            const float q_scale = fmaxf(q_amax / kFp8Max, kScaleFloor);
            q_fp8[vec_off + lane] = f32_to_fp8_e4m3_u8(qv / q_scale);
            if (lane == 0) q_sf[bh * n_tok + tok] = q_scale;

            const float kv = bf16_u16_to_f32(k_bf16[vec_off + lane]) - k_mean_d;
            const float k_amax = warp_reduce_max(fabsf(kv));
            const float k_scale = fmaxf(k_amax / kFp8Max, kScaleFloor);
            k_fp8[vec_off + lane] = f32_to_fp8_e4m3_u8(kv / k_scale);
            if (lane == 0) k_sf[bh * n_tok + tok] = k_scale;
        }
    }

    // Tile-transposed V: [bh, n_ktiles, D=32, BK=64] (each warp handles 8 d-channels; 32 lanes cover 2 k each).
    if (pack_v != 0) {
        const int64_t v_tile_base = (bh * n_ktiles + kt) * (kD * kBK);
        const int64_t vs_tile_base = (bh * n_ktiles + kt) * kD;
        for (int d = warp; d < kD; d += 4) {
            const int64_t k_a = k0 + lane;
            const int64_t k_b = k0 + lane + 32;
            const float va = (k_a < n_tok) ? bf16_u16_to_f32(v_bf16[bh_base + k_a * kD + d]) : 0.0f;
            const float vb = (k_b < n_tok) ? bf16_u16_to_f32(v_bf16[bh_base + k_b * kD + d]) : 0.0f;
            const float amax = warp_reduce_max(fmaxf(fabsf(va), fabsf(vb)));
            const float v_scale = fmaxf(amax / kFp8Max, kScaleFloor);
            v_fp8_t[v_tile_base + d * kBK + lane] = f32_to_fp8_e4m3_u8(va / v_scale);
            v_fp8_t[v_tile_base + d * kBK + lane + 32] = f32_to_fp8_e4m3_u8(vb / v_scale);
            if (lane == 0) v_sf_t[vs_tile_base + d] = v_scale;
        }
    }
}

// ------------------------------------------------------------------ 2. Pre-Quantize NVFP4 Kernel

__global__ void triattn_prequant_nvfp4_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    uint8_t* __restrict__ q_nv4,
    uint8_t* __restrict__ q_ue,
    float* __restrict__ q_gsf,
    uint8_t* __restrict__ k_nv4,
    uint8_t* __restrict__ k_ue,
    float* __restrict__ k_gsf,
    uint8_t* __restrict__ v_nv4_t,
    uint8_t* __restrict__ v_ue_t,
    float* __restrict__ v_gsf_t,
    int64_t b_rows,
    int64_t heads,
    int64_t n_tok,
    int64_t n_ktiles,
    int pack_qk
) {
    const int64_t kt = static_cast<int64_t>(blockIdx.x);
    const int64_t bh = static_cast<int64_t>(blockIdx.y);
    if (kt >= n_ktiles || bh >= b_rows * heads) return;
    const int tid = static_cast<int>(threadIdx.x);
    const int warp = tid >> 5;
    const int lane = tid & 31;
    const int64_t bh_base = bh * n_tok * kD;
    const int64_t k0 = kt * kBK;

    // Pack Q and K [B*H, N, 32] -> [B*H, N, 32] packed bytes (first 16 bytes = d=0..31, upper 16 bytes = 0).
    if (pack_qk != 0) {
        for (int r = warp; r < kBK; r += 4) {
            const int64_t tok = k0 + r;
            if (tok < n_tok) {
                const int64_t src_off = bh_base + tok * kD;
                const int64_t dst_off = bh * n_tok * 32 + tok * 32;
                const int64_t ue_off = (bh * n_tok + tok) * 4;

                // Q
                const float qv = bf16_u16_to_f32(q_bf16[src_off + lane]);
                const float q_amax = warp_reduce_max(fabsf(qv));
                const float q_gs = fmaxf(q_amax / (kNvfp4Max * kUeTarget), kScaleFloor);
                float q_sub_amax = fabsf(qv);
                q_sub_amax = fmaxf(q_sub_amax, __shfl_xor_sync(0xffffffffu, q_sub_amax, 8));
                q_sub_amax = fmaxf(q_sub_amax, __shfl_xor_sync(0xffffffffu, q_sub_amax, 4));
                q_sub_amax = fmaxf(q_sub_amax, __shfl_xor_sync(0xffffffffu, q_sub_amax, 2));
                q_sub_amax = fmaxf(q_sub_amax, __shfl_xor_sync(0xffffffffu, q_sub_amax, 1));
                const uint8_t q_ue_b = f32_to_ue4m3_u8(q_sub_amax / (kNvfp4Max * q_gs));
                const float q_ue_f = fp8_e4m3_u8_to_f32(q_ue_b);
                const float q_norm = (q_ue_f > 0.0f) ? (qv / (q_gs * q_ue_f)) : 0.0f;
                const float q_hi = __shfl_xor_sync(0xffffffffu, q_norm, 1);
                if ((lane & 1) == 0) {
                    q_nv4[dst_off + (lane >> 1)] = ptx_cvt_e2m1x2_f32(q_hi, q_norm);
                    q_nv4[dst_off + 16 + (lane >> 1)] = 0u;
                }
                if (lane == 0) {
                    q_gsf[bh * n_tok + tok] = q_gs;
                    q_ue[ue_off + 0] = q_ue_b;
                    q_ue[ue_off + 2] = 0u;
                    q_ue[ue_off + 3] = 0u;
                }
                if (lane == 16) q_ue[ue_off + 1] = q_ue_b;

                // K
                const float kv = bf16_u16_to_f32(k_bf16[src_off + lane]);
                const float k_amax = warp_reduce_max(fabsf(kv));
                const float k_gs = fmaxf(k_amax / (kNvfp4Max * kUeTarget), kScaleFloor);
                float k_sub_amax = fabsf(kv);
                k_sub_amax = fmaxf(k_sub_amax, __shfl_xor_sync(0xffffffffu, k_sub_amax, 8));
                k_sub_amax = fmaxf(k_sub_amax, __shfl_xor_sync(0xffffffffu, k_sub_amax, 4));
                k_sub_amax = fmaxf(k_sub_amax, __shfl_xor_sync(0xffffffffu, k_sub_amax, 2));
                k_sub_amax = fmaxf(k_sub_amax, __shfl_xor_sync(0xffffffffu, k_sub_amax, 1));
                const uint8_t k_ue_b = f32_to_ue4m3_u8(k_sub_amax / (kNvfp4Max * k_gs));
                const float k_ue_f = fp8_e4m3_u8_to_f32(k_ue_b);
                const float k_norm = (k_ue_f > 0.0f) ? (kv / (k_gs * k_ue_f)) : 0.0f;
                const float k_hi = __shfl_xor_sync(0xffffffffu, k_norm, 1);
                if ((lane & 1) == 0) {
                    k_nv4[dst_off + (lane >> 1)] = ptx_cvt_e2m1x2_f32(k_hi, k_norm);
                    k_nv4[dst_off + 16 + (lane >> 1)] = 0u;
                }
                if (lane == 0) {
                    k_gsf[bh * n_tok + tok] = k_gs;
                    k_ue[ue_off + 0] = k_ue_b;
                    k_ue[ue_off + 2] = 0u;
                    k_ue[ue_off + 3] = 0u;
                }
                if (lane == 16) k_ue[ue_off + 1] = k_ue_b;
            }
        }
    }

    // Tile-transposed V NVFP4: [B*H, n_ktiles, D=32, 32 bytes] + ue [B*H, n_ktiles, D=32, 4] + gsf [B*H, n_ktiles, 32].
    const int64_t vt_base = (bh * n_ktiles + kt) * (kD * 32);
    const int64_t vue_base = (bh * n_ktiles + kt) * (kD * 4);
    const int64_t vgs_base = (bh * n_ktiles + kt) * kD;
    for (int d = warp; d < kD; d += 4) {
        const int64_t k_even = k0 + lane * 2;
        const int64_t k_odd = k_even + 1;
        const float v0 = (k_even < n_tok) ? bf16_u16_to_f32(v_bf16[bh_base + k_even * kD + d]) : 0.0f;
        const float v1 = (k_odd < n_tok) ? bf16_u16_to_f32(v_bf16[bh_base + k_odd * kD + d]) : 0.0f;
        const float pair_max = fmaxf(fabsf(v0), fabsf(v1));
        const float full_max = warp_reduce_max(pair_max);
        const float gs = fmaxf(full_max / (kNvfp4Max * kUeTarget), kScaleFloor);

        // Each 8 lanes = 16 K elements = 1 NVFP4 sub-block (lane >> 3 in 0..3).
        float sub_max = pair_max;
        sub_max = fmaxf(sub_max, __shfl_xor_sync(0xffffffffu, sub_max, 4));
        sub_max = fmaxf(sub_max, __shfl_xor_sync(0xffffffffu, sub_max, 2));
        sub_max = fmaxf(sub_max, __shfl_xor_sync(0xffffffffu, sub_max, 1));
        const uint8_t ue_b = f32_to_ue4m3_u8(sub_max / (kNvfp4Max * gs));
        const float ue_f = fp8_e4m3_u8_to_f32(ue_b);
        const float inv = (ue_f > 0.0f) ? (1.0f / (gs * ue_f)) : 0.0f;
        v_nv4_t[vt_base + d * 32 + lane] = ptx_cvt_e2m1x2_f32(v1 * inv, v0 * inv);
        if ((lane & 7) == 0) v_ue_t[vue_base + d * 4 + (lane >> 3)] = ue_b;
        if (lane == 0) v_gsf_t[vgs_base + d] = gs;
    }
}

// ------------------------------------------------------------------ 3. Fused Flash-TriAttn Kernel (SM120a)

__global__ void __launch_bounds__(kThreads) triattn_flash_sm120a_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint16_t* __restrict__ v_bf16,
    const uint8_t* __restrict__ q_q,
    const float* __restrict__ q_sf,
    const uint8_t* __restrict__ q_ue,
    const uint8_t* __restrict__ k_q,
    const float* __restrict__ k_sf,
    const uint8_t* __restrict__ k_ue,
    const uint8_t* __restrict__ v_q_t,
    const float* __restrict__ v_sf_t,
    const uint8_t* __restrict__ v_ue_t,
    const uint16_t* __restrict__ bias_bf16,
    const uint8_t* __restrict__ key_mask,
    const uint32_t* __restrict__ tile_bitmask,
    uint16_t* __restrict__ out_bf16,
    int64_t b_rows,
    int64_t heads,
    int64_t n_tok,
    int64_t n_qtiles,
    int64_t n_ktiles,
    int64_t n_kwords,
    int64_t bias_stride_h,
    int64_t bias_stride_q,
    int64_t bias_stride_k,
    float attn_scale,
    int mode,
    int hp_mode,
    int bitmask_per_bh,
    int sf_layout
) {
    // Grid: x = n_qtiles, y = b_rows * heads; Block: 128 threads (4 warps, 16 Q rows/warp).
    const int64_t qt = static_cast<int64_t>(blockIdx.x);
    const int64_t bh = static_cast<int64_t>(blockIdx.y);
    if (qt >= n_qtiles || bh >= b_rows * heads) return;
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

    // Static SMEM = 32,576 B (31.81 KiB <= 48 KiB << 101,376 B).
    __shared__ uint16_t smem_q_bf16[kBQ][kD];
    __shared__ uint16_t smem_k_bf16[kBK][kD];
    __shared__ uint16_t smem_v_bf16[kD][kBK];
    __shared__ uint16_t smem_p_bf16[kBQ][kBK];
    __shared__ uint8_t smem_q_q[kBQ][32];
    __shared__ uint8_t smem_k_q[kBK][32];
    __shared__ uint8_t smem_v_q[kD][kBK];
    __shared__ uint8_t smem_p_q[kBQ][kBK];
    __shared__ float smem_q_sf[kBQ];
    __shared__ float smem_k_sf[kBK];
    __shared__ float smem_v_sf[kD];
    __shared__ float smem_p_sf[kBQ];
    __shared__ uint8_t smem_q_ue[kBQ][4];
    __shared__ uint8_t smem_k_ue[kBK][4];
    __shared__ uint8_t smem_v_ue[kD][4];
    __shared__ uint8_t smem_p_ue[kBQ][4];
    __shared__ uint8_t smem_kmask[kBK];

    // Load Q tile once into SMEM.
    for (int idx = tid; idx < kBQ * kD; idx += kThreads) {
        const int qr = idx >> 5;
        const int dc = idx & 31;
        const int64_t gq = q0 + qr;
        if (gq < n_tok) {
            smem_q_q[qr][dc] = q_q[bh_vec_base + gq * 32 + dc];
            if (hp_mode != 0) smem_q_bf16[qr][dc] = q_bf16[bh_vec_base + gq * kD + dc];
        } else {
            smem_q_q[qr][dc] = 0u;
            if (hp_mode != 0) smem_q_bf16[qr][dc] = 0u;
        }
    }
    if (tid < kBQ) {
        const int64_t gq = q0 + tid;
        smem_q_sf[tid] = (gq < n_tok) ? q_sf[bh * n_tok + gq] : 0.0f;
        for (int sg = 0; sg < 4; ++sg) {
            smem_q_ue[tid][sg] = (gq < n_tok && mode == 2) ? q_ue[(bh * n_tok + gq) * 4 + sg] : 0u;
        }
    }
    __syncthreads();

    // Per-lane online softmax state for 2 rows (row_lo = q_warp_base + group_id, row_hi = row_lo + 8).
    float m_lo = kMaskFill;
    float m_hi = kMaskFill;
    float l_lo = 0.0f;
    float l_hi = 0.0f;
    // Output accumulator for D=32 (4 N=8 blocks x 4 floats/lane = 16 floats/lane).
    float acc[4][4];
    for (int db = 0; db < 4; ++db) {
        acc[db][0] = 0.0f; acc[db][1] = 0.0f; acc[db][2] = 0.0f; acc[db][3] = 0.0f;
    }

    const int r_lo = q_warp_base + group_id;
    const int r_hi = r_lo + 8;
    const int64_t gq_lo = q0 + r_lo;
    const int64_t gq_hi = q0 + r_hi;

    // Loop over K tiles (uniform CTA control flow -> zero warp divergence).
    for (int64_t kt = 0; kt < n_ktiles; ++kt) {
        bool use_hp = false;
        if (hp_mode == 1) {
            use_hp = (qt == kt);
        } else if (hp_mode == 2 && tile_bitmask != nullptr) {
            const int64_t bm_row = (bitmask_per_bh != 0) ? (bh * n_qtiles + qt) : qt;
            const uint32_t word = tile_bitmask[bm_row * n_kwords + (kt >> 5)];
            use_hp = ((word >> (kt & 31)) & 1u) != 0u;
        }
        const int64_t k0 = kt * kBK;

        if (tid < kBK) {
            const int64_t gk = k0 + tid;
            smem_kmask[tid] = (gk < n_tok) ? key_mask[b * n_tok + gk] : 0u;
        }

        if (use_hp) {
            for (int idx = tid; idx < kBK * kD; idx += kThreads) {
                const int kr = idx >> 5;
                const int dc = idx & 31;
                const int64_t gk = k0 + kr;
                const uint16_t k_val = (gk < n_tok) ? k_bf16[bh_vec_base + gk * kD + dc] : 0u;
                const uint16_t v_val = (gk < n_tok) ? v_bf16[bh_vec_base + gk * kD + dc] : 0u;
                smem_k_bf16[kr][dc] = k_val;
                smem_v_bf16[dc][kr] = v_val;
            }
        } else {
            for (int idx = tid; idx < kBK * 32; idx += kThreads) {
                const int kr = idx >> 5;
                const int dc = idx & 31;
                const int64_t gk = k0 + kr;
                smem_k_q[kr][dc] = (gk < n_tok) ? k_q[bh_vec_base + gk * 32 + dc] : 0u;
            }
            if (tid < kBK) {
                const int64_t gk = k0 + tid;
                smem_k_sf[tid] = (gk < n_tok) ? k_sf[bh * n_tok + gk] : 0.0f;
                if (mode == 2) {
                    for (int sg = 0; sg < 4; ++sg) {
                        smem_k_ue[tid][sg] = (gk < n_tok) ? k_ue[(bh * n_tok + gk) * 4 + sg] : 0u;
                    }
                }
            }
            const int v_cols = (mode == 0) ? kBK : 32;
            const int64_t vt_base = (bh * n_ktiles + kt) * (kD * v_cols);
            for (int idx = tid; idx < kD * v_cols; idx += kThreads) {
                const int dc = idx / v_cols;
                const int kc = idx % v_cols;
                smem_v_q[dc][kc] = v_q_t[vt_base + idx];
            }
            if (tid < kD) {
                smem_v_sf[tid] = v_sf_t[(bh * n_ktiles + kt) * kD + tid];
                if (mode != 0) {
                    for (int sg = 0; sg < 4; ++sg) {
                        smem_v_ue[tid][sg] = v_ue_t[((bh * n_ktiles + kt) * kD + tid) * 4 + sg];
                    }
                }
            }
        }
        __syncthreads();

        // 1) Compute S = Q @ K^T * attn_scale + bias + key_mask -> s_reg[8][4].
        float s_reg[8][4];
        float tile_m_lo = kMaskFill;
        float tile_m_hi = kMaskFill;

        for (int kb = 0; kb < 8; ++kb) {
            float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const int k_base = kb * 8;
            if (use_hp) {
                for (int ks = 0; ks < 2; ++ks) {
                    const int ko = ks * 16;
                    uint32_t a[4];
                    a[0] = load_u32_le_u16x2(&smem_q_bf16[r_lo][ko + t_in_g * 2]);
                    a[1] = load_u32_le_u16x2(&smem_q_bf16[r_hi][ko + t_in_g * 2]);
                    a[2] = load_u32_le_u16x2(&smem_q_bf16[r_lo][ko + 8 + t_in_g * 2]);
                    a[3] = load_u32_le_u16x2(&smem_q_bf16[r_hi][ko + 8 + t_in_g * 2]);
                    uint32_t bv[2];
                    bv[0] = load_u32_le_u16x2(&smem_k_bf16[k_base + group_id][ko + t_in_g * 2]);
                    bv[1] = load_u32_le_u16x2(&smem_k_bf16[k_base + group_id][ko + 8 + t_in_g * 2]);
                    ptx_mma_bf16_m16n8k16(d, a, bv, d);
                }
            } else if (mode == 2) {
                uint32_t a[4];
                a[0] = load_u32_le_bytes(&smem_q_q[r_lo][t_in_g * 4]);
                a[1] = load_u32_le_bytes(&smem_q_q[r_hi][t_in_g * 4]);
                a[2] = load_u32_le_bytes(&smem_q_q[r_lo][16 + t_in_g * 4]);
                a[3] = load_u32_le_bytes(&smem_q_q[r_hi][16 + t_in_g * 4]);
                uint32_t bv[2];
                bv[0] = load_u32_le_bytes(&smem_k_q[k_base + group_id][t_in_g * 4]);
                bv[1] = load_u32_le_bytes(&smem_k_q[k_base + group_id][16 + t_in_g * 4]);
                const uint32_t sfa = pack_sfa_word(smem_q_ue, q_warp_base, group_id, t_in_g, sf_layout);
                const uint32_t sfb = pack_sfb_word_k(smem_k_ue, k_base, group_id, t_in_g, sf_layout);
                ptx_mma_nvfp4_m16n8k64(d, a, bv, d, sfa, sfb);
                d[0] *= smem_q_sf[r_lo] * smem_k_sf[k_base + t_in_g * 2];
                d[1] *= smem_q_sf[r_lo] * smem_k_sf[k_base + t_in_g * 2 + 1];
                d[2] *= smem_q_sf[r_hi] * smem_k_sf[k_base + t_in_g * 2];
                d[3] *= smem_q_sf[r_hi] * smem_k_sf[k_base + t_in_g * 2 + 1];
            } else {
                uint32_t a[4];
                a[0] = load_u32_le_bytes(&smem_q_q[r_lo][t_in_g * 4]);
                a[1] = load_u32_le_bytes(&smem_q_q[r_hi][t_in_g * 4]);
                a[2] = load_u32_le_bytes(&smem_q_q[r_lo][16 + t_in_g * 4]);
                a[3] = load_u32_le_bytes(&smem_q_q[r_hi][16 + t_in_g * 4]);
                uint32_t bv[2];
                bv[0] = load_u32_le_bytes(&smem_k_q[k_base + group_id][t_in_g * 4]);
                bv[1] = load_u32_le_bytes(&smem_k_q[k_base + group_id][16 + t_in_g * 4]);
                ptx_mma_fp8_m16n8k32(d, a, bv, d);
                d[0] *= smem_q_sf[r_lo] * smem_k_sf[k_base + t_in_g * 2];
                d[1] *= smem_q_sf[r_lo] * smem_k_sf[k_base + t_in_g * 2 + 1];
                d[2] *= smem_q_sf[r_hi] * smem_k_sf[k_base + t_in_g * 2];
                d[3] *= smem_q_sf[r_hi] * smem_k_sf[k_base + t_in_g * 2 + 1];
            }

            const int c0 = k_base + t_in_g * 2;
            const int c1 = c0 + 1;
            const int64_t gk0 = k0 + c0;
            const int64_t gk1 = k0 + c1;
            const bool v0 = (gk0 < n_tok) && (smem_kmask[c0] != 0u);
            const bool v1 = (gk1 < n_tok) && (smem_kmask[c1] != 0u);

            const float b00 = (v0 && gq_lo < n_tok) ? bf16_u16_to_f32(bias_bf16[h * bias_stride_h + gq_lo * bias_stride_q + gk0 * bias_stride_k]) : 0.0f;
            const float b01 = (v1 && gq_lo < n_tok) ? bf16_u16_to_f32(bias_bf16[h * bias_stride_h + gq_lo * bias_stride_q + gk1 * bias_stride_k]) : 0.0f;
            const float b10 = (v0 && gq_hi < n_tok) ? bf16_u16_to_f32(bias_bf16[h * bias_stride_h + gq_hi * bias_stride_q + gk0 * bias_stride_k]) : 0.0f;
            const float b11 = (v1 && gq_hi < n_tok) ? bf16_u16_to_f32(bias_bf16[h * bias_stride_h + gq_hi * bias_stride_q + gk1 * bias_stride_k]) : 0.0f;

            s_reg[kb][0] = v0 ? (d[0] * attn_scale + b00) : kMaskFill;
            s_reg[kb][1] = v1 ? (d[1] * attn_scale + b01) : kMaskFill;
            s_reg[kb][2] = v0 ? (d[2] * attn_scale + b10) : kMaskFill;
            s_reg[kb][3] = v1 ? (d[3] * attn_scale + b11) : kMaskFill;

            tile_m_lo = fmaxf(tile_m_lo, fmaxf(s_reg[kb][0], s_reg[kb][1]));
            tile_m_hi = fmaxf(tile_m_hi, fmaxf(s_reg[kb][2], s_reg[kb][3]));
        }

        // 2) Online softmax update across the 4 lanes owning each row.
        tile_m_lo = quad_reduce_max(tile_m_lo);
        tile_m_hi = quad_reduce_max(tile_m_hi);
        const float m_new_lo = fmaxf(m_lo, tile_m_lo);
        const float m_new_hi = fmaxf(m_hi, tile_m_hi);
        const float alpha_lo = (m_lo > kMaskThresh && m_new_lo > kMaskThresh) ? expf(m_lo - m_new_lo) : 0.0f;
        const float alpha_hi = (m_hi > kMaskThresh && m_new_hi > kMaskThresh) ? expf(m_hi - m_new_hi) : 0.0f;

        for (int db = 0; db < 4; ++db) {
            acc[db][0] *= alpha_lo;
            acc[db][1] *= alpha_lo;
            acc[db][2] *= alpha_hi;
            acc[db][3] *= alpha_hi;
        }
        l_lo *= alpha_lo;
        l_hi *= alpha_hi;

        float p_sum_lo = 0.0f;
        float p_sum_hi = 0.0f;
        float p_max_lo = 0.0f;
        float p_max_hi = 0.0f;
        for (int kb = 0; kb < 8; ++kb) {
            s_reg[kb][0] = (s_reg[kb][0] > kMaskThresh) ? expf(s_reg[kb][0] - m_new_lo) : 0.0f;
            s_reg[kb][1] = (s_reg[kb][1] > kMaskThresh) ? expf(s_reg[kb][1] - m_new_lo) : 0.0f;
            s_reg[kb][2] = (s_reg[kb][2] > kMaskThresh) ? expf(s_reg[kb][2] - m_new_hi) : 0.0f;
            s_reg[kb][3] = (s_reg[kb][3] > kMaskThresh) ? expf(s_reg[kb][3] - m_new_hi) : 0.0f;
            p_sum_lo += s_reg[kb][0] + s_reg[kb][1];
            p_sum_hi += s_reg[kb][2] + s_reg[kb][3];
            p_max_lo = fmaxf(p_max_lo, fmaxf(s_reg[kb][0], s_reg[kb][1]));
            p_max_hi = fmaxf(p_max_hi, fmaxf(s_reg[kb][2], s_reg[kb][3]));
        }
        l_lo += quad_reduce_sum(p_sum_lo);
        l_hi += quad_reduce_sum(p_sum_hi);
        m_lo = m_new_lo;
        m_hi = m_new_hi;

        // 3) Stage P into SMEM (BF16 for HP tile, FP8 for mode 0, NVFP4 E2M1+UE4M3 for mode 1/2).
        if (use_hp) {
            for (int kb = 0; kb < 8; ++kb) {
                const int c0 = kb * 8 + t_in_g * 2;
                smem_p_bf16[r_lo][c0] = f32_to_bf16_u16(s_reg[kb][0]);
                smem_p_bf16[r_lo][c0 + 1] = f32_to_bf16_u16(s_reg[kb][1]);
                smem_p_bf16[r_hi][c0] = f32_to_bf16_u16(s_reg[kb][2]);
                smem_p_bf16[r_hi][c0 + 1] = f32_to_bf16_u16(s_reg[kb][3]);
            }
        } else if (mode == 0) {
            const float sf_p_lo = fmaxf(quad_reduce_max(p_max_lo) / kFp8Max, kScaleFloor);
            const float sf_p_hi = fmaxf(quad_reduce_max(p_max_hi) / kFp8Max, kScaleFloor);
            if (t_in_g == 0) {
                smem_p_sf[r_lo] = sf_p_lo;
                smem_p_sf[r_hi] = sf_p_hi;
            }
            for (int kb = 0; kb < 8; ++kb) {
                const int c0 = kb * 8 + t_in_g * 2;
                smem_p_q[r_lo][c0] = f32_to_fp8_e4m3_u8(s_reg[kb][0] / sf_p_lo);
                smem_p_q[r_lo][c0 + 1] = f32_to_fp8_e4m3_u8(s_reg[kb][1] / sf_p_lo);
                smem_p_q[r_hi][c0] = f32_to_fp8_e4m3_u8(s_reg[kb][2] / sf_p_hi);
                smem_p_q[r_hi][c0 + 1] = f32_to_fp8_e4m3_u8(s_reg[kb][3] / sf_p_hi);
            }
        } else {
            const float gsf_lo = fmaxf(quad_reduce_max(p_max_lo) / (kNvfp4Max * kUeTarget), kScaleFloor);
            const float gsf_hi = fmaxf(quad_reduce_max(p_max_hi) / (kNvfp4Max * kUeTarget), kScaleFloor);
            if (t_in_g == 0) {
                smem_p_sf[r_lo] = gsf_lo;
                smem_p_sf[r_hi] = gsf_hi;
            }
            for (int sg = 0; sg < 4; ++sg) {
                const int kb0 = sg * 2;
                const int kb1 = sg * 2 + 1;
                const float sub_lo = quad_reduce_max(
                    fmaxf(fmaxf(s_reg[kb0][0], s_reg[kb0][1]), fmaxf(s_reg[kb1][0], s_reg[kb1][1]))
                );
                const float sub_hi = quad_reduce_max(
                    fmaxf(fmaxf(s_reg[kb0][2], s_reg[kb0][3]), fmaxf(s_reg[kb1][2], s_reg[kb1][3]))
                );
                const uint8_t ue_lo = f32_to_ue4m3_u8(sub_lo / (kNvfp4Max * gsf_lo));
                const uint8_t ue_hi = f32_to_ue4m3_u8(sub_hi / (kNvfp4Max * gsf_hi));
                const float uef_lo = fp8_e4m3_u8_to_f32(ue_lo);
                const float uef_hi = fp8_e4m3_u8_to_f32(ue_hi);
                const float inv_lo = (uef_lo > 0.0f) ? (1.0f / (gsf_lo * uef_lo)) : 0.0f;
                const float inv_hi = (uef_hi > 0.0f) ? (1.0f / (gsf_hi * uef_hi)) : 0.0f;
                if (t_in_g == 0) {
                    smem_p_ue[r_lo][sg] = ue_lo;
                    smem_p_ue[r_hi][sg] = ue_hi;
                }
                const int b0 = kb0 * 4 + t_in_g;
                const int b1 = kb1 * 4 + t_in_g;
                smem_p_q[r_lo][b0] = ptx_cvt_e2m1x2_f32(s_reg[kb0][1] * inv_lo, s_reg[kb0][0] * inv_lo);
                smem_p_q[r_lo][b1] = ptx_cvt_e2m1x2_f32(s_reg[kb1][1] * inv_lo, s_reg[kb1][0] * inv_lo);
                smem_p_q[r_hi][b0] = ptx_cvt_e2m1x2_f32(s_reg[kb0][3] * inv_hi, s_reg[kb0][2] * inv_hi);
                smem_p_q[r_hi][b1] = ptx_cvt_e2m1x2_f32(s_reg[kb1][3] * inv_hi, s_reg[kb1][2] * inv_hi);
            }
        }
        __syncwarp();

        // 4) Compute O += P @ V across 4 D-blocks (N=8 each, total D=32).
        for (int db = 0; db < 4; ++db) {
            const int d_base = db * 8;
            float ov[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            if (use_hp) {
                for (int ks = 0; ks < 4; ++ks) {
                    const int ko = ks * 16;
                    uint32_t a[4];
                    a[0] = load_u32_le_u16x2(&smem_p_bf16[r_lo][ko + t_in_g * 2]);
                    a[1] = load_u32_le_u16x2(&smem_p_bf16[r_hi][ko + t_in_g * 2]);
                    a[2] = load_u32_le_u16x2(&smem_p_bf16[r_lo][ko + 8 + t_in_g * 2]);
                    a[3] = load_u32_le_u16x2(&smem_p_bf16[r_hi][ko + 8 + t_in_g * 2]);
                    uint32_t bv[2];
                    bv[0] = load_u32_le_u16x2(&smem_v_bf16[d_base + group_id][ko + t_in_g * 2]);
                    bv[1] = load_u32_le_u16x2(&smem_v_bf16[d_base + group_id][ko + 8 + t_in_g * 2]);
                    ptx_mma_bf16_m16n8k16(ov, a, bv, ov);
                }
                acc[db][0] += ov[0]; acc[db][1] += ov[1]; acc[db][2] += ov[2]; acc[db][3] += ov[3];
            } else if (mode == 0) {
                for (int ks = 0; ks < 2; ++ks) {
                    const int ko = ks * 32;
                    uint32_t a[4];
                    a[0] = load_u32_le_bytes(&smem_p_q[r_lo][ko + t_in_g * 4]);
                    a[1] = load_u32_le_bytes(&smem_p_q[r_hi][ko + t_in_g * 4]);
                    a[2] = load_u32_le_bytes(&smem_p_q[r_lo][ko + 16 + t_in_g * 4]);
                    a[3] = load_u32_le_bytes(&smem_p_q[r_hi][ko + 16 + t_in_g * 4]);
                    uint32_t bv[2];
                    bv[0] = load_u32_le_bytes(&smem_v_q[d_base + group_id][ko + t_in_g * 4]);
                    bv[1] = load_u32_le_bytes(&smem_v_q[d_base + group_id][ko + 16 + t_in_g * 4]);
                    ptx_mma_fp8_m16n8k32(ov, a, bv, ov);
                }
                const int d0 = d_base + t_in_g * 2;
                const int d1 = d0 + 1;
                acc[db][0] += ov[0] * smem_p_sf[r_lo] * smem_v_sf[d0];
                acc[db][1] += ov[1] * smem_p_sf[r_lo] * smem_v_sf[d1];
                acc[db][2] += ov[2] * smem_p_sf[r_hi] * smem_v_sf[d0];
                acc[db][3] += ov[3] * smem_p_sf[r_hi] * smem_v_sf[d1];
            } else {
                uint32_t a[4];
                a[0] = load_u32_le_bytes(&smem_p_q[r_lo][t_in_g * 4]);
                a[1] = load_u32_le_bytes(&smem_p_q[r_hi][t_in_g * 4]);
                a[2] = load_u32_le_bytes(&smem_p_q[r_lo][16 + t_in_g * 4]);
                a[3] = load_u32_le_bytes(&smem_p_q[r_hi][16 + t_in_g * 4]);
                uint32_t bv[2];
                bv[0] = load_u32_le_bytes(&smem_v_q[d_base + group_id][t_in_g * 4]);
                bv[1] = load_u32_le_bytes(&smem_v_q[d_base + group_id][16 + t_in_g * 4]);
                const uint32_t sfa = pack_sfa_word(smem_p_ue, q_warp_base, group_id, t_in_g, sf_layout);
                const uint32_t sfb = pack_sfb_word_v(smem_v_ue, d_base, group_id, t_in_g, sf_layout);
                ptx_mma_nvfp4_m16n8k64(ov, a, bv, ov, sfa, sfb);
                const int d0 = d_base + t_in_g * 2;
                const int d1 = d0 + 1;
                acc[db][0] += ov[0] * smem_p_sf[r_lo] * smem_v_sf[d0];
                acc[db][1] += ov[1] * smem_p_sf[r_lo] * smem_v_sf[d1];
                acc[db][2] += ov[2] * smem_p_sf[r_hi] * smem_v_sf[d0];
                acc[db][3] += ov[3] * smem_p_sf[r_hi] * smem_v_sf[d1];
            }
        }
        __syncthreads();
    }

    // Epilogue: normalize by l (all-masked rows -> exact 0.0).
    const float inv_l_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
    const float inv_l_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
    for (int db = 0; db < 4; ++db) {
        const int d0 = db * 8 + t_in_g * 2;
        if (gq_lo < n_tok) {
            out_bf16[bh_vec_base + gq_lo * kD + d0] = f32_to_bf16_u16(acc[db][0] * inv_l_lo);
            out_bf16[bh_vec_base + gq_lo * kD + d0 + 1] = f32_to_bf16_u16(acc[db][1] * inv_l_lo);
        }
        if (gq_hi < n_tok) {
            out_bf16[bh_vec_base + gq_hi * kD + d0] = f32_to_bf16_u16(acc[db][2] * inv_l_hi);
            out_bf16[bh_vec_base + gq_hi * kD + d0 + 1] = f32_to_bf16_u16(acc[db][3] * inv_l_hi);
        }
    }
}

// ------------------------------------------------------------------ 4. Coarse 16x-Pooled Router Kernels

__global__ void triattn_pool16_kernel(
    const uint16_t* __restrict__ q_bf16,
    const uint16_t* __restrict__ k_bf16,
    const uint8_t* __restrict__ key_mask,
    float* __restrict__ q16,
    float* __restrict__ k16,
    uint8_t* __restrict__ mask16,
    int64_t b_rows,
    int64_t heads,
    int64_t n_tok,
    int64_t n_p16
) {
    const int64_t p = static_cast<int64_t>(blockIdx.x);
    const int64_t bh = static_cast<int64_t>(blockIdx.y);
    const int lane = static_cast<int>(threadIdx.x);
    if (p >= n_p16 || bh >= b_rows * heads || lane >= kD) return;
    const int64_t b = bh / heads;
    const int64_t t0 = p * 16;
    const int64_t bh_base = bh * n_tok * kD;
    float q_acc = 0.0f;
    float k_acc = 0.0f;
    int q_cnt = 0;
    int k_cnt = 0;
    for (int i = 0; i < 16; ++i) {
        const int64_t tok = t0 + i;
        if (tok < n_tok) {
            q_acc += bf16_u16_to_f32(q_bf16[bh_base + tok * kD + lane]);
            ++q_cnt;
            if (key_mask[b * n_tok + tok] != 0u) {
                k_acc += bf16_u16_to_f32(k_bf16[bh_base + tok * kD + lane]);
                ++k_cnt;
            }
        }
    }
    const int64_t out_off = (bh * n_p16 + p) * kD + lane;
    q16[out_off] = (q_cnt > 0) ? (q_acc / static_cast<float>(q_cnt)) : 0.0f;
    k16[out_off] = (k_cnt > 0) ? (k_acc / static_cast<float>(k_cnt)) : 0.0f;
    if (lane == 0) mask16[bh * n_p16 + p] = (k_cnt > 0) ? 1u : 0u;
}

__global__ void __launch_bounds__(kThreads) triattn_coarse_router_kernel(
    const float* __restrict__ q16,
    const float* __restrict__ k16,
    const uint8_t* __restrict__ mask16,
    const uint16_t* __restrict__ bias_bf16,
    uint32_t* __restrict__ tile_bitmask,
    int64_t b_rows,
    int64_t heads,
    int64_t n_tok,
    int64_t n_p16,
    int64_t n_qtiles,
    int64_t n_ktiles,
    int64_t n_kwords,
    int64_t bias_stride_h,
    int64_t bias_stride_q,
    int64_t bias_stride_k,
    float attn_scale,
    int top_k,
    int include_diag
) {
    const int64_t qt = static_cast<int64_t>(blockIdx.x);
    const int64_t bh = static_cast<int64_t>(blockIdx.y);
    if (qt >= n_qtiles || bh >= b_rows * heads) return;
    const int64_t h = bh % heads;
    const int tid = static_cast<int>(threadIdx.x);

    __shared__ float smem_scores[kMaxCoarseKTiles];
    __shared__ float smem_q16[4][kD];
    __shared__ float smem_best_val[4];
    __shared__ int smem_best_idx[4];

    if (tid < 4 * kD) {
        const int qi = tid >> 5;
        const int dc = tid & 31;
        const int64_t qp = qt * 4 + qi;
        smem_q16[qi][dc] = (qp < n_p16) ? q16[(bh * n_p16 + qp) * kD + dc] : 0.0f;
    }
    for (int64_t w = tid; w < n_kwords; w += kThreads) {
        tile_bitmask[(bh * n_qtiles + qt) * n_kwords + w] = 0u;
    }
    __syncthreads();

    const int64_t active_kt = (n_ktiles < kMaxCoarseKTiles) ? n_ktiles : kMaxCoarseKTiles;
    for (int64_t kt = tid; kt < active_kt; kt += kThreads) {
        float best = kMaskFill;
        for (int ki = 0; ki < 4; ++ki) {
            const int64_t kp = kt * 4 + ki;
            if (kp >= n_p16 || mask16[bh * n_p16 + kp] == 0u) continue;
            const int64_t gk = kp * 16;
            const float* kv = k16 + (bh * n_p16 + kp) * kD;
            for (int qi = 0; qi < 4; ++qi) {
                const int64_t qp = qt * 4 + qi;
                if (qp >= n_p16) continue;
                float dot = 0.0f;
                for (int dc = 0; dc < kD; ++dc) dot += smem_q16[qi][dc] * kv[dc];
                const int64_t gq = qp * 16;
                const float bv = (gq < n_tok && gk < n_tok)
                    ? bf16_u16_to_f32(bias_bf16[h * bias_stride_h + gq * bias_stride_q + gk * bias_stride_k])
                    : 0.0f;
                best = fmaxf(best, dot * attn_scale + bv);
            }
        }
        smem_scores[kt] = best;
    }
    __syncthreads();

    const int k_select = (top_k < static_cast<int>(active_kt)) ? top_k : static_cast<int>(active_kt);
    const int64_t out_row = (bh * n_qtiles + qt) * n_kwords;
    if (include_diag != 0 && tid == 0 && qt < active_kt) {
        tile_bitmask[out_row + (qt >> 5)] |= (1u << (qt & 31));
    }

    // Deterministic top-K selection (exact for small K=20 over ~129 tiles).
    const int warp = tid >> 5;
    const int lane = tid & 31;
    for (int step = 0; step < k_select; ++step) {
        float my_v = kMaskFill;
        int my_i = -1;
        for (int idx = tid; idx < static_cast<int>(active_kt); idx += kThreads) {
            const float v = smem_scores[idx];
            if (v > my_v) { my_v = v; my_i = idx; }
        }
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_xor_sync(0xffffffffu, my_v, off);
            const int oi = __shfl_xor_sync(0xffffffffu, my_i, off);
            if (ov > my_v || (ov == my_v && oi >= 0 && (my_i < 0 || oi < my_i))) {
                my_v = ov; my_i = oi;
            }
        }
        if (lane == 0) { smem_best_val[warp] = my_v; smem_best_idx[warp] = my_i; }
        __syncthreads();
        if (tid == 0) {
            float bv = kMaskFill;
            int bi = -1;
            for (int w = 0; w < 4; ++w) {
                if (smem_best_val[w] > bv || (smem_best_val[w] == bv && smem_best_idx[w] >= 0 && (bi < 0 || smem_best_idx[w] < bi))) {
                    bv = smem_best_val[w]; bi = smem_best_idx[w];
                }
            }
            if (bi >= 0 && bv > kMaskThresh) {
                tile_bitmask[out_row + (bi >> 5)] |= (1u << (bi & 31));
                smem_scores[bi] = kMaskFill;
            }
        }
        __syncthreads();
    }
}

// ------------------------------------------------------------------ C Entry Launchers

extern "C" {

void launch_probe_nvfp4_sf_layout(float* out_two, cudaStream_t stream) {
    RF_LAUNCH_KERNEL(probe_nvfp4_sf_layout_kernel, dim3(1), dim3(32), 0, stream, out_two);
}

void launch_triattn_prequant_fp8(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16, const uint8_t* key_mask,
    uint8_t* q_fp8, float* q_sf, uint8_t* k_fp8, float* k_sf, uint8_t* v_fp8_t, float* v_sf_t,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_ktiles, int smooth_k, int pack_v, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>(n_ktiles), static_cast<unsigned int>(b_rows * heads), 1u);
    RF_LAUNCH_KERNEL(
        triattn_prequant_fp8_kernel, grid, dim3(kThreads), 0, stream,
        q_bf16, k_bf16, v_bf16, key_mask, q_fp8, q_sf, k_fp8, k_sf, v_fp8_t, v_sf_t,
        b_rows, heads, n_tok, n_ktiles, smooth_k, pack_v
    );
}

void launch_triattn_prequant_nvfp4(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    uint8_t* q_nv4, uint8_t* q_ue, float* q_gsf,
    uint8_t* k_nv4, uint8_t* k_ue, float* k_gsf,
    uint8_t* v_nv4_t, uint8_t* v_ue_t, float* v_gsf_t,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_ktiles, int pack_qk, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>(n_ktiles), static_cast<unsigned int>(b_rows * heads), 1u);
    RF_LAUNCH_KERNEL(
        triattn_prequant_nvfp4_kernel, grid, dim3(kThreads), 0, stream,
        q_bf16, k_bf16, v_bf16, q_nv4, q_ue, q_gsf, k_nv4, k_ue, k_gsf,
        v_nv4_t, v_ue_t, v_gsf_t, b_rows, heads, n_tok, n_ktiles, pack_qk
    );
}

void launch_triattn_flash_sm120a(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    const uint8_t* q_q, const float* q_sf, const uint8_t* q_ue,
    const uint8_t* k_q, const float* k_sf, const uint8_t* k_ue,
    const uint8_t* v_q_t, const float* v_sf_t, const uint8_t* v_ue_t,
    const uint16_t* bias_bf16, const uint8_t* key_mask, const uint32_t* tile_bitmask,
    uint16_t* out_bf16,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_qtiles, int64_t n_ktiles, int64_t n_kwords,
    int64_t bias_stride_h, int64_t bias_stride_q, int64_t bias_stride_k,
    float attn_scale, int mode, int hp_mode, int bitmask_per_bh, int sf_layout, cudaStream_t stream
) {
    const dim3 grid(static_cast<unsigned int>(n_qtiles), static_cast<unsigned int>(b_rows * heads), 1u);
    RF_LAUNCH_KERNEL(
        triattn_flash_sm120a_kernel, grid, dim3(kThreads), 0, stream,
        q_bf16, k_bf16, v_bf16, q_q, q_sf, q_ue, k_q, k_sf, k_ue, v_q_t, v_sf_t, v_ue_t,
        bias_bf16, key_mask, tile_bitmask, out_bf16,
        b_rows, heads, n_tok, n_qtiles, n_ktiles, n_kwords,
        bias_stride_h, bias_stride_q, bias_stride_k,
        attn_scale, mode, hp_mode, bitmask_per_bh, sf_layout
    );
}

void launch_triattn_coarse_router(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint8_t* key_mask, const uint16_t* bias_bf16,
    float* q16, float* k16, uint8_t* mask16, uint32_t* tile_bitmask,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_p16, int64_t n_qtiles, int64_t n_ktiles, int64_t n_kwords,
    int64_t bias_stride_h, int64_t bias_stride_q, int64_t bias_stride_k,
    float attn_scale, int top_k, int include_diag, cudaStream_t stream
) {
    const dim3 pgrid(static_cast<unsigned int>(n_p16), static_cast<unsigned int>(b_rows * heads), 1u);
    RF_LAUNCH_KERNEL(
        triattn_pool16_kernel, pgrid, dim3(kD), 0, stream,
        q_bf16, k_bf16, key_mask, q16, k16, mask16, b_rows, heads, n_tok, n_p16
    );
    const dim3 rgrid(static_cast<unsigned int>(n_qtiles), static_cast<unsigned int>(b_rows * heads), 1u);
    RF_LAUNCH_KERNEL(
        triattn_coarse_router_kernel, rgrid, dim3(kThreads), 0, stream,
        q16, k16, mask16, bias_bf16, tile_bitmask,
        b_rows, heads, n_tok, n_p16, n_qtiles, n_ktiles, n_kwords,
        bias_stride_h, bias_stride_q, bias_stride_k, attn_scale, top_k, include_diag
    );
}

}  // extern "C"
"""

# ------------------------------------------------------------------ C++ PyTorch Binding (.cpp)

TRIATTN_SM120A_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAException.h>
#include <cstdint>

extern "C" {
void launch_probe_nvfp4_sf_layout(float* out_two, cudaStream_t stream);
void launch_triattn_prequant_fp8(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16, const uint8_t* key_mask,
    uint8_t* q_fp8, float* q_sf, uint8_t* k_fp8, float* k_sf, uint8_t* v_fp8_t, float* v_sf_t,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_ktiles, int smooth_k, int pack_v, cudaStream_t stream
);
void launch_triattn_prequant_nvfp4(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    uint8_t* q_nv4, uint8_t* q_ue, float* q_gsf,
    uint8_t* k_nv4, uint8_t* k_ue, float* k_gsf,
    uint8_t* v_nv4_t, uint8_t* v_ue_t, float* v_gsf_t,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_ktiles, int pack_qk, cudaStream_t stream
);
void launch_triattn_flash_sm120a(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint16_t* v_bf16,
    const uint8_t* q_q, const float* q_sf, const uint8_t* q_ue,
    const uint8_t* k_q, const float* k_sf, const uint8_t* k_ue,
    const uint8_t* v_q_t, const float* v_sf_t, const uint8_t* v_ue_t,
    const uint16_t* bias_bf16, const uint8_t* key_mask, const uint32_t* tile_bitmask,
    uint16_t* out_bf16,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_qtiles, int64_t n_ktiles, int64_t n_kwords,
    int64_t bias_stride_h, int64_t bias_stride_q, int64_t bias_stride_k,
    float attn_scale, int mode, int hp_mode, int bitmask_per_bh, int sf_layout, cudaStream_t stream
);
void launch_triattn_coarse_router(
    const uint16_t* q_bf16, const uint16_t* k_bf16, const uint8_t* key_mask, const uint16_t* bias_bf16,
    float* q16, float* k16, uint8_t* mask16, uint32_t* tile_bitmask,
    int64_t b_rows, int64_t heads, int64_t n_tok, int64_t n_p16, int64_t n_qtiles, int64_t n_ktiles, int64_t n_kwords,
    int64_t bias_stride_h, int64_t bias_stride_q, int64_t bias_stride_k,
    float attn_scale, int top_k, int include_diag, cudaStream_t stream
);
}

static void check_bf16_4d(const torch::Tensor& t, const char* name) {
    (void)name;
    TORCH_CHECK(t.is_cuda() && t.is_contiguous(), name, " must be contiguous CUDA");
    TORCH_CHECK(t.scalar_type() == torch::kBFloat16 && t.dim() == 4 && t.size(3) == 32, name, " must be [B,H,N,32] bf16");
}

torch::Tensor probe_nvfp4_sf_layout_cpp(torch::Tensor out_two) {
    TORCH_CHECK(out_two.is_cuda() && out_two.is_contiguous() && out_two.scalar_type() == torch::kFloat32 && out_two.numel() == 2);
    launch_probe_nvfp4_sf_layout(out_two.data_ptr<float>(), at::cuda::getCurrentCUDAStream().stream());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return out_two;
}

void triattn_prequant_fp8_cpp(
    torch::Tensor q_bf16, torch::Tensor k_bf16, torch::Tensor v_bf16, torch::Tensor key_mask,
    torch::Tensor q_fp8, torch::Tensor q_sf, torch::Tensor k_fp8, torch::Tensor k_sf,
    torch::Tensor v_fp8_t, torch::Tensor v_sf_t, int64_t smooth_k, int64_t pack_v
) {
    check_bf16_4d(q_bf16, "q_bf16");
    check_bf16_4d(k_bf16, "k_bf16");
    check_bf16_4d(v_bf16, "v_bf16");
    const int64_t b_rows = q_bf16.size(0);
    const int64_t heads = q_bf16.size(1);
    const int64_t n_tok = q_bf16.size(2);
    const int64_t n_ktiles = (n_tok + 63) / 64;
    launch_triattn_prequant_fp8(
        static_cast<const uint16_t*>(q_bf16.data_ptr()),
        static_cast<const uint16_t*>(k_bf16.data_ptr()),
        static_cast<const uint16_t*>(v_bf16.data_ptr()),
        key_mask.data_ptr<uint8_t>(),
        q_fp8.data_ptr<uint8_t>(), q_sf.data_ptr<float>(),
        k_fp8.data_ptr<uint8_t>(), k_sf.data_ptr<float>(),
        v_fp8_t.data_ptr<uint8_t>(), v_sf_t.data_ptr<float>(),
        b_rows, heads, n_tok, n_ktiles, static_cast<int>(smooth_k), static_cast<int>(pack_v),
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void triattn_prequant_nvfp4_cpp(
    torch::Tensor q_bf16, torch::Tensor k_bf16, torch::Tensor v_bf16,
    torch::Tensor q_nv4, torch::Tensor q_ue, torch::Tensor q_gsf,
    torch::Tensor k_nv4, torch::Tensor k_ue, torch::Tensor k_gsf,
    torch::Tensor v_nv4_t, torch::Tensor v_ue_t, torch::Tensor v_gsf_t,
    int64_t pack_qk
) {
    check_bf16_4d(q_bf16, "q_bf16");
    check_bf16_4d(k_bf16, "k_bf16");
    check_bf16_4d(v_bf16, "v_bf16");
    const int64_t b_rows = q_bf16.size(0);
    const int64_t heads = q_bf16.size(1);
    const int64_t n_tok = q_bf16.size(2);
    const int64_t n_ktiles = (n_tok + 63) / 64;
    launch_triattn_prequant_nvfp4(
        static_cast<const uint16_t*>(q_bf16.data_ptr()),
        static_cast<const uint16_t*>(k_bf16.data_ptr()),
        static_cast<const uint16_t*>(v_bf16.data_ptr()),
        q_nv4.data_ptr<uint8_t>(), q_ue.data_ptr<uint8_t>(), q_gsf.data_ptr<float>(),
        k_nv4.data_ptr<uint8_t>(), k_ue.data_ptr<uint8_t>(), k_gsf.data_ptr<float>(),
        v_nv4_t.data_ptr<uint8_t>(), v_ue_t.data_ptr<uint8_t>(), v_gsf_t.data_ptr<float>(),
        b_rows, heads, n_tok, n_ktiles, static_cast<int>(pack_qk),
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void triattn_flash_sm120a_cpp(
    torch::Tensor q_bf16, torch::Tensor k_bf16, torch::Tensor v_bf16,
    torch::Tensor q_q, torch::Tensor q_sf, torch::Tensor q_ue,
    torch::Tensor k_q, torch::Tensor k_sf, torch::Tensor k_ue,
    torch::Tensor v_q_t, torch::Tensor v_sf_t, torch::Tensor v_ue_t,
    torch::Tensor bias_bf16, torch::Tensor key_mask, torch::Tensor tile_bitmask,
    torch::Tensor out_bf16,
    double attn_scale, int64_t mode, int64_t hp_mode, int64_t bitmask_per_bh, int64_t sf_layout
) {
    check_bf16_4d(q_bf16, "q_bf16");
    check_bf16_4d(k_bf16, "k_bf16");
    check_bf16_4d(v_bf16, "v_bf16");
    check_bf16_4d(out_bf16, "out_bf16");
    TORCH_CHECK(bias_bf16.is_cuda() && bias_bf16.scalar_type() == torch::kBFloat16 && bias_bf16.dim() == 3);
    const int64_t b_rows = q_bf16.size(0);
    const int64_t heads = q_bf16.size(1);
    const int64_t n_tok = q_bf16.size(2);
    const int64_t n_qtiles = (n_tok + 63) / 64;
    const int64_t n_ktiles = n_qtiles;
    const int64_t n_kwords = (n_ktiles + 31) / 32;
    const uint32_t* bm_ptr = (tile_bitmask.numel() > 0) ? static_cast<const uint32_t*>(tile_bitmask.data_ptr()) : nullptr;
    launch_triattn_flash_sm120a(
        static_cast<const uint16_t*>(q_bf16.data_ptr()),
        static_cast<const uint16_t*>(k_bf16.data_ptr()),
        static_cast<const uint16_t*>(v_bf16.data_ptr()),
        q_q.data_ptr<uint8_t>(), q_sf.data_ptr<float>(), q_ue.data_ptr<uint8_t>(),
        k_q.data_ptr<uint8_t>(), k_sf.data_ptr<float>(), k_ue.data_ptr<uint8_t>(),
        v_q_t.data_ptr<uint8_t>(), v_sf_t.data_ptr<float>(), v_ue_t.data_ptr<uint8_t>(),
        static_cast<const uint16_t*>(bias_bf16.data_ptr()),
        key_mask.data_ptr<uint8_t>(), bm_ptr,
        static_cast<uint16_t*>(out_bf16.data_ptr()),
        b_rows, heads, n_tok, n_qtiles, n_ktiles, n_kwords,
        bias_bf16.stride(0), bias_bf16.stride(1), bias_bf16.stride(2),
        static_cast<float>(attn_scale), static_cast<int>(mode), static_cast<int>(hp_mode),
        static_cast<int>(bitmask_per_bh), static_cast<int>(sf_layout),
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void triattn_coarse_router_cpp(
    torch::Tensor q_bf16, torch::Tensor k_bf16, torch::Tensor key_mask, torch::Tensor bias_bf16,
    torch::Tensor q16, torch::Tensor k16, torch::Tensor mask16, torch::Tensor tile_bitmask,
    double attn_scale, int64_t top_k, int64_t include_diag
) {
    check_bf16_4d(q_bf16, "q_bf16");
    check_bf16_4d(k_bf16, "k_bf16");
    const int64_t b_rows = q_bf16.size(0);
    const int64_t heads = q_bf16.size(1);
    const int64_t n_tok = q_bf16.size(2);
    const int64_t n_p16 = (n_tok + 15) / 16;
    const int64_t n_qtiles = (n_tok + 63) / 64;
    const int64_t n_ktiles = n_qtiles;
    const int64_t n_kwords = (n_ktiles + 31) / 32;
    launch_triattn_coarse_router(
        static_cast<const uint16_t*>(q_bf16.data_ptr()),
        static_cast<const uint16_t*>(k_bf16.data_ptr()),
        key_mask.data_ptr<uint8_t>(),
        static_cast<const uint16_t*>(bias_bf16.data_ptr()),
        q16.data_ptr<float>(), k16.data_ptr<float>(), mask16.data_ptr<uint8_t>(),
        static_cast<uint32_t*>(tile_bitmask.data_ptr()),
        b_rows, heads, n_tok, n_p16, n_qtiles, n_ktiles, n_kwords,
        bias_bf16.stride(0), bias_bf16.stride(1), bias_bf16.stride(2),
        static_cast<float>(attn_scale), static_cast<int>(top_k), static_cast<int>(include_diag),
        at::cuda::getCurrentCUDAStream().stream()
    );
    C10_CUDA_KERNEL_LAUNCH_CHECK();
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_nvfp4_sf_layout", &probe_nvfp4_sf_layout_cpp, "Probe sm_120a NVFP4 scale_vec::4X lane map");
    m.def("triattn_prequant_fp8", &triattn_prequant_fp8_cpp, "Pre-quantize Q/K/V to FP8 E4M3FN");
    m.def("triattn_prequant_nvfp4", &triattn_prequant_nvfp4_cpp, "Pre-quantize Q/K/V to NVFP4 E2M1 + UE4M3");
    m.def("triattn_flash_sm120a", &triattn_flash_sm120a_cpp, "Fused sm_120a Flash-TriAttn");
    m.def("triattn_coarse_router", &triattn_coarse_router_cpp, "16x-pooled coarse_k20 tile bitmask router");
}
"""

# ------------------------------------------------------------------ Syntax Check & Compilation Helpers


def check_triattn_cuda_syntax(
    *,
    cu_source: str | None = None,
    cpp_source: str | None = None,
) -> dict[str, Any]:
    """Run ``clang++ -std=c++20 -fsyntax-only -Wall -Wextra`` on both ``.cu`` and ``.cpp`` sources."""
    cu = TRIATTN_SM120A_CU if cu_source is None else cu_source
    cpp = TRIATTN_SM120A_CPP if cpp_source is None else cpp_source
    cu_res = sm120a_ext.check_cuda_source_syntax(
        cu,
        filename="gate75_diagtile_triattn.cu",
        required_tokens=(
            "kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3",
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "cvt.rn.satfinite.e2m1x2.f32",
            "triattn_prequant_fp8_kernel",
            "triattn_prequant_nvfp4_kernel",
            "triattn_flash_sm120a_kernel",
            "triattn_coarse_router_kernel",
        ),
    )
    cpp_res = sm120a_ext.check_cuda_source_syntax(
        cpp,
        filename="gate75_diagtile_triattn.cpp",
        required_tokens=("PYBIND11_MODULE", "triattn_flash_sm120a", "triattn_coarse_router"),
    )
    smem = compute_triattn_smem_bytes()
    smem_ok = smem["max_kernel_smem_bytes"] <= MAX_STATIC_SMEM_BYTES and smem["max_kernel_smem_bytes"] <= RTX_4090_SHARED_MEMORY
    zero_warnings = (not cu_res["compiler_warnings"]) and (not cpp_res["compiler_warnings"])
    return {
        "passed": bool(cu_res["passed"] and cpp_res["passed"] and zero_warnings and smem_ok),
        "zero_warnings": zero_warnings,
        "smem_ok": smem_ok,
        "smem_bytes": smem,
        "cu": cu_res,
        "cpp": cpp_res,
    }


def compile_triattn_sm120a_extension(
    *,
    arch: str = sm120a_ext.DEFAULT_ARCH,
    cache_dir: Path | str | None = None,
    force_rebuild: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Compile/load the Trial B2 ``sm_120a`` extension, audit SASS, and auto-calibrate NVFP4 scale layout."""
    ext, meta = sm120a_ext.compile_sm120a_cuda_extension(
        name="resfold_gate75_diagtile_triattn_sm120a",
        cu_source=TRIATTN_SM120A_CU,
        cpp_source=TRIATTN_SM120A_CPP,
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
        raise RuntimeError(f"NVFP4 scale_vec::4X hardware layout probe failed: got {vals}, expected 32.0")
    meta = dict(meta)
    meta["nvfp4_sf_layout"] = sf_layout
    meta["nvfp4_sf_probe_values"] = vals
    meta["smem_bytes"] = compute_triattn_smem_bytes()
    meta["sass_audit"] = sm120a_ext.audit_so_sass_kernels(meta["so_path"])
    return ext, meta


# ------------------------------------------------------------------ Pure-Python CPU Exact Reference Helpers


def _qdq_fp8_e4m3_vec(x: torch.Tensor) -> torch.Tensor:
    """Per-last-dim FP8 E4M3FN quantize-dequantize matching ``triattn_prequant_fp8_kernel``."""
    xf = x.float()
    amax = xf.abs().amax(dim=-1, keepdim=True)
    sf = (amax / FP8_E4M3_MAX).clamp(min=SCALE_FLOOR)
    q = (xf / sf).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    return q.float() * sf


def _e2m1_round_ties_to_even(x: torch.Tensor) -> torch.Tensor:
    """Round FP32 tensor to exact NVFP4 E2M1 levels ``{0, 0.5, 1, 1.5, 2, 3, 4, 6}`` (ties-to-even)."""
    sign = torch.where(x < 0, -1.0, 1.0)
    ax = x.abs().clamp(max=NVFP4_E2M1_MAX)
    levels = torch.tensor(_E2M1_POS_VALUES, dtype=torch.float32, device=x.device)
    # Tie midpoints: 0.25->0 (even), 0.75->1 (even), 1.25->1 (even), 1.75->2 (even), 2.5->2 (even), 3.5->4 (even), 5.0->4 (even).
    diffs = (ax.unsqueeze(-1) - levels).abs()
    min_d = diffs.amin(dim=-1, keepdim=True)
    is_min = diffs <= (min_d + 1e-7)
    # Even E2M1 codes are indices 0, 2, 4, 6 -> prefer even index on exact ties.
    even_bonus = torch.tensor([0.5, 0.0, 0.5, 0.0, 0.5, 0.0, 0.5, 0.0], dtype=torch.float32, device=x.device)
    score = is_min.float() * (1.0 + even_bonus)
    idx = score.argmax(dim=-1)
    return sign * levels[idx]


def _qdq_nvfp4_vec(x: torch.Tensor, *, block_size: int = 16) -> torch.Tensor:
    """Per-vector global FP32 + 1x16 UE4M3 + E2M1 quantize-dequantize matching CUDA NVFP4 path."""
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
    norm = torch.where(denom > 0.0, blocks / denom.clamp(min=1e-30), torch.zeros_like(blocks))
    q = _e2m1_round_ties_to_even(norm)
    out = (q * denom).reshape(*orig_shape[:-1], -1)
    return out[..., :last]


def build_tile_bitmask(
    n_tok: int,
    *,
    hp_tiles: list[tuple[int, int]] | None = None,
    diag_radius: int | None = None,
    block_q: int = TRIATTN_BQ,
    block_k: int = TRIATTN_BK,
) -> torch.Tensor:
    """Build a 2D ``[n_qtiles, n_kwords]`` int32 bitmask (raw uint32 bits) for ``hp_mode = 2``."""
    n_qtiles = (n_tok + block_q - 1) // block_q
    n_ktiles = (n_tok + block_k - 1) // block_k
    n_kwords = (n_ktiles + 31) // 32
    words = [[0 for _ in range(n_kwords)] for _ in range(n_qtiles)]
    if diag_radius is not None:
        for qt in range(n_qtiles):
            for kt in range(max(0, qt - diag_radius), min(n_ktiles, qt + diag_radius + 1)):
                words[qt][kt >> 5] |= 1 << (kt & 31)
    if hp_tiles is not None:
        for qt, kt in hp_tiles:
            if 0 <= qt < n_qtiles and 0 <= kt < n_ktiles:
                words[qt][kt >> 5] |= 1 << (kt & 31)
    signed = [[w - (1 << 32) if w >= (1 << 31) else w for w in row] for row in words]
    return torch.tensor(signed, dtype=torch.int32)


def build_coarse_k20_bitmask_cpu(
    q: torch.Tensor,
    k: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float | None = None,
    top_k: int = 20,
    include_diag: bool = True,
) -> torch.Tensor:
    """CPU reference matching ``triattn_coarse_router_kernel`` (16x-pooled top-K tile bitmask)."""
    b_rows, heads, n_tok, dim = q.shape
    sc = (1.0 / math.sqrt(dim)) if scale is None else float(scale)
    n_p16 = (n_tok + 15) // 16
    n_qtiles = (n_tok + TRIATTN_BQ - 1) // TRIATTN_BQ
    n_ktiles = n_qtiles
    n_kwords = (n_ktiles + 31) // 32

    qf = q.detach().to(torch.bfloat16).float().cpu()
    kf = k.detach().to(torch.bfloat16).float().cpu()
    bf = bias.detach().to(torch.bfloat16).float().cpu()
    km = (key_mask.detach().cpu() != 0)

    q16 = torch.zeros((b_rows, heads, n_p16, dim), dtype=torch.float32)
    k16 = torch.zeros((b_rows, heads, n_p16, dim), dtype=torch.float32)
    m16 = torch.zeros((b_rows, n_p16), dtype=torch.bool)
    for p in range(n_p16):
        s, e = p * 16, min(n_tok, (p + 1) * 16)
        q16[:, :, p] = qf[:, :, s:e].mean(dim=2)
        km_s = km[:, s:e]  # [B, len]
        cnt = km_s.sum(dim=1)  # [B]
        m16[:, p] = cnt > 0
        k_masked = kf[:, :, s:e] * km_s[:, None, :, None].float()
        k16[:, :, p] = k_masked.sum(dim=2) / cnt[:, None, None].clamp(min=1).float()

    out = torch.zeros((b_rows, heads, n_qtiles, n_kwords), dtype=torch.int64)
    k_sel = min(int(top_k), n_ktiles)
    for b in range(b_rows):
        for h in range(heads):
            for qt in range(n_qtiles):
                scores = torch.full((n_ktiles,), MASKED_LOGIT_FILL, dtype=torch.float32)
                for kt in range(n_ktiles):
                    best = MASKED_LOGIT_FILL
                    for ki in range(4):
                        kp = kt * 4 + ki
                        if kp >= n_p16 or not bool(m16[b, kp]):
                            continue
                        gk = kp * 16
                        for qi in range(4):
                            qp = qt * 4 + qi
                            if qp >= n_p16:
                                continue
                            gq = qp * 16
                            dot = float((q16[b, h, qp] * k16[b, h, kp]).sum().item())
                            bv = float(bf[h, gq, gk].item()) if (gq < n_tok and gk < n_tok) else 0.0
                            val = dot * sc + bv
                            if val > best:
                                best = val
                    scores[kt] = best
                if include_diag:
                    out[b, h, qt, qt >> 5] |= 1 << (qt & 31)
                work = scores.clone()
                for _ in range(k_sel):
                    idx = int(work.argmax().item())
                    if float(work[idx].item()) <= MASKED_LOGIT_THRESHOLD:
                        break
                    out[b, h, qt, idx >> 5] |= 1 << (idx & 31)
                    work[idx] = MASKED_LOGIT_FILL
    signed = torch.where(out >= (1 << 31), out - (1 << 32), out)
    return signed.to(torch.int32)


def triattn_sm120a_cpu_ref(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    mode: int = MODE_FP8_QKVP,
    hp_mode: int = HP_MODE_BULK,
    tile_bitmask: torch.Tensor | None = None,
    smooth_k: bool = False,
    scale: float | None = None,
) -> torch.Tensor:
    """Exact CPU reference matching ``triattn_flash_sm120a_kernel`` (including tile HP overrides & all-masked rows)."""
    b_rows, heads, n_tok, dim = q.shape
    sc = (1.0 / math.sqrt(dim)) if scale is None else float(scale)
    qf = q.detach().to(torch.bfloat16).float().cpu()
    kf = k.detach().to(torch.bfloat16).float().cpu()
    vf = v.detach().to(torch.bfloat16).float().cpu()
    bf = bias.detach().to(torch.bfloat16).float().cpu()
    km = (key_mask.detach().cpu() != 0)  # [B, N]

    if smooth_k and (hp_mode != HP_MODE_BULK or mode == MODE_NVFP4_QKVP):
        raise ValueError(
            "smooth_k=True is only mathematically shift-invariant when hp_mode=HP_MODE_BULK "
            "and mode in (MODE_FP8_QKVP, MODE_HYBRID_FP8QK_NVFP4PV)"
        )
    if mode in (MODE_FP8_QKVP, MODE_HYBRID_FP8QK_NVFP4PV):
        if smooth_k:
            cnt = km.sum(dim=1, keepdim=True).clamp(min=1).float()[:, None, :, None]
            k_mean = (kf * km[:, None, :, None].float()).sum(dim=2, keepdim=True) / cnt
            kf_qsrc = kf - k_mean
        else:
            kf_qsrc = kf
        q_bulk = _qdq_fp8_e4m3_vec(qf)
        k_bulk = _qdq_fp8_e4m3_vec(kf_qsrc)
    elif mode == MODE_NVFP4_QKVP:
        q_bulk = _qdq_nvfp4_vec(qf, block_size=16)
        k_bulk = _qdq_nvfp4_vec(kf, block_size=16)
    else:
        raise ValueError(f"unsupported mode: {mode}")

    n_qtiles = (n_tok + TRIATTN_BQ - 1) // TRIATTN_BQ
    n_ktiles = n_qtiles
    bm_cpu = tile_bitmask.detach().cpu().to(torch.int64) if tile_bitmask is not None else None
    bm_is_4d = bm_cpu is not None and bm_cpu.dim() == 4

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
                    use_hp = False
                    if hp_mode == HP_MODE_DIAGTILE:
                        use_hp = (qt == kt)
                    elif hp_mode == HP_MODE_BITMASK and bm_cpu is not None:
                        w = int(bm_cpu[b, h, qt, kt >> 5].item()) if bm_is_4d else int(bm_cpu[qt, kt >> 5].item())
                        use_hp = ((w & 0xFFFFFFFF) >> (kt & 31)) & 1 == 1

                    if use_hp:
                        s_tile = qf[b, h, qs:qe] @ kf[b, h, ks:ke].t()
                    else:
                        s_tile = q_bulk[b, h, qs:qe] @ k_bulk[b, h, ks:ke].t()
                    s_tile = s_tile * sc + bf[h, qs:qe, ks:ke]
                    valid = km[b, ks:ke].unsqueeze(0)  # [1, rk]
                    s_tile = torch.where(valid, s_tile, torch.full_like(s_tile, MASKED_LOGIT_FILL))

                    tile_m = s_tile.amax(dim=-1, keepdim=True)
                    m_new = torch.maximum(m_row, tile_m)
                    alpha = torch.where(
                        (m_row > MASKED_LOGIT_THRESHOLD) & (m_new > MASKED_LOGIT_THRESHOLD),
                        torch.exp(m_row - m_new),
                        torch.zeros_like(m_row),
                    )
                    acc = acc * alpha
                    l_row = l_row * alpha
                    p_tile = torch.where(s_tile > MASKED_LOGIT_THRESHOLD, torch.exp(s_tile - m_new), torch.zeros_like(s_tile))
                    l_row = l_row + p_tile.sum(dim=-1, keepdim=True)
                    m_row = m_new

                    if use_hp:
                        p_eff = p_tile.to(torch.bfloat16).float()
                        v_eff = vf[b, h, ks:ke]
                    else:
                        # Pad tile along K to BK=64 for exact V/P tile quantization parity.
                        rk = ke - ks
                        p_pad = torch.nn.functional.pad(p_tile, (0, TRIATTN_BK - rk))
                        v_pad = torch.nn.functional.pad(vf[b, h, ks:ke].t(), (0, TRIATTN_BK - rk))  # [32, 64]
                        if mode == MODE_FP8_QKVP:
                            p_eff = _qdq_fp8_e4m3_vec(p_pad)[:, :rk]
                            v_eff = _qdq_fp8_e4m3_vec(v_pad)[:, :rk].t()
                        else:
                            p_eff = _qdq_nvfp4_vec(p_pad, block_size=16)[:, :rk]
                            v_eff = _qdq_nvfp4_vec(v_pad, block_size=16)[:, :rk].t()
                    acc = acc + p_eff @ v_eff

                inv_l = torch.where(l_row > 0.0, 1.0 / l_row.clamp(min=1e-30), torch.zeros_like(l_row))
                out[b, h, qs:qe] = (acc * inv_l).to(torch.bfloat16).float()
    return out.to(torch.bfloat16)
