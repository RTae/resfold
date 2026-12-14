"""Blackwell ``sm_120a`` NVFP4 and INT8 DiagTile TriMul CUDA extension and CPU reference.

Provides a two-file ``(.cu, .cpp)`` CUDA C++20 extension compiled via
:func:`benchmarks.kernels._gate75_sm120a_ext.compile_sm120a_cuda_extension` so ``nvcc`` never
parses PyTorch headers, alongside exact pure-PyTorch CPU references for pre-GPU verification.

Kernels (all ``int64_t`` pointer arithmetic for ``N = 8256`` safety, 2-stage static SMEM <= 18 KiB):
  - ``nvfp4_pack_operand_kernel``: packs ``[C, Rb, K]`` BF16 to NVFP4 ``q_u8 [C, Rb, K_pad/2]``
    and ``s_u8 [C, Rb, K_pad/16]`` (UE4M3), extracts ``diag_bf16 [C, Rb, 3]`` when
    ``diag_mode == 1``, tracks ``clip_count``, and supports ``k_exact_mask`` / ``channel_mask``.
  - ``nvfp4_trimul_gemm_kernel``: ``BM=64, BN=64, BK=64`` (4 warps, 128 threads) ``OMMA.SF.16864``
    contraction with ``HMMA.16816`` BF16 diagonal-tile / exact-channel / hub-``k`` overrides and
    fused SMEM ``|i-k| <= 1`` / ``|j-k| <= 1`` band-correction epilogue.
  - ``int8_pack_operand_kernel`` + ``int8_trimul_gemm_kernel``: ``1x64`` per-row INT8
    ``IMMA.16832`` contraction with identical ``diag_mode`` and mask hooks.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch

from benchmarks.kernels._gate72_cublaslt_nvfp4 import (
    E2M1_MAX,
    E4M3_MAX,
    E4M3_MIN_POS,
    encode_e2m1_codes,
    pack_e2m1_nibbles,
    round_up,
    unpack_e2m1_nibbles,
)
from benchmarks.kernels._gate75_sm120a_ext import (
    DEFAULT_ARCH,
    check_cuda_source_syntax,
    compile_sm120a_cuda_extension,
)

TRIMUL_BM = 64
TRIMUL_BN = 64
TRIMUL_BK_NVFP4 = 64
TRIMUL_BK_INT8 = 64
TRIMUL_BK_BF16 = 32
TRIMUL_STAGES = 2
TRIMUL_THREADS = 128
TRIMUL_SMEM_LIMIT_BYTES = 101_376
TRIMUL_SMEM_BUDGET_BYTES = 49_152

# Padded row strides (4-byte aligned, bank-conflict-free).
_NVFP4_Q_STRIDE = 36
_BF16_K_STRIDE = 36
_INT8_K_STRIDE = 68
_DIAG_SLAB_STRIDE = 68


def compute_trimul_smem_bytes() -> dict[str, int]:
    """Return exact static SMEM bytes per union branch for the NVFP4 and INT8 TriMul GEMM kernels."""
    nvfp4_branch = TRIMUL_STAGES * (
        TRIMUL_BM * _NVFP4_Q_STRIDE + TRIMUL_BN * _NVFP4_Q_STRIDE + TRIMUL_BM * 4 + TRIMUL_BN * 4
    )
    bf16_branch = TRIMUL_STAGES * (TRIMUL_BM * _BF16_K_STRIDE + TRIMUL_BN * _BF16_K_STRIDE) * 2
    int8_branch = TRIMUL_STAGES * (
        TRIMUL_BM * _INT8_K_STRIDE + TRIMUL_BN * _INT8_K_STRIDE + (TRIMUL_BM + TRIMUL_BN) * 4
    )
    epilogue_branch = (
        (TRIMUL_BM * 4 + TRIMUL_BN * 4 + TRIMUL_BN * _DIAG_SLAB_STRIDE + TRIMUL_BM * _DIAG_SLAB_STRIDE) * 2
    )
    return {
        "nvfp4_branch_bytes": nvfp4_branch,
        "bf16_branch_bytes": bf16_branch,
        "int8_branch_bytes": int8_branch,
        "epilogue_branch_bytes": epilogue_branch,
        "nvfp4_gemm_smem_bytes": max(nvfp4_branch, bf16_branch, epilogue_branch),
        "int8_gemm_smem_bytes": max(int8_branch, bf16_branch, epilogue_branch),
        "budget_48k_bytes": TRIMUL_SMEM_BUDGET_BYTES,
        "rtx4090_limit_bytes": TRIMUL_SMEM_LIMIT_BYTES,
    }


TRIMUL_SM120A_CU = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cmath>
#include <cstdint>

#ifndef RF_LAUNCH_KERNEL
#ifdef __CUDACC__
#define RF_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \
    kern<<<(grid), (block), (smem), (stream)>>>(__VA_ARGS__)
#else
#define RF_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \
    do { (void)(grid); (void)(block); (void)(smem); (void)(stream); kern(__VA_ARGS__); } while (0)
#endif
#endif

namespace {

static constexpr int kBM = 64;
static constexpr int kBN = 64;
static constexpr int kBK4 = 64;
static constexpr int kBK8 = 64;
static constexpr int kBK16 = 32;
static constexpr int kQStride = 36;
static constexpr int kBf16Stride = 36;
static constexpr int kI8Stride = 68;
static constexpr int kSlabStride = 68;

__device__ __forceinline__ float bf16_bits_to_f32(uint16_t bits) {
    return __uint_as_float(static_cast<uint32_t>(bits) << 16);
}

__device__ __forceinline__ uint16_t f32_to_bf16_bits_rn(float x) {
#ifdef __CUDACC__
    return static_cast<uint16_t>(__bfloat16_as_ushort(__float2bfloat16_rn(x)));
#else
    uint32_t u = __float_as_uint(x);
    uint32_t lsb = (u >> 16) & 1u;
    return static_cast<uint16_t>((u + 0x7FFFu + lsb) >> 16);
#endif
}

__device__ __forceinline__ uint8_t f32_to_ue4m3_rn_sat(float v) {
    return static_cast<uint8_t>(__nv_cvt_float_to_fp8(v, __NV_SATFINITE, __NV_E4M3));
}

__device__ __forceinline__ float ue4m3_to_f32(uint8_t s) {
    const __half_raw hr = __nv_cvt_fp8_to_halfraw(s, __NV_E4M3);
    return __half2float(__ushort_as_half(hr.x));
}

__device__ __forceinline__ void device_atomic_add_u32(uint32_t* addr, uint32_t val) {
#ifdef __CUDACC__
    atomicAdd(addr, val);
#else
    *addr += val;
#endif
}

__device__ __forceinline__ float device_rintf(float x) {
#ifdef __CUDACC__
    return rintf(x);
#else
    return std::rint(x);
#endif
}

__device__ __forceinline__ uint32_t load_u32_le(const uint8_t* p) {
    return static_cast<uint32_t>(p[0]) |
           (static_cast<uint32_t>(p[1]) << 8) |
           (static_cast<uint32_t>(p[2]) << 16) |
           (static_cast<uint32_t>(p[3]) << 24);
}

__device__ __forceinline__ uint32_t load_s8x4_le(const int8_t* p) {
    return static_cast<uint32_t>(static_cast<uint8_t>(p[0])) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[1])) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[2])) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(p[3])) << 24);
}

__device__ __forceinline__ uint32_t load_u16x2_le(const uint16_t* p) {
    return static_cast<uint32_t>(p[0]) | (static_cast<uint32_t>(p[1]) << 16);
}

__device__ __forceinline__ uint8_t ptx_cvt_e2m1x2_f32(float hi_odd, float lo_even) {
#ifdef __CUDACC__
    uint16_t packed_u16 = 0u;
    asm volatile(
        "{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "mov.b16 %0, {b0, b0};\n\t"
        "}\n"
        : "=h"(packed_u16)
        : "f"(hi_odd), "f"(lo_even)
    );
    return static_cast<uint8_t>(packed_u16 & 0xFFu);
#else
    (void)hi_odd;
    (void)lo_even;
    return 0u;
#endif
}

__device__ __forceinline__ void ptx_mma_nvfp4_m16n8k64(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4],
    uint32_t sfa,
    uint32_t sfb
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
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    (void)a;
    (void)b;
    (void)sfa;
    (void)sfb;
#endif
}

__device__ __forceinline__ void ptx_mma_int8_m16n8k32(
    int32_t d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const int32_t c[4]
) {
#ifdef __CUDACC__
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#else
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ void ptx_mma_bf16_m16n8k16(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4]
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
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    (void)a;
    (void)b;
#endif
}

struct Bf16StageBuf {
    uint16_t a[2][kBM][kBf16Stride];
    uint16_t b[2][kBN][kBf16Stride];
};

struct DiagEpilogueBuf {
    uint16_t a_diag[kBM][4];
    uint16_t b_diag[kBN][4];
    uint16_t b_at_i[kBN][kSlabStride];
    uint16_t a_at_j[kBM][kSlabStride];
};

union Nvfp4Smem {
    struct {
        uint8_t a_q[2][kBM][kQStride];
        uint8_t b_q[2][kBN][kQStride];
        uint8_t a_s[2][kBM][4];
        uint8_t b_s[2][kBN][4];
    } f4;
    Bf16StageBuf bf16;
    DiagEpilogueBuf epi;
};

union Int8Smem {
    struct {
        int8_t a_q[2][kBM][kI8Stride];
        int8_t b_q[2][kBN][kI8Stride];
        float a_s[2][kBM];
        float b_s[2][kBN];
    } i8;
    Bf16StageBuf bf16;
    DiagEpilogueBuf epi;
};

__device__ __forceinline__ void load_bf16_k32_stage(
    uint16_t dst_a[kBM][kBf16Stride],
    uint16_t dst_b[kBN][kBf16Stride],
    const uint16_t* __restrict__ a_bf16_c,
    const uint16_t* __restrict__ b_bf16_c,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t m0,
    int64_t n0,
    int64_t k0,
    int tid_b
) {
    const int k_grp = (tid_b & 7) * 4;
    for (int it = 0; it < 4; ++it) {
        const int r = it * 16 + (tid_b >> 3);
        const int64_t gm = m0 + r;
        const int64_t gn = n0 + r;
        for (int t = 0; t < 4; ++t) {
            const int64_t gk = k0 + k_grp + t;
            dst_a[r][k_grp + t] = (gm < M && gk < K) ? a_bf16_c[gm * K + gk] : static_cast<uint16_t>(0u);
            dst_b[r][k_grp + t] = (gn < N_out && gk < K) ? b_bf16_c[gn * K + gk] : static_cast<uint16_t>(0u);
        }
    }
}

__device__ __forceinline__ void compute_bf16_k32_stage(
    float acc[2][4][4],
    const uint16_t smem_a[kBM][kBf16Stride],
    const uint16_t smem_b[kBN][kBf16Stride],
    int warp_m,
    int warp_n,
    int group_id,
    int tid
) {
    for (int kk = 0; kk < kBK16; kk += 16) {
        uint32_t af[2][4];
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = warp_m * 32 + wm * 16 + group_id;
            const int r1 = r0 + 8;
            af[wm][0] = load_u16x2_le(&smem_a[r0][kk + tid * 2]);
            af[wm][1] = load_u16x2_le(&smem_a[r1][kk + tid * 2]);
            af[wm][2] = load_u16x2_le(&smem_a[r0][kk + 8 + tid * 2]);
            af[wm][3] = load_u16x2_le(&smem_a[r1][kk + 8 + tid * 2]);
        }
        uint32_t bf[4][2];
        for (int wn = 0; wn < 4; ++wn) {
            const int c0 = warp_n * 32 + wn * 8 + group_id;
            bf[wn][0] = load_u16x2_le(&smem_b[c0][kk + tid * 2]);
            bf[wn][1] = load_u16x2_le(&smem_b[c0][kk + 8 + tid * 2]);
        }
        for (int wm = 0; wm < 2; ++wm) {
            for (int wn = 0; wn < 4; ++wn) {
                ptx_mma_bf16_m16n8k16(acc[wm][wn], af[wm], bf[wn], acc[wm][wn]);
            }
        }
    }
}

__device__ __forceinline__ void run_exact_bf16_tile(
    float acc[2][4][4],
    Bf16StageBuf& smem_bf16,
    const uint16_t* __restrict__ a_bf16_c,
    const uint16_t* __restrict__ b_bf16_c,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t m0,
    int64_t n0,
    int tid_b,
    int warp_m,
    int warp_n,
    int group_id,
    int tid
) {
    const int64_t num_kb = (K + kBK16 - 1) / kBK16;
    if (num_kb <= 0) return;
    load_bf16_k32_stage(smem_bf16.a[0], smem_bf16.b[0], a_bf16_c, b_bf16_c, M, N_out, K, m0, n0, 0, tid_b);
    __syncthreads();
    for (int64_t kb = 0; kb < num_kb; ++kb) {
        const int cur = static_cast<int>(kb & 1);
        const int nxt = cur ^ 1;
        if (kb + 1 < num_kb) {
            load_bf16_k32_stage(
                smem_bf16.a[nxt], smem_bf16.b[nxt], a_bf16_c, b_bf16_c, M, N_out, K, m0, n0, (kb + 1) * kBK16, tid_b
            );
        }
        compute_bf16_k32_stage(acc, smem_bf16.a[cur], smem_bf16.b[cur], warp_m, warp_n, group_id, tid);
        __syncthreads();
    }
}

__device__ __forceinline__ void run_k_exact_hub_pass(
    float acc[2][4][4],
    Bf16StageBuf& smem_bf16,
    const uint16_t* __restrict__ a_bf16_c,
    const uint16_t* __restrict__ b_bf16_c,
    const uint8_t* __restrict__ k_exact_mask,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t m0,
    int64_t n0,
    int64_t i0,
    int64_t j0,
    int diag_mode,
    int tid_b,
    int warp_m,
    int warp_n,
    int group_id,
    int tid
) {
    for (int64_t k0 = 0; k0 < K; k0 += 16) {
        bool any_hub = false;
        const int64_t k_end = (k0 + 16 < K) ? (k0 + 16) : K;
        for (int64_t k = k0; k < k_end; ++k) {
            if (k_exact_mask[k] != 0u) {
                any_hub = true;
                break;
            }
        }
        if (!any_hub) continue;
        // Cooperative load 64x16 masked A and B into smem_bf16.{a,b}[0].
        const int k_off = (tid_b & 3) * 4;
        for (int it = 0; it < 2; ++it) {
            const int r = it * 32 + (tid_b >> 2);
            const int64_t gm = m0 + r;
            const int64_t gn = n0 + r;
            const int64_t gi = i0 + r;
            const int64_t gj = j0 + r;
            for (int t = 0; t < 4; ++t) {
                const int64_t gk = k0 + k_off + t;
                const bool hub_k = (gk < K) && (k_exact_mask[gk] != 0u);
                const bool skip_a = (diag_mode != 0) && (gi - gk >= -1) && (gi - gk <= 1);
                const bool skip_b = (diag_mode != 0) && (gj - gk >= -1) && (gj - gk <= 1);
                smem_bf16.a[0][r][k_off + t] = (hub_k && gm < M && !skip_a) ? a_bf16_c[gm * K + gk] : 0u;
                smem_bf16.b[0][r][k_off + t] = (hub_k && gn < N_out && !skip_b) ? b_bf16_c[gn * K + gk] : 0u;
            }
        }
        __syncthreads();
        uint32_t af[2][4];
        for (int wm = 0; wm < 2; ++wm) {
            const int r0 = warp_m * 32 + wm * 16 + group_id;
            const int r1 = r0 + 8;
            af[wm][0] = load_u16x2_le(&smem_bf16.a[0][r0][tid * 2]);
            af[wm][1] = load_u16x2_le(&smem_bf16.a[0][r1][tid * 2]);
            af[wm][2] = load_u16x2_le(&smem_bf16.a[0][r0][8 + tid * 2]);
            af[wm][3] = load_u16x2_le(&smem_bf16.a[0][r1][8 + tid * 2]);
        }
        uint32_t bf[4][2];
        for (int wn = 0; wn < 4; ++wn) {
            const int c0 = warp_n * 32 + wn * 8 + group_id;
            bf[wn][0] = load_u16x2_le(&smem_bf16.b[0][c0][tid * 2]);
            bf[wn][1] = load_u16x2_le(&smem_bf16.b[0][c0][8 + tid * 2]);
        }
        for (int wm = 0; wm < 2; ++wm) {
            for (int wn = 0; wn < 4; ++wn) {
                ptx_mma_bf16_m16n8k16(acc[wm][wn], af[wm], bf[wn], acc[wm][wn]);
            }
        }
        __syncthreads();
    }
}

__device__ __forceinline__ void apply_diag_band_epilogue(
    float acc[2][4][4],
    DiagEpilogueBuf& epi,
    const uint16_t* __restrict__ a_bf16_c,
    const uint16_t* __restrict__ b_bf16_c,
    const uint16_t* __restrict__ a_diag_c,
    const uint16_t* __restrict__ b_diag_c,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t m0,
    int64_t n0,
    int64_t i0,
    int64_t j0,
    int tid_b,
    int warp_m,
    int warp_n,
    int group_id,
    int tid
) {
    if (tid_b < kBM) {
        const int64_t gm = m0 + tid_b;
        for (int s = 0; s < 3; ++s) {
            epi.a_diag[tid_b][s] = (gm < M) ? a_diag_c[gm * 3 + s] : static_cast<uint16_t>(0u);
        }
    } else {
        const int r = tid_b - kBM;
        const int64_t gn = n0 + r;
        for (int s = 0; s < 3; ++s) {
            epi.b_diag[r][s] = (gn < N_out) ? b_diag_c[gn * 3 + s] : static_cast<uint16_t>(0u);
        }
    }
    for (int idx = tid_b; idx < kBN * 66; idx += 128) {
        const int lv = idx / 66;
        const int t = idx % 66;
        const int64_t gn = n0 + lv;
        const int64_t gk = i0 - 1 + t;
        epi.b_at_i[lv][t] = (gn < N_out && gk >= 0 && gk < K) ? b_bf16_c[gn * K + gk] : static_cast<uint16_t>(0u);
    }
    for (int idx = tid_b; idx < kBM * 66; idx += 128) {
        const int lu = idx / 66;
        const int t = idx % 66;
        const int64_t gm = m0 + lu;
        const int64_t gk = j0 - 1 + t;
        epi.a_at_j[lu][t] = (gm < M && gk >= 0 && gk < K) ? a_bf16_c[gm * K + gk] : static_cast<uint16_t>(0u);
    }
    __syncthreads();

    for (int wm = 0; wm < 2; ++wm) {
        const int rows[2] = {warp_m * 32 + wm * 16 + group_id, warp_m * 32 + wm * 16 + group_id + 8};
        for (int wn = 0; wn < 4; ++wn) {
            const int cols[2] = {warp_n * 32 + wn * 8 + tid * 2, warp_n * 32 + wn * 8 + tid * 2 + 1};
            for (int ri = 0; ri < 2; ++ri) {
                const int lu = rows[ri];
                const int64_t gi = i0 + lu;
                const float ad0 = bf16_bits_to_f32(epi.a_diag[lu][0]);
                const float ad1 = bf16_bits_to_f32(epi.a_diag[lu][1]);
                const float ad2 = bf16_bits_to_f32(epi.a_diag[lu][2]);
                for (int ci = 0; ci < 2; ++ci) {
                    const int lv = cols[ci];
                    const int64_t gj = j0 + lv;
                    float corr = 0.0f;
                    if (gi - 1 >= 0 && gi - 1 < K) corr += ad0 * bf16_bits_to_f32(epi.b_at_i[lv][lu + 0]);
                    if (gi >= 0 && gi < K) corr += ad1 * bf16_bits_to_f32(epi.b_at_i[lv][lu + 1]);
                    if (gi + 1 >= 0 && gi + 1 < K) corr += ad2 * bf16_bits_to_f32(epi.b_at_i[lv][lu + 2]);
                    for (int d = -1; d <= 1; ++d) {
                        const int64_t gk = gj + d;
                        if (gk >= 0 && gk < K && (gi - gk < -1 || gi - gk > 1)) {
                            corr += bf16_bits_to_f32(epi.a_at_j[lu][lv + d + 1]) *
                                    bf16_bits_to_f32(epi.b_diag[lv][d + 1]);
                        }
                    }
                    acc[wm][wn][ri * 2 + ci] += corr;
                }
            }
        }
    }
}

__device__ __forceinline__ void store_acc_bf16(
    const float acc[2][4][4],
    uint16_t* __restrict__ y_bf16_c,
    int64_t M,
    int64_t N_out,
    int64_t m0,
    int64_t n0,
    int warp_m,
    int warp_n,
    int group_id,
    int tid
) {
    for (int wm = 0; wm < 2; ++wm) {
        const int64_t r0 = m0 + warp_m * 32 + wm * 16 + group_id;
        const int64_t r1 = r0 + 8;
        for (int wn = 0; wn < 4; ++wn) {
            const int64_t c0 = n0 + warp_n * 32 + wn * 8 + tid * 2;
            const int64_t c1 = c0 + 1;
            if (r0 < M) {
                if (c0 < N_out) y_bf16_c[r0 * N_out + c0] = f32_to_bf16_bits_rn(acc[wm][wn][0]);
                if (c1 < N_out) y_bf16_c[r0 * N_out + c1] = f32_to_bf16_bits_rn(acc[wm][wn][1]);
            }
            if (r1 < M) {
                if (c0 < N_out) y_bf16_c[r1 * N_out + c0] = f32_to_bf16_bits_rn(acc[wm][wn][2]);
                if (c1 < N_out) y_bf16_c[r1 * N_out + c1] = f32_to_bf16_bits_rn(acc[wm][wn][3]);
            }
        }
    }
}

__device__ __forceinline__ void load_nvfp4_k64_stage(
    uint8_t dst_aq[kBM][kQStride],
    uint8_t dst_bq[kBN][kQStride],
    uint8_t dst_as[kBM][4],
    uint8_t dst_bs[kBN][4],
    const uint8_t* __restrict__ aq_c,
    const uint8_t* __restrict__ bq_c,
    const uint8_t* __restrict__ as_c,
    const uint8_t* __restrict__ bs_c,
    int64_t M,
    int64_t N_out,
    int64_t k_bytes,
    int64_t k_scales,
    int64_t m0,
    int64_t n0,
    int64_t kb,
    int tid_b
) {
    const int b_off = (tid_b & 7) * 4;
    const int64_t kb_bytes = kb * 32;
    for (int it = 0; it < 4; ++it) {
        const int r = it * 16 + (tid_b >> 3);
        const int64_t gm = m0 + r;
        const int64_t gn = n0 + r;
        const uint32_t va = (gm < M) ? load_u32_le(aq_c + gm * k_bytes + kb_bytes + b_off) : 0u;
        const uint32_t vb = (gn < N_out) ? load_u32_le(bq_c + gn * k_bytes + kb_bytes + b_off) : 0u;
        dst_aq[r][b_off + 0] = static_cast<uint8_t>(va & 0xFFu);
        dst_aq[r][b_off + 1] = static_cast<uint8_t>((va >> 8) & 0xFFu);
        dst_aq[r][b_off + 2] = static_cast<uint8_t>((va >> 16) & 0xFFu);
        dst_aq[r][b_off + 3] = static_cast<uint8_t>((va >> 24) & 0xFFu);
        dst_bq[r][b_off + 0] = static_cast<uint8_t>(vb & 0xFFu);
        dst_bq[r][b_off + 1] = static_cast<uint8_t>((vb >> 8) & 0xFFu);
        dst_bq[r][b_off + 2] = static_cast<uint8_t>((vb >> 16) & 0xFFu);
        dst_bq[r][b_off + 3] = static_cast<uint8_t>((vb >> 24) & 0xFFu);
    }
    const int64_t kb_sc = kb * 4;
    if (tid_b < kBM) {
        const int64_t gm = m0 + tid_b;
        const uint32_t sa = (gm < M) ? load_u32_le(as_c + gm * k_scales + kb_sc) : 0u;
        dst_as[tid_b][0] = static_cast<uint8_t>(sa & 0xFFu);
        dst_as[tid_b][1] = static_cast<uint8_t>((sa >> 8) & 0xFFu);
        dst_as[tid_b][2] = static_cast<uint8_t>((sa >> 16) & 0xFFu);
        dst_as[tid_b][3] = static_cast<uint8_t>((sa >> 24) & 0xFFu);
    } else {
        const int r = tid_b - kBM;
        const int64_t gn = n0 + r;
        const uint32_t sb = (gn < N_out) ? load_u32_le(bs_c + gn * k_scales + kb_sc) : 0u;
        dst_bs[r][0] = static_cast<uint8_t>(sb & 0xFFu);
        dst_bs[r][1] = static_cast<uint8_t>((sb >> 8) & 0xFFu);
        dst_bs[r][2] = static_cast<uint8_t>((sb >> 16) & 0xFFu);
        dst_bs[r][3] = static_cast<uint8_t>((sb >> 24) & 0xFFu);
    }
}

__device__ __forceinline__ void load_int8_k64_stage(
    int8_t dst_aq[kBM][kI8Stride],
    int8_t dst_bq[kBN][kI8Stride],
    float dst_as[kBM],
    float dst_bs[kBN],
    const int8_t* __restrict__ aq_c,
    const int8_t* __restrict__ bq_c,
    const float* __restrict__ as_c,
    const float* __restrict__ bs_c,
    int64_t M,
    int64_t N_out,
    int64_t K_pad,
    int64_t k_blocks,
    int64_t m0,
    int64_t n0,
    int64_t kb,
    int tid_b
) {
    const int k_off = (tid_b & 15) * 4;
    const int64_t kb_elem = kb * kBK8;
    for (int it = 0; it < 8; ++it) {
        const int r = it * 8 + (tid_b >> 4);
        const int64_t gm = m0 + r;
        const int64_t gn = n0 + r;
        for (int t = 0; t < 4; ++t) {
            dst_aq[r][k_off + t] = (gm < M) ? aq_c[gm * K_pad + kb_elem + k_off + t] : static_cast<int8_t>(0);
            dst_bq[r][k_off + t] = (gn < N_out) ? bq_c[gn * K_pad + kb_elem + k_off + t] : static_cast<int8_t>(0);
        }
    }
    if (tid_b < kBM) {
        const int64_t gm = m0 + tid_b;
        dst_as[tid_b] = (gm < M) ? as_c[gm * k_blocks + kb] : 0.0f;
    } else {
        const int r = tid_b - kBM;
        const int64_t gn = n0 + r;
        dst_bs[r] = (gn < N_out) ? bs_c[gn * k_blocks + kb] : 0.0f;
    }
}

}  // namespace

__global__ void nvfp4_pack_operand_kernel(
    const uint16_t* __restrict__ x_bf16,
    const float* __restrict__ g_scale,
    uint8_t* __restrict__ q_u8,
    uint8_t* __restrict__ s_u8,
    uint16_t* __restrict__ diag_bf16,
    const uint8_t* __restrict__ k_exact_mask,
    const uint8_t* __restrict__ channel_mask,
    uint32_t* __restrict__ clip_count,
    int64_t C,
    int64_t Rb,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int diag_mode
) {
    const int64_t c = static_cast<int64_t>(blockIdx.y);
    const int64_t num_blks = K_pad / 16;
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                           static_cast<int64_t>(threadIdx.x);
    if (c >= C || linear >= Rb * num_blks) return;

    const int64_t r = linear / num_blks;
    const int64_t blk = linear % num_blks;
    const int64_t g_row = row_offset + r;
    const int64_t x_row_off = (c * Rb + r) * K;
    const int64_t q_off = (c * Rb + r) * (K_pad / 2) + blk * 8;
    const int64_t s_off = (c * Rb + r) * num_blks + blk;

    if (diag_mode != 0 && diag_bf16 != nullptr && blk == 0) {
        const int64_t d_off = (c * Rb + r) * 3;
        for (int d = -1; d <= 1; ++d) {
            const int64_t kd = g_row + d;
            diag_bf16[d_off + (d + 1)] = (kd >= 0 && kd < K) ? x_bf16[x_row_off + kd] : static_cast<uint16_t>(0u);
        }
    }

    if (channel_mask != nullptr && channel_mask[c] != 0u) {
        s_u8[s_off] = 0u;
        for (int p = 0; p < 8; ++p) q_u8[q_off + p] = 0u;
        return;
    }

    float vals[16];
    float amax = 0.0f;
    const int64_t k_base = blk * 16;
    for (int t = 0; t < 16; ++t) {
        const int64_t gk = k_base + t;
        float v = 0.0f;
        if (gk < K) {
            const bool is_band = (diag_mode != 0) && (g_row - gk >= -1) && (g_row - gk <= 1);
            const bool is_hub = (k_exact_mask != nullptr) && (k_exact_mask[gk] != 0u);
            if (!is_band && !is_hub) {
                v = bf16_bits_to_f32(x_bf16[x_row_off + gk]);
            }
        }
        vals[t] = v;
        const float av = fabsf(v);
        if (av > amax) amax = av;
    }

    if (amax <= 0.0f) {
        s_u8[s_off] = 0u;
        for (int p = 0; p < 8; ++p) q_u8[q_off + p] = 0u;
        return;
    }

    float gc = g_scale[c];
    if (gc < 1e-30f) gc = 1e-30f;
    float s_ideal = amax / (6.0f * gc);
    if (s_ideal > 448.0f) {
        if (clip_count != nullptr) device_atomic_add_u32(clip_count, 1u);
        s_ideal = 448.0f;
    }
    uint8_t s_byte = f32_to_ue4m3_rn_sat(s_ideal);
    if (s_byte == 0u) s_byte = 1u;
    const float s_q = ue4m3_to_f32(s_byte);
    const float inv_s = 1.0f / (s_q * gc);
    for (int p = 0; p < 8; ++p) {
        q_u8[q_off + p] = ptx_cvt_e2m1x2_f32(vals[2 * p + 1] * inv_s, vals[2 * p] * inv_s);
    }
    s_u8[s_off] = s_byte;
}

__global__ void __launch_bounds__(128) nvfp4_trimul_gemm_kernel(
    const uint8_t* __restrict__ aq,
    const uint8_t* __restrict__ as,
    const float* __restrict__ g_a,
    const uint8_t* __restrict__ bq,
    const uint8_t* __restrict__ bs,
    const float* __restrict__ g_b,
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    const uint16_t* __restrict__ a_diag,
    const uint16_t* __restrict__ b_diag,
    const uint8_t* __restrict__ k_exact_mask,
    const uint8_t* __restrict__ channel_mask,
    uint16_t* __restrict__ y_bf16,
    int64_t C,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int64_t col_offset,
    int diag_mode
) {
    const int64_t c = static_cast<int64_t>(blockIdx.z);
    if (c >= C) return;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kBM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
    const int64_t i0 = row_offset + m0;
    const int64_t j0 = col_offset + n0;

    const int tid_b = static_cast<int>(threadIdx.x);
    const int warp_id = tid_b >> 5;
    const int lane = tid_b & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    __shared__ Nvfp4Smem smem;
    float acc[2][4][4] = {};

    const uint16_t* a_bf16_c = a_bf16 + c * M * K;
    const uint16_t* b_bf16_c = b_bf16 + c * N_out * K;
    uint16_t* y_bf16_c = y_bf16 + c * M * N_out;

    const bool exact_ch = (channel_mask != nullptr) && (channel_mask[c] != 0u);
    const bool is_diag_tile = (diag_mode != 0) && (i0 - j0 >= -kBM) && (i0 - j0 <= kBN);
    if (exact_ch || is_diag_tile) {
        run_exact_bf16_tile(
            acc, smem.bf16, a_bf16_c, b_bf16_c, M, N_out, K, m0, n0, tid_b, warp_m, warp_n, group_id, tid
        );
        store_acc_bf16(acc, y_bf16_c, M, N_out, m0, n0, warp_m, warp_n, group_id, tid);
        return;
    }

    const int64_t k_bytes = K_pad / 2;
    const int64_t k_scales = K_pad / 16;
    const int64_t num_kb = K_pad / kBK4;
    const uint8_t* aq_c = aq + c * M * k_bytes;
    const uint8_t* bq_c = bq + c * N_out * k_bytes;
    const uint8_t* as_c = as + c * M * k_scales;
    const uint8_t* bs_c = bs + c * N_out * k_scales;

    if (num_kb > 0) {
        load_nvfp4_k64_stage(
            smem.f4.a_q[0], smem.f4.b_q[0], smem.f4.a_s[0], smem.f4.b_s[0],
            aq_c, bq_c, as_c, bs_c, M, N_out, k_bytes, k_scales, m0, n0, 0, tid_b
        );
        __syncthreads();
        for (int64_t kb = 0; kb < num_kb; ++kb) {
            const int cur = static_cast<int>(kb & 1);
            const int nxt = cur ^ 1;
            if (kb + 1 < num_kb) {
                load_nvfp4_k64_stage(
                    smem.f4.a_q[nxt], smem.f4.b_q[nxt], smem.f4.a_s[nxt], smem.f4.b_s[nxt],
                    aq_c, bq_c, as_c, bs_c, M, N_out, k_bytes, k_scales, m0, n0, kb + 1, tid_b
                );
            }
            uint32_t af[2][4];
            uint32_t sfa[2];
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = warp_m * 32 + wm * 16 + group_id;
                const int r1 = r0 + 8;
                af[wm][0] = load_u32_le(&smem.f4.a_q[cur][r0][tid * 4]);
                af[wm][1] = load_u32_le(&smem.f4.a_q[cur][r1][tid * 4]);
                af[wm][2] = load_u32_le(&smem.f4.a_q[cur][r0][16 + tid * 4]);
                af[wm][3] = load_u32_le(&smem.f4.a_q[cur][r1][16 + tid * 4]);
                if (tid == 0) {
                    sfa[wm] = load_u32_le(&smem.f4.a_s[cur][r0][0]);
                } else if (tid == 1) {
                    sfa[wm] = load_u32_le(&smem.f4.a_s[cur][r1][0]);
                } else {
                    sfa[wm] = 0u;
                }
            }
            uint32_t bf[4][2];
            uint32_t sfb[4];
            for (int wn = 0; wn < 4; ++wn) {
                const int c0 = warp_n * 32 + wn * 8 + group_id;
                bf[wn][0] = load_u32_le(&smem.f4.b_q[cur][c0][tid * 4]);
                bf[wn][1] = load_u32_le(&smem.f4.b_q[cur][c0][16 + tid * 4]);
                sfb[wn] = (tid == 0) ? load_u32_le(&smem.f4.b_s[cur][c0][0]) : 0u;
            }
            for (int wm = 0; wm < 2; ++wm) {
                for (int wn = 0; wn < 4; ++wn) {
                    ptx_mma_nvfp4_m16n8k64(acc[wm][wn], af[wm], bf[wn], acc[wm][wn], sfa[wm], sfb[wn]);
                }
            }
            __syncthreads();
        }
    }

    const float g_prod = g_a[c] * g_b[c];
    for (int wm = 0; wm < 2; ++wm) {
        for (int wn = 0; wn < 4; ++wn) {
            for (int i = 0; i < 4; ++i) acc[wm][wn][i] *= g_prod;
        }
    }

    if (k_exact_mask != nullptr) {
        run_k_exact_hub_pass(
            acc, smem.bf16, a_bf16_c, b_bf16_c, k_exact_mask, M, N_out, K, m0, n0, i0, j0,
            diag_mode, tid_b, warp_m, warp_n, group_id, tid
        );
    }

    if (diag_mode != 0 && a_diag != nullptr && b_diag != nullptr) {
        apply_diag_band_epilogue(
            acc, smem.epi, a_bf16_c, b_bf16_c, a_diag + c * M * 3, b_diag + c * N_out * 3,
            M, N_out, K, m0, n0, i0, j0, tid_b, warp_m, warp_n, group_id, tid
        );
    }

    store_acc_bf16(acc, y_bf16_c, M, N_out, m0, n0, warp_m, warp_n, group_id, tid);
}

__global__ void int8_pack_operand_kernel(
    const uint16_t* __restrict__ x_bf16,
    int8_t* __restrict__ q_i8,
    float* __restrict__ s_f32,
    uint16_t* __restrict__ diag_bf16,
    const uint8_t* __restrict__ k_exact_mask,
    const uint8_t* __restrict__ channel_mask,
    int64_t C,
    int64_t Rb,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int diag_mode
) {
    const int64_t c = static_cast<int64_t>(blockIdx.y);
    const int64_t num_blks = K_pad / 64;
    const int64_t linear = static_cast<int64_t>(blockIdx.x) * static_cast<int64_t>(blockDim.x) +
                           static_cast<int64_t>(threadIdx.x);
    if (c >= C || linear >= Rb * num_blks) return;

    const int64_t r = linear / num_blks;
    const int64_t blk = linear % num_blks;
    const int64_t g_row = row_offset + r;
    const int64_t x_row_off = (c * Rb + r) * K;
    const int64_t q_off = (c * Rb + r) * K_pad + blk * 64;
    const int64_t s_off = (c * Rb + r) * num_blks + blk;

    if (diag_mode != 0 && diag_bf16 != nullptr && blk == 0) {
        const int64_t d_off = (c * Rb + r) * 3;
        for (int d = -1; d <= 1; ++d) {
            const int64_t kd = g_row + d;
            diag_bf16[d_off + (d + 1)] = (kd >= 0 && kd < K) ? x_bf16[x_row_off + kd] : static_cast<uint16_t>(0u);
        }
    }

    if (channel_mask != nullptr && channel_mask[c] != 0u) {
        s_f32[s_off] = 0.0f;
        for (int t = 0; t < 64; ++t) q_i8[q_off + t] = 0;
        return;
    }

    float vals[64];
    float amax = 0.0f;
    const int64_t k_base = blk * 64;
    for (int t = 0; t < 64; ++t) {
        const int64_t gk = k_base + t;
        float v = 0.0f;
        if (gk < K) {
            const bool is_band = (diag_mode != 0) && (g_row - gk >= -1) && (g_row - gk <= 1);
            const bool is_hub = (k_exact_mask != nullptr) && (k_exact_mask[gk] != 0u);
            if (!is_band && !is_hub) v = bf16_bits_to_f32(x_bf16[x_row_off + gk]);
        }
        vals[t] = v;
        const float av = fabsf(v);
        if (av > amax) amax = av;
    }

    if (amax <= 0.0f) {
        s_f32[s_off] = 0.0f;
        for (int t = 0; t < 64; ++t) q_i8[q_off + t] = 0;
        return;
    }

    const float sc = amax / 127.0f;
    const float inv_sc = 127.0f / amax;
    s_f32[s_off] = sc;
    for (int t = 0; t < 64; ++t) {
        int q = static_cast<int>(device_rintf(vals[t] * inv_sc));
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        q_i8[q_off + t] = static_cast<int8_t>(q);
    }
}

__global__ void __launch_bounds__(128) int8_trimul_gemm_kernel(
    const int8_t* __restrict__ aq,
    const float* __restrict__ as,
    const int8_t* __restrict__ bq,
    const float* __restrict__ bs,
    const uint16_t* __restrict__ a_bf16,
    const uint16_t* __restrict__ b_bf16,
    const uint16_t* __restrict__ a_diag,
    const uint16_t* __restrict__ b_diag,
    const uint8_t* __restrict__ k_exact_mask,
    const uint8_t* __restrict__ channel_mask,
    uint16_t* __restrict__ y_bf16,
    int64_t C,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int64_t col_offset,
    int diag_mode
) {
    const int64_t c = static_cast<int64_t>(blockIdx.z);
    if (c >= C) return;
    const int64_t m0 = static_cast<int64_t>(blockIdx.y) * kBM;
    const int64_t n0 = static_cast<int64_t>(blockIdx.x) * kBN;
    const int64_t i0 = row_offset + m0;
    const int64_t j0 = col_offset + n0;

    const int tid_b = static_cast<int>(threadIdx.x);
    const int warp_id = tid_b >> 5;
    const int lane = tid_b & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    __shared__ Int8Smem smem;
    float acc[2][4][4] = {};

    const uint16_t* a_bf16_c = a_bf16 + c * M * K;
    const uint16_t* b_bf16_c = b_bf16 + c * N_out * K;
    uint16_t* y_bf16_c = y_bf16 + c * M * N_out;

    const bool exact_ch = (channel_mask != nullptr) && (channel_mask[c] != 0u);
    const bool is_diag_tile = (diag_mode != 0) && (i0 - j0 >= -kBM) && (i0 - j0 <= kBN);
    if (exact_ch || is_diag_tile) {
        run_exact_bf16_tile(
            acc, smem.bf16, a_bf16_c, b_bf16_c, M, N_out, K, m0, n0, tid_b, warp_m, warp_n, group_id, tid
        );
        store_acc_bf16(acc, y_bf16_c, M, N_out, m0, n0, warp_m, warp_n, group_id, tid);
        return;
    }

    const int64_t k_blocks = K_pad / kBK8;
    const int8_t* aq_c = aq + c * M * K_pad;
    const int8_t* bq_c = bq + c * N_out * K_pad;
    const float* as_c = as + c * M * k_blocks;
    const float* bs_c = bs + c * N_out * k_blocks;

    if (k_blocks > 0) {
        load_int8_k64_stage(
            smem.i8.a_q[0], smem.i8.b_q[0], smem.i8.a_s[0], smem.i8.b_s[0],
            aq_c, bq_c, as_c, bs_c, M, N_out, K_pad, k_blocks, m0, n0, 0, tid_b
        );
        __syncthreads();
        for (int64_t kb = 0; kb < k_blocks; ++kb) {
            const int cur = static_cast<int>(kb & 1);
            const int nxt = cur ^ 1;
            if (kb + 1 < k_blocks) {
                load_int8_k64_stage(
                    smem.i8.a_q[nxt], smem.i8.b_q[nxt], smem.i8.a_s[nxt], smem.i8.b_s[nxt],
                    aq_c, bq_c, as_c, bs_c, M, N_out, K_pad, k_blocks, m0, n0, kb + 1, tid_b
                );
            }
            int32_t iacc[2][4][4] = {};
            for (int kk = 0; kk < kBK8; kk += 32) {
                uint32_t af[2][4];
                for (int wm = 0; wm < 2; ++wm) {
                    const int r0 = warp_m * 32 + wm * 16 + group_id;
                    const int r1 = r0 + 8;
                    af[wm][0] = load_s8x4_le(&smem.i8.a_q[cur][r0][kk + tid * 4]);
                    af[wm][1] = load_s8x4_le(&smem.i8.a_q[cur][r1][kk + tid * 4]);
                    af[wm][2] = load_s8x4_le(&smem.i8.a_q[cur][r0][kk + 16 + tid * 4]);
                    af[wm][3] = load_s8x4_le(&smem.i8.a_q[cur][r1][kk + 16 + tid * 4]);
                }
                uint32_t bf[4][2];
                for (int wn = 0; wn < 4; ++wn) {
                    const int c0 = warp_n * 32 + wn * 8 + group_id;
                    bf[wn][0] = load_s8x4_le(&smem.i8.b_q[cur][c0][kk + tid * 4]);
                    bf[wn][1] = load_s8x4_le(&smem.i8.b_q[cur][c0][kk + 16 + tid * 4]);
                }
                for (int wm = 0; wm < 2; ++wm) {
                    for (int wn = 0; wn < 4; ++wn) {
                        ptx_mma_int8_m16n8k32(iacc[wm][wn], af[wm], bf[wn], iacc[wm][wn]);
                    }
                }
            }
            for (int wm = 0; wm < 2; ++wm) {
                const int r0 = warp_m * 32 + wm * 16 + group_id;
                const int r1 = r0 + 8;
                const float sa0 = smem.i8.a_s[cur][r0];
                const float sa1 = smem.i8.a_s[cur][r1];
                for (int wn = 0; wn < 4; ++wn) {
                    const int c0 = warp_n * 32 + wn * 8 + tid * 2;
                    const int c1 = c0 + 1;
                    const float sb0 = smem.i8.b_s[cur][c0];
                    const float sb1 = smem.i8.b_s[cur][c1];
                    acc[wm][wn][0] += static_cast<float>(iacc[wm][wn][0]) * (sa0 * sb0);
                    acc[wm][wn][1] += static_cast<float>(iacc[wm][wn][1]) * (sa0 * sb1);
                    acc[wm][wn][2] += static_cast<float>(iacc[wm][wn][2]) * (sa1 * sb0);
                    acc[wm][wn][3] += static_cast<float>(iacc[wm][wn][3]) * (sa1 * sb1);
                }
            }
            __syncthreads();
        }
    }

    if (k_exact_mask != nullptr) {
        run_k_exact_hub_pass(
            acc, smem.bf16, a_bf16_c, b_bf16_c, k_exact_mask, M, N_out, K, m0, n0, i0, j0,
            diag_mode, tid_b, warp_m, warp_n, group_id, tid
        );
    }

    if (diag_mode != 0 && a_diag != nullptr && b_diag != nullptr) {
        apply_diag_band_epilogue(
            acc, smem.epi, a_bf16_c, b_bf16_c, a_diag + c * M * 3, b_diag + c * N_out * 3,
            M, N_out, K, m0, n0, i0, j0, tid_b, warp_m, warp_n, group_id, tid
        );
    }

    store_acc_bf16(acc, y_bf16_c, M, N_out, m0, n0, warp_m, warp_n, group_id, tid);
}

extern "C" {

cudaError_t rf_launch_nvfp4_pack_operand(
    const uint16_t* x_bf16,
    const float* g_scale,
    uint8_t* q_u8,
    uint8_t* s_u8,
    uint16_t* diag_bf16,
    const uint8_t* k_exact_mask,
    const uint8_t* channel_mask,
    uint32_t* clip_count,
    int64_t C,
    int64_t Rb,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int diag_mode,
    cudaStream_t stream
) {
    const int64_t num_blks = K_pad / 16;
    const int64_t total = Rb * num_blks;
    if (C <= 0 || total <= 0) return cudaSuccess;
    const unsigned int gx = static_cast<unsigned int>((total + 255) / 256);
    const unsigned int gy = static_cast<unsigned int>(C);
    RF_LAUNCH_KERNEL(
        nvfp4_pack_operand_kernel,
        dim3(gx, gy, 1u),
        dim3(256u),
        0,
        stream,
        x_bf16, g_scale, q_u8, s_u8, diag_bf16, k_exact_mask, channel_mask, clip_count,
        C, Rb, K, K_pad, row_offset, diag_mode
    );
    return cudaGetLastError();
}

cudaError_t rf_launch_nvfp4_trimul_gemm(
    const uint8_t* aq,
    const uint8_t* as,
    const float* g_a,
    const uint8_t* bq,
    const uint8_t* bs,
    const float* g_b,
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    const uint16_t* a_diag,
    const uint16_t* b_diag,
    const uint8_t* k_exact_mask,
    const uint8_t* channel_mask,
    uint16_t* y_bf16,
    int64_t C,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int64_t col_offset,
    int diag_mode,
    cudaStream_t stream
) {
    if (C <= 0 || M <= 0 || N_out <= 0) return cudaSuccess;
    const dim3 grid(
        static_cast<unsigned int>((N_out + kBN - 1) / kBN),
        static_cast<unsigned int>((M + kBM - 1) / kBM),
        static_cast<unsigned int>(C)
    );
    RF_LAUNCH_KERNEL(
        nvfp4_trimul_gemm_kernel,
        grid,
        dim3(128u),
        0,
        stream,
        aq, as, g_a, bq, bs, g_b, a_bf16, b_bf16, a_diag, b_diag, k_exact_mask, channel_mask,
        y_bf16, C, M, N_out, K, K_pad, row_offset, col_offset, diag_mode
    );
    return cudaGetLastError();
}

cudaError_t rf_launch_int8_pack_operand(
    const uint16_t* x_bf16,
    int8_t* q_i8,
    float* s_f32,
    uint16_t* diag_bf16,
    const uint8_t* k_exact_mask,
    const uint8_t* channel_mask,
    int64_t C,
    int64_t Rb,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int diag_mode,
    cudaStream_t stream
) {
    const int64_t num_blks = K_pad / 64;
    const int64_t total = Rb * num_blks;
    if (C <= 0 || total <= 0) return cudaSuccess;
    const unsigned int gx = static_cast<unsigned int>((total + 255) / 256);
    const unsigned int gy = static_cast<unsigned int>(C);
    RF_LAUNCH_KERNEL(
        int8_pack_operand_kernel,
        dim3(gx, gy, 1u),
        dim3(256u),
        0,
        stream,
        x_bf16, q_i8, s_f32, diag_bf16, k_exact_mask, channel_mask,
        C, Rb, K, K_pad, row_offset, diag_mode
    );
    return cudaGetLastError();
}

cudaError_t rf_launch_int8_trimul_gemm(
    const int8_t* aq,
    const float* as,
    const int8_t* bq,
    const float* bs,
    const uint16_t* a_bf16,
    const uint16_t* b_bf16,
    const uint16_t* a_diag,
    const uint16_t* b_diag,
    const uint8_t* k_exact_mask,
    const uint8_t* channel_mask,
    uint16_t* y_bf16,
    int64_t C,
    int64_t M,
    int64_t N_out,
    int64_t K,
    int64_t K_pad,
    int64_t row_offset,
    int64_t col_offset,
    int diag_mode,
    cudaStream_t stream
) {
    if (C <= 0 || M <= 0 || N_out <= 0) return cudaSuccess;
    const dim3 grid(
        static_cast<unsigned int>((N_out + kBN - 1) / kBN),
        static_cast<unsigned int>((M + kBM - 1) / kBM),
        static_cast<unsigned int>(C)
    );
    RF_LAUNCH_KERNEL(
        int8_trimul_gemm_kernel,
        grid,
        dim3(128u),
        0,
        stream,
        aq, as, bq, bs, a_bf16, b_bf16, a_diag, b_diag, k_exact_mask, channel_mask,
        y_bf16, C, M, N_out, K, K_pad, row_offset, col_offset, diag_mode
    );
    return cudaGetLastError();
}

}  // extern "C"
"""


TRIMUL_SM120A_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#if __has_include(<c10/cuda/CUDAStream.h>)
#include <c10/cuda/CUDAStream.h>
#endif
#include <cuda_runtime_api.h>
#include <cstdint>
#include <stdexcept>
#include <string>

extern "C" {
cudaError_t rf_launch_nvfp4_pack_operand(
    const uint16_t* x_bf16, const float* g_scale, uint8_t* q_u8, uint8_t* s_u8,
    uint16_t* diag_bf16, const uint8_t* k_exact_mask, const uint8_t* channel_mask,
    uint32_t* clip_count, int64_t C, int64_t Rb, int64_t K, int64_t K_pad,
    int64_t row_offset, int diag_mode, cudaStream_t stream
);
cudaError_t rf_launch_nvfp4_trimul_gemm(
    const uint8_t* aq, const uint8_t* as, const float* g_a,
    const uint8_t* bq, const uint8_t* bs, const float* g_b,
    const uint16_t* a_bf16, const uint16_t* b_bf16,
    const uint16_t* a_diag, const uint16_t* b_diag,
    const uint8_t* k_exact_mask, const uint8_t* channel_mask,
    uint16_t* y_bf16, int64_t C, int64_t M, int64_t N_out, int64_t K, int64_t K_pad,
    int64_t row_offset, int64_t col_offset, int diag_mode, cudaStream_t stream
);
cudaError_t rf_launch_int8_pack_operand(
    const uint16_t* x_bf16, int8_t* q_i8, float* s_f32, uint16_t* diag_bf16,
    const uint8_t* k_exact_mask, const uint8_t* channel_mask,
    int64_t C, int64_t Rb, int64_t K, int64_t K_pad,
    int64_t row_offset, int diag_mode, cudaStream_t stream
);
cudaError_t rf_launch_int8_trimul_gemm(
    const int8_t* aq, const float* as, const int8_t* bq, const float* bs,
    const uint16_t* a_bf16, const uint16_t* b_bf16,
    const uint16_t* a_diag, const uint16_t* b_diag,
    const uint8_t* k_exact_mask, const uint8_t* channel_mask,
    uint16_t* y_bf16, int64_t C, int64_t M, int64_t N_out, int64_t K, int64_t K_pad,
    int64_t row_offset, int64_t col_offset, int diag_mode, cudaStream_t stream
);
}  // extern "C"

namespace {

void check_cuda_err(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + ": " + cudaGetErrorString(err));
    }
}

template <typename T>
const T* opt_const_ptr(const torch::Tensor& t) {
    return (t.numel() > 0) ? reinterpret_cast<const T*>(t.data_ptr()) : nullptr;
}

template <typename T>
T* opt_mut_ptr(torch::Tensor& t) {
    return (t.numel() > 0) ? reinterpret_cast<T*>(t.data_ptr()) : nullptr;
}

}  // namespace

void nvfp4_pack_operand(
    const torch::Tensor& x_bf16,
    const torch::Tensor& g_scale,
    torch::Tensor& q_u8,
    torch::Tensor& s_u8,
    torch::Tensor& diag_bf16,
    const torch::Tensor& k_exact_mask,
    const torch::Tensor& channel_mask,
    torch::Tensor& clip_count,
    int64_t row_offset,
    int64_t diag_mode
) {
    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(g_scale.is_cuda() && g_scale.is_contiguous() && g_scale.scalar_type() == torch::kFloat32);
    TORCH_CHECK(q_u8.is_cuda() && q_u8.is_contiguous() && q_u8.scalar_type() == torch::kUInt8);
    TORCH_CHECK(s_u8.is_cuda() && s_u8.is_contiguous() && s_u8.scalar_type() == torch::kUInt8);
    const int64_t C = x_bf16.size(0);
    const int64_t Rb = x_bf16.size(1);
    const int64_t K = x_bf16.size(2);
    const int64_t K_pad = q_u8.size(2) * 2;
    TORCH_CHECK(K_pad % 64 == 0 && s_u8.size(2) == K_pad / 16);
    cudaError_t err = rf_launch_nvfp4_pack_operand(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        reinterpret_cast<const float*>(g_scale.data_ptr()),
        reinterpret_cast<uint8_t*>(q_u8.data_ptr()),
        reinterpret_cast<uint8_t*>(s_u8.data_ptr()),
        opt_mut_ptr<uint16_t>(diag_bf16),
        opt_const_ptr<uint8_t>(k_exact_mask),
        opt_const_ptr<uint8_t>(channel_mask),
        opt_mut_ptr<uint32_t>(clip_count),
        C, Rb, K, K_pad, row_offset, static_cast<int>(diag_mode),
        at::cuda::getCurrentCUDAStream().stream()
    );
    check_cuda_err(err, "rf_launch_nvfp4_pack_operand");
}

void nvfp4_trimul_gemm(
    const torch::Tensor& aq,
    const torch::Tensor& as,
    const torch::Tensor& g_a,
    const torch::Tensor& bq,
    const torch::Tensor& bs,
    const torch::Tensor& g_b,
    const torch::Tensor& a_bf16,
    const torch::Tensor& b_bf16,
    const torch::Tensor& a_diag,
    const torch::Tensor& b_diag,
    const torch::Tensor& k_exact_mask,
    const torch::Tensor& channel_mask,
    torch::Tensor& y_bf16,
    int64_t row_offset,
    int64_t col_offset,
    int64_t diag_mode
) {
    TORCH_CHECK(aq.is_cuda() && aq.is_contiguous() && aq.scalar_type() == torch::kUInt8);
    TORCH_CHECK(bq.is_cuda() && bq.is_contiguous() && bq.scalar_type() == torch::kUInt8);
    TORCH_CHECK(y_bf16.is_cuda() && y_bf16.is_contiguous() && y_bf16.scalar_type() == torch::kBFloat16);
    const int64_t C = a_bf16.size(0);
    const int64_t M = a_bf16.size(1);
    const int64_t N_out = b_bf16.size(1);
    const int64_t K = a_bf16.size(2);
    const int64_t K_pad = aq.size(2) * 2;
    TORCH_CHECK(K_pad % 64 == 0 && y_bf16.size(0) == C && y_bf16.size(1) == M && y_bf16.size(2) == N_out);
    cudaError_t err = rf_launch_nvfp4_trimul_gemm(
        reinterpret_cast<const uint8_t*>(aq.data_ptr()),
        reinterpret_cast<const uint8_t*>(as.data_ptr()),
        reinterpret_cast<const float*>(g_a.data_ptr()),
        reinterpret_cast<const uint8_t*>(bq.data_ptr()),
        reinterpret_cast<const uint8_t*>(bs.data_ptr()),
        reinterpret_cast<const float*>(g_b.data_ptr()),
        reinterpret_cast<const uint16_t*>(a_bf16.data_ptr()),
        reinterpret_cast<const uint16_t*>(b_bf16.data_ptr()),
        opt_const_ptr<uint16_t>(a_diag),
        opt_const_ptr<uint16_t>(b_diag),
        opt_const_ptr<uint8_t>(k_exact_mask),
        opt_const_ptr<uint8_t>(channel_mask),
        reinterpret_cast<uint16_t*>(y_bf16.data_ptr()),
        C, M, N_out, K, K_pad, row_offset, col_offset, static_cast<int>(diag_mode),
        at::cuda::getCurrentCUDAStream().stream()
    );
    check_cuda_err(err, "rf_launch_nvfp4_trimul_gemm");
}

void int8_pack_operand(
    const torch::Tensor& x_bf16,
    torch::Tensor& q_i8,
    torch::Tensor& s_f32,
    torch::Tensor& diag_bf16,
    const torch::Tensor& k_exact_mask,
    const torch::Tensor& channel_mask,
    int64_t row_offset,
    int64_t diag_mode
) {
    TORCH_CHECK(x_bf16.is_cuda() && x_bf16.is_contiguous() && x_bf16.scalar_type() == torch::kBFloat16);
    TORCH_CHECK(q_i8.is_cuda() && q_i8.is_contiguous() && q_i8.scalar_type() == torch::kInt8);
    TORCH_CHECK(s_f32.is_cuda() && s_f32.is_contiguous() && s_f32.scalar_type() == torch::kFloat32);
    const int64_t C = x_bf16.size(0);
    const int64_t Rb = x_bf16.size(1);
    const int64_t K = x_bf16.size(2);
    const int64_t K_pad = q_i8.size(2);
    TORCH_CHECK(K_pad % 64 == 0 && s_f32.size(2) == K_pad / 64);
    cudaError_t err = rf_launch_int8_pack_operand(
        reinterpret_cast<const uint16_t*>(x_bf16.data_ptr()),
        reinterpret_cast<int8_t*>(q_i8.data_ptr()),
        reinterpret_cast<float*>(s_f32.data_ptr()),
        opt_mut_ptr<uint16_t>(diag_bf16),
        opt_const_ptr<uint8_t>(k_exact_mask),
        opt_const_ptr<uint8_t>(channel_mask),
        C, Rb, K, K_pad, row_offset, static_cast<int>(diag_mode),
        at::cuda::getCurrentCUDAStream().stream()
    );
    check_cuda_err(err, "rf_launch_int8_pack_operand");
}

void int8_trimul_gemm(
    const torch::Tensor& aq,
    const torch::Tensor& as,
    const torch::Tensor& bq,
    const torch::Tensor& bs,
    const torch::Tensor& a_bf16,
    const torch::Tensor& b_bf16,
    const torch::Tensor& a_diag,
    const torch::Tensor& b_diag,
    const torch::Tensor& k_exact_mask,
    const torch::Tensor& channel_mask,
    torch::Tensor& y_bf16,
    int64_t row_offset,
    int64_t col_offset,
    int64_t diag_mode
) {
    TORCH_CHECK(aq.is_cuda() && aq.is_contiguous() && aq.scalar_type() == torch::kInt8);
    TORCH_CHECK(bq.is_cuda() && bq.is_contiguous() && bq.scalar_type() == torch::kInt8);
    TORCH_CHECK(y_bf16.is_cuda() && y_bf16.is_contiguous() && y_bf16.scalar_type() == torch::kBFloat16);
    const int64_t C = a_bf16.size(0);
    const int64_t M = a_bf16.size(1);
    const int64_t N_out = b_bf16.size(1);
    const int64_t K = a_bf16.size(2);
    const int64_t K_pad = aq.size(2);
    TORCH_CHECK(K_pad % 64 == 0 && y_bf16.size(0) == C && y_bf16.size(1) == M && y_bf16.size(2) == N_out);
    cudaError_t err = rf_launch_int8_trimul_gemm(
        reinterpret_cast<const int8_t*>(aq.data_ptr()),
        reinterpret_cast<const float*>(as.data_ptr()),
        reinterpret_cast<const int8_t*>(bq.data_ptr()),
        reinterpret_cast<const float*>(bs.data_ptr()),
        reinterpret_cast<const uint16_t*>(a_bf16.data_ptr()),
        reinterpret_cast<const uint16_t*>(b_bf16.data_ptr()),
        opt_const_ptr<uint16_t>(a_diag),
        opt_const_ptr<uint16_t>(b_diag),
        opt_const_ptr<uint8_t>(k_exact_mask),
        opt_const_ptr<uint8_t>(channel_mask),
        reinterpret_cast<uint16_t*>(y_bf16.data_ptr()),
        C, M, N_out, K, K_pad, row_offset, col_offset, static_cast<int>(diag_mode),
        at::cuda::getCurrentCUDAStream().stream()
    );
    check_cuda_err(err, "rf_launch_int8_trimul_gemm");
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("nvfp4_pack_operand", &nvfp4_pack_operand, "Pack BF16 operand to NVFP4 + UE4M3 scales");
    m.def("nvfp4_trimul_gemm", &nvfp4_trimul_gemm, "Blackwell sm_120a NVFP4 DiagTile TriMul GEMM");
    m.def("int8_pack_operand", &int8_pack_operand, "Pack BF16 operand to 1x64 INT8");
    m.def("int8_trimul_gemm", &int8_trimul_gemm, "Blackwell sm_120a INT8 DiagTile TriMul GEMM");
}
"""


def _excise_operand(
    x_bf16: torch.Tensor,
    *,
    row_offset: int,
    diag_mode: int,
    k_exact_mask: torch.Tensor | None,
    channel_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Return ``(x_bulk_f32, diag_bf16_or_none)`` matching the device pack kernels."""
    c, rb, k = x_bf16.shape
    x_f = x_bf16.to(torch.bfloat16).float()
    diag_bf16: torch.Tensor | None = None
    if diag_mode != 0:
        diag_bf16 = torch.zeros((c, rb, 3), device=x_bf16.device, dtype=torch.bfloat16)
        rows = torch.arange(rb, device=x_bf16.device)
        g_rows = rows + int(row_offset)
        x_b = x_bf16.to(torch.bfloat16)
        for slot, d in enumerate((-1, 0, 1)):
            cols = g_rows + d
            valid = (cols >= 0) & (cols < k)
            if valid.any():
                rv = rows[valid]
                cv = cols[valid]
                diag_bf16[:, rv, slot] = x_b[:, rv, cv]
                x_f[:, rv, cv] = 0.0
    if k_exact_mask is not None and k_exact_mask.numel() > 0:
        hub = k_exact_mask.to(device=x_bf16.device).bool()
        x_f[:, :, hub] = 0.0
    if channel_mask is not None and channel_mask.numel() > 0:
        ch = channel_mask.to(device=x_bf16.device).bool()
        x_f[ch] = 0.0
    return x_f, diag_bf16


def compute_nvfp4_global_scale(
    x_bf16: torch.Tensor,
    *,
    row_offset: int = 0,
    diag_mode: int = 0,
    k_exact_mask: torch.Tensor | None = None,
    channel_mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute per-channel FP32 global scale ``g_c = amax_bulk / (6.0 * 448.0)`` so ``clip_count == 0``."""
    x_bulk, _ = _excise_operand(
        x_bf16, row_offset=row_offset, diag_mode=diag_mode, k_exact_mask=k_exact_mask, channel_mask=channel_mask
    )
    amax = x_bulk.abs().amax(dim=(1, 2))
    return ((amax / (E2M1_MAX * E4M3_MAX)) * (1.0 + 1e-5)).clamp_min(1e-30).to(torch.float32).contiguous()


def nvfp4_pack_operand_cpu_ref(
    x_bf16: torch.Tensor,
    *,
    g_scale: torch.Tensor | None = None,
    row_offset: int = 0,
    diag_mode: int = 0,
    k_exact_mask: torch.Tensor | None = None,
    channel_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, int]:
    """Exact CPU reference for ``nvfp4_pack_operand_kernel`` returning ``(q_u8, s_u8, g_scale, diag_bf16, clip_count)``."""
    c, rb, k = x_bf16.shape
    k_pad = round_up(k, TRIMUL_BK_NVFP4)
    x_bulk, diag_bf16 = _excise_operand(
        x_bf16, row_offset=row_offset, diag_mode=diag_mode, k_exact_mask=k_exact_mask, channel_mask=channel_mask
    )
    if g_scale is None:
        g_scale_f = ((x_bulk.abs().amax(dim=(1, 2)) / (E2M1_MAX * E4M3_MAX)) * (1.0 + 1e-5)).clamp_min(1e-30)
    else:
        g_scale_f = g_scale.to(device=x_bf16.device, dtype=torch.float32).clamp_min(1e-30)

    x_pad = torch.zeros((c, rb, k_pad), device=x_bf16.device, dtype=torch.float32)
    x_pad[:, :, :k] = x_bulk
    grp = x_pad.unflatten(-1, (k_pad // 16, 16))
    amax = grp.abs().amax(dim=-1)
    gc_exp = g_scale_f.view(c, 1, 1)
    s_ideal_raw = amax / (E2M1_MAX * gc_exp)
    clip_count = int((s_ideal_raw > E4M3_MAX).sum().item())
    s_ideal = s_ideal_raw.clamp(max=E4M3_MAX)
    s_fp8 = s_ideal.to(torch.float8_e4m3fn)
    s_f32 = s_fp8.float().clamp_min(E4M3_MIN_POS)
    zero_blk = amax <= 0.0
    s_clean = torch.where(zero_blk, torch.zeros_like(s_f32), s_f32).to(torch.float8_e4m3fn)
    s_eff = torch.where(zero_blk, torch.ones_like(s_f32), s_f32 * gc_exp)
    scaled = torch.where(zero_blk.unsqueeze(-1), torch.zeros_like(grp), grp / s_eff.unsqueeze(-1))
    q_u8 = pack_e2m1_nibbles(encode_e2m1_codes(scaled.reshape(c, rb, k_pad)))
    s_u8 = s_clean.view(torch.uint8).contiguous()
    return q_u8, s_u8, g_scale_f, diag_bf16, clip_count


def _apply_tile_overrides_and_epilogue(
    y_bulk: torch.Tensor,
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    *,
    a_diag: torch.Tensor | None,
    b_diag: torch.Tensor | None,
    row_offset: int,
    col_offset: int,
    diag_mode: int,
    k_exact_mask: torch.Tensor | None,
    channel_mask: torch.Tensor | None,
) -> tuple[torch.Tensor, dict[str, int]]:
    """Apply exact hub-k, diag-band epilogue, and BF16 diagonal-tile / exact-channel overrides."""
    c, m, k = a_bf16.shape
    n_out = b_bf16.shape[1]
    a_f = a_bf16.to(torch.bfloat16).float()
    b_f = b_bf16.to(torch.bfloat16).float()
    y = y_bulk.clone()

    if k_exact_mask is not None and k_exact_mask.numel() > 0:
        hub = k_exact_mask.to(device=a_bf16.device).bool()
        if hub.any():
            a_hub = a_f[:, :, hub].clone()
            b_hub = b_f[:, :, hub].clone()
            hub_ks = torch.nonzero(hub, as_tuple=False).squeeze(-1)
            if diag_mode != 0:
                gi = torch.arange(m, device=a_bf16.device) + int(row_offset)
                gj = torch.arange(n_out, device=a_bf16.device) + int(col_offset)
                a_hub = torch.where((gi[:, None] - hub_ks[None, :]).abs() <= 1, torch.zeros_like(a_hub), a_hub)
                b_hub = torch.where((gj[:, None] - hub_ks[None, :]).abs() <= 1, torch.zeros_like(b_hub), b_hub)
            y = y + torch.bmm(a_hub, b_hub.transpose(1, 2))

    if diag_mode != 0 and a_diag is not None and b_diag is not None:
        ad = a_diag.float()
        bd = b_diag.float()
        gi = torch.arange(m, device=a_bf16.device) + int(row_offset)
        gj = torch.arange(n_out, device=a_bf16.device) + int(col_offset)
        for slot, d in enumerate((-1, 0, 1)):
            ks = gi + d
            v = (ks >= 0) & (ks < k)
            if v.any():
                rv = torch.arange(m, device=a_bf16.device)[v]
                kv = ks[v]
                y[:, rv, :] += ad[:, rv, slot].unsqueeze(-1) * b_f[:, :, kv].transpose(1, 2)
        for slot, d in enumerate((-1, 0, 1)):
            ks = gj + d
            v = (ks >= 0) & (ks < k)
            if v.any():
                cv = torch.arange(n_out, device=a_bf16.device)[v]
                kv = ks[v]
                not_a_band = (gi[:, None] - kv[None, :]).abs() > 1
                contrib = a_f[:, :, kv] * bd[:, cv, slot].unsqueeze(1)
                y[:, :, cv] += torch.where(not_a_band.unsqueeze(0), contrib, torch.zeros_like(contrib))

    y_exact: torch.Tensor | None = None
    diag_tiles = 0
    num_tm = (m + TRIMUL_BM - 1) // TRIMUL_BM
    num_tn = (n_out + TRIMUL_BN - 1) // TRIMUL_BN
    if diag_mode != 0:
        for tm in range(num_tm):
            m0 = tm * TRIMUL_BM
            m1 = min(m0 + TRIMUL_BM, m)
            i0 = int(row_offset) + m0
            for tn in range(num_tn):
                n0 = tn * TRIMUL_BN
                n1 = min(n0 + TRIMUL_BN, n_out)
                j0 = int(col_offset) + n0
                if abs(i0 - j0) <= TRIMUL_BM:
                    diag_tiles += 1
                    if y_exact is None:
                        y_exact = torch.bmm(a_f, b_f.transpose(1, 2))
                    y[:, m0:m1, n0:n1] = y_exact[:, m0:m1, n0:n1]

    if channel_mask is not None and channel_mask.numel() > 0:
        ch = channel_mask.to(device=a_bf16.device).bool()
        if ch.any():
            if y_exact is None:
                y_exact = torch.bmm(a_f, b_f.transpose(1, 2))
            y[ch] = y_exact[ch]

    return y.to(torch.bfloat16), {"diag_tiles": diag_tiles, "total_tiles": num_tm * num_tn}


def nvfp4_trimul_cpu_ref(
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    *,
    row_offset: int = 0,
    col_offset: int = 0,
    diag_mode: int = 0,
    g_a: torch.Tensor | None = None,
    g_b: torch.Tensor | None = None,
    k_exact_mask: torch.Tensor | None = None,
    channel_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact pure-PyTorch reference matching ``nvfp4_pack_operand_kernel`` + ``nvfp4_trimul_gemm_kernel``."""
    c, m, k = a_bf16.shape
    n_out = b_bf16.shape[1]
    k_pad = round_up(k, TRIMUL_BK_NVFP4)
    aq, as_u8, ga_f, a_diag, clip_a = nvfp4_pack_operand_cpu_ref(
        a_bf16, g_scale=g_a, row_offset=row_offset, diag_mode=diag_mode,
        k_exact_mask=k_exact_mask, channel_mask=channel_mask,
    )
    bq, bs_u8, gb_f, b_diag, clip_b = nvfp4_pack_operand_cpu_ref(
        b_bf16, g_scale=g_b, row_offset=col_offset, diag_mode=diag_mode,
        k_exact_mask=k_exact_mask, channel_mask=channel_mask,
    )
    a_deq = (
        unpack_e2m1_nibbles(aq).unflatten(-1, (k_pad // 16, 16))
        * (as_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1) * ga_f.view(c, 1, 1, 1))
    ).reshape(c, m, k_pad)
    b_deq = (
        unpack_e2m1_nibbles(bq).unflatten(-1, (k_pad // 16, 16))
        * (bs_u8.view(torch.float8_e4m3fn).float().unsqueeze(-1) * gb_f.view(c, 1, 1, 1))
    ).reshape(c, n_out, k_pad)
    y_bulk = torch.bmm(a_deq, b_deq.transpose(1, 2))
    y_bf16, tile_meta = _apply_tile_overrides_and_epilogue(
        y_bulk, a_bf16, b_bf16, a_diag=a_diag, b_diag=b_diag,
        row_offset=row_offset, col_offset=col_offset, diag_mode=diag_mode,
        k_exact_mask=k_exact_mask, channel_mask=channel_mask,
    )
    return y_bf16, {"clip_count_a": clip_a, "clip_count_b": clip_b, **tile_meta}


def int8_trimul_cpu_ref(
    a_bf16: torch.Tensor,
    b_bf16: torch.Tensor,
    *,
    row_offset: int = 0,
    col_offset: int = 0,
    diag_mode: int = 0,
    k_exact_mask: torch.Tensor | None = None,
    channel_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Exact pure-PyTorch reference matching ``int8_pack_operand_kernel`` + ``int8_trimul_gemm_kernel``."""
    c, _m, k = a_bf16.shape
    k_pad = round_up(k, TRIMUL_BK_INT8)

    def _pack_i8(x: torch.Tensor, r_off: int) -> tuple[torch.Tensor, torch.Tensor | None]:
        xb, diag_b = _excise_operand(
            x, row_offset=r_off, diag_mode=diag_mode, k_exact_mask=k_exact_mask, channel_mask=channel_mask
        )
        xp = torch.zeros((c, x.shape[1], k_pad), device=x.device, dtype=torch.float32)
        xp[:, :, :k] = xb
        grp = xp.unflatten(-1, (k_pad // 64, 64))
        amax = grp.abs().amax(dim=-1, keepdim=True)
        sc = amax / 127.0
        q = torch.where(amax > 0.0, torch.round(grp / sc.clamp_min(1e-30)).clamp(-127.0, 127.0), torch.zeros_like(grp))
        return (q * sc).reshape(c, x.shape[1], k_pad), diag_b

    a_deq, a_diag = _pack_i8(a_bf16, row_offset)
    b_deq, b_diag = _pack_i8(b_bf16, col_offset)
    y_bulk = torch.bmm(a_deq, b_deq.transpose(1, 2))
    y_bf16, tile_meta = _apply_tile_overrides_and_epilogue(
        y_bulk, a_bf16, b_bf16, a_diag=a_diag, b_diag=b_diag,
        row_offset=row_offset, col_offset=col_offset, diag_mode=diag_mode,
        k_exact_mask=k_exact_mask, channel_mask=channel_mask,
    )
    return y_bf16, tile_meta


def check_trimul_cuda_syntax(
    *,
    cu_source: str | None = None,
    cpp_source: str | None = None,
) -> dict[str, Any]:
    """Run host C++20 ``-fsyntax-only`` checks on both ``.cu`` and ``.cpp`` sources."""
    cu = TRIMUL_SM120A_CU if cu_source is None else cu_source
    cpp = TRIMUL_SM120A_CPP if cpp_source is None else cpp_source
    cu_res = check_cuda_source_syntax(
        cu,
        required_tokens=(
            "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3",
            "cvt.rn.satfinite.e2m1x2.f32",
            "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32",
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32",
            "nvfp4_pack_operand_kernel",
            "nvfp4_trimul_gemm_kernel",
            "int8_pack_operand_kernel",
            "int8_trimul_gemm_kernel",
        ),
        filename="gate75_diagtile_trimul.cu",
    )
    cpp_res = check_cuda_source_syntax(
        cpp,
        required_tokens=(
            "#include <torch/extension.h>",
            "nvfp4_pack_operand",
            "nvfp4_trimul_gemm",
            "int8_pack_operand",
            "int8_trimul_gemm",
        ),
        filename="gate75_diagtile_trimul.cpp",
    )
    cu_ok = bool(cu_res["structural_ok"] and cu_res["compiler_ok"] and not cu_res["compiler_warnings"])
    cpp_ok = bool(cpp_res["structural_ok"] and cpp_res["compiler_ok"] and not cpp_res["compiler_warnings"])
    return {
        "ok": cu_ok and cpp_ok,
        "cu": cu_res,
        "cpp": cpp_res,
        "smem": compute_trimul_smem_bytes(),
    }


def compile_trimul_sm120a_extension(
    *,
    arch: str = DEFAULT_ARCH,
    cache_dir: Path | str | None = None,
    force_rebuild: bool = False,
) -> tuple[Any, dict[str, Any]]:
    """Compile and load the two-file ``sm_120a`` DiagTile TriMul extension."""
    return compile_sm120a_cuda_extension(
        "rf_gate75_diagtile_trimul_sm120a",
        TRIMUL_SM120A_CU,
        cpp_source=TRIMUL_SM120A_CPP,
        arch=arch,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
    )
