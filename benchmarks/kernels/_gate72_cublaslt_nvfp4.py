"""Gate 72 Stage 0b helper: cuBLASLt 12.9 batched/cached/4-stream NVFP4 and PyTorch _scaled_mm dispatchers.

Standalone benchmark module outside ``src/``. Provides:
  1. Exact ``128x4`` NVFP4 block-scale swizzle / unswizzle (matching cuBLASLt ``VEC16_UE4M3`` and
     ``torch._scaled_mm``) plus E2M1 nibble pack / unpack CPU references.
  2. Self-contained C++20 cuBLASLt 12.9 extension (with direct ``g++`` fallback when ``ninja`` is absent,
     plus Mac-side mock-header ``-fsyntax-only`` check) implementing:
       - ``batched`` (``CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = C`` + ``STRIDED_BATCH_OFFSET``)
       - ``cached_loop`` (single C++ loop over ``c = 0..C-1`` reusing one cached ``cublasLtMatmulAlgo_t``)
       - ``4stream`` (4 non-blocking CUDA streams with isolated descriptors/workspaces and event fork/join)
  3. Mandatory non-uniform ``256^3`` scale verification and per-batch distinct-scale verification before
     any kernel is timed.
  4. Native ``torch._scaled_mm`` loop and CUDA-graphed channel dispatchers.
"""

from __future__ import annotations

import importlib.util
import math
import os
import re
import shutil
import subprocess
import sysconfig
import tempfile
from pathlib import Path
from typing import Any

import torch

from benchmarks.accuracy.gate71_blackwell_nvfp4_co_design import (
    _detect_cuda_header_symbols,
    _torch_cuda_paths,
)

E2M1_MAX = 6.0
E4M3_MAX = 448.0
E4M3_MIN_POS = 2.0**-9
NVFP4_GROUP_SIZE = 16

E2M1_MAG_LUT = (0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0)


def round_up(x: int, align: int) -> int:
    return ((int(x) + int(align) - 1) // int(align)) * int(align)


def nvfp4_scale_shape(rows: int, k: int) -> tuple[int, int]:
    """Return padded 2D ``(rows_pad, k_blk_pad)`` shape for cuBLASLt 128x4 NVFP4 block scales."""
    if k % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"k={k} must be divisible by {NVFP4_GROUP_SIZE}")
    return round_up(rows, 128), round_up(k // NVFP4_GROUP_SIZE, 4)


def swizzle_nvfp4_scales(scales_2d: torch.Tensor) -> torch.Tensor:
    """Swizzle logical ``[..., rows, k_blk]`` scales into cuBLASLt 128x4 blocked layout.

    Returns shape ``[..., round_up(rows, 128), round_up(k_blk, 4)]`` whose contiguous byte order
    matches ``torch._vendor.quack.mx_utils.to_blocked`` / cuBLASLt ``VEC16_UE4M3``:
    ``(r // 128, kb // 4, r % 32, (r % 128) // 32, kb % 4)``.
    """
    if scales_2d.ndim < 2:
        raise ValueError(f"expected >= 2D scales tensor, got {tuple(scales_2d.shape)}")
    lead = scales_2d.shape[:-2]
    rows, cols = int(scales_2d.shape[-2]), int(scales_2d.shape[-1])
    n_rb = (rows + 127) // 128
    n_cb = (cols + 3) // 4
    r_pad = n_rb * 128
    c_pad = n_cb * 4

    flat = scales_2d.reshape(-1, rows, cols)
    batch = flat.shape[0]
    if rows != r_pad or cols != c_pad:
        padded = torch.zeros((batch, r_pad, c_pad), device=scales_2d.device, dtype=scales_2d.dtype)
        padded[:, :rows, :cols] = flat
    else:
        padded = flat

    # [B, n_rb, 4, 32, n_cb, 4] -> [B, n_rb, n_cb, 32, 4, 4] -> contiguous [B, r_pad, c_pad]
    tiles = padded.view(batch, n_rb, 4, 32, n_cb, 4).permute(0, 1, 4, 3, 2, 5).contiguous()
    return tiles.view(*lead, r_pad, c_pad)


def unswizzle_nvfp4_scales(swizzled: torch.Tensor, rows: int, cols: int) -> torch.Tensor:
    """Exact inverse of :func:`swizzle_nvfp4_scales` returning ``[..., rows, cols]``."""
    if swizzled.ndim < 2:
        raise ValueError(f"expected >= 2D swizzled tensor, got {tuple(swizzled.shape)}")
    lead = swizzled.shape[:-2]
    r_pad, c_pad = int(swizzled.shape[-2]), int(swizzled.shape[-1])
    n_rb = r_pad // 128
    n_cb = c_pad // 4
    if r_pad != n_rb * 128 or c_pad != n_cb * 4 or r_pad < rows or c_pad < cols:
        raise ValueError(f"incompatible swizzled shape {tuple(swizzled.shape)} for ({rows}, {cols})")

    flat = swizzled.reshape(-1, n_rb, n_cb, 32, 4, 4)
    restored = flat.permute(0, 1, 4, 3, 2, 5).contiguous().view(-1, r_pad, c_pad)
    return restored[:, :rows, :cols].contiguous().view(*lead, rows, cols)


def encode_e2m1_codes(x: torch.Tensor) -> torch.Tensor:
    """Round float tensor ``x`` to 4-bit E2M1 codes (uint8 in 0..15, bit 3 = sign, round-to-nearest-even)."""
    xf = x.float()
    ax = xf.abs()
    # Midpoints (ties-to-even: 0.25->0, 0.75->1.0, 1.25->1.0, 1.75->2.0, 2.5->2.0, 3.5->4.0, 5.0->4.0).
    code = torch.where(ax > 5.0, 7, 6)
    code = torch.where(ax < 3.5, 5, code)
    code = torch.where(ax <= 2.5, 4, code)
    code = torch.where(ax < 1.75, 3, code)
    code = torch.where(ax <= 1.25, 2, code)
    code = torch.where(ax < 0.75, 1, code)
    code = torch.where(ax <= 0.25, 0, code)
    sign = torch.where(xf < 0.0, 8, 0)
    return (code | sign).to(torch.uint8)


def pack_e2m1_nibbles(codes: torch.Tensor) -> torch.Tensor:
    """Pack uint8 E2M1 codes ``[..., K]`` into ``[..., K // 2]`` uint8 (even -> low nibble, odd -> high)."""
    if codes.shape[-1] % 2 != 0:
        raise ValueError(f"last dim {codes.shape[-1]} must be even to pack E2M1 nibbles")
    c = codes.to(torch.uint8) & 0x0F
    lo = c[..., 0::2]
    hi = c[..., 1::2]
    return (lo | (hi << 4)).contiguous()


def unpack_e2m1_nibbles(packed: torch.Tensor) -> torch.Tensor:
    """Decode packed ``[..., K // 2]`` uint8 E2M1 nibbles into float32 ``[..., K]``."""
    lut = torch.tensor(
        [
            0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0,
            -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0,
        ],
        device=packed.device,
        dtype=torch.float32,
    )
    p = packed.to(torch.uint8)
    lo = (p & 0x0F).to(torch.long)
    hi = ((p >> 4) & 0x0F).to(torch.long)
    out = torch.stack((lut[lo], lut[hi]), dim=-1)
    return out.reshape(*packed.shape[:-1], packed.shape[-1] * 2)


def quantize_nvfp4_to_packed_torch(
    x: torch.Tensor,
    g_scale: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize ``[..., M, K]`` (``K % 16 == 0``) to packed NVFP4 ``(q_u8, scales_swizzled_u8, g_scale_f32)``."""
    if x.ndim < 2 or x.shape[-1] % NVFP4_GROUP_SIZE != 0:
        raise ValueError(f"expected [..., M, K] with K % 16 == 0, got {tuple(x.shape)}")
    xf = x.float()
    lead = xf.shape[:-2]
    m, k = int(xf.shape[-2]), int(xf.shape[-1])
    if g_scale is None:
        g_amax = xf.abs().amax(dim=(-2, -1))
        g_scale = (g_amax / (E2M1_MAX * E4M3_MAX)).clamp_min(1e-30)
    else:
        g_scale = g_scale.to(device=xf.device, dtype=torch.float32).clamp_min(1e-30)

    grp = xf.unflatten(-1, (k // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE))
    amax = grp.abs().amax(dim=-1)  # [..., M, K//16]
    gs_exp = g_scale.view(*lead, 1, 1)
    s_ideal = (amax / (E2M1_MAX * gs_exp)).clamp(max=E4M3_MAX)
    s_fp8 = s_ideal.to(torch.float8_e4m3fn)
    s_f32 = s_fp8.float().clamp_min(E4M3_MIN_POS)
    # Zero blocks keep scale byte 0x00 (value 0.0) so cuBLASLt produces exact 0.0.
    zero_blk = amax <= 0.0
    s_fp8_clean = torch.where(zero_blk, torch.zeros_like(s_f32), s_f32).to(torch.float8_e4m3fn)
    s_eff = torch.where(zero_blk, torch.ones_like(s_f32), s_f32 * gs_exp)
    scaled = torch.where(zero_blk.unsqueeze(-1), torch.zeros_like(grp), grp / s_eff.unsqueeze(-1))
    codes = encode_e2m1_codes(scaled.reshape(*lead, m, k))
    packed = pack_e2m1_nibbles(codes)
    swizzled = swizzle_nvfp4_scales(s_fp8_clean.view(torch.uint8))
    return packed, swizzled, g_scale


def dequantize_nvfp4_packed_torch(
    packed: torch.Tensor,
    swizzled_scales_u8: torch.Tensor,
    g_scale: torch.Tensor,
    rows: int,
    k: int,
) -> torch.Tensor:
    """Exact float32 dequantization of packed NVFP4 + swizzled UE4M3 scales + FP32 global scale."""
    vals = unpack_e2m1_nibbles(packed)
    s_u8 = unswizzle_nvfp4_scales(swizzled_scales_u8, rows, k // NVFP4_GROUP_SIZE)
    s_f32 = s_u8.view(torch.float8_e4m3fn).float()
    lead = vals.shape[:-2]
    gs_exp = g_scale.to(device=vals.device, dtype=torch.float32).view(*lead, 1, 1, 1)
    out = vals.unflatten(-1, (k // NVFP4_GROUP_SIZE, NVFP4_GROUP_SIZE)) * (s_f32.unsqueeze(-1) * gs_exp)
    return out.reshape(*lead, rows, k)


# ------------------------------------------------------------------ C++20 cuBLASLt Batched / Cached / 4-Stream Ext

CUBLASLT_G72_CPP_SRC = r"""
#include <ATen/cuda/CUDAContext.h>
#include <cublasLt.h>
#include <cuda_runtime_api.h>

#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <vector>

namespace {

#ifndef RF_HAS_CUDA_R_4F_E2M1
#ifdef CUDA_R_4F_E2M1
#define RF_HAS_CUDA_R_4F_E2M1 1
#else
#define RF_HAS_CUDA_R_4F_E2M1 0
#endif
#endif

#ifndef RF_HAS_VEC16_UE4M3
#ifdef CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3
#define RF_HAS_VEC16_UE4M3 1
#else
#define RF_HAS_VEC16_UE4M3 0
#endif
#endif

std::string status_str(cublasStatus_t st) {
    switch (st) {
        case CUBLAS_STATUS_SUCCESS: return "CUBLAS_STATUS_SUCCESS";
        case CUBLAS_STATUS_NOT_INITIALIZED: return "CUBLAS_STATUS_NOT_INITIALIZED";
        case CUBLAS_STATUS_ALLOC_FAILED: return "CUBLAS_STATUS_ALLOC_FAILED";
        case CUBLAS_STATUS_INVALID_VALUE: return "CUBLAS_STATUS_INVALID_VALUE";
        case CUBLAS_STATUS_ARCH_MISMATCH: return "CUBLAS_STATUS_ARCH_MISMATCH";
        case CUBLAS_STATUS_MAPPING_ERROR: return "CUBLAS_STATUS_MAPPING_ERROR";
        case CUBLAS_STATUS_EXECUTION_FAILED: return "CUBLAS_STATUS_EXECUTION_FAILED";
        case CUBLAS_STATUS_INTERNAL_ERROR: return "CUBLAS_STATUS_INTERNAL_ERROR";
        case CUBLAS_STATUS_NOT_SUPPORTED: return "CUBLAS_STATUS_NOT_SUPPORTED";
        default: return "CUBLAS_STATUS_" + std::to_string(static_cast<int>(st));
    }
}

void check_lt(cublasStatus_t st, const char* what) {
    if (st != CUBLAS_STATUS_SUCCESS) {
        throw std::runtime_error(std::string(what) + " failed: " + status_str(st));
    }
}

void check_cuda(cudaError_t err, const char* what) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(what) + " failed: cudaError=" + std::to_string(static_cast<int>(err)));
    }
}

struct Gate72Plan {
    cublasLtHandle_t handle = nullptr;
    cublasLtMatrixLayout_t a_desc = nullptr;
    cublasLtMatrixLayout_t b_desc = nullptr;
    cublasLtMatrixLayout_t d_desc = nullptr;
    cublasLtMatmulAlgo_t algo{};
    std::vector<cublasLtMatmulDesc_t> op_descs;
    std::vector<cudaStream_t> streams;
    std::vector<cudaEvent_t> done_events;
    cudaEvent_t start_event = nullptr;
    int64_t m = 0;
    int64_t n = 0;
    int64_t k = 0;
    int64_t batch_count = 1;
    int64_t num_streams = 1;
    size_t ws_per_stream = 0;
    bool is_batched = false;
    bool valid = false;

    ~Gate72Plan() {
        for (auto ev : done_events) {
            if (ev) cudaEventDestroy(ev);
        }
        if (start_event) cudaEventDestroy(start_event);
        for (auto s : streams) {
            if (s) cudaStreamDestroy(s);
        }
        for (auto d : op_descs) {
            if (d) cublasLtMatmulDescDestroy(d);
        }
        if (d_desc) cublasLtMatrixLayoutDestroy(d_desc);
        if (b_desc) cublasLtMatrixLayoutDestroy(b_desc);
        if (a_desc) cublasLtMatrixLayoutDestroy(a_desc);
        if (handle) cublasLtDestroy(handle);
    }
};

std::unordered_map<int64_t, std::unique_ptr<Gate72Plan>> g_plans;
int64_t g_next_id = 1;

py::dict probe_capabilities() {
    py::dict out;
    out["cublaslt_version"] = static_cast<int64_t>(cublasLtGetVersion());
    out["cudart_version"] = static_cast<int64_t>(CUDART_VERSION);
    out["has_cuda_r_4f_e2m1"] = static_cast<bool>(RF_HAS_CUDA_R_4F_E2M1);
    out["has_vec16_ue4m3"] = static_cast<bool>(RF_HAS_VEC16_UE4M3);
    return out;
}

cublasLtMatmulDesc_t make_nvfp4_op_desc(const void* a_scale_ptr, const void* b_scale_ptr) {
#if RF_HAS_CUDA_R_4F_E2M1 && RF_HAS_VEC16_UE4M3
    cublasLtMatmulDesc_t desc = nullptr;
    check_lt(cublasLtMatmulDescCreate(&desc, CUBLAS_COMPUTE_32F, CUDA_R_32F), "create op_desc");
    cublasOperation_t transa = CUBLAS_OP_T;
    cublasOperation_t transb = CUBLAS_OP_N;
    check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSA, &transa, sizeof(transa)), "set TRANSA");
    check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_TRANSB, &transb, sizeof(transb)), "set TRANSB");
    cublasLtMatmulMatrixScale_t smode = CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3;
    check_lt(
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_MODE, &smode, sizeof(smode)),
        "set A_SCALE_MODE"
    );
    check_lt(
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_MODE, &smode, sizeof(smode)),
        "set B_SCALE_MODE"
    );
    check_lt(
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_scale_ptr, sizeof(a_scale_ptr)),
        "set A_SCALE_POINTER"
    );
    check_lt(
        cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_scale_ptr, sizeof(b_scale_ptr)),
        "set B_SCALE_POINTER"
    );
    return desc;
#else
    (void)a_scale_ptr;
    (void)b_scale_ptr;
    throw std::runtime_error("NVFP4 (CUDA_R_4F_E2M1 + VEC16_UE4M3) not present in CUDA headers");
#endif
}

void select_heuristic(Gate72Plan* plan, size_t ws_bytes) {
    cublasLtMatmulPreference_t pref = nullptr;
    check_lt(cublasLtMatmulPreferenceCreate(&pref), "create pref");
    cublasStatus_t pref_st = cublasLtMatmulPreferenceSetAttribute(
        pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &ws_bytes, sizeof(ws_bytes)
    );
    if (pref_st != CUBLAS_STATUS_SUCCESS) {
        cublasLtMatmulPreferenceDestroy(pref);
        check_lt(pref_st, "set workspace pref");
    }
    constexpr int kMaxAlgos = 8;
    cublasLtMatmulHeuristicResult_t results[kMaxAlgos];
    int returned = 0;
    cublasStatus_t heur_st = cublasLtMatmulAlgoGetHeuristic(
        plan->handle,
        plan->op_descs[0],
        plan->a_desc,
        plan->b_desc,
        plan->d_desc,
        plan->d_desc,
        pref,
        kMaxAlgos,
        results,
        &returned
    );
    cublasLtMatmulPreferenceDestroy(pref);
    check_lt(heur_st, "cublasLtMatmulAlgoGetHeuristic");
    for (int i = 0; i < returned; ++i) {
        if (results[i].state == CUBLAS_STATUS_SUCCESS) {
            plan->algo = results[i].algo;
            plan->valid = true;
            return;
        }
    }
    throw std::runtime_error("cublasLtMatmulAlgoGetHeuristic returned 0 usable NVFP4 algorithms");
}

int64_t create_batched_plan(
    int64_t batch_count,
    int64_t m,
    int64_t n,
    int64_t k,
    const std::string& out_dtype,
    int64_t stride_lt_a,
    int64_t stride_lt_b,
    int64_t stride_d,
    const torch::Tensor& scale_lt_a,
    const torch::Tensor& scale_lt_b,
    int64_t workspace_bytes
) {
#if RF_HAS_CUDA_R_4F_E2M1 && RF_HAS_VEC16_UE4M3
    TORCH_CHECK(scale_lt_a.is_cuda() && scale_lt_b.is_cuda(), "scales must be CUDA");
    cudaDataType_t d_type = (out_dtype == "fp32") ? CUDA_R_32F : CUDA_R_16BF;
    auto plan = std::make_unique<Gate72Plan>();
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->batch_count = batch_count;
    plan->num_streams = 1;
    plan->ws_per_stream = static_cast<size_t>(workspace_bytes);
    plan->is_batched = true;

    check_lt(cublasLtCreate(&plan->handle), "cublasLtCreate");
    plan->op_descs.push_back(make_nvfp4_op_desc(scale_lt_a.data_ptr(), scale_lt_b.data_ptr()));

    check_lt(cublasLtMatrixLayoutCreate(&plan->a_desc, CUDA_R_4F_E2M1, k, n, k), "create A layout");
    check_lt(cublasLtMatrixLayoutCreate(&plan->b_desc, CUDA_R_4F_E2M1, k, m, k), "create B layout");
    check_lt(cublasLtMatrixLayoutCreate(&plan->d_desc, d_type, n, m, n), "create D layout");

    int32_t bc = static_cast<int32_t>(batch_count);
    check_lt(cublasLtMatrixLayoutSetAttribute(plan->a_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)), "A batch");
    check_lt(cublasLtMatrixLayoutSetAttribute(plan->b_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)), "B batch");
    check_lt(cublasLtMatrixLayoutSetAttribute(plan->d_desc, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &bc, sizeof(bc)), "D batch");

    check_lt(
        cublasLtMatrixLayoutSetAttribute(plan->a_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_lt_a, sizeof(stride_lt_a)),
        "A stride"
    );
    check_lt(
        cublasLtMatrixLayoutSetAttribute(plan->b_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_lt_b, sizeof(stride_lt_b)),
        "B stride"
    );
    check_lt(
        cublasLtMatrixLayoutSetAttribute(plan->d_desc, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &stride_d, sizeof(stride_d)),
        "D stride"
    );

    select_heuristic(plan.get(), static_cast<size_t>(workspace_bytes));
    int64_t pid = g_next_id++;
    g_plans.emplace(pid, std::move(plan));
    return pid;
#else
    (void)batch_count; (void)m; (void)n; (void)k; (void)out_dtype;
    (void)stride_lt_a; (void)stride_lt_b; (void)stride_d;
    (void)scale_lt_a; (void)scale_lt_b; (void)workspace_bytes;
    throw std::runtime_error("NVFP4 not present in CUDA headers");
#endif
}

void run_batched_plan(
    int64_t plan_id,
    const torch::Tensor& lt_a,
    const torch::Tensor& lt_b,
    const torch::Tensor& scale_lt_a,
    const torch::Tensor& scale_lt_b,
    torch::Tensor& d_out,
    torch::Tensor& workspace
) {
    auto it = g_plans.find(plan_id);
    TORCH_CHECK(it != g_plans.end() && it->second && it->second->valid && it->second->is_batched, "invalid batched plan");
    Gate72Plan& plan = *(it->second);
    const void* a_sp = scale_lt_a.data_ptr();
    const void* b_sp = scale_lt_b.data_ptr();
    check_lt(cublasLtMatmulDescSetAttribute(plan.op_descs[0], CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof(a_sp)), "upd A_SP");
    check_lt(cublasLtMatmulDescSetAttribute(plan.op_descs[0], CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof(b_sp)), "upd B_SP");
    const float alpha = 1.0f;
    const float beta = 0.0f;
    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    check_lt(
        cublasLtMatmul(
            plan.handle,
            plan.op_descs[0],
            &alpha,
            lt_a.data_ptr(),
            plan.a_desc,
            lt_b.data_ptr(),
            plan.b_desc,
            &beta,
            d_out.data_ptr(),
            plan.d_desc,
            d_out.data_ptr(),
            plan.d_desc,
            &plan.algo,
            workspace.data_ptr(),
            static_cast<size_t>(workspace.nbytes()),
            stream
        ),
        "cublasLtMatmul(batched)"
    );
}

int64_t create_channel_plan(
    int64_t m,
    int64_t n,
    int64_t k,
    const std::string& out_dtype,
    int64_t num_streams,
    const torch::Tensor& scale_lt_a0,
    const torch::Tensor& scale_lt_b0,
    int64_t workspace_bytes_per_stream
) {
#if RF_HAS_CUDA_R_4F_E2M1 && RF_HAS_VEC16_UE4M3
    TORCH_CHECK(num_streams >= 1 && num_streams <= 8, "num_streams must be in [1, 8]");
    cudaDataType_t d_type = (out_dtype == "fp32") ? CUDA_R_32F : CUDA_R_16BF;
    auto plan = std::make_unique<Gate72Plan>();
    plan->m = m;
    plan->n = n;
    plan->k = k;
    plan->num_streams = num_streams;
    plan->ws_per_stream = static_cast<size_t>(workspace_bytes_per_stream);
    plan->is_batched = false;

    check_lt(cublasLtCreate(&plan->handle), "cublasLtCreate");
    check_lt(cublasLtMatrixLayoutCreate(&plan->a_desc, CUDA_R_4F_E2M1, k, n, k), "create A layout");
    check_lt(cublasLtMatrixLayoutCreate(&plan->b_desc, CUDA_R_4F_E2M1, k, m, k), "create B layout");
    check_lt(cublasLtMatrixLayoutCreate(&plan->d_desc, d_type, n, m, n), "create D layout");

    for (int64_t s = 0; s < num_streams; ++s) {
        plan->op_descs.push_back(make_nvfp4_op_desc(scale_lt_a0.data_ptr(), scale_lt_b0.data_ptr()));
    }
    select_heuristic(plan.get(), static_cast<size_t>(workspace_bytes_per_stream));

    if (num_streams > 1) {
        check_cuda(cudaEventCreateWithFlags(&plan->start_event, cudaEventDisableTiming), "create start_event");
        plan->streams.resize(static_cast<size_t>(num_streams), nullptr);
        plan->done_events.resize(static_cast<size_t>(num_streams), nullptr);
        for (int64_t s = 0; s < num_streams; ++s) {
            check_cuda(cudaStreamCreateWithFlags(&plan->streams[static_cast<size_t>(s)], cudaStreamNonBlocking), "create stream");
            check_cuda(cudaEventCreateWithFlags(&plan->done_events[static_cast<size_t>(s)], cudaEventDisableTiming), "create done_event");
        }
    }

    int64_t pid = g_next_id++;
    g_plans.emplace(pid, std::move(plan));
    return pid;
#else
    (void)m; (void)n; (void)k; (void)out_dtype; (void)num_streams;
    (void)scale_lt_a0; (void)scale_lt_b0; (void)workspace_bytes_per_stream;
    throw std::runtime_error("NVFP4 not present in CUDA headers");
#endif
}

void run_channel_loop(
    int64_t plan_id,
    int64_t channels,
    const torch::Tensor& lt_a,
    const torch::Tensor& lt_b,
    const torch::Tensor& scale_lt_a,
    const torch::Tensor& scale_lt_b,
    torch::Tensor& d_out,
    torch::Tensor& workspace,
    int64_t a_chan_bytes,
    int64_t b_chan_bytes,
    int64_t sa_chan_bytes,
    int64_t sb_chan_bytes,
    int64_t d_chan_bytes
) {
    auto it = g_plans.find(plan_id);
    TORCH_CHECK(it != g_plans.end() && it->second && it->second->valid && !it->second->is_batched, "invalid channel plan");
    Gate72Plan& plan = *(it->second);
    const size_t need_ws = plan.ws_per_stream * static_cast<size_t>(plan.num_streams);
    TORCH_CHECK(static_cast<size_t>(workspace.nbytes()) >= need_ws, "workspace too small for num_streams");

    const uint8_t* a_base = static_cast<const uint8_t*>(lt_a.data_ptr());
    const uint8_t* b_base = static_cast<const uint8_t*>(lt_b.data_ptr());
    const uint8_t* sa_base = static_cast<const uint8_t*>(scale_lt_a.data_ptr());
    const uint8_t* sb_base = static_cast<const uint8_t*>(scale_lt_b.data_ptr());
    uint8_t* d_base = static_cast<uint8_t*>(d_out.data_ptr());
    uint8_t* ws_base = static_cast<uint8_t*>(workspace.data_ptr());

    const float alpha = 1.0f;
    const float beta = 0.0f;
    cudaStream_t caller_stream = at::cuda::getCurrentCUDAStream();

    if (plan.num_streams == 1) {
        cublasLtMatmulDesc_t desc = plan.op_descs[0];
        for (int64_t c = 0; c < channels; ++c) {
            const void* a_sp = sa_base + c * sa_chan_bytes;
            const void* b_sp = sb_base + c * sb_chan_bytes;
            check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof(a_sp)), "loop A_SP");
            check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof(b_sp)), "loop B_SP");
            check_lt(
                cublasLtMatmul(
                    plan.handle,
                    desc,
                    &alpha,
                    a_base + c * a_chan_bytes,
                    plan.a_desc,
                    b_base + c * b_chan_bytes,
                    plan.b_desc,
                    &beta,
                    d_base + c * d_chan_bytes,
                    plan.d_desc,
                    d_base + c * d_chan_bytes,
                    plan.d_desc,
                    &plan.algo,
                    ws_base,
                    plan.ws_per_stream,
                    caller_stream
                ),
                "cublasLtMatmul(loop)"
            );
        }
        return;
    }

    check_cuda(cudaEventRecord(plan.start_event, caller_stream), "record start_event");
    for (int64_t s = 0; s < plan.num_streams; ++s) {
        check_cuda(cudaStreamWaitEvent(plan.streams[static_cast<size_t>(s)], plan.start_event, 0), "wait start_event");
    }
    for (int64_t c = 0; c < channels; ++c) {
        size_t s = static_cast<size_t>(c % plan.num_streams);
        cublasLtMatmulDesc_t desc = plan.op_descs[s];
        const void* a_sp = sa_base + c * sa_chan_bytes;
        const void* b_sp = sb_base + c * sb_chan_bytes;
        check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER, &a_sp, sizeof(a_sp)), "4s A_SP");
        check_lt(cublasLtMatmulDescSetAttribute(desc, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER, &b_sp, sizeof(b_sp)), "4s B_SP");
        check_lt(
            cublasLtMatmul(
                plan.handle,
                desc,
                &alpha,
                a_base + c * a_chan_bytes,
                plan.a_desc,
                b_base + c * b_chan_bytes,
                plan.b_desc,
                &beta,
                d_base + c * d_chan_bytes,
                plan.d_desc,
                d_base + c * d_chan_bytes,
                plan.d_desc,
                &plan.algo,
                ws_base + s * plan.ws_per_stream,
                plan.ws_per_stream,
                plan.streams[s]
            ),
            "cublasLtMatmul(4stream)"
        );
    }
    for (int64_t s = 0; s < plan.num_streams; ++s) {
        check_cuda(cudaEventRecord(plan.done_events[static_cast<size_t>(s)], plan.streams[static_cast<size_t>(s)]), "record done");
        check_cuda(cudaStreamWaitEvent(caller_stream, plan.done_events[static_cast<size_t>(s)], 0), "join done");
    }
}

void destroy_plan(int64_t plan_id) {
    g_plans.erase(plan_id);
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_capabilities", &probe_capabilities, "Report cuBLASLt version and NVFP4 flags");
    m.def("create_batched_plan", &create_batched_plan, "Create batched cuBLASLt NVFP4 plan");
    m.def("run_batched_plan", &run_batched_plan, "Run batched cuBLASLt NVFP4 plan");
    m.def("create_channel_plan", &create_channel_plan, "Create cached 1-stream or multi-stream channel plan");
    m.def("run_channel_loop", &run_channel_loop, "Run cached C-channel cuBLASLt NVFP4 loop");
    m.def("destroy_plan", &destroy_plan, "Destroy cached cuBLASLt plan");
}
"""


def check_gate72_cpp_syntax() -> dict[str, Any]:
    """Verify ``CUBLASLT_G72_CPP_SRC`` structure and run host C++20 ``-fsyntax-only`` check with mock headers."""
    src = CUBLASLT_G72_CPP_SRC
    required_tokens = (
        "CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT",
        "CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET",
        "CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3",
        "cudaStreamCreateWithFlags",
        "cudaStreamWaitEvent",
        "create_batched_plan",
        "create_channel_plan",
        "run_channel_loop",
        "PYBIND11_MODULE",
    )
    missing = [tok for tok in required_tokens if tok not in src]
    balanced_braces = src.count("{") == src.count("}")
    balanced_parens = src.count("(") == src.count(")")
    balanced_brackets = src.count("[") == src.count("]")
    if_count = len(re.findall(r"^\s*#(?:if|ifdef|ifndef)\b", src, flags=re.MULTILINE))
    endif_count = len(re.findall(r"^\s*#endif\b", src, flags=re.MULTILINE))
    balanced_pp = if_count == endif_count
    structural_ok = not missing and balanced_braces and balanced_parens and balanced_brackets and balanced_pp

    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    compiler_checked = False
    compiler_ok = True
    compiler_errors: list[str] = []
    if compiler:
        compiler_checked = True
        with tempfile.TemporaryDirectory(prefix="gate72_cpp_syntax_") as tmpd:
            inc = Path(tmpd) / "inc"
            (inc / "torch").mkdir(parents=True, exist_ok=True)
            (inc / "ATen" / "cuda").mkdir(parents=True, exist_ok=True)
            (inc / "torch" / "extension.h").write_text(
                """
                #pragma once
                #include <cstddef>
                #include <cstdint>
                #include <stdexcept>
                #include <string>
                #define TORCH_CHECK(cond, msg) do { if (!(cond)) throw std::runtime_error(msg); } while (0)
                namespace torch {
                struct Tensor {
                    bool is_cuda() const { return true; }
                    bool is_contiguous() const { return true; }
                    void* data_ptr() const { return nullptr; }
                    int64_t nbytes() const { return 0; }
                };
                }
                namespace py {
                struct dict {
                    struct proxy { template <typename T> proxy& operator=(T) { return *this; } };
                    proxy operator[](const char*) { return proxy{}; }
                };
                struct module_ {
                    template <typename F> void def(const char*, F, const char*) {}
                };
                }
                #define PYBIND11_MODULE(name, var) void _rf_init_##name(py::module_& var)
                #define TORCH_EXTENSION_NAME _rf_g72_stub
                """,
                encoding="utf-8",
            )
            (inc / "cuda_runtime_api.h").write_text(
                """
                #pragma once
                #define CUDART_VERSION 12090
                typedef int cudaError_t;
                static constexpr cudaError_t cudaSuccess = 0;
                static constexpr unsigned int cudaStreamNonBlocking = 1;
                static constexpr unsigned int cudaEventDisableTiming = 2;
                typedef void* cudaStream_t;
                typedef void* cudaEvent_t;
                typedef enum cudaDataType_t {
                    CUDA_R_32F = 0,
                    CUDA_R_16BF = 14,
                    CUDA_R_4F_E2M1 = 33
                } cudaDataType_t;
                cudaError_t cudaStreamCreateWithFlags(cudaStream_t*, unsigned int);
                cudaError_t cudaStreamDestroy(cudaStream_t);
                cudaError_t cudaEventCreateWithFlags(cudaEvent_t*, unsigned int);
                cudaError_t cudaEventDestroy(cudaEvent_t);
                cudaError_t cudaEventRecord(cudaEvent_t, cudaStream_t);
                cudaError_t cudaStreamWaitEvent(cudaStream_t, cudaEvent_t, unsigned int);
                """,
                encoding="utf-8",
            )
            (inc / "ATen" / "cuda" / "CUDAContext.h").write_text(
                """
                #pragma once
                #include <cuda_runtime_api.h>
                namespace at { namespace cuda {
                struct StreamWrap { operator cudaStream_t() const { return nullptr; } };
                inline StreamWrap getCurrentCUDAStream() { return StreamWrap{}; }
                } }
                """,
                encoding="utf-8",
            )
            (inc / "cublasLt.h").write_text(
                """
                #pragma once
                #include <cuda_runtime_api.h>
                #include <cstddef>
                #include <cstdint>
                typedef enum {
                    CUBLAS_STATUS_SUCCESS = 0,
                    CUBLAS_STATUS_NOT_INITIALIZED = 1,
                    CUBLAS_STATUS_ALLOC_FAILED = 3,
                    CUBLAS_STATUS_INVALID_VALUE = 7,
                    CUBLAS_STATUS_ARCH_MISMATCH = 8,
                    CUBLAS_STATUS_MAPPING_ERROR = 11,
                    CUBLAS_STATUS_EXECUTION_FAILED = 13,
                    CUBLAS_STATUS_INTERNAL_ERROR = 14,
                    CUBLAS_STATUS_NOT_SUPPORTED = 15
                } cublasStatus_t;
                typedef enum { CUBLAS_OP_N = 0, CUBLAS_OP_T = 1 } cublasOperation_t;
                typedef enum { CUBLAS_COMPUTE_32F = 68 } cublasComputeType_t;
                typedef enum {
                    CUBLASLT_MATMUL_DESC_TRANSA = 0,
                    CUBLASLT_MATMUL_DESC_TRANSB = 1,
                    CUBLASLT_MATMUL_DESC_A_SCALE_POINTER = 17,
                    CUBLASLT_MATMUL_DESC_B_SCALE_POINTER = 18,
                    CUBLASLT_MATMUL_DESC_A_SCALE_MODE = 31,
                    CUBLASLT_MATMUL_DESC_B_SCALE_MODE = 32
                } cublasLtMatmulDescAttributes_t;
                typedef enum {
                    CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3 = 4
                } cublasLtMatmulMatrixScale_t;
                typedef enum {
                    CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT = 3,
                    CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET = 4
                } cublasLtMatrixLayoutAttribute_t;
                typedef enum { CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES = 1 } cublasLtMatmulPreferenceAttributes_t;
                typedef void* cublasLtHandle_t;
                typedef void* cublasLtMatmulDesc_t;
                typedef void* cublasLtMatrixLayout_t;
                typedef void* cublasLtMatmulPreference_t;
                struct cublasLtMatmulAlgo_t { uint64_t data[8]; };
                struct cublasLtMatmulHeuristicResult_t { cublasLtMatmulAlgo_t algo; size_t workspaceSize; cublasStatus_t state; float wavesCount; int reserved[4]; };
                size_t cublasLtGetVersion(void);
                cublasStatus_t cublasLtCreate(cublasLtHandle_t*);
                cublasStatus_t cublasLtDestroy(cublasLtHandle_t);
                cublasStatus_t cublasLtMatmulDescCreate(cublasLtMatmulDesc_t*, cublasComputeType_t, cudaDataType_t);
                cublasStatus_t cublasLtMatmulDescDestroy(cublasLtMatmulDesc_t);
                cublasStatus_t cublasLtMatmulDescSetAttribute(cublasLtMatmulDesc_t, cublasLtMatmulDescAttributes_t, const void*, size_t);
                cublasStatus_t cublasLtMatrixLayoutCreate(cublasLtMatrixLayout_t*, cudaDataType_t, uint64_t, uint64_t, int64_t);
                cublasStatus_t cublasLtMatrixLayoutDestroy(cublasLtMatrixLayout_t);
                cublasStatus_t cublasLtMatrixLayoutSetAttribute(cublasLtMatrixLayout_t, cublasLtMatrixLayoutAttribute_t, const void*, size_t);
                cublasStatus_t cublasLtMatmulPreferenceCreate(cublasLtMatmulPreference_t*);
                cublasStatus_t cublasLtMatmulPreferenceDestroy(cublasLtMatmulPreference_t);
                cublasStatus_t cublasLtMatmulPreferenceSetAttribute(cublasLtMatmulPreference_t, cublasLtMatmulPreferenceAttributes_t, const void*, size_t);
                cublasStatus_t cublasLtMatmulAlgoGetHeuristic(cublasLtHandle_t, cublasLtMatmulDesc_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatrixLayout_t, cublasLtMatmulPreference_t, int, cublasLtMatmulHeuristicResult_t*, int*);
                cublasStatus_t cublasLtMatmul(cublasLtHandle_t, cublasLtMatmulDesc_t, const void*, const void*, cublasLtMatrixLayout_t, const void*, cublasLtMatrixLayout_t, const void*, const void*, cublasLtMatrixLayout_t, void*, cublasLtMatrixLayout_t, const cublasLtMatmulAlgo_t*, void*, size_t, cudaStream_t);
                """,
                encoding="utf-8",
            )
            cpp_file = Path(tmpd) / "g72_probe.cpp"
            cpp_file.write_text("#include <torch/extension.h>\n" + src, encoding="utf-8")
            for mode_name, extra_defs in (
                ("nvfp4_enabled", ["-DRF_HAS_CUDA_R_4F_E2M1=1", "-DRF_HAS_VEC16_UE4M3=1"]),
                ("nvfp4_disabled", ["-DRF_HAS_CUDA_R_4F_E2M1=0", "-DRF_HAS_VEC16_UE4M3=0"]),
            ):
                proc = subprocess.run(
                    [compiler, "-std=c++20", "-fsyntax-only", "-Wall", "-Wextra", f"-I{inc}", *extra_defs, str(cpp_file)],
                    capture_output=True,
                    text=True,
                    check=False,
                    timeout=30,
                )
                if proc.returncode != 0:
                    compiler_ok = False
                    compiler_errors.append(f"{mode_name}: {(proc.stderr or proc.stdout).strip()[:400]}")

    return {
        "structural_ok": structural_ok,
        "missing_tokens": missing,
        "balanced_braces": balanced_braces,
        "balanced_parens": balanced_parens,
        "balanced_brackets": balanced_brackets,
        "balanced_preprocessor": balanced_pp,
        "compiler": compiler,
        "compiler_checked": compiler_checked,
        "compiler_ok": compiler_ok,
        "compiler_errors": compiler_errors,
        "passed": bool(structural_ok and compiler_ok),
    }


def load_gate72_cublaslt_extension(build_dir: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """JIT-compile and load the Gate 72 cuBLASLt NVFP4 extension (with direct g++ fallback)."""
    from torch.utils.cpp_extension import include_paths, library_paths, load_inline

    hdr_info = _detect_cuda_header_symbols()
    syms = hdr_info["symbols"]
    extra_cflags = [
        "-O3",
        "-std=c++20",
        f"-DRF_HAS_CUDA_R_4F_E2M1={1 if syms['CUDA_R_4F_E2M1'] else 0}",
        f"-DRF_HAS_VEC16_UE4M3={1 if syms['CUBLASLT_MATMUL_MATRIX_SCALE_VEC16_UE4M3'] else 0}",
    ]
    lib_dirs: list[str] = []
    for lp in _torch_cuda_paths(library_paths):
        if Path(lp).is_dir() and lp not in lib_dirs:
            lib_dirs.append(lp)
    cuda_home = os.environ.get("CUDA_HOME") or os.environ.get("CUDA_PATH")
    if cuda_home and (Path(cuda_home) / "lib64").is_dir():
        c_lib = str(Path(cuda_home) / "lib64")
        if c_lib not in lib_dirs:
            lib_dirs.append(c_lib)
    extra_ldflags = [
        "-lcublasLt",
        "-lcudart",
        *[f"-L{lp}" for lp in lib_dirs],
        *[f"-Wl,-rpath,{lp}" for lp in lib_dirs],
    ]

    if build_dir is not None:
        build_dir.mkdir(parents=True, exist_ok=True)
        bdir_path = build_dir
    else:
        bdir_path = Path(tempfile.mkdtemp(prefix="gate72_cublaslt_ext_"))

    mod_name = "resfold_gate72_cublaslt_nvfp4"
    build_method = "torch_load_inline"
    if shutil.which("ninja"):
        ext = load_inline(
            name=mod_name,
            cpp_sources=[CUBLASLT_G72_CPP_SRC],
            functions=None,
            extra_cflags=extra_cflags,
            extra_ldflags=extra_ldflags,
            build_directory=str(bdir_path),
            with_cuda=True,
            verbose=False,
        )
    else:
        build_method = "direct_cxx"
        compiler = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
        if not compiler:
            raise RuntimeError("Neither ninja nor a C++ compiler was found")
        ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"
        cpp_path = bdir_path / f"{mod_name}.cpp"
        so_path = bdir_path / f"{mod_name}{ext_suffix}"
        cpp_path.write_text(
            f"#include <torch/extension.h>\n#define TORCH_EXTENSION_NAME {mod_name}\n" + CUBLASLT_G72_CPP_SRC,
            encoding="utf-8",
        )
        inc_dirs: list[str] = []
        py_inc = sysconfig.get_path("include")
        if py_inc and Path(py_inc).is_dir():
            inc_dirs.append(py_inc)
        for p in _torch_cuda_paths(include_paths):
            if Path(p).is_dir() and p not in inc_dirs:
                inc_dirs.append(p)
        for p in hdr_info["include_dirs"]:
            if Path(p).is_dir() and p not in inc_dirs:
                inc_dirs.append(p)
        abi_flag = 1 if bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True)) else 0
        cmd = [
            compiler,
            "-shared",
            "-fPIC",
            *extra_cflags,
            f"-D_GLIBCXX_USE_CXX11_ABI={abi_flag}",
            *[f"-I{d}" for d in inc_dirs],
            str(cpp_path),
            "-o",
            str(so_path),
            *[f"-L{lp}" for lp in lib_dirs],
            *[f"-Wl,-rpath,{lp}" for lp in lib_dirs],
            "-lc10",
            "-lc10_cuda",
            "-ltorch",
            "-ltorch_cpu",
            "-ltorch_cuda",
            "-ltorch_python",
            "-lcublasLt",
            "-lcudart",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=180)
        if proc.returncode != 0:
            raise RuntimeError(f"direct g++ build failed (rc={proc.returncode}): {(proc.stderr or proc.stdout).strip()[:800]}")
        spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"could not load compiled extension from {so_path}")
        ext = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(ext)

    return ext, {
        "build_directory": str(bdir_path),
        "build_method": build_method,
        "capabilities": dict(ext.probe_capabilities()),
    }


def verify_nvfp4_nonuniform_scales(ext: Any | None, device: torch.device, workspace: torch.Tensor) -> dict[str, Any]:
    """Mandatory exact non-uniform-scale ``256^3`` check on both ``cuBLASLt`` and ``torch._scaled_mm``.

    Varies BOTH E2M1 nibbles (signed/unsigned) and UE4M3 scales across rows and K-blocks so any
    swizzle indexing bug, transposed operand bug, or nibble-order bug fails immediately.
    """
    m = n = k = 256
    kb = k // NVFP4_GROUP_SIZE
    r_idx = torch.arange(m, device=device)
    c_idx = torch.arange(n, device=device)
    k_idx = torch.arange(k, device=device)
    kb_idx = torch.arange(kb, device=device)

    # Exact E2M1 representable values varying by (row, k) and (col, k).
    a_vals = torch.tensor([0.5, -1.0, 1.5, -2.0, 2.0, -0.5, 1.0, 3.0], device=device, dtype=torch.float32)
    b_vals = torch.tensor([1.0, 0.5, -1.0, 2.0, -1.5, 1.0, -0.5, 2.0], device=device, dtype=torch.float32)
    a_grid = a_vals[(r_idx[:, None] * 3 + k_idx[None, :]) % 8]
    b_grid = b_vals[(c_idx[:, None] * 5 + k_idx[None, :] * 7) % 8]

    s_lut = torch.tensor([0.5, 1.0, 2.0, 4.0], device=device, dtype=torch.float32)
    sa_2d = s_lut[(r_idx[:, None] * 3 + kb_idx[None, :]) % 4].to(torch.float8_e4m3fn)
    sb_2d = s_lut[(c_idx[:, None] * 5 + kb_idx[None, :] * 3) % 4].to(torch.float8_e4m3fn)

    a_pack = pack_e2m1_nibbles(encode_e2m1_codes(a_grid))
    b_pack = pack_e2m1_nibbles(encode_e2m1_codes(b_grid))
    sa_swiz = swizzle_nvfp4_scales(sa_2d.view(torch.uint8))
    sb_swiz = swizzle_nvfp4_scales(sb_2d.view(torch.uint8))

    ones_g = torch.ones((), device=device, dtype=torch.float32)
    a_ref = dequantize_nvfp4_packed_torch(a_pack, sa_swiz, ones_g, m, k)
    b_ref = dequantize_nvfp4_packed_torch(b_pack, sb_swiz, ones_g, n, k)
    ref_fp32 = a_ref @ b_ref.t()
    ref_bf16 = ref_fp32.to(torch.bfloat16).float()

    report: dict[str, Any] = {"shape": [m, n, k], "cublaslt": {"status": "skipped"}, "torch_scaled_mm": {"status": "skipped"}}

    if ext is not None:
        pid = None
        try:
            # cuBLASLt TN computes D_col[N, M] = B_row[N, K] @ A_row[M, K]^T == (A_row @ B_row^T)^T == D_row[M, N].
            d_out = torch.empty((1, m, n), device=device, dtype=torch.bfloat16)
            pid = int(ext.create_channel_plan(m, n, k, "bf16", 1, sb_swiz, sa_swiz, int(workspace.nbytes)))
            ext.run_channel_loop(
                pid,
                1,
                b_pack.unsqueeze(0),
                a_pack.unsqueeze(0),
                sb_swiz.unsqueeze(0),
                sa_swiz.unsqueeze(0),
                d_out,
                workspace,
                b_pack.nbytes,
                a_pack.nbytes,
                sb_swiz.nbytes,
                sa_swiz.nbytes,
                m * n * 2,
            )
            torch.cuda.synchronize(device)
            err_fp32 = float((d_out[0].float() - ref_fp32).abs().max().item())
            err_bf16 = float((d_out[0].float() - ref_bf16).abs().max().item())
            report["cublaslt"] = {
                "status": "verified" if (math.isfinite(err_bf16) and err_bf16 == 0.0) else "mismatch",
                "max_abs_err_vs_fp32": err_fp32,
                "max_abs_err_vs_bf16_round": err_bf16,
            }
        except Exception as exc:
            report["cublaslt"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}
        finally:
            if pid is not None:
                ext.destroy_plan(pid)

    if hasattr(torch, "float4_e2m1fn_x2") and hasattr(torch, "_scaled_mm"):
        try:
            a_v = a_pack.view(torch.float4_e2m1fn_x2)
            b_vt = b_pack.view(torch.float4_e2m1fn_x2).t()
            sa_v = sa_swiz.view(torch.float8_e4m3fn)
            sb_v = sb_swiz.view(torch.float8_e4m3fn)
            out_t = torch._scaled_mm(a_v, b_vt, scale_a=sa_v, scale_b=sb_v, out_dtype=torch.bfloat16)
            torch.cuda.synchronize(device)
            err_fp32 = float((out_t.float() - ref_fp32).abs().max().item())
            err_bf16 = float((out_t.float() - ref_bf16).abs().max().item())

            supports_out = False
            out_err_bf16 = None
            try:
                out_buf = torch.empty((m, n), device=device, dtype=torch.bfloat16)
                torch._scaled_mm(a_v, b_vt, scale_a=sa_v, scale_b=sb_v, out_dtype=torch.bfloat16, out=out_buf)
                torch.cuda.synchronize(device)
                out_err_bf16 = float((out_buf.float() - ref_bf16).abs().max().item())
                supports_out = bool(math.isfinite(out_err_bf16) and out_err_bf16 == 0.0)
            except Exception:
                supports_out = False

            report["torch_scaled_mm"] = {
                "status": "verified" if (math.isfinite(err_bf16) and err_bf16 == 0.0) else "mismatch",
                "max_abs_err_vs_fp32": err_fp32,
                "max_abs_err_vs_bf16_round": err_bf16,
                "supports_out_kwarg": supports_out,
                "out_kwarg_max_abs_err": out_err_bf16,
            }
        except Exception as exc:
            report["torch_scaled_mm"] = {"status": "error", "error": f"{type(exc).__name__}: {exc}"}

    return report


def verify_cublaslt_batched_per_channel_scales(
    ext: Any,
    device: torch.device,
    workspace: torch.Tensor,
) -> dict[str, Any]:
    """Check whether cuBLASLt ``BATCH_COUNT=C`` advances block-scale pointers per batch channel.

    Uses ``C = 4``, ``256^3``, all-ones E2M1 nibbles, ``scale_b = 1.0``, and per-channel
    ``scale_a[c] = [0.5, 1.0, 2.0, 4.0]``. Expected outputs are ``[128, 256, 512, 1024]``.
    If cuBLASLt reuses batch-0 scales across all channels, ``c = 1..3`` return ``128`` and this check
    cleanly marks batched dispatch ``unsupported_per_batch_scales``.
    """
    c_cnt, m, n, k = 4, 256, 256, 256
    kb = k // NVFP4_GROUP_SIZE
    a_pack = torch.full((c_cnt, m, k // 2), 0x22, device=device, dtype=torch.uint8)
    b_pack = torch.full((c_cnt, n, k // 2), 0x22, device=device, dtype=torch.uint8)

    ch_scales = [0.5, 1.0, 2.0, 4.0]
    sa_list = [
        swizzle_nvfp4_scales(torch.full((m, kb), sc, device=device, dtype=torch.float32).to(torch.float8_e4m3fn).view(torch.uint8))
        for sc in ch_scales
    ]
    sa_all = torch.stack(sa_list, dim=0).contiguous()
    sb_all = torch.full_like(sa_all, 0x38)  # 1.0 in UE4M3
    d_out = torch.empty((c_cnt, m, n), device=device, dtype=torch.bfloat16)

    pid = None
    try:
        # In cuBLASLt TN: lt_a = B [C, N, K], lt_b = A [C, M, K], D [C, M, N].
        # Strides are in elements (for 4-bit FP4, cuBLASLt element stride is N*K / M*K).
        pid = int(
            ext.create_batched_plan(
                c_cnt, m, n, k, "bf16", n * k, m * k, m * n, sb_all, sa_all, int(workspace.nbytes)
            )
        )
        ext.run_batched_plan(pid, b_pack, a_pack, sb_all, sa_all, d_out, workspace)
        torch.cuda.synchronize(device)
        per_ch_means = [float(d_out[ci].float().mean().item()) for ci in range(c_cnt)]
        expected = [float(k * sc) for sc in ch_scales]
        max_errs = [float((d_out[ci].float() - expected[ci]).abs().max().item()) for ci in range(c_cnt)]
        ok = all(math.isfinite(e) and e == 0.0 for e in max_errs)
        return {
            "status": "verified" if ok else "unsupported_per_batch_scales",
            "expected": expected,
            "observed_means": per_ch_means,
            "per_channel_max_abs_err": max_errs,
        }
    except Exception as exc:
        return {"status": "unsupported_batched_api", "error": f"{type(exc).__name__}: {exc}"}
    finally:
        if pid is not None:
            ext.destroy_plan(pid)


class TorchScaledMMDispatcher:
    """Dispatches ``C``-channel NVFP4 GEMM via ``torch._scaled_mm`` (plain loop or CUDA-graphed replay)."""

    def __init__(
        self,
        channels: int,
        m: int,
        n: int,
        k: int,
        device: torch.device,
        *,
        graphed: bool,
        use_out_kwarg: bool = True,
    ) -> None:
        self.channels = int(channels)
        self.m = int(m)
        self.n = int(n)
        self.k = int(k)
        self.device = device
        self.graphed = bool(graphed)
        self.use_out_kwarg = bool(use_out_kwarg)
        self._graph: torch.cuda.CUDAGraph | None = None
        self._a_buf: torch.Tensor | None = None
        self._b_buf: torch.Tensor | None = None
        self._sa_buf: torch.Tensor | None = None
        self._sb_buf: torch.Tensor | None = None
        self._out_buf: torch.Tensor | None = None

    def _run_loop(
        self,
        a_pack: torch.Tensor,
        b_pack: torch.Tensor,
        sa_swiz: torch.Tensor,
        sb_swiz: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        fp4_dt = torch.float4_e2m1fn_x2
        fp8_dt = torch.float8_e4m3fn
        a_v = a_pack.view(fp4_dt)
        b_v = b_pack.view(fp4_dt)
        sa_v = sa_swiz.view(fp8_dt)
        sb_v = sb_swiz.view(fp8_dt)
        if self.use_out_kwarg:
            for c in range(self.channels):
                torch._scaled_mm(
                    a_v[c],
                    b_v[c].t(),
                    scale_a=sa_v[c],
                    scale_b=sb_v[c],
                    out_dtype=torch.bfloat16,
                    out=out[c],
                )
        else:
            for c in range(self.channels):
                res = torch._scaled_mm(
                    a_v[c],
                    b_v[c].t(),
                    scale_a=sa_v[c],
                    scale_b=sb_v[c],
                    out_dtype=torch.bfloat16,
                )
                out[c].copy_(res)
        return out

    def capture(
        self,
        a_pack: torch.Tensor,
        b_pack: torch.Tensor,
        sa_swiz: torch.Tensor,
        sb_swiz: torch.Tensor,
        out: torch.Tensor,
    ) -> None:
        """Capture CUDA graph bound to static buffers after side-stream warm-up (``src/runtime/cuda_graph.py``)."""
        self._a_buf = a_pack
        self._b_buf = b_pack
        self._sa_buf = sa_swiz
        self._sb_buf = sb_swiz
        self._out_buf = out
        # Warm up on a dedicated side stream before graph capture to avoid default-stream capture restrictions.
        side = torch.cuda.Stream(self.device)
        side.wait_stream(torch.cuda.current_stream(self.device))
        with torch.cuda.stream(side):
            for _ in range(2):
                self._run_loop(a_pack, b_pack, sa_swiz, sb_swiz, out)
        torch.cuda.current_stream(self.device).wait_stream(side)
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            self._run_loop(a_pack, b_pack, sa_swiz, sb_swiz, out)
        torch.cuda.synchronize(self.device)
        self._graph = g

    def run(
        self,
        a_pack: torch.Tensor,
        b_pack: torch.Tensor,
        sa_swiz: torch.Tensor,
        sb_swiz: torch.Tensor,
        out: torch.Tensor,
    ) -> torch.Tensor:
        if not self.graphed:
            return self._run_loop(a_pack, b_pack, sa_swiz, sb_swiz, out)
        if (
            self._graph is None
            or a_pack is not self._a_buf
            or b_pack is not self._b_buf
            or sa_swiz is not self._sa_buf
            or sb_swiz is not self._sb_buf
            or out is not self._out_buf
        ):
            self.capture(a_pack, b_pack, sa_swiz, sb_swiz, out)
        assert self._graph is not None
        self._graph.replay()
        return out

    def close(self) -> None:
        self._graph = None
        self._a_buf = None
        self._b_buf = None
        self._sa_buf = None
        self._sb_buf = None
        self._out_buf = None
