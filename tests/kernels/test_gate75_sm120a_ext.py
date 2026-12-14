"""Mac-side CPU unit tests for Gate 75 Track B shared Blackwell ``sm_120a`` extension & ISA micro-probe."""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import _gate75_sm120a_ext as sm120a_ext
from benchmarks.kernels._gate72_cublaslt_nvfp4 import (
    encode_e2m1_codes,
    unpack_e2m1_nibbles,
)


def test_sm120a_ext_symbol_table_resolves_to_real_callables():
    """Gate 75 Rule 3: every symbol table entry must resolve to a real callable."""
    required = {
        "resolve_sm120a_cache_dir",
        "compute_extension_cache_key",
        "parse_ptxas_verbose",
        "probe_ptxas_sm120a_mnemonics",
        "patch_cuda_math_functions_h_for_glibc241",
        "patch_cuda_math_functions_hpp_for_glibc241",
        "prepare_cuda_glibc241_compat_inc",
        "compile_sm120a_cuda_extension",
        "parse_cuobjdump_sass",
        "audit_so_sass_kernels",
        "check_cuda_source_syntax",
        "check_probe_sources_syntax",
        "nvfp4_reference_matmul_16x8x64",
        "decode_nvfp4_scale_impulse_table",
        "fp8_reference_matmul_16x8x32",
        "int8_reference_matmul_16x8x32",
        "probe_cute_dsl_sm120a_support",
        "run_sm120a_isa_probe",
    }
    assert required.issubset(sm120a_ext.SM120A_EXT_SYMBOLS.keys())
    for name, obj in sm120a_ext.SM120A_EXT_SYMBOLS.items():
        assert callable(obj), f"SM120A_EXT_SYMBOLS[{name!r}] is not callable: {obj!r}"


def test_resolve_cache_dir_never_uses_home_when_sf_data_set(monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Cache dir stays off /home whenever SF_DATA is set and honors explicit/non-home overrides."""
    sf_dir = tmp_path / "sf_data"
    monkeypatch.setenv("SF_DATA", str(sf_dir))
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", "/home/tae/.cache/torch_extensions")
    resolved = sm120a_ext.resolve_sm120a_cache_dir()
    assert resolved == sf_dir / "cache" / "gate75_sm120a_ext"

    off_home_ext = tmp_path / "torch_ext"
    monkeypatch.setenv("TORCH_EXTENSIONS_DIR", str(off_home_ext))
    assert sm120a_ext.resolve_sm120a_cache_dir() == off_home_ext / "gate75_sm120a_ext"

    explicit = tmp_path / "custom_cache"
    assert sm120a_ext.resolve_sm120a_cache_dir(explicit) == explicit


def test_compute_extension_cache_key_sensitive_to_all_inputs():
    """SHA-256 cache key changes whenever source, CUDA version, PyTorch version, arch, or flags change."""
    base = sm120a_ext.compute_extension_cache_key("cu_a", "cpp_a", "12.9.0", "2.14.0", "sm_120a", ("-DFOO=1",))
    assert len(base) == 64
    assert base == sm120a_ext.compute_extension_cache_key("cu_a", "cpp_a", "12.9.0", "2.14.0", "sm_120a", ("-DFOO=1",))
    assert base != sm120a_ext.compute_extension_cache_key("cu_b", "cpp_a", "12.9.0", "2.14.0", "sm_120a", ("-DFOO=1",))
    assert base != sm120a_ext.compute_extension_cache_key("cu_a", "cpp_b", "12.9.0", "2.14.0", "sm_120a", ("-DFOO=1",))
    assert base != sm120a_ext.compute_extension_cache_key("cu_a", "cpp_a", "12.8.0", "2.14.0", "sm_120a", ("-DFOO=1",))
    assert base != sm120a_ext.compute_extension_cache_key("cu_a", "cpp_a", "12.9.0", "2.13.0", "sm_120a", ("-DFOO=1",))
    assert base != sm120a_ext.compute_extension_cache_key("cu_a", "cpp_a", "12.9.0", "2.14.0", "sm_100a", ("-DFOO=1",))
    assert base != sm120a_ext.compute_extension_cache_key("cu_a", "cpp_a", "12.9.0", "2.14.0", "sm_120a", ("-DFOO=2",))
    assert sm120a_ext._nvcc_arch_flags("sm_120a") == ["-gencode=arch=compute_120a,code=sm_120a"]
    assert sm120a_ext._nvcc_arch_flags("sm_90a") == ["-gencode=arch=compute_90a,code=sm_90a"]
    assert sm120a_ext._nvcc_arch_flags("compute_120a") == ["-arch=compute_120a"]


def test_mac_cuda_syntax_check_passes_probe_and_catches_injected_errors():
    """Mock-header C++20 -fsyntax-only actually invokes clang++/g++, passes clean probe, and catches bugs."""
    res = sm120a_ext.check_probe_sources_syntax()
    assert res["passed"] is True, f"Probe syntax check failed: {res}"
    for part in ("cu", "cu_bf16_enabled", "cpp", "combined"):
        sub = res[part]
        assert sub["compiler_checked"] is True
        assert sub["compiler"] is not None
        assert sub["structural_ok"] is True
        assert sub["compiler_ok"] is True
        assert sub["compiler_errors"] == []
        assert sub["compiler_warnings"] == []

    # Single-file .cu combining __global__ kernel + <torch/extension.h> + PYBIND11_MODULE also passes.
    single_cu = r"""
    #include <cuda_runtime.h>
    #include <torch/extension.h>
    #include <ATen/cuda/CUDAContext.h>
    __global__ void noop_k(float* x) { if (threadIdx.x == 0) x[0] = 1.0f; }
    void run_noop(torch::Tensor& t) {
        cudaStream_t s = at::cuda::getCurrentCUDAStream();
        RF_LAUNCH_KERNEL(noop_k, dim3(1), dim3(32), 0, s, t.data_ptr<float>());
    }
    PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) { m.def("run_noop", &run_noop); }
    """
    single_res = sm120a_ext.check_cuda_source_syntax(single_cu, filename="single.cu")
    assert single_res["passed"] is True

    # Deliberately injected C++ syntax error (missing semicolon + undeclared identifier) MUST fail.
    broken_cu = sm120a_ext.SM120A_PROBE_CU.replace(
        "out_packed[idx] = packed;",
        "out_packed[idx] = undeclared_var_xyz",
    )
    bad_res = sm120a_ext.check_cuda_source_syntax(broken_cu, filename="broken.cu")
    assert bad_res["compiler_checked"] is True
    assert bad_res["compiler_ok"] is False
    assert bad_res["passed"] is False
    assert len(bad_res["compiler_errors"]) == 1

    # Deliberately injected signature mismatch between .cu and .cpp MUST fail combined check.
    bad_sig_cpp = sm120a_ext.SM120A_PROBE_CPP.replace(
        "int64_t probe_b,",
        "const char* probe_b,",
    )
    bad_sig_res = sm120a_ext.check_cuda_source_syntax(bad_sig_cpp, filename="bad_sig.cpp")
    assert bad_sig_res["compiler_ok"] is False
    assert bad_sig_res["passed"] is False


def test_parse_ptxas_verbose_multi_kernel_extracts_regs_smem_and_spills():
    """Parse realistic multi-kernel nvcc -Xptxas -v stderr including helper functions and cmem banks."""
    stderr = """
ptxas info    : 0 bytes gmem
ptxas info    : Compiling entry function '_Z23probe_cvt_e2m1x2_kernelPKfS0_PhPfS2_S2_S2_i' for 'sm_120a'
ptxas info    : Function properties for _Z23probe_cvt_e2m1x2_kernelPKfS0_PhPfS2_S2_S2_i
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 24 registers, used 0 barriers, 392 bytes cmem[0]
ptxas info    : Compiling entry function '_Z28fused_nvfp4_trimul_tile_kernPKhS0_Pf' for 'sm_120a'
ptxas info    : Function properties for _Z14device_helper_v
    128 bytes stack frame, 64 bytes spill stores, 64 bytes spill loads
ptxas info    : Function properties for _Z28fused_nvfp4_trimul_tile_kernPKhS0_Pf
    32 bytes stack frame, 16 bytes spill stores, 24 bytes spill loads
ptxas info    : Used 96 registers, used 2 barriers, 49152 bytes smem, 416 bytes cmem[0], 16 bytes cmem[2]
ptxas info    : Compiling entry function '_Z29probe_mma_fp8_m16n8k32_kernelPKhS0_Pf' for 'sm_120a'
ptxas info    : Function properties for _Z29probe_mma_fp8_m16n8k32_kernelPKhS0_Pf
    0 bytes stack frame, 0 bytes spill stores, 0 bytes spill loads
ptxas info    : Used 40 registers, 8192 bytes smem[0], 360 bytes cmem[0]
"""
    parsed = sm120a_ext.parse_ptxas_verbose(stderr)
    assert set(parsed.keys()) == {
        "_Z23probe_cvt_e2m1x2_kernelPKfS0_PhPfS2_S2_S2_i",
        "_Z28fused_nvfp4_trimul_tile_kernPKhS0_Pf",
        "_Z29probe_mma_fp8_m16n8k32_kernelPKhS0_Pf",
    }

    k1 = parsed["_Z23probe_cvt_e2m1x2_kernelPKfS0_PhPfS2_S2_S2_i"]
    assert k1["registers"] == 24
    assert k1["smem_bytes"] == 0
    assert k1["spill_stores"] == 0
    assert k1["spill_loads"] == 0
    assert k1["cmem_bytes"] == 392

    k2 = parsed["_Z28fused_nvfp4_trimul_tile_kernPKhS0_Pf"]
    assert k2["registers"] == 96
    assert k2["barriers"] == 2
    assert k2["smem_bytes"] == 49152
    assert k2["stack_frame_bytes"] == 32
    assert k2["spill_stores"] == 16
    assert k2["spill_loads"] == 24
    assert k2["cmem_bytes"] == 432

    k3 = parsed["_Z29probe_mma_fp8_m16n8k32_kernelPKhS0_Pf"]
    assert k3["registers"] == 40
    assert k3["smem_bytes"] == 8192
    assert k3["cmem_bytes"] == 360


def test_parse_cuobjdump_sass_classifies_mma_families_and_flags_duplicates(tmp_path: Path):
    """Gate 75 Rule 8: classify kernels from emitted SASS mnemonics and flag duplicate symbols."""
    sass = """
Fatbin elf code:
================
arch = sm_120a
code version = [1,7]
host = linux
compile_size = 64bit

        code for sm_120a
                Function : _Z29probe_mma_nvfp4_single_kernelPKhS0_PKjS2_Pf
        .headerflags    @"EF_CUDA_SM120"
        /*0000*/                   IMAD.MOV.U32 R1, RZ, RZ, c[0x0][0x28] ;
        /*0010*/              @!P0 OMMA.16864.F32.E2M1.E2M1.F32.UE4M3 R4, R8, R12, R4, UR4 ;
        /*0020*/                   F2FP.PACK_AB.E2M1.F32 R6, R4, R5 ;
        /*0030*/                   EXIT ;

                Function : _Z29probe_mma_fp8_m16n8k32_kernelPKhS0_Pf
        /*0000*/                   QMMA.16832.F32.E4M3.E4M3 R4, R8, R12, R4 ;
        /*0010*/                   QMMA.16832.F32.E4M3.E4M3 R16, R20, R24, R16 ;
        /*0020*/                   EXIT ;

                Function : _Z30probe_mma_int8_m16n8k32_kernelPKaS0_Pi
        /*0000*/                   IMMA.16832.S32.S8.S8.SAT R4, R8, R12, R4 ;
        /*0010*/                   EXIT ;

                Function : _Z18bf16_gemm_ref_kernPK6__halfS1_Pf
        /*0000*/                 { HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
        /*0010*/                   EXIT ;

                Function : _Z23probe_cvt_e2m1x2_kernelPKfS0_PhPfS2_S2_S2_i
        /*0000*/                   F2FP.PACK_AB.E2M1.F32 R2, R4, R5 ;
        /*0010*/                   QSPC.E2M1 R6, R2 ;
        /*0020*/                   EXIT ;

        code for sm_90a
                Function : _Z18bf16_gemm_ref_kernPK6__halfS1_Pf
        /*0000*/                   HMMA.16816.F32.BF16 R4, R8, R12, R4 ;
        /*0010*/                   EXIT ;
"""
    parsed = sm120a_ext.parse_cuobjdump_sass(sass)
    assert parsed["arches"] == ["sm_120a", "sm_90a"]
    assert parsed["kernel_count"] == 6
    assert parsed["duplicate_symbols"] == ["_Z18bf16_gemm_ref_kernPK6__halfS1_Pf"]
    assert parsed["all_mma_opcodes"] == ["HMMA", "IMMA", "OMMA", "QMMA"]

    nvfp4_k = parsed["by_symbol"]["_Z29probe_mma_nvfp4_single_kernelPKhS0_PKjS2_Pf"]
    assert nvfp4_k["families"] == ["OMMA"]
    assert nvfp4_k["mma_mnemonics"] == ["OMMA.16864.F32.E2M1.E2M1.F32.UE4M3"]
    assert nvfp4_k["cvt_fp_mnemonics"] == ["F2FP.PACK_AB.E2M1.F32"]
    assert nvfp4_k["instruction_count"] == 4

    fp8_k = parsed["by_symbol"]["_Z29probe_mma_fp8_m16n8k32_kernelPKhS0_Pf"]
    assert fp8_k["families"] == ["QMMA"]
    assert fp8_k["mma_counts"] == {"QMMA": 2}

    int8_k = parsed["by_symbol"]["_Z30probe_mma_int8_m16n8k32_kernelPKaS0_Pi"]
    assert int8_k["families"] == ["IMMA"]

    bf16_k = parsed["by_symbol"]["_Z18bf16_gemm_ref_kernPK6__halfS1_Pf"]
    assert bf16_k["families"] == ["HMMA"]
    assert bf16_k["occurrences"] == 2
    assert bf16_k["arches"] == ["sm_120a", "sm_90a"]

    cvt_k = parsed["by_symbol"]["_Z23probe_cvt_e2m1x2_kernelPKfS0_PhPfS2_S2_S2_i"]
    assert cvt_k["families"] == ["NON_MMA"]
    assert cvt_k["cvt_fp_mnemonics"] == ["F2FP.PACK_AB.E2M1.F32", "QSPC.E2M1"]

    with pytest.raises(FileNotFoundError):
        sm120a_ext.audit_so_sass_kernels(tmp_path / "does_not_exist.so")


def test_cvt_e2m1x2_vectors_cover_exact_midpoints_and_ties_to_even():
    """Verify ties-to-even E2M1 reference vectors cover all 32 values plus asymmetric (3.0, 1.0) probe."""
    vf, vs, all_vals = sm120a_ext.make_probe_cvt_e2m1x2_vectors()
    assert float(vf[0].item()) == 3.0 and float(vs[0].item()) == 1.0
    assert all_vals.numel() == 32

    # Check exact ties-to-even midpoints against encode_e2m1_codes + unpack_e2m1_nibbles.
    midpoints = torch.tensor([0.25, 0.75, 1.25, 1.75, 2.5, 3.5, 5.0, 10.0], dtype=torch.float32)
    expected_decoded = torch.tensor([0.0, 1.0, 1.0, 2.0, 2.0, 4.0, 4.0, 6.0], dtype=torch.float32)
    codes = encode_e2m1_codes(midpoints)
    packed = (codes[0::2] | (codes[1::2] << 4)).to(torch.uint8)
    decoded = unpack_e2m1_nibbles(packed)
    assert torch.equal(decoded, expected_decoded)


def test_nvfp4_fp8_int8_reference_matmuls_and_impulse_decoder_roundtrip():
    """Verify exact NVFP4/FP8/INT8 reference math and synthetic 1-hot scale-byte impulse decoding."""
    # 1. NVFP4 16x8x64 reference exactness against float64 brute-force sum + non-constant scale matrices.
    a_pack, b_pack, sfa_u8, sfb_u8 = sm120a_ext.make_probe_nvfp4_inputs()
    assert len({tuple(row.tolist()) for row in sfa_u8}) > 1
    assert len({tuple(col.tolist()) for col in sfa_u8.t()}) > 1
    assert len({tuple(row.tolist()) for row in sfb_u8}) > 1
    assert len({tuple(col.tolist()) for col in sfb_u8.t()}) > 1
    ref_nvfp4 = sm120a_ext.nvfp4_reference_matmul_16x8x64(a_pack, b_pack, sfa_u8, sfb_u8)
    a_f64 = unpack_e2m1_nibbles(a_pack).double().reshape(16, 4, 16)
    b_f64 = unpack_e2m1_nibbles(b_pack).double().reshape(8, 4, 16)
    sa_f64 = sm120a_ext.ue4m3_bytes_to_float32(sfa_u8).double().unsqueeze(-1)
    sb_f64 = sm120a_ext.ue4m3_bytes_to_float32(sfb_u8).double().unsqueeze(-1)
    brute_nvfp4 = (a_f64 * sa_f64).reshape(16, 64) @ (b_f64 * sb_f64).reshape(8, 64).t()
    assert float((ref_nvfp4.double() - brute_nvfp4).abs().max().item()) == 0.0

    # 2. Synthetic 1-hot scale-byte impulse round-trip (both canonical expected map AND a permuted map).
    a_sfa, b_sfa, a_sfb, b_sfb = sm120a_ext.make_nvfp4_impulse_probe_matrices()
    exp_sfa_map, exp_sfb_map = sm120a_ext.expected_nvfp4_scale_maps()

    # Alternative permuted map: tid=2 instead of tid=1 for rows 8..15, reversed byte order for k_grp.
    alt_sfa_map = {
        ((lane + 1 if (lane & 3) == 1 else lane), 3 - b): (r, g)
        for (lane, b), (r, g) in exp_sfa_map.items()
    }
    alt_sfb_map = {(lane + 1, 3 - b): (c, g) for (lane, b), (c, g) in exp_sfb_map.items()}

    for sfa_truth, sfb_truth, expect_canonical in (
        (exp_sfa_map, exp_sfb_map, True),
        (alt_sfa_map, alt_sfb_map, False),
    ):
        out_sfa = torch.empty((128, 16, 8), dtype=torch.float32)
        out_sfb = torch.empty((128, 16, 8), dtype=torch.float32)
        ones_sfa = torch.full((16, 4), sm120a_ext.UE4M3_ONE_BYTE, dtype=torch.uint8)
        ones_sfb = torch.full((8, 4), sm120a_ext.UE4M3_ONE_BYTE, dtype=torch.uint8)

        for case_id in range(128):
            key = (case_id >> 2, case_id & 3)
            cur_sfa = ones_sfa.clone()
            if key in sfa_truth:
                r_idx, g_idx = sfa_truth[key]
                cur_sfa[r_idx, g_idx] = sm120a_ext.UE4M3_TWO_BYTE
            out_sfa[case_id] = sm120a_ext.nvfp4_reference_matmul_16x8x64(a_sfa, b_sfa, cur_sfa, ones_sfb)

            cur_sfb = ones_sfb.clone()
            if key in sfb_truth:
                c_idx, g_idx = sfb_truth[key]
                cur_sfb[c_idx, g_idx] = sm120a_ext.UE4M3_TWO_BYTE
            out_sfb[case_id] = sm120a_ext.nvfp4_reference_matmul_16x8x64(a_sfb, b_sfb, ones_sfa, cur_sfb)

        decoded = sm120a_ext.decode_nvfp4_scale_impulse_table(out_sfa, out_sfb)
        assert decoded["sfa_complete_64"] is True
        assert decoded["sfb_complete_32"] is True
        assert decoded["sfa_map"] == sfa_truth
        assert decoded["sfb_map"] == sfb_truth
        assert decoded["sfa_matches_expected"] is expect_canonical
        assert decoded["sfb_matches_expected"] is expect_canonical

        # Verify pack_nvfp4_scale_regs_from_map packs every byte into the exact (lane, byte) slot.
        regs_a = sm120a_ext.pack_nvfp4_scale_regs_from_map(sfa_u8, decoded["sfa_map"])
        assert regs_a.shape == (32,) and regs_a.dtype == torch.int32
        for (lane, byte_idx), (r_idx, g_idx) in sfa_truth.items():
            word = int(regs_a[lane].item()) & 0xFFFFFFFF
            got_byte = (word >> (byte_idx * 8)) & 0xFF
            assert got_byte == int(sfa_u8[r_idx, g_idx].item())

    # 3. FP8 16x8x32 reference exactness.
    a_fp8_ex, b_fp8_ex, a_fp8_rnd, b_fp8_rnd = sm120a_ext.make_probe_fp8_inputs()
    ref_fp8_ex = sm120a_ext.fp8_reference_matmul_16x8x32(a_fp8_ex, b_fp8_ex)
    brute_fp8_ex = a_fp8_ex.float().double() @ b_fp8_ex.float().double().t()
    assert float((ref_fp8_ex.double() - brute_fp8_ex).abs().max().item()) == 0.0

    ref_fp8_rnd = sm120a_ext.fp8_reference_matmul_16x8x32(a_fp8_rnd, b_fp8_rnd)
    brute_fp8_rnd = a_fp8_rnd.float().double() @ b_fp8_rnd.float().double().t()
    assert float((ref_fp8_rnd.double() - brute_fp8_rnd).abs().max().item()) < 1e-5

    # 4. INT8 16x8x32 exact integer reference.
    a_s8, b_s8 = sm120a_ext.make_probe_int8_inputs()
    ref_i8 = sm120a_ext.int8_reference_matmul_16x8x32(a_s8, b_s8)
    brute_i8 = a_s8.to(torch.int64) @ b_s8.to(torch.int64).t()
    assert ref_i8.dtype == torch.int32
    assert int((ref_i8.to(torch.int64) - brute_i8).abs().max().item()) == 0


def test_fail_fast_without_cuda_and_forbid_fast_math(monkeypatch: pytest.MonkeyPatch):
    """Explicit fail-fast on CPU without CUDA (never silent fallback) and reject --use_fast_math."""
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)

    with pytest.raises(ValueError, match="Fast-math"):
        sm120a_ext.compile_sm120a_cuda_extension(
            "bad_fast_math",
            sm120a_ext.SM120A_PROBE_CU,
            extra_nvcc_flags=("--use_fast_math",),
        )

    with pytest.raises(RuntimeError, match="active CUDA GPU"):
        sm120a_ext.compile_sm120a_cuda_extension(
            "no_cuda_ext",
            sm120a_ext.SM120A_PROBE_CU,
            cpp_source=sm120a_ext.SM120A_PROBE_CPP,
        )

    with pytest.raises(RuntimeError, match="active CUDA GPU"):
        sm120a_ext.run_sm120a_isa_probe()

    # Non-blocking CuTe diagnostic must return cleanly on CPU without raising.
    cute_diag = sm120a_ext.probe_cute_dsl_sm120a_support(None)
    assert isinstance(cute_diag, dict)
    assert "cutlass_available" in cute_diag
    assert "sm120a_compile_probe" in cute_diag


def test_cli_check_syntax_writes_json_report(tmp_path: Path):
    """Standalone CLI --check-syntax runs cleanly on Mac CPU and emits structured JSON."""
    out_json = tmp_path / "syntax_report.json"
    rc = sm120a_ext.main(["--check-syntax", "--out", str(out_json)])
    assert rc == 0
    data = json.loads(out_json.read_text(encoding="utf-8"))
    assert data["syntax_check"]["passed"] is True


def test_cuda_glibc241_compat_overlay_fixes_pass1_and_pass2_with_iquote(tmp_path: Path):
    """Verify user-space CUDA 12.9 glibc 2.41 overlay intercepts quoted crt includes via -iquote."""
    orig_inc = tmp_path / "cuda_129_inc"
    orig_crt = orig_inc / "crt"
    orig_crt.mkdir(parents=True)

    (orig_inc / "builtin_types.h").write_text("#pragma once\n", encoding="utf-8")
    (orig_inc / "cuda_runtime.h").write_text(
        '#pragma once\n#include "builtin_types.h"\n#include "crt/common_functions.h"\n',
        encoding="utf-8",
    )
    (orig_crt / "storage_class.h").write_text("#pragma once\n", encoding="utf-8")
    (orig_crt / "func_macro.h").write_text("#pragma once\n#define __func__(decl) inline decl\n", encoding="utf-8")
    (orig_crt / "host_runtime.h").write_text(
        '#pragma once\n#include "builtin_types.h"\n#include "storage_class.h"\n#include "common_functions.h"\n',
        encoding="utf-8",
    )
    (orig_crt / "common_functions.h").write_text('#pragma once\n#include "math_functions.h"\n', encoding="utf-8")
    (orig_crt / "math_functions.h").write_text(
        """#pragma once
#define __DEVICE_FUNCTIONS_DECL__
#define __device_builtin__
#if defined(__cplusplus) && defined(__CUDACC__)
extern "C" {
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 sinpi(double x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  sinpif(float x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ double                 cospi(double x);
extern __DEVICE_FUNCTIONS_DECL__ __device_builtin__ float                  cospif(float x);
}
#endif
#if !defined(__CUDACC__)
#include "func_macro.h"
__func__(double sinpi(double a));
__func__(double cospi(double a));
__func__(float sinpif(float a));
__func__(float cospif(float a));
#endif
#include "math_functions.hpp"
""",
        encoding="utf-8",
    )
    (orig_crt / "math_functions.hpp").write_text(
        """#pragma once
#if !defined(__CUDACC__)
#include "func_macro.h"
__func__(double sinpi(double a))
{
  return a;
}
__func__(double cospi(double a))
{
  return a;
}
__func__(float sinpif(const float a))
{
  return a;
}
__func__(float cospif(const float a))
{
  return a;
}
__func__(void sincospi(const double a, double *sptr, double *cptr))
{
  *sptr = sinpi(a);
  *cptr = cospi(a);
}
#endif
""",
        encoding="utf-8",
    )

    build_dir = tmp_path / "build"
    build_dir.mkdir()
    compat_dir = sm120a_ext.prepare_cuda_glibc241_compat_inc(build_dir, [str(orig_inc)], force=True)
    assert compat_dir is not None
    assert (compat_dir / "cuda_runtime.h").is_file() and not (compat_dir / "cuda_runtime.h").is_symlink()
    assert (compat_dir / "crt" / "common_functions.h").is_file()
    assert not (compat_dir / "crt" / "common_functions.h").is_symlink()
    assert (compat_dir / "crt" / "host_runtime.h").is_file()
    assert not (compat_dir / "crt" / "host_runtime.h").is_symlink()
    assert (compat_dir / "crt" / "storage_class.h").is_symlink()

    # Original header must remain untouched.
    assert "noexcept (true)" not in (orig_crt / "math_functions.h").read_text(encoding="utf-8")

    # Already-patched include tree needs no overlay (idempotent for CUDA 12.9.1+ / 13.0).
    assert sm120a_ext.prepare_cuda_glibc241_compat_inc(tmp_path / "b2", [str(compat_dir)], force=True) is None

    compiler = shutil.which("clang++") or shutil.which("g++")
    assert compiler is not None

    glibc_decls = """
extern "C" {
extern double cospi(double __x) noexcept (true);
extern double sinpi(double __x) noexcept (true);
extern float cospif(float __x) noexcept (true);
extern float sinpif(float __x) noexcept (true);
}
"""
    pass1_src = tmp_path / "pass1.cpp"
    pass1_src.write_text(glibc_decls + "int ok1() { return 0; }\n", encoding="utf-8")

    # Unpatched orig_inc MUST fail Pass 1 (reproducing fuse3 Job 35630).
    unpatched_p1 = subprocess.run(
        [compiler, "-std=c++20", "-D__CUDACC__", f"-I{orig_inc}", "-include", "cuda_runtime.h", "-fsyntax-only", str(pass1_src)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unpatched_p1.returncode != 0

    # Even when orig_inc appears BEFORE compat_dir via -I, -iquote compat_dir MUST win for -include cuda_runtime.h!
    patched_p1 = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            "-D__CUDACC__",
            f"-I{orig_inc}",
            "-iquote",
            str(compat_dir),
            "-include",
            "cuda_runtime.h",
            "-fsyntax-only",
            str(pass1_src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert patched_p1.returncode == 0, patched_p1.stderr

    # Pass 2A: preprocessed glibc declarations precede #include "crt/host_runtime.h" (exact cudafe1.cpp order).
    pass2a_src = tmp_path / "pass2a.cpp"
    pass2a_src.write_text(glibc_decls + '#include "crt/host_runtime.h"\nint ok2a() { return 0; }\n', encoding="utf-8")
    unpatched_p2a = subprocess.run(
        [compiler, "-std=c++20", f"-I{orig_inc}", "-fsyntax-only", str(pass2a_src)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert unpatched_p2a.returncode != 0

    patched_p2a = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            f"-I{orig_inc}",
            "-iquote",
            str(compat_dir),
            "-fsyntax-only",
            str(pass2a_src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert patched_p2a.returncode == 0, patched_p2a.stderr

    # Pass 2B: #include "crt/host_runtime.h" precedes glibc declarations.
    pass2b_src = tmp_path / "pass2b.cpp"
    pass2b_src.write_text('#include "crt/host_runtime.h"\n' + glibc_decls + "int ok2b() { return 0; }\n", encoding="utf-8")
    patched_p2b = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            f"-I{orig_inc}",
            "-iquote",
            str(compat_dir),
            "-fsyntax-only",
            str(pass2b_src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert patched_p2b.returncode == 0, patched_p2b.stderr

    # Pass 2C: _MATH_H + __GLIBC_USE_IEC_60559_FUNCS_EXT_C23=1 active (skips CUDA fallback defs cleanly).
    pass2c_src = tmp_path / "pass2c.cpp"
    pass2c_src.write_text(
        "#define _MATH_H 1\n#define __GLIBC_USE_IEC_60559_FUNCS_EXT_C23 1\n"
        + glibc_decls
        + '#include "crt/host_runtime.h"\nint ok2c() { return 0; }\n',
        encoding="utf-8",
    )
    patched_p2c = subprocess.run(
        [
            compiler,
            "-std=c++20",
            "-Wall",
            "-Wextra",
            f"-I{orig_inc}",
            "-iquote",
            str(compat_dir),
            "-fsyntax-only",
            str(pass2c_src),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert patched_p2c.returncode == 0, patched_p2c.stderr
