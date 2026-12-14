"""Gate 75 Track B shared Blackwell ``sm_120a`` CUDA C++20 extension infrastructure and ISA micro-probe.

Standalone benchmark module outside ``src/``. Provides:
  1. Reusable ``sm_120a`` CUDA C++20 extension compiler (:func:`compile_sm120a_cuda_extension`) using
     direct ``nvcc`` + ``g++`` linking (no ``ninja``), SHA-256 content-addressed caching off ``/home``
     when ``SF_DATA`` is set, exact IEEE rounding (fast-math forbidden), and ``-Xptxas -v`` parser
     (:func:`parse_ptxas_verbose`).
  2. ``cuobjdump --dump-sass`` kernel family auditor (:func:`audit_so_sass_kernels` and pure-Python
     :func:`parse_cuobjdump_sass`) classifying compiled binaries from emitted SASS mnemonics
     (``OMMA``/``QMMA``/``HMMA``/``IMMA``/``F2FP``) and flagging duplicate symbols (Gate 75 Rule 8).
  3. Mac-side mock-header C++20/CUDA ``-fsyntax-only`` validator (:func:`check_cuda_source_syntax`).
  4. Exact Blackwell ``sm_120a`` ISA micro-probe (:data:`SM120A_PROBE_CU`, :data:`SM120A_PROBE_CPP`,
     :func:`run_sm120a_isa_probe`) verifying:
       - ``cvt.rn.satfinite.e2m1x2.f32`` nibble order and ties-to-even rounding + round-trip decode
         (``cvt.rn.f16x2.e2m1x2``, plus optional ``cvt.rn.bf16x2.e2m1x2`` when toolkit supports PTX 9.2+)
       - ``mma.sync.aligned...m16n8k64...kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3``
         with 1-hot ``SFA``/``SFB`` scale-byte impulse truth-table discovery and non-uniform ``16x8x64`` verify
       - ``mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32`` (FP8 E4M3FN)
       - ``mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32`` (INT8)
       - Non-blocking ``cutlass.cute.compile`` ``sm_120a`` diagnostic (:func:`probe_cute_dsl_sm120a_support`).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import argparse  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import inspect  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import sysconfig  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections.abc import Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.accuracy.gate71_blackwell_nvfp4_co_design import (  # noqa: E402
    _torch_cuda_paths,
)
from benchmarks.cluster import node_cards  # noqa: E402
from benchmarks.kernels._gate72_cublaslt_nvfp4 import (  # noqa: E402
    NVFP4_GROUP_SIZE,
    encode_e2m1_codes,
    pack_e2m1_nibbles,
    unpack_e2m1_nibbles,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from src.kernels._cute_common import (  # noqa: E402
    check_cute_device,
    cute_dsl_version,
    is_cute_dsl_available,
)

DEFAULT_ARCH = "sm_120a"
UE4M3_ONE_BYTE = 0x38  # +1.0 in UE4M3 / positive float8_e4m3fn
UE4M3_TWO_BYTE = 0x40  # +2.0 in UE4M3 / positive float8_e4m3fn

# All positive E2M1 representable values, exact ties-to-even midpoints, and saturation edge.
E2M1_PROBE_POS_VALUES: tuple[float, ...] = (
    0.0,
    0.25,
    0.5,
    0.75,
    1.0,
    1.25,
    1.5,
    1.75,
    2.0,
    2.5,
    3.0,
    3.5,
    4.0,
    5.0,
    6.0,
    10.0,
)

# Candidate PTX 8.7/8.8 instruction encodings for sm_120a NVFP4 m16n8k64 block-scaled MMA.
# Ordered with canonical CUTLASS/PTX 8.7 syntax first; probed via ptxas before nvcc compilation.
_NVFP4_MMA_PTX_CANDIDATES: tuple[tuple[int, str, str, bool], ...] = (
    (
        1,
        "kind_before_brace_h",
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, {sfa}, {h0, h1}, {sfb}, {h2, h3};",
        True,
    ),
    (
        2,
        "kind_before_bare_h",
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, sfa, {h0, h1}, sfb, {h2, h3};",
        True,
    ),
    (
        3,
        "shape_before_brace_h",
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, {sfa}, {h0, h1}, {sfb}, {h2, h3};",
        True,
    ),
    (
        4,
        "shape_before_bare_h",
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, sfa, {h0, h1}, sfb, {h2, h3};",
        True,
    ),
    (
        5,
        "kind_before_brace_imm",
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, {sfa}, {0, 0}, {sfb}, {0, 0};",
        False,
    ),
    (
        6,
        "kind_before_bare_imm",
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, sfa, {0, 0}, sfb, {0, 0};",
        False,
    ),
    (
        7,
        "shape_before_brace_imm",
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, {sfa}, {0, 0}, {sfb}, {0, 0};",
        False,
    ),
    (
        8,
        "shape_before_bare_imm",
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3}, sfa, {0, 0}, sfb, {0, 0};",
        False,
    ),
)

_FORBIDDEN_FAST_MATH_FLAGS: frozenset[str] = frozenset(
    {
        "--use_fast_math",
        "-use_fast_math",
        "--use-fast-math",
        "-ffast-math",
    }
)

_CUDA_PI_PASS1_RE = re.compile(
    r"^(extern\s+__DEVICE_FUNCTIONS_DECL__\s+__device_builtin__\s+"
    r"(?:double|float)\s+(?:sinpi|sinpif|cospi|cospif)\s*\([^;)]*\))\s*;",
    re.MULTILINE,
)
_CUDA_PI_PASS2_DECL_RE = re.compile(
    r"^(__func__\(\s*(?:double|float)\s+(?:sinpi|sinpif|cospi|cospif)\s*\([^;)]*\))\s*\)\s*;",
    re.MULTILINE,
)
_CUDA_PI_PASS2_DEF_RE = re.compile(
    r"^(__func__\(\s*(?:double|float)\s+(?:sinpi|sinpif|cospi|cospif)\s*\([^;)]*\))\s*\)(?=\s*\{)",
    re.MULTILINE,
)
_GLIBC241_GUARD = (
    "!(defined(_MATH_H) && defined(__GLIBC_USE_IEC_60559_FUNCS_EXT_C23) "
    "&& __GLIBC_USE_IEC_60559_FUNCS_EXT_C23)"
)


# ------------------------------------------------------------------ 1. CUDA C++20 Extension Compiler


def _is_under_home(path: Path) -> bool:
    parts = path.expanduser().parts
    return len(parts) >= 2 and parts[0] == "/" and parts[1] == "home"


def resolve_sm120a_cache_dir(cache_dir: Path | str | None = None) -> Path:
    """Resolve persistent cache directory for compiled ``sm_120a`` extensions.

    Uses ``TORCH_EXTENSIONS_DIR`` or ``SF_DATA/cache/gate75_sm120a_ext`` and never places build
    artifacts under ``/home`` when ``SF_DATA`` is set.
    """
    if cache_dir is not None:
        return Path(cache_dir)

    sf_data = os.environ.get("SF_DATA", "").strip()
    torch_ext = os.environ.get("TORCH_EXTENSIONS_DIR", "").strip()

    if torch_ext:
        torch_ext_path = Path(torch_ext)
        if not sf_data or not _is_under_home(torch_ext_path):
            return torch_ext_path / "gate75_sm120a_ext"
    if sf_data:
        return Path(sf_data) / "cache" / "gate75_sm120a_ext"
    if torch_ext:
        return Path(torch_ext) / "gate75_sm120a_ext"
    return Path(tempfile.gettempdir()) / f"gate75_sm120a_ext_{os.getuid()}"


def find_cuda_tool(tool_name: str) -> str | None:
    """Locate a CUDA binary (``nvcc``, ``ptxas``, ``cuobjdump``) via ``CUDA_HOME`` or ``PATH``."""
    candidates: list[Path] = []
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            candidates.append(Path(val) / "bin" / tool_name)
    try:
        from torch.utils.cpp_extension import CUDA_HOME

        if CUDA_HOME:
            candidates.append(Path(CUDA_HOME) / "bin" / tool_name)
    except Exception:
        pass

    for cand in candidates:
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return shutil.which(tool_name)


def _detect_nvcc_version(nvcc_bin: str) -> str:
    try:
        out = subprocess.check_output(
            [nvcc_bin, "--version"],
            text=True,
            stderr=subprocess.STDOUT,
            timeout=10,
        ).strip()
        m = re.search(r"release\s+([0-9]+\.[0-9]+)(?:,\s*V([0-9.]+))?", out)
        if m:
            return m.group(2) or m.group(1)
        return out.splitlines()[-1] if out else "unknown"
    except Exception:
        return str(torch.version.cuda or "unknown")


def compute_extension_cache_key(
    cu_source: str,
    cpp_source: str | None,
    cuda_version: str,
    torch_version: str,
    arch: str,
    extra_nvcc_flags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
) -> str:
    """Compute SHA-256 cache key over ``(source, cuda_version, torch_version, arch, flags)``."""
    h = hashlib.sha256()
    parts = [
        "gate75_sm120a_ext_v1",
        f"arch={arch}",
        f"cuda={cuda_version}",
        f"torch={torch_version}",
        f"flags={' '.join(extra_nvcc_flags)}",
        f"ldflags={' '.join(extra_ldflags)}",
        "---CU---",
        cu_source,
        "---CPP---",
        cpp_source or "",
    ]
    h.update("\n".join(parts).encode("utf-8"))
    return h.hexdigest()


_PTXAS_ENTRY_RE = re.compile(r"Compiling\s+entry\s+function\s+'([^']+)'(?:\s+for\s+'([^']+)')?")
_PTXAS_PROPS_RE = re.compile(r"Function\s+properties\s+for\s+(\S+)")
_PTXAS_SPILL_RE = re.compile(
    r"(\d+)\s+bytes\s+stack\s+frame,\s+(\d+)\s+bytes\s+spill\s+stores,\s+(\d+)\s+bytes\s+spill\s+loads"
)
_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers\b")
_PTXAS_BARRIERS_RE = re.compile(r"used\s+(\d+)\s+barriers\b")
_PTXAS_SMEM_RE = re.compile(r"(\d+)\s+bytes\s+smem(?:\[\d+\])?\b")
_PTXAS_CMEM_RE = re.compile(r"(\d+)\s+bytes\s+cmem(?:\[\d+\])?\b")


def parse_ptxas_verbose(stderr: str) -> dict[str, dict[str, int]]:
    """Parse ``nvcc -Xptxas -v`` output into per-kernel register, SMEM, and spill metrics.

    Returns ``{kernel_name: {"registers": int, "smem_bytes": int, "spill_stores": int,
    "spill_loads": int, "stack_frame_bytes": int, "cmem_bytes": int, "barriers": int}}``.
    """
    kernels: dict[str, dict[str, int]] = {}
    current_entry: str | None = None
    props_target: str | None = None

    for raw_line in stderr.splitlines():
        line = raw_line.strip()
        if not line:
            continue

        m_entry = _PTXAS_ENTRY_RE.search(line)
        if m_entry:
            current_entry = m_entry.group(1)
            props_target = None
            kernels.setdefault(
                current_entry,
                {
                    "registers": 0,
                    "smem_bytes": 0,
                    "spill_stores": 0,
                    "spill_loads": 0,
                    "stack_frame_bytes": 0,
                    "cmem_bytes": 0,
                    "barriers": 0,
                },
            )
            continue

        m_props = _PTXAS_PROPS_RE.search(line)
        if m_props:
            props_target = m_props.group(1).strip("'\"")
            continue

        m_spill = _PTXAS_SPILL_RE.search(line)
        if m_spill and current_entry is not None:
            # Associate stack/spill properties with the entry function only when matching (or unnamed).
            if props_target is None or props_target == current_entry:
                rec = kernels[current_entry]
                rec["stack_frame_bytes"] = int(m_spill.group(1))
                rec["spill_stores"] = int(m_spill.group(2))
                rec["spill_loads"] = int(m_spill.group(3))
            props_target = None
            continue

        m_regs = _PTXAS_REGS_RE.search(line)
        if m_regs and current_entry is not None:
            rec = kernels[current_entry]
            rec["registers"] = int(m_regs.group(1))
            m_bar = _PTXAS_BARRIERS_RE.search(line)
            if m_bar:
                rec["barriers"] = int(m_bar.group(1))
            m_smem = _PTXAS_SMEM_RE.search(line)
            if m_smem:
                rec["smem_bytes"] = int(m_smem.group(1))
            cmem_vals = [int(v) for v in _PTXAS_CMEM_RE.findall(line)]
            if cmem_vals:
                rec["cmem_bytes"] = sum(cmem_vals)

    return kernels


def _run_ptxas_snippet(ptxas_bin: str, ptx_src: str, arch: str = DEFAULT_ARCH) -> tuple[bool, str]:
    with tempfile.TemporaryDirectory(prefix="gate75_ptxas_") as tmpd:
        ptx_path = Path(tmpd) / "probe.ptx"
        cubin_path = Path(tmpd) / "probe.cubin"
        ptx_path.write_text(ptx_src, encoding="utf-8")
        proc = subprocess.run(
            [ptxas_bin, f"--gpu-name={arch}", str(ptx_path), "-o", str(cubin_path)],
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        msg = (proc.stderr or proc.stdout).strip()[:400]
        return proc.returncode == 0, msg


def probe_ptxas_sm120a_mnemonics(
    ptxas_bin: str | None = None,
    *,
    arch: str = DEFAULT_ARCH,
) -> dict[str, Any]:
    """Preflight tiny PTX snippets against ``ptxas --gpu-name=sm_120a`` before ``nvcc`` compilation.

    Detects exact toolkit support for ``cvt.rn.bf16x2.e2m1x2`` (PTX 9.2+ vs CUDA 12.9 PTX 8.8),
    the exact accepted operand syntax for ``m16n8k64`` block-scaled NVFP4 MMA, and ``.satfinite``
    placement for INT8 ``m16n8k32``.
    """
    tool = ptxas_bin or find_cuda_tool("ptxas")
    if not tool:
        return {
            "ptxas_available": False,
            "ptxas_path": None,
            "ptxas_version": None,
            "arch": arch,
            "ptx_version": None,
            "cvt_e2m1x2_f32": False,
            "cvt_f16x2_e2m1x2": False,
            "cvt_bf16x2_e2m1x2": False,
            "nvfp4_mma_variant_id": 1,
            "nvfp4_mma_variant_name": None,
            "fp8_mma_m16n8k32": False,
            "int8_mma_sat_after": False,
            "errors": {"ptxas": "ptxas not found"},
        }

    try:
        ver_str = subprocess.check_output(
            [tool, "--version"], text=True, stderr=subprocess.STDOUT, timeout=10
        ).strip()
    except Exception as exc:
        ver_str = f"error: {type(exc).__name__}: {exc}"

    ptx_ver: str | None = None
    errors: dict[str, str] = {}
    for cand_ver in ("8.8", "8.7", "8.6"):
        ok, err = _run_ptxas_snippet(
            tool,
            f".version {cand_ver}\n.target {arch}\n.address_size 64\n.visible .entry _noop() {{ ret; }}\n",
            arch=arch,
        )
        if ok:
            ptx_ver = cand_ver
            break
        errors[f"ptx_{cand_ver}"] = err

    if ptx_ver is None:
        return {
            "ptxas_available": True,
            "ptxas_path": tool,
            "ptxas_version": ver_str,
            "arch": arch,
            "ptx_version": None,
            "cvt_e2m1x2_f32": False,
            "cvt_f16x2_e2m1x2": False,
            "cvt_bf16x2_e2m1x2": False,
            "nvfp4_mma_variant_id": 1,
            "nvfp4_mma_variant_name": None,
            "fp8_mma_m16n8k32": False,
            "int8_mma_sat_after": False,
            "errors": errors,
        }

    hdr = f".version {ptx_ver}\n.target {arch}\n.address_size 64\n"

    cvt_enc_ok, cvt_enc_err = _run_ptxas_snippet(
        tool,
        hdr
        + ".visible .entry _p_enc(.param .u64 out) {\n"
        + "  .reg .f32 f0, f1; .reg .b8 b0; .reg .b16 h0; .reg .u64 p;\n"
        + "  ld.param.u64 p, [out]; mov.f32 f0, 0f3f800000; mov.f32 f1, 0f40000000;\n"
        + "  cvt.rn.satfinite.e2m1x2.f32 b0, f0, f1;\n"
        + "  mov.b16 h0, {b0, b0}; st.global.u16 [p], h0; ret;\n}\n",
        arch=arch,
    )
    if not cvt_enc_ok:
        errors["cvt_e2m1x2_f32"] = cvt_enc_err

    cvt_f16_ok, cvt_f16_err = _run_ptxas_snippet(
        tool,
        hdr
        + ".visible .entry _p_f16(.param .u64 out) {\n"
        + "  .reg .b16 h0; .reg .b8 b0, b1; .reg .b32 r0; .reg .u64 p;\n"
        + "  ld.param.u64 p, [out]; mov.b16 h0, 0x25; mov.b16 {b0, b1}, h0;\n"
        + "  cvt.rn.f16x2.e2m1x2 r0, b0; st.global.u32 [p], r0; ret;\n}\n",
        arch=arch,
    )
    if not cvt_f16_ok:
        errors["cvt_f16x2_e2m1x2"] = cvt_f16_err

    cvt_bf16_ok, cvt_bf16_err = _run_ptxas_snippet(
        tool,
        hdr
        + ".visible .entry _p_bf16(.param .u64 out) {\n"
        + "  .reg .b16 h0; .reg .b8 b0, b1; .reg .b32 r0; .reg .u64 p;\n"
        + "  ld.param.u64 p, [out]; mov.b16 h0, 0x25; mov.b16 {b0, b1}, h0;\n"
        + "  cvt.rn.bf16x2.e2m1x2 r0, b0; st.global.u32 [p], r0; ret;\n}\n",
        arch=arch,
    )
    if not cvt_bf16_ok:
        errors["cvt_bf16x2_e2m1x2"] = cvt_bf16_err

    nvfp4_var_id = 1
    nvfp4_var_name: str | None = None
    nvfp4_errors: dict[str, str] = {}
    for var_id, var_name, inst_str, uses_h in _NVFP4_MMA_PTX_CANDIDATES:
        h_decl = ".reg .u16 h0, h1, h2, h3; mov.u16 h0, 0; mov.u16 h1, 0; mov.u16 h2, 0; mov.u16 h3, 0;\n" if uses_h else ""
        src = (
            hdr
            + ".visible .entry _p_nvfp4(.param .u64 out) {\n"
            + "  .reg .f32 f0, f1, f2, f3; .reg .b32 a0, a1, a2, a3, b0, b1, sfa, sfb; .reg .u64 p;\n"
            + f"  {h_decl}"
            + "  ld.param.u64 p, [out];\n"
            + "  mov.f32 f0, 0f00000000; mov.f32 f1, 0f00000000; mov.f32 f2, 0f00000000; mov.f32 f3, 0f00000000;\n"
            + "  mov.b32 a0, 0; mov.b32 a1, 0; mov.b32 a2, 0; mov.b32 a3, 0;\n"
            + "  mov.b32 b0, 0; mov.b32 b1, 0; mov.b32 sfa, 0x38383838; mov.b32 sfb, 0x38383838;\n"
            + f"  {inst_str}\n"
            + "  st.global.f32 [p], f0; ret;\n}\n"
        )
        ok, err = _run_ptxas_snippet(tool, src, arch=arch)
        if ok:
            nvfp4_var_id = var_id
            nvfp4_var_name = var_name
            break
        nvfp4_errors[var_name] = err
    if nvfp4_var_name is None:
        errors["mma_nvfp4_m16n8k64"] = json.dumps(nvfp4_errors)[:400]

    fp8_ok, fp8_err = _run_ptxas_snippet(
        tool,
        hdr
        + ".visible .entry _p_fp8(.param .u64 out) {\n"
        + "  .reg .f32 f0, f1, f2, f3; .reg .b32 a0, a1, a2, a3, b0, b1; .reg .u64 p;\n"
        + "  ld.param.u64 p, [out];\n"
        + "  mov.f32 f0, 0f00000000; mov.f32 f1, 0f00000000; mov.f32 f2, 0f00000000; mov.f32 f3, 0f00000000;\n"
        + "  mov.b32 a0, 0; mov.b32 a1, 0; mov.b32 a2, 0; mov.b32 a3, 0; mov.b32 b0, 0; mov.b32 b1, 0;\n"
        + "  mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32 "
        + "{f0, f1, f2, f3}, {a0, a1, a2, a3}, {b0, b1}, {f0, f1, f2, f3};\n"
        + "  st.global.f32 [p], f0; ret;\n}\n",
        arch=arch,
    )
    if not fp8_ok:
        errors["mma_fp8_m16n8k32"] = fp8_err

    int8_sat_before_ok, int8_err0 = _run_ptxas_snippet(
        tool,
        hdr
        + ".visible .entry _p_i8(.param .u64 out) {\n"
        + "  .reg .s32 d0, d1, d2, d3; .reg .b32 a0, a1, a2, a3, b0, b1; .reg .u64 p;\n"
        + "  ld.param.u64 p, [out];\n"
        + "  mov.s32 d0, 0; mov.s32 d1, 0; mov.s32 d2, 0; mov.s32 d3, 0;\n"
        + "  mov.b32 a0, 0; mov.b32 a1, 0; mov.b32 a2, 0; mov.b32 a3, 0; mov.b32 b0, 0; mov.b32 b1, 0;\n"
        + "  mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        + "{d0, d1, d2, d3}, {a0, a1, a2, a3}, {b0, b1}, {d0, d1, d2, d3};\n"
        + "  st.global.s32 [p], d0; ret;\n}\n",
        arch=arch,
    )
    int8_sat_after = False
    if not int8_sat_before_ok:
        int8_sat_after_ok, int8_err1 = _run_ptxas_snippet(
            tool,
            hdr
            + ".visible .entry _p_i8b(.param .u64 out) {\n"
            + "  .reg .s32 d0, d1, d2, d3; .reg .b32 a0, a1, a2, a3, b0, b1; .reg .u64 p;\n"
            + "  ld.param.u64 p, [out];\n"
            + "  mov.s32 d0, 0; mov.s32 d1, 0; mov.s32 d2, 0; mov.s32 d3, 0;\n"
            + "  mov.b32 a0, 0; mov.b32 a1, 0; mov.b32 a2, 0; mov.b32 a3, 0; mov.b32 b0, 0; mov.b32 b1, 0;\n"
            + "  mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
            + "{d0, d1, d2, d3}, {a0, a1, a2, a3}, {b0, b1}, {d0, d1, d2, d3};\n"
            + "  st.global.s32 [p], d0; ret;\n}\n",
            arch=arch,
        )
        if int8_sat_after_ok:
            int8_sat_after = True
        else:
            errors["mma_int8_m16n8k32"] = f"before={int8_err0} | after={int8_err1}"

    return {
        "ptxas_available": True,
        "ptxas_path": tool,
        "ptxas_version": ver_str,
        "arch": arch,
        "ptx_version": ptx_ver,
        "cvt_e2m1x2_f32": cvt_enc_ok,
        "cvt_f16x2_e2m1x2": cvt_f16_ok,
        "cvt_bf16x2_e2m1x2": cvt_bf16_ok,
        "nvfp4_mma_variant_id": nvfp4_var_id,
        "nvfp4_mma_variant_name": nvfp4_var_name,
        "fp8_mma_m16n8k32": fp8_ok,
        "int8_mma_sat_after": int8_sat_after,
        "int8_mma_m16n8k32": bool(int8_sat_before_ok or int8_sat_after),
        "errors": errors,
    }


def _collect_cuda_and_torch_paths(nvcc_bin: str) -> tuple[list[str], list[str], list[str]]:
    """Return ``(cuda_inc_dirs, all_inc_dirs, lib_dirs)`` for direct ``nvcc`` + ``g++`` builds."""
    from torch.utils.cpp_extension import include_paths, library_paths

    cuda_inc: list[str] = []
    all_inc: list[str] = []
    lib_dirs: list[str] = []

    def _add_dir(dst: list[str], path_str: str | None) -> None:
        if path_str and Path(path_str).is_dir() and path_str not in dst:
            dst.append(path_str)

    nvcc_root = Path(nvcc_bin).resolve().parent.parent
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            _add_dir(cuda_inc, str(Path(val) / "include"))
    _add_dir(cuda_inc, str(nvcc_root / "include"))

    py_inc = sysconfig.get_path("include")
    _add_dir(all_inc, py_inc)
    for p in _torch_cuda_paths(include_paths):
        _add_dir(all_inc, p)
    for p in cuda_inc:
        _add_dir(all_inc, p)

    # Put PyTorch's library dirs ahead of Spack CUDA_HOME/lib64 (matching _gate72_cublaslt_nvfp4.py).
    for lp in _torch_cuda_paths(library_paths):
        _add_dir(lib_dirs, lp)
    for env_key in ("CUDA_HOME", "CUDA_PATH"):
        val = os.environ.get(env_key, "").strip()
        if val:
            _add_dir(lib_dirs, str(Path(val) / "lib64"))
    _add_dir(lib_dirs, str(nvcc_root / "lib64"))

    return cuda_inc, all_inc, lib_dirs


def _detect_glibc_version() -> tuple[int, int] | None:
    """Return ``(major, minor)`` glibc version on Linux, or ``None`` on non-glibc hosts."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        raw = os.confstr("CS_GNU_LIBC_VERSION")
    except (AttributeError, OSError, ValueError):
        raw = None
    if raw:
        m = re.search(r"(\d+)\.(\d+)", str(raw))
        if m:
            return int(m.group(1)), int(m.group(2))
    return None


def _host_mathcalls_declares_cospi() -> bool:
    """Check whether system glibc ``bits/mathcalls.h`` declares C23 ``cospi``/``sinpi``."""
    for p in (
        Path("/usr/include/x86_64-linux-gnu/bits/mathcalls.h"),
        Path("/usr/include/aarch64-linux-gnu/bits/mathcalls.h"),
        Path("/usr/include/bits/mathcalls.h"),
    ):
        try:
            if p.is_file() and "cospi" in p.read_text(encoding="utf-8", errors="ignore"):
                return True
        except OSError:
            continue
    return False


def patch_cuda_math_functions_h_for_glibc241(text: str) -> tuple[str, int]:
    """Patch CUDA <=12.9.0 ``crt/math_functions.h`` for glibc 2.41+ C23 ``cospi``/``sinpi`` ``noexcept``.

    Adds ``noexcept (true)`` to the Pass 1 (``__CUDACC__``) prototypes for ``sinpi``, ``sinpif``,
    ``cospi``, ``cospif`` and guards/annotates the Pass 2 (``!__CUDACC__``) host prototypes so
    neither ``cudafe++`` nor host ``g++`` clashes with ``bits/mathcalls.h``.
    """
    patched, n_pass1 = _CUDA_PI_PASS1_RE.subn(r"\1 noexcept (true);", text)
    if n_pass1 == 0:
        return text, 0

    def _repl_pass2(match: re.Match[str]) -> str:
        sig = match.group(1)
        if "noexcept" in sig:
            return match.group(0)
        return (
            f"#if {_GLIBC241_GUARD}\n"
            "#ifdef __cplusplus\n"
            f'extern "C" {sig} noexcept (true));\n'
            "#else\n"
            f"{sig});\n"
            "#endif\n"
            "#endif"
        )

    patched, n_pass2 = _CUDA_PI_PASS2_DECL_RE.subn(_repl_pass2, patched)
    return patched, n_pass1 + n_pass2


def _find_matching_brace(text: str, open_idx: int) -> int:
    """Find the index of the ``}`` matching ``text[open_idx] == '{'`` (skipping comments/strings)."""
    depth = 0
    i = open_idx
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            i = n if nl < 0 else nl + 1
            continue
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            end = text.find("*/", i + 2)
            i = n if end < 0 else end + 2
            continue
        if ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
        i += 1
    return -1


def patch_cuda_math_functions_hpp_for_glibc241(text: str) -> tuple[str, int]:
    """Patch CUDA <=12.9.0 ``crt/math_functions.hpp`` Pass 2 host definitions for ``sinpi``/``cospi``."""
    matches = list(_CUDA_PI_PASS2_DEF_RE.finditer(text))
    if not matches:
        return text, 0

    out = text
    patched_count = 0
    for match in reversed(matches):
        sig = match.group(1)
        if "noexcept" in sig:
            continue
        open_idx = out.find("{", match.end())
        if open_idx < 0:
            continue
        close_idx = _find_matching_brace(out, open_idx)
        if close_idx < 0:
            continue
        body = out[open_idx : close_idx + 1]
        replacement = (
            f"#if {_GLIBC241_GUARD}\n"
            "#ifdef __cplusplus\n"
            f'extern "C" {sig} noexcept (true))\n'
            "#else\n"
            f"{sig})\n"
            "#endif\n"
            f"{body}\n"
            "#endif"
        )
        out = out[: match.start()] + replacement + out[close_idx + 1 :]
        patched_count += 1
    return out, patched_count


def prepare_cuda_glibc241_compat_inc(
    build_dir: Path,
    cuda_inc_dirs: Sequence[str],
    *,
    force: bool = False,
) -> Path | None:
    """Create a user-space CUDA include overlay in ``build_dir`` when CUDA <=12.9.0 meets glibc 2.41+.

    Never modifies system or Spack headers. Copies ``cuda_runtime.h``, ``crt/common_functions.h``,
    and ``crt/host_runtime.h`` alongside patched ``crt/math_functions.h`` and
    ``crt/math_functions.hpp``, symlinking all other ``crt/*`` sibling headers so quoted
    ``#include`` directives inside ``cuda_runtime.h`` and ``crt/host_runtime.h`` resolve cleanly
    through the overlay in both ``cudafe++`` and host ``g++`` passes.
    """
    if not force:
        glibc_ver = _detect_glibc_version()
        glibc_241_plus = glibc_ver is not None and glibc_ver >= (2, 41)
        if not (glibc_241_plus or (sys.platform.startswith("linux") and _host_mathcalls_declares_cospi())):
            return None

    src_inc: Path | None = None
    for d in cuda_inc_dirs:
        cand = Path(d)
        if (cand / "cuda_runtime.h").is_file() and (cand / "crt" / "math_functions.h").is_file():
            src_inc = cand.resolve()
            break
    if src_inc is None:
        return None

    orig_math_h = (src_inc / "crt" / "math_functions.h").read_text(encoding="utf-8")
    patched_math_h, n_h = patch_cuda_math_functions_h_for_glibc241(orig_math_h)
    if n_h == 0:
        return None

    compat_dir = build_dir / "cuda_compat_inc"
    compat_crt = compat_dir / "crt"
    if compat_dir.exists():
        shutil.rmtree(compat_dir)
    compat_crt.mkdir(parents=True, exist_ok=True)

    # Real copies for top-level entry headers so relative #include "..." stays inside compat_dir.
    (compat_dir / "cuda_runtime.h").write_bytes((src_inc / "cuda_runtime.h").read_bytes())

    src_crt = src_inc / "crt"
    real_copy_names = {"common_functions.h", "host_runtime.h"}
    for entry in sorted(src_crt.iterdir(), key=lambda p: p.name):
        dst = compat_crt / entry.name
        if entry.name == "math_functions.h":
            dst.write_text(patched_math_h, encoding="utf-8")
        elif entry.name == "math_functions.hpp":
            orig_hpp = entry.read_text(encoding="utf-8")
            patched_hpp, _ = patch_cuda_math_functions_hpp_for_glibc241(orig_hpp)
            dst.write_text(patched_hpp, encoding="utf-8")
        elif entry.name in real_copy_names and entry.is_file():
            dst.write_bytes(entry.read_bytes())
        else:
            os.symlink(entry.resolve(), dst)

    return compat_dir


def _nvcc_arch_flags(arch: str) -> list[str]:
    """Return explicit ``-gencode`` flags so ``sm_120a`` preserves ``compute_120a`` virtual PTX target.

    Passing ``-arch=sm_120a`` to CUDA 12.9 ``nvcc`` emits ``compute_120`` (dropping the ``a`` suffix)
    which makes ``ptxas`` reject ``.e2m1x2`` and ``kind::mxf4nvf4.block_scale`` instructions.
    """
    a = arch.strip()
    if a.startswith("sm_"):
        return [f"-gencode=arch=compute_{a[3:]},code={a}"]
    return [f"-arch={a}"]


def compile_sm120a_cuda_extension(
    name: str,
    cu_source: str,
    *,
    cpp_source: str | None = None,
    arch: str = DEFAULT_ARCH,
    extra_nvcc_flags: Sequence[str] = (),
    extra_ldflags: Sequence[str] = (),
    cache_dir: Path | str | None = None,
    force_rebuild: bool = False,
    require_cuda_device: bool = True,
) -> tuple[Any, dict[str, Any]]:
    """Compile and load a self-contained ``sm_120a`` CUDA C++20 PyTorch extension without ``ninja``.

    Supports either a two-file ``(.cu, .cpp)`` split (recommended so ``nvcc`` never parses
    PyTorch/pybind11 templates under ``-std=c++20``) or a single self-contained ``.cu`` file.
    Caches the compiled ``.so`` and ``-Xptxas -v`` metadata by SHA-256 of
    ``(source, cuda_version, torch_version, arch, flags)``. Fails fast when CUDA or ``nvcc`` is
    unavailable; never falls back to CPU.
    """
    for flag in extra_nvcc_flags:
        f_norm = flag.strip().split("=")[0]
        if f_norm in _FORBIDDEN_FAST_MATH_FLAGS:
            raise ValueError(
                f"Fast-math flag {flag!r} is forbidden for Gate 75 sm_120a extensions; exact IEEE rounding is required"
            )

    if require_cuda_device and not torch.cuda.is_available():
        raise RuntimeError(
            "compile_sm120a_cuda_extension requires an active CUDA GPU (torch.cuda.is_available() is False; no CPU fallback)"
        )

    nvcc_bin = find_cuda_tool("nvcc")
    if not nvcc_bin:
        raise RuntimeError("nvcc not found in CUDA_HOME, CUDA_PATH, or PATH; cannot compile sm_120a CUDA extension")

    cxx_bin = shutil.which("g++") or shutil.which("clang++") or shutil.which("c++")
    if not cxx_bin:
        raise RuntimeError("No C++ host compiler/linker (g++/clang++/c++) found on PATH")

    cuda_ver = _detect_nvcc_version(nvcc_bin)
    torch_ver = str(torch.__version__)
    digest = compute_extension_cache_key(
        cu_source=cu_source,
        cpp_source=cpp_source,
        cuda_version=cuda_ver,
        torch_version=torch_ver,
        arch=arch,
        extra_nvcc_flags=extra_nvcc_flags,
        extra_ldflags=extra_ldflags,
    )
    safe_name = re.sub(r"[^0-9A-Za-z_]", "_", name)
    mod_name = f"{safe_name}_{digest[:12]}"
    ext_suffix = sysconfig.get_config_var("EXT_SUFFIX") or ".so"

    cache_root = resolve_sm120a_cache_dir(cache_dir)
    build_dir = cache_root / f"{safe_name}_{digest[:16]}"
    build_dir.mkdir(parents=True, exist_ok=True)
    so_path = build_dir / f"{mod_name}{ext_suffix}"
    meta_path = build_dir / "build_meta.json"

    if not force_rebuild and so_path.is_file() and meta_path.is_file():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        meta["cache_hit"] = True
        spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
        if spec is None or spec.loader is None:
            raise RuntimeError(f"Failed to load cached extension module from {so_path}")
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        return mod, meta

    cuda_inc, all_inc, lib_dirs = _collect_cuda_and_torch_paths(nvcc_bin)
    abi_flag = 1 if bool(getattr(torch._C, "_GLIBCXX_USE_CXX11_ABI", True)) else 0

    cu_path = build_dir / f"{mod_name}_kern.cu"
    cu_obj_path = build_dir / f"{mod_name}_kern.o"
    cu_path.write_text(cu_source, encoding="utf-8")

    cpp_path: Path | None = None
    if cpp_source is not None:
        cpp_path = build_dir / f"{mod_name}_bind.cpp"
        cpp_path.write_text(cpp_source, encoding="utf-8")

    compat_inc_dir = prepare_cuda_glibc241_compat_inc(build_dir, cuda_inc)

    # Note: nvcc rejects "--use_fast_math=false" (boolean flag); omit --use_fast_math and pin IEEE flags explicitly.
    nvcc_cmd = [
        nvcc_bin,
        *_nvcc_arch_flags(arch),
        "-O3",
        "-std=c++20",
        "--ftz=false",
        "--prec-div=true",
        "--prec-sqrt=true",
        "-Xptxas",
        "-v",
        "--expt-relaxed-constexpr",
        "-Xcompiler",
        "-fPIC",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi_flag}",
        *extra_nvcc_flags,
    ]
    if compat_inc_dir is not None:
        # GCC searches -iquote BEFORE all -I dirs (including nvcc.profile's INCLUDES) for
        # -include cuda_runtime.h and #include "crt/host_runtime.h"; -I covers angle-bracket includes.
        nvcc_cmd.extend(["-Xcompiler", "-iquote", "-Xcompiler", str(compat_inc_dir)])
    if cpp_source is None:
        nvcc_cmd.append(f"-DTORCH_EXTENSION_NAME={mod_name}")
        nvcc_inc = ([str(compat_inc_dir)] if compat_inc_dir is not None else []) + all_inc
    else:
        nvcc_inc = ([str(compat_inc_dir)] if compat_inc_dir is not None else []) + cuda_inc
    nvcc_cmd.extend(f"-I{d}" for d in nvcc_inc)
    nvcc_cmd.extend(["-c", str(cu_path), "-o", str(cu_obj_path)])

    t0 = time.perf_counter()
    nvcc_proc = subprocess.run(nvcc_cmd, capture_output=True, text=True, check=False, timeout=240)
    if nvcc_proc.returncode != 0:
        err_out = (nvcc_proc.stderr or nvcc_proc.stdout).strip()[:4000]
        raise RuntimeError(f"nvcc compilation failed (rc={nvcc_proc.returncode}) for {arch}:\n{err_out}")

    ptxas_combined = (nvcc_proc.stderr or "") + "\n" + (nvcc_proc.stdout or "")
    ptxas_info = parse_ptxas_verbose(ptxas_combined)

    tmp_so_path = build_dir / f".{mod_name}.{os.getpid()}.tmp{ext_suffix}"
    link_cmd = [
        cxx_bin,
        "-shared",
        "-fPIC",
        "-O3",
        "-std=c++20",
        f"-D_GLIBCXX_USE_CXX11_ABI={abi_flag}",
        f"-DTORCH_EXTENSION_NAME={mod_name}",
        *[f"-I{d}" for d in all_inc],
        *([str(cpp_path)] if cpp_path is not None else []),
        str(cu_obj_path),
        "-o",
        str(tmp_so_path),
        *[f"-L{d}" for d in lib_dirs],
        *[f"-Wl,-rpath,{d}" for d in lib_dirs],
        "-lc10",
        "-lc10_cuda",
        "-ltorch",
        "-ltorch_cpu",
        "-ltorch_cuda",
        "-ltorch_python",
        "-lcudart",
        *extra_ldflags,
    ]
    link_proc = subprocess.run(link_cmd, capture_output=True, text=True, check=False, timeout=180)
    if link_proc.returncode != 0:
        tmp_so_path.unlink(missing_ok=True)
        err_out = (link_proc.stderr or link_proc.stdout).strip()[:4000]
        raise RuntimeError(f"C++ link failed (rc={link_proc.returncode}):\n{err_out}")

    os.replace(tmp_so_path, so_path)
    compile_s = round(time.perf_counter() - t0, 3)

    meta: dict[str, Any] = {
        "name": name,
        "module_name": mod_name,
        "arch": arch,
        "sha256": digest,
        "so_path": str(so_path),
        "build_dir": str(build_dir),
        "nvcc_path": nvcc_bin,
        "nvcc_version": cuda_ver,
        "cxx_path": cxx_bin,
        "torch_version": torch_ver,
        "nvcc_cmd": nvcc_cmd,
        "link_cmd": link_cmd,
        "cuda_glibc241_compat_inc": str(compat_inc_dir) if compat_inc_dir is not None else None,
        "ptxas_verbose": ptxas_info,
        "ptxas_stderr": ptxas_combined.strip()[:4000],
        "compile_seconds": compile_s,
        "cache_hit": False,
    }
    meta_path.write_text(json.dumps(meta, indent=2, sort_keys=True), encoding="utf-8")

    spec = importlib.util.spec_from_file_location(mod_name, str(so_path))
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not load compiled extension module from {so_path}")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod, meta


# ------------------------------------------------------------------ 2. cuobjdump SASS Kernel Auditor


_SASS_ARCH_EQ_RE = re.compile(r"^\s*arch\s*=\s*([A-Za-z0-9_]+)\s*$")
_SASS_CODE_FOR_RE = re.compile(r"^\s*code\s+for\s+([A-Za-z0-9_]+)\s*$")
_SASS_FUNC_RE = re.compile(r"^\s*Function\s*:\s*(\S+)\s*$")
_SASS_INST_RE = re.compile(
    r"^\s*/\*[0-9a-fA-F]+\*/\s+(?:\{\s*)?(?:@!?U?P\d+\s+)?([A-Z][A-Z0-9_]*(?:\.[A-Z0-9_]+)*)\b"
)
_CVT_AUX_OPCODES: frozenset[str] = frozenset({"F2FP", "FP2F", "QSPC", "CGA", "I2FP", "F2I", "I2F", "F2F"})


def _is_mma_opcode(base_op: str) -> bool:
    return base_op.endswith("MMA") and len(base_op) >= 4


def parse_cuobjdump_sass(text: str) -> dict[str, Any]:
    """Parse ``cuobjdump --dump-sass`` output into per-kernel SASS MMA classifications.

    Implements Gate 75 Rule 8: classifies each kernel solely from emitted SASS instructions
    (``OMMA``, ``QMMA``, ``QGMMA``, ``HMMA``, ``IMMA``, ``DMMA``, ``BMMA``, ``GMMA``/``HGMMA``,
    ``UTCMMA``/``UTCQMMA``/``UTCOMMA`` plus FP4/FP8 ``F2FP``/``QSPC``/``CGA`` helpers) rather
    than architecture tags, and explicitly flags duplicate kernel binaries.
    """
    current_arch = "unknown"
    entries: list[dict[str, Any]] = []
    cur: dict[str, Any] | None = None

    def _finish_cur() -> None:
        nonlocal cur
        if cur is None:
            return
        mma_ops = sorted(cur["_mma_counts"].keys())
        families = mma_ops if mma_ops else ["NON_MMA"]
        entries.append(
            {
                "symbol": cur["symbol"],
                "arch": cur["arch"],
                "instruction_count": cur["instruction_count"],
                "mma_opcodes": mma_ops,
                "mma_mnemonics": sorted(cur["_mma_mnemonics"]),
                "mma_counts": dict(sorted(cur["_mma_counts"].items())),
                "cvt_fp_mnemonics": sorted(cur["_cvt_mnemonics"]),
                "families": families,
            }
        )
        cur = None

    for line in text.splitlines():
        m_arch = _SASS_ARCH_EQ_RE.match(line)
        if m_arch:
            current_arch = m_arch.group(1)
            continue
        m_code = _SASS_CODE_FOR_RE.match(line)
        if m_code:
            _finish_cur()
            current_arch = m_code.group(1)
            continue
        m_fn = _SASS_FUNC_RE.match(line)
        if m_fn:
            _finish_cur()
            cur = {
                "symbol": m_fn.group(1),
                "arch": current_arch,
                "instruction_count": 0,
                "_mma_mnemonics": set(),
                "_mma_counts": {},
                "_cvt_mnemonics": set(),
            }
            continue

        if cur is None:
            continue

        m_inst = _SASS_INST_RE.match(line)
        if not m_inst:
            continue
        full_mnem = m_inst.group(1)
        base_op = full_mnem.split(".", 1)[0]
        cur["instruction_count"] += 1
        if _is_mma_opcode(base_op):
            cur["_mma_mnemonics"].add(full_mnem)
            cur["_mma_counts"][base_op] = cur["_mma_counts"].get(base_op, 0) + 1
        elif base_op in _CVT_AUX_OPCODES:
            cur["_cvt_mnemonics"].add(full_mnem)

    _finish_cur()

    occ_counts: dict[str, int] = {}
    arches_set: set[str] = set()
    all_mma_opcodes: set[str] = set()
    all_mma_mnemonics: set[str] = set()
    by_symbol: dict[str, dict[str, Any]] = {}

    for rec in entries:
        sym = rec["symbol"]
        occ_counts[sym] = occ_counts.get(sym, 0) + 1
        arches_set.add(rec["arch"])
        all_mma_opcodes.update(rec["mma_opcodes"])
        all_mma_mnemonics.update(rec["mma_mnemonics"])
        if sym not in by_symbol:
            by_symbol[sym] = {
                **rec,
                "occurrences": 1,
                "arches": [rec["arch"]],
            }
        else:
            existing = by_symbol[sym]
            existing["occurrences"] += 1
            if rec["arch"] not in existing["arches"]:
                existing["arches"].append(rec["arch"])
            existing["mma_opcodes"] = sorted(set(existing["mma_opcodes"]) | set(rec["mma_opcodes"]))
            existing["mma_mnemonics"] = sorted(set(existing["mma_mnemonics"]) | set(rec["mma_mnemonics"]))
            existing["cvt_fp_mnemonics"] = sorted(set(existing["cvt_fp_mnemonics"]) | set(rec["cvt_fp_mnemonics"]))
            existing["families"] = existing["mma_opcodes"] if existing["mma_opcodes"] else ["NON_MMA"]

    duplicate_symbols = sorted(sym for sym, cnt in occ_counts.items() if cnt > 1)
    return {
        "arches": sorted(arches_set),
        "kernel_count": len(entries),
        "unique_symbols": sorted(occ_counts.keys()),
        "duplicate_symbols": duplicate_symbols,
        "occurrences_by_symbol": dict(sorted(occ_counts.items())),
        "kernels": entries,
        "by_symbol": by_symbol,
        "all_mma_opcodes": sorted(all_mma_opcodes),
        "all_mma_mnemonics": sorted(all_mma_mnemonics),
    }


def audit_so_sass_kernels(
    so_path: str | Path,
    *,
    cuobjdump_bin: str | None = None,
) -> dict[str, Any]:
    """Run ``cuobjdump --dump-sass <so_path>`` and classify every kernel binary by SASS MMA family."""
    target = Path(so_path)
    if not target.is_file():
        raise FileNotFoundError(f"Compiled extension .so not found for SASS audit: {target}")

    tool = cuobjdump_bin or find_cuda_tool("cuobjdump")
    if not tool:
        return {
            "so_path": str(target),
            "cuobjdump_available": False,
            "cuobjdump_path": None,
            "error": "cuobjdump not found",
        }

    proc = subprocess.run(
        [tool, "--dump-sass", str(target)],
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    parsed = parse_cuobjdump_sass(proc.stdout or "")
    parsed["so_path"] = str(target)
    parsed["cuobjdump_available"] = True
    parsed["cuobjdump_path"] = tool
    parsed["returncode"] = int(proc.returncode)
    if proc.stderr and proc.stderr.strip():
        parsed["stderr_snippet"] = proc.stderr.strip()[:500]
    return parsed


# ------------------------------------------------------------------ 3. Mac-Side Mock-Header C++20/CUDA Syntax Check


def _strip_cpp_comments_and_strings(src: str) -> str:
    """Strip C/C++ comments and string/char literals for reliable brace/paren balance checking."""
    out: list[str] = []
    i = 0
    n = len(src)
    while i < n:
        ch = src[i]
        nxt = src[i + 1] if i + 1 < n else ""
        if ch == "/" and nxt == "/":
            i += 2
            while i < n and src[i] != "\n":
                i += 1
        elif ch == "/" and nxt == "*":
            i += 2
            while i + 1 < n and not (src[i] == "*" and src[i + 1] == "/"):
                i += 1
            i += 2
        elif ch in ('"', "'"):
            quote = ch
            i += 1
            while i < n:
                if src[i] == "\\" and i + 1 < n:
                    i += 2
                    continue
                if src[i] == quote:
                    i += 1
                    break
                i += 1
        else:
            out.append(ch)
            i += 1
    return "".join(out)


def _write_mock_cuda_headers(inc: Path) -> None:
    """Write minimal mock CUDA/PyTorch/pybind11 headers for Mac-side C++20 ``-fsyntax-only``."""
    (inc / "torch").mkdir(parents=True, exist_ok=True)
    (inc / "ATen" / "cuda").mkdir(parents=True, exist_ok=True)
    (inc / "c10" / "cuda").mkdir(parents=True, exist_ok=True)

    (inc / "cuda_runtime_api.h").write_text(
        """
#pragma once
#include <cstddef>
#include <cstdint>
#define CUDART_VERSION 12090
typedef int cudaError_t;
static constexpr cudaError_t cudaSuccess = 0;
typedef void* cudaStream_t;
typedef void* cudaEvent_t;
typedef enum cudaFuncAttribute {
    cudaFuncAttributeMaxDynamicSharedMemorySize = 8
} cudaFuncAttribute;
typedef enum cudaMemcpyKind {
    cudaMemcpyHostToDevice = 1,
    cudaMemcpyDeviceToHost = 2,
    cudaMemcpyDeviceToDevice = 3
} cudaMemcpyKind;
cudaError_t cudaGetLastError(void);
const char* cudaGetErrorString(cudaError_t);
cudaError_t cudaDeviceSynchronize(void);
cudaError_t cudaStreamSynchronize(cudaStream_t);
cudaError_t cudaMemcpy(void*, const void*, size_t, cudaMemcpyKind);
cudaError_t cudaMemset(void*, int, size_t);
template <typename T>
cudaError_t cudaFuncSetAttribute(T, cudaFuncAttribute, int) { return cudaSuccess; }
""",
        encoding="utf-8",
    )

    (inc / "cuda_runtime.h").write_text(
        """
#pragma once
#include <cuda_runtime_api.h>
#include <cmath>
#include <cstring>
#ifndef __global__
#define __global__
#endif
#ifndef __device__
#define __device__
#endif
#ifndef __host__
#define __host__
#endif
#ifndef __shared__
#define __shared__
#endif
#ifndef __constant__
#define __constant__
#endif
#ifndef __forceinline__
#define __forceinline__ inline
#endif
#ifndef __launch_bounds__
#define __launch_bounds__(...)
#endif
#ifndef __restrict__
#define __restrict__
#endif
struct uint3 { unsigned int x = 0, y = 0, z = 0; };
struct dim3 {
    unsigned int x = 1, y = 1, z = 1;
    constexpr dim3(unsigned int vx = 1, unsigned int vy = 1, unsigned int vz = 1) : x(vx), y(vy), z(vz) {}
};
struct float2 { float x = 0.0f, y = 0.0f; };
struct float4 { float x = 0.0f, y = 0.0f, z = 0.0f, w = 0.0f; };
static constexpr int warpSize = 32;
inline uint3 threadIdx{};
inline uint3 blockIdx{};
inline dim3 blockDim{};
inline dim3 gridDim{};
inline void __syncthreads() {}
inline void __syncwarp(unsigned int = 0xffffffffu) {}
template <typename T> inline T __ldg(const T* ptr) { return *ptr; }
template <typename T> inline T __shfl_sync(unsigned int, T val, int, int = 32) { return val; }
template <typename T> inline T __shfl_xor_sync(unsigned int, T val, int, int = 32) { return val; }
template <typename T> inline T __shfl_down_sync(unsigned int, T val, unsigned int, int = 32) { return val; }
inline unsigned int __ballot_sync(unsigned int, int) { return 0u; }
inline unsigned int __float_as_uint(float x) { unsigned int u = 0; std::memcpy(&u, &x, sizeof(u)); return u; }
inline float __uint_as_float(unsigned int u) { float x = 0.0f; std::memcpy(&x, &u, sizeof(x)); return x; }
inline int __float_as_int(float x) { int i = 0; std::memcpy(&i, &x, sizeof(i)); return i; }
inline float __int_as_float(int i) { float x = 0.0f; std::memcpy(&x, &i, sizeof(x)); return x; }
#ifndef RF_LAUNCH_KERNEL
#define RF_LAUNCH_KERNEL(kern, grid, block, smem, stream, ...) \\
    do { (void)(grid); (void)(block); (void)(smem); (void)(stream); kern(__VA_ARGS__); } while (0)
#endif
""",
        encoding="utf-8",
    )

    (inc / "cuda_fp16.h").write_text(
        """
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
struct __half_raw { unsigned short x = 0; };
struct __half {
    unsigned short x = 0;
    __half() = default;
    explicit __half(float v) : x(static_cast<unsigned short>(v)) {}
};
struct __half2 {
    __half x{};
    __half y{};
};
inline __half __ushort_as_half(unsigned short u) { __half h; h.x = u; return h; }
inline unsigned short __half_as_ushort(__half h) { return h.x; }
inline float __half2float(__half h) { return static_cast<float>(h.x); }
inline __half __float2half(float f) { return __half(f); }
inline __half __float2half_rn(float f) { return __half(f); }
inline __half2 __floats2half2_rn(float a, float b) { return __half2{__half(a), __half(b)}; }
inline float2 __half22float2(__half2 h) { return float2{__half2float(h.x), __half2float(h.y)}; }
inline float __low2float(__half2 h) { return __half2float(h.x); }
inline float __high2float(__half2 h) { return __half2float(h.y); }
""",
        encoding="utf-8",
    )

    (inc / "cuda_bf16.h").write_text(
        """
#pragma once
#include <cuda_runtime.h>
#include <cstdint>
struct __nv_bfloat16_raw { unsigned short x = 0; };
struct __nv_bfloat16 {
    unsigned short x = 0;
    __nv_bfloat16() = default;
    explicit __nv_bfloat16(float v) : x(static_cast<unsigned short>(v)) {}
};
struct __nv_bfloat162 {
    __nv_bfloat16 x{};
    __nv_bfloat16 y{};
};
inline __nv_bfloat16 __ushort_as_bfloat16(unsigned short u) { __nv_bfloat16 b; b.x = u; return b; }
inline unsigned short __bfloat16_as_ushort(__nv_bfloat16 b) { return b.x; }
inline float __bfloat162float(__nv_bfloat16 b) { return static_cast<float>(b.x); }
inline __nv_bfloat16 __float2bfloat16(float f) { return __nv_bfloat16(f); }
inline __nv_bfloat16 __float2bfloat16_rn(float f) { return __nv_bfloat16(f); }
inline __nv_bfloat162 __floats2bfloat162_rn(float a, float b) { return __nv_bfloat162{__nv_bfloat16(a), __nv_bfloat16(b)}; }
inline float __low2float(__nv_bfloat162 b) { return __bfloat162float(b.x); }
inline float __high2float(__nv_bfloat162 b) { return __bfloat162float(b.y); }
""",
        encoding="utf-8",
    )

    (inc / "cuda_fp8.h").write_text(
        """
#pragma once
#include <cuda_fp16.h>
#include <cstdint>
typedef uint8_t __nv_fp8_storage_t;
typedef uint16_t __nv_fp8x2_storage_t;
typedef uint32_t __nv_fp8x4_storage_t;
typedef enum __nv_saturation_t { __NV_NOSAT = 0, __NV_SATFINITE = 1 } __nv_saturation_t;
typedef enum __nv_fp8_interpretation_t { __NV_E4M3 = 0, __NV_E5M2 = 1 } __nv_fp8_interpretation_t;
struct __nv_fp8_e4m3 { __nv_fp8_storage_t __x = 0; };
struct __nv_fp8_e5m2 { __nv_fp8_storage_t __x = 0; };
inline __nv_fp8_storage_t __nv_cvt_float_to_fp8(float, __nv_saturation_t, __nv_fp8_interpretation_t) { return 0u; }
inline __half_raw __nv_cvt_fp8_to_halfraw(__nv_fp8_storage_t, __nv_fp8_interpretation_t) { return __half_raw{0}; }
""",
        encoding="utf-8",
    )

    (inc / "ATen" / "cuda" / "CUDAContext.h").write_text(
        """
#pragma once
#include <cuda_runtime_api.h>
namespace at { namespace cuda {
struct StreamWrap {
    operator cudaStream_t() const { return nullptr; }
    cudaStream_t stream() const { return nullptr; }
};
inline StreamWrap getCurrentCUDAStream() { return StreamWrap{}; }
} }
""",
        encoding="utf-8",
    )

    (inc / "c10" / "cuda" / "CUDAException.h").write_text(
        """
#pragma once
#define C10_CUDA_KERNEL_LAUNCH_CHECK() do {} while (0)
""",
        encoding="utf-8",
    )

    (inc / "torch" / "extension.h").write_text(
        """
#pragma once
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <stdexcept>
#include <string>
#include <vector>
#define TORCH_CHECK(cond, ...) do { if (!(cond)) throw std::runtime_error("TORCH_CHECK failed"); } while (0)
namespace c10 {
enum class ScalarType : int {
    Byte = 0, Char = 1, Short = 2, Int = 3, Long = 4, Half = 5, Float = 6, Double = 7, BFloat16 = 15, Float8_e4m3fn = 24
};
}
namespace torch {
using ScalarType = c10::ScalarType;
static constexpr ScalarType kUInt8 = ScalarType::Byte;
static constexpr ScalarType kInt8 = ScalarType::Char;
static constexpr ScalarType kInt16 = ScalarType::Short;
static constexpr ScalarType kInt32 = ScalarType::Int;
static constexpr ScalarType kInt64 = ScalarType::Long;
static constexpr ScalarType kFloat16 = ScalarType::Half;
static constexpr ScalarType kFloat32 = ScalarType::Float;
static constexpr ScalarType kBFloat16 = ScalarType::BFloat16;
static constexpr ScalarType kFloat8_e4m3fn = ScalarType::Float8_e4m3fn;
struct Device {};
struct TensorOptions {
    TensorOptions dtype(ScalarType) const { return *this; }
    TensorOptions device(Device) const { return *this; }
};
struct Tensor {
    bool is_cuda() const { return true; }
    bool is_contiguous() const { return true; }
    void* data_ptr() const { return nullptr; }
    template <typename T> T* data_ptr() const { return nullptr; }
    int64_t nbytes() const { return 0; }
    int64_t numel() const { return 0; }
    int64_t dim() const { return 0; }
    int64_t size(int64_t) const { return 0; }
    int64_t stride(int64_t) const { return 0; }
    ScalarType scalar_type() const { return kFloat32; }
    Device device() const { return Device{}; }
    TensorOptions options() const { return TensorOptions{}; }
};
inline Tensor empty(std::initializer_list<int64_t>, TensorOptions = {}) { return Tensor{}; }
inline Tensor zeros(std::initializer_list<int64_t>, TensorOptions = {}) { return Tensor{}; }
}
namespace py {
struct dict {
    struct proxy { template <typename T> proxy& operator=(T) { return *this; } };
    proxy operator[](const char*) { return proxy{}; }
};
struct module_ {
    template <typename F> void def(const char*, F) {}
    template <typename F> void def(const char*, F, const char*) {}
};
}
#define PYBIND11_MODULE(name, var) void _rf_init_##name(py::module_& var)
#ifndef TORCH_EXTENSION_NAME
#define TORCH_EXTENSION_NAME _rf_sm120a_stub
#endif
""",
        encoding="utf-8",
    )


def check_cuda_source_syntax(
    source: str,
    *,
    extra_defines: Sequence[str] = (),
    required_tokens: Sequence[str] = (),
    filename: str = "probe.cu",
) -> dict[str, Any]:
    """Check CUDA C++20 source syntax on Mac CPU via mock CUDA/PyTorch headers and ``-fsyntax-only``."""
    missing = [tok for tok in required_tokens if tok not in source]
    stripped = _strip_cpp_comments_and_strings(source)
    balanced_braces = stripped.count("{") == stripped.count("}")
    balanced_parens = stripped.count("(") == stripped.count(")")
    balanced_brackets = stripped.count("[") == stripped.count("]")
    if_count = len(re.findall(r"^\s*#(?:if|ifdef|ifndef)\b", source, flags=re.MULTILINE))
    endif_count = len(re.findall(r"^\s*#endif\b", source, flags=re.MULTILINE))
    balanced_pp = if_count == endif_count
    structural_ok = not missing and balanced_braces and balanced_parens and balanced_brackets and balanced_pp

    compiler = shutil.which("clang++") or shutil.which("g++") or shutil.which("c++")
    compiler_checked = False
    compiler_ok = False
    compiler_errors: list[str] = []
    compiler_warnings: list[str] = []

    if compiler:
        compiler_checked = True
        with tempfile.TemporaryDirectory(prefix="gate75_cuda_syntax_") as tmpd:
            inc = Path(tmpd) / "inc"
            _write_mock_cuda_headers(inc)
            src_file = Path(tmpd) / filename
            src_file.write_text(source, encoding="utf-8")
            cmd = [
                compiler,
                "-x",
                "c++",
                "-std=c++20",
                "-fsyntax-only",
                "-Wall",
                "-Wextra",
                "-Wno-unknown-pragmas",
                f"-I{inc}",
                *extra_defines,
                str(src_file),
            ]
            proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=30)
            out_txt = (proc.stderr or proc.stdout).strip()
            if proc.returncode == 0:
                compiler_ok = True
                if out_txt:
                    compiler_warnings.append(out_txt[:600])
            else:
                compiler_ok = False
                compiler_errors.append(out_txt[:1000])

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
        "compiler_warnings": compiler_warnings,
        "passed": bool(structural_ok and compiler_checked and compiler_ok),
    }


# ------------------------------------------------------------------ 4. Blackwell sm_120a ISA Micro-Probe Source


SM120A_PROBE_CU = r"""
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp8.h>
#include <cuda_runtime.h>
#include <cstdint>

#ifndef RF_NVFP4_MMA_VARIANT
#define RF_NVFP4_MMA_VARIANT 1
#endif

#ifndef RF_HAS_CVT_BF16X2_E2M1X2
#define RF_HAS_CVT_BF16X2_E2M1X2 0
#endif

#ifndef RF_INT8_SAT_AFTER
#define RF_INT8_SAT_AFTER 0
#endif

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

__device__ __forceinline__ uint32_t load_u32_le_bytes(const uint8_t* ptr) {
    return static_cast<uint32_t>(ptr[0]) |
           (static_cast<uint32_t>(ptr[1]) << 8) |
           (static_cast<uint32_t>(ptr[2]) << 16) |
           (static_cast<uint32_t>(ptr[3]) << 24);
}

__device__ __forceinline__ uint32_t load_s8x4_le(const int8_t* ptr) {
    return static_cast<uint32_t>(static_cast<uint8_t>(ptr[0])) |
           (static_cast<uint32_t>(static_cast<uint8_t>(ptr[1])) << 8) |
           (static_cast<uint32_t>(static_cast<uint8_t>(ptr[2])) << 16) |
           (static_cast<uint32_t>(static_cast<uint8_t>(ptr[3])) << 24);
}

__device__ __forceinline__ uint8_t ptx_cvt_e2m1x2_f32(float first_arg, float second_arg) {
#ifdef __CUDACC__
    uint16_t packed_u16 = 0u;
    asm volatile(
        "{\n\t"
        ".reg .b8 b0;\n\t"
        "cvt.rn.satfinite.e2m1x2.f32 b0, %1, %2;\n\t"
        "mov.b16 %0, {b0, b0};\n\t"
        "}\n"
        : "=h"(packed_u16)
        : "f"(first_arg), "f"(second_arg)
    );
    return static_cast<uint8_t>(packed_u16 & 0xFFu);
#else
    (void)first_arg;
    (void)second_arg;
    return 0u;
#endif
}

__device__ __forceinline__ uint32_t ptx_cvt_f16x2_e2m1x2(uint8_t packed) {
#ifdef __CUDACC__
    uint16_t in_u16 = static_cast<uint16_t>(packed);
    uint32_t out_f16x2 = 0u;
    asm volatile(
        "{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "mov.b16 {b0, b1}, %1;\n\t"
        "cvt.rn.f16x2.e2m1x2 %0, b0;\n\t"
        "}\n"
        : "=r"(out_f16x2)
        : "h"(in_u16)
    );
    return out_f16x2;
#else
    (void)packed;
    return 0u;
#endif
}

#if RF_HAS_CVT_BF16X2_E2M1X2
__device__ __forceinline__ uint32_t ptx_cvt_bf16x2_e2m1x2(uint8_t packed) {
#ifdef __CUDACC__
    uint16_t in_u16 = static_cast<uint16_t>(packed);
    uint32_t out_bf16x2 = 0u;
    asm volatile(
        "{\n\t"
        ".reg .b8 b0, b1;\n\t"
        "mov.b16 {b0, b1}, %1;\n\t"
        "cvt.rn.bf16x2.e2m1x2 %0, b0;\n\t"
        "}\n"
        : "=r"(out_bf16x2)
        : "h"(in_u16)
    );
    return out_bf16x2;
#else
    (void)packed;
    return 0u;
#endif
}
#endif

__device__ __forceinline__ void ptx_mma_nvfp4_m16n8k64(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4],
    uint32_t sfa,
    uint32_t sfb
) {
#ifdef __CUDACC__
    const uint16_t bid_a = 0u;
    const uint16_t tid_a = 0u;
    const uint16_t bid_b = 0u;
    const uint16_t tid_b = 0u;
#if RF_NVFP4_MMA_VARIANT == 1
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b)
    );
#elif RF_NVFP4_MMA_VARIANT == 2
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b)
    );
#elif RF_NVFP4_MMA_VARIANT == 3
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {%15, %16}, {%17}, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b)
    );
#elif RF_NVFP4_MMA_VARIANT == 4
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {%15, %16}, %17, {%18, %19};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "h"(bid_a), "h"(tid_a),
          "r"(sfb), "h"(bid_b), "h"(tid_b)
    );
#elif RF_NVFP4_MMA_VARIANT == 5
    (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
    asm volatile(
        "mma.sync.aligned.kind::mxf4nvf4.block_scale.scale_vec::4X.m16n8k64.row.col.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {0, 0}, {%15}, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "r"(sfb)
    );
#elif RF_NVFP4_MMA_VARIANT == 6
    (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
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
#elif RF_NVFP4_MMA_VARIANT == 7
    (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "{%14}, {0, 0}, {%15}, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "r"(sfb)
    );
#else
    (void)bid_a; (void)tid_a; (void)bid_b; (void)tid_b;
    asm volatile(
        "mma.sync.aligned.m16n8k64.row.col.kind::mxf4nvf4.block_scale.scale_vec::4X.f32.e2m1.e2m1.f32.ue4m3 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13}, "
        "%14, {0, 0}, %15, {0, 0};\n"
        : "=f"(d[0]), "=f"(d[1]), "=f"(d[2]), "=f"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]),
          "r"(sfa), "r"(sfb)
    );
#endif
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

__device__ __forceinline__ void ptx_mma_fp8_m16n8k32(
    float d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const float c[4]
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
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    (void)a;
    (void)b;
#endif
}

__device__ __forceinline__ void ptx_mma_int8_m16n8k32(
    int32_t d[4],
    const uint32_t a[4],
    const uint32_t b[2],
    const int32_t c[4]
) {
#ifdef __CUDACC__
#if RF_INT8_SAT_AFTER
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32.satfinite "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#else
    asm volatile(
        "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32 "
        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%10, %11, %12, %13};\n"
        : "=r"(d[0]), "=r"(d[1]), "=r"(d[2]), "=r"(d[3])
        : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]),
          "r"(b[0]), "r"(b[1]),
          "r"(c[0]), "r"(c[1]), "r"(c[2]), "r"(c[3])
    );
#endif
#else
    d[0] = c[0];
    d[1] = c[1];
    d[2] = c[2];
    d[3] = c[3];
    (void)a;
    (void)b;
#endif
}

}  // namespace

__global__ void probe_cvt_e2m1x2_kernel(
    const float* __restrict__ vals_first,
    const float* __restrict__ vals_second,
    uint8_t* __restrict__ out_packed,
    float* __restrict__ out_dec_f16_lo,
    float* __restrict__ out_dec_f16_hi,
    float* __restrict__ out_dec_bf16_lo,
    float* __restrict__ out_dec_bf16_hi,
    int n
) {
    const int idx = static_cast<int>(blockIdx.x * blockDim.x + threadIdx.x);
    if (idx >= n) return;

    const uint8_t packed = ptx_cvt_e2m1x2_f32(vals_first[idx], vals_second[idx]);
    out_packed[idx] = packed;

    const uint32_t f16x2 = ptx_cvt_f16x2_e2m1x2(packed);
    const __half h_lo = __ushort_as_half(static_cast<unsigned short>(f16x2 & 0xFFFFu));
    const __half h_hi = __ushort_as_half(static_cast<unsigned short>((f16x2 >> 16) & 0xFFFFu));
    out_dec_f16_lo[idx] = __half2float(h_lo);
    out_dec_f16_hi[idx] = __half2float(h_hi);

#if RF_HAS_CVT_BF16X2_E2M1X2
    const uint32_t bf16x2 = ptx_cvt_bf16x2_e2m1x2(packed);
    const __nv_bfloat16 b_lo = __ushort_as_bfloat16(static_cast<unsigned short>(bf16x2 & 0xFFFFu));
    const __nv_bfloat16 b_hi = __ushort_as_bfloat16(static_cast<unsigned short>((bf16x2 >> 16) & 0xFFFFu));
    out_dec_bf16_lo[idx] = __bfloat162float(b_lo);
    out_dec_bf16_hi[idx] = __bfloat162float(b_hi);
#else
    out_dec_bf16_lo[idx] = 0.0f;
    out_dec_bf16_hi[idx] = 0.0f;
#endif
}

__global__ void probe_mma_nvfp4_single_kernel(
    const uint8_t* __restrict__ a_packed,
    const uint8_t* __restrict__ b_packed,
    const uint32_t* __restrict__ sfa_lane_regs,
    const uint32_t* __restrict__ sfb_lane_regs,
    float* __restrict__ d_out
) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= 32) return;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    // A [16, 32] bytes = [16, 64] E2M1 nibbles; B [8, 32] bytes = col-major [64, 8] E2M1 nibbles.
    uint32_t a[4];
    a[0] = load_u32_le_bytes(a_packed + group_id * 32 + tid * 4);
    a[1] = load_u32_le_bytes(a_packed + (group_id + 8) * 32 + tid * 4);
    a[2] = load_u32_le_bytes(a_packed + group_id * 32 + 16 + tid * 4);
    a[3] = load_u32_le_bytes(a_packed + (group_id + 8) * 32 + 16 + tid * 4);

    uint32_t b[2];
    b[0] = load_u32_le_bytes(b_packed + group_id * 32 + tid * 4);
    b[1] = load_u32_le_bytes(b_packed + group_id * 32 + 16 + tid * 4);

    const float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ptx_mma_nvfp4_m16n8k64(d, a, b, c, sfa_lane_regs[lane], sfb_lane_regs[lane]);

    d_out[group_id * 8 + tid * 2] = d[0];
    d_out[group_id * 8 + tid * 2 + 1] = d[1];
    d_out[(group_id + 8) * 8 + tid * 2] = d[2];
    d_out[(group_id + 8) * 8 + tid * 2 + 1] = d[3];
}

__global__ void probe_mma_nvfp4_scale_impulse_kernel(
    const uint8_t* __restrict__ a_packed,
    const uint8_t* __restrict__ b_packed,
    int probe_b,
    uint8_t base_scale_u8,
    uint8_t hot_scale_u8,
    float* __restrict__ out_128x16x8
) {
    const int case_id = static_cast<int>(blockIdx.x);
    const int lane = static_cast<int>(threadIdx.x);
    if (case_id >= 128 || lane >= 32) return;

    const int target_lane = case_id >> 2;
    const int target_byte = case_id & 3;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    uint32_t a[4];
    a[0] = load_u32_le_bytes(a_packed + group_id * 32 + tid * 4);
    a[1] = load_u32_le_bytes(a_packed + (group_id + 8) * 32 + tid * 4);
    a[2] = load_u32_le_bytes(a_packed + group_id * 32 + 16 + tid * 4);
    a[3] = load_u32_le_bytes(a_packed + (group_id + 8) * 32 + 16 + tid * 4);

    uint32_t b[2];
    b[0] = load_u32_le_bytes(b_packed + group_id * 32 + tid * 4);
    b[1] = load_u32_le_bytes(b_packed + group_id * 32 + 16 + tid * 4);

    const uint32_t base_word =
        static_cast<uint32_t>(base_scale_u8) |
        (static_cast<uint32_t>(base_scale_u8) << 8) |
        (static_cast<uint32_t>(base_scale_u8) << 16) |
        (static_cast<uint32_t>(base_scale_u8) << 24);
    uint32_t sfa = base_word;
    uint32_t sfb = base_word;

    if (lane == target_lane) {
        const uint32_t shift = static_cast<uint32_t>(target_byte * 8);
        const uint32_t mask = ~(0xFFu << shift);
        const uint32_t hot_word = (base_word & mask) | (static_cast<uint32_t>(hot_scale_u8) << shift);
        if (probe_b == 0) {
            sfa = hot_word;
        } else {
            sfb = hot_word;
        }
    }

    const float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ptx_mma_nvfp4_m16n8k64(d, a, b, c, sfa, sfb);

    float* dst = out_128x16x8 + case_id * 128;
    dst[group_id * 8 + tid * 2] = d[0];
    dst[group_id * 8 + tid * 2 + 1] = d[1];
    dst[(group_id + 8) * 8 + tid * 2] = d[2];
    dst[(group_id + 8) * 8 + tid * 2 + 1] = d[3];
}

__global__ void probe_mma_fp8_m16n8k32_kernel(
    const uint8_t* __restrict__ a_e4m3,
    const uint8_t* __restrict__ b_e4m3,
    float* __restrict__ d_out
) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= 32) return;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    uint32_t a[4];
    a[0] = load_u32_le_bytes(a_e4m3 + group_id * 32 + tid * 4);
    a[1] = load_u32_le_bytes(a_e4m3 + (group_id + 8) * 32 + tid * 4);
    a[2] = load_u32_le_bytes(a_e4m3 + group_id * 32 + 16 + tid * 4);
    a[3] = load_u32_le_bytes(a_e4m3 + (group_id + 8) * 32 + 16 + tid * 4);

    uint32_t b[2];
    b[0] = load_u32_le_bytes(b_e4m3 + group_id * 32 + tid * 4);
    b[1] = load_u32_le_bytes(b_e4m3 + group_id * 32 + 16 + tid * 4);

    const float c[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float d[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    ptx_mma_fp8_m16n8k32(d, a, b, c);

    d_out[group_id * 8 + tid * 2] = d[0];
    d_out[group_id * 8 + tid * 2 + 1] = d[1];
    d_out[(group_id + 8) * 8 + tid * 2] = d[2];
    d_out[(group_id + 8) * 8 + tid * 2 + 1] = d[3];
}

__global__ void probe_mma_int8_m16n8k32_kernel(
    const int8_t* __restrict__ a_s8,
    const int8_t* __restrict__ b_s8,
    int32_t* __restrict__ d_out
) {
    const int lane = static_cast<int>(threadIdx.x);
    if (lane >= 32) return;
    const int group_id = lane >> 2;
    const int tid = lane & 3;

    uint32_t a[4];
    a[0] = load_s8x4_le(a_s8 + group_id * 32 + tid * 4);
    a[1] = load_s8x4_le(a_s8 + (group_id + 8) * 32 + tid * 4);
    a[2] = load_s8x4_le(a_s8 + group_id * 32 + 16 + tid * 4);
    a[3] = load_s8x4_le(a_s8 + (group_id + 8) * 32 + 16 + tid * 4);

    uint32_t b[2];
    b[0] = load_s8x4_le(b_s8 + group_id * 32 + tid * 4);
    b[1] = load_s8x4_le(b_s8 + group_id * 32 + 16 + tid * 4);

    const int32_t c[4] = {0, 0, 0, 0};
    int32_t d[4] = {0, 0, 0, 0};
    ptx_mma_int8_m16n8k32(d, a, b, c);

    d_out[group_id * 8 + tid * 2] = d[0];
    d_out[group_id * 8 + tid * 2 + 1] = d[1];
    d_out[(group_id + 8) * 8 + tid * 2] = d[2];
    d_out[(group_id + 8) * 8 + tid * 2 + 1] = d[3];
}

extern "C" {

int rf_probe_has_cvt_bf16x2_e2m1x2() {
    return static_cast<int>(RF_HAS_CVT_BF16X2_E2M1X2);
}

int rf_probe_nvfp4_mma_variant() {
    return static_cast<int>(RF_NVFP4_MMA_VARIANT);
}

int rf_probe_int8_sat_after() {
    return static_cast<int>(RF_INT8_SAT_AFTER);
}

cudaError_t rf_launch_probe_cvt_e2m1x2(
    const float* vals_first,
    const float* vals_second,
    uint8_t* out_packed,
    float* out_dec_f16_lo,
    float* out_dec_f16_hi,
    float* out_dec_bf16_lo,
    float* out_dec_bf16_hi,
    int n,
    cudaStream_t stream
) {
    const unsigned int threads = 64u;
    const unsigned int blocks = static_cast<unsigned int>((n + 63) / 64);
    RF_LAUNCH_KERNEL(
        probe_cvt_e2m1x2_kernel,
        dim3(blocks),
        dim3(threads),
        0,
        stream,
        vals_first,
        vals_second,
        out_packed,
        out_dec_f16_lo,
        out_dec_f16_hi,
        out_dec_bf16_lo,
        out_dec_bf16_hi,
        n
    );
    return cudaGetLastError();
}

cudaError_t rf_launch_probe_mma_nvfp4_single(
    const uint8_t* a_packed,
    const uint8_t* b_packed,
    const uint32_t* sfa_lane_regs,
    const uint32_t* sfb_lane_regs,
    float* d_out,
    cudaStream_t stream
) {
    RF_LAUNCH_KERNEL(
        probe_mma_nvfp4_single_kernel,
        dim3(1u),
        dim3(32u),
        0,
        stream,
        a_packed,
        b_packed,
        sfa_lane_regs,
        sfb_lane_regs,
        d_out
    );
    return cudaGetLastError();
}

cudaError_t rf_launch_probe_mma_nvfp4_scale_impulse(
    const uint8_t* a_packed,
    const uint8_t* b_packed,
    int probe_b,
    uint8_t base_scale_u8,
    uint8_t hot_scale_u8,
    float* out_128x16x8,
    cudaStream_t stream
) {
    RF_LAUNCH_KERNEL(
        probe_mma_nvfp4_scale_impulse_kernel,
        dim3(128u),
        dim3(32u),
        0,
        stream,
        a_packed,
        b_packed,
        probe_b,
        base_scale_u8,
        hot_scale_u8,
        out_128x16x8
    );
    return cudaGetLastError();
}

cudaError_t rf_launch_probe_mma_fp8_m16n8k32(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    float* d_out,
    cudaStream_t stream
) {
    RF_LAUNCH_KERNEL(
        probe_mma_fp8_m16n8k32_kernel,
        dim3(1u),
        dim3(32u),
        0,
        stream,
        a_e4m3,
        b_e4m3,
        d_out
    );
    return cudaGetLastError();
}

cudaError_t rf_launch_probe_mma_int8_m16n8k32(
    const int8_t* a_s8,
    const int8_t* b_s8,
    int32_t* d_out,
    cudaStream_t stream
) {
    RF_LAUNCH_KERNEL(
        probe_mma_int8_m16n8k32_kernel,
        dim3(1u),
        dim3(32u),
        0,
        stream,
        a_s8,
        b_s8,
        d_out
    );
    return cudaGetLastError();
}

}  // extern "C"
"""


SM120A_PROBE_CPP = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_runtime_api.h>
#include <cstdint>
#include <stdexcept>
#include <string>

extern "C" {
int rf_probe_has_cvt_bf16x2_e2m1x2();
int rf_probe_nvfp4_mma_variant();
int rf_probe_int8_sat_after();
cudaError_t rf_launch_probe_cvt_e2m1x2(
    const float* vals_first,
    const float* vals_second,
    uint8_t* out_packed,
    float* out_dec_f16_lo,
    float* out_dec_f16_hi,
    float* out_dec_bf16_lo,
    float* out_dec_bf16_hi,
    int n,
    cudaStream_t stream
);
cudaError_t rf_launch_probe_mma_nvfp4_single(
    const uint8_t* a_packed,
    const uint8_t* b_packed,
    const uint32_t* sfa_lane_regs,
    const uint32_t* sfb_lane_regs,
    float* d_out,
    cudaStream_t stream
);
cudaError_t rf_launch_probe_mma_nvfp4_scale_impulse(
    const uint8_t* a_packed,
    const uint8_t* b_packed,
    int probe_b,
    uint8_t base_scale_u8,
    uint8_t hot_scale_u8,
    float* out_128x16x8,
    cudaStream_t stream
);
cudaError_t rf_launch_probe_mma_fp8_m16n8k32(
    const uint8_t* a_e4m3,
    const uint8_t* b_e4m3,
    float* d_out,
    cudaStream_t stream
);
cudaError_t rf_launch_probe_mma_int8_m16n8k32(
    const int8_t* a_s8,
    const int8_t* b_s8,
    int32_t* d_out,
    cudaStream_t stream
);
}

namespace {

void check_cuda_err(cudaError_t err, const char* ctx) {
    if (err != cudaSuccess) {
        throw std::runtime_error(std::string(ctx) + ": " + cudaGetErrorString(err));
    }
}

py::dict probe_compile_flags() {
    py::dict d;
    d["has_cvt_bf16x2_e2m1x2"] = static_cast<bool>(rf_probe_has_cvt_bf16x2_e2m1x2() != 0);
    d["nvfp4_mma_variant"] = static_cast<int64_t>(rf_probe_nvfp4_mma_variant());
    d["int8_sat_after"] = static_cast<bool>(rf_probe_int8_sat_after() != 0);
    return d;
}

void run_probe_cvt_e2m1x2(
    const torch::Tensor& vals_first,
    const torch::Tensor& vals_second,
    torch::Tensor& out_packed,
    torch::Tensor& out_dec_f16_lo,
    torch::Tensor& out_dec_f16_hi,
    torch::Tensor& out_dec_bf16_lo,
    torch::Tensor& out_dec_bf16_hi
) {
    TORCH_CHECK(vals_first.is_cuda() && vals_second.is_cuda(), "inputs must be CUDA tensors");
    TORCH_CHECK(vals_first.is_contiguous() && vals_second.is_contiguous(), "inputs must be contiguous");
    TORCH_CHECK(out_packed.is_cuda() && out_packed.is_contiguous(), "out_packed must be contiguous CUDA");
    TORCH_CHECK(out_dec_f16_lo.is_cuda() && out_dec_f16_hi.is_cuda(), "f16 decode outputs must be CUDA");
    TORCH_CHECK(out_dec_bf16_lo.is_cuda() && out_dec_bf16_hi.is_cuda(), "bf16 decode outputs must be CUDA");
    TORCH_CHECK(vals_first.scalar_type() == torch::kFloat32 && vals_second.scalar_type() == torch::kFloat32, "f32 expected");
    TORCH_CHECK(out_packed.scalar_type() == torch::kUInt8, "uint8 out_packed expected");
    const int64_t n = vals_first.numel();
    TORCH_CHECK(vals_second.numel() == n && out_packed.numel() == n, "size mismatch");
    TORCH_CHECK(out_dec_f16_lo.numel() == n && out_dec_f16_hi.numel() == n, "f16 decode size mismatch");
    TORCH_CHECK(out_dec_bf16_lo.numel() == n && out_dec_bf16_hi.numel() == n, "bf16 decode size mismatch");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = rf_launch_probe_cvt_e2m1x2(
        vals_first.data_ptr<float>(),
        vals_second.data_ptr<float>(),
        out_packed.data_ptr<uint8_t>(),
        out_dec_f16_lo.data_ptr<float>(),
        out_dec_f16_hi.data_ptr<float>(),
        out_dec_bf16_lo.data_ptr<float>(),
        out_dec_bf16_hi.data_ptr<float>(),
        static_cast<int>(n),
        stream
    );
    check_cuda_err(err, "rf_launch_probe_cvt_e2m1x2");
}

void run_probe_mma_nvfp4_single(
    const torch::Tensor& a_packed,
    const torch::Tensor& b_packed,
    const torch::Tensor& sfa_lane_regs,
    const torch::Tensor& sfb_lane_regs,
    torch::Tensor& d_out
) {
    TORCH_CHECK(a_packed.is_cuda() && b_packed.is_cuda() && d_out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(sfa_lane_regs.is_cuda() && sfb_lane_regs.is_cuda(), "scale regs must be CUDA");
    TORCH_CHECK(a_packed.is_contiguous() && b_packed.is_contiguous() && d_out.is_contiguous(), "contiguous expected");
    TORCH_CHECK(sfa_lane_regs.is_contiguous() && sfb_lane_regs.is_contiguous(), "contiguous scale regs expected");
    TORCH_CHECK(a_packed.nbytes() == 16 * 32 && b_packed.nbytes() == 8 * 32, "expected 16x32 and 8x32 packed bytes");
    TORCH_CHECK(sfa_lane_regs.nbytes() == 32 * 4 && sfb_lane_regs.nbytes() == 32 * 4, "expected 32 uint32 scale regs");
    TORCH_CHECK(d_out.scalar_type() == torch::kFloat32 && d_out.numel() == 16 * 8, "expected [16, 8] float32 d_out");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = rf_launch_probe_mma_nvfp4_single(
        a_packed.data_ptr<uint8_t>(),
        b_packed.data_ptr<uint8_t>(),
        reinterpret_cast<const uint32_t*>(sfa_lane_regs.data_ptr()),
        reinterpret_cast<const uint32_t*>(sfb_lane_regs.data_ptr()),
        d_out.data_ptr<float>(),
        stream
    );
    check_cuda_err(err, "rf_launch_probe_mma_nvfp4_single");
}

void run_probe_mma_nvfp4_scale_impulse(
    const torch::Tensor& a_packed,
    const torch::Tensor& b_packed,
    int64_t probe_b,
    int64_t base_scale_u8,
    int64_t hot_scale_u8,
    torch::Tensor& out_128x16x8
) {
    TORCH_CHECK(a_packed.is_cuda() && b_packed.is_cuda() && out_128x16x8.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(a_packed.is_contiguous() && b_packed.is_contiguous() && out_128x16x8.is_contiguous(), "contiguous expected");
    TORCH_CHECK(a_packed.nbytes() == 16 * 32 && b_packed.nbytes() == 8 * 32, "expected 16x32 and 8x32 packed bytes");
    TORCH_CHECK(out_128x16x8.scalar_type() == torch::kFloat32 && out_128x16x8.numel() == 128 * 16 * 8, "expected [128,16,8] f32");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = rf_launch_probe_mma_nvfp4_scale_impulse(
        a_packed.data_ptr<uint8_t>(),
        b_packed.data_ptr<uint8_t>(),
        static_cast<int>(probe_b),
        static_cast<uint8_t>(base_scale_u8 & 0xFF),
        static_cast<uint8_t>(hot_scale_u8 & 0xFF),
        out_128x16x8.data_ptr<float>(),
        stream
    );
    check_cuda_err(err, "rf_launch_probe_mma_nvfp4_scale_impulse");
}

void run_probe_mma_fp8_m16n8k32(
    const torch::Tensor& a_e4m3,
    const torch::Tensor& b_e4m3,
    torch::Tensor& d_out
) {
    TORCH_CHECK(a_e4m3.is_cuda() && b_e4m3.is_cuda() && d_out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(a_e4m3.is_contiguous() && b_e4m3.is_contiguous() && d_out.is_contiguous(), "contiguous expected");
    TORCH_CHECK(a_e4m3.nbytes() == 16 * 32 && b_e4m3.nbytes() == 8 * 32, "expected 16x32 and 8x32 fp8 bytes");
    TORCH_CHECK(d_out.scalar_type() == torch::kFloat32 && d_out.numel() == 16 * 8, "expected [16, 8] float32 d_out");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = rf_launch_probe_mma_fp8_m16n8k32(
        reinterpret_cast<const uint8_t*>(a_e4m3.data_ptr()),
        reinterpret_cast<const uint8_t*>(b_e4m3.data_ptr()),
        d_out.data_ptr<float>(),
        stream
    );
    check_cuda_err(err, "rf_launch_probe_mma_fp8_m16n8k32");
}

void run_probe_mma_int8_m16n8k32(
    const torch::Tensor& a_s8,
    const torch::Tensor& b_s8,
    torch::Tensor& d_out
) {
    TORCH_CHECK(a_s8.is_cuda() && b_s8.is_cuda() && d_out.is_cuda(), "tensors must be CUDA");
    TORCH_CHECK(a_s8.is_contiguous() && b_s8.is_contiguous() && d_out.is_contiguous(), "contiguous expected");
    TORCH_CHECK(a_s8.scalar_type() == torch::kInt8 && b_s8.scalar_type() == torch::kInt8, "expected int8 inputs");
    TORCH_CHECK(a_s8.numel() == 16 * 32 && b_s8.numel() == 8 * 32, "expected 16x32 and 8x32 int8 tensors");
    TORCH_CHECK(d_out.scalar_type() == torch::kInt32 && d_out.numel() == 16 * 8, "expected [16, 8] int32 d_out");

    cudaStream_t stream = at::cuda::getCurrentCUDAStream();
    cudaError_t err = rf_launch_probe_mma_int8_m16n8k32(
        a_s8.data_ptr<int8_t>(),
        b_s8.data_ptr<int8_t>(),
        d_out.data_ptr<int32_t>(),
        stream
    );
    check_cuda_err(err, "rf_launch_probe_mma_int8_m16n8k32");
}

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("probe_compile_flags", &probe_compile_flags, "Return compile-time PTX variant flags");
    m.def("probe_cvt_e2m1x2", &run_probe_cvt_e2m1x2, "Run cvt.rn.satfinite.e2m1x2.f32 and decode probe");
    m.def("probe_mma_nvfp4_single", &run_probe_mma_nvfp4_single, "Run single 16x8x64 NVFP4 block-scaled MMA");
    m.def("probe_mma_nvfp4_scale_impulse", &run_probe_mma_nvfp4_scale_impulse, "Run 128-case 1-hot scale impulse probe");
    m.def("probe_mma_fp8_m16n8k32", &run_probe_mma_fp8_m16n8k32, "Run single 16x8x32 FP8 E4M3 MMA");
    m.def("probe_mma_int8_m16n8k32", &run_probe_mma_int8_m16n8k32, "Run single 16x8x32 INT8 MMA");
}
"""


# ------------------------------------------------------------------ 5. Pure-Python Reference & Impulse Helpers


def make_probe_cvt_e2m1x2_vectors() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build deterministic ``(vals_first, vals_second, all_values)`` test vectors for E2M1 conversion.

    Covers all 32 positive/negative E2M1 representable values, exact ties-to-even midpoints, and
    saturation bounds in both first-operand and second-operand slots, led by an asymmetric
    ``(3.0, 1.0)`` probe pair to unambiguously identify high-nibble vs low-nibble operand order.
    """
    all_vals = [float(v) for v in E2M1_PROBE_POS_VALUES] + [-float(v) for v in E2M1_PROBE_POS_VALUES]
    # Entry 0: asymmetric (3.0 -> 0x5, 1.0 -> 0x2) to pinpoint operand->nibble order.
    first_list: list[float] = [3.0]
    second_list: list[float] = [1.0]
    # Forward pairs + reversed pairs so every value is tested in both PTX operand positions.
    for i in range(0, len(all_vals), 2):
        first_list.append(all_vals[i + 1])
        second_list.append(all_vals[i])
        first_list.append(all_vals[i])
        second_list.append(all_vals[i + 1])
    return (
        torch.tensor(first_list, dtype=torch.float32),
        torch.tensor(second_list, dtype=torch.float32),
        torch.tensor(all_vals, dtype=torch.float32),
    )


def ue4m3_bytes_to_float32(scale_u8: torch.Tensor) -> torch.Tensor:
    """Decode unsigned ``UE4M3`` scale bytes (``0..126``) into exact float32 values."""
    u8 = scale_u8.to(torch.uint8)
    if bool((u8 >= 0x7F).any().item()):
        raise ValueError("UE4M3 scale byte >= 0x7F is NaN or negative-signed in E4M3FN view")
    return u8.view(torch.float8_e4m3fn).float()


def nvfp4_reference_matmul_16x8x64(
    a_packed: torch.Tensor,
    b_packed: torch.Tensor,
    sfa_u8: torch.Tensor,
    sfb_u8: torch.Tensor,
) -> torch.Tensor:
    """Exact FP32 reference for ``16x8x64`` NVFP4 block-scaled MMA (``1x16`` ``UE4M3`` scales).

    ``a_packed`` has shape ``[16, 32]`` uint8 (``16x64`` E2M1 nibbles), ``b_packed`` has shape
    ``[8, 32]`` uint8 (col-major ``B[64, 8]`` stored as ``[N=8, K/2=32]``), ``sfa_u8`` has shape
    ``[16, 4]`` uint8, and ``sfb_u8`` has shape ``[8, 4]`` uint8.
    """
    if tuple(a_packed.shape) != (16, 32) or tuple(b_packed.shape) != (8, 32):
        raise ValueError(f"expected (16, 32) and (8, 32) packed shapes, got {tuple(a_packed.shape)}, {tuple(b_packed.shape)}")
    if tuple(sfa_u8.shape) != (16, 4) or tuple(sfb_u8.shape) != (8, 4):
        raise ValueError(f"expected (16, 4) and (8, 4) scale shapes, got {tuple(sfa_u8.shape)}, {tuple(sfb_u8.shape)}")

    a_f = unpack_e2m1_nibbles(a_packed).reshape(16, 4, NVFP4_GROUP_SIZE)
    b_f = unpack_e2m1_nibbles(b_packed).reshape(8, 4, NVFP4_GROUP_SIZE)
    sa_f = ue4m3_bytes_to_float32(sfa_u8).unsqueeze(-1)
    sb_f = ue4m3_bytes_to_float32(sfb_u8).unsqueeze(-1)
    a_scaled = (a_f * sa_f).reshape(16, 64)
    b_scaled = (b_f * sb_f).reshape(8, 64)
    return a_scaled @ b_scaled.t()


def expected_nvfp4_scale_maps() -> tuple[dict[tuple[int, int], tuple[int, int]], dict[tuple[int, int], tuple[int, int]]]:
    """Return canonical PTX 8.7 ``scale_vec::4X`` (``bid=0, tid=0``) ``(lane, byte) -> (idx, k_grp)`` maps."""
    sfa_map: dict[tuple[int, int], tuple[int, int]] = {}
    sfb_map: dict[tuple[int, int], tuple[int, int]] = {}
    for group_id in range(8):
        lane_lo = group_id * 4 + 0
        lane_hi = group_id * 4 + 1
        for k_grp in range(4):
            sfa_map[(lane_lo, k_grp)] = (group_id, k_grp)
            sfa_map[(lane_hi, k_grp)] = (group_id + 8, k_grp)
            sfb_map[(lane_lo, k_grp)] = (group_id, k_grp)
    return sfa_map, sfb_map


def pack_nvfp4_scale_regs_from_map(
    scale_2d_u8: torch.Tensor,
    lane_byte_map: dict[tuple[int, int], tuple[int, int]],
    *,
    fill_byte: int = 0,
) -> torch.Tensor:
    """Pack logical ``[M_or_N, 4]`` UE4M3 scales into 32 per-lane ``uint32`` words (stored as ``int32``)."""
    sc = scale_2d_u8.to(device="cpu", dtype=torch.uint8).contiguous()
    regs = [0] * 32
    base = int(fill_byte) & 0xFF
    if base:
        word = base | (base << 8) | (base << 16) | (base << 24)
        regs = [word] * 32
    for (lane, byte_idx), (rc_idx, k_grp) in lane_byte_map.items():
        val = int(sc[rc_idx, k_grp].item()) & 0xFF
        shift = byte_idx * 8
        regs[lane] = (regs[lane] & ~(0xFF << shift)) | (val << shift)
    # PyTorch CPU/CUDA tensors store raw 32-bit bit patterns reliably via int32 view.
    signed = [r - (1 << 32) if r >= (1 << 31) else r for r in regs]
    return torch.tensor(signed, dtype=torch.int32)


def pack_nvfp4_scale_regs_expected(sfa_u8: torch.Tensor, sfb_u8: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Pack ``sfa_u8 [16, 4]`` and ``sfb_u8 [8, 4]`` using the canonical PTX 8.7 ``scale_vec::4X`` layout."""
    sfa_map, sfb_map = expected_nvfp4_scale_maps()
    return (
        pack_nvfp4_scale_regs_from_map(sfa_u8, sfa_map),
        pack_nvfp4_scale_regs_from_map(sfb_u8, sfb_map),
    )


def make_nvfp4_impulse_probe_matrices() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build ``(a_for_sfa, b_for_sfa, a_for_sfb, b_for_sfb)`` packed E2M1 matrices isolating ``k_grp in 0..3``.

    - For ``SFA``: ``A = 1.0`` everywhere; ``B[col, k] = 1.0`` iff ``col == k // 16`` (for ``col < 4``)
      and ``1.0`` everywhere for ``col >= 4``. Baseline ``D[r, 0..3] == 16.0``; setting ``SFA[r, g] = 2.0``
      produces ``delta[r, g] == +16.0`` uniquely.
    - For ``SFB``: ``B = 1.0`` everywhere; ``A[row, k] = 1.0`` iff ``row == k // 16`` (for ``row < 4``)
      and ``1.0`` everywhere for ``row >= 4``. Baseline ``D[0..3, c] == 16.0``; setting ``SFB[c, g] = 2.0``
      produces ``delta[g, c] == +16.0`` uniquely.
    """
    ones_16x64 = torch.ones((16, 64), dtype=torch.float32)
    ones_8x64 = torch.ones((8, 64), dtype=torch.float32)

    b_iso = torch.zeros((8, 64), dtype=torch.float32)
    for g in range(4):
        b_iso[g, g * 16 : (g + 1) * 16] = 1.0
    b_iso[4:, :] = 1.0

    a_iso = torch.zeros((16, 64), dtype=torch.float32)
    for g in range(4):
        a_iso[g, g * 16 : (g + 1) * 16] = 1.0
    a_iso[4:, :] = 1.0

    return (
        pack_e2m1_nibbles(encode_e2m1_codes(ones_16x64)),
        pack_e2m1_nibbles(encode_e2m1_codes(b_iso)),
        pack_e2m1_nibbles(encode_e2m1_codes(a_iso)),
        pack_e2m1_nibbles(encode_e2m1_codes(ones_8x64)),
    )


def decode_nvfp4_scale_impulse_table(
    out_sfa: torch.Tensor,
    out_sfb: torch.Tensor,
    *,
    baseline_val: float = 16.0,
    expected_delta: float = 16.0,
    tol: float = 1e-3,
) -> dict[str, Any]:
    """Decode ``[128, 16, 8]`` 1-hot impulse outputs into exact hardware ``(lane, byte) -> (idx, k_grp)`` maps."""
    if tuple(out_sfa.shape) != (128, 16, 8) or tuple(out_sfb.shape) != (128, 16, 8):
        raise ValueError(f"expected (128, 16, 8) impulse outputs, got {tuple(out_sfa.shape)}, {tuple(out_sfb.shape)}")

    sfa_cpu = out_sfa.detach().float().cpu()
    sfb_cpu = out_sfb.detach().float().cpu()

    sfa_map: dict[tuple[int, int], tuple[int, int]] = {}
    sfa_multi: dict[str, list[list[int]]] = {}
    for case_id in range(128):
        lane = case_id >> 2
        byte_idx = case_id & 3
        delta = sfa_cpu[case_id, :, :4] - baseline_val
        hits = torch.nonzero((delta - expected_delta).abs() <= tol, as_tuple=False).tolist()
        if len(hits) == 1:
            sfa_map[(lane, byte_idx)] = (int(hits[0][0]), int(hits[0][1]))
        elif len(hits) > 1:
            sfa_multi[f"lane{lane}_byte{byte_idx}"] = [[int(r), int(g)] for r, g in hits]

    sfb_map: dict[tuple[int, int], tuple[int, int]] = {}
    sfb_multi: dict[str, list[list[int]]] = {}
    for case_id in range(128):
        lane = case_id >> 2
        byte_idx = case_id & 3
        delta = sfb_cpu[case_id, :4, :] - baseline_val
        hits = torch.nonzero((delta - expected_delta).abs() <= tol, as_tuple=False).tolist()
        if len(hits) == 1:
            # delta has shape [k_grp=4, col=8], so hit is [k_grp, col].
            sfb_map[(lane, byte_idx)] = (int(hits[0][1]), int(hits[0][0]))
        elif len(hits) > 1:
            sfb_multi[f"lane{lane}_byte{byte_idx}"] = [[int(c), int(g)] for g, c in hits]

    exp_sfa, exp_sfb = expected_nvfp4_scale_maps()
    sfa_covered = sorted(set(sfa_map.values()))
    sfb_covered = sorted(set(sfb_map.values()))
    return {
        "sfa_map": sfa_map,
        "sfb_map": sfb_map,
        "sfa_map_json": {f"lane{lane}_byte{b}": [r, g] for (lane, b), (r, g) in sorted(sfa_map.items())},
        "sfb_map_json": {f"lane{lane}_byte{b}": [c, g] for (lane, b), (c, g) in sorted(sfb_map.items())},
        "sfa_multi_hits": sfa_multi,
        "sfb_multi_hits": sfb_multi,
        "sfa_covered_count": len(sfa_covered),
        "sfb_covered_count": len(sfb_covered),
        "sfa_complete_64": len(sfa_covered) == 64 and not sfa_multi,
        "sfb_complete_32": len(sfb_covered) == 32 and not sfb_multi,
        "sfa_matches_expected": sfa_map == exp_sfa and not sfa_multi,
        "sfb_matches_expected": sfb_map == exp_sfb and not sfb_multi,
    }


def make_probe_nvfp4_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact non-uniform ``16x8x64`` E2M1 + ``1x16`` UE4M3 inputs whose FP32 matmul is bit-exact."""
    r = torch.arange(16)
    c = torch.arange(8)
    k = torch.arange(64)
    g = torch.arange(4)

    a_lut = torch.tensor([0.5, -1.0, 1.5, -2.0, 3.0, -0.5, 2.0, -4.0, 1.0, -1.5, 4.0, -3.0, 6.0, -6.0, 0.0, 2.0])
    b_lut = torch.tensor([1.0, 0.5, -1.5, 2.0, -1.0, 3.0, -2.0, 4.0, -0.5, 1.5, -3.0, 6.0, 0.0, -4.0, 2.0, -6.0])
    a_f = a_lut[(r[:, None] * 5 + k[None, :] * 3) % len(a_lut)]
    b_f = b_lut[(c[:, None] * 7 + k[None, :] * 11) % len(b_lut)]

    s_lut = torch.tensor([0.5, 1.0, 1.5, 2.0, 4.0], dtype=torch.float32)
    sfa_u8 = s_lut[(r[:, None] * 3 + g[None, :] * 2) % len(s_lut)].to(torch.float8_e4m3fn).view(torch.uint8)
    sfb_u8 = s_lut[(c[:, None] * 2 + g[None, :] * 3) % len(s_lut)].to(torch.float8_e4m3fn).view(torch.uint8)

    a_pack = pack_e2m1_nibbles(encode_e2m1_codes(a_f))
    b_pack = pack_e2m1_nibbles(encode_e2m1_codes(b_f))
    return a_pack, b_pack, sfa_u8, sfb_u8


def make_probe_fp8_inputs() -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Build exact-representable and random ``16x8x32`` FP8 E4M3FN test matrix pairs."""
    r = torch.arange(16)
    c = torch.arange(8)
    k = torch.arange(32)
    lut = torch.tensor([0.5, -1.0, 1.5, -2.0, 2.5, -3.0, 3.5, -4.0, 1.0, -0.5, 2.0, -1.5, 4.0, -2.5, 0.0, 3.0])
    a_exact = lut[(r[:, None] * 3 + k[None, :] * 5) % len(lut)].to(torch.float8_e4m3fn)
    b_exact = lut[(c[:, None] * 7 + k[None, :] * 3) % len(lut)].to(torch.float8_e4m3fn)

    gen = torch.Generator(device="cpu").manual_seed(7501)
    a_rand = (torch.randn((16, 32), generator=gen, dtype=torch.float32) * 1.5).to(torch.float8_e4m3fn)
    b_rand = (torch.randn((8, 32), generator=gen, dtype=torch.float32) * 1.5).to(torch.float8_e4m3fn)
    return a_exact, b_exact, a_rand, b_rand


def fp8_reference_matmul_16x8x32(a_e4m3: torch.Tensor, b_e4m3: torch.Tensor) -> torch.Tensor:
    """Exact FP32 reference for ``16x8x32`` FP8 E4M3FN MMA (``A[16, 32] @ B[8, 32]^T``)."""
    if tuple(a_e4m3.shape) != (16, 32) or tuple(b_e4m3.shape) != (8, 32):
        raise ValueError(f"expected (16, 32) and (8, 32) FP8 shapes, got {tuple(a_e4m3.shape)}, {tuple(b_e4m3.shape)}")
    return a_e4m3.float() @ b_e4m3.float().t()


def make_probe_int8_inputs() -> tuple[torch.Tensor, torch.Tensor]:
    """Build full-range non-uniform ``16x8x32`` signed INT8 test matrices."""
    gen = torch.Generator(device="cpu").manual_seed(7502)
    a_s8 = torch.randint(-127, 128, (16, 32), generator=gen, dtype=torch.int8)
    b_s8 = torch.randint(-127, 128, (8, 32), generator=gen, dtype=torch.int8)
    return a_s8, b_s8


def int8_reference_matmul_16x8x32(a_s8: torch.Tensor, b_s8: torch.Tensor) -> torch.Tensor:
    """Exact ``int32`` reference for ``16x8x32`` INT8 MMA (``A[16, 32] @ B[8, 32]^T``)."""
    if tuple(a_s8.shape) != (16, 32) or tuple(b_s8.shape) != (8, 32):
        raise ValueError(f"expected (16, 32) and (8, 32) INT8 shapes, got {tuple(a_s8.shape)}, {tuple(b_s8.shape)}")
    return (a_s8.to(torch.int32) @ b_s8.to(torch.int32).t()).to(torch.int32)


# ------------------------------------------------------------------ 6. Non-Blocking CuTe DSL Diagnostic


def probe_cute_dsl_sm120a_support(device: torch.device | None = None) -> dict[str, Any]:
    """Non-blocking diagnostic checking ``nvidia-cutlass-dsl`` availability and ``cute.compile`` ``sm_120a`` options."""
    avail = is_cute_dsl_available()
    ver = cute_dsl_version()
    report: dict[str, Any] = {
        "cutlass_available": avail,
        "cutlass_version": ver,
        "compile_signature": None,
        "accepts_options_param": False,
        "device_sm90_plus": False,
        "sm120a_compile_probe": "not_run",
        "error": None,
    }
    if not avail:
        report["sm120a_compile_probe"] = "skipped_cutlass_not_installed"
        return report

    try:
        import cutlass.cute as cute

        sig = inspect.signature(cute.compile)
        report["compile_signature"] = str(sig)
        report["accepts_options_param"] = any(
            p in sig.parameters for p in ("options", "arch", "target")
        ) or any(param.kind == inspect.Parameter.VAR_KEYWORD for param in sig.parameters.values())
    except Exception as exc:
        report["sm120a_compile_probe"] = "import_error"
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report

    if device is None or device.type != "cuda" or not torch.cuda.is_available():
        report["sm120a_compile_probe"] = "skipped_no_cuda_device"
        return report

    try:
        cap = check_cute_device(device)
        report["device_sm90_plus"] = True
        report["device_capability"] = list(cap)
    except Exception as exc:
        report["sm120a_compile_probe"] = "skipped_device_below_sm90"
        report["error"] = f"{type(exc).__name__}: {exc}"
        return report

    # Attempt a tiny non-blocking no-op cute.compile probe (checking --gpu-arch=sm_120a if options exists).
    try:
        @cute.kernel
        def _noop_k():
            return

        @cute.jit
        def _noop_host():
            _noop_k().launch(grid=(1, 1, 1), block=(1, 1, 1))

        if "options" in inspect.signature(cute.compile).parameters:
            try:
                _ = cute.compile(_noop_host, options="--gpu-arch=sm_120a")
                report["sm120a_compile_probe"] = "compiled_with_options_sm_120a"
            except Exception as opt_exc:
                _ = cute.compile(_noop_host)
                report["sm120a_compile_probe"] = "compiled_default_options_rejected_sm_120a"
                report["options_error"] = f"{type(opt_exc).__name__}: {opt_exc}"[:300]
        else:
            _ = cute.compile(_noop_host)
            report["sm120a_compile_probe"] = "compiled_default_no_options_param"
    except Exception as exc:
        report["sm120a_compile_probe"] = "compile_error"
        report["error"] = f"{type(exc).__name__}: {exc}"[:400]

    return report


# ------------------------------------------------------------------ 7. Live sm_120a ISA Micro-Probe Runner


def _validate_card_pin(node: str | None, card: str | None, device: torch.device) -> dict[str, Any]:
    """Validate optional ``--node`` and ``--card`` against ``benchmarks/cluster/node_cards.py``."""
    info: dict[str, Any] = {
        "node": node,
        "card": card,
        "pci_bus_id": _active_pci_bus_id(device) if device.type == "cuda" else None,
        "sf_card_bus_env": os.environ.get("SF_CARD_BUS", ""),
        "pinned": False,
    }
    if not node or not card:
        return info
    row = node_cards.read_row(node, card)
    info["card_row"] = row
    allowed_keys = [node_cards.bus_key(b) for b in node_cards.guard_buses(row)]
    info["allowed_bus_keys"] = allowed_keys
    if device.type == "cuda":
        active_bus = info["pci_bus_id"]
        active_key = node_cards.bus_key(active_bus) if active_bus else None
        info["active_bus_key"] = active_key
        if active_key is not None and active_key not in allowed_keys:
            raise RuntimeError(
                f"Active GPU PCI bus {active_bus!r} ({active_key}) is not in allowed guard_buses "
                f"{allowed_keys} for node={node!r}, card={card!r}"
            )
        info["pinned"] = active_key is not None
    return info


def _run_cvt_probe(ext: Any, device: torch.device) -> dict[str, Any]:
    vals_first, vals_second, _ = make_probe_cvt_e2m1x2_vectors()
    n = int(vals_first.numel())
    vf_d = vals_first.to(device)
    vs_d = vals_second.to(device)
    out_packed = torch.empty((n,), device=device, dtype=torch.uint8)
    dec_f16_lo = torch.empty((n,), device=device, dtype=torch.float32)
    dec_f16_hi = torch.empty((n,), device=device, dtype=torch.float32)
    dec_bf16_lo = torch.empty((n,), device=device, dtype=torch.float32)
    dec_bf16_hi = torch.empty((n,), device=device, dtype=torch.float32)

    ext.probe_cvt_e2m1x2(vf_d, vs_d, out_packed, dec_f16_lo, dec_f16_hi, dec_bf16_lo, dec_bf16_hi)
    torch.cuda.synchronize(device)

    packed_cpu = out_packed.cpu()
    f16_lo_cpu = dec_f16_lo.cpu()
    f16_hi_cpu = dec_f16_hi.cpu()
    bf16_lo_cpu = dec_bf16_lo.cpu()
    bf16_hi_cpu = dec_bf16_hi.cpu()
    flags = dict(ext.probe_compile_flags())
    has_bf16_native = bool(flags.get("has_cvt_bf16x2_e2m1x2", False))

    # Pair 0 is (first=3.0 -> 0x5, second=1.0 -> 0x2).
    b0 = int(packed_cpu[0].item())
    lo0 = b0 & 0x0F
    hi0 = (b0 >> 4) & 0x0F
    if hi0 == 0x5 and lo0 == 0x2:
        first_nibble = "high"
        second_nibble = "low"
        exp_hi_vals, exp_lo_vals = vals_first, vals_second
    elif lo0 == 0x5 and hi0 == 0x2:
        first_nibble = "low"
        second_nibble = "high"
        exp_lo_vals, exp_hi_vals = vals_first, vals_second
    else:
        first_nibble = "unexpected"
        second_nibble = "unexpected"
        exp_hi_vals, exp_lo_vals = vals_first, vals_second

    exp_lo_codes = encode_e2m1_codes(exp_lo_vals)
    exp_hi_codes = encode_e2m1_codes(exp_hi_vals)
    got_lo_codes = packed_cpu & 0x0F
    got_hi_codes = (packed_cpu >> 4) & 0x0F

    # Exact nibble code match on all non-negative-zero inputs (negative zero signbit is tracked separately).
    lo_is_neg_zero = (exp_lo_vals == 0.0) & torch.signbit(exp_lo_vals)
    hi_is_neg_zero = (exp_hi_vals == 0.0) & torch.signbit(exp_hi_vals)
    lo_mismatches = int(((got_lo_codes != exp_lo_codes) & (~lo_is_neg_zero)).sum().item())
    hi_mismatches = int(((got_hi_codes != exp_hi_codes) & (~hi_is_neg_zero)).sum().item())
    neg_zero_codes_lo = [int(v) for v in got_lo_codes[lo_is_neg_zero].tolist()]
    neg_zero_codes_hi = [int(v) for v in got_hi_codes[hi_is_neg_zero].tolist()]

    # Verify round-trip decode against unpack_e2m1_nibbles (exact 0.0 error required).
    ref_unpacked = unpack_e2m1_nibbles(packed_cpu.unsqueeze(-1)).reshape(n, 2)
    ref_lo = ref_unpacked[:, 0]
    ref_hi = ref_unpacked[:, 1]
    err_f16_normal = float(
        max(
            (f16_lo_cpu - ref_lo).abs().max().item(),
            (f16_hi_cpu - ref_hi).abs().max().item(),
        )
    )
    err_f16_swapped = float(
        max(
            (f16_lo_cpu - ref_hi).abs().max().item(),
            (f16_hi_cpu - ref_lo).abs().max().item(),
        )
    )
    if err_f16_normal <= err_f16_swapped:
        f16_lo_half_decodes = "low_nibble"
        f16_max_abs_err = err_f16_normal
    else:
        f16_lo_half_decodes = "high_nibble"
        f16_max_abs_err = err_f16_swapped

    bf16_max_abs_err: float | None = None
    if has_bf16_native:
        bf16_max_abs_err = float(
            min(
                max((bf16_lo_cpu - ref_lo).abs().max().item(), (bf16_hi_cpu - ref_hi).abs().max().item()),
                max((bf16_lo_cpu - ref_hi).abs().max().item(), (bf16_hi_cpu - ref_lo).abs().max().item()),
            )
        )

    passed = (
        first_nibble in ("high", "low")
        and lo_mismatches == 0
        and hi_mismatches == 0
        and f16_max_abs_err == 0.0
        and (not has_bf16_native or bf16_max_abs_err == 0.0)
    )
    return {
        "passed": bool(passed),
        "num_pairs": n,
        "asymmetric_pair_3p0_1p0_byte_hex": f"0x{b0:02x}",
        "first_operand_in_nibble": first_nibble,
        "second_operand_in_nibble": second_nibble,
        "f16x2_low_half_decodes": f16_lo_half_decodes,
        "lo_nibble_code_mismatches": lo_mismatches,
        "hi_nibble_code_mismatches": hi_mismatches,
        "neg_zero_codes_lo": [f"0x{c:x}" for c in neg_zero_codes_lo],
        "neg_zero_codes_hi": [f"0x{c:x}" for c in neg_zero_codes_hi],
        "decode_f16x2_max_abs_err": f16_max_abs_err,
        "bf16x2_native_supported": has_bf16_native,
        "decode_bf16x2_max_abs_err": bf16_max_abs_err,
    }


def _run_nvfp4_mma_probe(ext: Any, device: torch.device) -> dict[str, Any]:
    a_for_sfa, b_for_sfa, a_for_sfb, b_for_sfb = make_nvfp4_impulse_probe_matrices()
    out_sfa = torch.empty((128, 16, 8), device=device, dtype=torch.float32)
    out_sfb = torch.empty((128, 16, 8), device=device, dtype=torch.float32)

    ext.probe_mma_nvfp4_scale_impulse(
        a_for_sfa.to(device), b_for_sfa.to(device), 0, UE4M3_ONE_BYTE, UE4M3_TWO_BYTE, out_sfa
    )
    ext.probe_mma_nvfp4_scale_impulse(
        a_for_sfb.to(device), b_for_sfb.to(device), 1, UE4M3_ONE_BYTE, UE4M3_TWO_BYTE, out_sfb
    )
    torch.cuda.synchronize(device)
    impulse = decode_nvfp4_scale_impulse_table(out_sfa, out_sfb)

    # Full non-uniform 16x8x64 E2M1 + 1x16 UE4M3 matrix multiply verification.
    a_pack, b_pack, sfa_u8, sfb_u8 = make_probe_nvfp4_inputs()
    ref = nvfp4_reference_matmul_16x8x64(a_pack, b_pack, sfa_u8, sfb_u8)

    a_d = a_pack.to(device)
    b_d = b_pack.to(device)
    d_exp = torch.empty((16, 8), device=device, dtype=torch.float32)
    sfa_exp_regs, sfb_exp_regs = pack_nvfp4_scale_regs_expected(sfa_u8, sfb_u8)
    ext.probe_mma_nvfp4_single(a_d, b_d, sfa_exp_regs.to(device), sfb_exp_regs.to(device), d_exp)
    torch.cuda.synchronize(device)
    err_expected = float((d_exp.cpu() - ref).abs().max().item())

    err_discovered: float | None = None
    if impulse["sfa_complete_64"] and impulse["sfb_complete_32"]:
        sfa_disc_regs = pack_nvfp4_scale_regs_from_map(sfa_u8, impulse["sfa_map"])
        sfb_disc_regs = pack_nvfp4_scale_regs_from_map(sfb_u8, impulse["sfb_map"])
        d_disc = torch.empty((16, 8), device=device, dtype=torch.float32)
        ext.probe_mma_nvfp4_single(a_d, b_d, sfa_disc_regs.to(device), sfb_disc_regs.to(device), d_disc)
        torch.cuda.synchronize(device)
        err_discovered = float((d_disc.cpu() - ref).abs().max().item())

    passed = bool(
        impulse["sfa_complete_64"]
        and impulse["sfb_complete_32"]
        and err_discovered is not None
        and err_discovered == 0.0
    )
    return {
        "passed": passed,
        "shape": [16, 8, 64],
        "sfa_covered_count": impulse["sfa_covered_count"],
        "sfb_covered_count": impulse["sfb_covered_count"],
        "sfa_complete_64": impulse["sfa_complete_64"],
        "sfb_complete_32": impulse["sfb_complete_32"],
        "sfa_matches_expected": impulse["sfa_matches_expected"],
        "sfb_matches_expected": impulse["sfb_matches_expected"],
        "sfa_multi_hits": impulse["sfa_multi_hits"],
        "sfb_multi_hits": impulse["sfb_multi_hits"],
        "sfa_hardware_map": impulse["sfa_map_json"],
        "sfb_hardware_map": impulse["sfb_map_json"],
        "nonuniform_expected_layout_max_abs_err": err_expected,
        "nonuniform_discovered_layout_max_abs_err": err_discovered,
    }


def _run_fp8_mma_probe(ext: Any, device: torch.device) -> dict[str, Any]:
    a_exact, b_exact, a_rand, b_rand = make_probe_fp8_inputs()
    ref_exact = fp8_reference_matmul_16x8x32(a_exact, b_exact)
    ref_rand = fp8_reference_matmul_16x8x32(a_rand, b_rand)

    d_exact = torch.empty((16, 8), device=device, dtype=torch.float32)
    d_rand = torch.empty((16, 8), device=device, dtype=torch.float32)
    ext.probe_mma_fp8_m16n8k32(a_exact.to(device), b_exact.to(device), d_exact)
    ext.probe_mma_fp8_m16n8k32(a_rand.to(device), b_rand.to(device), d_rand)
    torch.cuda.synchronize(device)

    err_exact = float((d_exact.cpu() - ref_exact).abs().max().item())
    err_rand = float((d_rand.cpu() - ref_rand).abs().max().item())
    passed = bool(math.isfinite(err_exact) and err_exact == 0.0 and math.isfinite(err_rand) and err_rand < 1e-4)
    return {
        "passed": passed,
        "shape": [16, 8, 32],
        "exact_inputs_max_abs_err": err_exact,
        "random_inputs_max_abs_err": err_rand,
    }


def _run_int8_mma_probe(ext: Any, device: torch.device) -> dict[str, Any]:
    a_s8, b_s8 = make_probe_int8_inputs()
    ref = int8_reference_matmul_16x8x32(a_s8, b_s8)

    d_out = torch.empty((16, 8), device=device, dtype=torch.int32)
    ext.probe_mma_int8_m16n8k32(a_s8.to(device), b_s8.to(device), d_out)
    torch.cuda.synchronize(device)

    err = int((d_out.cpu() - ref).abs().max().item())
    return {
        "passed": err == 0,
        "shape": [16, 8, 32],
        "max_abs_err": err,
    }


def run_sm120a_isa_probe(
    *,
    arch: str = DEFAULT_ARCH,
    node: str | None = None,
    card: str | None = None,
    cache_dir: Path | str | None = None,
    force_rebuild: bool = False,
) -> dict[str, Any]:
    """Run the full Blackwell ``sm_120a`` 5-minute ISA micro-probe and SASS/ptxas/CuTe audit.

    Fails fast on CPU without CUDA; never falls back silently.
    """
    if not torch.cuda.is_available():
        raise RuntimeError(
            "run_sm120a_isa_probe requires an active CUDA GPU (torch.cuda.is_available() is False; no CPU fallback)"
        )

    device = torch.device("cuda", int(torch.cuda.current_device()))
    cap = tuple(torch.cuda.get_device_capability(device))
    card_pin = _validate_card_pin(node, card, device)
    telemetry = _query_gpu_telemetry(card_pin.get("pci_bus_id"))
    ptxas_preflight = probe_ptxas_sm120a_mnemonics(arch=arch)
    print(
        f"[gate75-sm120a-probe] ptxas_preflight={json.dumps(ptxas_preflight, sort_keys=True)}",
        flush=True,
    )

    extra_flags = [
        f"-DRF_NVFP4_MMA_VARIANT={int(ptxas_preflight['nvfp4_mma_variant_id'])}",
        f"-DRF_HAS_CVT_BF16X2_E2M1X2={1 if ptxas_preflight['cvt_bf16x2_e2m1x2'] else 0}",
        f"-DRF_INT8_SAT_AFTER={1 if ptxas_preflight['int8_mma_sat_after'] else 0}",
    ]
    ext, build_meta = compile_sm120a_cuda_extension(
        "gate75_sm120a_isa_probe",
        SM120A_PROBE_CU,
        cpp_source=SM120A_PROBE_CPP,
        arch=arch,
        extra_nvcc_flags=extra_flags,
        cache_dir=cache_dir,
        force_rebuild=force_rebuild,
        require_cuda_device=True,
    )

    sass_audit = audit_so_sass_kernels(build_meta["so_path"])
    cvt_res = _run_cvt_probe(ext, device)
    nvfp4_res = _run_nvfp4_mma_probe(ext, device)
    fp8_res = _run_fp8_mma_probe(ext, device)
    int8_res = _run_int8_mma_probe(ext, device)
    cute_diag = probe_cute_dsl_sm120a_support(device)

    all_passed = bool(
        cvt_res["passed"] and nvfp4_res["passed"] and fp8_res["passed"] and int8_res["passed"]
    )
    return {
        "schema": "gate75_sm120a_isa_probe_v1",
        "git_head": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": torch.cuda.get_device_name(device),
        "compute_capability": list(cap),
        "arch": arch,
        "torch_version": torch.__version__,
        "torch_cuda": torch.version.cuda,
        "card_pin": card_pin,
        "gpu_telemetry": telemetry,
        "ptxas_preflight": ptxas_preflight,
        "build": build_meta,
        "sass_audit": sass_audit,
        "probes": {
            "cvt_e2m1x2": cvt_res,
            "mma_nvfp4_m16n8k64": nvfp4_res,
            "mma_fp8_m16n8k32": fp8_res,
            "mma_int8_m16n8k32": int8_res,
        },
        "cute_dsl_diagnostic": cute_diag,
        "all_isa_probes_passed": all_passed,
    }


def check_probe_sources_syntax() -> dict[str, Any]:
    """Run Mac-side mock-header C++20 ``-fsyntax-only`` on ``SM120A_PROBE_CU``, ``SM120A_PROBE_CPP``, and combined."""
    cu_res = check_cuda_source_syntax(
        SM120A_PROBE_CU,
        required_tokens=(
            "cvt.rn.satfinite.e2m1x2.f32",
            "cvt.rn.f16x2.e2m1x2",
            "cvt.rn.bf16x2.e2m1x2",
            "kind::mxf4nvf4.block_scale.scale_vec::4X",
            "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32",
            "mma.sync.aligned.m16n8k32.row.col.satfinite.s32.s8.s8.s32",
        ),
        filename="sm120a_probe.cu",
    )
    cu_bf16_res = check_cuda_source_syntax(
        SM120A_PROBE_CU,
        extra_defines=("-DRF_HAS_CVT_BF16X2_E2M1X2=1", "-DRF_INT8_SAT_AFTER=1"),
        filename="sm120a_probe_bf16.cu",
    )
    cpp_res = check_cuda_source_syntax(
        SM120A_PROBE_CPP,
        required_tokens=(
            "PYBIND11_MODULE",
            "probe_cvt_e2m1x2",
            "probe_mma_nvfp4_single",
            "probe_mma_nvfp4_scale_impulse",
            "probe_mma_fp8_m16n8k32",
            "probe_mma_int8_m16n8k32",
        ),
        filename="sm120a_probe_bind.cpp",
    )
    # Combined syntax check verifies exact extern "C" signature match between .cu definitions and .cpp declarations.
    combined_res = check_cuda_source_syntax(
        SM120A_PROBE_CU + "\n" + SM120A_PROBE_CPP,
        filename="sm120a_probe_combined.cpp",
    )
    return {
        "cu": cu_res,
        "cu_bf16_enabled": cu_bf16_res,
        "cpp": cpp_res,
        "combined": combined_res,
        "passed": bool(cu_res["passed"] and cu_bf16_res["passed"] and cpp_res["passed"] and combined_res["passed"]),
    }


# Public symbol table for Mac-side symbol resolution checks (Gate 75 Rule 3).
SM120A_EXT_SYMBOLS: dict[str, Any] = {
    "resolve_sm120a_cache_dir": resolve_sm120a_cache_dir,
    "find_cuda_tool": find_cuda_tool,
    "compute_extension_cache_key": compute_extension_cache_key,
    "parse_ptxas_verbose": parse_ptxas_verbose,
    "probe_ptxas_sm120a_mnemonics": probe_ptxas_sm120a_mnemonics,
    "patch_cuda_math_functions_h_for_glibc241": patch_cuda_math_functions_h_for_glibc241,
    "patch_cuda_math_functions_hpp_for_glibc241": patch_cuda_math_functions_hpp_for_glibc241,
    "prepare_cuda_glibc241_compat_inc": prepare_cuda_glibc241_compat_inc,
    "compile_sm120a_cuda_extension": compile_sm120a_cuda_extension,
    "parse_cuobjdump_sass": parse_cuobjdump_sass,
    "audit_so_sass_kernels": audit_so_sass_kernels,
    "check_cuda_source_syntax": check_cuda_source_syntax,
    "check_probe_sources_syntax": check_probe_sources_syntax,
    "make_probe_cvt_e2m1x2_vectors": make_probe_cvt_e2m1x2_vectors,
    "ue4m3_bytes_to_float32": ue4m3_bytes_to_float32,
    "nvfp4_reference_matmul_16x8x64": nvfp4_reference_matmul_16x8x64,
    "expected_nvfp4_scale_maps": expected_nvfp4_scale_maps,
    "pack_nvfp4_scale_regs_from_map": pack_nvfp4_scale_regs_from_map,
    "pack_nvfp4_scale_regs_expected": pack_nvfp4_scale_regs_expected,
    "make_nvfp4_impulse_probe_matrices": make_nvfp4_impulse_probe_matrices,
    "decode_nvfp4_scale_impulse_table": decode_nvfp4_scale_impulse_table,
    "make_probe_nvfp4_inputs": make_probe_nvfp4_inputs,
    "make_probe_fp8_inputs": make_probe_fp8_inputs,
    "fp8_reference_matmul_16x8x32": fp8_reference_matmul_16x8x32,
    "make_probe_int8_inputs": make_probe_int8_inputs,
    "int8_reference_matmul_16x8x32": int8_reference_matmul_16x8x32,
    "probe_cute_dsl_sm120a_support": probe_cute_dsl_sm120a_support,
    "run_sm120a_isa_probe": run_sm120a_isa_probe,
}


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Gate 75 Track B Blackwell sm_120a CUDA C++20 extension syntax check & ISA micro-probe."
    )
    parser.add_argument("--check-syntax", action="store_true", help="Run Mac/CPU mock-header C++20 -fsyntax-only check")
    parser.add_argument("--probe", action="store_true", help="Compile and run live sm_120a ISA micro-probe on GPU")
    parser.add_argument("--arch", default=DEFAULT_ARCH, help="Target CUDA architecture (default: sm_120a)")
    parser.add_argument("--node", default=None, help="Optional cluster node name for node_cards validation")
    parser.add_argument("--card", default=None, help="Optional cluster card name for node_cards validation")
    parser.add_argument("--cache-dir", default=None, help="Optional override directory for compiled .so cache")
    parser.add_argument("--force-rebuild", action="store_true", help="Ignore cached .so and recompile")
    parser.add_argument("--out", default=None, help="Optional JSON path to write report")
    args = parser.parse_args(argv)

    if not args.check_syntax and not args.probe:
        parser.error("specify --check-syntax and/or --probe")

    report: dict[str, Any] = {}
    ok = True
    if args.check_syntax:
        syn = check_probe_sources_syntax()
        report["syntax_check"] = syn
        ok = ok and bool(syn["passed"])
    if args.probe:
        probe_rep = run_sm120a_isa_probe(
            arch=args.arch,
            node=args.node,
            card=args.card,
            cache_dir=args.cache_dir,
            force_rebuild=args.force_rebuild,
        )
        report["isa_probe"] = probe_rep
        ok = ok and bool(probe_rep["all_isa_probes_passed"])

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out:
        out_path = Path(args.out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(text + "\n", encoding="utf-8")
    print(text)
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
