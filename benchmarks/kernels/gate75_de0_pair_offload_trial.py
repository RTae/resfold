"""Gate 75 Phase 1 Track B Trial B3: Fused ``de0_i4_t16_c1`` 4b+4b + 1D BF16 Diag ``BandStream`` Offload Trial.

Standalone Blackwell ``sm_120`` (and SM90+) operation trial outside ``src/``. Benchmarks fused Triton
pack/unpack kernels and a standalone 3-way async ``BandRing`` H2D/D2H overlap driver for ``de0_i4_t16_c1``
against shipping ``int4_i8lo`` (``src/kernels/residual_pair.py``) on real AF3 Pairformer block-0 activations
at ``4k_10fd`` (``4,096``) and ``8k_8vb4`` (``8,256``).

Exact ``de0_i4_t16_c1`` layout (matching Gate 73 ``quant_i4_t16_c1_2limb`` with ``w = 0`` diagonal excision):
  - ``diag_1d``: ``[N, 128]`` (or band slice ``[d0, 128]``) exact ``bfloat16`` for ``(r + r0) == (c + c0)``.
    Diagonal entries are zeroed in the 2D pair grid BEFORE computing ``hi`` or ``lo`` tile scales/nibbles.
  - GPU base (``hi``): ``z_hi [d0, d1, 64] uint8`` (symmetric INT4 ``[-7, 7] + 8``, low nibble even ch, high
    nibble odd ch) + ``s_hi [nt_r, nt_c, 128] float16`` (per-channel ``16x16`` tile FP16 scale).
    Total GPU bytes/pair = ``65.0625`` at ``4,096`` and ``65.031008`` at ``8,256``.
  - Host residual (``lo``): contiguous per-band pinned slab packing ``z_lo [d0, d1, 64] uint8`` followed by
    ``s_lo [nt_r, nt_c, 128] float16`` so 100% of the ``65.0 B/pair`` host payload transfers in a single
    contiguous PCIe DMA (``2.0923x`` / ``-52.21%`` host/PCIe cut vs shipping ``int4_i8lo`` ``136.0 B/pair``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import shutil  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import tempfile  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate73_nvfp4_codesign_proof as gate73  # noqa: E402
from benchmarks.accuracy.gate69_sm120_rate_and_closed_loop_probe import (  # noqa: E402
    _active_pci_bus_id,
    _query_gpu_telemetry,
)
from benchmarks.cluster import node_cards  # noqa: E402
from benchmarks.kernels import gate72_nvfp4_trimul_trial as gate72_trimul  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels._cute_common import cute_dsl_version, is_cute_dsl_available  # noqa: E402
from src.kernels.residual_pair import (  # noqa: E402
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_band,
    unpack_residual_pair_band,
)
from src.runtime.host_grid import HostTensor, band_bounds  # noqa: E402

# ------------------------------------------------------------------ Constants & Schema

C_PAIR = 128
HALF_C_PAIR = C_PAIR // 2  # 64 packed uint8 nibble bytes per pair
TILE_SPATIAL = 16
TILE_PAIRS = TILE_SPATIAL * TILE_SPATIAL  # 256
INT4_QMAX = 7.0
INT4_BIAS = 8
SCALE_FLOOR = 1e-7
FP16_MAX = 65504.0
MIN_PCIE_STRETCH_BYTES = 4 * (1024**3)  # >= 4 GiB per timed PCIe stretch (Gate 75 Sec 3.4 / rule 40)
GIB = float(1024**3)
MIB = float(1024**2)

# Static Triton launch geometry constants (guarded by CPU tests; SMEM << RTX_4090_SHARED_MEMORY = 101,376 B).
PACK_BLOCK_C = 32
PACK_HALF_BC = PACK_BLOCK_C // 2  # 16
PACK_NUM_WARPS = 8
UNPACK_BLOCK_C = C_PAIR  # 128 (1 CTA per 16x16 tile, loads s_hi/s_lo once)
UNPACK_HALF_C = UNPACK_BLOCK_C // 2  # 64
UNPACK_CHUNK_P = 32  # 2 rows x 16 cols per iteration, 8 static chunks per tile
UNPACK_NUM_WARPS = 4

DEFAULT_PREPARED_DIR = Path("/home/tae/protein-sequence-input-data")
DEFAULT_CASES = ("4k_10fd", "8k_8vb4")
SYNTHETIC_CASE_TOKENS: dict[str, int] = {
    "2k_30gd": 2560,
    "4k_10fd": 4096,
    "8k_8vb4": 8256,
}

# Exact Gate 75 Section 3.4 required columns + telemetry columns.
TRIAL_B3_REQUIRED_COLUMNS: tuple[str, ...] = (
    "tokens",
    "band_rows",
    "format",
    "backend",
    "gpu_bytes_per_pair",
    "host_bytes_per_pair",
    "pcie_stretch_gib",
    "pack_ms",
    "unpack_ms",
    "h2d_ms",
    "d2h_ms",
    "overlapped_band_ms",
    "peak_alloc_gib",
    "host_ram_gib",
    "row_col_sym_max_abs",
    "diag_1d_max_abs",
    "rel_rmse",
)

TRIAL_B3_TELEMETRY_COLUMNS: tuple[str, ...] = (
    "drop_first_ms",
    "spread_pct",
    "sm_clock_mhz",
    "throttle_hex",
    "peak_reserved_gib",
    "det_5x_ok",
    "pcie_cut_vs_int4_i8lo",
    "pack_unpack_ratio_vs_int4_i8lo",
    "overlapped_ratio_vs_int4_i8lo",
    "input_origin",
    "l2_cache_mib",
    "band_l2_multiple",
    "full_grid_l2_multiple",
)

TRIAL_B3_TIMING_FIELDS: tuple[str, ...] = (
    "pack_ms",
    "unpack_ms",
    "h2d_ms",
    "d2h_ms",
    "overlapped_band_ms",
)

# Gate 75 Section 5.1 Trial B3 decision thresholds.
MIN_PCIE_CUT_VS_INT4_I8LO = 1.8
MAX_PACK_UNPACK_RATIO_VS_INT4_I8LO = 1.05
MIN_PCIE_STRETCH_GIB = 4.0


def _triton_available() -> bool:
    try:
        import triton  # noqa: F401
        import triton.language as tl  # noqa: F401

        return True
    except Exception:
        return False


# ------------------------------------------------------------------ Exact Byte & Slab Helpers


def ceil_tiles(n: int) -> int:
    if n <= 0:
        raise ValueError(f"dimension must be positive, got {n}")
    return (int(n) + TILE_SPATIAL - 1) // TILE_SPATIAL


def de0_band_slab_layout(d0: int, d1: int) -> tuple[int, int, int, int, int]:
    """Return ``(nt_r, nt_c, z_lo_nbytes, s_lo_nbytes, total_slab_nbytes)`` for one ``[d0, d1]`` band.

    ``z_lo_nbytes = d0 * d1 * 64`` is always 64-byte aligned, so ``s_lo`` (float16) packs directly after
    ``z_lo`` in a single contiguous uint8 host/GPU band slab for 1-DMA PCIe transfers.
    """
    nt_r = ceil_tiles(d0)
    nt_c = ceil_tiles(d1)
    z_lo_nbytes = int(d0) * int(d1) * HALF_C_PAIR
    s_lo_nbytes = nt_r * nt_c * C_PAIR * 2
    return nt_r, nt_c, z_lo_nbytes, s_lo_nbytes, z_lo_nbytes + s_lo_nbytes


def split_de0_lo_slab(slab: torch.Tensor, d0: int, d1: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Zero-copy view of a flat ``uint8`` band slab as ``(z_lo [d0, d1, 64] uint8, s_lo [nt_r, nt_c, 128] fp16)``."""
    nt_r, nt_c, z_nbytes, s_nbytes, total = de0_band_slab_layout(d0, d1)
    if slab.ndim != 1 or slab.dtype != torch.uint8 or not slab.is_contiguous() or slab.numel() < total:
        raise ValueError(
            f"slab must be contiguous 1D uint8 with at least {total} bytes, "
            f"got {slab.dtype} {tuple(slab.shape)} contiguous={slab.is_contiguous()}"
        )
    z_lo = slab[:z_nbytes].view(d0, d1, HALF_C_PAIR)
    s_lo = slab[z_nbytes : z_nbytes + s_nbytes].view(torch.float16).view(nt_r, nt_c, C_PAIR)
    return z_lo, s_lo


def compute_trial_b3_bytes(fmt: str, n: int) -> dict[str, Any]:
    """Return exact full-grid ``[N, N, 128]`` GPU, Host, 1D-diagonal, and total byte counts.

    For ``de0_i4_t16_c1``, matches ``gate73.compute_gate73_bytes_per_pair("de0_i4_t16_c1", n)`` identically.
    """
    n_int = int(n)
    if n_int <= 0:
        raise ValueError(f"n must be positive, got {n}")
    pairs = n_int * n_int
    if fmt == "de0_i4_t16_c1":
        nt = ceil_tiles(n_int)
        diag_bytes = n_int * C_PAIR * 2
        gpu_off = pairs * HALF_C_PAIR + nt * nt * C_PAIR * 2
        gpu_bytes = gpu_off + diag_bytes
        host_bytes = pairs * HALF_C_PAIR + nt * nt * C_PAIR * 2
    elif fmt in RESIDUAL_PAIR_FORMATS:
        g_bp, h_bp = RESIDUAL_PAIR_FORMATS[fmt]
        diag_bytes = 0
        gpu_off = pairs * g_bp
        gpu_bytes = gpu_off
        host_bytes = pairs * h_bp
    else:
        raise ValueError(f"unsupported Trial B3 format {fmt!r}")

    total_bytes = gpu_bytes + host_bytes
    return {
        "fmt": fmt,
        "n": n_int,
        "gpu_bytes": int(gpu_bytes),
        "host_bytes": int(host_bytes),
        "diag_bytes": int(diag_bytes),
        "total_bytes": int(total_bytes),
        "gpu_bytes_per_pair": round(float(gpu_bytes) / float(pairs), 6),
        "host_bytes_per_pair": round(float(host_bytes) / float(pairs), 6),
        "offdiag_bytes_per_pair": round(float(gpu_off + host_bytes) / float(pairs), 6),
        "total_bytes_per_pair": round(float(total_bytes) / float(pairs), 6),
        "host_ram_gib": round(float(host_bytes) / GIB, 4),
        "gpu_storage_gib": round(float(gpu_bytes) / GIB, 4),
    }


def pcie_stretch_passes(band_or_grid_bytes: int, min_bytes: int = MIN_PCIE_STRETCH_BYTES) -> int:
    """Return minimum integer passes so ``passes * band_or_grid_bytes >= min_bytes`` (``>= 4 GiB``)."""
    if band_or_grid_bytes <= 0:
        raise ValueError(f"band_or_grid_bytes must be > 0, got {band_or_grid_bytes}")
    if min_bytes <= 0:
        raise ValueError(f"min_bytes must be > 0, got {min_bytes}")
    return max(1, (int(min_bytes) + int(band_or_grid_bytes) - 1) // int(band_or_grid_bytes))


# ------------------------------------------------------------------ Exact PyTorch Reference (Gate 73 Parity)


def _validate_band_and_offsets(
    band: torch.Tensor,
    r0: int,
    c0: int,
    delta: torch.Tensor | None = None,
) -> tuple[int, int]:
    if int(r0) % TILE_SPATIAL != 0 or int(c0) % TILE_SPATIAL != 0:
        raise ValueError(f"r0={r0}, c0={c0} must be multiples of {TILE_SPATIAL}")
    if band.ndim != 3 or band.shape[2] != C_PAIR:
        raise ValueError(f"band must have shape [d0, d1, {C_PAIR}], got {tuple(band.shape)}")
    d0, d1, _ = band.shape
    if d0 < 1 or d1 < 1:
        raise ValueError(f"band spatial dims must be positive, got {(d0, d1)}")
    if delta is not None:
        if tuple(delta.shape) != (d0, d1, C_PAIR):
            raise ValueError(f"delta shape {tuple(delta.shape)} != band shape {(d0, d1, C_PAIR)}")
        if delta.device != band.device:
            raise ValueError(f"delta device {delta.device} != band device {band.device}")
    return d0, d1


def _diag_mask(r0: int, c0: int, d0: int, d1: int, device: torch.device) -> torch.Tensor:
    ri = torch.arange(int(r0), int(r0) + int(d0), device=device)[:, None]
    cj = torch.arange(int(c0), int(c0) + int(d1), device=device)[None, :]
    return ri == cj


def _extract_diag_1d(
    src: torch.Tensor,
    r0: int,
    c0: int,
    out_diag: torch.Tensor | None = None,
) -> torch.Tensor:
    """Copy exact ``(r + r0) == (c + c0)`` entries as ``bfloat16`` into ``diag_1d [d0, 128]``.

    When ``out_diag`` is supplied, only diagonal rows hitting ``[c0, c0 + d1)`` are overwritten,
    so a shared ``[N, 128]`` diagonal buffer is never clobbered by off-diagonal blocks.
    """
    d0, d1, c = src.shape
    if out_diag is None:
        diag = torch.zeros((d0, c), device=src.device, dtype=torch.bfloat16)
    else:
        if tuple(out_diag.shape) != (d0, c) or out_diag.dtype != torch.bfloat16:
            raise ValueError(f"out_diag must be bfloat16 {(d0, c)}, got {out_diag.dtype} {tuple(out_diag.shape)}")
        diag = out_diag
    rows = torch.arange(d0, device=src.device)
    cols = rows + (int(r0) - int(c0))
    valid = (cols >= 0) & (cols < d1)
    if valid.any():
        rv = rows[valid]
        cv = cols[valid]
        diag[rv] = src[rv, cv].to(torch.bfloat16)
    return diag


def _restore_diag_1d(out: torch.Tensor, diag_1d: torch.Tensor, r0: int, c0: int) -> torch.Tensor:
    """Overwrite exact ``(r + r0) == (c + c0)`` entries in ``out [d0, d1, 128]`` from ``diag_1d [d0, 128]``."""
    d0, d1, _ = out.shape
    rows = torch.arange(d0, device=out.device)
    cols = rows + (int(r0) - int(c0))
    valid = (cols >= 0) & (cols < d1)
    if valid.any():
        rv = rows[valid]
        cv = cols[valid]
        out[rv, cv] = diag_1d[rv].to(out.dtype)
    return out


def _ieee_div(x: torch.Tensor, divisor: float) -> torch.Tensor:
    """IEEE FP32 division matching Triton ``tl.div_rn`` and ``src/kernels/residual_pair.py:99``."""
    return torch.div(x, torch.full((1,), divisor, device=x.device, dtype=x.dtype))


def _quant_limb_i4_t16_c1_torch(
    tiles: torch.Tensor,
    d0: int,
    d1: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Quantize padded ``[nt_r, 16, nt_c, 16, 128]`` float32 tiles to symmetric INT4 + per-ch FP16 scale."""
    nt_r, _, nt_c, _, _ = tiles.shape
    p0 = nt_r * TILE_SPATIAL
    p1 = nt_c * TILE_SPATIAL
    amax = tiles.abs().amax(dim=(1, 3))  # [nt_r, nt_c, 128]
    s_f16 = _ieee_div(amax, INT4_QMAX).clamp(max=FP16_MAX).to(torch.float16)
    s = s_f16.float()
    active = s > SCALE_FLOOR
    safe_s = torch.where(active, s, torch.ones_like(s))
    q_tiles = torch.where(
        active[:, None, :, None, :],
        torch.round(torch.div(tiles, safe_s[:, None, :, None, :]).clamp(-INT4_QMAX, INT4_QMAX)),
        torch.zeros_like(tiles),
    )
    q_trim = q_tiles.reshape(p0, p1, C_PAIR)[:d0, :d1]
    q_u4 = (q_trim.to(torch.int32) + INT4_BIAS).view(d0, d1, HALF_C_PAIR, 2)
    z_packed = (q_u4[..., 0] | (q_u4[..., 1] << 4)).to(torch.uint8)
    rec_tiles = q_tiles * s[:, None, :, None, :]
    return z_packed, s_f16, rec_tiles


@torch.no_grad()
def pack_de0_i4_t16_c1_torch(
    band: torch.Tensor,
    *,
    r0: int = 0,
    c0: int = 0,
    delta: torch.Tensor | None = None,
    out_bufs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Exact FP32 PyTorch reference packer for ``de0_i4_t16_c1`` matching Gate 73 ``quant_i4_t16_c1_2limb``."""
    d0, d1 = _validate_band_and_offsets(band, r0, c0, delta)
    src = (band.float() + delta.float()) if delta is not None else band.float()
    diag_out = out_bufs["diag_1d"] if (out_bufs is not None and "diag_1d" in out_bufs) else None
    diag_1d = _extract_diag_1d(src, r0, c0, out_diag=diag_out)

    # Zero diagonal entries in 2D BEFORE computing hi or lo tile scales/nibbles.
    dmask = _diag_mask(r0, c0, d0, d1, band.device)
    clean = torch.where(dmask.unsqueeze(-1), torch.zeros_like(src), src)

    pad_r = (-d0) % TILE_SPATIAL
    pad_c = (-d1) % TILE_SPATIAL
    xp = F.pad(clean, (0, 0, 0, pad_c, 0, pad_r)) if (pad_r or pad_c) else clean
    nt_r = xp.shape[0] // TILE_SPATIAL
    nt_c = xp.shape[1] // TILE_SPATIAL
    tiles = xp.view(nt_r, TILE_SPATIAL, nt_c, TILE_SPATIAL, C_PAIR)

    z_hi_val, s_hi_val, rec_hi_tiles = _quant_limb_i4_t16_c1_torch(tiles, d0, d1)
    # Residual stays strictly 0.0 on diagonal and out-of-bounds padded slots.
    rem_tiles = tiles - rec_hi_tiles
    z_lo_val, s_lo_val, _ = _quant_limb_i4_t16_c1_torch(rem_tiles, d0, d1)

    if out_bufs is None:
        return {
            "z_hi": z_hi_val.contiguous(),
            "s_hi": s_hi_val.contiguous(),
            "z_lo": z_lo_val.contiguous(),
            "s_lo": s_lo_val.contiguous(),
            "diag_1d": diag_1d.contiguous(),
        }

    out_bufs["z_hi"].copy_(z_hi_val)
    out_bufs["s_hi"].copy_(s_hi_val)
    out_bufs["z_lo"].copy_(z_lo_val)
    out_bufs["s_lo"].copy_(s_lo_val)
    return {
        "z_hi": out_bufs["z_hi"],
        "s_hi": out_bufs["s_hi"],
        "z_lo": out_bufs["z_lo"],
        "s_lo": out_bufs["s_lo"],
        "diag_1d": diag_1d,
    }


@torch.no_grad()
def unpack_de0_i4_t16_c1_torch(
    packed: dict[str, torch.Tensor],
    *,
    r0: int = 0,
    c0: int = 0,
    include_lo: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Exact FP32 PyTorch reference unpacker for ``de0_i4_t16_c1`` with exact 1D BF16 diagonal overwrite."""
    if int(r0) % TILE_SPATIAL != 0 or int(c0) % TILE_SPATIAL != 0:
        raise ValueError(f"r0={r0}, c0={c0} must be multiples of {TILE_SPATIAL}")
    z_hi = packed["z_hi"]
    s_hi = packed["s_hi"]
    diag_1d = packed["diag_1d"]
    d0, d1, half_c = z_hi.shape
    if half_c != HALF_C_PAIR:
        raise ValueError(f"z_hi last dim must be {HALF_C_PAIR}, got {half_c}")

    s_hi_exp = s_hi.float().repeat_interleave(TILE_SPATIAL, dim=0).repeat_interleave(TILE_SPATIAL, dim=1)[:d0, :d1]
    p_hi = z_hi.to(torch.int32)
    q_hi = torch.stack(((p_hi & 0x0F) - INT4_BIAS, ((p_hi >> 4) & 0x0F) - INT4_BIAS), dim=-1).view(d0, d1, C_PAIR)
    rec = q_hi.float() * s_hi_exp

    if include_lo and packed.get("z_lo") is not None:
        z_lo = packed["z_lo"]
        s_lo = packed["s_lo"]
        s_lo_exp = (
            s_lo.float().repeat_interleave(TILE_SPATIAL, dim=0).repeat_interleave(TILE_SPATIAL, dim=1)[:d0, :d1]
        )
        p_lo = z_lo.to(torch.int32)
        q_lo = torch.stack(((p_lo & 0x0F) - INT4_BIAS, ((p_lo >> 4) & 0x0F) - INT4_BIAS), dim=-1).view(d0, d1, C_PAIR)
        rec = rec + q_lo.float() * s_lo_exp

    out_bf16 = rec.to(torch.bfloat16)
    _restore_diag_1d(out_bf16, diag_1d, r0, c0)
    if out is not None:
        out.copy_(out_bf16)
        return out
    return out_bf16


# ------------------------------------------------------------------ Fused Triton GPU Kernels (CUDA)

if _triton_available():
    import triton
    import triton.language as tl

    _T_INT4_QMAX = tl.constexpr(INT4_QMAX)
    _T_INT4_BIAS_F = tl.constexpr(float(INT4_BIAS))
    _T_INT4_BIAS_I = tl.constexpr(INT4_BIAS)
    _T_SCALE_FLOOR = tl.constexpr(SCALE_FLOOR)
    _T_FP16_MAX = tl.constexpr(FP16_MAX)

    @triton.jit
    def _round_even(x, qmax):
        """IEEE round-to-nearest-even clamped to ``[-qmax, qmax]`` (matches ``src/kernels/_residual_pair_triton.py``)."""
        xc = tl.minimum(tl.maximum(x, -qmax), qmax)
        f = tl.floor(xc)
        frac = xc - f
        is_odd = (f.to(tl.int32) & 1) != 0
        return tl.where((frac > 0.5) | ((frac == 0.5) & is_odd), f + 1.0, f)

    @triton.jit(
        do_not_specialize=[
            "sx0", "sx1", "sd0", "sd1",
            "sh0", "sh1", "sl0", "sl1",
            "ssh0", "ssh1", "ssl0", "ssl1",
            "sdg0", "d0", "d1", "r0", "c0",
        ]
    )
    def _pack_de0_i4_t16_c1_kernel(
        X_ptr,
        D_ptr,
        Z_HI_ptr,
        S_HI_ptr,
        Z_LO_ptr,
        S_LO_ptr,
        DIAG_ptr,
        sx0, sx1,
        sd0, sd1,
        sh0, sh1,
        sl0, sl1,
        ssh0, ssh1,
        ssl0, ssl1,
        sdg0,
        d0, d1,
        r0, c0,
        HAS_DELTA: tl.constexpr,
        BLOCK_C: tl.constexpr,
        HALF_BC: tl.constexpr,
    ):
        """Single-pass fused ``16x16x1`` packer: loads ``[256, BLOCK_C]`` BF16 ONCE, packs ``hi`` and ``lo`` in regs."""
        tr = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)
        cg = tl.program_id(2).to(tl.int64)

        p = tl.arange(0, 256).to(tl.int64)
        dr = p // 16
        dc = p % 16
        r = tr * 16 + dr
        c = tc * 16 + dc
        in_bounds = (r < d0) & (c < d1)
        is_diag = in_bounds & ((r + r0) == (c + c0))
        valid_offdiag = in_bounds & (~is_diag)
        tile_has_diag = (tr * 16 + r0) == (tc * 16 + c0)

        ch_offs = cg * BLOCK_C + tl.arange(0, BLOCK_C).to(tl.int64)
        byte_offs = cg * HALF_BC + tl.arange(0, HALF_BC).to(tl.int64)
        m2d = in_bounds[:, None]

        x_row = r * sx0 + c * sx1
        x = tl.load(X_ptr + x_row[:, None] + ch_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
        if HAS_DELTA:
            d_row = r * sd0 + c * sd1
            delta = tl.load(D_ptr + d_row[:, None] + ch_offs[None, :], mask=m2d, other=0.0).to(tl.float32)
            x = x + delta

        if tile_has_diag:
            tl.store(DIAG_ptr + (r * sdg0)[:, None] + ch_offs[None, :], x.to(tl.bfloat16), mask=is_diag[:, None])

        clean = tl.where(valid_offdiag[:, None], x, 0.0)

        # Limb 1 (GPU hi): symmetric INT4 [-7, 7]+8 with per-channel FP16 scale over 16x16 tile.
        amax_hi = tl.max(tl.abs(clean), axis=0)
        raw_s_hi = tl.minimum(tl.div_rn(amax_hi, tl.full((), _T_INT4_QMAX, tl.float32)), _T_FP16_MAX)
        s_hi_f16 = raw_s_hi.to(tl.float16)
        s_hi = s_hi_f16.to(tl.float32)
        active_hi = s_hi > _T_SCALE_FLOOR
        safe_s_hi = tl.where(active_hi, s_hi, 1.0)
        q_hi = tl.where(active_hi[None, :], _round_even(tl.div_rn(clean, safe_s_hi[None, :]), _T_INT4_QMAX), 0.0)

        q_hi_u4 = (q_hi + _T_INT4_BIAS_F).to(tl.int32)
        qe_hi, qo_hi = tl.split(tl.reshape(q_hi_u4, (256, HALF_BC, 2)))
        packed_hi = (qe_hi | (qo_hi << 4)).to(tl.uint8)
        hi_row = r * sh0 + c * sh1
        tl.store(Z_HI_ptr + hi_row[:, None] + byte_offs[None, :], packed_hi, mask=m2d)
        tl.store(S_HI_ptr + tr * ssh0 + tc * ssh1 + ch_offs, s_hi_f16)

        # Limb 2 (Host lo): compute residual strictly in registers (zero second global read).
        rem = tl.where(valid_offdiag[:, None], clean - q_hi * s_hi[None, :], 0.0)
        amax_lo = tl.max(tl.abs(rem), axis=0)
        raw_s_lo = tl.minimum(tl.div_rn(amax_lo, tl.full((), _T_INT4_QMAX, tl.float32)), _T_FP16_MAX)
        s_lo_f16 = raw_s_lo.to(tl.float16)
        s_lo = s_lo_f16.to(tl.float32)
        active_lo = s_lo > _T_SCALE_FLOOR
        safe_s_lo = tl.where(active_lo, s_lo, 1.0)
        q_lo = tl.where(active_lo[None, :], _round_even(tl.div_rn(rem, safe_s_lo[None, :]), _T_INT4_QMAX), 0.0)

        q_lo_u4 = (q_lo + _T_INT4_BIAS_F).to(tl.int32)
        qe_lo, qo_lo = tl.split(tl.reshape(q_lo_u4, (256, HALF_BC, 2)))
        packed_lo = (qe_lo | (qo_lo << 4)).to(tl.uint8)
        lo_row = r * sl0 + c * sl1
        tl.store(Z_LO_ptr + lo_row[:, None] + byte_offs[None, :], packed_lo, mask=m2d)
        tl.store(S_LO_ptr + tr * ssl0 + tc * ssl1 + ch_offs, s_lo_f16)

    @triton.jit(
        do_not_specialize=[
            "sh0", "sh1", "sl0", "sl1",
            "ssh0", "ssh1", "ssl0", "ssl1",
            "sdg0", "so0", "so1",
            "d0", "d1", "r0", "c0",
        ]
    )
    def _unpack_de0_i4_t16_c1_kernel(
        Z_HI_ptr,
        S_HI_ptr,
        Z_LO_ptr,
        S_LO_ptr,
        DIAG_ptr,
        OUT_ptr,
        sh0, sh1,
        sl0, sl1,
        ssh0, ssh1,
        ssl0, ssl1,
        sdg0,
        so0, so1,
        d0, d1,
        r0, c0,
        HAS_LO: tl.constexpr,
    ):
        """Tile-cached fused unpacker: loads ``s_hi[128]`` and ``s_lo[128]`` once per 16x16 tile, streams 8x32 pairs."""
        tr = tl.program_id(0).to(tl.int64)
        tc = tl.program_id(1).to(tl.int64)

        ch_offs = tl.arange(0, 128).to(tl.int64)
        byte_offs = tl.arange(0, 64).to(tl.int64)
        s_hi = tl.load(S_HI_ptr + tr * ssh0 + tc * ssh1 + ch_offs).to(tl.float32)
        if HAS_LO:
            s_lo = tl.load(S_LO_ptr + tr * ssl0 + tc * ssl1 + ch_offs).to(tl.float32)

        tile_has_diag = (tr * 16 + r0) == (tc * 16 + c0)
        p_local = tl.arange(0, 32).to(tl.int64)
        dc = p_local % 16
        c = tc * 16 + dc
        c_valid = c < d1
        dr_in_chunk = p_local // 16

        for chunk in tl.static_range(8):
            r = tr * 16 + chunk * 2 + dr_in_chunk
            in_bounds = (r < d0) & c_valid
            m2d = in_bounds[:, None]

            hi_row = r * sh0 + c * sh1
            p_hi = tl.load(Z_HI_ptr + hi_row[:, None] + byte_offs[None, :], mask=m2d, other=0x88).to(tl.int32)
            qe_hi = ((p_hi & 0x0F) - _T_INT4_BIAS_I).to(tl.float32)
            qo_hi = (((p_hi >> 4) & 0x0F) - _T_INT4_BIAS_I).to(tl.float32)
            rec = tl.interleave(qe_hi, qo_hi) * s_hi[None, :]

            if HAS_LO:
                lo_row = r * sl0 + c * sl1
                p_lo = tl.load(Z_LO_ptr + lo_row[:, None] + byte_offs[None, :], mask=m2d, other=0x88).to(tl.int32)
                qe_lo = ((p_lo & 0x0F) - _T_INT4_BIAS_I).to(tl.float32)
                qo_lo = (((p_lo >> 4) & 0x0F) - _T_INT4_BIAS_I).to(tl.float32)
                rec = rec + tl.interleave(qe_lo, qo_lo) * s_lo[None, :]

            out_bf16 = rec.to(tl.bfloat16)
            if tile_has_diag:
                is_diag = in_bounds & ((r + r0) == (c + c0))
                diag_bf16 = tl.load(
                    DIAG_ptr + (r * sdg0)[:, None] + ch_offs[None, :],
                    mask=is_diag[:, None],
                    other=0.0,
                ).to(tl.bfloat16)
                out_bf16 = tl.where(is_diag[:, None], diag_bf16, out_bf16)

            out_row = r * so0 + c * so1
            tl.store(OUT_ptr + out_row[:, None] + ch_offs[None, :], out_bf16, mask=m2d)


@torch.no_grad()
def pack_de0_i4_t16_c1_triton(
    band: torch.Tensor,
    *,
    r0: int = 0,
    c0: int = 0,
    delta: torch.Tensor | None = None,
    out_bufs: dict[str, torch.Tensor] | None = None,
) -> dict[str, torch.Tensor]:
    """Fused single-pass Triton GPU packer for ``de0_i4_t16_c1`` (strict fail-fast; never falls back to torch)."""
    if not (band.is_cuda and _triton_available()):
        raise RuntimeError(
            f"pack_de0_i4_t16_c1_triton requires CUDA and Triton (got device={band.device}); no fallback"
        )
    d0, d1 = _validate_band_and_offsets(band, r0, c0, delta)
    nt_r = ceil_tiles(d0)
    nt_c = ceil_tiles(d1)

    src_b = band if band.stride(2) == 1 else band.contiguous()
    has_delta = delta is not None
    del_b = (delta if delta.stride(2) == 1 else delta.contiguous()) if has_delta else src_b

    if out_bufs is None:
        z_hi = torch.empty((d0, d1, HALF_C_PAIR), device=band.device, dtype=torch.uint8)
        s_hi = torch.empty((nt_r, nt_c, C_PAIR), device=band.device, dtype=torch.float16)
        z_lo = torch.empty((d0, d1, HALF_C_PAIR), device=band.device, dtype=torch.uint8)
        s_lo = torch.empty((nt_r, nt_c, C_PAIR), device=band.device, dtype=torch.float16)
        diag_1d = torch.zeros((d0, C_PAIR), device=band.device, dtype=torch.bfloat16)
    else:
        z_hi = out_bufs["z_hi"]
        s_hi = out_bufs["s_hi"]
        z_lo = out_bufs["z_lo"]
        s_lo = out_bufs["s_lo"]
        diag_1d = out_bufs["diag_1d"]

    if z_hi.stride(2) != 1 or z_lo.stride(2) != 1 or s_hi.stride(2) != 1 or s_lo.stride(2) != 1 or diag_1d.stride(1) != 1:
        raise ValueError("pack_de0_i4_t16_c1_triton output buffers must have innermost stride == 1")

    grid = (nt_r, nt_c, C_PAIR // PACK_BLOCK_C)
    with torch.cuda.device(band.device):
        _pack_de0_i4_t16_c1_kernel[grid](
            src_b,
            del_b,
            z_hi,
            s_hi,
            z_lo,
            s_lo,
            diag_1d,
            src_b.stride(0), src_b.stride(1),
            del_b.stride(0), del_b.stride(1),
            z_hi.stride(0), z_hi.stride(1),
            z_lo.stride(0), z_lo.stride(1),
            s_hi.stride(0), s_hi.stride(1),
            s_lo.stride(0), s_lo.stride(1),
            diag_1d.stride(0),
            d0, d1,
            int(r0), int(c0),
            HAS_DELTA=has_delta,
            BLOCK_C=PACK_BLOCK_C,
            HALF_BC=PACK_HALF_BC,
            num_warps=PACK_NUM_WARPS,
        )
    return {
        "z_hi": z_hi,
        "s_hi": s_hi,
        "z_lo": z_lo,
        "s_lo": s_lo,
        "diag_1d": diag_1d,
    }


@torch.no_grad()
def unpack_de0_i4_t16_c1_triton(
    packed: dict[str, torch.Tensor],
    *,
    r0: int = 0,
    c0: int = 0,
    include_lo: bool = True,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Fused tile-cached Triton GPU unpacker for ``de0_i4_t16_c1`` (strict fail-fast; never falls back to torch)."""
    z_hi = packed["z_hi"]
    if not (z_hi.is_cuda and _triton_available()):
        raise RuntimeError(
            f"unpack_de0_i4_t16_c1_triton requires CUDA and Triton (got device={z_hi.device}); no fallback"
        )
    if int(r0) % TILE_SPATIAL != 0 or int(c0) % TILE_SPATIAL != 0:
        raise ValueError(f"r0={r0}, c0={c0} must be multiples of {TILE_SPATIAL}")

    d0, d1, half_c = z_hi.shape
    if half_c != HALF_C_PAIR:
        raise ValueError(f"z_hi last dim must be {HALF_C_PAIR}, got {half_c}")
    s_hi = packed["s_hi"]
    diag_1d = packed["diag_1d"]
    has_lo = bool(include_lo and packed.get("z_lo") is not None)
    z_lo = packed["z_lo"] if has_lo else z_hi
    s_lo = packed["s_lo"] if has_lo else s_hi

    if out is None:
        out_t = torch.empty((d0, d1, C_PAIR), device=z_hi.device, dtype=torch.bfloat16)
    else:
        if tuple(out.shape) != (d0, d1, C_PAIR) or out.dtype != torch.bfloat16:
            raise ValueError(f"out must be bfloat16 {(d0, d1, C_PAIR)}, got {out.dtype} {tuple(out.shape)}")
        out_t = out

    if z_hi.stride(2) != 1 or z_lo.stride(2) != 1 or s_hi.stride(2) != 1 or s_lo.stride(2) != 1 or out_t.stride(2) != 1 or diag_1d.stride(1) != 1:
        raise ValueError("unpack_de0_i4_t16_c1_triton tensors must have innermost stride == 1")

    nt_r = ceil_tiles(d0)
    nt_c = ceil_tiles(d1)
    grid = (nt_r, nt_c)
    with torch.cuda.device(z_hi.device):
        _unpack_de0_i4_t16_c1_kernel[grid](
            z_hi,
            s_hi,
            z_lo,
            s_lo,
            diag_1d,
            out_t,
            z_hi.stride(0), z_hi.stride(1),
            z_lo.stride(0), z_lo.stride(1),
            s_hi.stride(0), s_hi.stride(1),
            s_lo.stride(0), s_lo.stride(1),
            diag_1d.stride(0),
            out_t.stride(0), out_t.stride(1),
            d0, d1,
            int(r0), int(c0),
            HAS_LO=has_lo,
            num_warps=UNPACK_NUM_WARPS,
        )
    return out_t


# ------------------------------------------------------------------ Standalone 3-Way BandRing Drivers


def _build_band_slab_plan(n: int, band_rows: int, fmt: str) -> tuple[list[dict[str, Any]], int, int]:
    """Build exact per-band pinned host byte offsets for one full ``[N, N, 128]`` row-band sweep."""
    if band_rows <= 0 or band_rows % TILE_SPATIAL != 0:
        raise ValueError(f"band_rows must be a positive multiple of {TILE_SPATIAL}, got {band_rows}")
    plan: list[dict[str, Any]] = []
    offset = 0
    max_slab = 0
    for r0, r1 in band_bounds(n, band_rows):
        d0 = r1 - r0
        if fmt == "de0_i4_t16_c1":
            nt_r, nt_c, z_nb, s_nb, slab_nb = de0_band_slab_layout(d0, n)
            tr0 = r0 // TILE_SPATIAL
            tr1 = tr0 + nt_r
        elif fmt == "int4_i8lo":
            _, h_bp = RESIDUAL_PAIR_FORMATS[fmt]
            nt_r, nt_c, z_nb, s_nb = 0, 0, d0 * n * h_bp, 0
            slab_nb = z_nb
            tr0, tr1 = 0, 0
        else:
            raise ValueError(f"unsupported BandRing format {fmt!r}")
        plan.append(
            {
                "r0": int(r0),
                "r1": int(r1),
                "d0": int(d0),
                "tr0": int(tr0),
                "tr1": int(tr1),
                "nt_r": int(nt_r),
                "nt_c": int(nt_c),
                "host_off": int(offset),
                "z_lo_nbytes": int(z_nb),
                "s_lo_nbytes": int(s_nb),
                "slab_nbytes": int(slab_nb),
            }
        )
        offset += slab_nb
        if slab_nb > max_slab:
            max_slab = slab_nb
    return plan, offset, max_slab


def _run_pcie_only_sweeps(
    host_tensor: HostTensor,
    ring_bufs: list[torch.Tensor],
    plan: list[dict[str, Any]],
    *,
    direction: str,
    n_sweeps: int,
    device: torch.device,
) -> None:
    """Run ``n_sweeps`` full-grid async H2D or D2H sweeps on the dedicated copy stream (``>= 4 GiB``)."""
    stream = host_tensor.stream("load" if direction == "h2d" else "store", device)
    current = torch.cuda.current_stream(device)
    stream.wait_stream(current)
    host_data = host_tensor.data
    assert host_data is not None
    n_slots = len(ring_bufs)
    idx = 0
    with torch.cuda.device(device), torch.cuda.stream(stream):
        for _ in range(n_sweeps):
            for entry in plan:
                nb = entry["slab_nbytes"]
                off = entry["host_off"]
                h_view = host_data[off : off + nb]
                g_view = ring_bufs[idx % n_slots][:nb]
                if direction == "h2d":
                    g_view.copy_(h_view, non_blocking=True)
                else:
                    h_view.copy_(g_view, non_blocking=True)
                idx += 1
    current.wait_stream(stream)


def run_de0_band_ring_pass(
    *,
    z_hi_full: torch.Tensor,
    s_hi_full: torch.Tensor,
    diag_1d_full: torch.Tensor,
    host_lo: HostTensor,
    ring_bufs: list[torch.Tensor],
    work_buf: torch.Tensor,
    plan: list[dict[str, Any]],
    n_sweeps: int,
    device: torch.device,
) -> None:
    """3-way async ``BandRing`` overlap (``H2D[b+1] || (unpack[b] + pack[b]) || D2H[b-1]``) for ``de0_i4_t16_c1``."""
    compute_stream = torch.cuda.current_stream(device)
    load_stream = host_lo.stream("load", device)
    store_stream = host_lo.stream("store", device)
    host_data = host_lo.data
    assert host_data is not None

    n_slots = len(ring_bufs)
    assert n_slots >= 3, f"3-way BandRing requires >= 3 staging slots, got {n_slots}"
    num_bands = len(plan)
    total_steps = n_sweeps * num_bands
    n_cols = int(z_hi_full.shape[1])

    begin = torch.cuda.Event()
    begin.record(compute_stream)
    slot_free: list[torch.cuda.Event] = [begin] * n_slots
    slot_loaded: list[torch.cuda.Event | None] = [None] * n_slots
    host_ready: list[torch.cuda.Event | None] = [None] * num_bands

    def _issue_h2d(step_idx: int) -> None:
        slot = step_idx % n_slots
        b_idx = step_idx % num_bands
        entry = plan[b_idx]
        nb = entry["slab_nbytes"]
        off = entry["host_off"]
        load_stream.wait_event(slot_free[slot])
        prev_host = host_ready[b_idx]
        if prev_host is not None:
            load_stream.wait_event(prev_host)
        with torch.cuda.device(device), torch.cuda.stream(load_stream):
            ring_bufs[slot][:nb].copy_(host_data[off : off + nb], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(load_stream)
        slot_loaded[slot] = ev

    try:
        if total_steps > 0:
            _issue_h2d(0)
        for step in range(total_steps):
            if num_bands > 1 and step + 1 < total_steps:
                _issue_h2d(step + 1)
            slot = step % n_slots
            b_idx = step % num_bands
            entry = plan[b_idx]
            r0, r1, d0 = entry["r0"], entry["r1"], entry["d0"]
            tr0, tr1 = entry["tr0"], entry["tr1"]
            nb = entry["slab_nbytes"]
            off = entry["host_off"]

            ev_load = slot_loaded[slot]
            assert ev_load is not None
            compute_stream.wait_event(ev_load)

            z_lo_view, s_lo_view = split_de0_lo_slab(ring_bufs[slot][:nb], d0, n_cols)
            packed_slice = {
                "z_hi": z_hi_full[r0:r1],
                "s_hi": s_hi_full[tr0:tr1],
                "z_lo": z_lo_view,
                "s_lo": s_lo_view,
                "diag_1d": diag_1d_full[r0:r1],
            }
            work_view = work_buf[:d0]
            unpack_de0_i4_t16_c1_triton(packed_slice, r0=r0, c0=0, include_lo=True, out=work_view)
            pack_de0_i4_t16_c1_triton(work_view, r0=r0, c0=0, out_bufs=packed_slice)

            ev_comp = torch.cuda.Event()
            ev_comp.record(compute_stream)
            store_stream.wait_event(ev_comp)
            with torch.cuda.device(device), torch.cuda.stream(store_stream):
                host_data[off : off + nb].copy_(ring_bufs[slot][:nb], non_blocking=True)
            ev_store = torch.cuda.Event()
            ev_store.record(store_stream)
            slot_free[slot] = ev_store
            host_ready[b_idx] = ev_store
            if num_bands == 1 and step + 1 < total_steps:
                _issue_h2d(step + 1)
    finally:
        compute_stream.wait_stream(load_stream)
        compute_stream.wait_stream(store_stream)


def run_int4_i8lo_band_ring_pass(
    *,
    z_hi_full: torch.Tensor,
    host_lo: HostTensor,
    ring_bufs: list[torch.Tensor],
    work_buf: torch.Tensor,
    plan: list[dict[str, Any]],
    n_sweeps: int,
    device: torch.device,
) -> None:
    """3-way async ``BandRing`` overlap (``H2D[b+1] || (unpack[b] + pack[b]) || D2H[b-1]``) for ``int4_i8lo``."""
    compute_stream = torch.cuda.current_stream(device)
    load_stream = host_lo.stream("load", device)
    store_stream = host_lo.stream("store", device)
    host_data = host_lo.data
    assert host_data is not None

    n_slots = len(ring_bufs)
    assert n_slots >= 3, f"3-way BandRing requires >= 3 staging slots, got {n_slots}"
    num_bands = len(plan)
    total_steps = n_sweeps * num_bands
    n_cols = int(z_hi_full.shape[1])
    _, lo_bp = RESIDUAL_PAIR_FORMATS["int4_i8lo"]

    begin = torch.cuda.Event()
    begin.record(compute_stream)
    slot_free: list[torch.cuda.Event] = [begin] * n_slots
    slot_loaded: list[torch.cuda.Event | None] = [None] * n_slots
    host_ready: list[torch.cuda.Event | None] = [None] * num_bands

    def _issue_h2d(step_idx: int) -> None:
        slot = step_idx % n_slots
        b_idx = step_idx % num_bands
        entry = plan[b_idx]
        nb = entry["slab_nbytes"]
        off = entry["host_off"]
        load_stream.wait_event(slot_free[slot])
        prev_host = host_ready[b_idx]
        if prev_host is not None:
            load_stream.wait_event(prev_host)
        with torch.cuda.device(device), torch.cuda.stream(load_stream):
            ring_bufs[slot][:nb].copy_(host_data[off : off + nb], non_blocking=True)
        ev = torch.cuda.Event()
        ev.record(load_stream)
        slot_loaded[slot] = ev

    try:
        if total_steps > 0:
            _issue_h2d(0)
        for step in range(total_steps):
            if num_bands > 1 and step + 1 < total_steps:
                _issue_h2d(step + 1)
            slot = step % n_slots
            b_idx = step % num_bands
            entry = plan[b_idx]
            r0, r1, d0 = entry["r0"], entry["r1"], entry["d0"]
            nb = entry["slab_nbytes"]
            off = entry["host_off"]

            ev_load = slot_loaded[slot]
            assert ev_load is not None
            compute_stream.wait_event(ev_load)

            z_hi_slice = z_hi_full[r0:r1]
            z_lo_band = ring_bufs[slot][:nb].view(d0, n_cols, lo_bp)
            work_view = work_buf[:d0]
            unpack_residual_pair_band(z_hi_slice, z_lo_band, out=work_view, fmt="int4_i8lo", backend="triton")
            pack_residual_pair_band(work_view, z_hi_slice, z_lo_band, fmt="int4_i8lo", backend="triton")

            ev_comp = torch.cuda.Event()
            ev_comp.record(compute_stream)
            store_stream.wait_event(ev_comp)
            with torch.cuda.device(device), torch.cuda.stream(store_stream):
                host_data[off : off + nb].copy_(ring_bufs[slot][:nb], non_blocking=True)
            ev_store = torch.cuda.Event()
            ev_store.record(store_stream)
            slot_free[slot] = ev_store
            host_ready[b_idx] = ev_store
            if num_bands == 1 and step + 1 < total_steps:
                _issue_h2d(step + 1)
    finally:
        compute_stream.wait_stream(load_stream)
        compute_stream.wait_stream(store_stream)


# ------------------------------------------------------------------ Telemetry, Audit, Precheck, Verdict


def _probe_backend_support(device: torch.device | None) -> dict[str, Any]:
    """Probe CUDA, Triton, and CuTe DSL availability; label missing kernels explicitly ``not_runnable``."""
    triton_ok = _triton_available()
    triton_ver = None
    if triton_ok:
        import triton

        triton_ver = getattr(triton, "__version__", "unknown")
    cute_pkg = is_cute_dsl_available()
    cute_ver = cute_dsl_version()
    cuda_ok = bool(device is not None and device.type == "cuda" and torch.cuda.is_available())
    cap = list(torch.cuda.get_device_capability(device)) if cuda_ok else []
    l2_bytes = int(torch.cuda.get_device_properties(device).L2_cache_size) if cuda_ok else 0

    return {
        "cuda_available": cuda_ok,
        "torch_cuda": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(device) if cuda_ok else "cpu",
        "compute_capability": cap,
        "l2_cache_bytes": l2_bytes,
        "l2_cache_mib": round(l2_bytes / MIB, 2) if l2_bytes > 0 else 0.0,
        "triton": {
            "status": "runnable" if (cuda_ok and triton_ok) else "not_runnable",
            "version": triton_ver,
        },
        "cute": {
            "status": "not_runnable",
            "cutlass_installed": cute_pkg,
            "cutlass_version": cute_ver,
            "reason": "de0_i4_t16_c1_cute_kernel_not_implemented_in_trial_b3_primary_triton_pass",
        },
        "torch": {
            "status": "runnable",
            "version": torch.__version__,
        },
    }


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


def _audit_triton_kernels() -> dict[str, Any]:
    """Collect launched Triton kernel names, SMEM bytes, and optional ``cuobjdump`` ELF symbol audit."""
    cuobjdump_bin = shutil.which("cuobjdump")
    audit: dict[str, Any] = {
        "cuobjdump_path": cuobjdump_bin,
        "cuobjdump_available": cuobjdump_bin is not None,
        "rtx4090_smem_limit_bytes": int(kconst.RTX_4090_SHARED_MEMORY),
        "kernels": {},
    }
    if not _triton_available():
        return audit

    targets: list[tuple[str, Any]] = [
        ("de0_i4_t16_c1_pack", globals().get("_pack_de0_i4_t16_c1_kernel")),
        ("de0_i4_t16_c1_unpack", globals().get("_unpack_de0_i4_t16_c1_kernel")),
    ]
    try:
        from src.kernels import _residual_pair_triton as rpt

        targets.extend(
            [
                ("int4_i8lo_pack", getattr(rpt, "_pack_int4_i8lo_kernel", None)),
                ("int4_i8lo_unpack", getattr(rpt, "_unpack_int4_i8lo_kernel", None)),
            ]
        )
    except Exception:
        pass

    for label, kobj in targets:
        if kobj is None:
            continue
        kinfo: dict[str, Any] = {
            "fn_name": getattr(getattr(kobj, "fn", None), "__name__", str(kobj)),
            "variants": [],
        }
        cache_obj = getattr(kobj, "cache", None)
        compiled_items: list[Any] = []
        if isinstance(cache_obj, dict):
            for v in cache_obj.values():
                if isinstance(v, dict):
                    compiled_items.extend(v.values())
                else:
                    compiled_items.append(v)
        for comp in compiled_items[:4]:
            meta = getattr(comp, "metadata", None)
            shared = getattr(meta, "shared", None) if meta is not None else None
            name = getattr(comp, "name", None)
            var_rec: dict[str, Any] = {
                "compiled_name": name,
                "shared_bytes": int(shared) if shared is not None else None,
                "fits_rtx4090_smem": (int(shared) <= int(kconst.RTX_4090_SHARED_MEMORY)) if shared is not None else None,
            }
            asm = getattr(comp, "asm", None)
            cubin = asm.get("cubin") if isinstance(asm, dict) else None
            if cuobjdump_bin is not None and isinstance(cubin, (bytes, bytearray)) and len(cubin) > 0:
                try:
                    with tempfile.NamedTemporaryFile(suffix=".cubin", delete=True) as tf:
                        tf.write(cubin)
                        tf.flush()
                        out = subprocess.check_output(
                            [cuobjdump_bin, "--list-elf", tf.name],
                            text=True,
                            stderr=subprocess.DEVNULL,
                            timeout=10,
                        )
                        syms = [ln.strip() for ln in out.splitlines() if ln.strip()]
                        var_rec["cuobjdump_elf"] = syms[:8]
                except Exception as exc:
                    var_rec["cuobjdump_error"] = f"{type(exc).__name__}: {exc}"
            kinfo["variants"].append(var_rec)
        audit["kernels"][label] = kinfo
    return audit


def _time_steady_stretch(
    fn: Callable[[], Any],
    *,
    warmup: int = 3,
    stretch_seconds: float = 30.0,
    min_repeats: int = 11,
    divisor: float = 1.0,
    auto_batch_ms: float = 50.0,
    pci_bus: str | None = None,
) -> dict[str, Any]:
    """Warm up, then time one op in a steady clock stretch until ``stretch_seconds`` and ``min_repeats`` complete."""
    for _ in range(max(1, int(warmup))):
        fn()
    torch.cuda.synchronize()

    # Single calibration call to choose inner batching for sub-ms kernels so launch overhead never skews timing.
    c0, c1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    c0.record()
    fn()
    c1.record()
    torch.cuda.synchronize()
    cal_ms = max(float(c0.elapsed_time(c1)), 1e-4)

    if auto_batch_ms > 0.0 and cal_ms < auto_batch_ms:
        inner_reps = max(1, min(64, int(round(auto_batch_ms / cal_ms))))
    else:
        inner_reps = 1

    per_unit_times: list[float] = []
    sm_clocks: list[float] = []
    throttles: list[str] = []
    t_start = time.perf_counter()
    last_tel_t = t_start - 10.0
    max_repeats = max(int(min_repeats) * 4, 2000)

    while True:
        s_ev = torch.cuda.Event(enable_timing=True)
        e_ev = torch.cuda.Event(enable_timing=True)
        s_ev.record()
        for _ in range(inner_reps):
            fn()
        e_ev.record()
        torch.cuda.synchronize()
        elapsed_ms = float(s_ev.elapsed_time(e_ev))
        per_unit_times.append(elapsed_ms / (float(inner_reps) * float(divisor)))

        now = time.perf_counter()
        if (now - last_tel_t) >= 5.0 or len(per_unit_times) == 1:
            tel = _query_gpu_telemetry(pci_bus)
            if tel.get("sm_clock_mhz") is not None:
                sm_clocks.append(float(tel["sm_clock_mhz"]))
            if tel.get("throttle_reasons"):
                tr_str = str(tel["throttle_reasons"]).strip()
                if tr_str and tr_str not in throttles:
                    throttles.append(tr_str)
            last_tel_t = now

        if len(per_unit_times) >= int(min_repeats) and (
            (now - t_start) >= float(stretch_seconds) or len(per_unit_times) >= max_repeats
        ):
            break

    # Final telemetry sample at stretch end (outside timer).
    tel_end = _query_gpu_telemetry(pci_bus)
    if tel_end.get("sm_clock_mhz") is not None:
        sm_clocks.append(float(tel_end["sm_clock_mhz"]))
    if tel_end.get("throttle_reasons"):
        tr_str = str(tel_end["throttle_reasons"]).strip()
        if tr_str and tr_str not in throttles:
            throttles.append(tr_str)

    wall_s = time.perf_counter() - t_start
    med = float(statistics.median(per_unit_times))
    drop_first = float(statistics.median(per_unit_times[1:])) if len(per_unit_times) > 1 else med
    mn, mx = float(min(per_unit_times)), float(max(per_unit_times))
    spread = (100.0 * (mx - mn) / med) if med > 0.0 else 0.0
    clk_med = round(float(statistics.median(sm_clocks)), 1) if sm_clocks else None
    throttle_hex = ",".join(throttles) if throttles else "unknown"

    return {
        "median_ms": round(med, 5),
        "drop_first_ms": round(drop_first, 5),
        "min_ms": round(mn, 5),
        "max_ms": round(mx, 5),
        "spread_pct": round(spread, 2),
        "repeats": len(per_unit_times),
        "inner_reps": int(inner_reps),
        "stretch_wall_s": round(wall_s, 2),
        "sm_clock_mhz": clk_med,
        "throttle_hex": throttle_hex,
    }


def _make_synthetic_grid_cpu(n: int, seed: int = 75) -> torch.Tensor:
    """Deterministic synthetic ``[N, N, 128]`` BF16 grid on CPU with realistic 18x diagonal spikes."""
    gen = torch.Generator(device="cpu").manual_seed(seed + int(n))
    act = (0.4 * torch.randn((n, n, C_PAIR), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    idx = torch.arange(n)
    act[idx, idx] *= 18.0
    if n > 1:
        act[idx[:-1], idx[1:]] *= 6.0
        act[idx[1:], idx[:-1]] *= 6.0
    return act


def run_precheck_worker(device: torch.device) -> dict[str, Any]:
    """Child-process pre-check: runs Triton pack/unpack twice on aligned, tail, strided, and BandRing shapes."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("precheck worker requires CUDA")
    if not _triton_available():
        raise RuntimeError("precheck worker requires Triton")

    checks: dict[str, Any] = {}
    gen = torch.Generator(device="cpu").manual_seed(7501)

    for label, d0, d1, r0, c0 in (
        ("aligned_32x48", 32, 48, 0, 0),
        ("tail_37x53_off16", 37, 53, 16, 16),
    ):
        band = torch.randn((d0, d1, C_PAIR), generator=gen, dtype=torch.bfloat16).to(device)
        delta = (0.1 * torch.randn((d0, d1, C_PAIR), generator=gen, dtype=torch.bfloat16)).to(device)
        # Inject strong diagonal spike on intersecting entries.
        rows = torch.arange(d0, device=device)
        cols = rows + (r0 - c0)
        v = (cols >= 0) & (cols < d1)
        if v.any():
            band[rows[v], cols[v]] *= 35.0

        ref_p = pack_de0_i4_t16_c1_torch(band, r0=r0, c0=c0)
        ref_u = unpack_de0_i4_t16_c1_torch(ref_p, r0=r0, c0=c0, include_lo=True)
        ref_hi = unpack_de0_i4_t16_c1_torch(ref_p, r0=r0, c0=c0, include_lo=False)

        # Call twice to catch race / uninitialized memory bugs.
        tri_p1 = pack_de0_i4_t16_c1_triton(band, r0=r0, c0=c0)
        tri_u1 = unpack_de0_i4_t16_c1_triton(tri_p1, r0=r0, c0=c0, include_lo=True)
        tri_p2 = pack_de0_i4_t16_c1_triton(band, r0=r0, c0=c0)
        tri_u2 = unpack_de0_i4_t16_c1_triton(tri_p2, r0=r0, c0=c0, include_lo=True)
        tri_hi = unpack_de0_i4_t16_c1_triton(tri_p1, r0=r0, c0=c0, include_lo=False)
        torch.cuda.synchronize(device)

        det_ok = bool(
            torch.equal(tri_u1, tri_u2)
            and torch.equal(tri_p1["z_hi"], tri_p2["z_hi"])
            and torch.equal(tri_p1["z_lo"], tri_p2["z_lo"])
            and torch.equal(tri_p1["s_hi"], tri_p2["s_hi"])
            and torch.equal(tri_p1["s_lo"], tri_p2["s_lo"])
            and torch.equal(tri_p1["diag_1d"], tri_p2["diag_1d"])
        )
        parity_max = float((tri_u1.float() - ref_u.float()).abs().max().item())
        hi_parity_max = float((tri_hi.float() - ref_hi.float()).abs().max().item())
        diag_err = (
            float((tri_u1[rows[v], cols[v]].float() - band[rows[v], cols[v]].float()).abs().max().item())
            if v.any()
            else 0.0
        )

        # Row-vs-col transpose symmetry on Triton kernel.
        tri_t_p = pack_de0_i4_t16_c1_triton(band.transpose(0, 1).contiguous(), r0=c0, c0=r0)
        tri_t_u = unpack_de0_i4_t16_c1_triton(tri_t_p, r0=c0, c0=r0, include_lo=True).transpose(0, 1).contiguous()
        sym_err = float((tri_u1.float() - tri_t_u.float()).abs().max().item())

        # Fused delta add+pack check.
        ref_d = unpack_de0_i4_t16_c1_torch(pack_de0_i4_t16_c1_torch(band, r0=r0, c0=c0, delta=delta), r0=r0, c0=c0)
        tri_d = unpack_de0_i4_t16_c1_triton(pack_de0_i4_t16_c1_triton(band, r0=r0, c0=c0, delta=delta), r0=r0, c0=c0)
        delta_err = float((tri_d.float() - ref_d.float()).abs().max().item())

        # Gate 73 exact parity check.
        dmask = _diag_mask(r0, c0, d0, d1, device)
        g73_ref = gate73.quant_i4_t16_c1_2limb(band, valid=~dmask)
        g73_err = float((tri_u1.float() - g73_ref.float()).abs().max().item())

        finite_ok = bool(tri_u1.isfinite().all().item() and tri_hi.isfinite().all().item() and tri_d.isfinite().all().item())
        ok = bool(det_ok and finite_ok and parity_max == 0.0 and hi_parity_max == 0.0 and diag_err == 0.0 and sym_err == 0.0 and delta_err == 0.0 and g73_err == 0.0)
        checks[label] = {
            "ok": ok,
            "det_2x_ok": det_ok,
            "finite_ok": finite_ok,
            "triton_vs_torch_max_abs": parity_max,
            "hi_only_max_abs": hi_parity_max,
            "diag_1d_max_abs": diag_err,
            "row_col_sym_max_abs": sym_err,
            "delta_max_abs": delta_err,
            "gate73_max_abs": g73_err,
        }
        if not ok:
            raise AssertionError(f"Precheck failed on {label}: {checks[label]}")

    # Strided column-slice canary preservation check.
    d0, d1 = 37, 53
    nt_r, nt_c = ceil_tiles(d0), ceil_tiles(d1)
    canary = 0x5A
    z_hi_pad = torch.full((d0, d1 + 16, HALF_C_PAIR), canary, device=device, dtype=torch.uint8)
    s_hi_pad = torch.full((nt_r, nt_c + 2, C_PAIR), 3.25, device=device, dtype=torch.float16)
    band_c = torch.randn((d0, d1, C_PAIR), generator=gen, dtype=torch.bfloat16).to(device)
    out_bufs = {
        "z_hi": z_hi_pad[:, 8 : 8 + d1],
        "s_hi": s_hi_pad[:, 1 : 1 + nt_c],
        "z_lo": torch.empty((d0, d1, HALF_C_PAIR), device=device, dtype=torch.uint8),
        "s_lo": torch.empty((nt_r, nt_c, C_PAIR), device=device, dtype=torch.float16),
        "diag_1d": torch.zeros((d0, C_PAIR), device=device, dtype=torch.bfloat16),
    }
    pack_de0_i4_t16_c1_triton(band_c, r0=0, c0=16, out_bufs=out_bufs)
    torch.cuda.synchronize(device)
    canary_ok = bool(
        z_hi_pad[:, :8].eq(canary).all().item()
        and z_hi_pad[:, 8 + d1 :].eq(canary).all().item()
        and s_hi_pad[:, :1].eq(3.25).all().item()
        and s_hi_pad[:, 1 + nt_c :].eq(3.25).all().item()
    )
    checks["strided_canary"] = {"ok": canary_ok}
    if not canary_ok:
        raise AssertionError("Strided column-slice canary corrupted during pack_de0_i4_t16_c1_triton")

    # Operation-level 3-way BandRing round-trip precheck (called twice).
    n_sm, br_sm = 64, 32
    nt_sm = ceil_tiles(n_sm)
    grid_sm = torch.randn((n_sm, n_sm, C_PAIR), generator=gen, dtype=torch.bfloat16).to(device)
    idx_sm = torch.arange(n_sm, device=device)
    grid_sm[idx_sm, idx_sm] *= 20.0
    plan_sm, host_nb_sm, max_slab_sm = _build_band_slab_plan(n_sm, br_sm, "de0_i4_t16_c1")
    z_hi_sm = torch.empty((n_sm, n_sm, HALF_C_PAIR), device=device, dtype=torch.uint8)
    s_hi_sm = torch.empty((nt_sm, nt_sm, C_PAIR), device=device, dtype=torch.float16)
    diag_sm = torch.zeros((n_sm, C_PAIR), device=device, dtype=torch.bfloat16)
    ring_sm = [torch.empty(max_slab_sm, device=device, dtype=torch.uint8) for _ in range(3)]
    work_sm = torch.empty((br_sm, n_sm, C_PAIR), device=device, dtype=torch.bfloat16)
    with HostTensor(host_nb_sm, torch.uint8, pin=True) as host_sm:
        for b in ring_sm:
            b.record_stream(host_sm.stream("load", device))
            b.record_stream(host_sm.stream("store", device))
        assert host_sm.data is not None
        for entry in plan_sm:
            r0, r1, d0_e = entry["r0"], entry["r1"], entry["d0"]
            tr0, tr1 = entry["tr0"], entry["tr1"]
            nb, off = entry["slab_nbytes"], entry["host_off"]
            z_lo_v, s_lo_v = split_de0_lo_slab(ring_sm[0][:nb], d0_e, n_sm)
            pack_de0_i4_t16_c1_triton(
                grid_sm[r0:r1],
                r0=r0,
                c0=0,
                out_bufs={
                    "z_hi": z_hi_sm[r0:r1],
                    "s_hi": s_hi_sm[tr0:tr1],
                    "z_lo": z_lo_v,
                    "s_lo": s_lo_v,
                    "diag_1d": diag_sm[r0:r1],
                },
            )
            host_sm.data[off : off + nb].copy_(ring_sm[0][:nb], non_blocking=False)
        torch.cuda.synchronize(device)
        snap_host = host_sm.data.clone()
        snap_zhi = z_hi_sm.clone()
        snap_shi = s_hi_sm.clone()
        snap_diag = diag_sm.clone()

        run_de0_band_ring_pass(
            z_hi_full=z_hi_sm,
            s_hi_full=s_hi_sm,
            diag_1d_full=diag_sm,
            host_lo=host_sm,
            ring_bufs=ring_sm,
            work_buf=work_sm,
            plan=plan_sm,
            n_sweeps=2,
            device=device,
        )
        torch.cuda.synchronize(device)
        out1_h = host_sm.data.clone()
        out1_z = z_hi_sm.clone()

        host_sm.data.copy_(snap_host)
        z_hi_sm.copy_(snap_zhi)
        s_hi_sm.copy_(snap_shi)
        diag_sm.copy_(snap_diag)
        run_de0_band_ring_pass(
            z_hi_full=z_hi_sm,
            s_hi_full=s_hi_sm,
            diag_1d_full=diag_sm,
            host_lo=host_sm,
            ring_bufs=ring_sm,
            work_buf=work_sm,
            plan=plan_sm,
            n_sweeps=2,
            device=device,
        )
        torch.cuda.synchronize(device)
        ring_ok = bool(torch.equal(out1_h, host_sm.data) and torch.equal(out1_z, z_hi_sm) and torch.equal(diag_sm, grid_sm[idx_sm, idx_sm]))
    checks["band_ring_de0_2x"] = {"ok": ring_ok}
    if not ring_ok:
        raise AssertionError("Operation-level 3-way BandRing precheck failed")

    # Shipping int4_i8lo Triton precheck (2x identical).
    g_bp, h_bp = RESIDUAL_PAIR_FORMATS["int4_i8lo"]
    b_i48 = grid_sm[:32].contiguous()
    zh1 = torch.empty((32, n_sm, g_bp), device=device, dtype=torch.uint8)
    zl1 = torch.empty((32, n_sm, h_bp), device=device, dtype=torch.uint8)
    uo1 = torch.empty_like(b_i48)
    zh2 = torch.empty_like(zh1)
    zl2 = torch.empty_like(zl1)
    uo2 = torch.empty_like(b_i48)
    pack_residual_pair_band(b_i48, zh1, zl1, fmt="int4_i8lo", backend="triton")
    unpack_residual_pair_band(zh1, zl1, out=uo1, fmt="int4_i8lo", backend="triton")
    pack_residual_pair_band(b_i48, zh2, zl2, fmt="int4_i8lo", backend="triton")
    unpack_residual_pair_band(zh2, zl2, out=uo2, fmt="int4_i8lo", backend="triton")
    torch.cuda.synchronize(device)
    i48_ok = bool(torch.equal(uo1, uo2) and uo1.isfinite().all().item())
    checks["int4_i8lo_2x"] = {"ok": i48_ok}
    if not i48_ok:
        raise AssertionError("Shipping int4_i8lo Triton precheck failed")

    return {"passed": True, "checks": checks}


def _spawn_child_precheck(device_str: str, timeout_s: int) -> dict[str, Any]:
    """Run ``--precheck-worker`` in an isolated child process with a hard timeout."""
    cmd = [sys.executable, str(Path(__file__).resolve()), "--precheck-worker", "--device", device_str]
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=int(timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        return {"passed": False, "error": f"precheck timed out after {timeout_s}s", "stderr": str(exc.stderr or "")}
    if proc.returncode != 0:
        return {
            "passed": False,
            "returncode": int(proc.returncode),
            "stdout": proc.stdout[-2000:],
            "stderr": proc.stderr[-2000:],
        }
    try:
        return json.loads(proc.stdout)
    except Exception as exc:
        return {"passed": False, "error": f"invalid precheck JSON: {exc}", "stdout": proc.stdout[-2000:]}


def evaluate_trial_b3_verdict(report: dict[str, Any]) -> dict[str, Any]:
    """Evaluate Gate 75 Section 5.1 Trial B3 GO/NO-GO verdict across all measured lengths."""
    reasons: list[str] = []
    synthetic_only = False

    precheck = report.get("precheck")
    if not isinstance(precheck, dict):
        reasons.append("child_precheck_missing")
    elif precheck.get("skipped", False):
        reasons.append("child_precheck_skipped")
    elif precheck.get("passed") is not True:
        reasons.append("child_precheck_failed")

    rows = report.get("rows", [])
    if not rows:
        return {
            "verdict": "NO-GO",
            "synthetic_only": False,
            "by_tokens": {},
            "reasons": [*reasons, "no_rows_measured"],
        }

    # Check required schema columns on every row.
    for idx, row in enumerate(rows):
        missing = [col for col in TRIAL_B3_REQUIRED_COLUMNS if col not in row]
        if missing:
            reasons.append(f"row[{idx}]: missing required columns {missing}")

    grouped: dict[int, dict[str, dict[str, Any]]] = {}
    for row in rows:
        tok = int(row.get("tokens", 0))
        fmt = str(row.get("format", ""))
        backend = str(row.get("backend", ""))
        if backend == "triton":
            grouped.setdefault(tok, {})[fmt] = row

    if not grouped:
        return {
            "verdict": "NO-GO",
            "synthetic_only": False,
            "by_tokens": {},
            "reasons": [*reasons, "no_triton_rows_measured"],
        }

    by_tokens: dict[str, dict[str, Any]] = {}
    for tok in sorted(grouped):
        pair = grouped[tok]
        base = pair.get("int4_i8lo")
        cand = pair.get("de0_i4_t16_c1")
        if base is None or cand is None:
            reasons.append(f"n{tok}: missing paired rows (have {sorted(pair)})")
            continue

        # Synthetic input guard (Rule 1: generated inputs never decide a keep).
        for tag, r in (("int4_i8lo", base), ("de0_i4_t16_c1", cand)):
            if str(r.get("input_origin", "")) == "generated_input":
                synthetic_only = True
                if "generated_input_not_keep_eligible" not in reasons:
                    reasons.append("generated_input_not_keep_eligible")
            for tf in TRIAL_B3_TIMING_FIELDS:
                val = r.get(tf)
                if val is None or not math.isfinite(float(val)) or float(val) <= 0.0:
                    reasons.append(f"n{tok}/{tag}: non-positive or invalid {tf}={val}")
            stretch_gib = float(r.get("pcie_stretch_gib", 0.0))
            if not math.isfinite(stretch_gib) or stretch_gib < MIN_PCIE_STRETCH_GIB:
                reasons.append(f"n{tok}/{tag}: pcie_stretch_gib={stretch_gib:.3f} < {MIN_PCIE_STRETCH_GIB:.1f}")

        if cand.get("det_5x_ok") is not True:
            reasons.append(f"n{tok}/de0_i4_t16_c1: det_5x_ok={cand.get('det_5x_ok')!r} (must be True)")
        if base.get("det_5x_ok") is False:
            reasons.append(f"n{tok}/int4_i8lo: det_5x_ok=False")

        sym_err = float(cand.get("row_col_sym_max_abs", float("inf")))
        if not math.isfinite(sym_err) or sym_err != 0.0:
            reasons.append(f"n{tok}/de0_i4_t16_c1: row_col_sym_max_abs={sym_err} != 0.0")

        diag_err = float(cand.get("diag_1d_max_abs", float("inf")))
        if not math.isfinite(diag_err) or diag_err != 0.0:
            reasons.append(f"n{tok}/de0_i4_t16_c1: diag_1d_max_abs={diag_err} != 0.0")

        if "triton_torch_parity_max_abs" in cand and cand["triton_torch_parity_max_abs"] is not None:
            tt_err = float(cand["triton_torch_parity_max_abs"])
            if not math.isfinite(tt_err) or tt_err != 0.0:
                reasons.append(f"n{tok}/de0_i4_t16_c1: triton_torch_parity_max_abs={tt_err} != 0.0")
        if "gate73_parity_max_abs" in cand and cand["gate73_parity_max_abs"] is not None:
            g73_err = float(cand["gate73_parity_max_abs"])
            if not math.isfinite(g73_err) or g73_err != 0.0:
                reasons.append(f"n{tok}/de0_i4_t16_c1: gate73_parity_max_abs={g73_err} != 0.0")

        b_host_bp = float(base.get("host_bytes_per_pair", 0.0))
        c_host_bp = float(cand.get("host_bytes_per_pair", 0.0))
        pcie_cut = (b_host_bp / c_host_bp) if c_host_bp > 0.0 else 0.0
        if pcie_cut < MIN_PCIE_CUT_VS_INT4_I8LO:
            reasons.append(f"n{tok}: pcie_cut_vs_int4_i8lo={pcie_cut:.4f}x < {MIN_PCIE_CUT_VS_INT4_I8LO:.2f}x")

        b_pu = float(base.get("pack_ms", 0.0)) + float(base.get("unpack_ms", 0.0))
        c_pu = float(cand.get("pack_ms", 0.0)) + float(cand.get("unpack_ms", 0.0))
        pu_ratio = (c_pu / b_pu) if b_pu > 0.0 else float("inf")
        if not math.isfinite(pu_ratio) or pu_ratio > MAX_PACK_UNPACK_RATIO_VS_INT4_I8LO:
            reasons.append(
                f"n{tok}: pack_unpack_ratio_vs_int4_i8lo={pu_ratio:.4f}x > {MAX_PACK_UNPACK_RATIO_VS_INT4_I8LO:.2f}x"
            )

        b_ov = float(base.get("overlapped_band_ms", 0.0))
        c_ov = float(cand.get("overlapped_band_ms", 0.0))
        ov_ratio = (c_ov / b_ov) if b_ov > 0.0 else float("inf")

        by_tokens[f"n{tok}"] = {
            "tokens": tok,
            "pcie_cut_vs_int4_i8lo": round(pcie_cut, 4),
            "pack_unpack_ratio_vs_int4_i8lo": round(pu_ratio, 4) if math.isfinite(pu_ratio) else None,
            "overlapped_ratio_vs_int4_i8lo": round(ov_ratio, 4) if math.isfinite(ov_ratio) else None,
            "de0_host_ram_gib": cand.get("host_ram_gib"),
            "int4_i8lo_host_ram_gib": base.get("host_ram_gib"),
            "de0_peak_alloc_gib": cand.get("peak_alloc_gib"),
            "int4_i8lo_peak_alloc_gib": base.get("peak_alloc_gib"),
        }

    return {
        "verdict": "GO" if not reasons else "NO-GO",
        "synthetic_only": synthetic_only,
        "by_tokens": by_tokens,
        "reasons": reasons,
    }


# ------------------------------------------------------------------ Full Trial B3 Runner (CUDA)


def _check_determinism_5x_band(run_fn: Callable[[], torch.Tensor]) -> bool:
    """Run ``run_fn`` 5 times on identical inputs and require bit-identical BF16 output (CPU-chunked)."""
    ref_cpu: torch.Tensor | None = None
    for _ in range(5):
        out = run_fn()
        torch.cuda.synchronize(out.device)
        if ref_cpu is None:
            ref_cpu = out.detach().cpu()
        else:
            rows = int(out.shape[0])
            for r0 in range(0, rows, 128):
                r1 = min(rows, r0 + 128)
                if not torch.equal(out[r0:r1].detach().cpu(), ref_cpu[r0:r1]):
                    return False
    return True


def _measure_format_on_grid(
    fmt: str,
    act_cpu: torch.Tensor,
    *,
    band_rows: int,
    device: torch.device,
    warmup: int,
    stretch_seconds: float,
    min_repeats: int,
    input_origin: str,
    l2_bytes: int,
    pci_bus: str | None,
) -> dict[str, Any]:
    """Measure isolated pack/unpack/H2D/D2H, 3-way BandRing overlap, memory peaks, parity, and 5x determinism."""
    n = int(act_cpu.shape[0])
    rb = min(int(band_rows), n)
    if rb % TILE_SPATIAL != 0:
        rb = (rb // TILE_SPATIAL) * TILE_SPATIAL
    if rb <= 0:
        raise ValueError(f"effective band_rows must be >= {TILE_SPATIAL}, got {rb} for N={n}")

    byte_info = compute_trial_b3_bytes(fmt, n)
    plan, total_host_bytes, max_slab_bytes = _build_band_slab_plan(n, rb, fmt)
    assert total_host_bytes == byte_info["host_bytes"], (
        f"slab plan host bytes {total_host_bytes} != formula {byte_info['host_bytes']} for {fmt} N={n}"
    )

    n_sweeps = pcie_stretch_passes(total_host_bytes, MIN_PCIE_STRETCH_BYTES)
    stretch_bytes = int(n_sweeps * total_host_bytes)
    effective_bands = float(n_sweeps) * (float(n) / float(rb))

    # Clean memory baseline before allocating this format's full N x N state.
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats(device)

    nt = ceil_tiles(n)
    ring_bufs = [torch.zeros(max_slab_bytes, device=device, dtype=torch.uint8) for _ in range(3)]
    work_buf = torch.empty((rb, n, C_PAIR), device=device, dtype=torch.bfloat16)

    z_hi_full: torch.Tensor | None = None
    s_hi_full: torch.Tensor | None = None
    diag_1d_full: torch.Tensor | None = None

    with HostTensor(total_host_bytes, torch.uint8, pin=True) as host_lo:
        load_s = host_lo.stream("load", device)
        store_s = host_lo.stream("store", device)
        for b in ring_bufs:
            b.record_stream(load_s)
            b.record_stream(store_s)
        assert host_lo.data is not None

        if fmt == "de0_i4_t16_c1":
            z_hi_full = torch.empty((n, n, HALF_C_PAIR), device=device, dtype=torch.uint8)
            s_hi_full = torch.empty((nt, nt, C_PAIR), device=device, dtype=torch.float16)
            diag_1d_full = torch.zeros((n, C_PAIR), device=device, dtype=torch.bfloat16)
        else:
            g_bp, _ = RESIDUAL_PAIR_FORMATS[fmt]
            z_hi_full = torch.empty((n, n, g_bp), device=device, dtype=torch.uint8)

        # Populate full N x N packed GPU + pinned Host grid band-by-band directly from CPU activations.
        for entry in plan:
            r0, r1, d0 = entry["r0"], entry["r1"], entry["d0"]
            tr0, tr1 = entry["tr0"], entry["tr1"]
            nb, off = entry["slab_nbytes"], entry["host_off"]
            band_gpu = work_buf[:d0]
            band_gpu.copy_(act_cpu[r0:r1], non_blocking=False)
            if fmt == "de0_i4_t16_c1":
                assert s_hi_full is not None and diag_1d_full is not None
                z_lo_v, s_lo_v = split_de0_lo_slab(ring_bufs[0][:nb], d0, n)
                pack_de0_i4_t16_c1_triton(
                    band_gpu,
                    r0=r0,
                    c0=0,
                    out_bufs={
                        "z_hi": z_hi_full[r0:r1],
                        "s_hi": s_hi_full[tr0:tr1],
                        "z_lo": z_lo_v,
                        "s_lo": s_lo_v,
                        "diag_1d": diag_1d_full[r0:r1],
                    },
                )
            else:
                _, h_bp = RESIDUAL_PAIR_FORMATS[fmt]
                z_lo_v = ring_bufs[0][:nb].view(d0, n, h_bp)
                pack_residual_pair_band(band_gpu, z_hi_full[r0:r1], z_lo_v, fmt=fmt, backend="triton")
            host_lo.data[off : off + nb].copy_(ring_bufs[0][:nb], non_blocking=False)
        torch.cuda.synchronize(device)

        # Prepare band-0 input on GPU for isolated pack/unpack + parity/determinism checks.
        b0 = plan[0]
        b0_d0 = b0["d0"]
        b0_nb = b0["slab_nbytes"]
        band0_src = act_cpu[:b0_d0].to(device=device, dtype=torch.bfloat16).contiguous()
        ring_bufs[0][:b0_nb].copy_(host_lo.data[:b0_nb], non_blocking=False)
        torch.cuda.synchronize(device)

        # Accuracy, symmetry, diagonal, Gate-73 parity, and 5x determinism checks (untimed).
        if fmt == "de0_i4_t16_c1":
            assert s_hi_full is not None and diag_1d_full is not None
            z_lo0, s_lo0 = split_de0_lo_slab(ring_bufs[0][:b0_nb], b0_d0, n)
            b0_bufs = {
                "z_hi": z_hi_full[:b0_d0],
                "s_hi": s_hi_full[: b0["tr1"]],
                "z_lo": z_lo0,
                "s_lo": s_lo0,
                "diag_1d": diag_1d_full[:b0_d0],
            }

            def _det_fn_de0(_src=band0_src, _bufs=b0_bufs, _wb=work_buf[:b0_d0]) -> torch.Tensor:
                pack_de0_i4_t16_c1_triton(_src, r0=0, c0=0, out_bufs=_bufs)
                return unpack_de0_i4_t16_c1_triton(_bufs, r0=0, c0=0, include_lo=True, out=_wb)

            det_5x_ok = _check_determinism_5x_band(_det_fn_de0)
            rec0 = _det_fn_de0()
            torch.cuda.synchronize(device)

            diff_sq = (rec0.float() - band0_src.float()).pow(2).mean().sqrt().item()
            ref_rms = max(float(band0_src.float().pow(2).mean().sqrt().item()), 1e-12)
            rel_rmse = float(diff_sq / ref_rms)
            d_idx = torch.arange(b0_d0, device=device)
            diag_1d_max_abs = float((rec0[d_idx, d_idx].float() - band0_src[d_idx, d_idx].float()).abs().max().item())

            # Sub-grid [64, 64, 128] row-vs-col symmetry & Gate 73 parity check.
            sub_n = min(64, b0_d0)
            sub = band0_src[:sub_n, :sub_n].contiguous()
            sub_p = pack_de0_i4_t16_c1_triton(sub, r0=0, c0=0)
            sub_u = unpack_de0_i4_t16_c1_triton(sub_p, r0=0, c0=0, include_lo=True)
            sub_ref = unpack_de0_i4_t16_c1_torch(pack_de0_i4_t16_c1_torch(sub, r0=0, c0=0), r0=0, c0=0)
            triton_torch_max_abs = float((sub_u.float() - sub_ref.float()).abs().max().item())
            g73_ref = gate73.quant_i4_t16_c1_2limb(sub, valid=~_diag_mask(0, 0, sub_n, sub_n, device))
            gate73_max_abs = float((sub_u.float() - g73_ref.float()).abs().max().item())

            half_s = (sub_n // 2 // TILE_SPATIAL) * TILE_SPATIAL
            if half_s >= TILE_SPATIAL:
                tile_rc = sub[:half_s, half_s : 2 * half_s].contiguous()
                p_r = pack_de0_i4_t16_c1_triton(tile_rc, r0=0, c0=half_s)
                p_c = pack_de0_i4_t16_c1_triton(tile_rc.transpose(0, 1).contiguous(), r0=half_s, c0=0)
                u_r = unpack_de0_i4_t16_c1_triton(p_r, r0=0, c0=half_s)
                u_c = unpack_de0_i4_t16_c1_triton(p_c, r0=half_s, c0=0).transpose(0, 1).contiguous()
                row_col_sym_max_abs = float((u_r.float() - u_c.float()).abs().max().item())
            else:
                row_col_sym_max_abs = 0.0

            # Restore clean band 0 into host_lo before timing.
            host_lo.data[:b0_nb].copy_(ring_bufs[0][:b0_nb], non_blocking=False)
            del sub, sub_p, sub_u, sub_ref, g73_ref

            # Timed stretches: isolated pack, isolated unpack, isolated H2D, isolated D2H, 3-way BandRing overlap.
            pack_t = _time_steady_stretch(
                lambda _src=band0_src, _bufs=b0_bufs: pack_de0_i4_t16_c1_triton(_src, r0=0, c0=0, out_bufs=_bufs),
                warmup=warmup,
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=1.0,
                auto_batch_ms=50.0,
                pci_bus=pci_bus,
            )
            unpack_t = _time_steady_stretch(
                lambda _bufs=b0_bufs, _wb=work_buf[:b0_d0]: unpack_de0_i4_t16_c1_triton(
                    _bufs, r0=0, c0=0, include_lo=True, out=_wb
                ),
                warmup=warmup,
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=1.0,
                auto_batch_ms=50.0,
                pci_bus=pci_bus,
            )
            band0_src = None
            h2d_t = _time_steady_stretch(
                lambda _hl=host_lo, _rb=ring_bufs, _pl=plan, _ns=n_sweeps, _dev=device: _run_pcie_only_sweeps(
                    _hl, _rb, _pl, direction="h2d", n_sweeps=_ns, device=_dev
                ),
                warmup=max(1, min(2, warmup)),
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=effective_bands,
                auto_batch_ms=0.0,
                pci_bus=pci_bus,
            )
            ov_t = _time_steady_stretch(
                lambda _zh=z_hi_full, _sh=s_hi_full, _dg=diag_1d_full, _hl=host_lo, _rb=ring_bufs, _wb=work_buf, _pl=plan, _ns=n_sweeps, _dev=device: run_de0_band_ring_pass(
                    z_hi_full=_zh,
                    s_hi_full=_sh,
                    diag_1d_full=_dg,
                    host_lo=_hl,
                    ring_bufs=_rb,
                    work_buf=_wb,
                    plan=_pl,
                    n_sweeps=_ns,
                    device=_dev,
                ),
                warmup=max(1, min(2, warmup)),
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=effective_bands,
                auto_batch_ms=0.0,
                pci_bus=pci_bus,
            )
            d2h_t = _time_steady_stretch(
                lambda _hl=host_lo, _rb=ring_bufs, _pl=plan, _ns=n_sweeps, _dev=device: _run_pcie_only_sweeps(
                    _hl, _rb, _pl, direction="d2h", n_sweeps=_ns, device=_dev
                ),
                warmup=max(1, min(2, warmup)),
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=effective_bands,
                auto_batch_ms=0.0,
                pci_bus=pci_bus,
            )
        else:
            g_bp, h_bp = RESIDUAL_PAIR_FORMATS[fmt]
            z_lo0_i48 = ring_bufs[0][:b0_nb].view(b0_d0, n, h_bp)

            def _det_fn_i48(_src=band0_src, _zh=z_hi_full[:b0_d0], _zl=z_lo0_i48, _wb=work_buf[:b0_d0], _f=fmt) -> torch.Tensor:
                pack_residual_pair_band(_src, _zh, _zl, fmt=_f, backend="triton")
                return unpack_residual_pair_band(_zh, _zl, out=_wb, fmt=_f, backend="triton")

            det_5x_ok = _check_determinism_5x_band(_det_fn_i48)
            rec0 = _det_fn_i48()
            torch.cuda.synchronize(device)

            diff_sq = (rec0.float() - band0_src.float()).pow(2).mean().sqrt().item()
            ref_rms = max(float(band0_src.float().pow(2).mean().sqrt().item()), 1e-12)
            rel_rmse = float(diff_sq / ref_rms)
            d_idx = torch.arange(b0_d0, device=device)
            diag_1d_max_abs = float((rec0[d_idx, d_idx].float() - band0_src[d_idx, d_idx].float()).abs().max().item())

            sub_n = min(64, b0_d0)
            half_s = (sub_n // 2 // TILE_SPATIAL) * TILE_SPATIAL
            if half_s >= TILE_SPATIAL:
                tile_rc = band0_src[:half_s, half_s : 2 * half_s].contiguous()
                zh_r = torch.empty((half_s, half_s, g_bp), device=device, dtype=torch.uint8)
                zl_r = torch.empty((half_s, half_s, h_bp), device=device, dtype=torch.uint8)
                zh_c = torch.empty_like(zh_r)
                zl_c = torch.empty_like(zl_r)
                pack_residual_pair_band(tile_rc, zh_r, zl_r, fmt=fmt, backend="triton")
                pack_residual_pair_band(tile_rc.transpose(0, 1).contiguous(), zh_c, zl_c, fmt=fmt, backend="triton")
                u_r = unpack_residual_pair_band(zh_r, zl_r, out=torch.empty_like(tile_rc), fmt=fmt, backend="triton")
                u_c = (
                    unpack_residual_pair_band(zh_c, zl_c, out=torch.empty_like(tile_rc), fmt=fmt, backend="triton")
                    .transpose(0, 1)
                    .contiguous()
                )
                row_col_sym_max_abs = float((u_r.float() - u_c.float()).abs().max().item())
                del tile_rc, zh_r, zl_r, zh_c, zl_c, u_r, u_c
            else:
                row_col_sym_max_abs = 0.0
            triton_torch_max_abs = 0.0
            gate73_max_abs = None

            host_lo.data[:b0_nb].copy_(ring_bufs[0][:b0_nb], non_blocking=False)

            pack_t = _time_steady_stretch(
                lambda _src=band0_src, _zh=z_hi_full[:b0_d0], _zl=z_lo0_i48, _f=fmt: pack_residual_pair_band(
                    _src, _zh, _zl, fmt=_f, backend="triton"
                ),
                warmup=warmup,
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=1.0,
                auto_batch_ms=50.0,
                pci_bus=pci_bus,
            )
            unpack_t = _time_steady_stretch(
                lambda _zh=z_hi_full[:b0_d0], _zl=z_lo0_i48, _wb=work_buf[:b0_d0], _f=fmt: unpack_residual_pair_band(
                    _zh, _zl, out=_wb, fmt=_f, backend="triton"
                ),
                warmup=warmup,
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=1.0,
                auto_batch_ms=50.0,
                pci_bus=pci_bus,
            )
            band0_src = None
            h2d_t = _time_steady_stretch(
                lambda _hl=host_lo, _rb=ring_bufs, _pl=plan, _ns=n_sweeps, _dev=device: _run_pcie_only_sweeps(
                    _hl, _rb, _pl, direction="h2d", n_sweeps=_ns, device=_dev
                ),
                warmup=max(1, min(2, warmup)),
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=effective_bands,
                auto_batch_ms=0.0,
                pci_bus=pci_bus,
            )
            ov_t = _time_steady_stretch(
                lambda _zh=z_hi_full, _hl=host_lo, _rb=ring_bufs, _wb=work_buf, _pl=plan, _ns=n_sweeps, _dev=device: run_int4_i8lo_band_ring_pass(
                    z_hi_full=_zh,
                    host_lo=_hl,
                    ring_bufs=_rb,
                    work_buf=_wb,
                    plan=_pl,
                    n_sweeps=_ns,
                    device=_dev,
                ),
                warmup=max(1, min(2, warmup)),
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=effective_bands,
                auto_batch_ms=0.0,
                pci_bus=pci_bus,
            )
            d2h_t = _time_steady_stretch(
                lambda _hl=host_lo, _rb=ring_bufs, _pl=plan, _ns=n_sweeps, _dev=device: _run_pcie_only_sweeps(
                    _hl, _rb, _pl, direction="d2h", n_sweeps=_ns, device=_dev
                ),
                warmup=max(1, min(2, warmup)),
                stretch_seconds=stretch_seconds,
                min_repeats=min_repeats,
                divisor=effective_bands,
                auto_batch_ms=0.0,
                pci_bus=pci_bus,
            )

        peak_alloc_gib = round(float(torch.cuda.max_memory_allocated(device)) / GIB, 4)
        peak_reserved_gib = round(float(torch.cuda.max_memory_reserved(device)) / GIB, 4)

    # Free all GPU buffers cleanly before returning.
    ring_bufs.clear()
    z_hi_full = None
    s_hi_full = None
    diag_1d_full = None
    work_buf = None
    gc.collect()
    torch.cuda.empty_cache()

    band_bf16_bytes = rb * n * C_PAIR * 2
    band_hi_bytes = (rb * n * HALF_C_PAIR + ceil_tiles(rb) * nt * C_PAIR * 2 + rb * C_PAIR * 2) if fmt == "de0_i4_t16_c1" else (rb * n * RESIDUAL_PAIR_FORMATS[fmt][0])
    band_lo_bytes = plan[0]["slab_nbytes"]
    band_working_bytes = band_bf16_bytes + band_hi_bytes + band_lo_bytes
    band_l2_mult = round(float(band_working_bytes) / float(max(l2_bytes, 1)), 3) if l2_bytes > 0 else 0.0
    full_grid_l2_mult = round(float(byte_info["gpu_bytes"]) / float(max(l2_bytes, 1)), 3) if l2_bytes > 0 else 0.0

    h2d_stretch_s = (h2d_t["median_ms"] * effective_bands) / 1000.0
    d2h_stretch_s = (d2h_t["median_ms"] * effective_bands) / 1000.0
    stretch_gib = float(stretch_bytes) / GIB

    return {
        "tokens": int(n),
        "band_rows": int(rb),
        "format": fmt,
        "backend": "triton",
        "gpu_bytes_per_pair": byte_info["gpu_bytes_per_pair"],
        "host_bytes_per_pair": byte_info["host_bytes_per_pair"],
        "pcie_stretch_gib": round(stretch_gib, 4),
        "pack_ms": pack_t["median_ms"],
        "unpack_ms": unpack_t["median_ms"],
        "h2d_ms": h2d_t["median_ms"],
        "d2h_ms": d2h_t["median_ms"],
        "overlapped_band_ms": ov_t["median_ms"],
        "peak_alloc_gib": peak_alloc_gib,
        "band0_src_copy_gib": round(float(band_bf16_bytes) / GIB, 4),
        "host_ram_gib": byte_info["host_ram_gib"],
        "row_col_sym_max_abs": round(row_col_sym_max_abs, 8),
        "diag_1d_max_abs": round(diag_1d_max_abs, 8),
        "rel_rmse": round(rel_rmse, 6),
        "drop_first_ms": ov_t["drop_first_ms"],
        "spread_pct": ov_t["spread_pct"],
        "sm_clock_mhz": ov_t["sm_clock_mhz"],
        "throttle_hex": ov_t["throttle_hex"],
        "peak_reserved_gib": peak_reserved_gib,
        "det_5x_ok": bool(det_5x_ok),
        "pcie_cut_vs_int4_i8lo": 1.0,
        "pack_unpack_ratio_vs_int4_i8lo": 1.0,
        "overlapped_ratio_vs_int4_i8lo": 1.0,
        "input_origin": input_origin,
        "l2_cache_mib": round(float(l2_bytes) / MIB, 2) if l2_bytes > 0 else 0.0,
        "band_l2_multiple": band_l2_mult,
        "full_grid_l2_multiple": full_grid_l2_mult,
        "pcie_stretch_sweeps": int(n_sweeps),
        "effective_bands_per_stretch": round(effective_bands, 3),
        "h2d_gib_per_s": round(stretch_gib / max(h2d_stretch_s, 1e-9), 2),
        "d2h_gib_per_s": round(stretch_gib / max(d2h_stretch_s, 1e-9), 2),
        "triton_torch_parity_max_abs": round(triton_torch_max_abs, 8),
        "gate73_parity_max_abs": round(gate73_max_abs, 8) if gate73_max_abs is not None else None,
        "subop_timings": {
            "pack": pack_t,
            "unpack": unpack_t,
            "h2d": h2d_t,
            "d2h": d2h_t,
            "overlapped_band": ov_t,
        },
    }


def run_trial_b3(
    device: torch.device,
    *,
    cases: Sequence[str] = DEFAULT_CASES,
    band_rows: int = 256,
    prepared_dir: Path = DEFAULT_PREPARED_DIR,
    weights_path: Path | None = None,
    synthetic_check: bool = False,
    node: str | None = None,
    card: str | None = None,
    warmup: int = 3,
    stretch_seconds: float = 30.0,
    min_repeats: int = 11,
    precheck_timeout: int = 120,
    skip_precheck: bool = False,
) -> dict[str, Any]:
    """Run full Gate 75 Phase 1 Track B Trial B3 paired offload benchmark on CUDA."""
    if device.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError("run_trial_b3 requires a CUDA device")
    if not _triton_available():
        raise RuntimeError("run_trial_b3 requires Triton")

    card_info = _validate_card_pin(node, card, device)
    support = _probe_backend_support(device)
    pci_bus = card_info.get("pci_bus_id")
    tel_before = _query_gpu_telemetry(pci_bus)
    l2_bytes = int(support["l2_cache_bytes"])

    precheck_res: dict[str, Any] = {"passed": True, "skipped": True}
    if not skip_precheck:
        precheck_res = _spawn_child_precheck(str(device), precheck_timeout)
        if not precheck_res.get("passed", False):
            report_fail: dict[str, Any] = {
                "schema_version": 1,
                "gate": "gate75_track_b_trial_b3_de0_pair_offload",
                "commit": _git_head(),
                "hostname": socket.gethostname(),
                "card_pin": card_info,
                "backend_support": support,
                "precheck": precheck_res,
                "rows": [],
                "synthetic_only": bool(synthetic_check),
            }
            report_fail["verdict"] = evaluate_trial_b3_verdict(report_fail)
            return report_fail

    rows: list[dict[str, Any]] = []
    for cname in cases:
        if synthetic_check:
            n_tok = SYNTHETIC_CASE_TOKENS.get(
                cname, int(cname.lstrip("n")) if cname.lstrip("n").isdigit() else 4096
            )
            act_cpu = _make_synthetic_grid_cpu(n_tok, seed=75)
            input_origin = "generated_input"
        else:
            act_gpu, pair_mask, w_out, w_in = gate72_trimul.load_real_af3_block0_input(
                prepared_dir / cname, weights_path, device, seed=1
            )
            act_cpu = act_gpu.detach().cpu()
            del act_gpu, pair_mask, w_out, w_in
            gc.collect()
            torch.cuda.empty_cache()
            input_origin = "real_af3_block0"

        base_row = _measure_format_on_grid(
            "int4_i8lo",
            act_cpu,
            band_rows=band_rows,
            device=device,
            warmup=warmup,
            stretch_seconds=stretch_seconds,
            min_repeats=min_repeats,
            input_origin=input_origin,
            l2_bytes=l2_bytes,
            pci_bus=pci_bus,
        )
        cand_row = _measure_format_on_grid(
            "de0_i4_t16_c1",
            act_cpu,
            band_rows=band_rows,
            device=device,
            warmup=warmup,
            stretch_seconds=stretch_seconds,
            min_repeats=min_repeats,
            input_origin=input_origin,
            l2_bytes=l2_bytes,
            pci_bus=pci_bus,
        )

        # Pair ratios inside the same job/card/process.
        pcie_cut = float(base_row["host_bytes_per_pair"]) / float(cand_row["host_bytes_per_pair"])
        b_pu = float(base_row["pack_ms"]) + float(base_row["unpack_ms"])
        c_pu = float(cand_row["pack_ms"]) + float(cand_row["unpack_ms"])
        pu_ratio = (c_pu / b_pu) if b_pu > 0.0 else float("inf")
        ov_ratio = (
            float(cand_row["overlapped_band_ms"]) / float(base_row["overlapped_band_ms"])
            if float(base_row["overlapped_band_ms"]) > 0.0
            else float("inf")
        )
        cand_row["pcie_cut_vs_int4_i8lo"] = round(pcie_cut, 4)
        cand_row["pack_unpack_ratio_vs_int4_i8lo"] = round(pu_ratio, 4) if math.isfinite(pu_ratio) else None
        cand_row["overlapped_ratio_vs_int4_i8lo"] = round(ov_ratio, 4) if math.isfinite(ov_ratio) else None
        base_row["case"] = cname
        cand_row["case"] = cname

        rows.append(base_row)
        rows.append(cand_row)

        del act_cpu
        gc.collect()
        torch.cuda.empty_cache()

    kernel_audit = _audit_triton_kernels()
    tel_after = _query_gpu_telemetry(pci_bus)

    report: dict[str, Any] = {
        "schema_version": 1,
        "gate": "gate75_track_b_trial_b3_de0_pair_offload",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "torch": torch.__version__,
        "card_pin": card_info,
        "backend_support": support,
        "telemetry_before": tel_before,
        "telemetry_after": tel_after,
        "precheck": precheck_res,
        "kernel_family_audit": kernel_audit,
        "synthetic_only": bool(synthetic_check),
        "rows": rows,
    }
    report["verdict"] = evaluate_trial_b3_verdict(report)
    return report


# ------------------------------------------------------------------ Mac-Side Symbol Resolution Table

TRIAL_B3_SYMBOLS: dict[str, Any] = {
    "de0_i4_t16_c1.torch.pack": pack_de0_i4_t16_c1_torch,
    "de0_i4_t16_c1.torch.unpack": unpack_de0_i4_t16_c1_torch,
    "de0_i4_t16_c1.triton.pack": pack_de0_i4_t16_c1_triton,
    "de0_i4_t16_c1.triton.unpack": unpack_de0_i4_t16_c1_triton,
    "int4_i8lo.torch.pack": pack_residual_pair_band,
    "int4_i8lo.torch.unpack": unpack_residual_pair_band,
    "int4_i8lo.triton.pack": pack_residual_pair_band,
    "int4_i8lo.triton.unpack": unpack_residual_pair_band,
    "band_ring.de0_i4_t16_c1": run_de0_band_ring_pass,
    "band_ring.int4_i8lo": run_int4_i8lo_band_ring_pass,
    "bytes.compute": compute_trial_b3_bytes,
    "bytes.gate73": gate73.compute_gate73_bytes_per_pair,
    "bytes.pcie_stretch_passes": pcie_stretch_passes,
    "slab.layout": de0_band_slab_layout,
    "slab.split": split_de0_lo_slab,
    "gate73.quant_i4_t16_c1_2limb": gate73.quant_i4_t16_c1_2limb,
    "input.load_real_af3_block0": gate72_trimul.load_real_af3_block0_input,
    "card.read_row": node_cards.read_row,
    "precheck.worker": run_precheck_worker,
    "verdict.evaluate": evaluate_trial_b3_verdict,
    "trial.run": run_trial_b3,
}


# ------------------------------------------------------------------ CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 75 Phase 1 Track B Trial B3: de0_i4_t16_c1 4b+4b BandStream Offload Trial"
    )
    p.add_argument("--cases", default=",".join(DEFAULT_CASES), help="Comma-separated real AF3 case dirs")
    p.add_argument("--band-rows", type=int, default=256, help="Row-band height (multiple of 16)")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--node", default=None, help="Cluster node for node_cards.py validation (e.g. fuse3)")
    p.add_argument("--card", default=None, help="Cluster card role for node_cards.py validation (e.g. pro6000-any)")
    p.add_argument("--stretch-seconds", type=float, default=30.0, help="Steady clock stretch duration per op")
    p.add_argument("--warmup", type=int, default=3)
    p.add_argument("--min-repeats", type=int, default=11)
    p.add_argument("--precheck-timeout", type=int, default=120)
    p.add_argument("--precheck-worker", action="store_true", help="Internal child-process pre-check worker")
    p.add_argument("--skip-precheck", action="store_true", help="Skip spawning child precheck (debugging only)")
    p.add_argument(
        "--synthetic-check",
        action="store_true",
        help="Use generated synthetic inputs (always tagged generated_input and ineligible for GO)",
    )
    p.add_argument("--device", default="cuda", choices=("cpu", "cuda"))
    p.add_argument("--out", type=Path, default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    device = torch.device(args.device)

    if args.precheck_worker:
        res = run_precheck_worker(device)
        print(json.dumps(res, indent=2, sort_keys=True))
        return 0 if res.get("passed", False) else 1

    cases = [c.strip() for c in args.cases.split(",") if c.strip()]
    report = run_trial_b3(
        device,
        cases=cases,
        band_rows=int(args.band_rows),
        prepared_dir=args.prepared_dir,
        weights_path=args.weights,
        synthetic_check=bool(args.synthetic_check),
        node=args.node,
        card=args.card,
        warmup=int(args.warmup),
        stretch_seconds=float(args.stretch_seconds),
        min_repeats=int(args.min_repeats),
        precheck_timeout=int(args.precheck_timeout),
        skip_precheck=bool(args.skip_precheck),
    )

    text = json.dumps(report, indent=2, sort_keys=True)
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n", encoding="utf-8")
    print(text)

    verdict = report.get("verdict", {})
    if verdict.get("verdict") == "GO":
        return 0
    # Synthetic smoke check exits 0 only if all non-synthetic numerical/timing bars passed (non-zero on zero-time or bug).
    if args.synthetic_check and verdict.get("reasons") == ["generated_input_not_keep_eligible"]:
        return 0
    return 1


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
