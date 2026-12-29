"""Gate 77: Joint 4b+4b Host-DRAM Pair Storage (``de0_i4_t16_c1``) + Pure-Bulk Blackwell Low-Bit Compute L3 Gate.

Standalone Level-3 accuracy and covalent-stereochemistry gate strictly outside ``src/`` across
AlphaFold 3 (48 Pairformer blocks, 11 passes) and Boltz-2 (64 Pairformer blocks, 4 passes) on
``2k_30gd`` and ``4k_10fd``. OpenFold3 is explicitly deferred and rejected by this harness.

Six experimental arms (quantized hooks apply ONLY to main Pairformer stacks ``len(blocks) >= 16``,
leaving MSA, template, and confidence blocks in exact BF16):
  1. ``ctrl_bf16``: exact BF16 ``Z`` + exact BF16 compute.
  2. ``ctrl_z4b4b_bf16_compute``: real ``De0HostPairStore`` (``de0_i4_t16_c1`` Triton + pinned
     ``HostTensor`` D2H/H2D round-trip, ``read_only_hi_bypass=False``, strict ``pair_mask`` zeroing)
     + exact BF16 compute (storage floor).
  3. ``joint_z4b4b_nvfp4_trimul_fp8_triattn`` (PRIMARY Blackwell silicon target): real
     ``De0HostPairStore`` + 100% pure-bulk NVFP4 ``TriMul`` (``1x16``, per-channel FP32 ``g_scale``,
     zero ``DiagExcised``) + 100% pure-bulk FP8 E4M3FN ``QKVP`` ``TriAttn`` matching ``_FlashFwdFp8Kernel``
     scaling (per-query-row ``s_q``, per-``(b,h)`` masked ``s_k``, per-``(b,h,d)`` masked ``s_v``, and
     constant ``256.0`` FP8 quantization of softmax weights ``P``).
  4. ``joint_z4b4b_nvfp4_all``: real ``De0HostPairStore`` + 100% pure-bulk NVFP4 ``TriMul`` +
     100% pure-bulk NVFP4 ``QKVP`` ``TriAttn`` (``P_NVFP4=True``, ``GH=0``, zero routing).
  5. ``joint_z4b4b_nvfp4_late20``: real ``De0HostPairStore`` on 100% of blocks + pure-bulk NVFP4
     ``TriMul`` & ``QKVP`` ``TriAttn`` on first 80% of blocks + exact BF16 compute on last 20% blocks.
  6. ``pos_ctrl_z_4b0b``: ``4b+0b`` single-limb ``Z`` (``pos_ctrl_de0_nvfp4_4b0b``) + exact BF16 compute
     (positive failure control; MUST fail the L3 accuracy/geometry bar).

Evidence-ladder boundary: establishes Level-3 accuracy and stereochemistry with real bit-exact
Triton + pinned Host-DRAM ``de0_i4_t16_c1`` round-trips and hardware-faithful emulated low-bit compute
(``real_de0_host_storage_roundtrip=True``, ``emulated_compute_only=True``). Makes zero Level-4 VRAM
ceiling or E2E wall-time speedup claims.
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
import contextlib  # noqa: E402
import fcntl  # noqa: E402
import gc  # noqa: E402
import hashlib  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
import traceback  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate60_trunk_mantissa_compaction_probe as gate60  # noqa: E402
from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate71_blackwell_nvfp4_co_design as gate71  # noqa: E402
from benchmarks.accuracy import gate73_nvfp4_codesign_proof as gate73  # noqa: E402
from benchmarks.accuracy import gate74_precision_grouped_nvfp4_gate as gate74  # noqa: E402
from benchmarks.accuracy import gate76_af3_biology_anatomy_probe as gate76  # noqa: E402
from benchmarks.accuracy.gate66_channel_rotation_z_probe import _rel_rmse  # noqa: E402
from benchmarks.accuracy.gate67_geodec_discovery_probe import (  # noqa: E402
    DEFAULT_AF3_RECYCLES,
    DEFAULT_BOLTZ2_RECYCLES,
)
from benchmarks.kernels import gate75_de0_pair_offload_trial as gate75_de0  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE, FLOAT32_MIN, LOG2_E  # noqa: E402
from src.kernels.flash_attention import reference_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.kernels.triangle_multiplication import (  # noqa: E402
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.ops.weights import TriangleAttentionWeights  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.host_grid import HostTensor, band_bounds  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants & Arm Registry

GIB = gate70.GIB
DEFAULT_PREPARED_DIR = gate70.DEFAULT_PREPARED_DIR
DEFAULT_USALIGN = gate70.DEFAULT_USALIGN
MAIN_TRUNK_MIN_BLOCKS = gate70.MAIN_TRUNK_MIN_BLOCKS
DEFAULT_CHUNK_ROWS = 128

C_PAIR = gate75_de0.C_PAIR
HALF_C_PAIR = gate75_de0.HALF_C_PAIR
TILE_SPATIAL = gate75_de0.TILE_SPATIAL

FP8_E4M3_MAX = 448.0
FP8_SCALE_FLOOR = 1e-12
FP8_P_SCALE = 256.0
NVFP4_E2M1_MAX = 6.0
NVFP4_TWO_POW_NEG9 = 2.0**-9
_EPS = 1e-12

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
DEFAULT_CASES: tuple[str, ...] = ("2k_30gd", "4k_10fd")
VALID_STAGES: tuple[str, ...] = ("dry", "check", "fold", "score")


@dataclass(frozen=True)
class Gate77Arm:
    """Typed execution specification for one Gate 77 experimental arm."""

    name: str
    role: str  # "control", "storage_floor", "joint_candidate", "positive_control"
    z_storage: str | None = None  # None, "de0_i4_t16_c1", "pos_ctrl_de0_nvfp4_4b0b"
    trimul_mode: str = "bf16"  # "bf16", "nvfp4_bulk"
    triattn_mode: str = "bf16"  # "bf16", "fp8_qkvp_bulk", "nvfp4_qkvp_bulk"
    block_schedule: str = "all"  # "exact_all", "all", "late_20pct"
    is_positive_control: bool = False


GATE77_ARMS: tuple[Gate77Arm, ...] = (
    Gate77Arm(
        name="ctrl_bf16",
        role="control",
        z_storage=None,
        trimul_mode="bf16",
        triattn_mode="bf16",
        block_schedule="exact_all",
    ),
    Gate77Arm(
        name="ctrl_z4b4b_bf16_compute",
        role="storage_floor",
        z_storage="de0_i4_t16_c1",
        trimul_mode="bf16",
        triattn_mode="bf16",
        block_schedule="all",
    ),
    Gate77Arm(
        name="joint_z4b4b_nvfp4_trimul_fp8_triattn",
        role="joint_candidate",
        z_storage="de0_i4_t16_c1",
        trimul_mode="nvfp4_bulk",
        triattn_mode="fp8_qkvp_bulk",
        block_schedule="all",
    ),
    Gate77Arm(
        name="joint_z4b4b_nvfp4_all",
        role="joint_candidate",
        z_storage="de0_i4_t16_c1",
        trimul_mode="nvfp4_bulk",
        triattn_mode="nvfp4_qkvp_bulk",
        block_schedule="all",
    ),
    Gate77Arm(
        name="joint_z4b4b_nvfp4_late20",
        role="joint_candidate",
        z_storage="de0_i4_t16_c1",
        trimul_mode="nvfp4_bulk",
        triattn_mode="nvfp4_qkvp_bulk",
        block_schedule="late_20pct",
    ),
    Gate77Arm(
        name="pos_ctrl_z_4b0b",
        role="positive_control",
        z_storage="pos_ctrl_de0_nvfp4_4b0b",
        trimul_mode="bf16",
        triattn_mode="bf16",
        block_schedule="all",
        is_positive_control=True,
    ),
)
GATE77_ARM_NAMES: tuple[str, ...] = tuple(a.name for a in GATE77_ARMS)
GATE77_ARM_MAP: dict[str, Gate77Arm] = {a.name: a for a in GATE77_ARMS}

# Promotion priority order: primary Blackwell silicon target first, then pure NVFP4, then 80/20 polish.
JOINT_CANDIDATE_PRIORITY: tuple[str, ...] = (
    "joint_z4b4b_nvfp4_trimul_fp8_triattn",
    "joint_z4b4b_nvfp4_all",
    "joint_z4b4b_nvfp4_late20",
)

# Known bimodal natural control TM basins from committed resfold_pro6000.csv (stagea1_s5, seeds 1..5).
BIMODAL_LOWER_BASIN_FLOOR: dict[tuple[str, str], float] = {
    ("af3", "2k_30gd"): 0.840,
    ("boltz2", "4k_10fd"): 0.625,
}
BIMODAL_LOWER_BASIN_DOCKQ_MIN = 0.40

_DOCKQ_NON_APPLICABLE: frozenset[str | None] = frozenset({None, "not_requested", "no_interface", "not_applicable"})


def validate_models(models: Sequence[str]) -> tuple[str, ...]:
    """Validate models strictly against ``SUPPORTED_MODELS`` (``af3``, ``boltz2`` only)."""
    if not models:
        raise ValueError(f"models must be non-empty; supported: {SUPPORTED_MODELS}")
    out: list[str] = []
    seen: set[str] = set()
    for raw in models:
        m = str(raw).strip()
        if m not in SUPPORTED_MODELS:
            raise ValueError(
                f"unsupported Gate 77 model {m!r}; Gate 77 supports {SUPPORTED_MODELS} only (OpenFold3 is deferred)"
            )
        if m in seen:
            raise ValueError(f"duplicate model {m!r}")
        seen.add(m)
        out.append(m)
    return tuple(out)


def parse_models(models_arg: str) -> tuple[str, ...]:
    parts = [p.strip() for p in str(models_arg).split(",") if p.strip()]
    if not parts or any(not p.strip() for p in str(models_arg).split(",")):
        raise ValueError(f"invalid --models specification {models_arg!r}; expected subset of {SUPPORTED_MODELS}")
    return validate_models(parts)


def parse_arms(arms_arg: str | None) -> tuple[str, ...]:
    """Parse optional comma-separated subset of ``GATE77_ARM_NAMES`` preserving order."""
    if arms_arg is None:
        return GATE77_ARM_NAMES
    raw = str(arms_arg).strip()
    if not raw:
        raise ValueError("--arms cannot be empty")
    out: list[str] = []
    seen: set[str] = set()
    for part in raw.split(","):
        tok = part.strip()
        if not tok:
            raise ValueError(f"--arms contains an empty arm entry: {arms_arg!r}")
        if tok not in GATE77_ARM_MAP:
            raise ValueError(f"unsupported Gate 77 arm {tok!r}; expected subset of {GATE77_ARM_NAMES}")
        if tok in seen:
            raise ValueError(f"duplicate Gate 77 arm {tok!r} in --arms")
        seen.add(tok)
        out.append(tok)
    return tuple(out)


def dir_arm_name(arm_name: str) -> str:
    """Directory / benchmark-driver arm label (maps ``ctrl_bf16`` -> ``control_bf16`` for paired deltas)."""
    return "control_bf16" if arm_name == "ctrl_bf16" else arm_name


def canonical_arm_name(arm_name: str) -> str:
    """Normalize benchmark-driver ``control_bf16`` back to canonical Gate 77 ``ctrl_bf16``."""
    return "ctrl_bf16" if arm_name == "control_bf16" else arm_name


def build_fold_schedule(
    models: Sequence[str],
    arms: Sequence[str],
    cases: Sequence[str],
    seeds: Sequence[int],
    pos_ctrl_seeds: Sequence[int] | None = None,
) -> list[tuple[str, str, str, int]]:
    """Build deterministic ``(model, arm, case, seed)`` schedule with optional positive-control seed filter."""
    norm_models = validate_models(models)
    norm_arms = parse_arms(",".join(arms))
    if not cases:
        raise ValueError("cases must be non-empty")
    norm_cases: list[str] = []
    for c in cases:
        cs = str(c).strip()
        if not cs or cs in norm_cases:
            raise ValueError(f"invalid or duplicate case {c!r}")
        norm_cases.append(cs)
    if not seeds:
        raise ValueError("seeds must be non-empty")
    norm_seeds: list[int] = []
    for s in seeds:
        if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
            raise ValueError(f"seeds must be positive integers, got {s!r}")
        if s in norm_seeds:
            raise ValueError(f"duplicate seed {s}")
        norm_seeds.append(int(s))

    pos_set: set[int] | None = None
    if pos_ctrl_seeds is not None:
        pos_set = set()
        for s in pos_ctrl_seeds:
            if isinstance(s, bool) or not isinstance(s, int) or s <= 0:
                raise ValueError(f"pos_ctrl_seeds must be positive integers, got {s!r}")
            if s in pos_set:
                raise ValueError(f"duplicate seed {s} in pos_ctrl_seeds")
            pos_set.add(int(s))

    schedule: list[tuple[str, str, str, int]] = []
    for cname in norm_cases:
        for mname in norm_models:
            for aname in norm_arms:
                for seed in norm_seeds:
                    if aname == "pos_ctrl_z_4b0b" and pos_set is not None and seed not in pos_set:
                        continue
                    schedule.append((mname, aname, cname, seed))
    return schedule


# ------------------------------------------------------------------ 1. De0HostPairStore (Real Pinned Host-DRAM)


class De0HostPairStore:
    """Real ``de0_i4_t16_c1`` Host-DRAM pair storage round-tripper without editing ``src/``.

    Packs each 16-row-aligned row band into:
      - GPU ``hi`` limb (``z_hi`` INT4 + ``s_hi`` per-channel ``16x16`` FP16 scale + exact BF16 ``diag_1d``),
      - Contiguous ``lo`` residual slab (``65.0 B/pair`` on 16-multiple grids), transferred via D2H into a
        page-locked :class:`~src.runtime.host_grid.HostTensor` and reloaded via H2D into a SEPARATE device
        staging buffer before unpacking with ``include_lo=True`` (``read_only_hi_bypass=False``).

    Mandatory padding-mask invariant: zeroes ``~pair_mask`` entries BEFORE pack and AFTER unpack so padded
    AF3 tokens (e.g. ``2248 -> 2560``, ``3802 -> 4096``) never stretch boundary ``16x16`` tile ``amax``.
    """

    def __init__(
        self,
        n: int,
        device: torch.device | str,
        *,
        chunk_rows: int = DEFAULT_CHUNK_ROWS,
        pin_memory: bool | None = None,
    ) -> None:
        n_int = int(n)
        if n_int <= 0:
            raise ValueError(f"n must be positive, got {n}")
        dev = torch.device(device)
        if dev.type not in ("cpu", "cuda"):
            raise ValueError(f"De0HostPairStore supports cpu or cuda devices only, got {dev}")
        if dev.type == "cuda":
            if not torch.cuda.is_available():
                raise RuntimeError("De0HostPairStore requires CUDA when device is cuda")
            if not gate75_de0._triton_available():
                raise RuntimeError(
                    "De0HostPairStore requires Triton on CUDA for pack/unpack_de0_i4_t16_c1_triton; no silent fallback"
                )

        step = max(TILE_SPATIAL, (int(chunk_rows) // TILE_SPATIAL) * TILE_SPATIAL)
        self.n = n_int
        self.device = dev
        self.chunk_rows = step
        self.backend = "triton" if dev.type == "cuda" else "torch"
        self.read_only_hi_bypass = False

        use_pin = (dev.type == "cuda") if pin_memory is None else bool(pin_memory)
        if use_pin and not torch.cuda.is_available():
            raise RuntimeError("pin_memory=True requires CUDA")

        self._plan: list[dict[str, int]] = []
        offset = 0
        max_slab = 0
        max_d0 = 0
        max_nt_r = 0
        nt_c = gate75_de0.ceil_tiles(n_int)
        for r0, r1 in band_bounds(n_int, step):
            d0 = r1 - r0
            nt_r, _, z_nb, s_nb, slab_nb = gate75_de0.de0_band_slab_layout(d0, n_int)
            self._plan.append(
                {
                    "r0": int(r0),
                    "r1": int(r1),
                    "d0": int(d0),
                    "nt_r": int(nt_r),
                    "nt_c": int(nt_c),
                    "host_off": int(offset),
                    "z_lo_nbytes": int(z_nb),
                    "s_lo_nbytes": int(s_nb),
                    "slab_nbytes": int(slab_nb),
                }
            )
            offset += slab_nb
            max_slab = max(max_slab, slab_nb)
            max_d0 = max(max_d0, d0)
            max_nt_r = max(max_nt_r, nt_r)

        self.total_host_bytes = int(offset)
        self.max_slab_nbytes = int(max_slab)
        self.host_bytes_per_pair = float(self.total_host_bytes) / float(n_int * n_int)

        # Page-locked host buffer for the full [N, N] lo residual slab (exact byte count, zero pow2 rounding).
        self.host_lo = HostTensor(self.total_host_bytes, torch.uint8, pin=use_pin)

        # Reusable per-band device buffers; pack and reload lo slabs are strictly distinct allocations.
        self._work_band: torch.Tensor | None = torch.empty((max_d0, n_int, C_PAIR), device=dev, dtype=torch.bfloat16)
        self._z_hi: torch.Tensor | None = torch.empty((max_d0, n_int, HALF_C_PAIR), device=dev, dtype=torch.uint8)
        self._s_hi: torch.Tensor | None = torch.empty((max_nt_r, nt_c, C_PAIR), device=dev, dtype=torch.float16)
        self._diag_1d: torch.Tensor | None = torch.zeros((max_d0, C_PAIR), device=dev, dtype=torch.bfloat16)
        self._dev_lo_pack: torch.Tensor | None = torch.empty((max_slab,), device=dev, dtype=torch.uint8)
        self._dev_lo_reload: torch.Tensor | None = torch.empty((max_slab,), device=dev, dtype=torch.uint8)
        assert self._dev_lo_pack.data_ptr() != self._dev_lo_reload.data_ptr()

        self._store_stream = self.host_lo.stream("store", dev) if dev.type == "cuda" else None
        self._load_stream = self.host_lo.stream("load", dev) if dev.type == "cuda" else None
        if dev.type == "cuda":
            assert self._store_stream is not None and self._load_stream is not None
            self._dev_lo_pack.record_stream(self._store_stream)
            self._dev_lo_reload.record_stream(self._load_stream)

        self.roundtrips = 0
        self.host_d2h_bytes = 0
        self.host_h2d_bytes = 0
        self._closed = False

    @property
    def pinned(self) -> bool:
        return bool(self.host_lo.pinned)

    @property
    def closed(self) -> bool:
        return self._closed

    def close(self) -> None:
        if self._closed:
            return
        self.host_lo.close()
        self._work_band = None
        self._z_hi = None
        self._s_hi = None
        self._diag_1d = None
        self._dev_lo_pack = None
        self._dev_lo_reload = None
        self._closed = True

    def __enter__(self) -> De0HostPairStore:
        return self

    def __exit__(self, *exc: Any) -> None:
        self.close()

    def stats(self) -> dict[str, Any]:
        return {
            "n": int(self.n),
            "device": str(self.device),
            "backend": self.backend,
            "pinned": bool(self.pinned),
            "read_only_hi_bypass": bool(self.read_only_hi_bypass),
            "chunk_rows": int(self.chunk_rows),
            "host_slab_bytes": int(self.total_host_bytes),
            "host_bytes_per_pair": round(float(self.host_bytes_per_pair), 6),
            "roundtrips": int(self.roundtrips),
            "host_d2h_bytes": int(self.host_d2h_bytes),
            "host_h2d_bytes": int(self.host_h2d_bytes),
        }

    def _require_open(self) -> None:
        if self._closed or self.host_lo.data is None:
            raise RuntimeError("De0HostPairStore is closed")

    @torch.no_grad()
    def pack_band_to_host(self, band_idx: int, band: torch.Tensor, pm_band: torch.Tensor) -> dict[str, torch.Tensor]:
        """Mask, pack ``band [d0, N, 128]`` via Triton/Torch, and DMA its ``lo`` slab to pinned Host DRAM."""
        self._require_open()
        assert self._work_band is not None and self._z_hi is not None and self._s_hi is not None
        assert self._diag_1d is not None and self._dev_lo_pack is not None and self.host_lo.data is not None

        entry = self._plan[band_idx]
        r0, d0, nt_r = entry["r0"], entry["d0"], entry["nt_r"]
        host_off, slab_nb = entry["host_off"], entry["slab_nbytes"]

        work = self._work_band[:d0]
        if band.dtype == torch.bfloat16:
            work.copy_(band)
        else:
            work.copy_(band.to(torch.bfloat16))
        # Mandatory padding-mask fix BEFORE pack so padded entries never stretch boundary 16x16 tile amax.
        work.masked_fill_(~pm_band.unsqueeze(-1), 0.0)

        z_hi = self._z_hi[:d0]
        s_hi = self._s_hi[:nt_r]
        diag_1d = self._diag_1d[:d0]
        diag_1d.zero_()
        pack_slab = self._dev_lo_pack[:slab_nb]
        z_lo_pack, s_lo_pack = gate75_de0.split_de0_lo_slab(pack_slab, d0, self.n)
        pack_bufs = {
            "z_hi": z_hi,
            "s_hi": s_hi,
            "z_lo": z_lo_pack,
            "s_lo": s_lo_pack,
            "diag_1d": diag_1d,
        }
        if self.device.type == "cuda":
            gate75_de0.pack_de0_i4_t16_c1_triton(work, r0=r0, c0=0, out_bufs=pack_bufs)
            host_slice = self.host_lo.data[host_off : host_off + slab_nb]
            assert self._store_stream is not None
            cur = torch.cuda.current_stream(self.device)
            self._store_stream.wait_stream(cur)
            with torch.cuda.stream(self._store_stream):
                host_slice.copy_(pack_slab, non_blocking=True)
        else:
            gate75_de0.pack_de0_i4_t16_c1_torch(work, r0=r0, c0=0, out_bufs=pack_bufs)
            host_slice = self.host_lo.data[host_off : host_off + slab_nb]
            host_slice.copy_(pack_slab)

        self.host_d2h_bytes += slab_nb
        return {"z_hi": z_hi, "s_hi": s_hi, "diag_1d": diag_1d}

    @torch.no_grad()
    def load_band_from_host(
        self,
        band_idx: int,
        hi_bufs: Mapping[str, torch.Tensor],
        pm_band: torch.Tensor,
        *,
        out: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """DMA ``lo`` slab from pinned Host DRAM into a separate staging buffer and unpack with ``include_lo=True``."""
        self._require_open()
        assert self._work_band is not None and self._dev_lo_reload is not None and self.host_lo.data is not None

        entry = self._plan[band_idx]
        r0, d0 = entry["r0"], entry["d0"]
        host_off, slab_nb = entry["host_off"], entry["slab_nbytes"]

        host_slice = self.host_lo.data[host_off : host_off + slab_nb]
        reload_slab = self._dev_lo_reload[:slab_nb]
        if self.device.type == "cuda":
            assert self._store_stream is not None and self._load_stream is not None
            cur = torch.cuda.current_stream(self.device)
            self._load_stream.wait_stream(self._store_stream)
            with torch.cuda.stream(self._load_stream):
                reload_slab.copy_(host_slice, non_blocking=True)
            cur.wait_stream(self._load_stream)
        else:
            reload_slab.copy_(host_slice)
        self.host_h2d_bytes += slab_nb

        z_lo_reload, s_lo_reload = gate75_de0.split_de0_lo_slab(reload_slab, d0, self.n)
        reload_bufs = {
            "z_hi": hi_bufs["z_hi"],
            "s_hi": hi_bufs["s_hi"],
            "z_lo": z_lo_reload,
            "s_lo": s_lo_reload,
            "diag_1d": hi_bufs["diag_1d"],
        }
        work = self._work_band[:d0]
        if self.device.type == "cuda":
            gate75_de0.unpack_de0_i4_t16_c1_triton(reload_bufs, r0=r0, c0=0, include_lo=True, out=work)
        else:
            gate75_de0.unpack_de0_i4_t16_c1_torch(reload_bufs, r0=r0, c0=0, include_lo=True, out=work)

        # Mandatory padding-mask fix AFTER unpack so padded entries remain strictly 0.0.
        work.masked_fill_(~pm_band.unsqueeze(-1), 0.0)
        if out is None:
            return work.clone()
        if out.dtype == torch.bfloat16:
            out.copy_(work)
        else:
            out.copy_(work.to(out.dtype))
        return out

    @torch.no_grad()
    def roundtrip_inplace(self, act: torch.Tensor, pair_mask: torch.Tensor) -> torch.Tensor:
        """Run a full-grid masked ``de0_i4_t16_c1`` pack -> D2H -> H2D -> unpack round-trip in place."""
        self._require_open()
        if act.ndim != 3 or act.shape[0] != self.n or act.shape[1] != self.n or act.shape[2] != C_PAIR:
            raise ValueError(f"expected act [{self.n}, {self.n}, {C_PAIR}], got {tuple(act.shape)}")
        if act.device != self.device:
            raise ValueError(f"act device {act.device} != store device {self.device}")
        pm_bool = pair_mask > 0.5
        for band_idx, entry in enumerate(self._plan):
            r0, r1 = entry["r0"], entry["r1"]
            pm_band = pm_bool[r0:r1]
            hi_bufs = self.pack_band_to_host(band_idx, act[r0:r1], pm_band)
            self.load_band_from_host(band_idx, hi_bufs, pm_band, out=act[r0:r1])
        self.roundtrips += 1
        return act


# ------------------------------------------------------------------ 2. Pure-Bulk NVFP4 & FP8 Compute Ops


@torch.no_grad()
def quant_nvfp4_per_channel(
    x: torch.Tensor,
    *,
    group_size: int = 16,
    use_triton: bool = True,
) -> torch.Tensor:
    """Pure-bulk ``1x16`` NVFP4 quantization along last dim with per-channel FP32 ``g_scale`` along dim 0.

    On CUDA with ``use_triton=True`` dispatches to ``gate71._launch_triton_nvfp4_raw(..., per_channel=True)``
    with zero silent fallback. On CPU (or ``use_triton=False``) computes the exact per-channel formula
    matching ``gate60.quant_nvfp4`` per channel slice.
    """
    if x.ndim < 2:
        raise ValueError(f"quant_nvfp4_per_channel expects ndim >= 2, got {tuple(x.shape)}")
    k = int(x.shape[-1])
    pad = (-k) % int(group_size)
    if x.is_cuda and use_triton:
        if not gate75_de0._triton_available():
            raise RuntimeError("quant_nvfp4_per_channel(use_triton=True) requires Triton on CUDA")
        xp = F.pad(x, (0, pad)) if pad else x.contiguous()
        qp, _ = gate71._launch_triton_nvfp4_raw(xp, group_size=int(group_size), per_channel=True)
        return qp[..., :k]

    # Exact PyTorch per-channel NVFP4 matching gate60.quant_nvfp4 on each channel slice c.
    xf = x.float()
    xp = F.pad(xf, (0, pad)) if pad else xf
    c = int(xp.shape[0])
    reduce_dims = tuple(range(1, xp.ndim))
    g_amax = xp.abs().amax(dim=reduce_dims)  # [C]
    g_nz = g_amax > 0.0
    g_scale = (g_amax / (NVFP4_E2M1_MAX * FP8_E4M3_MAX)).clamp_min(1e-30)

    grp = xp.unflatten(-1, (-1, int(group_size)))  # [C, ..., n_g, G]
    g_shape = (c,) + (1,) * (grp.ndim - 1)
    gs_b = g_scale.view(g_shape)
    gnz_b = g_nz.view(g_shape)

    amax = grp.abs().amax(dim=-1, keepdim=True)
    active = (amax > 0.0) & gnz_b
    s_ideal = (amax / (NVFP4_E2M1_MAX * gs_b)).clamp(max=FP8_E4M3_MAX)
    s_e4m3 = gate60._round_e4m3(s_ideal).float().clamp_min(NVFP4_TWO_POW_NEG9)
    s_eff = torch.where(active, s_e4m3 * gs_b, torch.ones_like(amax))
    dec = gate60.round_e2m1(grp / s_eff) * s_eff
    dec = torch.where(active, dec, torch.zeros_like(dec))
    return dec.flatten(-2)[..., :k].to(x.dtype)


@torch.no_grad()
def quant_nvfp4_tensor(
    x: torch.Tensor,
    *,
    group_size: int = 16,
    use_triton: bool = True,
) -> torch.Tensor:
    """Pure-bulk ``1x16`` NVFP4 quantization along last dim with per-tensor FP32 ``g_scale``."""
    k = int(x.shape[-1])
    pad = (-k) % int(group_size)
    if x.is_cuda and use_triton:
        if not gate75_de0._triton_available():
            raise RuntimeError("quant_nvfp4_tensor(use_triton=True) requires Triton on CUDA")
        xp = F.pad(x, (0, pad)) if pad else x.contiguous()
        qp, _ = gate71._launch_triton_nvfp4_raw(xp, group_size=int(group_size), per_channel=False)
        return qp[..., :k]
    return gate60.quant_nvfp4(x, group_size=int(group_size))


@torch.no_grad()
def pure_bulk_nvfp4_triangle_multiplication(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleMultiplicationWeights,
    *,
    outgoing: bool,
    band_rows: int | None = 256,
    contraction: str = "triton",
    backend: str = "triton",
    fast_variance: bool = True,
    residual: bool = True,
) -> torch.Tensor:
    """100% pure-bulk NVFP4 ``TriMul`` (``1x16``, per-channel FP32 ``g_scale``, zero ``DiagExcised``, masked pre-quant)."""
    n, _, c = act.shape
    dev = act.device
    valid_2d = pair_mask > 0.5
    mask_t = pair_mask.to(act.dtype)
    use_triton_quant = dev.type == "cuda" and backend != "torch"
    valid_k_full = valid_2d if outgoing else valid_2d.transpose(0, 1)

    def _quant_b_inplace_chunked(b_k: torch.Tensor) -> torch.Tensor:
        # Quantize b_k [C, N, N] in 32-channel chunks to cap extra temporary VRAM (<= 1 GiB at 4k) while
        # keeping bit-identical per-channel FP32 g_scale.
        m3 = valid_k_full.unsqueeze(0)
        for c0 in range(0, c, 32):
            c1 = min(c0 + 32, c)
            sub = b_k[c0:c1]
            sub.masked_fill_(~m3, 0.0)
            q_sub = quant_nvfp4_per_channel(sub, group_size=16, use_triton=use_triton_quant)
            b_k[c0:c1].copy_(q_sub)
            del q_sub
        return b_k

    if backend == "torch":
        x = layer_norm(act, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        glu = torch.stack([w.w_gate, w.w_projection], dim=1)
        p = gated_linear_unit(x, glu, "sigmoid").permute(2, 0, 1) * mask_t[None]
        p = p.reshape(c, 2, n, n)
        a_full = p[:, 0].contiguous()
        b_full = p[:, 1].contiguous()
        a_k = a_full if outgoing else a_full.transpose(1, 2).contiguous()
        b_k = b_full if outgoing else b_full.transpose(1, 2).contiguous()
        _quant_b_inplace_chunked(b_k)

        band = n if band_rows is None else min(int(band_rows), n)
        cij_k = torch.empty((c, n, n), device=dev, dtype=act.dtype)
        for r0 in range(0, n, band):
            r1 = min(r0 + band, n)
            a_sub = a_k[:, r0:r1, :].clone()
            a_sub.masked_fill_(~valid_k_full[r0:r1].unsqueeze(0), 0.0)
            a_q = quant_nvfp4_per_channel(a_sub, group_size=16, use_triton=False)
            cij_k[:, r0:r1, :] = torch.bmm(a_q.float(), b_k.float().transpose(1, 2)).to(act.dtype)
            del a_sub, a_q
        cij = cij_k if outgoing else cij_k.transpose(1, 2).contiguous()
        out = layer_norm(cij.movedim(0, -1), w.center_scale, w.center_offset, fast_variance=fast_variance)
        upd = linear(out, w.w_output) * torch.sigmoid(linear(x, w.w_gating))
        return act.add_(upd) if residual else upd

    band = n if band_rows is None else min(int(band_rows), n)
    stages = TriangleMultiplicationStages(w, act, contraction=contraction, fast_variance=fast_variance, backend=backend)
    b = stages.new_operand(n, dev)
    if b.is_contiguous():
        stages.operand(act, mask_t, out=b.view(c, n * n))
    else:
        share = stages.operand(act, mask_t)
        b.copy_(share.view(c, n, n))
        del share
    b_k = b if outgoing else b.transpose(1, 2).contiguous()
    if not outgoing:
        del b
    _quant_b_inplace_chunked(b_k)

    out = act if residual else torch.empty_like(act)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        if outgoing:
            rows, dest, mask_rows = act[r0:r1], out[r0:r1], mask_t[r0:r1]
        else:
            rows, dest, mask_rows = act[:, r0:r1], out[:, r0:r1], mask_t[:, r0:r1]
        a = stages.operand_a(rows, mask_rows).view(c, *rows.shape[:2])
        a_k = a if outgoing else a.transpose(1, 2).contiguous()
        a_k.masked_fill_(~valid_k_full[r0:r1].unsqueeze(0), 0.0)
        a_q = quant_nvfp4_per_channel(a_k, group_size=16, use_triton=use_triton_quant)
        cij_k = torch.bmm(a_q, b_k.transpose(1, 2))
        cij = cij_k if outgoing else cij_k.transpose(1, 2).contiguous()
        stages._epilogue(cij, rows, dest, residual)
        del a, a_k, a_q, cij_k, cij
    del b_k
    return out


# ---- Pure-Bulk FP8 E4M3FN QKVP Flash Attention (matching _FlashFwdFp8Kernel scaling) ----

_G77_FP8_TRITON_CACHE: dict[str, Any] = {}


def _get_fp8_qkvp_triton_kernel() -> tuple[Any, Any]:
    """Lazily compile fused Triton FP8 QKVP Flash-Attention kernel (zero N x N HBM allocation)."""
    if "kernel" in _G77_FP8_TRITON_CACHE:
        return _G77_FP8_TRITON_CACHE["kernel"]
    try:
        import triton
        import triton.language as tl
    except ImportError as exc:
        raise RuntimeError(
            "Gate 77 Triton FP8 QKVP Flash-Attention requires Triton on CUDA; use backend='torch' on CPU"
        ) from exc

    t_log2_e = tl.constexpr(LOG2_E)
    t_f32_min = tl.constexpr(FLOAT32_MIN)
    t_e4m3_max = tl.constexpr(FP8_E4M3_MAX)
    t_p_scale = tl.constexpr(FP8_P_SCALE)

    @triton.jit(do_not_specialize=["B", "TQ", "TK"])
    def _fp8_qkvp_flash_fwd_kernel(
        Q_ptr, K_ptr, V_ptr, SQ_ptr, SK_ptr, SV_ptr, BIAS_ptr, MASK_ptr, OUT_ptr,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        ssqb, ssqh, ssqt,
        sskb, sskh,
        ssvb, ssvh, ssvd,
        sbb, sbh, sbq, sbk,
        smb, smk,
        sob, soh, sot, sod,
        H, B, TQ, TK, scale, mask_value,
        D: tl.constexpr,
        BLOCK_D: tl.constexpr,
        BLOCK_Q: tl.constexpr,
        BLOCK_K: tl.constexpr,
        HAS_BIAS: tl.constexpr,
        HAS_MASK: tl.constexpr,
        ADDITIVE: tl.constexpr,
        P_FP8: tl.constexpr,
    ):
        # Every finite float8_e4m3fn value embeds bit-exactly into bfloat16 (3 vs 7 mantissa bits), so loading
        # pre-quantized FP8 Q, K, V as BF16 and casting P through tl.float8e4nv -> tl.bfloat16 preserves exact
        # E4M3FN operands and FP32 accumulation without sm_120 Triton FP8 tl.dot layout constraints.
        pid_q = tl.program_id(0).to(tl.int64)
        pid_bh = tl.program_id(1).to(tl.int64)
        b = pid_bh // H
        h = pid_bh % H
        if b >= B:
            return
        offs_q = pid_q * BLOCK_Q + tl.arange(0, BLOCK_Q).to(tl.int64)
        offs_d = tl.arange(0, BLOCK_D).to(tl.int64)
        q_valid = offs_q < TQ
        d_valid = (offs_d < D) | (D == BLOCK_D)

        q = tl.load(
            Q_ptr + b * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd,
            mask=q_valid[:, None] & d_valid[None, :],
            other=0.0,
        )
        sq = tl.load(SQ_ptr + b * ssqb + h * ssqh + offs_q * ssqt, mask=q_valid, other=0.0).to(tl.float32)
        sk = tl.load(SK_ptr + b * sskb + h * sskh).to(tl.float32)
        sv = tl.load(SV_ptr + b * ssvb + h * ssvh + offs_d * ssvd, mask=d_valid, other=0.0).to(tl.float32)

        qk_row_scale = sq * sk * scale * t_log2_e
        add_mask = mask_value * t_log2_e

        m_i = tl.full([BLOCK_Q], float("-inf"), tl.float32)
        l_i = tl.zeros([BLOCK_Q], tl.float32)
        acc = tl.zeros([BLOCK_Q, BLOCK_D], tl.float32)

        for start in range(0, TK, BLOCK_K):
            offs_k = start + tl.arange(0, BLOCK_K).to(tl.int64)
            k_valid = offs_k < TK
            k = tl.load(
                K_ptr + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            s = tl.dot(q, tl.trans(k)) * qk_row_scale[:, None]
            if HAS_BIAS:
                b_tile = tl.load(
                    BIAS_ptr + b * sbb + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk,
                    mask=q_valid[:, None] & k_valid[None, :],
                    other=0.0,
                ).to(tl.float32)
                s = s + b_tile * t_log2_e
            if HAS_MASK:
                keep = tl.load(MASK_ptr + b * smb + offs_k * smk, mask=k_valid, other=0) != 0
                if ADDITIVE:
                    s = s - add_mask * (1.0 - keep.to(tl.float32))[None, :]
                else:
                    s = tl.where(keep[None, :], s, t_f32_min)
            s = tl.where(k_valid[None, :], s, float("-inf"))

            m_new = tl.maximum(m_i, tl.max(s, axis=1))
            m_ok = m_new > -1.0e30
            m_safe = tl.where(m_ok, m_new, 0.0)
            alpha = tl.where(m_i > -1.0e30, tl.exp2(m_i - m_safe), 0.0)
            valid_entry = k_valid[None, :] & m_ok[:, None]
            diff = tl.where(valid_entry, s - m_safe[:, None], float("-inf"))
            p = tl.where(valid_entry, tl.exp2(diff), 0.0)
            l_i = l_i * alpha + tl.sum(p, axis=1)

            if P_FP8:
                # Matches exp2(s - m + 8.0) -> cvt.rn.satfinite.e4m3x2.f32 in _FlashFwdFp8Kernel.
                p_scaled = tl.where(valid_entry, tl.exp2(diff + 8.0), 0.0)
                p_mat = tl.minimum(p_scaled, t_e4m3_max).to(tl.float8e4nv).to(tl.bfloat16)
            else:
                p_mat = p.to(tl.bfloat16)

            v = tl.load(
                V_ptr + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd,
                mask=k_valid[:, None] & d_valid[None, :],
                other=0.0,
            )
            acc = acc * alpha[:, None] + tl.dot(p_mat, v)
            m_i = m_new

        denom_scale = l_i * t_p_scale if P_FP8 else l_i
        inv_l = tl.where(denom_scale > 0.0, 1.0 / denom_scale, 0.0)
        out = acc * (inv_l[:, None] * sv[None, :])
        tl.store(
            OUT_ptr + b * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod,
            out.to(OUT_ptr.dtype.element_ty),
            mask=q_valid[:, None] & d_valid[None, :],
        )

    _G77_FP8_TRITON_CACHE["kernel"] = (triton, _fp8_qkvp_flash_fwd_kernel)
    return _G77_FP8_TRITON_CACHE["kernel"]


@torch.no_grad()
def _fp8_qkvp_flash_torch(
    q_fp8_f32: torch.Tensor,
    k_fp8_f32: torch.Tensor,
    v_fp8_f32: torch.Tensor,
    s_q: torch.Tensor,
    s_k: torch.Tensor,
    s_v: torch.Tensor,
    *,
    bias: torch.Tensor | None,
    key_mask: torch.Tensor | None,
    scale: float,
    mask_mode: str,
    mask_value: float,
    block_q: int,
    block_k: int,
    p_fp8: bool,
    out_dtype: torch.dtype,
) -> torch.Tensor:
    """Chunked tiled online-softmax FP8 QKVP reference (zero ``[B, H, TQ, TK]`` allocation)."""
    b, h, tq, d = q_fp8_f32.shape
    tk = int(k_fp8_f32.shape[2])
    dev = q_fp8_f32.device
    out = torch.empty((b, h, tq, d), device=dev, dtype=out_dtype)
    km_bool = key_mask.bool() if key_mask is not None else None
    add_mask_log2 = float(mask_value) * LOG2_E

    for q0 in range(0, tq, block_q):
        q1 = min(q0 + block_q, tq)
        qb = q_fp8_f32[:, :, q0:q1, :]  # [B, H, bq, D]
        qk_scale = s_q[:, :, q0:q1].unsqueeze(-1) * s_k[:, :, None, None] * (scale * LOG2_E)  # [B, H, bq, 1]

        m_i = torch.full((b, h, q1 - q0), float("-inf"), device=dev, dtype=torch.float32)
        l_i = torch.zeros((b, h, q1 - q0), device=dev, dtype=torch.float32)
        acc = torch.zeros((b, h, q1 - q0, d), device=dev, dtype=torch.float32)

        for k0 in range(0, tk, block_k):
            k1 = min(k0 + block_k, tk)
            kb = k_fp8_f32[:, :, k0:k1, :]  # [B, H, bk, D]
            s = torch.matmul(qb, kb.transpose(-1, -2)) * qk_scale
            if bias is not None:
                s = s + bias[:, :, q0:q1, k0:k1].float() * LOG2_E
            if km_bool is not None:
                keep = km_bool[:, None, None, k0:k1]
                if mask_mode == "additive":
                    s = s - add_mask_log2 * (~keep).float()
                else:
                    s = s.masked_fill(~keep, FLOAT32_MIN)

            m_new = torch.maximum(m_i, s.amax(dim=-1))
            m_ok = m_new > -1.0e30
            m_safe = torch.where(m_ok, m_new, torch.zeros_like(m_new))
            alpha = torch.where(m_i > -1.0e30, torch.exp2(m_i - m_safe), torch.zeros_like(m_i))

            diff = torch.where(m_ok.unsqueeze(-1), s - m_safe.unsqueeze(-1), torch.full_like(s, float("-inf")))
            p = torch.where(m_ok.unsqueeze(-1), torch.exp2(diff), torch.zeros_like(s))
            l_i = l_i * alpha + p.sum(dim=-1)

            if p_fp8:
                p_scaled = torch.where(m_ok.unsqueeze(-1), torch.exp2(diff + 8.0), torch.zeros_like(s))
                p_mat = p_scaled.clamp(max=FP8_E4M3_MAX).to(torch.float8_e4m3fn).to(torch.float32)
            else:
                p_mat = p

            vb = v_fp8_f32[:, :, k0:k1, :]
            acc = acc * alpha.unsqueeze(-1) + torch.matmul(p_mat, vb)
            m_i = m_new

        denom_scale = (l_i * FP8_P_SCALE) if p_fp8 else l_i
        inv_l = torch.where(denom_scale > 0.0, 1.0 / denom_scale.clamp_min(1e-30), torch.zeros_like(denom_scale))
        out[:, :, q0:q1, :] = (acc * (inv_l.unsqueeze(-1) * s_v.unsqueeze(-2))).to(out_dtype)
    return out


@torch.no_grad()
def fp8_qkvp_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bias: torch.Tensor | None = None,
    key_mask: torch.Tensor | None = None,
    scale: float | None = None,
    mask_mode: str = "where",
    mask_value: float = ADDITIVE_MASK_VALUE,
    backend: str = "triton",
    block_q: int = 64,
    block_k: int = 64,
    p_fp8: bool = True,
) -> torch.Tensor:
    """100% pure-bulk FP8 E4M3FN ``Q, K, V, P`` attention matching ``_FlashFwdFp8Kernel`` scaling.

    Exact scaling layout:
      - ``Q``: per-query-row scale ``s_q [B, H, TQ]`` -> ``float8_e4m3fn``.
      - ``K``: masked before quant! Per-``(b, h)`` scale ``s_k [B, H]`` -> ``float8_e4m3fn``.
      - ``V``: masked before quant! Per-``(b, h, d)`` scale ``s_v [B, H, D]`` -> ``float8_e4m3fn``.
      - ``P``: constant scale ``256.0`` (``exp2(s - m + 8.0) -> float8_e4m3fn``, divided by ``256.0 * l``).
    Pair bias ``b_ij`` and LSE scaling stay FP32/BF16.
    """
    if mask_mode not in ("where", "additive"):
        raise ValueError(f"mask_mode must be 'where' or 'additive', got {mask_mode!r}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError(f"q, k, v must be 4D [B, H, T, D], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    b, h, tq, d = q.shape
    tk = int(k.shape[2])
    eff_scale = (1.0 / math.sqrt(d)) if scale is None else float(scale)

    qf = q.float()
    kf = k.float()
    vf = v.float()
    if key_mask is not None:
        km4 = key_mask.bool()[:, None, :, None]
        kf = torch.where(km4, kf, torch.zeros_like(kf))
        vf = torch.where(km4, vf, torch.zeros_like(vf))

    s_q = (qf.abs().amax(dim=-1) / FP8_E4M3_MAX).clamp_min(FP8_SCALE_FLOOR).contiguous()  # [B, H, TQ]
    s_k = (kf.abs().amax(dim=(-2, -1)) / FP8_E4M3_MAX).clamp_min(FP8_SCALE_FLOOR).contiguous()  # [B, H]
    s_v = (vf.abs().amax(dim=-2) / FP8_E4M3_MAX).clamp_min(FP8_SCALE_FLOOR).contiguous()  # [B, H, D]

    q_e4 = (qf / s_q.unsqueeze(-1)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    k_e4 = (kf / s_k[:, :, None, None]).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)
    v_e4 = (vf / s_v.unsqueeze(-2)).clamp(-FP8_E4M3_MAX, FP8_E4M3_MAX).to(torch.float8_e4m3fn)

    bias_exp = None
    if bias is not None:
        bias_exp = bias[None].expand(b, h, tq, tk) if bias.ndim == 3 else bias.expand(b, h, tq, tk)

    if q.is_cuda and backend != "torch":
        triton, kernel = _get_fp8_qkvp_triton_kernel()
        q_bf = q_e4.to(torch.bfloat16).contiguous()
        k_bf = k_e4.to(torch.bfloat16).contiguous()
        v_bf = v_e4.to(torch.bfloat16).contiguous()
        has_bias = bias_exp is not None
        b_t = bias_exp if has_bias else torch.empty((1, 1, 1, 1), device=q.device, dtype=torch.bfloat16)
        has_mask = key_mask is not None
        m_t = (
            key_mask.bool().to(torch.uint8).contiguous()
            if has_mask
            else torch.empty((1, 1), device=q.device, dtype=torch.uint8)
        )
        out = torch.empty((b, h, tq, d), device=q.device, dtype=q.dtype)
        block_d = max(16, triton.next_power_of_2(d))
        grid = (triton.cdiv(tq, block_q), b * h)
        with torch.cuda.device(q.device):
            kernel[grid](
                q_bf, k_bf, v_bf, s_q, s_k, s_v, b_t, m_t, out,
                q_bf.stride(0), q_bf.stride(1), q_bf.stride(2), q_bf.stride(3),
                k_bf.stride(0), k_bf.stride(1), k_bf.stride(2), k_bf.stride(3),
                v_bf.stride(0), v_bf.stride(1), v_bf.stride(2), v_bf.stride(3),
                s_q.stride(0), s_q.stride(1), s_q.stride(2),
                s_k.stride(0), s_k.stride(1),
                s_v.stride(0), s_v.stride(1), s_v.stride(2),
                b_t.stride(0), b_t.stride(1), b_t.stride(2), b_t.stride(3),
                m_t.stride(0), m_t.stride(1),
                out.stride(0), out.stride(1), out.stride(2), out.stride(3),
                h, b, tq, tk, eff_scale, float(mask_value),
                D=d,
                BLOCK_D=block_d,
                BLOCK_Q=block_q,
                BLOCK_K=block_k,
                HAS_BIAS=has_bias,
                HAS_MASK=has_mask,
                ADDITIVE=(mask_mode == "additive"),
                P_FP8=bool(p_fp8),
                num_warps=4,
                num_stages=2,
            )
        return out

    return _fp8_qkvp_flash_torch(
        q_e4.to(torch.float32),
        k_e4.to(torch.float32),
        v_e4.to(torch.float32),
        s_q,
        s_k,
        s_v,
        bias=bias_exp,
        key_mask=key_mask,
        scale=eff_scale,
        mask_mode=mask_mode,
        mask_value=float(mask_value),
        block_q=block_q,
        block_k=block_k,
        p_fp8=bool(p_fp8),
        out_dtype=q.dtype,
    )


@torch.no_grad()
def nvfp4_qkvp_flash_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    *,
    bias: torch.Tensor,
    key_mask: torch.Tensor,
    q_mask: torch.Tensor | None = None,
    backend: str = "triton",
    block_q: int = 64,
    block_k: int = 64,
) -> torch.Tensor:
    """100% pure-bulk NVFP4 ``QKVP`` attention (``P_NVFP4=True``, ``GH=0``, zero routing).

    Reuses ``gate74._pg_triattn_flash_lse_kernel`` with ``GH = all_zeros`` on CUDA and chunked
    ``gate74._masked_softmax_lse_and_out(..., p_nvfp4=True)`` on CPU / ``backend='torch'``.
    """
    b, h, n_q, dim = q.shape
    n_k = int(k.shape[2])
    dev = q.device
    km_bool = key_mask.bool()
    qm_bool = km_bool if q_mask is None else q_mask.bool()
    use_triton_quant = dev.type == "cuda" and backend != "torch"

    q_masked = torch.where(qm_bool[:, None, :, None], q, torch.zeros_like(q))
    k_masked = torch.where(km_bool[:, None, :, None], k, torch.zeros_like(k))
    v_masked = torch.where(km_bool[:, None, :, None], v, torch.zeros_like(v))

    q_q = quant_nvfp4_tensor(q_masked, group_size=16, use_triton=use_triton_quant)
    k_q = quant_nvfp4_tensor(k_masked, group_size=16, use_triton=use_triton_quant)
    v_q = quant_nvfp4_tensor(v_masked, group_size=16, use_triton=use_triton_quant)

    k_any = km_bool.any(dim=0)
    n_k_eff = int(torch.nonzero(k_any, as_tuple=False)[-1].item()) + 1 if bool(k_any.any().item()) else n_k

    if dev.type == "cuda" and backend != "torch" and dim in (16, 32, 64):
        _, _, flash_kernel = gate74._get_gate74_triton_triattn_kernels()
        n_qt = math.ceil(n_q / block_q)
        n_kt = math.ceil(n_k_eff / block_k)
        scale = float(dim**-0.5)

        ql_b = q_q.to(torch.bfloat16).contiguous()
        kl_b = k_q[:, :, :n_k_eff, :].to(torch.bfloat16).contiguous()
        vl_b = v_q[:, :, :n_k_eff, :].to(torch.bfloat16).contiguous()
        b_b = bias[:, :, :n_k_eff] if bias.dtype == torch.bfloat16 else bias[:, :, :n_k_eff].to(torch.bfloat16)
        km_u8 = km_bool[:, :n_k_eff].to(torch.uint8).contiguous()
        # GH = all zeros -> 100% Group L (pure-bulk NVFP4 QKVP, zero DiagTile, zero routing).
        gh_u8 = torch.zeros((b, h, n_qt, n_kt), device=dev, dtype=torch.uint8)
        dummy_f32 = torch.empty((1, 1, 1), device=dev, dtype=torch.float32)
        out_f32 = torch.empty((b, h, n_q, dim), device=dev, dtype=torch.float32)

        with torch.cuda.device(dev):
            flash_kernel[(n_qt, b * h)](
                ql_b, kl_b, vl_b, ql_b, kl_b, vl_b, b_b, dummy_f32, dummy_f32, km_u8, gh_u8, out_f32,
                ql_b.stride(0), ql_b.stride(1), ql_b.stride(2), ql_b.stride(3),
                kl_b.stride(0), kl_b.stride(1), kl_b.stride(2), kl_b.stride(3),
                vl_b.stride(0), vl_b.stride(1), vl_b.stride(2), vl_b.stride(3),
                ql_b.stride(0), ql_b.stride(1), ql_b.stride(2), ql_b.stride(3),
                kl_b.stride(0), kl_b.stride(1), kl_b.stride(2), kl_b.stride(3),
                vl_b.stride(0), vl_b.stride(1), vl_b.stride(2), vl_b.stride(3),
                b_b.stride(0), b_b.stride(1), b_b.stride(2),
                dummy_f32.stride(0), dummy_f32.stride(1), dummy_f32.stride(2),
                dummy_f32.stride(0), dummy_f32.stride(1), dummy_f32.stride(2),
                km_u8.stride(0), km_u8.stride(1),
                gh_u8.stride(0), gh_u8.stride(1), gh_u8.stride(2), gh_u8.stride(3),
                out_f32.stride(0), out_f32.stride(1), out_f32.stride(2), out_f32.stride(3),
                b, h, n_q, n_k_eff, n_kt, scale,
                BLOCK_Q=block_q,
                BLOCK_K=block_k,
                BLOCK_D=dim,
                M_P_GROUPS=block_q * (block_k // 16),
                HAS_CJ=False,
                HAS_MUV=False,
                P_NVFP4=True,
                num_warps=4,
                num_stages=2,
            )
        return out_f32.to(q.dtype)

    # Pure-Torch chunked reference for CPU / --backend torch.
    scale = float(dim**-0.5)
    qf = q_q.float()
    kf = k_q[:, :, :n_k_eff, :].float()
    vf = v_q[:, :, :n_k_eff, :].float()
    bf = bias[:, :, :n_k_eff].float()
    km_eff = km_bool[:, :n_k_eff]
    out = torch.empty((b, h, n_q, dim), device=dev, dtype=torch.float32)
    for q0 in range(0, n_q, block_q):
        q1 = min(q0 + block_q, n_q)
        logits = torch.matmul(qf[:, :, q0:q1, :], kf.transpose(-1, -2)) * scale + bf[None, :, q0:q1, :]
        pm = km_eff[:, None, None, :].expand(b, h, q1 - q0, n_k_eff)
        o_chunk, _ = gate74._masked_softmax_lse_and_out(logits, vf, pm, p_nvfp4=True)
        out[:, :, q0:q1, :] = o_chunk
    return out.to(q.dtype)


@torch.no_grad()
def pure_bulk_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    mode: str,  # "fp8_qkvp_bulk" or "nvfp4_qkvp_bulk"
    band_rows: int = 64,
    backend: str = "triton",
    fast_variance: bool = True,
    key_mask_swapped: bool = True,
    bias_from_untransposed: bool = True,
    mask_mode: str = "where",
) -> torch.Tensor:
    """Full-grid row/col-banded pure-bulk FP8 or NVFP4 ``QKVP`` ``TriAttn`` reusing ``TriangleAttentionBands``."""
    if mode not in ("fp8_qkvp_bulk", "nvfp4_qkvp_bulk"):
        raise ValueError(f"unsupported pure_bulk_triangle_attention mode {mode!r}")
    n = int(act.shape[0])
    eff_backend = "torch" if backend == "torch" else "triton"
    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=act.dtype,
        backend=eff_backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    heads, dim, hd = attn.heads, attn.dim, attn.hd

    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias
    if transpose and not bias_from_untransposed:
        del bias

    km_raw = pair_mask.transpose(0, 1) if key_mask_swapped else (pair_mask.transpose(0, 1) if transpose else pair_mask)
    km_bool = km_raw > 0.5
    vm_raw = pair_mask.transpose(0, 1) if transpose else pair_mask
    vm_bool = vm_raw > 0.5

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    step = max(1, int(band_rows))
    for r0 in range(0, n, step):
        r1 = min(r0 + step, n)
        band = r1 - r0
        km_sub = km_bool[r0:r1]
        if not bool(km_sub.any().item()):
            continue
        rows = act[:, r0:r1] if transpose else act[r0:r1]
        proj = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, attn.w_qkvg, fast_variance=fast_variance, backend=eff_backend
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        qh, kh, vh = _by_head(q), _by_head(k), _by_head(v)

        if mode == "fp8_qkvp_bulk":
            out_bh = fp8_qkvp_flash_attention(
                qh,
                kh,
                vh,
                bias=bias_eff,
                key_mask=km_sub,
                mask_mode=mask_mode,
                backend=eff_backend,
            )
        else:
            out_bh = nvfp4_qkvp_flash_attention(
                qh,
                kh,
                vh,
                bias=bias_eff,
                key_mask=km_sub,
                q_mask=vm_bool[r0:r1],
                backend=eff_backend,
            )

        out_band = (
            out_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
            if transpose
            else out_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        ).contiguous()
        gated_projection(out_band, gate, attn.w_out, residual=rows, out=rows, backend=eff_backend)
        del proj, q, k, v, gate, qh, kh, vh, out_bh, out_band

    del bias_eff
    return act


# ------------------------------------------------------------------ 3. Trunk Hook (Zero src/ Edits)


@contextlib.contextmanager
def patch_gate77_trunk(
    arm: Gate77Arm,
    counts: dict[str, int],
    *,
    telemetry: dict[str, Any] | None = None,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    pin_host_memory: bool | None = None,
):
    """Monkeypatch ``src.stacks.gpu`` for Gate 77 arms with guaranteed cleanup and hook restoration."""
    counts.setdefault("pf_calls", 0)
    counts.setdefault("pf_blocks", 0)
    counts.setdefault("pf_bypassed_small", 0)
    counts.setdefault("z_de0_roundtrips", 0)
    counts.setdefault("z_4b0b_calls", 0)
    counts.setdefault("trimul_nvfp4_calls", 0)
    counts.setdefault("trimul_passthrough", 0)
    counts.setdefault("triattn_fp8_calls", 0)
    counts.setdefault("triattn_nvfp4_calls", 0)
    counts.setdefault("triattn_passthrough", 0)

    if arm.z_storage is None and arm.trimul_mode == "bf16" and arm.triattn_mode == "bf16":
        try:
            yield
        finally:
            if telemetry is not None:
                telemetry.update(
                    {
                        "arm": arm.name,
                        "role": arm.role,
                        "z_storage": arm.z_storage,
                        "trimul_mode": arm.trimul_mode,
                        "triattn_mode": arm.triattn_mode,
                        "block_schedule": arm.block_schedule,
                        "is_positive_control": bool(arm.is_positive_control),
                        "de0_host_store": None,
                    }
                )
        return

    orig_pf_stack = trunk_gpu.pairformer_stack
    orig_pf_iter = trunk_gpu._pairformer_iteration
    orig_pair_updates = trunk_gpu.pair_updates
    orig_tm = trunk_gpu.triangle_multiplication
    orig_ta = trunk_gpu.triangle_attention

    state: dict[str, Any] = {
        "in_main": False,
        "pass_idx": -1,
        "block_idx": -1,
        "n_blocks": 0,
    }
    stores: dict[tuple[int, str], De0HostPairStore] = {}
    store_key_active: tuple[int, str] | None = None

    def _get_de0_store(act: torch.Tensor) -> De0HostPairStore:
        nonlocal store_key_active
        key = (int(act.shape[0]), str(act.device))
        if key not in stores:
            stores[key] = De0HostPairStore(
                int(act.shape[0]),
                act.device,
                chunk_rows=chunk_rows,
                pin_memory=pin_host_memory,
            )
        store_key_active = key
        return stores[key]

    def _quant_z(act: torch.Tensor, pair_mask: torch.Tensor, policy: FastPolicy) -> None:
        if arm.z_storage == "de0_i4_t16_c1":
            store = _get_de0_store(act)
            store.roundtrip_inplace(act, pair_mask)
            counts["z_de0_roundtrips"] += 1
        elif arm.z_storage == "pos_ctrl_de0_nvfp4_4b0b":
            gate73.quantize_storage_arm_inplace(
                act,
                pair_mask,
                arm_name="pos_ctrl_de0_nvfp4_4b0b",
                chunk_rows=chunk_rows,
                use_triton=(policy.backend != "torch" and act.is_cuda),
            )
            counts["z_4b0b_calls"] += 1

    def _compute_quant_active() -> bool:
        if not state["in_main"]:
            return False
        return not gate76.is_exact_block(arm, int(state["block_idx"]), int(state["n_blocks"]))  # type: ignore[arg-type]

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace: bool = False, extra_logit_bias=None
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] += 1
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )
        state["pass_idx"] += 1
        state["n_blocks"] = len(blocks)
        state["block_idx"] = -1
        t_pass0 = time.perf_counter()

        act = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        s_act = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        state["in_main"] = True
        try:
            # Stack-entry storage round-trip (100% of main Pairformer passes).
            if arm.z_storage is not None:
                _quant_z(act, pair_mask, policy)
            for blk in blocks:
                act, s_act = trunk_gpu._pairformer_iteration(
                    blk, act, pair_mask, s_act, seq_mask, policy, conventions, extra_logit_bias
                )
        finally:
            state["in_main"] = False

        if act.is_cuda:
            torch.cuda.synchronize(act.device)
        counts["pf_calls"] += 1
        counts["pf_blocks"] += len(blocks)
        print(
            f"[gate77] {arm.name} pass {state['pass_idx'] + 1} ({len(blocks)} blocks) "
            f"wall={time.perf_counter() - t_pass0:.1f}s",
            flush=True,
        )
        return act, s_act

    def wrapped_pf_iter(w, act, pair_mask, single_act, seq_mask, policy, conventions, extra_logit_bias=None):
        if state["in_main"]:
            state["block_idx"] += 1
        return orig_pf_iter(w, act, pair_mask, single_act, seq_mask, policy, conventions, extra_logit_bias)

    def wrapped_pair_updates(w, act, pair_mask, policy: FastPolicy, conventions) -> None:
        if not (state["in_main"] and arm.z_storage is not None):
            orig_pair_updates(w, act, pair_mask, policy, conventions)
            return
        # Five sublayer updates in exact Pairformer order, each followed by Z storage round-trip (100% of blocks).
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_outgoing, act, pair_mask, outgoing=True, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, policy)
        trunk_gpu.triangle_multiplication(
            w.triangle_multiplication_incoming, act, pair_mask, outgoing=False, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, policy)
        trunk_gpu.triangle_attention(
            w.triangle_attention_starting, act, pair_mask, transpose=False, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, policy)
        trunk_gpu.triangle_attention(
            w.triangle_attention_ending, act, pair_mask, transpose=True, policy=policy, conventions=conventions
        )
        _quant_z(act, pair_mask, policy)
        trunk_gpu.transition(w.pair_transition, act, policy, conventions)
        _quant_z(act, pair_mask, policy)

    def wrapped_tm(w, act, pair_mask, *, outgoing: bool, policy: FastPolicy, conventions):
        if arm.trimul_mode == "nvfp4_bulk" and _compute_quant_active():
            counts["trimul_nvfp4_calls"] += 1
            return pure_bulk_nvfp4_triangle_multiplication(
                act,
                pair_mask,
                w,
                outgoing=outgoing,
                band_rows=policy.trimul_band_rows,
                contraction=policy.trimul_contraction,
                backend=policy.backend,
                fast_variance=conventions.triangle_multiplication_fast_variance,
                residual=True,
            )
        counts["trimul_passthrough"] += 1
        return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def wrapped_ta(w, act, pair_mask, *, transpose: bool, policy: FastPolicy, conventions):
        if arm.triattn_mode != "bf16" and _compute_quant_active():
            if arm.triattn_mode == "fp8_qkvp_bulk":
                counts["triattn_fp8_calls"] += 1
            else:
                counts["triattn_nvfp4_calls"] += 1
            return pure_bulk_triangle_attention(
                act,
                pair_mask,
                w,
                transpose=transpose,
                mode=arm.triattn_mode,
                band_rows=policy.band_rows,
                backend=policy.backend,
                **conventions.triangle_attention(),
            )
        counts["triattn_passthrough"] += 1
        return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    patches: list[tuple[Any, str, Any]] = [
        (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
        (trunk_gpu, "_pairformer_iteration", wrapped_pf_iter),
        (trunk_gpu, "pair_updates", wrapped_pair_updates),
        (trunk_gpu, "triangle_multiplication", wrapped_tm),
        (trunk_gpu, "triangle_attention", wrapped_ta),
    ]
    try:
        with gate60._patched_attrs(patches):
            yield
    finally:
        store_stats = stores[store_key_active].stats() if (store_key_active is not None and store_key_active in stores) else None
        for st in stores.values():
            st.close()
        stores.clear()
        if telemetry is not None:
            telemetry.update(
                {
                    "arm": arm.name,
                    "role": arm.role,
                    "z_storage": arm.z_storage,
                    "trimul_mode": arm.trimul_mode,
                    "triattn_mode": arm.triattn_mode,
                    "block_schedule": arm.block_schedule,
                    "is_positive_control": bool(arm.is_positive_control),
                    "de0_host_store": store_stats,
                }
            )


# ------------------------------------------------------------------ 4. SR-1 Parity Check & Dry Self-Check


@torch.no_grad()
def run_sr1_parity_checks(
    device: torch.device,
    *,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    seed: int = 1,
) -> dict[str, Any]:
    """Run Gate 77 SR-1 pre-launch parity checks on CPU or CUDA."""
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")
    backend = "triton" if device.type == "cuda" else "torch"
    gen = torch.Generator(device="cpu").manual_seed(int(seed) * 77 + 13)

    # 1. De0HostPairStore masked parity vs gate73.quant_i4_t16_c1_2limb on non-16-multiple grids.
    size_specs: list[tuple[int, int]] = [(37, 48), (37, 37)]
    if device.type == "cuda":
        size_specs.extend([(2248, 2560), (3802, 4096)])

    de0_checks: dict[str, Any] = {}
    all_de0_ok = True
    for n_valid, n_full in size_specs:
        key = f"v{n_valid}_f{n_full}"
        z_cpu = torch.randn((n_full, n_full, C_PAIR), generator=gen, dtype=torch.float32) * 0.7
        # Inject realistic diagonal spike (exact BF16 diag_1d must preserve bit-for-bit) + giant padded garbage.
        diag_idx = torch.arange(n_valid)
        z_cpu[diag_idx, diag_idx, :] *= 12.0
        if n_valid < n_full:
            z_cpu[n_valid:, :, :] = 250.0
            z_cpu[:, n_valid:, :] = -250.0
        z_orig = z_cpu.to(device=device, dtype=torch.bfloat16).contiguous()
        seq_m = torch.zeros((n_full,), device=device, dtype=torch.bool)
        seq_m[:n_valid] = True
        pm = (seq_m[:, None] & seq_m[None, :]).to(torch.float32)

        z_store = z_orig.clone()
        t0 = time.perf_counter()
        with De0HostPairStore(n_full, device, chunk_rows=chunk_rows) as store:
            store.roundtrip_inplace(z_store, pm)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            store_s = time.perf_counter() - t0
            st_stats = store.stats()

        # Reference via gate73 quant_i4_t16_c1_2limb (de0_i4_t16_c1).
        z_ref = z_orig.clone()
        t1 = time.perf_counter()
        gate73.quantize_storage_arm_inplace(z_ref, pm, arm_name="de0_i4_t16_c1", chunk_rows=chunk_rows, use_triton=False)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        ref_s = time.perf_counter() - t1

        d_idx = torch.arange(n_valid, device=device)
        diag_max_abs = float((z_store[d_idx, d_idx] - z_orig[d_idx, d_idx]).abs().max().item())
        pad_mask = ~(pm > 0.5)
        padded_max_abs = float(z_store[pad_mask].abs().max().item()) if bool(pad_mask.any().item()) else 0.0

        valid_m = pm > 0.5
        rmse_store = float(_rel_rmse(z_store[valid_m], z_orig[valid_m]))
        rmse_ref = float(_rel_rmse(z_ref[valid_m], z_orig[valid_m]))
        rel_rmse_diff = abs(rmse_store - rmse_ref)
        direct_diff = float(_rel_rmse(z_store[valid_m], z_ref[valid_m]))
        expected_host = gate75_de0.compute_trial_b3_bytes("de0_i4_t16_c1", n_full)["host_bytes"]
        bytes_ok = (
            st_stats["host_d2h_bytes"] == expected_host
            and st_stats["host_h2d_bytes"] == expected_host
            and st_stats["roundtrips"] == 1
        )
        passed_case = (
            diag_max_abs == 0.0
            and padded_max_abs == 0.0
            and rel_rmse_diff <= 1e-3
            and direct_diff <= 1e-3
            and bytes_ok
            and st_stats["pinned"] == (device.type == "cuda")
        )
        all_de0_ok = all_de0_ok and passed_case
        de0_checks[key] = {
            "passed": passed_case,
            "n_valid": n_valid,
            "n_full": n_full,
            "diag_1d_max_abs": diag_max_abs,
            "padded_max_abs": padded_max_abs,
            "rel_rmse_store": round(rmse_store, 6),
            "rel_rmse_gate73": round(rmse_ref, 6),
            "rel_rmse_diff": round(rel_rmse_diff, 6),
            "direct_rel_rmse_vs_gate73": round(direct_diff, 6),
            "store_ms": round(store_s * 1e3, 3),
            "gate73_torch_ms": round(ref_s * 1e3, 3),
            "speedup_vs_gate73_torch": round(ref_s / max(store_s, 1e-9), 3),
            "host_store_stats": st_stats,
        }
        del z_orig, z_store, z_ref, pm

    # 2. Pure-bulk FP8 E4M3FN QKVP TriAttn parity vs reference_attention (masked non-64-multiple N=37).
    b_ta, h_ta, n_ta, d_ta = 4, 4, 37, 32
    q_ta = (torch.randn((b_ta, h_ta, n_ta, d_ta), generator=gen) * 0.4 + 0.6).to(device=device, dtype=torch.bfloat16)
    k_ta = (torch.randn((b_ta, h_ta, n_ta, d_ta), generator=gen) * 0.4 + 0.6).to(device=device, dtype=torch.bfloat16)
    v_ta = (torch.randn((b_ta, h_ta, n_ta, d_ta), generator=gen) * 0.4 + 0.8).to(device=device, dtype=torch.bfloat16)
    bias_ta = (torch.randn((h_ta, n_ta, n_ta), generator=gen) * 0.4).to(device=device, dtype=torch.bfloat16)
    km_ta = torch.ones((b_ta, n_ta), device=device, dtype=torch.bool)
    km_ta[:, 30:] = False

    ref_ta_where = reference_attention(q_ta, k_ta, v_ta, bias=bias_ta[None], key_mask=km_ta, mask_mode="where")
    fp8_ta_where = fp8_qkvp_flash_attention(q_ta, k_ta, v_ta, bias=bias_ta, key_mask=km_ta, mask_mode="where", backend=backend)
    fp8_ta_where_nop = fp8_qkvp_flash_attention(
        q_ta, k_ta, v_ta, bias=bias_ta, key_mask=km_ta, mask_mode="where", backend=backend, p_fp8=False
    )
    rel_l2_where = float(_rel_rmse(fp8_ta_where[:, :, :30, :], ref_ta_where[:, :, :30, :]))
    p_quant_diff = float((fp8_ta_where[:, :, :30, :].float() - fp8_ta_where_nop[:, :, :30, :].float()).abs().max().item())

    # Giant garbage on masked keys must have ZERO effect on real outputs.
    k_dirty = k_ta.clone()
    v_dirty = v_ta.clone()
    k_dirty[:, :, 30:, :] = 1e4
    v_dirty[:, :, 30:, :] = -1e4
    fp8_ta_dirty = fp8_qkvp_flash_attention(
        q_ta, k_dirty, v_dirty, bias=bias_ta, key_mask=km_ta, mask_mode="where", backend=backend
    )
    mask_invariance_err = float((fp8_ta_dirty[:, :, :30, :].float() - fp8_ta_where[:, :, :30, :].float()).abs().max().item())

    # Additive mask mode (Boltz-2 convention) check.
    ref_ta_add = reference_attention(q_ta, k_ta, v_ta, bias=bias_ta[None], key_mask=km_ta, mask_mode="additive")
    fp8_ta_add = fp8_qkvp_flash_attention(q_ta, k_ta, v_ta, bias=bias_ta, key_mask=km_ta, mask_mode="additive", backend=backend)
    rel_l2_add = float(_rel_rmse(fp8_ta_add[:, :, :30, :], ref_ta_add[:, :, :30, :]))

    triton_vs_torch_fp8: float | None = None
    if device.type == "cuda":
        fp8_torch_ref = fp8_qkvp_flash_attention(q_ta, k_ta, v_ta, bias=bias_ta, key_mask=km_ta, mask_mode="where", backend="torch")
        triton_vs_torch_fp8 = float(_rel_rmse(fp8_ta_where[:, :, :30, :], fp8_torch_ref[:, :, :30, :]))

    fp8_triattn_ok = (
        rel_l2_where < 0.02
        and rel_l2_add < 0.02
        and mask_invariance_err == 0.0
        and p_quant_diff > 0.0
        and (triton_vs_torch_fp8 is None or triton_vs_torch_fp8 < 1e-3)
    )

    # 3. Pure-bulk NVFP4 TriMul per-channel quantizer parity vs gate60.quant_nvfp4.
    c_tm, m_tm, k_tm = 32, 24, 37
    x_tm = (torch.randn((c_tm, m_tm, k_tm), generator=gen) * 0.9).to(device=device, dtype=torch.bfloat16)
    x_tm[:, :, 30:] = 0.0
    q_tm_fast = quant_nvfp4_per_channel(x_tm, group_size=16, use_triton=(device.type == "cuda"))
    q_tm_ref = torch.stack([gate60.quant_nvfp4(x_tm[ci], group_size=16) for ci in range(c_tm)], dim=0)
    trimul_q_max_abs = float((q_tm_fast.float() - q_tm_ref.float()).abs().max().item())
    trimul_q_rel_rmse = float(_rel_rmse(q_tm_fast, q_tm_ref))
    nvfp4_trimul_ok = trimul_q_max_abs <= 1e-3 and trimul_q_rel_rmse <= 1e-3

    # 4. Pure-bulk NVFP4 QKVP TriAttn (P_NVFP4=True, GH=0) sanity + Triton-vs-Torch parity on CUDA.
    nv4_ta = nvfp4_qkvp_flash_attention(q_ta, k_ta, v_ta, bias=bias_ta, key_mask=km_ta, backend=backend)
    nv4_ta_finite = bool(torch.isfinite(nv4_ta).all().item())
    nv4_ta_rel_l2 = float(_rel_rmse(nv4_ta[:, :, :30, :], ref_ta_where[:, :, :30, :]))
    triton_vs_torch_nv4: float | None = None
    if device.type == "cuda":
        nv4_ta_torch = nvfp4_qkvp_flash_attention(q_ta, k_ta, v_ta, bias=bias_ta, key_mask=km_ta, backend="torch")
        triton_vs_torch_nv4 = float(_rel_rmse(nv4_ta[:, :, :30, :], nv4_ta_torch[:, :, :30, :]))
    nvfp4_triattn_ok = nv4_ta_finite and (triton_vs_torch_nv4 is None or triton_vs_torch_nv4 < 1e-2)

    passed = bool(all_de0_ok and fp8_triattn_ok and nvfp4_trimul_ok and nvfp4_triattn_ok)
    return {
        "gate": "gate77",
        "stage": "check",
        "passed": passed,
        "device": str(device),
        "backend": backend,
        "commit": _git_head(),
        "de0_host_store": {"passed": all_de0_ok, "cases": de0_checks},
        "fp8_qkvp_triattn": {
            "passed": fp8_triattn_ok,
            "rel_l2_where": round(rel_l2_where, 6),
            "rel_l2_additive": round(rel_l2_add, 6),
            "mask_invariance_max_abs": mask_invariance_err,
            "p_fp8_active_max_abs": round(p_quant_diff, 6),
            "triton_vs_torch_rel_l2": None if triton_vs_torch_fp8 is None else round(triton_vs_torch_fp8, 6),
        },
        "nvfp4_trimul_quant": {
            "passed": nvfp4_trimul_ok,
            "max_abs_vs_gate60": round(trimul_q_max_abs, 6),
            "rel_rmse_vs_gate60": round(trimul_q_rel_rmse, 6),
        },
        "nvfp4_qkvp_triattn": {
            "passed": nvfp4_triattn_ok,
            "finite": nv4_ta_finite,
            "rel_l2_vs_ref": round(nv4_ta_rel_l2, 6),
            "triton_vs_torch_rel_l2": None if triton_vs_torch_nv4 is None else round(triton_vs_torch_nv4, 6),
        },
    }


def run_stage_dry(args: argparse.Namespace) -> dict[str, Any]:
    """Fast CPU dry self-check verifying SR-1 parity, trunk hooks, and Stage 1/2 verdicts."""
    sr1 = run_sr1_parity_checks(torch.device("cpu"), chunk_rows=int(args.chunk_rows), seed=int(args.seed))
    orig_refs = (
        trunk_gpu.pairformer_stack,
        trunk_gpu._pairformer_iteration,
        trunk_gpu.pair_updates,
        trunk_gpu.triangle_multiplication,
        trunk_gpu.triangle_attention,
    )
    hooks_ok = True
    for arm in GATE77_ARMS:
        cnts: dict[str, int] = {}
        with patch_gate77_trunk(arm, cnts, chunk_rows=32):
            pass
        now_refs = (
            trunk_gpu.pairformer_stack,
            trunk_gpu._pairformer_iteration,
            trunk_gpu.pair_updates,
            trunk_gpu.triangle_multiplication,
            trunk_gpu.triangle_attention,
        )
        if now_refs != orig_refs:
            hooks_ok = False

    models_rejected = False
    try:
        validate_models(("openfold3",))
    except ValueError:
        models_rejected = True

    passed = bool(sr1["passed"] and hooks_ok and models_rejected)
    doc = {
        "gate": "gate77",
        "stage": "dry",
        "passed": passed,
        "supported_models": list(SUPPORTED_MODELS),
        "arms": list(GATE77_ARM_NAMES),
        "hooks_restored_ok": hooks_ok,
        "openfold3_rejected": models_rejected,
        "sr1_cpu": sr1,
    }
    if args.out is not None:
        bench_driver._write_json_atomic(Path(args.out) / "gate77_dry.json", doc)
    return doc


# ------------------------------------------------------------------ 5. Isolated Subprocess L3 Fold Execution


def _fold_config_sig(
    args: argparse.Namespace,
    model_name: str,
    arm: Gate77Arm,
    case_name: str,
    tokens: int,
    seed: int,
) -> dict[str, Any]:
    return {
        "gate": "gate77_joint_l3",
        "model": model_name,
        "arm": arm.name,
        "z_storage": arm.z_storage,
        "trimul_mode": arm.trimul_mode,
        "triattn_mode": arm.triattn_mode,
        "block_schedule": arm.block_schedule,
        "case": case_name,
        "tokens": int(tokens),
        "seed": int(seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "chunk_rows": int(args.chunk_rows),
        "backend": str(args.backend),
        "device": str(args.device),
    }


def _execute_gate77_cell_forward(
    model_name: str,
    params: Any,
    config: Any,
    batch: dict[str, torch.Tensor],
    arm: Gate77Arm,
    args: argparse.Namespace,
    device: torch.device,
) -> tuple[dict[str, Any], e2e_driver._PhaseTracker, float, dict[str, int], dict[str, Any]]:
    """Run one isolated AF3 or Boltz-2 Level-3 fold under ``patch_gate77_trunk``."""
    validate_models((model_name,))
    tracker = e2e_driver._PhaseTracker(device)
    counts: dict[str, int] = {}
    tel: dict[str, Any] = {}

    af3_model: AF3Model | None = None
    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
        )
        af3_model = AF3Model(
            params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False
        )

    t0 = time.perf_counter()
    tracker.start_run()

    with patch_gate77_trunk(arm, counts, telemetry=tel, chunk_rows=int(args.chunk_rows)):
        if model_name == "af3":
            assert af3_model is not None
            gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
            gathers = af3_model.atom_gathers(batch)
            embeddings = af3_model.run_trunk(batch, num_recycles=int(args.recycles), generator=gen, gathers=gathers)
            tracker.mark("trunk")
            sampling: dict[str, Any] = {
                "num_steps": int(args.steps),
                "num_samples": int(args.samples),
                "attention_backend": args.backend,
                "token_bias_projection": "triton",
                "band_rows": int(args.band_rows),
                "offload_whole": True,
                "cache_dtype": torch.bfloat16,
                "generator": gen,
            }
            if gathers is not None:
                sampling["gathers"] = gathers
            try:
                diff_out = af3_model.sample_diffusion(batch, embeddings, **sampling)
                tracker.mark("diffusion")
                restore_pair(embeddings, embeddings["single"].device)
                confidence = af3_model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                distogram = af3_model.distogram_head(batch, embeddings)
                out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
                out.update(af3_model.confidence_scores(batch, confidence))
                tracker.mark("heads")
            finally:
                close_pair(embeddings)
        else:
            precision = boltz2_model.Boltz2Precision(
                "native", backend=args.backend, band_rows=int(args.band_rows), trimul_band_rows=int(args.trimul_band)
            )
            offload = parse_offload("pair:diffusion+confidence", gate71.BOLTZ2_RULES, mode="recompute")
            draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))

            def _mark_norm(name: str) -> None:
                tracker.mark("heads" if name == "confidence" else name)

            out = boltz2_model.fold(
                params,
                batch,
                recycling_steps=int(args.recycles),
                sampling_steps=int(args.steps),
                samples=int(args.samples),
                msa_indices=None,
                draws=draws,
                mode="recompute",
                precision=precision,
                config=config,
                offload=offload,
                phase_hook=_mark_norm,
            )

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)

    # Guard that expected hooks actually executed (zero silent passthrough).
    if arm.z_storage == "de0_i4_t16_c1":
        st_meta = tel.get("de0_host_store") or {}
        if counts.get("z_de0_roundtrips", 0) == 0 or int(st_meta.get("host_d2h_bytes", 0)) == 0:
            raise RuntimeError(f"{arm.name}: expected real De0HostPairStore round-trips, got {counts} / {st_meta}")
    if arm.z_storage == "pos_ctrl_de0_nvfp4_4b0b" and counts.get("z_4b0b_calls", 0) == 0:
        raise RuntimeError(f"{arm.name}: expected pos_ctrl_de0_nvfp4_4b0b calls, got {counts}")
    if arm.trimul_mode == "nvfp4_bulk" and counts.get("trimul_nvfp4_calls", 0) == 0:
        raise RuntimeError(f"{arm.name}: expected pure-bulk NVFP4 TriMul calls, got {counts}")
    if arm.triattn_mode == "fp8_qkvp_bulk" and counts.get("triattn_fp8_calls", 0) == 0:
        raise RuntimeError(f"{arm.name}: expected pure-bulk FP8 QKVP TriAttn calls, got {counts}")
    if arm.triattn_mode == "nvfp4_qkvp_bulk" and counts.get("triattn_nvfp4_calls", 0) == 0:
        raise RuntimeError(f"{arm.name}: expected pure-bulk NVFP4 QKVP TriAttn calls, got {counts}")

    return out, tracker, float(wall), counts, tel


def _run_fold_worker(args: argparse.Namespace) -> int:
    """Isolated subprocess worker for one Gate 77 ``(model, arm, case, seed)`` fold."""
    model_name = validate_models((str(args.worker_model),))[0]
    arm = GATE77_ARM_MAP[str(args.worker_arm)]
    d_arm = dir_arm_name(arm.name)
    args.model = model_name
    args.seed = int(args.worker_seed)

    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    dev = torch.device(args.device)
    if dev.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")
    gpu_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    gpu_total = round(float(torch.cuda.get_device_properties(dev).total_memory) / GIB, 3) if dev.type == "cuda" else None
    sig = _fold_config_sig(args, model_name, arm, args.worker_case, int(args.worker_tokens), int(args.worker_seed))

    if args.resume and status_path.is_file() and record_path.is_file():
        st_old = json.loads(status_path.read_text(encoding="utf-8"))
        if st_old.get("status") == "fit" and st_old.get("config_signature") == sig:
            return 0

    commit_str = e2e_driver._git_commit()
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate77-{arm.name}",
        "gate": "gate77",
        "commit": commit_str,
        "resfold_commit": commit_str,
        "hostname": socket.gethostname(),
        "model": model_name,
        "arm": d_arm,
        "gate77_arm": arm.name,
        "role": arm.role,
        "is_positive_control": bool(arm.is_positive_control),
        "real_de0_host_storage_roundtrip": bool(arm.z_storage == "de0_i4_t16_c1"),
        "emulated_compute_only": bool(arm.trimul_mode != "bf16" or arm.triattn_mode != "bf16"),
        "backend": str(args.backend),
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.worker_seed),
        "rng_device": "cpu",
        "device": str(dev),
        "gpu_name": gpu_name,
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_total_gib": gpu_total,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if dev.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
            "chunk_rows": int(args.chunk_rows),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, dev, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), dev)
        valid_tokens, padded_tokens = gate74._batch_valid_and_padded_tokens(model_name, batch)
        base_record["tokens"] = int(tokens_actual)
        base_record["valid_tokens"] = int(valid_tokens)
        base_record["padded_tokens"] = int(padded_tokens)

        out, tracker, wall, counts, tel = _execute_gate77_cell_forward(
            model_name, params, config, batch, arm, args, dev
        )
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 77 L3 forward")

        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        phase_s = {
            pk: (round(float(pv["seconds"]), 6) if pv.get("seconds") is not None else None)
            for pk, pv in norm_phases.items()
        }
        phase_m = {
            pk: {
                "peak_allocated_gib": (
                    round(float(pv["peak_allocated_gib"]), 6) if pv.get("peak_allocated_gib") is not None else None
                ),
                "peak_reserved_gib": (
                    round(float(pv["peak_reserved_gib"]), 6) if pv.get("peak_reserved_gib") is not None else None
                ),
            }
            for pk, pv in norm_phases.items()
        }
        all_alloc = [float(v["peak_allocated_gib"]) for v in phase_m.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in phase_m.values() if v.get("peak_reserved_gib") is not None]

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.worker_seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "phase_seconds": phase_s,
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "phase_memory": phase_m,
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate77_call_counts": counts,
            "gate77_meta": tel,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "failure_class": None,
                "first_error_line": None,
                "tokens": record["tokens"],
                "gpu_name": gpu_name,
                "sf_card_bus": base_record["sf_card_bus"],
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        del params, config, batch, out
        gc.collect()
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        alloc_now = round(float(torch.cuda.max_memory_allocated(dev)) / GIB, 6) if dev.type == "cuda" else None
        resv_now = round(float(torch.cuda.max_memory_reserved(dev)) / GIB, 6) if dev.type == "cuda" else None
        fail_record = {
            **base_record,
            "status": status,
            "failure_class": fclass,
            "first_error_line": fline,
            "traceback": traceback.format_exc(limit=12),
            "memory": {"peak_allocated_gib": alloc_now, "peak_reserved_gib": resv_now},
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "coords_finite": False,
        }
        bench_driver._write_json_atomic(record_path, fail_record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "tokens": base_record["tokens"],
                "gpu_name": gpu_name,
                "sf_card_bus": base_record["sf_card_bus"],
                "config_signature": sig,
                "record_path": str(record_path),
            },
        )
        print(f"GATE77_WORKER_FAILED [{status}] {model_name}/{arm.name}/{args.worker_case}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def _run_fold_cell_subprocess(
    args: argparse.Namespace,
    model_name: str,
    arm: Gate77Arm,
    case: bench_driver.CaseSpec,
    wl: Mapping[str, int],
    cell_dir: Path,
    seed: int,
) -> dict[str, Any]:
    """Launch one isolated subprocess fold with timeout and atomic status tracking."""
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"
    ns_sig = argparse.Namespace(
        recycles=int(wl["recycles"]),
        steps=int(wl["steps"]),
        samples=int(wl["samples"]),
        band_rows=int(args.band_rows),
        trimul_band=int(args.trimul_band),
        chunk_rows=int(args.chunk_rows),
        backend=str(args.backend),
        device=str(args.device),
    )
    expected_sig = _fold_config_sig(ns_sig, model_name, arm, case.name, case.tokens, int(seed))
    if args.resume and status_path.is_file() and record_path.is_file():
        st_old = json.loads(status_path.read_text(encoding="utf-8"))
        if st_old.get("status") == "fit" and st_old.get("config_signature") == expected_sig:
            print(f"[gate77-fold] resume hit {model_name}/{arm.name}/{case.name}/seed-{seed}", flush=True)
            return st_old

    bpath = case.batch_for(model_name)
    if bpath is None or not bpath.is_file():
        raise FileNotFoundError(f"prepared batch missing for {model_name}/{case.name}: {bpath}")

    cell_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve()),
        "--worker",
        "--worker-model", model_name,
        "--worker-arm", arm.name,
        "--worker-seed", str(int(seed)),
        "--worker-case", case.name,
        "--worker-pdb-id", case.pdb_id or "",
        "--worker-tokens", str(int(case.tokens)),
        "--worker-batch", str(bpath),
        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
        "--worker-cell-dir", str(cell_dir),
        "--recycles", str(int(wl["recycles"])),
        "--steps", str(int(wl["steps"])),
        "--samples", str(int(wl["samples"])),
        "--band-rows", str(int(args.band_rows)),
        "--trimul-band", str(int(args.trimul_band)),
        "--chunk-rows", str(int(args.chunk_rows)),
        "--backend", str(args.backend),
        "--device", str(args.device),
    ]
    if args.weights is not None:
        cmd.extend(["--weights", str(args.weights)])
    if args.resume:
        cmd.append("--resume")

    t0 = time.perf_counter()
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=int(args.cell_timeout_s),
            check=False,
        )
    except subprocess.TimeoutExpired as exc:
        out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
        err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
        (cell_dir / "stdout.log").write_text(out_txt, encoding="utf-8")
        (cell_dir / "stderr.log").write_text(err_txt, encoding="utf-8")
        msg = f"fold timed out after {int(args.cell_timeout_s)}s"
        doc = {
            "schema_version": bench_driver.SCHEMA_VERSION,
            "status": "timeout",
            "failure_class": "timeout",
            "first_error_line": msg,
            "tokens": case.tokens,
            "config_signature": expected_sig,
            "record_path": str(record_path),
        }
        bench_driver._write_json_atomic(status_path, doc)
        print(f"[gate77-fold] TIMEOUT {model_name}/{arm.name}/{case.name}/seed-{seed}: {msg}", flush=True)
        return doc

    wall_s = time.perf_counter() - t0
    (cell_dir / "stdout.log").write_text(proc.stdout or "", encoding="utf-8")
    (cell_dir / "stderr.log").write_text(proc.stderr or "", encoding="utf-8")
    if status_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        print(
            f"[gate77-fold] {model_name}/{arm.name}/{case.name}/seed-{seed}: "
            f"status={st.get('status')} rc={proc.returncode} wall={wall_s:.1f}s",
            flush=True,
        )
        return st

    fclass, fline = bench_driver.classify_failure(
        f"{proc.stderr or ''}\n{proc.stdout or ''}", returncode=proc.returncode
    )
    status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
    doc = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "status": status,
        "failure_class": fclass,
        "first_error_line": fline,
        "tokens": case.tokens,
        "config_signature": expected_sig,
        "record_path": str(record_path),
    }
    bench_driver._write_json_atomic(status_path, doc)
    print(
        f"[gate77-fold] {model_name}/{arm.name}/{case.name}/seed-{seed}: "
        f"status={status} rc={proc.returncode} wall={wall_s:.1f}s ({fline})",
        flush=True,
    )
    return doc


def _shard_slug(
    models: Sequence[str],
    arms: Sequence[str],
    cases: Sequence[str],
    seeds: Sequence[int],
    pos_ctrl_seeds: Sequence[int] | None,
) -> str:
    payload = json.dumps(
        {
            "models": list(models),
            "arms": list(arms),
            "cases": list(cases),
            "seeds": [int(s) for s in seeds],
            "pos_ctrl_seeds": None if pos_ctrl_seeds is None else [int(s) for s in pos_ctrl_seeds],
        },
        sort_keys=True,
    )
    digest = hashlib.sha1(payload.encode("utf-8")).hexdigest()[:8]
    return f"{'-'.join(cases)}_{'-'.join(models)}_s{'-'.join(str(s) for s in seeds)}_{digest}"


def _merge_fold_shard_status(out_dir: Path, shard_doc: Mapping[str, Any]) -> dict[str, Any]:
    """Atomically write per-shard status JSON and merge into ``gate77_fold.json`` under flock."""
    slug = str(shard_doc["shard_slug"])
    shard_path = out_dir / f"gate77_fold_shard_{slug}.json"
    out_path = out_dir / "gate77_fold.json"
    bench_driver._write_json_atomic(shard_path, dict(shard_doc))

    lock_path = out_dir / ".gate77_fold.lock"
    with lock_path.open("a+", encoding="utf-8") as lfh:
        locked = False
        try:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX)
            locked = True
        except OSError:
            locked = False
        try:
            existing: dict[str, Any] = json.loads(out_path.read_text(encoding="utf-8")) if out_path.is_file() else {}
            merged_statuses: dict[str, Any] = dict(existing.get("statuses") or {})
            merged_models: list[str] = list(existing.get("models") or [])
            merged_arms: list[str] = list(existing.get("arms") or [])
            merged_cases: list[str] = list(existing.get("cases") or [])
            merged_seeds: list[int] = [int(s) for s in (existing.get("seeds") or [])]
            merged_shards: list[str] = list(existing.get("shards") or [])

            for sp in sorted(out_dir.glob("gate77_fold_shard_*.json")):
                try:
                    sdoc = json.loads(sp.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    continue
                merged_statuses.update(sdoc.get("statuses") or {})
                for m in sdoc.get("models") or ():
                    if m not in merged_models:
                        merged_models.append(str(m))
                for a in sdoc.get("arms") or ():
                    if a not in merged_arms:
                        merged_arms.append(str(a))
                for c in sdoc.get("cases") or ():
                    if c not in merged_cases:
                        merged_cases.append(str(c))
                for s in sdoc.get("seeds") or ():
                    if int(s) not in merged_seeds:
                        merged_seeds.append(int(s))
                sslug = sdoc.get("shard_slug")
                if sslug and str(sslug) not in merged_shards:
                    merged_shards.append(str(sslug))

            merged = {
                "gate": "gate77",
                "stage": "fold",
                "commit": shard_doc.get("commit") or existing.get("commit") or _git_head(),
                "hostname": shard_doc.get("hostname") or existing.get("hostname") or socket.gethostname(),
                "device": shard_doc.get("device") or existing.get("device"),
                "backend": shard_doc.get("backend") or existing.get("backend"),
                "models": merged_models,
                "arms": merged_arms,
                "cases": merged_cases,
                "seeds": sorted(merged_seeds),
                "shards": sorted(merged_shards),
                "statuses": merged_statuses,
            }
            bench_driver._write_json_atomic(out_path, merged)
            return merged
        finally:
            if locked:
                fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)


def _workload_for_model(args: argparse.Namespace, model_name: str) -> dict[str, int]:
    recycles = (
        int(args.recycles)
        if args.recycles is not None
        else (DEFAULT_AF3_RECYCLES if model_name == "af3" else DEFAULT_BOLTZ2_RECYCLES)
    )
    return {"recycles": recycles, "steps": int(args.steps), "samples": int(args.samples)}


def run_stage_fold(args: argparse.Namespace) -> dict[str, Any]:
    """Execute scheduled Gate 77 L3 folds in isolated subprocesses with shard-safe persistence."""
    if args.out is None:
        raise ValueError("--out is required for --stage fold")
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    models = parse_models(args.models)
    arms = parse_arms(args.arms)
    cases_filter = tuple(bench_driver.parse_csv_strings(args.cases, flag_name="--cases"))
    seeds = gate74.parse_seed_list(args.seeds, int(args.seed))
    pos_ctrl_seeds = (
        gate74.parse_seed_list(args.pos_ctrl_seeds, int(args.seed), flag_name="--pos-ctrl-seeds")
        if args.pos_ctrl_seeds is not None
        else None
    )

    discovered = bench_driver.discover_cases(prepared_dir=Path(args.prepared_dir), cases_filter=cases_filter)
    case_map = {c.name: c for c in discovered}
    missing_cases = [c for c in cases_filter if c not in case_map]
    if missing_cases:
        raise FileNotFoundError(f"cases not found under {args.prepared_dir}: {missing_cases}")

    schedule = build_fold_schedule(models, arms, cases_filter, seeds, pos_ctrl_seeds=pos_ctrl_seeds)
    folds_dir = out_dir / "l3_folds"
    statuses: dict[str, Any] = {}

    for model_name, arm_name, case_name, seed in schedule:
        arm = GATE77_ARM_MAP[arm_name]
        case = case_map[case_name]
        wl = _workload_for_model(args, model_name)
        cell_dir = folds_dir / model_name / dir_arm_name(arm_name) / case_name / f"seed-{seed}"
        st = _run_fold_cell_subprocess(args, model_name, arm, case, wl, cell_dir, seed)
        statuses[f"{model_name}/{arm_name}/{case_name}/seed-{seed}"] = st

    slug = _shard_slug(models, arms, cases_filter, seeds, pos_ctrl_seeds)
    shard_doc = {
        "gate": "gate77",
        "stage": "fold",
        "shard_slug": slug,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "device": str(args.device),
        "backend": str(args.backend),
        "models": list(models),
        "arms": list(arms),
        "cases": list(cases_filter),
        "seeds": list(seeds),
        "pos_ctrl_seeds": None if pos_ctrl_seeds is None else list(pos_ctrl_seeds),
        "scheduled_folds": len(schedule),
        "statuses": statuses,
    }
    merged = _merge_fold_shard_status(out_dir, shard_doc)
    merged["shard_statuses"] = statuses
    return merged


# ------------------------------------------------------------------ 6. Stage 1 & Stage 2 Verdicts + Scoring


def _as_finite_float(val: Any) -> float | None:
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _as_exact_int(val: Any) -> int | None:
    if isinstance(val, bool) or not isinstance(val, int):
        return None
    return int(val)


def _row_float(row: Mapping[str, Any] | None, keys: Sequence[str]) -> float | None:
    if row is None:
        return None
    for k in keys:
        if k in row and row[k] is not None:
            return _as_finite_float(row[k])
    return None


def _row_int(row: Mapping[str, Any] | None, keys: Sequence[str]) -> int | None:
    if row is None:
        return None
    for k in keys:
        if k in row and row[k] is not None:
            return _as_exact_int(row[k])
    return None


def _row_geom_ok(row: Mapping[str, Any] | None) -> bool:
    if row is None or row.get("geometry_status") != "ok":
        return False
    for k in ("missing_covalent_bonds", "broken_covalent_bonds"):
        if k in row and row[k] is not None:
            v = _as_exact_int(row[k])
            if v is None or v > 0:
                return False
    return True


def _row_fit_ok(row: Mapping[str, Any] | None) -> bool:
    if row is None or row.get("status") != "fit":
        return False
    return bool(row.get("coords_finite", True))


def _row_dockq_val(row: Mapping[str, Any] | None) -> float | None:
    if row is None:
        return None
    if row.get("dockq_status") in ("error", "not_requested", "not_applicable", "no_interface"):
        return None
    return _row_float(row, ("dockq_global", "dockq_top"))


def _eval_stage1_arm_cell(
    model_name: str,
    case_name: str,
    cand: Mapping[str, Any] | None,
    ctrl: Mapping[str, Any],
    *,
    tm_tol: float,
    lddt_tol: float,
    dockq_tol: float,
    clash_ratio: float,
    clash_margin: int,
    bond_margin: int,
    angle_margin: int,
    allow_bimodal_unresolved: bool,
) -> dict[str, Any]:
    """Evaluate one Stage 1 (seed=1) arm row against same-cell ``ctrl_bf16`` with bimodal-basin guard."""
    if cand is None:
        return {
            "present": False,
            "cell_status": "FAIL",
            "pass": False,
            "eligible_stage2": False,
            "fit_ok": False,
            "tm_ok": False,
            "lddt_ok": False,
            "dockq_ok": None,
            "geom_ok": False,
            "reasons": ["missing row"],
        }

    ctrl_tm = _row_float(ctrl, ("tm_score", "tm_score_top"))
    ctrl_lddt = _row_float(ctrl, ("lddt", "lddt_top"))
    ctrl_dq = _row_dockq_val(ctrl)
    ctrl_cl = _row_int(ctrl, ("clashes_top", "clashes"))
    ctrl_bo = _row_int(ctrl, ("bond_outliers_top", "bond_outliers"))
    ctrl_an = _row_int(ctrl, ("angle_outliers_top", "angle_outliers"))

    cand_tm = _row_float(cand, ("tm_score", "tm_score_top"))
    cand_lddt = _row_float(cand, ("lddt", "lddt_top"))
    cand_dq = _row_dockq_val(cand)
    cand_cl = _row_int(cand, ("clashes_top", "clashes"))
    cand_bo = _row_int(cand, ("bond_outliers_top", "bond_outliers"))
    cand_an = _row_int(cand, ("angle_outliers_top", "angle_outliers"))

    fit_ok = _row_fit_ok(cand) and _row_geom_ok(cand)
    lddt_ok = bool(fit_ok and ctrl_lddt is not None and cand_lddt is not None and cand_lddt >= ctrl_lddt - lddt_tol - _EPS)

    clash_ok = bool(
        fit_ok
        and ctrl_cl is not None
        and cand_cl is not None
        and float(cand_cl) <= float(ctrl_cl) * clash_ratio + clash_margin + _EPS
    )
    bond_ok = bool(fit_ok and ctrl_bo is not None and cand_bo is not None and cand_bo <= ctrl_bo + bond_margin)
    angle_ok = bool(fit_ok and ctrl_an is not None and cand_an is not None and cand_an <= ctrl_an + angle_margin)
    geom_ok = bool(fit_ok and clash_ok and bond_ok and angle_ok)

    ctrl_dq_ok_present = ctrl.get("dockq_status") == "ok" and ctrl_dq is not None
    dockq_ok: bool | None = None
    if ctrl_dq_ok_present:
        assert ctrl_dq is not None
        if cand.get("dockq_status") == "ok" and cand_dq is not None:
            dockq_ok = bool(fit_ok and cand_dq >= ctrl_dq - dockq_tol - _EPS)
        else:
            dockq_ok = False

    tm_direct_ok = bool(fit_ok and ctrl_tm is not None and cand_tm is not None and cand_tm >= ctrl_tm - tm_tol - _EPS)
    bimodal_floor = BIMODAL_LOWER_BASIN_FLOOR.get((model_name, case_name))
    in_lower_basin = bool(
        allow_bimodal_unresolved
        and bimodal_floor is not None
        and (not tm_direct_ok)
        and cand_tm is not None
        and cand_tm >= bimodal_floor - _EPS
    )
    bimodal_dockq_ok = (not ctrl_dq_ok_present) or (
        cand.get("dockq_status") == "ok"
        and cand_dq is not None
        and (dockq_ok is True or cand_dq >= BIMODAL_LOWER_BASIN_DOCKQ_MIN - _EPS)
    )

    fail_reasons: list[str] = []
    if fit_ok and lddt_ok and geom_ok and tm_direct_ok and (dockq_ok is not False):
        cell_status = "PASS_STAGE1"
        passed = True
        eligible_s2 = True
    elif in_lower_basin and fit_ok and lddt_ok and geom_ok and bimodal_dockq_ok:
        cell_status = "UNRESOLVED_BIMODAL_BASIN"
        passed = False  # NEVER recorded as a pass without Stage 2 multi-seed!
        eligible_s2 = True
        fail_reasons.append(
            f"TM {cand_tm:.4f} < ctrl-tol ({ctrl_tm - tm_tol:.4f}) but inside lower bimodal basin (>= {bimodal_floor:.3f}); "
            "requires Stage 2 multi-seed confirmation"
            if (cand_tm is not None and ctrl_tm is not None and bimodal_floor is not None)
            else "lower bimodal basin shift; requires Stage 2 multi-seed"
        )
    else:
        cell_status = "FAIL"
        passed = False
        eligible_s2 = False
        if not _row_fit_ok(cand):
            fail_reasons.append(f"status={cand.get('status')} coords_finite={cand.get('coords_finite')}")
        if not _row_geom_ok(cand):
            fail_reasons.append(f"geometry_status={cand.get('geometry_status')}")
        if not tm_direct_ok:
            if bimodal_floor is not None and cand_tm is not None and cand_tm < bimodal_floor - _EPS:
                fail_reasons.append(f"TM {cand_tm:.4f} dropped below lower bimodal basin ({bimodal_floor:.3f})")
            else:
                fail_reasons.append(f"TM {cand_tm} < ctrl {ctrl_tm} - {tm_tol}")
        if not lddt_ok:
            fail_reasons.append(f"lDDT {cand_lddt} < ctrl {ctrl_lddt} - {lddt_tol}")
        if dockq_ok is False:
            fail_reasons.append(f"DockQ {cand_dq} < ctrl {ctrl_dq} - {dockq_tol}")
        if not clash_ok:
            fail_reasons.append(f"clashes {cand_cl} > cap ({ctrl_cl}*{clash_ratio}+{clash_margin})")
        if not bond_ok:
            fail_reasons.append(f"bonds {cand_bo} > cap ({ctrl_bo}+{bond_margin})")
        if not angle_ok:
            fail_reasons.append(f"angles {cand_an} > cap ({ctrl_an}+{angle_margin})")

    return {
        "present": True,
        "cell_status": cell_status,
        "pass": passed,
        "eligible_stage2": eligible_s2,
        "fit_ok": fit_ok,
        "tm_ok": tm_direct_ok,
        "lddt_ok": lddt_ok,
        "dockq_ok": dockq_ok,
        "geom_ok": geom_ok,
        "clash_ok": clash_ok,
        "bond_ok": bond_ok,
        "angle_ok": angle_ok,
        "bimodal_cell": bimodal_floor is not None,
        "bimodal_lower_basin_floor": bimodal_floor,
        "tm_score": cand_tm,
        "lddt": cand_lddt,
        "dockq_global": cand_dq,
        "clashes_top": cand_cl,
        "bond_outliers_top": cand_bo,
        "angle_outliers_top": cand_an,
        "tm_delta_vs_ctrl": None if (cand_tm is None or ctrl_tm is None) else round(cand_tm - ctrl_tm, 5),
        "lddt_delta_vs_ctrl": None if (cand_lddt is None or ctrl_lddt is None) else round(cand_lddt - ctrl_lddt, 5),
        "dockq_delta_vs_ctrl": None if (cand_dq is None or ctrl_dq is None) else round(cand_dq - ctrl_dq, 5),
        "reasons": fail_reasons,
    }


def _contrast_vs_storage(cand: Mapping[str, Any] | None, storage: Mapping[str, Any] | None) -> dict[str, Any] | None:
    if cand is None or storage is None:
        return None

    def _df(keys: Sequence[str], ndigits: int = 5) -> float | None:
        a = _row_float(cand, keys)
        b = _row_float(storage, keys)
        return None if (a is None or b is None) else round(a - b, ndigits)

    def _di(keys: Sequence[str]) -> int | None:
        a = _row_int(cand, keys)
        b = _row_int(storage, keys)
        return None if (a is None or b is None) else int(a - b)

    return {
        "tm_delta": _df(("tm_score", "tm_score_top")),
        "lddt_delta": _df(("lddt", "lddt_top")),
        "dockq_delta": (
            None
            if (_row_dockq_val(cand) is None or _row_dockq_val(storage) is None)
            else round(float(_row_dockq_val(cand)) - float(_row_dockq_val(storage)), 5)  # type: ignore[arg-type]
        ),
        "clashes_delta": _di(("clashes_top", "clashes")),
        "bonds_delta": _di(("bond_outliers_top", "bond_outliers")),
        "angles_delta": _di(("angle_outliers_top", "angle_outliers")),
    }


def evaluate_gate77_stage1_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_models: Sequence[str] | None = None,
    expected_cases: Sequence[str] | None = None,
    require_pos_ctrl: bool = True,
    require_storage_floor: bool = True,
    tm_tol: float = 0.015,
    lddt_tol: float = 0.015,
    dockq_tol: float = 0.030,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
    bond_margin: int = 5,
    angle_margin: int = 10,
) -> dict[str, Any]:
    """Evaluate Gate 77 Stage 1 (``seed=1``) verdict with bimodal-basin guard, SR-2 storage floor, and SR-3 pos-ctrl."""
    if not rows:
        return {
            "gate": "gate77_stage1",
            "margin_origin": "gate_chosen_not_measured_floor",
            "verdict": "NO-GO",
            "go": False,
            "control_valid": False,
            "storage_floor_ok": False,
            "positive_control_present": False,
            "positive_control_guard_ok": False,
            "gpu_homogeneous": True,
            "cells": {},
            "arm_summaries": {},
            "priority_ranking": [],
            "stage2_eligible_arms": [],
            "recommended_arm": None,
            "reasons": ["no rows found"],
        }

    reasons: list[str] = []
    gpu_names: set[str] = set()
    duplicate_keys: list[str] = []
    grouped: dict[tuple[str, str], dict[str, Mapping[str, Any]]] = {}
    seen_models: list[str] = []
    seen_cases: list[str] = []

    for r in rows:
        m = str(r.get("model") or "")
        c = str(r.get("case") or "")
        a = canonical_arm_name(str(r.get("gate77_arm") or r.get("arm") or ""))
        if m and m not in seen_models:
            seen_models.append(m)
        if c and c not in seen_cases:
            seen_cases.append(c)
        gname = r.get("gpu_name")
        if gname:
            gpu_names.add(str(gname))
        cell_arms = grouped.setdefault((m, c), {})
        if a in cell_arms:
            dup = f"{m}/{a}/{c}"
            duplicate_keys.append(dup)
            reasons.append(f"duplicate row for {dup}")
        else:
            cell_arms[a] = r

    gpu_homogeneous = len(gpu_names) <= 1
    if not gpu_homogeneous:
        reasons.append(f"mixed GPU types cannot be evaluated together: {sorted(gpu_names)}")

    exp_models = validate_models(expected_models) if expected_models is not None else validate_models(seen_models)
    exp_cases = tuple(expected_cases) if expected_cases is not None else tuple(seen_cases)
    mc_pairs = [(m, c) for c in exp_cases for m in exp_models]

    cells_out: dict[str, Any] = {}
    control_valid = bool(mc_pairs)
    storage_floor_ok = bool(mc_pairs)
    pos_present = bool(mc_pairs)
    pos_guard_ok = bool(mc_pairs)

    joint_cell_statuses: dict[str, dict[str, str]] = {a: {} for a in JOINT_CANDIDATE_PRIORITY}

    for model_name, case_name in mc_pairs:
        cell_key = f"{model_name}/{case_name}"
        arm_map = grouped.get((model_name, case_name), {})
        ctrl = arm_map.get("ctrl_bf16")

        ctrl_dq_status = None if ctrl is None else ctrl.get("dockq_status")
        ctrl_dq_valid = ctrl_dq_status == "ok" or ctrl_dq_status in _DOCKQ_NON_APPLICABLE
        ctrl_ok = (
            ctrl is not None
            and _row_fit_ok(ctrl)
            and _row_geom_ok(ctrl)
            and _row_float(ctrl, ("tm_score", "tm_score_top")) is not None
            and _row_float(ctrl, ("lddt", "lddt_top")) is not None
            and _row_int(ctrl, ("clashes_top", "clashes")) is not None
            and _row_int(ctrl, ("bond_outliers_top", "bond_outliers")) is not None
            and _row_int(ctrl, ("angle_outliers_top", "angle_outliers")) is not None
            and ctrl_dq_valid
        )
        if not ctrl_ok:
            control_valid = False
            storage_floor_ok = False
            pos_guard_ok = False
            reasons.append(f"{cell_key}: missing or invalid ctrl_bf16")
            cells_out[cell_key] = {"control_valid": False, "arms": {}}
            for ja in JOINT_CANDIDATE_PRIORITY:
                joint_cell_statuses[ja][cell_key] = "FAIL"
            continue

        assert ctrl is not None
        cell_arms_out: dict[str, Any] = {}

        # SR-2 storage floor: ctrl_z4b4b_bf16_compute
        st_row = arm_map.get("ctrl_z4b4b_bf16_compute")
        if st_row is not None:
            st_eval = _eval_stage1_arm_cell(
                model_name,
                case_name,
                st_row,
                ctrl,
                tm_tol=tm_tol,
                lddt_tol=lddt_tol,
                dockq_tol=dockq_tol,
                clash_ratio=clash_ratio,
                clash_margin=clash_margin,
                bond_margin=bond_margin,
                angle_margin=angle_margin,
                allow_bimodal_unresolved=True,
            )
            st_eval["role"] = "storage_floor"
            cell_arms_out["ctrl_z4b4b_bf16_compute"] = st_eval
            if not st_eval["eligible_stage2"]:
                storage_floor_ok = False
                reasons.append(f"{cell_key}: SR-2 storage floor ctrl_z4b4b_bf16_compute failed ({st_eval['reasons']})")
        elif require_storage_floor:
            storage_floor_ok = False
            cell_arms_out["ctrl_z4b4b_bf16_compute"] = {
                "role": "storage_floor",
                "present": False,
                "cell_status": "FAIL",
                "pass": False,
                "eligible_stage2": False,
                "reasons": ["missing ctrl_z4b4b_bf16_compute"],
            }
            reasons.append(f"{cell_key}: missing required storage floor ctrl_z4b4b_bf16_compute")

        # SR-3 positive failure control: pos_ctrl_z_4b0b MUST fail the candidate bar.
        pc_row = arm_map.get("pos_ctrl_z_4b0b")
        if pc_row is not None:
            pc_eval = _eval_stage1_arm_cell(
                model_name,
                case_name,
                pc_row,
                ctrl,
                tm_tol=tm_tol,
                lddt_tol=lddt_tol,
                dockq_tol=dockq_tol,
                clash_ratio=clash_ratio,
                clash_margin=clash_margin,
                bond_margin=bond_margin,
                angle_margin=angle_margin,
                allow_bimodal_unresolved=False,
            )
            guard_triggered = not pc_eval["pass"]
            cell_arms_out["pos_ctrl_z_4b0b"] = {
                **pc_eval,
                "role": "positive_control",
                "guard_triggered": guard_triggered,
                "pass": guard_triggered,
            }
            if not guard_triggered:
                pos_guard_ok = False
                reasons.append(f"{cell_key}: SR-3 positive control pos_ctrl_z_4b0b unexpectedly passed L3 bar")
        elif require_pos_ctrl:
            pos_present = False
            pos_guard_ok = False
            cell_arms_out["pos_ctrl_z_4b0b"] = {
                "role": "positive_control",
                "present": False,
                "guard_triggered": False,
                "pass": False,
                "reasons": ["missing pos_ctrl_z_4b0b"],
            }
            reasons.append(f"{cell_key}: missing mandatory positive control pos_ctrl_z_4b0b")

        # Evaluate all three joint candidates in priority order.
        for ja in JOINT_CANDIDATE_PRIORITY:
            j_row = arm_map.get(ja)
            if j_row is None and all(ja not in grouped.get(p, {}) for p in mc_pairs):
                # Arm not run in this subset at all -> mark absent rather than synthesizing failure only if absent everywhere.
                continue
            j_eval = _eval_stage1_arm_cell(
                model_name,
                case_name,
                j_row,
                ctrl,
                tm_tol=tm_tol,
                lddt_tol=lddt_tol,
                dockq_tol=dockq_tol,
                clash_ratio=clash_ratio,
                clash_margin=clash_margin,
                bond_margin=bond_margin,
                angle_margin=angle_margin,
                allow_bimodal_unresolved=True,
            )
            j_eval["role"] = "joint_candidate"
            j_eval["delta_vs_storage_floor"] = _contrast_vs_storage(j_row, st_row)
            cell_arms_out[ja] = j_eval
            joint_cell_statuses[ja][cell_key] = j_eval["cell_status"]

        cells_out[cell_key] = {
            "control_valid": True,
            "bimodal_cell": (model_name, case_name) in BIMODAL_LOWER_BASIN_FLOOR,
            "control": {
                "tm_score": _row_float(ctrl, ("tm_score", "tm_score_top")),
                "lddt": _row_float(ctrl, ("lddt", "lddt_top")),
                "dockq_global": _row_dockq_val(ctrl),
                "dockq_status": ctrl_dq_status,
                "clashes_top": _row_int(ctrl, ("clashes_top", "clashes")),
                "bond_outliers_top": _row_int(ctrl, ("bond_outliers_top", "bond_outliers")),
                "angle_outliers_top": _row_int(ctrl, ("angle_outliers_top", "angle_outliers")),
            },
            "arms": cell_arms_out,
        }

    # Roll up joint candidate arms across expected cells and compute promotion priority ranking.
    arm_summaries: dict[str, Any] = {}
    pass_arms: list[str] = []
    unresolved_arms: list[str] = []

    for ja in JOINT_CANDIDATE_PRIORITY:
        cstats = joint_cell_statuses[ja]
        if not cstats:
            continue
        complete = len(cstats) == len(mc_pairs)
        all_pass = complete and all(v == "PASS_STAGE1" for v in cstats.values())
        all_eligible = complete and all(v in ("PASS_STAGE1", "UNRESOLVED_BIMODAL_BASIN") for v in cstats.values())
        if all_pass:
            arm_status = "PASS_STAGE1"
            pass_arms.append(ja)
        elif all_eligible:
            arm_status = "UNRESOLVED_BIMODAL_BASIN"
            unresolved_arms.append(ja)
        else:
            arm_status = "FAIL"
        arm_summaries[ja] = {
            "priority_index": JOINT_CANDIDATE_PRIORITY.index(ja),
            "arm_status": arm_status,
            "pass": all_pass,
            "eligible_stage2": all_eligible,
            "cell_statuses": cstats,
        }

    # Priority ranking: full PASS_STAGE1 arms first (in silicon-target priority order), then UNRESOLVED_BIMODAL_BASIN.
    priority_ranking = pass_arms + unresolved_arms
    guards_ok = bool(
        control_valid
        and (storage_floor_ok or not require_storage_floor)
        and (pos_guard_ok or not require_pos_ctrl)
        and gpu_homogeneous
        and not duplicate_keys
    )

    if not guards_ok or not priority_ranking:
        verdict = "NO-GO"
        go = False
        stage2_eligible: list[str] = []
        recommended: str | None = None
        if guards_ok and not priority_ranking:
            reasons.append("zero joint candidates survived Stage 1 (SR-4/SR-5 stop)")
    elif pass_arms:
        verdict = "GO_STAGE1"
        go = True
        stage2_eligible = priority_ranking
        recommended = priority_ranking[0]
    else:
        verdict = "UNRESOLVED_BIMODAL_BASIN"
        go = False  # NEVER recorded as a pass without Stage 2 multi-seed confirmation!
        stage2_eligible = priority_ranking
        recommended = priority_ranking[0]

    return {
        "gate": "gate77_stage1",
        "margin_origin": "gate_chosen_not_measured_floor",
        "verdict": verdict,
        "go": go,
        "expected_models": list(exp_models),
        "expected_cases": list(exp_cases),
        "control_valid": bool(control_valid),
        "storage_floor_ok": bool(storage_floor_ok),
        "positive_control_present": bool(pos_present),
        "positive_control_guard_ok": bool(pos_guard_ok),
        "gpu_homogeneous": bool(gpu_homogeneous),
        "margins": {
            "tm_tol": tm_tol,
            "lddt_tol": lddt_tol,
            "dockq_tol": dockq_tol,
            "clash_ratio": clash_ratio,
            "clash_margin": clash_margin,
            "bond_margin": bond_margin,
            "angle_margin": angle_margin,
            "bimodal_lower_basin_floor": {f"{m}/{c}": v for (m, c), v in BIMODAL_LOWER_BASIN_FLOOR.items()},
        },
        "cells": cells_out,
        "arm_summaries": arm_summaries,
        "priority_ranking": priority_ranking,
        "stage2_eligible_arms": stage2_eligible,
        "recommended_arm": recommended,
        "reasons": reasons,
    }


def evaluate_gate77_stage2_verdict(
    rows: Sequence[Mapping[str, Any]],
    *,
    expected_seeds: Sequence[int] = (1, 2, 3, 4, 5),
    pos_ctrl_seeds: Sequence[int] = (1,),
    expected_models: Sequence[str] = SUPPORTED_MODELS,
    candidate_arms: Sequence[str] | None = None,
    clash_ratio: float = 1.25,
    clash_margin: int = 10,
    max_clash_misses_per_model: int = 1,
    bond_margin: int = 5,
    angle_margin: int = 10,
) -> dict[str, Any]:
    """Evaluate Gate 77 Stage 2 multi-seed verdict delegating to ``gate74.evaluate_gate75_a1_multiseed_verdict``."""
    exp_models = validate_models(expected_models)

    # Normalize arm labels on shallow copies for gate74.evaluate_gate75_a1_multiseed_verdict.
    norm_rows: list[dict[str, Any]] = []
    present_cands: set[str] = set()
    for r in rows:
        rr = dict(r)
        canon = canonical_arm_name(str(rr.get("gate77_arm") or rr.get("arm") or ""))
        if canon == "ctrl_bf16":
            rr["arm"] = "control_bf16"
        elif canon == "pos_ctrl_z_4b0b":
            rr["arm"] = "pos_ctrl_z_4b0b_sublayer"
        else:
            rr["arm"] = canon
            if canon:
                present_cands.add(canon)
        norm_rows.append(rr)

    if candidate_arms is None:
        ordered_cands = [
            a for a in ("ctrl_z4b4b_bf16_compute", *JOINT_CANDIDATE_PRIORITY) if a in present_cands
        ]
        for a in sorted(present_cands):
            if a not in ordered_cands:
                ordered_cands.append(a)
        eff_cands: tuple[str, ...] = tuple(ordered_cands)
    else:
        eff_cands = tuple(str(a) for a in candidate_arms if canonical_arm_name(str(a)) not in ("ctrl_bf16", "pos_ctrl_z_4b0b"))

    base = gate74.evaluate_gate75_a1_multiseed_verdict(
        norm_rows,
        expected_seeds=expected_seeds,
        pos_ctrl_seeds=pos_ctrl_seeds,
        expected_models=exp_models,
        candidate_arms=eff_cands,
        clash_ratio=clash_ratio,
        clash_margin=clash_margin,
        max_clash_misses_per_model=max_clash_misses_per_model,
        bond_margin=bond_margin,
        angle_margin=angle_margin,
    )

    # Enforce strict 5/5 CCP4 angle cap in addition to gate74's bond/clash/accuracy checks.
    per_model = base.get("per_model") or {}
    reasons = list(base.get("reasons") or [])
    strict_pass: dict[str, bool] = {}
    for arm_name in eff_cands:
        all_ok = bool(per_model) and bool((base.get("candidate_all_pass") or {}).get(arm_name, False))
        for mkey, mdoc in per_model.items():
            adoc = (mdoc.get("candidates") or {}).get(arm_name)
            if adoc is None or not bool((adoc.get("geometry_checks") or {}).get("angle_cap_pass", False)):
                all_ok = False
                if adoc is not None and not bool((adoc.get("geometry_checks") or {}).get("angle_cap_pass", False)):
                    reasons.append(
                        f"candidate {arm_name} failed 5/5 angle cap on {mkey} "
                        f"(seeds {(adoc.get('geometry_checks') or {}).get('angle_miss_seeds')})"
                    )
        strict_pass[arm_name] = all_ok

    storage_floor_ok = strict_pass.get("ctrl_z4b4b_bf16_compute", True)
    if "ctrl_z4b4b_bf16_compute" in strict_pass and not storage_floor_ok:
        reasons.append("SR-2 storage floor ctrl_z4b4b_bf16_compute failed Stage 2")

    passing_joint = [a for a in JOINT_CANDIDATE_PRIORITY if strict_pass.get(a, False)]
    overall_go = bool(
        base.get("control_geometry_ok", False)
        and base.get("positive_control_present", False)
        and base.get("positive_control_guard_ok", False)
        and base.get("gpu_homogeneous", False)
        and storage_floor_ok
        and bool(passing_joint)
    )
    promoted = passing_joint[0] if overall_go else None
    return {
        **base,
        "gate": "gate77_stage2",
        "margin_origin": "measured_multiseed_floor",
        "verdict": "GO" if overall_go else "NO-GO",
        "go": overall_go,
        "storage_floor_ok": bool(storage_floor_ok),
        "candidate_all_pass": strict_pass,
        "priority_ranking": passing_joint,
        "promoted_arm": promoted,
        "reasons": reasons,
    }


def run_stage_score(args: argparse.Namespace) -> dict[str, Any]:
    """Score finished Gate 77 folds via BioIR (USalign, CA lDDT, CCP4 MonLib) + DockQ v2 and emit verdicts."""
    if args.out is None:
        raise ValueError("--out is required for --stage score")
    out_dir = Path(args.out)
    models = parse_models(args.models)
    arms = parse_arms(args.arms)
    cases_filter = tuple(bench_driver.parse_csv_strings(args.cases, flag_name="--cases"))
    seeds = gate74.parse_seed_list(args.seeds, int(args.seed))
    pos_ctrl_seeds = (
        gate74.parse_seed_list(args.pos_ctrl_seeds, int(args.seed), flag_name="--pos-ctrl-seeds")
        if args.pos_ctrl_seeds is not None
        else None
    )

    discovered = bench_driver.discover_cases(prepared_dir=Path(args.prepared_dir), cases_filter=cases_filter)
    folds_dir = out_dir / "l3_folds"
    dir_arms = [dir_arm_name(a) for a in arms]
    schedule = build_fold_schedule(models, arms, cases_filter, seeds, pos_ctrl_seeds=pos_ctrl_seeds)
    allowed_dir_cells = {(m, dir_arm_name(a), c, s) for m, a, c, s in schedule}

    score_payload = bench_driver._score_and_aggregate(
        out_dir=folds_dir,
        models=list(models),
        arms=dir_arms,
        cases=discovered,
        seeds=seeds,
        usalign_bin=args.usalign,
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
    )
    filtered_rows = [
        r
        for r in score_payload["rows"]
        if (str(r.get("model")), str(r.get("arm")), str(r.get("case")), int(r.get("seed", 0))) in allowed_dir_cells
    ]
    enriched_raw = gate74._attach_gate75_row_metadata(
        gate70.augment_rows_with_records_and_dockq(
            filtered_rows, dockq_bin=args.dockq_bin, dockq_n_cpu=args.dockq_n_cpu
        )
    )
    monlib_ok = gate73._control_monlib_geometry_ok(enriched_raw, args.monlib)

    # Preserve Gate 77 telemetry and normalize arm names to canonical Gate 77 names.
    enriched_rows: list[dict[str, Any]] = []
    for row in enriched_raw:
        rr = dict(row)
        rec_path = Path(str(rr.get("record_path") or ""))
        if rec_path.is_file():
            try:
                rec = json.loads(rec_path.read_text(encoding="utf-8"))
                rr["gate77_arm"] = rec.get("gate77_arm", canonical_arm_name(str(rr.get("arm") or "")))
                rr["gate77_call_counts"] = rec.get("gate77_call_counts")
                rr["gate77_meta"] = rec.get("gate77_meta")
                rr["real_de0_host_storage_roundtrip"] = rec.get("real_de0_host_storage_roundtrip")
                rr["emulated_compute_only"] = rec.get("emulated_compute_only")
                rr["sf_card_bus"] = rec.get("sf_card_bus")
                rr["is_positive_control"] = bool(rec.get("is_positive_control", rr.get("is_positive_control", False)))
            except (OSError, ValueError):
                pass
        rr["arm"] = canonical_arm_name(str(rr.get("gate77_arm") or rr.get("arm") or ""))
        enriched_rows.append(rr)

    present_cells = {
        (str(r.get("model")), str(r.get("arm")), str(r.get("case")), int(r.get("seed", 0))) for r in enriched_rows
    }
    missing_scheduled = [cell for cell in schedule if cell not in present_cells]

    v_stage = str(args.verdict_stage)
    if v_stage == "auto":
        v_stage = "stage2" if len(seeds) > 1 else "stage1"

    if v_stage == "stage2":
        eff_pc_seeds = pos_ctrl_seeds if pos_ctrl_seeds is not None else (seeds[0],)
        verdict = evaluate_gate77_stage2_verdict(
            enriched_rows,
            expected_seeds=seeds,
            pos_ctrl_seeds=eff_pc_seeds,
            expected_models=models,
        )
        default_verdict_path = out_dir / "gate77_stage2_verdict.json"
    else:
        verdict = evaluate_gate77_stage1_verdict(
            enriched_rows,
            expected_models=models,
            expected_cases=cases_filter,
            require_pos_ctrl=("pos_ctrl_z_4b0b" in arms),
            require_storage_floor=("ctrl_z4b4b_bf16_compute" in arms),
        )
        default_verdict_path = out_dir / "gate77_stage1_verdict.json"
    verdict_path = Path(args.verdict_out) if getattr(args, "verdict_out", None) is not None else default_verdict_path

    payload = {
        **verdict,
        "completed": bool(monlib_ok and not missing_scheduled),
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "scoring_python": sys.executable,
        "scheduled_folds": len(schedule),
        "scored_folds": len(enriched_rows),
        "missing_scheduled_folds": [f"{m}/{a}/{c}/seed-{s}" for m, a, c, s in missing_scheduled],
        "rows": enriched_rows,
    }
    bench_driver._write_json_atomic(verdict_path, payload)
    print(
        f"[gate77-score] wrote {verdict_path} verdict={verdict['verdict']} "
        f"recommended={verdict.get('recommended_arm') or verdict.get('promoted_arm')} completed={payload['completed']}",
        flush=True,
    )
    return payload


# ------------------------------------------------------------------ 7. CLI


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Gate 77: Joint 4b+4b Host-DRAM Z (de0_i4_t16_c1) + Pure-Bulk Blackwell Low-Bit Compute L3 Gate",
        allow_abbrev=False,
    )
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--models", default=",".join(SUPPORTED_MODELS), help="Comma-separated subset of af3,boltz2.")
    p.add_argument("--cases", default=",".join(DEFAULT_CASES), help="Comma-separated case names (e.g. 2k_30gd,4k_10fd).")
    p.add_argument("--arms", default=None, help=f"Comma-separated subset of {','.join(GATE77_ARM_NAMES)}.")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--seeds", default=None, help="Comma-separated positive integer seeds (overrides --seed).")
    p.add_argument("--pos-ctrl-seeds", default=None, help="Optional subset of seeds for pos_ctrl_z_4b0b.")
    p.add_argument("--verdict-stage", choices=("auto", "stage1", "stage2"), default="auto")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=DEFAULT_CHUNK_ROWS)
    p.add_argument("--backend", choices=("triton", "torch"), default="triton")
    p.add_argument("--device", default="cuda")
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--usalign", type=str, default=str(DEFAULT_USALIGN))
    p.add_argument("--monlib", type=Path, default=None)
    p.add_argument("--dockq-bin", type=str, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--verdict-out", type=Path, default=None, help="Optional explicit output path for score verdict JSON.")
    p.add_argument("--out", type=Path, default=None)

    # Hidden subprocess worker arguments.
    p.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    p.add_argument("--worker-model", default="af3", help=argparse.SUPPRESS)
    p.add_argument("--worker-arm", default="ctrl_bf16", help=argparse.SUPPRESS)
    p.add_argument("--worker-seed", type=int, default=1, help=argparse.SUPPRESS)
    p.add_argument("--worker-case", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-pdb-id", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-tokens", type=int, default=0, help=argparse.SUPPRESS)
    p.add_argument("--worker-batch", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-fold-input", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-ref-cif", default="", help=argparse.SUPPRESS)
    p.add_argument("--worker-cell-dir", default="", help=argparse.SUPPRESS)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.worker:
        return _run_fold_worker(args)

    if args.stage == "dry":
        doc = run_stage_dry(args)
        print(json.dumps(doc, indent=2, sort_keys=True), flush=True)
        return 0 if doc["passed"] else 1

    if args.stage == "check":
        dev = torch.device(args.device)
        doc = run_sr1_parity_checks(dev, chunk_rows=int(args.chunk_rows), seed=int(args.seed))
        if args.out is not None:
            bench_driver._write_json_atomic(Path(args.out) / "gate77_check.json", doc)
        print(json.dumps(doc, indent=2, sort_keys=True), flush=True)
        return 0 if doc["passed"] else 1

    if args.stage == "fold":
        doc = run_stage_fold(args)
        shard_statuses = doc.get("shard_statuses") or doc.get("statuses") or {}
        fatal = [
            k
            for k, v in shard_statuses.items()
            if (v.get("status") != "fit" and ("/ctrl_bf16/" in k or v.get("status") != "nonfinite"))
        ]
        nonfit = [k for k, v in shard_statuses.items() if v.get("status") != "fit"]
        print(
            f"[gate77-fold] shard_fit={len(shard_statuses) - len(nonfit)}/{len(shard_statuses)} "
            f"nonfit={nonfit} fatal={fatal}",
            flush=True,
        )
        return 0 if not fatal else 1

    if args.stage == "score":
        doc = run_stage_score(args)
        return 0 if doc.get("completed", False) else 1

    raise ValueError(f"unsupported stage {args.stage!r}")


if __name__ == "__main__":
    raise SystemExit(main())
