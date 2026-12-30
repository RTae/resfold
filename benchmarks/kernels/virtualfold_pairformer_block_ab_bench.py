"""Real-weights, real-inputs 1-block AF3 Pairformer A/B compute & memory waste profiler.

Measures on real GPU hardware (or CPU synthetic smoke) how much GPU compute time (``ms/block``)
and peak GPU memory (``GiB``) vanilla dense Pairformer execution (``dense_gpu``) wastes
recomputing identical repeated chains compared to VirtualFold deduplicated execution
(``dedup_gpu`` and optional pinned-host ``dedup_ooc``), across real PDB complexes
(``2k_30gd``, ``4k_10fd``, ``8k_8vb4``, and ``16k_8wht``).

Protocol (``gpu-ab-kernel-timing`` and ``operation-trial-before-e2e-benchmark``):
  1. Real prepared AF3 batches + real ``InputEmbedder`` + pass-0 ``cyclic_relpos`` initial
     activations ``(Z_0, s_0)`` + real AF3 Pairformer Block ``--block-index`` weights.
     Both ``dense_gpu`` and ``dedup_*`` start from bit-identical initial activations kept in
     CPU backup memory so GPU state stays clean between arms and ``16k_8wht`` never OOMs during
     input construction.
  2. Untimed pre-checks per case:
     - Bit-for-bit determinism check on ``dedup_gpu`` (2 identical calls -> ``max_abs == 0.0``).
     - Numerical equivalence check (scale-aware elementwise bound
       ``|cand - ref| <= atol + rtol * max(|ref|, |cand|)``, reported via ``max_scaled_err``,
       paired with ``rel_rmse <= rel_rmse_tol`` on both pair unique slots and single track)
       when ``dense_gpu`` fits (plus ``dedup_ooc`` vs ``dedup_gpu`` when enabled).
     - Per-case warm-up in BOTH orders (forward and reverse) before any timed round.
  3. Isolated peak memory measurement per arm (outside timing), freeing working tensors between
     arms and cleanly catching ``torch.cuda.OutOfMemoryError`` on ``dense_gpu`` without aborting
     ``dedup_gpu`` or ``dedup_ooc``.
  4. Alternating timed rounds (even rounds ``dense_gpu -> dedup_gpu [-> dedup_ooc]``, odd rounds
     reversed) with synchronized CUDA events (or ``time.perf_counter`` on CPU), working-buffer
     resets strictly outside the timer, ``drop_first_median_ms`` stability check, and before/after
     ``nvidia-smi`` SM clock, power, and throttle telemetry.
  5. Clean 1-pass synchronized sublayer timing breakdown (``trimul_out``, ``trimul_in``,
     ``triattn_start``, ``triattn_end``, ``pair_transition``, ``pair_updates_ms``, ``single_ms``).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES, allocator_in_effect  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels._cute_common import is_cute_dsl_available  # noqa: E402
from src.kernels.primitives import linear  # noqa: E402
from src.kernels.triattn_cute import CHAMPION_PRESET  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy  # noqa: E402
from src.models.af3 import evoformer as af3_evo  # noqa: E402
from src.models.af3 import fast_trunk as af3_fast_trunk  # noqa: E402
from src.models.af3 import features as af3_features  # noqa: E402
from src.models.af3 import trunk as af3_trunk  # noqa: E402
from src.models.af3 import virtualfold as af3_vf  # noqa: E402
from src.models.af3.model import MODEL_SCOPE  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.weights import OfficialParams, ParamScope, load_official_params  # noqa: E402
from src.ops import virtual_pair  # noqa: E402
from src.ops.weights import (  # noqa: E402
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
    TriangleMultiplicationWeights,
)
from src.runtime.block_table import (  # noqa: E402
    BlockTableLayout,
    HostOrbitTable,
    VirtualPairTable,
    copy_consistency_rmse,
    detect_block_table,
    expand_unit_to_1d,
    project_1d_to_unit,
)
from src.runtime.host_grid import active_pinned_bytes, band_bounds  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.runtime.virtualfold import (  # noqa: E402
    VirtualFoldConfig,
    VirtualFoldPlan,
    detect_device_memory_bytes,
    plan_virtualfold,
)
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks import virtual as trunk_virtual  # noqa: E402
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights  # noqa: E402

# ------------------------------------------------------------------ Constants

DEFAULT_CASES: str = "2k_30gd,4k_10fd,8k_8vb4,16k_8wht"
DEFAULT_PREPARED_DIR: Path = Path("/home/tae/protein-sequence-input-data")
BACKEND_CHOICES: tuple[str, ...] = ("auto", "torch", "triton", "cute")
DTYPE_CHOICES: tuple[str, ...] = ("bf16", "fp32")
GIB: float = float(2**30)
DENOM_FLOOR: float = 1e-12

# Calibrated (atol, rtol, rel_rmse_tol) triples for ``|cand - ref| <= atol + rtol * max(|ref|, |cand|)``
# paired with ``rel_rmse <= rel_rmse_tol``. For BF16, 1 ULP = 2^-7 = 0.0078125, so rtol=0.016 allows
# ~2 BF16 ULPs on ~2,000-magnitude pair outliers while atol=0.5 guards small entries and
# rel_rmse_tol=0.01 guards broad relative drift.
DEFAULT_TOL_FP32: tuple[float, float, float] = (1e-3, 1e-4, 1e-3)
DEFAULT_TOL_BF16: tuple[float, float, float] = (0.5, 0.016, 0.01)
_EQUIV_STATS_CHUNK_ELEMS: int = 4_194_304

CSV_COLUMNS: tuple[str, ...] = (
    "commit",
    "gpu_name",
    "sf_card_bus",
    "allocator",
    "backend",
    "dtype",
    "block_index",
    "input_source",
    "case",
    "m_copies",
    "unit_len",
    "n_valid",
    "n_pad",
    "arm",
    "status",
    "failure_class",
    "warmup",
    "repeats",
    "median_ms",
    "min_ms",
    "max_ms",
    "spread_pct",
    "drop_first_median_ms",
    "pair_updates_ms",
    "single_ms",
    "pair_share_pct",
    "trimul_out_ms",
    "trimul_in_ms",
    "triattn_start_ms",
    "triattn_end_ms",
    "pair_transition_ms",
    "pair_state_gib",
    "peak_allocated_gib",
    "peak_reserved_gib",
    "host_table_gib",
    "speedup_dense_over_dedup",
    "redundant_compute_pct",
    "memory_reduction_ratio",
    "redundant_memory_pct",
    "pair_state_reduction_ratio",
    "redundant_pair_state_pct",
    "eq_pair_max_abs",
    "eq_pair_ref_max_abs",
    "eq_pair_max_scaled_err",
    "eq_pair_rel_rmse",
    "eq_single_max_abs",
    "eq_single_max_scaled_err",
    "eq_single_rel_rmse",
    "eq_passed",
    "det_passed",
    "sm_clock_mhz_before",
    "sm_clock_mhz_after",
    "power_w_before",
    "power_w_after",
    "throttle_reasons_before",
    "throttle_reasons_after",
)


# ------------------------------------------------------------------ Small Utilities


def _git_commit() -> str:
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "--short=7", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
        )
        return out.stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def _resolve_device(device_spec: torch.device | str) -> torch.device:
    dev = torch.device(device_spec)
    if dev.type == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError(f"--device {str(device_spec)!r} requested, but CUDA is unavailable; no fallback")
        if dev.index is None:
            return torch.device("cuda", torch.cuda.current_device())
    return dev


def _parse_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype {name!r}; expected one of {DTYPE_CHOICES}")


def _resolve_backend(requested: str, device: torch.device) -> str:
    if requested not in BACKEND_CHOICES:
        raise ValueError(f"backend must be one of {BACKEND_CHOICES}, got {requested!r}")
    if requested == "auto":
        if device.type != "cuda":
            return "torch"
        return "cute" if is_cute_dsl_available() else "triton"
    if requested in ("triton", "cute") and device.type != "cuda":
        raise RuntimeError(f"--backend {requested!r} requires a CUDA device, got {device}; no fallback")
    return requested


def _resolve_sm90_triattn_preset(backend: str, device: torch.device, dtype: torch.dtype) -> str | None:
    if backend != "cute" or device.type != "cuda" or dtype not in (torch.bfloat16, torch.float16):
        return None
    return CHAMPION_PRESET if tuple(torch.cuda.get_device_capability(device)) == (9, 0) else None


def _sync_device(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)


def _clear_cuda(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def _reset_peaks(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _read_peaks_gib(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    torch.cuda.synchronize(device)
    return (
        round(torch.cuda.max_memory_allocated(device) / GIB, 6),
        round(torch.cuda.max_memory_reserved(device) / GIB, 6),
    )


def _copy_to_device(src_cpu: torch.Tensor, device: torch.device) -> torch.Tensor:
    """Return a fresh contiguous working copy on ``device`` (never aliasing ``src_cpu`` on CPU)."""
    if device.type == "cpu":
        return src_cpu.clone().contiguous()
    return src_cpu.to(device=device, non_blocking=False).contiguous()


def _move_dataclass_tensors(obj: Any, device: torch.device) -> Any:
    """Recursively copy tensor fields of a frozen dataclass tree onto ``device``."""
    if isinstance(obj, torch.Tensor):
        return obj.detach().to(device=device).contiguous()
    if dataclasses.is_dataclass(obj) and not isinstance(obj, type):
        updates = {f.name: _move_dataclass_tensors(getattr(obj, f.name), device) for f in dataclasses.fields(obj)}
        return type(obj)(**updates)
    return obj


def _write_json_atomic(path: Path, payload: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def _write_csv_atomic(path: Path, rows: Sequence[Mapping[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    with tmp.open("w", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=list(CSV_COLUMNS), extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow(row)
    tmp.replace(path)


def _parse_float_or_none(tok: str) -> float | None:
    s = tok.strip()
    if not s or s.lower() in ("n/a", "[n/a]", "not supported", "[not supported]"):
        return None
    try:
        return float(s)
    except ValueError:
        return None


def query_gpu_telemetry(device: torch.device) -> dict[str, Any]:
    """Query SM clock, power draw, and throttle reasons via ``nvidia-smi`` (using ``SF_CARD_BUS`` when set)."""
    if device.type != "cuda" or not torch.cuda.is_available():
        return {
            "available": False,
            "query_target": "cpu",
            "gpu_name": "cpu",
            "pci_bus_id": None,
            "sm_clock_mhz": None,
            "power_w": None,
            "power_limit_w": None,
            "throttle_reasons": None,
        }

    card_bus = os.environ.get("SF_CARD_BUS", "").strip()
    target = card_bus if card_bus else str(device.index if device.index is not None else 0)
    field_variants = (
        "name,pci.bus_id,clocks.current.sm,power.draw,power.limit,clocks_event_reasons.active",
        "name,pci.bus_id,clocks.current.sm,power.draw,power.limit,clocks_throttle_reasons.active",
    )
    for fields in field_variants:
        try:
            proc = subprocess.run(
                ["nvidia-smi", "-i", target, f"--query-gpu={fields}", "--format=csv,noheader,nounits"],
                capture_output=True,
                text=True,
                check=False,
                timeout=10,
            )
        except (OSError, subprocess.SubprocessError):
            break
        if proc.returncode != 0:
            continue
        line = proc.stdout.strip().splitlines()[0] if proc.stdout.strip() else ""
        parts = [p.strip() for p in line.split(",")]
        if len(parts) >= 6:
            return {
                "available": True,
                "query_target": target,
                "gpu_name": parts[0],
                "pci_bus_id": parts[1],
                "sm_clock_mhz": _parse_float_or_none(parts[2]),
                "power_w": _parse_float_or_none(parts[3]),
                "power_limit_w": _parse_float_or_none(parts[4]),
                "throttle_reasons": ",".join(parts[5:]).strip(),
            }
    return {
        "available": False,
        "query_target": target,
        "gpu_name": torch.cuda.get_device_name(device),
        "pci_bus_id": card_bus or None,
        "sm_clock_mhz": None,
        "power_w": None,
        "power_limit_w": None,
        "throttle_reasons": None,
    }


def _time_call_ms(fn, device: torch.device) -> float:
    """Measure one synchronized call in milliseconds (CUDA events on GPU, ``perf_counter`` on CPU)."""
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize(device)
        elapsed_ms = float(start.elapsed_time(end))
    else:
        t0 = time.perf_counter()
        fn()
        elapsed_ms = (time.perf_counter() - t0) * 1e3
    if not math.isfinite(elapsed_ms) or elapsed_ms <= 0.0:
        raise RuntimeError(f"timed call returned non-positive/non-finite elapsed_ms={elapsed_ms!r}")
    return elapsed_ms


# ------------------------------------------------------------------ Fast Slice-Based Dense/Table Conversions


def _contiguous_runs(idx_1d: torch.Tensor) -> list[tuple[int, int, int, int]]:
    """Split a 1D integer index tensor into maximal contiguous ``(loc0, loc1, glob0, glob1)`` runs."""
    vals = idx_1d.detach().cpu().reshape(-1).tolist()
    n = len(vals)
    if n == 0:
        return []
    runs: list[tuple[int, int, int, int]] = []
    loc0 = 0
    glob0 = int(vals[0])
    prev = glob0
    for pos in range(1, n):
        cur = int(vals[pos])
        if cur == prev + 1:
            prev = cur
            continue
        runs.append((loc0, pos, glob0, prev + 1))
        loc0 = pos
        glob0 = cur
        prev = cur
    runs.append((loc0, n, glob0, prev + 1))
    return runs


@torch.no_grad()
def expand_table_to_dense_cpu(
    z_table_cpu: torch.Tensor,
    layout: BlockTableLayout,
) -> torch.Tensor:
    """Expand ``[M, L, L, C]`` to dense ``[N_pad, N_pad, C]`` on CPU via contiguous slice copies."""
    if z_table_cpu.ndim != 4 or tuple(z_table_cpu.shape[:3]) != (layout.k_phys, layout.unit_len, layout.unit_len):
        raise ValueError(
            f"z_table_cpu shape {tuple(z_table_cpu.shape)} incompatible with "
            f"(k_phys={layout.k_phys}, L={layout.unit_len})"
        )
    c = int(z_table_cpu.shape[-1])
    src = z_table_cpu.detach().cpu().contiguous()
    out = torch.zeros((layout.n_pad, layout.n_pad, c), device="cpu", dtype=src.dtype)
    lut_cpu = layout.block_lut.detach().cpu().long()
    u_runs = [_contiguous_runs(layout.unit_idx[u]) for u in range(layout.m)]
    for u in range(layout.m):
        for v in range(layout.m):
            k = int(lut_cpu[u, v].item())
            blk = src[k]
            for li0, li1, gi0, gi1 in u_runs[u]:
                for lj0, lj1, gj0, gj1 in u_runs[v]:
                    out[gi0:gi1, gj0:gj1].copy_(blk[li0:li1, lj0:lj1])
    return out


@torch.no_grad()
def extract_unique_rows_from_dense(
    z_dense: torch.Tensor,
    layout: BlockTableLayout,
    *,
    device: torch.device | str = "cpu",
) -> torch.Tensor:
    """Extract the ``M`` unique row-0 blocks ``[M, L, L, C]`` from dense ``[N_pad, N_pad, C]``."""
    if z_dense.ndim != 3 or int(z_dense.shape[0]) != layout.n_pad or int(z_dense.shape[1]) != layout.n_pad:
        raise ValueError(f"z_dense shape {tuple(z_dense.shape)} incompatible with n_pad={layout.n_pad}")
    c = int(z_dense.shape[-1])
    eff_dev = torch.device(device)
    out = torch.empty((layout.m, layout.unit_len, layout.unit_len, c), device=eff_dev, dtype=z_dense.dtype)
    row_runs = _contiguous_runs(layout.unit_idx[0])
    for h in range(layout.m):
        col_runs = _contiguous_runs(layout.unit_idx[h])
        for li0, li1, gi0, gi1 in row_runs:
            for lj0, lj1, gj0, gj1 in col_runs:
                out[h, li0:li1, lj0:lj1].copy_(z_dense[gi0:gi1, gj0:gj1], non_blocking=False)
    return out


# ------------------------------------------------------------------ Numerical Equivalence Helper


def _validate_tolerances(atol: float, rtol: float, rel_rmse_tol: float) -> tuple[float, float, float]:
    vals: list[float] = []
    for name, raw in (("atol", atol), ("rtol", rtol), ("rel_rmse_tol", rel_rmse_tol)):
        val = float(raw)
        if not math.isfinite(val) or val < 0.0:
            raise ValueError(f"{name} must be finite and >= 0, got {raw!r}")
        vals.append(val)
    return vals[0], vals[1], vals[2]


@torch.no_grad()
def check_block_equivalence(
    dense_z_u: torch.Tensor,
    dedup_z_u: torch.Tensor,
    *,
    atol: float,
    rtol: float,
    rel_rmse_tol: float,
    dense_s_u: torch.Tensor | None = None,
    dedup_s_u: torch.Tensor | None = None,
    raise_on_fail: bool = True,
) -> dict[str, Any]:
    """Compare dense unique-slot outputs against deduplicated outputs with a scale-aware ULP/relative bound.

    Passes when every entry is finite, satisfies ``|cand - ref| <= atol + rtol * max(|ref|, |cand|)``
    (equivalently ``max_scaled_err <= 1.0``), and satisfies ``rel_rmse <= rel_rmse_tol`` on both pair
    and (when supplied) single tracks. Raises ``ValueError`` when ``raise_on_fail=True`` and the check fails.
    """
    eff_atol, eff_rtol, eff_rel_tol = _validate_tolerances(atol, rtol, rel_rmse_tol)
    if tuple(dense_z_u.shape) != tuple(dedup_z_u.shape):
        raise ValueError(f"pair shape mismatch: dense {tuple(dense_z_u.shape)} vs dedup {tuple(dedup_z_u.shape)}")
    if (dense_s_u is None) != (dedup_s_u is None):
        raise ValueError("pass both dense_s_u and dedup_s_u, or neither")
    if dense_s_u is not None and dedup_s_u is not None and tuple(dense_s_u.shape) != tuple(dedup_s_u.shape):
        raise ValueError(f"single shape mismatch: dense {tuple(dense_s_u.shape)} vs dedup {tuple(dedup_s_u.shape)}")

    def _stats(a: torch.Tensor, b: torch.Tensor) -> dict[str, Any]:
        n_elems = int(a.numel())
        if n_elems == 0:
            return {
                "finite": True,
                "elem_ok": True,
                "max_abs": 0.0,
                "ref_max_abs": 0.0,
                "max_scaled_err": 0.0,
                "rmse": 0.0,
                "rel_rmse": 0.0,
                "ref_rms": 0.0,
            }
        # Chunk flat float64 stats so 16k pair tables (~4B elements) stay bounded in host RAM.
        a_flat = a.detach().reshape(-1)
        b_flat = b.detach().reshape(-1)
        max_abs = 0.0
        ref_max_abs = 0.0
        max_scaled_err = 0.0
        elem_ok = True
        sum_sq_diff = 0.0
        sum_sq_ref = 0.0

        for i0 in range(0, n_elems, _EQUIV_STATS_CHUNK_ELEMS):
            i1 = min(i0 + _EQUIV_STATS_CHUNK_ELEMS, n_elems)
            ac = a_flat[i0:i1].to(dtype=torch.float64)
            bc = b_flat[i0:i1].to(dtype=torch.float64)
            if not (bool(torch.isfinite(ac).all().item()) and bool(torch.isfinite(bc).all().item())):
                return {
                    "finite": False,
                    "elem_ok": False,
                    "max_abs": float("inf"),
                    "ref_max_abs": float("nan"),
                    "max_scaled_err": float("inf"),
                    "rmse": float("inf"),
                    "rel_rmse": float("inf"),
                    "ref_rms": float("nan"),
                }
            ref_abs = ac.abs()
            scale = torch.maximum(ref_abs, bc.abs())
            abs_diff = (ac - bc).abs()
            tol = scale.mul(eff_rtol).add_(eff_atol)

            c_ref_max = float(ref_abs.max().item())
            if c_ref_max > ref_max_abs:
                ref_max_abs = c_ref_max
            c_max_abs = float(abs_diff.max().item())
            if c_max_abs > max_abs:
                max_abs = c_max_abs
            if elem_ok and not bool((abs_diff <= tol).all().item()):
                elem_ok = False

            zero_diff = abs_diff == 0.0
            pos_tol = tol > 0.0
            safe_tol = torch.where(pos_tol, tol, torch.ones_like(tol))
            scaled = torch.where(
                zero_diff,
                torch.zeros_like(abs_diff),
                torch.where(pos_tol, abs_diff / safe_tol, torch.full_like(abs_diff, float("inf"))),
            )
            c_max_scaled = float(scaled.max().item())
            if c_max_scaled > max_scaled_err:
                max_scaled_err = c_max_scaled

            sum_sq_diff += float((abs_diff * abs_diff).sum().item())
            sum_sq_ref += float((ac * ac).sum().item())

        rmse = math.sqrt(sum_sq_diff / n_elems)
        ref_rms = math.sqrt(sum_sq_ref / n_elems)
        rel_rmse = rmse / max(ref_rms, DENOM_FLOOR) if rmse > 0.0 else 0.0
        return {
            "finite": True,
            "elem_ok": elem_ok,
            "max_abs": max_abs,
            "ref_max_abs": ref_max_abs,
            "max_scaled_err": max_scaled_err,
            "rmse": rmse,
            "rel_rmse": rel_rmse,
            "ref_rms": ref_rms,
        }

    p_stats = _stats(dense_z_u, dedup_z_u)
    pair_ok = p_stats["finite"] and p_stats["elem_ok"] and (p_stats["rel_rmse"] <= eff_rel_tol)

    result: dict[str, Any] = {
        "passed": pair_ok,
        "pair_passed": pair_ok,
        "finite": p_stats["finite"],
        "max_abs": p_stats["max_abs"],
        "ref_max_abs": p_stats["ref_max_abs"],
        "max_scaled_err": p_stats["max_scaled_err"],
        "rmse": p_stats["rmse"],
        "rel_rmse": p_stats["rel_rmse"],
        "ref_rms": p_stats["ref_rms"],
        "atol": eff_atol,
        "rtol": eff_rtol,
        "rel_rmse_tol": eff_rel_tol,
        "single_passed": None,
        "single_finite": None,
        "single_max_abs": None,
        "single_ref_max_abs": None,
        "single_max_scaled_err": None,
        "single_rmse": None,
        "single_rel_rmse": None,
        "single_ref_rms": None,
    }

    single_ok = True
    if dense_s_u is not None and dedup_s_u is not None:
        s_stats = _stats(dense_s_u, dedup_s_u)
        single_ok = s_stats["finite"] and s_stats["elem_ok"] and (s_stats["rel_rmse"] <= eff_rel_tol)
        result["single_passed"] = single_ok
        result["single_finite"] = s_stats["finite"]
        result["single_max_abs"] = s_stats["max_abs"]
        result["single_ref_max_abs"] = s_stats["ref_max_abs"]
        result["single_max_scaled_err"] = s_stats["max_scaled_err"]
        result["single_rmse"] = s_stats["rmse"]
        result["single_rel_rmse"] = s_stats["rel_rmse"]
        result["single_ref_rms"] = s_stats["ref_rms"]
        result["passed"] = bool(pair_ok and single_ok)

    if raise_on_fail and not result["passed"]:
        raise ValueError(
            f"block equivalence check failed: pair(max_abs={result['max_abs']:.6g}, "
            f"ref_max_abs={result['ref_max_abs']:.6g}, max_scaled_err={result['max_scaled_err']:.6g}, "
            f"rel_rmse={result['rel_rmse']:.6g}, finite={result['finite']}), "
            f"single(max_abs={result['single_max_abs']}, ref_max_abs={result['single_ref_max_abs']}, "
            f"max_scaled_err={result['single_max_scaled_err']}, rel_rmse={result['single_rel_rmse']}, "
            f"finite={result['single_finite']}), "
            f"tolerances=(atol={eff_atol}, rtol={eff_rtol}, rel_rmse_tol={eff_rel_tol})"
        )
    return result


# ------------------------------------------------------------------ Case Input & Weight Builders


@dataclasses.dataclass
class PreparedBlockCase:
    """Bit-identical CPU-backed inputs for one 1-block Pairformer A/B benchmark case."""

    case_name: str
    input_source: str  # "real_prepared_batch" | "synthetic_smoke"
    layout: BlockTableLayout
    z_table_init_cpu: torch.Tensor  # [M, L, L, Cz]
    s_unit_init_cpu: torch.Tensor  # [L, Cs]
    s_dense_init_cpu: torch.Tensor  # [N_pad, Cs]
    pair_mask_cpu: torch.Tensor  # [N_pad, N_pad]
    seq_mask_cpu: torch.Tensor  # [N_pad]
    target_feat_copy_rmse: float
    pair_channels: int
    single_channels: int


def build_synthetic_smoke_block_weights(
    *,
    c_z: int = 128,
    c_s: int = 384,
    triattn_heads: int = 4,
    triattn_dim: int = 32,
    single_heads: int = 16,
    single_dim: int = 24,
    dtype: torch.dtype = torch.float32,
    device: torch.device | str = "cpu",
    seed: int = 17,
    scale: float = 0.04,
) -> PairformerBlockWeights:
    """Build one small deterministic random ``PairformerBlockWeights`` matching AF3 channel shapes."""
    gen = torch.Generator(device="cpu").manual_seed(seed)

    def _randn(shape: tuple[int, ...]) -> torch.Tensor:
        return (torch.randn(shape, generator=gen, dtype=torch.float32) * scale).to(dtype=dtype)

    def _ones(n: int) -> torch.Tensor:
        return torch.ones((n,), dtype=dtype)

    def _zeros(n: int) -> torch.Tensor:
        return torch.zeros((n,), dtype=dtype)

    def _trimul() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=_ones(c_z),
            ln_offset=_zeros(c_z),
            w_projection=_randn((c_z, 2 * c_z)),
            w_gate=_randn((c_z, 2 * c_z)),
            center_scale=_ones(c_z),
            center_offset=_zeros(c_z),
            w_output=_randn((c_z, c_z)),
            w_gating=_randn((c_z, c_z)),
        )

    def _triattn() -> TriangleAttentionWeights:
        hd = triattn_heads * triattn_dim
        return TriangleAttentionWeights(
            norm_scale=_ones(c_z),
            norm_offset=_zeros(c_z),
            pair_bias=_randn((c_z, triattn_heads)),
            q=_randn((c_z, hd)),
            k=_randn((c_z, hd)),
            v=_randn((c_z, hd)),
            gate=_randn((c_z, hd)),
            output=_randn((hd, c_z)),
            num_heads=triattn_heads,
        )

    def _trans(c: int) -> TransitionWeights:
        return TransitionWeights(
            norm_scale=_ones(c),
            norm_offset=_zeros(c),
            glu=_randn((c, 2, 4 * c)),
            output=_randn((4 * c, c)),
        )

    hd_s = single_heads * single_dim
    blk_cpu = PairformerBlockWeights(
        pair=PairUpdateWeights(
            triangle_multiplication_outgoing=_trimul(),
            triangle_multiplication_incoming=_trimul(),
            triangle_attention_starting=_triattn(),
            triangle_attention_ending=_triattn(),
            pair_transition=_trans(c_z),
        ),
        single_pair_logits=PairLogitsWeights(
            norm_scale=_ones(c_z),
            norm_offset=_zeros(c_z),
            projection=_randn((c_z, single_heads)),
        ),
        single_attention=PairBiasAttentionWeights(
            norm_scale=_ones(c_s),
            norm_offset=_zeros(c_s),
            q=_randn((c_s, hd_s)),
            q_bias=_randn((hd_s,)),
            k=_randn((c_s, hd_s)),
            v=_randn((c_s, hd_s)),
            gate=_randn((c_s, hd_s)),
            output=_randn((hd_s, c_s)),
            num_heads=single_heads,
        ),
        single_transition=_trans(c_s),
    )
    return _move_dataclass_tensors(blk_cpu, torch.device(device))


def build_synthetic_smoke_case(
    *,
    m_copies: int = 2,
    unit_len: int = 8,
    pad_tokens: int = 0,
    c_z: int = 128,
    c_s: int = 384,
    dtype: torch.dtype = torch.float32,
    seed: int = 101,
    case_name: str = "synthetic_smoke_m2",
) -> PreparedBlockCase:
    """Build a tiny CPU synthetic ``M = 2`` case for unit tests ONLY (tagged ``synthetic_smoke``)."""
    n_valid = m_copies * unit_len
    n_pad = n_valid + pad_tokens
    asym = torch.zeros(n_pad, dtype=torch.long)
    ent = torch.zeros(n_pad, dtype=torch.long)
    sym = torch.zeros(n_pad, dtype=torch.long)
    seq_mask_bool = torch.zeros(n_pad, dtype=torch.bool)
    seq_mask_bool[:n_valid] = True
    for u in range(m_copies):
        s0, s1 = u * unit_len, (u + 1) * unit_len
        asym[s0:s1] = u + 1
        ent[s0:s1] = 1
        sym[s0:s1] = u + 1

    layout = detect_block_table(asym, ent, sym, valid_mask=seq_mask_bool, device="cpu", use_cyclic_relsym=True)
    gen = torch.Generator(device="cpu").manual_seed(seed)
    z_table = (torch.randn((m_copies, unit_len, unit_len, c_z), generator=gen, dtype=torch.float32) * 0.5).to(dtype)
    s_unit = (torch.randn((unit_len, c_s), generator=gen, dtype=torch.float32) * 0.5).to(dtype)
    s_dense = expand_unit_to_1d(s_unit, layout, dtype=dtype).contiguous()
    seq_mask = seq_mask_bool.to(dtype=dtype).contiguous()
    pair_mask = (seq_mask_bool[:, None] & seq_mask_bool[None, :]).to(dtype=dtype).contiguous()

    return PreparedBlockCase(
        case_name=case_name,
        input_source="synthetic_smoke",
        layout=layout,
        z_table_init_cpu=z_table.contiguous(),
        s_unit_init_cpu=s_unit.contiguous(),
        s_dense_init_cpu=s_dense,
        pair_mask_cpu=pair_mask,
        seq_mask_cpu=seq_mask,
        target_feat_copy_rmse=0.0,
        pair_channels=c_z,
        single_channels=c_s,
    )


@torch.no_grad()
def build_real_af3_case(
    params_cpu: OfficialParams,
    config: OfficialAF3Config,
    batch_path: Path,
    *,
    case_name: str,
    device: torch.device,
    dtype: torch.dtype,
    band_rows: int,
) -> PreparedBlockCase:
    """Build real ``Z_0`` and ``s_0`` from a prepared AF3 batch via ``InputEmbedder`` + ``cyclic_relpos``.

    Computes ``z_table_init [M, L, L, 128]`` in bounded row bands directly into CPU memory so GPU
    memory never materializes dense ``[N, N, 128]`` during setup (OOM-safe for ``16k_8wht``), and
    releases all temporary GPU weights/activations before returning.
    """
    params_dev: OfficialParams | None = None
    batch: dict[str, torch.Tensor] | None = None
    try:
        batch, _tokens, _src = e2e_driver._load_batch_from_path("af3", batch_path, device)
        seq_mask_bool = batch["seq_mask"].to(torch.bool)
        n_pad = int(seq_mask_bool.shape[0])

        layout = detect_block_table(
            batch["asym_id"],
            batch["entity_id"],
            batch["sym_id"],
            valid_mask=seq_mask_bool,
            n_pad=n_pad,
            device="cpu",
            use_cyclic_relsym=True,
        )
        if not layout.is_virtual:
            raise ValueError(
                f"case {case_name!r} is not multi-copy symmetric (mode={layout.mode!r}, m={layout.m}, "
                f"entity_copy_counts={layout.entity_copy_counts})"
            )

        params_dev = params_cpu.to(device=device)
        precision = PrecisionPolicy("official") if dtype == torch.bfloat16 else PrecisionPolicy("fp32")
        num_real_atoms = int(batch["pred_dense_atom_mask"].to(torch.bool).sum().item())
        eff_atom_layout = (
            af3_features.ATOM_LAYOUTS[1]
            if num_real_atoms >= af3_features.MIN_PACKED_ATOMS
            else af3_features.ATOM_LAYOUTS[0]
        )
        model_tmp = AF3Model(params_dev, config, precision, atom_layout=eff_atom_layout)
        gathers = model_tmp.atom_gathers(batch)
        target_feat = model_tmp.create_target_feat(batch, gathers=gathers).to(dtype=dtype)
        del gathers, model_tmp

        tf_copy_rmse = float(copy_consistency_rmse(target_feat, layout))
        target_feat_unit = project_1d_to_unit(target_feat, layout)  # [L, 447]
        del target_feat

        evo_scope = ParamScope(params_dev, MODEL_SCOPE).child("evoformer")
        pair_channel = int(evo_scope.get("left_single", "weights").shape[-1])
        seq_channel = int(config.seq_channel)
        m, unit_len = layout.m, layout.unit_len

        left_s = linear(target_feat_unit, evo_scope.get("left_single", "weights"))[:, None]
        right_s = linear(target_feat_unit, evo_scope.get("right_single", "weights"))[None]
        seq_pair_unit = (left_s + right_s).contiguous()
        del left_s, right_s

        w_prev = evo_scope.get("prev_embedding", "weights")
        w_rel = evo_scope.get("~_relative_encoding/position_activations", "weights")
        w_bond = evo_scope.get("bond_embedding", "weights")
        contact_entries = af3_vf._extract_af3_contact_entries(batch, layout)

        z_table_init_cpu = torch.empty((m, unit_len, unit_len, pair_channel), device="cpu", dtype=dtype)
        step = max(1, min(unit_len, int(band_rows)))
        for r0, r1 in band_bounds(unit_len, step):
            rb = r1 - r0
            z_slab = seq_pair_unit[r0:r1].unsqueeze(0).expand(m, rb, unit_len, pair_channel).clone()
            zeros_prev = torch.zeros((m, rb, unit_len, pair_channel), device=device, dtype=dtype)
            prev_ln = af3_evo._ln(evo_scope, "prev_embedding_layer_norm", zeros_prev)
            del zeros_prev
            z_slab.add_(linear(prev_ln, w_prev))
            del prev_ln
            for h in range(m):
                rel_h = af3_vf._af3_relative_encoding_trunk_band(
                    batch,
                    layout,
                    h,
                    r0,
                    r1,
                    max_relative_idx=config.max_relative_idx,
                    max_relative_chain=config.max_relative_chain,
                    use_cyclic_relsym=True,
                ).to(dtype=dtype)
                z_slab[h].add_(linear(rel_h, w_rel))
                del rel_h
                c_h = af3_vf._af3_contact_band(
                    contact_entries, h, r0, r1, unit_len, device=device, dtype=dtype,
                )
                z_slab[h].add_(linear(c_h, w_bond))
                del c_h
            z_table_init_cpu[:, r0:r1].copy_(z_slab.cpu())
            del z_slab

        zeros_s = torch.zeros((unit_len, seq_channel), device=device, dtype=torch.float32)
        s_unit_init_cpu = af3_evo.embed_single(evo_scope, target_feat_unit, zeros_s).to(dtype=dtype).cpu().contiguous()
        del zeros_s, seq_pair_unit, target_feat_unit

        s_dense_init_cpu = expand_unit_to_1d(s_unit_init_cpu, layout, dtype=dtype).contiguous()
        seq_mask_bool_cpu = seq_mask_bool.detach().cpu()
        seq_mask_cpu = seq_mask_bool_cpu.to(dtype=dtype).contiguous()
        pair_mask_cpu = (seq_mask_bool_cpu[:, None] & seq_mask_bool_cpu[None, :]).to(dtype=dtype).contiguous()

        return PreparedBlockCase(
            case_name=case_name,
            input_source="real_prepared_batch",
            layout=layout,
            z_table_init_cpu=z_table_init_cpu,
            s_unit_init_cpu=s_unit_init_cpu,
            s_dense_init_cpu=s_dense_init_cpu,
            pair_mask_cpu=pair_mask_cpu,
            seq_mask_cpu=seq_mask_cpu,
            target_feat_copy_rmse=tf_copy_rmse,
            pair_channels=pair_channel,
            single_channels=seq_channel,
        )
    finally:
        del params_dev, batch
        _clear_cuda(device)


# ------------------------------------------------------------------ Arm Execution & Sublayer Breakdown


@torch.no_grad()
def _run_dense_block(
    blk_w: PairformerBlockWeights,
    z_work: torch.Tensor,
    pair_mask: torch.Tensor,
    s_work: torch.Tensor,
    seq_mask: torch.Tensor,
    policy: FastPolicy,
) -> tuple[torch.Tensor, torch.Tensor]:
    return trunk_gpu.pairformer_iteration(
        blk_w,
        z_work,
        pair_mask,
        s_work,
        seq_mask,
        policy=policy,
        conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
        inplace=True,
    )


@torch.no_grad()
def _run_dedup_block(
    blk_w: PairformerBlockWeights,
    pair_tbl: VirtualPairTable,
    s_work: torch.Tensor,
    *,
    plan: VirtualFoldPlan,
    policy: FastPolicy,
) -> tuple[VirtualPairTable, torch.Tensor]:
    pair_out, s_out = trunk_virtual.virtual_pairformer_stack(
        [blk_w],
        pair_tbl,
        s_work,
        plan=plan,
        policy=policy,
        conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
        inplace=True,
    )
    assert s_out is not None
    return pair_out, s_out


@torch.no_grad()
def _measure_dense_sublayers(
    blk_w: PairformerBlockWeights,
    case: PreparedBlockCase,
    z_dense_init_cpu: torch.Tensor,
    *,
    policy: FastPolicy,
    device: torch.device,
) -> dict[str, float]:
    """1 clean synchronized sublayer breakdown pass for ``dense_gpu``."""
    conv = af3_fast_trunk.AF3_TRUNK_CONVENTIONS
    z_work = _copy_to_device(z_dense_init_cpu, device)
    s_work = _copy_to_device(case.s_dense_init_cpu, device)
    pm = case.pair_mask_cpu.to(device=device, non_blocking=False)
    sm = case.seq_mask_cpu.to(device=device, non_blocking=False)
    try:
        t_tm_out = _time_call_ms(
            lambda: trunk_gpu.triangle_multiplication(
                blk_w.pair.triangle_multiplication_outgoing, z_work, pm,
                outgoing=True, policy=policy, conventions=conv,
            ),
            device,
        )
        t_tm_in = _time_call_ms(
            lambda: trunk_gpu.triangle_multiplication(
                blk_w.pair.triangle_multiplication_incoming, z_work, pm,
                outgoing=False, policy=policy, conventions=conv,
            ),
            device,
        )
        t_ta_start = _time_call_ms(
            lambda: trunk_gpu.triangle_attention(
                blk_w.pair.triangle_attention_starting, z_work, pm,
                transpose=False, policy=policy, conventions=conv,
            ),
            device,
        )
        t_ta_end = _time_call_ms(
            lambda: trunk_gpu.triangle_attention(
                blk_w.pair.triangle_attention_ending, z_work, pm,
                transpose=True, policy=policy, conventions=conv,
            ),
            device,
        )
        t_pair_tr = _time_call_ms(
            lambda: trunk_gpu.transition(blk_w.pair.pair_transition, z_work, policy, conv),
            device,
        )

        def _single_step() -> None:
            logits = trunk_gpu._single_pair_logits(blk_w, z_work, policy, conv)
            trunk_gpu.single_attention(blk_w.single_attention, s_work, sm, logits, policy, conv)
            del logits
            trunk_gpu.transition(blk_w.single_transition, s_work, policy, conv)

        t_single = _time_call_ms(_single_step, device)
    finally:
        z_work = s_work = pm = sm = None  # type: ignore[assignment]
        _clear_cuda(device)

    pair_ms = t_tm_out + t_tm_in + t_ta_start + t_ta_end + t_pair_tr
    total_ms = pair_ms + t_single
    return {
        "trimul_out_ms": round(t_tm_out, 4),
        "trimul_in_ms": round(t_tm_in, 4),
        "triattn_start_ms": round(t_ta_start, 4),
        "triattn_end_ms": round(t_ta_end, 4),
        "pair_transition_ms": round(t_pair_tr, 4),
        "pair_updates_ms": round(pair_ms, 4),
        "single_ms": round(t_single, 4),
        "total_sublayers_ms": round(total_ms, 4),
        "pair_share_pct": round(100.0 * pair_ms / total_ms, 3),
    }


@torch.no_grad()
def _measure_dedup_gpu_sublayers(
    blk_w: PairformerBlockWeights,
    case: PreparedBlockCase,
    *,
    plan_gpu: VirtualFoldPlan,
    policy: FastPolicy,
    device: torch.device,
) -> dict[str, float]:
    """1 clean synchronized sublayer breakdown pass for ``dedup_gpu``."""
    conv = af3_fast_trunk.AF3_TRUNK_CONVENTIONS
    fv_tm = conv.triangle_multiplication_fast_variance
    row0_cute = trunk_virtual._row0_cute_fp16(policy, conv)
    m, unit_len, c = case.layout.m, case.layout.unit_len, case.pair_channels

    z_work = _copy_to_device(case.z_table_init_cpu, device)
    s_work = _copy_to_device(case.s_unit_init_cpu, device)
    try:
        t_tm_out = _time_call_ms(
            lambda: virtual_pair.ring_window_trimul(
                blk_w.pair.triangle_multiplication_outgoing, z_work,
                outgoing=True, fast_variance=fv_tm, backend=policy.backend,
                channel_chunk=plan_gpu.ring_channel_chunk, low_memory=False,
            ),
            device,
        )
        t_tm_in = _time_call_ms(
            lambda: virtual_pair.ring_window_trimul(
                blk_w.pair.triangle_multiplication_incoming, z_work,
                outgoing=False, fast_variance=fv_tm, backend=policy.backend,
                channel_chunk=plan_gpu.ring_channel_chunk, low_memory=False,
            ),
            device,
        )
        t_ta_start = _time_call_ms(
            lambda: virtual_pair.row0_triattn(
                blk_w.pair.triangle_attention_starting, z_work,
                transpose=False, band_rows=policy.band_rows, backend=policy.backend,
                cute_fp16=row0_cute, **conv.triangle_attention(),
            ),
            device,
        )
        t_ta_end = _time_call_ms(
            lambda: virtual_pair.row0_triattn(
                blk_w.pair.triangle_attention_ending, z_work,
                transpose=True, band_rows=policy.band_rows, backend=policy.backend,
                cute_fp16=row0_cute, **conv.triangle_attention(),
            ),
            device,
        )
        t_pair_tr = _time_call_ms(
            lambda: trunk_gpu.transition(
                blk_w.pair.pair_transition, z_work.reshape(m * unit_len, unit_len, c), policy, conv,
            ),
            device,
        )

        def _single_step() -> None:
            virtual_pair.lse_single_attention(
                blk_w.single_pair_logits, blk_w.single_attention, z_work, s_work,
                backend=policy.backend,
                logits_fast_variance=conv.single_logits_fast_variance,
                attention_fast_variance=conv.single_attention_fast_variance,
                mask_mode=conv.single_attention_mask_mode,
                seq_mask=None,
            )
            trunk_gpu.transition(blk_w.single_transition, s_work, policy, conv)

        t_single = _time_call_ms(_single_step, device)
    finally:
        z_work = s_work = None  # type: ignore[assignment]
        _clear_cuda(device)

    pair_ms = t_tm_out + t_tm_in + t_ta_start + t_ta_end + t_pair_tr
    total_ms = pair_ms + t_single
    return {
        "trimul_out_ms": round(t_tm_out, 4),
        "trimul_in_ms": round(t_tm_in, 4),
        "triattn_start_ms": round(t_ta_start, 4),
        "triattn_end_ms": round(t_ta_end, 4),
        "pair_transition_ms": round(t_pair_tr, 4),
        "pair_updates_ms": round(pair_ms, 4),
        "single_ms": round(t_single, 4),
        "total_sublayers_ms": round(total_ms, 4),
        "pair_share_pct": round(100.0 * pair_ms / total_ms, 3),
    }


@torch.no_grad()
def _measure_dedup_ooc_sublayers(
    blk_w: PairformerBlockWeights,
    case: PreparedBlockCase,
    layout_dev: BlockTableLayout,
    host_tbl: HostOrbitTable,
    *,
    plan_ooc: VirtualFoldPlan,
    policy: FastPolicy,
    device: torch.device,
) -> dict[str, Any]:
    """1 clean synchronized sublayer breakdown pass for ``dedup_ooc``."""
    conv = af3_fast_trunk.AF3_TRUNK_CONVENTIONS
    fv_tm = conv.triangle_multiplication_fast_variance
    row0_cute = trunk_virtual._row0_cute_fp16(policy, conv)
    m, unit_len, c = case.layout.m, case.layout.unit_len, case.pair_channels

    host_tbl.copy_from_tensor(case.z_table_init_cpu)
    pair_ooc = VirtualPairTable(host_tbl, layout_dev, device=device)
    s_work = _copy_to_device(case.s_unit_init_cpu, device)
    stage_block = trunk_virtual._can_stage_block_in_vram(pair_ooc, plan_ooc, policy, None)

    if stage_block:
        stage_chunk = max(1, min(c, trunk_virtual._ooc_params(pair_ooc, plan_ooc, None)[0]))
        z_stage_holder: list[torch.Tensor] = []
        try:
            t_h2d = _time_call_ms(
                lambda: z_stage_holder.append(pair_ooc.to_tensor(device=device, dtype=policy.dtype).contiguous()),
                device,
            )
            z_stage = z_stage_holder[0]
            t_tm_out = _time_call_ms(
                lambda: virtual_pair.ring_window_trimul(
                    blk_w.pair.triangle_multiplication_outgoing, z_stage,
                    outgoing=True, fast_variance=fv_tm, backend=policy.backend,
                    channel_chunk=stage_chunk, low_memory=True,
                ),
                device,
            )
            t_tm_in = _time_call_ms(
                lambda: virtual_pair.ring_window_trimul(
                    blk_w.pair.triangle_multiplication_incoming, z_stage,
                    outgoing=False, fast_variance=fv_tm, backend=policy.backend,
                    channel_chunk=stage_chunk, low_memory=True,
                ),
                device,
            )
            t_ta_start = _time_call_ms(
                lambda: virtual_pair.row0_triattn(
                    blk_w.pair.triangle_attention_starting, z_stage,
                    transpose=False, band_rows=policy.band_rows, backend=policy.backend,
                    cute_fp16=row0_cute, **conv.triangle_attention(),
                ),
                device,
            )
            t_ta_end = _time_call_ms(
                lambda: virtual_pair.row0_triattn(
                    blk_w.pair.triangle_attention_ending, z_stage,
                    transpose=True, band_rows=policy.band_rows, backend=policy.backend,
                    cute_fp16=row0_cute, **conv.triangle_attention(),
                ),
                device,
            )
            t_pair_tr = _time_call_ms(
                lambda: trunk_gpu.transition(
                    blk_w.pair.pair_transition, z_stage.reshape(m * unit_len, unit_len, c), policy, conv,
                ),
                device,
            )

            def _single_staged() -> None:
                virtual_pair.lse_single_attention(
                    blk_w.single_pair_logits, blk_w.single_attention, z_stage, s_work,
                    backend=policy.backend,
                    logits_fast_variance=conv.single_logits_fast_variance,
                    attention_fast_variance=conv.single_attention_fast_variance,
                    mask_mode=conv.single_attention_mask_mode,
                    seq_mask=None,
                )

            t_s_attn = _time_call_ms(_single_staged, device)
            t_d2h = _time_call_ms(lambda: host_tbl.copy_from_tensor(z_stage), device)
            t_s_tr = _time_call_ms(
                lambda: trunk_gpu.transition(blk_w.single_transition, s_work, policy, conv),
                device,
            )
        finally:
            z_stage_holder.clear()
            z_stage = None  # type: ignore[assignment]
            pair_ooc = None  # type: ignore[assignment]
            s_work = None  # type: ignore[assignment]
            _clear_cuda(device)

        pair_ms = t_h2d + t_tm_out + t_tm_in + t_ta_start + t_ta_end + t_pair_tr + t_d2h
        single_ms = t_s_attn + t_s_tr
        total_ms = pair_ms + single_ms
        return {
            "ooc_schedule": "block_staged_2u",
            "h2d_stage_ms": round(t_h2d, 4),
            "d2h_writeback_ms": round(t_d2h, 4),
            "trimul_out_ms": round(t_tm_out, 4),
            "trimul_in_ms": round(t_tm_in, 4),
            "triattn_start_ms": round(t_ta_start, 4),
            "triattn_end_ms": round(t_ta_end, 4),
            "pair_transition_ms": round(t_pair_tr, 4),
            "pair_updates_ms": round(pair_ms, 4),
            "single_ms": round(single_ms, 4),
            "total_sublayers_ms": round(total_ms, 4),
            "pair_share_pct": round(100.0 * pair_ms / total_ms, 3),
        }

    # True OOC T_A = 1 streaming schedule (when 2U exceeds 75% VRAM).
    try:
        t_pair = _time_call_ms(
            lambda: trunk_virtual.virtual_pair_updates(
                blk_w.pair, pair_ooc, plan=plan_ooc, policy=policy, conventions=conv,
            ),
            device,
        )

        def _single_ooc() -> None:
            trunk_virtual._lse_single_attention_host(
                blk_w.single_pair_logits, blk_w.single_attention, host_tbl, s_work,
                policy=policy, conventions=conv, seq_mask=None,
            )
            trunk_gpu.transition(blk_w.single_transition, s_work, policy, conv)

        t_single = _time_call_ms(_single_ooc, device)
    finally:
        pair_ooc = None  # type: ignore[assignment]
        s_work = None  # type: ignore[assignment]
        _clear_cuda(device)

    total_ms = t_pair + t_single
    return {
        "ooc_schedule": "streaming_ta1",
        "h2d_stage_ms": None,
        "d2h_writeback_ms": None,
        "trimul_out_ms": None,
        "trimul_in_ms": None,
        "triattn_start_ms": None,
        "triattn_end_ms": None,
        "pair_transition_ms": None,
        "pair_updates_ms": round(t_pair, 4),
        "single_ms": round(t_single, 4),
        "total_sublayers_ms": round(total_ms, 4),
        "pair_share_pct": round(100.0 * t_pair / total_ms, 3),
    }


# ------------------------------------------------------------------ Per-Case A/B Profiler


def _summarize_timings(
    rounds_ms: list[float],
    order_sequence: list[str],
    round_positions: list[int],
) -> dict[str, Any]:
    if not rounds_ms:
        raise ValueError("rounds_ms must be non-empty")
    if any((not math.isfinite(x)) or x <= 0.0 for x in rounds_ms):
        raise RuntimeError(f"all timed rounds must be finite and > 0.0, got {rounds_ms!r}")
    med = float(statistics.median(rounds_ms))
    lo = float(min(rounds_ms))
    hi = float(max(rounds_ms))
    spread_pct = 100.0 * (hi - lo) / med
    drop_first_med = float(statistics.median(rounds_ms[1:])) if len(rounds_ms) >= 2 else med
    drift_pct = 100.0 * abs(med - drop_first_med) / drop_first_med
    return {
        "median_ms": round(med, 4),
        "min_ms": round(lo, 4),
        "max_ms": round(hi, 4),
        "spread_pct": round(spread_pct, 3),
        "drop_first_median_ms": round(drop_first_med, 4),
        "warmup_drift_pct": round(drift_pct, 3),
        "rounds_ms": [round(x, 4) for x in rounds_ms],
        "order_sequence": list(order_sequence),
        "round_positions": list(round_positions),
    }


def _failed_arm_record(
    arm: str,
    *,
    status: str = "failed",
    failure_class: str,
    error: str,
    pair_state_gib: float,
    pair_state_location: str,
    host_table_gib: float = 0.0,
) -> dict[str, Any]:
    return {
        "arm": arm,
        "status": status,
        "failure_class": failure_class,
        "error": error,
        "pair_state_gib": round(pair_state_gib, 6),
        "pair_state_location": pair_state_location,
        "host_table_gib": round(host_table_gib, 6),
        "base_allocated_gib": None,
        "peak_allocated_gib": None,
        "peak_reserved_gib": None,
        "median_ms": None,
        "min_ms": None,
        "max_ms": None,
        "spread_pct": None,
        "drop_first_median_ms": None,
        "warmup_drift_pct": None,
        "rounds_ms": [],
        "order_sequence": [],
        "round_positions": [],
        "sublayers": {},
    }


def _oom_arm_record(
    arm: str,
    *,
    pair_state_gib: float,
    pair_state_location: str,
    error: str,
) -> dict[str, Any]:
    return _failed_arm_record(
        arm,
        status="oom",
        failure_class="oom",
        error=error,
        pair_state_gib=pair_state_gib,
        pair_state_location=pair_state_location,
    )


@torch.no_grad()
def profile_pairformer_block_case(
    blk_w: PairformerBlockWeights,
    case: PreparedBlockCase,
    *,
    policy: FastPolicy,
    device: torch.device,
    warmup: int = 1,
    repeats: int = 5,
    include_dedup_ooc: bool = False,
    atol: float | None = None,
    rtol: float | None = None,
    rel_rmse_tol: float | None = None,
) -> dict[str, Any]:
    """Profile one AF3 Pairformer block across ``dense_gpu``, ``dedup_gpu``, and optional ``dedup_ooc``."""
    if warmup < 0:
        raise ValueError(f"warmup must be >= 0, got {warmup}")
    if repeats < 1:
        raise ValueError(f"repeats must be >= 1, got {repeats}")

    default_atol, default_rtol, default_rel_tol = (
        DEFAULT_TOL_FP32 if policy.dtype == torch.float32 else DEFAULT_TOL_BF16
    )
    eff_atol, eff_rtol, eff_rel_tol = _validate_tolerances(
        default_atol if atol is None else atol,
        default_rtol if rtol is None else rtol,
        default_rel_tol if rel_rmse_tol is None else rel_rmse_tol,
    )

    layout = case.layout
    layout_dev = layout.to(device)
    m, unit_len, n_pad, c_z = layout.m, layout.unit_len, layout.n_pad, case.pair_channels
    elem_bytes = int(torch.empty((), dtype=policy.dtype).element_size())
    dense_pair_state_gib = float(n_pad * n_pad * c_z * elem_bytes) / GIB
    dedup_pair_state_gib = float(m * unit_len * unit_len * c_z * elem_bytes) / GIB

    v_gpu, v_host = detect_device_memory_bytes(device)
    plan_gpu = plan_virtualfold(
        layout,
        v_gpu,
        v_host,
        VirtualFoldConfig(
            backend=policy.backend,
            pair_dtype=policy.dtype,
            channels=c_z,
            band_rows=policy.band_rows,
            trimul_band_rows=policy.trimul_band_rows or 256,
            trunk_mode="gpu",
            force_ooc=False,
        ),
    )
    plan_ooc = (
        plan_virtualfold(
            layout,
            v_gpu,
            v_host,
            VirtualFoldConfig(
                backend=policy.backend,
                pair_dtype=policy.dtype,
                channels=c_z,
                band_rows=policy.band_rows,
                trimul_band_rows=policy.trimul_band_rows or 256,
                force_ooc=True,
            ),
        )
        if include_dedup_ooc
        else None
    )

    host_tbl: HostOrbitTable | None = None
    z_dense_init_cpu: torch.Tensor | None = None
    arms: dict[str, dict[str, Any]] = {}
    equivalence: dict[str, Any] = {
        "dense_vs_dedup_gpu": None,
        "dense_vs_dedup_ooc": None,
        "dedup_gpu_vs_dedup_ooc": None,
    }
    empty_ratios: dict[str, float | None] = {
        "speedup_dense_over_dedup": None,
        "redundant_compute_pct": None,
        "memory_reduction_ratio": None,
        "redundant_memory_pct": None,
        "pair_state_reduction_ratio": None,
        "redundant_pair_state_pct": None,
        "speedup_dense_over_dedup_ooc": None,
        "redundant_compute_pct_ooc": None,
        "memory_reduction_ratio_ooc": None,
        "redundant_memory_pct_ooc": None,
        "ooc_vs_gpu_overhead_ratio": None,
    }

    def _build_case_record(
        *,
        status: str,
        failure_class: str | None,
        round_orders: list[list[str]],
        gpu_tel_before: dict[str, Any],
        gpu_tel_after: dict[str, Any],
        determinism_rec: dict[str, Any],
        paired_ratios: dict[str, float | None],
    ) -> dict[str, Any]:
        return {
            "case": case.case_name,
            "status": status,
            "failure_class": failure_class,
            "input_source": case.input_source,
            "m_copies": int(m),
            "unit_len": int(unit_len),
            "n_valid": int(layout.n_valid),
            "n_pad": int(n_pad),
            "pair_channels": int(c_z),
            "single_channels": int(case.single_channels),
            "entity_copy_counts": {str(k): int(v) for k, v in layout.entity_copy_counts.items()},
            "target_feat_copy_rmse": round(float(case.target_feat_copy_rmse), 8),
            "warmup": int(warmup),
            "repeats": int(repeats),
            "round_orders": round_orders,
            "gpu_telemetry_before": gpu_tel_before,
            "gpu_telemetry_after": gpu_tel_after,
            "determinism": determinism_rec,
            "equivalence": equivalence,
            "arms": arms,
            "paired_ratios": paired_ratios,
        }

    try:
        # -------------------------------------------------- 1. Untimed Determinism Pre-Check (dedup_gpu)
        def _single_dedup_gpu_eval() -> tuple[torch.Tensor, torch.Tensor]:
            z_w: torch.Tensor | None = None
            s_w: torch.Tensor | None = None
            tbl: VirtualPairTable | None = None
            p_out: VirtualPairTable | None = None
            s_out: torch.Tensor | None = None
            try:
                z_w = _copy_to_device(case.z_table_init_cpu, device)
                s_w = _copy_to_device(case.s_unit_init_cpu, device)
                tbl = VirtualPairTable(z_w, layout_dev, device=device)
                p_out, s_out = _run_dedup_block(blk_w, tbl, s_w, plan=plan_gpu, policy=policy)
                _sync_device(device)
                z_cpu = p_out.z_table.detach().cpu().clone()
                s_cpu = s_out.detach().cpu().clone()
                return z_cpu, s_cpu
            finally:
                tbl = p_out = s_out = z_w = s_w = None
                _clear_cuda(device)

        dedup_z_ref, dedup_s_ref = _single_dedup_gpu_eval()
        dedup_z_chk, dedup_s_chk = _single_dedup_gpu_eval()
        det_pair_max_abs = float((dedup_z_ref.float() - dedup_z_chk.float()).abs().max().item())
        det_single_max_abs = float((dedup_s_ref.float() - dedup_s_chk.float()).abs().max().item())
        det_passed = (det_pair_max_abs == 0.0) and (det_single_max_abs == 0.0)
        del dedup_z_chk, dedup_s_chk
        determinism = {
            "arm": "dedup_gpu",
            "calls": 2,
            "passed": det_passed,
            "pair_max_abs": det_pair_max_abs,
            "single_max_abs": det_single_max_abs,
        }

        if not det_passed:
            del dedup_z_ref, dedup_s_ref
            err_msg = (
                f"dedup_gpu determinism check failed: pair_max_abs={det_pair_max_abs:.6g}, "
                f"single_max_abs={det_single_max_abs:.6g}"
            )
            arms["dense_gpu"] = _failed_arm_record(
                "dense_gpu",
                status="skipped",
                failure_class="nondeterministic",
                error=err_msg,
                pair_state_gib=dense_pair_state_gib,
                pair_state_location="gpu",
            )
            arms["dedup_gpu"] = _failed_arm_record(
                "dedup_gpu",
                status="failed",
                failure_class="nondeterministic",
                error=err_msg,
                pair_state_gib=dedup_pair_state_gib,
                pair_state_location="gpu",
            )
            if include_dedup_ooc:
                arms["dedup_ooc"] = _failed_arm_record(
                    "dedup_ooc",
                    status="skipped",
                    failure_class="nondeterministic",
                    error=err_msg,
                    pair_state_gib=dedup_pair_state_gib,
                    pair_state_location="pinned_host",
                )
            tel = query_gpu_telemetry(device)
            return _build_case_record(
                status="failed",
                failure_class="nondeterministic",
                round_orders=[],
                gpu_tel_before=tel,
                gpu_tel_after=tel,
                determinism_rec=determinism,
                paired_ratios=dict(empty_ratios),
            )

        # -------------------------------------------------- 2. Untimed dedup_ooc Equivalence Pre-Check
        ooc_z_ref: torch.Tensor | None = None
        ooc_s_ref: torch.Tensor | None = None
        ooc_fits = False
        if include_dedup_ooc:
            assert plan_ooc is not None
            host_tbl = HostOrbitTable(
                m, unit_len, c_z, policy.dtype, row_band=plan_ooc.ooc_row_band, pin=(device.type == "cuda"),
            )
            ooc_oom_err: str | None = None
            s_w = pair_ooc = s_out = None
            try:
                host_tbl.copy_from_tensor(case.z_table_init_cpu)
                s_w = _copy_to_device(case.s_unit_init_cpu, device)
                pair_ooc = VirtualPairTable(host_tbl, layout_dev, device=device)
                _, s_out = _run_dedup_block(blk_w, pair_ooc, s_w, plan=plan_ooc, policy=policy)
                _sync_device(device)
                ooc_z_ref = host_tbl.to_tensor(device="cpu")
                ooc_s_ref = s_out.detach().cpu().clone()
            except torch.cuda.OutOfMemoryError as exc:
                ooc_oom_err = str(exc)
            finally:
                pair_ooc = s_out = s_w = None
            _clear_cuda(device)

            if ooc_oom_err is not None:
                arms["dedup_ooc"] = _oom_arm_record(
                    "dedup_ooc",
                    pair_state_gib=dedup_pair_state_gib,
                    pair_state_location="pinned_host",
                    error=ooc_oom_err,
                )
                ooc_fits = False
            else:
                assert ooc_z_ref is not None and ooc_s_ref is not None
                equivalence["dedup_gpu_vs_dedup_ooc"] = check_block_equivalence(
                    dedup_z_ref,
                    ooc_z_ref,
                    atol=eff_atol,
                    rtol=eff_rtol,
                    rel_rmse_tol=eff_rel_tol,
                    dense_s_u=dedup_s_ref,
                    dedup_s_u=ooc_s_ref,
                    raise_on_fail=False,
                )
                ooc_fits = True

        # -------------------------------------------------- 3. Untimed dense_gpu Pre-Check + Equivalence
        dense_fits = False
        z_dense_init_cpu = expand_table_to_dense_cpu(case.z_table_init_cpu, layout)
        dense_oom_err: str | None = None
        dense_z_u_cpu: torch.Tensor | None = None
        dense_s_u_cpu: torch.Tensor | None = None
        z_w = s_w = pm = sm = z_out = s_out = None
        try:
            z_w = _copy_to_device(z_dense_init_cpu, device)
            s_w = _copy_to_device(case.s_dense_init_cpu, device)
            pm = case.pair_mask_cpu.to(device=device, non_blocking=False)
            sm = case.seq_mask_cpu.to(device=device, non_blocking=False)
            z_out, s_out = _run_dense_block(blk_w, z_w, pm, s_w, sm, policy)
            _sync_device(device)
            dense_z_u_cpu = extract_unique_rows_from_dense(z_out, layout, device="cpu")
            u0_dev = layout_dev.unit_idx[0]
            dense_s_u_cpu = s_out.index_select(0, u0_dev).detach().cpu().clone()
        except torch.cuda.OutOfMemoryError as exc:
            dense_oom_err = str(exc)
        finally:
            z_w = s_w = pm = sm = z_out = s_out = None
        if dense_oom_err is not None:
            z_dense_init_cpu = None
            dense_z_u_cpu = dense_s_u_cpu = None
        _clear_cuda(device)

        if dense_oom_err is not None:
            arms["dense_gpu"] = _oom_arm_record(
                "dense_gpu",
                pair_state_gib=dense_pair_state_gib,
                pair_state_location="gpu",
                error=dense_oom_err,
            )
            dense_fits = False
        else:
            assert dense_z_u_cpu is not None and dense_s_u_cpu is not None
            equivalence["dense_vs_dedup_gpu"] = check_block_equivalence(
                dense_z_u_cpu,
                dedup_z_ref,
                atol=eff_atol,
                rtol=eff_rtol,
                rel_rmse_tol=eff_rel_tol,
                dense_s_u=dense_s_u_cpu,
                dedup_s_u=dedup_s_ref,
                raise_on_fail=False,
            )
            if ooc_z_ref is not None and ooc_s_ref is not None:
                equivalence["dense_vs_dedup_ooc"] = check_block_equivalence(
                    dense_z_u_cpu,
                    ooc_z_ref,
                    atol=eff_atol,
                    rtol=eff_rtol,
                    rel_rmse_tol=eff_rel_tol,
                    dense_s_u=dense_s_u_cpu,
                    dedup_s_u=ooc_s_ref,
                    raise_on_fail=False,
                )
            dense_z_u_cpu = dense_s_u_cpu = None
            dense_fits = True

        del dedup_z_ref, dedup_s_ref, ooc_z_ref, ooc_s_ref
        gc.collect()

        # Strict equivalence gate: stop before timing and omit speedup ratios if any equivalence check fails.
        eq_gpu_rec = equivalence["dense_vs_dedup_gpu"]
        eq_ooc_dense_rec = equivalence["dense_vs_dedup_ooc"]
        eq_ooc_gpu_rec = equivalence["dedup_gpu_vs_dedup_ooc"]
        dedup_gpu_eq_failed = (eq_gpu_rec is not None) and (not eq_gpu_rec["passed"])
        dedup_ooc_eq_failed = (
            ((eq_ooc_dense_rec is not None) and (not eq_ooc_dense_rec["passed"]))
            or ((eq_ooc_gpu_rec is not None) and (not eq_ooc_gpu_rec["passed"]))
        )
        if dedup_gpu_eq_failed or dedup_ooc_eq_failed:
            def _fmt_eq_err(label: str, rec: Mapping[str, Any] | None) -> str:
                if rec is None:
                    return f"{label} equivalence check failed"
                return (
                    f"{label} equivalence check failed: pair(max_abs={rec['max_abs']:.6g}, "
                    f"ref_max_abs={rec['ref_max_abs']:.6g}, max_scaled_err={rec['max_scaled_err']:.6g}, "
                    f"rel_rmse={rec['rel_rmse']:.6g}), single(max_abs={rec['single_max_abs']}, "
                    f"max_scaled_err={rec['single_max_scaled_err']}, rel_rmse={rec['single_rel_rmse']}), "
                    f"tolerances=(atol={rec['atol']}, rtol={rec['rtol']}, rel_rmse_tol={rec['rel_rmse_tol']})"
                )

            if "dense_gpu" not in arms:
                arms["dense_gpu"] = _failed_arm_record(
                    "dense_gpu",
                    status="skipped",
                    failure_class="equivalence_failed",
                    error="skipped timing because deduplicated equivalence check failed",
                    pair_state_gib=dense_pair_state_gib,
                    pair_state_location="gpu",
                )
            if dedup_gpu_eq_failed:
                arms["dedup_gpu"] = _failed_arm_record(
                    "dedup_gpu",
                    status="failed",
                    failure_class="equivalence_failed",
                    error=_fmt_eq_err("dense_vs_dedup_gpu", eq_gpu_rec),
                    pair_state_gib=dedup_pair_state_gib,
                    pair_state_location="gpu",
                )
            else:
                arms["dedup_gpu"] = _failed_arm_record(
                    "dedup_gpu",
                    status="skipped",
                    failure_class="equivalence_failed",
                    error="skipped timing because dedup_ooc equivalence check failed",
                    pair_state_gib=dedup_pair_state_gib,
                    pair_state_location="gpu",
                )
            if include_dedup_ooc and "dedup_ooc" not in arms:
                host_gib = round(host_tbl.nbytes / GIB, 6) if host_tbl is not None else 0.0
                if dedup_ooc_eq_failed:
                    bad_rec = (
                        eq_ooc_dense_rec
                        if (eq_ooc_dense_rec is not None and not eq_ooc_dense_rec["passed"])
                        else eq_ooc_gpu_rec
                    )
                    bad_lbl = "dense_vs_dedup_ooc" if bad_rec is eq_ooc_dense_rec else "dedup_gpu_vs_dedup_ooc"
                    arms["dedup_ooc"] = _failed_arm_record(
                        "dedup_ooc",
                        status="failed",
                        failure_class="equivalence_failed",
                        error=_fmt_eq_err(bad_lbl, bad_rec),
                        pair_state_gib=dedup_pair_state_gib,
                        pair_state_location="pinned_host",
                        host_table_gib=host_gib,
                    )
                else:
                    arms["dedup_ooc"] = _failed_arm_record(
                        "dedup_ooc",
                        status="skipped",
                        failure_class="equivalence_failed",
                        error="skipped timing because dedup_gpu equivalence check failed",
                        pair_state_gib=dedup_pair_state_gib,
                        pair_state_location="pinned_host",
                        host_table_gib=host_gib,
                    )
            tel = query_gpu_telemetry(device)
            return _build_case_record(
                status="failed",
                failure_class="equivalence_failed",
                round_orders=[],
                gpu_tel_before=tel,
                gpu_tel_after=tel,
                determinism_rec=determinism,
                paired_ratios=dict(empty_ratios),
            )

        # -------------------------------------------------- 4. Isolated Peak Memory Measurement Per Arm
        mem_stats: dict[str, dict[str, Any]] = {}

        if dense_fits:
            assert z_dense_init_cpu is not None
            _clear_cuda(device)
            _reset_peaks(device)
            base_gib = round(torch.cuda.memory_allocated(device) / GIB, 6) if device.type == "cuda" else None
            dense_mem_oom_err: str | None = None
            peak_alloc: float | None = None
            peak_res: float | None = None
            z_w = s_w = pm = sm = None
            try:
                z_w = _copy_to_device(z_dense_init_cpu, device)
                s_w = _copy_to_device(case.s_dense_init_cpu, device)
                pm = case.pair_mask_cpu.to(device=device, non_blocking=False)
                sm = case.seq_mask_cpu.to(device=device, non_blocking=False)
                _run_dense_block(blk_w, z_w, pm, s_w, sm, policy)
                peak_alloc, peak_res = _read_peaks_gib(device)
            except torch.cuda.OutOfMemoryError as exc:
                dense_mem_oom_err = str(exc)
            finally:
                z_w = s_w = pm = sm = None
            if dense_mem_oom_err is not None:
                z_dense_init_cpu = None
            _clear_cuda(device)

            if dense_mem_oom_err is not None:
                arms["dense_gpu"] = _oom_arm_record(
                    "dense_gpu",
                    pair_state_gib=dense_pair_state_gib,
                    pair_state_location="gpu",
                    error=dense_mem_oom_err,
                )
                dense_fits = False
            else:
                mem_stats["dense_gpu"] = {
                    "pair_state_gib": round(dense_pair_state_gib, 6),
                    "pair_state_location": "gpu",
                    "host_table_gib": 0.0,
                    "base_allocated_gib": base_gib,
                    "peak_allocated_gib": peak_alloc,
                    "peak_reserved_gib": peak_res,
                }

        # dedup_gpu isolated peak memory
        _clear_cuda(device)
        _reset_peaks(device)
        base_gib = round(torch.cuda.memory_allocated(device) / GIB, 6) if device.type == "cuda" else None
        z_w = s_w = tbl = None
        try:
            z_w = _copy_to_device(case.z_table_init_cpu, device)
            s_w = _copy_to_device(case.s_unit_init_cpu, device)
            tbl = VirtualPairTable(z_w, layout_dev, device=device)
            _run_dedup_block(blk_w, tbl, s_w, plan=plan_gpu, policy=policy)
            peak_alloc, peak_res = _read_peaks_gib(device)
        finally:
            tbl = z_w = s_w = None
            _clear_cuda(device)
        mem_stats["dedup_gpu"] = {
            "pair_state_gib": round(dedup_pair_state_gib, 6),
            "pair_state_location": "gpu",
            "host_table_gib": 0.0,
            "base_allocated_gib": base_gib,
            "peak_allocated_gib": peak_alloc,
            "peak_reserved_gib": peak_res,
        }

        # dedup_ooc isolated peak memory
        if ooc_fits and host_tbl is not None and plan_ooc is not None:
            host_tbl.copy_from_tensor(case.z_table_init_cpu)
            _clear_cuda(device)
            _reset_peaks(device)
            base_gib = round(torch.cuda.memory_allocated(device) / GIB, 6) if device.type == "cuda" else None
            s_w = pair_ooc = None
            try:
                s_w = _copy_to_device(case.s_unit_init_cpu, device)
                pair_ooc = VirtualPairTable(host_tbl, layout_dev, device=device)
                _run_dedup_block(blk_w, pair_ooc, s_w, plan=plan_ooc, policy=policy)
                peak_alloc, peak_res = _read_peaks_gib(device)
            finally:
                pair_ooc = s_w = None
                _clear_cuda(device)
            mem_stats["dedup_ooc"] = {
                "pair_state_gib": round(dedup_pair_state_gib, 6),
                "pair_state_location": "pinned_host",
                "host_table_gib": round(host_tbl.nbytes / GIB, 6),
                "base_allocated_gib": base_gib,
                "peak_allocated_gib": peak_alloc,
                "peak_reserved_gib": peak_res,
            }

        # -------------------------------------------------- 5. Warm-Up in BOTH Orders + Alternating Timed Rounds
        base_order: list[str] = []
        if dense_fits:
            base_order.append("dense_gpu")
        base_order.append("dedup_gpu")
        if ooc_fits:
            base_order.append("dedup_ooc")
        reverse_order = list(reversed(base_order))

        def _exec_one_arm(arm: str, *, timed: bool) -> float | None:
            if arm == "dense_gpu":
                assert z_dense_init_cpu is not None
                z_w_d = s_w_d = pm_d = sm_d = None
                try:
                    z_w_d = _copy_to_device(z_dense_init_cpu, device)
                    s_w_d = _copy_to_device(case.s_dense_init_cpu, device)
                    pm_d = case.pair_mask_cpu.to(device=device, non_blocking=False)
                    sm_d = case.seq_mask_cpu.to(device=device, non_blocking=False)
                    if timed:
                        return _time_call_ms(lambda: _run_dense_block(blk_w, z_w_d, pm_d, s_w_d, sm_d, policy), device)
                    _run_dense_block(blk_w, z_w_d, pm_d, s_w_d, sm_d, policy)
                    _sync_device(device)
                    return None
                finally:
                    z_w_d = s_w_d = pm_d = sm_d = None  # type: ignore[assignment]
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
            if arm == "dedup_gpu":
                z_w_g = s_w_g = tbl_g = None
                try:
                    z_w_g = _copy_to_device(case.z_table_init_cpu, device)
                    s_w_g = _copy_to_device(case.s_unit_init_cpu, device)
                    tbl_g = VirtualPairTable(z_w_g, layout_dev, device=device)
                    if timed:
                        return _time_call_ms(
                            lambda: _run_dedup_block(blk_w, tbl_g, s_w_g, plan=plan_gpu, policy=policy),
                            device,
                        )
                    _run_dedup_block(blk_w, tbl_g, s_w_g, plan=plan_gpu, policy=policy)
                    _sync_device(device)
                    return None
                finally:
                    tbl_g = z_w_g = s_w_g = None  # type: ignore[assignment]
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
            if arm == "dedup_ooc":
                assert host_tbl is not None and plan_ooc is not None
                s_w_o = tbl_o = None
                try:
                    host_tbl.copy_from_tensor(case.z_table_init_cpu)
                    s_w_o = _copy_to_device(case.s_unit_init_cpu, device)
                    tbl_o = VirtualPairTable(host_tbl, layout_dev, device=device)
                    if timed:
                        return _time_call_ms(
                            lambda: _run_dedup_block(blk_w, tbl_o, s_w_o, plan=plan_ooc, policy=policy),
                            device,
                        )
                    _run_dedup_block(blk_w, tbl_o, s_w_o, plan=plan_ooc, policy=policy)
                    _sync_device(device)
                    return None
                finally:
                    tbl_o = s_w_o = None  # type: ignore[assignment]
                    if device.type == "cuda":
                        torch.cuda.synchronize(device)
            raise ValueError(f"unknown arm {arm!r}")

        # Per-case warm-up in BOTH orders (forward and reverse).
        for _ in range(warmup):
            for arm in base_order:
                _exec_one_arm(arm, timed=False)
            for arm in reverse_order:
                _exec_one_arm(arm, timed=False)

        gpu_tel_before = query_gpu_telemetry(device)

        rounds_by_arm: dict[str, list[float]] = {arm: [] for arm in base_order}
        orders_by_arm: dict[str, list[str]] = {arm: [] for arm in base_order}
        positions_by_arm: dict[str, list[int]] = {arm: [] for arm in base_order}
        round_orders: list[list[str]] = []

        for r in range(repeats):
            order = base_order if (r % 2 == 0) else reverse_order
            round_orders.append(list(order))
            order_label = "->".join(order)
            for pos, arm in enumerate(order):
                elapsed_ms = _exec_one_arm(arm, timed=True)
                assert elapsed_ms is not None
                rounds_by_arm[arm].append(elapsed_ms)
                orders_by_arm[arm].append(order_label)
                positions_by_arm[arm].append(pos)

        gpu_tel_after = query_gpu_telemetry(device)

        # -------------------------------------------------- 6. 1-Pass Synchronized Sublayer Breakdown
        sublayers_by_arm: dict[str, dict[str, Any]] = {}
        if dense_fits and z_dense_init_cpu is not None:
            sublayers_by_arm["dense_gpu"] = _measure_dense_sublayers(
                blk_w, case, z_dense_init_cpu, policy=policy, device=device,
            )
        sublayers_by_arm["dedup_gpu"] = _measure_dedup_gpu_sublayers(
            blk_w, case, plan_gpu=plan_gpu, policy=policy, device=device,
        )
        if ooc_fits and host_tbl is not None and plan_ooc is not None:
            sublayers_by_arm["dedup_ooc"] = _measure_dedup_ooc_sublayers(
                blk_w, case, layout_dev, host_tbl, plan_ooc=plan_ooc, policy=policy, device=device,
            )

        for arm in base_order:
            timing_summary = _summarize_timings(rounds_by_arm[arm], orders_by_arm[arm], positions_by_arm[arm])
            arms[arm] = {
                "arm": arm,
                "status": "ok",
                "failure_class": None,
                "error": None,
                **mem_stats[arm],
                **timing_summary,
                "sublayers": sublayers_by_arm.get(arm, {}),
            }

        # -------------------------------------------------- 7. Paired Ratios
        paired_ratios = dict(empty_ratios)
        paired_ratios["pair_state_reduction_ratio"] = round(dense_pair_state_gib / dedup_pair_state_gib, 4)
        paired_ratios["redundant_pair_state_pct"] = round(
            100.0 * (1.0 - dedup_pair_state_gib / dense_pair_state_gib), 3,
        )
        if "dense_gpu" in arms and arms["dense_gpu"]["status"] == "ok" and "dedup_gpu" in arms:
            d_ms = float(arms["dense_gpu"]["median_ms"])
            v_ms = float(arms["dedup_gpu"]["median_ms"])
            paired_ratios["speedup_dense_over_dedup"] = round(d_ms / v_ms, 4)
            paired_ratios["redundant_compute_pct"] = round(100.0 * (1.0 - v_ms / d_ms), 3)
            d_mem = arms["dense_gpu"]["peak_allocated_gib"]
            v_mem = arms["dedup_gpu"]["peak_allocated_gib"]
            if d_mem is not None and v_mem is not None and v_mem > 0.0:
                paired_ratios["memory_reduction_ratio"] = round(d_mem / v_mem, 4)
                paired_ratios["redundant_memory_pct"] = round(100.0 * (1.0 - v_mem / d_mem), 3)

        if "dedup_ooc" in arms and arms["dedup_ooc"]["status"] == "ok":
            o_ms = float(arms["dedup_ooc"]["median_ms"])
            v_ms = float(arms["dedup_gpu"]["median_ms"])
            paired_ratios["ooc_vs_gpu_overhead_ratio"] = round(o_ms / v_ms, 4)
            if "dense_gpu" in arms and arms["dense_gpu"]["status"] == "ok":
                d_ms = float(arms["dense_gpu"]["median_ms"])
                paired_ratios["speedup_dense_over_dedup_ooc"] = round(d_ms / o_ms, 4)
                paired_ratios["redundant_compute_pct_ooc"] = round(100.0 * (1.0 - o_ms / d_ms), 3)
                d_mem = arms["dense_gpu"]["peak_allocated_gib"]
                o_mem = arms["dedup_ooc"]["peak_allocated_gib"]
                if d_mem is not None and o_mem is not None and o_mem > 0.0:
                    paired_ratios["memory_reduction_ratio_ooc"] = round(d_mem / o_mem, 4)
                    paired_ratios["redundant_memory_pct_ooc"] = round(100.0 * (1.0 - o_mem / d_mem), 3)

        return _build_case_record(
            status="ok",
            failure_class=None,
            round_orders=round_orders,
            gpu_tel_before=gpu_tel_before,
            gpu_tel_after=gpu_tel_after,
            determinism_rec=determinism,
            paired_ratios=paired_ratios,
        )
    finally:
        if host_tbl is not None:
            host_tbl.close()
        z_dense_init_cpu = None
        _clear_cuda(device)


# ------------------------------------------------------------------ Row Builder & CLI Driver


def _case_to_csv_rows(
    case_rec: Mapping[str, Any],
    *,
    commit: str,
    gpu_name: str,
    sf_card_bus: str | None,
    allocator: str,
    backend: str,
    dtype_label: str,
    block_index: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    ratios = case_rec["paired_ratios"]
    eq = case_rec["equivalence"]
    tel_b = case_rec["gpu_telemetry_before"]
    tel_a = case_rec["gpu_telemetry_after"]
    det_ok = case_rec["determinism"]["passed"]

    for arm_name in ("dense_gpu", "dedup_gpu", "dedup_ooc"):
        if arm_name not in case_rec["arms"]:
            continue
        arm = case_rec["arms"][arm_name]
        sub = arm.get("sublayers") or {}
        if arm_name == "dedup_gpu":
            eq_rec = eq.get("dense_vs_dedup_gpu")
        elif arm_name == "dedup_ooc":
            eq_rec = eq.get("dense_vs_dedup_ooc") or eq.get("dedup_gpu_vs_dedup_ooc")
        else:
            eq_rec = None

        if arm_name == "dense_gpu":
            speedup = None
            red_compute = None
            mem_ratio = None
            red_mem = None
            state_ratio = None
            red_state = None
            eq_passed: bool | None = None
        elif arm_name == "dedup_ooc":
            speedup = ratios["speedup_dense_over_dedup_ooc"]
            red_compute = ratios["redundant_compute_pct_ooc"]
            mem_ratio = ratios["memory_reduction_ratio_ooc"]
            red_mem = ratios["redundant_memory_pct_ooc"]
            state_ratio = ratios["pair_state_reduction_ratio"]
            red_state = ratios["redundant_pair_state_pct"]
            eq_passed = None if eq_rec is None else bool(eq_rec["passed"])
        else:
            speedup = ratios["speedup_dense_over_dedup"]
            red_compute = ratios["redundant_compute_pct"]
            mem_ratio = ratios["memory_reduction_ratio"]
            red_mem = ratios["redundant_memory_pct"]
            state_ratio = ratios["pair_state_reduction_ratio"]
            red_state = ratios["redundant_pair_state_pct"]
            eq_passed = None if eq_rec is None else bool(eq_rec["passed"])

        rows.append({
            "commit": commit,
            "gpu_name": gpu_name,
            "sf_card_bus": sf_card_bus or "",
            "allocator": allocator,
            "backend": backend,
            "dtype": dtype_label,
            "block_index": block_index,
            "input_source": case_rec["input_source"],
            "case": case_rec["case"],
            "m_copies": case_rec["m_copies"],
            "unit_len": case_rec["unit_len"],
            "n_valid": case_rec["n_valid"],
            "n_pad": case_rec["n_pad"],
            "arm": arm_name,
            "status": arm["status"],
            "failure_class": arm["failure_class"] or "",
            "warmup": case_rec["warmup"],
            "repeats": case_rec["repeats"],
            "median_ms": arm["median_ms"],
            "min_ms": arm["min_ms"],
            "max_ms": arm["max_ms"],
            "spread_pct": arm["spread_pct"],
            "drop_first_median_ms": arm["drop_first_median_ms"],
            "pair_updates_ms": sub.get("pair_updates_ms"),
            "single_ms": sub.get("single_ms"),
            "pair_share_pct": sub.get("pair_share_pct"),
            "trimul_out_ms": sub.get("trimul_out_ms"),
            "trimul_in_ms": sub.get("trimul_in_ms"),
            "triattn_start_ms": sub.get("triattn_start_ms"),
            "triattn_end_ms": sub.get("triattn_end_ms"),
            "pair_transition_ms": sub.get("pair_transition_ms"),
            "pair_state_gib": arm["pair_state_gib"],
            "peak_allocated_gib": arm["peak_allocated_gib"],
            "peak_reserved_gib": arm["peak_reserved_gib"],
            "host_table_gib": arm["host_table_gib"],
            "speedup_dense_over_dedup": speedup,
            "redundant_compute_pct": red_compute,
            "memory_reduction_ratio": mem_ratio,
            "redundant_memory_pct": red_mem,
            "pair_state_reduction_ratio": state_ratio,
            "redundant_pair_state_pct": red_state,
            "eq_pair_max_abs": None if eq_rec is None else eq_rec["max_abs"],
            "eq_pair_ref_max_abs": None if eq_rec is None else eq_rec["ref_max_abs"],
            "eq_pair_max_scaled_err": None if eq_rec is None else eq_rec["max_scaled_err"],
            "eq_pair_rel_rmse": None if eq_rec is None else eq_rec["rel_rmse"],
            "eq_single_max_abs": None if eq_rec is None else eq_rec["single_max_abs"],
            "eq_single_max_scaled_err": None if eq_rec is None else eq_rec["single_max_scaled_err"],
            "eq_single_rel_rmse": None if eq_rec is None else eq_rec["single_rel_rmse"],
            "eq_passed": eq_passed,
            "det_passed": det_ok,
            "sm_clock_mhz_before": tel_b.get("sm_clock_mhz"),
            "sm_clock_mhz_after": tel_a.get("sm_clock_mhz"),
            "power_w_before": tel_b.get("power_w"),
            "power_w_after": tel_a.get("power_w"),
            "throttle_reasons_before": tel_b.get("throttle_reasons") or "",
            "throttle_reasons_after": tel_a.get("throttle_reasons") or "",
        })
    return rows


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="1-block AF3 Pairformer A/B compute & memory waste profiler (dense_gpu vs dedup_gpu / dedup_ooc).",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--cases",
        default=DEFAULT_CASES,
        help="Comma-separated prepared AF3 case names",
    )
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR, help="Prepared input root")
    p.add_argument("--extra-prepared-dirs", default="", help="Optional extra prepared roots (comma/colon separated)")
    p.add_argument("--weights", type=Path, default=None, help="AF3 weights path (defaults to STREAMFOLD_AF3_WEIGHTS)")
    p.add_argument("--block-index", type=int, default=0, help="Real AF3 Pairformer block index (0..47)")
    p.add_argument("--device", default="cuda", help="Target device ('cuda', 'cuda:0', or 'cpu')")
    p.add_argument("--backend", choices=BACKEND_CHOICES, default="cute", help="Attention and kernel backend")
    p.add_argument("--dtype", choices=DTYPE_CHOICES, default="bf16", help="Pairformer compute dtype")
    p.add_argument("--band-rows", type=int, default=64, help="Triangle-attention row band size")
    p.add_argument("--trimul-band", type=int, default=256, help="Triangle-multiplication band size")
    p.add_argument("--warmup", type=int, default=1, help="Untimed warm-up calls per arm in BOTH orders per case")
    p.add_argument("--repeats", type=int, default=5, help="Alternating A/B timed rounds per case")
    p.add_argument(
        "--large-n-threshold",
        type=int,
        default=12000,
        help="Token threshold at/above which --large-n-repeats is used",
    )
    p.add_argument(
        "--large-n-repeats",
        type=int,
        default=3,
        help="Alternating A/B timed rounds for cases with N >= --large-n-threshold",
    )
    p.add_argument(
        "--atol",
        type=float,
        default=None,
        help="Absolute tolerance floor for scale-aware equivalence check (default: dtype-calibrated)",
    )
    p.add_argument(
        "--rtol",
        type=float,
        default=None,
        help="Relative tolerance for scale-aware equivalence check (default: dtype-calibrated)",
    )
    p.add_argument(
        "--rel-rmse-tol",
        type=float,
        default=None,
        help="Relative RMSE tolerance for equivalence check (default: dtype-calibrated)",
    )
    p.add_argument(
        "--include-dedup-ooc",
        action="store_true",
        help="Also profile HostOrbitTable forced-offload dedup_ooc block",
    )
    p.add_argument(
        "--synthetic-smoke",
        action="store_true",
        help="Run tiny synthetic M=2 smoke case with random weights (unit testing ONLY)",
    )
    p.add_argument("--out-json", type=Path, default=None, help="Output JSON report path")
    p.add_argument("--out-csv", type=Path, default=None, help="Output flat CSV report path")
    return p


def _parse_extra_dirs(spec: str) -> list[Path]:
    if not spec:
        return []
    return [Path(tok.strip()) for tok in spec.replace(",", ":").split(":") if tok.strip()]


def _resolve_case_paths(args: argparse.Namespace) -> list[tuple[str, Path]]:
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    specs = gate79.discover_cases_multi_root(
        args.prepared_dir,
        case_names,
        extra_prepared_dirs=_parse_extra_dirs(args.extra_prepared_dirs),
    )
    resolved: list[tuple[str, Path]] = []
    for spec in specs:
        bpath = spec.batch_for("af3")
        if bpath is None:
            raise FileNotFoundError(f"case {spec.name!r} has no AF3 batch under {spec.case_dir}")
        resolved.append((spec.name, bpath))
    return resolved


def run_benchmark(args: argparse.Namespace) -> dict[str, Any]:
    if not (0 <= int(args.block_index) < 48):
        raise ValueError(f"--block-index must be in [0, 47], got {args.block_index}")

    device = _resolve_device(args.device)
    eff_backend = _resolve_backend(args.backend, device)
    dtype = _parse_dtype(args.dtype)
    dtype_label = str(dtype).removeprefix("torch.")
    triattn_cute = _resolve_sm90_triattn_preset(eff_backend, device, dtype)

    default_atol, default_rtol, default_rel_tol = (
        DEFAULT_TOL_FP32 if dtype == torch.float32 else DEFAULT_TOL_BF16
    )
    eff_atol, eff_rtol, eff_rel_rmse_tol = _validate_tolerances(
        default_atol if args.atol is None else args.atol,
        default_rtol if args.rtol is None else args.rtol,
        default_rel_tol if args.rel_rmse_tol is None else args.rel_rmse_tol,
    )

    policy = FastPolicy(
        backend=eff_backend,
        dtype=dtype,
        band_rows=int(args.band_rows),
        trimul_band_rows=int(args.trimul_band),
        triangle_attention_cute=triattn_cute,
    )

    commit = _git_commit()
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    sf_card_bus = os.environ.get("SF_CARD_BUS", "").strip() or None
    alloc_name = allocator_in_effect()

    if args.synthetic_smoke:
        input_source = "synthetic_smoke"
        blk_w = build_synthetic_smoke_block_weights(dtype=dtype, device=device)
        smoke_case = build_synthetic_smoke_case(dtype=dtype)
        case_items: list[tuple[str, Path | PreparedBlockCase]] = [(smoke_case.case_name, smoke_case)]
        params_cpu = None
        config = OfficialAF3Config()
    else:
        input_source = "real_prepared_batch"
        weights_path = e2e_driver._resolve_weights_path("af3", args.weights, synthetic=False)
        if weights_path is None:
            raise FileNotFoundError("AF3 weights required: pass --weights or set STREAMFOLD_AF3_WEIGHTS")
        params_cpu = load_official_params(weights_path)
        config = OfficialAF3Config()
        blk_w_cpu = af3_fast_trunk.pairformer_block(
            ParamScope(params_cpu, af3_trunk.TRUNK_PAIRFORMER_SCOPE, int(args.block_index)),
            single=True,
        )
        blk_w = _move_dataclass_tensors(blk_w_cpu, device)
        del blk_w_cpu
        case_items = list(_resolve_case_paths(args))

    doc: dict[str, Any] = {
        "benchmark": "virtualfold_pairformer_block_ab",
        "commit": commit,
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "sf_card_bus": sf_card_bus,
        "allocator": alloc_name,
        "device": str(device),
        "backend": eff_backend,
        "triattn_cute_preset": triattn_cute,
        "dtype": dtype_label,
        "block_index": int(args.block_index),
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
        "warmup": int(args.warmup),
        "repeats": int(args.repeats),
        "large_n_threshold": int(args.large_n_threshold),
        "large_n_repeats": int(args.large_n_repeats),
        "atol": eff_atol,
        "rtol": eff_rtol,
        "rel_rmse_tol": eff_rel_rmse_tol,
        "include_dedup_ooc": bool(args.include_dedup_ooc),
        "input_source": input_source,
        "cases_requested": [name for name, _ in case_items],
        "cases": [],
        "rows": [],
    }

    for case_name, src_item in case_items:
        if isinstance(src_item, PreparedBlockCase):
            prepared = src_item
        else:
            assert params_cpu is not None
            prepared = build_real_af3_case(
                params_cpu,
                config,
                src_item,
                case_name=case_name,
                device=device,
                dtype=dtype,
                band_rows=int(args.band_rows),
            )

        eff_repeats = (
            int(args.large_n_repeats)
            if prepared.layout.n_pad >= int(args.large_n_threshold)
            else int(args.repeats)
        )
        print(
            f"[BlockAB] START case={case_name} source={prepared.input_source} "
            f"M={prepared.layout.m} L={prepared.layout.unit_len} N={prepared.layout.n_pad} "
            f"warmup={args.warmup} repeats={eff_repeats} include_ooc={args.include_dedup_ooc}",
            flush=True,
        )
        case_rec = profile_pairformer_block_case(
            blk_w,
            prepared,
            policy=policy,
            device=device,
            warmup=int(args.warmup),
            repeats=eff_repeats,
            include_dedup_ooc=bool(args.include_dedup_ooc),
            atol=eff_atol,
            rtol=eff_rtol,
            rel_rmse_tol=eff_rel_rmse_tol,
        )
        case_rows = _case_to_csv_rows(
            case_rec,
            commit=commit,
            gpu_name=gpu_name,
            sf_card_bus=sf_card_bus,
            allocator=alloc_name,
            backend=eff_backend,
            dtype_label=dtype_label,
            block_index=int(args.block_index),
        )
        doc["cases"].append(case_rec)
        doc["rows"].extend(case_rows)

        d_arm = case_rec["arms"].get("dense_gpu", {})
        v_arm = case_rec["arms"].get("dedup_gpu", {})
        pr = case_rec["paired_ratios"]
        print(
            f"[BlockAB] DONE case={case_name} M={case_rec['m_copies']} N={case_rec['n_pad']} "
            f"dense={d_arm.get('status')}:{d_arm.get('median_ms')}ms/{d_arm.get('peak_allocated_gib')}GiB "
            f"dedup_gpu={v_arm.get('status')}:{v_arm.get('median_ms')}ms/{v_arm.get('peak_allocated_gib')}GiB "
            f"speedup={pr.get('speedup_dense_over_dedup')}x "
            f"waste_compute={pr.get('redundant_compute_pct')}% "
            f"waste_mem={pr.get('redundant_memory_pct')}%",
            flush=True,
        )

        if args.out_json is not None:
            _write_json_atomic(args.out_json, doc)
        if args.out_csv is not None:
            _write_csv_atomic(args.out_csv, doc["rows"])

        del prepared
        _clear_cuda(device)

    doc["status"] = "failed" if any(c.get("status") != "ok" for c in doc["cases"]) else "ok"
    doc["active_pinned_bytes_after"] = active_pinned_bytes()
    if args.out_json is not None:
        _write_json_atomic(args.out_json, doc)
    if args.out_csv is not None:
        _write_csv_atomic(args.out_csv, doc["rows"])
    return doc


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    doc = run_benchmark(args)
    if args.out_json is None and args.out_csv is None:
        view = {k: v for k, v in doc.items() if k != "rows"}
        print(json.dumps(view, indent=2), flush=True)
    return 0 if doc.get("status") == "ok" else 1


if __name__ == "__main__":
    raise SystemExit(main())
