"""Read-only per-layer inter-copy 2D pair symmetry probe for AlphaFold 3.

Measures inter-copy 2D pair redundancy across every layer of all three AF3 inference phases on
symmetric multi-copy assemblies (``M >= 2`` identical composite units ``U_0..U_{M-1}`` of length
``L``, detected via :func:`src.runtime.block_table.detect_block_table`):

  1. **Trunk Pairformer Blocks ``0..47``** (final recycle, after ``--recycles`` recycles).
  2. **Diffusion Conditioning Bias ``L`` Layers ``0..23``** (constant across all ``--steps``
     denoising steps).
  3. **Confidence Pairformer (``conf_init`` after ``DistEmbed(x_0)`` + Blocks ``0..3``)** after
     running diffusion sampling (capturing the ``t = 0`` symmetry-breaking cliff).

Supports ``--mode raw`` (unmodified AF3), ``--mode cyclic_relpos`` (cyclic ``(v - u) mod M``
``rel_sym`` wrapping in ``create_relative_encoding`` only), ``--mode canonical_dedup`` (cyclic
``rel_sym`` wrapping plus inter-copy ``target_feat`` canonicalization via
``expand_unit_to_1d(project_1d_to_unit(target_feat, layout), layout)``), ``--mode both``
(``raw,cyclic_relpos``, default), ``--mode all`` (all three), or any comma-separated list of valid
modes, with safe ``--resume`` merging against an existing ``--out-json``, optional ``--trunk-only``
execution (stopping after Trunk Layer 47), and optional ``--dump-heatmap-npz`` export of the final
Trunk layer's flat/permuted 2D activation maps and exact ``M x M`` cyclic block-RMSE matrix.
Automatically selects dense GPU execution for ``N <= 4096`` and host-streamed execution
(``offload_whole_trunk=True``, ``host_logits=True``) for larger complexes such as ``8k_8vb4``
(``N = 8,256, M = 12``) so ``80 GB`` H100 never OOMs.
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
import contextlib  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Iterator, Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels._cute_common import is_cute_dsl_available  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy  # noqa: E402
from src.models.af3 import diffusion as af3_dm  # noqa: E402
from src.models.af3 import evoformer as af3_evo  # noqa: E402
from src.models.af3 import fast_trunk as af3_fast_trunk  # noqa: E402
from src.models.af3 import features as af3_features  # noqa: E402
from src.models.af3 import trunk as af3_trunk  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.weights import OfficialParams, ParamScope  # noqa: E402
from src.runtime.block_table import (  # noqa: E402
    BlockTableLayout,
    copy_consistency_rmse,
    detect_block_table,
    expand_unit_to_1d,
    project_1d_to_unit,
    wrap_entity_cyclic_rel_sym,
)
from src.runtime.host_grid import HostGrid, active_pinned_bytes  # noqa: E402
from src.runtime.memory import close_pair, restore_pair, working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.runtime.resfold import BandStream  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks import host as trunk_host  # noqa: E402

# ------------------------------------------------------------------ Constants

VALID_MODES: tuple[str, ...] = ("raw", "cyclic_relpos", "canonical_dedup")
MODE_ALIASES: dict[str, tuple[str, ...]] = {
    "both": ("raw", "cyclic_relpos"),
    "all": VALID_MODES,
}
CLI_MODES: tuple[str, ...] = ("both", "all", *VALID_MODES)
EXECUTION_MODES: tuple[str, ...] = ("auto", "gpu", "stream")
DTYPE_CHOICES: tuple[str, ...] = ("bf16", "fp32")
DIFF_CACHE_DTYPE_CHOICES: tuple[str, ...] = ("auto", "bf16", "fp32")
BACKEND_CHOICES: tuple[str, ...] = ("auto", "torch", "triton", "cute")

DEFAULT_PREPARED_DIR: Path = Path("/home/tae/protein-sequence-input-data")
DEFAULT_EXACT_TOL: float = 1e-3
DEFAULT_GPU_MAX_TOKENS: int = 4096
DEFAULT_CHUNK_BYTES_BUDGET: int = 256 * 1024 * 1024  # 256 MiB cap on FP32 diff buffer
DEFAULT_HEATMAP_GRID_BINS: int = 192
HEATMAP_SCHEMA_VERSION: int = 1
HEATMAP_PROBE_NAME: str = "virtualfold_layer_symmetry_heatmap"
HEATMAP_NPZ_ARRAY_KEYS: tuple[str, ...] = (
    "flat_pc1",
    "permuted_pc1",
    "flat_l2",
    "permuted_l2",
    "cyclic_block_rel_rmse",
    "cyclic_block_max_abs",
    "flat_pixel_boundaries",
    "entity_token_boundaries",
    "metadata_json",
)
GIB: float = float(2**30)
DENOM_FLOOR: float = 1e-12

CSV_COLUMNS: tuple[str, ...] = (
    "commit",
    "gpu_name",
    "case",
    "m_copies",
    "unit_len",
    "n_valid",
    "n_pad",
    "mode",
    "execution",
    "recycles",
    "steps",
    "samples",
    "seed",
    "phase",
    "layer_idx",
    "global_step",
    "diag_rel_rmse",
    "diag_max_abs",
    "orbit_rel_rmse",
    "orbit_max_abs",
    "offdiag_rel_rmse",
    "offdiag_max_abs",
    "exact_match_frac",
    "bit_match_frac",
    "diag_exact_match_frac",
    "diag_bit_match_frac",
    "ref_rms",
    "rows_evaluated",
    "exact_full_grid",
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


@contextlib.contextmanager
def _patched_attrs(patches: Sequence[tuple[Any, str, Any]]) -> Iterator[None]:
    """Temporarily replace ``(obj, attr_name, new_value)`` pairs, always restoring on exit."""
    saved: list[tuple[Any, str, Any]] = []
    try:
        for obj, attr, val in patches:
            saved.append((obj, attr, getattr(obj, attr)))
            setattr(obj, attr, val)
        yield
    finally:
        for obj, attr, old in reversed(saved):
            setattr(obj, attr, old)


def _sync_cuda(device: torch.device | str | None) -> None:
    if device is None:
        return
    dev = torch.device(device)
    if dev.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(dev)


def _reset_peaks(device: torch.device) -> None:
    if device.type == "cuda" and torch.cuda.is_available():
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)


def _peaks_gib(device: torch.device) -> tuple[float | None, float | None]:
    if device.type != "cuda" or not torch.cuda.is_available():
        return None, None
    torch.cuda.synchronize(device)
    return (
        round(torch.cuda.max_memory_allocated(device) / GIB, 6),
        round(torch.cuda.max_memory_reserved(device) / GIB, 6),
    )


def _parse_dtype(name: str) -> torch.dtype:
    if name == "bf16":
        return torch.bfloat16
    if name == "fp32":
        return torch.float32
    raise ValueError(f"unsupported dtype {name!r}; expected one of {DTYPE_CHOICES}")


def _resolve_backend(requested: str, device: torch.device) -> str:
    if requested == "auto":
        if device.type != "cuda":
            return "torch"
        return "cute" if is_cute_dsl_available() else "triton"
    if requested in ("triton", "cute") and device.type != "cuda":
        raise RuntimeError(f"--backend {requested!r} requires a CUDA device, got {device}; no fallback")
    return requested


def _resolve_execution(requested: str, n_pad: int, device: torch.device) -> str:
    if requested not in EXECUTION_MODES:
        raise ValueError(f"execution must be one of {EXECUTION_MODES}, got {requested!r}")
    if requested != "auto":
        return requested
    if device.type == "cuda" and n_pad > DEFAULT_GPU_MAX_TOKENS:
        return "stream"
    return "gpu"


def _resolve_modes(mode_arg: str) -> list[str]:
    if not isinstance(mode_arg, str) or not mode_arg.strip():
        raise ValueError(
            f"mode must be non-empty: one of {CLI_MODES} or a comma-separated subset of {VALID_MODES}, "
            f"got {mode_arg!r}"
        )
    stripped = mode_arg.strip()
    if stripped in MODE_ALIASES:
        return list(MODE_ALIASES[stripped])

    tokens = [part.strip() for part in stripped.split(",")]
    if any(not tok for tok in tokens):
        raise ValueError(f"mode contains an empty token: {mode_arg!r}")

    resolved: list[str] = []
    seen: set[str] = set()
    for tok in tokens:
        if tok not in VALID_MODES:
            raise ValueError(
                f"unknown mode token {tok!r} in {mode_arg!r}; "
                f"expected aliases {tuple(MODE_ALIASES)} or comma-separated values from {VALID_MODES}"
            )
        if tok in seen:
            raise ValueError(f"duplicate mode token {tok!r} in {mode_arg!r}")
        resolved.append(tok)
        seen.add(tok)
    return resolved


def _ordered_unique(items: Sequence[str]) -> list[str]:
    out: list[str] = []
    seen: set[str] = set()
    for item in items:
        if item not in seen:
            out.append(item)
            seen.add(item)
    return out


def _exact_int_eq(value: Any, expected: int) -> bool:
    return not isinstance(value, bool) and isinstance(value, int) and value == int(expected)


def _infer_pdb_id(case_name: str, pdb_id: str | None = None) -> str:
    if pdb_id is not None and str(pdb_id).strip():
        return str(pdb_id).strip().upper()
    cleaned = str(case_name).strip()
    if not cleaned:
        return ""
    return cleaned.rsplit("_", 1)[-1].upper() if "_" in cleaned else cleaned.upper()


def _fmt_opt_float(val: float | None) -> str:
    return f"{val:.6f}" if val is not None else "n/a"


def _resolve_heatmap_npz_path(
    base_path: Path | None,
    *,
    case_name: str,
    mode: str,
    total_runs: int,
) -> Path | None:
    if base_path is None:
        return None
    path = Path(base_path)
    if total_runs <= 1:
        return path
    suffix = path.suffix or ".npz"
    stem = path.stem if path.suffix else path.name
    return path.with_name(f"{stem}_{case_name}_{mode}{suffix}")


def _load_resume_state(out_json: Path) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    payload = json.loads(out_json.read_text(encoding="utf-8"))
    if not isinstance(payload, dict):
        raise ValueError(f"existing --out-json {out_json} must be a JSON object, got {type(payload).__name__}")
    runs = payload.get("runs")
    rows = payload.get("rows", [])
    if not isinstance(runs, list) or not all(isinstance(r, dict) for r in runs):
        raise ValueError(f"existing --out-json {out_json} has invalid 'runs' field")
    if not isinstance(rows, list) or not all(isinstance(r, dict) for r in rows):
        raise ValueError(f"existing --out-json {out_json} has invalid 'rows' field")
    return list(runs), list(rows)


def _is_completed_resume_entry(
    runs: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]],
    *,
    case_name: str,
    mode: str,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
    dtype_name: str | None = None,
    trunk_only: bool = False,
) -> bool:
    matching_run: Mapping[str, Any] | None = None
    for run in runs:
        if run.get("status") != "ok":
            continue
        if run.get("case") != case_name or run.get("mode") != mode:
            continue
        run_trunk_only = run.get("trunk_only", False)
        if not isinstance(run_trunk_only, bool) or run_trunk_only != bool(trunk_only):
            continue
        if not (
            _exact_int_eq(run.get("recycles"), recycles)
            and _exact_int_eq(run.get("steps"), steps)
            and _exact_int_eq(run.get("samples"), samples)
            and _exact_int_eq(run.get("seed"), seed)
        ):
            continue
        if dtype_name is not None and "dtype" in run and run.get("dtype") != dtype_name:
            continue
        matching_run = run
        break
    if matching_run is None:
        return False
    layers = matching_run.get("layers")
    if isinstance(layers, list) and len(layers) > 0:
        matching_rows = [
            r
            for r in rows
            if r.get("case") == case_name
            and r.get("mode") == mode
            and _exact_int_eq(r.get("recycles"), recycles)
            and _exact_int_eq(r.get("steps"), steps)
            and _exact_int_eq(r.get("samples"), samples)
            and _exact_int_eq(r.get("seed"), seed)
        ]
        if len(matching_rows) != len(layers):
            return False
    return True


def _upsert_run_and_rows(
    doc: dict[str, Any],
    case_name: str,
    mode: str,
    run_res: dict[str, Any],
    run_rows: Sequence[dict[str, Any]],
) -> None:
    doc["runs"] = [
        r for r in doc["runs"] if not (r.get("case") == case_name and r.get("mode") == mode)
    ]
    doc["rows"] = [
        r for r in doc["rows"] if not (r.get("case") == case_name and r.get("mode") == mode)
    ]
    doc["runs"].append(run_res)
    doc["rows"].extend(run_rows)
    doc["cases"] = _ordered_unique([*[str(r["case"]) for r in doc["runs"] if "case" in r], *doc["cases"]])
    doc["modes"] = _ordered_unique([*[str(r["mode"]) for r in doc["runs"] if "mode" in r], *doc["modes"]])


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


# ------------------------------------------------------------------ Inter-Copy Symmetry Metrics


def _select_local_rows(unit_len: int, max_rows: int | None) -> tuple[torch.Tensor, bool]:
    """Return ``(local_rows [R] int64 CPU, exact_full_grid)``."""
    if max_rows is None or max_rows <= 0 or max_rows >= unit_len:
        return torch.arange(unit_len, dtype=torch.long), True
    if max_rows == 1:
        return torch.tensor([0], dtype=torch.long), False
    idx = torch.linspace(0, unit_len - 1, steps=int(max_rows), dtype=torch.float64).round().long()
    idx = torch.unique(idx, sorted=True)
    return idx, (int(idx.numel()) == unit_len)


def _rel_rmse(diff_sse: float, ref_sse: float) -> float:
    if diff_sse <= 0.0:
        return 0.0
    return math.sqrt(diff_sse) / max(math.sqrt(max(ref_sse, 0.0)), DENOM_FLOOR)


def _extract_row_blocks_from_tensor(
    src: torch.Tensor,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    *,
    m: int,
    unit_len: int,
    channels_first: bool,
    eval_device: torch.device,
) -> torch.Tensor:
    """Gather ``[rb, M, L, C]`` on ``eval_device`` from ``[N, N, C]`` or ``[C, N, N]``."""
    src_dev = src.device
    r_idx = row_idx.to(device=src_dev, dtype=torch.long)
    c_idx = col_idx.to(device=src_dev, dtype=torch.long)
    rb = int(r_idx.numel())
    if channels_first:
        c_dim = int(src.shape[0])
        # [C, N, N] -> [C, rb, M*L] -> [rb, M, L, C]
        sub = src.index_select(1, r_idx).index_select(2, c_idx)
        if sub.device != eval_device:
            sub = sub.to(device=eval_device, non_blocking=False)
        return sub.permute(1, 2, 0).reshape(rb, m, unit_len, c_dim)
    c_dim = int(src.shape[2])
    # [N, N, C] -> [rb, M*L, C] -> [rb, M, L, C]
    sub = src.index_select(0, r_idx).index_select(1, c_idx)
    if sub.device != eval_device:
        sub = sub.to(device=eval_device, non_blocking=False)
    return sub.reshape(rb, m, unit_len, c_dim)


def _extract_row_blocks_from_host_grid(
    grid: HostGrid,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    *,
    m: int,
    unit_len: int,
    eval_device: torch.device,
) -> torch.Tensor:
    """Gather ``[rb, M, L, C]`` on ``eval_device`` from a :class:`HostGrid` without dense GPU alloc."""
    if grid.closed or grid.data is None:
        raise RuntimeError("HostGrid is closed")
    r_cpu = row_idx.detach().cpu().long()
    c_cpu = col_idx.detach().cpu().long()
    rb = int(r_cpu.numel())
    c_dim = grid.channels
    if grid.layout == "rows":
        view = grid.data.view(grid.n, grid.n, c_dim)
        sub = view.index_select(0, r_cpu).index_select(1, c_cpu)
        if eval_device.type != "cpu":
            sub = sub.to(device=eval_device, non_blocking=False)
        return sub.reshape(rb, m, unit_len, c_dim)

    # Tiled HostGrid fallback: read each tile row-band containing requested rows into a small CPU buffer.
    out_cpu = torch.empty((rb, m * unit_len, c_dim), dtype=grid.dtype)
    for t0 in range(0, grid.n, grid.tile):
        t1 = min(t0 + grid.tile, grid.n)
        sel = (r_cpu >= t0) & (r_cpu < t1)
        if not bool(sel.any()):
            continue
        pos = torch.nonzero(sel, as_tuple=False).squeeze(-1)
        rel = r_cpu[pos] - t0
        band = torch.empty((t1 - t0, grid.n, c_dim), dtype=grid.dtype)
        grid.load_rows(t0, t1, band)
        out_cpu[pos] = band.index_select(0, rel).index_select(1, c_cpu)
        del band
    out = out_cpu.to(device=eval_device, non_blocking=False) if eval_device.type != "cpu" else out_cpu
    return out.reshape(rb, m, unit_len, c_dim)


@torch.no_grad()
def compute_pair_symmetry_metrics(
    pair_source: torch.Tensor | HostGrid | BandStream,
    layout: BlockTableLayout,
    *,
    channels_first: bool = False,
    exact_tol: float = DEFAULT_EXACT_TOL,
    max_rows: int | None = None,
    chunk_rows: int | None = None,
    eval_device: torch.device | str | None = None,
) -> dict[str, Any]:
    """Compute exact inter-copy diagonal and cyclic-orbit symmetry metrics for one 2D pair tensor.

    Compares:
      - ``diag_*``: ``Block(U_u, U_u)`` vs ``Block(U_0, U_0)`` for ``u = 1..M-1``.
      - ``orbit_*``: ``Block(U_u, U_v)`` vs ``Block(U_0, U_{(v - u) mod M})`` across all
        ``M^2 - M`` non-Row-0 blocks (``u = 1..M-1, v = 0..M-1``).
      - ``offdiag_*``: the ``(M - 1)^2`` off-diagonal blocks (``u = 1..M-1, v != u``).
      - ``exact_match_frac`` / ``bit_match_frac``: fraction of entries across all ``M^2 - M``
        non-Row-0 blocks with ``|diff| <= exact_tol`` and ``diff == 0.0`` respectively.
    """
    if not layout.is_virtual or layout.m < 2:
        raise ValueError(
            f"symmetry probe requires a symmetric multi-copy layout with M >= 2, "
            f"got mode={layout.mode!r}, m={layout.m}"
        )

    source: torch.Tensor | HostGrid
    if isinstance(pair_source, BandStream):
        if not hasattr(pair_source, "grid") or not isinstance(pair_source.grid, HostGrid):
            raise TypeError(f"unsupported BandStream without HostGrid: {type(pair_source).__name__}")
        _sync_cuda(pair_source.device)
        source = pair_source.grid
    else:
        source = pair_source

    if isinstance(source, HostGrid):
        if channels_first:
            raise ValueError("HostGrid is always [N, N, C] channels-last (channels_first=False)")
        n_side, c_dim = source.n, source.channels
        eff_eval_dev = torch.device("cpu") if eval_device is None else torch.device(eval_device)
    elif isinstance(source, torch.Tensor):
        if source.ndim != 3:
            raise ValueError(f"expected 3D pair tensor [N, N, C] or [C, N, N], got {tuple(source.shape)}")
        if channels_first:
            c_dim, n0, n1 = (int(x) for x in source.shape)
        else:
            n0, n1, c_dim = (int(x) for x in source.shape)
        if n0 != n1:
            raise ValueError(f"pair grid must be square, got {tuple(source.shape)} (channels_first={channels_first})")
        n_side = n0
        eff_eval_dev = source.device if eval_device is None else torch.device(eval_device)
    else:
        raise TypeError(f"unsupported pair_source type {type(pair_source).__name__}")

    if n_side < layout.n_valid:
        raise ValueError(f"pair side {n_side} is smaller than layout.n_valid {layout.n_valid}")

    m = layout.m
    unit_len = layout.unit_len
    local_rows, exact_full_grid = _select_local_rows(unit_len, max_rows)
    n_eval_rows = int(local_rows.numel())

    # Choose chunk size so the FP32 [rb, M, L, C] diff buffer stays within DEFAULT_CHUNK_BYTES_BUDGET.
    bytes_per_row = max(1, m * unit_len * c_dim * 4)
    auto_chunk = max(1, min(128, DEFAULT_CHUNK_BYTES_BUDGET // bytes_per_row))
    eff_chunk = auto_chunk if chunk_rows is None else max(1, int(chunk_rows))
    eff_chunk = min(eff_chunk, n_eval_rows)

    unit_idx_cpu = layout.unit_idx.detach().cpu().long()  # [M, L]
    col_idx_cpu = unit_idx_cpu.reshape(-1).contiguous()  # [M * L]

    # Precompute cyclic shift indices perm_u[v] = (v - u) % M and off-diagonal columns per copy u.
    perm_by_u = {
        u: torch.tensor([(v - u) % m for v in range(m)], dtype=torch.long, device=eff_eval_dev)
        for u in range(1, m)
    }
    off_cols_by_u = {
        u: torch.tensor([v for v in range(m) if v != u], dtype=torch.long, device=eff_eval_dev)
        for u in range(1, m)
    }

    diag_sse = 0.0
    diag_max_abs = 0.0
    diag_match_tol = 0
    diag_match_zero = 0
    diag_count = 0

    offdiag_sse = 0.0
    offdiag_max_abs = 0.0

    orbit_sse = 0.0
    orbit_max_abs = 0.0
    orbit_match_tol = 0
    orbit_match_zero = 0
    orbit_count = 0

    ref_diag_sse = 0.0
    ref_offdiag_sse = 0.0
    ref_all_sse = 0.0
    ref_count = 0

    def _gather(u: int, r_slice: torch.Tensor) -> torch.Tensor:
        r_global = unit_idx_cpu[u].index_select(0, r_slice)
        if isinstance(source, HostGrid):
            return _extract_row_blocks_from_host_grid(
                source, r_global, col_idx_cpu, m=m, unit_len=unit_len, eval_device=eff_eval_dev,
            )
        return _extract_row_blocks_from_tensor(
            source,
            r_global,
            col_idx_cpu,
            m=m,
            unit_len=unit_len,
            channels_first=channels_first,
            eval_device=eff_eval_dev,
        )

    for start in range(0, n_eval_rows, eff_chunk):
        r_slice = local_rows[start : start + eff_chunk]
        ref_all = _gather(0, r_slice).float()  # [rb, M, L, C]
        ref_diag = ref_all[:, 0]
        ref_off = ref_all[:, 1:]
        ref_diag_sse += float((ref_diag * ref_diag).sum(dtype=torch.float64).item())
        ref_offdiag_sse += float((ref_off * ref_off).sum(dtype=torch.float64).item())
        ref_all_sse += float((ref_all * ref_all).sum(dtype=torch.float64).item())
        ref_count += int(ref_all.numel())

        for u in range(1, m):
            blk_u = _gather(u, r_slice).float()  # [rb, M, L, C]
            ref_u = ref_all.index_select(1, perm_by_u[u])
            abs_diff = (blk_u - ref_u).abs()
            del blk_u, ref_u

            d_diag = abs_diff[:, u]
            diag_sse += float((d_diag * d_diag).sum(dtype=torch.float64).item())
            diag_max_abs = max(diag_max_abs, float(d_diag.max().item()))
            diag_match_tol += int((d_diag <= exact_tol).sum().item())
            diag_match_zero += int((d_diag == 0.0).sum().item())
            diag_count += int(d_diag.numel())

            d_off = abs_diff.index_select(1, off_cols_by_u[u])
            offdiag_sse += float((d_off * d_off).sum(dtype=torch.float64).item())
            offdiag_max_abs = max(offdiag_max_abs, float(d_off.max().item()))
            del d_off

            orbit_sse += float((abs_diff * abs_diff).sum(dtype=torch.float64).item())
            orbit_max_abs = max(orbit_max_abs, float(abs_diff.max().item()))
            orbit_match_tol += int((abs_diff <= exact_tol).sum().item())
            orbit_match_zero += int((abs_diff == 0.0).sum().item())
            orbit_count += int(abs_diff.numel())
            del abs_diff
        del ref_all

    scale = float(m - 1)
    return {
        "diag_rel_rmse": _rel_rmse(diag_sse, scale * ref_diag_sse),
        "diag_max_abs": float(diag_max_abs),
        "orbit_rel_rmse": _rel_rmse(orbit_sse, scale * ref_all_sse),
        "orbit_max_abs": float(orbit_max_abs),
        "offdiag_rel_rmse": _rel_rmse(offdiag_sse, scale * ref_offdiag_sse),
        "offdiag_max_abs": float(offdiag_max_abs),
        "exact_match_frac": float(orbit_match_tol / max(orbit_count, 1)),
        "bit_match_frac": float(orbit_match_zero / max(orbit_count, 1)),
        "diag_exact_match_frac": float(diag_match_tol / max(diag_count, 1)),
        "diag_bit_match_frac": float(diag_match_zero / max(diag_count, 1)),
        "ref_rms": math.sqrt(ref_all_sse / max(ref_count, 1)),
        "rows_evaluated": n_eval_rows,
        "exact_full_grid": exact_full_grid,
    }


# ------------------------------------------------------------------ 2D Heatmap & Cyclic Block-RMSE Export


def _extract_rows_cols(
    source: torch.Tensor | HostGrid,
    row_idx: torch.Tensor,
    col_idx: torch.Tensor,
    *,
    eval_device: torch.device,
) -> torch.Tensor:
    """Gather ``[rb, cb, C]`` on ``eval_device`` from ``[N, N, C]`` or :class:`HostGrid`."""
    if isinstance(source, HostGrid):
        if source.closed or source.data is None:
            raise RuntimeError("HostGrid is closed")
        r_cpu = row_idx.detach().cpu().long()
        c_cpu = col_idx.detach().cpu().long()
        rb = int(r_cpu.numel())
        cb = int(c_cpu.numel())
        c_dim = source.channels
        if source.layout == "rows":
            view = source.data.view(source.n, source.n, c_dim)
            sub = view.index_select(0, r_cpu).index_select(1, c_cpu)
            return sub.to(device=eval_device, non_blocking=False) if eval_device.type != "cpu" else sub
        out_cpu = torch.empty((rb, cb, c_dim), dtype=source.dtype)
        for t0 in range(0, source.n, source.tile):
            t1 = min(t0 + source.tile, source.n)
            sel = (r_cpu >= t0) & (r_cpu < t1)
            if not bool(sel.any()):
                continue
            pos = torch.nonzero(sel, as_tuple=False).squeeze(-1)
            rel = r_cpu[pos] - t0
            band = torch.empty((t1 - t0, source.n, c_dim), dtype=source.dtype)
            source.load_rows(t0, t1, band)
            out_cpu[pos] = band.index_select(0, rel).index_select(1, c_cpu)
            del band
        return out_cpu.to(device=eval_device, non_blocking=False) if eval_device.type != "cpu" else out_cpu

    src_dev = source.device
    r_idx = row_idx.to(device=src_dev, dtype=torch.long)
    c_idx = col_idx.to(device=src_dev, dtype=torch.long)
    sub = source.index_select(0, r_idx).index_select(1, c_idx)
    if sub.device != eval_device:
        sub = sub.to(device=eval_device, non_blocking=False)
    return sub


def _split_contiguous_bounds(total: int, num_bins: int, *, offset: int = 0) -> list[tuple[int, int]]:
    splits = np.array_split(np.arange(total, dtype=np.int64), num_bins)
    bounds: list[tuple[int, int]] = []
    for arr in splits:
        if arr.size == 0:
            raise ValueError(f"empty bin when splitting {total} elements into {num_bins} bins")
        bounds.append((offset + int(arr[0]), offset + int(arr[-1]) + 1))
    return bounds


def _extract_flat_entity_runs(
    entity_id: torch.Tensor,
    asym_id: torch.Tensor | None,
    valid_mask: torch.Tensor | None,
    layout: BlockTableLayout,
) -> tuple[torch.Tensor, list[tuple[int, int]], list[int], list[int], list[int], list[int]]:
    """Identify contiguous ``entity_id`` runs across valid flat tokens ``[0..n_valid-1]``."""
    if valid_mask is not None:
        mask_cpu = valid_mask.detach().cpu().to(torch.bool).reshape(-1)
        valid_pos = torch.nonzero(mask_cpu, as_tuple=False).squeeze(-1).long()
    else:
        valid_pos = torch.nonzero(layout.tok_valid.detach().cpu().reshape(-1), as_tuple=False).squeeze(-1).long()
    n_valid = int(valid_pos.numel())
    if n_valid != layout.n_valid:
        raise ValueError(f"valid token count ({n_valid}) != layout.n_valid ({layout.n_valid})")

    ent_cpu = entity_id.detach().cpu().reshape(-1).long()
    if int(ent_cpu.numel()) == layout.n_pad:
        ent_valid = ent_cpu[valid_pos]
    elif int(ent_cpu.numel()) == n_valid:
        ent_valid = ent_cpu
    else:
        raise ValueError(
            f"entity_id length ({int(ent_cpu.numel())}) must match layout.n_pad ({layout.n_pad}) "
            f"or layout.n_valid ({n_valid})"
        )

    asym_valid: torch.Tensor | None = None
    if asym_id is not None:
        asym_cpu = asym_id.detach().cpu().reshape(-1).long()
        if int(asym_cpu.numel()) == layout.n_pad:
            asym_valid = asym_cpu[valid_pos]
        elif int(asym_cpu.numel()) == n_valid:
            asym_valid = asym_cpu
        else:
            raise ValueError(
                f"asym_id length ({int(asym_cpu.numel())}) must match layout.n_pad ({layout.n_pad}) "
                f"or layout.n_valid ({n_valid})"
            )

    if n_valid == 1:
        starts = [0]
        stops = [1]
    else:
        changes = (torch.nonzero(ent_valid[1:] != ent_valid[:-1], as_tuple=False).squeeze(-1) + 1).tolist()
        starts = [0, *changes]
        stops = [*changes, n_valid]

    run_slices: list[tuple[int, int]] = []
    entity_ids: list[int] = []
    chain_counts: list[int] = []
    token_counts: list[int] = []
    for s, e in zip(starts, stops, strict=True):
        run_slices.append((int(s), int(e)))
        eid = int(ent_valid[s].item())
        tok_cnt = int(e - s)
        entity_ids.append(eid)
        token_counts.append(tok_cnt)
        if asym_valid is not None:
            chain_counts.append(int(torch.unique(asym_valid[s:e]).numel()))
        else:
            ent_len = layout.entity_lengths.get(eid)
            chain_counts.append(max(1, tok_cnt // int(ent_len)) if (ent_len and ent_len > 0) else 1)

    entity_token_boundaries = [0, *stops]
    return valid_pos, run_slices, entity_ids, chain_counts, token_counts, entity_token_boundaries


def _allocate_flat_bins(run_token_counts: Sequence[int], grid_size: int) -> list[int]:
    """Proportionally allocate ``grid_size`` bins across entity runs (each in ``[1, run_tokens]``)."""
    num_runs = len(run_token_counts)
    total_tokens = sum(run_token_counts)
    if num_runs == 0 or total_tokens <= 0:
        raise ValueError("flat entity runs must be non-empty")
    if grid_size < num_runs:
        raise ValueError(
            f"grid_size ({grid_size}) must be >= number of contiguous flat entity runs ({num_runs})"
        )
    if grid_size > total_tokens:
        raise ValueError(f"grid_size ({grid_size}) exceeds total valid tokens ({total_tokens})")
    quotas = [grid_size * (cnt / total_tokens) for cnt in run_token_counts]
    alloc = [min(cnt, max(1, int(math.floor(q)))) for cnt, q in zip(run_token_counts, quotas, strict=True)]
    while sum(alloc) < grid_size:
        idx = max(
            (i for i in range(num_runs) if alloc[i] < run_token_counts[i]),
            key=lambda i: (quotas[i] - alloc[i], run_token_counts[i], -i),
        )
        alloc[idx] += 1
    while sum(alloc) > grid_size:
        idx = min(
            (i for i in range(num_runs) if alloc[i] > 1),
            key=lambda i: (quotas[i] - alloc[i], -run_token_counts[i], i),
        )
        alloc[idx] -= 1
    return alloc


def _accumulate_unit_chunk(
    blk: torch.Tensor,
    u: int,
    chunk_start: int,
    chunk_stop: int,
    local_bin_slices: Sequence[tuple[int, int]],
    perm_sum: torch.Tensor,
) -> None:
    """Pool ``blk [rb, M, L, C]`` into ``perm_sum [M, B, M, B, C]`` for copy ``u``."""
    rb, m, _unit_len, c_dim = blk.shape
    b_cnt = len(local_bin_slices)
    col_sum = torch.empty((rb, m, b_cnt, c_dim), device=blk.device, dtype=torch.float64)
    for bc, (c0, c1) in enumerate(local_bin_slices):
        col_sum[:, :, bc, :] = blk[:, :, c0:c1, :].sum(dim=2, dtype=torch.float64)
    for br, (r0, r1) in enumerate(local_bin_slices):
        lo = max(r0, chunk_start)
        hi = min(r1, chunk_stop)
        if lo < hi:
            perm_sum[u, br].add_(col_sum[lo - chunk_start : hi - chunk_start].sum(dim=0, dtype=torch.float64))


@torch.no_grad()
def extract_pair_heatmap_artifact(
    pair_source: torch.Tensor | HostGrid | BandStream,
    layout: BlockTableLayout,
    *,
    entity_id: torch.Tensor,
    asym_id: torch.Tensor | None = None,
    valid_mask: torch.Tensor | None = None,
    heatmap_grid_bins: int = DEFAULT_HEATMAP_GRID_BINS,
    chunk_rows: int | None = None,
    eval_device: torch.device | str | None = None,
    case: str = "",
    pdb_id: str | None = None,
    mode: str = "raw",
    phase: str = "trunk",
    layer_idx: int = 0,
    recycles: int = 0,
    seed: int = 0,
    dtype: str | None = None,
    execution: str | None = None,
    commit: str | None = None,
    gpu_name: str = "cpu",
) -> dict[str, Any]:
    """Extract bounded-memory flat/permuted 2D activation maps and exact ``M x M`` cyclic block RMSE.

    Works identically on ``torch.Tensor [N, N, C]``, ``HostGrid`` (``rows`` and ``tiles`` layouts),
    and ``BandStream`` without ever materializing a full dense FP32 ``[N, N, C]`` copy.
    """
    if not layout.is_virtual or layout.m < 2:
        raise ValueError(
            f"heatmap extraction requires a symmetric multi-copy layout with M >= 2, "
            f"got mode={layout.mode!r}, m={layout.m}"
        )
    if int(heatmap_grid_bins) < 1:
        raise ValueError(f"heatmap_grid_bins must be >= 1, got {heatmap_grid_bins}")

    source: torch.Tensor | HostGrid
    if isinstance(pair_source, BandStream):
        if not hasattr(pair_source, "grid") or not isinstance(pair_source.grid, HostGrid):
            raise TypeError(f"unsupported BandStream without HostGrid: {type(pair_source).__name__}")
        _sync_cuda(pair_source.device)
        source = pair_source.grid
    else:
        source = pair_source

    if isinstance(source, HostGrid):
        n_side, c_dim = source.n, source.channels
        eff_eval_dev = torch.device("cpu") if eval_device is None else torch.device(eval_device)
        src_dtype_str = str(source.dtype).removeprefix("torch.")
        default_exec = "stream"
    elif isinstance(source, torch.Tensor):
        if source.ndim != 3:
            raise ValueError(f"expected 3D pair tensor [N, N, C], got {tuple(source.shape)}")
        n0, n1, c_dim = (int(x) for x in source.shape)
        if n0 != n1:
            raise ValueError(f"pair grid must be square, got {tuple(source.shape)}")
        n_side = n0
        eff_eval_dev = source.device if eval_device is None else torch.device(eval_device)
        src_dtype_str = str(source.dtype).removeprefix("torch.")
        default_exec = "gpu"
    else:
        raise TypeError(f"unsupported pair_source type {type(pair_source).__name__}")

    if n_side < layout.n_valid:
        raise ValueError(f"pair side {n_side} is smaller than layout.n_valid {layout.n_valid}")

    m = layout.m
    unit_len = layout.unit_len
    n_valid = layout.n_valid
    bins_per_unit = max(1, min(unit_len, max(4, int(heatmap_grid_bins) // m)))
    grid_size = m * bins_per_unit
    local_bin_slices = _split_contiguous_bounds(unit_len, bins_per_unit)

    (
        valid_pos,
        run_slices,
        flat_run_entity_ids,
        flat_run_chain_counts,
        flat_run_token_counts,
        entity_token_boundaries_list,
    ) = _extract_flat_entity_runs(entity_id, asym_id, valid_mask, layout)
    flat_run_bin_counts = _allocate_flat_bins(flat_run_token_counts, grid_size)

    flat_pixel_boundaries_list = [0]
    flat_bin_slices: list[tuple[int, int]] = []
    for (tok_s, tok_e), n_bins in zip(run_slices, flat_run_bin_counts, strict=True):
        flat_pixel_boundaries_list.append(flat_pixel_boundaries_list[-1] + n_bins)
        flat_bin_slices.extend(_split_contiguous_bounds(tok_e - tok_s, n_bins, offset=tok_s))

    # Pass 1: exact full-resolution M x M cyclic block metrics + downsampled permuted unit grid.
    bytes_per_row = max(1, m * unit_len * c_dim * 4)
    auto_chunk = max(1, min(128, DEFAULT_CHUNK_BYTES_BUDGET // bytes_per_row))
    eff_chunk = min(unit_len, auto_chunk if chunk_rows is None else max(1, int(chunk_rows)))

    unit_idx_cpu = layout.unit_idx.detach().cpu().long()
    col_idx_cpu = unit_idx_cpu.reshape(-1).contiguous()
    perm_by_u = {
        u: torch.tensor([(v - u) % m for v in range(m)], dtype=torch.long, device=eff_eval_dev)
        for u in range(1, m)
    }

    ref_sse = torch.zeros((m,), device=eff_eval_dev, dtype=torch.float64)
    diff_sse = torch.zeros((m, m), device=eff_eval_dev, dtype=torch.float64)
    max_abs = torch.zeros((m, m), device=eff_eval_dev, dtype=torch.float64)
    perm_sum = torch.zeros((m, bins_per_unit, m, bins_per_unit, c_dim), device=eff_eval_dev, dtype=torch.float64)

    for start in range(0, unit_len, eff_chunk):
        stop = min(start + eff_chunk, unit_len)
        rb = stop - start
        r_slice = torch.arange(start, stop, dtype=torch.long)

        ref_all = _extract_rows_cols(
            source, unit_idx_cpu[0].index_select(0, r_slice), col_idx_cpu, eval_device=eff_eval_dev,
        ).reshape(rb, m, unit_len, c_dim).float()
        ref_sse.add_(ref_all.square().sum(dim=(0, 2, 3), dtype=torch.float64))
        _accumulate_unit_chunk(ref_all, 0, start, stop, local_bin_slices, perm_sum)

        for u in range(1, m):
            blk_u = _extract_rows_cols(
                source, unit_idx_cpu[u].index_select(0, r_slice), col_idx_cpu, eval_device=eff_eval_dev,
            ).reshape(rb, m, unit_len, c_dim).float()
            _accumulate_unit_chunk(blk_u, u, start, stop, local_bin_slices, perm_sum)

            ref_u = ref_all.index_select(1, perm_by_u[u])
            abs_diff = blk_u.sub(ref_u).abs_()
            del blk_u, ref_u
            diff_sse[u].add_(abs_diff.square().sum(dim=(0, 2, 3), dtype=torch.float64))
            max_abs[u] = torch.maximum(max_abs[u], abs_diff.amax(dim=(0, 2, 3)).to(torch.float64))
            del abs_diff
        del ref_all

    ref_sse_np = ref_sse.detach().cpu().numpy()
    diff_sse_np = diff_sse.detach().cpu().numpy()
    max_abs_np = max_abs.detach().cpu().numpy()
    perm_sum_np = perm_sum.detach().cpu().numpy()
    del ref_sse, diff_sse, max_abs, perm_sum

    cyclic_block_rel_rmse = np.zeros((m, m), dtype=np.float64)
    cyclic_block_max_abs = np.zeros((m, m), dtype=np.float64)
    for u in range(1, m):
        for v in range(m):
            h = (v - u) % m
            cyclic_block_rel_rmse[u, v] = _rel_rmse(float(diff_sse_np[u, v]), float(ref_sse_np[h]))
            cyclic_block_max_abs[u, v] = float(max_abs_np[u, v])

    orbit_rel_rmse = _rel_rmse(float(diff_sse_np[1:, :].sum()), float(m - 1) * float(ref_sse_np.sum()))
    non_row0 = cyclic_block_rel_rmse[1:, :]
    non_row0_max_rel_rmse = float(non_row0.max())
    non_row0_mean_rel_rmse = float(non_row0.mean())

    local_counts = np.array([e - s for s, e in local_bin_slices], dtype=np.float64)
    perm_denom = local_counts[None, :, None, None, None] * local_counts[None, None, None, :, None]
    perm_grid = (perm_sum_np / perm_denom).reshape(grid_size, grid_size, c_dim).astype(np.float32)

    # Pass 2: downsampled flat-order activation grid across valid tokens [0..n_valid-1].
    flat_bytes_per_row = max(1, n_valid * c_dim * 4)
    flat_auto_chunk = max(1, min(128, DEFAULT_CHUNK_BYTES_BUDGET // flat_bytes_per_row))
    flat_chunk = min(n_valid, flat_auto_chunk if chunk_rows is None else max(1, int(chunk_rows)))
    flat_sum = torch.zeros((grid_size, grid_size, c_dim), device=eff_eval_dev, dtype=torch.float64)

    for start in range(0, n_valid, flat_chunk):
        stop = min(start + flat_chunk, n_valid)
        rb = stop - start
        rows_chunk = _extract_rows_cols(
            source, valid_pos[start:stop], valid_pos, eval_device=eff_eval_dev,
        ).float()
        col_sum = torch.empty((rb, grid_size, c_dim), device=eff_eval_dev, dtype=torch.float64)
        for bc, (c0, c1) in enumerate(flat_bin_slices):
            col_sum[:, bc, :] = rows_chunk[:, c0:c1, :].sum(dim=1, dtype=torch.float64)
        del rows_chunk
        for br, (r0, r1) in enumerate(flat_bin_slices):
            lo = max(r0, start)
            hi = min(r1, stop)
            if lo < hi:
                flat_sum[br].add_(col_sum[lo - start : hi - start].sum(dim=0, dtype=torch.float64))
        del col_sum

    flat_sum_np = flat_sum.detach().cpu().numpy()
    del flat_sum
    flat_counts = np.array([e - s for s, e in flat_bin_slices], dtype=np.float64)
    flat_grid = (flat_sum_np / (flat_counts[:, None, None] * flat_counts[None, :, None])).astype(np.float32)

    # Shared SVD PC1 projection fit on centered perm_grid, applied to both flat_grid and perm_grid.
    perm_f64 = perm_grid.astype(np.float64)
    flat_f64 = flat_grid.astype(np.float64)
    perm_mat = perm_f64.reshape(-1, c_dim)
    mu = perm_mat.mean(axis=0)
    centered = perm_mat - mu
    _u_svd, s_vals, vh = np.linalg.svd(centered, full_matrices=False)
    w = vh[0].copy()
    if w[int(np.argmax(np.abs(w)))] < 0.0:
        w = -w
    total_var = float(np.sum(s_vals * s_vals))
    pc1_explained_var_ratio = (
        float(min(1.0, max(0.0, float(s_vals[0] * s_vals[0]) / total_var))) if total_var > 0.0 else 0.0
    )

    flat_pc1 = ((flat_f64 - mu) @ w).astype(np.float32)
    permuted_pc1 = ((perm_f64 - mu) @ w).astype(np.float32)
    flat_l2 = np.linalg.norm(flat_f64, axis=-1).astype(np.float32)
    permuted_l2 = np.linalg.norm(perm_f64, axis=-1).astype(np.float32)

    perm_pc1_f64 = permuted_pc1.astype(np.float64)
    pc1_asymmetry_ratio = float(
        np.linalg.norm(perm_pc1_f64 - perm_pc1_f64.T) / max(float(np.linalg.norm(perm_pc1_f64)), DENOM_FLOOR)
    )

    eff_commit = _git_commit() if commit is None else str(commit)
    metadata: dict[str, Any] = {
        "schema_version": HEATMAP_SCHEMA_VERSION,
        "probe": HEATMAP_PROBE_NAME,
        "timing_claims_permitted": False,
        "exact_full_grid": True,
        "case": str(case),
        "pdb_id": _infer_pdb_id(case, pdb_id),
        "mode": str(mode),
        "phase": str(phase),
        "layer_idx": int(layer_idx),
        "m_copies": int(m),
        "unit_len": int(unit_len),
        "n_valid": int(n_valid),
        "n_pad": int(layout.n_pad),
        "channels": int(c_dim),
        "bins_per_unit": int(bins_per_unit),
        "grid_size": int(grid_size),
        "entity_copy_counts": {str(k): int(v) for k, v in layout.entity_copy_counts.items()},
        "flat_run_entity_ids": [int(x) for x in flat_run_entity_ids],
        "flat_run_chain_counts": [int(x) for x in flat_run_chain_counts],
        "flat_run_token_counts": [int(x) for x in flat_run_token_counts],
        "recycles": int(recycles),
        "seed": int(seed),
        "dtype": src_dtype_str if dtype is None else str(dtype),
        "execution": default_exec if execution is None else str(execution),
        "commit": eff_commit,
        "gpu_name": str(gpu_name),
        "pc1_explained_var_ratio": pc1_explained_var_ratio,
        "pc1_asymmetry_ratio": pc1_asymmetry_ratio,
        "orbit_rel_rmse": float(orbit_rel_rmse),
        "non_row0_max_rel_rmse": non_row0_max_rel_rmse,
        "non_row0_mean_rel_rmse": non_row0_mean_rel_rmse,
    }

    return {
        "flat_pc1": flat_pc1,
        "permuted_pc1": permuted_pc1,
        "flat_l2": flat_l2,
        "permuted_l2": permuted_l2,
        "cyclic_block_rel_rmse": cyclic_block_rel_rmse,
        "cyclic_block_max_abs": cyclic_block_max_abs,
        "flat_pixel_boundaries": np.asarray(flat_pixel_boundaries_list, dtype=np.int64),
        "entity_token_boundaries": np.asarray(entity_token_boundaries_list, dtype=np.int64),
        "metadata": metadata,
    }


def save_pair_heatmap_npz(path: Path | str, artifact: Mapping[str, Any]) -> Path:
    """Atomically write the pinned heatmap ``.npz`` artifact via temp file + ``replace``."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_name(f".{out_path.stem}.{os.getpid()}.tmp.npz")
    meta_json = np.array(json.dumps(artifact["metadata"], indent=2), dtype=np.str_)
    try:
        with tmp.open("wb") as fh:
            np.savez_compressed(
                fh,
                flat_pc1=np.asarray(artifact["flat_pc1"], dtype=np.float32),
                permuted_pc1=np.asarray(artifact["permuted_pc1"], dtype=np.float32),
                flat_l2=np.asarray(artifact["flat_l2"], dtype=np.float32),
                permuted_l2=np.asarray(artifact["permuted_l2"], dtype=np.float32),
                cyclic_block_rel_rmse=np.asarray(artifact["cyclic_block_rel_rmse"], dtype=np.float64),
                cyclic_block_max_abs=np.asarray(artifact["cyclic_block_max_abs"], dtype=np.float64),
                flat_pixel_boundaries=np.asarray(artifact["flat_pixel_boundaries"], dtype=np.int64),
                entity_token_boundaries=np.asarray(artifact["entity_token_boundaries"], dtype=np.int64),
                metadata_json=meta_json,
            )
        tmp.replace(out_path)
    except Exception:
        tmp.unlink(missing_ok=True)
        raise
    return out_path


# ------------------------------------------------------------------ Cyclic RelPos Patch


def build_cyclic_relpos_patches(layout: BlockTableLayout) -> list[tuple[Any, str, Any]]:
    """Patch AF3 ``create_relative_encoding`` with cyclic ``(v - u) mod M`` ``rel_sym`` wrapping."""

    @torch.no_grad()
    def _cyclic_create_relative_encoding(
        batch: Mapping[str, torch.Tensor],
        max_relative_idx: int = 32,
        max_relative_chain: int = 2,
        *,
        rows: slice | None = None,
    ) -> torch.Tensor:
        rows_sl = slice(None) if rows is None else rows
        token_index, residue_index = batch["token_index"], batch["residue_index"]
        asym_id, entity_id, sym_id = batch["asym_id"], batch["entity_id"], batch["sym_id"]
        asym_same = asym_id[rows_sl, None] == asym_id[None, :]
        far = 2 * max_relative_idx + 1

        offset = residue_index[rows_sl, None] - residue_index[None, :]
        clipped = torch.clamp(offset + max_relative_idx, 0, 2 * max_relative_idx)
        rel_pos = af3_features.one_hot(
            torch.where(asym_same, clipped, torch.full_like(clipped, far)),
            2 * max_relative_idx + 2,
        )

        token_offset = token_index[rows_sl, None] - token_index[None, :]
        clipped_token = torch.clamp(token_offset + max_relative_idx, 0, 2 * max_relative_idx)
        residue_same = asym_same & (residue_index[rows_sl, None] == residue_index[None, :])
        rel_token = af3_features.one_hot(
            torch.where(residue_same, clipped_token, torch.full_like(clipped_token, far)),
            2 * max_relative_idx + 2,
        )

        ent_q = entity_id[rows_sl, None]
        entity_same = ent_q == entity_id[None, :]
        rel_sym = wrap_entity_cyclic_rel_sym(sym_id[rows_sl, None] - sym_id[None, :], ent_q, entity_same, layout)
        clipped_chain = torch.clamp(rel_sym + max_relative_chain, 0, 2 * max_relative_chain)
        far_chain = torch.full_like(clipped_chain, 2 * max_relative_chain + 1)
        rel_chain = af3_features.one_hot(
            torch.where(entity_same, clipped_chain, far_chain),
            2 * max_relative_chain + 2,
        )
        return torch.cat([rel_pos, rel_token, entity_same.to(rel_pos.dtype)[..., None], rel_chain], dim=-1)

    return [
        (af3_features, "create_relative_encoding", _cyclic_create_relative_encoding),
        (af3_evo, "create_relative_encoding", _cyclic_create_relative_encoding),
        (af3_dm, "create_relative_encoding", _cyclic_create_relative_encoding),
    ]


# ------------------------------------------------------------------ Per-Layer Trace Execution


def _summarize_layers(layers: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    trunk = [r for r in layers if r["phase"] == "trunk"]
    diff = [r for r in layers if r["phase"] == "diffusion"]
    conf_init = [r for r in layers if r["phase"] == "conf_init"]
    conf = [r for r in layers if r["phase"] == "confidence"]

    def _max_or_none(items: Sequence[Mapping[str, Any]], key: str) -> float | None:
        return max(float(r[key]) for r in items) if items else None

    def _min_or_none(items: Sequence[Mapping[str, Any]], key: str) -> float | None:
        return min(float(r[key]) for r in items) if items else None

    trunk_diff = [*trunk, *diff]
    return {
        "n_trunk_layers": len(trunk),
        "n_diffusion_layers": len(diff),
        "n_conf_init": len(conf_init),
        "n_confidence_layers": len(conf),
        "trunk_max_diag_rel_rmse": _max_or_none(trunk, "diag_rel_rmse"),
        "trunk_max_orbit_rel_rmse": _max_or_none(trunk, "orbit_rel_rmse"),
        "trunk_final_orbit_rel_rmse": float(trunk[-1]["orbit_rel_rmse"]) if trunk else None,
        "trunk_min_exact_match_frac": _min_or_none(trunk, "exact_match_frac"),
        "diffusion_max_diag_rel_rmse": _max_or_none(diff, "diag_rel_rmse"),
        "diffusion_max_orbit_rel_rmse": _max_or_none(diff, "orbit_rel_rmse"),
        "diffusion_min_exact_match_frac": _min_or_none(diff, "exact_match_frac"),
        "trunk_diff_max_orbit_rel_rmse": _max_or_none(trunk_diff, "orbit_rel_rmse"),
        "conf_init_diag_rel_rmse": float(conf_init[0]["diag_rel_rmse"]) if conf_init else None,
        "conf_init_orbit_rel_rmse": float(conf_init[0]["orbit_rel_rmse"]) if conf_init else None,
        "conf_init_exact_match_frac": float(conf_init[0]["exact_match_frac"]) if conf_init else None,
        "confidence_max_diag_rel_rmse": _max_or_none(conf, "diag_rel_rmse"),
        "confidence_max_orbit_rel_rmse": _max_or_none(conf, "orbit_rel_rmse"),
        "confidence_final_orbit_rel_rmse": float(conf[-1]["orbit_rel_rmse"]) if conf else None,
        "confidence_min_exact_match_frac": _min_or_none(conf, "exact_match_frac"),
    }


def _make_provenance_rows(
    layers: Sequence[Mapping[str, Any]],
    *,
    commit: str,
    gpu_name: str,
    case_name: str,
    layout: BlockTableLayout,
    mode: str,
    execution: str,
    recycles: int,
    steps: int,
    samples: int,
    seed: int,
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for layer in layers:
        rows.append({
            "commit": commit,
            "gpu_name": gpu_name,
            "case": case_name,
            "m_copies": int(layout.m),
            "unit_len": int(layout.unit_len),
            "n_valid": int(layout.n_valid),
            "n_pad": int(layout.n_pad),
            "mode": mode,
            "execution": execution,
            "recycles": int(recycles),
            "steps": int(steps),
            "samples": int(samples),
            "seed": int(seed),
            **layer,
        })
    return rows


@torch.no_grad()
def _probe_diffusion_static_layers(
    static: af3_dm.DiffusionStatic,
    transformer_scope: ParamScope,
    layout: BlockTableLayout,
    *,
    exact_tol: float,
    max_rows: int | None,
    eval_device: torch.device,
    attention_backend: str | None,
    token_bias_projection: str | None,
) -> list[dict[str, Any]]:
    """Measure inter-copy symmetry for every Diffusion bias ``L`` layer ``0..23``."""
    out: list[dict[str, Any]] = []
    if static.token_pair_logits is not None:
        layer_idx = 0
        for sb_logits in static.token_pair_logits:
            # sb_logits shape: [super_block_size, num_head, N, N]
            for b in range(int(sb_logits.shape[0])):
                metrics = compute_pair_symmetry_metrics(
                    sb_logits[b],
                    layout,
                    channels_first=True,
                    exact_tol=exact_tol,
                    max_rows=max_rows,
                    eval_device=eval_device,
                )
                out.append({"phase": "diffusion", "layer_idx": layer_idx, **metrics})
                layer_idx += 1
        return out

    if static.token_logits_host is not None:
        _sync_cuda(eval_device)
        stack = static.token_logits_host
        num_layers = af3_dm.NUM_BLOCKS
        num_heads = stack.count // num_layers
        vals = stack.values()  # [num_layers * num_heads, N, N] CPU view
        for layer_idx in range(num_layers):
            layer_view = vals[layer_idx * num_heads : (layer_idx + 1) * num_heads]
            metrics = compute_pair_symmetry_metrics(
                layer_view,
                layout,
                channels_first=True,
                exact_tol=exact_tol,
                max_rows=max_rows,
                eval_device=eval_device,
            )
            out.append({"phase": "diffusion", "layer_idx": layer_idx, **metrics})
        return out

    if static.token_pair_act is not None:
        num_super = af3_dm.NUM_BLOCKS // af3_dm.SUPER_BLOCK_SIZE
        layer_idx = 0
        for sb in range(num_super):
            proj = af3_dm.super_block_projection(
                transformer_scope,
                static.token_pair_act,
                sb,
                token_bias_projection=token_bias_projection,
                backend=attention_backend,
            )  # [N, N, super_block_size, num_head]
            for b in range(int(proj.shape[2])):
                metrics = compute_pair_symmetry_metrics(
                    proj[:, :, b, :],
                    layout,
                    channels_first=False,
                    exact_tol=exact_tol,
                    max_rows=max_rows,
                    eval_device=eval_device,
                )
                out.append({"phase": "diffusion", "layer_idx": layer_idx, **metrics})
                layer_idx += 1
            del proj
        return out

    raise RuntimeError("DiffusionStatic contains neither token_pair_logits, token_logits_host, nor token_pair_act")


@torch.no_grad()
def probe_af3_case_mode(
    params: OfficialParams,
    config: OfficialAF3Config,
    batch: Mapping[str, torch.Tensor],
    *,
    case_name: str,
    mode: str,
    recycles: int = 10,
    steps: int = 200,
    samples: int = 1,
    seed: int = 1,
    backend: str = "auto",
    dtype: torch.dtype = torch.bfloat16,
    diffusion_cache_dtype: torch.dtype | None = None,
    execution: str = "auto",
    band_rows: int = 64,
    trimul_band: int = 256,
    max_rows: int | None = None,
    exact_tol: float = DEFAULT_EXACT_TOL,
    cuda_graph: bool = False,
    device: torch.device | str | None = None,
    commit: str | None = None,
    gpu_name: str | None = None,
    trunk_only: bool = False,
    dump_heatmap_npz: Path | None = None,
    heatmap_grid_bins: int = DEFAULT_HEATMAP_GRID_BINS,
    pdb_id: str | None = None,
) -> dict[str, Any]:
    """Run one read-only AF3 symmetry trace across Trunk, Diffusion bias ``L``, and Confidence."""
    if mode not in VALID_MODES:
        raise ValueError(f"mode must be one of {VALID_MODES}, got {mode!r}")
    if recycles < 0:
        raise ValueError(f"recycles must be >= 0, got {recycles}")
    if steps < 1:
        raise ValueError(f"steps must be >= 1, got {steps}")
    if samples < 1:
        raise ValueError(f"samples must be >= 1, got {samples}")
    if int(heatmap_grid_bins) < 1:
        raise ValueError(f"heatmap_grid_bins must be >= 1, got {heatmap_grid_bins}")

    dump_heatmap_path = None if dump_heatmap_npz is None else Path(dump_heatmap_npz)
    dtype_name = str(dtype).removeprefix("torch.")

    dev = torch.device(batch["seq_mask"].device if device is None else device)
    eff_backend = _resolve_backend(backend, dev)
    eff_commit = _git_commit() if commit is None else commit
    eff_gpu_name = (
        (torch.cuda.get_device_name(dev) if dev.type == "cuda" and torch.cuda.is_available() else "cpu")
        if gpu_name is None
        else gpu_name
    )

    layout = detect_block_table(
        batch["asym_id"],
        batch["entity_id"],
        batch["sym_id"],
        valid_mask=batch["seq_mask"],
        device="cpu",
        use_cyclic_relsym=True,
    )
    if not layout.is_virtual:
        raise ValueError(
            f"case {case_name!r} is not multi-copy symmetric (mode={layout.mode!r}, m={layout.m}, "
            f"entity_copy_counts={layout.entity_copy_counts})"
        )

    eff_exec = _resolve_execution(execution, layout.n_pad, dev)
    use_stream = eff_exec == "stream"
    use_offload_template = use_stream or (dev.type == "cuda" and layout.n_pad >= 2048)
    eff_diff_cache_dtype = (
        (torch.bfloat16 if dev.type == "cuda" else dtype)
        if diffusion_cache_dtype is None
        else diffusion_cache_dtype
    )
    use_offload_whole_diff = use_stream or (dev.type == "cuda")
    use_host_logits = use_stream

    precision = PrecisionPolicy("official") if dtype == torch.bfloat16 else PrecisionPolicy("fp32")
    fast_policy = FastPolicy(
        backend=eff_backend,
        dtype=dtype,
        band_rows=band_rows,
        trimul_band_rows=trimul_band,
    )
    model = AF3Model(
        params,
        config,
        precision,
        fast_policy=fast_policy,
        offload_whole_template=use_offload_template,
        offload_whole_trunk=use_stream,
        offload_whole_chained=use_stream,
    )

    layers: list[dict[str, Any]] = []
    diagnostics: dict[str, Any] = {
        "raw_target_feat_copy_rmse": None,
        "target_feat_copy_rmse": None,
        "trunk_init": None,
        "diffusion_static_calls": 0,
        "confidence_sample_idx": 0,
        "heatmap_npz": None,
        "heatmap_summary": None,
    }
    state: dict[str, int] = {"trunk_pass": 0, "conf_call": 0}
    orig_pf_stack = model.trunk_ops.pairformer_stack

    @torch.no_grad()
    def _hooked_pairformer_stack(
        p_params: OfficialParams,
        pair: torch.Tensor | BandStream,
        single: torch.Tensor,
        pair_mask: torch.Tensor,
        seq_mask: torch.Tensor,
        *,
        scope: str = af3_trunk.TRUNK_PAIRFORMER_SCOPE,
        num_layers: int | None = None,
    ):
        is_trunk = scope == af3_trunk.TRUNK_PAIRFORMER_SCOPE
        is_conf = scope == af3_trunk.CONFIDENCE_PAIRFORMER_SCOPE

        record_phase: str | None = None
        if is_trunk:
            pass_idx = state["trunk_pass"]
            state["trunk_pass"] = pass_idx + 1
            if pass_idx == recycles:
                record_phase = "trunk"
        elif is_conf:
            sample_idx = state["conf_call"]
            state["conf_call"] = sample_idx + 1
            if sample_idx == 0:
                record_phase = "confidence"

        if record_phase is None:
            return orig_pf_stack(p_params, pair, single, pair_mask, seq_mask, scope=scope, num_layers=num_layers)

        blocks = [
            af3_fast_trunk.pairformer_block(ParamScope(p_params, scope, layer), single=True)
            for layer in af3_trunk._layers(p_params, scope, num_layers)
        ]

        # Record pre-block-0 state (trunk_init in diagnostics; conf_init as first Confidence row).
        init_metrics = compute_pair_symmetry_metrics(
            pair,
            layout,
            channels_first=False,
            exact_tol=exact_tol,
            max_rows=max_rows,
            eval_device=dev,
        )
        if record_phase == "trunk":
            diagnostics["trunk_init"] = init_metrics
        else:
            layers.append({"phase": "conf_init", "layer_idx": 0, **init_metrics})

        def _maybe_dump_heatmap(pair_obj: torch.Tensor | BandStream, layer_idx: int) -> None:
            if record_phase != "trunk" or layer_idx != len(blocks) - 1 or dump_heatmap_path is None:
                return
            artifact = extract_pair_heatmap_artifact(
                pair_obj,
                layout,
                entity_id=batch["entity_id"],
                asym_id=batch.get("asym_id"),
                valid_mask=batch.get("seq_mask"),
                heatmap_grid_bins=int(heatmap_grid_bins),
                eval_device=dev,
                case=case_name,
                pdb_id=pdb_id,
                mode=mode,
                phase="trunk",
                layer_idx=layer_idx,
                recycles=int(recycles),
                seed=int(seed),
                dtype=dtype_name,
                execution=eff_exec,
                commit=eff_commit,
                gpu_name=eff_gpu_name,
            )
            written = save_pair_heatmap_npz(dump_heatmap_path, artifact)
            meta = artifact["metadata"]
            diagnostics["heatmap_npz"] = str(written)
            diagnostics["heatmap_summary"] = {
                "layer_idx": meta["layer_idx"],
                "bins_per_unit": meta["bins_per_unit"],
                "grid_size": meta["grid_size"],
                "pc1_explained_var_ratio": meta["pc1_explained_var_ratio"],
                "pc1_asymmetry_ratio": meta["pc1_asymmetry_ratio"],
                "orbit_rel_rmse": meta["orbit_rel_rmse"],
                "non_row0_max_rel_rmse": meta["non_row0_max_rel_rmse"],
                "non_row0_mean_rel_rmse": meta["non_row0_mean_rel_rmse"],
            }

        if isinstance(pair, BandStream):
            trunk_host._check(pair, fast_policy, use_stream)
            single_w = working_copy(single, fast_policy.single_track_dtype, inplace=False)
            operands: list[Any] = []
            for k, blk_w in enumerate(blocks):
                if not use_stream:
                    single_w = trunk_host._pairformer_iteration(
                        blk_w, pair, pair_mask, single_w, seq_mask, fast_policy, af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
                    )
                else:
                    next_w = blocks[k + 1] if k + 1 < len(blocks) else None
                    single_w = trunk_host._pairformer_iteration_chained(
                        blk_w,
                        pair,
                        pair_mask,
                        single_w,
                        seq_mask,
                        fast_policy,
                        af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
                        operands=operands,
                        next_w=next_w,
                    )
                blk_metrics = compute_pair_symmetry_metrics(
                    pair,
                    layout,
                    channels_first=False,
                    exact_tol=exact_tol,
                    max_rows=max_rows,
                    eval_device=dev,
                )
                layers.append({"phase": record_phase, "layer_idx": k, **blk_metrics})
                _maybe_dump_heatmap(pair, k)
            return pair, single_w

        pair_w = working_copy(pair, fast_policy.dtype, inplace=True)
        single_w = working_copy(single, fast_policy.single_track_dtype, inplace=False)
        for k, blk_w in enumerate(blocks):
            pair_w, single_w = trunk_gpu._pairformer_iteration(
                blk_w, pair_w, pair_mask, single_w, seq_mask, fast_policy, af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
            )
            blk_metrics = compute_pair_symmetry_metrics(
                pair_w,
                layout,
                channels_first=False,
                exact_tol=exact_tol,
                max_rows=max_rows,
                eval_device=dev,
            )
            layers.append({"phase": record_phase, "layer_idx": k, **blk_metrics})
            _maybe_dump_heatmap(pair_w, k)
        return pair_w, single_w

    model.trunk_ops = dataclasses.replace(model.trunk_ops, pairformer_stack=_hooked_pairformer_stack)

    orig_diffusion_static = af3_dm.diffusion_static

    @torch.no_grad()
    def _hooked_diffusion_static(p, batch_in, embeddings_in, **kwargs):
        static = orig_diffusion_static(p, batch_in, embeddings_in, **kwargs)
        diagnostics["diffusion_static_calls"] = int(diagnostics["diffusion_static_calls"]) + 1
        head_scope = ParamScope(p, af3_dm.HEAD_SCOPE) if isinstance(p, OfficialParams) else p
        diff_layers = _probe_diffusion_static_layers(
            static,
            head_scope.child("transformer"),
            layout,
            exact_tol=exact_tol,
            max_rows=max_rows,
            eval_device=dev,
            attention_backend=kwargs.get("attention_backend"),
            token_bias_projection=kwargs.get("token_bias_projection"),
        )
        layers.extend(diff_layers)
        return static

    patches: list[tuple[Any, str, Any]] = [(af3_dm, "diffusion_static", _hooked_diffusion_static)]
    if mode in ("cyclic_relpos", "canonical_dedup"):
        patches.extend(build_cyclic_relpos_patches(layout))

    phase_seconds: dict[str, float] = {}
    phase_peaks_alloc: dict[str, float | None] = {}
    phase_peaks_res: dict[str, float | None] = {}
    coords_finite: bool | None = None if trunk_only else False

    _reset_peaks(dev)
    t_all0 = time.perf_counter()

    with _patched_attrs(patches):
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        gathers = model.atom_gathers(batch)

        t0 = time.perf_counter()
        target_feat = model.create_target_feat(batch, gathers=gathers)
        raw_tf_rmse = float(copy_consistency_rmse(target_feat, layout))
        diagnostics["raw_target_feat_copy_rmse"] = raw_tf_rmse
        if mode == "canonical_dedup":
            target_feat = expand_unit_to_1d(project_1d_to_unit(target_feat, layout), layout)
            diagnostics["target_feat_copy_rmse"] = float(copy_consistency_rmse(target_feat, layout))
        else:
            diagnostics["target_feat_copy_rmse"] = raw_tf_rmse
        embeddings = model.run_trunk(
            batch,
            target_feat=target_feat,
            num_recycles=recycles,
            generator=gen,
            gathers=gathers,
        )
        try:
            _sync_cuda(dev)
            phase_seconds["trunk"] = round(time.perf_counter() - t0, 4)
            phase_peaks_alloc["trunk"], phase_peaks_res["trunk"] = _peaks_gib(dev)
            _reset_peaks(dev)

            if trunk_only:
                coords_finite = None
            else:
                sampling_kwargs: dict[str, Any] = {
                    "num_steps": steps,
                    "num_samples": samples,
                    "generator": gen,
                    "attention_backend": eff_backend,
                    "token_bias_projection": "triton",
                    "band_rows": band_rows,
                    "offload_whole": use_offload_whole_diff,
                    "cache_dtype": eff_diff_cache_dtype,
                    "host_logits": use_host_logits,
                    "cuda_graph": bool(cuda_graph and dev.type == "cuda" and steps > 1),
                }
                if gathers is not None:
                    sampling_kwargs["gathers"] = gathers

                t1 = time.perf_counter()
                diff_out = model.sample_diffusion(batch, embeddings, **sampling_kwargs)
                _sync_cuda(dev)
                phase_seconds["diffusion"] = round(time.perf_counter() - t1, 4)
                phase_peaks_alloc["diffusion"], phase_peaks_res["diffusion"] = _peaks_gib(dev)
                _reset_peaks(dev)

                coords_finite = bool(diff_out["atom_positions"].isfinite().all().item())
                restore_pair(embeddings, embeddings["single"].device)

                t2 = time.perf_counter()
                conf_out = model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                _sync_cuda(dev)
                phase_seconds["confidence"] = round(time.perf_counter() - t2, 4)
                phase_peaks_alloc["confidence"], phase_peaks_res["confidence"] = _peaks_gib(dev)
                del diff_out, conf_out
        finally:
            close_pair(embeddings)

    wall_s = round(time.perf_counter() - t_all0, 4)
    for g_step, entry in enumerate(layers):
        entry["global_step"] = g_step

    alloc_vals = [v for v in phase_peaks_alloc.values() if v is not None]
    res_vals = [v for v in phase_peaks_res.values() if v is not None]

    provenance_rows = _make_provenance_rows(
        layers,
        commit=eff_commit,
        gpu_name=eff_gpu_name,
        case_name=case_name,
        layout=layout,
        mode=mode,
        execution=eff_exec,
        recycles=recycles,
        steps=steps,
        samples=samples,
        seed=seed,
    )

    return {
        "case": case_name,
        "mode": mode,
        "status": "ok",
        "trunk_only": bool(trunk_only),
        "heatmap_npz": diagnostics["heatmap_npz"],
        "execution": eff_exec,
        "backend": eff_backend,
        "dtype": dtype_name,
        "diffusion_cache_dtype": str(eff_diff_cache_dtype).removeprefix("torch."),
        "m_copies": int(layout.m),
        "unit_len": int(layout.unit_len),
        "n_valid": int(layout.n_valid),
        "n_pad": int(layout.n_pad),
        "entity_copy_counts": {str(k): int(v) for k, v in layout.entity_copy_counts.items()},
        "recycles": int(recycles),
        "steps": int(steps),
        "samples": int(samples),
        "seed": int(seed),
        "exact_tol": float(exact_tol),
        "wall_s": wall_s,
        "phase_seconds": phase_seconds,
        "phase_peak_allocated_gib": phase_peaks_alloc,
        "phase_peak_reserved_gib": phase_peaks_res,
        "peak_allocated_gib": max(alloc_vals) if alloc_vals else None,
        "peak_reserved_gib": max(res_vals) if res_vals else None,
        "active_pinned_bytes_after": active_pinned_bytes(),
        "coords_finite": coords_finite,
        "diagnostics": diagnostics,
        "summary": _summarize_layers(layers),
        "layers": layers,
        "rows": provenance_rows,
    }


# ------------------------------------------------------------------ CLI & Driver


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Read-only per-layer inter-copy 2D pair symmetry probe for AlphaFold 3.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--cases",
        default="4k_10fd",
        help="Comma-separated prepared case names (e.g. '4k_10fd', '2k_30gd,4k_10fd,8k_8vb4')",
    )
    p.add_argument("--input", type=Path, default=None, help="Explicit AF3 batch path (.pkl.zst), overrides --cases")
    p.add_argument("--case-name", default=None, help="Case label used when --input is given")
    p.add_argument("--prepared-dir", type=Path, default=DEFAULT_PREPARED_DIR, help="Prepared input root")
    p.add_argument("--extra-prepared-dirs", default="", help="Optional extra prepared roots (comma/colon separated)")
    p.add_argument("--weights", type=Path, default=None, help="AF3 weights path (defaults to STREAMFOLD_AF3_WEIGHTS)")
    p.add_argument(
        "--mode",
        default="both",
        help=(
            "Symmetry mode(s): 'raw', 'cyclic_relpos', 'canonical_dedup', "
            "'both' (raw,cyclic_relpos), 'all', or comma-separated valid modes"
        ),
    )
    p.add_argument("--recycles", type=int, default=10, help="Number of trunk recycles (10 => 11 passes)")
    p.add_argument("--steps", type=int, default=200, help="Number of diffusion denoising steps")
    p.add_argument("--samples", type=int, default=1, help="Number of diffusion samples")
    p.add_argument("--seed", type=int, default=1, help="Shared PRNG seed across modes")
    p.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu", help="Target torch device")
    p.add_argument("--backend", choices=BACKEND_CHOICES, default="auto", help="Attention and kernel backend")
    p.add_argument("--dtype", choices=DTYPE_CHOICES, default="bf16", help="Trunk & confidence pair dtype")
    p.add_argument(
        "--diffusion-cache-dtype",
        choices=DIFF_CACHE_DTYPE_CHOICES,
        default="auto",
        help="Diffusion bias L cache dtype ('auto' -> bf16 on CUDA, matches --dtype on CPU)",
    )
    p.add_argument(
        "--execution",
        choices=EXECUTION_MODES,
        default="auto",
        help="Memory residency: auto (gpu for N<=4096, stream for N>4096), gpu, or stream",
    )
    p.add_argument("--band-rows", type=int, default=64, help="Pair-row band size")
    p.add_argument("--trimul-band", type=int, default=256, help="Triangle-multiplication band size")
    p.add_argument(
        "--max-rows",
        type=int,
        default=0,
        help="Optional stratified local row cap per layer (0 => exact full grid over all L rows)",
    )
    p.add_argument("--exact-tol", type=float, default=DEFAULT_EXACT_TOL, help="Tolerance for exact_match_frac")
    p.add_argument("--cuda-graph", action="store_true", help="Capture denoiser CUDA graph during diffusion sampling")
    p.add_argument(
        "--trunk-only",
        action="store_true",
        help="Run only Trunk (layers 0..47) and skip Diffusion sampling and Confidence heads",
    )
    p.add_argument(
        "--dump-heatmap-npz",
        type=Path,
        default=None,
        help="Optional .npz output path for final Trunk layer 2D flat/permuted activation & cyclic block-RMSE maps",
    )
    p.add_argument(
        "--heatmap-grid-bins",
        type=int,
        default=DEFAULT_HEATMAP_GRID_BINS,
        help="Target downsampled grid size G for heatmap export (rounded to M * bins_per_unit)",
    )
    p.add_argument(
        "--resume",
        action="store_true",
        help=(
            "If --out-json exists, load completed 'ok' runs/rows, skip matching (case, mode, "
            "recycles, steps, samples, seed, trunk_only) pairs, and atomically write merged outputs"
        ),
    )
    p.add_argument("--out-json", type=Path, default=None, help="Output JSON report path")
    p.add_argument("--out-csv", type=Path, default=None, help="Output flat CSV path")
    return p


def _parse_extra_dirs(spec: str) -> list[Path]:
    if not spec:
        return []
    return [Path(tok.strip()) for tok in spec.replace(",", ":").split(":") if tok.strip()]


def _resolve_inputs(args: argparse.Namespace) -> list[tuple[str, Path]]:
    if args.input is not None:
        in_path = Path(args.input)
        label = args.case_name or (in_path.parent.name if in_path.name == "af3_batch.pkl.zst" else in_path.stem)
        return [(label, in_path)]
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


def run_probe(args: argparse.Namespace) -> dict[str, Any]:
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError(f"--device {args.device!r} requested, but CUDA is unavailable")

    eff_backend = _resolve_backend(args.backend, device)
    dtype = _parse_dtype(args.dtype)
    dtype_name = str(dtype).removeprefix("torch.")
    diff_cache_dtype = None if args.diffusion_cache_dtype == "auto" else _parse_dtype(args.diffusion_cache_dtype)
    modes = _resolve_modes(args.mode)
    inputs = _resolve_inputs(args)
    trunk_only = bool(getattr(args, "trunk_only", False))
    dump_heatmap_base = getattr(args, "dump_heatmap_npz", None)
    heatmap_grid_bins = int(getattr(args, "heatmap_grid_bins", DEFAULT_HEATMAP_GRID_BINS))
    if heatmap_grid_bins < 1:
        raise ValueError(f"heatmap_grid_bins must be >= 1, got {heatmap_grid_bins}")
    total_requested_runs = len(inputs) * len(modes)

    commit = _git_commit()
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    existing_runs: list[dict[str, Any]] = []
    existing_rows: list[dict[str, Any]] = []
    if args.resume and args.out_json is not None and args.out_json.is_file():
        existing_runs, existing_rows = _load_resume_state(args.out_json)

    doc: dict[str, Any] = {
        "probe": "virtualfold_layer_symmetry_probe",
        "commit": commit,
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "device": str(device),
        "backend": eff_backend,
        "dtype": dtype_name,
        "diffusion_cache_dtype": (
            str(torch.bfloat16 if device.type == "cuda" else dtype).removeprefix("torch.")
            if diff_cache_dtype is None
            else str(diff_cache_dtype).removeprefix("torch.")
        ),
        "execution_policy": args.execution,
        "trunk_only": trunk_only,
        "dump_heatmap_npz": str(dump_heatmap_base) if dump_heatmap_base is not None else None,
        "heatmap_grid_bins": heatmap_grid_bins,
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "seed": int(args.seed),
        "exact_tol": float(args.exact_tol),
        "max_rows": int(args.max_rows),
        "modes": _ordered_unique([*[str(r["mode"]) for r in existing_runs if "mode" in r], *modes]),
        "cases": _ordered_unique([*[str(r["case"]) for r in existing_runs if "case" in r], *[name for name, _ in inputs]]),
        "runs": existing_runs,
        "rows": existing_rows,
    }

    pending_by_case: list[tuple[str, Path, list[str]]] = []
    for case_name, bpath in inputs:
        case_pending: list[str] = []
        for mode in modes:
            heatmap_target = _resolve_heatmap_npz_path(
                dump_heatmap_base,
                case_name=case_name,
                mode=mode,
                total_runs=total_requested_runs,
            )
            completed = args.resume and _is_completed_resume_entry(
                doc["runs"],
                doc["rows"],
                case_name=case_name,
                mode=mode,
                recycles=int(args.recycles),
                steps=int(args.steps),
                samples=int(args.samples),
                seed=int(args.seed),
                dtype_name=dtype_name,
                trunk_only=trunk_only,
            )
            if completed and (heatmap_target is None or heatmap_target.is_file()):
                print(
                    f"[LayerSymProbe] SKIP (resume) case={case_name} mode={mode} trunk_only={int(trunk_only)} "
                    f"recycles={args.recycles} steps={args.steps} samples={args.samples} seed={args.seed}",
                    flush=True,
                )
            else:
                case_pending.append(mode)
        if case_pending:
            pending_by_case.append((case_name, bpath, case_pending))

    if not pending_by_case:
        if args.out_csv is not None and not args.out_csv.is_file():
            _write_csv_atomic(args.out_csv, doc["rows"])
        return doc

    weights_path = e2e_driver._resolve_weights_path("af3", args.weights, synthetic=False)
    if weights_path is None:
        raise FileNotFoundError("AF3 weights required: pass --weights or set STREAMFOLD_AF3_WEIGHTS")

    ns = argparse.Namespace(model="af3", weights=args.weights, seed=int(args.seed))
    params, config = e2e_driver._load_model_params(ns, device, weights_path)

    for case_name, bpath, case_modes in pending_by_case:
        batch, _tokens, _src = e2e_driver._load_batch_from_path("af3", bpath, device)
        for mode in case_modes:
            heatmap_target = _resolve_heatmap_npz_path(
                dump_heatmap_base,
                case_name=case_name,
                mode=mode,
                total_runs=total_requested_runs,
            )
            print(
                f"[LayerSymProbe] START case={case_name} mode={mode} trunk_only={int(trunk_only)} "
                f"recycles={args.recycles} steps={args.steps} samples={args.samples}"
                + (f" heatmap_npz={heatmap_target}" if heatmap_target is not None else ""),
                flush=True,
            )
            try:
                run_res = probe_af3_case_mode(
                    params,
                    config,
                    batch,
                    case_name=case_name,
                    mode=mode,
                    recycles=int(args.recycles),
                    steps=int(args.steps),
                    samples=int(args.samples),
                    seed=int(args.seed),
                    backend=eff_backend,
                    dtype=dtype,
                    diffusion_cache_dtype=diff_cache_dtype,
                    execution=args.execution,
                    band_rows=int(args.band_rows),
                    trimul_band=int(args.trimul_band),
                    max_rows=None if int(args.max_rows) <= 0 else int(args.max_rows),
                    exact_tol=float(args.exact_tol),
                    cuda_graph=bool(args.cuda_graph),
                    device=device,
                    commit=commit,
                    gpu_name=gpu_name,
                    trunk_only=trunk_only,
                    dump_heatmap_npz=heatmap_target,
                    heatmap_grid_bins=heatmap_grid_bins,
                )
                run_rows = run_res.pop("rows")
                _upsert_run_and_rows(doc, case_name, mode, run_res, run_rows)
                sm = run_res["summary"]
                diag = run_res["diagnostics"]
                print(
                    f"[LayerSymProbe] DONE case={case_name} mode={mode} trunk_only={int(trunk_only)} "
                    f"exec={run_res['execution']} M={run_res['m_copies']} L={run_res['unit_len']} "
                    f"wall={run_res['wall_s']}s peak={run_res['peak_allocated_gib']}GiB "
                    f"raw_tf_rmse={_fmt_opt_float(diag['raw_target_feat_copy_rmse'])} "
                    f"tf_rmse={_fmt_opt_float(diag['target_feat_copy_rmse'])} "
                    f"trunk_max_orb={_fmt_opt_float(sm['trunk_max_orbit_rel_rmse'])} "
                    f"diff_max_orb={_fmt_opt_float(sm['diffusion_max_orbit_rel_rmse'])} "
                    f"conf_init_orb={_fmt_opt_float(sm['conf_init_orbit_rel_rmse'])} "
                    f"conf_max_orb={_fmt_opt_float(sm['confidence_max_orbit_rel_rmse'])}"
                    + (f" heatmap_npz={diag['heatmap_npz']}" if diag.get("heatmap_npz") else ""),
                    flush=True,
                )
            except torch.cuda.OutOfMemoryError as exc:
                _upsert_run_and_rows(
                    doc,
                    case_name,
                    mode,
                    {"case": case_name, "mode": mode, "status": "oom", "error": str(exc)},
                    [],
                )
                print(f"[LayerSymProbe] OOM case={case_name} mode={mode}: {exc}", flush=True)
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            if args.out_json is not None:
                _write_json_atomic(args.out_json, doc)
            if args.out_csv is not None:
                _write_csv_atomic(args.out_csv, doc["rows"])
        del batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return doc


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    doc = run_probe(args)
    if args.out_json is None and args.out_csv is None:
        summary_view = {k: v for k, v in doc.items() if k != "rows"}
        print(json.dumps(summary_view, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
