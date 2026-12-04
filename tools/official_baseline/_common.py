"""Shared utilities, provenance checks, CUDA timing, and unified schemas for official baselines.

Keep this module free of ``src/`` imports so every unmodified model environment (``AF3_PY``,
``B2_PY``, ``OF3_PY``, ``SCORE_PY``) can import it directly with standard library modules.
"""

from __future__ import annotations

import hashlib
import os
import statistics
import subprocess
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

SCHEMA_VERSION = 1
GIB = float(2**30)
REPO_ROOT = Path(__file__).resolve().parents[2]

EXIT_OK = 0
EXIT_ERROR = 1
EXIT_USAGE = 2
EXIT_OOM = 3
EXIT_NONFINITE = 4

OFFICIAL_SOURCES: dict[str, dict[str, Any]] = {
    "af3": {
        "submodule": "alphafold3",
        "path": "benchmarks-models/alphafold3",
        "program": "official-af3",
        "model": "af3",
        "release": "official",
        "url": "https://github.com/google-deepmind/alphafold3.git",
        "commit": "c0f97eda2f1f482fd94d3a38bece18c7069b4a5c",
        "default_precision": "official",
        "precisions": ("official", "fp32"),
        "default_recycles": 10,
        "default_samples": 5,
        "default_steps": 200,
    },
    "boltz2": {
        "submodule": "boltz2",
        "path": "benchmarks-models/boltz2",
        "program": "native-boltz2",
        "model": "boltz2",
        "release": "v2.2.1",
        "url": "https://github.com/jwohlwend/boltz.git",
        "commit": "cb04aeccdd480fd4db707f0bbafde538397fa2ac",
        "default_precision": "bf16-mixed",
        "precisions": ("bf16-mixed", "32-true"),
        "default_recycles": 3,
        "default_samples": 5,
        "default_steps": 200,
    },
    "openfold3": {
        "submodule": "openfold3",
        "path": "benchmarks-models/openfold3",
        "program": "native-openfold3",
        "model": "openfold3",
        "release": "0.4.3",
        "url": "https://github.com/aqlaboratory/openfold-3.git",
        "commit": "0bb17be5199846e806b6347b6e17c6249c88ff1b",
        "default_precision": "32-true",
        "precisions": ("32-true", "bf16-mixed"),
        "default_recycles": 3,
        "default_samples": 5,
        "default_steps": 200,
    },
    "bioir_boltz2": {
        "submodule": "bioir",
        "path": "benchmarks-models/bioir",
        "program": "bioir-boltz2",
        "model": "bioir_boltz2",
        "release": "0.2.2",
        "url": "https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime.git",
        "commit": "a7ab1d6455c2776a6f0f790da798555ac5d80bdb",
        "default_precision": "bf16-mixed",
        "precisions": ("bf16-mixed", "32-true"),
        "default_recycles": 3,
        "default_samples": 5,
        "default_steps": 200,
    },
    "bioir_openfold3": {
        "submodule": "bioir",
        "path": "benchmarks-models/bioir",
        "program": "bioir-openfold3",
        "model": "bioir_openfold3",
        "release": "0.2.2",
        "url": "https://github.com/NVIDIA-BioNeMo/BioNeMo-Inference-Runtime.git",
        "commit": "a7ab1d6455c2776a6f0f790da798555ac5d80bdb",
        "default_precision": "bf16-mixed",
        "precisions": ("bf16-mixed", "32-true"),
        "default_recycles": 3,
        "default_samples": 5,
        "default_steps": 200,
    },
}


def file_sha256(path: str | Path) -> str:
    """Return hex SHA-256 of ``path`` in 1 MiB blocks."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def resfold_commit(repo: Path = REPO_ROOT) -> str:
    """Return current resfold commit SHA, appending ``-dirty`` if tracked files are modified."""
    try:
        head = subprocess.run(
            ["git", "-C", str(repo), "rev-parse", "HEAD"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
            timeout=10,
        ).stdout.strip()
        return f"{head}-dirty" if dirty else head
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def verify_git_checkout(
    path: str | Path,
    expected_commit: str,
    *,
    allow_unpinned: bool = False,
) -> dict[str, Any]:
    """Verify git HEAD and clean tracked status when ``path/.git`` exists."""
    checkout = Path(path).resolve()
    if not checkout.exists():
        raise FileNotFoundError(f"Official model checkout does not exist: {checkout}")
    info: dict[str, Any] = {
        "path": str(checkout),
        "expected_commit": expected_commit,
        "git_present": (checkout / ".git").exists(),
        "commit": None,
        "dirty": None,
        "pinned_match": None,
    }
    if not info["git_present"]:
        return info
    head = subprocess.run(
        ["git", "-C", str(checkout), "rev-parse", "HEAD"],
        check=True,
        capture_output=True,
        text=True,
        timeout=15,
    ).stdout.strip()
    dirty = bool(
        subprocess.run(
            ["git", "-C", str(checkout), "status", "--porcelain", "--untracked-files=no"],
            check=True,
            capture_output=True,
            text=True,
            timeout=15,
        ).stdout.strip()
    )
    info["commit"] = head
    info["dirty"] = dirty
    info["pinned_match"] = head == expected_commit and not dirty
    if not allow_unpinned:
        if head != expected_commit:
            raise RuntimeError(
                f"Official checkout {checkout} is at {head}, expected pinned commit {expected_commit}"
            )
        if dirty:
            raise RuntimeError(f"Official checkout {checkout} has modified tracked files")
    return info


def resolve_source_dir(
    explicit: str | Path | None,
    repo_subpath: str,
    fallback: str | Path,
    expected_commit: str,
    *,
    allow_unpinned: bool = False,
    repo_root: Path = REPO_ROOT,
) -> tuple[Path, dict[str, Any]]:
    """Resolve official repo order: explicit -> initialized submodule -> fallback."""
    if explicit is not None:
        chosen = Path(explicit)
    else:
        sub = repo_root / repo_subpath
        if (sub / ".git").exists():
            chosen = sub
        else:
            chosen = Path(fallback)
    identity = verify_git_checkout(chosen, expected_commit, allow_unpinned=allow_unpinned)
    return Path(identity["path"]), identity


def has_output_conflict(path: str | Path) -> bool:
    """Return True if ``path`` is a symlink, file, or non-empty directory."""
    target = Path(path)
    return target.is_symlink() or (target.exists() and (not target.is_dir() or any(target.iterdir())))


def refuse_existing_dir(path: str | Path) -> Path:
    """Create ``path`` if absent; refuse non-empty directory, file, or symlink."""
    target = Path(path)
    if target.is_symlink() or (target.exists() and not target.is_dir()):
        raise FileExistsError(f"Refusing pre-existing non-directory output path: {target}")
    if target.exists() and any(target.iterdir()):
        raise FileExistsError(f"Refusing non-empty pre-existing output directory: {target}")
    target.mkdir(parents=True, exist_ok=True)
    return target


def short_tmp_dir(cache_root: Path, max_len: int = 48) -> Path:
    """Return a temp directory short enough for Linux AF_UNIX sockets (<= 107 bytes total)."""
    candidate = cache_root / "tmp"
    if len(str(candidate)) <= max_len:
        candidate.mkdir(parents=True, exist_ok=True)
        return candidate
    uid = os.getuid() if hasattr(os, "getuid") else 0
    fallback = Path("/tmp") / f"rf-ob-{uid}"
    fallback.mkdir(parents=True, exist_ok=True)
    return fallback


def snapshot_tensors(value: Any, devices: dict[tuple[Any, ...], Any], torch_mod: Any, key: tuple[Any, ...] = ()) -> Any:
    """Copy nested GPU tensors to CPU while remembering their source devices."""
    if torch_mod.is_tensor(value):
        devices[key] = value.device
        return value.detach().to("cpu", copy=True)
    if isinstance(value, dict):
        return {k: snapshot_tensors(v, devices, torch_mod, (*key, k)) for k, v in value.items()}
    if isinstance(value, list):
        return [snapshot_tensors(v, devices, torch_mod, (*key, i)) for i, v in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(snapshot_tensors(v, devices, torch_mod, (*key, i)) for i, v in enumerate(value))
    return value


def restore_tensors(value: Any, devices: dict[tuple[Any, ...], Any], torch_mod: Any, key: tuple[Any, ...] = ()) -> Any:
    """Restore nested CPU tensor snapshots onto their original devices."""
    if torch_mod.is_tensor(value):
        return value.to(devices[key], copy=True)
    if isinstance(value, dict):
        return {k: restore_tensors(v, devices, torch_mod, (*key, k)) for k, v in value.items()}
    if isinstance(value, list):
        return [restore_tensors(v, devices, torch_mod, (*key, i)) for i, v in enumerate(value)]
    if isinstance(value, tuple):
        return tuple(restore_tensors(v, devices, torch_mod, (*key, i)) for i, v in enumerate(value))
    return value


def write_json_atomic(path: str | Path, payload: Mapping[str, Any]) -> Path:
    """Write formatted JSON atomically via a PID-scoped temporary file."""
    out = Path(path)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.with_name(f".{out.name}.{os.getpid()}.tmp")
    tmp.write_text(json_dumps(payload), encoding="utf-8")
    tmp.replace(out)
    return out


def json_dumps(payload: Mapping[str, Any]) -> str:
    import json

    return json.dumps(payload, indent=2, sort_keys=True) + "\n"


def first_line_of(text: str) -> str:
    for line in str(text).splitlines():
        clean = line.strip()
        if clean:
            return clean[:500]
    return ""


def classify_exception(exc: BaseException) -> tuple[str, str, int]:
    """Return ``(failure_class, first_error_line, exit_code)`` from a Python exception."""
    name = type(exc).__name__
    msg = str(exc)
    line = first_line_of(msg) or name
    lower = f"{name} {msg}".lower()
    if any(
        token in lower
        for token in (
            "outofmemoryerror",
            "out of memory",
            "resource_exhausted",
            "cublas_status_alloc_failed",
            "cuda error: out of memory",
        )
    ):
        return "oom", line, EXIT_OOM
    if any(token in lower for token in ("nonfinite", "non-finite", "nan coordinate", "inf coordinate")):
        return "nonfinite", line, EXIT_NONFINITE
    if isinstance(exc, (FileNotFoundError, ImportError, ModuleNotFoundError)):
        return "setup", line, EXIT_ERROR
    return "error", line, EXIT_ERROR


def gpu_identity_from_torch(torch_mod: Any) -> dict[str, Any]:
    """Read current CUDA device identity using an already-imported PyTorch module."""
    if not torch_mod.cuda.is_available():
        return {"available": False}
    idx = torch_mod.cuda.current_device()
    props = torch_mod.cuda.get_device_properties(idx)
    info: dict[str, Any] = {
        "available": True,
        "index": int(idx),
        "name": str(props.name),
        "total_gib": round(float(props.total_memory) / GIB, 3),
        "torch_cuda": str(getattr(torch_mod.version, "cuda", None)),
    }
    try:
        info["pci_bus_id"] = torch_mod.cuda.get_device_pcibus_id(idx)
    except Exception:
        info["pci_bus_id"] = os.environ.get("SF_CARD_BUS")
    return info


def timing_summary(executions: Sequence[float], warmup: bool) -> dict[str, Any]:
    """Separate cold time (execution 0) from warm median and percentage spread."""
    times = [float(x) for x in executions]
    if not times:
        return {
            "cold_s": None,
            "warm_seconds": [],
            "warm_median_s": None,
            "warm_spread_pct": None,
            "executions_s": [],
        }
    cold_s = times[0]
    warm_seconds = times[1:] if warmup else []
    if warm_seconds:
        med = float(statistics.median(warm_seconds))
        if len(warm_seconds) >= 2:
            span = max(warm_seconds) - min(warm_seconds)
            spread_pct = (span / med * 100.0) if med > 0 else 0.0
        else:
            spread_pct = None
    else:
        med = None
        spread_pct = None
    return {
        "cold_s": cold_s,
        "warm_seconds": warm_seconds,
        "warm_median_s": med,
        "warm_spread_pct": spread_pct,
        "executions_s": times,
    }


def validate_finite_coordinates(torch_mod: Any, result: Any, coordinates_fn: Callable[[Any], Any]) -> None:
    tensors = coordinates_fn(result)
    if torch_mod.is_tensor(tensors):
        tensors = (tensors,)
    if not isinstance(tensors, (tuple, list)) or not tensors:
        raise ValueError("native forward produced no coordinate tensors")
    for tensor in tensors:
        if not torch_mod.is_tensor(tensor) or tensor.numel() == 0:
            raise ValueError("native forward produced empty or invalid coordinate tensor")
        if not bool(torch_mod.isfinite(tensor.detach().cpu()).all().item()):
            raise ValueError("native forward produced non-finite coordinates")


class CudaMeasurement:
    """Measure isolated GPU forward compute time and CUDA allocator peaks per forward."""

    def __init__(
        self,
        *,
        warmup: bool = False,
        repeats: int = 1,
        preserve_peak_across_internal_resets: bool = False,
        torch_mod: Any | None = None,
    ) -> None:
        if repeats < 1:
            raise ValueError(f"repeats must be >= 1, got {repeats}")
        if not warmup and repeats > 1:
            raise ValueError(f"repeats > 1 requires warmup=True, got repeats={repeats}")
        if torch_mod is None:
            import torch as torch_mod

        if not torch_mod.cuda.is_available():
            raise RuntimeError("CUDA GPU is required for official baseline timing")
        self.torch = torch_mod
        self.warmup = bool(warmup)
        self.repeats = int(repeats)
        self.preserve_peak_across_internal_resets = bool(preserve_peak_across_internal_resets)
        self.forwards: list[dict[str, Any]] = []
        self.error: tuple[str, str, int] | None = None

    def run(
        self,
        call: Callable[[], Any],
        coordinates_fn: Callable[[Any], Any],
        *,
        prepare: Callable[[], None] | None = None,
    ) -> Any:
        torch = self.torch
        total = 1 + self.repeats if self.warmup else 1
        result = None
        for idx in range(total):
            result = None
            if prepare is not None:
                prepare()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            high_alloc = 0
            high_resv = 0
            orig_reset = torch.cuda.reset_peak_memory_stats
            if self.preserve_peak_across_internal_resets:

                def _guarded_reset(*args: Any, **kwargs: Any) -> Any:
                    nonlocal high_alloc, high_resv
                    high_alloc = max(high_alloc, int(torch.cuda.max_memory_allocated(*args, **kwargs)))
                    high_resv = max(high_resv, int(torch.cuda.max_memory_reserved(*args, **kwargs)))
                    return orig_reset(*args, **kwargs)

                torch.cuda.reset_peak_memory_stats = _guarded_reset
            t0 = time.perf_counter()
            entry: dict[str, Any] = {"index": idx, "kind": "cold" if idx == 0 else "warm"}
            try:
                result = call()
                torch.cuda.synchronize()
                entry["execute_s"] = time.perf_counter() - t0
                peak_alloc = max(high_alloc, int(torch.cuda.max_memory_allocated()))
                peak_resv = max(high_resv, int(torch.cuda.max_memory_reserved()))
                entry["allocated_peak_gib"] = peak_alloc / GIB
                entry["reserved_peak_gib"] = peak_resv / GIB
                validate_finite_coordinates(torch, result, coordinates_fn)
                entry["coords_finite"] = True
            except BaseException as exc:
                self.error = classify_exception(exc)
                entry["coords_finite"] = False
                raise
            finally:
                if self.preserve_peak_across_internal_resets:
                    torch.cuda.reset_peak_memory_stats = orig_reset
                if "allocated_peak_gib" not in entry:
                    peak_alloc = max(high_alloc, int(torch.cuda.max_memory_allocated()))
                    peak_resv = max(high_resv, int(torch.cuda.max_memory_reserved()))
                    entry["allocated_peak_gib"] = peak_alloc / GIB
                    entry["reserved_peak_gib"] = peak_resv / GIB
                self.forwards.append(entry)
        return result

    def summary(self) -> dict[str, Any]:
        times = [float(f["execute_s"]) for f in self.forwards if "execute_s" in f]
        t_sum = timing_summary(times, warmup=self.warmup)
        allocs = [float(f["allocated_peak_gib"]) for f in self.forwards if f.get("allocated_peak_gib") is not None]
        resvs = [float(f["reserved_peak_gib"]) for f in self.forwards if f.get("reserved_peak_gib") is not None]
        warm_allocs = [
            float(f["allocated_peak_gib"])
            for f in self.forwards[1:]
            if f.get("allocated_peak_gib") is not None
        ]
        warm_resvs = [
            float(f["reserved_peak_gib"])
            for f in self.forwards[1:]
            if f.get("reserved_peak_gib") is not None
        ]
        return {
            "timing": t_sum,
            "peak_allocated_gib": max(allocs, default=None),
            "peak_reserved_gib": max(resvs, default=None),
            "cold_allocated_gib": allocs[0] if allocs else None,
            "cold_reserved_gib": resvs[0] if resvs else None,
            "warm_allocated_gib": max(warm_allocs, default=None) if self.warmup else None,
            "warm_reserved_gib": max(warm_resvs, default=None) if self.warmup else None,
            "forwards": self.forwards,
        }


def unified_memory_block(
    *,
    peak_allocated_gib: float | None = None,
    peak_reserved_gib: float | None = None,
    cold_allocated_gib: float | None = None,
    warm_allocated_gib: float | None = None,
    xla_peak_in_use_gib: float | None = None,
    xla_before_in_use_gib: float | None = None,
    xla_reserved_pool_gib: float | None = None,
    xla_reserved_source: str | None = None,
) -> dict[str, Any]:
    """Build memory dictionary keeping PyTorch allocator peaks distinct from XLA in-use peaks."""
    return {
        "peak_allocated_gib": peak_allocated_gib,
        "peak_reserved_gib": peak_reserved_gib,
        "cold_allocated_gib": cold_allocated_gib,
        "warm_allocated_gib": warm_allocated_gib,
        "xla_peak_in_use_gib": xla_peak_in_use_gib,
        "xla_before_in_use_gib": xla_before_in_use_gib,
        "xla_reserved_pool_gib": xla_reserved_pool_gib,
        "xla_reserved_source": xla_reserved_source,
    }


def unified_record(
    *,
    program: str,
    model: str,
    target: str,
    seed: int,
    status: str,
    failure_class: str | None,
    first_error_line: str | None,
    precision: str,
    allocator: str,
    memory_counter: str,
    memory_region: str,
    gpu: Mapping[str, Any],
    workload: Mapping[str, Any],
    tokens: int | None,
    padded_tokens: int | None,
    atoms: int | None,
    input_sha256: str | None,
    weights_path: str | None,
    weights_sha256: str | None,
    repo_root: str | None,
    official_repo: Mapping[str, Any],
    timing_s: Mapping[str, Any],
    memory_gib: Mapping[str, Any],
    coords_finite: bool | None,
    structures: Sequence[str],
    ranking_csv: str | None,
    runtime: Mapping[str, Any] | None = None,
    caveats: Sequence[str] = (),
) -> dict[str, Any]:
    return {
        "schema_version": SCHEMA_VERSION,
        "program": program,
        "model": model,
        "target": target,
        "seed": int(seed),
        "status": status,
        "failure_class": failure_class,
        "first_error_line": first_error_line,
        "precision": precision,
        "allocator": allocator,
        "memory_counter": memory_counter,
        "memory_region": memory_region,
        "gpu": dict(gpu),
        "workload": dict(workload),
        "tokens": tokens,
        "padded_tokens": padded_tokens,
        "atoms": atoms,
        "input_sha256": input_sha256,
        "weights_path": weights_path,
        "weights_sha256": weights_sha256,
        "resfold_commit": resfold_commit(Path(repo_root) if repo_root else REPO_ROOT),
        "official_repo": dict(official_repo),
        "timing_s": dict(timing_s),
        "memory_gib": dict(memory_gib),
        "coords_finite": coords_finite,
        "structures": [str(s) for s in structures],
        "ranking_csv": str(ranking_csv) if ranking_csv is not None else None,
        "runtime": dict(runtime) if runtime is not None else {},
        "caveats": list(caveats),
    }


def unified_status(record: Mapping[str, Any]) -> dict[str, Any]:
    mem = record["memory_gib"]
    ts = record["timing_s"]
    return {
        "schema_version": SCHEMA_VERSION,
        "program": record["program"],
        "model": record["model"],
        "target": record["target"],
        "seed": record["seed"],
        "status": record["status"],
        "failure_class": record["failure_class"],
        "first_error_line": record["first_error_line"],
        "precision": record["precision"],
        "allocator": record["allocator"],
        "memory_counter": record["memory_counter"],
        "allocated_peak_gib": mem.get("peak_allocated_gib"),
        "reserved_peak_gib": mem.get("peak_reserved_gib"),
        "xla_peak_in_use_gib": mem.get("xla_peak_in_use_gib"),
        "cold_s": ts.get("cold_s"),
        "warm_median_s": ts.get("warm_median_s"),
        "warm_spread_pct": ts.get("warm_spread_pct"),
        "coords_finite": record["coords_finite"],
    }
