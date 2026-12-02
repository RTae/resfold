"""The status file of the gates, written by the StreamFold benchmarks.

The length-ceiling gate's driver (the status contract in ``benchmarks/fuse/ceiling_probe.py``)
reads one JSON object per run with the keys status, failure_class, stage, first_error_line,
allocated_peak_gib, reserved_peak_gib and coords_finite, and optionally peak_phase, compile_s, execute_s
and memory_stats. A failure is classified with that driver's own rules (``classify_line`` in
``ceiling_probe.py``), so every gate names a failure by one set of rules:
``torch.OutOfMemoryError`` is ``framework_oom``, and an allocation outside PyTorch's cache (a cuBLAS
or cuSOLVER handle, a raw cudaMalloc, "CUDA error: out of memory") is ``outside_allocator``.

Exit codes of a run: 0 a finished run (status ``fit``), 3 a memory failure of either class, 4
non-finite coordinates, 5 a refusal, 1 any other crash.

A refusal is status ``refused``, class ``refused``: ``--mode auto`` declined to run because no memory
table covers the run's GPU, sample count or settings (``src/models/af3/modes.py``). Nothing ran on
the GPU, so a refusal says nothing about memory. The ceiling gate's driver stops on it.
"""

import json
import subprocess
import sys
from pathlib import Path

import torch

REPO = next(p for p in Path(__file__).resolve().parents if (p / "pyproject.toml").is_file())
# The length-ceiling gate's classifier. It imports the standard library only.
CEILING_RULES = REPO / "benchmarks" / "fuse"
GIB = 2**30
EXIT_MEMORY = 3
EXIT_NONFINITE = 4
EXIT_REFUSED = 5
REFUSED = "refused"             # the status and the failure class of a refusal


def ceiling_rules():
    """``benchmarks/fuse/ceiling_probe.py``, so both gates name a failure by one set of rules."""
    sys.path.insert(0, str(CEILING_RULES))
    try:
        import ceiling_probe
    except ImportError as exc:
        raise SystemExit(f"cannot import ceiling_probe from {CEILING_RULES}: {exc}") from None
    finally:
        sys.path.remove(str(CEILING_RULES))
    return ceiling_probe


def failure_chain(exc):
    """The exception and the exceptions it wraps, as the MegaFold harness walked them.

    ``git show pre-root-move:megafold/scripts/fuse/profile_timeline_figure.py`` holds that harness.
    """
    seen = set()
    while exc is not None and id(exc) not in seen:
        seen.add(id(exc))
        yield exc
        exc = exc.__cause__ or exc.__context__


def classify(exc, rules) -> tuple[str, str]:
    """The failure class and the error line it was read from.

    Only a ``RuntimeError`` can be a memory failure, as in the MegaFold harness's ``_classify_one``.
    ``torch.OutOfMemoryError`` and ``torch.AcceleratorError`` are both ``RuntimeError``.
    """
    first = None
    for error in failure_chain(exc):
        lines = [ln for ln in str(error).splitlines() if ln.strip()]
        line = f"{type(error).__name__}: {lines[0] if lines else ''}"
        first = first or line
        if not isinstance(error, RuntimeError):
            continue
        if isinstance(error, torch.OutOfMemoryError):
            return "framework_oom", line
        failure_class = rules.classify_line(line, "pytorch")
        if failure_class in rules.MEMORY_CLASSES:
            return failure_class, line
    return "other", first


def gib_or_none(read):
    # after a CUDA error the context may be gone, and the counters with it
    try:
        return read() / GIB
    except Exception:
        return None


def memory_stats_or_none():
    """The allocator counters that the driver's stop rule 4 reads after a failure."""
    try:
        stats = torch.cuda.memory_stats()
    except Exception:
        return None
    keys = ("allocated_bytes.all.current", "reserved_bytes.all.current",
            "allocated_bytes.all.peak", "reserved_bytes.all.peak", "num_alloc_retries", "num_ooms",
            "inactive_split_bytes.all.current", "segment.all.current", "num_device_alloc", "num_device_free")
    return {key: stats.get(key) for key in keys}


def pool_summary():
    """Reserved memory by stream and pool from ``torch.cuda.memory_snapshot()``, in GiB.

    A CUDA graph allocates from a private pool, and a side stream cannot reuse the free blocks of another
    stream, so the split shows which of them holds reserved but unallocated memory.
    """
    try:
        segments = torch.cuda.memory_snapshot()
    except Exception:
        return None
    out: dict = {}
    for seg in segments:
        key = f"stream {seg.get('stream')} pool {tuple(seg.get('segment_pool_id', (0, 0)))}"
        row = out.setdefault(key, {"segments": 0, "reserved_gib": 0.0, "allocated_gib": 0.0,
                                   "largest_free_gib": 0.0})
        row["segments"] += 1
        row["reserved_gib"] += seg["total_size"] / GIB
        row["allocated_gib"] += seg["allocated_size"] / GIB
        free = [b["size"] for b in seg.get("blocks", []) if b.get("state") == "inactive"]
        if free:
            row["largest_free_gib"] = max(row["largest_free_gib"], max(free) / GIB)
    return out


def write_status(path: Path, **fields) -> None:
    """One JSON object with every key of the ceiling gate's status contract."""
    record = {"status": None, "failure_class": None, "stage": None, "first_error_line": None,
              "allocated_peak_gib": None, "reserved_peak_gib": None, "coords_finite": None}
    record.update(fields)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(record, indent=2) + "\n")
    tmp.replace(path)


def refuse(path: Path | None, message: str, **fields):
    """Stop a run that declines to start: status ``refused`` in ``path`` (when given), then exit 5.

    The caller removes any status file of an earlier run first, so the file always stands for this run.
    """
    if path is not None:
        write_status(Path(path), status=REFUSED, failure_class=REFUSED, stage="mode", first_error_line=message,
                     **fields)
    print(f"REFUSED: {message}", file=sys.stderr, flush=True)
    raise SystemExit(EXIT_REFUSED)


def commit() -> str:
    try:
        return subprocess.run(["git", "-C", str(REPO), "describe", "--always", "--dirty", "--abbrev=7"],
                              check=True, capture_output=True, text=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
