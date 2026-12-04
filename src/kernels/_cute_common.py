"""Shared host helpers for CUTLASS CuTe DSL kernel launchers (``_*_cute.py``).

Mirrors ``src/kernels/_triton_common.py`` with zero top-level ``cutlass`` or
``cuda`` imports so public modules remain importable in CPU-only environments.
"""

from __future__ import annotations

import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import os
import sys
import tempfile
import threading
from collections.abc import Callable
from pathlib import Path
from typing import Any

import torch

CUTE_MIN_CAPABILITY = (9, 0)
DTYPE_BF16 = 0
DTYPE_FP16 = 1
DTYPE_FP32 = 2

_ORIG_IMPORT_MODULE = importlib.import_module
_VALIDATED_DEVICES: dict[tuple[Any, Any, int], tuple[int, int]] = {}
_CUDA_DRIVER_MOD: Any = None
_CU_STREAM_CACHE: dict[int, Any] = {}
_FILE_HASH_CACHE: dict[tuple[Path, int, int], str] = {}
_LOADED_BINARY_MODULES: list[Any] = []
_COMMON_SOURCE_FILES = (
    Path(__file__).resolve(),
    Path(__file__).resolve().with_name("_cute_dsl_primitives.py"),
    Path(__file__).resolve().with_name("constants.py"),
)


def ceil_div(a: int, b: int) -> int:
    """Return ceiling integer division ``ceil(a / b)`` for positive ``b``."""
    return (a + b - 1) // b


def is_cute_dsl_available() -> bool:
    """Return True if ``cutlass`` (``nvidia-cutlass-dsl``) is discoverable."""
    return importlib.util.find_spec("cutlass") is not None


def cute_dsl_version() -> str | None:
    """Return installed ``nvidia-cutlass-dsl`` package version, or None."""
    for pkg in ("nvidia-cutlass-dsl", "nvidia-cutlass-dsl-libs-cu13"):
        try:
            return importlib.metadata.version(pkg)
        except importlib.metadata.PackageNotFoundError:
            continue
    return None


def check_cute_device(device) -> tuple[int, int]:
    """Validate that ``device`` is a CUDA SM90+ (Hopper/Blackwell) GPU.

    Never falls back silently to CPU or another backend. Keeps ``SM90`` in
    diagnostic error messages for Hopper/Blackwell gate clarity.
    """
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and dev.index is not None:
        cache_key = (torch.cuda.get_device_capability, torch.cuda.is_available, dev.index)
        cached = _VALIDATED_DEVICES.get(cache_key)
        if cached is not None:
            return cached
    if dev.type != "cuda" or not torch.cuda.is_available():
        raise RuntimeError(
            f"CUTLASS CuTe backend requires a CUDA SM90+ (Hopper/Blackwell) device, got {dev}; no fallback"
        )
    idx = dev.index if dev.index is not None else torch.cuda.current_device()
    cap = torch.cuda.get_device_capability(idx)
    if cap < CUTE_MIN_CAPABILITY:
        raise RuntimeError(
            f"CUTLASS CuTe backend requires CUDA SM90+ compute capability (>= (9, 0)), got {cap}; no fallback"
        )
    _VALIDATED_DEVICES[(torch.cuda.get_device_capability, torch.cuda.is_available, idx)] = cap
    return cap


def cute_launcher(name: str, t: torch.Tensor):
    """Lazily import ``src.kernels.<name>`` after validating ``t.device``."""
    check_cute_device(t.device)
    full = f"src.kernels.{name}"
    if importlib.import_module is _ORIG_IMPORT_MODULE:
        mod = sys.modules.get(full)
        if mod is not None:
            return mod
    try:
        return importlib.import_module(full)
    except ImportError as exc:
        raise RuntimeError("the CUTLASS CuTe backend requires nvidia-cutlass-dsl and cuda-python") from exc


def current_cu_stream(device):
    """Return ``cuda.bindings.driver.CUstream`` wrapping PyTorch's current stream on ``device``."""
    global _CUDA_DRIVER_MOD
    if _CUDA_DRIVER_MOD is None:
        import cuda.bindings.driver as cuda_driver

        _CUDA_DRIVER_MOD = cuda_driver
    dev = device if isinstance(device, torch.device) else torch.device(device)
    raw = torch.cuda.current_stream(dev).cuda_stream
    cu_stream = _CU_STREAM_CACHE.get(raw)
    if cu_stream is None:
        if len(_CU_STREAM_CACHE) >= 256:
            _CU_STREAM_CACHE.clear()
        cu_stream = _CUDA_DRIVER_MOD.CUstream(raw)
        _CU_STREAM_CACHE[raw] = cu_stream
    return cu_stream


def dtype_code(dt: torch.dtype) -> int:
    """Encode ``torch.bfloat16 -> 0``, ``torch.float16 -> 1``, ``torch.float32 -> 2``."""
    if dt == torch.bfloat16:
        return DTYPE_BF16
    if dt == torch.float16:
        return DTYPE_FP16
    if dt == torch.float32:
        return DTYPE_FP32
    raise TypeError(f"unsupported dtype for CuTe kernel: {dt}")


def _resolve_cute_cache_dir() -> Path | None:
    """Resolve persistent on-disk AOT cache directory (off ``/home`` on clusters), or ``None`` if disabled."""
    if os.environ.get("RESFOLD_CUTE_DISK_CACHE", "1").strip().lower() in {"0", "false", "off", "no"}:
        return None
    val = os.environ.get("RESFOLD_CUTE_CACHE_DIR", "").strip()
    if val:
        return Path(val)
    val = os.environ.get("CUTE_DSL_CACHE_DIR", "").strip()
    if val:
        return Path(val) / "resfold_aot_o"
    val = os.environ.get("SF_DATA", "").strip()
    if val:
        return Path(val) / "cache" / "cute-resfold"
    val = os.environ.get("TRITON_CACHE_DIR", "").strip()
    if val:
        return Path(val).parent / "cute-resfold"
    val = os.environ.get("XDG_CACHE_HOME", "").strip()
    if val:
        return Path(val) / "resfold" / "cute-aot"
    return Path(tempfile.gettempdir()) / f"resfold-cute-aot-{os.getuid()}"


def _file_sha256(path: Path) -> str:
    """Return hex SHA256 digest of ``path``, keyed by mtime and size in process memory."""
    try:
        st = path.stat()
    except OSError:
        return "missing"
    stat_key = (path, st.st_mtime_ns, st.st_size)
    cached = _FILE_HASH_CACHE.get(stat_key)
    if cached is not None:
        return cached
    try:
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "missing"
    _FILE_HASH_CACHE[stat_key] = digest
    return digest


def _aot_cache_id(
    key: tuple,
    builder_fn: Callable[[], Any],
    args: tuple[Any, ...],
    cap: tuple[int, int] | None,
) -> tuple[str, str]:
    """Compute content-addressed ``(sha256_hex, symbol_prefix)`` for a compiled CuTe kernel."""
    try:
        src_file = inspect.getsourcefile(builder_fn)
    except TypeError:
        src_file = None
    builder_sha = _file_sha256(Path(src_file).resolve()) if src_file is not None else "unknown"
    h = hashlib.sha256()
    parts = [
        "resfold_cute_aot_v1",
        cute_dsl_version() or "unknown",
        str(getattr(torch.version, "cuda", None) or "none"),
        repr(cap),
        *(_file_sha256(p) for p in _COMMON_SOURCE_FILES),
        builder_sha,
        str(getattr(builder_fn, "__module__", None) or ""),
        repr(key),
        repr(tuple(type(a).__qualname__ for a in args)),
    ]
    h.update("\n".join(parts).encode("utf-8"))
    digest = h.hexdigest()
    return digest, f"rf_{digest[:24]}"


def get_compiled(cache: dict, key: tuple, builder_fn: Callable[[], Any], *args):
    """Lookup, load from AOT binary disk cache, or lazily JIT-compile a ``cute`` kernel."""
    compiled = cache.get(key)
    if compiled is not None:
        return compiled

    cache_dir = _resolve_cute_cache_dir()
    cap = torch.cuda.get_device_capability() if torch.cuda.is_available() else None
    digest = ""
    prefix = ""
    obj_path: Path | None = None
    if cache_dir is not None:
        digest, prefix = _aot_cache_id(key, builder_fn, args, cap)
        obj_path = cache_dir / f"{digest}.o"
        if obj_path.is_file():
            try:
                import cutlass.cute as cute

                mod = cute.runtime.load_module(str(obj_path), enable_tvm_ffi=False)
                compiled = getattr(mod, prefix)
                _LOADED_BINARY_MODULES.append(mod)
                cache[key] = compiled
                return compiled
            except Exception:
                compiled = None

    import cutlass.cute as cute

    kern = builder_fn()
    compiled = cute.compile(kern, *args)

    if cache_dir is not None and obj_path is not None and hasattr(compiled, "dump_to_object"):
        tmp_path: Path | None = None
        try:
            obj_bytes = compiled.dump_to_object(prefix)
            if isinstance(obj_bytes, (bytes, bytearray)) and len(obj_bytes) > 0:
                cache_dir.mkdir(parents=True, exist_ok=True)
                tmp_path = cache_dir / f".{digest}.{os.getpid()}.{threading.get_ident()}.tmp.o"
                tmp_path.write_bytes(obj_bytes)
                os.replace(tmp_path, obj_path)
                tmp_path = None
        except Exception:
            if tmp_path is not None:
                try:
                    tmp_path.unlink(missing_ok=True)
                except OSError:
                    pass

    cache[key] = compiled
    return compiled
