"""Shared host helpers for CUTLASS CuTe DSL kernel launchers (``_*_cute.py``).

Mirrors ``src/kernels/_triton_common.py`` with zero top-level ``cutlass`` or
``cuda`` imports so public modules remain importable in CPU-only environments.
"""

from __future__ import annotations

import contextlib
import ctypes
import hashlib
import importlib
import importlib.metadata
import importlib.util
import inspect
import math
import os
import struct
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


def make_aligned_smem_struct(words: int):
    """Build a 128-byte aligned Int32 shared-memory container struct of ``words`` elements."""
    import cutlass
    import cutlass.cute as cute

    n_words = int(words)
    aligned_cls = type(
        "_AlignedSmem",
        (),
        {"__annotations__": {"buf": cute.struct.Align[cute.struct.MemRange[cutlass.Int32, n_words], 128]}},
    )
    return cute.struct(aligned_cls)


def _normalize_cuda_device(device) -> torch.device | None:
    if device is None:
        return None
    dev = device if isinstance(device, torch.device) else torch.device(device)
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", int(torch.cuda.current_device()))
    return dev


def check_same_device(ref: torch.Tensor, **others: torch.Tensor | None) -> None:
    """Raise ValueError when any non-None tensor does not live on ``ref.device``."""
    for name, tensor in others.items():
        if tensor is not None and tensor.device != ref.device:
            raise ValueError(f"{name} must be on {ref.device}, got {tensor.device}")


def raw_cuda_stream(device) -> int:
    """Return raw integer CUDA stream handle on ``device`` without constructing wrapper objects."""
    dev = device if isinstance(device, torch.device) else torch.device(device)
    idx = dev.index if dev.index is not None else int(torch.cuda.current_device())
    try:
        fn = torch._C._cuda_getCurrentRawStream
    except AttributeError:
        return int(torch.cuda.current_stream(dev).cuda_stream)
    try:
        return int(fn(idx))
    except RuntimeError:
        return int(torch.cuda.current_stream(dev).cuda_stream)


def _box_cute_args(fmt: str, raw_args: tuple[Any, ...]) -> tuple[Any, ...]:
    """Box raw Python scalars into CUTLASS DSL scalar types on compile/cache miss only."""
    if len(fmt) != len(raw_args):
        raise ValueError(f"CuTe format length {len(fmt)} != argument count {len(raw_args)}")
    import cuda.bindings.driver as cuda_driver
    import cutlass

    boxed: list[Any] = []
    for ch, val in zip(fmt, raw_args, strict=True):
        if ch == "q":
            boxed.append(cutlass.Int64(int(val)))
        elif ch == "i":
            boxed.append(cutlass.Int32(int(val)))
        elif ch == "f":
            boxed.append(cutlass.Float32(float(val)))
        elif ch == "Q":
            boxed.append(cuda_driver.CUstream(int(val)))
        else:
            raise ValueError(f"unsupported CuTe scalar format code {ch!r}")
    return tuple(boxed)


_STRUCT_ELEMENT_CTYPES: dict[str, Any] = {
    "q": ctypes.c_int64,
    "i": ctypes.c_int32,
    "f": ctypes.c_float,
    "Q": ctypes.c_uint64,
}


def _aligned_struct_offsets(fmt: str) -> tuple[int, ...]:
    """Compute naturally aligned byte offsets matching ``struct.Struct('@' + fmt)``."""
    off = 0
    offs: list[int] = []
    for ch in fmt:
        sz = struct.calcsize("@" + ch)
        off = (off + sz - 1) & ~(sz - 1)
        offs.append(off)
        off += sz
    return tuple(offs)


def _values_match(ch: str, expected: Any, actual: Any) -> bool:
    if ch == "f":
        exp_f = struct.unpack("<f", struct.pack("<f", float(expected)))[0]
        act_f = float(actual)
        if math.isnan(exp_f) and math.isnan(act_f):
            return True
        return act_f == exp_f
    return int(actual) == int(expected)


class _FastCuteCallable:
    """Zero-allocation direct C-ABI launcher bound once per compiled CuTe kernel."""

    def __init__(
        self,
        compiled: Any,
        fmt: str,
        boxed_sample_args: tuple[Any, ...],
        raw_sample_args: tuple[Any, ...],
    ) -> None:
        if len(fmt) != len(raw_sample_args):
            raise ValueError(f"format length {len(fmt)} != raw args {len(raw_sample_args)}")
        for ch in fmt:
            if ch not in _STRUCT_ELEMENT_CTYPES:
                raise ValueError(f"unsupported format code {ch!r}")

        self._compiled = compiled
        self._executor = compiled.to(None)
        jit_mod = getattr(self._executor, "jit_module", None)
        self._capi_func = getattr(jit_mod, "capi_func", None) if jit_mod is not None else None
        if self._capi_func is None:
            self._capi_func = self._executor.capi_func
        has_cuda_result = bool(getattr(self._executor, "_has_cuda_result", self._capi_func.restype is not None))
        self._cuda_result_type = self._capi_func.restype if has_cuda_result else None
        kptrs = getattr(self._executor, "_kernel_ptrs", None)
        self._kernel_ptrs: tuple[int, ...] = (
            tuple(p.value if isinstance(p, ctypes.c_void_p) else int(p) for p in kptrs) if kptrs else ()
        )

        # Verify at bind time that our packed struct layout matches CUTLASS's generated C ABI 1:1.
        exe_args, _adapted_keepalive = compiled.generate_execution_args(*boxed_sample_args)
        if len(exe_args) != len(fmt):
            raise RuntimeError(
                f"CuTe ABI arity mismatch: generate_execution_args returned {len(exe_args)} slots, expected {len(fmt)}"
            )
        for idx, (ch, raw_val, slot_ptr) in enumerate(zip(fmt, raw_sample_args, exe_args, strict=True)):
            addr = slot_ptr.value if isinstance(slot_ptr, ctypes.c_void_p) else int(slot_ptr)
            if not addr:
                raise RuntimeError(f"CuTe ABI slot {idx} ({ch!r}) has null C pointer")
            actual_val = _STRUCT_ELEMENT_CTYPES[ch].from_address(addr).value
            if not _values_match(ch, raw_val, actual_val):
                raise RuntimeError(
                    f"CuTe ABI value mismatch at slot {idx} ({ch!r}): raw={raw_val!r} != exe_arg={actual_val!r}"
                )
        del _adapted_keepalive

        self._fmt = fmt
        self._packer = struct.Struct("@" + fmt)
        self._pack_into = self._packer.pack_into
        self._offsets = _aligned_struct_offsets(fmt)
        self._owner_tid = threading.get_ident()
        self._owner_slot = self._alloc_slot_buffers()
        self._tls = threading.local()

    def _alloc_slot_buffers(self) -> tuple[Any, Any, Any]:
        buf = ctypes.create_string_buffer(self._packer.size)
        base = ctypes.addressof(buf)
        cuda_res = self._cuda_result_type() if self._cuda_result_type is not None else None
        n_args = len(self._offsets)
        total_args = n_args + (1 if cuda_res is not None else 0) + len(self._kernel_ptrs)
        packed_args = (ctypes.c_void_p * total_args)()
        for i, off in enumerate(self._offsets):
            packed_args[i] = base + off
        idx = n_args
        if cuda_res is not None:
            packed_args[idx] = ctypes.addressof(cuda_res)
            idx += 1
        for kptr in self._kernel_ptrs:
            packed_args[idx] = kptr
            idx += 1
        return buf, cuda_res, packed_args

    def __call__(self, *raw_args: Any) -> None:
        if threading.get_ident() == self._owner_tid:
            buf, cuda_res, packed_args = self._owner_slot
        else:
            slot = getattr(self._tls, "slot", None)
            if slot is None:
                slot = self._alloc_slot_buffers()
                self._tls.slot = slot
            buf, cuda_res, packed_args = slot
        self._pack_into(buf, 0, *raw_args)
        self._capi_func(packed_args)
        if cuda_res is not None:
            rc = cuda_res.value
            if rc != 0:
                raise RuntimeError(f"CuTe kernel launch failed with CUDA error code {rc}")


def _cuda_device_context(device) -> tuple[int | None, torch.device | None, Any]:
    dev = _normalize_cuda_device(device)
    if dev is not None and dev.type == "cuda":
        ctx = torch.cuda.device(dev) if torch.cuda.is_available() else contextlib.nullcontext()
        return dev.index, dev, ctx
    return None, None, contextlib.nullcontext()


def launch_compiled(
    cache: dict,
    key: tuple,
    builder_fn: Callable[[], Any],
    fmt: str,
    *raw_args: Any,
    device: Any = None,
) -> None:
    """Lookup/compile a cached CuTe kernel (with AOT ``.o`` disk cache) and invoke via fast C-ABI."""
    dev_idx, dev, ctx = _cuda_device_context(device)
    mem_key = (dev_idx, key)
    fn = cache.get(mem_key)
    if fn is not None:
        if dev_idx is not None and torch.cuda.is_available() and torch.cuda.current_device() != dev_idx:
            with torch.cuda.device(dev):
                fn(*raw_args)
        else:
            fn(*raw_args)
        return

    boxed = _box_cute_args(fmt, raw_args)
    tmp_cache: dict = {}
    with ctx:
        compiled = get_compiled(tmp_cache, key, builder_fn, *boxed, device=device)
        fast_enabled = os.environ.get("RESFOLD_CUTE_FAST_LAUNCH", "1").strip().lower() not in {"0", "false", "off", "no"}
        if fast_enabled and hasattr(compiled, "to") and hasattr(compiled, "generate_execution_args"):
            fn = _FastCuteCallable(compiled, fmt, boxed, raw_args)
        else:

            def _fallback_call(*ra: Any) -> None:
                compiled(*_box_cute_args(fmt, ra))

            fn = _fallback_call
        cache[mem_key] = fn
        fn(*raw_args)


def get_compiled(cache: dict, key: tuple, builder_fn: Callable[[], Any], *args, device: Any = None):
    """Lookup, load from AOT binary disk cache, or lazily JIT-compile a ``cute`` kernel."""
    dev_idx, _dev, ctx = _cuda_device_context(device)
    mem_key = (dev_idx, key)
    compiled = cache.get(mem_key)
    if compiled is not None:
        return compiled

    cache_dir = _resolve_cute_cache_dir()
    cap = (
        torch.cuda.get_device_capability(dev_idx)
        if (dev_idx is not None and torch.cuda.is_available())
        else (torch.cuda.get_device_capability() if torch.cuda.is_available() else None)
    )
    digest = ""
    prefix = ""
    obj_path: Path | None = None
    if cache_dir is not None:
        digest, prefix = _aot_cache_id(key, builder_fn, args, cap)
        obj_path = cache_dir / f"{digest}.o"
        if obj_path.is_file():
            try:
                import cutlass.cute as cute

                with ctx:
                    mod = cute.runtime.load_module(str(obj_path), enable_tvm_ffi=False)
                compiled = getattr(mod, prefix)
                _LOADED_BINARY_MODULES.append(mod)
                cache[mem_key] = compiled
                return compiled
            except Exception:
                compiled = None

    import cutlass.cute as cute

    with ctx:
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

    cache[mem_key] = compiled
    return compiled
