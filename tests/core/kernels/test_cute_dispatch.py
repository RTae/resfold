"""CPU-safe AST, symbol, SMEM-budget, device-guard, and mocked dispatch checks for CuTe kernels."""

from __future__ import annotations

import ast
import importlib
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from src.kernels import _cute_common, triattn_cute
from src.kernels import flash_attention as fa_mod
from src.kernels import fused_linear as fl_mod
from src.kernels import fused_transition as ft_mod
from src.kernels import packed_bias_attention as pb_mod
from src.kernels import projection as proj_mod
from src.kernels import residual_pair as rp_mod
from src.kernels import triangle_multiplication as tm_mod
from src.runtime.resfold import ResFoldConfig

REPO_ROOT = Path(__file__).resolve().parents[3]
KERNELS_DIR = REPO_ROOT / "src" / "kernels"

EXPECTED_SYMBOLS = {
    "_residual_pair_cute.py": {"pack_residual_pair_band_cute", "unpack_residual_pair_band_cute"},
    "_projection_cute.py": {"project"},
    "_linear_cute.py": {"ln_linear", "gated_projection"},
    "_transition_cute.py": {"launch"},
    "_trimul_cute.py": {"project", "contract", "epilogue"},
    "_flash_cute.py": {"launch", "stage_bias_fp16"},
    "_packed_bias_cute.py": {"launch_pack_int4_rows", "launch_pack_u2max_and_residual_rows", "launch_attention"},
}


def _imported_roots(tree: ast.AST, *, top_level_only: bool = False) -> set[str]:
    nodes = tree.body if (top_level_only and isinstance(tree, ast.Module)) else ast.walk(tree)
    roots: set[str] = set()
    for node in nodes:
        if isinstance(node, ast.Import):
            for alias in node.names:
                roots.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.module:
            roots.add(node.module.split(".")[0])
    return roots


def test_cute_modules_ast_zero_triton_and_zero_top_level_cutlass_leaks():
    cute_files = [
        "_cute_common.py",
        "_cute_dsl_primitives.py",
        *EXPECTED_SYMBOLS.keys(),
    ]
    for fname in cute_files:
        path = KERNELS_DIR / fname
        src = path.read_text()
        tree = ast.parse(src, filename=str(path))
        imports = _imported_roots(tree)
        assert "triton" not in imports, f"{fname} must not import triton"
        for node in ast.walk(tree):
            if isinstance(node, ast.Name):
                assert node.id != "triton", f"{fname} references 'triton'"
        if fname != "_cute_common.py":
            assert "__future__" not in imports, f"{fname} must omit from __future__ import annotations"
        if fname in EXPECTED_SYMBOLS:
            top_defs = {
                node.name
                for node in tree.body
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef))
            }
            missing = EXPECTED_SYMBOLS[fname] - top_defs
            assert not missing, f"{fname} missing expected launcher symbols: {missing}"

    public_wrappers = (
        "residual_pair.py",
        "projection.py",
        "fused_linear.py",
        "fused_transition.py",
        "triangle_multiplication.py",
        "flash_attention.py",
        "packed_bias_attention.py",
        "triattn_cute.py",
    )
    for fname in public_wrappers:
        path = KERNELS_DIR / fname
        tree = ast.parse(path.read_text(), filename=str(path))
        leaks = _imported_roots(tree, top_level_only=True) & {"cutlass", "cuda"}
        assert not leaks, f"{fname} leaks top-level imports {leaks}"


def test_cute_compile_stage_and_smem_budgets():
    from benchmarks.kernels.cute_sm120_trial import run_compile_stage

    rep = run_compile_stage(require_cutlass=False)
    assert rep["passed"] is True
    assert rep["smem_budgets_bytes"]
    assert all(v <= 101376 for v in rep["smem_budgets_bytes"].values())


def test_backend_cute_refuses_cpu_with_sm90_message():
    band = torch.randn(4, 5, 128, dtype=torch.bfloat16)
    hi_bytes, lo_bytes = rp_mod.RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
    z_hi = torch.empty(4, 5, hi_bytes, dtype=torch.uint8)
    z_lo = torch.empty(4, 5, lo_bytes, dtype=torch.uint8)
    for call in (
        lambda: rp_mod.pack_residual_pair_band(band, z_hi, z_lo, fmt="mxfp8_i4lo", backend="cute"),
        lambda: rp_mod.pack_residual_pair_add_band(band, band, z_hi, z_lo, fmt="mxfp8_i4lo", backend="cute"),
        lambda: rp_mod.unpack_residual_pair_band(z_hi, z_lo, out=torch.empty_like(band), fmt="mxfp8_i4lo", backend="cute"),
        lambda: rp_mod.unpack_residual_pair_hi_band(z_hi, out=torch.empty_like(band), fmt="mxfp8_i4lo", backend="cute"),
    ):
        with pytest.raises(RuntimeError, match="SM90"):
            call()

    x = torch.randn(4, 16, 32, dtype=torch.bfloat16)
    w = torch.randn(32, 16, dtype=torch.float32)
    with pytest.raises(RuntimeError, match="SM90"):
        proj_mod.fixed_tile_projection(x, w, backend="cute")

    ones = torch.ones(32)
    zeros = torch.zeros(32)
    with pytest.raises(RuntimeError, match="SM90"):
        fl_mod.layer_norm_linear(x, ones, zeros, w, fast_variance=True, backend="cute")
    with pytest.raises(RuntimeError, match="SM90"):
        fl_mod.gated_projection(x.reshape(-1, 32), x.reshape(-1, 32), w, backend="cute")

    w1 = torch.randn(32, 2, 64)
    w2 = torch.randn(64, 32)
    with pytest.raises(RuntimeError, match="SM90"):
        ft_mod.fused_transition(x.reshape(-1, 32), ones, zeros, w1, w2, activation="swish", fast_variance=True, backend="cute")

    act = torch.randn(8, 8, 32)
    mask = torch.ones(8, 8)
    tm_w = tm_mod.TriangleMultiplicationWeights(ones, zeros, torch.randn(32, 64), torch.randn(32, 64), ones, zeros, torch.randn(32, 32), torch.randn(32, 32))
    with pytest.raises(RuntimeError, match="SM90"):
        tm_mod.triangle_multiplication(act, mask, tm_w, outgoing=True, fast_variance=True, backend="cute")
    with pytest.raises(RuntimeError, match="SM90"):
        tm_mod.TriangleMultiplicationStages(tm_w, act, fast_variance=True, backend="cute")

    q = torch.randn(2, 4, 16, 32, dtype=torch.bfloat16)
    with pytest.raises(RuntimeError, match="SM90"):
        fa_mod.flash_attention(q, q, q, mask_mode="where", backend="cute")

    pb_in = torch.randn(4, 16, 16)
    with pytest.raises(RuntimeError, match="SM90"):
        pb_mod.pack_int4_bias(pb_in, backend="cute")
    with pytest.raises(RuntimeError, match="SM90"):
        pb_mod.pack_u2max_and_residuals(pb_in, backend="cute")
    packed = pb_mod.pack_int4_bias(pb_in, backend="torch")
    with pytest.raises(RuntimeError, match="SM90"):
        pb_mod.packed_bias_attention(q, q, q, packed, mask_mode="additive", backend="cute")
    with pytest.raises(RuntimeError, match="SM90"):
        triattn_cute.stage_bias_fp16(pb_in, 0.25, backend="cute")


def test_cute_device_guard_and_mocked_sm90_sm120_dispatch(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr("src.kernels._triton_common.triton_launcher", lambda *a, **kw: (_ for _ in ()).throw(AssertionError("unexpected triton_launcher")))

    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=None: (8, 9))
    with pytest.raises(RuntimeError, match="SM90"):
        _cute_common.check_cute_device("cuda:0")
    with pytest.raises(RuntimeError, match="SM90"):
        ResFoldConfig(backend="cute").fast_policy(device="cuda:0")

    seen_imports: list[str] = []
    stub_mod = SimpleNamespace(marker="cute_ok")
    orig_import = importlib.import_module

    def _spy_import(name: str, package=None):
        if name.startswith("src.kernels._") and name.endswith("_cute"):
            seen_imports.append(name)
            return stub_mod
        return orig_import(name, package)

    monkeypatch.setattr(importlib, "import_module", _spy_import)

    for cap, expected_preset in (((9, 0), "champion"), ((12, 0), None)):
        seen_imports.clear()
        monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=None, c=cap: c)
        assert _cute_common.check_cute_device("cuda:0") == cap
        fake_tensor = SimpleNamespace(device=torch.device("cuda", 0))
        res = _cute_common.cute_launcher("_flash_cute", fake_tensor)  # type: ignore[arg-type]
        assert res is stub_mod and seen_imports == ["src.kernels._flash_cute"]
        cfg = ResFoldConfig(backend="cute")
        preset = cfg.check_cute_device("cuda:0")
        if expected_preset is None:
            assert preset is None
        else:
            assert preset is not None
        policy = cfg.fast_policy(device="cuda:0")
        assert policy.backend == "cute"


def test_cute_aot_resolve_cache_dir_precedence(monkeypatch, tmp_path):
    for var in (
        "RESFOLD_CUTE_DISK_CACHE",
        "RESFOLD_CUTE_CACHE_DIR",
        "CUTE_DSL_CACHE_DIR",
        "SF_DATA",
        "TRITON_CACHE_DIR",
        "XDG_CACHE_HOME",
    ):
        monkeypatch.delenv(var, raising=False)

    fallback = _cute_common._resolve_cute_cache_dir()
    assert fallback is not None
    assert not str(fallback).startswith("/home/")

    monkeypatch.setenv("XDG_CACHE_HOME", str(tmp_path / "xdg"))
    assert _cute_common._resolve_cute_cache_dir() == tmp_path / "xdg" / "resfold" / "cute-aot"

    monkeypatch.setenv("TRITON_CACHE_DIR", str(tmp_path / "triton_cache" / "inner"))
    assert _cute_common._resolve_cute_cache_dir() == tmp_path / "triton_cache" / "cute-resfold"

    monkeypatch.setenv("SF_DATA", str(tmp_path / "sf"))
    assert _cute_common._resolve_cute_cache_dir() == tmp_path / "sf" / "cache" / "cute-resfold"

    monkeypatch.setenv("CUTE_DSL_CACHE_DIR", str(tmp_path / "dsl"))
    assert _cute_common._resolve_cute_cache_dir() == tmp_path / "dsl" / "resfold_aot_o"

    monkeypatch.setenv("RESFOLD_CUTE_CACHE_DIR", str(tmp_path / "explicit"))
    assert _cute_common._resolve_cute_cache_dir() == tmp_path / "explicit"

    for disabled in ("0", "false", "OFF", "no"):
        monkeypatch.setenv("RESFOLD_CUTE_DISK_CACHE", disabled)
        assert _cute_common._resolve_cute_cache_dir() is None


def test_cute_aot_disk_cache_roundtrip_invalidation_and_fallback(monkeypatch, tmp_path):
    cache_dir = tmp_path / "aot_cache"
    monkeypatch.setenv("RESFOLD_CUTE_DISK_CACHE", "1")
    monkeypatch.setenv("RESFOLD_CUTE_CACHE_DIR", str(cache_dir))
    monkeypatch.setattr(_cute_common, "_LOADED_BINARY_MODULES", [])
    monkeypatch.setattr(_cute_common, "_FILE_HASH_CACHE", {})

    cap_state = {"cap": (12, 0)}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=None: cap_state["cap"])

    compile_calls: list[tuple[object, tuple[object, ...]]] = []
    load_calls: list[str] = []
    corrupt_paths: set[str] = set()

    class _FakeCompiled:
        def __init__(self, payload: bytes, tag: str) -> None:
            self.payload = payload
            self.tag = tag

        def dump_to_object(self, prefix: str) -> bytes:
            return f"{prefix}:{self.tag}:".encode("utf-8") + self.payload

    def _fake_compile(kern, *args):
        compile_calls.append((kern, args))
        return _FakeCompiled(b"ELF_OBJ", f"jit#{len(compile_calls)}")

    class _FakeLoadedModule:
        def __init__(self, obj_path: str) -> None:
            self._data = Path(obj_path).read_bytes()

        def __getattr__(self, prefix: str):
            head = f"{prefix}:".encode("utf-8")
            assert self._data.startswith(head)
            return SimpleNamespace(loaded_from=prefix, raw=self._data)

    def _fake_load_module(file_path: str, enable_tvm_ffi: bool = True):
        assert enable_tvm_ffi is False
        load_calls.append(file_path)
        if file_path in corrupt_paths:
            raise RuntimeError("corrupt binary")
        return _FakeLoadedModule(file_path)

    fake_cute = ModuleType("cutlass.cute")
    fake_cute.compile = _fake_compile  # type: ignore[attr-defined]
    fake_cute.runtime = SimpleNamespace(load_module=_fake_load_module)  # type: ignore[attr-defined]
    fake_cutlass = ModuleType("cutlass")
    fake_cutlass.cute = fake_cute  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)

    src_mod = tmp_path / "toy_kernel.py"
    src_mod.write_text("def make_builder(tag):\n    return lambda: ('k', tag)\n")

    def _load_builder(tag: str):
        ns: dict = {}
        exec(compile(src_mod.read_text(), str(src_mod), "exec"), ns)
        return ns["make_builder"](tag)

    cache: dict = {}
    builder = _load_builder("v1")
    res1 = _cute_common.get_compiled(cache, ("flash16", 1), builder, 10, 20)
    assert isinstance(res1, _FakeCompiled)
    assert len(compile_calls) == 1
    assert len(load_calls) == 0
    obj_files = list(cache_dir.glob("*.o"))
    assert len(obj_files) == 1

    # Clear in-memory cache -> loads cleanly from disk AOT .o without calling cute.compile
    cache.clear()
    res2 = _cute_common.get_compiled(cache, ("flash16", 1), builder, 10, 20)
    assert len(compile_calls) == 1
    assert len(load_calls) == 1
    assert res2.raw.endswith(b"jit#1:ELF_OBJ")

    # Different capability -> fresh compile + new .o file (no cross-arch collision)
    cache.clear()
    cap_state["cap"] = (9, 0)
    _cute_common.get_compiled(cache, ("flash16", 1), builder, 10, 20)
    assert len(compile_calls) == 2
    assert len(list(cache_dir.glob("*.o"))) == 2

    # Different key -> fresh compile
    cache.clear()
    cap_state["cap"] = (12, 0)
    _cute_common.get_compiled(cache, ("flash16", 2), builder, 10, 20)
    assert len(compile_calls) == 3
    assert len(list(cache_dir.glob("*.o"))) == 3

    # Changed source file -> fresh compile (new SHA256)
    cache.clear()
    src_mod.write_text("# modified kernel source\ndef make_builder(tag):\n    return lambda: ('k', tag, 2)\n")
    builder_v2 = _load_builder("v2")
    _cute_common.get_compiled(cache, ("flash16", 1), builder_v2, 10, 20)
    assert len(compile_calls) == 4
    assert len(list(cache_dir.glob("*.o"))) == 4

    # Corrupt .o file -> fallback cleanly to cute.compile and overwrite with valid .o
    cache.clear()
    _cute_common.get_compiled(cache, ("flash16", 1), builder_v2, 10, 20)
    obj_v2 = Path(load_calls[-1])
    obj_v2.write_bytes(b"CORRUPT")
    corrupt_paths.add(str(obj_v2))
    cache.clear()
    res_rec = _cute_common.get_compiled(cache, ("flash16", 1), builder_v2, 10, 20)
    assert isinstance(res_rec, _FakeCompiled)
    assert len(compile_calls) == 5
    corrupt_paths.clear()
    cache.clear()
    res_after = _cute_common.get_compiled(cache, ("flash16", 1), builder_v2, 10, 20)
    assert b"jit#5:ELF_OBJ" in res_after.raw

    # Opt-out bypasses disk read and write
    cache.clear()
    monkeypatch.setenv("RESFOLD_CUTE_DISK_CACHE", "0")
    loads_before = len(load_calls)
    _cute_common.get_compiled(cache, ("flash16", 1), builder_v2, 10, 20)
    assert len(load_calls) == loads_before
    assert len(compile_calls) == 6
