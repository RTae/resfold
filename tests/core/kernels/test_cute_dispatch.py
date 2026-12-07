"""CPU-safe AST, symbol, SMEM-budget, device-guard, and mocked dispatch checks for CuTe kernels."""

from __future__ import annotations

import ast
import contextlib
import ctypes
import importlib
import importlib.util
import re
import struct
import sys
import threading
from pathlib import Path
from types import ModuleType, SimpleNamespace

import pytest
import torch

from src.kernels import _cute_common, triattn_cute
from src.kernels import constants as kernel_constants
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


def _const_int(node: ast.AST | None) -> int | None:
    if node is None:
        return None
    if isinstance(node, ast.Constant) and isinstance(node.value, int) and not isinstance(node.value, bool):
        return node.value
    if (
        isinstance(node, ast.UnaryOp)
        and isinstance(node.op, ast.USub)
        and isinstance(node.operand, ast.Constant)
        and isinstance(node.operand.value, int)
    ):
        return -node.operand.value
    return None


def _tuple_arg_len(expr: ast.AST, env: dict[str, int]) -> int | None:
    if isinstance(expr, ast.Name):
        return env.get(expr.id)
    if not isinstance(expr, ast.Tuple):
        return None
    total = 0
    for elt in expr.elts:
        if not isinstance(elt, ast.Starred):
            total += 1
            continue
        val = elt.value
        if isinstance(val, ast.Name):
            n = env.get(val.id)
            if n is None:
                return None
            total += n
        elif (
            isinstance(val, ast.Subscript)
            and isinstance(val.value, ast.Name)
            and isinstance(val.slice, ast.Slice)
            and val.slice.step is None
        ):
            base = env.get(val.value.id)
            lo = _const_int(val.slice.lower)
            hi = _const_int(val.slice.upper)
            if base is None or (val.slice.lower is not None and lo is None) or (val.slice.upper is not None and hi is None):
                return None
            total += len(range(base)[slice(lo, hi)])
        else:
            return None
    return total


def _check_init_call(sig: tuple[list[str], int, set[str], set[str]], call_node: ast.Call, desc: str) -> None:
    pos_names, pos_req, kwonly_req, kw_allowed = sig
    n_pos = len(call_node.args)
    assert n_pos <= len(pos_names), f"{desc}: passed {n_pos} positional args, max {len(pos_names)}"
    kw_names = {kw.arg for kw in call_node.keywords if kw.arg is not None}
    assert kw_names <= kw_allowed, f"{desc}: unexpected kwargs {sorted(kw_names - kw_allowed)}"
    dup = set(pos_names[:n_pos]) & kw_names
    assert not dup, f"{desc}: duplicate positional+kw args {sorted(dup)}"
    missing = (set(pos_names[n_pos:pos_req]) | kwonly_req) - kw_names
    assert not missing, f"{desc}: missing required init args {sorted(missing)}"


_ANNOT_TO_FMT = {
    "Int64": "q",
    "Int32": "i",
    "Float32": "f",
    "CUstream": "Q",
}


def _call_param_fmt(fn_node: ast.FunctionDef) -> list[str | None]:
    fmt_chars: list[str | None] = []
    for arg in fn_node.args.args:
        if arg.arg == "self":
            continue
        ann = arg.annotation
        if isinstance(ann, ast.Attribute):
            tname = ann.attr
        elif isinstance(ann, ast.Name):
            tname = ann.id
        else:
            tname = None
        fmt_chars.append(_ANNOT_TO_FMT.get(tname) if tname is not None else None)
    return fmt_chars


def _walk_launcher_stmts(
    stmts: list[ast.stmt],
    env: dict[str, int],
    fn_name: str,
    classes: dict[str, tuple[tuple[list[str], int, set[str], set[str]] | None, list[str | None]]],
    checked: list[tuple[str, str]],
    filename: str,
) -> None:
    compound = (ast.If, ast.For, ast.AsyncFor, ast.While, ast.With, ast.AsyncWith, ast.Try)
    for stmt in stmts:
        if isinstance(stmt, ast.FunctionDef):
            _walk_launcher_stmts(stmt.body, dict(env), stmt.name, classes, checked, filename)
            continue
        if isinstance(stmt, compound):
            for attr in ("body", "orelse", "finalbody"):
                sub = getattr(stmt, attr, None)
                if sub:
                    _walk_launcher_stmts(sub, env, fn_name, classes, checked, filename)
            for handler in getattr(stmt, "handlers", ()):
                _walk_launcher_stmts(handler.body, env, fn_name, classes, checked, filename)
            continue
        if isinstance(stmt, ast.Assign) and len(stmt.targets) == 1 and isinstance(stmt.targets[0], ast.Name):
            n = _tuple_arg_len(stmt.value, env)
            if n is not None:
                env[stmt.targets[0].id] = n
        for node in ast.walk(stmt):
            if not (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)):
                continue
            is_get = node.func.id == "get_compiled" and len(node.args) >= 4
            is_fast = node.func.id == "launch_compiled" and len(node.args) >= 5
            if not (is_get or is_fast):
                continue
            lam = node.args[2]
            assert isinstance(lam, ast.Lambda) and isinstance(lam.body, ast.Call), (
                f"{filename}:{node.lineno} {fn_name}: unexpected {node.func.id} builder {ast.dump(lam)}"
            )
            assert isinstance(lam.body.func, ast.Name), (
                f"{filename}:{node.lineno} {fn_name}: non-Name kernel class {ast.dump(lam.body.func)}"
            )
            kname = lam.body.func.id
            assert kname in classes, f"{filename}:{node.lineno} {fn_name}: unknown kernel class {kname}"
            init_sig, exp_fmt = classes[kname]
            if init_sig is not None:
                _check_init_call(init_sig, lam.body, f"{filename}:{node.lineno} {fn_name}->{kname}.__init__")
            raw_arg_start = 4 if is_fast else 3
            call_passed = 0
            for arg in node.args[raw_arg_start:]:
                if isinstance(arg, ast.Starred):
                    n = _tuple_arg_len(arg.value, env)
                    assert n is not None, (
                        f"{filename}:{node.lineno} {fn_name}->{kname}: unresolved starred arg {ast.dump(arg)}"
                    )
                    call_passed += n
                else:
                    call_passed += 1
            if is_fast:
                assert any(kw.arg == "device" for kw in node.keywords), (
                    f"{filename}:{node.lineno} {fn_name}->{kname}: launch_compiled missing device= keyword"
                )
                fmt_node = node.args[3]
                assert isinstance(fmt_node, ast.Constant) and isinstance(fmt_node.value, str), (
                    f"{filename}:{node.lineno} {fn_name}->{kname}: non-constant fmt {ast.dump(fmt_node)}"
                )
                fmt = fmt_node.value
                assert len(fmt) == len(exp_fmt) == call_passed, (
                    f"{filename}:{node.lineno} {fn_name}->{kname}.__call__: "
                    f"fmt len {len(fmt)}, passed {call_passed}, expected {len(exp_fmt)}"
                )
                assert all(ch is not None for ch in exp_fmt), (
                    f"{filename}:{node.lineno} {fn_name}->{kname}.__call__: non-scalar parameter annotation in {exp_fmt!r}"
                )
                assert list(fmt) == exp_fmt, (
                    f"{filename}:{node.lineno} {fn_name}->{kname}.__call__: "
                    f"fmt {list(fmt)!r} != expected {exp_fmt!r}"
                )
            else:
                assert call_passed == len(exp_fmt), (
                    f"{filename}:{node.lineno} {fn_name}->{kname}.__call__: "
                    f"passed {call_passed} args, expected {len(exp_fmt)}"
                )
            checked.append((filename, kname))


def test_cute_kernel_launcher_arg_counts_match_signatures() -> None:
    """Verify every ``get_compiled``/``launch_compiled`` call in ``_*_cute.py`` matches its kernel signature."""
    checked: list[tuple[str, str]] = []
    for path in sorted(KERNELS_DIR.glob("_*_cute.py")):
        tree = ast.parse(path.read_text(), filename=str(path))
        classes: dict[str, tuple[tuple[list[str], int, set[str], set[str]] | None, list[str | None]]] = {}
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            init_sig: tuple[list[str], int, set[str], set[str]] | None = None
            call_fmt: list[str | None] | None = None
            for item in node.body:
                if not isinstance(item, ast.FunctionDef):
                    continue
                if item.name == "__init__":
                    pos_names = [a.arg for a in item.args.args if a.arg != "self"]
                    pos_req = len(pos_names) - len(item.args.defaults)
                    kwonly_req = {
                        a.arg
                        for a, d in zip(item.args.kwonlyargs, item.args.kw_defaults, strict=True)
                        if d is None
                    }
                    kw_allowed = set(pos_names) | {a.arg for a in item.args.kwonlyargs}
                    init_sig = (pos_names, pos_req, kwonly_req, kw_allowed)
                elif item.name == "__call__":
                    call_fmt = _call_param_fmt(item)
            if call_fmt is not None:
                classes[node.name] = (init_sig, call_fmt)
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                _walk_launcher_stmts(node.body, {}, node.name, classes, checked, path.name)

    assert len(checked) >= 15
    assert ("_packed_bias_cute.py", "_PackedBiasFwd16Kernel") in checked
    assert ("_packed_bias_cute.py", "_PackedBiasFwd32Kernel") in checked
    assert ("_flash_cute.py", "_FlashFwd16Kernel") in checked
    assert ("_flash_cute.py", "_FlashFwd32Kernel") in checked
    assert ("_projection_cute.py", "_ProjectionKernel") in checked
    assert ("_linear_cute.py", "_LnLinearKernel") in checked
    assert ("_linear_cute.py", "_LnLinearSmallN16Kernel") in checked


def _stmt_assigned_names(nodes: list[ast.stmt]) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(ast.Module(body=list(nodes), type_ignores=[])):
        if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Store):
            out.add(n.id)
    return out


def _stmt_all_names(nodes: list[ast.stmt]) -> set[str]:
    out: set[str] = set()
    for n in ast.walk(ast.Module(body=list(nodes), type_ignores=[])):
        if isinstance(n, ast.Name):
            out.add(n.id)
    return out


def _is_dynamic_for(node: ast.stmt) -> bool:
    if not isinstance(node, ast.For):
        return False
    it = node.iter
    return not (isinstance(it, ast.Call) and isinstance(it.func, ast.Attribute) and it.func.attr == "range_constexpr")


def _is_dynamic_if(node: ast.stmt) -> bool:
    if not isinstance(node, ast.If):
        return False
    t = node.test
    return not (isinstance(t, ast.Call) and isinstance(t.func, ast.Attribute) and t.func.attr == "const_expr")


def _check_dynamic_scf_stmts(
    stmts: list[ast.stmt],
    defined_before: set[str],
    after_stmts: list[ast.stmt],
    filename: str,
    fn_name: str,
) -> None:
    defined = set(defined_before)
    for idx, stmt in enumerate(stmts):
        rest = list(stmts[idx + 1 :]) + list(after_stmts)
        rest_names = _stmt_all_names(rest)
        if _is_dynamic_for(stmt):
            assert isinstance(stmt, ast.For)
            target_names = _stmt_assigned_names([ast.Assign(targets=[stmt.target], value=ast.Constant(0))])
            assigned_inside = _stmt_assigned_names(stmt.body) | target_names
            leaked = (assigned_inside - defined) & rest_names
            assert not leaked, f"{filename}:{stmt.lineno} ({fn_name}): leaked vars {sorted(leaked)}"
            _check_dynamic_scf_stmts(stmt.body, defined | target_names, rest, filename, fn_name)
        elif isinstance(stmt, ast.For):
            target_names = _stmt_assigned_names([ast.Assign(targets=[stmt.target], value=ast.Constant(0))])
            _check_dynamic_scf_stmts(stmt.body, defined | target_names, rest, filename, fn_name)
            defined |= _stmt_assigned_names(stmt.body) | target_names
        elif _is_dynamic_if(stmt):
            assert isinstance(stmt, ast.If)
            assigned_inside = _stmt_assigned_names(stmt.body) | _stmt_assigned_names(stmt.orelse)
            leaked = (assigned_inside - defined) & rest_names
            assert not leaked, f"{filename}:{stmt.lineno} ({fn_name}): leaked vars {sorted(leaked)}"
            _check_dynamic_scf_stmts(stmt.body, defined, rest, filename, fn_name)
            _check_dynamic_scf_stmts(stmt.orelse, defined, rest, filename, fn_name)
        elif isinstance(stmt, ast.If):
            _check_dynamic_scf_stmts(stmt.body, defined, rest, filename, fn_name)
            _check_dynamic_scf_stmts(stmt.orelse, defined, rest, filename, fn_name)
            defined |= _stmt_assigned_names(stmt.body) | _stmt_assigned_names(stmt.orelse)
        else:
            defined |= _stmt_assigned_names([stmt])


def _has_cute_decorator(fn: ast.FunctionDef) -> bool:
    return any(
        isinstance(dec, ast.Attribute) and dec.attr in ("jit", "kernel")
        for dec in fn.decorator_list
    )


def test_cute_dynamic_scf_regions_do_not_leak_uninitialized_vars() -> None:
    """Verify dynamic ``for`` and ``if`` regions in ``_*_cute.py`` do not leak uninitialized locals later."""
    audited = 0
    for name in sorted(EXPECTED_SYMBOLS):
        path = KERNELS_DIR / name
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in tree.body:
            if isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef) and (item.name.startswith("kernel") or _has_cute_decorator(item)):
                        params = {a.arg for a in item.args.args}
                        _check_dynamic_scf_stmts(item.body, params, [], name, f"{node.name}.{item.name}")
                        audited += 1
            elif isinstance(node, ast.FunctionDef) and _has_cute_decorator(node):
                params = {a.arg for a in node.args.args}
                _check_dynamic_scf_stmts(node.body, params, [], name, node.name)
                audited += 1
    assert audited >= 15


def test_aligned_struct_offsets_matches_ctypes_structure() -> None:
    """Natural padding offsets must match C ABI struct member offsets across mixed widths."""
    ctype_map = {
        "q": ctypes.c_int64,
        "i": ctypes.c_int32,
        "f": ctypes.c_float,
        "Q": ctypes.c_uint64,
    }
    for fmt in ("qi", "iq", "qiq", "ifq", "qqqqiiifQ"):
        fields = [(f"f{i}", ctype_map[ch]) for i, ch in enumerate(fmt)]

        class _NativeStruct(ctypes.Structure):
            _fields_ = fields

        offs = _cute_common._aligned_struct_offsets(fmt)
        assert offs == tuple(getattr(_NativeStruct, f"f{i}").offset for i in range(len(fmt)))
        raw_vals = tuple(
            float(i + 0.25) if ch == "f" else (1000 + i)
            for i, ch in enumerate(fmt)
        )
        packed = struct.pack("@" + fmt, *raw_vals)
        padded = packed.ljust(ctypes.sizeof(_NativeStruct), b"\x00")
        s_inst = _NativeStruct.from_buffer_copy(padded)
        for i, ch in enumerate(fmt):
            got = getattr(s_inst, f"f{i}")
            assert _cute_common._values_match(ch, raw_vals[i], got)


def _install_fake_cutlass_scalar_modules(monkeypatch):
    def _scalar(tag: str, conv):
        class _Scalar:
            def __init__(self, v):
                self.tag = tag
                self.value = conv(v)

        return _Scalar

    fake_driver = ModuleType("cuda.bindings.driver")
    fake_driver.CUstream = _scalar("CUstream", int)  # type: ignore[attr-defined]
    fake_bindings = ModuleType("cuda.bindings")
    fake_bindings.driver = fake_driver  # type: ignore[attr-defined]
    fake_cuda = ModuleType("cuda")
    fake_cuda.bindings = fake_bindings  # type: ignore[attr-defined]

    fake_cute = ModuleType("cutlass.cute")
    fake_cutlass = ModuleType("cutlass")
    fake_cutlass.Int64 = _scalar("Int64", int)  # type: ignore[attr-defined]
    fake_cutlass.Int32 = _scalar("Int32", int)  # type: ignore[attr-defined]
    fake_cutlass.Float32 = _scalar("Float32", float)  # type: ignore[attr-defined]
    fake_cutlass.cute = fake_cute  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "cuda", fake_cuda)
    monkeypatch.setitem(sys.modules, "cuda.bindings", fake_bindings)
    monkeypatch.setitem(sys.modules, "cuda.bindings.driver", fake_driver)
    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)
    return fake_cutlass, fake_cute, fake_driver


def _make_fake_fast_compiled(fmt: str, *, next_rc: list[int] | None = None, kptr_val: int = 0xCAFEBABE):
    calls: list[tuple[tuple[object, ...], list[int]]] = []
    fallback_calls: list[tuple[object, ...]] = []
    ctype_map = {
        "q": ctypes.c_int64,
        "i": ctypes.c_int32,
        "f": ctypes.c_float,
        "Q": ctypes.c_uint64,
    }
    rc_state = next_rc if next_rc is not None else [0]

    class _FakeCapiFunc:
        restype = ctypes.c_int32

        def __call__(self, packed_args):
            n = len(fmt)
            vals = []
            for idx, ch in enumerate(fmt):
                ptr = ctypes.cast(packed_args[idx], ctypes.POINTER(ctype_map[ch]))
                vals.append(ptr.contents.value)
            res_ptr = ctypes.cast(packed_args[n], ctypes.POINTER(ctypes.c_int32))
            res_ptr.contents.value = rc_state[0]
            kptrs = [int(packed_args[n + 1])]
            calls.append((tuple(vals), kptrs))

    executor = SimpleNamespace(
        capi_func=_FakeCapiFunc(),
        _has_cuda_result=True,
        _kernel_ptrs=(ctypes.c_void_p(kptr_val),),
    )

    class _FakeCompiled:
        def to(self, _dev):
            return executor

        def generate_execution_args(self, *boxed_args):
            boxes = [ctype_map[ch](arg.value) for ch, arg in zip(fmt, boxed_args, strict=True)]
            ptrs = [ctypes.c_void_p(ctypes.addressof(b)) for b in boxes]
            return ptrs, boxes

        def __call__(self, *boxed_args):
            fallback_calls.append(tuple(a.value for a in boxed_args))

    return _FakeCompiled(), calls, fallback_calls, rc_state


def test_fast_cute_callable_launch_tls_and_abi_guards(monkeypatch):
    """Verify _FastCuteCallable C-ABI bind verification, TLS threads, and CUDA error reporting."""
    fake_cutlass, _, fake_driver = _install_fake_cutlass_scalar_modules(monkeypatch)
    fmt = "qifQ"
    compiled, calls, _, rc_state = _make_fake_fast_compiled(fmt)
    raw0 = (0x100020, 42, 0.25, 0x9988)
    boxed0 = (
        fake_cutlass.Int64(raw0[0]),
        fake_cutlass.Int32(raw0[1]),
        fake_cutlass.Float32(raw0[2]),
        fake_driver.CUstream(raw0[3]),
    )
    fast = _cute_common._FastCuteCallable(compiled, fmt, boxed0, raw0)

    # Owner-thread repeated calls pack live scalars into the reusable buffer.
    fast(0x1111, 7, 1.5, 0x2222)
    fast(0x3333, 9, -2.5, 0x4444)

    # Worker thread uses isolated TLS buffers.
    def _worker():
        fast(0x5555, 11, 3.25, 0x6666)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()

    assert [c[0] for c in calls] == [
        (0x1111, 7, 1.5, 0x2222),
        (0x3333, 9, -2.5, 0x4444),
        (0x5555, 11, 3.25, 0x6666),
    ]
    assert all(c[1] == [0xCAFEBABE] for c in calls)

    # Nonzero CUDA result must raise cleanly.
    rc_state[0] = 700
    with pytest.raises(RuntimeError, match="CUDA error code 700"):
        fast(0x1, 2, 0.5, 0x3)
    rc_state[0] = 0

    # Unsupported format code and ABI verification failures raise loudly.
    with pytest.raises(ValueError, match="unsupported format code"):
        _cute_common._FastCuteCallable(compiled, "qizQ", boxed0, raw0)
    with pytest.raises(RuntimeError, match="ABI value mismatch"):
        _cute_common._FastCuteCallable(compiled, fmt, boxed0, (0x100020, 43, 0.25, 0x9988))

    monkeypatch.setattr(compiled, "generate_execution_args", lambda *_a: ([ctypes.c_void_p(1)], []))
    with pytest.raises(RuntimeError, match="ABI arity mismatch"):
        _cute_common._FastCuteCallable(compiled, fmt, boxed0, raw0)

    monkeypatch.setattr(compiled, "generate_execution_args", lambda *_a: ([ctypes.c_void_p(0)] * 4, []))
    with pytest.raises(RuntimeError, match="null C pointer"):
        _cute_common._FastCuteCallable(compiled, fmt, boxed0, raw0)


def test_launch_compiled_fast_and_fallback_paths(monkeypatch, tmp_path):
    """Verify launch_compiled binds once, avoids re-boxing on fast hits, and honors RESFOLD_CUTE_FAST_LAUNCH=0."""
    _install_fake_cutlass_scalar_modules(monkeypatch)
    fake_cute = sys.modules["cutlass.cute"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setenv("RESFOLD_CUTE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RESFOLD_CUTE_DISK_CACHE", "0")

    fmt = "qifQ"
    compiled, calls, fallback_calls, _ = _make_fake_fast_compiled(fmt)
    compile_count = [0]

    def _fake_compile(_kern, *args):
        compile_count[0] += 1
        assert len(args) == len(fmt)
        return compiled

    fake_cute.compile = _fake_compile  # type: ignore[attr-defined]
    cache: dict = {}

    monkeypatch.setenv("RESFOLD_CUTE_FAST_LAUNCH", "1")
    _cute_common.launch_compiled(cache, ("k", 1), lambda: "builder", fmt, 100, 2, 0.5, 99)
    _cute_common.launch_compiled(cache, ("k", 1), lambda: "builder", fmt, 200, 4, 1.5, 88)
    assert compile_count[0] == 1
    assert isinstance(cache[(None, ("k", 1))], _cute_common._FastCuteCallable)
    assert [c[0] for c in calls] == [(100, 2, 0.5, 99), (200, 4, 1.5, 88)]
    assert fallback_calls == []

    monkeypatch.setenv("RESFOLD_CUTE_FAST_LAUNCH", "0")
    _cute_common.launch_compiled(cache, ("k", 2), lambda: "builder", fmt, 300, 6, 2.5, 77)
    assert compile_count[0] == 2
    assert fallback_calls == [(300, 6, 2.5, 77)]


def test_raw_cuda_stream_fast_and_fallback_paths(monkeypatch):
    """Verify raw_cuda_stream uses fast _C helper and falls back cleanly on RuntimeError."""
    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", lambda idx: 0xAA00 + idx, raising=False)
    assert _cute_common.raw_cuda_stream(torch.device("cuda:3")) == 0xAA03

    def _raise_runtime(_idx):
        raise RuntimeError("no cuda context")

    monkeypatch.setattr(torch._C, "_cuda_getCurrentRawStream", _raise_runtime, raising=False)
    monkeypatch.setattr(torch.cuda, "current_stream", lambda dev: SimpleNamespace(cuda_stream=0xBB00 + (dev.index or 0)))
    assert _cute_common.raw_cuda_stream("cuda:2") == 0xBB02


def test_launch_compiled_multi_gpu_cache_and_context(monkeypatch, tmp_path):
    """Verify launch_compiled keys by device index and enters torch.cuda.device(dev) on cross-device calls."""
    _install_fake_cutlass_scalar_modules(monkeypatch)
    fake_cute = sys.modules["cutlass.cute"]
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setenv("RESFOLD_CUTE_CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setenv("RESFOLD_CUTE_DISK_CACHE", "0")
    monkeypatch.setenv("RESFOLD_CUTE_FAST_LAUNCH", "1")

    current = [0]
    entered: list[int] = []
    cap_queries: list[int | None] = []

    @contextlib.contextmanager
    def _fake_dev_ctx(dev):
        d = torch.device(dev)
        prev = current[0]
        current[0] = 0 if d.index is None else d.index
        entered.append(current[0])
        try:
            yield
        finally:
            current[0] = prev

    def _fake_cap(idx=None):
        cap_queries.append(idx)
        return (8, 9) if (current[0] if idx is None else idx) == 0 else (12, 0)

    monkeypatch.setattr(torch.cuda, "current_device", lambda: current[0])
    monkeypatch.setattr(torch.cuda, "device", _fake_dev_ctx)
    monkeypatch.setattr(torch.cuda, "get_device_capability", _fake_cap)

    fmt = "qifQ"
    compiled, calls, _, _ = _make_fake_fast_compiled(fmt)
    compile_count = [0]
    fake_cute.compile = lambda _k, *_a: compile_count.__setitem__(0, compile_count[0] + 1) or compiled  # type: ignore[attr-defined]
    cache: dict = {}

    _cute_common.launch_compiled(cache, ("k", 1), lambda: "b0", fmt, 1, 2, 0.5, 9, device=torch.device("cuda:0"))
    miss0_entries = len(entered)
    assert miss0_entries >= 1 and set(entered) == {0}
    _cute_common.launch_compiled(cache, ("k", 1), lambda: "b0", fmt, 2, 3, 0.5, 9, device=torch.device("cuda:0"))
    assert compile_count[0] == 1
    assert len(entered) == miss0_entries

    _cute_common.launch_compiled(cache, ("k", 1), lambda: "b1", fmt, 3, 4, 0.5, 9, device=torch.device("cuda:1"))
    miss1_entries = len(entered)
    assert miss1_entries > miss0_entries and entered[-1] == 1
    _cute_common.launch_compiled(cache, ("k", 1), lambda: "b1", fmt, 4, 5, 0.5, 9, device=torch.device("cuda:1"))
    assert compile_count[0] == 2
    assert (0, ("k", 1)) in cache and (1, ("k", 1)) in cache
    assert len(entered) == miss1_entries + 1 and entered[-1] == 1
    assert cap_queries == [0, 1]
    assert len(calls) == 4


def test_kernel_device_smem_and_unpack_guards():
    """Verify CPU-testable cross-device, SMEM-budget, trimul_chunked, and head_to_res_slot checks."""
    with pytest.raises(ValueError, match="positive"):
        kernel_constants.trimul_chunked(0)
    with pytest.raises(ValueError, match="positive"):
        kernel_constants.trimul_chunked(-8)
    assert kernel_constants.trimul_chunked(16) is False
    assert kernel_constants.trimul_chunked(256) is True

    a = torch.zeros((2, 2))
    m = torch.zeros((2, 2), device="meta")
    with pytest.raises(ValueError, match="device|meta"):
        _cute_common.check_same_device(a, b=m)

    with pytest.raises(ValueError, match="out"):
        proj_mod.fixed_tile_projection(torch.zeros((2, 16, 16)), torch.zeros((16, 16)), out=torch.zeros((2, 16, 16), device="meta"), backend="triton")

    h, n = 4, 16
    packed, res_codes, res_scales = pb_mod.pack_u2max_and_residuals(torch.randn((h, n, n)))
    slot_map = torch.full((1, 1), -1, dtype=torch.int32)
    slot_map[0, 0] = 0
    blk_has = torch.ones((1, 1), dtype=torch.uint8)
    s_res = pb_mod.SparseResidualTiles(
        codes=res_codes[:1, :2].contiguous(),
        scales=res_scales[:1, :2].contiguous(),
        slot_map=slot_map,
        blk_has_res=blk_has,
        k_active=1,
        nt=1,
        head_to_res_slot=torch.tensor([0, 1, -1, 0], dtype=torch.int32),
    )
    unpacked = pb_mod.unpack_u2max_bias(packed, s_res)
    assert unpacked.shape == (h, n, n)


def _has_cute_gpu() -> bool:
    return (
        torch.cuda.is_available()
        and importlib.util.find_spec("cutlass") is not None
        and torch.cuda.get_device_capability()[0] >= 9
    )


_needs_cute_gpu = pytest.mark.skipif(not _has_cute_gpu(), reason="requires SM90+ CUDA GPU with cutlass CuTe DSL")


@pytest.mark.cuda
@_needs_cute_gpu
def test_cute_residual_pair_and_dense_ops_parity_cuda():
    """Run _residual_pair_cute, _projection_cute, _linear_cute, _transition_cute, _trimul_cute on CUDA."""
    from src.kernels import _trimul_cute

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(11)

    # 1. _residual_pair_cute
    band = torch.randn((4, 8, 128), generator=g, device=dev, dtype=torch.bfloat16)
    hi_b, lo_b = rp_mod.RESIDUAL_PAIR_FORMATS["mxfp8_i4lo"]
    z_hi_c = torch.empty((4, 8, hi_b), dtype=torch.uint8, device=dev)
    z_lo_c = torch.empty((4, 8, lo_b), dtype=torch.uint8, device=dev)
    z_hi_t = torch.empty_like(z_hi_c)
    z_lo_t = torch.empty_like(z_lo_c)
    rp_mod.pack_residual_pair_band(band, z_hi_c, z_lo_c, fmt="mxfp8_i4lo", backend="cute")
    rp_mod.pack_residual_pair_band(band, z_hi_t, z_lo_t, fmt="mxfp8_i4lo", backend="triton")
    assert torch.equal(z_hi_c, z_hi_t) and torch.equal(z_lo_c, z_lo_t)
    rec_c = torch.empty_like(band)
    rec_t = torch.empty_like(band)
    rp_mod.unpack_residual_pair_band(z_hi_c, z_lo_c, out=rec_c, fmt="mxfp8_i4lo", backend="cute")
    rp_mod.unpack_residual_pair_band(z_hi_t, z_lo_t, out=rec_t, fmt="mxfp8_i4lo", backend="triton")
    assert torch.equal(rec_c, rec_t)

    # 2. _projection_cute
    x_p = torch.randn((2, 32, 64), generator=g, device=dev, dtype=torch.bfloat16)
    w_p = torch.randn((64, 32), generator=g, device=dev, dtype=torch.float32)
    out_pc = proj_mod.fixed_tile_projection(x_p, w_p, backend="cute")
    out_pt = proj_mod.fixed_tile_projection(x_p, w_p, backend="triton")
    torch.testing.assert_close(out_pc.float(), out_pt.float(), atol=2e-2, rtol=2e-2)

    # 3. _linear_cute
    x_l = torch.randn((2, 16, 64), generator=g, device=dev, dtype=torch.bfloat16)
    sc = torch.randn((64,), generator=g, device=dev, dtype=torch.float32)
    of = torch.randn((64,), generator=g, device=dev, dtype=torch.float32)
    wl = torch.randn((64, 32), generator=g, device=dev, dtype=torch.bfloat16)
    bl = torch.randn((32,), generator=g, device=dev, dtype=torch.bfloat16)
    out_lc = fl_mod.layer_norm_linear(x_l, sc, of, wl, bias=bl, fast_variance=True, backend="cute")
    out_lt = fl_mod.layer_norm_linear(x_l, sc, of, wl, bias=bl, fast_variance=True, backend="torch")
    torch.testing.assert_close(out_lc.float(), out_lt.float(), atol=5e-2, rtol=5e-2)

    o_g = torch.randn((2, 16, 32), generator=g, device=dev, dtype=torch.bfloat16)
    gate = torch.randn((2, 16, 32), generator=g, device=dev, dtype=torch.bfloat16)
    wg = torch.randn((32, 64), generator=g, device=dev, dtype=torch.bfloat16)
    res_g = torch.randn((2, 16, 64), generator=g, device=dev, dtype=torch.bfloat16)
    out_gc = fl_mod.gated_projection(o_g, gate, wg, residual=res_g, backend="cute")
    out_gt = fl_mod.gated_projection(o_g, gate, wg, residual=res_g, backend="torch")
    torch.testing.assert_close(out_gc.float(), out_gt.float(), atol=5e-2, rtol=5e-2)

    # Boltz-2 / OpenFold3 transposed weights (.t()) and two-pass variance (fast_variance=False)
    wl_small_t = torch.randn((16, 64), generator=g, device=dev, dtype=torch.bfloat16).t()
    bl_small = torch.randn((16,), generator=g, device=dev, dtype=torch.bfloat16)
    out_lsc = fl_mod.layer_norm_linear(x_l, sc, of, wl_small_t, bias=bl_small, fast_variance=False, backend="cute")
    out_lst = fl_mod.layer_norm_linear(x_l, sc, of, wl_small_t, bias=bl_small, fast_variance=False, backend="torch")
    torch.testing.assert_close(out_lsc.float(), out_lst.float(), atol=5e-2, rtol=5e-2)

    wl_gen_t = torch.randn((64, 64), generator=g, device=dev, dtype=torch.bfloat16).t()
    bl_gen = torch.randn((64,), generator=g, device=dev, dtype=torch.bfloat16)
    out_lgc = fl_mod.layer_norm_linear(x_l, sc, of, wl_gen_t, bias=bl_gen, fast_variance=False, backend="cute")
    out_lgt = fl_mod.layer_norm_linear(x_l, sc, of, wl_gen_t, bias=bl_gen, fast_variance=False, backend="torch")
    torch.testing.assert_close(out_lgc.float(), out_lgt.float(), atol=5e-2, rtol=5e-2)

    wg_t = torch.randn((64, 32), generator=g, device=dev, dtype=torch.bfloat16).t()
    out_gtc = fl_mod.gated_projection(o_g, gate, wg_t, residual=res_g, backend="cute")
    out_gtt = fl_mod.gated_projection(o_g, gate, wg_t, residual=res_g, backend="torch")
    torch.testing.assert_close(out_gtc.float(), out_gtt.float(), atol=5e-2, rtol=5e-2)

    # 4. _transition_cute
    w1 = torch.randn((64, 2, 128), generator=g, device=dev, dtype=torch.bfloat16)
    w2 = torch.randn((128, 64), generator=g, device=dev, dtype=torch.bfloat16)
    out_tc = ft_mod.fused_transition(x_l, sc, of, w1, w2, activation="swish", fast_variance=True, backend="cute")
    out_tt = ft_mod.fused_transition(x_l, sc, of, w1, w2, activation="swish", fast_variance=True, backend="torch")
    torch.testing.assert_close(out_tc.float(), out_tt.float(), atol=8e-2, rtol=5e-2)

    w2_t = torch.randn((64, 128), generator=g, device=dev, dtype=torch.bfloat16).t()
    out_ttc = ft_mod.fused_transition(x_l, sc, of, w1, w2_t, activation="swish", fast_variance=False, backend="cute")
    out_ttt = ft_mod.fused_transition(x_l, sc, of, w1, w2_t, activation="swish", fast_variance=False, backend="torch")
    torch.testing.assert_close(out_ttc.float(), out_ttt.float(), atol=8e-2, rtol=5e-2)

    # 5. _trimul_cute (+ mixed-dtype contract check)
    c_tm = 32
    tm_w = tm_mod.TriangleMultiplicationWeights(
        ln_scale=torch.randn((c_tm,), generator=g, device=dev, dtype=torch.float32),
        ln_offset=torch.randn((c_tm,), generator=g, device=dev, dtype=torch.float32),
        w_projection=torch.randn((c_tm, 2 * c_tm), generator=g, device=dev, dtype=torch.bfloat16),
        w_gate=torch.randn((c_tm, 2 * c_tm), generator=g, device=dev, dtype=torch.bfloat16),
        center_scale=torch.randn((c_tm,), generator=g, device=dev, dtype=torch.float32),
        center_offset=torch.randn((c_tm,), generator=g, device=dev, dtype=torch.float32),
        w_output=torch.randn((c_tm, c_tm), generator=g, device=dev, dtype=torch.bfloat16),
        w_gating=torch.randn((c_tm, c_tm), generator=g, device=dev, dtype=torch.bfloat16),
    )
    act_tm = torch.randn((32, 32, c_tm), generator=g, device=dev, dtype=torch.bfloat16)
    mask_tm = (torch.rand((32, 32), generator=g, device=dev) > 0.2).to(torch.float32)
    out_tmc = tm_mod.triangle_multiplication(act_tm, mask_tm, tm_w, outgoing=True, fast_variance=True, backend="cute")
    out_tmt = tm_mod.triangle_multiplication(act_tm, mask_tm, tm_w, outgoing=True, fast_variance=True, backend="torch")
    torch.testing.assert_close(out_tmc.float(), out_tmt.float(), atol=1e-1, rtol=5e-2)

    tm_w_t = tm_mod.TriangleMultiplicationWeights(
        ln_scale=tm_w.ln_scale,
        ln_offset=tm_w.ln_offset,
        w_projection=tm_w.w_projection,
        w_gate=tm_w.w_gate,
        center_scale=tm_w.center_scale,
        center_offset=tm_w.center_offset,
        w_output=torch.randn((c_tm, c_tm), generator=g, device=dev, dtype=torch.bfloat16).t(),
        w_gating=torch.randn((c_tm, c_tm), generator=g, device=dev, dtype=torch.bfloat16).t(),
    )
    out_tmtc = tm_mod.triangle_multiplication(act_tm, mask_tm, tm_w_t, outgoing=True, fast_variance=False, backend="cute")
    out_tmtt = tm_mod.triangle_multiplication(act_tm, mask_tm, tm_w_t, outgoing=True, fast_variance=False, backend="torch")
    torch.testing.assert_close(out_tmtc.float(), out_tmtt.float(), atol=1e-1, rtol=5e-2)

    a16 = torch.randn((2, 32, 32), generator=g, device=dev, dtype=torch.bfloat16)
    b16 = torch.randn((2, 32, 32), generator=g, device=dev, dtype=torch.bfloat16)
    out_c32 = torch.empty((2, 32, 32), device=dev, dtype=torch.float32)
    _trimul_cute.contract(a16, b16, out=out_c32)
    torch.testing.assert_close(out_c32, torch.bmm(a16.float(), b16.float()), atol=1e-2, rtol=1e-2)

    for n_unalign in (74, 73):
        act_u = torch.randn((n_unalign, n_unalign, c_tm), generator=g, device=dev, dtype=torch.bfloat16)
        mask_u = (torch.rand((n_unalign, n_unalign), generator=g, device=dev) > 0.2).to(torch.float32)
        for outgoing in (True, False):
            got_u = tm_mod.triangle_multiplication(
                act_u, mask_u, tm_w, outgoing=outgoing, fast_variance=True, band_rows=32, backend="cute",
            )
            ref_u = tm_mod.triangle_multiplication(
                act_u, mask_u, tm_w, outgoing=outgoing, fast_variance=True, band_rows=32, backend="torch",
            )
            torch.testing.assert_close(got_u.float(), ref_u.float(), atol=1e-1, rtol=5e-2)


@pytest.mark.cuda
@_needs_cute_gpu
def test_cute_attention_and_packed_bias_parity_and_mixed_out_cuda():
    """Run _flash_cute (including mixed out.dtype) and _packed_bias_cute on CUDA."""
    from src.kernels import _flash_cute

    dev = torch.device("cuda:0")
    g = torch.Generator(device=dev).manual_seed(17)

    # 6. _flash_cute (bfloat16 + float32 + mixed out.dtype in both directions)
    for dt, atol in ((torch.bfloat16, 3e-2), (torch.float32, 5e-4)):
        q = torch.randn((2, 4, 32, 32), generator=g, device=dev, dtype=dt)
        k = torch.randn((2, 4, 32, 32), generator=g, device=dev, dtype=dt)
        v = torch.randn((2, 4, 32, 32), generator=g, device=dev, dtype=dt)
        bias = torch.randn((1, 4, 32, 32), generator=g, device=dev, dtype=dt)
        mask = torch.rand((2, 32), generator=g, device=dev) > 0.25
        mask[:, 0] = True
        got = fa_mod.flash_attention(q, k, v, bias=bias, key_mask=mask, mask_mode="where", backend="cute")
        ref = fa_mod.reference_attention(q.float(), k.float(), v.float(), bias=bias.float(), key_mask=mask, mask_mode="where")
        torch.testing.assert_close(got.float(), ref, atol=atol, rtol=atol)

    q16 = torch.randn((2, 4, 32, 32), generator=g, device=dev, dtype=torch.float16)
    k16 = torch.randn((2, 4, 32, 32), generator=g, device=dev, dtype=torch.float16)
    v16 = torch.randn((2, 4, 32, 32), generator=g, device=dev, dtype=torch.float16)
    b16 = torch.randn((1, 4, 32, 32), generator=g, device=dev, dtype=torch.float16)
    m16 = torch.ones((2, 32), device=dev, dtype=torch.bool)
    out16_f32 = _flash_cute.launch(
        q16, k16, v16, b16, m16, 0.1767767, False, 1e9, 64, 64,
        out=torch.empty((2, 4, 32, 32), device=dev, dtype=torch.float32),
    )
    ref16 = fa_mod.reference_attention(q16.float(), k16.float(), v16.float(), bias=b16.float(), key_mask=m16, scale=0.1767767, mask_mode="where")
    torch.testing.assert_close(out16_f32, ref16, atol=3e-2, rtol=3e-2)

    q32, k32, v32, b32 = q16.float(), k16.float(), v16.float(), b16.float()
    out32_bf16 = _flash_cute.launch(
        q32, k32, v32, b32, m16, 0.1767767, False, 1e9, 64, 64,
        out=torch.empty((2, 4, 32, 32), device=dev, dtype=torch.bfloat16),
    )
    torch.testing.assert_close(out32_bf16.float(), ref16, atol=3e-2, rtol=3e-2)

    # Non-multiple-of-16 keys (vec_mask=False) + transposed bias + additive mask (Boltz-2 / OF3 preview2 ending node)
    qn = torch.randn((2, 4, 74, 32), generator=g, device=dev, dtype=torch.bfloat16)
    kn = torch.randn((2, 4, 74, 32), generator=g, device=dev, dtype=torch.bfloat16)
    vn = torch.randn((2, 4, 74, 32), generator=g, device=dev, dtype=torch.bfloat16)
    bn_t = torch.randn((4, 74, 74), generator=g, device=dev, dtype=torch.bfloat16).transpose(-1, -2)[None].expand(2, 4, 74, 74)
    mn = torch.rand((2, 74), generator=g, device=dev) > 0.25
    mn[:, 0] = True
    got_n = fa_mod.flash_attention(qn, kn, vn, bias=bn_t, key_mask=mn, mask_mode="additive", backend="cute")
    ref_n = fa_mod.reference_attention(qn.float(), kn.float(), vn.float(), bias=bn_t.float(), key_mask=mn, mask_mode="additive")
    torch.testing.assert_close(got_n.float(), ref_n, atol=3e-2, rtol=3e-2)

    from src.ops import triangle as tri_ops

    for n_unalign in (74, 73):
        ta_w = tri_ops.TriangleAttentionWeights(
            norm_scale=torch.ones(128, device=dev),
            norm_offset=torch.zeros(128, device=dev),
            pair_bias=torch.randn((128, 4), generator=g, device=dev, dtype=torch.bfloat16) * 0.2,
            q=torch.randn((128, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.2,
            k=torch.randn((128, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.2,
            v=torch.randn((128, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.2,
            gate=torch.randn((128, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.2,
            output=torch.randn((128, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.2,
            num_heads=4,
        )
        act_ta = torch.randn((n_unalign, n_unalign, 128), generator=g, device=dev, dtype=torch.bfloat16) * 0.25
        pm_ta = torch.rand((n_unalign, n_unalign), generator=g, device=dev) > 0.2
        pm_ta[:, 0] = True
        pm_ta[0, :] = True
        for transpose in (False, True):
            got_ta = tri_ops.triangle_attention(
                act_ta.clone(), pm_ta, ta_w, transpose=transpose, band_rows=32, backend="cute",
                fast_variance=True, key_mask_swapped=False, bias_from_untransposed=False, mask_mode="additive",
            )
            ref_ta = tri_ops.triangle_attention(
                act_ta.clone(), pm_ta, ta_w, transpose=transpose, band_rows=32, backend="torch",
                fast_variance=True, key_mask_swapped=False, bias_from_untransposed=False, mask_mode="additive",
            )
            torch.testing.assert_close(got_ta.float(), ref_ta.float(), atol=5e-2, rtol=5e-2)

    # 7. _packed_bias_cute
    bias_pb = torch.randn((4, 32, 32), generator=g, device=dev, dtype=torch.float32)
    p_i4_c = pb_mod.pack_int4_bias(bias_pb, backend="cute")
    p_i4_t = pb_mod.pack_int4_bias(bias_pb, backend="triton")
    assert torch.equal(p_i4_c.codes, p_i4_t.codes) and torch.equal(p_i4_c.scale, p_i4_t.scale)

    p_u2_c, rc_c, rs_c = pb_mod.pack_u2max_and_residuals(bias_pb, backend="cute")
    p_u2_t, rc_t, rs_t = pb_mod.pack_u2max_and_residuals(bias_pb, backend="triton")
    assert torch.equal(p_u2_c.codes, p_u2_t.codes) and torch.equal(rc_c, rc_t) and torch.equal(rs_c, rs_t)

    got_pb_c = pb_mod.packed_bias_attention(q16.to(torch.bfloat16), k16.to(torch.bfloat16), v16.to(torch.bfloat16), p_u2_c, mask_mode="additive", backend="cute")
    got_pb_t = pb_mod.packed_bias_attention(q16.to(torch.bfloat16), k16.to(torch.bfloat16), v16.to(torch.bfloat16), p_u2_t, mask_mode="additive", backend="triton")
    torch.testing.assert_close(got_pb_c.float(), got_pb_t.float(), atol=3e-2, rtol=3e-2)


def test_make_aligned_smem_struct_evaluates_annotations_eagerly(monkeypatch):
    import sys
    from types import ModuleType

    from src.kernels import _cute_common as cute_common

    seen_ann: list[object] = []

    class _Indexable:
        def __class_getitem__(cls, item):
            return ("indexed", cls.__name__, item)

    class _MemRange(_Indexable):
        pass

    class _Align(_Indexable):
        pass

    def _struct(cls):
        seen_ann.append(cls.__annotations__["buf"])
        return cls

    _struct.MemRange = _MemRange
    _struct.Align = _Align

    fake_cutlass = ModuleType("cutlass")
    fake_cutlass.Int32 = object()
    fake_cute = ModuleType("cutlass.cute")
    fake_cute.struct = _struct
    fake_cutlass.cute = fake_cute

    monkeypatch.setitem(sys.modules, "cutlass", fake_cutlass)
    monkeypatch.setitem(sys.modules, "cutlass.cute", fake_cute)

    out = cute_common.make_aligned_smem_struct(64)
    assert out.__name__ == "_AlignedSmem"
    assert len(seen_ann) == 1 and not isinstance(seen_ann[0], str)
    assert seen_ann[0] == ("indexed", "_Align", (("indexed", "_MemRange", (fake_cutlass.Int32, 64)), 128))


def test_cute_kernels_use_all_stride_parameters() -> None:
    """Guard every CuTe production kernel/helper against accepting a stride arg it forgets to apply."""
    stride_re = re.compile(r"^(?:.+_s[0-3]|s[qkvbmo][0-3]|.*stride.*)$")
    checked = 0
    for name in sorted(EXPECTED_SYMBOLS):
        path = KERNELS_DIR / name
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            args = [a.arg for a in node.args.args + node.args.kwonlyargs if a.arg != "self"]
            used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name) and isinstance(n.ctx, ast.Load)}
            for arg in args:
                if stride_re.match(arg):
                    checked += 1
                    assert arg in used, f"{name}:{node.lineno} ({node.name}) leaves stride arg {arg!r} unused"
    assert checked >= 400


def _aligned_tensor(shape: tuple[int, ...], dtype: torch.dtype, *, pad_last_to: int | None = None) -> torch.Tensor:
    last = shape[-1]
    padded_last = last if pad_last_to is None else ((last + pad_last_to - 1) // pad_last_to) * pad_last_to
    full_shape = (*shape[:-1], padded_last)
    elem_bytes = torch.empty(0, dtype=dtype).element_size()
    pad_elems = 16 // elem_bytes
    numel = 1
    for d in full_shape:
        numel *= d
    raw = torch.zeros(numel + pad_elems, dtype=dtype)
    off = ((16 - (raw.data_ptr() % 16)) % 16) // elem_bytes
    view = raw[off : off + numel].view(full_shape)
    return view if pad_last_to is None or padded_last == last else view[..., :last]


def _install_fake_cutlass_kernel_env(monkeypatch):
    fake_cutlass, fake_cute, _ = _install_fake_cutlass_scalar_modules(monkeypatch)
    fake_cute.jit = lambda fn: fn  # type: ignore[attr-defined]
    fake_cute.kernel = lambda fn: fn  # type: ignore[attr-defined]
    fake_cute.Tensor = object  # type: ignore[attr-defined]
    fake_utils = ModuleType("cutlass.utils")
    fake_llvm = ModuleType("cutlass._mlir.dialects.llvm")
    fake_dialects = ModuleType("cutlass._mlir.dialects")
    fake_dialects.llvm = fake_llvm  # type: ignore[attr-defined]
    fake_mlir = ModuleType("cutlass._mlir")
    fake_mlir.dialects = fake_dialects  # type: ignore[attr-defined]
    fake_dsl = ModuleType("cutlass.cutlass_dsl")
    fake_dsl.T = SimpleNamespace()  # type: ignore[attr-defined]
    fake_dsl.dsl_user_op = lambda fn: fn  # type: ignore[attr-defined]
    fake_cutlass.utils = fake_utils  # type: ignore[attr-defined]
    fake_cutlass._mlir = fake_mlir  # type: ignore[attr-defined]
    fake_cutlass.cutlass_dsl = fake_dsl  # type: ignore[attr-defined]
    for name, mod in (
        ("cutlass.utils", fake_utils),
        ("cutlass._mlir", fake_mlir),
        ("cutlass._mlir.dialects", fake_dialects),
        ("cutlass._mlir.dialects.llvm", fake_llvm),
        ("cutlass.cutlass_dsl", fake_dsl),
    ):
        monkeypatch.setitem(sys.modules, name, mod)
    for mod_name in ("src.kernels._cute_dsl_primitives", "src.kernels._flash_cute", "src.kernels._trimul_cute"):
        monkeypatch.delitem(sys.modules, mod_name, raising=False)


def test_cute_unaligned_length_dispatch_and_staging(monkeypatch):
    """Verify padded ceil8/ceil16 layouts unlock vectorized async modes while dense unaligned stays safe."""
    from src.ops import triangle as tri_ops

    _install_fake_cutlass_kernel_env(monkeypatch)
    flash_cute = importlib.import_module("src.kernels._flash_cute")
    trimul_cute = importlib.import_module("src.kernels._trimul_cute")

    monkeypatch.setattr(flash_cute, "raw_cuda_stream", lambda _dev: 1)
    monkeypatch.setattr(trimul_cute, "raw_cuda_stream", lambda _dev: 1)
    flash_keys: list[tuple[object, ...]] = []
    trimul_keys: list[tuple[object, ...]] = []
    monkeypatch.setattr(flash_cute, "launch_compiled", lambda _c, key, *_a, **_kw: flash_keys.append(key))
    monkeypatch.setattr(trimul_cute, "launch_compiled", lambda _c, key, *_a, **_kw: trimul_keys.append(key))

    # 1. _flash_cute.launch on N=130 (% 8 != 0)
    n, h, d, band = 130, 4, 32, 32
    q = _aligned_tensor((band, h, n, d), torch.bfloat16)
    k = _aligned_tensor((band, h, n, d), torch.bfloat16)
    v = _aligned_tensor((band, h, n, d), torch.bfloat16)
    out = _aligned_tensor((band, h, n, d), torch.bfloat16)
    bias_pad = _aligned_tensor((h, n, n), torch.bfloat16, pad_last_to=8)[None].expand(band, h, n, n)
    mask_pad = _aligned_tensor((band, n), torch.uint8, pad_last_to=16)
    flash_cute.launch(q, k, v, bias_pad, mask_pad, 0.1767, False, 1e9, 64, 64, out=out)
    # key = ("flash16", ..., vec_qkv, vec_bias, vec_out, bq, vec_mask, tk_aligned_bias, tk_aligned_mask)
    k_pad = flash_keys[-1]
    assert (k_pad[5], k_pad[10], k_pad[11], k_pad[12], k_pad[13], k_pad[14]) == (2, True, True, True, 128, True)
    assert k_pad[15:17] == (False, False)

    n_al = 128
    q_al = _aligned_tensor((band, h, n_al, d), torch.bfloat16)
    k_al_t = _aligned_tensor((band, h, n_al, d), torch.bfloat16)
    v_al = _aligned_tensor((band, h, n_al, d), torch.bfloat16)
    out_al = _aligned_tensor((band, h, n_al, d), torch.bfloat16)
    bias_al = _aligned_tensor((h, n_al, n_al), torch.bfloat16)[None].expand(band, h, n_al, n_al)
    mask_al = _aligned_tensor((band, n_al), torch.uint8)
    flash_cute.launch(q_al, k_al_t, v_al, bias_al, mask_al, 0.1767, False, 1e9, 64, 64, out=out_al)
    k_al = flash_keys[-1]
    assert (k_al[5], k_al[11], k_al[13], k_al[14], k_al[15], k_al[16]) == (2, True, 128, True, True, True)

    bias_dense = _aligned_tensor((h, n, n), torch.bfloat16)[None].expand(band, h, n, n)
    mask_dense = _aligned_tensor((band, n), torch.uint8)
    flash_cute.launch(q, k, v, bias_dense, mask_dense, 0.1767, False, 1e9, 64, 64, out=out)
    k_unpad = flash_keys[-1]
    assert (k_unpad[5], k_unpad[11], k_unpad[13], k_unpad[14]) == (1, False, 64, False)

    bias_trans = bias_pad.transpose(-1, -2)
    flash_cute.launch(q, k, v, bias_trans, mask_pad, 0.1767, False, 1e9, 64, 64, out=out)
    k_trans = flash_keys[-1]
    assert (k_trans[5], k_trans[11], k_trans[13]) == (1, False, 64)

    # 2. _trimul_cute.contract on N=74, tail R=18 (% 8 != 0)
    c_tm, n_tm, r_tm = 16, 74, 18
    a_pad = _aligned_tensor((c_tm, r_tm, n_tm), torch.bfloat16, pad_last_to=8)
    b_pad = _aligned_tensor((c_tm, n_tm, n_tm), torch.bfloat16, pad_last_to=8)
    trimul_cute.contract(a_pad, b_pad.transpose(1, 2))
    assert trimul_keys[-1][4:] == (0, 1, True)

    a_in_pad = _aligned_tensor((c_tm, n_tm, r_tm), torch.bfloat16, pad_last_to=8)
    trimul_cute.contract(b_pad.transpose(1, 2), a_in_pad)
    assert trimul_keys[-1][4:] == (1, 0, True)

    a_dense = _aligned_tensor((c_tm, r_tm, n_tm), torch.bfloat16)
    b_dense = _aligned_tensor((c_tm, n_tm, n_tm), torch.bfloat16)
    trimul_cute.contract(a_dense, b_dense.transpose(1, 2))
    assert trimul_keys[-1][4:] == (2, 3, True)
    a_in_dense = _aligned_tensor((c_tm, n_tm, r_tm), torch.bfloat16)
    trimul_cute.contract(b_dense.transpose(1, 2), a_in_dense)
    assert trimul_keys[-1][4:] == (3, 2, True)

    # 3. TriangleAttentionBands + TriangleMultiplicationStages CPU staging checks under mocked cute device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda idx=None: (12, 0))
    seen_bmm: list[tuple[tuple[int, ...], tuple[int, ...], tuple[int, ...], tuple[int, ...]]] = []

    class _FakeTrimulMod:
        @staticmethod
        def project(x, *_a, out=None, **_kw):
            m = x.shape[0] * x.shape[1]
            c_out = _a[2].shape[2]
            return out if out is not None else _aligned_tensor((c_out, m), x.dtype)

        @staticmethod
        def contract(a, b, out=None):
            seen_bmm.append((tuple(a.shape), a.stride(), tuple(b.shape), b.stride()))
            return _aligned_tensor((a.shape[0], a.shape[1], b.shape[2]), a.dtype) if out is None else out

        @staticmethod
        def epilogue(*_a, **_kw):
            return None

    monkeypatch.setattr(
        "src.kernels.triangle_multiplication.cute_launcher",
        lambda _name, _like: _FakeTrimulMod,
    )
    ones_tm = torch.ones(c_tm, dtype=torch.bfloat16)
    zeros_tm = torch.zeros(c_tm, dtype=torch.bfloat16)
    w_tm = tm_mod.TriangleMultiplicationWeights(
        ones_tm, zeros_tm,
        torch.ones(c_tm, 2 * c_tm, dtype=torch.bfloat16), torch.ones(c_tm, 2 * c_tm, dtype=torch.bfloat16),
        ones_tm, zeros_tm,
        torch.ones(c_tm, c_tm, dtype=torch.bfloat16), torch.ones(c_tm, c_tm, dtype=torch.bfloat16),
    )
    stages = tm_mod.TriangleMultiplicationStages(
        w_tm, torch.empty(0, dtype=torch.bfloat16), fast_variance=True, backend="cute"
    )
    op_b = stages.new_operand(n_tm, torch.device("cpu"))
    assert op_b.shape == (c_tm, n_tm, n_tm) and op_b.stride() == (n_tm * 80, 80, 1)
    assert torch.count_nonzero(op_b.as_strided((c_tm, n_tm, 6), (n_tm * 80, 80, 1), op_b.storage_offset() + n_tm)) == 0
    rows_tail_out = _aligned_tensor((r_tm, n_tm, c_tm), torch.bfloat16)
    mask_tail_out = torch.ones(r_tm, n_tm, dtype=torch.bfloat16)
    stages.update(rows_tail_out, mask_tail_out, op_b, outgoing=True)
    assert seen_bmm[-1][1] == (r_tm * 80, 80, 1) and seen_bmm[-1][3] == (n_tm * 80, 1, 80)
    rows_tail_in = _aligned_tensor((n_tm, r_tm, c_tm), torch.bfloat16)
    mask_tail_in = torch.ones(n_tm, r_tm, dtype=torch.bfloat16)
    stages.update(rows_tail_in, mask_tail_in, op_b, outgoing=False)
    assert seen_bmm[-1][1] == (n_tm * 80, 1, 80) and seen_bmm[-1][3] == (n_tm * 24, 24, 1)

    w_ta = tri_ops.TriangleAttentionWeights(
        torch.ones(c_tm), torch.zeros(c_tm),
        torch.ones(c_tm, h), torch.ones(c_tm, 4 * 8), torch.ones(c_tm, 4 * 8),
        torch.ones(c_tm, 4 * 8), torch.ones(c_tm, 4 * 8), torch.ones(4 * 8, c_tm), h,
    )
    pm_ta = torch.ones(n_tm, n_tm, dtype=torch.bool)
    bands_ta = tri_ops.TriangleAttentionBands(
        pm_ta, w_ta, dtype=torch.bfloat16, backend="cute", fast_variance=True,
        key_mask_swapped=False, bias_from_untransposed=False, mask_mode="additive",
    )
    assert bands_ta.key_mask.shape == (n_tm, n_tm) and bands_ta.key_mask.stride() == (80, 1)
    bias_raw = bands_ta.new_bias(n_tm, torch.device("cpu"))
    assert bias_raw.shape == (h, n_tm, n_tm) and bias_raw.stride() == (n_tm * 80, 80, 1)
    bias_raw.copy_(torch.randn(h, n_tm, n_tm, dtype=torch.bfloat16))
    bias_t = bands_ta.prepare_bias(bias_raw, transpose=True)
    assert bias_t.is_contiguous() is False and bias_t.stride() == (n_tm * 80, 80, 1)
    assert torch.equal(bias_t, bias_raw.transpose(-1, -2))
    bands_ta.finish()
