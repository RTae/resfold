"""CPU-safe AST, symbol, SMEM-budget, device-guard, and mocked dispatch checks for CuTe kernels."""

from __future__ import annotations

import ast
import importlib
from pathlib import Path
from types import SimpleNamespace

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
