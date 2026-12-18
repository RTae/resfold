"""Offline CPU unit tests for Gate 86 (Level-4 SM120 Polymer NVFP4 TriMul + Probe C TriAttn)."""

from __future__ import annotations

import ast
from pathlib import Path

import torch

from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84
from benchmarks.kernels import gate72_nvfp4_trimul_trial as gate72
from benchmarks.kernels import gate75_diagtile_triattn_trial as gate75
from benchmarks.kernels import gate78_fp8_cute_triattn_trial as gate78
from benchmarks.kernels import gate81b_fp8_triattn_fused_trial as gate81b
from benchmarks.kernels import gate86_polymer_sm120_l4_bench as gate86
from src.kernels import constants


def test_gate86_stage_check_passes() -> None:
    res = gate86.run_stage_check("cpu")
    assert res["passed"] is True
    assert res["polymer_identity_rel_rmse"] < 0.01
    assert res["polymer_swiz_vs_gate84_rel_rmse"] < 1e-4
    assert res["probe_c_all_active_rel_rmse"] < 0.01
    assert res["probe_c_skip16_rel_rmse"] < 0.01
    assert res["probe_c_synth_dead_frac"] > 0.25


def test_gate86_rc_shortcut_matches_gate84_exact() -> None:
    """Verify 1-pass algebraic (r, c) shortcut matches Gate 84 polymer_split_2d to FP32 precision."""
    gen = torch.Generator(device="cpu").manual_seed(8611)
    for n, n_valid in ((20, 17), (45, 39)):
        m1d = torch.zeros((n,), dtype=torch.bool)
        m1d[:n_valid] = True
        x = (torch.randn((3, n, n), generator=gen) * 3.0).to(torch.bfloat16)
        r_g84, c_g84, _, far_g84 = gate84.polymer_split_2d(x, m1d, use_rc=True, band_w=16)
        st = gate86.polymer_compute_rc_and_stats_torch(x, m1d, band_w=16)
        assert float((st["r"] - r_g84).abs().max().item()) < 1e-5
        assert float((st["c"] - c_g84).abs().max().item()) < 1e-5
        assert float((st["far_amax"] - far_g84.abs().amax(dim=(-2, -1))).abs().max().item()) < 1e-5


def test_gate86_timing_summary_and_drop_first() -> None:
    st = gate86.summarize_timings_ms([120.0, 100.0, 101.0, 99.0, 100.5])
    assert st["repeats"] == 5
    assert st["median_ms"] == 100.5
    assert st["drop_first_median_ms"] == 100.25
    assert st["spread_pct"] > 0.0


def _defined_symbols(mod) -> set[str]:
    """Collect runtime attributes plus AST-defined top-level/guarded classes, defs, and assigns."""
    syms = set(dir(mod))
    src_file = getattr(mod, "__file__", None)
    if src_file:
        tree = ast.parse(Path(src_file).read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                syms.add(node.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        syms.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                syms.add(node.target.id)
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    syms.add(alias.asname or alias.name)
    return syms


def test_gate86_all_external_module_attributes_exist() -> None:
    """Guard against misspelled helper references across benchmark modules (including CUDA-guarded defs)."""
    mods = {
        "gate72": _defined_symbols(gate72),
        "gate75": _defined_symbols(gate75),
        "gate78": _defined_symbols(gate78),
        "gate81b": _defined_symbols(gate81b),
        "gate84": _defined_symbols(gate84),
        "constants": _defined_symbols(constants),
    }
    tree = ast.parse(Path(gate86.__file__).read_text(encoding="utf-8"))
    missing: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mods:
            if node.attr not in mods[node.value.id]:
                missing.append((node.lineno, node.value.id, node.attr))
    assert missing == [], f"missing referenced attributes: {missing}"


def test_gate86_probe_c_c_abi_format_matches_call_and_launch() -> None:
    """Verify _PROBE_C_ABI_FMT matches _FlashFwdFp8TileSkipKernel.__call__ types and launch_compiled arg count."""
    tree = ast.parse(Path(gate86.__file__).read_text(encoding="utf-8"))
    call_types: list[str] = []
    launch_arg_count: int | None = None
    for node in ast.walk(tree):
        if isinstance(node, ast.ClassDef) and node.name == "_FlashFwdFp8TileSkipKernel":
            for item in node.body:
                if isinstance(item, ast.FunctionDef) and item.name == "__call__":
                    for arg in item.args.args[1:]:
                        ann = ast.unparse(arg.annotation) if arg.annotation is not None else "stream"
                        if ann == "cutlass.Int64":
                            call_types.append("q")
                        elif ann == "cutlass.Int32":
                            call_types.append("i")
                        elif ann == "cutlass.Float32":
                            call_types.append("f")
                        else:
                            call_types.append("Q")
        elif isinstance(node, ast.FunctionDef) and node.name == "flash_fwd_fp8_probe_c_cute":
            for sub in ast.walk(node):
                if isinstance(sub, ast.Call) and isinstance(sub.func, ast.Name) and sub.func.id == "launch_compiled":
                    # First 4 positional args are (cache, key, builder, abi_fmt); rest are ABI args.
                    launch_arg_count = len(sub.args) - 4
    expected_fmt = "".join(call_types)
    assert expected_fmt == gate86._PROBE_C_ABI_FMT
    assert launch_arg_count == len(gate86._PROBE_C_ABI_FMT)
