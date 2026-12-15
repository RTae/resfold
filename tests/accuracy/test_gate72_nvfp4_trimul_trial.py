"""Mac-side CPU unit tests for Gate 72 Stage 0b Blackwell sm_120 NVFP4 TriMul + 4b+4b Pair trial."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import _gate72_cublaslt_nvfp4 as g72_lt
from benchmarks.kernels import _gate72_pair_4b4b as g72_pair
from benchmarks.kernels import gate72_nvfp4_trimul_trial as g72
from benchmarks.run import resfold_e2e as e2e_driver
from src.kernels.primitives import gated_linear_unit, layer_norm
from src.models.af3 import OfficialAF3Config
from src.models.af3 import random_official_params as random_af3_params

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_gate72_symbols_and_cpp20_syntax_and_wrapper():
    """Rule 47: resolve every exported build symbol and syntax-check C++20 cuBLASLt source on Mac."""
    for mod, names in (
        (
            g72_lt,
            (
                "swizzle_nvfp4_scales",
                "unswizzle_nvfp4_scales",
                "quantize_nvfp4_to_packed_torch",
                "dequantize_nvfp4_packed_torch",
                "check_gate72_cpp_syntax",
                "load_gate72_cublaslt_extension",
                "verify_nvfp4_nonuniform_scales",
                "verify_cublaslt_batched_per_channel_scales",
                "TorchScaledMMDispatcher",
            ),
        ),
        (
            g72_pair,
            (
                "compute_exact_bytes_per_pair",
                "pack_de0_t16_nvfp4_4b4b_torch",
                "unpack_de0_t16_nvfp4_4b4b_torch",
                "pack_de0_t16_i4_i4lo_torch",
                "unpack_de0_t16_i4_i4lo_torch",
                "pcie_stretch_passes",
                "evaluate_pair_stage0_verdict",
                "run_pair_4b4b_trial",
            ),
        ),
        (
            g72,
            (
                "extract_band_w1_and_zero_off",
                "diag_w1_contract_reference",
                "reference_trimul_fp32",
                "compute_static_glu_nvfp4_g_scale",
                "fused_pure_bulk_trimul_reference_torch",
                "project_nvfp4_fused_triton",
                "epilogue_scaled_nvfp4_triton",
                "NVFP4TriMulRunner",
                "extract_af3_block0_input",
                "load_real_af3_block0_input",
                "evaluate_trimul_stage0_verdict",
                "run_trimul_trial",
                "run_cpu_self_check",
            ),
        ),
    ):
        for name in names:
            assert hasattr(mod, name), f"missing symbol {name} in {mod.__name__}"

    cpp_res = g72_lt.check_gate72_cpp_syntax()
    assert cpp_res["passed"], f"C++20 syntax check failed: {cpp_res}"
    assert cpp_res["structural_ok"]
    assert cpp_res["compiler_ok"]

    wrapper = REPO_ROOT / "benchmarks/cluster/gate72_stage0_job.sh"
    assert wrapper.is_file()
    proc = subprocess.run(["bash", "-n", str(wrapper)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, f"bash -n failed: {proc.stderr}"

    # Verify zero hardcoded vault paths in any Gate 72 Stage 0b file.
    for rel in (
        "benchmarks/kernels/_gate72_cublaslt_nvfp4.py",
        "benchmarks/kernels/_gate72_pair_4b4b.py",
        "benchmarks/kernels/gate72_nvfp4_trimul_trial.py",
        "benchmarks/cluster/gate72_stage0_job.sh",
    ):
        txt = (REPO_ROOT / rel).read_text(encoding="utf-8")
        assert "streamfold-note" not in txt, f"vault path leaked into {rel}"


def test_nvfp4_128x4_swizzle_bijection_and_nonuniform_matmul_reference():
    """Verify exact 128x4 swizzle bijection (matching PyTorch/cuBLASLt to_blocked) and E2M1 round-trip."""
    gen = torch.Generator(device="cpu").manual_seed(11)
    for rows, cols in ((128, 4), (256, 16), (136, 9), (300, 17)):
        raw = torch.randint(1, 126, (3, rows, cols), generator=gen, dtype=torch.uint8)
        swiz = g72_lt.swizzle_nvfp4_scales(raw)
        assert swiz.shape == (3, g72_lt.round_up(rows, 128), g72_lt.round_up(cols, 4))
        restored = g72_lt.unswizzle_nvfp4_scales(swiz, rows, cols)
        assert torch.equal(raw, restored)

        # Spot-check exact linear index formula for tile layout (r//128, kb//4, r%32, (r%128)//32, kb%4).
        n_cb = swiz.shape[-1] // 4
        flat_ch0 = swiz[0].reshape(-1)
        for r in (0, 1, 31, 32, 65, rows - 1):
            for kb in (0, 1, cols - 1):
                r_in = r % 128
                off = ((r // 128) * n_cb + (kb // 4)) * 512 + (r_in % 32) * 16 + (r_in // 32) * 4 + (kb % 4)
                assert int(flat_ch0[off].item()) == int(raw[0, r, kb].item())

    # Exact E2M1 + non-uniform UE4M3 pack/unpack on representable values.
    e2m1_vals = torch.tensor([0.0, 0.5, -1.0, 1.5, -2.0, 3.0, -4.0, 6.0], dtype=torch.float32)
    x = e2m1_vals.repeat(2, 16, 4)  # [2, 16, 32]
    # Multiply row blocks by distinct powers of two so UE4M3 scales are exact.
    x[0, :8] *= 2.0
    x[1, 8:] *= 0.5
    q, s_swiz, g_s = g72_lt.quantize_nvfp4_to_packed_torch(x)
    rec = g72_lt.dequantize_nvfp4_packed_torch(q, s_swiz, g_s, 16, 32)
    assert (rec - x).abs().max().item() < 1e-2


def test_diag_excised_w1_exact_identity_both_orientations_and_standin_guard():
    """Verify exact 3-term DiagExcised w=1 identity on non-128-multiple N=136 and fail on swapped stand-in."""
    gen = torch.Generator(device="cpu").manual_seed(23)
    c, n = 4, 136  # non-multiple of 128 (mirrors 8k_8vb4 N=8256 padding path)
    a = torch.randn((c, n, n), generator=gen, dtype=torch.float32)
    b = torch.randn((c, n, n), generator=gen, dtype=torch.float32)
    idx = torch.arange(n)
    a[:, idx, idx] *= 30.0
    b[:, idx, idx] *= 30.0
    a[:, idx[:-1], idx[1:]] *= 10.0
    b[:, idx[1:], idx[:-1]] *= 10.0

    # Outgoing: Y[c, i, j] = sum_k a[c, i, k] b[c, j, k] across multiple uneven bands.
    exact_out = torch.bmm(a, b.transpose(1, 2))
    chunks = []
    for r0 in range(0, n, 40):
        r1 = min(n, r0 + 40)
        chunks.append(g72.diag_w1_contract_reference(a[:, r0:r1, :], b, row_offset=r0, quantize_off=False))
    rec_out = torch.cat(chunks, dim=1)
    assert (rec_out - exact_out).abs().max().item() < 2e-3

    # Incoming: Y[c, i, j] = sum_k b[c, k, i] a[c, k, j] = (a^T @ b)[c, j, i]^T.
    exact_in = torch.einsum("ckj,cki->cij", a, b)
    a_t = a.transpose(1, 2).contiguous()
    b_t = b.transpose(1, 2).contiguous()
    in_chunks = []
    for r0 in range(0, n, 40):
        r1 = min(n, r0 + 40)
        y_t = g72.diag_w1_contract_reference(a_t[:, r0:r1, :], b_t, row_offset=r0, quantize_off=False)
        in_chunks.append(y_t.transpose(1, 2))
    rec_in = torch.cat(in_chunks, dim=2)
    assert (rec_in - exact_in).abs().max().item() < 2e-3

    # Quantized bulk + exact w=1 band must crush error vs unexcised bulk under 30x diagonal spike.
    rec_q_excised = g72.diag_w1_contract_reference(a, b, row_offset=0, quantize_off=True)
    ap_raw, as_raw, ag_raw = g72_lt.quantize_nvfp4_to_packed_torch(torch.nn.functional.pad(a, (0, g72_lt.round_up(n, 32) - n)))
    bp_raw, bs_raw, bg_raw = g72_lt.quantize_nvfp4_to_packed_torch(torch.nn.functional.pad(b, (0, g72_lt.round_up(n, 32) - n)))
    a_raw = g72_lt.dequantize_nvfp4_packed_torch(ap_raw, as_raw, ag_raw, n, g72_lt.round_up(n, 32))[:, :, :n]
    b_raw = g72_lt.dequantize_nvfp4_packed_torch(bp_raw, bs_raw, bg_raw, n, g72_lt.round_up(n, 32))[:, :, :n]
    err_excised = (rec_q_excised - exact_out).pow(2).mean().sqrt().item()
    err_unexcised = (torch.bmm(a_raw, b_raw.transpose(1, 2)) - exact_out).pow(2).mean().sqrt().item()
    assert err_excised < err_unexcised * 0.5

    # Deliberately broken stand-in (swapped channels) MUST fail parity cleanly.
    swapped = rec_out.roll(shifts=1, dims=0)
    rel_swapped = (swapped - exact_out).pow(2).mean().sqrt().item() / exact_out.pow(2).mean().sqrt().item()
    assert rel_swapped > 0.5


def test_pair_4b4b_exact_bytes_diag_preservation_symmetry_and_pcie_scaling():
    """Verify exact byte counts, i==j preservation, row-vs-col symmetry, and >= 4 GiB PCIe scaling."""
    b_nv = g72_pair.compute_exact_bytes_per_pair("de0_t16_nvfp4_4b4b", 8256)
    b_i4 = g72_pair.compute_exact_bytes_per_pair("de0_t16_i4_i4lo", 8256)
    b_i48 = g72_pair.compute_exact_bytes_per_pair("int4_i8lo", 8256)
    b_mx = g72_pair.compute_exact_bytes_per_pair("mxfp8_i4lo", 8256)

    # Host cut >= 45% vs int4_i8lo; GPU cut >= 45% vs mxfp8_i4lo.
    assert (1.0 - b_nv["host_bytes"] / b_i48["host_bytes"]) * 100.0 >= 47.0
    assert (1.0 - b_nv["gpu_bytes"] / b_mx["gpu_bytes"]) * 100.0 >= 45.0
    assert (1.0 - b_i4["host_bytes"] / b_i48["host_bytes"]) * 100.0 >= 52.0
    assert (1.0 - b_i4["gpu_bytes"] / b_mx["gpu_bytes"]) * 100.0 >= 51.0

    # Round-trip, exact i==j BF16 preservation, and bit-identical row/column symmetry on 64x64 grid.
    gen = torch.Generator(device="cpu").manual_seed(31)
    z = torch.randn((64, 64, 128), generator=gen, dtype=torch.bfloat16)
    idx = torch.arange(64)
    z[idx, idx] *= 25.0
    delta = 0.05 * torch.randn((64, 64, 128), generator=gen, dtype=torch.bfloat16)

    for pack_fn, unpack_fn in (
        (g72_pair.pack_de0_t16_nvfp4_4b4b_torch, g72_pair.unpack_de0_t16_nvfp4_4b4b_torch),
        (g72_pair.pack_de0_t16_i4_i4lo_torch, g72_pair.unpack_de0_t16_i4_i4lo_torch),
    ):
        p_full = pack_fn(z, r0=0, c0=0, delta=delta)
        assert tuple(p_full["diag_1d"].shape) == (64, 128)
        assert p_full["diag_1d"].dtype == torch.bfloat16
        u_full = unpack_fn(p_full, r0=0, c0=0, include_lo=True)
        u_hi = unpack_fn(p_full, r0=0, c0=0, include_lo=False)
        target = (z.float() + delta.float()).to(torch.bfloat16)
        assert torch.equal(u_full[idx, idx], target[idx, idx])
        assert torch.equal(u_hi[idx, idx], target[idx, idx])

        # 2-limb residual must substantially beat 1-limb hi-only RMSE.
        rmse_full = (u_full.float() - target.float()).pow(2).mean().sqrt().item()
        rmse_hi = (u_hi.float() - target.float()).pow(2).mean().sqrt().item()
        assert rmse_full < rmse_hi * 0.5

        # Row band [0:32, 32:64] vs column band [32:64, 0:32]^T must unpack bit-identically.
        tile = z[0:32, 32:64].contiguous()
        p_row = pack_fn(tile, r0=0, c0=32)
        p_col = pack_fn(tile.transpose(0, 1).contiguous(), r0=32, c0=0)
        u_row = unpack_fn(p_row, r0=0, c0=32)
        u_col = unpack_fn(p_col, r0=32, c0=0).transpose(0, 1).contiguous()
        assert torch.equal(u_row, u_col)

    # Rule 40: PCIe stretch scaling must move >= 4 GiB.
    band_bytes = 256 * 8256 * 72
    passes = g72_pair.pcie_stretch_passes(band_bytes)
    assert passes * band_bytes >= g72_pair.MIN_PCIE_STRETCH_BYTES
    assert (passes - 1) * band_bytes < g72_pair.MIN_PCIE_STRETCH_BYTES


def test_stage0_verdict_stop_rule_boundaries():
    """Verify hard Stage 0 GO/NO-GO boundaries (4k >= 1.25x, 8k >= 1.40x, determinism, zero-time, pair cut)."""
    good_trimul = {
        "cases": {
            "4k_10fd": {
                "tokens": 4096,
                "fastest_bf16_median_ms": 72.0,
                "band_sweep": {
                    "band_1024": {
                        "candidates": {
                            "nvfp4_cublaslt_cached_loop": {
                                "status": "ok",
                                "median_ms": 50.0,  # 1.44x >= 1.25x
                                "deterministic_5x": True,
                                "parity_ok": True,
                            }
                        }
                    }
                },
            },
            "8k_8vb4": {
                "tokens": 8256,
                "fastest_bf16_median_ms": 440.0,
                "band_sweep": {
                    "band_1024": {
                        "candidates": {
                            "nvfp4_cublaslt_cached_loop": {
                                "status": "ok",
                                "median_ms": 250.0,  # 1.76x >= 1.40x
                                "deterministic_5x": True,
                                "parity_ok": True,
                            }
                        }
                    }
                },
            },
        }
    }
    assert g72.evaluate_trimul_stage0_verdict(good_trimul)["verdict"] == "GO"

    # Fail 4k < 1.25x.
    slow_4k = json.loads(json.dumps(good_trimul))
    slow_4k["cases"]["4k_10fd"]["band_sweep"]["band_1024"]["candidates"]["nvfp4_cublaslt_cached_loop"]["median_ms"] = 60.0
    v_slow4k = g72.evaluate_trimul_stage0_verdict(slow_4k)
    assert v_slow4k["verdict"] == "NO-GO" and any("1.25x" in r for r in v_slow4k["reasons"])

    # Fail 8k < 1.40x.
    slow_8k = json.loads(json.dumps(good_trimul))
    slow_8k["cases"]["8k_8vb4"]["band_sweep"]["band_1024"]["candidates"]["nvfp4_cublaslt_cached_loop"]["median_ms"] = 330.0
    v_slow8k = g72.evaluate_trimul_stage0_verdict(slow_8k)
    assert v_slow8k["verdict"] == "NO-GO" and any("1.40x" in r for r in v_slow8k["reasons"])

    # Fail zero-time guard (rule 48) and nondeterminism (rule 16).
    zero_t = json.loads(json.dumps(good_trimul))
    zero_t["cases"]["8k_8vb4"]["band_sweep"]["band_1024"]["candidates"]["nvfp4_cublaslt_cached_loop"]["median_ms"] = 0.0
    assert g72.evaluate_trimul_stage0_verdict(zero_t)["verdict"] == "NO-GO"

    nondet = json.loads(json.dumps(good_trimul))
    nondet["cases"]["4k_10fd"]["band_sweep"]["band_1024"]["candidates"]["nvfp4_cublaslt_cached_loop"]["deterministic_5x"] = False
    assert g72.evaluate_trimul_stage0_verdict(nondet)["verdict"] == "NO-GO"

    # Pair stop-rule boundary.
    good_pair = {
        "primary_candidate": "de0_t16_nvfp4_4b4b",
        "shapes": {
            "n8256": {
                "formats": {
                    "de0_t16_nvfp4_4b4b": {
                        "bytes": g72_pair.compute_exact_bytes_per_pair("de0_t16_nvfp4_4b4b", 8256),
                        "pack_ms": {"median_ms": 1.1},
                        "unpack_ms": {"median_ms": 0.9},
                        "triton_torch_parity_ok": True,
                        "row_col_symmetry_ok": True,
                    },
                    "int4_i8lo": {
                        "bytes": g72_pair.compute_exact_bytes_per_pair("int4_i8lo", 8256),
                        "pack_ms": {"median_ms": 1.0},
                        "unpack_ms": {"median_ms": 1.0},
                    },
                    "mxfp8_i4lo": {
                        "bytes": g72_pair.compute_exact_bytes_per_pair("mxfp8_i4lo", 8256),
                        "pack_ms": {"median_ms": 1.0},
                        "unpack_ms": {"median_ms": 1.0},
                    },
                }
            }
        },
    }
    assert g72_pair.evaluate_pair_stage0_verdict(good_pair)["verdict"] == "GO"
    slow_pair = json.loads(json.dumps(good_pair))
    slow_pair["shapes"]["n8256"]["formats"]["de0_t16_nvfp4_4b4b"]["pack_ms"]["median_ms"] = 1.6  # (1.6+0.9)/2.0 = 1.25x > 1.15x
    assert g72_pair.evaluate_pair_stage0_verdict(slow_pair)["verdict"] == "NO-GO"


def test_extract_af3_block0_input_cpu_real_model_path():
    """Verify real AF3Model block-0 extraction path end-to-end on CPU with random params + synthetic AF3 batch."""
    device = torch.device("cpu")
    params = random_af3_params(seed=1).to(device=device)
    config = OfficialAF3Config(num_msa=4)
    batch = e2e_driver._synthetic_af3_batch(16, seed=1)
    act, pair_mask, w_out, w_in = g72.extract_af3_block0_input(params, config, batch, device, seed=1)
    assert tuple(act.shape) == (16, 16, 128)
    assert act.dtype == torch.bfloat16
    assert act.is_contiguous()
    assert torch.isfinite(act).all()
    assert tuple(pair_mask.shape) == (16, 16)
    assert pair_mask.dtype == torch.bool
    assert tuple(w_out.w_gate.shape) == (128, 256)
    assert tuple(w_in.w_gate.shape) == (128, 256)


def test_triton_kernels_static_safety_guards():
    """AST guard banning known Triton JIT hazards across all Gate 72 Triton kernels."""
    kernel_files = (
        REPO_ROOT / "benchmarks/kernels/gate72_nvfp4_trimul_trial.py",
        REPO_ROOT / "benchmarks/kernels/_gate72_pair_4b4b.py",
    )
    scanned_kernels: set[str] = set()
    for path in kernel_files:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if not isinstance(node, ast.FunctionDef):
                continue
            is_jit = any(
                (isinstance(d, ast.Attribute) and d.attr == "jit")
                or (isinstance(d, ast.Call) and isinstance(d.func, ast.Attribute) and d.func.attr == "jit")
                for d in node.decorator_list
            )
            if not is_jit:
                continue
            scanned_kernels.add(node.name)
            param_names = {a.arg for a in node.args.args}
            for sub in ast.walk(node):
                # 0. Ban Python BoolOp (`and`/`or`) on runtime tensors inside @triton.jit.
                assert not isinstance(sub, ast.BoolOp), (
                    f"{path.name}:{sub.lineno}: avoid Python and/or in @triton.jit; use &/| or nested if"
                )
                if not isinstance(sub, ast.Call):
                    continue
                if isinstance(sub.func, ast.Attribute):
                    # 1. Ban tl.zeros_like(..., dtype=...)
                    if sub.func.attr == "zeros_like":
                        assert all(kw.arg != "dtype" for kw in sub.keywords), (
                            f"{path.name}:{sub.lineno}: tl.zeros_like does not accept dtype="
                        )
                    # 2. Ban tl.full([], ...) and runtime variable value in tl.full([shape], var, ...)
                    if sub.func.attr == "full" and len(sub.args) >= 2:
                        shape_arg, val_arg = sub.args[0], sub.args[1]
                        assert not (isinstance(shape_arg, ast.List) and len(shape_arg.elts) == 0), (
                            f"{path.name}:{sub.lineno}: use tl.full((), ...) instead of tl.full([], ...)"
                        )
                        is_const_val = isinstance(val_arg, ast.Constant) or (
                            isinstance(val_arg, ast.UnaryOp) and isinstance(val_arg.operand, ast.Constant)
                        )
                        assert is_const_val, f"{path.name}:{sub.lineno}: tl.full value must be a compile-time constant"
                    # 3. Ban bitcast=True inside Gate 72 Triton kernels (use .view(torch.float8_e4m3fn) pointers).
                    if sub.func.attr == "to":
                        for kw in sub.keywords:
                            assert not (
                                kw.arg == "bitcast" and isinstance(kw.value, ast.Constant) and kw.value.value is True
                            ), f"{path.name}:{sub.lineno}: avoid bitcast=True; pass typed FP8 view pointers"
                        # 4. Ban calling .to(tl.int64) directly on a plain scalar kernel parameter.
                        if isinstance(sub.func.value, ast.Name) and sub.func.value.id in param_names:
                            if sub.args and isinstance(sub.args[0], ast.Attribute) and sub.args[0].attr == "int64":
                                raise AssertionError(
                                    f"{path.name}:{sub.lineno}: do not call .to(tl.int64) on scalar param {sub.func.value.id}"
                                )
                    # 5. Ban bare Python constant as second arg to tl.div_rn.
                    if sub.func.attr == "div_rn" and len(sub.args) >= 2:
                        assert not isinstance(sub.args[1], ast.Constant), (
                            f"{path.name}:{sub.lineno}: wrap constant denominator in tl.full((), ..., tl.float32)"
                        )
    assert {"_project_nvfp4_fused_kernel", "_epilogue_scaled_nvfp4_kernel"}.issubset(scanned_kernels)


def test_cli_stage_check_runs_cleanly(tmp_path: Path):
    out_json = tmp_path / "g72_check.json"
    rc = g72.main(["--stage", "check", "--out", str(out_json)])
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["passed"] is True
    assert doc["cpp_syntax_check"]["passed"] is True
    assert doc["swizzle_bijection_ok"] is True
    assert doc["w1_algebraic_identity_ok"] is True
    assert doc["cauchy_schwarz_zero_clip_ok"] is True
    assert doc["fused_bulk_cpu_parity_ok"] is True
    assert doc["nvfp4_4b4b_8k_host_cut_pct"] >= 47.0


def test_breakdown_cli_and_summary_ceiling_math():
    """Verify --stage breakdown parser and exact per-stage speedup / ideal-fused ceiling math."""
    args = g72.build_parser().parse_args(
        ["--stage", "breakdown", "--cases", "4k_10fd,8k_8vb4", "--band-rows", "2048"]
    )
    assert args.stage == "breakdown"
    assert args.cases == "4k_10fd,8k_8vb4"
    assert args.band_rows == "2048"

    bf16 = {
        "stage1_b_proj_ms": 6.0,
        "stage1_a_proj_ms": 6.0,
        "stage2_contract_ms": 50.0,
        "stage3_out_epilogue_ms": 8.0,
        "stage_sum_ms": 70.0,
    }
    diag = {
        "stage1_b_proj_ms": 6.0,
        "stage1_b_pack_ms": 20.0,
        "stage1_a_proj_ms": 6.0,
        "stage1_a_pack_ms": 20.0,
        "stage2_contract_ms": 20.0,
        "stage3_post_contract_ms": 50.0,
        "stage3_out_epilogue_ms": 8.0,
        "stage_sum_ms": 130.0,
    }
    bulk = {
        "stage1_b_proj_ms": 6.0,
        "stage1_b_pack_ms": 18.0,
        "stage1_a_proj_ms": 6.0,
        "stage1_a_pack_ms": 18.0,
        "stage2_contract_ms": 20.0,
        "stage3_post_contract_ms": 4.0,
        "stage3_out_epilogue_ms": 8.0,
        "stage_sum_ms": 80.0,
    }
    s = g72.summarize_trimul_breakdown(
        bf16,
        diag,
        bulk,
        stage2_only_by_dispatch={"nvfp4_cublaslt_batched": 20.0, "nvfp4_torch_scaled_mm_graphed": 25.0},
    )
    assert s["bf16_non_stage2_ms"] == 20.0
    assert s["bf16_stage2_share_pct"] == round(100.0 * 50.0 / 70.0, 2)
    assert s["diag_w1"]["pack_ms"] == 40.0
    assert s["diag_w1"]["diag_epilogue_ms"] == 50.0
    assert s["diag_w1"]["stage2_speedup_vs_bf16"] == 2.5
    assert s["pure_bulk"]["ideal_fused_total_ms"] == 40.0
    assert s["pure_bulk"]["ideal_fused_speedup_vs_bf16"] == 1.75
    assert s["stage2_by_dispatch"]["nvfp4_torch_scaled_mm_graphed"]["stage2_speedup_vs_bf16"] == 2.0
    assert "fused_bulk" not in s
    assert hasattr(g72, "run_trimul_breakdown")
    assert hasattr(g72.NVFP4TriMulRunner, "run_timed_stages")


def test_static_cauchy_schwarz_g_scale_zero_clipping_and_nvfp4_rel_rms():
    """Verify exact Cauchy-Schwarz zero-clipping bound and NVFP4 rel_rms <= 1.25x of dynamic g_scale."""
    gen = torch.Generator(device="cpu").manual_seed(61)
    n, c = 64, 128
    ln_scale = (1.0 + 0.5 * torch.randn((c,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    ln_offset = (0.3 * torch.randn((c,), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    w_gate = ((1.0 / (c**0.5)) * torch.randn((c, 2 * c), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    w_proj = ((1.0 / (c**0.5)) * torch.randn((c, 2 * c), generator=gen, dtype=torch.float32)).to(torch.bfloat16)
    glu = torch.stack([w_gate.float(), w_proj.float()], dim=1)

    g_a = g72.compute_static_glu_nvfp4_g_scale(ln_scale, ln_offset, w_proj[:, 0::2])
    g_b = g72.compute_static_glu_nvfp4_g_scale(ln_scale, ln_offset, w_proj[:, 1::2])
    assert tuple(g_a.shape) == (c,) and g_a.dtype == torch.float32 and (g_a > 0).all()
    assert tuple(g_b.shape) == (c,) and g_b.dtype == torch.float32 and (g_b > 0).all()

    act_rand = torch.randn((n, n, c), generator=gen, dtype=torch.float32)
    act_spike = act_rand.clone()
    idx = torch.arange(n)
    act_spike[idx, idx] *= 30.0
    act_spike[idx[:-1], idx[1:]] *= 10.0
    act_spike[idx[1:], idx[:-1]] *= 10.0
    pair_mask = torch.ones((n, n), dtype=torch.float32)
    pair_mask[-4:, :] = 0.0
    pair_mask[:, -4:] = 0.0

    for act_in in (act_rand, act_spike):
        for fast_var in (True, False):
            x_ln = layer_norm(act_in, ln_scale.float(), ln_offset.float(), fast_variance=fast_var)
            p = (gated_linear_unit(x_ln, glu, "sigmoid").permute(2, 0, 1) * pair_mask[None]).reshape(c, 2, n, n)
            for op, g_stat in ((p[:, 0], g_a), (p[:, 1], g_b)):
                bound = g72_lt.E2M1_MAX * g72_lt.E4M3_MAX * g_stat[:, None, None]
                assert bool((op.abs() <= bound).all().item()), "Cauchy-Schwarz static bound clipped an element"

                q_dyn, s_dyn, g_dyn = g72_lt.quantize_nvfp4_to_packed_torch(op)
                rec_dyn = g72_lt.dequantize_nvfp4_packed_torch(q_dyn, s_dyn, g_dyn, n, n)
                q_stat, s_stat, _ = g72_lt.quantize_nvfp4_to_packed_torch(op, g_scale=g_stat)
                rec_stat = g72_lt.dequantize_nvfp4_packed_torch(q_stat, s_stat, g_stat, n, n)

                op_rms = max(op.pow(2).mean().sqrt().item(), 1e-12)
                rel_dyn = (rec_dyn - op).pow(2).mean().sqrt().item() / op_rms
                rel_stat = (rec_stat - op).pow(2).mean().sqrt().item() / op_rms
                assert rel_stat <= 1.25 * rel_dyn, f"static rel_rms {rel_stat:.6f} > 1.25x dynamic {rel_dyn:.6f}"

    with pytest.raises(ValueError):
        g72.compute_static_glu_nvfp4_g_scale(ln_scale[:64], ln_offset, w_proj[:, 0::2])
    with pytest.raises(ValueError):
        g72.compute_static_glu_nvfp4_g_scale(ln_scale, ln_offset, w_proj[:, 0::2], safety=0.0)


def test_fused_pure_bulk_reference_parity_band_invariance_and_standin_guard():
    """Verify fused pure-bulk CPU reference parity, exact band-size invariance, and stand-in rejection."""
    for n, bands in ((32, (16, 32)), (136, (32, 64, 136))):
        act, mask, w_out, w_in = g72.make_synthetic_trimul_input(n, torch.device("cpu"), c=128, seed=72)
        if n == 32:
            mask = mask.clone()
            mask[-3:, :] = False
            mask[:, -3:] = False

        outs_by_orient: dict[bool, torch.Tensor] = {}
        refs_by_orient: dict[bool, torch.Tensor] = {}
        for outgoing, ww in ((True, w_out), (False, w_in)):
            ref = g72.reference_trimul_fp32(act, mask, ww, outgoing=outgoing, fast_variance=True, residual=True)
            full_out = g72.fused_pure_bulk_trimul_reference_torch(
                act, mask, ww, outgoing=outgoing, fast_variance=True, residual=True, band_rows=bands[-1]
            )
            ref_rms = max(ref.pow(2).mean().sqrt().item(), 1e-12)
            rel_err = (full_out - ref).pow(2).mean().sqrt().item() / ref_rms
            assert rel_err < 0.10, f"N={n} outgoing={outgoing} rel_rms={rel_err:.6f} too high"
            for br in bands[:-1]:
                banded = g72.fused_pure_bulk_trimul_reference_torch(
                    act, mask, ww, outgoing=outgoing, fast_variance=True, residual=True, band_rows=br
                )
                assert torch.equal(banded, full_out), f"band_rows={br} diverged from {bands[-1]} at N={n}"
            outs_by_orient[outgoing] = full_out
            refs_by_orient[outgoing] = ref

        # Verify residual=False path matches non-residual reference on small case.
        if n == 32:
            ref_nores = g72.reference_trimul_fp32(act, mask, w_out, outgoing=True, residual=False)
            fus_nores = g72.fused_pure_bulk_trimul_reference_torch(
                act, mask, w_out, outgoing=True, residual=False, band_rows=16
            )
            rel_nores = (fus_nores - ref_nores).pow(2).mean().sqrt().item() / max(
                ref_nores.pow(2).mean().sqrt().item(), 1e-12
            )
            assert rel_nores < 0.15

        # Broken stand-ins (channel-rolled and orientation-swapped) MUST fail parity cleanly.
        ref_rms_out = max(refs_by_orient[True].pow(2).mean().sqrt().item(), 1e-12)
        rolled = outs_by_orient[True].roll(shifts=1, dims=-1)
        rel_rolled = (rolled - refs_by_orient[True]).pow(2).mean().sqrt().item() / ref_rms_out
        assert rel_rolled > 0.5
        rel_swapped_orient = (outs_by_orient[False] - refs_by_orient[True]).pow(2).mean().sqrt().item() / ref_rms_out
        assert rel_swapped_orient > 0.25


def test_fused_bulk_breakdown_summary_and_runner_validation():
    """Verify summarize_trimul_breakdown fused_bulk metrics and NVFP4TriMulRunner fused_stages validation."""
    bf16 = {
        "stage1_b_proj_ms": 6.0,
        "stage1_a_proj_ms": 6.0,
        "stage2_contract_ms": 50.0,
        "stage3_out_epilogue_ms": 8.0,
        "stage_sum_ms": 70.0,
    }
    bulk = {
        "stage1_b_proj_ms": 6.0,
        "stage1_b_pack_ms": 18.0,
        "stage1_a_proj_ms": 6.0,
        "stage1_a_pack_ms": 18.0,
        "stage2_contract_ms": 20.0,
        "stage3_post_contract_ms": 4.0,
        "stage3_out_epilogue_ms": 8.0,
        "stage_sum_ms": 80.0,
    }
    fused = {
        "stage1_b_proj_ms": 6.5,
        "stage1_b_pack_ms": 0.0,
        "stage1_a_proj_ms": 6.5,
        "stage1_a_pack_ms": 0.0,
        "stage2_contract_ms": 20.0,
        "stage3_post_contract_ms": 0.0,
        "stage3_out_epilogue_ms": 9.0,
        "stage_sum_ms": 42.0,
    }
    s_with_bulk = g72.summarize_trimul_breakdown(bf16, None, bulk, fused_bulk_stages=fused)
    fb = s_with_bulk["fused_bulk"]
    assert fb["stage_sum_ms"] == 42.0
    assert fb["speedup_vs_bf16"] == round(70.0 / 42.0, 4)
    assert fb["stage2_speedup_vs_bf16"] == 2.5
    assert fb["non_stage2_ms"] == 22.0
    assert fb["ideal_ceiling_capture_pct"] == round(100.0 * 40.0 / 42.0, 2)

    s_no_bulk = g72.summarize_trimul_breakdown(bf16, None, None, fused_bulk_stages=fused)
    assert s_no_bulk["fused_bulk"]["ideal_ceiling_capture_pct"] is None

    # NVFP4TriMulRunner must reject fused_stages=True combined with excise_w1=True.
    act, mask, w_out, _ = g72.make_synthetic_trimul_input(16, torch.device("cpu"), c=128, seed=72)
    with pytest.raises(ValueError, match="fused_stages"):
        g72.NVFP4TriMulRunner(
            w_out,
            act,
            dispatch_mode="nvfp4_cublaslt_batched",
            band_rows=16,
            outgoing=True,
            ext=None,
            workspace=torch.empty(16, dtype=torch.uint8),
            excise_w1=True,
            fused_stages=True,
        )

    # Fused Triton wrappers must fail clearly when Triton/CUDA is unavailable (no silent fallback).
    if not g72._triton_available():
        glu_a = torch.stack([w_out.w_gate[:, 0::2], w_out.w_projection[:, 0::2]], dim=1).contiguous()
        g_a = g72.compute_static_glu_nvfp4_g_scale(w_out.ln_scale, w_out.ln_offset, w_out.w_projection[:, 0::2])
        with pytest.raises(RuntimeError):
            g72.project_nvfp4_fused_triton(
                act, w_out.ln_scale, w_out.ln_offset, glu_a, mask.to(act.dtype), g_a, outgoing=True
            )
        with pytest.raises(RuntimeError):
            g72.epilogue_scaled_nvfp4_triton(
                torch.empty((128, 128, 128), dtype=torch.bfloat16),
                act,
                w_out.ln_scale,
                w_out.ln_offset,
                w_out.center_scale,
                w_out.center_offset,
                w_out.w_output,
                w_out.w_gating,
                g_a * g_a,
                act.clone(),
                True,
                outgoing=True,
            )
