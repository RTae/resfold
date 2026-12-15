"""Mac-side CPU tests for Gate 78 (Decision 10a): Pure-Bulk CuTe DSL FP8 TriAttn Trial."""

from __future__ import annotations

import ast
import json
import subprocess
from pathlib import Path

import pytest
import torch

from benchmarks.kernels import gate78_fp8_cute_triattn_trial as g78
from src.kernels import constants as kconst
from src.kernels.flash_attention import reference_attention
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.ops.triangle import triangle_attention

REPO_ROOT = Path(__file__).resolve().parents[2]
TRIAL_PATH = REPO_ROOT / "benchmarks/kernels/gate78_fp8_cute_triattn_trial.py"
JOB_SCRIPT_PATH = REPO_ROOT / "benchmarks/cluster/gate78_fp8_triattn_job.sh"
TEST_PATH = Path(__file__).resolve()


def test_m16n8k32_fragment_bijection_and_bank_conflict_free() -> None:
    """Exact 32-lane warp simulation proves 0.0 algebraic error on integer E4M3 and <1e-6 on exact-representable P @ V."""
    res = g78.verify_m16n8k32_fragment_bijection()
    assert res["passed"] is True, res
    assert res["qk_int_max_abs"] == 0.0
    assert res["pv_int_max_abs"] == 0.0
    assert res["bank_conflict_free"] is True
    assert res["broken_perm_max_abs"] > 10.0

    # Extra explicit check on exact binary fractions (powers of two / halves) -> < 1e-6!
    gen = torch.Generator(device="cpu").manual_seed(99)
    q_f8 = (torch.randint(-8, 9, (16, 32), generator=gen).float() * 0.25).to(torch.float8_e4m3fn)
    k_f8 = (torch.randint(-8, 9, (64, 32), generator=gen).float() * 0.25).to(torch.float8_e4m3fn)
    p_f8 = (torch.randint(0, 17, (16, 64), generator=gen).float() * 0.5).to(torch.float8_e4m3fn)
    v_f8 = (torch.randint(-8, 9, (64, 32), generator=gen).float() * 0.25).to(torch.float8_e4m3fn)
    s_sim, o_sim = g78.simulate_warp_fp8_qk_and_pv(
        q_f8.view(torch.uint8), k_f8.view(torch.uint8), p_f8.float(), v_f8.view(torch.uint8)
    )
    assert float((s_sim - (q_f8.float() @ k_f8.float().T)).abs().max().item()) < 1e-6
    assert float((o_sim - (p_f8.float() @ v_f8.float())).abs().max().item()) < 1e-6

    # Verify V_K16_PERM bit formula matches V_K16_PERM tuple for all 16 slots.
    for slot in range(16):
        formula = ((slot & 2) << 2) | ((slot >> 2) << 1) | (slot & 1)
        assert formula == g78.V_K16_PERM[slot]
    assert sorted(g78.V_K16_PERM) == list(range(16))


def test_fp8_reference_parity_small_tail_masked_and_both_orientations() -> None:
    """Verify FP8 E4M3 reference parity on N=16, N=137, masked/all-masked rows, and starting/ending full-op."""
    res = g78.verify_fp8_reference_parity()
    assert res["passed"] is True, res
    assert res["broken_standin_rejected"] is True
    assert res["broken_standin_rel_l2"] > 0.5
    names = {c["name"] for c in res["checks"]}
    assert {"attn_n16_where", "attn_n137_where", "attn_n137_additive", "fullop_n137_starting", "fullop_n137_ending"}.issubset(names)
    for chk in res["checks"]:
        assert chk["ok"] is True, chk
        assert chk["rel_l2"] < 0.02, chk

    # Verify prequant accepts non-contiguous strided Q/K/V views (starting & ending) with exact V unpermute roundtrip.
    gen = torch.Generator(device="cpu").manual_seed(7802)
    b, h, n, d = 3, 4, 137, 32
    proj_start = torch.randn((b, n, 4 * h * d), generator=gen, dtype=torch.bfloat16)
    qs, ks, vs, _ = proj_start.split(h * d, dim=-1)
    q_v = qs.unflatten(-1, (h, d)).permute(0, 2, 1, 3)
    k_v = ks.unflatten(-1, (h, d)).permute(0, 2, 1, 3)
    v_v = vs.unflatten(-1, (h, d)).permute(0, 2, 1, 3)
    assert not q_v.is_contiguous()
    q_f8, s_q, k_f8, s_k, v_f8_p, s_v = g78.prequant_qkv_fp8_torch(q_v, k_v, v_v)
    assert q_f8.shape == (b, h, n, 32)
    assert k_f8.shape == (b, h, 192, 32)
    assert v_f8_p.shape == (b, h, 32, 192)
    assert s_q.shape == (b, h, n) and s_k.shape == (b, h) and s_v.shape == (b, h, 32)
    # Tail padding positions [137..191] in k_f8 must be exact zeros.
    assert bool((k_f8[:, :, n:, :].float() == 0.0).all().item())
    # Unpermuted V * s_v reconstructs v_v within FP8 E4M3 quantization tolerance.
    v_rec = g78.unpermute_v_fp8_torch(v_f8_p, tk=n, d=d) * s_v[:, :, None, :d]
    v_rel = float((v_rec - v_v.float()).norm().item() / v_v.float().norm().item())
    assert v_rel < 0.04

    # Verify full-op with non-AF3 conventions (ending + masked cols + D=32) matches reference closely.
    act, pmask, ws, we = g78.make_synthetic_triattn_input(37, torch.device("cpu"), seed=7803)
    pmask[0, :] = False
    for tr, w_op in ((False, ws), (True, we)):
        ref = triangle_attention(
            act.clone(), pmask, w_op, transpose=tr, band_rows=16, backend="torch",
            fast_variance=AF3_TRUNK_CONVENTIONS.triangle_attention_fast_variance,
            key_mask_swapped=AF3_TRUNK_CONVENTIONS.key_mask_swapped,
            bias_from_untransposed=AF3_TRUNK_CONVENTIONS.bias_from_untransposed,
            mask_mode=AF3_TRUNK_CONVENTIONS.triangle_mask_mode,
        ).float()
        got = g78.fp8_fullop_triangle_attention_torch(act.clone(), pmask, w_op, transpose=tr, band_rows=16).float()
        assert torch.isfinite(got).all()
        assert float((got - ref).norm().item() / ref.norm().item()) < 0.02


def test_bias_log2_hoist_equivalence_and_broken_standin_guard() -> None:
    """Verify bias * LOG2_E hoist is exact in FP32 (0.0) and tightly equivalent in BF16, and broken stand-in fails."""
    hoist = g78.verify_bias_log2_hoist_equivalence()
    assert hoist["passed"] is True, hoist
    assert hoist["fp32_exact_max_abs"] == 0.0
    assert hoist["bf16_hoist_rel_l2"] < 5e-3

    # Verify wrong bias_prescaled_log2 flag (forgetting to scale bias when flag=True) diverges measurably!
    gen = torch.Generator(device="cpu").manual_seed(7804)
    q = (0.4 * torch.randn((1, 4, 32, 32), generator=gen)).to(torch.bfloat16)
    k = (0.4 * torch.randn((1, 4, 32, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.5 * torch.randn((1, 4, 32, 32), generator=gen)).to(torch.bfloat16)
    bias = (2.0 * torch.randn((1, 4, 32, 32), generator=gen)).to(torch.bfloat16)
    ref = reference_attention(q, k, v, bias=bias, mask_mode="where").float()
    q_f8, s_q, k_f8, s_k, v_f8_p, s_v = g78.prequant_qkv_fp8_torch(q, k, v)
    wrong_flag = g78.fp8_flash_attention_reference_torch(
        q_f8, s_q, k_f8, s_k, v_f8_p, s_v, tk=32, d=32, bias=bias, bias_prescaled_log2=True, out_dtype=torch.float32
    )
    rel_wrong = float((wrong_flag - ref).norm().item() / ref.norm().item())
    assert rel_wrong > 0.05


def test_stop_rule_evaluator_boundaries() -> None:
    """Verify Gate 78 stop-rule thresholds: 4k>=1.30x, 8k>=1.35x, det5, parity_ok, spread<5%, zero-time guard."""
    def _base_report() -> dict:
        return {
            "precheck": {"passed": True},
            "parity_ok": True,
            "fullop_rows": [
                {
                    "case": "4k_10fd",
                    "tokens": 4096,
                    "orientation": "starting",
                    "arm": "bf16_cute",
                    "median_ms": 209.0,
                    "spread_pct": 0.8,
                    "deterministic_5x": True,
                    "parity_ok": True,
                    "speedup_vs_bf16_cute": 1.0,
                    "accuracy": {"finite": True, "rel_rmse": 0.0},
                },
                {
                    "case": "4k_10fd",
                    "tokens": 4096,
                    "orientation": "starting",
                    "arm": "fp8_cute_fullop",
                    "median_ms": 150.0,
                    "spread_pct": 1.2,
                    "deterministic_5x": True,
                    "parity_ok": True,
                    "speedup_vs_bf16_cute": 1.3933,
                    "accuracy": {"finite": True, "rel_rmse": 0.018},
                },
                {
                    "case": "8k_8vb4",
                    "tokens": 8256,
                    "orientation": "starting",
                    "arm": "bf16_cute",
                    "median_ms": 1610.0,
                    "spread_pct": 0.7,
                    "deterministic_5x": True,
                    "parity_ok": True,
                    "speedup_vs_bf16_cute": 1.0,
                    "accuracy": {"finite": True, "rel_rmse": 0.0},
                },
                {
                    "case": "8k_8vb4",
                    "tokens": 8256,
                    "orientation": "starting",
                    "arm": "fp8_cute_fullop",
                    "median_ms": 1120.0,
                    "spread_pct": 1.1,
                    "deterministic_5x": True,
                    "parity_ok": True,
                    "speedup_vs_bf16_cute": 1.4375,
                    "accuracy": {"finite": True, "rel_rmse": 0.021},
                },
            ],
        }

    # 1. Passing GO case.
    v_go = g78.evaluate_gate78_verdict(_base_report())
    assert v_go["status"] == "GO" and v_go["passed"] is True, v_go

    # 2. 4k < 1.30x -> NO_GO.
    rep = _base_report()
    rep["fullop_rows"][1]["speedup_vs_bf16_cute"] = 1.29
    v = g78.evaluate_gate78_verdict(rep)
    assert v["status"] == "NO_GO" and v["passed"] is False
    assert any("4k fullop speedup" in r for r in v["reasons"])

    # 3. 8k < 1.35x -> NO_GO.
    rep = _base_report()
    rep["fullop_rows"][3]["speedup_vs_bf16_cute"] = 1.34
    v = g78.evaluate_gate78_verdict(rep)
    assert v["status"] == "NO_GO" and v["passed"] is False
    assert any("8k fullop speedup" in r for r in v["reasons"])

    # 4. Nondeterministic -> NO_GO.
    rep = _base_report()
    rep["fullop_rows"][1]["deterministic_5x"] = False
    v = g78.evaluate_gate78_verdict(rep)
    assert v["status"] == "NO_GO" and v["passed"] is False
    assert any("deterministic_5x" in r for r in v["reasons"])

    # 5. parity_ok False -> NO_GO.
    rep = _base_report()
    rep["parity_ok"] = False
    assert g78.evaluate_gate78_verdict(rep)["passed"] is False

    # 6. spread_pct >= 5.0 -> NO_GO.
    rep = _base_report()
    rep["fullop_rows"][1]["spread_pct"] = 5.0
    v = g78.evaluate_gate78_verdict(rep)
    assert v["passed"] is False
    assert any("spread_pct" in r for r in v["reasons"])

    # 7. Zero-time guard -> NO_GO.
    rep = _base_report()
    rep["fullop_rows"][0]["median_ms"] = 0.0
    v = g78.evaluate_gate78_verdict(rep)
    assert v["passed"] is False
    assert any("median_ms" in r for r in v["reasons"])


def test_cli_stage_check_exits_zero(tmp_path: Path) -> None:
    """Verify `--stage check` CLI runs cleanly on Mac CPU, exits 0, and emits passed=true JSON."""
    out_json = tmp_path / "gate78_check.json"
    rc = g78.main(["--stage", "check", "--out", str(out_json)])
    assert rc == 0
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["passed"] is True
    assert doc["smem_default"]["smem_bytes"] == 41088
    assert doc["smem_default"]["fits_2ctas_per_sm120"] is True
    assert doc["fragment_bijection"]["passed"] is True
    assert doc["fp8_reference_parity"]["passed"] is True
    assert doc["bias_log2_hoist"]["passed"] is True


def test_slurm_wrapper_bash_syntax_and_defaults() -> None:
    """Verify `bash -n` on `gate78_fp8_triattn_job.sh` and required `fuse3`/`pro6000-any`/`cute` defaults."""
    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT_PATH)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr
    text = JOB_SCRIPT_PATH.read_text(encoding="utf-8")
    assert "pro6000-any" in text
    assert 'BACKEND="${G78_BACKEND:-cute}"' in text
    assert "gpu_env.sh" in text
    assert "gate78_fp8_cute_triattn_trial.py" in text


def test_triton_ast_safety_and_cute_abi_guards() -> None:
    """Static AST audit of Triton JIT safety rules, CuTe DSL PTX inline asm, and C-ABI signature match."""
    src = TRIAL_PATH.read_text(encoding="utf-8")
    tree = ast.parse(src, filename=str(TRIAL_PATH))

    # 1. Triton JIT AST safety checks.
    scanned_triton: set[str] = set()
    for node in ast.walk(tree):
        if not isinstance(node, ast.FunctionDef):
            continue
        is_triton_jit = any(
            (isinstance(d, ast.Attribute) and isinstance(d.value, ast.Name) and d.value.id == "triton" and d.attr == "jit")
            or (
                isinstance(d, ast.Call)
                and isinstance(d.func, ast.Attribute)
                and isinstance(d.func.value, ast.Name)
                and d.func.value.id == "triton"
                and d.func.attr == "jit"
            )
            for d in node.decorator_list
        )
        if not is_triton_jit:
            continue
        scanned_triton.add(node.name)
        param_names = {a.arg for a in node.args.args}
        for d in node.decorator_list:
            if isinstance(d, ast.Call):
                for kw in d.keywords:
                    if kw.arg == "do_not_specialize" and isinstance(kw.value, (ast.Tuple, ast.List)):
                        for elt in kw.value.elts:
                            assert isinstance(elt, ast.Constant) and elt.value in param_names, (
                                f"{node.name}: do_not_specialize name {ast.unparse(elt)} not in params {sorted(param_names)}"
                            )
        ksrc = ast.get_source_segment(src, node) or ""
        assert "tl.int64" in ksrc, f"{node.name} missing 64-bit tl.int64 addressing"
        assert "float8e4m3fn" not in ksrc, f"{node.name} must use tl.float8e4nv, not float8e4m3fn"
        for sub in ast.walk(node):
            assert not isinstance(sub, ast.BoolOp), (
                f"{node.name}:{sub.lineno}: ban Python and/or inside @triton.jit"
            )
            if not isinstance(sub, ast.Call) or not isinstance(sub.func, ast.Attribute):
                continue
            if sub.func.attr == "zeros_like":
                assert all(kw.arg != "dtype" for kw in sub.keywords), f"{node.name}:{sub.lineno}: no dtype in zeros_like"
            if sub.func.attr == "full" and len(sub.args) >= 2:
                shape_arg, val_arg = sub.args[0], sub.args[1]
                assert not (isinstance(shape_arg, ast.List) and len(shape_arg.elts) == 0)
                is_const = isinstance(val_arg, ast.Constant) or (
                    isinstance(val_arg, ast.UnaryOp) and isinstance(val_arg.operand, ast.Constant)
                )
                assert is_const, f"{node.name}:{sub.lineno}: tl.full value must be constant"
            if sub.func.attr == "to":
                for kw in sub.keywords:
                    assert not (kw.arg == "bitcast" and isinstance(kw.value, ast.Constant) and kw.value.value is True), (
                        f"{node.name}:{sub.lineno}: ban bitcast=True"
                    )
                if isinstance(sub.func.value, ast.Name) and sub.func.value.id in param_names:
                    if sub.args and isinstance(sub.args[0], ast.Attribute) and sub.args[0].attr == "int64":
                        raise AssertionError(f"{node.name}:{sub.lineno}: do not call .to(tl.int64) on scalar param")
            if sub.func.attr == "div_rn" and len(sub.args) >= 2:
                assert not isinstance(sub.args[1], ast.Constant), f"{node.name}:{sub.lineno}: wrap constant div_rn denom"

    assert {
        "_prequant_q_and_kv_amax_kernel",
        "_reduce_kv_scales_kernel",
        "_quant_kv_perm_kernel",
    }.issubset(scanned_triton)

    # 2. Verify _FlashFwdFp8Kernel.__call__ argument annotations match _FLASH_FP8_ABI_FMT 1-to-1!
    fp8_cls = next(
        (n for n in ast.walk(tree) if isinstance(n, ast.ClassDef) and n.name == "_FlashFwdFp8Kernel"),
        None,
    )
    assert fp8_cls is not None
    call_fn = next((m for m in fp8_cls.body if isinstance(m, ast.FunctionDef) and m.name == "__call__"), None)
    assert call_fn is not None
    type_to_fmt = {
        "cutlass.Int64": "q",
        "cutlass.Int32": "i",
        "cutlass.Float32": "f",
        "cuda_driver.CUstream": "Q",
    }
    inferred_fmt = ""
    for arg in call_fn.args.args[1:]:  # skip self
        ann_str = ast.unparse(arg.annotation) if arg.annotation is not None else ""
        assert ann_str in type_to_fmt, f"unexpected annotation {ann_str!r} on {arg.arg}"
        inferred_fmt += type_to_fmt[ann_str]
    assert inferred_fmt == g78._FLASH_FP8_ABI_FMT, f"{inferred_fmt} != {g78._FLASH_FP8_ABI_FMT}"

    # 3. Verify exact base sm_120 PTX strings (no sm_120a-only flag required) and SMEM budget.
    assert "mma.sync.aligned.m16n8k32.row.col.f32.e4m3.e4m3.f32" in src
    assert "prmt.b32 $0, $1, $2, 0x5410;" in src
    smem = g78.compute_fp8_cute_smem_bytes()
    assert smem["smem_bytes"] == 41088
    assert smem["smem_bytes"] <= kconst.RTX_4090_SHARED_MEMORY

    # 4. Verify wrappers fail cleanly on CPU instead of silent fallback.
    dummy = torch.empty((1, 4, 16, 32), dtype=torch.bfloat16)
    with pytest.raises(RuntimeError):
        g78.prequant_qkv_fp8_triton(dummy, dummy, dummy)


def test_zero_vault_path_leakage() -> None:
    """Ensure none of the Gate 78 repository files reference external research-vault paths."""
    forbidden = ("streamfold-note", "update-slide", "01-design", "02-results", "03-benchmark")
    for path in (TRIAL_PATH, JOB_SCRIPT_PATH, TEST_PATH):
        text = path.read_text(encoding="utf-8")
        # Ignore the forbidden-tuple line itself inside this test file.
        filtered = "\n".join(line for line in text.splitlines() if "forbidden = (" not in line)
        for token in forbidden:
            assert token not in filtered, f"vault path token {token!r} leaked into {path}"
