"""CPU unit tests for Gate 81B: Fused LN-QKVG-FP8 & SM120 Tile/Occupancy TriAttn Trial."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import torch

from benchmarks.kernels import gate81b_fp8_triattn_fused_trial as g81b

REPO_ROOT = Path(__file__).resolve().parents[2]
SCRIPT_PATH = REPO_ROOT / "benchmarks" / "kernels" / "gate81b_fp8_triattn_fused_trial.py"
JOB_SCRIPT_PATH = REPO_ROOT / "benchmarks" / "cluster" / "gate81b_fp8_triattn_job.sh"


def test_inverse_v_k16_perm_is_exact_bijection() -> None:
    inv = [((t & 8) >> 2) | ((t & 6) << 1) | (t & 1) for t in range(16)]
    assert sorted(inv) == list(range(16))
    for t_orig, k_dst in enumerate(inv):
        assert g81b.V_K16_PERM[k_dst] == t_orig


def test_static_cauchy_schwarz_scales_never_clip_and_match_dynamic_fp8() -> None:
    res = g81b.run_stage_check()
    assert res["passed"] is True, res
    assert res["inv_v_k16_perm_ok"] is True
    for rec in res["static_kv_parity"]:
        assert rec["no_clip"] is True
        assert rec["k_max_over_bound"] <= 1.0
        assert rec["v_max_over_bound"] <= 1.0
        assert rec["rel_rmse"] < 0.05
        assert rec["rel_rmse"] <= rec["dyn_rel_rmse"] * 1.15 + 0.005
        assert 0.995 < rec["cosine_sim"] <= 1.0


def test_sampled_accuracy_metrics_f64_never_exceeds_one() -> None:
    gen = torch.Generator(device="cpu").manual_seed(8150)
    x = torch.randn((32, 32, 128), generator=gen).to(torch.bfloat16)
    acc = g81b.sampled_accuracy_metrics_f64(x, x)
    assert acc["rmse"] == 0.0
    assert acc["rel_rmse"] == 0.0
    assert acc["cosine_sim"] == 1.0


def test_evaluate_gate81b_verdict_thresholds() -> None:
    v_go = g81b.evaluate_gate81b_verdict({"4k_10fd/starting": {"speedup_best_vs_bf16": 1.28}, "8k_8vb4/starting": {"speedup_best_vs_bf16": 1.29}})
    assert v_go["verdict"] == "GO_FP8_TRIATTN"
    v_m = g81b.evaluate_gate81b_verdict({"8k_8vb4/starting": {"speedup_best_vs_bf16": 1.21}})
    assert v_m["verdict"] == "MARGINAL_ROOFLINE_BOUND"
    v_no = g81b.evaluate_gate81b_verdict({"8k_8vb4/starting": {"speedup_best_vs_bf16": 1.14}})
    assert v_no["verdict"] == "NO_GO_KEEP_BF16_TRIATTN"


def test_cli_check_bash_syntax_and_no_vault_or_gate77_refs(tmp_path: Path) -> None:
    out_json = tmp_path / "chk.json"
    proc = subprocess.run(
        [sys.executable, str(SCRIPT_PATH), "--stage", "check", "--device", "cpu", "--out", str(out_json)],
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    doc = json.loads(out_json.read_text(encoding="utf-8"))
    assert doc["passed"] is True

    bash_p = subprocess.run(["bash", "-n", str(JOB_SCRIPT_PATH)], capture_output=True, text=True, check=False)
    assert bash_p.returncode == 0, bash_p.stderr

    for p in (SCRIPT_PATH, JOB_SCRIPT_PATH):
        txt = p.read_text(encoding="utf-8")
        for bad in ("gate77_joint_l3_gate", "streamfold-note", "update-slide", "1-experiments/"):
            assert bad not in txt, f"forbidden {bad!r} in {p}"
