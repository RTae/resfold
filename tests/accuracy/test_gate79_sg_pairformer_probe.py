"""CPU unit tests for Gate 79 (Decision 14a: SG-Pairformer vs. Kahan Split-State)."""

from __future__ import annotations

import ast
import json
import math
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
from src.kernels.flash_attention import reference_attention
from src.kernels.primitives import layer_norm, linear
from src.kernels.triangle_multiplication import TriangleMultiplicationWeights
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS
from src.ops.weights import (
    PairBiasAttentionWeights,
    PairLogitsWeights,
    TransitionWeights,
    TriangleAttentionWeights,
)
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu
from src.stacks.weights import PairformerBlockWeights, PairUpdateWeights

REPO_ROOT = Path(__file__).resolve().parents[2]
PROBE_PATH = REPO_ROOT / "benchmarks" / "accuracy" / "gate79_sg_pairformer_probe.py"
JOB_SCRIPT_PATH = REPO_ROOT / "benchmarks" / "cluster" / "gate79_sg_pairformer_job.sh"
TEST_PATH = Path(__file__).resolve()


def _make_synthetic_pf_block(
    c_pair: int = 128,
    c_single: int = 64,
    heads: int = 4,
    seed: int = 0,
) -> PairformerBlockWeights:
    gen = torch.Generator(device="cpu").manual_seed(seed)
    dtype = torch.bfloat16

    def _w(*shape: int) -> torch.Tensor:
        return (torch.randn(shape, generator=gen) * (shape[0] ** -0.5) * 0.2).to(dtype)

    def _tm() -> TriangleMultiplicationWeights:
        return TriangleMultiplicationWeights(
            ln_scale=torch.ones(c_pair, dtype=dtype),
            ln_offset=torch.zeros(c_pair, dtype=dtype),
            w_projection=_w(c_pair, 2 * c_pair),
            w_gate=_w(c_pair, 2 * c_pair),
            center_scale=torch.ones(c_pair, dtype=dtype),
            center_offset=torch.zeros(c_pair, dtype=dtype),
            w_output=_w(c_pair, c_pair),
            w_gating=_w(c_pair, c_pair),
        )

    def _ta() -> TriangleAttentionWeights:
        return TriangleAttentionWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            pair_bias=_w(c_pair, heads),
            q=_w(c_pair, c_pair),
            k=_w(c_pair, c_pair),
            v=_w(c_pair, c_pair),
            gate=_w(c_pair, c_pair),
            output=_w(c_pair, c_pair),
            num_heads=heads,
        )

    def _tr(dim: int) -> TransitionWeights:
        return TransitionWeights(
            norm_scale=torch.ones(dim, dtype=dtype),
            norm_offset=torch.zeros(dim, dtype=dtype),
            glu=_w(dim, 2, 2 * dim),
            output=_w(2 * dim, dim),
        )

    return PairformerBlockWeights(
        pair=PairUpdateWeights(_tm(), _tm(), _ta(), _ta(), _tr(c_pair)),
        single_pair_logits=PairLogitsWeights(
            norm_scale=torch.ones(c_pair, dtype=dtype),
            norm_offset=torch.zeros(c_pair, dtype=dtype),
            projection=_w(c_pair, heads),
        ),
        single_attention=PairBiasAttentionWeights(
            norm_scale=torch.ones(c_single, dtype=dtype),
            norm_offset=torch.zeros(c_single, dtype=dtype),
            q=_w(c_single, c_single),
            q_bias=torch.zeros(c_single, dtype=dtype),
            k=_w(c_single, c_single),
            v=_w(c_single, c_single),
            gate=_w(c_single, c_single),
            output=_w(c_single, c_single),
            num_heads=heads,
        ),
        single_transition=_tr(c_single),
    )


def _base_l3_rows() -> list[dict]:
    return [
        {
            "model": "af3",
            "case": "2k_30gd",
            "arm": "control_bf16",
            "gate79_arm": "ctrl_bf16",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.988,
            "lddt": 0.931,
            "dockq_status": "ok",
            "dockq_global": 0.850,
            "clashes_top": 10,
            "bond_outliers_top": 0,
            "angle_outliers_top": 0,
        },
        {
            "model": "af3",
            "case": "2k_30gd",
            "arm": "c4_sg_pairformer_4b4b",
            "gate79_arm": "c4_sg_pairformer_4b4b",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.987,
            "lddt": 0.930,
            "dockq_status": "ok",
            "dockq_global": 0.845,
            "clashes_top": 11,
            "bond_outliers_top": 0,
            "angle_outliers_top": 1,
        },
        {
            "model": "af3",
            "case": "2k_30gd",
            "arm": "c1a_kahan_sublayer",
            "gate79_arm": "c1a_kahan_sublayer",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.986,
            "lddt": 0.929,
            "dockq_status": "ok",
            "dockq_global": 0.842,
            "clashes_top": 12,
            "bond_outliers_top": 0,
            "angle_outliers_top": 1,
        },
        {
            "model": "af3",
            "case": "2k_30gd",
            "arm": "c1b_kahan_block_cpu",
            "gate79_arm": "c1b_kahan_block_cpu",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.986,
            "lddt": 0.929,
            "dockq_status": "ok",
            "dockq_global": 0.843,
            "clashes_top": 12,
            "bond_outliers_top": 0,
            "angle_outliers_top": 1,
        },
        {
            "model": "boltz2",
            "case": "n2624_9h1g",
            "arm": "control_bf16",
            "gate79_arm": "ctrl_bf16",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.850,
            "lddt": 0.810,
            "dockq_status": "not_requested",
            "dockq_global": None,
            "clashes_top": 200,
            "bond_outliers_top": 63,
            "angle_outliers_top": 2,
        },
        {
            "model": "boltz2",
            "case": "n2624_9h1g",
            "arm": "c4_sg_pairformer_4b4b",
            "gate79_arm": "c4_sg_pairformer_4b4b",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.849,
            "lddt": 0.809,
            "dockq_status": "not_requested",
            "dockq_global": None,
            "clashes_top": 210,
            "bond_outliers_top": 70,
            "angle_outliers_top": 3,
        },
        {
            "model": "boltz2",
            "case": "n2624_9h1g",
            "arm": "c1a_kahan_sublayer",
            "gate79_arm": "c1a_kahan_sublayer",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.848,
            "lddt": 0.808,
            "dockq_status": "not_requested",
            "dockq_global": None,
            "clashes_top": 215,
            "bond_outliers_top": 74,
            "angle_outliers_top": 3,
        },
        {
            "model": "boltz2",
            "case": "n2624_9h1g",
            "arm": "c1b_kahan_block_cpu",
            "gate79_arm": "c1b_kahan_block_cpu",
            "status": "fit",
            "coords_finite": True,
            "geometry_status": "ok",
            "tm_score": 0.848,
            "lddt": 0.808,
            "dockq_status": "not_requested",
            "dockq_global": None,
            "clashes_top": 212,
            "bond_outliers_top": 75,
            "angle_outliers_top": 3,
        },
    ]


# ------------------------------------------------------------------ 1. Polar Identity & Orthogonality


def test_sg_polar_identity_exact_gamma15_diag25x_edge_cases_and_mask() -> None:
    gen = torch.Generator(device="cpu").manual_seed(101)
    n, c, c_out = 37, 128, 48  # Non-16-multiple N=37
    mu_dir = torch.randn((c,), generator=gen)
    mu_dir = mu_dir - mu_dir.mean()
    mu_dir = mu_dir / mu_dir.square().mean().sqrt()

    pm = torch.ones((n, n), dtype=torch.bool)
    pm[33:, :] = False
    pm[:, 33:] = False

    z = 0.6 + 15.0 * mu_dir[None, None, :] + torch.randn((n, n, c), generator=gen)
    idx = torch.arange(n)
    z[idx, idx] *= 25.0  # 25x covalent diagonal spike
    # Edge cases: r == 0 (all-zero & exact dyadic constant), sin_t == 0 (near-singular & exact cone-aligned)
    z[0, 1] = 0.0
    z[1, 0] = 4.0
    z[2, 3] = 1.1 + 10.0 * mu_dir
    z = torch.where(pm.unsqueeze(-1), z, torch.zeros_like(z))

    mu_hat = gate79.compute_cone_axis(z, pm)
    assert mu_hat.shape == (c,)
    assert abs(float(mu_hat.mean().item())) < 1e-6
    assert math.isclose(float(mu_hat.square().mean().sqrt().item()), 1.0, abs_tol=1e-6)
    # Also inject an exact sin_t == 0 pair aligned with mu_hat itself (in addition to near-singular (2, 3)).
    z[3, 4] = 1.1 + 10.0 * mu_hat

    state = gate79.sg_encode_pair(z, mu_hat, pair_mask=pm, quantize_v=False)
    v_raw = state["v_hi"]
    assert state["e_v"] is None
    assert float(v_raw[3, 4].abs().max().item()) == 0.0

    # Check exact orthogonality & unit RMS on non-degenerate valid pairs
    st_f = (1.0 - state["cos_t"].square()).clamp_min(0.0).sqrt()
    non_deg = pm & (state["r"] >= 1e-6) & (st_f >= 1e-4)
    assert bool(non_deg.any())
    assert float(v_raw[non_deg].mean(dim=-1).abs().max().item()) < 1e-5
    assert float((v_raw[non_deg] * mu_hat).mean(dim=-1).abs().max().item()) < 1e-5
    assert float((v_raw[non_deg].square().mean(dim=-1).sqrt() - 1.0).abs().max().item()) < 1e-5

    # Check exact reconstruction
    z_rec = gate79.sg_reconstruct_pair(state, include_carry=False, pair_mask=pm)
    assert float((z_rec[pm] - z[pm]).norm().item() / z[pm].norm().item()) < 1e-5
    assert float(z_rec[~pm].abs().max().item()) == 0.0

    # Check exact LayerNorm-free linear polar identity for BOTH fast_variance=False and True
    ln_scale = (1.0 + 0.3 * torch.randn((c,), generator=gen)).float()
    ln_offset = (0.2 * torch.randn((c,), generator=gen)).float()
    weight = (torch.randn((c, c_out), generator=gen) * (c**-0.5)).float()

    for fast_var in (False, True):
        ref = linear(layer_norm(z, ln_scale, ln_offset, eps=1e-5, fast_variance=fast_var), weight)
        got = gate79.sg_ln_linear_polar(state, ln_scale, ln_offset, weight, eps=1e-5, include_carry=False)
        assert bool(torch.isfinite(got).all().item())
        rel_l2 = float((got[pm] - ref[pm]).norm().item() / ref[pm].norm().item())
        assert rel_l2 < 1e-5, f"fast_variance={fast_var} rel_l2={rel_l2}"
        # Explicit edge-case checks (r==0, near-singular sin_t, and exact sin_t==0)
        for ri, ci in ((0, 1), (1, 0), (2, 3), (3, 4)):
            assert float((got[ri, ci] - ref[ri, ci]).abs().max().item()) < 1e-4


# ------------------------------------------------------------------ 2. 4-Bit SNR Boost & 20-Step Conservation


def test_sg_4bit_snr_boost_vs_uncentered_4bit_and_mxfp8_zero_diag1d() -> None:
    res = gate79.run_check_snr_boost()
    assert res["passed"], res
    for name, info in res["regimes"].items():
        assert info["boost_vs_nvfp4"] >= 3.0, (name, info)
        assert info["boost_vs_i4"] >= 3.0, (name, info)
        assert info["offdiag_rmse_sg_4b"] < info["offdiag_rmse_uncentered_mxfp8"], (name, info)
        assert info["diag_rel_rmse_zero_diag1d"] < 0.05, (name, info)


def test_20step_conservation_c4_c1a_c1b_vs_4b0b_drift() -> None:
    res = gate79.run_check_conservation_20step()
    assert res["passed"], res
    assert res["rel_rmse_c4"] < 0.02
    assert res["rel_rmse_c1a"] < 0.02
    assert res["rel_rmse_c1b"] < 0.02
    assert res["drift_ratio_vs_c4"] > 5.0
    assert res["drift_ratio_vs_c1a"] > 5.0
    assert res["drift_ratio_vs_c1b"] > 5.0


# ------------------------------------------------------------------ 3. FP8 E4M3 QKVP FlashAttention Parity


def test_fp8_qkvp_flash_attention_parity_and_broken_standin() -> None:
    res = gate79.run_check_fp8_attention_parity()
    assert res["passed"], res
    for c in res["cases"]:
        assert c["finite"]
        assert c["rel_l2_full"] < 0.02
        assert c["rel_l2_chunked"] < 0.02
        assert c["broken_standin_rel_l2"] > 0.10

    # Extra explicit non-16-multiple test verifying chunked vs unchunked agree closely.
    gen = torch.Generator(device="cpu").manual_seed(7911)
    q = (0.35 * torch.randn((2, 4, 29, 32), generator=gen)).to(torch.bfloat16)
    k = (0.35 * torch.randn((2, 4, 29, 32), generator=gen)).to(torch.bfloat16)
    v = (0.5 + 0.25 * torch.randn((2, 4, 29, 32), generator=gen)).to(torch.bfloat16)
    bias = (0.25 * torch.randn((1, 4, 29, 29), generator=gen)).to(torch.bfloat16)
    km = torch.ones((2, 29), dtype=torch.bool)
    km[1, 20:] = False
    ref = reference_attention(q, k, v, bias=bias, key_mask=km, mask_mode="where").float()
    out_full = gate79.fp8_qkvp_flash_attention(q, k, v, bias=bias, key_mask=km, backend="torch", key_chunk=64).float()
    out_chk = gate79.fp8_qkvp_flash_attention(q, k, v, bias=bias, key_mask=km, backend="torch", key_chunk=8).float()
    assert float((out_full - out_chk).abs().max().item()) < 0.03
    assert float((out_chk - ref).norm().item() / ref.norm().item()) < 0.02


# ------------------------------------------------------------------ 4. Trunk Hook Call Counts & Restoration


@pytest.mark.parametrize("conventions", [AF3_TRUNK_CONVENTIONS, BOLTZ2_TRUNK_CONVENTIONS])
def test_patch_gate79_trunk_call_counts_all_arms_and_bypass(conventions) -> None:
    n = 19  # Non-16-multiple token count with padding tail
    c_pair, c_single = 128, 64
    gen = torch.Generator(device="cpu").manual_seed(7920)
    pair0 = (0.4 * torch.randn((n, n, c_pair), generator=gen)).to(torch.bfloat16)
    single0 = (0.4 * torch.randn((n, c_single), generator=gen)).to(torch.bfloat16)
    seq_mask = torch.ones((n,), dtype=torch.bfloat16)
    seq_mask[16:] = 0.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]
    pair0 = pair0 * pair_mask.unsqueeze(-1)

    blocks_2 = [_make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=i) for i in range(2)]
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)

    # Unpatched reference
    ref_p, ref_s = trunk_gpu.pairformer_stack(
        blocks_2, pair0, single0, pair_mask, seq_mask, policy=policy, conventions=conventions, inplace=False
    )

    orig_pf = trunk_gpu.pairformer_stack
    for arm_name in gate79.DEFAULT_ARMS:
        counts: dict[str, int] = {}
        telem: list[dict] = []
        with gate79.patch_gate79_trunk(
            arm_name, counts=counts, telemetry_out=telem, chunk_rows=16, min_blocks=2, pin_host=False
        ):
            # First run a 1-block stack (< min_blocks=2) -> MUST bypass cleanly!
            trunk_gpu.pairformer_stack(
                blocks_2[:1], pair0, single0, pair_mask, seq_mask, policy=policy, conventions=conventions, inplace=False
            )
            assert counts.get("pf_bypassed_small") == 1
            assert counts.get("pf_calls", 0) == 0

            # Now run the 2-block main stack (>= min_blocks=2)
            out_p, out_s = trunk_gpu.pairformer_stack(
                blocks_2, pair0, single0, pair_mask, seq_mask, policy=policy, conventions=conventions, inplace=False
            )
        assert trunk_gpu.pairformer_stack is orig_pf
        assert bool(torch.isfinite(out_p).all().item())
        assert bool(torch.isfinite(out_s).all().item())
        assert counts["pf_calls"] == 1

        if arm_name == "ctrl_bf16":
            assert counts["ctrl_blocks"] == 2
            assert torch.equal(out_p, ref_p)
            assert torch.equal(out_s, ref_s)
        else:
            # 2 blocks x (2 TriMul + 2 TriAttn + 1 PairTrans + 1 SingleLogits)
            assert counts["trimul_nvfp4_calls"] == 4
            assert counts["triattn_fp8_calls"] == 4
            assert counts["pair_transition_calls"] == 2
            assert counts["fwd_gpu_only_reads"] == 10
            assert counts["single_logits_gpu_only_reads"] == 2
            # Masked padding tail stays strictly zero
            assert float(out_p[pair_mask < 0.5].abs().max().item()) == 0.0

            if arm_name == "c4_sg_pairformer_4b4b":
                assert counts["sg_encode_calls"] == 1 + 10
                assert len(telem) == 10
                assert all("eta_t" in r and "delta_theta_t" in r for r in telem)
            elif arm_name == "c1a_kahan_sublayer":
                assert counts["kahan_pack_calls"] == 1 + 10
                assert counts["c1a_h2d_reads"] == 10
            elif arm_name == "c1b_kahan_block_cpu":
                assert counts["c1b_h2d_flushes"] == 2  # Exactly 1 H2D flush/block before TriAttnEnd!
                assert counts["c1b_d2h_accum"] == 10


def test_patch_gate79_restores_on_exception_and_rejects_unsupported_models() -> None:
    orig_pf = trunk_gpu.pairformer_stack
    with pytest.raises(RuntimeError, match="boom"):
        with gate79.patch_gate79_trunk("c4_sg_pairformer_4b4b", counts={}):
            assert trunk_gpu.pairformer_stack is not orig_pf
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig_pf

    with pytest.raises(ValueError, match="unsupported model"):
        gate79._validate_models(("openfold3",))
    with pytest.raises(ValueError, match="unsupported model"):
        gate79._validate_models(("af3", "openfold3"))


# ------------------------------------------------------------------ 5. Verdict & Phase Detector Rules


def test_evaluate_gate79_verdict_winner_selection_and_caps() -> None:
    # 1. All pass -> c4 wins (zero diag_1d, competitive TM/bonds) -> GO_SG_PAIRFORMER.
    rows = _base_l3_rows()
    v = gate79.evaluate_gate79_verdict(rows)
    assert v["go"] is True
    assert v["verdict"] == "GO_SG_PAIRFORMER"
    assert v["winner"] == "c4_sg_pairformer_4b4b"

    # 2. Boltz-2 n2624_9h1g <= 80 bond cap: c4 hits 81 bonds -> fails 9H1G -> FALLBACK_KAHAN (prefers c1b!).
    rows_c4_fail = [dict(r) for r in rows]
    for r in rows_c4_fail:
        if r["model"] == "boltz2" and r["arm"] == "c4_sg_pairformer_4b4b":
            r["bond_outliers_top"] = 81
    v_fb = gate79.evaluate_gate79_verdict(rows_c4_fail)
    assert v_fb["go"] is True
    assert v_fb["verdict"] == "FALLBACK_KAHAN"
    assert v_fb["winner"] == "c1b_kahan_block_cpu"
    assert v_fb["cells"]["boltz2/n2624_9h1g"]["arms"]["c4_sg_pairformer_4b4b"]["geom_ok"] is False

    # 3. If c1b also fails (e.g. 202 bonds like uncentered MXFP8) while c1a passes at 80 bonds -> c1a wins!
    rows_c1a_only = [dict(r) for r in rows_c4_fail]
    for r in rows_c1a_only:
        if r["model"] == "boltz2" and r["arm"] == "c1b_kahan_block_cpu":
            r["bond_outliers_top"] = 202
        if r["model"] == "boltz2" and r["arm"] == "c1a_kahan_sublayer":
            r["bond_outliers_top"] = 80
    v_c1a = gate79.evaluate_gate79_verdict(rows_c1a_only)
    assert v_c1a["go"] is True
    assert v_c1a["verdict"] == "FALLBACK_KAHAN"
    assert v_c1a["winner"] == "c1a_kahan_sublayer"

    # 4. 2k_30gd geometry cap (AF3 >0 bonds or clashes/angles) kills all arms -> KILL_4B_DIRECT_READ.
    rows_kill = [dict(r) for r in rows]
    for r in rows_kill:
        if r["model"] == "af3" and r["arm"] != "control_bf16":
            r["bond_outliers_top"] = 1
    v_kill = gate79.evaluate_gate79_verdict(rows_kill)
    assert v_kill["go"] is False
    assert v_kill["verdict"] == "KILL_4B_DIRECT_READ"
    assert v_kill["winner"] is None

    # 5. ctrl_bf16 failure halts immediately -> HALT_CTRL_FAILED.
    rows_ctrl_bad = [dict(r) for r in rows]
    rows_ctrl_bad[0]["status"] = "oom"
    v_halt = gate79.evaluate_gate79_verdict(rows_ctrl_bad)
    assert v_halt["go"] is False
    assert v_halt["verdict"] == "HALT_CTRL_FAILED"
    assert v_halt["winner"] is None


def test_summarize_phase_detector_clean_vs_last2_spike() -> None:
    # Clean late-20% rise across blocks 38..47 (48-block AF3).
    clean_blocks = [
        {"block": b, "eta_t": 0.05 if b < 38 else 0.12 + 0.02 * (b - 38), "delta_theta_t": 0.08 if b < 46 else 0.85}
        for b in range(48)
    ]
    s_clean = gate79.summarize_phase_detector(clean_blocks)
    assert s_clean["phase_detector_verdict"] == "clean_late20_trigger"
    assert s_clean["metrics"]["eta_t"]["cleanly_separates_late20"] is True

    # Spike ONLY at final 2 blocks (46-47).
    last2_blocks = [
        {"block": b, "eta_t": 0.05 if b < 46 else 0.35, "delta_theta_t": 0.08 if b < 46 else 0.90}
        for b in range(48)
    ]
    s_l2 = gate79.summarize_phase_detector(last2_blocks)
    assert s_l2["phase_detector_verdict"] == "late2_spike_only"
    assert s_l2["metrics"]["delta_theta_t"]["spikes_only_last2"] is True


# ------------------------------------------------------------------ 6. CLI, Shell Syntax, Independence & Vault Guards


def test_cli_check_and_dry_exit_zero(tmp_path: Path) -> None:
    for stage in ("check", "dry"):
        proc = subprocess.run(
            [sys.executable, str(PROBE_PATH), "--stage", stage, "--device", "cpu", "--out", str(tmp_path)],
            capture_output=True,
            text=True,
            check=False,
        )
        assert proc.returncode == 0, f"stage={stage} failed:\nSTDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
        doc = json.loads(proc.stdout)
        assert doc["passed"] is True, doc


def test_job_script_bash_syntax_and_zero_gate77_or_vault_references() -> None:
    proc = subprocess.run(["bash", "-n", str(JOB_SCRIPT_PATH)], capture_output=True, text=True, check=False)
    assert proc.returncode == 0, proc.stderr

    # AST import check: zero import of gate77_joint_l3_gate in probe or tests.
    for py_file in (PROBE_PATH, TEST_PATH):
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert "gate77" not in alias.name, f"forbidden gate77 import in {py_file}"
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                assert "gate77" not in mod, f"forbidden gate77 import from {mod} in {py_file}"
                for alias in node.names:
                    assert "gate77" not in alias.name, f"forbidden gate77 import {alias.name} in {py_file}"

    # Ensure zero import/path reference to gate77 or external research vault in probe and job script.
    forbidden = ("gate77_joint_l3_gate", "streamfold-note", "update-slide", "1-experiments/")
    for path in (PROBE_PATH, JOB_SCRIPT_PATH):
        text = path.read_text(encoding="utf-8")
        for tok in forbidden:
            assert tok not in text, f"forbidden token {tok!r} found in {path}"


def test_discover_cases_multi_root_resolves_across_primary_and_external_dirs(tmp_path: Path) -> None:
    root_a = tmp_path / "primary"
    root_b = tmp_path / "external"
    c1 = root_a / "2k_30gd"
    c2 = root_b / "n2624_9h1g"
    c1.mkdir(parents=True)
    c2.mkdir(parents=True)
    (c1 / "af3_batch.pkl.zst").write_bytes(b"stub")
    (c2 / "af3_batch.pkl.zst").write_bytes(b"stub")
    (c1 / "source_meta.json").write_text(json.dumps({"pdb_id": "30GD", "total_tokens": 2248}), encoding="utf-8")
    (c2 / "source_meta.json").write_text(json.dumps({"pdb_id": "9H1G", "total_tokens": 2624}), encoding="utf-8")

    specs = gate79.discover_cases_multi_root(root_a, ["2k_30gd", "n2624_9h1g"], extra_prepared_dirs=[root_b])
    assert [s.name for s in specs] == ["2k_30gd", "n2624_9h1g"]
    assert specs[0].case_dir == c1
    assert specs[1].case_dir == c2

    with pytest.raises(FileNotFoundError, match="missing_case"):
        gate79.discover_cases_multi_root(root_a, ["missing_case"], extra_prepared_dirs=[root_b])


def test_sg_inplace_reuse_and_kahan_block_accum_parity() -> None:
    gen = torch.Generator(device="cpu").manual_seed(7933)
    n, c = 35, 128
    pm = torch.ones((n, n), dtype=torch.bool)
    pm[31:, :] = False
    pm[:, 31:] = False
    z0 = torch.where(pm.unsqueeze(-1), 0.5 + 3.0 * torch.randn((n, n, c), generator=gen), torch.zeros((n, n, c))).to(
        torch.bfloat16
    )
    deltas = [
        torch.where(pm.unsqueeze(-1), 0.1 * torch.randn((n, n, c), generator=gen), torch.zeros((n, n, c))).to(
            torch.bfloat16
        )
        for _ in range(3)
    ]

    # 1. Verify sg_encode_pair(out_state=...) is bit-identical to fresh allocation and preserves storage pointers.
    mu0 = gate79.compute_cone_axis(z0, pm, chunk_rows=16)
    st_reuse = gate79.sg_encode_pair(z0, mu0, pair_mask=pm, quantize_v=True, chunk_rows=16, carry_on_host=True)
    ptrs_before = (
        st_reuse["zbar"].data_ptr(),
        st_reuse["r"].data_ptr(),
        st_reuse["cos_t"].data_ptr(),
        st_reuse["v_hi"]["q"].data_ptr(),
        st_reuse["v_hi"]["s"].data_ptr(),
        st_reuse["e_v"]["q"].data_ptr(),
        st_reuse["e_v"]["s"].data_ptr(),
    )
    z1 = z0 + deltas[0]
    mu1 = gate79.compute_cone_axis(z1, pm, chunk_rows=16)
    st_fresh = gate79.sg_encode_pair(z1, mu1, pair_mask=pm, quantize_v=True, chunk_rows=16, carry_on_host=True)
    st_after = gate79.sg_encode_pair(
        z1, mu1, pair_mask=pm, quantize_v=True, chunk_rows=16, carry_on_host=True, out_state=st_reuse
    )
    assert st_after is st_reuse
    assert (
        st_after["zbar"].data_ptr(),
        st_after["r"].data_ptr(),
        st_after["cos_t"].data_ptr(),
        st_after["v_hi"]["q"].data_ptr(),
        st_after["v_hi"]["s"].data_ptr(),
        st_after["e_v"]["q"].data_ptr(),
        st_after["e_v"]["s"].data_ptr(),
    ) == ptrs_before
    assert torch.equal(st_after["zbar"], st_fresh["zbar"])
    assert torch.equal(st_after["r"], st_fresh["r"])
    assert torch.equal(st_after["cos_t"], st_fresh["cos_t"])
    assert torch.equal(st_after["v_hi"]["q"], st_fresh["v_hi"]["q"])
    assert torch.equal(st_after["v_hi"]["s"], st_fresh["v_hi"]["s"])
    assert torch.equal(st_after["e_v"]["q"], st_fresh["e_v"]["q"])
    assert torch.equal(st_after["e_v"]["s"], st_fresh["e_v"]["s"])
    assert math.isclose(st_after["eta_t"], st_fresh["eta_t"], rel_tol=1e-12, abs_tol=1e-12)

    # 2. Verify _SGStateManager reuses buffers across integrate_delta steps without reallocating.
    mgr = gate79._SGStateManager(z0, pm, chunk_rows=16, pin_host=False)
    mgr_ptrs = (mgr.state["v_hi"]["q"].data_ptr(), mgr.state["e_v"]["q"].data_ptr())
    work = torch.empty_like(z0)
    for step, d in enumerate(deltas):
        mgr.integrate_delta(d, pm, work_buf=work, block_idx=0, sublayer=f"s{step}")
    assert (mgr.state["v_hi"]["q"].data_ptr(), mgr.state["e_v"]["q"].data_ptr()) == mgr_ptrs
    mgr.close()

    # 3. Verify _KahanBlockCPUStateManager accum_on_device=True matches accum_on_device=False bit-identically.
    m_dev = gate79._KahanBlockCPUStateManager(z0, pm, chunk_rows=16, use_triton=False, accum_on_device=True)
    m_cpu = gate79._KahanBlockCPUStateManager(z0, pm, chunk_rows=16, use_triton=False, accum_on_device=False)
    w_dev, w_cpu = torch.empty_like(z0), torch.empty_like(z0)
    for d in deltas:
        m_dev.integrate_delta_d2h_only(d, pm, work_buf=w_dev)
        m_cpu.integrate_delta_d2h_only(d, pm, work_buf=w_cpu)
    m_dev.flush_host_carry(pm, work_buf=w_dev)
    m_cpu.flush_host_carry(pm, work_buf=w_cpu)
    out_dev = m_dev.reconstruct_comp_into(torch.empty_like(z0), pm)
    out_cpu = m_cpu.reconstruct_comp_into(torch.empty_like(z0), pm)
    assert torch.equal(out_dev, out_cpu)
    m_dev.close()
    m_cpu.close()
