"""Offline CPU tests for Gate 83 (8b/12b read vs. NVFP4 TriMul / FP8 TriAttn compute isolation)."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu


def test_gate83_stage_check_passes() -> None:
    res = gate83.run_stage_check()
    assert res["passed"] is True
    assert res["residual_pair_parity"] == {"int4_i8lo": True, "mxfp8_i4lo": True}
    assert all(res["diagnosis_checks"].values())


@pytest.mark.parametrize("n", [17, 32])
def test_residual_pair_state_manager_hi_only_vs_full_semantics(n: int) -> None:
    """Confirm mxfp8_i4lo hi_only ignores z_lo on forward read while integrating z_lo on epilogue."""
    gen = torch.Generator(device="cpu").manual_seed(8302 + n)
    x = torch.randn((n, n, 128), generator=gen, dtype=torch.bfloat16)
    pm = torch.ones((n, n), dtype=torch.float32)
    if n > 16:
        pm[n - 3 :, :] = 0.0
        pm[:, n - 3 :] = 0.0

    mgr_hi = gate83._ResidualPairStateManager(
        x, pm, fmt="mxfp8_i4lo", fwd_read_hi_only=True, backend="torch", chunk_rows=8
    )
    fwd_before = torch.empty_like(x)
    comp_before = torch.empty_like(x)
    mgr_hi.reconstruct_fwd_into(fwd_before, pm)
    mgr_hi.reconstruct_comp_into(comp_before, pm)

    # Zeroing z_lo must NOT affect hi-only forward read, yet MUST change full compensated read.
    mgr_hi.z_lo.zero_()
    fwd_after = torch.empty_like(x)
    comp_after = torch.empty_like(x)
    mgr_hi.reconstruct_fwd_into(fwd_after, pm)
    mgr_hi.reconstruct_comp_into(comp_after, pm)

    assert torch.equal(fwd_before, fwd_after)
    assert not torch.equal(comp_before, comp_after)
    if n > 16:
        assert torch.all(fwd_before[n - 3 :] == 0)
        assert torch.all(fwd_before[:, n - 3 :] == 0)
    mgr_hi.close()


def test_patch_gate83_trunk_routes_all_arms_and_restores_on_error() -> None:
    gen = torch.Generator(device="cpu").manual_seed(8309)
    n = 16
    block = gate80._make_synthetic_pf_block(c_pair=128, c_single=64, heads=4, seed=8309)
    pair = torch.randn((n, n, 128), generator=gen, dtype=torch.bfloat16) * 0.2
    single = torch.randn((n, 64), generator=gen, dtype=torch.float32) * 0.2
    pm = torch.ones((n, n), dtype=torch.float32)
    sm = torch.ones((n,), dtype=torch.float32)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)

    orig_fn = trunk_gpu.pairformer_stack

    # 1. Small stacks bypass cleanly.
    c_small: dict[str, int] = {}
    with gate83.patch_gate83_trunk("bf16_nvfp4_fp8", counts=c_small, chunk_rows=8, min_blocks=4):
        trunk_gpu.pairformer_stack([block], pair, single, pm, sm, policy=policy, conventions=AF3_TRUNK_CONVENTIONS)
    assert c_small == {"pf_bypassed_small": 1}
    assert trunk_gpu.pairformer_stack is orig_fn

    # 2. All 5 arms run cleanly and record expected call counts.
    expected_keys = {
        "ctrl_bf16": ("ctrl_blocks",),
        "r12_int4_i8lo_nvfp4_fp8": ("fwd_full_reads", "state_pack_calls", "trimul_nvfp4_calls", "triattn_fp8_calls"),
        "r8_mxfp8_direct_nvfp4_fp8": ("fwd_hi_only_reads", "state_pack_calls", "trimul_nvfp4_calls", "triattn_fp8_calls"),
        "bf16_nvfp4_fp8": ("trimul_nvfp4_calls", "triattn_fp8_calls"),
        "bf16_bf16trimul_fp8triattn": ("trimul_bf16_calls", "triattn_fp8_calls"),
    }
    outputs: dict[str, torch.Tensor] = {}
    for arm_name, req_keys in expected_keys.items():
        counts: dict[str, int] = {}
        with gate83.patch_gate83_trunk(arm_name, counts=counts, chunk_rows=8, min_blocks=1):
            p_out, s_out = trunk_gpu.pairformer_stack(
                [block], pair, single, pm, sm, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
            )
        assert torch.isfinite(p_out).all()
        assert s_out is not None and torch.isfinite(s_out).all()
        assert counts["pf_calls"] == 1
        for rk in req_keys:
            assert counts.get(rk, 0) > 0, f"{arm_name} missing {rk}: {counts}"
        outputs[arm_name] = p_out
        assert trunk_gpu.pairformer_stack is orig_fn

    assert not torch.equal(outputs["bf16_nvfp4_fp8"], outputs["bf16_bf16trimul_fp8triattn"])

    # 3. Hook restores on exception.
    with pytest.raises(RuntimeError, match="boom"):
        with gate83.patch_gate83_trunk("r12_int4_i8lo_nvfp4_fp8", counts={}, min_blocks=1):
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig_fn


def test_stage_merged_folds_readonly_reuses_ctrl_dir(tmp_path: Path) -> None:
    cand_root = tmp_path / "cand"
    ctrl_root = tmp_path / "ctrl"
    stage_root = tmp_path / "stage"

    (ctrl_root / "af3" / "control_bf16" / "4k_10fd" / "seed-1").mkdir(parents=True)
    (ctrl_root / "af3" / "control_bf16" / "4k_10fd" / "seed-1" / "record.json").write_text("{}", encoding="utf-8")
    (cand_root / "af3" / "r12_int4_i8lo_nvfp4_fp8" / "4k_10fd" / "seed-1").mkdir(parents=True)
    (cand_root / "af3" / "r12_int4_i8lo_nvfp4_fp8" / "4k_10fd" / "seed-1" / "record.json").write_text(
        "{}", encoding="utf-8"
    )

    case = SimpleNamespace(name="4k_10fd")
    resolved = gate83._stage_merged_folds_readonly(
        folds_dir=cand_root,
        ctrl_folds_dir=ctrl_root,
        stage_root=stage_root,
        models=["af3"],
        dir_arms=["control_bf16", "r12_int4_i8lo_nvfp4_fp8"],
        cases=[case],  # type: ignore[list-item]
        seeds=[1],
    )
    assert resolved[("af3", "control_bf16", "4k_10fd", 1)] == ctrl_root / "af3" / "control_bf16" / "4k_10fd" / "seed-1"
    assert (
        resolved[("af3", "r12_int4_i8lo_nvfp4_fp8", "4k_10fd", 1)]
        == cand_root / "af3" / "r12_int4_i8lo_nvfp4_fp8" / "4k_10fd" / "seed-1"
    )
    assert (stage_root / "af3" / "control_bf16" / "4k_10fd" / "seed-1").is_symlink()
    assert not (cand_root / "af3" / "control_bf16").exists()


def test_validate_arms_normalizes_and_rejects_unknown() -> None:
    assert gate83.validate_arms(["control_bf16", "r12_int4_i8lo_nvfp4_fp8"]) == [
        "ctrl_bf16",
        "r12_int4_i8lo_nvfp4_fp8",
    ]
    with pytest.raises(ValueError, match="unsupported arm"):
        gate83.validate_arms(["bogus_arm"])
