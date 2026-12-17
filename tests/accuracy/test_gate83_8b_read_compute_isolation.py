"""Offline CPU tests for Gate 83 (8b/12b read vs. NVFP4 TriMul / FP8 TriAttn compute isolation)."""

from __future__ import annotations

import ast
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83
from benchmarks.run import resfold_benchmark as bench_driver
from benchmarks.run import resfold_e2e as e2e_driver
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


def test_gate83_all_external_module_attributes_exist() -> None:
    """Guard against misspelled helper references across benchmark modules."""
    mods = {
        "gate70": gate70,
        "gate79": gate79,
        "gate80": gate80,
        "bench_driver": bench_driver,
        "e2e_driver": e2e_driver,
        "trunk_gpu": trunk_gpu,
    }
    tree = ast.parse(Path(gate83.__file__).read_text(encoding="utf-8"))
    missing: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mods:
            if not hasattr(mods[node.value.id], node.attr):
                missing.append((node.lineno, node.value.id, node.attr))
    assert missing == [], f"missing referenced attributes: {missing}"


def test_run_worker_fold_and_resume_end_to_end(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Verify worker sets args.model, calls gate79._run_fold_forward, writes record/status, and resumes."""
    cell_dir = tmp_path / "cell"
    batch_file = tmp_path / "batch.pkl.zst"
    batch_file.write_bytes(b"stub")
    weights_file = tmp_path / "weights.bin"
    weights_file.write_bytes(b"stub")

    seen: dict[str, object] = {}

    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda m, w: weights_file)

    def _fake_load_params(a, dev, wp):
        seen["args_model"] = a.model
        return {"w": 1}, {"cfg": 1}

    monkeypatch.setattr(e2e_driver, "_load_model_params", _fake_load_params)
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda m, p, d: ({"x": torch.zeros(1)}, 3802, "stub"))

    def _fake_forward(model_name, params, config, batch, a, *, recycles, steps, samples, tracker=None):
        seen["patched_pf"] = trunk_gpu.pairformer_stack is not orig_pf
        seen["forward_args"] = (model_name, recycles, steps, samples, a.backend, a.seed)
        if tracker is not None:
            tracker.mark("trunk")
            tracker.mark("diffusion")
            tracker.mark("heads")
        return {"coords": torch.zeros((1, 4, 3))}

    orig_pf = trunk_gpu.pairformer_stack
    monkeypatch.setattr(gate79, "_run_fold_forward", _fake_forward)
    monkeypatch.setattr(e2e_driver, "_extract_coords", lambda m, out: out["coords"])
    monkeypatch.setattr(
        bench_driver,
        "write_predicted_structures",
        lambda **kw: {"real_atoms": 4, "top_sample": 0, "ranking_score": 0.91, "structure_root": str(cell_dir)},
    )

    argv = [
        "--worker",
        "--worker-model", "af3",
        "--worker-arm", "r8_mxfp8_direct_nvfp4_fp8",
        "--worker-case", "4k_10fd",
        "--worker-pdb-id", "10FD",
        "--worker-tokens", "3802",
        "--worker-batch", str(batch_file),
        "--worker-cell-dir", str(cell_dir),
        "--seed", "2",
        "--recycles", "10",
        "--steps", "200",
        "--samples", "5",
        "--backend", "cute",
        "--device", "cpu",
        "--resume",
        "--out", str(tmp_path),
    ]
    rc1 = gate83.main(argv)
    assert rc1 == 0
    assert seen["args_model"] == "af3"
    assert seen["patched_pf"] is True
    assert seen["forward_args"] == ("af3", 10, 200, 5, "cute", 2)
    rec = json.loads((cell_dir / "record.json").read_text(encoding="utf-8"))
    assert rec["status"] == "fit"
    assert rec["gate83_arm"] == "r8_mxfp8_direct_nvfp4_fp8"
    assert rec["backend"] == "cute"
    assert rec["coords_finite"] is True

    # Second call with --resume and matching signature skips forward cleanly.
    seen.clear()
    rc2 = gate83.main(argv)
    assert rc2 == 0
    assert seen == {}


def test_main_fold_and_score_cli_single_seed_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise main() --stage fold and --stage score for seed=2 with mocked subprocess/scoring."""
    batch_file = tmp_path / "4k_10fd.pkl.zst"
    batch_file.write_bytes(b"stub")
    case = SimpleNamespace(
        name="4k_10fd",
        pdb_id="10FD",
        tokens=3802,
        fold_input=None,
        reference_cif=None,
        batch_for=lambda m: batch_file,
    )
    monkeypatch.setattr(gate79, "discover_cases_multi_root", lambda p, c, extra_prepared_dirs=(): [case])

    out_dir = tmp_path / "out"
    ctrl_dir = tmp_path / "ctrl_folds"
    launched_cmds: list[list[str]] = []

    def _fake_run(cmd, **kw):
        if "--worker" not in cmd:
            return SimpleNamespace(returncode=0, stdout="deadbeef\n", stderr="")
        launched_cmds.append(list(cmd))
        cdir = Path(cmd[cmd.index("--worker-cell-dir") + 1])
        arm = cmd[cmd.index("--worker-arm") + 1]
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "record.json").write_text(
            json.dumps({"gate83_arm": arm, "structures": {"top_sample": 0, "ranking_score": 0.85}}),
            encoding="utf-8",
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gate83.subprocess, "run", _fake_run)
    rc_fold = gate83.main(
        [
            "--stage", "fold",
            "--models", "af3,boltz2",
            "--cases", "4k_10fd",
            "--arms", "r12_int4_i8lo_nvfp4_fp8,r8_mxfp8_direct_nvfp4_fp8",
            "--seeds", "2",
            "--backend", "cute",
            "--device", "cpu",
            "--out", str(out_dir),
        ]
    )
    assert rc_fold == 0
    assert len(launched_cmds) == 4
    assert all("--backend" in c and c[c.index("--backend") + 1] == "cute" for c in launched_cmds)

    # Seed ctrl_folds for control_bf16 reuse and test single-seed --stage score.
    for m in ("af3", "boltz2"):
        cd = ctrl_dir / m / "control_bf16" / "4k_10fd" / "seed-2"
        cd.mkdir(parents=True)
        (cd / "record.json").write_text(
            json.dumps({"gate79_arm": "ctrl_bf16", "structures": {"top_sample": 0, "ranking_score": 0.88}}),
            encoding="utf-8",
        )

    def _fake_score_agg(**kw):
        assert isinstance(kw["usalign_bin"], str)
        rows = []
        for m in kw["models"]:
            for da in kw["arms"]:
                rows.append(
                    {
                        "model": m,
                        "arm": da,
                        "case": "4k_10fd",
                        "seed": 2,
                        "status": "fit",
                        "coords_finite": True,
                        "geometry_status": "ok",
                        "tm_score": 0.82,
                        "lddt": 0.85,
                        "dockq_status": "ok",
                        "dockq_global": 0.72,
                        "clashes_top": 80,
                        "bond_outliers_top": 1 if m == "af3" else 20,
                        "angle_outliers_top": 1,
                    }
                )
        return {"rows": rows}

    monkeypatch.setattr(bench_driver, "_score_and_aggregate", _fake_score_agg)
    monkeypatch.setattr(
        gate70,
        "augment_rows_with_records_and_dockq",
        lambda rows, *, dockq_bin=None, dockq_n_cpu=None: rows,
    )

    rc_score = gate83.main(
        [
            "--stage", "score",
            "--models", "af3,boltz2",
            "--cases", "4k_10fd",
            "--arms", "r12_int4_i8lo_nvfp4_fp8,r8_mxfp8_direct_nvfp4_fp8",
            "--seeds", "2",
            "--ctrl-folds-dir", str(ctrl_dir),
            "--out", str(out_dir),
        ]
    )
    assert rc_score == 0
    summary = json.loads((out_dir / "gate83_isolation_summary.json").read_text(encoding="utf-8"))
    assert summary["gate83_diagnosis"]["diagnosis"] == "GO_ZERO_H2D_8B_AND_12B"
    assert (out_dir / "gate83_isolation_report.md").is_file()
