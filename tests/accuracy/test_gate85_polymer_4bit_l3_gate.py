"""Offline CPU unit tests for Gate 85 (Polymer 4-Bit L+B(W=16)+4/6 NVFP4 Level-3 E2E Gate)."""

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
from benchmarks.accuracy import gate84_polymer_4bit_probe as gate84
from benchmarks.accuracy import gate85_polymer_4bit_l3_gate as gate85
from benchmarks.run import resfold_benchmark as bench_driver
from benchmarks.run import resfold_e2e as e2e_driver
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.runtime.policy import FastPolicy
from src.stacks import gpu as trunk_gpu


def test_gate85_stage_check_passes() -> None:
    res = gate85.run_stage_check("cpu")
    assert res["passed"] is True
    g, i4, i8 = res["drift_12step_gpu_i4_i8"]
    assert i8 < i4 < g
    assert res["trimul_1bmm_vs_gate84_rel"] < 0.02
    assert all(res["diagnosis_checks"].values())


def test_patch_gate85_trunk_routes_all_arms_and_restores_on_error() -> None:
    gen = torch.Generator(device="cpu").manual_seed(8510)
    n = 20
    block = gate80._make_synthetic_pf_block(c_pair=128, c_single=64, heads=4, seed=8510)
    pair = torch.randn((n, n, 128), generator=gen, dtype=torch.bfloat16) * 0.25
    single = torch.randn((n, 64), generator=gen, dtype=torch.float32) * 0.25
    pm = torch.ones((n, n), dtype=torch.float32)
    sm = torch.ones((n,), dtype=torch.float32)
    policy = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=8, trimul_band_rows=8)
    orig_fn = trunk_gpu.pairformer_stack

    # Small stack bypass.
    c_small: dict[str, int] = {}
    with gate85.patch_gate85_trunk("polymer_4b_gpu_only_w16", counts=c_small, c_chunk=32, min_blocks=4):
        trunk_gpu.pairformer_stack([block], pair, single, pm, sm, policy=policy, conventions=AF3_TRUNK_CONVENTIONS)
    assert c_small == {"pf_bypassed_small": 1}
    assert trunk_gpu.pairformer_stack is orig_fn

    # All 4 arms run cleanly with expected call counts.
    outputs: dict[str, torch.Tensor] = {}
    for arm_name, req in (
        ("ctrl_bf16", ("ctrl_blocks",)),
        ("polymer_4b_gpu_only_w16", ("fwd_4b_reads", "state_pack_calls", "trimul_polymer_46_calls", "triattn_fp8_calls")),
        ("polymer_4b_epilogue_w16", ("fwd_4b_reads", "state_pack_calls", "trimul_polymer_46_calls", "triattn_fp8_calls")),
        ("polymer_4b_epilogue_i8_w16", ("fwd_4b_reads", "state_pack_calls", "trimul_polymer_46_calls", "triattn_fp8_calls")),
    ):
        counts: dict[str, int] = {}
        with gate85.patch_gate85_trunk(arm_name, counts=counts, c_chunk=32, min_blocks=1):
            p_out, s_out = trunk_gpu.pairformer_stack(
                [block], pair, single, pm, sm, policy=policy, conventions=AF3_TRUNK_CONVENTIONS
            )
        assert torch.isfinite(p_out).all()
        assert s_out is not None and torch.isfinite(s_out).all()
        assert counts["pf_calls"] == 1
        for k in req:
            assert counts.get(k, 0) > 0, f"{arm_name} missing {k}: {counts}"
        outputs[arm_name] = p_out
        assert trunk_gpu.pairformer_stack is orig_fn

    assert not torch.equal(outputs["ctrl_bf16"], outputs["polymer_4b_gpu_only_w16"])

    # Restore on error.
    with pytest.raises(RuntimeError, match="boom"):
        with gate85.patch_gate85_trunk("polymer_4b_epilogue_w16", counts={}, min_blocks=1):
            raise RuntimeError("boom")
    assert trunk_gpu.pairformer_stack is orig_fn


def test_gate85_all_external_module_attributes_exist() -> None:
    """Guard against misspelled helper references across benchmark modules."""
    mods = {
        "gate70": gate70,
        "gate79": gate79,
        "gate80": gate80,
        "gate83": gate83,
        "gate84": gate84,
        "bench_driver": bench_driver,
        "e2e_driver": e2e_driver,
        "trunk_gpu": trunk_gpu,
    }
    tree = ast.parse(Path(gate85.__file__).read_text(encoding="utf-8"))
    missing: list[tuple[int, str, str]] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute) and isinstance(node.value, ast.Name) and node.value.id in mods:
            if not hasattr(mods[node.value.id], node.attr):
                missing.append((node.lineno, node.value.id, node.attr))
    assert missing == [], f"missing referenced attributes: {missing}"


def test_run_worker_fold_and_cli_score_wiring(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Exercise worker fold + resume and main() fold/score CLI with ctrl_folds_dir reuse."""
    cell_dir = tmp_path / "cell"
    batch_file = tmp_path / "batch.pkl.zst"
    batch_file.write_bytes(b"stub")
    weights_file = tmp_path / "weights.bin"
    weights_file.write_bytes(b"stub")

    seen: dict[str, object] = {}
    orig_pf = trunk_gpu.pairformer_stack
    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda m, w: weights_file)
    monkeypatch.setattr(e2e_driver, "_load_model_params", lambda a, d, wp: (seen.setdefault("model", a.model), {}))
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda m, p, d: ({"x": torch.zeros(1)}, 3802, "stub"))

    def _fake_forward(model_name, params, config, batch, a, *, recycles, steps, samples, tracker=None):
        seen["patched"] = trunk_gpu.pairformer_stack is not orig_pf
        if tracker is not None:
            tracker.mark("trunk")
        return {"coords": torch.zeros((1, 4, 3))}

    monkeypatch.setattr(gate79, "_run_fold_forward", _fake_forward)
    monkeypatch.setattr(e2e_driver, "_extract_coords", lambda m, out: out["coords"])
    monkeypatch.setattr(
        bench_driver,
        "write_predicted_structures",
        lambda **kw: {"real_atoms": 4, "top_sample": 0, "ranking_score": 0.90, "structure_root": str(cell_dir)},
    )

    argv = [
        "--worker",
        "--worker-model", "af3",
        "--worker-arm", "polymer_4b_epilogue_w16",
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
    assert gate85.main(argv) == 0
    assert seen["model"] == "af3" and seen["patched"] is True
    rec = json.loads((cell_dir / "record.json").read_text(encoding="utf-8"))
    assert rec["status"] == "fit" and rec["gate85_arm"] == "polymer_4b_epilogue_w16"

    # Resume skips cleanly.
    seen.clear()
    assert gate85.main(argv) == 0
    assert seen == {}

    # CLI fold + score wiring.
    case = SimpleNamespace(
        name="4k_10fd", pdb_id="10FD", tokens=3802, fold_input=None, reference_cif=None, batch_for=lambda m: batch_file
    )
    monkeypatch.setattr(gate79, "discover_cases_multi_root", lambda p, c, extra_prepared_dirs=(): [case])
    out_dir = tmp_path / "out"
    ctrl_dir = tmp_path / "ctrl"

    def _fake_sub(cmd, **kw):
        if "--worker" not in cmd:
            return SimpleNamespace(returncode=0, stdout="deadbeef\n", stderr="")
        cdir = Path(cmd[cmd.index("--worker-cell-dir") + 1])
        arm = cmd[cmd.index("--worker-arm") + 1]
        cdir.mkdir(parents=True, exist_ok=True)
        (cdir / "record.json").write_text(
            json.dumps({"gate85_arm": arm, "structures": {"top_sample": 0, "ranking_score": 0.85}}), encoding="utf-8"
        )
        return SimpleNamespace(returncode=0, stdout="", stderr="")

    monkeypatch.setattr(gate85.subprocess, "run", _fake_sub)
    assert (
        gate85.main(
            [
                "--stage", "fold",
                "--models", "af3,boltz2",
                "--cases", "4k_10fd",
                "--arms", "polymer_4b_gpu_only_w16,polymer_4b_epilogue_w16",
                "--seeds", "2",
                "--device", "cpu",
                "--out", str(out_dir),
            ]
        )
        == 0
    )

    for m in ("af3", "boltz2"):
        cd = ctrl_dir / m / "control_bf16" / "4k_10fd" / "seed-2"
        cd.mkdir(parents=True)
        (cd / "record.json").write_text(
            json.dumps({"gate79_arm": "ctrl_bf16", "structures": {"top_sample": 0, "ranking_score": 0.88}}), encoding="utf-8"
        )

    def _fake_score(**kw):
        rows = []
        for m in kw["models"]:
            for da in kw["arms"]:
                rows.append(
                    {
                        "model": m, "arm": da, "case": "4k_10fd", "seed": 2, "status": "fit",
                        "coords_finite": True, "geometry_status": "ok", "tm_score": 0.82, "lddt": 0.84,
                        "dockq_status": "ok", "dockq_global": 0.70, "clashes_top": 70,
                        "bond_outliers_top": 0 if m == "af3" else 22, "angle_outliers_top": 2,
                    }
                )
        return {"rows": rows}

    monkeypatch.setattr(bench_driver, "_score_and_aggregate", _fake_score)
    monkeypatch.setattr(gate70, "augment_rows_with_records_and_dockq", lambda rows, **kw: rows)

    assert (
        gate85.main(
            [
                "--stage", "score",
                "--models", "af3,boltz2",
                "--cases", "4k_10fd",
                "--arms", "polymer_4b_gpu_only_w16,polymer_4b_epilogue_w16",
                "--seeds", "2",
                "--ctrl-folds-dir", str(ctrl_dir),
                "--out", str(out_dir),
            ]
        )
        == 0
    )
    summary = json.loads((out_dir / "gate85_polymer_l3_summary.json").read_text(encoding="utf-8"))
    assert summary["gate85_diagnosis"]["diagnosis"] == "GO_PURE_GPU_4B_NO_OFFLOAD"
    assert (out_dir / "gate85_polymer_l3_report.md").is_file()
