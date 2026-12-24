"""Unit tests for Gate 103: Level-4 Paired E2E Speed, Peak VRAM, and Accuracy Benchmark."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102
from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS
from src.runtime.host_grid import HostGrid
from src.runtime.pair_stream import PairStream
from src.runtime.policy import FastPolicy
from src.runtime.residual_pair_stream import ResidualPairStream
from src.stacks import gpu as trunk_gpu
from src.stacks import host as trunk_host


def test_gate103_stage_check_fp32_and_bf16_af3_boltz2() -> None:
    """Verify --stage check passes FP32 exactness (< 1e-4) and BF16 Tensor-Core bounds for M=2 and M=5."""
    res = gate103.run_stage_check()
    assert res["status"] == "PASS"
    assert len(res["fp32_exact_max_abs_diff"]) == 8
    for k, diff in res["fp32_exact_max_abs_diff"].items():
        assert diff < 1e-4, f"{k} exceeded 1e-4: {diff}"
    assert len(res["bf16_trimul_vs_dense_bf16"]) == 8
    for k, metrics in res["bf16_trimul_vs_dense_bf16"].items():
        assert metrics["max_abs"] < 5e-2, f"{k} max_abs exceeded 5e-2: {metrics}"
        assert metrics["rel_rmse"] < 5e-3, f"{k} rel_rmse exceeded 5e-3: {metrics}"
    assert len(res["bf16_stack_calibrated_vs_fp32_floor"]) == 4
    for k, metrics in res["bf16_stack_calibrated_vs_fp32_floor"].items():
        assert metrics["pair_bf16_floor_ratio"] <= 1.25, f"{k} pair floor ratio exceeded 1.25: {metrics}"
        assert metrics["single_bf16_floor_ratio"] <= 1.25, f"{k} single floor ratio exceeded 1.25: {metrics}"
    assert gate103.main(["--stage", "check"]) == 0


def test_gate103_p1_format_resolution() -> None:
    """Verify optional Pillar 1 defaults and alias resolution leave pure Pillar 2 arms unquantized."""
    assert gate103.resolve_p1_formats("pillar2_orbit_bf16", 3802) == (None, None)
    assert gate103.resolve_p1_formats("pillar2_orbit_bf16_cyclic", 8256) == (None, None)
    assert gate103.resolve_p1_formats("ctrl_bf16", 3802) == (None, None)
    assert gate103.resolve_p1_formats("ctrl_bf16_offload", 8256) == (None, None)
    assert gate103.resolve_p1_formats("unified_p1_p2", 3802) == ("mxfp8_i4lo", "int4")
    assert gate103.resolve_p1_formats("unified_p1_p2", 8256) == ("int4_i8lo", "u2max-3d-tiered")
    assert gate103.resolve_p1_formats("unified_p1_p2", 8256, trunk_fmt_override="mxfp8", diff_cache_override="u2_max") == (
        "mxfp8_i4lo",
        "u2max-3d-tiered",
    )
    with pytest.raises(ValueError, match="--p1-trunk-fmt"):
        gate103.resolve_p1_formats("unified_p1_p2", 3802, trunk_fmt_override="bogus")
    with pytest.raises(ValueError, match="--p1-diff-cache"):
        gate103.resolve_p1_formats("unified_p1_p2", 3802, diff_cache_override="bogus")


def test_gate103_pair_stream_and_residual_stream_roundtrip_and_host_hook() -> None:
    """Guard PairStream + ResidualPairStream(exact=True) roundtrips and trunk_host.pairformer_stack hook parity."""
    torch.manual_seed(1031)
    m, unit_len, c_p, c_s = 3, 4, 128, 32
    n_val, n_pad = m * unit_len, m * unit_len + 2
    asym = torch.arange(m).repeat_interleave(unit_len)
    ent = torch.zeros(n_val, dtype=torch.long)
    sym = torch.arange(m).repeat_interleave(unit_len)
    layout = gate103.build_cyclic_unit_layout(asym, ent, sym, torch.arange(n_val), device=torch.device("cpu"))
    assert layout is not None

    # Exact block-circulant valid region + distinct non-zero padding sentinel to prove padding preservation.
    z_orb_init = (torch.randn((m, unit_len, unit_len, c_p), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    s_orb_init = (torch.randn((unit_len, c_s), dtype=torch.float32) * 0.25).to(torch.bfloat16)
    dense_bf16 = torch.full((n_pad, n_pad, c_p), 0.125, dtype=torch.bfloat16)
    single_bf16 = torch.zeros((n_pad, c_s), dtype=torch.bfloat16)
    gate103.expand_orbit_to_pair(z_orb_init, dense_bf16, layout)
    gate103.expand_orbit_to_single(s_orb_init, single_bf16, layout)
    seq_mask = torch.zeros((n_pad,), dtype=torch.float32)
    seq_mask[:n_val] = 1.0
    pair_mask = seq_mask[:, None] * seq_mask[None, :]

    # 1. HostGrid + PairStream exact roundtrip
    ref_orb = gate103.project_pair_to_orbit(dense_bf16, layout)
    with HostGrid(n_pad, c_p, torch.bfloat16, pin=False) as g_ps:
        ps = PairStream(g_ps, torch.device("cpu"), band_rows=5)
        ps.write_whole(dense_bf16)
        got_orb_ps = gate103._project_stream_to_orbit_exact(ps, layout, torch.device("cpu"), torch.bfloat16)
        assert float((got_orb_ps.float() - ref_orb.float()).abs().max().item()) == 0.0
        ps.write_whole(torch.full_like(dense_bf16, 0.125))
        gate103._expand_orbit_to_stream(got_orb_ps, ps, layout)
        got_dense_ps = ps.whole()
        assert float((got_dense_ps.float() - dense_bf16.float()).abs().max().item()) == 0.0

    # 2. Real ResidualPairStream (CPU pin=False) with read_only_hi_bypass=True -> must still use exact=True!
    with ResidualPairStream(
        n_pad, torch.device("cpu"), band_rows=5, fmt="mxfp8_i4lo", backend="torch", read_only_hi_bypass=True,
    ) as rps:
        rps.initialize_from_tensor(dense_bf16)
        reconstructed_exact = rps.whole()
        h2d_before = rps.pcie_h2d_bands
        hi_only_before = rps.gpu_hi_only_read_bands
        got_orb_rps = gate103._project_stream_to_orbit_exact(rps, layout, torch.device("cpu"), torch.bfloat16)
        assert rps.pcie_h2d_bands > h2d_before, "ResidualPairStream projection must read base+residual (exact=True)"
        assert rps.gpu_hi_only_read_bands == hi_only_before, "exact=True must not fall back to hi-only read"
        ref_orb_rps = gate103.project_pair_to_orbit(reconstructed_exact, layout)
        assert float((got_orb_rps.float() - ref_orb_rps.float()).abs().max().item()) == 0.0

        gate103._expand_orbit_to_stream(got_orb_rps, rps, layout)
        after_expand = rps.whole()
        # Padding rows outside valid_idx must remain intact (close to sentinel 0.125 within residual quant accuracy)
        assert float((after_expand[n_val:, n_val:].float() - 0.125).abs().max().item()) < 1e-2

    # 3. Real trunk_host.pairformer_stack hook parity on BOTH PairStream and ResidualPairStream + trunk_gpu hook
    block = gate102._make_random_pairformer_block(c_p, c_s, heads=2, h_dim=8)
    policy_f32 = FastPolicy(backend="torch", dtype=torch.float32, band_rows=5)
    policy_b16 = FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=5)

    # 3a. FP32 PairStream through trunk_host.pairformer_stack hook vs unpatched dense trunk_gpu
    dense_f32 = dense_bf16.float()
    single_f32 = single_bf16.float()
    ref_p, ref_s = trunk_gpu.pairformer_stack(
        [block], dense_f32, single_f32, pair_mask, seq_mask, policy=policy_f32, conventions=AF3_TRUNK_CONVENTIONS,
    )
    with HostGrid(n_pad, c_p, torch.float32, pin=False) as g_h:
        s_h = PairStream(g_h, torch.device("cpu"), band_rows=5)
        s_h.write_whole(dense_f32)
        with gate103.patch_gate103_orbit_runtime(
            "af3", layout=layout, bmm_dtype=torch.float32, min_blocks=1,
        ) as hstate:
            s_out, single_out = trunk_host.pairformer_stack(
                [block], s_h, single_f32, pair_mask, seq_mask, policy=policy_f32, conventions=AF3_TRUNK_CONVENTIONS,
            )
        assert s_out is s_h
        got_p_h = s_h.whole()
    assert hstate["passes_factored"] == 1
    assert hstate["pairformer_s"] >= 0.0 and hstate["project_expand_s"] >= 0.0
    assert float((got_p_h[:n_val, :n_val] - ref_p[:n_val, :n_val]).abs().max().item()) < 1e-4
    assert float((single_out[:n_val] - ref_s[:n_val]).abs().max().item()) < 1e-4

    # 3b. BF16 ResidualPairStream through trunk_host.pairformer_stack hook
    with ResidualPairStream(
        n_pad, torch.device("cpu"), band_rows=5, fmt="mxfp8_i4lo", backend="torch", read_only_hi_bypass=True,
    ) as rps2:
        rps2.initialize_from_tensor(dense_bf16)
        with gate103.patch_gate103_orbit_runtime(
            "af3", layout=layout, bmm_dtype=torch.bfloat16, min_blocks=1,
        ) as rstate:
            s_out_r, single_out_r = trunk_host.pairformer_stack(
                [block], rps2, single_bf16, pair_mask, seq_mask, policy=policy_b16, conventions=AF3_TRUNK_CONVENTIONS,
            )
        assert s_out_r is rps2
        got_p_r = rps2.whole()
    assert rstate["passes_factored"] == 1
    assert torch.isfinite(got_p_r).all() and torch.isfinite(single_out_r).all()

    # 3c. GPU-resident trunk_gpu.pairformer_stack hook with inplace=True
    pair_inplace = dense_f32.clone()
    with gate103.patch_gate103_orbit_runtime(
        "af3", layout=layout, bmm_dtype=torch.float32, min_blocks=1,
    ) as gstate:
        got_p_g, got_s_g = trunk_gpu.pairformer_stack(
            [block], pair_inplace, single_f32, pair_mask, seq_mask,
            policy=policy_f32, conventions=AF3_TRUNK_CONVENTIONS, inplace=True,
        )
    assert got_p_g is pair_inplace
    assert gstate["passes_factored"] == 1
    assert float((got_p_g[:n_val, :n_val] - ref_p[:n_val, :n_val]).abs().max().item()) < 1e-4
    assert float((got_s_g[:n_val] - ref_s[:n_val]).abs().max().item()) < 1e-4


def test_gate103_worker_l4_max_peak_resume_and_score_l3_report(tmp_path, monkeypatch) -> None:
    """Verify multi-phase max_peak VRAM, --resume guard, same-job baseline pairing, and L4+L3 report tables."""
    from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70
    from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
    from benchmarks.run import resfold_benchmark as bench_driver
    from benchmarks.run import resfold_e2e as e2e_driver

    folds_dir = tmp_path / "l4_folds"
    fake_batch_path = tmp_path / "batch.pkl.zst"
    fake_batch_path.write_bytes(b"")
    fake_ref_cif = tmp_path / "ref.cif"
    fake_ref_cif.write_text("data_ref\n", encoding="utf-8")

    # Synthetic multi-phase peaks where TRUNK peak > DIFFUSION peak > HEADS peak so last-phase peak would be WRONG!
    arm_phase_profiles = {
        "ctrl_bf16": [
            ("trunk", 20.0, 48.0, 52.0),
            ("diffusion", 10.0, 18.0, 21.0),
            ("heads", 2.0, 9.0, 11.0),
        ],
        "pillar2_orbit_bf16": [
            ("trunk", 8.0, 24.0, 27.0),
            ("diffusion", 10.0, 18.0, 21.0),
            ("heads", 2.0, 9.0, 11.0),
        ],
        "ctrl_bf16_offload": [
            ("trunk", 30.0, 32.0, 36.0),
            ("diffusion", 12.0, 20.0, 23.0),
            ("heads", 3.0, 10.0, 12.0),
        ],
    }

    real_write_sig = inspect.signature(bench_driver.write_predicted_structures)
    write_calls: list[dict[str, object]] = []

    def _fake_write_predicted_structures(**kwargs):
        real_write_sig.bind(**kwargs)
        write_calls.append(kwargs)
        sroot = Path(kwargs["structures_dir"]) / str(kwargs["case_name"])
        sroot.mkdir(parents=True, exist_ok=True)
        return {"structure_root": str(sroot), "top_sample": 0, "ranking_score": 0.90, "real_atoms": 128}

    # 2 copies x 8 tokens = 16 valid tokens
    fake_batch = {
        "seq_mask": torch.ones(16),
        "asym_id": torch.tensor([0] * 8 + [1] * 8),
        "entity_id": torch.zeros(16, dtype=torch.long),
        "sym_id": torch.tensor([1] * 8 + [2] * 8),
    }

    monkeypatch.setattr(e2e_driver, "_resolve_weights_path", lambda m, w: tmp_path / "w.pt")
    monkeypatch.setattr(e2e_driver, "_load_model_params", lambda ns, dev, wp: ({}, {}))
    monkeypatch.setattr(e2e_driver, "_load_batch_from_path", lambda m, bp, dev: (fake_batch, 16, {}))
    monkeypatch.setattr(e2e_driver, "_extract_coords", lambda m, out: out["coords"])
    monkeypatch.setattr(bench_driver, "write_predicted_structures", _fake_write_predicted_structures)

    def _fake_forward(model_name, arm_name, params, config, batch, ns, *, tracker, **kw):
        for pname, sec, alloc_g, res_g in arm_phase_profiles[arm_name]:
            tracker.phases[pname] = {
                "seconds": sec,
                "peak_allocated_gib": alloc_g,
                "peak_reserved_gib": res_g,
            }
        return {"coords": torch.zeros((5, 128, 3))}, {}

    monkeypatch.setattr(gate103, "_run_gate103_fold_forward", _fake_forward)

    # Run ctrl_bf16 + pillar2_orbit_bf16 on 4k_10fd
    for arm_name in ("ctrl_bf16", "pillar2_orbit_bf16"):
        dir_arm = "control_bf16" if arm_name == "ctrl_bf16" else arm_name
        cell_dir = folds_dir / "af3" / dir_arm / "4k_10fd" / "seed-1"
        args_w = gate103.parse_args([
            "--stage", "worker_l4",
            "--worker-model", "af3",
            "--worker-arm", arm_name,
            "--worker-case", "4k_10fd",
            "--worker-pdb-id", "10FD",
            "--worker-tokens", "16",
            "--worker-batch", str(fake_batch_path),
            "--worker-cell-dir", str(cell_dir),
            "--worker-ref-cif", str(fake_ref_cif),
            "--device", "cpu",
            "--backend", "torch",
            "--seed", "1",
            "--samples", "5",
            "--steps", "200",
            "--recycles", "10",
            "--bmm-dtype", "bf16",
        ])
        assert gate103._run_worker_l4(args_w) == 0

    assert len(write_calls) == 2

    # Check record.json uses tracker.max_peak across ALL phases (trunk=48.0 / 24.0, NOT last phase heads=9.0!)
    ctrl_rec = json.loads((folds_dir / "af3" / "control_bf16" / "4k_10fd" / "seed-1" / "record.json").read_text())
    orb_rec = json.loads((folds_dir / "af3" / "pillar2_orbit_bf16" / "4k_10fd" / "seed-1" / "record.json").read_text())

    assert ctrl_rec["whole_e2e_peak_allocated_gib"] == 48.0
    assert ctrl_rec["whole_e2e_peak_reserved_gib"] == 52.0
    assert ctrl_rec["trunk_peak_alloc_gib"] == 48.0
    assert ctrl_rec["diffusion_peak_alloc_gib"] == 18.0
    assert ctrl_rec["trunk_s"] == 20.0 and ctrl_rec["diffusion_s"] == 10.0 and ctrl_rec["confidence_s"] == 2.0
    assert ctrl_rec["bmm_dtype"] is None and ctrl_rec["p1_trunk_fmt"] is None and ctrl_rec["p1_diff_cache"] is None

    assert orb_rec["whole_e2e_peak_allocated_gib"] == 24.0
    assert orb_rec["whole_e2e_peak_reserved_gib"] == 27.0
    assert orb_rec["trunk_peak_alloc_gib"] == 24.0
    assert orb_rec["diffusion_peak_alloc_gib"] == 18.0
    assert orb_rec["m_copies"] == 2 and orb_rec["unit_len"] == 8
    assert orb_rec["bmm_dtype"] == "bfloat16"
    assert orb_rec["p1_trunk_fmt"] is None and orb_rec["p1_diff_cache"] is None
    assert "commit" in orb_rec and "allocator" in orb_rec and "gpu_name" in orb_rec
    assert set(orb_rec["phases"]) == {"trunk", "diffusion", "heads"}

    # Make wall_s deterministic on disk so exact E2E speedup ratios are asserted cleanly.
    ctrl_rec["wall_s"] = 32.0
    ctrl_rec["pairformer_s"] = 18.0
    (folds_dir / "af3" / "control_bf16" / "4k_10fd" / "seed-1" / "record.json").write_text(json.dumps(ctrl_rec))
    orb_rec["wall_s"] = 20.0
    orb_rec["pairformer_s"] = 6.0
    orb_rec["project_expand_s"] = 0.5
    (folds_dir / "af3" / "pillar2_orbit_bf16" / "4k_10fd" / "seed-1" / "record.json").write_text(json.dumps(orb_rec))

    # Verify --resume short-circuits cleanly on matching config
    orb_cell = folds_dir / "af3" / "pillar2_orbit_bf16" / "4k_10fd" / "seed-1"
    args_res = gate103.parse_args([
        "--stage", "worker_l4",
        "--worker-model", "af3",
        "--worker-arm", "pillar2_orbit_bf16",
        "--worker-case", "4k_10fd",
        "--worker-tokens", "16",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(orb_cell),
        "--device", "cpu",
        "--bmm-dtype", "bf16",
        "--resume",
    ])
    assert gate103._run_worker_l4(args_res) == 0
    assert len(write_calls) == 2

    # Verify --resume does NOT reuse record when bmm_dtype differs!
    args_res_diff = gate103.parse_args([
        "--stage", "worker_l4",
        "--worker-model", "af3",
        "--worker-arm", "pillar2_orbit_bf16",
        "--worker-case", "4k_10fd",
        "--worker-tokens", "16",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(orb_cell),
        "--device", "cpu",
        "--backend", "torch",
        "--bmm-dtype", "fp32",
        "--resume",
    ])
    assert gate103._run_worker_l4(args_res_diff) == 0
    assert len(write_calls) == 3

    # Restore deterministic orb_rec for score_l3 assertions
    (orb_cell / "record.json").write_text(json.dumps(orb_rec))

    # Run score_l3 and verify BOTH Table 1 (L4 speed & VRAM) and Table 2 (L3 accuracy & geometry)
    fake_case = bench_driver.CaseSpec(
        name="4k_10fd", pdb_id="10FD", tokens=16, case_dir=tmp_path,
        af3_batch=fake_batch_path, boltz2_batch=None, openfold3_batch=None,
        reference_cif=fake_ref_cif, fold_input=None,
    )
    monkeypatch.setattr(gate79, "discover_cases_multi_root", lambda root, names: [fake_case])
    monkeypatch.setattr(
        bench_driver,
        "_score_and_aggregate",
        lambda *, out_dir, models, arms, cases, seeds, **kw: {
            "rows": [
                {
                    "model": "af3",
                    "arm": arm,
                    "case": "4k_10fd",
                    "seed": 1,
                    "status": "fit",
                    "tm_score": 0.9100 if arm == "control_bf16" else 0.9125,
                    "lddt": 0.8800 if arm == "control_bf16" else 0.8810,
                    "clashes_top": 12.0 if arm == "control_bf16" else 11.0,
                    "bond_outliers_top": 0.0,
                    "angle_outliers_top": 2.0,
                    "geometry_status": "ok",
                }
                for arm in arms
            ]
        },
    )
    monkeypatch.setattr(gate70, "augment_rows_with_records_and_dockq", lambda rows, **kw: rows)

    args_s = gate103.parse_args([
        "--stage", "score_l3",
        "--out", str(tmp_path),
        "--folds-dir", str(folds_dir),
        "--ctrl-folds-dir", str(tmp_path / "nonexistent_ctrl"),
        "--cases", "4k_10fd",
        "--models", "af3",
        "--arms", "ctrl_bf16+pillar2_orbit_bf16",
        "--seed", "1",
    ])
    doc = gate103.run_stage_score_l3(args_s)
    assert doc["gate"] == "gate103_score"
    l4_by_arm = {r["arm"]: r for r in doc["l4_rows"]}
    l3_by_arm = {r["arm"]: r for r in doc["l3_rows"]}

    assert l4_by_arm["pillar2_orbit_bf16"]["baseline_arm"] == "ctrl_bf16"
    assert l4_by_arm["pillar2_orbit_bf16"]["e2e_speedup"] == pytest.approx(32.0 / 20.0, rel=1e-4)
    assert l4_by_arm["pillar2_orbit_bf16"]["trunk_speedup"] == pytest.approx(20.0 / 8.0, rel=1e-4)
    assert l4_by_arm["pillar2_orbit_bf16"]["pairformer_speedup"] == pytest.approx(18.0 / 6.0, rel=1e-4)
    assert l4_by_arm["pillar2_orbit_bf16"]["diffusion_speedup"] == pytest.approx(1.0, rel=1e-4)
    assert l4_by_arm["pillar2_orbit_bf16"]["peak_alloc_ratio"] == pytest.approx(24.0 / 48.0, rel=1e-4)

    assert l3_by_arm["pillar2_orbit_bf16"]["baseline_arm"] == "ctrl_bf16"
    assert l3_by_arm["pillar2_orbit_bf16"]["tm_delta"] == pytest.approx(0.0025, abs=1e-6)
    assert l3_by_arm["pillar2_orbit_bf16"]["lddt_delta"] == pytest.approx(0.0010, abs=1e-6)

    rep = (tmp_path / "gate103_report.md").read_text(encoding="utf-8")
    assert "Table 1 — Level-4 Paired E2E Speed & Peak VRAM" in rep
    assert "times as fast as" in rep
    assert "Table 2 — Level-3 Paired Structural Accuracy & Geometry" in rep
    assert "1.60x" in rep and "2.50x" in rep and "0.50x" in rep
    assert "`ctrl_bf16`" in rep and "`pillar2_orbit_bf16`" in rep

    # Also verify ctrl_bf16_offload baseline pairing works cleanly when ctrl_bf16 is absent (e.g. 8k_8vb4).
    off_folds = tmp_path / "l4_folds_8k"
    for arm_name in ("ctrl_bf16_offload", "pillar2_orbit_bf16"):
        cell_dir = off_folds / "af3" / arm_name / "4k_10fd" / "seed-1"
        args_w = gate103.parse_args([
            "--stage", "worker_l4",
            "--worker-model", "af3",
            "--worker-arm", arm_name,
            "--worker-case", "4k_10fd",
            "--worker-tokens", "16",
            "--worker-batch", str(fake_batch_path),
            "--worker-cell-dir", str(cell_dir),
            "--device", "cpu",
            "--backend", "torch",
            "--bmm-dtype", "bf16",
        ])
        assert gate103._run_worker_l4(args_w) == 0
    args_s2 = gate103.parse_args([
        "--stage", "score_l3",
        "--out", str(tmp_path / "out_8k"),
        "--folds-dir", str(off_folds),
        "--ctrl-folds-dir", str(tmp_path / "nonexistent_ctrl"),
        "--cases", "4k_10fd",
        "--models", "af3",
        "--arms", "ctrl_bf16_offload,pillar2_orbit_bf16",
        "--seed", "1",
    ])
    doc2 = gate103.run_stage_score_l3(args_s2)
    l4_2 = {r["arm"]: r for r in doc2["l4_rows"]}
    assert l4_2["pillar2_orbit_bf16"]["baseline_arm"] == "ctrl_bf16_offload"
    assert l4_2["pillar2_orbit_bf16"]["trunk_speedup"] == pytest.approx(30.0 / 8.0, rel=1e-4)
    assert l4_2["pillar2_orbit_bf16"]["peak_alloc_ratio"] == pytest.approx(24.0 / 32.0, rel=1e-4)


def test_gate103_real_dft_contraction_matches_rfft_for_even_and_odd_m() -> None:
    """Verify pure-real cyclic DFT matrices and _contract_orbit_chunk_real match complex RFFT for M=2,3,4,5,12."""
    torch.manual_seed(1032)
    dev = torch.device("cpu")
    for m in (2, 3, 4, 5, 12):
        q, _ = gate103._real_cyclic_dft_matrices(m, dev)
        gram = q @ q.T
        assert float((gram - torch.eye(m)).abs().max().item()) < 1e-6, f"Q not orthonormal for M={m}"

        cc, unit_len = 4, 5
        ac = torch.randn((cc, m, unit_len, unit_len), dtype=torch.float32) * 0.4
        bc = torch.randn((cc, m, unit_len, unit_len), dtype=torch.float32) * 0.4
        for outgoing in (True, False):
            got = gate103._contract_orbit_chunk_real(
                ac, bc, outgoing=outgoing, gemm_dt=torch.float32, out_dt=torch.float32,
            )
            # Direct cyclic convolution reference:
            # outgoing: o[h] = sum_u a[u] @ b[(u - h) % M]^T
            # incoming: o[h] = sum_u b[u]^T @ a[(u + h) % M]
            ref = torch.zeros_like(got)
            for h in range(m):
                for u in range(m):
                    if outgoing:
                        ref[:, h] += torch.bmm(ac[:, u], bc[:, (u - h) % m].transpose(1, 2))
                    else:
                        ref[:, h] += torch.bmm(bc[:, u].transpose(1, 2), ac[:, (u + h) % m])
            err = float((got - ref).abs().max().item())
            assert err < 1e-5, f"M={m} outgoing={outgoing} real DFT contraction err={err}"


def test_gate103_orbit_triattn_pad16_parity_and_lazy_pair_w() -> None:
    """Verify 16-aligned padding in orbit_triattn is exact and inplace=False lazy pair_w preserves padding."""
    from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS

    torch.manual_seed(1033)
    c_p, c_s = 16, 24
    block = gate102._make_random_pairformer_block(c_p, c_s, heads=4, h_dim=8)
    policy_f32 = FastPolicy(backend="torch", dtype=torch.float32, band_rows=4)

    # Non-multiple-of-16 totals: M=2, L=7 (n_tot=14 -> n_pad=16) and M=3, L=7 (n_tot=21 -> n_pad=32)
    for m, unit_len in ((2, 7), (3, 7)):
        z_init = torch.randn((m, unit_len, unit_len, c_p), dtype=torch.float32) * 0.3
        for conv in (AF3_TRUNK_CONVENTIONS, BOLTZ2_TRUNK_CONVENTIONS):
            for transpose, w_attn in (
                (False, block.pair.triangle_attention_starting),
                (True, block.pair.triangle_attention_ending),
            ):
                z_unpad = z_init.clone()
                z_pad16 = z_init.clone()
                gate102.orbit_triattn(w_attn, z_unpad, transpose=transpose, policy=policy_f32, conventions=conv, pad_align=1)
                gate102.orbit_triattn(w_attn, z_pad16, transpose=transpose, policy=policy_f32, conventions=conv, pad_align=16)
                diff = float((z_pad16 - z_unpad).abs().max().item())
                assert diff < 1e-6, f"pad16 mismatch M={m} L={unit_len} transpose={transpose}: {diff}"

    # Verify inplace=False lazy pair_w allocation in patch_gate103_orbit_runtime preserves padding sentinel and parity
    layout, pair_f32, single_f32, pair_mask, seq_mask, n_val = gate103._make_block_circulant_problem(
        2, 7, c_p, c_s, dtype=torch.float32,
    )
    pair_f32[n_val:, n_val:] = 0.375
    ref_p, ref_s = trunk_gpu.pairformer_stack(
        [block], pair_f32, single_f32, pair_mask, seq_mask,
        policy=policy_f32, conventions=BOLTZ2_TRUNK_CONVENTIONS, inplace=False,
    )
    with gate103.patch_gate103_orbit_runtime("boltz2", layout=layout, bmm_dtype=torch.float32, min_blocks=1) as st:
        got_p, got_s = trunk_gpu.pairformer_stack(
            [block], pair_f32, single_f32, pair_mask, seq_mask,
            policy=policy_f32, conventions=BOLTZ2_TRUNK_CONVENTIONS, inplace=False,
        )
    assert got_p is not pair_f32
    assert st["passes_factored"] == 1
    assert float((got_p[:n_val, :n_val] - ref_p[:n_val, :n_val]).abs().max().item()) < 1e-4
    assert float((got_s[:n_val] - ref_s[:n_val]).abs().max().item()) < 1e-4
    assert float((got_p[n_val:, n_val:] - 0.375).abs().max().item()) == 0.0
