"""Unit tests for Gate 102: Symmetry-Factored Pairformer Runtime (Level-1 exactness & Level-3 harness)."""

from __future__ import annotations

import inspect
import json
from pathlib import Path

import torch

from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102


def test_gate102_level1_exactness_af3_and_boltz2() -> None:
    """Verify exact block-circulant C_M Pairformer matches stock dense Pairformer to < 1e-4 for M=2 and M=5."""
    res = gate102.run_stage_check()
    assert res["status"] == "PASS"
    for k, diff in res["level1_exactness_max_abs_diff"].items():
        assert diff < 1e-4, f"{k} exceeded 1e-4: {diff}"


def test_gate102_cyclic_rel_sym_wrapping() -> None:
    """Verify signed shortest cyclic arc eliminates the open-ended wrap seam for M=12 while preserving M=2."""
    # M = 12 ring: copy 0 vs copy 11 should wrap to +1 (not -11), copy 11 vs copy 0 to -1 (not +11)!
    diffs = torch.tensor([-11, -10, -2, -1, 0, 1, 2, 10, 11])
    wrapped = gate102._wrap_cyclic_rel_sym(diffs, 12)
    assert wrapped.tolist() == [1, 2, -2, -1, 0, 1, 2, -2, -1]
    # M = 2 leaves original diffs unchanged
    assert gate102._wrap_cyclic_rel_sym(torch.tensor([-1, 0, 1]), 2).tolist() == [-1, 0, 1]


def test_gate102_rejects_non_uniform_asymmetric_complex() -> None:
    """Ensure build_cyclic_unit_layout returns None cleanly when entities have unequal copy counts."""
    asym = torch.tensor([0, 0, 1, 1, 2, 2, 2])
    ent = torch.tensor([0, 0, 0, 0, 1, 1, 1])  # entity 0 has 2 copies, entity 1 has 1 copy!
    sym = torch.tensor([0, 0, 1, 1, 0, 0, 0])
    layout = gate102.build_cyclic_unit_layout(asym, ent, sym, torch.arange(7), device=torch.device("cpu"))
    assert layout is None


def test_gate102_stream_orbit_roundtrip_matches_dense_projection() -> None:
    """Guard the host-streamed Boltz-2 8k _project_stream_to_orbit / _expand_orbit_to_stream path."""
    torch.manual_seed(1029)
    m, unit_len, c = 3, 6, 8
    n_val, n_pad = m * unit_len, m * unit_len + 2
    asym = torch.arange(m).repeat_interleave(unit_len)
    ent = torch.zeros(n_val, dtype=torch.long)
    sym = torch.arange(m).repeat_interleave(unit_len)
    layout = gate102.build_cyclic_unit_layout(asym, ent, sym, torch.arange(n_val), device=torch.device("cpu"))
    assert layout is not None
    dense = torch.randn((n_pad, n_pad, c), dtype=torch.float32)

    class _FakeStream:
        def __init__(self, buf: torch.Tensor, step: int = 5):
            self.buf = buf
            self.n = int(buf.shape[0])
            self.channels = int(buf.shape[2])
            self.step = step

        def read(self, axis: str):
            assert axis == "rows"
            for r0 in range(0, self.n, self.step):
                r1 = min(r0 + self.step, self.n)
                yield r0, r1, self.buf[r0:r1]

        def update(self, axis: str):
            assert axis == "rows"
            for r0 in range(0, self.n, self.step):
                r1 = min(r0 + self.step, self.n)
                yield r0, r1, self.buf[r0:r1]

    ref_orb = gate102.project_pair_to_orbit(dense, layout)
    s = _FakeStream(dense.clone())
    got_orb = gate102._project_stream_to_orbit(s, layout, torch.device("cpu"), torch.float32)
    assert float((got_orb - ref_orb).abs().max().item()) < 1e-6

    ref_exp = torch.zeros_like(dense)
    gate102.expand_orbit_to_pair(ref_orb, ref_exp, layout)
    s2 = _FakeStream(torch.zeros_like(dense))
    gate102._expand_orbit_to_stream(got_orb, s2, layout)
    assert float((s2.buf - ref_exp).abs().max().item()) < 1e-6


def test_gate102_worker_l3_and_score_l3_end_to_end(tmp_path, monkeypatch) -> None:
    """End-to-end mocked check of _run_worker_l3 -> write_predicted_structures -> record.json -> run_stage_score_l3."""
    from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70
    from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79
    from benchmarks.run import resfold_benchmark as bench_driver
    from benchmarks.run import resfold_e2e as e2e_driver

    cell_dir = tmp_path / "l3_folds" / "af3" / "orbit_avg" / "4k_10fd" / "seed-1"
    ctrl_dir = tmp_path / "ctrl_folds"
    ctrl_cell = ctrl_dir / "af3" / "control_bf16" / "4k_10fd" / "seed-1"
    ctrl_struct = ctrl_cell / "structures" / "4k_10fd"
    ctrl_struct.mkdir(parents=True, exist_ok=True)
    (ctrl_cell / "record.json").write_text(
        json.dumps({
            "schema_version": bench_driver.SCHEMA_VERSION,
            "model": "af3",
            "arm": "control_bf16",
            "gate79_arm": "ctrl_bf16",
            "status": "fit",
            "case": "4k_10fd",
            "pdb_id": "10FD",
            "tokens": 16,
            "seed": 1,
            "structures": {"structure_root": str(ctrl_struct), "top_sample": 0, "ranking_score": 0.88},
        }),
        encoding="utf-8",
    )
    (ctrl_cell / "status.json").write_text(json.dumps({"status": "fit", "arm": "ctrl_bf16"}), encoding="utf-8")

    fake_batch_path = tmp_path / "batch.pkl.zst"
    fake_batch_path.write_bytes(b"")
    fake_ref_cif = tmp_path / "ref.cif"
    fake_ref_cif.write_text("data_ref\n", encoding="utf-8")

    real_write_sig = inspect.signature(bench_driver.write_predicted_structures)
    write_calls: list[dict[str, object]] = []

    def _fake_write_predicted_structures(**kwargs):
        real_write_sig.bind(**kwargs)
        write_calls.append(kwargs)
        sroot = Path(kwargs["structures_dir"]) / str(kwargs["case_name"])
        sroot.mkdir(parents=True, exist_ok=True)
        return {"structure_root": str(sroot), "top_sample": 0, "ranking_score": 0.89, "real_atoms": 128}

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
    monkeypatch.setattr(gate79, "_run_fold_forward", lambda *a, **kw: {"coords": torch.zeros((5, 128, 3))})
    monkeypatch.setattr(e2e_driver, "_extract_coords", lambda m, out: out["coords"])
    monkeypatch.setattr(bench_driver, "write_predicted_structures", _fake_write_predicted_structures)

    args_w = gate102.parse_args([
        "--stage", "worker_l3",
        "--worker-model", "af3",
        "--worker-arm", "orbit_avg",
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
    ])
    assert gate102._run_worker_l3(args_w) == 0
    assert len(write_calls) == 1
    rec = json.loads((cell_dir / "record.json").read_text(encoding="utf-8"))
    assert rec["status"] == "fit" and rec["orbit_telemetry"]["m_copies"] == 2 and rec["orbit_telemetry"]["unit_len"] == 8

    # Verify --resume short-circuits cleanly
    args_w_res = gate102.parse_args([
        "--stage", "worker_l3",
        "--worker-model", "af3",
        "--worker-arm", "orbit_avg",
        "--worker-case", "4k_10fd",
        "--worker-batch", str(fake_batch_path),
        "--worker-cell-dir", str(cell_dir),
        "--device", "cpu",
        "--resume",
    ])
    assert gate102._run_worker_l3(args_w_res) == 0
    assert len(write_calls) == 1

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
                    "model": "af3", "arm": arm, "case": "4k_10fd", "seed": 1, "status": "fit",
                    "tm_score": 0.80, "lddt": 0.81, "clashes": 80, "bond_outlier_pct": 0.0,
                    "angle_outlier_pct": 0.1, "geometry_status": "ok",
                }
                for arm in arms
            ]
        },
    )
    monkeypatch.setattr(gate70, "augment_rows_with_records_and_dockq", lambda rows, **kw: rows)

    args_s = gate102.parse_args([
        "--stage", "score_l3",
        "--out", str(tmp_path),
        "--folds-dir", str(tmp_path / "l3_folds"),
        "--ctrl-folds-dir", str(ctrl_dir),
        "--cases", "4k_10fd",
        "--models", "af3",
        "--arms", "orbit_avg",
        "--seed", "1",
    ])
    doc = gate102.run_stage_score_l3(args_s)
    assert doc["gate"] == "gate102_score"
    assert "4k_10fd/af3/orbit_avg" in doc["orbit_telemetry"]
    rep = (tmp_path / "gate102_report.md").read_text(encoding="utf-8")
    assert "Symmetry-Factored Runtime Telemetry" in rep and "4k_10fd/af3/orbit_avg" in rep
