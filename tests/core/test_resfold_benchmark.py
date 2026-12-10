"""Tests for ``benchmarks/run/resfold_benchmark.py`` and the ``resfold bench`` CLI."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest
import torch

from benchmarks.accuracy import score_structures
from benchmarks.run import resfold_benchmark as bench
from src import cli


def _ladder() -> list[bench.CaseSpec]:
    specs = [
        ("2k_30gd", 2248),
        ("4k_10fd", 3802),
        ("8k_8vb4", 7992),
        ("12k_9r9h", 12000),
        ("16k_8wht", 16000),
        ("20k_31li", 20000),
        ("24k_9k09", 24000),
        ("28k_9cba", 28000),
        ("32k_9e7z", 32000),
    ]
    return [
        bench.CaseSpec(
            name=name,
            pdb_id=name.split("_", 1)[1].upper(),
            tokens=tok,
            case_dir=None,
            fold_input=None,
            reference_cif=None,
            af3_batch=None,
            boltz2_batch=None,
            openfold3_batch=None,
        )
        for name, tok in specs
    ]


def test_case_sweep_stop_after_oom_and_ceilings():
    cases = _ladder()

    # 1. All 9 cases fit -> open_upper
    res_all = bench.run_case_sweep(cases, lambda idx: "fit")
    assert res_all["bracket_status"] == "open_upper"
    assert res_all["largest_fit_tokens"] == 32000
    assert res_all["smallest_gpu_oom_tokens"] is None
    assert len(res_all["ran_cases"]) == 9

    # 2. OOM at 16k with stop_after_oom=True -> runs 2k..16k, skips 20k..32k, bounded [12k, 16k)
    skipped_oom: list[tuple[str, str]] = []
    res_oom = bench.run_case_sweep(
        cases,
        lambda idx: "oom" if cases[idx].tokens >= 16000 else "fit",
        stop_after_oom=True,
        on_skip=lambda idx, oom_case: skipped_oom.append((cases[idx].name, oom_case)),
    )
    assert res_oom["bracket_status"] == "bounded"
    assert res_oom["largest_fit_tokens"] == 12000
    assert res_oom["smallest_gpu_oom_tokens"] == 16000
    assert res_oom["ran_cases"] == ["2k_30gd", "4k_10fd", "8k_8vb4", "12k_9r9h", "16k_8wht"]
    assert skipped_oom == [
        ("20k_31li", "16k_8wht"),
        ("24k_9k09", "16k_8wht"),
        ("28k_9cba", "16k_8wht"),
        ("32k_9e7z", "16k_8wht"),
    ]

    # 3. Explicit 4-case subset (2k, 4k, 8k, 12k) runs only those 4 cases
    subset = cases[:4]
    res_sub = bench.run_case_sweep(subset, lambda idx: "fit")
    assert res_sub["ran_cases"] == ["2k_30gd", "4k_10fd", "8k_8vb4", "12k_9r9h"]
    assert res_sub["bracket_status"] == "open_upper"
    assert res_sub["largest_fit_tokens"] == 12000

    # 4. host_oom or timeout NEVER forms a GPU OOM bracket or triggers skip
    skipped_host: list[tuple[str, str]] = []
    res_host = bench.run_case_sweep(
        cases[:5],
        lambda idx: "host_oom" if cases[idx].tokens >= 16000 else "fit",
        stop_after_oom=True,
        on_skip=lambda idx, oom_case: skipped_host.append((cases[idx].name, oom_case)),
    )
    assert res_host["bracket_status"] == "unresolved"
    assert res_host["unresolved_reason"] == "host_oom"
    assert res_host["largest_fit_tokens"] == 12000
    assert res_host["smallest_gpu_oom_tokens"] is None
    assert skipped_host == []


def test_classify_failure_keeps_host_oom_and_timeout_distinct():
    assert bench.classify_failure(RuntimeError("CUDA out of memory. Tried to allocate 4 GiB"))[0] == "oom"
    assert bench.classify_failure(RuntimeError("cudaHostAlloc failed: out of memory"))[0] == "host_oom"
    assert bench.classify_failure(RuntimeError("HostGrid pin_memory failed"))[0] == "host_oom"
    assert bench.classify_failure("killed", returncode=137)[0] == "host_oom"
    assert bench.classify_failure("timed out", timed_out=True)[0] == "timeout"
    assert bench.classify_failure(ValueError("nonfinite coordinates produced"))[0] == "nonfinite"
    assert bench.classify_failure(RuntimeError("SM90 Hopper required"))[0] == "setup"


def test_discover_cases_from_prepared_dir_and_dry_run(tmp_path, capsys):
    root = tmp_path / "prepared"
    root.mkdir()
    for dname, pdb, tok in (("8k_8vb4", "8VB4", 7992), ("2k_30gd", "30GD", 2248)):
        cdir = root / dname
        cdir.mkdir()
        (cdir / "source_meta.json").write_text(
            json.dumps({"pdb_id": pdb, "total_tokens": tok, "cif_file": f"{pdb.lower()}-assembly1.cif"}),
            encoding="utf-8",
        )
        (cdir / f"{pdb.lower()}-assembly1.cif").write_text(f"data_{pdb}\n#\n", encoding="utf-8")
        (cdir / "fold_input.json").write_text('{"dialect":"alphafold3","version":4,"sequences":[]}', encoding="utf-8")
        (cdir / "af3_batch.pkl.zst").write_bytes(b"stub")
        (cdir / "boltz2").mkdir()
        (cdir / "boltz2" / "batch.npz").write_bytes(b"stub")

    found = bench.discover_cases(prepared_dir=root)
    assert [c.name for c in found] == ["2k_30gd", "8k_8vb4"]
    assert found[0].af3_batch == root / "2k_30gd" / "af3_batch.pkl.zst"
    assert found[0].boltz2_batch == root / "2k_30gd" / "boltz2" / "batch.npz"

    with pytest.raises(SystemExit) as exc:
        cli.main(["bench", "--help"])
    assert exc.value.code == 0

    with pytest.raises(SystemExit) as exc_bad:
        cli.main(["unknown-cmd"])
    assert exc_bad.value.code == 2

    out_dir = tmp_path / "dry_out"
    rc = cli.main([
        "bench",
        "--prepared-dir", str(root),
        "--models", "af3",
        "--arms", "control_bf16,resfold_mxfp8_head_mixed",
        "--out", str(out_dir),
        "--dry-run",
    ])
    assert rc == 0
    assert not out_dir.exists()
    out_txt = capsys.readouterr().out
    assert "2k_30gd" in out_txt and "8k_8vb4" in out_txt


def test_write_predicted_structures_and_self_lddt(tmp_path):
    fold_input = tmp_path / "fold_input.json"
    fold_input.write_text(
        json.dumps({
            "dialect": "alphafold3",
            "version": 4,
            "modelSeeds": [1],
            "sequences": [
                {"protein": {"id": ["A", "B"], "sequence": "ACD"}},
            ],
        }),
        encoding="utf-8",
    )
    n_tok = 6
    mask = torch.zeros((n_tok, 24), dtype=torch.bool)
    mask[:, :4] = True
    chars = torch.zeros((n_tok, 24, 4), dtype=torch.int64)
    elem = torch.zeros((n_tok, 24), dtype=torch.int64)
    for t in range(n_tok):
        for a_i, (aname, z) in enumerate((("N", 7), ("CA", 6), ("C", 6), ("O", 8))):
            elem[t, a_i] = z
            for k, ch in enumerate(aname):
                chars[t, a_i, k] = ord(ch) - 32
    xyz = torch.zeros((2, n_tok, 24, 3), dtype=torch.float32)
    for t in range(n_tok):
        xyz[:, t, :4, 0] = t * 3.8
        xyz[:, t, :4, 1] = torch.tensor([0.0, 1.2, 2.4, 2.4])
    xyz[0, 0, 1, 2] = 0.5
    plddt = torch.full((2, n_tok, 24), 87.5)
    batch = {
        "pred_dense_atom_mask": mask,
        "ref_atom_name_chars": chars,
        "ref_element": elem,
        "asym_id": torch.tensor([1, 1, 1, 2, 2, 2], dtype=torch.int64),
        "entity_id": torch.ones(n_tok, dtype=torch.int64),
        "residue_index": torch.tensor([1, 2, 3, 1, 2, 3], dtype=torch.int64),
        "aatype": torch.tensor([0, 4, 3, 0, 4, 3], dtype=torch.int64),
    }
    out = {
        "diffusion_samples": {"atom_positions": xyz},
        "predicted_lddt": plddt,
        "ranking_confidence": torch.tensor([0.42, 0.91]),
    }
    info = bench.write_predicted_structures(
        model_name="af3",
        case_name="test_complex",
        seed=1,
        batch=batch,
        out=out,
        structures_dir=tmp_path / "structures",
        fold_input_path=fold_input,
        top_coords_path=tmp_path / "top_coords.npz",
    )
    assert info["top_sample"] == 1
    assert info["real_atoms"] == n_tok * 4
    csv_path = Path(info["ranking_csv"])
    assert csv_path.is_file()
    with csv_path.open() as fh:
        csv_rows = list(csv.DictReader(fh))
    assert len(csv_rows) == 2 and csv_rows[1]["sample"] == "1"

    top_cif = Path(info["sample_cifs"][1])
    ca = score_structures.polymer_ca(top_cif, "label")
    assert set(ca) == {("1", "A"), ("1", "B")}
    cmap = [(("1", "A"), ("1", "A")), (("1", "B"), ("1", "B"))]
    lstats = score_structures.lddt(ca, ca, cmap, "align")
    assert lstats["lddt"] == pytest.approx(1.0)
    assert lstats["matched"] == 6


def test_write_predicted_structures_openfold3_element_offset(tmp_path):
    # OpenFold3 one-hot encodes atomic numbers 0-based (index = Z - 1); verify MET N/CA/C/O/SD + all-zero fallback.
    atoms = (("N", 6), ("CA", 5), ("C", 5), ("O", 7), ("SD", 15), ("CG", None))
    n_atom = len(atoms)
    chars = torch.zeros((n_atom, 4, 64), dtype=torch.float32)
    elem = torch.zeros((n_atom, 119), dtype=torch.float32)
    for a_i, (aname, elem_idx) in enumerate(atoms):
        for k, ch in enumerate(aname):
            chars[a_i, k, ord(ch) - 32] = 1.0
        if elem_idx is not None:
            elem[a_i, elem_idx] = 1.0
    restype = torch.zeros((1, 32), dtype=torch.float32)
    restype[0, bench.STD_AA3_LIST.index("MET")] = 1.0
    batch = {
        "atom_mask": torch.ones(n_atom, dtype=torch.bool),
        "atom_to_token_index": torch.zeros(n_atom, dtype=torch.int64),
        "ref_atom_name_chars": chars,
        "ref_element": elem,
        "asym_id": torch.tensor([1], dtype=torch.int64),
        "entity_id": torch.tensor([1], dtype=torch.int64),
        "residue_index": torch.tensor([1], dtype=torch.int64),
        "restype": restype,
        "token_mask": torch.tensor([True], dtype=torch.bool),
    }
    xyz = torch.arange(n_atom * 3, dtype=torch.float32).reshape(1, n_atom, 3)
    out = {"atom_positions_predicted": xyz}
    info = bench.write_predicted_structures(
        model_name="openfold3",
        case_name="of3_elem",
        seed=1,
        batch=batch,
        out=out,
        structures_dir=tmp_path / "structures",
    )
    cols, rows = score_structures.atom_site(score_structures.read_text(Path(info["sample_cifs"][0])))
    sym_idx = cols.index("type_symbol")
    atom_idx = cols.index("label_atom_id")
    comp_idx = cols.index("label_comp_id")
    assert [r[atom_idx] for r in rows] == ["N", "CA", "C", "O", "SD", "CG"]
    assert [r[sym_idx] for r in rows] == ["N", "C", "C", "O", "S", "C"]
    assert all(r[comp_idx] == "MET" for r in rows)


def test_resfold_bench_end_to_end_isolated_subprocess_and_resume(tmp_path):
    out_dir = tmp_path / "bench_af3"
    rc = bench.main([
        "--synthetic",
        "--tokens", "16,24,32",
        "--models", "af3",
        "--arms", "control_bf16,resfold_mxfp8_head_mixed",
        "--stage", "all",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--warmup", "1",
        "--repeats", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--seeds", "7",
        "--out", str(out_dir),
    ])
    assert rc == 0
    summary_json = out_dir / "summary" / "benchmark_summary.json"
    summary_csv = out_dir / "summary" / "benchmark_summary.csv"
    summary_md = out_dir / "summary" / "benchmark_summary.md"
    assert summary_json.is_file() and summary_csv.is_file() and summary_md.is_file()

    doc = json.loads(summary_json.read_text(encoding="utf-8"))
    assert len(doc["rows"]) == 6
    assert doc["ceilings"]["af3:control_bf16:seed-7"]["bracket_status"] == "open_upper"
    assert doc["ceilings"]["af3:resfold_mxfp8_head_mixed:seed-7"]["largest_fit_tokens"] == 32
    tiered_rows = [r for r in doc["rows"] if r["arm"] == "resfold_mxfp8_head_mixed"]
    assert all(r["status"] == "fit" for r in tiered_rows)
    assert all(r["warm_median_s"] is not None and r["cold_s"] is not None for r in tiered_rows)
    assert all(r["speedup_vs_control"] is not None and r["coord_rmsd_vs_control"] is not None for r in tiered_rows)

    sample_cell = out_dir / "af3" / "resfold_mxfp8_head_mixed" / "n16" / "seed-7"
    rec = json.loads((sample_cell / "record.json").read_text(encoding="utf-8"))
    assert rec["memory_plan"]["pair_hi_on_host"] is False
    assert (sample_cell / "structures" / "n16" / "n16_ranking_scores.csv").is_file()
    assert (sample_cell / "structures" / "n16" / "seed-7_sample-0" / "n16_seed-7_sample-0_model.cif").is_file()

    # Resuming with identical configuration skips cleanly.
    rc2 = bench.main([
        "--synthetic",
        "--tokens", "16,24,32",
        "--models", "af3",
        "--arms", "control_bf16,resfold_mxfp8_head_mixed",
        "--stage", "all",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--warmup", "1",
        "--repeats", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--seeds", "7",
        "--resume",
        "--out", str(out_dir),
    ])
    assert rc2 == 0

    # Resuming with mismatched config must refuse explicitly.
    with pytest.raises(RuntimeError, match="config mismatch"):
        bench.main([
            "--synthetic",
            "--tokens", "16,24,32",
            "--models", "af3",
            "--arms", "resfold_mxfp8_head_mixed",
            "--stage", "fold",
            "--recycles", "0",
            "--steps", "3",
            "--samples", "1",
            "--warmup", "1",
            "--repeats", "1",
            "--band-rows", "16",
            "--trimul-band", "16",
            "--device", "cpu",
            "--backend", "torch",
            "--seeds", "7",
            "--resume",
            "--out", str(out_dir),
        ])


def test_resfold_bench_multi_model_smoke_boltz2_and_openfold3(tmp_path):
    out_dir = tmp_path / "bench_ports"
    # Verify both Boltz-2 and OpenFold3 run through isolated worker + structure export cleanly.
    rc = bench.main([
        "--synthetic",
        "--tokens", "16",
        "--models", "boltz2,openfold3",
        "--arms", "resfold_mxfp8_head_mixed",
        "--stage", "all",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--out", str(out_dir),
    ])
    assert rc == 0
    doc = json.loads((out_dir / "summary" / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert {(r["model"], r["status"]) for r in doc["rows"]} == {("boltz2", "fit"), ("openfold3", "fit")}
    assert all(Path(r["record_path"]).is_file() for r in doc["rows"])
    assert Path(sys.executable).exists()


def test_summarize_communication_and_paired_summary(tmp_path):
    from src.runtime.offload_events import Recorder

    clock = [0.0]

    class _FakeEvent:
        def __init__(self, enable_timing: bool = False):
            self.enable_timing = enable_timing
            self.t = 0.0

        def record(self, stream=None) -> None:
            self.t = clock[0]

        def elapsed_time(self, end: _FakeEvent) -> float:
            return end.t - self.t

    def _ev(ms: float) -> _FakeEvent:
        clock[0] = ms
        e = _FakeEvent(enable_timing=True)
        e.record()
        return e

    rec = Recorder(event_factory=_FakeEvent)
    # Segment 0 -> trunk
    clock[0] = 0.0
    rec.phase("seg_0")
    rec.copy("load", _ev(0.0), _ev(500.0), 1 * (2**30), item="band")
    rec.copy("store", _ev(1000.0), _ev(1250.0), int(0.5 * (2**30)), item="band")
    rec.stall("update", "inner", _ev(400.0), _ev(500.0))
    rec.stall("update", "end", _ev(1200.0), _ev(1250.0))
    rec.host_wait(0.025)
    rec.page_lock(0.01)

    # Segment 1 -> diffusion
    clock[0] = 1500.0
    rec.phase("seg_1")
    rec.copy("load", _ev(1500.0), _ev(2500.0), 2 * (2**30), item="slice")
    rec.stall("read_only", "first", _ev(1600.0), _ev(1750.0))

    # Segment 2 -> heads (zero-duration copy tests NaN-free JSON output)
    clock[0] = 2500.0
    rec.phase("seg_2")
    rec.copy("load", _ev(2500.0), _ev(2500.0), 1024, item="band")

    # Unclosed trailing segment -> cleanup
    clock[0] = 2600.0
    rec.phase("seg_3")
    rec.host_wait(0.05)

    comm = bench.summarize_communication(
        rec,
        {"seg_0": "trunk", "seg_1": "diffusion", "seg_2": "heads"},
        wall_s=10.0,
        diffusion_telemetry={"mean_active_tile_frac": 0.125, "pcie_h2d_bytes": 2 * (2**30)},
    )
    assert comm["enabled"] is True
    assert comm["h2d_gib"] == pytest.approx(3.0, abs=1e-5)
    assert comm["d2h_gib"] == pytest.approx(0.5)
    assert comm["total_gib"] == pytest.approx(3.5, abs=1e-5)
    assert comm["load_s"] == pytest.approx(1.5)
    assert comm["store_s"] == pytest.approx(0.25)
    assert comm["copy_s"] == pytest.approx(1.75)
    assert comm["h2d_gib_per_s"] == pytest.approx(2.0, abs=1e-3)
    assert comm["d2h_gib_per_s"] == pytest.approx(2.0, abs=1e-3)
    assert comm["stall_s"] == pytest.approx(0.25)
    assert comm["ring_end_wait_s"] == pytest.approx(0.05)
    assert comm["host_wait_s"] == pytest.approx(0.075)
    assert comm["exposed_wait_s"] == pytest.approx(0.375)
    assert comm["wait_pct_of_wall"] == pytest.approx(3.75)
    assert comm["overlap_pct"] == pytest.approx(100.0 * (1.75 - 0.25) / 1.75, rel=1e-4)
    assert comm["by_phase"]["trunk"]["h2d_gib"] == pytest.approx(1.0)
    assert comm["by_phase"]["diffusion"]["h2d_gib"] == pytest.approx(2.0)
    assert comm["by_phase"]["cleanup"]["host_wait_s"] == pytest.approx(0.05)
    assert comm["diffusion_active_tile_frac"] == pytest.approx(0.125)
    assert json.dumps(comm, allow_nan=False)

    disabled = bench.summarize_communication(None, {}, 5.0, {"mean_active_tile_frac": 0.2})
    assert disabled["enabled"] is False
    assert disabled["h2d_gib"] is None
    assert disabled["diffusion_active_tile_frac"] == pytest.approx(0.2)

    # Verify paired comm_traffic_reduction_vs_control in _score_and_aggregate + markdown/CSV.
    case = _ladder()[0]
    for arm_name, h2d, d2h, tot, rate, wait_s, ov in (
        ("control_bf16", 6.0, 4.0, 10.0, 20.0, 1.0, 60.0),
        ("resfold_mxfp8_head_mixed", 1.5, 0.5, 2.0, 25.0, 0.1, 90.0),
    ):
        cell_dir = tmp_path / "af3" / arm_name / case.name / "seed-1"
        cell_dir.mkdir(parents=True)
        (cell_dir / "record.json").write_text(
            json.dumps({
                "status": "fit",
                "model": "af3",
                "arm": arm_name,
                "backend": "cute",
                "case": case.name,
                "pdb_id": case.pdb_id,
                "tokens": case.tokens,
                "seed": 1,
                "gpu_name": "NVIDIA RTX PRO 6000",
                "timing": {"warm_median_s": 10.0, "cold_s": 12.0, "warm_spread_pct": 1.0},
                "phase_seconds": {"trunk": 6.0, "diffusion": 3.0, "heads": 1.0},
                "memory": {"peak_allocated_gib": 20.0, "peak_reserved_gib": 22.0},
                "phase_memory": {},
                "workload": {"recycles": 1, "steps": 20, "samples": 1, "warmup": 1, "repeats": 1},
                "communication": {
                    "enabled": True,
                    "h2d_gib": h2d,
                    "d2h_gib": d2h,
                    "total_gib": tot,
                    "h2d_gib_per_s": rate,
                    "d2h_gib_per_s": rate,
                    "copy_s": tot / rate,
                    "stall_s": wait_s * 0.8,
                    "exposed_wait_s": wait_s,
                    "wait_pct_of_wall": wait_s * 10.0,
                    "overlap_pct": ov,
                    "by_phase": {"trunk": {"h2d_gib": h2d * 0.8, "exposed_wait_s": wait_s * 0.8}},
                    "diffusion_active_tile_frac": 0.08 if arm_name != "control_bf16" else None,
                },
            }),
            encoding="utf-8",
        )
    summary = bench._score_and_aggregate(
        out_dir=tmp_path,
        models=["af3"],
        arms=["control_bf16", "resfold_mxfp8_head_mixed"],
        cases=[case],
        seeds=[1],
        usalign_bin="",
        monlib_dir=None,
    )
    rows = {r["arm"]: r for r in summary["rows"]}
    assert rows["resfold_mxfp8_head_mixed"]["comm_traffic_reduction_vs_control"] == pytest.approx(5.0)
    md_text = (tmp_path / "summary" / "benchmark_summary.md").read_text(encoding="utf-8")
    assert "Per-Case Communication (PCIe Traffic, Fetch Rate, Wait-for-Data)" in md_text
    assert "5.00x" in md_text


def test_summarize_communication_records_quant_cpu_pack_and_pcie_utilization():
    from src.runtime.offload_events import Recorder

    class _FakeEv:
        def __init__(self, ms: float = 0.0, enable_timing: bool = True) -> None:
            del enable_timing
            self.ms = ms

        def record(self, _stream=None) -> None:
            return None

        def elapsed_time(self, other: _FakeEv) -> float:
            return other.ms - self.ms

    rec = Recorder(_FakeEv)
    rec.phase("trunk")
    rec.copy("load", _FakeEv(0.0), _FakeEv(20.0), 2.0 * (2**30))
    rec.copy("store", _FakeEv(20.0), _FakeEv(30.0), 1.0 * (2**30))
    rec.kernel("pack", _FakeEv(0.0), _FakeEv(100.0))
    rec.kernel("unpack", _FakeEv(0.0), _FakeEv(150.0))
    rec.kernel("unpack_hi", _FakeEv(0.0), _FakeEv(50.0))
    rec.phase("diff")
    rec.copy("load", _FakeEv(0.0), _FakeEv(10.0), 0.25 * (2**30))
    rec.cpu_pack(0.04)

    summary = bench.summarize_communication(
        rec,
        {"trunk": "trunk", "diff": "diffusion"},
        2.0,
        None,
        pcie_peak_h2d_gib_per_s=200.0,
        pcie_peak_d2h_gib_per_s=200.0,
    )
    assert summary["pack_s"] == pytest.approx(0.1)
    assert summary["unpack_s"] == pytest.approx(0.15)
    assert summary["unpack_hi_s"] == pytest.approx(0.05)
    assert summary["quant_s"] == pytest.approx(0.3)
    assert summary["cpu_pack_s"] == pytest.approx(0.04)
    assert summary["quant_pct_of_wall"] == pytest.approx(15.0)
    assert summary["cpu_pack_pct_of_wall"] == pytest.approx(2.0)
    assert summary["h2d_gib_per_s"] == pytest.approx(75.0)
    assert summary["d2h_gib_per_s"] == pytest.approx(100.0)
    assert summary["h2d_util_pct"] == pytest.approx(37.5)
    assert summary["d2h_util_pct"] == pytest.approx(50.0)
    assert summary["by_phase"]["trunk"]["quant_s"] == pytest.approx(0.3)
    assert summary["by_phase"]["diffusion"]["cpu_pack_s"] == pytest.approx(0.04)


def test_benchmark_audit_fixes_resume_cli_ceilings_and_scoring(tmp_path, monkeypatch, capsys):
    import types

    # 1) --seeds 0 works, --warmup 0 --repeats 2 is rejected, and --backend auto resolves cleanly.
    prep = tmp_path / "prep"
    c1 = prep / "2k_a"
    c2 = prep / "4k_b"
    for cdir, pdb, tok in ((c1, "1AAA", 20), (c2, "2BBB", 40)):
        cdir.mkdir(parents=True)
        (cdir / "source_meta.json").write_text(json.dumps({"pdb_id": pdb, "total_tokens": tok}), encoding="utf-8")
        (cdir / f"{pdb.lower()}-assembly1.cif").write_text("data_x\n#\n", encoding="utf-8")
        (cdir / "fold_input.json").write_text('{"dialect":"alphafold3","version":4,"sequences":[]}', encoding="utf-8")
        (cdir / "af3_batch.pkl.zst").write_bytes(b"stub")

    out_dir = tmp_path / "bench_out"
    assert cli.main([
        "bench", "--prepared-dir", str(prep), "--models", "af3", "--arms", "control_bf16",
        "--seeds", "0", "--device", "cpu", "--backend", "auto", "--dry-run", "--out", str(out_dir),
    ]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["seeds"] == [0] and dry["backend"] == "torch"

    with pytest.raises(SystemExit):
        bench.main([
            "--prepared-dir", str(prep), "--models", "af3", "--arms", "control_bf16",
            "--warmup", "0", "--repeats", "2", "--dry-run", "--out", str(out_dir),
        ])

    # 2) --resume matches padded tokens and unlinks stale status.json before retrying.
    parser = bench.build_parser()
    args = parser.parse_args([
        "--prepared-dir", str(prep), "--models", "af3", "--arms", "control_bf16",
        "--device", "cpu", "--backend", "torch", "--resume", "--out", str(out_dir),
    ])
    case1 = bench.discover_cases(prepared_dir=prep)[0]
    sig_args = types.SimpleNamespace(**{**vars(args), "model": "af3", "recycles": 10, "steps": 200, "samples": 5})
    sig = bench._cell_config_signature(sig_args, "control_bf16", case1, 1)
    cell1 = out_dir / "af3" / "control_bf16" / case1.name / "seed-1"
    cell1.mkdir(parents=True)
    (cell1 / "record.json").write_text(json.dumps({"status": "fit", "tokens": case1.tokens + 16, "bucket_tokens": case1.tokens + 16}))
    (cell1 / "status.json").write_text(json.dumps({"status": "fit", "config_signature": sig}))

    spawned = 0

    def _no_spawn(*_a, **_kw):
        nonlocal spawned
        spawned += 1
        raise AssertionError("resume should reuse verified fit cell")

    monkeypatch.setattr(bench.subprocess, "run", _no_spawn)
    resumed = bench._run_cell_subprocess(args=args, model_name="af3", arm_name="control_bf16", case=case1, seed=1, cell_dir=cell1)
    assert resumed["status"] == "fit" and spawned == 0

    cell_retry = out_dir / "retry"
    cell_retry.mkdir(parents=True)
    (cell_retry / "status.json").write_text(json.dumps({"status": "error", "first_error_line": "STALE_OLD"}))
    saw_status_inside_child = None

    def _sigkill_child(*_a, **_kw):
        nonlocal saw_status_inside_child
        saw_status_inside_child = (cell_retry / "status.json").exists()
        return types.SimpleNamespace(returncode=-9, stdout="", stderr="")

    monkeypatch.setattr(bench.subprocess, "run", _sigkill_child)
    retried = bench._run_cell_subprocess(args=args, model_name="af3", arm_name="control_bf16", case=case1, seed=1, cell_dir=cell_retry)
    assert saw_status_inside_child is False and "STALE_OLD" not in (retried.get("first_error_line") or "")

    # 3) _write_skipped_after_oom preserves fit on --resume, and run_case_sweep never inverts brackets.
    bench._write_skipped_after_oom(cell_dir=cell1, model_name="af3", arm_name="control_bf16", case=case1, seed=1, oom_case="2k_a", args=args)
    assert json.loads((cell1 / "status.json").read_text())["status"] == "fit"

    cases = [
        bench.CaseSpec("c1", None, 100, None, None, None, None, None, None),
        bench.CaseSpec("c2", None, 200, None, None, None, None, None, None),
        bench.CaseSpec("c3", None, 300, None, None, None, None, None, None),
    ]
    sweep_open = bench.run_case_sweep(cases, lambda i: "oom" if i == 0 else "fit", stop_after_oom=False)
    assert sweep_open["largest_fit_index"] == 2 and sweep_open["smallest_gpu_oom_index"] is None and sweep_open["bracket_status"] == "open_upper"
    sweep_bounded = bench.run_case_sweep(cases, lambda i: "fit" if i == 1 else "oom", stop_after_oom=False)
    assert sweep_bounded["largest_fit_index"] == 1 and sweep_bounded["smallest_gpu_oom_index"] == 2 and sweep_bounded["bracket_status"] == "bounded"

    # 4) ceilings.json load-merges prior entries and persists each finished sweep incrementally.
    (out_dir / "ceilings.json").write_text(json.dumps({"prior:key:seed-1": {"bracket_status": "open_upper"}}))
    monkeypatch.setattr(bench, "_run_cell_subprocess", lambda **kw: {"status": "fit"})
    bench.main(["--prepared-dir", str(prep), "--stage", "fold", "--models", "af3", "--arms", "control_bf16", "--seeds", "0", "--device", "cpu", "--out", str(out_dir)])
    merged = json.loads((out_dir / "ceilings.json").read_text())
    assert "prior:key:seed-1" in merged and "af3:control_bf16:seed-0" in merged

    # 5) _score_and_aggregate isolates per-cell scoring errors.
    from tools.official_baseline import score_baseline

    fake_usalign = tmp_path / "USalign"
    fake_usalign.write_text("#!/bin/sh\n")
    score_root = tmp_path / "score_out"
    for cname, tok in (("2k_a", 20), ("4k_b", 40)):
        cdir = score_root / "af3" / "control_bf16" / cname / "seed-1"
        sroot = cdir / "structures"
        sroot.mkdir(parents=True)
        (cdir / "record.json").write_text(json.dumps({"status": "fit", "tokens": tok, "structures": {"structure_root": str(sroot), "top_sample": 0}}))
        (cdir / "status.json").write_text(json.dumps({"status": "fit"}))
    discovered = bench.discover_cases(prepared_dir=prep)

    def _flaky_tm(sroot, *_a, **_kw):
        if "2k_a" in str(sroot):
            raise SystemExit("bad usalign on 2k_a")
        return ({"tm_score": 0.9, "rmsd": 1.1, "lddt": 0.85, "lddt_matched_residues": 20, "lddt_reference_residues": 20, "sample": 0}, [])

    monkeypatch.setattr(score_baseline, "_score_tm_lddt", _flaky_tm)
    monkeypatch.setattr(score_baseline, "_score_geometry_for_seed", lambda *_a, **_kw: {"geometry_status": "ok"})
    payload = bench._score_and_aggregate(out_dir=score_root, models=["af3"], arms=["control_bf16"], cases=discovered, seeds=[1], usalign_bin=str(fake_usalign), monlib_dir=None)
    assert len(payload["rows"]) == 2
    by_case = {r["case"]: r for r in payload["rows"]}
    assert "bad usalign on 2k_a" in by_case["2k_a"]["tm_lddt_error"] and by_case["4k_b"]["tm_score"] == 0.9


def test_resfold_bench_openfold3_bf16_control_and_cpu_rng_metadata(tmp_path):
    out_dir = tmp_path / "bench_of3_bf16"
    rc = bench.main([
        "--synthetic",
        "--tokens", "24",
        "--models", "openfold3",
        "--arms", "control_bf16,resfold_mxfp8_head_mixed",
        "--stage", "all",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "1",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--seeds", "5",
        "--out", str(out_dir),
    ])
    assert rc == 0
    doc = json.loads((out_dir / "summary" / "benchmark_summary.json").read_text(encoding="utf-8"))
    assert {(r["arm"], r["status"]) for r in doc["rows"]} == {
        ("control_bf16", "fit"),
        ("resfold_mxfp8_head_mixed", "fit"),
    }
    for arm_name in ("control_bf16", "resfold_mxfp8_head_mixed"):
        cell = out_dir / "openfold3" / arm_name / "n24" / "seed-5"
        rec = json.loads((cell / "record.json").read_text(encoding="utf-8"))
        st = json.loads((cell / "status.json").read_text(encoding="utf-8"))
        assert rec["rng_device"] == "cpu"
        assert rec["config_signature"]["rng_device"] == "cpu"
        assert st["config_signature"]["rng_device"] == "cpu"


def test_cpu_seeded_rng_draws_deterministic_across_all_models(monkeypatch):
    from src.models.af3 import diffusion as af3_dm
    from src.models.af3 import model as af3_model
    from src.models.boltz2 import diffusion as boltz2_dm
    from src.models.openfold3 import trunk as of3_trunk

    cpu_dev = torch.device("cpu")
    got_af3 = af3_dm._randn((3, 4), bench._cpu_generator(11), cpu_dev)
    want_af3 = torch.randn((3, 4), generator=torch.Generator(device="cpu").manual_seed(11))
    assert torch.equal(got_af3, want_af3)

    g1 = af3_model.gumbel_noise((2, 4), generator=bench._cpu_generator(13), device=cpu_dev)
    g2 = af3_model.gumbel_noise((2, 4), generator=bench._cpu_generator(13), device=cpu_dev)
    assert g1.isfinite().all() and torch.equal(g1, g2)

    d1 = boltz2_dm.SamplerDraws(generator=bench._cpu_generator(17)).randn((2, 3), cpu_dev)
    d2 = boltz2_dm.SamplerDraws(generator=bench._cpu_generator(17)).randn((2, 3), cpu_dev)
    assert torch.equal(d1, d2)

    seen: list[tuple[torch.device | None, torch.device | None, torch.device]] = []

    class _MovedTensor:
        def to(self, dst):
            seen[-1] = (seen[-1][0], seen[-1][1], dst)
            return self

    def _spy_randn(shape, *, generator=None, device=None):
        del shape
        seen.append((generator.device if generator is not None else None, device, cpu_dev))
        return _MovedTensor()

    monkeypatch.setattr(boltz2_dm.torch, "randn", _spy_randn)
    boltz2_dm.SamplerDraws(generator=bench._cpu_generator(17)).randn((2, 3), torch.device("cuda", 0))
    assert seen == [(cpu_dev, cpu_dev, torch.device("cuda", 0))]

    msa_mask = torch.tensor([[1, 0], [1, 1], [0, 0], [1, 0]])
    rows1 = of3_trunk.msa_rows(msa_mask, 2, of3_trunk.Draws(generator=bench._cpu_generator(19)))
    rows2 = of3_trunk.msa_rows(msa_mask, 2, of3_trunk.Draws(generator=bench._cpu_generator(19)))
    assert torch.equal(rows1, rows2) and rows1.device == msa_mask.device


def test_write_predicted_structures_nucleic_and_nonpolymer_metadata(tmp_path):
    """Preserve RNA/DNA/protein residue IDs via fold_input or tensor fallback, and mark UNK as HETATM."""

    def _read_cols(cif_path: Path):
        cols, rows = score_structures.atom_site(score_structures.read_text(cif_path))
        return (
            [r[cols.index("group_PDB")] for r in rows],
            [r[cols.index("label_comp_id")] for r in rows],
            [r[cols.index("label_asym_id")] for r in rows],
        )

    # 1. Mixed protein + rna + dna fold_input.json expansion.
    mixed_input = tmp_path / "fold_input_mixed.json"
    mixed_input.write_text(
        json.dumps({
            "dialect": "alphafold3",
            "version": 4,
            "modelSeeds": [1],
            "sequences": [
                {"protein": {"id": "A", "sequence": "AC"}},
                {"rna": {"id": "B", "sequence": "AGCU"}},
                {"dna": {"id": "C", "sequence": "AGCT"}},
            ],
        }),
        encoding="utf-8",
    )
    n_mix = 10
    mix_mask = torch.zeros((n_mix, 24), dtype=torch.bool)
    mix_mask[:, 0] = True
    mix_chars = torch.zeros((n_mix, 24, 4), dtype=torch.int64)
    mix_chars[:, 0, 0] = ord("C") - 32
    mix_elem = torch.zeros((n_mix, 24), dtype=torch.int64)
    mix_elem[:, 0] = 6
    mix_batch = {
        "pred_dense_atom_mask": mix_mask,
        "ref_atom_name_chars": mix_chars,
        "ref_element": mix_elem,
        "asym_id": torch.tensor([1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.int64),
        "entity_id": torch.tensor([1, 1, 2, 2, 2, 2, 3, 3, 3, 3], dtype=torch.int64),
        "residue_index": torch.tensor([1, 2, 1, 2, 3, 4, 1, 2, 3, 4], dtype=torch.int64),
        "aatype": torch.zeros(n_mix, dtype=torch.int64),
    }
    mix_out = {"diffusion_samples": {"atom_positions": torch.zeros((1, n_mix, 24, 3), dtype=torch.float32)}}
    mix_info = bench.write_predicted_structures(
        model_name="af3",
        case_name="mixed_input",
        seed=1,
        batch=mix_batch,
        out=mix_out,
        structures_dir=tmp_path / "structures_mixed",
        fold_input_path=mixed_input,
    )
    mix_groups, mix_comps, mix_asyms = _read_cols(Path(mix_info["sample_cifs"][0]))
    assert mix_comps == ["ALA", "CYS", "A", "G", "C", "U", "DA", "DG", "DC", "DT"]
    assert mix_asyms == ["A", "A", "B", "B", "B", "B", "C", "C", "C", "C"]
    assert all(g == "ATOM" for g in mix_groups)

    # 2. AF3 tensor fallback without fold_input.json.
    af3_aa = [0, 22, 23, 24, 25, 26, 27, 28, 29, 20]
    af3_n = len(af3_aa)
    af3_mask = torch.zeros((af3_n, 24), dtype=torch.bool)
    af3_mask[:, 0] = True
    af3_chars = torch.zeros((af3_n, 24, 4), dtype=torch.int64)
    af3_chars[:, 0, 0] = ord("C") - 32
    af3_elem = torch.zeros((af3_n, 24), dtype=torch.int64)
    af3_elem[:, 0] = 6
    af3_batch = {
        "pred_dense_atom_mask": af3_mask,
        "ref_atom_name_chars": af3_chars,
        "ref_element": af3_elem,
        "asym_id": torch.ones(af3_n, dtype=torch.int64),
        "entity_id": torch.ones(af3_n, dtype=torch.int64),
        "residue_index": torch.arange(1, af3_n + 1, dtype=torch.int64),
        "aatype": torch.tensor(af3_aa, dtype=torch.int64),
    }
    af3_out = {"diffusion_samples": {"atom_positions": torch.zeros((1, af3_n, 24, 3), dtype=torch.float32)}}
    af3_info = bench.write_predicted_structures(
        model_name="af3",
        case_name="af3_fallback",
        seed=1,
        batch=af3_batch,
        out=af3_out,
        structures_dir=tmp_path / "structures_af3",
    )
    af3_groups, af3_comps, _ = _read_cols(Path(af3_info["sample_cifs"][0]))
    assert af3_comps == ["ALA", "A", "G", "C", "U", "DA", "DG", "DC", "DT", "UNK"]
    assert af3_groups == ["ATOM"] * 9 + ["HETATM"]

    # 3. OpenFold3 tensor fallback without fold_input.json.
    of3_idx = [0, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 20]
    of3_n = len(of3_idx)
    of3_chars = torch.zeros((of3_n, 4, 64), dtype=torch.float32)
    of3_chars[:, 0, ord("C") - 32] = 1.0
    of3_elem = torch.zeros((of3_n, 119), dtype=torch.float32)
    of3_elem[:, 5] = 1.0
    of3_restype = torch.zeros((of3_n, 32), dtype=torch.float32)
    for row_i, r_idx in enumerate(of3_idx):
        of3_restype[row_i, r_idx] = 1.0
    of3_batch = {
        "atom_mask": torch.ones(of3_n, dtype=torch.bool),
        "atom_to_token_index": torch.arange(of3_n, dtype=torch.int64),
        "ref_atom_name_chars": of3_chars,
        "ref_element": of3_elem,
        "asym_id": torch.ones(of3_n, dtype=torch.int64),
        "entity_id": torch.ones(of3_n, dtype=torch.int64),
        "residue_index": torch.arange(1, of3_n + 1, dtype=torch.int64),
        "restype": of3_restype,
        "token_mask": torch.ones(of3_n, dtype=torch.bool),
    }
    of3_out = {"atom_positions_predicted": torch.zeros((1, of3_n, 3), dtype=torch.float32)}
    of3_info = bench.write_predicted_structures(
        model_name="openfold3",
        case_name="of3_fallback",
        seed=1,
        batch=of3_batch,
        out=of3_out,
        structures_dir=tmp_path / "structures_of3",
    )
    of3_groups, of3_comps, _ = _read_cols(Path(of3_info["sample_cifs"][0]))
    assert of3_comps == ["ALA", "A", "G", "C", "U", "N", "DA", "DG", "DC", "DT", "DN", "UNK"]
    assert of3_groups == ["ATOM"] * 11 + ["HETATM"]


def _write_minimal_ca_cif(path: Path, offset_z: float = 0.0) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        "data_test",
        "#",
        "loop_",
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_alt_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_entity_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.occupancy",
        "_atom_site.B_iso_or_equiv",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_comp_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    for i, comp in enumerate(("ALA", "GLY", "VAL", "LEU"), start=1):
        x = i * 3.8
        y = (i % 2) * 1.5
        z = offset_z + i * 0.2
        lines.append(
            f"ATOM {i} C CA . {comp} A 1 {i} ? {x:.3f} {y:.3f} {z:.3f} 1.00 90.00 {i} {comp} A 1"
        )
    lines.append("#")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _make_score_fixture_tree(root: Path, ref_cif: Path) -> list[bench.CaseSpec]:
    case = bench.CaseSpec(
        name="2k_test",
        pdb_id="TEST",
        tokens=4,
        case_dir=None,
        fold_input=None,
        reference_cif=ref_cif,
        af3_batch=None,
        boltz2_batch=None,
        openfold3_batch=None,
    )
    arms = ("control_bf16", "resfold_int4_u2_only")
    for arm in arms:
        for seed in (1, 2):
            cdir = root / "af3" / arm / case.name / f"seed-{seed}"
            sroot = cdir / "structures" / case.name
            sroot.mkdir(parents=True, exist_ok=True)
            (sroot / f"{case.name}_ranking_scores.csv").write_text(
                f"seed,sample,ranking_score\n{seed},0,0.95\n",
                encoding="utf-8",
            )
            offset = 0.0 if arm == "control_bf16" else 0.1 * seed
            cif_path = sroot / f"seed-{seed}_sample-0" / f"{case.name}_seed-{seed}_sample-0_model.cif"
            _write_minimal_ca_cif(cif_path, offset_z=offset)
            (cdir / "record.json").write_text(
                json.dumps({
                    "status": "fit",
                    "model": "af3",
                    "arm": arm,
                    "backend": "torch",
                    "case": case.name,
                    "pdb_id": case.pdb_id,
                    "tokens": 4,
                    "seed": seed,
                    "gpu_name": "Test GPU",
                    "timing": {"cold_s": 10.0, "warm_median_s": None, "warm_spread_pct": None},
                    "phase_seconds": {"trunk": 6.0, "diffusion": 3.0, "heads": 1.0},
                    "memory": {"peak_allocated_gib": 1.0, "peak_reserved_gib": 1.2},
                    "phase_memory": {},
                    "workload": {"recycles": 1, "steps": 2, "samples": 1, "warmup": 0, "repeats": 1},
                    "structures": {"structure_root": str(sroot), "top_sample": 0},
                }),
                encoding="utf-8",
            )
            (cdir / "status.json").write_text(json.dumps({"status": "fit"}), encoding="utf-8")
    return [case]


def test_parallel_scoring_matches_serial_and_enforces_cache_rules(tmp_path):
    from benchmarks.run import score_cells

    ref_cif = tmp_path / "ref.cif"
    _write_minimal_ca_cif(ref_cif, offset_z=0.0)
    call_log = tmp_path / "usalign_calls.log"
    fail_marker = tmp_path / "fail_seed2.flag"

    fake_usalign = tmp_path / "fake_usalign.sh"
    fake_usalign.write_text(
        "#!/bin/sh\n"
        f'printf "%s\\n" "$1" >> "{call_log}"\n'
        f'if [ -f "{fail_marker}" ]; then\n'
        '  case "$1" in *resfold_int4_u2_only*seed-2*) echo "simulated crash" >&2; exit 2 ;; esac\n'
        "fi\n"
        'case "$1" in\n'
        '  *control_bf16*seed-1*) sleep 0.20; tm="0.91000"; rmsd="0.4100" ;;\n'
        '  *control_bf16*seed-2*) sleep 0.12; tm="0.92000"; rmsd="0.3900" ;;\n'
        '  *resfold_int4_u2_only*seed-1*) sleep 0.05; tm="0.90500"; rmsd="0.4500" ;;\n'
        '  *) tm="0.91500"; rmsd="0.4200" ;;\n'
        "esac\n"
        'printf "#PDBchain1\\tPDBchain2\\tTM1\\tTM2\\tRMSD\\tID1\\tID2\\tIDali\\tL1\\tL2\\tLali\\n"\n'
        'printf "%s:A\\t%s:A\\t%s\\t%s\\t%s\\t1.000\\t1.000\\t1.000\\t4\\t4\\t4\\n" "$1" "$2" "$tm" "$tm" "$rmsd"\n',
        encoding="utf-8",
    )
    fake_usalign.chmod(0o755)

    out_seq = tmp_path / "out_seq"
    out_par = tmp_path / "out_par"
    cases_seq = _make_score_fixture_tree(out_seq, ref_cif)
    cases_par = _make_score_fixture_tree(out_par, ref_cif)
    arms = ["control_bf16", "resfold_int4_u2_only"]

    payload_seq = bench._score_and_aggregate(
        out_dir=out_seq,
        models=["af3"],
        arms=arms,
        cases=cases_seq,
        seeds=[1, 2],
        usalign_bin=str(fake_usalign),
        monlib_dir=None,
        score_workers=1,
        use_score_cache=False,
    )
    assert len(call_log.read_text(encoding="utf-8").splitlines()) == 4

    call_log.unlink()
    payload_par = bench._score_and_aggregate(
        out_dir=out_par,
        models=["af3"],
        arms=arms,
        cases=cases_par,
        seeds=[1, 2],
        usalign_bin=str(fake_usalign),
        monlib_dir=None,
        score_workers=4,
        use_score_cache=True,
    )
    assert len(call_log.read_text(encoding="utf-8").splitlines()) == 4

    # 1) Exact canonical order and identical scored + paired values between workers=1 and workers=4.
    def _strip_root(rows: list[dict]) -> list[dict]:
        return [{k: v for k, v in r.items() if k != "record_path"} for r in rows]

    assert _strip_root(payload_par["rows"]) == _strip_root(payload_seq["rows"])
    assert [(r["arm"], r["seed"], r["tm_score"]) for r in payload_par["rows"]] == [
        ("control_bf16", 1, 0.91),
        ("control_bf16", 2, 0.92),
        ("resfold_int4_u2_only", 1, 0.905),
        ("resfold_int4_u2_only", 2, 0.915),
    ]
    csv_seq = (out_seq / "summary" / "benchmark_summary.csv").read_text(encoding="utf-8").replace(str(out_seq), "<ROOT>")
    csv_par = (out_par / "summary" / "benchmark_summary.csv").read_text(encoding="utf-8").replace(str(out_par), "<ROOT>")
    assert csv_par == csv_seq

    # 2) Cache hit: second run with unchanged inputs invokes USalign 0 times and keeps CSV byte-identical.
    call_log.write_text("", encoding="utf-8")
    csv_before = (out_par / "summary" / "benchmark_summary.csv").read_bytes()
    bench._score_and_aggregate(
        out_dir=out_par,
        models=["af3"],
        arms=arms,
        cases=cases_par,
        seeds=[1, 2],
        usalign_bin=str(fake_usalign),
        monlib_dir=None,
        score_workers=4,
        use_score_cache=True,
    )
    assert call_log.read_text(encoding="utf-8").splitlines() == []
    assert (out_par / "summary" / "benchmark_summary.csv").read_bytes() == csv_before

    # 3) Modifying one cell's CIF invalidates only that cell's cache.
    mutated_cif = (
        out_par / "af3" / "resfold_int4_u2_only" / "2k_test" / "seed-1"
        / "structures" / "2k_test" / "seed-1_sample-0" / "2k_test_seed-1_sample-0_model.cif"
    )
    _write_minimal_ca_cif(mutated_cif, offset_z=0.33)
    mutated_cif.write_text(mutated_cif.read_text(encoding="utf-8") + "# touched\n", encoding="utf-8")
    call_log.write_text("", encoding="utf-8")
    bench._score_and_aggregate(
        out_dir=out_par,
        models=["af3"],
        arms=arms,
        cases=cases_par,
        seeds=[1, 2],
        usalign_bin=str(fake_usalign),
        monlib_dir=None,
        score_workers=4,
        use_score_cache=True,
    )
    rescored_calls = call_log.read_text(encoding="utf-8").splitlines()
    assert len(rescored_calls) == 1 and "resfold_int4_u2_only" in rescored_calls[0] and "seed-1" in rescored_calls[0]

    # 4) Poisoned / boolean / errored / mismatched-monlib caches are rejected, never reused.
    c1_cache = out_par / "af3" / "control_bf16" / "2k_test" / "seed-1" / score_cells.SCORE_CACHE_FILENAME
    orig_doc = json.loads(c1_cache.read_text(encoding="utf-8"))
    for bad_acc in (
        {**orig_doc["acc_info"], "tm_score": True},
        {**orig_doc["acc_info"], "tm_lddt_error": "prior error"},
        {**orig_doc["acc_info"], "geometry_status": "error"},
    ):
        assert score_cells.is_cacheable_score_result(bad_acc, expect_tm_lddt=True, expect_geometry=False) is False
    c1_cache.write_text(json.dumps({**orig_doc, "acc_info": {**orig_doc["acc_info"], "tm_score": True}}))
    call_log.write_text("", encoding="utf-8")
    bench._score_and_aggregate(
        out_dir=out_par,
        models=["af3"],
        arms=arms,
        cases=cases_par,
        seeds=[1, 2],
        usalign_bin=str(fake_usalign),
        monlib_dir=None,
        score_workers=2,
        use_score_cache=True,
    )
    assert len(call_log.read_text(encoding="utf-8").splitlines()) == 1

    # Passing a monlib_dir invalidates caches built with monlib_dir=None.
    fake_monlib = tmp_path / "monlib"
    fake_monlib.mkdir()
    assert (
        score_cells.load_valid_score_cache(
            c1_cache,
            orig_doc["identity"],
            expect_tm_lddt=True,
            expect_geometry=True,
        )
        is None
    )

    # 5) use_score_cache=False (--no-score-cache) forces full recomputation of all 4 cells.
    call_log.write_text("", encoding="utf-8")
    bench._score_and_aggregate(
        out_dir=out_par,
        models=["af3"],
        arms=arms,
        cases=cases_par,
        seeds=[1, 2],
        usalign_bin=str(fake_usalign),
        monlib_dir=None,
        score_workers=4,
        use_score_cache=False,
    )
    assert len(call_log.read_text(encoding="utf-8").splitlines()) == 4

    # 6) Partial failure under parallel workers records the error honestly without writing bad cache or dropping rows.
    out_fail = tmp_path / "out_fail"
    cases_fail = _make_score_fixture_tree(out_fail, ref_cif)
    fail_marker.write_text("1", encoding="utf-8")
    payload_fail = bench._score_and_aggregate(
        out_dir=out_fail,
        models=["af3"],
        arms=arms,
        cases=cases_fail,
        seeds=[1, 2],
        usalign_bin=str(fake_usalign),
        monlib_dir=None,
        score_workers=4,
        use_score_cache=True,
    )
    assert len(payload_fail["rows"]) == 4
    by_key = {(r["arm"], r["seed"]): r for r in payload_fail["rows"]}
    assert "tm_lddt_error" in by_key[("resfold_int4_u2_only", 2)]
    assert by_key[("resfold_int4_u2_only", 2)]["tm_score"] is None
    assert not (
        out_fail / "af3" / "resfold_int4_u2_only" / "2k_test" / "seed-2" / score_cells.SCORE_CACHE_FILENAME
    ).exists()
    assert by_key[("control_bf16", 1)]["tm_score"] == 0.91
    assert (
        out_fail / "af3" / "control_bf16" / "2k_test" / "seed-1" / score_cells.SCORE_CACHE_FILENAME
    ).is_file()

    # 7) CLI rejects --score-workers < 1.
    with pytest.raises(SystemExit):
        bench.main([
            "--synthetic", "--tokens", "16", "--models", "af3", "--arms", "control_bf16",
            "--score-workers", "0", "--dry-run", "--out", str(tmp_path / "bad_workers"),
        ])
