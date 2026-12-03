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
        "--arms", "control_bf16,resfold_mxfp8_tiered",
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


def test_resfold_bench_end_to_end_isolated_subprocess_and_resume(tmp_path):
    out_dir = tmp_path / "bench_af3"
    rc = bench.main([
        "--synthetic",
        "--tokens", "16,24,32",
        "--models", "af3",
        "--arms", "control_bf16,resfold_mxfp8_tiered",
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
    assert doc["ceilings"]["af3:resfold_mxfp8_tiered:seed-7"]["largest_fit_tokens"] == 32
    tiered_rows = [r for r in doc["rows"] if r["arm"] == "resfold_mxfp8_tiered"]
    assert all(r["status"] == "fit" for r in tiered_rows)
    assert all(r["warm_median_s"] is not None and r["cold_s"] is not None for r in tiered_rows)
    assert all(r["speedup_vs_control"] is not None and r["coord_rmsd_vs_control"] is not None for r in tiered_rows)

    sample_cell = out_dir / "af3" / "resfold_mxfp8_tiered" / "n16" / "seed-7"
    rec = json.loads((sample_cell / "record.json").read_text(encoding="utf-8"))
    assert rec["memory_plan"]["pair_hi_on_host"] is False
    assert (sample_cell / "structures" / "n16" / "n16_ranking_scores.csv").is_file()
    assert (sample_cell / "structures" / "n16" / "seed-7_sample-0" / "n16_seed-7_sample-0_model.cif").is_file()

    # Resuming with identical configuration skips cleanly.
    rc2 = bench.main([
        "--synthetic",
        "--tokens", "16,24,32",
        "--models", "af3",
        "--arms", "control_bf16,resfold_mxfp8_tiered",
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
            "--arms", "resfold_mxfp8_tiered",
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
        "--arms", "resfold_mxfp8_tiered",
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
