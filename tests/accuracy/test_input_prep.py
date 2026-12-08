"""CPU tests for the real-protein input preparation pipeline."""

from __future__ import annotations

import io
import json
import ssl
import subprocess
import urllib.error
import urllib.request
from pathlib import Path

from benchmarks.inputs import crop_input, fetch_pdb_assembly
from tests.conftest import REPO
from tools.port_accuracy import convert


def _sample_entry(*, seq: str = "ACDEFGHIKLMNPQRSTVWY", nonpolymer=None, branched=None, poly_type="Protein"):
    return {
        "rcsb_id": "9XYZ",
        "rcsb_accession_info": {"initial_release_date": "2024-05-01T00:00:00Z"},
        "exptl": [{"method": "ELECTRON MICROSCOPY"}],
        "rcsb_entry_info": {
            "resolution_combined": [2.4],
            "deposited_modeled_polymer_monomer_count": 38,
            "deposited_polymer_monomer_count": 40,
        },
        "struct": {"title": "Synthetic test complex"},
        "assemblies": [
            {
                "pdbx_struct_assembly": {"id": "1"},
                "pdbx_struct_assembly_gen": [
                    {"asym_id_list": ["A"], "oper_expression": "(1-2)", "ordinal": 1}
                ],
            }
        ],
        "polymer_entities": [
            {
                "rcsb_polymer_entity": {"pdbx_description": "Capsid protein"},
                "rcsb_polymer_entity_container_identifiers": {"entity_id": "1", "asym_ids": ["A"]},
                "entity_poly": {
                    "type": "polypeptide(L)" if poly_type == "Protein" else "polyribonucleotide",
                    "rcsb_entity_polymer_type": poly_type,
                    "pdbx_seq_one_letter_code": seq,
                    "pdbx_seq_one_letter_code_can": seq,
                },
            }
        ],
        "nonpolymer_entities": nonpolymer or [],
        "branched_entities": branched or [],
    }


def test_chain_id_and_oper_expression():
    assert fetch_pdb_assembly.chain_id(1) == "A"
    assert fetch_pdb_assembly.chain_id(26) == "Z"
    assert fetch_pdb_assembly.chain_id(27) == "AA"
    assert fetch_pdb_assembly.chain_id(60) == "HB"
    assert fetch_pdb_assembly.expand_oper_expression("1") == [("1",)]
    assert fetch_pdb_assembly.expand_oper_expression("1,3") == [("1",), ("3",)]
    assert fetch_pdb_assembly.expand_oper_expression("(1-3)") == [("1",), ("2",), ("3",)]
    assert fetch_pdb_assembly.expand_oper_expression("(1-2)(3-4)") == [
        ("1", "3"),
        ("1", "4"),
        ("2", "3"),
        ("2", "4"),
    ]


def test_build_protein_assembly_fold_input_valid_and_rejections():
    doc, meta = fetch_pdb_assembly.build_protein_assembly_fold_input(_sample_entry(), min_tokens=40, seeds=(1,))
    assert doc["dialect"] == "alphafold3"
    assert doc["version"] == 4
    assert doc["sequences"] == [
        {"protein": {"id": ["A", "B"], "sequence": "ACDEFGHIKLMNPQRSTVWY", "description": "9XYZ entity 1: Capsid protein"}}
    ]
    assert meta["total_tokens"] == 40
    assert meta["n_chains"] == 2

    for kwargs in (
        {"nonpolymer": [{"rcsb_nonpolymer_entity_container_identifiers": {"entity_id": "2", "nonpolymer_comp_id": "ATP"}}]},
        {"branched": [{"rcsb_branched_entity_container_identifiers": {"entity_id": "3"}}]},
        {"poly_type": "RNA"},
        {"seq": "ACDE(SEP)GHIK"},
        {"seq": "ACDEXGHIK"},
    ):
        try:
            fetch_pdb_assembly.build_protein_assembly_fold_input(_sample_entry(**kwargs), min_tokens=5)
        except ValueError:
            pass
        else:
            raise AssertionError(f"expected ValueError for {kwargs}")

    try:
        fetch_pdb_assembly.build_protein_assembly_fold_input(_sample_entry(), min_tokens=100)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError when assembly has fewer tokens than min_tokens")


def test_fetch_pdb_assembly_idempotent(tmp_path, monkeypatch):
    entry = _sample_entry()
    calls = {"entry": 0, "cif": 0}

    def fake_entry(pdb_id):
        calls["entry"] += 1
        return entry

    def fake_cif(pdb_id):
        calls["cif"] += 1
        return b"data_9XYZ\n#\n"

    monkeypatch.setattr(fetch_pdb_assembly, "_fetch_entry", fake_entry)
    monkeypatch.setattr(fetch_pdb_assembly, "_fetch_assembly_cif", fake_cif)

    out_dir = tmp_path / "source" / "9xyz"
    assert fetch_pdb_assembly.main(["--pdb-id", "9XYZ", "--out", str(out_dir), "--min-tokens", "40"]) == 0
    assert (out_dir / "raw" / "9xyz.json").is_file()
    assert (out_dir / "9xyz-assembly1.cif").is_file()
    assert (out_dir / "source_meta.json").is_file()
    assert calls == {"entry": 1, "cif": 1}

    # Second run verifies cached files without issuing any HTTP request.
    assert fetch_pdb_assembly.main(["--pdb-id", "9XYZ", "--out", str(out_dir), "--min-tokens", "40"]) == 0
    assert calls == {"entry": 1, "cif": 1}

    # Smaller --min-tokens still reuses the verified cached assembly offline.
    assert fetch_pdb_assembly.main(["--pdb-id", "9XYZ", "--out", str(out_dir), "--min-tokens", "20"]) == 0
    assert calls == {"entry": 1, "cif": 1}


def test_crop_a3m_drops_gap_only_rows_and_deduplicates():
    msa = (
        ">query\nACDEFGHIKL\n"
        ">hit_gap_in_prefix\n-----GHIKL\n"
        ">hit_dup1\nACDEF-----gggg\n"
        ">hit_dup2\nACDEF-----aaaa\n"
        ">hit_unique\nACDEW-----tt\n"
    )
    cut = crop_input.cut_a3m(msa, 5, "ACDEF")
    _, recs = crop_input.a3m_records(cut)
    assert recs == [[">query", "ACDEF"], [">hit_unique", "ACDEW"]]


def test_crop_convert_manifest_and_summary(tmp_path):
    seq = "ACDEFGHIKL"
    msa = ">query\nACDEFGHIKL\n>hit_1\nACDEFGHIK-\n>hit_2\n-----GHIKL\n"
    fold_doc = {
        "name": "testprot",
        "modelSeeds": [1],
        "sequences": [
            {
                "protein": {
                    "id": ["A", "B"],
                    "sequence": seq,
                    "unpairedMsa": msa,
                    "pairedMsa": "",
                    "templates": [],
                }
            }
        ],
        "dialect": "alphafold3",
        "version": 4,
    }
    cropped = crop_input.crop(fold_doc, 15)
    assert len(cropped["sequences"]) == 2
    assert cropped["sequences"][0]["protein"]["id"] == "A"
    assert cropped["sequences"][0]["protein"]["sequence"] == seq
    assert cropped["sequences"][1]["protein"]["id"] == "B"
    assert cropped["sequences"][1]["protein"]["sequence"] == "ACDEF"

    case_dir = tmp_path / "n15"
    case_dir.mkdir(parents=True)
    fold_path = case_dir / "testprot_n15.json"
    fold_path.write_text(json.dumps(cropped) + "\n")

    # Convert for both boltz2 and openfold3-p2 without bench_v2_targets.csv.
    b2_dir = case_dir / "boltz2"
    of3_dir = case_dir / "openfold3"
    b2_rec = convert.convert_one(fold_path, "boltz2", b2_dir, targets_csv=None)
    of3_rec = convert.convert_one(fold_path, "openfold3-p2", of3_dir, targets_csv=None)
    assert b2_rec["tokens"] == 15 and b2_rec["chains"] == 2
    assert of3_rec["tokens"] == 15 and of3_rec["chains"] == 2
    assert convert.check_record(b2_dir)["input_sha256"] == b2_rec["input_sha256"]
    assert convert.check_record(of3_dir)["input_sha256"] == of3_rec["input_sha256"]

    # Ligand input still refuses without a targets CSV.
    lig_path = tmp_path / "lig.json"
    lig_path.write_text(
        json.dumps(
            {
                "name": "lig",
                "modelSeeds": [1],
                "sequences": [{"ligand": {"id": "L", "ccdCodes": ["ATP"]}}],
                "dialect": "alphafold3",
                "version": 4,
            }
        )
    )
    try:
        convert.convert_one(lig_path, "boltz2", tmp_path / "lig_b2", targets_csv=None)
    except ValueError:
        pass
    else:
        raise AssertionError("expected ValueError for ligand input without targets CSV")

    # Manifest accepts 3-model outputs and detects token mismatch.
    af3_desc = case_dir / "af3_batch.txt"
    af3_desc.write_text("num_tokens 15\nseq_len 15\nfile_sha256 aaa\nfeatures_sha256 bbb\n")
    b2_json = b2_dir / "batch.json"
    b2_json.write_text(json.dumps({"tokens": 15, "chains": 2, "npz_sha256": "ccc"}))
    of3_status = of3_dir / "status.json"
    of3_status.write_text(json.dumps({"status": "oom", "exit_code": 137, "tokens": 15}))

    rc = crop_input.main(
        [
            "manifest",
            "--folder",
            str(case_dir),
            "--fold-input",
            str(fold_path),
            "--af3-describe",
            str(af3_desc),
            "--boltz2-batch-json",
            str(b2_json),
            "--openfold3-status",
            str(of3_status),
            "--crop",
            "15",
        ]
    )
    assert rc == 0
    manifest_doc = json.loads((case_dir / "manifest.json").read_text())
    assert manifest_doc["af3"]["status"] == "ok" and manifest_doc["boltz2"]["tokens"] == 15
    assert manifest_doc["openfold3"]["status"] == "oom"

    bad_b2_json = case_dir / "bad_b2.json"
    bad_b2_json.write_text(json.dumps({"tokens": 14, "chains": 2, "npz_sha256": "ddd"}))
    assert (
        crop_input.main(
            [
                "manifest",
                "--folder",
                str(case_dir),
                "--fold-input",
                str(fold_path),
                "--af3-describe",
                str(af3_desc),
                "--boltz2-batch-json",
                str(bad_b2_json),
                "--crop",
                "15",
            ]
        )
        == 3
    )

    summary_path = tmp_path / "manifest.json"
    assert (
        crop_input.main(
            ["summary", "--root", str(tmp_path), "--lengths", "15", "--out", str(summary_path)]
        )
        == 0
    )
    summary_doc = json.loads(summary_path.read_text())
    assert summary_doc["lengths"] == [15]
    assert summary_doc["cases"][0]["models"]["openfold3"]["status"] == "oom"


def test_prepare_inputs_dry_run_pdb_and_multi_model(tmp_path):
    script = Path(REPO) / "benchmarks" / "inputs" / "prepare_inputs.sh"
    out = tmp_path / "protein_data"
    res = subprocess.run(
        [
            "bash",
            str(script),
            "--pdb-id",
            "8TU1",
            "--crops",
            "2048,4096,8192,12288,16384,20480,24576,28672,32768",
            "--models",
            "af3,openfold3,boltz2",
            "--out",
            str(out),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = res.stdout.replace("\\,", ",")
    for expected in (
        "fetch_pdb_assembly.py",
        "colabfold_msa.py",
        "prep_target.py",
        "convert.py",
        "batch.py",
        "n2048",
        "n32768",
        "crop_input.py summary",
    ):
        assert expected in stdout, expected


def test_whole_pdb_manifest_and_summary(tmp_path):
    root = tmp_path / "whole_root"
    cases_info = [
        ("2k_30gd", "30GD", 2248, 6, 2, "2.9", "2026-05-13", True),
        ("4k_10fd", "10FD", 3802, 8, 4, "3.09", "2026-03-25", False),
    ]
    for case_dir, pdb_id, tokens, n_chains, n_entities, res, rel_date, of3_ok in cases_info:
        folder = root / case_dir
        folder.mkdir(parents=True)
        fold_path = folder / f"{pdb_id.lower()}.json"
        fold_path.write_text('{"dialect": "alphafold3", "version": 4}\n')
        (folder / "source_meta.json").write_text(
            json.dumps({
                "pdb_id": pdb_id,
                "title": f"{pdb_id} complex",
                "total_tokens": tokens,
                "n_chains": n_chains,
                "n_entities": n_entities,
                "resolution": float(res),
                "release_date": rel_date,
                "cif_file": f"{pdb_id.lower()}-assembly1.cif",
            }) + "\n"
        )
        af3_desc = folder / "af3_batch.txt"
        af3_desc.write_text(f"num_tokens {tokens}\nseq_len {tokens}\nfile_sha256 aaa\nfeatures_sha256 bbb\n")
        b2_dir = folder / "boltz2"
        b2_dir.mkdir()
        b2_json = b2_dir / "batch.json"
        b2_json.write_text(json.dumps({"tokens": tokens, "chains": n_chains, "npz_sha256": "ccc"}))
        (b2_dir / "batch.npz").write_bytes(b"npz")
        of3_dir = folder / "openfold3"
        of3_dir.mkdir()
        args = [
            "manifest",
            "--folder", str(folder),
            "--fold-input", str(fold_path),
            "--af3-describe", str(af3_desc),
            "--boltz2-batch-json", str(b2_json),
        ]
        if of3_ok:
            of3_json = of3_dir / "batch.json"
            of3_json.write_text(json.dumps({"tokens": tokens, "chains": n_chains, "npz_sha256": "ddd"}))
            (of3_dir / "batch.npz").write_bytes(b"of3npz")
            args.extend(["--openfold3-batch-json", str(of3_json)])
        else:
            of3_status = of3_dir / "status.json"
            of3_status.write_text(json.dumps({"status": "oom", "exit_code": 137, "tokens": None}))
            args.extend(["--openfold3-status", str(of3_status)])
        assert crop_input.main(args) == 0

    # Token mismatch against whole-assembly source_meta is rejected cleanly.
    bad_folder = root / "2k_30gd"
    bad_b2 = bad_folder / "boltz2" / "bad_batch.json"
    bad_b2.write_text(json.dumps({"tokens": 999, "chains": 6, "npz_sha256": "bad"}))
    assert (
        crop_input.main([
            "manifest",
            "--folder", str(bad_folder),
            "--fold-input", str(bad_folder / "30gd.json"),
            "--boltz2-batch-json", str(bad_b2),
        ])
        == 3
    )

    summary_path = root / "manifest.json"
    assert (
        crop_input.main(["summary", "--root", str(root), "--cases", "2k_30gd,4k_10fd", "--out", str(summary_path)])
        == 0
    )
    summary_doc = json.loads(summary_path.read_text())
    assert summary_doc["mode"] == "whole_pdb_assemblies"
    assert summary_doc["case_names"] == ["2k_30gd", "4k_10fd"]
    assert len(summary_doc["cases"]) == 2
    first, second = summary_doc["cases"]
    assert first["dir"] == "2k_30gd" and first["pdb_id"] == "30GD" and first["tokens"] == 2248
    assert first["cif_file"] == "2k_30gd/30gd-assembly1.cif"
    assert first["models"]["openfold3"]["path"] == "openfold3/batch.npz"
    assert second["dir"] == "4k_10fd" and second["pdb_id"] == "10FD" and second["tokens"] == 3802
    assert second["models"]["openfold3"]["status"] == "oom"


def test_prepare_inputs_dry_run_pdb_list(tmp_path):
    script = Path(REPO) / "benchmarks" / "inputs" / "prepare_inputs.sh"
    out = tmp_path / "whole_pdbs"
    res = subprocess.run(
        [
            "bash",
            str(script),
            "--pdb-list",
            "2k:30GD,4k:10FD,8k:8VB4",
            "--models",
            "af3,openfold3,boltz2",
            "--out",
            str(out),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = res.stdout.replace("\\,", ",")
    for expected in (
        "fetch_pdb_assembly.py --pdb-id 30GD --min-tokens 1000",
        "fetch_pdb_assembly.py --pdb-id 10FD --min-tokens 1000",
        "fetch_pdb_assembly.py --pdb-id 8VB4 --min-tokens 1000",
        "colabfold_msa.py",
        "fold_input.json",
        "prep_target.py",
        "convert.py",
        "batch.py",
        "2k_30gd",
        "4k_10fd",
        "8k_8vb4",
        "crop_input.py summary --root",
        "--cases 2k_30gd,4k_10fd,8k_8vb4",
    ):
        assert expected in stdout, expected


def test_urlopen_bytes_retries_transient_and_fails_fast_on_404(monkeypatch):
    class _FakeResp:
        def __init__(self, payload: bytes):
            self._payload = payload

        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

        def read(self) -> bytes:
            return self._payload

    calls = 0

    def flaky_open(req, timeout=None):
        nonlocal calls
        calls += 1
        if calls == 1:
            raise ssl.SSLEOFError("EOF occurred in violation of protocol")
        if calls == 2:
            raise urllib.error.URLError("temporary reset")
        return _FakeResp(b"ok-payload")

    monkeypatch.setattr(urllib.request, "urlopen", flaky_open)
    req = urllib.request.Request("https://example.org/test")
    assert fetch_pdb_assembly._urlopen_bytes(req, timeout=1.0, retries=5, backoff=0.0) == b"ok-payload"
    assert calls == 3

    calls_404 = 0

    def permanent_404(req, timeout=None):
        nonlocal calls_404
        calls_404 += 1
        raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, io.BytesIO(b""))

    monkeypatch.setattr(urllib.request, "urlopen", permanent_404)
    try:
        fetch_pdb_assembly._urlopen_bytes(req, timeout=1.0, retries=5, backoff=0.0)
    except urllib.error.HTTPError as exc:
        assert exc.code == 404
    else:
        raise AssertionError("expected HTTPError 404")
    assert calls_404 == 1


def test_lddt_spatial_empty_prep_crops_pdb_id_and_cuda_measurement(tmp_path, monkeypatch):
    import math
    import subprocess
    from pathlib import Path

    import numpy as np
    import pytest

    from benchmarks.accuracy import score_structures as sc
    from tools.official_baseline._common import CudaMeasurement

    repo = Path(__file__).resolve().parents[2]

    # 1) Spatial lDDT matches exact dense float64 formula across NaNs and >512-atom collapsed cells.
    rng = np.random.default_rng(7)
    n_rand = 120
    ref_rand = rng.normal(0.0, 20.0, size=(n_rand, 3))
    pred_rand = ref_rand + rng.normal(0.0, 1.2, size=(n_rand, 3))
    pred_rand[::17] = np.nan
    ref_rand[31] = np.nan

    # Collapsed cluster (>512 chunk size) combined with random points.
    ref_col = np.zeros((540, 3), dtype=np.float64)
    pred_col = rng.normal(0.0, 0.8, size=(540, 3))
    pred_col[100] = np.nan

    for ref_xyz, pred_xyz in ((ref_rand, pred_rand), (ref_col, pred_col)):
        n = len(ref_xyz)
        d_ref = np.linalg.norm(ref_xyz[:, None] - ref_xyz[None], axis=-1)
        d_pred = np.linalg.norm(pred_xyz[:, None] - pred_xyz[None], axis=-1)
        considered = (d_ref < sc.LDDT_RADIUS) & ~np.eye(n, dtype=bool)
        err = np.abs(d_pred - d_ref)[considered]
        total = int(considered.sum())
        want = float(np.mean([(err < t).sum() / total for t in sc.LDDT_THRESHOLDS]))

        pred = {("1", "A"): {str(i + 1): ("ALA", pred_xyz[i], "CA") for i in range(n) if np.isfinite(pred_xyz[i]).all()}}
        ref = {("1", "A"): {str(i + 1): ("ALA", ref_xyz[i], "CA") for i in range(n)}}
        got = sc.lddt(pred, ref, [(("1", "A"), ("1", "A"))], "number")
        assert got["pairs"] == total and got["residues"] == n
        assert math.isclose(got["lddt"], want, rel_tol=0.0, abs_tol=1e-15)

    # Empty pred/ref chain guard in score_structures.main (e.g., RNA-only target with 0 CA chains).
    import sys

    cif_pred = tmp_path / "pred.cif"
    cif_ref = tmp_path / "ref.cif"
    cif_pred.write_text("#\n", encoding="utf-8")
    cif_ref.write_text("#\n", encoding="utf-8")
    csv_path = tmp_path / "scores.csv"
    prog_folder = sc.PROGRAMS[0][1]
    prog_dir = tmp_path / prog_folder / "rna1"
    prog_dir.mkdir(parents=True)
    r_csv = prog_dir / "rna1_ranking_scores.csv"
    r_csv.write_text("seed,sample,ranking_score\n1,0,0.8\n", encoding="utf-8")
    monkeypatch.setattr(sc, "polymer_ca", lambda *_a: {})
    monkeypatch.setattr(
        sc,
        "usalign",
        lambda *_a: {
            "tm_ref": 0.5,
            "tm_pred": 0.5,
            "rmsd": 1.0,
            "aligned": 0,
            "len_ref": 0,
            "len_pred": 0,
            "chain_map": [],
            "options": "(default)",
        },
    )
    monkeypatch.setattr(sc, "read_targets", lambda _p: [("rna1", cif_ref)])
    monkeypatch.setattr(sc, "ranking_csv", lambda _d: r_csv)
    monkeypatch.setattr(sc, "model_cif", lambda *_a: cif_pred)
    monkeypatch.setattr(sys, "argv", ["score_structures", "--root", str(tmp_path), "--targets", str(tmp_path / "t.txt"), "--programs", prog_folder, "--csv", str(csv_path)])
    sc.main()
    assert csv_path.is_file() and ",nan," in csv_path.read_text(encoding="utf-8").lower()

    # 2) prepare_inputs.sh rejects injection, zero step, and missing step in --crops.
    prep_sh = repo / "benchmarks" / "inputs" / "prepare_inputs.sh"
    for bad in ("1:2:$(echo pwned)", "1:4:0", "2048:8192"):
        r = subprocess.run(
            ["bash", str(prep_sh), "--pdb-id", "9XYZ", "--crops", bad, "--dry-run", "--out", str(tmp_path / "prep_bad")],
            capture_output=True, text=True, check=False,
        )
        assert r.returncode != 0
    ok = subprocess.run(
        ["bash", str(prep_sh), "--pdb-id", "9XYZ", "--crops", "64:128:64", "--dry-run", "--out", str(tmp_path / "prep_ok")],
        capture_output=True, text=True, check=False,
    )
    assert ok.returncode == 0

    # 3) fetch_pdb_assembly rejects traversal --pdb-id and CudaMeasurement rejects warmup=False, repeats>1.
    with pytest.raises(ValueError, match="invalid --pdb-id"):
        fetch_pdb_assembly.main(["--pdb-id", "../bad", "--out", str(tmp_path / "fetch_out")])

    fake_torch = type("T", (), {"cuda": type("C", (), {"is_available": staticmethod(lambda: True)})()})()
    with pytest.raises(ValueError, match="warmup=True"):
        CudaMeasurement(warmup=False, repeats=2, torch_mod=fake_torch)


def test_build_protein_assembly_opt_in_nonpolymer_and_modified_canonicalization(tmp_path, monkeypatch):
    import pytest

    entry = _sample_entry(
        nonpolymer=[
            {"rcsb_nonpolymer_entity_container_identifiers": {"entity_id": "2", "nonpolymer_comp_id": "SO4"}},
            {"rcsb_nonpolymer_entity_container_identifiers": {"entity_id": "3", "nonpolymer_comp_id": "ZN"}},
        ]
    )
    entry["assemblies"][0]["pdbx_struct_assembly_gen"][0]["asym_id_list"] = ["A", "E"]

    with pytest.raises(ValueError, match="nonpolymer entities"):
        fetch_pdb_assembly.build_protein_assembly_fold_input(entry, min_tokens=5)

    doc, meta = fetch_pdb_assembly.build_protein_assembly_fold_input(
        entry, min_tokens=5, allow_drop_nonpolymer=True
    )
    assert doc["sequences"][0]["protein"]["id"] == ["A", "B"]
    assert meta["n_chains"] == 2
    assert meta["total_tokens"] == 40
    assert meta["dropped_nonpolymer_comps"] == ["SO4", "ZN"]
    assert meta["skipped_nonpolymer_asyms"] == ["E"]

    for bad_kwargs in (
        {"branched": [{"rcsb_branched_entity_container_identifiers": {"entity_id": "4"}}]},
        {"poly_type": "RNA"},
    ):
        with pytest.raises(ValueError):
            fetch_pdb_assembly.build_protein_assembly_fold_input(
                _sample_entry(**bad_kwargs), min_tokens=5, allow_drop_nonpolymer=True
            )

    mod_entry = _sample_entry(seq="ACDE(DHI)GHIK")
    mod_entry["polymer_entities"][0]["entity_poly"]["pdbx_seq_one_letter_code_can"] = "ACDEHGHIK"
    with pytest.raises(ValueError, match="modified residues"):
        fetch_pdb_assembly.build_protein_assembly_fold_input(mod_entry, min_tokens=5)

    mod_doc, mod_meta = fetch_pdb_assembly.build_protein_assembly_fold_input(
        mod_entry, min_tokens=5, canonicalize_modified=True
    )
    assert mod_doc["sequences"][0]["protein"]["sequence"] == "ACDEHGHIK"
    assert mod_meta["canonicalized_modified_residues"] == [{"entity_id": "1", "codes": ["DHI"]}]

    bad_can_entry = _sample_entry(seq="ACDE(UNK)GHIK")
    bad_can_entry["polymer_entities"][0]["entity_poly"]["pdbx_seq_one_letter_code_can"] = "ACDEXGHIK"
    with pytest.raises(ValueError, match="non-standard"):
        fetch_pdb_assembly.build_protein_assembly_fold_input(
            bad_can_entry, min_tokens=5, canonicalize_modified=True
        )

    # Cached relaxed fetch must be rejected (and re-validated strictly) when strict flags are requested.
    combined_entry = _sample_entry(
        seq="ACDE(DHI)GHIK",
        nonpolymer=[{"rcsb_nonpolymer_entity_container_identifiers": {"entity_id": "2", "nonpolymer_comp_id": "SO4"}}],
    )
    combined_entry["polymer_entities"][0]["entity_poly"]["pdbx_seq_one_letter_code_can"] = "ACDEHGHIK"
    combined_entry["assemblies"][0]["pdbx_struct_assembly_gen"][0]["asym_id_list"] = ["A", "E"]
    calls = {"entry": 0}

    def fake_entry(_pdb_id):
        calls["entry"] += 1
        return combined_entry

    monkeypatch.setattr(fetch_pdb_assembly, "_fetch_entry", fake_entry)
    out_dir = tmp_path / "relaxed_cache"
    assert (
        fetch_pdb_assembly.main([
            "--pdb-id", "9XYZ",
            "--out", str(out_dir),
            "--min-tokens", "10",
            "--skip-cif",
            "--allow-drop-nonpolymer",
            "--canonicalize-modified",
        ])
        == 0
    )
    assert calls["entry"] == 1
    assert (
        fetch_pdb_assembly.main([
            "--pdb-id", "9XYZ",
            "--out", str(out_dir),
            "--min-tokens", "10",
            "--skip-cif",
            "--allow-drop-nonpolymer",
            "--canonicalize-modified",
        ])
        == 0
    )
    assert calls["entry"] == 1
    assert (
        fetch_pdb_assembly._existing_matches(
            out_dir, "9XYZ", min_tokens=10, seeds=[1], skip_cif=True
        )
        is None
    )
    with pytest.raises(ValueError, match="nonpolymer entities"):
        fetch_pdb_assembly.main(["--pdb-id", "9XYZ", "--out", str(out_dir), "--min-tokens", "10", "--skip-cif"])


def test_prepare_inputs_dry_run_opt_in_flags(tmp_path):
    script = Path(REPO) / "benchmarks" / "inputs" / "prepare_inputs.sh"
    res = subprocess.run(
        [
            "bash",
            str(script),
            "--pdb-list",
            "n495:8QK8,n7296:7UTD",
            "--min-tokens",
            "400",
            "--allow-drop-nonpolymer",
            "--canonicalize-modified",
            "--models",
            "af3,openfold3,boltz2",
            "--out",
            str(tmp_path / "ext_out"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    stdout = res.stdout.replace("\\,", ",")
    for expected in (
        "fetch_pdb_assembly.py --pdb-id 8QK8 --min-tokens 400 --allow-drop-nonpolymer --canonicalize-modified",
        "fetch_pdb_assembly.py --pdb-id 7UTD --min-tokens 400 --allow-drop-nonpolymer --canonicalize-modified",
        "n495_8qk8",
        "n7296_7utd",
        "--cases n495_8qk8,n7296_7utd",
    ):
        assert expected in stdout, expected

    default_res = subprocess.run(
        [
            "bash",
            str(script),
            "--pdb-list",
            "2k:30GD",
            "--models",
            "af3",
            "--out",
            str(tmp_path / "default_out"),
            "--dry-run",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "--allow-drop-nonpolymer" not in default_res.stdout
    assert "--canonicalize-modified" not in default_res.stdout
