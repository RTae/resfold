"""CPU tests for the real-protein input preparation pipeline."""

from __future__ import annotations

import json
import subprocess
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
    stdout = res.stdout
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
