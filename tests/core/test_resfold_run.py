"""Tests for ``benchmarks/run/resfold_run.py`` and the ``resfold run`` CLI."""

from __future__ import annotations

import csv
import json
import zipfile
from pathlib import Path

import numpy as np
import pytest
import torch

from benchmarks.figures import viz_folding_result as viz
from benchmarks.run import resfold_benchmark as bench_driver
from benchmarks.run import resfold_run as runner
from src import cli


def test_parse_fasta_and_sequence_spec():
    single = runner.parse_fasta("# comment line\n>protA some description\n acd e\nFGHI*\n")
    assert single == [("protA", "ACDEFGHI")]

    multi = runner.parse_fasta(">chain_1\nACDE\n>chain_2\nFGHI\n")
    assert multi == [("chain_1", "ACDE"), ("chain_2", "FGHI")]

    headerless = runner.parse_fasta("acde\nfghi\n")
    assert headerless == [("chain_1", "ACDEFGHI")]

    with pytest.raises(ValueError, match="no sequences"):
        runner.parse_fasta("   \n# only comments\n")

    with pytest.raises(ValueError, match="invalid amino-acid"):
        runner.parse_fasta(">bad\nACD123\n")

    with pytest.raises(ValueError, match="invalid amino-acid"):
        runner.parse_fasta(">bad_stop\nACD*EF\n")

    chains = runner.parse_sequence_spec("ACDE:fghi*")
    assert chains == [("chain_A", "ACDE"), ("chain_B", "FGHI")]

    with pytest.raises(ValueError, match="non-empty"):
        runner.parse_sequence_spec("ACDE:")


def test_build_and_normalize_fold_input_null_rna_and_relpaths(tmp_path: Path):
    doc = runner.build_fold_input_from_chains(
        [("A", "ACDE"), ("B", "ACDE"), ("C", "FGHI")],
        name="My Target!",
        seeds=[7, 11],
        query_only_msa=True,
    )
    assert doc["name"] == "My_Target"
    assert doc["dialect"] == "alphafold3"
    assert doc["version"] == 4
    assert doc["modelSeeds"] == [7, 11]
    assert len(doc["sequences"]) == 2
    p0 = doc["sequences"][0]["protein"]
    p1 = doc["sequences"][1]["protein"]
    assert p0["id"] == ["A", "B"]
    assert p0["unpairedMsa"] == ">query\nACDE\n"
    assert p0["pairedMsa"] == ""
    assert p0["templates"] == []
    assert p1["id"] == "C"

    sub_dir = tmp_path / "inputs"
    sub_dir.mkdir()
    raw_json = sub_dir / "custom.json"
    raw_json.write_text(
        json.dumps({
            "name": "orig_name",
            "userCCDPath": "rel/custom.cif",
            "sequences": [
                {"protein": {"id": "A", "sequence": "MMMM", "unpairedMsa": None, "pairedMsa": None, "templates": None}},
                {"protein": {"id": "B", "sequence": "NNNN", "unpairedMsaPath": "msa/b.a3m", "templates": [{"mmcifPath": "tpl/b.cif"}]}},
                {"rna": {"id": "R", "sequence": "ACGU", "unpairedMsa": None}},
                {"ligand": {"id": "L", "ccdCodes": ["ATP"]}},
            ],
        }),
        encoding="utf-8",
    )
    norm = runner.normalize_fold_input_json(
        raw_json,
        query_only_msa=True,
        seeds=[0, 3],
        name_override="override_target",
    )
    assert norm["name"] == "override_target"
    assert norm["modelSeeds"] == [0, 3]
    assert norm["userCCDPath"] == str((sub_dir / "rel/custom.cif").resolve())
    prot_a = norm["sequences"][0]["protein"]
    assert prot_a["unpairedMsa"] == ">query\nMMMM\n"
    assert prot_a["pairedMsa"] == ""
    assert prot_a["templates"] == []
    prot_b = norm["sequences"][1]["protein"]
    assert prot_b["unpairedMsaPath"] == str((sub_dir / "msa/b.a3m").resolve())
    assert prot_b["templates"][0]["mmcifPath"] == str((sub_dir / "tpl/b.cif").resolve())
    assert "unpairedMsa" not in prot_b
    assert norm["sequences"][2]["rna"]["unpairedMsa"] == ">query\nACGU\n"
    assert norm["sequences"][3]["ligand"]["ccdCodes"] == ["ATP"]


def test_cli_validation_and_dry_run_including_prep_only_roundtrip(tmp_path: Path, capsys):
    for sub in ("run", "viz"):
        with pytest.raises(SystemExit) as exc:
            cli.main([sub, "--help"])
        assert exc.value.code == 0
    capsys.readouterr()

    fasta_path = tmp_path / "dimer.fasta"
    fasta_path.write_text(">A\nACDEFGHIK\n>B\nLMNPQRSTV\n", encoding="utf-8")
    out_dir = tmp_path / "dry_fasta_out"
    rc = cli.main([
        "run",
        "--input", str(fasta_path),
        "--model", "boltz2",
        "--seeds", "0", "4,9",
        "--out", str(out_dir),
        "--dry-run",
    ])
    assert rc == 0
    assert not out_dir.exists()
    preview = json.loads(capsys.readouterr().out)
    assert preview["target"] == "dimer"
    assert preview["input_kind"] == "fasta"
    assert preview["model"] == "boltz2"
    assert preview["seeds"] == [0, 4, 9]

    # Invalid ranges, duplicate seeds, and invalid --prep-only/--synthetic combinations fail cleanly.
    bad_invocations = [
        ["--synthetic", "--tokens", "3", "--out", str(tmp_path / "x")],
        ["--synthetic", "--prep-only", "--out", str(tmp_path / "x")],
        ["--synthetic", "--seeds", "1,1", "--out", str(tmp_path / "x")],
        ["--synthetic", "--recycles", "-1", "--out", str(tmp_path / "x")],
        ["--synthetic", "--steps", "1", "--out", str(tmp_path / "x")],
        ["--synthetic", "--samples", "0", "--out", str(tmp_path / "x")],
    ]
    for argv in bad_invocations:
        with pytest.raises(SystemExit) as exc_bad:
            runner.main(argv)
        assert exc_bad.value.code == 2
    capsys.readouterr()

    # --backend cute must fail fast on CPU or non-af3 models before loading weights.
    with pytest.raises(RuntimeError, match="requires CUDA"):
        runner.main(["--synthetic", "--tokens", "16", "--device", "cpu", "--backend", "cute", "--out", str(tmp_path / "c")])

    # Prepared dir with prep_summary.json (mimicking --prep-only output) round-trips cleanly.
    prep_out = tmp_path / "prep_only_out"
    (prep_out / "prep" / "af3_features").mkdir(parents=True)
    seed_b = prep_out / "prep" / "af3_features" / "t_seed-1_batch.pkl.zst"
    seed_b.write_bytes(b"stub")
    fi = prep_out / "prep" / "t.json"
    fi.write_text(json.dumps({"dialect": "alphafold3", "version": 4, "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}))
    ref = tmp_path / "ref.cif"
    ref.write_text("data_REF\n#\n", encoding="utf-8")
    (prep_out / "prep_summary.json").write_text(
        json.dumps({
            "schema_version": 1,
            "status": "prepared",
            "target": "my_prepped",
            "model": "af3",
            "fold_input": str(fi),
            "batches": {"1": str(seed_b)},
            "reference_cif": str(ref),
        }),
        encoding="utf-8",
    )
    rc2 = runner.main(["--input", str(prep_out), "--model", "af3", "--out", str(tmp_path / "dry_ps"), "--dry-run"])
    assert rc2 == 0
    preview2 = json.loads(capsys.readouterr().out)
    assert preview2["target"] == "my_prepped"
    assert preview2["existing_batches"]["1"] == str(seed_b)
    assert preview2["reference_cif"] == str(ref)

    with pytest.raises(ValueError, match="was prepared for --model af3"):
        runner.main(["--input", str(prep_out), "--model", "boltz2", "--out", str(tmp_path / "bad_m"), "--dry-run"])

    bad_npz = tmp_path / "batch.npz"
    bad_npz.write_bytes(b"stub")
    with pytest.raises(ValueError, match="boltz2 or openfold3"):
        runner.main(["--input", str(bad_npz), "--model", "af3", "--out", str(tmp_path / "bad"), "--dry-run"])


def test_prepare_real_batches_openfold3_uses_scratch_workdir_outside_repo(tmp_path: Path, monkeypatch):
    of3_py = tmp_path / "venvs" / "of3_custom" / "bin" / "python"
    of3_py.parent.mkdir(parents=True)
    of3_py.write_text("#!/bin/sh\n", encoding="utf-8")
    weights_dir = tmp_path / "of3_weights"
    weights_dir.mkdir()
    raw_json = tmp_path / "in.json"
    raw_json.write_text(
        json.dumps({"name": "t", "sequences": [{"protein": {"id": "A", "sequence": "ACDE"}}]}),
        encoding="utf-8",
    )

    calls: list[tuple[list[str], dict[str, str] | None]] = []

    def fake_run(cmd, *, env=None, step_name=""):
        calls.append((list(cmd), dict(env) if env is not None else None))

    monkeypatch.setenv("OF3_PARITY_ENV", "/stale/wrong/env")
    monkeypatch.setenv("OF3_WEIGHTS_DIR", str(weights_dir))
    monkeypatch.delenv("SF_DATA", raising=False)
    monkeypatch.setattr(runner, "_run_subprocess", fake_run)

    args = type("Args", (), {"msa_mode": "query-only", "colabfold_cache": None, "model": "openfold3", "featurizer_python": of3_py})()
    prep_in_repo = runner.REPO / "runs" / "tmp_test_prep_only_unused"
    batches, _ = runner._prepare_real_batches(
        args=args,
        raw_fold_json=raw_json,
        prep_dir=prep_in_repo if False else (tmp_path / "repo_like_prep"),
        target_name="t",
        seeds=[1, 2],
    )
    assert len(calls) == 2
    batch_cmd, batch_env = calls[1]
    assert batch_env is not None
    assert batch_env["OF3_PARITY_ENV"] == str(of3_py.resolve().parent.parent)
    assert "--allow-dirty" in batch_cmd
    wd_idx = batch_cmd.index("--work-dir") + 1
    wd = Path(batch_cmd[wd_idx]).resolve()
    assert not wd.is_relative_to(runner.REPO.resolve())
    assert not wd.is_relative_to(Path("/home"))
    assert not wd.exists()  # cleaned up in finally
    assert set(batches) == {1, 2}


def test_boltz2_zero_based_multimer_and_af3_bucket_padding_token_resolution(tmp_path: Path):
    # 1. Boltz-2 0-based multimer (asym_id in {0, 1}, residue_index 0..2 per chain, 2 pad tokens)
    n_tok = 8
    n_atoms = 8
    atom_to_token = torch.zeros((1, n_atoms, n_tok), dtype=torch.float32)
    for k in range(n_atoms):
        atom_to_token[0, k, k] = 1.0
    atom_pad = torch.tensor([[True, True, True, True, True, True, False, False]])
    tok_pad = torch.tensor([[True, True, True, True, True, True, False, False]])
    chars = torch.zeros((1, n_atoms, 4, 64), dtype=torch.float32)
    for k in range(n_atoms):
        chars[0, k, 0, ord("C") - 32] = 1.0
        chars[0, k, 1, ord("A") - 32] = 1.0
    elem = torch.zeros((1, n_atoms, 128), dtype=torch.float32)
    elem[0, :, 6] = 1.0
    xyz = torch.arange(n_atoms * 3, dtype=torch.float32).reshape(1, n_atoms, 3)
    batch_b2 = {
        "atom_pad_mask": atom_pad,
        "atom_to_token": atom_to_token,
        "token_pad_mask": tok_pad,
        "ref_atom_name_chars": chars,
        "ref_element": elem,
        "asym_id": torch.tensor([[0, 0, 0, 1, 1, 1, 0, 0]], dtype=torch.int64),
        "entity_id": torch.tensor([[0, 0, 0, 1, 1, 1, 0, 0]], dtype=torch.int64),
        "residue_index": torch.tensor([[0, 1, 2, 0, 1, 2, 0, 0]], dtype=torch.int64),
        "res_type": torch.nn.functional.one_hot(torch.full((1, n_tok), 2), 33),
    }
    out_b2 = {
        "sample_atom_coords": xyz,
        "plddt": torch.full((1, n_tok), 0.88),
        "confidence_score": torch.tensor([0.81]),
        "ptm": torch.tensor([0.85]),
        "iptm": torch.tensor([0.79]),
    }
    info_b2 = bench_driver.write_predicted_structures(
        model_name="boltz2",
        case_name="b2_dimer",
        seed=1,
        batch=batch_b2,
        out=out_b2,
        structures_dir=tmp_path / "b2_struct",
    )
    assert info_b2["real_tokens"] == 6
    parsed = viz.parse_ca_from_cif(Path(info_b2["sample_cifs"][0]))
    assert parsed["ca_chains"].tolist() == ["A", "A", "A", "B", "B", "B"]
    assert parsed["ca_res_idx"].tolist() == [1, 2, 3, 1, 2, 3]
    conf = runner.extract_viz_bundle(
        model_name="boltz2",
        batch=batch_b2,
        out=out_b2,
        top_sample=0,
        fold_input_path=None,
        out_npz=tmp_path / "b2_viz.npz",
    )
    assert conf["chains"] == ["A", "B"]
    assert conf["iptm"] == pytest.approx(0.79, abs=1e-4)

    # Single-chain Boltz-2 must suppress ipTM=0.0 -> None.
    batch_b2_mono = {**batch_b2, "asym_id": torch.zeros((1, n_tok), dtype=torch.int64)}
    out_b2_mono = {**out_b2, "iptm": torch.tensor([0.0])}
    conf_mono = runner.extract_viz_bundle(
        model_name="boltz2",
        batch=batch_b2_mono,
        out=out_b2_mono,
        top_sample=0,
        fold_input_path=None,
        out_npz=tmp_path / "b2_mono_viz.npz",
    )
    assert conf_mono["chains"] == ["A"]
    assert conf_mono["iptm"] is None

    # 2. AF3 bucket-padded batch with custom fold_input chain IDs ("X", "Y") must use fold_input metadata.
    fi_path = tmp_path / "af3_fi.json"
    fi_path.write_text(
        json.dumps({
            "dialect": "alphafold3",
            "version": 4,
            "sequences": [
                {"protein": {"id": "X", "sequence": "ACD"}},
                {"protein": {"id": "Y", "sequence": "EFG"}},
            ],
        }),
        encoding="utf-8",
    )
    af3_tok = 10
    mask = torch.zeros((af3_tok, 24), dtype=torch.bool)
    mask[:6, 0] = True
    chars_af3 = torch.zeros((af3_tok, 24, 4), dtype=torch.int64)
    chars_af3[:6, 0, 0] = ord("C") - 32
    chars_af3[:6, 0, 1] = ord("A") - 32
    elem_af3 = torch.zeros((af3_tok, 24), dtype=torch.int64)
    elem_af3[:6, 0] = 6
    batch_af3 = {
        "pred_dense_atom_mask": mask,
        "seq_mask": torch.tensor([True] * 6 + [False] * 4),
        "ref_atom_name_chars": chars_af3,
        "ref_element": elem_af3,
        "asym_id": torch.tensor([1, 1, 1, 2, 2, 2, 0, 0, 0, 0], dtype=torch.int64),
        "entity_id": torch.tensor([1, 1, 1, 2, 2, 2, 0, 0, 0, 0], dtype=torch.int64),
        "residue_index": torch.tensor([1, 2, 3, 1, 2, 3, 0, 0, 0, 0], dtype=torch.int64),
        "aatype": torch.zeros(af3_tok, dtype=torch.int64),
    }
    out_af3 = {
        "diffusion_samples": {"atom_positions": torch.zeros((1, af3_tok, 24, 3), dtype=torch.float32)},
        "predicted_lddt": torch.full((1, af3_tok, 24), 91.0),
        "ranking_confidence": torch.tensor([float("nan")]),
    }
    info_af3 = bench_driver.write_predicted_structures(
        model_name="af3",
        case_name="af3_padded",
        seed=1,
        batch=batch_af3,
        out=out_af3,
        structures_dir=tmp_path / "af3_struct",
        fold_input_path=fi_path,
    )
    assert info_af3["real_tokens"] == 6
    assert info_af3["ranking_score"] == 0.0
    parsed_af3 = viz.parse_ca_from_cif(Path(info_af3["sample_cifs"][0]))
    assert parsed_af3["ca_chains"].tolist() == ["X", "X", "X", "Y", "Y", "Y"]


def test_resfold_run_synthetic_af3_multi_seed_control_and_viz(tmp_path: Path):
    out_dir = tmp_path / "run_af3_syn"
    rc = cli.main([
        "run",
        "--synthetic",
        "--tokens", "16",
        "--name", "syn_af3_case",
        "--model", "af3",
        "--arm", "resfold_mxfp8_head_mixed",
        "--seeds", "1", "2",
        "--recycles", "0",
        "--steps", "2",
        "--samples", "2",
        "--band-rows", "16",
        "--trimul-band", "16",
        "--device", "cpu",
        "--backend", "torch",
        "--viz",
        "--out", str(out_dir),
    ])
    assert rc == 0

    summary_path = out_dir / "run_summary.json"
    top_cif = out_dir / "top_model.cif"
    viz_npz = out_dir / "viz_data.npz"
    ranking_csv = out_dir / "structures" / "syn_af3_case" / "syn_af3_case_ranking_scores.csv"
    assert summary_path.is_file()
    assert top_cif.is_file() and top_cif.stat().st_size > 100
    assert viz_npz.is_file()
    assert ranking_csv.is_file()

    doc = json.loads(summary_path.read_text(encoding="utf-8"))
    assert doc["status"] == "ok"
    assert doc["model"] == "af3"
    assert doc["tokens"] == 16
    assert doc["bucket_tokens"] == 16
    assert doc["ranking_metric"] == "ranking_confidence"
    assert len(doc["seeds_summary"]) == 2
    assert doc["confidence"]["residues"] == 16
    assert doc["confidence"]["has_pae"] is True

    with ranking_csv.open(encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    assert len(rows) == 4  # 2 seeds x 2 samples
    scores = [float(r["ranking_score"]) for r in rows]
    assert scores == sorted(scores, reverse=True)

    with np.load(viz_npz) as npz:
        assert npz["ca_coords"].shape == (16, 3)
        assert npz["ca_plddt"].shape == (16,)
        assert int(npz["has_pae"][0]) == 1
        assert npz["pae_map"].shape == (16, 16)
        assert npz["dist_map"].shape == (16, 16)

    assert zipfile.is_zipfile(viz_npz)
    assert (out_dir / "viz" / "fig-fold-overview.png").stat().st_size > 10_000
    assert (out_dir / "viz" / "fig-fold-overview.pdf").stat().st_size > 2_000
    html_text = (out_dir / "viz" / "structure_3d.html").read_text(encoding="utf-8")
    assert 'id="fallback-canvas"' in html_text
    assert 'type="application/json" id="cif-data"' in html_text

    # Also verify control_bf16 arm on CPU.
    out_ctrl = tmp_path / "run_af3_ctrl"
    assert runner.main([
        "--synthetic", "--tokens", "12", "--model", "af3", "--arm", "control_bf16",
        "--recycles", "0", "--steps", "2", "--samples", "1",
        "--band-rows", "12", "--trimul-band", "12",
        "--device", "cpu", "--backend", "torch", "--out", str(out_ctrl),
    ]) == 0


@pytest.mark.parametrize("model", ["boltz2", "openfold3"])
def test_resfold_run_synthetic_boltz2_and_openfold3(tmp_path: Path, model: str):
    out_dir = tmp_path / f"run_{model}"
    rc = runner.main([
        "--synthetic",
        "--tokens", "16",
        "--name", f"syn_{model}",
        "--model", model,
        "--arm", "resfold_mxfp8_head_mixed",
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
    doc = json.loads((out_dir / "run_summary.json").read_text(encoding="utf-8"))
    assert doc["status"] == "ok"
    assert doc["model"] == model
    assert doc["tokens"] == 16
    assert doc["residues"] == 16
    assert (out_dir / "top_model.cif").is_file()
    parsed = viz.parse_ca_from_cif(out_dir / "top_model.cif")
    assert len(parsed["ca_coords"]) == 16
    if model == "boltz2":
        assert doc["confidence"]["iptm"] is None  # 1-chain monomer omits ipTM
    with np.load(out_dir / "viz_data.npz") as npz:
        assert npz["ca_coords"].shape == (16, 3)
        assert int(npz["has_pae"][0]) == 1
        assert npz["pae_map"].shape == (16, 16)
        assert npz["dist_map"].shape == (16, 16)


def test_resfold_run_rejects_bad_pdb_id_and_skips_comm_events(tmp_path, monkeypatch):
    with pytest.raises(SystemExit) as exc:
        runner.main(["--pdb-id", "../bad", "--out", str(tmp_path / "bad_out")])
    assert exc.value.code == 2

    seen_flags: list[bool] = []
    orig_exec = bench_driver._execute_one_forward

    def _spy(model_name, params, config, batch, arm, args, device):
        seen_flags.append(bool(getattr(args, "no_comm_events", False)))
        return orig_exec(model_name, params, config, batch, arm, args, device)

    monkeypatch.setattr(bench_driver, "_execute_one_forward", _spy)
    rc = runner.main([
        "--synthetic", "--tokens", "16", "--model", "boltz2", "--arm", "control_bf16",
        "--seeds", "1", "--recycles", "0", "--steps", "2", "--samples", "1",
        "--band-rows", "16", "--trimul-band", "16", "--device", "cpu", "--backend", "torch",
        "--out", str(tmp_path / "syn_ok"),
    ])
    assert rc == 0 and seen_flags == [True]
