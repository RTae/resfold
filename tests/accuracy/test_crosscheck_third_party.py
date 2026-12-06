"""Offline unit and end-to-end tests for third-party structure cross-check tooling."""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

import pytest

from benchmarks.accuracy import crosscheck_third_party as ct
from benchmarks.accuracy import geometry_resources
from tools.official_baseline import score_baseline


def _build_two_chain_cif(path: Path, *, with_occupancy: bool = True) -> Path:
    cols = [
        "_atom_site.group_PDB",
        "_atom_site.id",
        "_atom_site.type_symbol",
        "_atom_site.label_atom_id",
        "_atom_site.label_comp_id",
        "_atom_site.label_asym_id",
        "_atom_site.label_seq_id",
        "_atom_site.pdbx_PDB_ins_code",
        "_atom_site.Cartn_x",
        "_atom_site.Cartn_y",
        "_atom_site.Cartn_z",
        "_atom_site.auth_seq_id",
        "_atom_site.auth_asym_id",
        "_atom_site.pdbx_PDB_model_num",
    ]
    if with_occupancy:
        cols.append("_atom_site.occupancy")
    lines = ["data_test", "#", "loop_", *cols]
    aid = 1
    for c_idx, chain in enumerate(("A", "B")):
        for res in range(1, 5):
            x = float(res * 3.8)
            y = float(c_idx * 6.0)
            row = f"ATOM {aid} C CA ALA {chain} {res} . {x:.3f} {y:.3f} 0.000 {res} {chain} 1"
            if with_occupancy:
                row += " 1.00"
            lines.append(row)
            aid += 1
    lines.append("#")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return path


def _write_fake_usalign(path: Path) -> Path:
    path.write_text(
        "#!" + sys.executable + "\n"
        "import sys\n"
        "print(f'{sys.argv[1]}:A\\t{sys.argv[2]}:A\\t0.9123\\t0.9200\\t1.450\\t0.0\\t0.0\\t0.0\\t4\\t4\\t4')\n",
        encoding="utf-8",
    )
    path.chmod(0o755)
    return path


def _write_fake_dockq(path: Path, *, fail: bool = False, expect_n_cpu: int | None = None) -> Path:
    if fail:
        body = "#!" + sys.executable + "\nimport sys\nsys.stderr.write('dockq synthetic error\\n')\nsys.exit(2)\n"
    else:
        n_cpu_check = (
            f"assert '--n_cpu' in sys.argv and sys.argv[sys.argv.index('--n_cpu') + 1] == {str(expect_n_cpu)!r}\n"
            if expect_n_cpu is not None
            else ""
        )
        body = (
            "#!" + sys.executable + "\n"
            "import json, pathlib, sys\n"
            "pred_text = pathlib.Path(sys.argv[1]).read_text()\n"
            "assert '_atom_site.occupancy' in pred_text\n"
            + n_cpu_check
            + "out_idx = sys.argv.index('--json') + 1\n"
            "sample0 = 'sample-0' in sys.argv[1]\n"
            "dq = 0.72 if sample0 else 0.84\n"
            "payload = {'GlobalDockQ': dq, 'best_mapping': {'A': 'A', 'B': 'B'}, "
            "'best_result': {'AB': {'DockQ': dq, 'fnat': 0.8, 'iRMSD': 1.2, 'LRMSD': 2.1}, "
            "'AC': {'DockQ': 0.15, 'fnat': 0.1, 'iRMSD': 6.0, 'LRMSD': 12.0}}}\n"
            "pathlib.Path(sys.argv[out_idx]).write_text(json.dumps(payload))\n"
        )
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _write_fake_ost(path: Path, *, fail: bool = False) -> Path:
    if fail:
        body = "#!" + sys.executable + "\nimport sys\nsys.stderr.write('ost synthetic failure\\n')\nsys.exit(3)\n"
    else:
        body = (
            "#!" + sys.executable + "\n"
            "import json, pathlib, sys\n"
            "assert '--fault-tolerant' in sys.argv and '--bb-lddt' in sys.argv\n"
            "out_idx = sys.argv.index('-o') + 1\n"
            "payload = {'result': {'m': {'r': {'lddt': 0.88, 'bb_lddt': 0.90, 'qs_global': 0.82, "
            "'qs_best': 0.85, 'dockq_wave': 0.79, 'dockq_ave': 0.77, 'tm_score': 0.91}}}}\n"
            "pathlib.Path(sys.argv[out_idx]).write_text(json.dumps(payload))\n"
        )
    path.write_text(body, encoding="utf-8")
    path.chmod(0o755)
    return path


def _make_struct_root(root: Path, name: str, *, seed: int = 1) -> None:
    for s_idx, score in ((0, 0.70), (1, 0.85)):
        sdir = root / f"seed-{seed}_sample-{s_idx}"
        sdir.mkdir(parents=True, exist_ok=True)
        _build_two_chain_cif(sdir / f"{name}_seed-{seed}_sample-{s_idx}_model.cif", with_occupancy=False)
    with (root / f"{name}_ranking_scores.csv").open("w", newline="", encoding="utf-8") as handle:
        w = csv.writer(handle)
        w.writerow(["seed", "sample", "ranking_score"])
        w.writerow([seed, 0, 0.70])
        w.writerow([seed, 1, 0.85])


def test_parse_entry_spec_validation(tmp_path: Path) -> None:
    sroot = tmp_path / "struct"
    sroot.mkdir()
    ref = tmp_path / "ref.cif"
    ref.write_text("data_r\n")
    spec = ct.parse_entry_spec(f"b2:{sroot}:{ref}:4k_10fd:2")
    assert (spec.label, spec.struct_root, spec.reference_cif, spec.group, spec.seed) == ("b2", sroot, ref, "4k_10fd", 2)
    with pytest.raises(ValueError, match="LABEL:STRUCT_ROOT:REFERENCE_CIF"):
        ct.parse_entry_spec("only:two")
    with pytest.raises(FileNotFoundError, match="struct_root"):
        ct.parse_entry_spec(f"b2:{tmp_path / 'missing'}:{ref}")
    with pytest.raises(FileNotFoundError, match="reference_cif"):
        ct.parse_entry_spec(f"b2:{sroot}:{tmp_path / 'missing.cif'}")

    mpath = tmp_path / "manifest.json"
    mpath.write_text(json.dumps({"entries": [{"label": "b2", "struct_root": str(sroot), "reference_cif": str(ref), "group": "4k_10fd", "seed": 2}]}))
    loaded = ct.load_manifest(mpath)
    assert loaded == [spec]


def test_parse_dockq_and_ost_json() -> None:
    dq = ct.parse_dockq_json(
        {
            "GlobalDockQ": 0.255,
            "best_mapping": {"A": "A", "B": "B"},
            "best_result": {
                "AB": {"DockQ": 0.51, "fnat": 0.5, "iRMSD": 2.0, "LRMSD": 4.0},
                "AC": {"DockQ": 0.0, "fnat": 0.0, "iRMSD": 0.0, "LRMSD": 0.0},
            },
        }
    )
    assert dq["dockq_status"] == "ok"
    assert dq["dockq_global"] == pytest.approx(0.255)
    assert dq["dockq_mean"] == pytest.approx(0.255)
    assert dq["dockq_min"] == pytest.approx(0.0)
    assert dq["fnat_mean"] == pytest.approx(0.25)
    assert dq["irmsd_mean"] == pytest.approx(1.0)
    assert dq["lrmsd_mean"] == pytest.approx(2.0)
    assert dq["interfaces_total"] == 2
    assert dq["interfaces_pass"] == 1
    assert dq["dockq_pass_rate"] == pytest.approx(0.5)

    dq_legacy = ct.parse_dockq_json(
        {
            "GlobalDockQ": 0.51,
            "best_results": {
                "AB": {"DockQ": 0.23, "fnat": 0.5, "iRMSD": 2.0, "LRMSD": 4.0},
                "AC": {"DockQ": 0.2299, "fnat": 0.2, "iRMSD": 5.0, "LRMSD": 10.0},
            },
        }
    )
    assert dq_legacy["interfaces_total"] == 2
    assert dq_legacy["interfaces_pass"] == 1

    dq_empty = ct.parse_dockq_json({"GlobalDockQ": None, "best_result": {}})
    assert dq_empty["dockq_status"] == "no_interface"

    ost_nested = ct.parse_ost_json(
        {
            "result": {
                "pred": {
                    "ref": {
                        "lddt": {"lddt": 0.87},
                        "qs_global": 0.81,
                        "qs_best": 0.83,
                        "dockq_wave": 0.76,
                        "dockq_ave": None,
                        "tm_score": 0.90,
                    }
                }
            }
        }
    )
    assert ost_nested["ost_lddt"] == pytest.approx(0.87)
    assert ost_nested["ost_qs_global"] == pytest.approx(0.81)
    assert ost_nested["ost_dockq_ave"] is None


def test_summarize_label_rows_computes_top_and_distribution() -> None:
    rows = [
        {
            "label": "b2",
            "group": "4k",
            "seed": 1,
            "sample": 0,
            "top_ranked": False,
            "ranking_score": 0.70,
            "tm_score": 0.60,
            "rmsd": 6.0,
            "ca_lddt": 0.75,
            "dockq_status": "ok",
            "dockq_global": 0.40,
            "dockq_mean": 0.40,
            "dockq_pass_rate": 0.50,
            "ost_status": "not_requested",
            "geometry_status": "not_requested",
            "reference_cif": "ref.cif",
        },
        {
            "label": "b2",
            "group": "4k",
            "seed": 1,
            "sample": 1,
            "top_ranked": True,
            "ranking_score": 0.85,
            "tm_score": 0.80,
            "rmsd": 4.0,
            "ca_lddt": 0.85,
            "dockq_status": "ok",
            "dockq_global": 0.70,
            "dockq_mean": 0.70,
            "dockq_pass_rate": 1.0,
            "ost_status": "not_requested",
            "geometry_status": "not_requested",
            "reference_cif": "ref.cif",
        },
        {
            "label": "b2",
            "group": "4k",
            "seed": 1,
            "sample": 2,
            "top_ranked": False,
            "ranking_score": 0.75,
            "tm_score": 0.70,
            "rmsd": 5.0,
            "ca_lddt": 0.80,
            "dockq_status": "ok",
            "dockq_global": 0.60,
            "dockq_mean": 0.60,
            "dockq_pass_rate": 0.75,
            "ost_status": "not_requested",
            "geometry_status": "not_requested",
            "reference_cif": "ref.cif",
        },
    ]
    summary = ct.summarize_label_rows(rows)
    assert summary["top_sample"] == 1
    assert summary["metrics"]["tm_score"] == {"top": 0.8, "median": 0.7, "min": 0.6, "max": 0.8, "n": 3}
    assert summary["metrics"]["dockq_global"] == {"top": 0.7, "median": 0.6, "min": 0.4, "max": 0.7, "n": 3}


def test_fail_loud_on_missing_or_failing_clis(tmp_path: Path) -> None:
    sroot = tmp_path / "s"
    _make_struct_root(sroot, "toy")
    ref = _build_two_chain_cif(tmp_path / "ref.cif")
    usa = _write_fake_usalign(tmp_path / "USalign")
    bad_dq = _write_fake_dockq(tmp_path / "bad_dockq", fail=True)
    bad_ost = _write_fake_ost(tmp_path / "bad_ost", fail=True)

    with pytest.raises(FileNotFoundError, match="DockQ"):
        ct.main(["--entry", f"m:{sroot}:{ref}", "--usalign", str(usa), "--dockq-bin", "/no/such/DockQ", "--out-dir", str(tmp_path / "o1")])
    with pytest.raises(RuntimeError, match="DockQ CLI failed"):
        ct.main(["--entry", f"m:{sroot}:{ref}", "--usalign", str(usa), "--dockq-bin", str(bad_dq), "--out-dir", str(tmp_path / "o2")])
    with pytest.raises(RuntimeError, match="ost compare-structures failed"):
        ct.main(["--entry", f"m:{sroot}:{ref}", "--usalign", str(usa), "--ost-cmd", str(bad_ost), "--out-dir", str(tmp_path / "o3")])
    with pytest.raises(ValueError, match="--dockq-n-cpu must be >= 1"):
        ct.main(["--entry", f"m:{sroot}:{ref}", "--usalign", str(usa), "--dockq-n-cpu", "0", "--out-dir", str(tmp_path / "o4")])
    with pytest.raises(ValueError, match="--ost-workers must be >= 1"):
        ct.main(["--entry", f"m:{sroot}:{ref}", "--usalign", str(usa), "--ost-workers", "0", "--out-dir", str(tmp_path / "o5")])


def test_end_to_end_main_with_mocked_clis_and_monlib_verify(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    sroot = tmp_path / "structs"
    _make_struct_root(sroot, "toy", seed=1)
    ref = _build_two_chain_cif(tmp_path / "ref.cif", with_occupancy=True)
    usa = _write_fake_usalign(tmp_path / "USalign")
    dq = _write_fake_dockq(tmp_path / "DockQ", expect_n_cpu=4)
    ost = _write_fake_ost(tmp_path / "ost")
    monlib = tmp_path / "monlib"
    monlib.mkdir()

    monkeypatch.setattr(geometry_resources, "verify_monlib", lambda root, sha: sha)
    monkeypatch.setattr(
        score_baseline,
        "_score_geometry_for_seed",
        lambda sr, seed, top_s, mdir: {
            "geometry_status": "ok",
            "clashes_top": 1,
            "clashes_max": 2,
            "bond_outliers_top": 0,
            "bond_outliers_max": 0,
            "angle_outliers_top": 3,
            "angle_outliers_max": 4,
        },
    )

    out_dir = tmp_path / "out"
    rc = ct.main(
        [
            "--entry",
            f"resfold-b2:{sroot}:{ref}:4k_10fd:1",
            "--usalign",
            str(usa),
            "--dockq-bin",
            str(dq),
            "--dockq-n-cpu",
            "4",
            "--monlib",
            str(monlib),
            "--ost-cmd",
            str(ost),
            "--ost-workers",
            "2",
            "--out-dir",
            str(out_dir),
        ]
    )
    assert rc == 0
    summary = json.loads((out_dir / "crosscheck_summary.json").read_text(encoding="utf-8"))
    assert summary["tools"]["dockq_n_cpu"] == 4
    assert summary["tools"]["ost_workers"] == 2
    assert len(summary["summaries"]) == 1
    entry = summary["summaries"][0]
    assert entry["top_sample"] == 1
    assert entry["metrics"]["dockq_global"] == {"top": 0.84, "median": 0.78, "min": 0.72, "max": 0.84, "n": 2}
    assert entry["metrics"]["dockq_pass_rate"] == {"top": 0.5, "median": 0.5, "min": 0.5, "max": 0.5, "n": 2}
    assert entry["metrics"]["ost_lddt"]["top"] == pytest.approx(0.88)
    assert entry["metrics"]["ost_bb_lddt"]["top"] == pytest.approx(0.90)
    assert entry["metrics"]["ost_qs_global"]["top"] == pytest.approx(0.82)
    assert entry["clashes_top"] == 1 and entry["angle_outliers_max"] == 4

    with (out_dir / "crosscheck_per_sample.csv").open(encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    assert len(rows) == 2
    assert "Third-Party Structural Cross-Check" in (out_dir / "crosscheck_report.md").read_text(encoding="utf-8")
    out = capsys.readouterr().out
    for stage in ("usalign+ca_lddt", "geometry", "dockq", "ost"):
        assert any(line.startswith("[crosscheck] start ") and stage in line for line in out.splitlines())
        assert any(line.startswith("[crosscheck] done ") and stage in line for line in out.splitlines())

    with pytest.raises(FileExistsError, match="overwrite"):
        ct.main(["--entry", f"resfold-b2:{sroot}:{ref}", "--usalign", str(usa), "--out-dir", str(out_dir)])
