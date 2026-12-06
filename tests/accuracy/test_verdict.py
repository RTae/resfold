"""Regression tests for ``benchmarks/accuracy/verdict.py``."""

from __future__ import annotations

import csv
from pathlib import Path

from benchmarks.accuracy import verdict


def _write_csv(path: Path, fieldnames: list[str], rows: list[dict[str, str]]) -> Path:
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    return path


def test_rule3_filters_by_pair_without_extend_set(tmp_path: Path) -> None:
    targets_csv = _write_csv(
        tmp_path / "targets.csv",
        ["pdb_id", "category", "stratum"],
        [{"pdb_id": "T1", "category": "protein-complex", "stratum": "medium"}],
    )
    rows_csv = _write_csv(
        tmp_path / "rows.csv",
        [
            "pair",
            "target",
            "gpu_type",
            "set",
            "program",
            "run_folder",
            "seed",
            "sample",
            "top_ranked",
            "status",
            "failure_class",
            "tm_score",
            "ranking_score",
        ],
        [
            {
                "pair": "boltz2",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "native Boltz-2",
                "run_folder": "off_run",
                "seed": "1",
                "sample": "0",
                "top_ranked": "True",
                "status": "scored",
                "failure_class": "",
                "tm_score": "0.9000",
                "ranking_score": "0.85",
            },
            {
                "pair": "boltz2",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "Boltz-2 port",
                "run_folder": "port_run",
                "seed": "1",
                "sample": "0",
                "top_ranked": "True",
                "status": "scored",
                "failure_class": "",
                "tm_score": "0.9000",
                "ranking_score": "0.85",
            },
            {
                "pair": "openfold3",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "native OpenFold3",
                "run_folder": "off_run",
                "seed": "1",
                "sample": "0",
                "top_ranked": "True",
                "status": "scored",
                "failure_class": "",
                "tm_score": "0.7000",
                "ranking_score": "0.60",
            },
            {
                "pair": "openfold3",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "OpenFold3 port",
                "run_folder": "port_run",
                "seed": "1",
                "sample": "0",
                "top_ranked": "True",
                "status": "scored",
                "failure_class": "",
                "tm_score": "0.7000",
                "ranking_score": "0.60",
            },
        ],
    )
    rule3_csv = _write_csv(
        tmp_path / "rule3.csv",
        [
            "pair",
            "target",
            "gpu_type",
            "set",
            "program",
            "run_folder",
            "seed",
            "top_ranked",
            "rule3_status",
            "counted",
            "kind",
            "success",
            "pb_valid",
        ],
        [
            {
                "pair": "boltz2",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "native Boltz-2",
                "run_folder": "off_run",
                "seed": "1",
                "top_ranked": "True",
                "rule3_status": "scored",
                "counted": "True",
                "kind": "interface",
                "success": "True",
                "pb_valid": "",
            },
            {
                "pair": "boltz2",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "Boltz-2 port",
                "run_folder": "port_run",
                "seed": "1",
                "top_ranked": "True",
                "rule3_status": "scored",
                "counted": "True",
                "kind": "interface",
                "success": "True",
                "pb_valid": "",
            },
            # Conflicting rows from another pair sharing target/folder must be excluded when --pair boltz2 is passed.
            {
                "pair": "openfold3",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "native OpenFold3",
                "run_folder": "off_run",
                "seed": "1",
                "top_ranked": "True",
                "rule3_status": "scored",
                "counted": "True",
                "kind": "interface",
                "success": "False",
                "pb_valid": "",
            },
            {
                "pair": "openfold3",
                "target": "T1",
                "gpu_type": "H100",
                "set": "A",
                "program": "OpenFold3 port",
                "run_folder": "port_run",
                "seed": "1",
                "top_ranked": "True",
                "rule3_status": "error",
                "counted": "True",
                "kind": "interface",
                "success": "False",
                "pb_valid": "",
            },
        ],
    )

    out_rule3 = tmp_path / "out_rule3.csv"
    out_rule3_targets = tmp_path / "out_rule3_targets.csv"
    rc = verdict.main(
        [
            str(rows_csv),
            "--targets",
            str(targets_csv),
            "--pair",
            "boltz2",
            "--rule3",
            str(rule3_csv),
            "--rule3-csv",
            str(out_rule3),
            "--rule3-targets-csv",
            str(out_rule3_targets),
            "--draws",
            "50",
            "--seed",
            "0",
        ]
    )
    assert rc == 0

    with out_rule3_targets.open(newline="", encoding="utf-8") as handle:
        target_rows = list(csv.DictReader(handle))
    iface_target = next(r for r in target_rows if r["measure"] == verdict.INTERFACE)
    assert iface_target["reference_program"] == "native Boltz-2"
    assert iface_target["port_program"] == "Boltz-2 port"
    assert iface_target["official_items"] == "1"
    assert iface_target["streamfold_items"] == "1"
    assert iface_target["official_rate"] == "1.0000"
    assert iface_target["streamfold_rate"] == "1.0000"
    assert iface_target["difference"] == "0.0000"
    assert iface_target["reason"] == ""

    with out_rule3.open(newline="", encoding="utf-8") as handle:
        group_rows = list(csv.DictReader(handle))
    iface_all = next(r for r in group_rows if r["measure"] == verdict.INTERFACE and r["group"] == "all targets")
    assert iface_all["n"] == "1"
    assert iface_all["official_rate"] == "1.0"
    assert iface_all["streamfold_rate"] == "1.0"
    assert iface_all["statistic"] == "0.0"
