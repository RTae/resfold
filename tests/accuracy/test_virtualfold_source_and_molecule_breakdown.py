"""Unit and data-integrity tests for benchmarks/accuracy/virtualfold_source_and_molecule_breakdown.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import benchmarks.accuracy.virtualfold_source_and_molecule_breakdown as mod

REPO = Path(__file__).resolve().parents[2]
SOURCE_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_repeat_by_source.csv"
SOURCE_JSON = REPO / "benchmarks" / "result-data" / "virtualfold_repeat_by_source.json"
MOL_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_molecule_type_breakdown.csv"
MOL_JSON = REPO / "benchmarks" / "result-data" / "virtualfold_molecule_type_breakdown.json"
CENSUS_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_symmetry_census.csv"

SOURCE_REQUIRED_COLS = (
    "cohort",
    "n_targets",
    "pct_m1_unique",
    "pct_partial",
    "pct_m2",
    "pct_m3_4",
    "pct_m5_12",
    "pct_m_ge13",
    "pct_dedup_total",
    "median_m_given_ge2",
    "source_provenance",
)

MOL_REQUIRED_COLS = (
    "molecule_type",
    "length_bin",
    "total_assemblies",
    "inspected_assemblies",
    "sampling_mode",
    "n_exact_am",
    "n_partial_am_b1",
    "n_unique_m1",
    "pct_dedup_total",
    "pct_exact_am",
    "pct_partial_am_b1",
    "median_m_given_ge2",
)


@pytest.mark.parametrize(
    ("stoich", "expected_copies", "expected_bucket", "expected_any_repeat"),
    [
        ("A1B1", [1, 1], "m1_unique", False),
        ("A1B1C1D1E1F1G2H1I1", [1, 1, 1, 1, 1, 1, 2, 1, 1], "m1_unique", True),
        ("A1B1C1D1 E1F1G2H1I1", [1, 1, 1, 1, 1, 1, 2, 1, 1], "m1_unique", True),
        ("A6B1", [6, 1], "partial", True),
        ("A2", [2], "m2", True),
        ("A2B2C2", [2, 2, 2], "m2", True),
        ("A4B8C8", [4, 8, 8], "m3_4", True),
        ("A9B9C9", [9, 9, 9], "m5_12", True),
        ("A16", [16], "m_ge13", True),
        ("An", [], "m1_unique", False),
        ("UNK", [], "m1_unique", False),
    ],
)
def test_parse_compact_stoichiometry_and_classify_target_bucket(
    stoich: str,
    expected_copies: list[int],
    expected_bucket: str,
    expected_any_repeat: bool,
) -> None:
    copies = mod.parse_compact_stoichiometry(stoich)
    assert copies == expected_copies
    cls = mod.classify_target_bucket(copies)
    assert cls["bucket"] == expected_bucket
    assert cls["has_any_repeat"] is expected_any_repeat


def test_open_filament_an_and_summarize_repeat_cohort() -> None:
    items = [
        mod.classify_target_bucket([1, 1]),  # m1_unique
        mod.classify_target_bucket([1, 1, 1, 1, 1, 1, 2, 1, 1]),  # m1_unique, any_repeat=True
        mod.classify_target_bucket([6, 1]),  # partial
        mod.classify_target_bucket([2, 2]),  # m2
        mod.classify_target_bucket([4]),  # m3_4
        mod.classify_target_bucket([8]),  # m5_12
        mod.classify_target_bucket([], is_open_filament_an=True),  # m_ge13 (gcd_m=None)
    ]
    row = mod.summarize_repeat_cohort("TestCohort", items, source_provenance="unit-test")
    assert row["n_targets"] == 7
    assert row["n_m1_unique"] == 2
    assert row["n_partial"] == 1
    assert row["n_m2"] == 1
    assert row["n_m3_4"] == 1
    assert row["n_m5_12"] == 1
    assert row["n_m_ge13"] == 1
    assert row["n_dedup_total"] == 5
    assert row["n_any_repeat"] == 6
    pct_sum = (
        row["pct_m1_unique"]
        + row["pct_partial"]
        + row["pct_m2"]
        + row["pct_m3_4"]
        + row["pct_m5_12"]
        + row["pct_m_ge13"]
    )
    assert pct_sum == pytest.approx(100.0, abs=0.05)
    assert row["pct_dedup_total"] == pytest.approx(100.0 - row["pct_m1_unique"], abs=0.05)
    # Finite exact M values are [2, 4, 8] -> median 4.0
    assert row["median_m_given_ge2"] == pytest.approx(4.0)


def test_predictioncenter_parsers_casp15_and_casp16() -> None:
    c15_html = "<td>H1106</td><td>H1114v2</td><td>T1109o</td><td>T1104</td><td>T1192o</td>"
    assert mod.extract_casp15_multimer_base_ids(c15_html) == ["H1106", "T1109", "T1192"]

    c16_html = """
    <table>
      <tr><td>1.</td><td>T1201 *</td><td>Prot</td><td>210</td><td>A2</td><td>2024</td><td>dimer</td></tr>
      <tr><td>2.</td><td>T1207</td><td>Prot</td><td>144</td><td>A1</td><td>2024</td><td>monomer</td></tr>
      <tr><td>3.</td><td>T1249v1 *</td><td>Prot</td><td>488</td><td>A3</td><td>2024</td><td>spike PDB code 9fya</td></tr>
      <tr><td>4.</td><td>T1249v2 *</td><td>Prot</td><td>488</td><td>A3</td><td>2024</td><td>spike PDB code 9fyg</td></tr>
      <tr><td>5.</td><td>H1208</td><td>Prot</td><td>646</td><td>A1B1</td><td>2024</td><td>heterodimer</td></tr>
      <tr><td>6.</td><td>T1208s1</td><td>Prot</td><td>320</td><td>A2</td><td>2024</td><td>subunit</td></tr>
      <tr><td>7.</td><td>T1269v1</td><td>Prot</td><td>1410</td><td>An</td><td>2024</td><td>MUC5AC PDB code 9gvq</td></tr>
      <tr><td>8.</td><td>T1299</td><td>Prot</td><td>300</td><td>A4</td><td>2024 canceled</td><td>Canceled</td></tr>
      <tr><td>9.</td><td>M1211</td><td>Prot-NucA</td><td>282</td><td>A2R1</td><td>2024</td><td>protein-rna</td></tr>
    </table>
    """
    parsed = mod.parse_predictioncenter_targetlist_html(c16_html)
    oligos = mod.extract_casp16_phase1_protein_oligomers(parsed)
    assert [x["base_id"] for x in oligos] == ["H1208", "T1201", "T1249", "T1269"]
    by_id = {x["base_id"]: x for x in oligos}
    assert by_id["T1249"]["pdb_code"] == "9FYA"
    assert by_id["T1269"]["pdb_code"] == "9GVQ"
    assert by_id["T1269"]["stoichiometry"] == "An"


def test_molecule_type_nodes_and_summarize_molecule_bin() -> None:
    for mtype in (
        "Protein + DNA",
        "Protein + RNA (incl. DNA)",
        "Protein + RNA (no DNA)",
        "Protein + RNA + DNA",
        "Nucleic-acid only",
    ):
        nodes = mod.molecule_type_nodes(mtype)
        assert len(nodes) >= 1

    with pytest.raises(ValueError, match="unsupported live molecule_type"):
        mod.molecule_type_nodes("Unknown")

    # Empty bin handling
    empty_row = mod.summarize_molecule_bin(
        molecule_type="Protein + RNA + DNA",
        length_bin=">=32k",
        min_tokens=32000,
        max_tokens_excl=-1,
        total_assemblies=0,
        records=[],
    )
    assert empty_row["sampling_mode"] == "exhaustive"
    assert empty_row["inspected_assemblies"] == 0
    assert empty_row["pct_dedup_total"] == 0.0

    # Non-empty strided sample bin
    recs = [
        {
            "rcsb_id": "1AAA-1",
            "rcsb_assembly_info": {"polymer_monomer_count": 5000, "polymer_entity_count": 2, "polymer_entity_instance_count": 4},
            "rcsb_struct_symmetry": [{"kind": "Global Symmetry", "symbol": "C2", "stoichiometry": ["A2", "B2"]}],
        },
        {
            "rcsb_id": "1BBB-1",
            "rcsb_assembly_info": {"polymer_monomer_count": 5200, "polymer_entity_count": 2, "polymer_entity_instance_count": 2},
            "rcsb_struct_symmetry": [{"kind": "Global Symmetry", "symbol": "C1", "stoichiometry": ["A1", "B1"]}],
        },
    ]
    row = mod.summarize_molecule_bin(
        molecule_type="Protein + DNA",
        length_bin="<2k",
        min_tokens=1,
        max_tokens_excl=2000,
        total_assemblies=5000,
        records=recs,
    )
    assert row["sampling_mode"] == "uniform_strided_sample"
    assert row["n_exact_am"] == 1
    assert row["n_unique_m1"] == 1
    assert row["pct_dedup_total"] == pytest.approx(50.0)
    assert row["median_m_given_ge2"] == pytest.approx(2.0)


def test_write_csv_and_json_mirror_byte_identical(tmp_path: Path) -> None:
    out_csv = tmp_path / "repo" / "sample.csv"
    out_json = tmp_path / "repo" / "sample.json"
    mirror = tmp_path / "mirror"
    rows = [{"a": 1, "b": "x"}, {"a": 2, "b": "y"}]
    meta = {"rows": rows}
    mod._write_csv_and_json(rows, meta, out_csv=out_csv, out_json=out_json, mirror_dir=mirror)
    assert (mirror / "sample.csv").read_bytes() == out_csv.read_bytes()
    assert (mirror / "sample.json").read_bytes() == out_json.read_bytes()


def test_generated_repeat_by_source_and_molecule_type_files_integrity() -> None:
    if not SOURCE_CSV.is_file() or not MOL_CSV.is_file():
        pytest.skip("live source/molecule breakdown files not generated yet")

    # 1. Repeat-by-source CSV/JSON checks
    with SOURCE_CSV.open("r", encoding="utf-8", newline="") as fh:
        s_reader = csv.DictReader(fh)
        assert s_reader.fieldnames is not None
        for col in SOURCE_REQUIRED_COLS:
            assert col in s_reader.fieldnames
        s_csv_rows = list(s_reader)
    s_json = json.loads(SOURCE_JSON.read_text(encoding="utf-8"))
    assert len(s_csv_rows) == len(s_json["rows"]) == 5
    assert [r["cohort"] for r in s_json["rows"]] == [
        "FoldBench ALL",
        "FoldBench PPI",
        "CASP15 Assemblies",
        "CASP16 Oligomers",
        "RCSB PDB ≥4k",
    ]
    for r in s_json["rows"]:
        n_sum = (
            r["n_m1_unique"]
            + r["n_partial"]
            + r["n_m2"]
            + r["n_m3_4"]
            + r["n_m5_12"]
            + r["n_m_ge13"]
        )
        assert n_sum == r["n_targets"]
        assert r["n_dedup_total"] == r["n_targets"] - r["n_m1_unique"]
        pct_sum = (
            r["pct_m1_unique"]
            + r["pct_partial"]
            + r["pct_m2"]
            + r["pct_m3_4"]
            + r["pct_m5_12"]
            + r["pct_m_ge13"]
        )
        assert pct_sum == pytest.approx(100.0, abs=0.05)
        assert r["pct_dedup_total"] == pytest.approx(100.0 - r["pct_m1_unique"], abs=0.05)

    # Verify exact parity with virtualfold_public_benchmarks.csv
    assert len(s_json["public_benchmarks_parity"]) == 5
    for d in s_json["public_benchmarks_parity"]:
        assert d["delta_n"] == 0
        assert abs(float(d["delta_pct"])) <= 0.1

    # Verify CASP15 H1137 whitespace-wrapped stoichiometry parses with has_any_repeat=True (27/41 = 65.85%).
    c15_row = next(r for r in s_json["rows"] if r["cohort"] == "CASP15 Assemblies")
    assert c15_row["n_any_repeat"] == 27
    assert c15_row["pct_any_repeat"] == pytest.approx(65.85, abs=0.01)
    h1137 = next(t for t in s_json["casp15_targets"] if t["target_id"] == "H1137")
    assert h1137["copies"] == [1, 1, 1, 1, 1, 1, 2, 1, 1]
    assert h1137["has_any_repeat"] is True

    # 2. Molecule-type breakdown CSV/JSON checks
    with MOL_CSV.open("r", encoding="utf-8", newline="") as fh:
        m_reader = csv.DictReader(fh)
        assert m_reader.fieldnames is not None
        for col in MOL_REQUIRED_COLS:
            assert col in m_reader.fieldnames
        m_csv_rows = list(m_reader)
    m_json = json.loads(MOL_JSON.read_text(encoding="utf-8"))
    assert len(m_csv_rows) == len(m_json["rows"]) == 36

    for r in m_json["rows"]:
        assert r["n_exact_am"] + r["n_partial_am_b1"] + r["n_unique_m1"] == r["inspected_assemblies"]
        if r["inspected_assemblies"] > 0:
            assert r["pct_exact_am"] + r["pct_partial_am_b1"] == pytest.approx(
                r["pct_dedup_total"], abs=0.05
            )
            assert r["pct_dedup_total"] + r["pct_unique_m1"] == pytest.approx(100.0, abs=0.05)

    # Exact 0-drift parity of Protein-only against virtualfold_pdb_symmetry_census.csv
    with CENSUS_CSV.open("r", encoding="utf-8", newline="") as fh:
        census_prot = {r["length_bin"]: r for r in csv.DictReader(fh) if r["subset"] == "protein_only"}
    mol_prot = {r["length_bin"]: r for r in m_json["rows"] if r["molecule_type"] == "Protein-only"}
    assert set(mol_prot) == set(census_prot)
    for b, cr in census_prot.items():
        mr = mol_prot[b]
        assert mr["total_assemblies"] == int(cr["total_assemblies"])
        assert mr["inspected_assemblies"] == int(cr["inspected_assemblies"])
        assert mr["pct_dedup_total"] == float(cr["pct_dedup_total"])
        assert mr["median_m_given_ge2"] == float(cr["median_m_given_ge2"])

    # Partition audit: 4 disjoint classes sum to all_macromol with 0 delta (within live PDB delta)
    for pa in m_json["partition_audit"]:
        assert pa["prna_split_delta"] == 0
        assert abs(int(pa["delta_vs_all_macromol"])) <= 50
