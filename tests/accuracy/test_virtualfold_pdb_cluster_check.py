"""Unit and data-integrity tests for benchmarks/accuracy/virtualfold_pdb_cluster_check.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import benchmarks.accuracy.virtualfold_pdb_cluster_check as mod

REPO = Path(__file__).resolve().parents[2]
RESULT_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_cluster_check.csv"
RESULT_JSON = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_cluster_check.json"

REQUIRED_COLUMNS = (
    "identity_cutoff",
    "cluster_mode",
    "cohort",
    "length_bin",
    "raw_assemblies",
    "clustered_assemblies",
    "reduction_ratio",
    "n_exact_am",
    "n_partial_am_b1",
    "n_unique_m1",
    "pct_exact_am",
    "pct_partial_am_b1",
    "pct_dedup_total",
    "pct_unique_m1",
    "median_m_given_ge2",
    "p75_m_given_ge2",
    "p90_m_given_ge2",
    "flop_weighted_redundant_frac_all",
    "missing_cluster_assemblies",
)


def _make_cluster_record(
    rcsb_id: str,
    *,
    tokens: int,
    stoichiometry: list[str],
    entities: list[dict],
    gen: list[dict],
    symbol: str = "C4",
    release_date: str = "2024-04-01T00:00:00Z",
    deposit_date: str = "2024-01-01T00:00:00Z",
    method: str = "EM",
    pdbx_keywords: str = "MEMBRANE PROTEIN",
    title: str = "Cryo-EM structure of a tetrameric complex",
    instance_count: int | None = None,
) -> dict:
    entry_id = rcsb_id.split("-")[0]
    return {
        "rcsb_id": rcsb_id,
        "rcsb_assembly_info": {
            "polymer_monomer_count": tokens,
            "polymer_entity_count": len(entities),
            "polymer_entity_instance_count": instance_count,
        },
        "rcsb_struct_symmetry": [
            {
                "kind": "Global Symmetry",
                "symbol": symbol,
                "stoichiometry": stoichiometry,
            }
        ],
        "pdbx_struct_assembly_gen": gen,
        "entry": {
            "rcsb_id": entry_id,
            "rcsb_accession_info": {
                "deposit_date": deposit_date,
                "initial_release_date": release_date,
            },
            "struct": {"title": title},
            "struct_keywords": {"pdbx_keywords": pdbx_keywords},
            "rcsb_entry_info": {"experimental_method": method},
            "polymer_entities": entities,
        },
    }


def _entity(
    eid: str,
    asym_ids: list[str],
    *,
    g30: str | None,
    g70: str | None,
) -> dict:
    memberships = [
        {"aggregation_method": "matching_uniprot_accession", "group_id": "P12345", "similarity_cutoff": None},
        {"aggregation_method": "sequence_identity", "group_id": "999_100", "similarity_cutoff": 100.0},
    ]
    if g70 is not None:
        memberships.append(
            {"aggregation_method": "sequence_identity", "group_id": g70, "similarity_cutoff": 70.0}
        )
    if g30 is not None:
        memberships.append(
            {"aggregation_method": "sequence_identity", "group_id": g30, "similarity_cutoff": 30.0}
        )
    return {
        "rcsb_polymer_entity_container_identifiers": {"entity_id": eid, "asym_ids": asym_ids},
        "rcsb_polymer_entity_group_membership": memberships,
    }


@pytest.mark.parametrize(
    ("expr", "expected"),
    [
        (None, 1),
        ("", 1),
        ("1", 1),
        ("P", 1),
        ("1,2,3", 3),
        ("1-60", 60),
        ("60-1", 60),
        ("(1,2,5-10)", 8),
        ("(1-60)(61-62)", 120),
        ("(1,2)(3-5)(X0)", 6),
    ],
)
def test_count_oper_expression_mmcif_forms(expr: str | None, expected: int) -> None:
    assert mod.count_oper_expression(expr) == expected


def test_extract_entity_cluster_maps_and_missing_cluster_fallback() -> None:
    entry = {
        "rcsb_id": "7XYZ",
        "polymer_entities": [
            _entity("1", ["A", "B"], g30="44_30", g70="150_70"),
            _entity("2", ["C"], g30=None, g70="200_70"),
        ],
    }
    asym_to_ent, clusters_by_t, missing_by_t, all_eids = mod.extract_entity_cluster_maps(entry)
    assert asym_to_ent == {"A": "1", "B": "1", "C": "2"}
    assert all_eids == ["1", "2"]
    assert clusters_by_t[70] == {"1": "150_70", "2": "200_70"}
    assert clusters_by_t[30] == {"1": "44_30", "2": "UNCLUSTERED:7XYZ_2"}
    assert missing_by_t[70] == set()
    assert missing_by_t[30] == {"2"}

    # Non-polymer chains (D, E) in assembly_gen must be ignored cleanly.
    copies, fallback = mod.compute_assembly_entity_copies(
        {"pdbx_struct_assembly_gen": [{"asym_id_list": ["A", "B", "D", "E"], "oper_expression": "1,2"}]},
        asym_to_ent,
        all_eids,
    )
    assert fallback is False
    assert copies == {"1": 4}


def test_stoichiometry_vs_subunit_set_signatures_and_entity_order_invariance() -> None:
    # Apo and holo structures of the same A4B2 complex with reversed entity numbering.
    apo = _make_cluster_record(
        "1APO-1",
        tokens=5000,
        stoichiometry=["A4", "B2"],
        symbol="C2",
        entities=[
            _entity("1", ["A", "B"], g30="10_30", g70="100_70"),
            _entity("2", ["C"], g30="20_30", g70="200_70"),
        ],
        gen=[{"asym_id_list": ["A", "B", "C"], "oper_expression": "1,2"}],
        instance_count=6,
    )
    holo = _make_cluster_record(
        "8HOL-1",
        tokens=5050,
        stoichiometry=["A4", "B2"],
        symbol="C2",
        entities=[
            _entity("1", ["X", "Y"], g30="20_30", g70="200_70"),
            _entity("2", ["P", "Q", "R", "S"], g30="10_30", g70="100_70"),
        ],
        gen=[{"asym_id_list": ["X", "Y", "P", "Q", "R", "S"], "oper_expression": "1"}],
        instance_count=6,
    )
    # Stoichiometric variant A2B2 of the same subunit family.
    variant = _make_cluster_record(
        "9VAR-1",
        tokens=4100,
        stoichiometry=["A2", "B2"],
        symbol="C2",
        entities=[
            _entity("1", ["A", "B"], g30="10_30", g70="100_70"),
            _entity("2", ["C", "D"], g30="20_30", g70="200_70"),
        ],
        gen=[{"asym_id_list": ["A", "B", "C", "D"], "oper_expression": "1"}],
        instance_count=4,
    )
    # Paralog heterocomplex A6B6 sharing the same 30% cluster vs homododecamer A12.
    paralog = _make_cluster_record(
        "5PAR-1",
        tokens=6000,
        stoichiometry=["A6", "B6"],
        symbol="D3",
        entities=[
            _entity("1", ["A"], g30="10_30", g70="101_70"),
            _entity("2", ["B"], g30="10_30", g70="102_70"),
        ],
        gen=[{"asym_id_list": ["A", "B"], "oper_expression": "1-6"}],
        instance_count=12,
    )
    homo12 = _make_cluster_record(
        "6HOM-1",
        tokens=6000,
        stoichiometry=["A12"],
        symbol="D6",
        entities=[_entity("1", ["A"], g30="10_30", g70="101_70")],
        gen=[{"asym_id_list": ["A"], "oper_expression": "1-12"}],
        instance_count=12,
    )

    p_apo = mod.parse_clustered_assembly_record(apo, viral_tax_ids=set())
    p_holo = mod.parse_clustered_assembly_record(holo, viral_tax_ids=set())
    p_var = mod.parse_clustered_assembly_record(variant, viral_tax_ids=set())
    p_par = mod.parse_clustered_assembly_record(paralog, viral_tax_ids=set())
    p_hom = mod.parse_clustered_assembly_record(homo12, viral_tax_ids=set())

    assert p_apo["instance_count_matches"] is True
    assert p_holo["instance_count_matches"] is True
    assert p_apo["stoich_sig"][30] == p_holo["stoich_sig"][30] == (("10_30", 4), ("20_30", 2))
    assert p_apo["stoich_sig"][70] == p_holo["stoich_sig"][70] == (("100_70", 4), ("200_70", 2))
    # Variant differs in stoichiometry_cluster but merges in subunit_set_cluster.
    assert p_var["stoich_sig"][30] != p_apo["stoich_sig"][30]
    assert p_var["subunit_sig"][30] == p_apo["subunit_sig"][30] == ("10_30", "20_30")
    # Paralog A6B6 stays distinct from homo A12 in stoichiometry_cluster, merges in subunit_set_cluster.
    assert p_par["stoich_sig"][30] == (("10_30", 6), ("10_30", 6))
    assert p_hom["stoich_sig"][30] == (("10_30", 12),)
    assert p_par["subunit_sig"][30] == p_hom["subunit_sig"][30] == ("10_30",)


def test_tie_breaking_and_uniform_cluster_expectation() -> None:
    m_sym = mod.parse_clustered_assembly_record(
        _make_cluster_record(
            "1AAA-1",
            tokens=5000,
            stoichiometry=["A4"],
            symbol="C4",
            entities=[_entity("1", ["A", "B", "C", "D"], g30="7_30", g70="77_70")],
            gen=[{"asym_id_list": ["A", "B", "C", "D"], "oper_expression": "1"}],
            instance_count=4,
        ),
        viral_tax_ids=set(),
    )
    m_asym = mod.parse_clustered_assembly_record(
        _make_cluster_record(
            "9ZZZ-1",
            tokens=6000,
            stoichiometry=["A1"],
            symbol="C1",
            entities=[_entity("1", ["A"], g30="7_30", g70="77_70")],
            gen=[{"asym_id_list": ["A"], "oper_expression": "1"}],
            instance_count=1,
        ),
        viral_tax_ids=set(),
    )
    items = [m_asym, m_sym]
    reps_first, groups = mod.select_cluster_representatives(
        items, identity_cutoff=30, cluster_mode="subunit_set_cluster", tie_break="lex_first"
    )
    reps_last, _ = mod.select_cluster_representatives(
        items, identity_cutoff=30, cluster_mode="subunit_set_cluster", tie_break="lex_last"
    )
    assert [r["rcsb_id"] for r in reps_first] == ["1AAA-1"]
    assert [r["rcsb_id"] for r in reps_last] == ["9ZZZ-1"]

    exp = mod.compute_uniform_cluster_expectation(groups)
    assert exp["pct_exact_am"] == pytest.approx(50.0)
    assert exp["pct_partial_am_b1"] == pytest.approx(0.0)
    assert exp["pct_dedup_total"] == pytest.approx(50.0)
    assert exp["pct_unique_m1"] == pytest.approx(50.0)
    assert exp["mean_redundant_frac_all"] == pytest.approx(0.375)
    assert exp["median_cluster_median_m_given_ge2"] == pytest.approx(4.0)


def test_build_cluster_report_end_to_end_exact_math() -> None:
    viral_tax = {"6VIR-1"}
    raw_by_bin = {
        "4k-8k": [
            # Duplicate apo/holo tetramers in 4k-8k -> 2 raw collapse to 1 cluster at both 70% and 30%
            _make_cluster_record(
                "2RYR-1",
                tokens=5000,
                stoichiometry=["A4"],
                symbol="C4",
                release_date="2024-02-01T00:00:00Z",
                entities=[_entity("1", ["A", "B", "C", "D"], g30="1_30", g70="1_70")],
                gen=[{"asym_id_list": ["A", "B", "C", "D"], "oper_expression": "1"}],
                instance_count=4,
            ),
            _make_cluster_record(
                "8RYR-1",
                tokens=5100,
                stoichiometry=["A4"],
                symbol="C4",
                release_date="2025-02-01T00:00:00Z",
                entities=[_entity("1", ["A", "B", "C", "D"], g30="1_30", g70="1_70")],
                gen=[{"asym_id_list": ["A", "B", "C", "D"], "oper_expression": "1"}],
                instance_count=4,
            ),
            # Missing cluster entity -> stays unique, counted in missing_cluster_assemblies
            _make_cluster_record(
                "7MIS-1",
                tokens=6000,
                stoichiometry=["A1", "B1"],
                symbol="C1",
                release_date="2024-05-01T00:00:00Z",
                entities=[
                    _entity("1", ["A"], g30=None, g70=None),
                    _entity("2", ["B"], g30="2_30", g70="2_70"),
                ],
                gen=[{"asym_id_list": ["A", "B"], "oper_expression": "1"}],
                instance_count=2,
            ),
        ],
        "8k-16k": [
            # Stoichiometric variant of 1_30 (octamer A8) -> separate in stoichiometry_cluster, merges in subunit_set_cluster
            _make_cluster_record(
                "9RYR-1",
                tokens=10000,
                stoichiometry=["A8"],
                symbol="C8",
                release_date="2024-08-01T00:00:00Z",
                entities=[_entity("1", ["A"], g30="1_30", g70="1_70")],
                gen=[{"asym_id_list": ["A"], "oper_expression": "1-8"}],
                instance_count=8,
            ),
        ],
        "16k-32k": [],
        ">=32k": [
            _make_cluster_record(
                "6VIR-1",
                tokens=40000,
                stoichiometry=["A60"],
                symbol="I",
                release_date="2019-01-01T00:00:00Z",
                pdbx_keywords="VIRUS",
                title="Icosahedral capsid",
                entities=[_entity("1", ["A"], g30="9_30", g70="9_70")],
                gen=[{"asym_id_list": ["A"], "oper_expression": "1-60"}],
                instance_count=60,
            ),
        ],
    }

    parsed_by_bin = {
        b: [mod.parse_clustered_assembly_record(r, viral_tax_ids=viral_tax) for r in recs]
        for b, recs in raw_by_bin.items()
    }
    report = mod.build_cluster_report(parsed_by_bin=parsed_by_bin)
    rows = report["rows"]
    assert len(rows) == 45  # 5 (unclustered + 2 cutoffs * 2 modes) * 9 cohorts

    by_key = {(r["identity_cutoff"], r["cluster_mode"], r["cohort"], r["length_bin"]): r for r in rows}

    # Unclustered >=4k_all has 5 raw assemblies; stoichiometry_cluster 30% has 4 (2RYR+8RYR merge);
    # subunit_set_cluster 30% has 3 (2RYR+8RYR+9RYR merge).
    u_all = by_key[("none", "unclustered", "all_time", ">=4k_all")]
    s30_all = by_key[("30", "stoichiometry_cluster", "all_time", ">=4k_all")]
    u30_all = by_key[("30", "subunit_set_cluster", "all_time", ">=4k_all")]

    assert u_all["raw_assemblies"] == 5 and u_all["clustered_assemblies"] == 5
    assert s30_all["raw_assemblies"] == 5 and s30_all["clustered_assemblies"] == 4
    assert s30_all["reduction_ratio"] == pytest.approx(1.25)
    assert s30_all["n_exact_am"] == 3 and s30_all["n_unique_m1"] == 1
    assert s30_all["pct_dedup_total"] == pytest.approx(75.0)
    assert s30_all["median_m_given_ge2"] == pytest.approx(8.0)  # sorted [4, 8, 60]
    assert s30_all["missing_cluster_assemblies"] == 1

    assert u30_all["raw_assemblies"] == 5 and u30_all["clustered_assemblies"] == 3
    assert u30_all["n_exact_am"] == 2 and u30_all["n_unique_m1"] == 1  # reps: 2RYR (M=4), 6VIR (M=60), 7MIS (M=1)
    assert u30_all["median_m_given_ge2"] == pytest.approx(32.0)  # median of [4, 60]

    # Exact FLOP-weighted redundant fraction for u30_all:
    # 2RYR (5000, 0.75), 6VIR (40000, 59/60), 7MIS (6000, 0.0)
    exp_flop = (5000**3 * 0.75 + 40000**3 * (59.0 / 60.0) + 6000**3 * 0.0) / (
        5000**3 + 40000**3 + 6000**3
    )
    assert u30_all["flop_weighted_redundant_frac_all"] == pytest.approx(exp_flop, abs=1e-4)

    audit = report["audit_counts"]
    assert audit["total_ge4k_assemblies"] == 5
    assert audit["n_instance_count_mismatch"] == 0
    assert audit["missing_cluster_entities_count_30"] == 1
    assert audit["missing_cluster_assemblies_count_30"] == 1


def test_generated_cluster_check_files_integrity_and_parity() -> None:
    if not RESULT_CSV.is_file() or not RESULT_JSON.is_file():
        pytest.skip("live RCSB cluster check output files not generated yet")

    with RESULT_CSV.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        assert reader.fieldnames is not None
        for col in REQUIRED_COLUMNS:
            assert col in reader.fieldnames, f"missing required column {col}"
        csv_rows = list(reader)

    data = json.loads(RESULT_JSON.read_text(encoding="utf-8"))
    assert len(csv_rows) == len(data["rows"]) == 45

    # Verify per-row partition invariants and clustering monotonicity (subunit <= stoich <= raw).
    by_key = {(r["identity_cutoff"], r["cluster_mode"], r["cohort"], r["length_bin"]): r for r in data["rows"]}
    for r in data["rows"]:
        assert r["n_exact_am"] + r["n_partial_am_b1"] + r["n_unique_m1"] == r["clustered_assemblies"]
        assert 0 < r["clustered_assemblies"] <= r["raw_assemblies"]
        assert r["pct_exact_am"] + r["pct_partial_am_b1"] == pytest.approx(r["pct_dedup_total"], abs=0.05)
        assert r["pct_dedup_total"] + r["pct_unique_m1"] == pytest.approx(100.0, abs=0.05)
        assert 0.0 <= float(r["flop_weighted_redundant_frac_all"]) <= 1.0

    for cutoff in ("70", "30"):
        for cohort, bname in (
            ("all_time", ">=4k_all"),
            ("all_time", "4k-8k"),
            ("all_time", "8k-16k"),
            ("all_time", "16k-32k"),
            ("all_time", ">=32k"),
            ("non_viral", ">=4k_all"),
            ("viral", ">=4k_all"),
            ("2023-2026", ">=4k_all"),
            ("non_viral_2023_2026", ">=4k_all"),
        ):
            r_raw = by_key[("none", "unclustered", cohort, bname)]
            r_sto = by_key[(cutoff, "stoichiometry_cluster", cohort, bname)]
            r_sub = by_key[(cutoff, "subunit_set_cluster", cohort, bname)]
            assert r_sub["clustered_assemblies"] <= r_sto["clustered_assemblies"] <= r_raw["raw_assemblies"]

    # Baseline parity check should exist and have tiny or zero delta vs modern_breakdown.csv.
    parity = data["baseline_parity_check"]
    assert len(parity["deltas"]) == 9
    for d in parity["deltas"]:
        assert abs(int(d["delta_assemblies"])) <= 50
