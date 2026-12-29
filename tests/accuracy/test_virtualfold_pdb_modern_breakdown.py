"""Unit and data-integrity tests for benchmarks/accuracy/virtualfold_pdb_modern_breakdown.py."""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import benchmarks.accuracy.virtualfold_pdb_modern_breakdown as mod

REPO = Path(__file__).resolve().parents[2]
RESULT_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_modern_breakdown.csv"
RESULT_JSON = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_modern_breakdown.json"
BASE_CENSUS_CSV = REPO / "benchmarks" / "result-data" / "virtualfold_pdb_symmetry_census.csv"


def _make_record(
    rcsb_id: str,
    *,
    tokens: int,
    stoichiometry: list[str],
    symbol: str = "C2",
    release_date: str | None = "2024-06-01T00:00:00Z",
    deposit_date: str | None = "2024-01-15T00:00:00Z",
    method: str = "EM",
    pdbx_keywords: str | None = "MEMBRANE PROTEIN",
    title: str | None = "Cryo-EM structure of a tetrameric ion channel",
    entity_count: int | None = None,
    instance_count: int | None = None,
) -> dict:
    return {
        "rcsb_id": rcsb_id,
        "rcsb_assembly_info": {
            "polymer_monomer_count": tokens,
            "polymer_entity_count": entity_count,
            "polymer_entity_instance_count": instance_count,
        },
        "rcsb_struct_symmetry": [
            {
                "kind": "Global Symmetry",
                "symbol": symbol,
                "stoichiometry": stoichiometry,
            }
        ],
        "entry": {
            "rcsb_id": rcsb_id.split("-")[0],
            "rcsb_accession_info": {
                "deposit_date": deposit_date,
                "initial_release_date": release_date,
            },
            "struct": {"title": title},
            "struct_keywords": {"pdbx_keywords": pdbx_keywords},
            "rcsb_entry_info": {"experimental_method": method},
        },
    }


def test_parse_iso_year_and_normalize_keyword() -> None:
    assert mod.parse_iso_year("2024-03-11T00:00:00Z") == 2024
    assert mod.parse_iso_year("1998-04-29T00:00:00Z") == 1998
    assert mod.parse_iso_year(" 2026-01-01 ") == 2026
    assert mod.parse_iso_year(None) is None
    assert mod.parse_iso_year("") is None
    assert mod.parse_iso_year("not-a-date") is None

    assert mod.normalize_pdbx_keyword("  Membrane   Protein ") == "MEMBRANE PROTEIN"
    assert mod.normalize_pdbx_keyword("Hydrolase") == "HYDROLASE"
    assert mod.normalize_pdbx_keyword(None) == "UNCLASSIFIED"
    assert mod.normalize_pdbx_keyword("   ") == "UNCLASSIFIED"


@pytest.mark.parametrize(
    ("is_tax_viral", "keywords", "title", "expected"),
    [
        (True, "STRUCTURAL PROTEIN", "Generic protein complex", (True, "tax_10239")),
        (False, "VIRUS", "Host purified particle", (True, "keyword")),
        (False, "VIRAL PROTEIN", "Tail complex", (True, "keyword")),
        (False, "VIRUS LIKE PARTICLE", "Engineered cage", (True, "keyword")),
        (False, "STRUCTURAL PROTEIN", "Icosahedral capsid of phage Oekolampad", (True, "title")),
        (False, "IMMUNE SYSTEM", "Anti-viral antibody bound to SARS-CoV-2 spike", (True, "title")),
        # Cellular non-viral guards (must NOT be misclassified as viral)
        (False, "ANTIVIRAL PROTEIN", "Zorya anti-bacteriophage defense system ZorAB", (False, "non_viral")),
        (False, "HYDROLASE", "CRISPR-Cas phage defense complex", (False, "non_viral")),
        (False, "IMMUNE SYSTEM", "Human Fab selected by phage display", (False, "non_viral")),
        (False, "CHAPERONE", "Haemophilus influenzae GroEL chaperonin", (False, "non_viral")),
        (False, "MEMBRANE PROTEIN", "Human voltage-gated potassium channel", (False, "non_viral")),
    ],
)
def test_classify_viral_entry_taxonomy_keywords_and_anti_viral_guards(
    is_tax_viral: bool,
    keywords: str | None,
    title: str | None,
    expected: tuple[bool, str],
) -> None:
    assert mod.classify_viral_entry(
        is_tax_viral=is_tax_viral,
        pdbx_keywords=keywords,
        title=title,
    ) == expected


def test_parse_assembly_record_stoichiometry_and_redundancy() -> None:
    rec_exact = _make_record("1AAA-1", tokens=5000, stoichiometry=["A6"], symbol="C6", method="EM")
    p_exact = mod.parse_assembly_record(rec_exact, viral_tax_ids=set())
    assert p_exact["regime"] == "exact_am"
    assert p_exact["gcd_m"] == 6
    assert p_exact["redundant_frac"] == pytest.approx(5.0 / 6.0)
    assert p_exact["is_em"] is True
    assert p_exact["is_viral"] is False

    # Partial A_m + B_1 has gcd_m = 1, so exact global redundancy is conservatively 0.0.
    rec_partial = _make_record("1BBB-1", tokens=6000, stoichiometry=["A4", "B1"], symbol="C1", method="X-ray")
    p_partial = mod.parse_assembly_record(rec_partial, viral_tax_ids=set())
    assert p_partial["regime"] == "partial_am_b1"
    assert p_partial["gcd_m"] == 1
    assert p_partial["dominant_m"] == 4
    assert p_partial["redundant_frac"] == 0.0
    assert p_partial["is_em"] is False

    # Fallback when stoichiometry list is missing (reuses base census classifier).
    rec_fallback = _make_record(
        "1CCC-1",
        tokens=4200,
        stoichiometry=[],
        symbol="C4",
        entity_count=1,
        instance_count=4,
    )
    p_fb = mod.parse_assembly_record(rec_fallback, viral_tax_ids={"1CCC-1"})
    assert p_fb["regime"] == "exact_am"
    assert p_fb["gcd_m"] == 4
    assert p_fb["redundant_frac"] == pytest.approx(0.75)
    assert p_fb["is_viral"] is True
    assert p_fb["viral_reason"] == "tax_10239"


def test_build_all_datasets_exact_math_and_invariants() -> None:
    viral_tax = {"3VIR-1", "4CAP-1"}
    raw_by_bin = {
        "<2k": [
            _make_record("1S01-1", tokens=1000, stoichiometry=["A1"], symbol="C1", method="X-ray"),
            _make_record("1S02-1", tokens=1500, stoichiometry=["A2"], symbol="C2", method="X-ray"),
        ],
        "2k-4k": [
            _make_record("2S01-1", tokens=2500, stoichiometry=["A4"], symbol="C4", method="EM"),
        ],
        "4k-8k": [
            # Deposited 2022, released 2023 -> tests era_deposit vs era_release separation
            _make_record(
                "3MEM-1",
                tokens=4000,
                stoichiometry=["A4"],
                symbol="C4",
                release_date="2023-05-01T00:00:00Z",
                deposit_date="2022-11-10T00:00:00Z",
                method="EM",
                pdbx_keywords="MEMBRANE PROTEIN",
            ),
            _make_record(
                "3HYD-1",
                tokens=6000,
                stoichiometry=["A1", "B1"],
                symbol="C1",
                release_date="2024-02-01T00:00:00Z",
                deposit_date="2023-09-01T00:00:00Z",
                method="EM",
                pdbx_keywords="HYDROLASE",
            ),
            _make_record(
                "3VIR-1",
                tokens=7000,
                stoichiometry=["A6"],
                symbol="C6",
                release_date="2018-07-01T00:00:00Z",
                deposit_date="2018-01-01T00:00:00Z",
                method="X-ray",
                pdbx_keywords="VIRUS",
                title="Viral assembly",
            ),
        ],
        "8k-16k": [
            _make_record(
                "4PRT-1",
                tokens=10000,
                stoichiometry=["A5", "B1"],
                symbol="C1",
                release_date="2025-01-10T00:00:00Z",
                deposit_date="2024-06-01T00:00:00Z",
                method="EM",
                pdbx_keywords="HYDROLASE",
            ),
        ],
        "16k-32k": [
            _make_record(
                "5CHP-1",
                tokens=20000,
                stoichiometry=["A10"],
                symbol="D5",
                release_date="2024-08-15T00:00:00Z",
                deposit_date="2024-02-01T00:00:00Z",
                method="EM",
                pdbx_keywords="CHAPERONE",
            ),
        ],
        ">=32k": [
            _make_record(
                "4CAP-1",
                tokens=60000,
                stoichiometry=["A60"],
                symbol="I",
                release_date="2010-03-01T00:00:00Z",
                deposit_date="2009-12-01T00:00:00Z",
                method="X-ray",
                pdbx_keywords="VIRUS",
                title="Icosahedral capsid",
            ),
        ],
    }

    parsed_by_bin = {
        b: [mod.parse_assembly_record(r, viral_tax_ids=viral_tax) for r in recs]
        for b, recs in raw_by_bin.items()
    }
    bin_totals = {b: len(recs) for b, recs in raw_by_bin.items()}
    res = mod.build_all_datasets(bin_totals=bin_totals, parsed_by_bin=parsed_by_bin, top_keywords=5)

    # Check era_release vs era_deposit separation in 4k-8k
    rel_4k = {r["cohort"]: r for r in res["era_release"] if r["length_bin"] == "4k-8k"}
    dep_4k = {r["cohort"]: r for r in res["era_deposit"] if r["length_bin"] == "4k-8k"}
    assert rel_4k["2023-2026"]["cohort_assemblies"] == 2
    assert rel_4k["<=2022"]["cohort_assemblies"] == 1
    assert dep_4k["2023-2026"]["cohort_assemblies"] == 1
    assert dep_4k["<=2022"]["cohort_assemblies"] == 2

    # Check exact closed-form weighted redundancy for 4k-8k:
    # tokens=[4000 (M=4, rf=0.75), 6000 (M=1, rf=0.0), 7000 (M=6, rf=5/6)]
    lbr_4k = next(r for r in res["length_bin_redundancy"] if r["length_bin"] == "4k-8k")
    rf_a, rf_b, rf_c = 0.75, 0.0, 5.0 / 6.0
    l_a, l_b, l_c = 4000, 6000, 7000
    exp_mean_ge2 = (rf_a + rf_c) / 2.0
    exp_mean_all = (rf_a + rf_b + rf_c) / 3.0
    exp_tok_w = (l_a * rf_a + l_b * rf_b + l_c * rf_c) / (l_a + l_b + l_c)
    exp_mem_w = (l_a**2 * rf_a + l_b**2 * rf_b + l_c**2 * rf_c) / (l_a**2 + l_b**2 + l_c**2)
    exp_flop_w = (l_a**3 * rf_a + l_b**3 * rf_b + l_c**3 * rf_c) / (l_a**3 + l_b**3 + l_c**3)

    assert lbr_4k["mean_redundant_frac_given_ge2"] == pytest.approx(exp_mean_ge2, abs=1e-4)
    assert lbr_4k["median_redundant_frac_given_ge2"] == pytest.approx(exp_mean_ge2, abs=1e-4)
    assert lbr_4k["mean_redundant_frac_all"] == pytest.approx(exp_mean_all, abs=1e-4)
    assert lbr_4k["median_redundant_frac_all"] == pytest.approx(0.75, abs=1e-4)
    assert lbr_4k["token_weighted_redundant_frac_all"] == pytest.approx(exp_tok_w, abs=1e-4)
    assert lbr_4k["pair_mem_weighted_redundant_frac_all"] == pytest.approx(exp_mem_w, abs=1e-4)
    assert lbr_4k["flop_weighted_redundant_frac_all"] == pytest.approx(exp_flop_w, abs=1e-4)

    # Viral entries must be excluded from non_viral_top_keywords.
    top_kws = {r["cohort"]: r["cohort_assemblies"] for r in res["non_viral_top_keywords"]}
    assert "VIRUS" not in top_kws
    assert top_kws == {"HYDROLASE": 2, "MEMBRANE PROTEIN": 1, "CHAPERONE": 1}

    # Audit counts must sum cleanly.
    audit = res["audit_counts"]
    assert audit["total_ge4k_assemblies"] == 6
    assert audit["n_viral_total"] == 2
    assert audit["n_non_viral_total"] == 4
    assert audit["n_viral_tax_10239"] == 2


def test_generated_result_data_files_integrity_and_parity() -> None:
    if not RESULT_CSV.is_file() or not RESULT_JSON.is_file():
        pytest.skip("live RCSB breakdown output files not generated yet")

    with RESULT_CSV.open("r", encoding="utf-8", newline="") as fh:
        csv_rows = list(csv.DictReader(fh))
    data = json.loads(RESULT_JSON.read_text(encoding="utf-8"))

    assert len(csv_rows) == len(data["rows"])
    assert len(csv_rows) > 0

    # Every cell must be non-empty and row partitions must add up exactly.
    for row in data["rows"]:
        assert row["n_exact_am"] + row["n_partial_am_b1"] + row["n_unique_m1"] == row["cohort_assemblies"]
        if row["cohort_assemblies"] > 0:
            assert row["pct_exact_am"] + row["pct_partial_am_b1"] == pytest.approx(
                row["pct_dedup_total"], abs=0.05
            )
            assert row["pct_dedup_total"] + row["pct_unique_m1"] == pytest.approx(100.0, abs=0.05)
        for frac_key in (
            "median_redundant_frac_given_ge2",
            "mean_redundant_frac_given_ge2",
            "median_redundant_frac_all",
            "mean_redundant_frac_all",
            "token_weighted_redundant_frac_all",
            "pair_mem_weighted_redundant_frac_all",
            "flop_weighted_redundant_frac_all",
        ):
            assert 0.0 <= float(row[frac_key]) <= 1.0

    # Check exact partition sums for era_release, biology_viral, and biology_modern_cross on >=4k bins.
    ge4k_bins = ("4k-8k", "8k-16k", "16k-32k", ">=32k", ">=4k_all")
    audit = data["audit_counts"]
    assert audit["n_non_viral_total"] + audit["n_viral_total"] == audit["total_ge4k_assemblies"]

    for b in ge4k_bins:
        bio = {r["cohort"]: r for r in data["biology_viral"] if r["length_bin"] == b}
        rel = {r["cohort"]: r for r in data["era_release"] if r["length_bin"] == b}
        assert bio["non_viral"]["cohort_assemblies"] + bio["viral"]["cohort_assemblies"] == rel["all_time"]["cohort_assemblies"]
        assert (
            rel["2023-2026"]["cohort_assemblies"] + rel["<=2022"]["cohort_assemblies"]
            <= rel["all_time"]["cohort_assemblies"]
        )

    # All 6 length bins plus >=4k_all must be present in length_bin_redundancy.
    lbr_bins = [r["length_bin"] for r in data["length_bin_redundancy"]]
    assert lbr_bins == ["<2k", "2k-4k", "4k-8k", "8k-16k", "16k-32k", ">=32k", ">=4k_all"]

    # Sanity-check against committed base census (>=4k totals should be close or identical).
    if BASE_CENSUS_CSV.is_file():
        with BASE_CENSUS_CSV.open("r", encoding="utf-8", newline="") as fh:
            base_prot = {
                r["length_bin"]: r
                for r in csv.DictReader(fh)
                if r["subset"] == "protein_only" and r["sampling_mode"] == "exhaustive"
            }
        lbr_by_bin = {r["length_bin"]: r for r in data["length_bin_redundancy"]}
        for b, base_row in base_prot.items():
            # Live PDB grows slightly week-over-week; exhaustive count must stay within 5% of base census.
            base_n = int(base_row["total_assemblies"])
            new_n = int(lbr_by_bin[b]["cohort_assemblies"])
            assert abs(new_n - base_n) <= max(50, int(0.05 * base_n))
