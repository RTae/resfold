#!/usr/bin/env python3
"""Reproducible 0-GPU repeat-by-source and molecule-type breakdown for VirtualFold.

Produces two audited CSV/JSON datasets without modifying any existing census scripts:

  1. ``benchmarks/result-data/virtualfold_repeat_by_source.{csv,json}``:
     Exact repeat-count (``M``) distribution (``M=1`` unique, partial ``A_m+B_1``, ``M=2``,
     ``M=3-4``, ``M=5-12``, ``M>=13``, ``pct_dedup_total``, ``median_m_given_ge2``) across all 5
     cohorts from ``benchmarks/result-data/virtualfold_public_benchmarks.csv``:
       - ``FoldBench ALL`` (``n = 1,519``, official FoldBench targets via RCSB PDB assembly 1)
       - ``FoldBench PPI`` (``n = 237``, FoldBench ``interface_protein_protein`` via RCSB asm 1)
       - ``CASP15 Assemblies`` (``n = 41``, official PredictionCenter CASP15 multimer targets)
       - ``CASP16 Oligomers`` (``n = 40``, official PredictionCenter CASP16 Phase-1 protein oligomers)
       - ``RCSB PDB ≥4k`` (``n = 12,750``, aggregated directly from
         ``virtualfold_pdb_symmetry_census.csv`` and ``virtualfold_pdb_modern_breakdown.json``)

  2. ``benchmarks/result-data/virtualfold_molecule_type_breakdown.{csv,json}``:
     Repeated-chain share across all 6 length bins (``<2k`` through ``>=32k``, 100% exhaustive at
     ``>=4k`` and 2,000 deterministic strided sample where bin total exceeds 2,000 below ``4k``),
     partitioning all PDB biological assemblies cleanly by molecule type:
       - ``Protein-only`` (reused verbatim from ``virtualfold_pdb_symmetry_census.csv``, 0 drift)
       - ``Protein + DNA`` (protein >= 1, DNA >= 1, RNA == 0)
       - ``Protein + RNA (incl. DNA)`` (protein >= 1, RNA >= 1; also broken down into
         ``Protein + RNA (no DNA)`` and ``Protein + RNA + DNA``)
       - ``Nucleic-acid only`` (protein == 0)
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import html
import json
import re
import shutil
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.accuracy.virtualfold_pdb_modern_breakdown import (  # noqa: E402
    _build_ssl_context,
    _http_json,
    rcsb_fetch_assembly_ids,
)
from benchmarks.accuracy.virtualfold_pdb_symmetry_census import (  # noqa: E402
    GRAPHQL_URL,
    LENGTH_BINS,
    _length_nodes,
    _quantile,
    classify_assembly_stoichiometry,
    parse_stoichiometry_copies,
)

USER_AGENT = "virtualfold-source-molecule-breakdown/1 (python urllib)"
CASP15_RESULTS_URL = "https://predictioncenter.org/casp15/results.cgi?tr_type=multimer"
CASP15_TARGETLIST_URL = "https://predictioncenter.org/casp15/targetlist.cgi"
CASP16_TARGETLIST_URL = "https://predictioncenter.org/casp16/targetlist.cgi"

GRAPHQL_QUERY_STOICH = """query($ids: [String!]!) {
  assemblies(assembly_ids: $ids) {
    rcsb_id
    rcsb_assembly_info {
      polymer_monomer_count
      polymer_entity_count
      polymer_entity_count_protein
      polymer_entity_count_DNA
      polymer_entity_count_RNA
      polymer_entity_count_nucleic_acid
      polymer_entity_instance_count
    }
    rcsb_struct_symmetry {
      kind
      symbol
      stoichiometry
    }
  }
}"""

_STOICH_PAIR_RE = re.compile(r"([A-Za-z]+)(\d+)")
_PDB_CODE_RE = re.compile(r"\bPDB\s+code\s+([0-9][A-Za-z0-9]{3})\b", re.IGNORECASE)
_TR_RE = re.compile(r"<tr[^>]*>(.*?)</tr>", re.S | re.I)
_TD_RE = re.compile(r"<td[^>]*>(.*?)</td>", re.S | re.I)
_TAG_RE = re.compile(r"<[^>]+>")


def _http_text(url: str, *, timeout: float = 30.0, retries: int = 4, ssl_ctx: ssl.SSLContext | None = None) -> str:
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    ctx = ssl_ctx if ssl_ctx is not None else _build_ssl_context()
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                return resp.read().decode("utf-8", errors="replace")
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            last_exc = exc
            if attempt + 1 >= retries:
                break
            time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def rcsb_fetch_stoich_graphql(
    assembly_ids: list[str],
    *,
    batch_size: int = 350,
    max_workers: int = 4,
    ssl_ctx: ssl.SSLContext | None = None,
) -> list[dict[str, Any]]:
    if not assembly_ids:
        return []
    chunks = [assembly_ids[i : i + batch_size] for i in range(0, len(assembly_ids), batch_size)]

    def _fetch_chunk(chunk: list[str]) -> list[dict[str, Any]]:
        data = _http_json(
            GRAPHQL_URL,
            {"query": GRAPHQL_QUERY_STOICH, "variables": {"ids": chunk}},
            ssl_ctx=ssl_ctx,
        )
        if data.get("errors"):
            raise RuntimeError(f"RCSB GraphQL returned errors: {data['errors'][:2]}")
        items = (data.get("data") or {}).get("assemblies") or []
        return [x for x in items if x is not None]

    if max_workers <= 1 or len(chunks) == 1:
        out: list[dict[str, Any]] = []
        for c in chunks:
            out.extend(_fetch_chunk(c))
        return out

    ordered: list[list[dict[str, Any]]] = [[] for _ in chunks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_chunk, c): idx for idx, c in enumerate(chunks)}
        for fut in concurrent.futures.as_completed(futs):
            ordered[futs[fut]] = fut.result()

    out = []
    for part in ordered:
        out.extend(part)
    return out


def parse_compact_stoichiometry(stoich: str | None) -> list[int]:
    """Parse compact PredictionCenter stoichiometry strings like ``A9B9C9`` or ``A1B1C1D1 E1F1G2H1I1``."""
    s = re.sub(r"\s+", "", stoich or "")
    if not s or s.upper() in {"UNK", "AN", "-"}:
        return []
    pairs = _STOICH_PAIR_RE.findall(s)
    if not pairs or "".join(f"{a}{b}" for a, b in pairs) != s:
        return []
    return [int(b) for _, b in pairs]


def classify_target_bucket(
    copies: list[int],
    *,
    entity_count: int | None = None,
    instance_count: int | None = None,
    is_open_filament_an: bool = False,
) -> dict[str, Any]:
    """Classify one target/assembly into one of 6 mutually exclusive M buckets.

    Buckets:
      - ``"m1_unique"``: ``unique_m1`` (no repeated-chain deduplication)
      - ``"partial"``: ``partial_am_b1`` (``gcd == 1``, repeated-chain fraction ``>= 50%``)
      - ``"m2"``: ``exact_am`` with ``gcd_m == 2``
      - ``"m3_4"``: ``exact_am`` with ``3 <= gcd_m <= 4``
      - ``"m5_12"``: ``exact_am`` with ``5 <= gcd_m <= 12``
      - ``"m_ge13"``: ``exact_am`` with ``gcd_m >= 13`` (or open filamentous homooligomer ``An``)
    """
    if is_open_filament_an and not copies:
        return {
            "regime": "exact_am",
            "gcd_m": None,
            "bucket": "m_ge13",
            "has_any_repeat": True,
        }

    cls = classify_assembly_stoichiometry(
        copies,
        entity_count=entity_count,
        instance_count=instance_count,
    )
    regime = str(cls["regime"])
    gcd_m = int(cls["gcd_m"])
    has_any_repeat = any(c >= 2 for c in copies) or (regime != "unique_m1")

    if regime == "unique_m1":
        bucket = "m1_unique"
    elif regime == "partial_am_b1":
        bucket = "partial"
    elif gcd_m == 2:
        bucket = "m2"
    elif 3 <= gcd_m <= 4:
        bucket = "m3_4"
    elif 5 <= gcd_m <= 12:
        bucket = "m5_12"
    else:
        bucket = "m_ge13"

    return {
        "regime": regime,
        "gcd_m": gcd_m,
        "bucket": bucket,
        "has_any_repeat": has_any_repeat,
    }


def summarize_repeat_cohort(
    cohort: str,
    classified: list[dict[str, Any]],
    *,
    source_provenance: str,
) -> dict[str, Any]:
    """Aggregate classified targets into one repeat-by-source summary row."""
    n = len(classified)
    denom = max(1, n)
    counts = {
        "m1_unique": 0,
        "partial": 0,
        "m2": 0,
        "m3_4": 0,
        "m5_12": 0,
        "m_ge13": 0,
    }
    gcd_ms_ge2: list[int] = []
    n_any_repeat = 0

    for item in classified:
        counts[item["bucket"]] += 1
        if item.get("has_any_repeat"):
            n_any_repeat += 1
        if item["regime"] == "exact_am" and item["gcd_m"] is not None and int(item["gcd_m"]) >= 2:
            gcd_ms_ge2.append(int(item["gcd_m"]))

    gcd_ms_ge2.sort()
    n_dedup = n - counts["m1_unique"]

    return {
        "cohort": cohort,
        "n_targets": n,
        "n_m1_unique": counts["m1_unique"],
        "n_partial": counts["partial"],
        "n_m2": counts["m2"],
        "n_m3_4": counts["m3_4"],
        "n_m5_12": counts["m5_12"],
        "n_m_ge13": counts["m_ge13"],
        "n_dedup_total": n_dedup,
        "n_any_repeat": n_any_repeat,
        "pct_m1_unique": round(100.0 * counts["m1_unique"] / denom, 2),
        "pct_partial": round(100.0 * counts["partial"] / denom, 2),
        "pct_m2": round(100.0 * counts["m2"] / denom, 2),
        "pct_m3_4": round(100.0 * counts["m3_4"] / denom, 2),
        "pct_m5_12": round(100.0 * counts["m5_12"] / denom, 2),
        "pct_m_ge13": round(100.0 * counts["m_ge13"] / denom, 2),
        "pct_dedup_total": round(100.0 * n_dedup / denom, 2),
        "pct_any_repeat": round(100.0 * n_any_repeat / denom, 2),
        "median_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.50), 2),
        "source_provenance": source_provenance,
    }


def classify_graphql_assembly(rec: dict[str, Any]) -> dict[str, Any]:
    info = rec.get("rcsb_assembly_info") or {}
    syms = rec.get("rcsb_struct_symmetry") or []
    global_sym = next((s for s in syms if s.get("kind") == "Global Symmetry"), None)
    copies = parse_stoichiometry_copies(global_sym.get("stoichiometry") if global_sym else None)
    cls = classify_target_bucket(
        copies,
        entity_count=info.get("polymer_entity_count"),
        instance_count=info.get("polymer_entity_instance_count"),
    )
    cls["rcsb_id"] = str(rec.get("rcsb_id") or "")
    cls["tokens"] = int(info.get("polymer_monomer_count") or 0)
    cls["instance_count"] = int(info.get("polymer_entity_instance_count") or 0)
    return cls


def parse_predictioncenter_targetlist_html(raw_html: str) -> list[dict[str, Any]]:
    """Parse PredictionCenter ``targetlist.cgi`` HTML table rows into normalized dicts."""
    out: list[dict[str, Any]] = []
    for tr in _TR_RE.findall(raw_html):
        tds = [" ".join(html.unescape(_TAG_RE.sub(" ", td)).split()) for td in _TD_RE.findall(tr)]
        if len(tds) < 6:
            continue
        m = re.match(r"^([A-Z]\d{4}(?:s\d+|v\d+|o)?)\b", tds[1])
        if m is None:
            continue
        tid = m.group(1)
        row_txt = " ".join(tds)
        canceled = "canceled" in row_txt.lower()
        length_digits = re.sub(r"[^0-9]", "", tds[3])
        length = int(length_digits) if length_digits else 0
        stoich = tds[4].strip()
        desc = tds[-1]
        pdb_m = _PDB_CODE_RE.search(desc)
        out.append(
            {
                "target_id": tid,
                "canceled": canceled,
                "category": tds[2].strip(),
                "length": length,
                "stoichiometry": stoich,
                "pdb_code": pdb_m.group(1).upper() if pdb_m else None,
                "description": desc,
            }
        )
    return out


def extract_casp15_multimer_base_ids(results_html: str) -> list[str]:
    """Extract the 41 base assembly target IDs (``H11xx`` and ``T11xxo`` -> ``T11xx``) from CASP15 results."""
    raw_tids = set(re.findall(r"\b(H11\d\d|T11\d\do)\b", results_html))
    base_ids: set[str] = set()
    for tid in raw_tids:
        base_ids.add(tid[:-1] if tid.endswith("o") else tid)
    return sorted(base_ids)


def extract_casp16_phase1_protein_oligomers(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Select the 40 unique Phase-1 protein oligomer base targets (``[HT]12xx``) from CASP16 targetlist."""
    selected: dict[str, dict[str, Any]] = {}
    for row in rows:
        if row["canceled"]:
            continue
        tid = row["target_id"]
        if re.search(r"s\d+$", tid):
            continue
        m = re.match(r"^([HT]12\d\d)(?:v\d+|o)?$", tid)
        if m is None:
            continue
        st = row["stoichiometry"]
        if st.upper() in {"", "-", "A1", "UNK"}:
            continue
        base_id = m.group(1)
        if base_id not in selected:
            selected[base_id] = {**row, "base_id": base_id}
    return [selected[k] for k in sorted(selected)]


def build_pdb_ge4k_repeat_row(census_csv: Path, modern_json: Path) -> dict[str, Any]:
    """Aggregate RCSB PDB >=4k protein_only repeat distribution directly from committed census files."""
    with census_csv.open("r", encoding="utf-8", newline="") as fh:
        rows = [
            r
            for r in csv.DictReader(fh)
            if r["subset"] == "protein_only" and r["sampling_mode"] == "exhaustive" and int(r["min_tokens"]) >= 4000
        ]
    if len(rows) != 4:
        raise ValueError(f"expected 4 exhaustive >=4k protein_only rows in {census_csv}, got {len(rows)}")

    tot = sum(int(r["inspected_assemblies"]) for r in rows)
    n_u1 = sum(int(r["n_unique_m1"]) for r in rows)
    n_pt = sum(int(r["n_partial_am_b1"]) for r in rows)
    n_ex = sum(int(r["n_exact_am"]) for r in rows)
    n_m2 = sum(round(float(r["pct_m2"]) * int(r["inspected_assemblies"]) / 100.0) for r in rows)
    n_m3_4 = sum(round(float(r["pct_m3_4"]) * int(r["inspected_assemblies"]) / 100.0) for r in rows)
    n_m5_12 = sum(round(float(r["pct_m5_12"]) * int(r["inspected_assemblies"]) / 100.0) for r in rows)
    n_m_ge13 = sum(round(float(r["pct_m_ge13"]) * int(r["inspected_assemblies"]) / 100.0) for r in rows)
    if n_m2 + n_m3_4 + n_m5_12 + n_m_ge13 != n_ex:
        raise ValueError(
            f"reconstructed exact M bucket sum {n_m2 + n_m3_4 + n_m5_12 + n_m_ge13} != n_exact_am {n_ex}"
        )

    modern = json.loads(modern_json.read_text(encoding="utf-8"))
    ge4k_row = next(
        r
        for r in modern["era_release"]
        if r["cohort"] == "all_time" and r["length_bin"] == ">=4k_all"
    )
    median_m = float(ge4k_row["median_m_given_ge2"])
    n_dedup = n_ex + n_pt
    denom = max(1, tot)

    return {
        "cohort": "RCSB PDB ≥4k",
        "n_targets": tot,
        "n_m1_unique": n_u1,
        "n_partial": n_pt,
        "n_m2": n_m2,
        "n_m3_4": n_m3_4,
        "n_m5_12": n_m5_12,
        "n_m_ge13": n_m_ge13,
        "n_dedup_total": n_dedup,
        "n_any_repeat": n_dedup,  # exact+partial lower bound (census CSV does not separate <50% partial)
        "pct_m1_unique": round(100.0 * n_u1 / denom, 2),
        "pct_partial": round(100.0 * n_pt / denom, 2),
        "pct_m2": round(100.0 * n_m2 / denom, 2),
        "pct_m3_4": round(100.0 * n_m3_4 / denom, 2),
        "pct_m5_12": round(100.0 * n_m5_12 / denom, 2),
        "pct_m_ge13": round(100.0 * n_m_ge13 / denom, 2),
        "pct_dedup_total": round(100.0 * n_dedup / denom, 2),
        "pct_any_repeat": round(100.0 * n_dedup / denom, 2),
        "median_m_given_ge2": round(median_m, 2),
        "source_provenance": (
            "Aggregated verbatim from virtualfold_pdb_symmetry_census.csv (protein_only >=4k exhaustive) "
            "+ virtualfold_pdb_modern_breakdown.json (exact median_m_given_ge2)"
        ),
    }


def _attr_node(attribute: str, operator: str, value: int) -> dict[str, Any]:
    return {
        "type": "terminal",
        "service": "text",
        "parameters": {"attribute": attribute, "operator": operator, "value": value},
    }


def molecule_type_nodes(mol_type: str) -> list[dict[str, Any]]:
    p_ge1 = _attr_node("rcsb_assembly_info.polymer_entity_count_protein", "greater_or_equal", 1)
    p_eq0 = _attr_node("rcsb_assembly_info.polymer_entity_count_protein", "equals", 0)
    dna_ge1 = _attr_node("rcsb_assembly_info.polymer_entity_count_DNA", "greater_or_equal", 1)
    dna_eq0 = _attr_node("rcsb_assembly_info.polymer_entity_count_DNA", "equals", 0)
    rna_ge1 = _attr_node("rcsb_assembly_info.polymer_entity_count_RNA", "greater_or_equal", 1)
    rna_eq0 = _attr_node("rcsb_assembly_info.polymer_entity_count_RNA", "equals", 0)

    if mol_type == "Protein + DNA":
        return [p_ge1, dna_ge1, rna_eq0]
    if mol_type == "Protein + RNA (incl. DNA)":
        return [p_ge1, rna_ge1]
    if mol_type == "Protein + RNA (no DNA)":
        return [p_ge1, rna_ge1, dna_eq0]
    if mol_type == "Protein + RNA + DNA":
        return [p_ge1, rna_ge1, dna_ge1]
    if mol_type == "Nucleic-acid only":
        return [p_eq0]
    raise ValueError(f"unsupported live molecule_type {mol_type!r}")


def summarize_molecule_bin(
    *,
    molecule_type: str,
    length_bin: str,
    min_tokens: int,
    max_tokens_excl: int,
    total_assemblies: int,
    records: list[dict[str, Any]],
) -> dict[str, Any]:
    n_insp = len(records)
    exhaustive = (total_assemblies == 0) or (n_insp >= total_assemblies)
    sampling_mode = "exhaustive" if exhaustive else "uniform_strided_sample"

    n_exact = 0
    n_partial = 0
    n_unique = 0
    gcd_ms_ge2: list[int] = []

    for rec in records:
        cls = classify_graphql_assembly(rec)
        if cls["regime"] == "exact_am":
            n_exact += 1
            if cls["gcd_m"] is not None:
                gcd_ms_ge2.append(int(cls["gcd_m"]))
        elif cls["regime"] == "partial_am_b1":
            n_partial += 1
        else:
            n_unique += 1

    gcd_ms_ge2.sort()
    denom = max(1, n_insp)
    n_dedup = n_exact + n_partial

    return {
        "molecule_type": molecule_type,
        "length_bin": length_bin,
        "min_tokens": min_tokens,
        "max_tokens_excl": max_tokens_excl,
        "total_assemblies": total_assemblies,
        "inspected_assemblies": n_insp,
        "sampling_mode": sampling_mode,
        "n_exact_am": n_exact,
        "n_partial_am_b1": n_partial,
        "n_unique_m1": n_unique,
        "pct_dedup_total": round(100.0 * n_dedup / denom, 2) if n_insp > 0 else 0.0,
        "pct_exact_am": round(100.0 * n_exact / denom, 2) if n_insp > 0 else 0.0,
        "pct_partial_am_b1": round(100.0 * n_partial / denom, 2) if n_insp > 0 else 0.0,
        "pct_unique_m1": round(100.0 * n_unique / denom, 2) if n_insp > 0 else 0.0,
        "median_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.50), 2),
        "p75_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.75), 2),
        "p90_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.90), 2),
    }


def load_protein_only_molecule_rows(census_csv: Path) -> list[dict[str, Any]]:
    """Reuse exact Protein-only rows from ``virtualfold_pdb_symmetry_census.csv`` (0 drift)."""
    out: list[dict[str, Any]] = []
    with census_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["subset"] != "protein_only":
                continue
            out.append(
                {
                    "molecule_type": "Protein-only",
                    "length_bin": r["length_bin"],
                    "min_tokens": int(r["min_tokens"]),
                    "max_tokens_excl": int(r["max_tokens_excl"]),
                    "total_assemblies": int(r["total_assemblies"]),
                    "inspected_assemblies": int(r["inspected_assemblies"]),
                    "sampling_mode": r["sampling_mode"],
                    "n_exact_am": int(r["n_exact_am"]),
                    "n_partial_am_b1": int(r["n_partial_am_b1"]),
                    "n_unique_m1": int(r["n_unique_m1"]),
                    "pct_dedup_total": float(r["pct_dedup_total"]),
                    "pct_exact_am": float(r["pct_exact_am"]),
                    "pct_partial_am_b1": float(r["pct_partial_am_b1"]),
                    "pct_unique_m1": float(r["pct_unique_m1"]),
                    "median_m_given_ge2": float(r["median_m_given_ge2"]),
                    "p75_m_given_ge2": float(r["p75_m_given_ge2"]),
                    "p90_m_given_ge2": float(r["p90_m_given_ge2"]),
                }
            )
    return out


def check_public_benchmarks_parity(
    repeat_rows: list[dict[str, Any]],
    public_csv: Path,
) -> list[dict[str, Any]]:
    if not public_csv.is_file():
        return []
    pub: dict[str, dict[str, str]] = {}
    with public_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            pub[r["cohort"]] = r
    deltas: list[dict[str, Any]] = []
    for row in repeat_rows:
        pr = pub.get(row["cohort"])
        if pr is None:
            continue
        deltas.append(
            {
                "cohort": row["cohort"],
                "expected_n_targets": int(pr["n_targets"]),
                "actual_n_targets": int(row["n_targets"]),
                "delta_n": int(row["n_targets"]) - int(pr["n_targets"]),
                "expected_overall_repeated_pct": float(pr["overall_repeated_pct"]),
                "actual_pct_dedup_total": float(row["pct_dedup_total"]),
                "delta_pct": round(float(row["pct_dedup_total"]) - float(pr["overall_repeated_pct"]), 2),
            }
        )
    return deltas


def _write_csv_and_json(
    rows: list[dict[str, Any]],
    meta: dict[str, Any],
    *,
    out_csv: Path,
    out_json: Path,
    mirror_dir: Path | None,
) -> None:
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_csv, mirror_dir / out_csv.name)
        shutil.copyfile(out_json, mirror_dir / out_json.name)


def run_all(
    *,
    foldbench_query_dir: Path = Path("autoresearch/external_benchmarks/range1_foldbench/query_jsons"),
    census_csv: Path = Path("benchmarks/result-data/virtualfold_pdb_symmetry_census.csv"),
    modern_json: Path = Path("benchmarks/result-data/virtualfold_pdb_modern_breakdown.json"),
    public_csv: Path = Path("benchmarks/result-data/virtualfold_public_benchmarks.csv"),
    out_source_csv: Path = Path("benchmarks/result-data/virtualfold_repeat_by_source.csv"),
    out_source_json: Path = Path("benchmarks/result-data/virtualfold_repeat_by_source.json"),
    out_mol_csv: Path = Path("benchmarks/result-data/virtualfold_molecule_type_breakdown.csv"),
    out_mol_json: Path = Path("benchmarks/result-data/virtualfold_molecule_type_breakdown.json"),
    mirror_dir: Path | None = None,
    source_only: bool = False,
    small_bin_sample: int = 2000,
    exhaustive_min_tokens: int = 4000,
    batch_size: int = 350,
    max_workers: int = 4,
) -> tuple[dict[str, Any], dict[str, Any] | None]:
    t0 = time.perf_counter()
    ssl_ctx = _build_ssl_context()

    # =========================================================================
    # Dataset 1: Repeat-count (M) distribution across all 5 public cohorts
    # =========================================================================
    fb_all_ids = sorted(
        {
            qn.split("-")[0].upper()
            for p in sorted(foldbench_query_dir.glob("*.json"))
            for qn in json.loads(p.read_text(encoding="utf-8"))["queries"]
        }
    )
    fb_ppi_ids = sorted(
        {
            qn.split("-")[0].upper()
            for qn in json.loads(
                (foldbench_query_dir / "interface_protein_protein.json").read_text(encoding="utf-8")
            )["queries"]
        }
    )
    print(f"[source] Fetching RCSB asm-1 for FoldBench ALL ({len(fb_all_ids)}) and PPI ({len(fb_ppi_ids)})...", flush=True)
    fb_all_recs = rcsb_fetch_stoich_graphql(
        [f"{pid}-1" for pid in fb_all_ids],
        batch_size=batch_size,
        max_workers=max_workers,
        ssl_ctx=ssl_ctx,
    )
    fb_rec_by_pdb = {str(r["rcsb_id"]).split("-")[0].upper(): r for r in fb_all_recs}
    fb_all_cls = [classify_graphql_assembly(fb_rec_by_pdb[pid]) for pid in fb_all_ids if pid in fb_rec_by_pdb]
    fb_ppi_cls = [classify_graphql_assembly(fb_rec_by_pdb[pid]) for pid in fb_ppi_ids if pid in fb_rec_by_pdb]

    # FoldBench subset checks matching virtualfold_public_benchmarks.csv
    fb_all_ge1500 = [x for x in fb_all_cls if x["tokens"] >= 1500]
    fb_ppi_1k2k = [x for x in fb_ppi_cls if 1000 <= x["tokens"] < 2000]
    fb_ppi_ge2k = [x for x in fb_ppi_cls if x["tokens"] >= 2000]
    foldbench_checks = {
        "foldbench_all_ge1500_n": len(fb_all_ge1500),
        "foldbench_all_ge1500_dedup_pct": round(
            100.0 * sum(1 for x in fb_all_ge1500 if x["bucket"] != "m1_unique") / max(1, len(fb_all_ge1500)), 2
        ),
        "foldbench_ppi_1k_2k_n": len(fb_ppi_1k2k),
        "foldbench_ppi_1k_2k_dedup_pct": round(
            100.0 * sum(1 for x in fb_ppi_1k2k if x["bucket"] != "m1_unique") / max(1, len(fb_ppi_1k2k)), 2
        ),
        "foldbench_ppi_ge2k_n": len(fb_ppi_ge2k),
        "foldbench_ppi_ge2k_dedup_pct": round(
            100.0 * sum(1 for x in fb_ppi_ge2k if x["bucket"] != "m1_unique") / max(1, len(fb_ppi_ge2k)), 2
        ),
    }

    # CASP15 official PredictionCenter multimer targets (n = 41)
    print("[source] Fetching official PredictionCenter CASP15 multimer + targetlist tables...", flush=True)
    c15_res_html = _http_text(CASP15_RESULTS_URL, ssl_ctx=ssl_ctx)
    c15_tl_html = _http_text(CASP15_TARGETLIST_URL, ssl_ctx=ssl_ctx)
    c15_base_ids = extract_casp15_multimer_base_ids(c15_res_html)
    c15_tl_map = {r["target_id"]: r for r in parse_predictioncenter_targetlist_html(c15_tl_html)}
    c15_details: list[dict[str, Any]] = []
    c15_cls: list[dict[str, Any]] = []
    for bid in c15_base_ids:
        row = c15_tl_map[bid]
        copies = parse_compact_stoichiometry(row["stoichiometry"])
        cls = classify_target_bucket(copies)
        c15_cls.append(cls)
        c15_details.append(
            {
                "target_id": bid,
                "stoichiometry": row["stoichiometry"],
                "copies": copies,
                "regime": cls["regime"],
                "gcd_m": cls["gcd_m"],
                "bucket": cls["bucket"],
                "has_any_repeat": cls["has_any_repeat"],
            }
        )

    # CASP16 official PredictionCenter Phase-1 protein oligomers (n = 40)
    print("[source] Fetching official PredictionCenter CASP16 targetlist...", flush=True)
    c16_tl_html = _http_text(CASP16_TARGETLIST_URL, ssl_ctx=ssl_ctx)
    c16_targets = extract_casp16_phase1_protein_oligomers(parse_predictioncenter_targetlist_html(c16_tl_html))

    # For any CASP16 `An` filament target with a published PDB code (e.g., T1269 -> 9GVQ), resolve
    # exact biological assembly copy count from RCSB GraphQL transparently.
    an_pdb_codes = sorted(
        {t["pdb_code"] for t in c16_targets if t["stoichiometry"].upper() == "AN" and t["pdb_code"]}
    )
    an_rcsb_map: dict[str, dict[str, Any]] = {}
    if an_pdb_codes:
        an_recs = rcsb_fetch_stoich_graphql(
            [f"{code}-1" for code in an_pdb_codes],
            batch_size=50,
            max_workers=1,
            ssl_ctx=ssl_ctx,
        )
        an_rcsb_map = {str(r["rcsb_id"]).split("-")[0].upper(): r for r in an_recs}

    c16_details: list[dict[str, Any]] = []
    c16_cls: list[dict[str, Any]] = []
    for t in c16_targets:
        st = t["stoichiometry"]
        resolved_note = "predictioncenter"
        if st.upper() == "AN":
            pdb_code = t.get("pdb_code")
            if pdb_code and pdb_code in an_rcsb_map:
                cls = classify_graphql_assembly(an_rcsb_map[pdb_code])
                copies = [cls["gcd_m"]] if cls["gcd_m"] else []
                resolved_note = f"rcsb_{pdb_code}-1"
            else:
                copies = []
                cls = classify_target_bucket([], is_open_filament_an=True)
                resolved_note = "open_filament_An_m_ge13"
        else:
            copies = parse_compact_stoichiometry(st)
            cls = classify_target_bucket(copies)
        c16_cls.append(cls)
        c16_details.append(
            {
                "target_id": t["base_id"],
                "raw_target_id": t["target_id"],
                "stoichiometry": st,
                "copies": copies,
                "regime": cls["regime"],
                "gcd_m": cls["gcd_m"],
                "bucket": cls["bucket"],
                "has_any_repeat": cls["has_any_repeat"],
                "resolution_source": resolved_note,
            }
        )

    pdb_ge4k_row = build_pdb_ge4k_repeat_row(census_csv, modern_json)

    repeat_rows = [
        summarize_repeat_cohort(
            "FoldBench ALL",
            fb_all_cls,
            source_provenance="FoldBench (Xu et al., Nat. Commun. 2025; Zenodo 17180806, n=1519) + RCSB PDB asm-1 GraphQL",
        ),
        summarize_repeat_cohort(
            "FoldBench PPI",
            fb_ppi_cls,
            source_provenance="FoldBench interface_protein_protein (n=237) + RCSB PDB asm-1 GraphQL",
        ),
        summarize_repeat_cohort(
            "CASP15 Assemblies",
            c15_cls,
            source_provenance="PredictionCenter CASP15 multimer results + targetlist (Ozden et al., Proteins 2023; n=41)",
        ),
        summarize_repeat_cohort(
            "CASP16 Oligomers",
            c16_cls,
            source_provenance="PredictionCenter CASP16 Phase-1 protein oligomers (Zhang et al., Proteins 2026; n=40; T1269->9GVQ-1)",
        ),
        pdb_ge4k_row,
    ]
    parity_deltas = check_public_benchmarks_parity(repeat_rows, public_csv)

    source_meta = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "FoldBench (Zenodo 17180806) + PredictionCenter CASP15/16 + RCSB PDB live GraphQL + committed PDB census",
        "bucket_definition": (
            "Mutually exclusive partition summing to 100%: m1_unique (unique_m1), partial (partial_am_b1, "
            "gcd=1 with >=50% repeated chains), m2 (exact gcd=2), m3_4 (exact gcd 3-4), m5_12 (exact gcd 5-12), "
            "m_ge13 (exact gcd >=13 or open filamentous An without fixed PDB stoichiometry)."
        ),
        "casp16_an_policy": (
            "CASP16 An targets with a PredictionCenter-linked PDB entry (T1269 -> 9GVQ-1, A8, M=8) use their "
            "exact RCSB assembly stoichiometry; unlinked open filaments (T1219 HD6 nanonet, T1279 Bd1369) are "
            "binned in m_ge13 and excluded from finite median_m_given_ge2 (finite n=25 exact_am median is 2.0; "
            "3.0 if both open filaments T1219 and T1279 are included at M>=13, n=27)."
        ),
        "foldbench_subset_checks": foldbench_checks,
        "public_benchmarks_parity": parity_deltas,
        "casp15_targets": c15_details,
        "casp16_targets": c16_details,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rows": repeat_rows,
    }
    _write_csv_and_json(
        repeat_rows,
        source_meta,
        out_csv=out_source_csv,
        out_json=out_source_json,
        mirror_dir=mirror_dir,
    )
    if source_only:
        _print_summary(source_meta, None)
        return source_meta, None

    # =========================================================================
    # Dataset 2: Molecule-type breakdown across all 6 length bins
    # =========================================================================
    mol_rows: list[dict[str, Any]] = load_protein_only_molecule_rows(census_csv)
    live_mol_types = (
        "Protein + DNA",
        "Protein + RNA (incl. DNA)",
        "Protein + RNA (no DNA)",
        "Protein + RNA + DNA",
        "Nucleic-acid only",
    )

    # Fetch each live molecule type cleanly across all 6 length bins.
    # For bins where Protein + RNA (incl. DNA) is exhaustive (<=2000 or >=4k), split in-memory into
    # (no DNA) and (+ DNA) to avoid duplicate GraphQL queries while keeping exact counts.
    prna_exhaustive_cache: dict[str, list[dict[str, Any]]] = {}

    for mol_type in live_mol_types:
        m_nodes = molecule_type_nodes(mol_type)
        for bin_name, lo, hi in LENGTH_BINS:
            hi_excl = hi if hi is not None else -1
            if mol_type in ("Protein + RNA (no DNA)", "Protein + RNA + DNA") and bin_name in prna_exhaustive_cache:
                cached = prna_exhaustive_cache[bin_name]
                if mol_type == "Protein + RNA (no DNA)":
                    sub = [
                        r
                        for r in cached
                        if int((r.get("rcsb_assembly_info") or {}).get("polymer_entity_count_DNA") or 0) == 0
                    ]
                else:
                    sub = [
                        r
                        for r in cached
                        if int((r.get("rcsb_assembly_info") or {}).get("polymer_entity_count_DNA") or 0) >= 1
                    ]
                row = summarize_molecule_bin(
                    molecule_type=mol_type,
                    length_bin=bin_name,
                    min_tokens=lo,
                    max_tokens_excl=hi_excl,
                    total_assemblies=len(sub),
                    records=sub,
                )
                mol_rows.append(row)
                continue

            nodes = _length_nodes(lo, hi) + m_nodes
            exhaustive = lo >= exhaustive_min_tokens
            max_ids = None if exhaustive else small_bin_sample
            total, ids = rcsb_fetch_assembly_ids(nodes, max_ids=max_ids, ssl_ctx=ssl_ctx)
            records = rcsb_fetch_stoich_graphql(
                ids,
                batch_size=batch_size,
                max_workers=max_workers,
                ssl_ctx=ssl_ctx,
            )
            if mol_type == "Protein + RNA (incl. DNA)" and len(records) == total:
                prna_exhaustive_cache[bin_name] = records

            row = summarize_molecule_bin(
                molecule_type=mol_type,
                length_bin=bin_name,
                min_tokens=lo,
                max_tokens_excl=hi_excl,
                total_assemblies=total,
                records=records,
            )
            mol_rows.append(row)
            print(
                f"[mol] {mol_type:25s} {bin_name:7s} total={total:6d} insp={len(records):5d} "
                f"({row['sampling_mode'][:6]}) dedup={row['pct_dedup_total']:5.1f}% "
                f"(ex={row['pct_exact_am']:5.1f}%, pt={row['pct_partial_am_b1']:4.1f}%) "
                f"medM={row['median_m_given_ge2']:.1f}",
                flush=True,
            )

    # Audit exact partition against all_macromol from virtualfold_pdb_symmetry_census.csv
    all_macromol_totals: dict[str, int] = {}
    with census_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            if r["subset"] == "all_macromol":
                all_macromol_totals[r["length_bin"]] = int(r["total_assemblies"])

    by_mol_bin = {(r["molecule_type"], r["length_bin"]): r for r in mol_rows}
    partition_audit: list[dict[str, Any]] = []
    for bin_name, _, _ in LENGTH_BINS:
        n_p = by_mol_bin[("Protein-only", bin_name)]["total_assemblies"]
        n_pd = by_mol_bin[("Protein + DNA", bin_name)]["total_assemblies"]
        n_pr = by_mol_bin[("Protein + RNA (incl. DNA)", bin_name)]["total_assemblies"]
        n_pr_nodna = by_mol_bin[("Protein + RNA (no DNA)", bin_name)]["total_assemblies"]
        n_pr_dna = by_mol_bin[("Protein + RNA + DNA", bin_name)]["total_assemblies"]
        n_na = by_mol_bin[("Nucleic-acid only", bin_name)]["total_assemblies"]
        n_all = all_macromol_totals.get(bin_name, n_p + n_pd + n_pr + n_na)
        partition_audit.append(
            {
                "length_bin": bin_name,
                "all_macromol_census": n_all,
                "sum_4_disjoint": n_p + n_pd + n_pr + n_na,
                "delta_vs_all_macromol": (n_p + n_pd + n_pr + n_na) - n_all,
                "prna_split_delta": (n_pr_nodna + n_pr_dna) - n_pr,
            }
        )

    summary_ge4k: list[dict[str, Any]] = []
    for mtype in (
        "Protein-only",
        "Protein + DNA",
        "Protein + RNA (incl. DNA)",
        "Protein + RNA (no DNA)",
        "Protein + RNA + DNA",
        "Nucleic-acid only",
    ):
        sub_rows = [r for r in mol_rows if r["molecule_type"] == mtype and int(r["min_tokens"]) >= 4000]
        tot = sum(int(r["total_assemblies"]) for r in sub_rows)
        n_ex = sum(int(r["n_exact_am"]) for r in sub_rows)
        n_pt = sum(int(r["n_partial_am_b1"]) for r in sub_rows)
        n_u1 = sum(int(r["n_unique_m1"]) for r in sub_rows)
        summary_ge4k.append(
            {
                "molecule_type": mtype,
                "total_ge4k": tot,
                "n_exact_am": n_ex,
                "n_partial_am_b1": n_pt,
                "n_unique_m1": n_u1,
                "pct_dedup_total": round(100.0 * (n_ex + n_pt) / max(1, tot), 2) if tot > 0 else 0.0,
                "pct_exact_am": round(100.0 * n_ex / max(1, tot), 2) if tot > 0 else 0.0,
                "pct_partial_am_b1": round(100.0 * n_pt / max(1, tot), 2) if tot > 0 else 0.0,
            }
        )

    mol_meta = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "RCSB PDB Search API v2 + Data GraphQL API (live) + committed Protein-only census",
        "exhaustive_min_tokens": exhaustive_min_tokens,
        "small_bin_sample": small_bin_sample,
        "partial_chain_threshold": 0.50,
        "partition_note": (
            "The four disjoint classes (Protein-only, Protein + DNA, Protein + RNA (incl. DNA), "
            "Nucleic-acid only) partition 100% of all RCSB PDB biological assemblies; Protein + RNA "
            "(incl. DNA) is additionally split into Protein + RNA (no DNA) and Protein + RNA + DNA."
        ),
        "partition_audit": partition_audit,
        "summary_ge4k": summary_ge4k,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rows": mol_rows,
    }
    _write_csv_and_json(
        mol_rows,
        mol_meta,
        out_csv=out_mol_csv,
        out_json=out_mol_json,
        mirror_dir=mirror_dir,
    )

    _print_summary(source_meta, mol_meta)
    return source_meta, mol_meta


def _print_summary(source_meta: dict[str, Any], mol_meta: dict[str, Any] | None) -> None:
    print("\n=== Dataset 1: Repeat-Count (M) Distribution by Source ===", flush=True)
    for r in source_meta["rows"]:
        s = (
            r["pct_m1_unique"]
            + r["pct_partial"]
            + r["pct_m2"]
            + r["pct_m3_4"]
            + r["pct_m5_12"]
            + r["pct_m_ge13"]
        )
        print(
            f"  {r['cohort']:18s} n={r['n_targets']:5d} | M1={r['pct_m1_unique']:5.1f}% "
            f"part={r['pct_partial']:4.1f}% M2={r['pct_m2']:4.1f}% M3-4={r['pct_m3_4']:4.1f}% "
            f"M5-12={r['pct_m5_12']:4.1f}% M>=13={r['pct_m_ge13']:4.1f}% | "
            f"dedup={r['pct_dedup_total']:5.1f}% any_rep={r['pct_any_repeat']:5.1f}% "
            f"medM={r['median_m_given_ge2']:4.1f} sum={s:.2f}%",
            flush=True,
        )
    print("  Parity vs virtualfold_public_benchmarks.csv:", json.dumps(source_meta["public_benchmarks_parity"]), flush=True)
    print("  FoldBench subset checks:", json.dumps(source_meta["foldbench_subset_checks"]), flush=True)

    if mol_meta is None:
        return
    print("\n=== Dataset 2: Molecule-Type Breakdown (>=4k Summary) ===", flush=True)
    for r in mol_meta["summary_ge4k"]:
        print(
            f"  {r['molecule_type']:25s} n={r['total_ge4k']:5d} dedup={r['pct_dedup_total']:5.1f}% "
            f"(ex={r['pct_exact_am']:5.1f}%, pt={r['pct_partial_am_b1']:4.1f}%)",
            flush=True,
        )
    print("  Partition audit:", json.dumps(mol_meta["partition_audit"]), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-source-csv",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_repeat_by_source.csv"),
    )
    parser.add_argument(
        "--out-source-json",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_repeat_by_source.json"),
    )
    parser.add_argument(
        "--out-mol-csv",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_molecule_type_breakdown.csv"),
    )
    parser.add_argument(
        "--out-mol-json",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_molecule_type_breakdown.json"),
    )
    parser.add_argument("--mirror-dir", type=Path, default=None)
    parser.add_argument("--source-only", action="store_true", help="Regenerate Dataset 1 only.")
    parser.add_argument("--small-bin-sample", type=int, default=2000)
    parser.add_argument("--exhaustive-min-tokens", type=int, default=4000)
    parser.add_argument("--batch-size", type=int, default=350)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args(argv)
    run_all(
        out_source_csv=args.out_source_csv,
        out_source_json=args.out_source_json,
        out_mol_csv=args.out_mol_csv,
        out_mol_json=args.out_mol_json,
        mirror_dir=args.mirror_dir,
        source_only=args.source_only,
        small_bin_sample=args.small_bin_sample,
        exhaustive_min_tokens=args.exhaustive_min_tokens,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
