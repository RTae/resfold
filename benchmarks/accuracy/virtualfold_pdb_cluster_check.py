#!/usr/bin/env python3
"""Reproducible 0-GPU RCSB PDB sequence-clustered non-redundant check for VirtualFold.

Evaluates whether repeated-chain symmetry across the exhaustive >=4k protein-only biological
assembly universe is an artifact of repeated apo/holo depositions (e.g., RyR1, GroEL, proteasome,
ferritin, viral capsids) by clustering assemblies using official RCSB sequence-identity clusters at
30% and 70% identity.

Reuses the exact universe, stoichiometry classifier, era cutoff, and viral classification rules from
``benchmarks/accuracy/virtualfold_pdb_modern_breakdown.py`` and
``benchmarks/accuracy/virtualfold_pdb_symmetry_census.py`` without modifying either script.

Clustering modes evaluated at each identity cutoff T in (70, 30):
  1. ``stoichiometry_cluster``: canonical sorted multiset of ``(cluster_id_T, copy_count)`` per
     assembly. Collapses duplicate apo/holo depositions of the exact same complex stoichiometry
     into one deterministic representative (lexicographically first ``rcsb_id``).
  2. ``subunit_set_cluster``: canonical sorted unique ``set(cluster_id_T)`` ignoring copy counts.
     Stricter family-level collapse merging stoichiometric variants of the same protein family;
     reports deterministic lexicographically-first representatives in the main table plus
     tie-breaking sensitivity (lexicographically-last and uniform-cluster expectation) in JSON.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import re
import shutil
import ssl
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.accuracy.virtualfold_pdb_modern_breakdown import (  # noqa: E402
    DEFAULT_MODERN_YEAR,
    _build_ssl_context,
    _float_quantile,
    _http_json,
    _viral_tax_node,
    parse_assembly_record,
    rcsb_fetch_assembly_ids,
)
from benchmarks.accuracy.virtualfold_pdb_symmetry_census import (  # noqa: E402
    GRAPHQL_URL,
    LENGTH_BINS,
    _length_nodes,
    _quantile,
    _subset_nodes,
)

IDENTITY_CUTOFFS: tuple[int, ...] = (70, 30)
CLUSTER_MODES: tuple[str, ...] = ("stoichiometry_cluster", "subunit_set_cluster")

GRAPHQL_QUERY_CLUSTER = """query($ids: [String!]!) {
  assemblies(assembly_ids: $ids) {
    rcsb_id
    rcsb_assembly_info {
      polymer_monomer_count
      polymer_entity_count
      polymer_entity_count_protein
      polymer_entity_count_nucleic_acid
      polymer_entity_instance_count
    }
    rcsb_struct_symmetry {
      kind
      symbol
      stoichiometry
    }
    pdbx_struct_assembly_gen {
      asym_id_list
      oper_expression
    }
    entry {
      rcsb_id
      rcsb_accession_info {
        deposit_date
        initial_release_date
      }
      struct {
        title
      }
      struct_keywords {
        pdbx_keywords
      }
      rcsb_entry_info {
        experimental_method
      }
      polymer_entities {
        rcsb_polymer_entity_container_identifiers {
          entity_id
          asym_ids
        }
        rcsb_polymer_entity_group_membership {
          aggregation_method
          group_id
          similarity_cutoff
        }
      }
    }
  }
}"""

_RANGE_RE = re.compile(r"^(\d+)\s*-\s*(\d+)$")
_PAREN_GROUP_RE = re.compile(r"\(([^)]+)\)")


def count_oper_expression(expr: str | None) -> int:
    """Return the exact number of symmetry operations encoded in mmCIF ``oper_expression``.

    Supports single IDs (``"1"``, ``"P"``), comma-separated lists (``"1,2,3"``), inclusive integer
    ranges (``"1-60"``), and parenthesized Cartesian products (``"(1-60)(61-62)"``).
    """
    s = (expr or "").strip()
    if not s:
        return 1
    groups = _PAREN_GROUP_RE.findall(s)
    if not groups:
        groups = [s]
    total = 1
    for grp in groups:
        cnt = 0
        for part in grp.split(","):
            tok = part.strip()
            if not tok:
                continue
            m = _RANGE_RE.match(tok)
            if m is not None:
                cnt += abs(int(m.group(2)) - int(m.group(1))) + 1
            else:
                cnt += 1
        total *= max(1, cnt)
    return total


def extract_entity_cluster_maps(
    entry: dict[str, Any],
    *,
    cutoffs: tuple[int, ...] = IDENTITY_CUTOFFS,
) -> tuple[dict[str, str], dict[int, dict[str, str]], dict[int, set[str]], list[str]]:
    """Extract asym->entity map and per-cutoff sequence-identity cluster IDs for one entry.

    Entities without an official RCSB ``sequence_identity`` cluster at cutoff ``T`` fall back
    transparently to ``"UNCLUSTERED:<entry_id>_<entity_id>"`` and are recorded in ``missing_by_t``.
    """
    entry_id = str(entry.get("rcsb_id") or "UNKNOWN")
    asym_to_entity: dict[str, str] = {}
    clusters_by_t: dict[int, dict[str, str]] = {t: {} for t in cutoffs}
    missing_by_t: dict[int, set[str]] = {t: set() for t in cutoffs}
    all_entity_ids: list[str] = []

    for pe in entry.get("polymer_entities") or []:
        if not pe:
            continue
        cid = pe.get("rcsb_polymer_entity_container_identifiers") or {}
        eid = str(cid.get("entity_id") or "")
        if not eid:
            continue
        all_entity_ids.append(eid)
        for aid in cid.get("asym_ids") or []:
            if aid:
                asym_to_entity[str(aid)] = eid

        found: dict[int, str] = {}
        for gm in pe.get("rcsb_polymer_entity_group_membership") or []:
            if not gm or gm.get("aggregation_method") != "sequence_identity":
                continue
            sim = gm.get("similarity_cutoff")
            gid = gm.get("group_id")
            if sim is None or not gid:
                continue
            sim_int = int(round(float(sim)))
            if sim_int in clusters_by_t:
                found[sim_int] = str(gid)

        for t in cutoffs:
            if t in found:
                clusters_by_t[t][eid] = found[t]
            else:
                clusters_by_t[t][eid] = f"UNCLUSTERED:{entry_id}_{eid}"
                missing_by_t[t].add(eid)

    return asym_to_entity, clusters_by_t, missing_by_t, all_entity_ids


def compute_assembly_entity_copies(
    rec: dict[str, Any],
    asym_to_entity: dict[str, str],
    all_entity_ids: list[str],
) -> tuple[dict[str, int], bool]:
    """Compute exact per-entity polymer copy counts in the biological assembly.

    Returns ``(entity_copies, used_fallback)``. Uses ``pdbx_struct_assembly_gen`` when present;
    falls back to ``{eid: 1 for eid in all_entity_ids}`` only if assembly generation metadata
    produces zero polymer entities.
    """
    entity_copies: dict[str, int] = {}
    for gen in rec.get("pdbx_struct_assembly_gen") or []:
        if not gen:
            continue
        n_ops = count_oper_expression(gen.get("oper_expression"))
        for aid in gen.get("asym_id_list") or []:
            eid = asym_to_entity.get(str(aid))
            if eid is not None:
                entity_copies[eid] = entity_copies.get(eid, 0) + n_ops
    if entity_copies:
        return entity_copies, False
    return {eid: 1 for eid in all_entity_ids}, True


def parse_clustered_assembly_record(
    rec: dict[str, Any],
    *,
    viral_tax_ids: set[str],
    cutoffs: tuple[int, ...] = IDENTITY_CUTOFFS,
) -> dict[str, Any]:
    """Parse one GraphQL assembly record with base census metadata plus 30%/70% cluster signatures."""
    base = parse_assembly_record(rec, viral_tax_ids=viral_tax_ids)
    entry = rec.get("entry") or {}
    entry_id = str(entry.get("rcsb_id") or base["rcsb_id"].split("-")[0])
    title = str((entry.get("struct") or {}).get("title") or "")

    asym_to_entity, clusters_by_t, missing_by_t, all_entity_ids = extract_entity_cluster_maps(
        entry, cutoffs=cutoffs
    )
    entity_copies, used_gen_fallback = compute_assembly_entity_copies(rec, asym_to_entity, all_entity_ids)

    info = rec.get("rcsb_assembly_info") or {}
    expected_instances = int(info.get("polymer_entity_instance_count") or 0)
    computed_instances = sum(entity_copies.values())
    instance_count_matches = (expected_instances == 0) or (computed_instances == expected_instances)

    stoich_sig: dict[int, tuple[tuple[str, int], ...]] = {}
    subunit_sig: dict[int, tuple[str, ...]] = {}
    missing_used_entities: dict[int, list[str]] = {}
    used_entities = sorted(entity_copies.keys())

    for t in cutoffs:
        cmap = clusters_by_t[t]
        stoich_sig[t] = tuple(
            sorted((cmap.get(eid, f"UNCLUSTERED:{entry_id}_{eid}"), int(cnt)) for eid, cnt in entity_copies.items())
        )
        subunit_sig[t] = tuple(
            sorted({cmap.get(eid, f"UNCLUSTERED:{entry_id}_{eid}") for eid in entity_copies})
        )
        missing_used_entities[t] = [f"{entry_id}_{eid}" for eid in used_entities if eid in missing_by_t[t]]

    return {
        **base,
        "entry_id": entry_id,
        "title": title,
        "used_entity_keys": [f"{entry_id}_{eid}" for eid in used_entities],
        "used_gen_fallback": used_gen_fallback,
        "instance_count_matches": instance_count_matches,
        "stoich_sig": stoich_sig,
        "subunit_sig": subunit_sig,
        "missing_used_entities": missing_used_entities,
    }


def select_cluster_representatives(
    items: list[dict[str, Any]],
    *,
    identity_cutoff: int,
    cluster_mode: str,
    tie_break: str = "lex_first",
) -> tuple[list[dict[str, Any]], dict[Any, list[dict[str, Any]]]]:
    """Group items by canonical cluster signature and return one deterministic representative per cluster."""
    sig_field = "stoich_sig" if cluster_mode == "stoichiometry_cluster" else "subunit_sig"
    groups: dict[Any, list[dict[str, Any]]] = defaultdict(list)
    for it in items:
        groups[it[sig_field][identity_cutoff]].append(it)

    reps: list[dict[str, Any]] = []
    for members in groups.values():
        if tie_break == "lex_first":
            rep = min(members, key=lambda x: str(x["rcsb_id"]))
        elif tie_break == "lex_last":
            rep = max(members, key=lambda x: str(x["rcsb_id"]))
        else:
            raise ValueError(f"unknown tie_break {tie_break!r}")
        reps.append(rep)
    reps.sort(key=lambda x: str(x["rcsb_id"]))
    return reps, dict(groups)


def summarize_clustered_cohort(
    *,
    identity_cutoff: int | str,
    cluster_mode: str,
    cohort: str,
    length_bin: str,
    raw_items: list[dict[str, Any]],
    selected_items: list[dict[str, Any]],
    missing_cluster_assemblies: int,
) -> dict[str, Any]:
    """Compute exact summary statistics for one (identity_cutoff, cluster_mode, cohort, length_bin)."""
    n_raw = len(raw_items)
    n_clust = len(selected_items)
    denom = max(1, n_clust)

    n_exact_am = 0
    n_partial = 0
    n_unique_m1 = 0
    gcd_ms_ge2: list[int] = []
    red_ge2: list[float] = []
    red_all: list[float] = []

    max_tok = max((int(it["tokens"]) for it in selected_items), default=0)
    scale = float(max(1, max_tok))
    sum_w1 = 0.0
    sum_w1_red = 0.0
    sum_w2 = 0.0
    sum_w2_red = 0.0
    sum_w3 = 0.0
    sum_w3_red = 0.0

    for it in selected_items:
        regime = it["regime"]
        gcd_m = int(it["gcd_m"])
        rf = float(it["redundant_frac"])
        tok = int(it["tokens"])

        red_all.append(rf)
        if regime == "exact_am":
            n_exact_am += 1
            gcd_ms_ge2.append(gcd_m)
            red_ge2.append(rf)
        elif regime == "partial_am_b1":
            n_partial += 1
        else:
            n_unique_m1 += 1

        if tok > 0:
            x = tok / scale
            x2 = x * x
            x3 = x2 * x
            sum_w1 += x
            sum_w1_red += x * rf
            sum_w2 += x2
            sum_w2_red += x2 * rf
            sum_w3 += x3
            sum_w3_red += x3 * rf

    gcd_ms_ge2.sort()
    red_ge2.sort()

    return {
        "identity_cutoff": str(identity_cutoff),
        "cluster_mode": cluster_mode,
        "cohort": cohort,
        "length_bin": length_bin,
        "raw_assemblies": n_raw,
        "clustered_assemblies": n_clust,
        "reduction_ratio": round(n_raw / max(1, n_clust), 3) if n_raw > 0 else 0.0,
        "n_exact_am": n_exact_am,
        "n_partial_am_b1": n_partial,
        "n_unique_m1": n_unique_m1,
        "pct_exact_am": round(100.0 * n_exact_am / denom, 2),
        "pct_partial_am_b1": round(100.0 * n_partial / denom, 2),
        "pct_dedup_total": round(100.0 * (n_exact_am + n_partial) / denom, 2),
        "pct_unique_m1": round(100.0 * n_unique_m1 / denom, 2),
        "median_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.50), 2),
        "p75_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.75), 2),
        "p90_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.90), 2),
        "median_redundant_frac_given_ge2": round(_float_quantile(red_ge2, 0.50), 4),
        "mean_redundant_frac_all": round(sum(red_all) / denom, 4),
        "token_weighted_redundant_frac_all": round(sum_w1_red / sum_w1, 4) if sum_w1 > 0 else 0.0,
        "pair_mem_weighted_redundant_frac_all": round(sum_w2_red / sum_w2, 4) if sum_w2 > 0 else 0.0,
        "flop_weighted_redundant_frac_all": round(sum_w3_red / sum_w3, 4) if sum_w3 > 0 else 0.0,
        "missing_cluster_assemblies": missing_cluster_assemblies,
    }


def compute_uniform_cluster_expectation(
    groups: dict[Any, list[dict[str, Any]]],
) -> dict[str, float]:
    """Compute exact expectation over choosing 1 uniformly random representative per cluster.

    Equal weight ``1 / K`` per cluster; within each cluster, metrics are averaged over its members.
    Serves as a tie-break-free sensitivity check for ``subunit_set_cluster``.
    """
    k = len(groups)
    if k == 0:
        return {
            "pct_exact_am": 0.0,
            "pct_partial_am_b1": 0.0,
            "pct_dedup_total": 0.0,
            "pct_unique_m1": 0.0,
            "mean_redundant_frac_all": 0.0,
            "median_cluster_median_m_given_ge2": 0.0,
        }
    sum_exact = 0.0
    sum_partial = 0.0
    sum_unique = 0.0
    sum_rf = 0.0
    cluster_med_ms: list[float] = []

    for members in groups.values():
        m_n = float(len(members))
        sum_exact += sum(1 for x in members if x["regime"] == "exact_am") / m_n
        sum_partial += sum(1 for x in members if x["regime"] == "partial_am_b1") / m_n
        sum_unique += sum(1 for x in members if x["regime"] == "unique_m1") / m_n
        sum_rf += sum(float(x["redundant_frac"]) for x in members) / m_n
        ms = sorted(int(x["gcd_m"]) for x in members if x["regime"] == "exact_am")
        if ms:
            cluster_med_ms.append(_quantile(ms, 0.50))

    cluster_med_ms.sort()
    return {
        "pct_exact_am": round(100.0 * sum_exact / k, 2),
        "pct_partial_am_b1": round(100.0 * sum_partial / k, 2),
        "pct_dedup_total": round(100.0 * (sum_exact + sum_partial) / k, 2),
        "pct_unique_m1": round(100.0 * sum_unique / k, 2),
        "mean_redundant_frac_all": round(sum_rf / k, 4),
        "median_cluster_median_m_given_ge2": round(_float_quantile(cluster_med_ms, 0.50), 2),
    }


def _top_clusters_summary(
    groups: dict[Any, list[dict[str, Any]]],
    *,
    top_k: int = 10,
) -> list[dict[str, Any]]:
    ranked = sorted(groups.items(), key=lambda kv: (-len(kv[1]), min(x["rcsb_id"] for x in kv[1])))
    out: list[dict[str, Any]] = []
    for sig, members in ranked[:top_k]:
        rep = min(members, key=lambda x: str(x["rcsb_id"]))
        n_dedup = sum(1 for x in members if x["regime"] != "unique_m1")
        out.append(
            {
                "cluster_size": len(members),
                "rep_rcsb_id": rep["rcsb_id"],
                "rep_regime": rep["regime"],
                "rep_gcd_m": rep["gcd_m"],
                "rep_tokens": rep["tokens"],
                "rep_is_viral": rep["is_viral"],
                "rep_pdbx_keywords": rep["pdbx_keywords"],
                "rep_title": rep["title"][:120],
                "member_pct_dedup": round(100.0 * n_dedup / len(members), 2),
                "signature": [list(x) if isinstance(x, tuple) else x for x in sig],
            }
        )
    return out


def build_cluster_report(
    *,
    parsed_by_bin: dict[str, list[dict[str, Any]]],
    modern_cutoff_year: int = DEFAULT_MODERN_YEAR,
    cutoffs: tuple[int, ...] = IDENTITY_CUTOFFS,
) -> dict[str, Any]:
    """Build all unclustered + 70% + 30% cluster rows, tie-break sensitivity, and audit stats."""
    ge4k_bins = [b for b, lo, _ in LENGTH_BINS if lo >= 4000]
    ge4k_all: list[dict[str, Any]] = []
    for b in ge4k_bins:
        ge4k_all.extend(parsed_by_bin.get(b, []))

    cohorts: list[tuple[str, str, list[dict[str, Any]]]] = [
        ("all_time", ">=4k_all", ge4k_all),
        ("all_time", "4k-8k", parsed_by_bin.get("4k-8k", [])),
        ("all_time", "8k-16k", parsed_by_bin.get("8k-16k", [])),
        ("all_time", "16k-32k", parsed_by_bin.get("16k-32k", [])),
        ("all_time", ">=32k", parsed_by_bin.get(">=32k", [])),
        ("non_viral", ">=4k_all", [x for x in ge4k_all if not x["is_viral"]]),
        ("viral", ">=4k_all", [x for x in ge4k_all if x["is_viral"]]),
        (
            "2023-2026",
            ">=4k_all",
            [x for x in ge4k_all if x["release_year"] is not None and x["release_year"] >= modern_cutoff_year],
        ),
        (
            "non_viral_2023_2026",
            ">=4k_all",
            [
                x
                for x in ge4k_all
                if (not x["is_viral"])
                and x["release_year"] is not None
                and x["release_year"] >= modern_cutoff_year
            ],
        ),
    ]

    rows: list[dict[str, Any]] = []
    # Unclustered reference rows
    for cohort_name, bin_name, items in cohorts:
        rows.append(
            summarize_clustered_cohort(
                identity_cutoff="none",
                cluster_mode="unclustered",
                cohort=cohort_name,
                length_bin=bin_name,
                raw_items=items,
                selected_items=items,
                missing_cluster_assemblies=0,
            )
        )

    tie_break_sensitivity: list[dict[str, Any]] = []
    largest_clusters: dict[str, list[dict[str, Any]]] = {}

    for cutoff in cutoffs:
        for mode in CLUSTER_MODES:
            for cohort_name, bin_name, items in cohorts:
                reps, groups = select_cluster_representatives(
                    items,
                    identity_cutoff=cutoff,
                    cluster_mode=mode,
                    tie_break="lex_first",
                )
                n_missing_asm = sum(1 for x in items if x["missing_used_entities"][cutoff])
                row = summarize_clustered_cohort(
                    identity_cutoff=cutoff,
                    cluster_mode=mode,
                    cohort=cohort_name,
                    length_bin=bin_name,
                    raw_items=items,
                    selected_items=reps,
                    missing_cluster_assemblies=n_missing_asm,
                )
                rows.append(row)

                if cohort_name in ("all_time", "non_viral") and bin_name == ">=4k_all":
                    if mode == "subunit_set_cluster":
                        reps_last, _ = select_cluster_representatives(
                            items,
                            identity_cutoff=cutoff,
                            cluster_mode=mode,
                            tie_break="lex_last",
                        )
                        last_row = summarize_clustered_cohort(
                            identity_cutoff=cutoff,
                            cluster_mode=mode,
                            cohort=cohort_name,
                            length_bin=bin_name,
                            raw_items=items,
                            selected_items=reps_last,
                            missing_cluster_assemblies=n_missing_asm,
                        )
                        exp = compute_uniform_cluster_expectation(groups)
                        tie_break_sensitivity.append(
                            {
                                "identity_cutoff": cutoff,
                                "cluster_mode": mode,
                                "cohort": cohort_name,
                                "length_bin": bin_name,
                                "clustered_assemblies": len(groups),
                                "lex_first_pct_dedup_total": row["pct_dedup_total"],
                                "lex_last_pct_dedup_total": last_row["pct_dedup_total"],
                                "uniform_expectation_pct_dedup_total": exp["pct_dedup_total"],
                                "lex_first_pct_exact_am": row["pct_exact_am"],
                                "lex_last_pct_exact_am": last_row["pct_exact_am"],
                                "uniform_expectation_pct_exact_am": exp["pct_exact_am"],
                                "lex_first_median_m": row["median_m_given_ge2"],
                                "lex_last_median_m": last_row["median_m_given_ge2"],
                                "uniform_expectation_median_m": exp["median_cluster_median_m_given_ge2"],
                            }
                        )
                    if cutoff == 30:
                        largest_clusters[f"{mode}__{cohort_name}"] = _top_clusters_summary(groups, top_k=10)

    # Distinct entity-level missing cluster audit across all >=4k assemblies
    all_used_entity_keys: set[str] = set()
    missing_entity_keys_by_t: dict[int, set[str]] = {t: set() for t in cutoffs}
    missing_asm_by_t: dict[int, int] = {t: 0 for t in cutoffs}
    for x in ge4k_all:
        all_used_entity_keys.update(x["used_entity_keys"])
        for t in cutoffs:
            if x["missing_used_entities"][t]:
                missing_asm_by_t[t] += 1
                missing_entity_keys_by_t[t].update(x["missing_used_entities"][t])

    audit_counts: dict[str, Any] = {
        "total_ge4k_assemblies": len(ge4k_all),
        "distinct_used_polymer_entities": len(all_used_entity_keys),
        "n_instance_count_mismatch": sum(1 for x in ge4k_all if not x["instance_count_matches"]),
        "n_gen_fallback": sum(1 for x in ge4k_all if x["used_gen_fallback"]),
        "missing_cluster_entities_count_70": len(missing_entity_keys_by_t[70]),
        "missing_cluster_entities_count_30": len(missing_entity_keys_by_t[30]),
        "missing_cluster_assemblies_count_70": missing_asm_by_t[70],
        "missing_cluster_assemblies_count_30": missing_asm_by_t[30],
    }

    return {
        "audit_counts": audit_counts,
        "tie_break_sensitivity": tie_break_sensitivity,
        "largest_clusters_30": largest_clusters,
        "rows": rows,
    }


def check_baseline_parity(
    rows: list[dict[str, Any]],
    modern_csv: Path,
) -> dict[str, Any]:
    """Compare unclustered baseline rows against ``virtualfold_pdb_modern_breakdown.csv``."""
    if not modern_csv.is_file():
        return {"compared_against": str(modern_csv), "status": "baseline_file_not_found", "deltas": []}

    modern_map: dict[tuple[str, str, str], dict[str, str]] = {}
    with modern_csv.open("r", encoding="utf-8", newline="") as fh:
        for r in csv.DictReader(fh):
            modern_map[(r["dataset"], r["cohort"], r["length_bin"])] = r

    # Map our unclustered (cohort, length_bin) to (dataset, cohort, length_bin) in modern_breakdown.csv
    key_map = {
        ("all_time", ">=4k_all"): ("era_release", "all_time", ">=4k_all"),
        ("all_time", "4k-8k"): ("era_release", "all_time", "4k-8k"),
        ("all_time", "8k-16k"): ("era_release", "all_time", "8k-16k"),
        ("all_time", "16k-32k"): ("era_release", "all_time", "16k-32k"),
        ("all_time", ">=32k"): ("era_release", "all_time", ">=32k"),
        ("non_viral", ">=4k_all"): ("biology_viral", "non_viral", ">=4k_all"),
        ("viral", ">=4k_all"): ("biology_viral", "viral", ">=4k_all"),
        ("2023-2026", ">=4k_all"): ("era_release", "2023-2026", ">=4k_all"),
        ("non_viral_2023_2026", ">=4k_all"): ("biology_modern_cross", "non_viral_2023_2026", ">=4k_all"),
    }

    deltas: list[dict[str, Any]] = []
    exact_match = True
    for r in rows:
        if r["cluster_mode"] != "unclustered":
            continue
        mkey = key_map.get((r["cohort"], r["length_bin"]))
        if mkey is None or mkey not in modern_map:
            continue
        mr = modern_map[mkey]
        d_n = int(r["raw_assemblies"]) - int(mr["cohort_assemblies"])
        d_dedup = round(float(r["pct_dedup_total"]) - float(mr["pct_dedup_total"]), 4)
        d_med_m = round(float(r["median_m_given_ge2"]) - float(mr["median_m_given_ge2"]), 4)
        d_flop = round(
            float(r["flop_weighted_redundant_frac_all"]) - float(mr["flop_weighted_redundant_frac_all"]), 6
        )
        if any(x != 0 for x in (d_n, d_dedup, d_med_m, d_flop)):
            exact_match = False
        deltas.append(
            {
                "cohort": r["cohort"],
                "length_bin": r["length_bin"],
                "delta_assemblies": d_n,
                "delta_pct_dedup_total": d_dedup,
                "delta_median_m": d_med_m,
                "delta_flop_weighted_redundant_frac": d_flop,
            }
        )

    return {
        "compared_against": str(modern_csv),
        "exact_match": exact_match,
        "deltas": deltas,
    }


def rcsb_fetch_cluster_graphql(
    assembly_ids: list[str],
    *,
    batch_size: int = 200,
    max_workers: int = 4,
    ssl_ctx: ssl.SSLContext | None = None,
) -> list[dict[str, Any]]:
    """Fetch GraphQL assembly + polymer-entity cluster records with recursive split on batch errors."""
    if not assembly_ids:
        return []

    def _fetch_resilient(chunk: list[str]) -> list[dict[str, Any]]:
        try:
            data = _http_json(
                GRAPHQL_URL,
                {"query": GRAPHQL_QUERY_CLUSTER, "variables": {"ids": chunk}},
                ssl_ctx=ssl_ctx,
            )
            if data.get("errors"):
                raise RuntimeError(f"GraphQL errors: {data['errors'][:2]}")
            items = (data.get("data") or {}).get("assemblies") or []
            return [x for x in items if x is not None]
        except Exception:
            if len(chunk) <= 25:
                raise
            mid = len(chunk) // 2
            return _fetch_resilient(chunk[:mid]) + _fetch_resilient(chunk[mid:])

    chunks = [assembly_ids[i : i + batch_size] for i in range(0, len(assembly_ids), batch_size)]
    if max_workers <= 1 or len(chunks) == 1:
        out: list[dict[str, Any]] = []
        for c in chunks:
            out.extend(_fetch_resilient(c))
        return out

    ordered: list[list[dict[str, Any]]] = [[] for _ in chunks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_resilient, c): idx for idx, c in enumerate(chunks)}
        for fut in concurrent.futures.as_completed(futs):
            ordered[futs[fut]] = fut.result()

    out = []
    for part in ordered:
        out.extend(part)
    return out


def run_cluster_check(
    *,
    exhaustive_min_tokens: int = 4000,
    modern_cutoff_year: int = DEFAULT_MODERN_YEAR,
    batch_size: int = 200,
    max_workers: int = 4,
    out_csv: Path,
    out_json: Path,
    mirror_dir: Path | None = None,
    modern_baseline_csv: Path = Path("benchmarks/result-data/virtualfold_pdb_modern_breakdown.csv"),
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ssl_ctx = _build_ssl_context()
    prot_nodes = _subset_nodes("protein_only")

    ge4k_viral_nodes = _length_nodes(exhaustive_min_tokens, None) + prot_nodes + [_viral_tax_node()]
    viral_tax_total, viral_tax_id_list = rcsb_fetch_assembly_ids(ge4k_viral_nodes, ssl_ctx=ssl_ctx)
    viral_tax_ids = set(viral_tax_id_list)
    print(
        f"[viral-tax] protein_only >= {exhaustive_min_tokens} NCBI Viruses (10239): "
        f"{len(viral_tax_ids)} (reported={viral_tax_total})",
        flush=True,
    )

    parsed_by_bin: dict[str, list[dict[str, Any]]] = {}
    for bin_name, lo, hi in LENGTH_BINS:
        if lo < exhaustive_min_tokens:
            continue
        nodes = _length_nodes(lo, hi) + prot_nodes
        total, ids = rcsb_fetch_assembly_ids(nodes, max_ids=None, ssl_ctx=ssl_ctx)
        records = rcsb_fetch_cluster_graphql(
            ids,
            batch_size=batch_size,
            max_workers=max_workers,
            ssl_ctx=ssl_ctx,
        )
        if len(records) != len(ids):
            print(
                f"[warn] {bin_name}: requested {len(ids)} assembly IDs, GraphQL returned {len(records)}",
                flush=True,
            )
        parsed = [parse_clustered_assembly_record(rec, viral_tax_ids=viral_tax_ids) for rec in records]
        parsed_by_bin[bin_name] = parsed
        print(
            f"[fetch] {bin_name:7s} total={total:5d} inspected={len(parsed):5d} "
            f"elapsed={time.perf_counter() - t0:5.1f}s",
            flush=True,
        )

    report = build_cluster_report(
        parsed_by_bin=parsed_by_bin,
        modern_cutoff_year=modern_cutoff_year,
        cutoffs=IDENTITY_CUTOFFS,
    )
    report["audit_counts"]["viral_tax_10239_search_count"] = viral_tax_total
    parity = check_baseline_parity(report["rows"], modern_baseline_csv)

    rows = report["rows"]
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    meta: dict[str, Any] = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "RCSB PDB Search API v2 + Data GraphQL API (live)",
        "subset": "protein_only",
        "exhaustive_min_tokens": exhaustive_min_tokens,
        "modern_cutoff_year": modern_cutoff_year,
        "identity_cutoffs": list(IDENTITY_CUTOFFS),
        "cluster_modes": {
            "stoichiometry_cluster": (
                "Canonical sorted multiset of (rcsb_sequence_identity_cluster_id_T, copy_count) "
                "across all polymer entities present in the biological assembly; collapses duplicate "
                "apo/holo depositions of the same complex stoichiometry into 1 deterministic "
                "representative (lexicographically first assembly rcsb_id)."
            ),
            "subunit_set_cluster": (
                "Canonical sorted unique set of rcsb_sequence_identity_cluster_id_T across all "
                "polymer entities in the biological assembly (ignoring copy counts); collapses all "
                "stoichiometric variants of the same protein family into 1 cluster. Main rows use "
                "lexicographically first rcsb_id; tie_break_sensitivity reports lex_last and exact "
                "uniform-cluster expectation."
            ),
        },
        "missing_cluster_policy": (
            "Polymer entities without an official RCSB sequence_identity cluster ID at cutoff T "
            "(e.g., short peptides or unclustered chains) fall back to unique key "
            "UNCLUSTERED:<entry_id>_<entity_id> and are counted in audit_counts and "
            "missing_cluster_assemblies."
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "baseline_parity_check": parity,
        **report,
    }
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")

    if mirror_dir is not None:
        mirror_dir.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(out_csv, mirror_dir / out_csv.name)
        shutil.copyfile(out_json, mirror_dir / out_json.name)
        print(f"[mirror] wrote CSV/JSON to {mirror_dir}", flush=True)

    _print_summary(meta)
    return meta


def _print_summary(meta: dict[str, Any]) -> None:
    print("\n=== Sequence-Clustered Non-Redundant Check (protein_only, exhaustive >=4k) ===", flush=True)
    for r in meta["rows"]:
        print(
            f"  T={r['identity_cutoff']:4s} {r['cluster_mode']:21s} {r['cohort']:19s} {r['length_bin']:8s} "
            f"raw={r['raw_assemblies']:5d} -> cl={r['clustered_assemblies']:4d} ({r['reduction_ratio']:4.2f}x) "
            f"dedup={r['pct_dedup_total']:5.1f}% (exact={r['pct_exact_am']:5.1f}%, part={r['pct_partial_am_b1']:4.1f}%) "
            f"medM={r['median_m_given_ge2']:5.1f} p75={r['p75_m_given_ge2']:5.1f} p90={r['p90_m_given_ge2']:5.1f} "
            f"flopW={100*r['flop_weighted_redundant_frac_all']:5.1f}%",
            flush=True,
        )
    print("\n=== Tie-Break Sensitivity (subunit_set_cluster) ===", flush=True)
    for s in meta["tie_break_sensitivity"]:
        print(
            f"  T={s['identity_cutoff']:2d}% {s['cohort']:10s} K={s['clustered_assemblies']:4d} | "
            f"dedup: lex_first={s['lex_first_pct_dedup_total']:5.1f}% "
            f"lex_last={s['lex_last_pct_dedup_total']:5.1f}% "
            f"unif_exp={s['uniform_expectation_pct_dedup_total']:5.1f}% | "
            f"medM: {s['lex_first_median_m']:.1f}/{s['lex_last_median_m']:.1f}/{s['uniform_expectation_median_m']:.1f}",
            flush=True,
        )
    print("\n=== Audit & Baseline Parity ===", flush=True)
    print("  audit_counts:", json.dumps(meta["audit_counts"]), flush=True)
    print("  baseline_parity exact_match:", meta["baseline_parity_check"].get("exact_match"), flush=True)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_pdb_cluster_check.csv"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_pdb_cluster_check.json"),
    )
    parser.add_argument(
        "--mirror-dir",
        type=Path,
        default=None,
        help="Optional directory to mirror the output CSV and JSON files.",
    )
    parser.add_argument("--exhaustive-min-tokens", type=int, default=4000)
    parser.add_argument("--modern-cutoff-year", type=int, default=DEFAULT_MODERN_YEAR)
    parser.add_argument("--batch-size", type=int, default=200)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args(argv)
    run_cluster_check(
        exhaustive_min_tokens=args.exhaustive_min_tokens,
        modern_cutoff_year=args.modern_cutoff_year,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        out_csv=args.out_csv,
        out_json=args.out_json,
        mirror_dir=args.mirror_dir,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
