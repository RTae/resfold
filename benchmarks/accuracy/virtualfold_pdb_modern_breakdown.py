#!/usr/bin/env python3
"""Reproducible 0-GPU RCSB PDB modern-era, viral/non-viral, and redundancy breakdown for VirtualFold.

Extends ``benchmarks/accuracy/virtualfold_pdb_symmetry_census.py`` without modifying it, querying the
live RCSB PDB Search API v2 and Data GraphQL API (``protein_only`` subset) to produce three empirical
datasets in ``benchmarks/result-data/virtualfold_pdb_modern_breakdown.{csv,json}``:

  1. Modern ``2023-2026`` vs. legacy ``<=2022`` (and ``all_time``) breakdown across all exhaustive
     ``>=4k`` ``protein_only`` assemblies (partitioned by ``initial_release_date`` and verified by
     ``deposit_date``) across ``4k-8k``, ``8k-16k``, ``16k-32k``, ``>=32k``, and ``>=4k_all``.
  2. Viral vs. Non-viral biological breakdown across all exhaustive ``>=4k`` ``protein_only``
     assemblies using NCBI Viruses taxonomy lineage (``10239``) plus conservative keyword/title
     screening, together with cross-tabulation by era (``2023-2026`` vs. ``<=2022``) and the top
     non-viral structural categories (``struct_keywords.pdbx_keywords``).
  3. Token-weighted, pair-memory-weighted (``L^2``), Trunk-FLOP-weighted (``L^3``), and per-assembly
     exact redundant fraction ``(1 - 1/M)`` summary across all 6 length bins (``<2k`` through ``>=32k``,
     ``protein_only``), where ``M = gcd(entity_copies)`` and ``M = 1`` contributes ``0.0`` as a strict
     conservative lower bound on sequence-quotient redundancy.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import csv
import datetime as dt
import json
import math
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from benchmarks.accuracy.virtualfold_pdb_symmetry_census import (  # noqa: E402
    GRAPHQL_URL,
    LENGTH_BINS,
    SEARCH_URL,
    _length_nodes,
    _quantile,
    _subset_nodes,
    classify_assembly_stoichiometry,
    parse_stoichiometry_copies,
)

try:
    import certifi as _certifi  # type: ignore[import-not-found]
except ImportError:
    _certifi = None

USER_AGENT = "virtualfold-pdb-modern-breakdown/1 (python urllib)"
VIRAL_NCBI_TAXONOMY_ID = "10239"
DEFAULT_MODERN_YEAR = 2023
DEFAULT_TOP_KEYWORDS = 15

GRAPHQL_QUERY_RICH = """query($ids: [String!]!) {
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
    }
  }
}"""

GRAPHQL_QUERY_SMALL = """query($ids: [String!]!) {
  assemblies(assembly_ids: $ids) {
    rcsb_id
    rcsb_assembly_info {
      polymer_monomer_count
      polymer_entity_count
      polymer_entity_instance_count
    }
    rcsb_struct_symmetry {
      kind
      symbol
      stoichiometry
    }
    entry {
      rcsb_entry_info {
        experimental_method
      }
    }
  }
}"""

_YEAR_RE = re.compile(r"^(\d{4})\b")

# Strip cellular antiviral / anti-phage defense phrases before viral keyword matching so host
# immunity complexes (e.g., Zorya anti-bacteriophage ZorAB) are not mislabeled as viruses.
_ANTI_VIRAL_RE = re.compile(
    r"\banti[- ]?(?:viral|virus|phage|bacteriophage)\b"
    r"|\bphage[- ]?display\b"
    r"|\b(?:phage|viral)[- ]?(?:defense|defence|resistance|immunity)\b",
    re.IGNORECASE,
)

_VIRAL_KEYWORD_RE = re.compile(
    r"\b(?:virus|viral|virion|capsid|procapsid|nucleocapsid|"
    r"phage|bacteriophage|cyanophage|prophage|viroid|retrovirus)\b",
    re.IGNORECASE,
)

_VIRAL_TITLE_RE = re.compile(
    r"\b(?:virus|viral|virion|capsid|procapsid|nucleocapsid|"
    r"bacteriophage|phage|cyanophage|prophage|viroid|"
    r"retrovirus|coronavirus|adenovirus|picornavirus|parvovirus|"
    r"herpesvirus|flavivirus|rotavirus|norovirus|polyomavirus|"
    r"papillomavirus|lentivirus|sars-cov|hiv-1)\b",
    re.IGNORECASE,
)

_CA_FALLBACK_PATHS = (
    "/opt/homebrew/etc/ca-certificates/cert.pem",
    "/etc/ssl/certs/ca-certificates.crt",
)


def _build_ssl_context() -> ssl.SSLContext:
    if _certifi is not None:
        return ssl.create_default_context(cafile=_certifi.where())
    env_ca = os.environ.get("SSL_CERT_FILE")
    if env_ca and Path(env_ca).is_file():
        return ssl.create_default_context(cafile=env_ca)
    for candidate in _CA_FALLBACK_PATHS:
        if Path(candidate).is_file():
            return ssl.create_default_context(cafile=candidate)
    return ssl.create_default_context()


def _http_json(
    url: str,
    payload: dict[str, Any],
    *,
    timeout: float = 45.0,
    retries: int = 5,
    ssl_ctx: ssl.SSLContext | None = None,
) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    ctx = ssl_ctx if ssl_ctx is not None else _build_ssl_context()
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ctx) as resp:
                txt = resp.read().decode("utf-8")
                return json.loads(txt) if txt.strip() else {}
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            if isinstance(exc, urllib.error.HTTPError) and exc.code is not None:
                if 400 <= exc.code < 500 and exc.code not in (408, 429):
                    raise
            if attempt + 1 >= retries:
                break
            time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _viral_tax_node() -> dict[str, Any]:
    return {
        "type": "terminal",
        "service": "text",
        "parameters": {
            "attribute": "rcsb_entity_source_organism.taxonomy_lineage.id",
            "operator": "exact_match",
            "value": VIRAL_NCBI_TAXONOMY_ID,
        },
    }


def rcsb_search_count(nodes: list[dict[str, Any]], *, ssl_ctx: ssl.SSLContext | None = None) -> int:
    data = _http_json(
        SEARCH_URL,
        {
            "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
            "return_type": "assembly",
            "request_options": {"return_counts": True},
        },
        ssl_ctx=ssl_ctx,
    )
    return int(data.get("total_count", 0))


def rcsb_fetch_assembly_ids(
    nodes: list[dict[str, Any]],
    *,
    max_ids: int | None = None,
    page_size: int = 5000,
    ssl_ctx: ssl.SSLContext | None = None,
) -> tuple[int, list[str]]:
    """Fetch assembly IDs deterministically sorted by rcsb_id (same stride rule as base census)."""
    total = rcsb_search_count(nodes, ssl_ctx=ssl_ctx)
    if total == 0:
        return 0, []
    want = total if max_ids is None else min(total, max_ids)
    if max_ids is not None and total > max_ids:
        chunk = 200
        n_chunks = max(1, want // chunk)
        stride = max(chunk, total // n_chunks)
        ids: list[str] = []
        for idx in range(n_chunks):
            start = idx * stride
            if start >= total:
                break
            rows = min(chunk, total - start, want - len(ids))
            if rows <= 0:
                break
            data = _http_json(
                SEARCH_URL,
                {
                    "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
                    "return_type": "assembly",
                    "request_options": {
                        "paginate": {"start": start, "rows": rows},
                        "sort": [{"sort_by": "rcsb_id", "direction": "asc"}],
                    },
                },
                ssl_ctx=ssl_ctx,
            )
            ids.extend(str(item["identifier"]) for item in data.get("result_set", []))
        return total, ids

    ids = []
    start = 0
    while start < want:
        rows = min(page_size, want - start)
        data = _http_json(
            SEARCH_URL,
            {
                "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
                "return_type": "assembly",
                "request_options": {
                    "paginate": {"start": start, "rows": rows},
                    "sort": [{"sort_by": "rcsb_id", "direction": "asc"}],
                },
            },
            ssl_ctx=ssl_ctx,
        )
        batch = [str(item["identifier"]) for item in data.get("result_set", [])]
        if not batch:
            break
        ids.extend(batch)
        start += len(batch)
    return total, ids


def rcsb_fetch_graphql_assemblies(
    assembly_ids: list[str],
    *,
    query: str,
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
            {"query": query, "variables": {"ids": chunk}},
            ssl_ctx=ssl_ctx,
        )
        if data.get("errors"):
            raise RuntimeError(f"RCSB GraphQL returned errors: {data['errors'][:2]}")
        items = (data.get("data") or {}).get("assemblies") or []
        return [x for x in items if x is not None]

    if max_workers <= 1 or len(chunks) == 1:
        out: list[dict[str, Any]] = []
        for chunk in chunks:
            out.extend(_fetch_chunk(chunk))
        return out

    ordered_results: list[list[dict[str, Any]]] = [[] for _ in chunks]
    with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as pool:
        futs = {pool.submit(_fetch_chunk, chunk): idx for idx, chunk in enumerate(chunks)}
        for fut in concurrent.futures.as_completed(futs):
            ordered_results[futs[fut]] = fut.result()

    out = []
    for part in ordered_results:
        out.extend(part)
    return out


def parse_iso_year(date_str: str | None) -> int | None:
    """Extract the 4-digit year from an RCSB ISO timestamp like ``2024-03-11T00:00:00Z``."""
    if not date_str:
        return None
    m = _YEAR_RE.match(str(date_str).strip())
    return int(m.group(1)) if m is not None else None


def normalize_pdbx_keyword(keyword: str | None) -> str:
    """Normalize ``struct_keywords.pdbx_keywords`` to uppercase single-spaced labels."""
    if not keyword:
        return "UNCLASSIFIED"
    cleaned = " ".join(str(keyword).strip().upper().split())
    return cleaned if cleaned else "UNCLASSIFIED"


def classify_viral_entry(
    *,
    is_tax_viral: bool,
    pdbx_keywords: str | None,
    title: str | None,
) -> tuple[bool, str]:
    """Classify an assembly as Viral vs. Non-viral using NCBI taxonomy + conservative text screening.

    Returns ``(is_viral, reason)`` where ``reason`` is one of ``"tax_10239"``, ``"keyword"``,
    ``"title"``, or ``"non_viral"``.
    """
    if is_tax_viral:
        return True, "tax_10239"
    kw_clean = _ANTI_VIRAL_RE.sub(" ", str(pdbx_keywords or ""))
    if _VIRAL_KEYWORD_RE.search(kw_clean):
        return True, "keyword"
    title_clean = _ANTI_VIRAL_RE.sub(" ", str(title or ""))
    if _VIRAL_TITLE_RE.search(title_clean):
        return True, "title"
    return False, "non_viral"


def _is_em_method(method: str | None) -> bool:
    if not method:
        return False
    norm = str(method).strip().upper()
    return norm in {"EM", "ELECTRON MICROSCOPY"}


def parse_assembly_record(
    rec: dict[str, Any],
    *,
    viral_tax_ids: set[str],
) -> dict[str, Any]:
    """Flatten one RCSB GraphQL assembly record into normalized stoichiometry and metadata fields."""
    asm_id = str(rec.get("rcsb_id") or "")
    info = rec.get("rcsb_assembly_info") or {}
    syms = rec.get("rcsb_struct_symmetry") or []
    global_sym = next((s for s in syms if s.get("kind") == "Global Symmetry"), None)
    sym_symbol = str(global_sym.get("symbol") or "C1") if global_sym else "C1"
    is_3d_sym = sym_symbol != "C1"

    copies = parse_stoichiometry_copies(global_sym.get("stoichiometry") if global_sym else None)
    cls = classify_assembly_stoichiometry(
        copies,
        entity_count=info.get("polymer_entity_count"),
        instance_count=info.get("polymer_entity_instance_count"),
    )

    entry = rec.get("entry") or {}
    acc = entry.get("rcsb_accession_info") or {}
    struct = entry.get("struct") or {}
    kws = entry.get("struct_keywords") or {}
    einfo = entry.get("rcsb_entry_info") or {}

    release_year = parse_iso_year(acc.get("initial_release_date"))
    deposit_year = parse_iso_year(acc.get("deposit_date"))
    pdbx_kw_raw = kws.get("pdbx_keywords")
    title = struct.get("title")
    is_viral, viral_reason = classify_viral_entry(
        is_tax_viral=(asm_id in viral_tax_ids),
        pdbx_keywords=pdbx_kw_raw,
        title=title,
    )

    tokens = int(info.get("polymer_monomer_count") or 0)
    gcd_m = int(cls["gcd_m"])
    redundant_frac = (gcd_m - 1.0) / float(gcd_m) if gcd_m >= 2 else 0.0

    return {
        "rcsb_id": asm_id,
        "tokens": tokens,
        "is_3d_sym": is_3d_sym,
        "regime": str(cls["regime"]),
        "gcd_m": gcd_m,
        "dominant_m": int(cls["dominant_m"]),
        "redundant_frac": redundant_frac,
        "release_year": release_year,
        "deposit_year": deposit_year,
        "is_em": _is_em_method(einfo.get("experimental_method")),
        "pdbx_keywords": normalize_pdbx_keyword(pdbx_kw_raw),
        "is_viral": is_viral,
        "viral_reason": viral_reason,
    }


def _float_quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo]) * (1.0 - (pos - lo)) + float(sorted_vals[hi]) * (pos - lo)


def summarize_parsed_cohort(
    *,
    dataset: str,
    cohort: str,
    length_bin: str,
    min_tokens: int,
    max_tokens_excl: int,
    sampling_mode: str,
    bin_total_assemblies: int,
    reference_assemblies: int,
    items: list[dict[str, Any]],
) -> dict[str, Any]:
    """Aggregate normalized assembly items into one tidy summary row."""
    n = len(items)
    denom = max(1, n)
    ref_denom = max(1, reference_assemblies)

    n_exact_am = 0
    n_partial = 0
    n_unique_m1 = 0
    n_3d_sym = 0
    n_seq_dedup_despite_c1 = 0
    n_em = 0

    gcd_ms_ge2: list[int] = []
    red_ge2: list[float] = []
    red_all: list[float] = []
    dom_m_partial: list[int] = []
    token_counts: list[int] = []

    tokens_dedup = 0
    tokens_exact_am = 0
    max_tok = max((int(it["tokens"]) for it in items), default=0)
    scale = float(max(1, max_tok))

    sum_w1 = 0.0
    sum_w1_red = 0.0
    sum_w2 = 0.0
    sum_w2_red = 0.0
    sum_w3 = 0.0
    sum_w3_red = 0.0

    for it in items:
        regime = it["regime"]
        is_3d_sym = bool(it["is_3d_sym"])
        gcd_m = int(it["gcd_m"])
        rf = float(it["redundant_frac"])
        tok = int(it["tokens"])

        token_counts.append(tok)
        red_all.append(rf)
        if is_3d_sym:
            n_3d_sym += 1
        if it["is_em"]:
            n_em += 1

        if regime == "exact_am":
            n_exact_am += 1
            gcd_ms_ge2.append(gcd_m)
            red_ge2.append(rf)
            tokens_exact_am += tok
            tokens_dedup += tok
            if not is_3d_sym:
                n_seq_dedup_despite_c1 += 1
        elif regime == "partial_am_b1":
            n_partial += 1
            dom_m_partial.append(int(it["dominant_m"]))
            tokens_dedup += tok
            if not is_3d_sym:
                n_seq_dedup_despite_c1 += 1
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
    red_all.sort()
    dom_m_partial.sort()
    token_counts.sort()

    total_tokens = sum(token_counts)
    tok_denom = max(1, total_tokens)

    return {
        "dataset": dataset,
        "cohort": cohort,
        "length_bin": length_bin,
        "min_tokens": min_tokens,
        "max_tokens_excl": max_tokens_excl,
        "sampling_mode": sampling_mode,
        "bin_total_assemblies": bin_total_assemblies,
        "reference_assemblies": reference_assemblies,
        "cohort_assemblies": n,
        "pct_of_reference": round(100.0 * n / ref_denom, 2),
        "n_exact_am": n_exact_am,
        "n_partial_am_b1": n_partial,
        "n_unique_m1": n_unique_m1,
        "pct_exact_am": round(100.0 * n_exact_am / denom, 2),
        "pct_partial_am_b1": round(100.0 * n_partial / denom, 2),
        "pct_dedup_total": round(100.0 * (n_exact_am + n_partial) / denom, 2),
        "pct_unique_m1": round(100.0 * n_unique_m1 / denom, 2),
        "pct_3d_sym": round(100.0 * n_3d_sym / denom, 2),
        "pct_seq_dedup_despite_3d_c1": round(100.0 * n_seq_dedup_despite_c1 / denom, 2),
        "pct_em": round(100.0 * n_em / denom, 2),
        "median_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.50), 2),
        "p75_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.75), 2),
        "p90_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.90), 2),
        "median_redundant_frac_given_ge2": round(_float_quantile(red_ge2, 0.50), 4),
        "mean_redundant_frac_given_ge2": round(sum(red_ge2) / max(1, len(red_ge2)), 4),
        "median_redundant_frac_all": round(_float_quantile(red_all, 0.50), 4),
        "mean_redundant_frac_all": round(sum(red_all) / denom, 4),
        "mean_tokens": round(total_tokens / denom, 1),
        "median_tokens": round(_quantile(token_counts, 0.50), 1),
        "total_tokens_inspected": total_tokens,
        "token_weighted_pct_dedup_total": round(100.0 * tokens_dedup / tok_denom, 2),
        "token_weighted_pct_exact_am": round(100.0 * tokens_exact_am / tok_denom, 2),
        "token_weighted_redundant_frac_all": round(sum_w1_red / sum_w1, 4) if sum_w1 > 0 else 0.0,
        "pair_mem_weighted_redundant_frac_all": round(sum_w2_red / sum_w2, 4) if sum_w2 > 0 else 0.0,
        "flop_weighted_redundant_frac_all": round(sum_w3_red / sum_w3, 4) if sum_w3 > 0 else 0.0,
        "median_dominant_m_partial": round(_quantile(dom_m_partial, 0.50), 2),
    }


def _year_cohort_label(year: int | None, cutoff: int) -> str | None:
    if year is None:
        return None
    return f"{cutoff}-2026" if year >= cutoff else f"<={cutoff - 1}"


def build_all_datasets(
    *,
    bin_totals: dict[str, int],
    parsed_by_bin: dict[str, list[dict[str, Any]]],
    exhaustive_min_tokens: int = 4000,
    modern_cutoff_year: int = DEFAULT_MODERN_YEAR,
    top_keywords: int = DEFAULT_TOP_KEYWORDS,
) -> dict[str, Any]:
    """Build all three empirical datasets from parsed per-bin assembly records."""
    modern_label = f"{modern_cutoff_year}-2026"
    legacy_label = f"<={modern_cutoff_year - 1}"

    ge4k_bins = [(b, lo, hi) for b, lo, hi in LENGTH_BINS if lo >= exhaustive_min_tokens]
    ge4k_all_items: list[dict[str, Any]] = []
    ge4k_total_count = 0
    for b, _, _ in ge4k_bins:
        ge4k_all_items.extend(parsed_by_bin.get(b, []))
        ge4k_total_count += int(bin_totals.get(b, 0))

    ge4k_specs: list[tuple[str, int, int, int, list[dict[str, Any]]]] = [
        (b, lo, hi if hi is not None else -1, int(bin_totals.get(b, 0)), parsed_by_bin.get(b, []))
        for b, lo, hi in ge4k_bins
    ]
    ge4k_specs.append((">=4k_all", exhaustive_min_tokens, -1, ge4k_total_count, ge4k_all_items))

    # Dataset 1a & 1b: Modern 2023-2026 vs <=2022 vs all_time (by release year and by deposit year)
    era_release_rows: list[dict[str, Any]] = []
    era_deposit_rows: list[dict[str, Any]] = []
    for ds_name, year_key, out_list in (
        ("era_release", "release_year", era_release_rows),
        ("era_deposit", "deposit_year", era_deposit_rows),
    ):
        for bin_name, lo, hi_excl, bin_tot, items in ge4k_specs:
            modern_items = [it for it in items if _year_cohort_label(it[year_key], modern_cutoff_year) == modern_label]
            legacy_items = [it for it in items if _year_cohort_label(it[year_key], modern_cutoff_year) == legacy_label]
            for cohort_name, cohort_items in (
                (modern_label, modern_items),
                (legacy_label, legacy_items),
                ("all_time", items),
            ):
                out_list.append(
                    summarize_parsed_cohort(
                        dataset=ds_name,
                        cohort=cohort_name,
                        length_bin=bin_name,
                        min_tokens=lo,
                        max_tokens_excl=hi_excl,
                        sampling_mode="exhaustive",
                        bin_total_assemblies=bin_tot,
                        reference_assemblies=len(items),
                        items=cohort_items,
                    )
                )

    # Dataset 2a: Viral vs Non-viral breakdown across exhaustive >=4k bins
    biology_viral_rows: list[dict[str, Any]] = []
    biology_modern_cross_rows: list[dict[str, Any]] = []
    for bin_name, lo, hi_excl, bin_tot, items in ge4k_specs:
        non_viral = [it for it in items if not it["is_viral"]]
        viral = [it for it in items if it["is_viral"]]
        for cohort_name, cohort_items in (("non_viral", non_viral), ("viral", viral)):
            biology_viral_rows.append(
                summarize_parsed_cohort(
                    dataset="biology_viral",
                    cohort=cohort_name,
                    length_bin=bin_name,
                    min_tokens=lo,
                    max_tokens_excl=hi_excl,
                    sampling_mode="exhaustive",
                    bin_total_assemblies=bin_tot,
                    reference_assemblies=len(items),
                    items=cohort_items,
                )
            )
        # Cross-tab: Non-viral vs Viral within modern 2023-2026 and legacy <=2022 (release year)
        for era_lbl, era_suffix in ((modern_label, f"{modern_cutoff_year}_2026"), (legacy_label, f"le_{modern_cutoff_year - 1}")):
            era_items = [it for it in items if _year_cohort_label(it["release_year"], modern_cutoff_year) == era_lbl]
            for bio_lbl, pred in (("non_viral", False), ("viral", True)):
                sub = [it for it in era_items if bool(it["is_viral"]) is pred]
                biology_modern_cross_rows.append(
                    summarize_parsed_cohort(
                        dataset="biology_modern_cross",
                        cohort=f"{bio_lbl}_{era_suffix}",
                        length_bin=bin_name,
                        min_tokens=lo,
                        max_tokens_excl=hi_excl,
                        sampling_mode="exhaustive",
                        bin_total_assemblies=bin_tot,
                        reference_assemblies=len(era_items),
                        items=sub,
                    )
                )

    # Dataset 2b: Top non-viral structural categories (struct_keywords.pdbx_keywords) across >=4k_all
    non_viral_ge4k = [it for it in ge4k_all_items if not it["is_viral"]]
    kw_counts = Counter(it["pdbx_keywords"] for it in non_viral_ge4k)
    non_viral_top_kw_rows: list[dict[str, Any]] = []
    covered_top_kw = 0
    for kw, _count in kw_counts.most_common(top_keywords):
        kw_items = [it for it in non_viral_ge4k if it["pdbx_keywords"] == kw]
        covered_top_kw += len(kw_items)
        non_viral_top_kw_rows.append(
            summarize_parsed_cohort(
                dataset="non_viral_top_keywords",
                cohort=kw,
                length_bin=">=4k_all",
                min_tokens=exhaustive_min_tokens,
                max_tokens_excl=-1,
                sampling_mode="exhaustive",
                bin_total_assemblies=ge4k_total_count,
                reference_assemblies=len(non_viral_ge4k),
                items=kw_items,
            )
        )

    # Dataset 3: Token-weighted & redundant-FLOP summary across all 6 length bins (+ >=4k_all)
    length_bin_redundancy_rows: list[dict[str, Any]] = []
    for bin_name, lo, hi in LENGTH_BINS:
        items = parsed_by_bin.get(bin_name, [])
        exhaustive = lo >= exhaustive_min_tokens
        length_bin_redundancy_rows.append(
            summarize_parsed_cohort(
                dataset="length_bin_redundancy",
                cohort="protein_only",
                length_bin=bin_name,
                min_tokens=lo,
                max_tokens_excl=hi if hi is not None else -1,
                sampling_mode="exhaustive" if exhaustive else "uniform_strided_sample",
                bin_total_assemblies=int(bin_totals.get(bin_name, 0)),
                reference_assemblies=len(items),
                items=items,
            )
        )
    length_bin_redundancy_rows.append(
        summarize_parsed_cohort(
            dataset="length_bin_redundancy",
            cohort="protein_only",
            length_bin=">=4k_all",
            min_tokens=exhaustive_min_tokens,
            max_tokens_excl=-1,
            sampling_mode="exhaustive",
            bin_total_assemblies=ge4k_total_count,
            reference_assemblies=len(ge4k_all_items),
            items=ge4k_all_items,
        )
    )

    reason_counts = Counter(it["viral_reason"] for it in ge4k_all_items)
    audit_counts = {
        "total_ge4k_assemblies": len(ge4k_all_items),
        "n_missing_release_year": sum(1 for it in ge4k_all_items if it["release_year"] is None),
        "n_missing_deposit_year": sum(1 for it in ge4k_all_items if it["deposit_year"] is None),
        "n_non_viral_total": int(reason_counts.get("non_viral", 0)),
        "n_viral_total": len(ge4k_all_items) - int(reason_counts.get("non_viral", 0)),
        "n_viral_tax_10239": int(reason_counts.get("tax_10239", 0)),
        "n_viral_keyword_only": int(reason_counts.get("keyword", 0)),
        "n_viral_title_only": int(reason_counts.get("title", 0)),
        "top_non_viral_keyword_count": len(non_viral_top_kw_rows),
        "top_non_viral_keyword_coverage_pct": round(
            100.0 * covered_top_kw / max(1, len(non_viral_ge4k)), 2
        ),
    }

    all_rows = (
        era_release_rows
        + era_deposit_rows
        + biology_viral_rows
        + biology_modern_cross_rows
        + non_viral_top_kw_rows
        + length_bin_redundancy_rows
    )

    return {
        "audit_counts": audit_counts,
        "era_release": era_release_rows,
        "era_deposit": era_deposit_rows,
        "biology_viral": biology_viral_rows,
        "biology_modern_cross": biology_modern_cross_rows,
        "non_viral_top_keywords": non_viral_top_kw_rows,
        "length_bin_redundancy": length_bin_redundancy_rows,
        "rows": all_rows,
    }


def run_modern_breakdown(
    *,
    small_bin_sample: int = 2000,
    exhaustive_min_tokens: int = 4000,
    modern_cutoff_year: int = DEFAULT_MODERN_YEAR,
    top_keywords: int = DEFAULT_TOP_KEYWORDS,
    batch_size: int = 350,
    max_workers: int = 4,
    out_csv: Path,
    out_json: Path,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    ssl_ctx = _build_ssl_context()
    prot_nodes = _subset_nodes("protein_only")

    # Fetch authoritative NCBI Viruses (taxonomy_lineage.id = 10239) IDs for protein_only >= 4k.
    ge4k_viral_nodes = _length_nodes(exhaustive_min_tokens, None) + prot_nodes + [_viral_tax_node()]
    viral_tax_total, viral_tax_id_list = rcsb_fetch_assembly_ids(ge4k_viral_nodes, ssl_ctx=ssl_ctx)
    viral_tax_ids = set(viral_tax_id_list)
    print(
        f"[viral-tax] protein_only >= {exhaustive_min_tokens} with NCBI Viruses (10239): "
        f"{len(viral_tax_ids)} (reported total={viral_tax_total})",
        flush=True,
    )

    bin_totals: dict[str, int] = {}
    parsed_by_bin: dict[str, list[dict[str, Any]]] = {}

    for bin_name, lo, hi in LENGTH_BINS:
        nodes = _length_nodes(lo, hi) + prot_nodes
        exhaustive = lo >= exhaustive_min_tokens
        max_ids = None if exhaustive else small_bin_sample
        total, ids = rcsb_fetch_assembly_ids(nodes, max_ids=max_ids, ssl_ctx=ssl_ctx)
        bin_totals[bin_name] = total

        query = GRAPHQL_QUERY_RICH if exhaustive else GRAPHQL_QUERY_SMALL
        records = rcsb_fetch_graphql_assemblies(
            ids,
            query=query,
            batch_size=batch_size,
            max_workers=max_workers,
            ssl_ctx=ssl_ctx,
        )
        if len(records) != len(ids):
            print(
                f"[warn] {bin_name}: requested {len(ids)} assembly IDs, GraphQL returned {len(records)}",
                flush=True,
            )
        parsed = [parse_assembly_record(rec, viral_tax_ids=viral_tax_ids) for rec in records]
        parsed_by_bin[bin_name] = parsed
        print(
            f"[fetch] {bin_name:7s} total={total:7d} inspected={len(parsed):5d} "
            f"mode={'exhaustive' if exhaustive else 'strided'} elapsed={time.perf_counter() - t0:5.1f}s",
            flush=True,
        )

    datasets = build_all_datasets(
        bin_totals=bin_totals,
        parsed_by_bin=parsed_by_bin,
        exhaustive_min_tokens=exhaustive_min_tokens,
        modern_cutoff_year=modern_cutoff_year,
        top_keywords=top_keywords,
    )
    datasets["audit_counts"]["viral_tax_10239_search_count"] = viral_tax_total

    rows = datasets["rows"]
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
        "small_bin_sample": small_bin_sample,
        "modern_cutoff_year": modern_cutoff_year,
        "partial_chain_threshold": 0.50,
        "viral_classification_rule": (
            "Viral if NCBI taxonomy_lineage.id == 10239 (Viruses) OR normalized "
            "struct_keywords.pdbx_keywords / struct.title matches viral/capsid/phage terms "
            "after stripping cellular antiviral/anti-phage defense and phage-display phrases; "
            "otherwise Non-viral."
        ),
        "redundancy_metric_note": (
            "Exact redundant pair-memory and Trunk-FLOP fraction uses exact global M = gcd(entity_copies): "
            "(1 - 1/M) for exact_am (M >= 2) and 0.0 for M = 1 (including partial_am_b1, strict conservative "
            "lower bound). Token-weighted, pair-memory-weighted, and Trunk-FLOP-weighted averages weight "
            "(1 - 1/M) by L, L^2, and L^3 respectively."
        ),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        **datasets,
    }
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    _print_summary(meta)
    return meta


def _print_summary(meta: dict[str, Any]) -> None:
    print("\n=== Dataset 1: Modern 2023-2026 vs <=2022 (release year, exhaustive >=4k) ===", flush=True)
    for r in meta["era_release"]:
        print(
            f"  {r['length_bin']:8s} {r['cohort']:10s} n={r['cohort_assemblies']:5d} ({r['pct_of_reference']:5.1f}%) "
            f"EM={r['pct_em']:5.1f}% dedup={r['pct_dedup_total']:5.1f}% "
            f"(exact={r['pct_exact_am']:5.1f}%, part={r['pct_partial_am_b1']:4.1f}%) "
            f"medM={r['median_m_given_ge2']:5.1f} medRed(M>=2)={100*r['median_redundant_frac_given_ge2']:5.1f}%",
            flush=True,
        )

    print("\n=== Dataset 2a: Viral vs Non-viral (exhaustive >=4k) ===", flush=True)
    for r in meta["biology_viral"]:
        print(
            f"  {r['length_bin']:8s} {r['cohort']:10s} n={r['cohort_assemblies']:5d} ({r['pct_of_reference']:5.1f}%) "
            f"EM={r['pct_em']:5.1f}% dedup={r['pct_dedup_total']:5.1f}% "
            f"(exact={r['pct_exact_am']:5.1f}%, part={r['pct_partial_am_b1']:4.1f}%) "
            f"medM={r['median_m_given_ge2']:5.1f}",
            flush=True,
        )

    print("\n=== Dataset 2b: Top Non-viral pdbx_keywords (>=4k_all) ===", flush=True)
    for r in meta["non_viral_top_keywords"][:10]:
        print(
            f"  {r['cohort']:28s} n={r['cohort_assemblies']:4d} ({r['pct_of_reference']:5.1f}%) "
            f"dedup={r['pct_dedup_total']:5.1f}% medM={r['median_m_given_ge2']:4.1f}",
            flush=True,
        )

    print("\n=== Dataset 3: Token/Mem/FLOP Redundancy across all 6 bins (protein_only) ===", flush=True)
    for r in meta["length_bin_redundancy"]:
        print(
            f"  {r['length_bin']:8s} n={r['cohort_assemblies']:5d} dedup={r['pct_dedup_total']:5.1f}% "
            f"medRed(M>=2)={100*r['median_redundant_frac_given_ge2']:5.1f}% "
            f"meanRed(M>=2)={100*r['mean_redundant_frac_given_ge2']:5.1f}% "
            f"meanRed(all)={100*r['mean_redundant_frac_all']:5.1f}% "
            f"tokW={100*r['token_weighted_redundant_frac_all']:5.1f}% "
            f"memW={100*r['pair_mem_weighted_redundant_frac_all']:5.1f}% "
            f"flopW={100*r['flop_weighted_redundant_frac_all']:5.1f}%",
            flush=True,
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_pdb_modern_breakdown.csv"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_pdb_modern_breakdown.json"),
    )
    parser.add_argument("--small-bin-sample", type=int, default=2000)
    parser.add_argument("--exhaustive-min-tokens", type=int, default=4000)
    parser.add_argument("--modern-cutoff-year", type=int, default=DEFAULT_MODERN_YEAR)
    parser.add_argument("--top-keywords", type=int, default=DEFAULT_TOP_KEYWORDS)
    parser.add_argument("--batch-size", type=int, default=350)
    parser.add_argument("--max-workers", type=int, default=4)
    args = parser.parse_args(argv)
    run_modern_breakdown(
        small_bin_sample=args.small_bin_sample,
        exhaustive_min_tokens=args.exhaustive_min_tokens,
        modern_cutoff_year=args.modern_cutoff_year,
        top_keywords=args.top_keywords,
        batch_size=args.batch_size,
        max_workers=args.max_workers,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
