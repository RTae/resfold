#!/usr/bin/env python3
"""Reproducible 0-GPU RCSB PDB biological-assembly symmetry and stoichiometry census for VirtualFold.

Queries the live RCSB PDB Search API (v2) and Data GraphQL API to measure exact sequence-stoichiometry
deduplication coverage across biological assembly length bins (<2k, 2k-4k, 4k-8k, 8k-16k, 16k-32k, >=32k):

  - 3D Global Symmetry != C1 (exact full-PDB counts from RCSB Search API)
  - Sequence-stoichiometry exact block-deduplicable (gcd(entity_copies) >= 2, pure A_m)
  - Sequence-stoichiometry partial block-deduplicable (gcd == 1, repeated-chain share >= 50%, A_m + B_1)
  - Truly asymmetric / unique (M = 1, routed via 0.05 ms Entry Guard to dense StreamFold)
  - Copy-factor M distribution (M = 1, 2, 3-4, 5-12, >= 13; median and p75 among M >= 2)

For >= 4,000 polymer monomers, queries EVERY assembly (100% exhaustive census). For < 2k and 2k-4k,
combines exact full-PDB Search API counts with deterministic uniform sampling of assembly IDs.
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import json
import math
import re
import ssl
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

try:
    import certifi as _certifi  # type: ignore[import-not-found]
except ImportError:
    _certifi = None

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
USER_AGENT = "virtualfold-pdb-census/1 (python urllib)"

LENGTH_BINS: tuple[tuple[str, int, int | None], ...] = (
    ("<2k", 1, 2000),
    ("2k-4k", 2000, 4000),
    ("4k-8k", 4000, 8000),
    ("8k-16k", 8000, 16000),
    ("16k-32k", 16000, 32000),
    (">=32k", 32000, None),
)

GRAPHQL_QUERY = """query($ids: [String!]!) {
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
  }
}"""

_STOICH_RE = re.compile(r"^[A-Za-z]+(\d+)$")


def parse_stoichiometry_copies(stoichiometry: list[str] | None) -> list[int]:
    """Parse RCSB stoichiometry strings like ``['A20', 'B6', 'C2']`` into integer copy counts."""
    if not stoichiometry:
        return []
    copies: list[int] = []
    for token in stoichiometry:
        m = _STOICH_RE.match(str(token).strip())
        if m is not None:
            copies.append(int(m.group(1)))
    return copies


def classify_assembly_stoichiometry(
    copies: list[int],
    *,
    entity_count: int | None = None,
    instance_count: int | None = None,
    partial_chain_threshold: float = 0.50,
) -> dict[str, Any]:
    """Classify one assembly under VirtualFold Algorithm 1 (Entry Guard).

    Returns:
      - ``regime``: ``"exact_am"`` (``gcd >= 2``), ``"partial_am_b1"`` (``gcd == 1`` with
        repeated-chain fraction >= ``partial_chain_threshold``), or ``"unique_m1"``.
      - ``gcd_m``: exact global copy factor ``gcd(copies)`` (>= 1).
      - ``dominant_m``: largest repeated entity copy count (>= 1).
      - ``repeated_chain_frac``: fraction of total polymer chains belonging to entities with >= 2 copies.
    """
    if not copies:
        if entity_count and instance_count and entity_count == 1 and instance_count >= 2:
            copies = [int(instance_count)]
        elif entity_count and instance_count and entity_count == instance_count:
            copies = [1] * int(instance_count)
        else:
            return {
                "regime": "unique_m1",
                "gcd_m": 1,
                "dominant_m": 1,
                "repeated_chain_frac": 0.0,
            }

    total_chains = sum(copies)
    if total_chains <= 0:
        return {
            "regime": "unique_m1",
            "gcd_m": 1,
            "dominant_m": 1,
            "repeated_chain_frac": 0.0,
        }

    gcd_m = math.gcd(*copies)
    repeated_chains = sum(c for c in copies if c >= 2)
    repeated_frac = repeated_chains / float(total_chains)
    dominant_m = max(copies)

    if gcd_m >= 2:
        regime = "exact_am"
    elif repeated_frac >= partial_chain_threshold:
        regime = "partial_am_b1"
    else:
        regime = "unique_m1"

    return {
        "regime": regime,
        "gcd_m": int(gcd_m),
        "dominant_m": int(dominant_m),
        "repeated_chain_frac": round(repeated_frac, 4),
    }


def _http_json(url: str, payload: dict[str, Any], *, timeout: float = 45.0, retries: int = 5) -> dict[str, Any]:
    raw = json.dumps(payload).encode("utf-8")
    req = urllib.request.Request(
        url,
        data=raw,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    ssl_ctx = ssl.create_default_context(cafile=_certifi.where()) if _certifi is not None else ssl.create_default_context()
    last_exc: Exception | None = None
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout, context=ssl_ctx) as resp:
                txt = resp.read().decode("utf-8")
                return json.loads(txt) if txt.strip() else {}
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError) as exc:
            last_exc = exc
            if attempt + 1 >= retries:
                break
            time.sleep(1.5 * (2**attempt))
    assert last_exc is not None
    raise last_exc


def _length_nodes(lo: int, hi: int | None) -> list[dict[str, Any]]:
    nodes: list[dict[str, Any]] = [
        {
            "type": "terminal",
            "service": "text",
            "parameters": {
                "attribute": "rcsb_assembly_info.polymer_monomer_count",
                "operator": "greater_or_equal",
                "value": lo,
            },
        }
    ]
    if hi is not None:
        nodes.append(
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_assembly_info.polymer_monomer_count",
                    "operator": "less",
                    "value": hi,
                },
            }
        )
    return nodes


def _subset_nodes(subset: str) -> list[dict[str, Any]]:
    if subset == "all_macromol":
        return []
    if subset == "protein_only":
        return [
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_assembly_info.polymer_entity_count_protein",
                    "operator": "greater_or_equal",
                    "value": 1,
                },
            },
            {
                "type": "terminal",
                "service": "text",
                "parameters": {
                    "attribute": "rcsb_assembly_info.polymer_entity_count_nucleic_acid",
                    "operator": "equals",
                    "value": 0,
                },
            },
        ]
    raise ValueError(f"unknown subset {subset!r}")


def _c1_nodes() -> list[dict[str, Any]]:
    return [
        {
            "type": "group",
            "logical_operator": "and",
            "nodes": [
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_struct_symmetry.kind",
                        "operator": "exact_match",
                        "value": "Global Symmetry",
                    },
                },
                {
                    "type": "terminal",
                    "service": "text",
                    "parameters": {
                        "attribute": "rcsb_struct_symmetry.symbol",
                        "operator": "exact_match",
                        "value": "C1",
                    },
                },
            ],
            "label": "nested-attribute",
        }
    ]


def rcsb_search_count(nodes: list[dict[str, Any]]) -> int:
    data = _http_json(
        SEARCH_URL,
        {
            "query": {"type": "group", "logical_operator": "and", "nodes": nodes},
            "return_type": "assembly",
            "request_options": {"return_counts": True},
        },
    )
    return int(data.get("total_count", 0))


def rcsb_fetch_assembly_ids(
    nodes: list[dict[str, Any]],
    *,
    max_ids: int | None = None,
    page_size: int = 5000,
) -> tuple[int, list[str]]:
    """Fetch assembly IDs deterministically sorted by entry ID + assembly ID."""
    total = rcsb_search_count(nodes)
    if total == 0:
        return 0, []
    want = total if max_ids is None else min(total, max_ids)
    # Deterministic stride across the full sorted list when sampling large bins (<4k).
    if max_ids is not None and total > max_ids:
        # Fetch `max_ids` evenly spaced pages of size 200 across the sorted ID space.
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
        )
        batch = [str(item["identifier"]) for item in data.get("result_set", [])]
        if not batch:
            break
        ids.extend(batch)
        start += len(batch)
    return total, ids


def rcsb_fetch_graphql_assemblies(assembly_ids: list[str], *, batch_size: int = 400) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i in range(0, len(assembly_ids), batch_size):
        chunk = assembly_ids[i : i + batch_size]
        data = _http_json(GRAPHQL_URL, {"query": GRAPHQL_QUERY, "variables": {"ids": chunk}})
        items = (data.get("data") or {}).get("assemblies") or []
        out.extend(x for x in items if x is not None)
    return out


def _quantile(sorted_vals: list[int], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = q * (len(sorted_vals) - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_vals[lo])
    return float(sorted_vals[lo]) * (1.0 - (pos - lo)) + float(sorted_vals[hi]) * (pos - lo)


def summarize_bin(
    subset: str,
    bin_name: str,
    lo: int,
    hi: int | None,
    *,
    total_assemblies: int,
    c1_3d_count: int,
    records: list[dict[str, Any]],
    exhaustive: bool,
) -> dict[str, Any]:
    n_inspected = len(records)
    n_exact_am = 0
    n_partial = 0
    n_unique_m1 = 0
    n_3d_sym_in_sample = 0
    n_seq_dedup_despite_c1 = 0

    m_eq_1 = 0
    m_eq_2 = 0
    m_3_4 = 0
    m_5_12 = 0
    m_ge_13 = 0
    gcd_ms_ge2: list[int] = []

    for rec in records:
        info = rec.get("rcsb_assembly_info") or {}
        syms = rec.get("rcsb_struct_symmetry") or []
        global_sym = next((s for s in syms if s.get("kind") == "Global Symmetry"), None)
        sym_symbol = str(global_sym.get("symbol") or "C1") if global_sym else "C1"
        is_3d_sym = sym_symbol != "C1"
        if is_3d_sym:
            n_3d_sym_in_sample += 1

        copies = parse_stoichiometry_copies(global_sym.get("stoichiometry") if global_sym else None)
        cls = classify_assembly_stoichiometry(
            copies,
            entity_count=info.get("polymer_entity_count"),
            instance_count=info.get("polymer_entity_instance_count"),
        )
        regime = cls["regime"]
        gcd_m = int(cls["gcd_m"])
        if regime == "exact_am":
            n_exact_am += 1
            gcd_ms_ge2.append(gcd_m)
            if not is_3d_sym:
                n_seq_dedup_despite_c1 += 1
        elif regime == "partial_am_b1":
            n_partial += 1
            if not is_3d_sym:
                n_seq_dedup_despite_c1 += 1
        else:
            n_unique_m1 += 1

        if gcd_m == 1:
            m_eq_1 += 1
        elif gcd_m == 2:
            m_eq_2 += 1
        elif 3 <= gcd_m <= 4:
            m_3_4 += 1
        elif 5 <= gcd_m <= 12:
            m_5_12 += 1
        else:
            m_ge_13 += 1

    gcd_ms_ge2.sort()
    denom = max(1, n_inspected)
    pct_3d_sym_full = 100.0 * (total_assemblies - c1_3d_count) / max(1, total_assemblies)
    pct_exact_am = 100.0 * n_exact_am / denom
    pct_partial = 100.0 * n_partial / denom
    pct_dedup_total = 100.0 * (n_exact_am + n_partial) / denom
    pct_unique_m1 = 100.0 * n_unique_m1 / denom
    pct_hidden_behind_c1 = 100.0 * n_seq_dedup_despite_c1 / denom

    return {
        "subset": subset,
        "length_bin": bin_name,
        "min_tokens": lo,
        "max_tokens_excl": hi if hi is not None else -1,
        "total_assemblies": total_assemblies,
        "inspected_assemblies": n_inspected,
        "sampling_mode": "exhaustive" if exhaustive else "uniform_strided_sample",
        "c1_3d_full_count": c1_3d_count,
        "pct_3d_sym_full": round(pct_3d_sym_full, 2),
        "pct_3d_sym_inspected": round(100.0 * n_3d_sym_in_sample / denom, 2),
        "n_exact_am": n_exact_am,
        "n_partial_am_b1": n_partial,
        "n_unique_m1": n_unique_m1,
        "pct_exact_am": round(pct_exact_am, 2),
        "pct_partial_am_b1": round(pct_partial, 2),
        "pct_dedup_total": round(pct_dedup_total, 2),
        "pct_unique_m1": round(pct_unique_m1, 2),
        "pct_seq_dedup_despite_3d_c1": round(pct_hidden_behind_c1, 2),
        "pct_m1": round(100.0 * m_eq_1 / denom, 2),
        "pct_m2": round(100.0 * m_eq_2 / denom, 2),
        "pct_m3_4": round(100.0 * m_3_4 / denom, 2),
        "pct_m5_12": round(100.0 * m_5_12 / denom, 2),
        "pct_m_ge13": round(100.0 * m_ge_13 / denom, 2),
        "median_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.50), 2),
        "p75_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.75), 2),
        "p90_m_given_ge2": round(_quantile(gcd_ms_ge2, 0.90), 2),
    }


def run_census(
    *,
    small_bin_sample: int = 2000,
    exhaustive_min_tokens: int = 4000,
    out_csv: Path,
    out_json: Path,
) -> dict[str, Any]:
    rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    for subset in ("protein_only", "all_macromol"):
        sub_nodes = _subset_nodes(subset)
        for bin_name, lo, hi in LENGTH_BINS:
            nodes = _length_nodes(lo, hi) + sub_nodes
            c1_count = rcsb_search_count(nodes + _c1_nodes())
            exhaustive = lo >= exhaustive_min_tokens
            max_ids = None if exhaustive else small_bin_sample
            total, ids = rcsb_fetch_assembly_ids(nodes, max_ids=max_ids)
            records = rcsb_fetch_graphql_assemblies(ids)
            row = summarize_bin(
                subset,
                bin_name,
                lo,
                hi,
                total_assemblies=total,
                c1_3d_count=c1_count,
                records=records,
                exhaustive=exhaustive,
            )
            rows.append(row)
            print(
                f"[{subset:12s}] {bin_name:7s} total={total:7d} inspected={len(records):5d} "
                f"3D_sym={row['pct_3d_sym_full']:5.1f}% exact_Am={row['pct_exact_am']:5.1f}% "
                f"partial={row['pct_partial_am_b1']:4.1f}% dedup_tot={row['pct_dedup_total']:5.1f}% "
                f"seq_despite_C1={row['pct_seq_dedup_despite_3d_c1']:4.1f}% med_M={row['median_m_given_ge2']:.1f}",
                flush=True,
            )

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    fieldnames = list(rows[0].keys())
    with out_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    meta = {
        "generated_utc": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": "RCSB PDB Search API v2 + Data GraphQL API (live)",
        "exhaustive_min_tokens": exhaustive_min_tokens,
        "small_bin_sample": small_bin_sample,
        "partial_chain_threshold": 0.50,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "rows": rows,
    }
    out_json.write_text(json.dumps(meta, indent=2) + "\n", encoding="utf-8")
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--out-csv",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_pdb_symmetry_census.csv"),
    )
    parser.add_argument(
        "--out-json",
        type=Path,
        default=Path("benchmarks/result-data/virtualfold_pdb_symmetry_census.json"),
    )
    parser.add_argument("--small-bin-sample", type=int, default=2000)
    parser.add_argument("--exhaustive-min-tokens", type=int, default=4000)
    args = parser.parse_args(argv)
    run_census(
        small_bin_sample=args.small_bin_sample,
        exhaustive_min_tokens=args.exhaustive_min_tokens,
        out_csv=args.out_csv,
        out_json=args.out_json,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
