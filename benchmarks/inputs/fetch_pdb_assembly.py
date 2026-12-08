#!/usr/bin/env python3
"""Fetch an experimental protein-only PDB biological assembly 1 into an AF3 v4 fold input."""

from __future__ import annotations

import argparse
import datetime as dt
import gzip
import hashlib
import http.client
import itertools
import json
import os
import re
import ssl
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

DEFAULT_PDB_ID = "8TU1"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
ASSEMBLY_URL = "https://files.rcsb.org/pub/pdb/data/assemblies/mmCIF/divided/{mid}/{pdb_id}-assembly1.cif.gz"
USER_AGENT = "resfold-inputs/1 (python urllib)"
STANDARD_AA = frozenset("ACDEFGHIKLMNPQRSTVWY")

GRAPHQL_QUERY = """query($ids: [String!]!) { entries(entry_ids: $ids) {
  rcsb_id
  rcsb_accession_info { initial_release_date }
  exptl { method }
  rcsb_entry_info {
    resolution_combined
    deposited_modeled_polymer_monomer_count
    deposited_polymer_monomer_count
  }
  struct { title }
  assemblies {
    pdbx_struct_assembly { id }
    pdbx_struct_assembly_gen { asym_id_list oper_expression ordinal }
  }
  polymer_entities {
    rcsb_polymer_entity { pdbx_description }
    rcsb_polymer_entity_container_identifiers { entity_id asym_ids }
    entity_poly {
      type
      rcsb_entity_polymer_type
      pdbx_seq_one_letter_code
      pdbx_seq_one_letter_code_can
    }
  }
  nonpolymer_entities {
    rcsb_nonpolymer_entity_container_identifiers { entity_id nonpolymer_comp_id }
  }
  branched_entities {
    rcsb_branched_entity_container_identifiers { entity_id }
  }
} }"""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def write_atomic(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_bytes(data)
    tmp.replace(path)


def chain_id(n: int) -> str:
    """AF3 reverse spreadsheet chain naming (`select_targets.py:1393-1400`): 1->A, 27->AA, 28->BA."""
    if n < 1:
        raise ValueError(f"chain index must be >= 1, got {n}")
    n -= 1
    out = []
    while n >= 0:
        out.append(chr(n % 26 + ord("A")))
        n = n // 26 - 1
    return "".join(out)


def expand_oper_expression(expr: str) -> list[tuple[str, ...]]:
    """Expand RCSB assembly operator expressions like ``1``, ``1,2``, ``(1-60)``, ``(1-5)(6-10)``."""
    groups = re.findall(r"\(([^)]*)\)", expr) or [expr]
    expanded = []
    for group in groups:
        ops = []
        for part in group.split(","):
            part = part.strip()
            bounds = part.split("-")
            if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                lo, hi = int(bounds[0]), int(bounds[1])
                if hi < lo:
                    raise ValueError(f"invalid descending operator range {part!r} in {expr!r}")
                ops.extend(str(k) for k in range(lo, hi + 1))
            elif part:
                ops.append(part)
        if not ops:
            raise ValueError(f"empty operator group in {expr!r}")
        expanded.append(ops)
    return list(itertools.product(*expanded))


def _urlopen_bytes(
    req: urllib.request.Request,
    *,
    timeout: float,
    retries: int = 5,
    backoff: float = 2.0,
) -> bytes:
    """Fetch URL bytes with exponential backoff on transient SSL/HTTP/socket errors."""
    last_exc: Exception | None = None
    url = req.full_url
    for attempt in range(retries):
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.read()
        except (urllib.error.URLError, TimeoutError, ssl.SSLError, http.client.HTTPException, OSError) as exc:
            if isinstance(exc, urllib.error.HTTPError) and exc.code is not None:
                if 400 <= exc.code < 500 and exc.code not in (408, 429):
                    raise
            last_exc = exc
            if attempt + 1 >= retries:
                break
            delay = backoff * (2**attempt)
            print(
                f"warning: request to {url} failed ({exc}); retrying in {delay:.1f}s ({attempt + 1}/{retries - 1})",
                file=sys.stderr,
            )
            if delay > 0:
                time.sleep(delay)
    assert last_exc is not None
    raise last_exc


def _fetch_entry(pdb_id: str, timeout: float = 60.0) -> dict[str, Any]:
    payload = json.dumps({"query": GRAPHQL_QUERY, "variables": {"ids": [pdb_id]}}).encode()
    req = urllib.request.Request(
        GRAPHQL_URL,
        data=payload,
        headers={"Content-Type": "application/json", "User-Agent": USER_AGENT},
    )
    data = json.loads(_urlopen_bytes(req, timeout=timeout))
    entries = (data.get("data") or {}).get("entries") or []
    if not entries or entries[0] is None:
        raise ValueError(f"{pdb_id}: not found in RCSB Data API")
    return entries[0]


def _fetch_assembly_cif(pdb_id: str, timeout: float = 180.0) -> bytes:
    url = ASSEMBLY_URL.format(mid=pdb_id[1:3].lower(), pdb_id=pdb_id.lower())
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    return gzip.decompress(_urlopen_bytes(req, timeout=timeout))


def build_protein_assembly_fold_input(
    entry: dict[str, Any],
    *,
    min_tokens: int = 32768,
    seeds: tuple[int, ...] = (1,),
    allow_drop_nonpolymer: bool = False,
    canonicalize_modified: bool = False,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Validate an RCSB Data API entry and construct an AF3 v4 fold input for assembly 1."""
    pdb_id = str(entry["rcsb_id"]).upper()
    dropped_nonpolymer_comps: list[str] = []
    skipped_nonpolymer_asyms: set[str] = set()
    canonicalized_modified_residues: list[dict[str, Any]] = []
    if entry.get("nonpolymer_entities"):
        comps = sorted({
            str((n.get("rcsb_nonpolymer_entity_container_identifiers") or {}).get("nonpolymer_comp_id") or "?")
            for n in entry["nonpolymer_entities"]
        })
        if not allow_drop_nonpolymer:
            raise ValueError(f"{pdb_id}: entry has nonpolymer entities {comps}; expected protein-only assembly")
        dropped_nonpolymer_comps = comps
    if entry.get("branched_entities"):
        raise ValueError(f"{pdb_id}: entry has branched entities (glycans); expected protein-only assembly")

    entities: dict[str, dict[str, Any]] = {}
    asym_to_entity: dict[str, str] = {}
    for p in entry.get("polymer_entities") or []:
        ids_info = p["rcsb_polymer_entity_container_identifiers"]
        entity_id = str(ids_info["entity_id"])
        poly = p["entity_poly"]
        poly_type = poly.get("rcsb_entity_polymer_type")
        chem_type = poly.get("type")
        if poly_type != "Protein" or (chem_type and chem_type != "polypeptide(L)"):
            raise ValueError(f"{pdb_id} entity {entity_id}: unsupported polymer ({poly_type}, {chem_type})")
        raw_seq = re.sub(r"\s+", "", poly.get("pdbx_seq_one_letter_code") or "")
        if "(" in raw_seq:
            if not canonicalize_modified:
                raise ValueError(f"{pdb_id} entity {entity_id}: contains modified residues")
            mods = re.findall(r"\(([^)]+)\)", raw_seq)
            seq = re.sub(r"\s+", "", poly.get("pdbx_seq_one_letter_code_can") or "").upper()
            canonicalized_modified_residues.append({"entity_id": entity_id, "codes": mods})
        else:
            seq = raw_seq.upper()
        bad = sorted(set(seq) - STANDARD_AA)
        if not seq or bad:
            raise ValueError(f"{pdb_id} entity {entity_id}: non-standard or missing residues {bad}")
        desc = (p.get("rcsb_polymer_entity") or {}).get("pdbx_description") or ""
        asyms = [str(a) for a in ids_info.get("asym_ids") or []]
        entities[entity_id] = {"id": entity_id, "sequence": seq, "description": desc, "asyms": asyms}
        for asym in asyms:
            asym_to_entity[asym] = entity_id

    assemblies = entry.get("assemblies") or []
    assembly = next((a for a in assemblies if (a.get("pdbx_struct_assembly") or {}).get("id") == "1"), None)
    if assembly is None:
        raise ValueError(f"{pdb_id}: biological assembly 1 is missing")

    by_entity: dict[str, list[tuple[str, tuple[str, ...]]]] = {}
    seen: set[tuple[str, tuple[str, ...]]] = set()
    gens = sorted(assembly.get("pdbx_struct_assembly_gen") or [], key=lambda g: g.get("ordinal") or 0)
    for gen in gens:
        for ops in expand_oper_expression(gen["oper_expression"]):
            for asym in gen.get("asym_id_list") or []:
                asym_str = str(asym)
                if (asym_str, ops) in seen:
                    continue
                if asym_str not in asym_to_entity:
                    if not allow_drop_nonpolymer:
                        raise ValueError(f"{pdb_id}: assembly 1 chain {asym_str!r} is missing from polymer_entities")
                    # All polymer entities are in asym_to_entity and branched entities are rejected above.
                    skipped_nonpolymer_asyms.add(asym_str)
                    continue
                seen.add((asym_str, ops))
                eid = asym_to_entity[asym_str]
                by_entity.setdefault(eid, []).append((asym_str, ops))

    if not by_entity:
        raise ValueError(f"{pdb_id}: assembly 1 has no polymer chains")

    sequences = []
    entity_meta = []
    all_chain_ids: list[str] = []
    chain_map: dict[str, dict[str, Any]] = {}
    counter = 0
    total_tokens = 0
    ordered_eids = sorted(by_entity, key=lambda eid: (0, int(eid)) if eid.isdigit() else (1, eid))
    for eid in ordered_eids:
        ent = entities[eid]
        members = by_entity[eid]
        cids = []
        for asym, ops in members:
            counter += 1
            cid = chain_id(counter)
            cids.append(cid)
            all_chain_ids.append(cid)
            chain_map[cid] = {"entity_id": eid, "label_asym_id": asym, "operators": list(ops)}
        seq = ent["sequence"]
        desc = f"{pdb_id} entity {eid}: {ent['description']}"[:200]
        sequences.append({"protein": {"id": cids if len(cids) > 1 else cids[0], "sequence": seq, "description": desc}})
        total_tokens += len(seq) * len(cids)
        entity_meta.append({
            "entity_id": eid,
            "length": len(seq),
            "copies": len(cids),
            "tokens": len(seq) * len(cids),
            "chain_ids": cids,
            "sequence_sha256": sha256_bytes(seq.encode()),
            "description": ent["description"],
        })

    if total_tokens < min_tokens:
        raise ValueError(f"{pdb_id}: assembly 1 has {total_tokens} tokens, fewer than min_tokens={min_tokens}")

    entry_info = entry.get("rcsb_entry_info") or {}
    res_list = [r for r in entry_info.get("resolution_combined") or [] if r is not None]
    release_raw = (entry.get("rcsb_accession_info") or {}).get("initial_release_date") or ""
    fold_doc = {
        "name": pdb_id.lower(),
        "modelSeeds": list(seeds),
        "sequences": sequences,
        "dialect": "alphafold3",
        "version": 4,
    }
    meta = {
        "pdb_id": pdb_id,
        "title": (entry.get("struct") or {}).get("title") or "",
        "release_date": release_raw[:10],
        "resolution": min(res_list) if res_list else None,
        "methods": sorted({m["method"] for m in entry.get("exptl") or []}),
        "deposited_modeled_polymer_monomer_count": entry_info.get("deposited_modeled_polymer_monomer_count"),
        "deposited_polymer_monomer_count": entry_info.get("deposited_polymer_monomer_count"),
        "total_tokens": total_tokens,
        "n_chains": len(all_chain_ids),
        "chain_ids": all_chain_ids,
        "n_entities": len(entity_meta),
        "entities": entity_meta,
        "chain_map": chain_map,
        "dropped_nonpolymer_comps": dropped_nonpolymer_comps,
        "skipped_nonpolymer_asyms": sorted(skipped_nonpolymer_asyms),
        "canonicalized_modified_residues": canonicalized_modified_residues,
    }
    return fold_doc, meta


def _existing_matches(
    out_dir: Path,
    pdb_id: str,
    *,
    min_tokens: int,
    seeds: list[int],
    skip_cif: bool,
    allow_drop_nonpolymer: bool = False,
    canonicalize_modified: bool = False,
) -> dict[str, Any] | None:
    pdb_lower = pdb_id.lower()
    raw_json_path = out_dir / "raw" / f"{pdb_lower}.json"
    cif_path = out_dir / f"{pdb_lower}-assembly1.cif"
    meta_path = out_dir / "source_meta.json"
    if not (meta_path.is_file() and raw_json_path.is_file()):
        return None
    if not skip_cif and not cif_path.is_file():
        return None
    meta = json.loads(meta_path.read_text())
    total_tokens = meta.get("total_tokens")
    if meta.get("pdb_id") != pdb_id or total_tokens is None or int(total_tokens) < min_tokens or meta.get("seeds") != seeds:
        return None
    if not allow_drop_nonpolymer and (meta.get("dropped_nonpolymer_comps") or meta.get("skipped_nonpolymer_asyms")):
        return None
    if not canonicalize_modified and meta.get("canonicalized_modified_residues"):
        return None
    if meta.get("raw_json_sha256") != sha256_file(raw_json_path):
        return None
    if not skip_cif and meta.get("cif_sha256") != sha256_file(cif_path):
        return None
    return meta


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--pdb-id", default=DEFAULT_PDB_ID, help=f"RCSB PDB entry ID (default: {DEFAULT_PDB_ID})")
    parser.add_argument("--out", type=Path, required=True, help="output source folder (writes raw/<pdb>.json)")
    parser.add_argument("--min-tokens", type=int, default=32768, help="minimum assembly 1 residue count")
    parser.add_argument("--seeds", type=int, nargs="+", default=[1], help="modelSeeds for the fold input")
    parser.add_argument("--skip-cif", action="store_true", help="skip downloading <pdb>-assembly1.cif")
    parser.add_argument("--allow-drop-nonpolymer", action="store_true", help="skip nonpolymer ligands/ions/waters")
    parser.add_argument("--canonicalize-modified", action="store_true", help="map modified residues via canonical sequence")
    parser.add_argument("--force", action="store_true", help="refetch and overwrite existing verified files")
    args = parser.parse_args(argv)

    pdb_id = args.pdb_id.strip().upper()
    if not re.fullmatch(r"[A-Za-z0-9]{4}", pdb_id):
        raise ValueError(f"invalid --pdb-id {args.pdb_id!r}: expected 4 alphanumeric characters")
    pdb_lower = pdb_id.lower()
    out_dir = args.out.resolve()
    raw_json_path = out_dir / "raw" / f"{pdb_lower}.json"
    cif_path = out_dir / f"{pdb_lower}-assembly1.cif"
    meta_path = out_dir / "source_meta.json"

    if not args.force:
        cached = _existing_matches(
            out_dir,
            pdb_id,
            min_tokens=args.min_tokens,
            seeds=args.seeds,
            skip_cif=args.skip_cif,
            allow_drop_nonpolymer=args.allow_drop_nonpolymer,
            canonicalize_modified=args.canonicalize_modified,
        )
        if cached is not None:
            print(f"exists, verified: {raw_json_path} ({cached['total_tokens']} tokens, {cached['n_chains']} chains)")
            return 0

    entry = _fetch_entry(pdb_id)
    fold_doc, meta = build_protein_assembly_fold_input(
        entry,
        min_tokens=args.min_tokens,
        seeds=tuple(args.seeds),
        allow_drop_nonpolymer=args.allow_drop_nonpolymer,
        canonicalize_modified=args.canonicalize_modified,
    )
    raw_bytes = (json.dumps(fold_doc, indent=2) + "\n").encode()
    write_atomic(raw_json_path, raw_bytes)

    cif_sha = None
    cif_bytes = None
    if not args.skip_cif:
        blob = _fetch_assembly_cif(pdb_id)
        write_atomic(cif_path, blob)
        cif_sha = sha256_bytes(blob)
        cif_bytes = len(blob)

    full_meta = {
        **meta,
        "tool": "benchmarks/inputs/fetch_pdb_assembly.py",
        "created_utc": utc_now(),
        "min_tokens": args.min_tokens,
        "seeds": list(args.seeds),
        "allow_drop_nonpolymer": bool(args.allow_drop_nonpolymer),
        "canonicalize_modified": bool(args.canonicalize_modified),
        "raw_json": f"raw/{pdb_lower}.json",
        "raw_json_sha256": sha256_bytes(raw_bytes),
        "cif_file": None if args.skip_cif else f"{pdb_lower}-assembly1.cif",
        "cif_sha256": cif_sha,
        "cif_bytes": cif_bytes,
    }
    write_atomic(meta_path, (json.dumps(full_meta, indent=2) + "\n").encode())
    print(f"wrote {raw_json_path}: {meta['pdb_id']} {meta['total_tokens']} tokens, "
          f"{meta['n_chains']} chains, {meta['n_entities']} unique entity(ies)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
