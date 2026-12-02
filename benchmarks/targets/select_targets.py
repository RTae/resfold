"""Select accuracy targets from the PDB and write their AlphaFold 3 fold inputs.

The rules below preserve the approved target selection, token counting and seeded draw.
Requirements and commands are in README.md.

**Steps.**

1. The RCSB Search API lists the protein entities of every entry released after 2022-01-01 at
   3.0 A or better by X-ray diffraction or electron microscopy. It also lists every entry released
   before 2021-09-30, the training cutoff of AlphaFold 3 (AF3). That second list only marks which of
   RCSB's 40% sequence clusters hold a pre-cutoff entry, for the tables. It is not a rule.
2. The RCSB Data API gives the method, the resolution, the release date, the entities and the
   biological assembly 1 of every entry of step 1 and of the 308 entries of the PoseBusters v2 set.
3. The categories, checked on assembly 1, and disjoint in this order:
   protein-ligand, a PoseBusters v2 entry whose PoseBusters ligand is in assembly 1;
   protein-nucleic-acid, at least one protein chain and one DNA or RNA chain;
   protein-complex, at least two protein chains and no nucleic acid.
   **Rule e (length).** Every DNA or RNA chain of a protein-nucleic-acid target has at least 10
   nucleotides.
4. The RCSB ModelServer gives the atoms of the ligands, ions and glycans and the covalent links of
   an entry. They decide the glycan composition, the ions that a ligand holds and the bonds of a fold
   input.
5. The inputs drop water and the crystallisation additives of ``ADDITIVES``. Unknown ligands (UNL,
   UNX) are dropped. An ion is a component with one heavy atom. An ion is kept when it lies within
   4.0 A of a heavy atom of a kept ligand or glycan. That is the PoseBusters definition of a cofactor
   (Buttenschoen et al. 2024, arXiv:2308.05777v2: "non-protein non-ligand compounds such as metal
   ions ... within 4.0 A of any ligand heavy atom"). **Rule e (ions).** A metal ion is also kept when
   it lies within 3.0 A of a protein or nucleic-acid heavy atom in assembly 1, measured in RCSB's
   assembly 1 file. A metal is an element of ``METAL_ELEMENTS``. Other ions and additives go.
6. Tokens are counted the AF3 way for assembly 1: one per standard residue or nucleotide (UNK and N
   included, MSE counted as MET as AF3's ``from_mmcif`` does), one per heavy atom of each ligand,
   glycan residue and modified residue, and one per kept ion. Heavy atoms come from the Chemical
   Component Dictionary (CCD), before AF3 removes any leaving atom, so a modified or bonded residue
   can count one more token than AF3 does. Without atoms, a glycan's composition and the ions that
   are kept are not known, so the script first gives each entry a token range: every glycan component
   once and the rest all of the lightest or all of the heaviest, and none or all of the ions that
   could be kept. It fetches the atoms (step 4 and the assembly file of step 5) only for a candidate
   whose range spans two strata, and for every drawn target. The tables give the range ``tokens`` to
   ``tokens_max``, which is one number for a resolved entry.
7. The strata are [500, 1500), [1500, 3000) and [3000, 5000) tokens, and a large group of
   (5376, 7168]. Each category gets its count of ``PER_CATEGORY`` over the three strata (20 protein
   complexes, 60 protein-ligand targets and 20 protein-nucleic-acid targets, as the owner approved on
   2026-09-28), as evenly as the candidates allow: a stratum that runs dry gives its share to the
   others. The large group gets ``--n-large`` targets over the categories. Each stratum walks a
   seeded permutation: numpy's ``default_rng([20260928, category_index, stratum_index])`` permutes
   the stratum's candidates sorted by PDB ID, and the walk takes each candidate in that order that
   passes rules a, c and d, until the stratum has its share.

   - **Rule a (novelty).** For protein-complex and protein-nucleic-acid targets, a target fails when
     any of its protein chains has at least 40% sequence identity over at least 50% of the chain's
     length to any polymer entity released before 2021-09-30. RCSB's sequence search (MMseqs2),
     joined with a release-date filter, finds the hits, and the verbose results give the identity and
     the aligned part of the chain. The service refuses chains under 10 residues and found no hit
     even for exact matches of 10 to 15 residues (tested on 2026-09-28). So a chain under 30
     residues is also searched for an exact whole-chain match (RCSB's sequence motif search), and a
     chain under 10 residues gets that exact search alone.
   - **Rule b.** Protein-ligand targets are PoseBusters v2 entries under the release-date,
     resolution and method rules only, with no novelty rule, as AF3's own evaluation does.
   - **Rule c.** At most one target per RCSB 40% sequence cluster over the whole set: a candidate
     that shares a cluster with an earlier pick, through any protein entity, is skipped. The draw
     runs the categories in ``DRAW_ORDER`` (smallest pool first), the strata in order, and the large
     group last.
   - **Rule d.** At least half of the protein-complex targets are hetero-complexes: two or more of
     their protein entities sit in different RCSB 40% sequence clusters. Two entities of one
     cluster, such as a chain and its copy one residue shorter, make no hetero-complex, and an entity
     missing from the cluster file counts for no cluster. In each protein-complex stratum the walk
     first takes hetero-complexes, up to half the stratum's share rounded up, and then walks again
     for the rest.
8. For every drawn target the script writes an AF3 fold input (dialect ``alphafold3``, version 4,
   ``modelSeeds`` 1 to 5, no ``unpairedMsa``, ``pairedMsa`` or ``templates``: the MSA step adds
   them) and downloads the assembly 1 mmCIF from RCSB for scoring.

**Outputs** in ``--out``::

    candidates.csv            every entry that passes the rules checked before the draw, with its
                              category, stratum, clusters and, where the draw searched it, its novelty
    targets_v2.csv            the draw, with the reason for each pick
    draw_log.csv              every candidate the draw examined and skipped, with the rule, and the picks
    novelty.csv               every protein sequence searched for rule a, with the hit that decided it
    screened.csv              every entry screened in detail, with the rules it fails
    fold_inputs/<id>.json     one AF3 fold input per target, nothing else in this folder
    structures/<id>-assembly1.cif   RCSB's assembly 1 file of each target
    chain_maps.json           each fold-input chain ID -> entity, source chain, operators and the
                              chain ID in structures/<id>-assembly1.cif
    selection_log.json        the query date, the exact queries, the sources with sha256, the rules
                              and the counts
    sources/                  the cluster file, the PoseBusters list and the Search API results

``run`` caches every Data API, ModelServer and sequence-search response in ``--cache-dir``, so a rerun
on the same day repeats no request. The RCSB updates its data every week, so a rerun on a later day
can give other candidates. ``draw`` reproduces the draw exactly from a frozen ``candidates.csv``: the
novelty column holds the result of every candidate that the draw examined.
"""

from __future__ import annotations

import argparse
import collections
import csv
import datetime as dt
import gzip
import hashlib
import http.client
import itertools
import json
import math
import re
import ssl
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

SEARCH_URL = "https://search.rcsb.org/rcsbsearch/v2/query"
GRAPHQL_URL = "https://data.rcsb.org/graphql"
MODELSERVER_URL = "https://models.rcsb.org/v1/{pdb_id}/atoms?model_nums=1&encoding=cif"
# The archive copy of RCSB's assembly file. files.rcsb.org/download/<id>-assembly1.cif.gz serves the same
# bytes but without a length or range support, so a cut download there cannot resume.
ASSEMBLY_URL = "https://files.rcsb.org/pub/pdb/data/assemblies/mmCIF/divided/{mid}/{pdb_id}-assembly1.cif.gz"
CLUSTERS_URL = "https://cdn.rcsb.org/resources/sequence/clusters/clusters-by-entity-40.txt"
# The 308 identifiers of PoseBusters v2, linked from the authors' Zenodo record (CC-BY-4.0).
POSEBUSTERS_URL = "https://github.com/maabuu/posebusters/files/14516485/posebusters_pdb_ccd_ids.txt"
POSEBUSTERS_RECORD = "https://zenodo.org/records/8278563"
USER_AGENT = "streamfold-bench-v2-select-targets/1 (python urllib)"

SEED = 20260928
RELEASED_AFTER = "2022-01-01"      # released strictly after this date
TRAINING_CUTOFF = "2021-09-30"     # rule a: hits come from entries released before this date
MAX_RESOLUTION = 3.0
METHODS = ("X-RAY DIFFRACTION", "ELECTRON MICROSCOPY")
CATEGORIES = ("protein-complex", "protein-ligand", "protein-nucleic-acid")
STRATA = (("500-1500", 500, 1500), ("1500-3000", 1500, 3000), ("3000-5000", 3000, 5000))
LARGE = ("5377-7168", 5377, 7168)  # tokens above 5376, up to the predicted recompute-mode ceiling
PER_CATEGORY = {"protein-complex": 20, "protein-ligand": 60, "protein-nucleic-acid": 20}
N_LARGE = 3
MODEL_SEEDS = (1, 2, 3, 4, 5)
ION_CONTACT = 4.0                  # A, the PoseBusters cofactor distance to a kept ligand or glycan
POLYMER_ION_CONTACT = 3.0          # A, rule e: a metal ion this close to a polymer heavy atom is kept
MAX_UNKNOWN_FRACTION = 0.1         # a chain with more unknown residues than this is not predictable
MIN_NUCLEOTIDES = 10               # rule e: every DNA or RNA chain of a protein-nucleic-acid target

# Rule a, the direct sequence search.
NOVELTY_CATEGORIES = ("protein-complex", "protein-nucleic-acid")   # rule b: protein-ligand has none
NOVELTY_IDENTITY = 0.4
NOVELTY_COVERAGE = 0.5             # of the target chain's length
SEARCH_EVALUE = 10.0               # lenient, so identity and coverage decide
SEARCH_MIN_LENGTH = 10             # the sequence service answers HTTP 400 below this length
SHORT_CHAIN = 30                   # under this length, an exact whole-chain search as well
SEARCH_ROWS = 250
SEARCH_VERSION = "direct-search-v1"
# Rules c and d, and the order of the draw.
HETERO_FRACTION = 0.5
DRAW_ORDER = ("protein-ligand", "protein-nucleic-acid", "protein-complex")

# The metals of PoseBusters' inorganic cofactor elements (posebusters 0.6.5,
# posebusters/tools/protein.py:11-29, BSD-3), without its two halides Cl and Br. AF3's code holds no
# ion list: benchmarks-models/alphafold3/src/alphafold3/constants/chemical_component_sets.py has glycans and
# crystallisation aids only. CD stays dropped as one of AF3's crystallisation aids.
METAL_ELEMENTS = frozenset({"Li", "Be", "Na", "Mg", "K", "Ca", "Mn", "Fe", "Co", "Ni", "Cu", "Zn", "Rb",
                            "Mo", "Cd"})

WATER = ("HOH", "DOD")
# benchmarks-models/alphafold3/src/alphafold3/constants/chemical_component_sets.py:43-46, COMMON_CRYSTALLIZATION_AIDS.
AF3_CRYSTALLIZATION_AIDS = ("SO4", "GOL", "EDO", "PO4", "ACT", "PEG", "DMS", "TRS", "PGE", "PG4",
                            "FMT", "EPE", "MPD", "MES", "CD", "IOD")
# Ethylene glycol oligomers, each name checked in the CCD on 2026-09-28.
PEG_FAMILY = ("PEG", "PGE", "PG4", "1PE", "P6G", "PE4", "2PE", "12P", "15P", "P33", "PE5", "PE8",
              "XPE", "7PE", "P4C", "PG5", "PG6", "PG0", "PE3", "P3G", "PEU", "33O", "1PG")
# Other buffers, cryoprotectants and salts.
OTHER_ADDITIVES = ("ACY", "IMD", "BME", "MRD", "EOH", "IPA", "NO3", "CIT", "FLC", "MLI", "TAR",
                   "SCN", "AZI", "DIO", "BU3", "PGO", "PGR", "MPO", "BTB", "CAC")
ADDITIVES = frozenset(WATER + AF3_CRYSTALLIZATION_AIDS + PEG_FAMILY + OTHER_ADDITIVES)
UNKNOWN_LIGANDS = frozenset({"UNL", "UNX"})

PROTEIN_3TO1 = {
    "ALA": "A", "ARG": "R", "ASN": "N", "ASP": "D", "CYS": "C", "GLN": "Q", "GLU": "E", "GLY": "G",
    "HIS": "H", "ILE": "I", "LEU": "L", "LYS": "K", "MET": "M", "PHE": "F", "PRO": "P", "SER": "S",
    "THR": "T", "TRP": "W", "TYR": "Y", "VAL": "V", "UNK": "X",
}
DNA_STANDARD = {"DA": "A", "DC": "C", "DG": "G", "DT": "T", "DN": "N"}
RNA_STANDARD = {"A": "A", "C": "C", "G": "G", "U": "U", "N": "N"}
POLYMER_KIND = {"polypeptide(L)": "protein", "polydeoxyribonucleotide": "dna",
                "polyribonucleotide": "rna"}
UNKNOWN_LETTER = {"protein": "X", "dna": "N", "rna": "N"}

GRAPHQL_QUERY = """query($ids: [String!]!) { entries(entry_ids: $ids) {
  rcsb_id
  rcsb_accession_info { initial_release_date }
  exptl { method }
  rcsb_entry_info { resolution_combined }
  struct { title }
  assemblies {
    pdbx_struct_assembly { id }
    pdbx_struct_assembly_gen { asym_id_list oper_expression ordinal }
    pdbx_struct_oper_list { id matrix_1_1 matrix_1_2 matrix_1_3 matrix_2_1 matrix_2_2 matrix_2_3
      matrix_3_1 matrix_3_2 matrix_3_3 vector_1 vector_2 vector_3 }
  }
  polymer_entities {
    rcsb_polymer_entity { pdbx_description }
    rcsb_polymer_entity_container_identifiers { entity_id asym_ids }
    entity_poly { type rcsb_entity_polymer_type pdbx_seq_one_letter_code }
    chem_comp_nstd_monomers { chem_comp { id mon_nstd_parent_comp_id } rcsb_chem_comp_info { atom_count_heavy } }
  }
  nonpolymer_entities {
    rcsb_nonpolymer_entity { pdbx_description }
    rcsb_nonpolymer_entity_container_identifiers { entity_id asym_ids nonpolymer_comp_id }
    nonpolymer_comp { chem_comp { id name } rcsb_chem_comp_info { atom_count_heavy } }
  }
  branched_entities {
    rcsb_branched_entity { pdbx_description }
    rcsb_branched_entity_container_identifiers { entity_id asym_ids }
    pdbx_entity_branch { rcsb_branched_component_count }
    chem_comp_monomers { chem_comp { id } rcsb_chem_comp_info { atom_count_heavy } }
  }
} }"""
CHEM_COMP_QUERY = """query($ids: [String!]!) { chem_comps(comp_ids: $ids) {
  rcsb_id rcsb_chem_comp_info { atom_count_heavy } } }"""
CHEM_COMP_FORMULA_QUERY = """query($ids: [String!]!) { chem_comps(comp_ids: $ids) {
  rcsb_id chem_comp { formula } } }"""


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def say(text: str) -> None:
    print(f"[{utc_now()}] {text}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------------------------------------
# Network


def _read_all(response) -> tuple[bytes, bool]:
    """The body of a response, and whether it arrived whole."""
    parts = []
    try:
        while chunk := response.read(1 << 20):
            parts.append(chunk)
        return b"".join(parts), True
    except http.client.IncompleteRead as exc:
        parts.append(exc.partial)
    except (OSError, http.client.HTTPException):
        pass
    return b"".join(parts), False


def fetch(url: str, data: bytes | None = None, content_type: str | None = None, *,
          tries: int = 10, timeout: float = 300.0) -> bytes:
    """One HTTP request with retries. Some networks cut a long response short: a GET then resumes
    with a Range request, and a POST is sent again."""
    headers = {"User-Agent": USER_AGENT}
    if content_type:
        headers["Content-Type"] = content_type
    if data is not None:
        headers["Accept-Encoding"] = "gzip"     # a compressed answer is shorter, so it is cut less often
    body = bytearray()
    error: object = None
    for attempt in range(tries):
        resume = data is None and len(body) > 0
        extra = {"Range": f"bytes={len(body)}-"} if resume else {}
        try:
            request = urllib.request.Request(url, data=data, headers={**headers, **extra})
            with urllib.request.urlopen(request, timeout=timeout) as response:
                if not resume or response.status != 206:
                    body = bytearray()
                expected = response.headers.get("Content-Length")
                encoding = response.headers.get("Content-Encoding", "")
                part, whole = _read_all(response)
                body += part
                if whole and (expected is None or len(part) == int(expected)):
                    return gzip.decompress(bytes(body)) if encoding == "gzip" else bytes(body)
                error = f"short read: {len(part)} of {expected} bytes"
        except urllib.error.HTTPError as exc:
            if exc.code in (400, 404, 422):
                raise
            error = exc
        except (urllib.error.URLError, http.client.HTTPException, OSError, EOFError) as exc:
            if isinstance(getattr(exc, "reason", None), ssl.SSLCertVerificationError):
                raise        # a Python without CA certificates: retrying cannot help
            error = exc
        if data is not None:
            body = bytearray()
        time.sleep(min(30.0, 1.0 + 2.0 ** attempt) if not resume else 1.0)
    raise RuntimeError(f"{url}: {error}")


def post_json(url: str, payload: dict, tries: int = 10) -> dict:
    return json.loads(fetch(url, json.dumps(payload).encode(), "application/json", tries=tries))


def search_json(body: dict) -> dict:
    """One Search API request. The API answers 204 with no body when nothing matches."""
    blob = fetch(SEARCH_URL, json.dumps(body).encode(), "application/json")
    return json.loads(blob) if blob.strip() else {}


def search_ids(query: dict, return_type: str, rows: int = 5000) -> tuple[list[str], list[dict]]:
    """Every identifier the Search API returns for one query, sorted by ID, and the request bodies."""
    ids: list[str] = []
    requests = []
    start = 0
    while True:
        body = {"query": query, "return_type": return_type,
                "request_options": {"paginate": {"start": start, "rows": rows},
                                    "results_verbosity": "compact",
                                    "results_content_type": ["experimental"],
                                    "sort": [{"sort_by": "rcsb_id", "direction": "asc"}]}}
        requests.append(body)
        result = post_json(SEARCH_URL, body)
        ids += result["result_set"]
        start += rows
        if start >= result["total_count"]:
            break
    if len(set(ids)) != result["total_count"]:
        raise RuntimeError(f"search returned {len(set(ids))} unique of {result['total_count']}")
    return ids, requests


def post_cutoff_query() -> dict:
    """Entries after RELEASED_AFTER, at MAX_RESOLUTION or better, X-ray or EM, protein entities."""
    day_after = (dt.date.fromisoformat(RELEASED_AFTER) + dt.timedelta(days=1)).isoformat()
    return {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_accession_info.initial_release_date", "operator": "greater_or_equal",
            "value": day_after}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "rcsb_entry_info.resolution_combined", "operator": "less_or_equal",
            "value": MAX_RESOLUTION}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "exptl.method", "operator": "in", "value": list(METHODS)}},
        {"type": "terminal", "service": "text", "parameters": {
            "attribute": "entity_poly.rcsb_entity_polymer_type", "operator": "exact_match",
            "value": "Protein"}},
    ]}


def pre_cutoff_query() -> dict:
    return {"type": "terminal", "service": "text", "parameters": {
        "attribute": "rcsb_accession_info.initial_release_date", "operator": "less",
        "value": TRAINING_CUTOFF}}


def sequence_query(sequence: str, start: int) -> dict:
    """Rule a: protein entities released before the cutoff at 40% identity or more to one chain."""
    return {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "sequence", "parameters": {
            "evalue_cutoff": SEARCH_EVALUE, "identity_cutoff": NOVELTY_IDENTITY,
            "sequence_type": "protein", "value": sequence}},
        pre_cutoff_query()]},
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": start, "rows": SEARCH_ROWS}, "results_verbosity": "verbose",
                            "results_content_type": ["experimental"]}}


def motif_query(sequence: str) -> dict:
    """Rule a for short chains: pre-cutoff protein entities that hold the whole chain verbatim."""
    return {"query": {"type": "group", "logical_operator": "and", "nodes": [
        {"type": "terminal", "service": "seqmotif", "parameters": {
            "value": sequence, "pattern_type": "simple", "sequence_type": "protein"}},
        pre_cutoff_query()]},
        "return_type": "polymer_entity",
        "request_options": {"paginate": {"start": 0, "rows": 1}, "results_verbosity": "compact",
                            "results_content_type": ["experimental"]}}


class Cache:
    """Raw API responses on disk, one gzip file per entry and service."""

    def __init__(self, root: Path):
        self.root = root
        self.hits = collections.Counter()
        self.misses = collections.Counter()
        self._lock = threading.Lock()

    def path(self, kind: str, key: str, suffix: str) -> Path:
        return self.root / kind / f"{key}{suffix}.gz"

    def get(self, kind: str, key: str, suffix: str) -> bytes | None:
        path = self.path(kind, key, suffix)
        if path.exists():
            with self._lock:
                self.hits[kind] += 1
            return gzip.decompress(path.read_bytes())
        return None

    def put(self, kind: str, key: str, suffix: str, data: bytes) -> None:
        path = self.path(kind, key, suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(f".{threading.get_ident()}.tmp")
        tmp.write_bytes(gzip.compress(data))
        tmp.replace(path)
        with self._lock:
            self.misses[kind] += 1


def fetch_entries(ids: list[str], cache: Cache, batch: int = 25, workers: int = 8) -> list[str]:
    """Put the Data API record of every entry in the cache. Returns the entries that failed."""
    todo = [pdb_id for pdb_id in ids if not cache.path("graphql", pdb_id, ".json").exists()]
    failed: list[str] = []

    def one(chunk: list[str]) -> int:
        """One batch. A batch whose response keeps arriving cut short is split in two, down to
        single entries; an entry that still fails is recorded in ``failed``."""
        try:
            result = post_json(GRAPHQL_URL, {"query": GRAPHQL_QUERY, "variables": {"ids": chunk}},
                               tries=3 if len(chunk) > 1 else 6)
        except RuntimeError as exc:
            if len(chunk) == 1:
                say(f"Data API: {chunk[0]} failed: {exc}")
                failed.append(chunk[0])
                return 0
            half = len(chunk) // 2
            return one(chunk[:half]) + one(chunk[half:])
        if result.get("errors"):
            raise RuntimeError(f"Data API errors for {chunk[:3]}...: {result['errors'][:2]}")
        entries = [e for e in result["data"]["entries"] if e]
        for entry in entries:
            cache.put("graphql", entry["rcsb_id"], ".json", json.dumps(entry).encode())
        return len(entries)

    chunks = [todo[i:i + batch] for i in range(0, len(todo), batch)]
    say(f"Data API: {len(ids) - len(todo)} entries cached, {len(todo)} to fetch in {len(chunks)} batches")
    with ThreadPoolExecutor(workers) as pool:
        for n, _ in enumerate(pool.map(one, chunks), 1):
            if n % 100 == 0 or n == len(chunks):
                say(f"Data API: {n}/{len(chunks)} batches")
    return failed


def element_of(formula: str | None) -> str | None:
    """The one heavy element of a CCD formula such as 'Zn' or 'H O', or None."""
    elements = set()
    for part in (formula or "").split():
        match = re.match(r"[A-Za-z][a-z]?", part)
        if match:
            elements.add(match.group(0).capitalize())
    heavy = elements - {"H", "D"}
    return next(iter(heavy)) if len(heavy) == 1 else None


class ChemComps:
    """CCD heavy-atom counts, filled from the Data API records and fetched when one is missing, and
    the element of each one-atom component."""

    def __init__(self):
        self.heavy: dict[str, int | None] = {}
        self.element: dict[str, str | None] = {}

    def add(self, comp: str, heavy: int | None) -> None:
        if heavy is not None or comp not in self.heavy:
            self.heavy[comp] = heavy

    def get(self, comp: str) -> int | None:
        if self.heavy.get(comp) is None:
            result = post_json(GRAPHQL_URL, {"query": CHEM_COMP_QUERY, "variables": {"ids": [comp]}})
            rows = [c for c in result["data"]["chem_comps"] or [] if c]
            info = rows[0]["rcsb_chem_comp_info"] if rows else None
            self.heavy[comp] = info["atom_count_heavy"] if info else None
        return self.heavy[comp]

    def load_elements(self, comps: set[str]) -> None:
        todo = sorted(c for c in comps if c not in self.element)
        for i in range(0, len(todo), 100):
            chunk = todo[i:i + 100]
            result = post_json(GRAPHQL_URL, {"query": CHEM_COMP_FORMULA_QUERY, "variables": {"ids": chunk}})
            found = {row["rcsb_id"]: element_of((row.get("chem_comp") or {}).get("formula"))
                     for row in result["data"]["chem_comps"] or [] if row}
            for comp in chunk:
                self.element[comp] = found.get(comp)

    def is_metal(self, comp: str) -> bool:
        return self.element.get(comp) in METAL_ELEMENTS


def modelserver_atoms(pdb_id: str, asyms: list[str], cache: Cache) -> str:
    """The ModelServer's mmCIF of the given chains of model 1, with struct_conn and the branch scheme."""
    key = f"{pdb_id}-{sha256_bytes(','.join(sorted(asyms)).encode())[:16]}"
    blob = cache.get("modelserver", key, ".cif")
    if blob is None:
        body = {"atom_site": [{"label_asym_id": a} for a in sorted(asyms)]}
        blob = fetch(MODELSERVER_URL.format(pdb_id=pdb_id), json.dumps(body).encode(), "application/json")
        cache.put("modelserver", key, ".cif", blob)
    return blob.decode()


def assembly_cif(pdb_id: str, cache: Cache) -> bytes:
    """RCSB's assembly 1 mmCIF of one entry."""
    blob = cache.get("assembly", pdb_id, ".cif")
    if blob is None:
        blob = gzip.decompress(fetch(ASSEMBLY_URL.format(mid=pdb_id[1:3].lower(), pdb_id=pdb_id.lower())))
        cache.put("assembly", pdb_id, ".cif", blob)
    return blob


# ---------------------------------------------------------------------------------------------
# mmCIF


_CIF_TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'(?=\s|$)|"(?:[^"]|"(?=\S))*"(?=\s|$)|\S+""")


def cif_tokens(text: str):
    lines = text.split("\n")
    i = 0
    while i < len(lines):
        line = lines[i]
        if line.startswith(";"):
            parts = [line[1:]]
            i += 1
            while i < len(lines) and not lines[i].startswith(";"):
                parts.append(lines[i])
                i += 1
            i += 1
            yield "\n".join(parts).strip(), True
            continue
        for match in _CIF_TOKEN.finditer(line):
            token = match.group(0)
            if token.startswith("#"):
                break
            if len(token) >= 2 and token[0] in "'\"" and token[-1] == token[0]:
                yield token[1:-1], True
            else:
                yield token, False
        i += 1


def parse_cif(text: str) -> dict[str, list[dict[str, str]]]:
    """Every category of one mmCIF data block, as a list of rows."""
    categories: dict[str, list[dict[str, str]]] = {}
    tokens = list(cif_tokens(text))
    i = 0
    while i < len(tokens):
        token, quoted = tokens[i]
        if not quoted and token == "loop_":
            tags = []
            i += 1
            while i < len(tokens) and not tokens[i][1] and tokens[i][0].startswith("_"):
                tags.append(tokens[i][0])
                i += 1
            values = []
            while i < len(tokens):
                value, q = tokens[i]
                if not q and (value.startswith("_") or value == "loop_" or value.startswith("data_")):
                    break
                values.append(value)
                i += 1
            names = [t.split(".", 1)[1] for t in tags]
            rows = categories.setdefault(tags[0].split(".", 1)[0], [])
            for start in range(0, len(values) - len(names) + 1, len(names)):
                rows.append(dict(zip(names, values[start:start + len(names)])))
        elif not quoted and token.startswith("_") and "." in token and i + 1 < len(tokens):
            category, name = token.split(".", 1)
            rows = categories.setdefault(category, [])
            if not rows:
                rows.append({})
            rows[0][name] = tokens[i + 1][0]
            i += 2
        else:
            i += 1
    return categories


def cif_category(text: str, category: str) -> list[dict[str, str]]:
    """The rows of one category, parsed from its own block only. RCSB files end each block with '#'."""
    lines = text.split("\n")
    tag = f"_{category}."
    for i, line in enumerate(lines):
        if line.startswith(tag):
            start = i - 1 if i > 0 and lines[i - 1].strip() == "loop_" else i
            end = i
            while end < len(lines) and not lines[end].startswith("#"):
                end += 1
            return parse_cif("\n".join(lines[start:end])).get(f"_{category}", [])
    return []


def atom_sites(text: str) -> tuple[dict[str, int], list[list[str]]]:
    """The atom_site loop of an mmCIF file: its column index and its rows, read line by line."""
    lines = text.split("\n")
    i = next((n for n, line in enumerate(lines) if line.startswith("_atom_site.")), len(lines))
    names = []
    while i < len(lines) and lines[i].startswith("_atom_site."):
        names.append(lines[i].split(".", 1)[1].strip())
        i += 1
    rows = []
    while i < len(lines):
        line = lines[i]
        i += 1
        if not line.strip():
            continue
        if line.startswith(("#", "loop_", "_", "data_")):
            break
        parts = line.split()
        if len(parts) != len(names):      # a quoted value with a space in it
            parts = [t[1:-1] if len(t) >= 2 and t[0] in "'\"" and t[-1] == t[0] else t
                     for t in (m.group(0) for m in _CIF_TOKEN.finditer(line))]
        if len(parts) != len(names):
            raise RuntimeError(f"atom_site row with {len(parts)} values for {len(names)} columns: {line[:80]}")
        rows.append(parts)
    return {name: n for n, name in enumerate(names)}, rows


# ---------------------------------------------------------------------------------------------
# Entries


def parse_sequence(kind: str, code: str, nstd: dict[str, tuple[list[str], int | None]],
                   comps: ChemComps) -> dict:
    """One polymer entity: its AF3 sequence, its modified residues (1-based position, CCD code), its
    tokens and its number of unknown residues."""
    letters, mods = [], []
    tokens = unknowns = 0
    for position, match in enumerate(re.finditer(r"\(([^)]+)\)|([A-Za-z])", re.sub(r"\s+", "", code)), 1):
        name = match.group(1) or match.group(2).upper()
        letter, mod, unknown = None, None, False
        if kind == "protein":
            if name == "MSE":
                letter = "M"
            elif name in PROTEIN_3TO1:
                letter = PROTEIN_3TO1[name]
            elif len(name) == 1:
                letter = name if name in PROTEIN_3TO1.values() else "X"
            unknown = letter == "X"
        else:
            standard = DNA_STANDARD if kind == "dna" else RNA_STANDARD
            if name in standard:
                letter = standard[name]
            elif kind == "dna" and name in DNA_STANDARD.values():
                letter = name
            unknown = letter == "N"
        if letter is None:
            parents = nstd.get(name, ([], None))[0]
            parent_map = PROTEIN_3TO1 if kind == "protein" else (DNA_STANDARD if kind == "dna" else RNA_STANDARD)
            letter = parent_map.get(parents[0], UNKNOWN_LETTER[kind]) if len(parents) == 1 else UNKNOWN_LETTER[kind]
            mod = name
            heavy = nstd.get(name, ([], None))[1]
            if heavy is None:
                heavy = comps.get(name)
            tokens += heavy if heavy else 1
            mods.append((position, mod))
        else:
            tokens += 1
            unknowns += unknown
        letters.append(letter)
    return {"sequence": "".join(letters), "mods": mods, "tokens": tokens, "n_unknown": unknowns}


def expand_oper_expression(expression: str) -> list[tuple[str, ...]]:
    """'1', '1,2', '(1-60)', '(1-5)(6)' -> operator tuples, the right-most applied first."""
    groups = re.findall(r"\(([^)]*)\)", expression) or [expression]
    expanded = []
    for group in groups:
        ops = []
        for part in group.split(","):
            part = part.strip()
            bounds = part.split("-")
            if len(bounds) == 2 and bounds[0].isdigit() and bounds[1].isdigit():
                ops += [str(n) for n in range(int(bounds[0]), int(bounds[1]) + 1)]
            elif part:
                ops.append(part)
        expanded.append(ops)
    return [tuple(p) for p in itertools.product(*expanded)]


def build_entry(raw: dict, comps: ChemComps) -> dict:
    """The facts of one Data API record that the rules and the fold input need."""
    resolution = [r for r in (raw["rcsb_entry_info"] or {}).get("resolution_combined") or [] if r is not None]
    entry = {
        "pdb_id": raw["rcsb_id"],
        "release": raw["rcsb_accession_info"]["initial_release_date"][:10],
        "methods": sorted({m["method"] for m in raw["exptl"] or []}),
        "resolution": min(resolution) if resolution else None,
        "title": (raw.get("struct") or {}).get("title") or "",
        "entities": {},        # entity_id -> dict
        "asym_entity": {},     # asym -> entity_id
    }
    for p in raw["polymer_entities"] or []:
        ids = p["rcsb_polymer_entity_container_identifiers"]
        poly = p["entity_poly"]
        nstd = {}
        for m in p["chem_comp_nstd_monomers"] or []:
            heavy = (m["rcsb_chem_comp_info"] or {}).get("atom_count_heavy")
            nstd[m["chem_comp"]["id"]] = (m["chem_comp"]["mon_nstd_parent_comp_id"] or [], heavy)
            comps.add(m["chem_comp"]["id"], heavy)
        kind = POLYMER_KIND.get(poly["type"])
        parsed = (parse_sequence(kind, poly["pdbx_seq_one_letter_code"] or "", nstd, comps) if kind
                  else {"sequence": "", "mods": [], "tokens": 0, "n_unknown": 0})
        length = len(parsed["sequence"])
        entity = {"id": ids["entity_id"], "class": "polymer", "kind": kind or f"unsupported:{poly['type']}",
                  "polymer_type": poly["rcsb_entity_polymer_type"], "sequence": parsed["sequence"],
                  "mods": parsed["mods"], "length": length, "tokens": parsed["tokens"],
                  "unknown_fraction": parsed["n_unknown"] / length if length else 1.0,
                  "description": (p.get("rcsb_polymer_entity") or {}).get("pdbx_description") or "",
                  "entity_key": f"{raw['rcsb_id']}_{ids['entity_id']}"}
        entry["entities"][entity["id"]] = entity
        for asym in ids["asym_ids"] or []:
            entry["asym_entity"][asym] = entity["id"]
    for n in raw["nonpolymer_entities"] or []:
        ids = n["rcsb_nonpolymer_entity_container_identifiers"]
        comp = ids["nonpolymer_comp_id"]
        info = (n.get("nonpolymer_comp") or {}).get("rcsb_chem_comp_info") or {}
        heavy = info.get("atom_count_heavy")
        comps.add(comp, heavy)
        entity = {"id": ids["entity_id"], "class": "nonpolymer", "kind": "ligand", "comp": comp,
                  "heavy": heavy, "description": (n.get("rcsb_nonpolymer_entity") or {}).get("pdbx_description") or ""}
        entry["entities"][entity["id"]] = entity
        for asym in ids["asym_ids"] or []:
            entry["asym_entity"][asym] = entity["id"]
    for b in raw["branched_entities"] or []:
        ids = b["rcsb_branched_entity_container_identifiers"]
        monomers = {}
        for m in b["chem_comp_monomers"] or []:
            heavy = (m["rcsb_chem_comp_info"] or {}).get("atom_count_heavy")
            monomers[m["chem_comp"]["id"]] = heavy
            comps.add(m["chem_comp"]["id"], heavy)
        entity = {"id": ids["entity_id"], "class": "branched", "kind": "glycan", "monomers": monomers,
                  "count": (b.get("pdbx_entity_branch") or {}).get("rcsb_branched_component_count"),
                  "description": (b.get("rcsb_branched_entity") or {}).get("pdbx_description") or ""}
        entry["entities"][entity["id"]] = entity
        for asym in ids["asym_ids"] or []:
            entry["asym_entity"][asym] = entity["id"]

    assembly = next((a for a in raw["assemblies"] or [] if a["pdbx_struct_assembly"]["id"] == "1"), None)
    entry["has_assembly"] = assembly is not None
    entry["instances"] = []
    entry["operators"] = {}
    if assembly is not None:
        for o in assembly["pdbx_struct_oper_list"] or []:
            rot = np.array([[o[f"matrix_{i}_{j}"] or 0.0 for j in (1, 2, 3)] for i in (1, 2, 3)], dtype=float)
            vec = np.array([o[f"vector_{i}"] or 0.0 for i in (1, 2, 3)], dtype=float)
            entry["operators"][o["id"]] = (rot, vec)
        seen = set()
        for gen in sorted(assembly["pdbx_struct_assembly_gen"] or [], key=lambda g: g.get("ordinal") or 0):
            for ops in expand_oper_expression(gen["oper_expression"]):
                for asym in gen["asym_id_list"] or []:
                    if (asym, ops) in seen or asym not in entry["asym_entity"]:
                        continue            # water chains have no entity in the Data API
                    seen.add((asym, ops))
                    entry["instances"].append((asym, ops))
    return entry


def transform(entry: dict, ops: tuple[str, ...], xyz: np.ndarray) -> np.ndarray:
    for op in reversed(ops):
        rot, vec = entry["operators"][op]
        xyz = xyz @ rot.T + vec
    return xyz


def classify_ligand(comp: str, heavy: int | None, keep: str | None) -> str:
    if comp == keep:
        return "ligand"
    if comp in WATER:
        return "water"
    if comp in ADDITIVES:
        return "additive"
    if comp in UNKNOWN_LIGANDS or not heavy:
        return "unknown"
    if heavy == 1:
        return "ion"
    return "ligand"


def comp_of(entry: dict, asym: str) -> str:
    return entry["entities"][entry["asym_entity"][asym]]["comp"]


# ---------------------------------------------------------------------------------------------
# Rules checked before the draw


def screen(entry: dict, pb_ligand: str | None, cluster_of: dict[str, int], stale: list[bool]) -> dict:
    """Apply every rule that needs neither atoms nor the draw. All rules run, so a record lists every
    failure. Rules a and c run in the draw, and the polymer's metal ions (rule e) need atoms."""
    failures = []
    if not entry["release"] > RELEASED_AFTER:
        failures.append("release")
    if entry["resolution"] is None or entry["resolution"] > MAX_RESOLUTION:
        failures.append("resolution")
    if not entry["methods"] or any(m not in METHODS for m in entry["methods"]):
        failures.append("method")
    if not entry["has_assembly"] or not entry["instances"]:
        failures.append("assembly")

    counts = collections.Counter()
    polymer_tokens = 0
    protein_entities: list[str] = []     # protein entities of assembly 1, in order of appearance
    na_lengths = []
    ligands = collections.Counter()      # comp -> count of kept organic ligand instances
    dropped = collections.Counter()
    ions = []
    glycans = []
    kept_ligand_instances = []
    for asym, ops in entry["instances"]:
        entity = entry["entities"][entry["asym_entity"][asym]]
        if entity["class"] == "polymer":
            counts[entity["kind"]] += 1
            polymer_tokens += entity["tokens"]
            if entity["kind"] in POLYMER_KIND.values() and entity["unknown_fraction"] > MAX_UNKNOWN_FRACTION:
                counts["mostly_unknown"] += 1
            if entity["kind"] == "protein" and entity["id"] not in protein_entities:
                protein_entities.append(entity["id"])
            if entity["kind"] in ("dna", "rna"):
                na_lengths.append(entity["length"])
        elif entity["class"] == "branched":
            glycans.append((asym, ops))
        else:
            label = classify_ligand(entity["comp"], entity["heavy"], pb_ligand)
            if label == "ligand":
                ligands[entity["comp"]] += 1
                kept_ligand_instances.append((asym, ops))
            elif label == "ion":
                ions.append((asym, ops))
            elif label != "water":
                dropped[f"{label}:{entity['comp']}"] += 1
    unsupported = sum(v for k, v in counts.items() if k.startswith("unsupported:"))
    if unsupported:
        failures.append("polymer_type")
    if counts["mostly_unknown"]:
        failures.append("unknown_residues")

    n_protein, n_na = counts["protein"], counts["dna"] + counts["rna"]
    eligible = []
    if pb_ligand is not None and ligands[pb_ligand] and n_protein:
        eligible.append("protein-ligand")
    if n_protein >= 1 and n_na >= 1:
        eligible.append("protein-nucleic-acid")
    if n_protein >= 2 and n_na == 0:
        eligible.append("protein-complex")
    category = next((c for c in ("protein-ligand", "protein-nucleic-acid", "protein-complex") if c in eligible), "")
    if pb_ligand is not None and category != "protein-ligand":
        failures.append("posebusters_ligand_not_in_assembly" if n_protein else "category")
    elif not category:
        failures.append("category")
    if category == "protein-nucleic-acid" and min(na_lengths) < MIN_NUCLEOTIDES:
        failures.append("nucleic_acid_short")

    clusters = {e: cluster_of.get(entry["entities"][e]["entity_key"]) for e in protein_entities}
    with_pre = [e for e, c in clusters.items() if c is not None and stale[c]]
    missing = [e for e, c in clusters.items() if c is None]
    cluster_info = f"{len(with_pre)}/{len(clusters)}" + (f" (not clustered: e{', e'.join(missing)})" if missing else "")
    ligand_tokens = sum(entry["entities"][entry["asym_entity"][a]]["heavy"] for a, _ in kept_ligand_instances)
    return {
        "pdb_id": entry["pdb_id"], "failures": failures, "category": category, "eligible": eligible,
        "posebusters_ligand": pb_ligand or "",
        "protein_entities": protein_entities,
        "n_protein_sequences": len({entry["entities"][e]["sequence"] for e in protein_entities}),
        "clusters_40": "; ".join(f"{e}:{c + 1 if c is not None else 'none'}" for e, c in clusters.items()),
        "cluster_40_pre_cutoff": cluster_info,
        "n_protein": n_protein, "n_dna": counts["dna"], "n_rna": counts["rna"],
        "min_nucleotides": min(na_lengths) if na_lengths else "",
        "polymer_tokens": polymer_tokens, "ligand_tokens": ligand_tokens, "ligands": ligands,
        "dropped": dropped, "ion_instances": ions, "glycan_instances": glycans,
        "ligand_instances": kept_ligand_instances,
    }


def atoms_of(entry: dict, record: dict, cache: Cache) -> dict | None:
    """The ModelServer view of an entry's ligands, ions and glycans, or None when it has none."""
    asyms = sorted({a for a, _ in record["ligand_instances"] + record["ion_instances"] + record["glycan_instances"]})
    if not asyms:
        return None
    cif = parse_cif(modelserver_atoms(entry["pdb_id"], asyms, cache))
    atoms = collections.defaultdict(list)
    for row in cif.get("_atom_site", []):
        if row.get("type_symbol", "").upper() in ("H", "D"):
            continue
        atoms[row["label_asym_id"]].append((float(row["Cartn_x"]), float(row["Cartn_y"]), float(row["Cartn_z"])))
    branch = collections.defaultdict(dict)       # asym -> num -> comp
    branch_key = collections.defaultdict(dict)   # asym -> seq number as written -> num
    for row in cif.get("_pdbx_branch_scheme", []):
        num = int(row["num"])
        branch[row["asym_id"]][num] = row["mon_id"]
        for col in ("auth_seq_num", "pdb_seq_num"):     # pdb_seq_num wins: the ModelServer writes it
            if row.get(col) not in (None, "?", "."):
                branch_key[row["asym_id"]][row[col]] = num
    links = collections.defaultdict(list)
    for row in cif.get("_pdbx_entity_branch_link", []):
        links[row["entity_id"]].append(((int(row["entity_branch_list_num_1"]), row["atom_id_1"]),
                                        (int(row["entity_branch_list_num_2"]), row["atom_id_2"])))
    return {"atoms": {k: np.array(v, dtype=float) for k, v in atoms.items()},
            "branch": {k: [v[n] for n in sorted(v)] for k, v in branch.items()},
            "branch_key": dict(branch_key), "links": dict(links),
            "struct_conn": cif.get("_struct_conn", [])}


def assembly_chain_map(assembly_text: str) -> dict[tuple[str, tuple[str, ...]], str]:
    """(source chain, operators) -> chain ID in RCSB's assembly 1 file (pdbx_chain_remapping)."""
    out = {}
    for row in cif_category(assembly_text, "pdbx_chain_remapping"):
        ops = tuple(re.findall(r"[A-Za-z0-9]+", row.get("applied_operations", "")))
        out[(row["orig_label_asym_id"], ops)] = row["label_asym_id"]
    return out


def polymer_held_ions(entry: dict, record: dict, comps: ChemComps, assembly_text: str) -> tuple[list, list[str]]:
    """Rule e: the metal ion instances of assembly 1 within POLYMER_ION_CONTACT of a heavy atom of a
    protein or nucleic-acid chain, measured in RCSB's assembly 1 file. Returns them and notes."""
    metals = [inst for inst in record["ion_instances"] if comps.is_metal(comp_of(entry, inst[0]))]
    if not metals:
        return [], []
    chain_map = assembly_chain_map(assembly_text)
    polymer_labels = {label for (asym, _), label in chain_map.items()
                      if entry["entities"].get(entry["asym_entity"].get(asym, ""), {}).get("class") == "polymer"}
    wanted = {}
    notes = []
    for inst in metals:
        label = chain_map.get(inst)
        if label is None:
            notes.append(f"metal ion {inst[0]} {'x'.join(inst[1])} not found in the assembly file: dropped")
        else:
            wanted[label] = inst
    columns, rows = atom_sites(assembly_text)
    model = columns.get("pdbx_PDB_model_num")
    first_model = rows[0][model] if rows and model is not None else None
    polymer_xyz, ion_xyz = [], collections.defaultdict(list)
    x, y, z = columns["Cartn_x"], columns["Cartn_y"], columns["Cartn_z"]
    asym_col, element_col = columns["label_asym_id"], columns["type_symbol"]
    for row in rows:
        if model is not None and row[model] != first_model:
            continue
        if row[element_col].upper() in ("H", "D"):
            continue
        label = row[asym_col]
        if label in polymer_labels:
            polymer_xyz.append((float(row[x]), float(row[y]), float(row[z])))
        elif label in wanted:
            ion_xyz[label].append((float(row[x]), float(row[y]), float(row[z])))
    polymer = np.array(polymer_xyz, dtype=float).reshape(-1, 3)
    held = []
    for label, inst in wanted.items():
        if label not in ion_xyz or not len(polymer):
            continue
        for atom in np.array(ion_xyz[label], dtype=float):
            near = polymer[(np.abs(polymer - atom) <= POLYMER_ION_CONTACT).all(axis=1)]
            if len(near) and np.sqrt(((near - atom) ** 2).sum(axis=1)).min() <= POLYMER_ION_CONTACT:
                held.append(inst)
                break
    return held, notes


def glycan_bounds(entity: dict, comps: ChemComps) -> tuple[int, int]:
    """The fewest and the most tokens of one glycan chain from its entity alone: every component
    once, and the other residues all of the lightest or all of the heaviest component."""
    heavy = [comps.get(c) or 1 for c in entity["monomers"]]
    count = entity["count"] or len(heavy) or 1
    if not heavy:
        return count, count
    extra = max(0, count - len(heavy))
    return sum(heavy) + extra * min(heavy), sum(heavy) + extra * max(heavy)


def needs_view(record: dict) -> bool:
    """Whether the ModelServer atoms decide the tokens: glycan compositions, or ions a ligand may hold."""
    references = record["ligand_instances"] or record["glycan_instances"]
    return bool(record["glycan_instances"] or (record["ion_instances"] and references))


def finish_tokens(entry: dict, record: dict, view: dict | None, comps: ChemComps,
                  polymer_held: list | None = None) -> None:
    """Glycan tokens, the ion rules and the token range. Without ``view`` (``atoms_of``) the glycan
    compositions and the ions that a ligand holds are not resolved; without ``polymer_held``
    (``polymer_held_ions``) the metal ions that the polymer holds are not. The tokens are then a range,
    ``tokens`` to ``tokens_max``, and the stratum is known when both ends fall in the same stratum."""
    glycan_low = glycan_high = 0
    glycans_known = True
    record["glycans"] = collections.Counter()
    for asym, _ in record["glycan_instances"]:
        entity = entry["entities"][entry["asym_entity"][asym]]
        residues = view["branch"].get(asym) if view else None
        if view is None:
            low, high = glycan_bounds(entity, comps)
            glycan_low += low
            glycan_high += high
            glycans_known = False
            record["glycans"][f"{entity['count']} of {'/'.join(sorted(entity['monomers']))} (not resolved)"] += 1
            continue
        if not residues:                 # no scheme: fall back on the entity's component count
            residues = [max(entity["monomers"], key=lambda c: entity["monomers"][c] or 0)] * (entity["count"] or 1)
            note = f"glycan {asym} composition estimated"
            if note not in record.setdefault("notes", []):
                record["notes"].append(note)
        tokens = sum(comps.get(c) or 1 for c in residues)
        glycan_low += tokens
        glycan_high += tokens
        record["glycans"]["-".join(residues)] += 1
    ions = record["ion_instances"]
    references = record["ligand_instances"] + record["glycan_instances"]
    ligand_known = view is not None or not (ions and references)
    ligand_held = set()
    if ions and references and view is not None:
        ref_xyz = [transform(entry, ops, view["atoms"][a]) for a, ops in references if a in view["atoms"]]
        ref_xyz = np.concatenate(ref_xyz) if ref_xyz else np.zeros((0, 3))
        for asym, ops in ions:
            if asym not in view["atoms"] or not len(ref_xyz):
                continue
            ion_xyz = transform(entry, ops, view["atoms"][asym])
            distance = np.sqrt(((ion_xyz[:, None, :] - ref_xyz[None, :, :]) ** 2).sum(-1)).min()
            if distance <= ION_CONTACT:
                ligand_held.add((asym, ops))
    metals = {inst for inst in ions if comps.is_metal(comp_of(entry, inst[0]))}
    polymer_known = polymer_held is not None or not metals
    held = ligand_held | (metals & set(polymer_held or ()))
    kept = [inst for inst in ions if inst in held]
    maybe = [inst for inst in ions if inst not in held and (not ligand_known or (not polymer_known and inst in metals))]
    unsure = set(maybe)
    record["kept_ions"] = kept
    record["ions"] = collections.Counter(comp_of(entry, a) for a, _ in kept)
    record["ions_unresolved"] = collections.Counter(comp_of(entry, a) for a, _ in maybe)
    record["ion_dropped"] = collections.Counter(f"ion:{comp_of(entry, a)}" for a, ops in ions
                                                if (a, ops) not in held and (a, ops) not in unsure)
    record["resolved"] = glycans_known and ligand_known and polymer_known
    base = record["polymer_tokens"] + record["ligand_tokens"]
    record["tokens"] = base + glycan_low + len(kept)
    record["tokens_max"] = base + glycan_high + len(kept) + len(maybe)
    low, high = stratum_of(record["tokens"]), stratum_of(record["tokens_max"])
    record["stratum"] = low if low == high else f"ambiguous: {low} or {high}"


def stratum_of(tokens: int) -> str:
    for name, low, high in STRATA:
        if low <= tokens < high:
            return name
    if LARGE[1] <= tokens <= LARGE[2]:
        return LARGE[0]
    if tokens < STRATA[0][1]:
        return f"none: under {STRATA[0][1]}"
    if tokens <= LARGE[1] - 1:
        return f"none: {STRATA[-1][2]}-{LARGE[1] - 1}"
    return f"none: over {LARGE[2]}"


# ---------------------------------------------------------------------------------------------
# Rule a: the direct sequence search


def search_sequence(sequence: str, count) -> dict:
    """Rule a for one protein chain. Stops at the first pre-cutoff hit with NOVELTY_IDENTITY or more
    over NOVELTY_COVERAGE or more of the chain; otherwise reads every page and keeps the hit that
    covers the most of the chain."""
    length = len(sequence)
    result = {"length": length, "hit": None, "best": None, "total": 0, "pages": 0,
              "exact_search": length < SHORT_CHAIN, "similarity_search": length >= SEARCH_MIN_LENGTH,
              "error": None}
    try:
        if length < SHORT_CHAIN:
            count("seqmotif")
            found = search_json(motif_query(sequence))
            if found.get("total_count"):
                result["hit"] = {"id": found["result_set"][0], "identity": 1.0, "coverage": 1.0, "evalue": None,
                                 "how": f"exact whole-chain match in {found['total_count']} pre-cutoff entities"}
                return result
        if length < SEARCH_MIN_LENGTH:
            return result
        start = 0
        while True:
            count("sequence")
            page = search_json(sequence_query(sequence, start))
            if not page:
                break
            result["pages"] += 1
            result["total"] = page["total_count"]
            for item in page["result_set"]:
                for service in item["services"]:
                    if service["service_type"] != "sequence":
                        continue
                    for node in service["nodes"]:
                        for m in node.get("match_context") or []:
                            coverage = (m["query_end"] - m["query_beg"] + 1) / m["query_length"]
                            hit = {"id": item["identifier"], "identity": round(m["sequence_identity"], 4),
                                   "coverage": round(coverage, 4), "evalue": m["evalue"], "how": "sequence search"}
                            if (m["sequence_identity"] >= NOVELTY_IDENTITY - 1e-9
                                    and coverage >= NOVELTY_COVERAGE - 1e-9):
                                result["hit"] = hit
                                return result
                            best = result["best"]
                            if best is None or (hit["coverage"], hit["identity"]) > (best["coverage"], best["identity"]):
                                result["best"] = hit
            start += SEARCH_ROWS
            if start >= page["total_count"]:
                break
    except urllib.error.HTTPError as exc:
        result["error"] = f"HTTP {exc.code}"
    return result


def entry_novelty(sequences: list[tuple[str, str]], search) -> tuple[bool, str]:
    """Rule a for one target: every protein chain must pass. Stops at the first chain that fails."""
    if not sequences:
        return False, "fail: no protein chain"
    parts = []
    for entity_id, sequence in sequences:
        result = search(sequence)
        label = f"e{entity_id} ({len(sequence)} res)"
        if result["error"]:
            return False, f"fail: {label} cannot be searched ({result['error']})"
        hit = result["hit"]
        if hit:
            text = f"{hit['identity']:.1%} identity over {hit['coverage']:.0%} of the chain to {hit['id']}"
            if hit["how"] != "sequence search":
                text += f" ({hit['how']})"
            elif hit["evalue"] is not None:
                text += f" (e-value {hit['evalue']:.2g})"
            return False, f"fail: {label} {text}"
        best = result["best"]
        if not result["similarity_search"]:
            note = "exact whole-chain search only (under 10 residues): no match"
        else:
            note = (f"best {best['identity']:.1%} identity over {best['coverage']:.0%} to {best['id']}" if best
                    else "no pre-cutoff hit at 40% identity")
            if result["exact_search"]:
                note += "; no exact whole-chain match"
        parts.append(f"{label} {note}")
    return True, "pass: " + "; ".join(parts)


class DirectSearch:
    """Rule a against RCSB's search service. Results are cached on disk per sequence, and targets are
    checked in threads ahead of the draw, which then reads them in its own order."""

    def __init__(self, cache: Cache, workers: int, sequences_of):
        self.cache = cache
        self.sequences_of = sequences_of
        self.executor = ThreadPoolExecutor(workers)
        self.futures: dict = {}
        self.results: dict[str, dict] = {}
        self.locks: dict[str, threading.Lock] = collections.defaultdict(threading.Lock)
        self.guard = threading.Lock()
        self.requests = collections.Counter()

    def count(self, kind: str) -> None:
        with self.guard:
            self.requests[kind] += 1

    def sequence(self, sequence: str) -> dict:
        with self.guard:
            lock = self.locks[sequence]
        with lock:
            if sequence not in self.results:
                key = sha256_bytes(f"{SEARCH_VERSION}|{sequence}".encode())[:32]
                blob = self.cache.get("seqsearch", key, ".json")
                if blob is None:
                    result = search_sequence(sequence, self.count)
                    self.cache.put("seqsearch", key, ".json", json.dumps(result).encode())
                else:
                    result = json.loads(blob)
                self.results[sequence] = result
            return self.results[sequence]

    def _entry(self, pdb_id: str) -> tuple[bool, str]:
        return entry_novelty(self.sequences_of(pdb_id), self.sequence)

    def prefetch(self, rows: list[dict]) -> None:
        with self.guard:
            for row in rows:
                if row["pdb_id"] not in self.futures:
                    self.futures[row["pdb_id"]] = self.executor.submit(self._entry, row["pdb_id"])

    def check(self, row: dict) -> tuple[bool, str]:
        self.prefetch([row])
        return self.futures[row["pdb_id"]].result()

    def close(self) -> dict[str, tuple[bool | None, str]]:
        """Wait for every search started and return each target's verdict."""
        self.executor.shutdown(wait=True)
        out = {}
        for pdb_id, future in self.futures.items():
            try:
                out[pdb_id] = future.result()
            except Exception as exc:  # noqa: BLE001 - a search the draw did not need
                out[pdb_id] = (None, f"not checked: {type(exc).__name__}: {exc}")
        return out


def recorded_novelty(row: dict) -> tuple[bool, str]:
    """Rule a from a frozen candidates.csv, for the ``draw`` command."""
    text = row.get("novelty") or ""
    if text.startswith("pass"):
        return True, text
    if text.startswith("fail"):
        return False, text
    raise SystemExit(f"{row['pdb_id']}: the draw needs its novelty, but candidates.csv records {text!r}")


# ---------------------------------------------------------------------------------------------
# The draw


def allocate(total: int, capacities: list[int]) -> list[int]:
    """Spread ``total`` over the strata as evenly as their capacities allow, earlier strata first."""
    alloc = [0] * len(capacities)
    for _ in range(total):
        open_ = [i for i, cap in enumerate(capacities) if alloc[i] < cap]
        if not open_:
            break
        alloc[min(open_, key=lambda i: (alloc[i], i))] += 1
    return alloc


def cluster_set(row: dict) -> set[int]:
    """The 40% cluster numbers of a candidate's protein entities, from its clusters_40 column."""
    out = set()
    for part in (row.get("clusters_40") or "").split(";"):
        value = part.split(":", 1)[-1].strip()
        if value.isdigit():
            out.add(int(value))
    return out


def is_hetero(row: dict) -> bool:
    """Rule d: two or more protein entities in different 40% clusters. Different sequences of one
    cluster do not count, and an entity missing from the cluster file counts for no cluster."""
    return len(cluster_set(row)) >= 2


def _take(pool: list[dict], category: str, si: int, stratum: str, k: int, state: dict, check, prefetch,
          window: int, audit: bool) -> None:
    """Walk one stratum's seeded permutation and take k candidates that pass rules a, c and d. With
    ``audit``, for a stratum whose share is its capacity, walk on to the end: log every candidate
    left and count those that would still pass."""
    ci = CATEGORIES.index(category)
    order = [int(i) for i in np.random.default_rng([SEED, ci, si]).permutation(len(pool))] if pool else []
    quota = math.ceil(k * HETERO_FRACTION) if category == "protein-complex" else 0
    stats = {"pool": len(pool), "planned": k, "examined": 0, "novelty_fail": 0, "cluster_clash": 0,
             "drawn": 0, "hetero_quota": quota, "hetero_drawn": 0, "passable": 0}
    state["stats"][(category, stratum)] = stats
    chosen: set[int] = set()
    rejected: set[int] = set()
    claimed = state["claimed"]
    needs_novelty = category in NOVELTY_CATEGORIES

    def event(position: int, row: dict, outcome: str, detail: str) -> None:
        state["events"].append({"category": category, "stratum": stratum, "position": position + 1,
                                "pool": len(pool), "pdb_id": row["pdb_id"], "outcome": outcome, "detail": detail})

    def open_rows(start: int, phase: str) -> list[dict]:
        rows = []
        for idx in order[start:]:
            if len(rows) >= window:
                break
            row = pool[idx]
            if idx in chosen or idx in rejected or (phase == "hetero" and not is_hetero(row)):
                continue
            if not cluster_set(row) & claimed.keys():
                rows.append(row)
        return rows

    phases = (("hetero", quota), ("any", k)) if quota else (("any", k),)
    if audit:
        phases += (("audit", len(pool)),)
    for phase, target in phases:
        for position, idx in enumerate(order):
            if phase != "audit" and (stats["hetero_drawn"] if phase == "hetero" else stats["drawn"]) >= target:
                break
            row = pool[idx]
            if idx in chosen or idx in rejected or (phase == "hetero" and not is_hetero(row)):
                continue
            stats["examined"] += 1
            clash = sorted(cluster_set(row) & claimed.keys())
            if clash:
                rejected.add(idx)
                stats["cluster_clash"] += 1
                event(position, row, "skipped: rule c",
                      "shares 40% cluster " + ", ".join(f"{c} with {claimed[c]}" for c in clash))
                continue
            if needs_novelty:
                if prefetch is not None:
                    prefetch(open_rows(position, phase))
                ok, text = check(row)
                if not ok:
                    rejected.add(idx)
                    stats["novelty_fail"] += 1
                    event(position, row, "skipped: rule a", text)
                    continue
            if phase == "audit":
                rejected.add(idx)
                stats["passable"] += 1
                event(position, row, "not drawn", "passes rules a and c after the stratum's share was filled")
                continue
            chosen.add(idx)
            stats["drawn"] += 1
            stats["hetero_drawn"] += is_hetero(row)
            for cluster in cluster_set(row):
                claimed[cluster] = row["pdb_id"]
            why = "hetero-complex quota (rule d)" if phase == "hetero" else "seeded draw"
            pick = dict(row)
            pick["draw_rank"] = stats["drawn"]
            pick["reason"] = (f"{category}, stratum {stratum}: {why}; draw rank {stats['drawn']} of {k}, "
                              f"position {position + 1} of {len(pool)} candidates in numpy "
                              f"default_rng([{SEED}, {ci}, {si}]).permutation of the pool sorted by PDB ID")
            state["picks"].append(pick)
            event(position, row, "drawn", why)


def draw(candidates: list[dict], check, prefetch=None, per_category: dict[str, int] | None = None,
         n_large: int = N_LARGE, window: int = 8) -> tuple[list[dict], dict, list[dict]]:
    """The seeded draw with rules a, c and d. ``candidates`` rows need pdb_id, category, stratum and
    clusters_40; ``check(row)`` returns rule a's verdict and text. ``per_category`` maps each category
    to its number of targets over the three strata (default ``PER_CATEGORY``).

    A stratum's capacity is unknown until its walk runs dry, as rules a and c are checked in the walk.
    The draw first plans an even share for every stratum. When a stratum runs dry, its capacity is
    set to what it gave, the shares are planned again, and the whole draw runs again in the same
    order. A stratum whose share is its capacity walks on to its end (the audit), which logs every
    candidate left and raises the capacity if one would now pass. The draw stops when no stratum
    runs dry and no audit finds a candidate that would pass."""
    pools = collections.defaultdict(list)
    for row in candidates:
        pools[(row["category"], row["stratum"])].append(row)
    for rows in pools.values():
        rows.sort(key=lambda r: r["pdb_id"])
    per_category = dict(PER_CATEGORY if per_category is None else per_category)
    names = [s[0] for s in STRATA]
    learned: dict[tuple[str, str], int] = {}

    def capacity(key: tuple[str, str], default: int) -> int:
        return min(len(pools.get(key, [])), learned.get(key, default))

    for iteration in range(1, 101):
        plan = {}
        for c in CATEGORIES:
            n = per_category[c]
            for s, a in zip(names, allocate(n, [capacity((c, s), n) for s in names])):
                plan[(c, s)] = a
        for c, a in zip(CATEGORIES, allocate(n_large, [capacity((c, LARGE[0]), n_large) for c in CATEGORIES])):
            plan[(c, LARGE[0])] = a
        state = {"claimed": {}, "picks": [], "events": [], "stats": {}}
        walks = [(c, si, s) for c in DRAW_ORDER for si, s in enumerate(names)]
        walks += [(c, len(STRATA), LARGE[0]) for c in DRAW_ORDER]
        for c, si, s in walks:
            audit = (c, s) in learned and plan[(c, s)] >= learned[(c, s)]
            _take(pools.get((c, s), []), c, si, s, plan[(c, s)], state, check, prefetch, window, audit)
        changed = {}
        for key, st in state["stats"].items():
            if st["drawn"] < plan[key]:
                changed[key] = st["drawn"]
            elif st["passable"]:
                changed[key] = st["drawn"] + st["passable"]
        if not changed:
            break
        learned.update(changed)
    else:
        raise RuntimeError("the draw did not settle in 100 rounds")

    stats = state["stats"]
    summary = {"draw_order": list(DRAW_ORDER), "per_category": per_category, "rounds": iteration, "strata": {},
               "shortfalls": []}
    for c in CATEGORIES:
        total = 0
        even = dict(zip(names, allocate(per_category[c], [per_category[c]] * len(STRATA))))
        for s in names + [LARGE[0]]:
            st = dict(stats[(c, s)])
            if s in even:
                st["even_share"] = even[s]
                total += st["drawn"]
                if st["drawn"] < even[s]:
                    summary["shortfalls"].append(
                        f"{c} {s}: {st['drawn']} drawn for an even share of {even[s]}: {st['pool']} candidates, "
                        f"{st['novelty_fail']} failed rule a, {st['cluster_clash']} shared a 40% cluster with an "
                        f"earlier pick")
            if st["hetero_drawn"] < st["hetero_quota"]:
                summary["shortfalls"].append(f"{c} {s}: {st['hetero_drawn']} hetero-complexes for a quota of "
                                             f"{st['hetero_quota']}")
            summary["strata"][f"{c} {s}"] = st
        if total < per_category[c]:
            summary["shortfalls"].append(f"{c}: {total} of {per_category[c]} targets over the three strata")
    large = sum(stats[(c, LARGE[0])]["drawn"] for c in CATEGORIES)
    if large < n_large:
        summary["shortfalls"].append(f"large group: {large} of {n_large} targets")
    complexes = [p for p in state["picks"] if p["category"] == "protein-complex"]
    hetero = sum(map(is_hetero, complexes))
    summary["hetero_complexes"] = f"{hetero} of {len(complexes)}"
    if 2 * hetero < len(complexes):
        summary["shortfalls"].append(f"protein-complex: {hetero} hetero-complexes of {len(complexes)}, under half")
    return state["picks"], summary, state["events"]


# ---------------------------------------------------------------------------------------------
# Fold inputs


def chain_id(n: int) -> str:
    """AF3's reverse spreadsheet naming (alphafold3/structure/mmcif.py:49-68): 1 A, 27 AA, 28 BA."""
    n -= 1
    out = []
    while n >= 0:
        out.append(chr(n % 26 + ord("A")))
        n = n // 26 - 1
    return "".join(out)


def conn_bonds(entry: dict, record: dict, view: dict) -> list[tuple[tuple, tuple]]:
    """Covalent bonds, at chain level, that touch a kept ligand or glycan. Glycan-internal bonds come
    from the entity's branch links, the others from struct_conn."""
    kept_polymer = {a for a, _ in entry["instances"] if entry["entities"][entry["asym_entity"][a]]["class"] == "polymer"}
    kept_ligand = {a for a, _ in record["ligand_instances"]}
    kept_glycan = {a for a, _ in record["glycan_instances"]}

    def residue(asym: str, row: dict, side: str) -> tuple | None:
        atom = row[f"ptnr{side}_label_atom_id"]
        if asym in kept_polymer:
            seq = row[f"ptnr{side}_label_seq_id"]
            return (asym, int(seq), atom) if seq.isdigit() else None
        if asym in kept_ligand:
            return (asym, 1, atom)
        if asym in kept_glycan:
            num = view["branch_key"].get(asym, {}).get(row[f"ptnr{side}_auth_seq_id"])
            comps = view["branch"].get(asym, [])
            if num is None or num > len(comps) or comps[num - 1] != row[f"ptnr{side}_label_comp_id"]:
                return None
            return (asym, num, atom)
        return None

    bonds = set()
    for row in view["struct_conn"]:
        if row.get("conn_type_id") != "covale":
            continue
        if any(row.get(f"ptnr{s}_symmetry", "1_555") not in ("1_555", "?", ".") for s in "12"):
            continue
        a, b = row["ptnr1_label_asym_id"], row["ptnr2_label_asym_id"]
        if a == b or not ({a, b} & (kept_ligand | kept_glycan)):
            continue
        ra, rb = residue(a, row, "1"), residue(b, row, "2")
        if ra and rb:
            bonds.add(tuple(sorted((ra, rb))))
    for asym in kept_glycan:
        for (n1, a1), (n2, a2) in view["links"].get(entry["asym_entity"][asym], []):
            bonds.add(tuple(sorted(((asym, n1, a1), (asym, n2, a2)))))
    return sorted(bonds)


def fold_input(entry: dict, record: dict, view: dict | None, chain_map: dict) -> tuple[dict, dict]:
    """The AF3 fold input of one target and its chain table."""
    groups = collections.OrderedDict()   # (order, entity_id, ccd tuple) -> list of instances
    kept_ions = set(record["kept_ions"])
    kept_ligands = set(record["ligand_instances"])
    kept_glycans = set(record["glycan_instances"])
    kind_order = {"protein": 0, "rna": 1, "dna": 2}
    for asym, ops in entry["instances"]:
        entity = entry["entities"][entry["asym_entity"][asym]]
        if entity["class"] == "polymer":
            key = (0, kind_order[entity["kind"]], int(entity["id"]), ())
        elif entity["class"] == "branched" and (asym, ops) in kept_glycans:
            if view is None or not view["branch"].get(asym):
                raise RuntimeError(f"{entry['pdb_id']}: glycan chain {asym} has no branch scheme")
            key = (1, 0, int(entity["id"]), tuple(view["branch"][asym]))
        elif entity["class"] == "nonpolymer" and ((asym, ops) in kept_ligands or (asym, ops) in kept_ions):
            key = (2 if (asym, ops) in kept_ligands else 3, 0, int(entity["id"]), (entity["comp"],))
        else:
            continue
        groups.setdefault(key, []).append((asym, ops))

    sequences = []
    fold_id = {}
    chains = {}
    counter = 0
    for (group, _, entity_id, ccd), members in sorted(groups.items()):
        entity = entry["entities"][str(entity_id)]
        ids = []
        for asym, ops in members:
            counter += 1
            cid = chain_id(counter)
            ids.append(cid)
            fold_id[(asym, ops)] = cid
            chains[cid] = {"entity_id": entity["id"], "kind": entity["kind"], "label_asym_id": asym,
                           "operators": list(ops), "assembly_label_asym_id": chain_map.get((asym, ops), "")}
        id_field = ids if len(ids) > 1 else ids[0]
        description = f"{entry['pdb_id']} entity {entity['id']}: {entity['description']}"[:200]
        if group == 0:
            body = {"id": id_field, "sequence": entity["sequence"]}
            mods = entity["mods"]
            if entity["kind"] == "protein" and mods:
                body["modifications"] = [{"ptmType": m, "ptmPosition": i} for i, m in mods]
            elif mods:
                body["modifications"] = [{"modificationType": m, "basePosition": i} for i, m in mods]
            body["description"] = description
            sequences.append({entity["kind"]: body})
        else:
            sequences.append({"ligand": {"id": id_field, "ccdCodes": list(ccd), "description": description}})

    bonds = []
    if view is not None:
        for (a, ra, xa), (b, rb, xb) in conn_bonds(entry, record, view):
            for asym_ops, cid in fold_id.items():
                if asym_ops[0] != a:
                    continue
                other = fold_id.get((b, asym_ops[1]))
                if other:
                    bonds.append([[cid, ra, xa], [other, rb, xb]])
    doc = {"name": entry["pdb_id"].lower(), "modelSeeds": list(MODEL_SEEDS), "sequences": sequences}
    if bonds:
        doc["bondedAtomPairs"] = sorted(bonds)
    doc["dialect"] = "alphafold3"
    doc["version"] = 4
    return doc, chains


# ---------------------------------------------------------------------------------------------
# Tables


CANDIDATE_COLUMNS = ["pdb_id", "category", "stratum", "tokens", "tokens_max", "tokens_polymer", "tokens_ligand",
                     "release_date", "resolution", "method", "n_protein_chains", "n_protein_sequences",
                     "n_dna_chains", "n_rna_chains", "min_nucleotides", "chains", "ligands", "posebusters_ligand",
                     "ions_kept", "glycans", "dropped", "clusters_40", "cluster_40_pre_cutoff", "novelty",
                     "also_eligible", "title"]
TARGET_COLUMNS = CANDIDATE_COLUMNS[:3] + ["draw_rank", "reason"] + CANDIDATE_COLUMNS[3:] + [
    "fold_input", "structure", "structure_sha256", "n_fold_chains", "n_bonds"]
SCREEN_COLUMNS = ["pdb_id", "posebusters_ligand", "failures", "category", "stratum", "tokens", "tokens_max",
                  "release_date", "resolution", "method", "n_protein_chains", "n_protein_sequences", "n_dna_chains",
                  "n_rna_chains", "min_nucleotides", "clusters_40", "cluster_40_pre_cutoff"]
DRAW_LOG_COLUMNS = ["category", "stratum", "position", "pool", "pdb_id", "outcome", "detail"]
NOVELTY_COLUMNS = ["entity", "length", "sequence_sha256", "verdict", "similarity_search", "exact_search",
                   "pre_cutoff_hits", "pages", "hit", "hit_identity", "hit_coverage", "hit_evalue", "hit_how",
                   "best", "best_identity", "best_coverage", "error"]


def counter_text(counter: collections.Counter) -> str:
    return "; ".join(f"{k} x{v}" for k, v in sorted(counter.items()) if v > 0)


def chains_text(entry: dict) -> str:
    copies = collections.Counter(entry["asym_entity"][a] for a, _ in entry["instances"]
                                 if entry["entities"][entry["asym_entity"][a]]["class"] == "polymer")
    parts = []
    for entity_id, n in sorted(copies.items(), key=lambda kv: int(kv[0])):
        entity = entry["entities"][entity_id]
        unit = "res" if entity["kind"] == "protein" else "nt"
        parts.append(f"{entity['kind']} e{entity_id} {entity['length']} {unit} x{n}")
    return "; ".join(parts)


def row_of(entry: dict, record: dict) -> dict:
    ions = counter_text(record.get("ions", collections.Counter()))
    unresolved = record.get("ions_unresolved") or collections.Counter()
    if unresolved:
        ions = "; ".join(filter(None, [ions, f"not resolved, may be kept: {counter_text(unresolved)}"]))
    tokens = record.get("tokens")
    return {
        "pdb_id": entry["pdb_id"], "category": record["category"], "stratum": record.get("stratum", ""),
        "tokens": tokens if tokens is not None else "", "tokens_max": record.get("tokens_max", ""),
        "tokens_polymer": record["polymer_tokens"],
        "tokens_ligand": tokens - record["polymer_tokens"] if tokens is not None else "",
        "release_date": entry["release"], "resolution": entry["resolution"], "method": "; ".join(entry["methods"]),
        "n_protein_chains": record["n_protein"], "n_protein_sequences": record["n_protein_sequences"],
        "n_dna_chains": record["n_dna"], "n_rna_chains": record["n_rna"],
        "min_nucleotides": record["min_nucleotides"], "chains": chains_text(entry),
        "ligands": counter_text(record["ligands"]), "posebusters_ligand": record["posebusters_ligand"],
        "ions_kept": ions, "glycans": counter_text(record.get("glycans", collections.Counter())),
        "dropped": counter_text(record["dropped"] + record.get("ion_dropped", collections.Counter())),
        "clusters_40": record["clusters_40"], "cluster_40_pre_cutoff": record["cluster_40_pre_cutoff"],
        "novelty": ("not required (protein-ligand, rule b)" if record["category"] == "protein-ligand"
                    else "not checked"),
        "also_eligible": "; ".join(c for c in record["eligible"] if c != record["category"]),
        "title": entry["title"],
    }


def write_csv(path: Path, rows: list[dict], columns: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)


def stratum_sort(row: dict) -> tuple:
    names = [s[0] for s in STRATA] + [LARGE[0]]
    stratum = row["stratum"]
    return (CATEGORIES.index(row["category"]) if row["category"] in CATEGORIES else 9,
            names.index(stratum) if stratum in names else 9, int(row["tokens"] or 0), row["pdb_id"])


# ---------------------------------------------------------------------------------------------
# Commands


def git_info(path: Path) -> dict:
    def run(*args: str) -> str:
        try:
            return subprocess.run(["git", "-C", str(path.parent), *args], capture_output=True, text=True,
                                  check=True).stdout.strip()
        except (OSError, subprocess.CalledProcessError):
            return ""
    tracked = bool(run("ls-files", "--error-unmatch", path.name))
    return {"commit": run("rev-parse", "HEAD"), "tracked": tracked,
            "dirty": bool(run("status", "--porcelain", "--", path.name))}


def cmd_run(args: argparse.Namespace) -> int:
    out: Path = args.out
    cache = Cache(args.cache_dir or out / "cache")
    sources = out / "sources"
    sources.mkdir(parents=True, exist_ok=True)
    started = utc_now()
    script = Path(__file__).resolve()
    log: dict = {"query_date_utc": started, "script": str(script), "script_sha256": sha256_bytes(script.read_bytes()),
                 "git": git_info(script), "argv": sys.argv, "python": sys.version.split()[0],
                 "numpy": np.__version__, "sources": {}, "queries": {}, "rules": {}, "counts": {}}

    # 1. Search API
    say("Search API: protein entities after the cutoff filters")
    post_entities, post_requests = search_ids(post_cutoff_query(), "polymer_entity")
    say(f"  {len(post_entities)} protein entities")
    say("Search API: entries released before the training cutoff")
    pre_entries, pre_requests = search_ids(pre_cutoff_query(), "entry")
    say(f"  {len(pre_entries)} entries")
    (sources / "search_post_cutoff_protein_entities.json").write_text(json.dumps(post_entities))
    (sources / "search_pre_cutoff_entries.json").write_text(json.dumps(pre_entries))
    log["queries"]["search_url"] = SEARCH_URL
    log["queries"]["search_post_cutoff_protein_entities"] = post_requests
    log["queries"]["search_pre_cutoff_entries"] = pre_requests

    # 2. Clusters and PoseBusters
    say("Downloading the 40% clusters and the PoseBusters v2 list")
    clusters_blob = fetch(CLUSTERS_URL)
    (sources / "clusters-by-entity-40.txt.gz").write_bytes(gzip.compress(clusters_blob))
    posebusters_blob = fetch(POSEBUSTERS_URL)
    (sources / "posebusters_pdb_ccd_ids.txt").write_bytes(posebusters_blob)
    log["sources"]["clusters"] = {"url": CLUSTERS_URL, "bytes": len(clusters_blob),
                                  "sha256": sha256_bytes(clusters_blob), "saved_as": "sources/clusters-by-entity-40.txt.gz",
                                  "note": "RCSB sequence clusters of protein entities at 40% identity (MMseqs2); "
                                          "cluster numbers in the tables are 1-based line numbers of this file"}
    log["sources"]["posebusters_v2"] = {"url": POSEBUSTERS_URL, "record": POSEBUSTERS_RECORD, "license": "CC-BY-4.0",
                                        "bytes": len(posebusters_blob), "sha256": sha256_bytes(posebusters_blob),
                                        "note": "the 308 PDB_CCD identifiers of the journal paper's set, linked from "
                                                "the authors' Zenodo record 8278563"}
    pre = set(pre_entries)
    cluster_of: dict[str, int] = {}
    stale: list[bool] = []
    for index, line in enumerate(clusters_blob.decode().splitlines()):
        members = line.split()
        stale.append(any(m.split("_")[0] in pre for m in members))
        for m in members:
            cluster_of[m] = index
    posebusters = {}
    for line in posebusters_blob.decode().split():
        pdb_id, ccd = line.strip().split("_", 1)
        posebusters[pdb_id.upper()] = ccd
    if len(posebusters) != 308:
        raise RuntimeError(f"PoseBusters v2 list has {len(posebusters)} entries, expected 308")
    post_ids = sorted({e.split("_")[0] for e in post_entities})
    log["counts"]["search"] = {"post_cutoff_protein_entities": len(post_entities), "post_cutoff_entries": len(post_ids),
                               "pre_cutoff_entries": len(pre_entries), "clusters": len(stale),
                               "clusters_with_pre_cutoff_member": sum(stale)}

    # 3. Data API, every post-cutoff entry and every PoseBusters entry
    ids = sorted(set(post_ids) | set(posebusters))
    if args.only:
        ids = sorted({i.upper() for i in args.only})
    say(f"Data API: {len(ids)} entries")
    fetch_entries(ids, cache)
    log["queries"]["data_api_url"] = GRAPHQL_URL
    log["queries"]["data_api_graphql"] = GRAPHQL_QUERY
    log["queries"]["data_api_batch"] = 25
    comps = ChemComps()
    entries: dict[str, dict] = {}
    records: dict[str, dict] = {}
    for n, pdb_id in enumerate(ids, 1):
        blob = cache.get("graphql", pdb_id, ".json")
        if blob is None:
            continue
        entries[pdb_id] = build_entry(json.loads(blob), comps)
        records[pdb_id] = screen(entries[pdb_id], posebusters.get(pdb_id), cluster_of, stale)
        if n % 10000 == 0:
            say(f"  screened {n}/{len(ids)}")
    missing = sorted(set(ids) - set(entries))
    say(f"Screened {len(records)} entries; {sum(not r['failures'] for r in records.values())} pass the rules "
        f"checked before the atoms; {len(missing)} without a Data API record")
    comps.load_elements({comp_of(entries[p], a) for p, r in records.items() for a, _ in r["ion_instances"]})

    # 4. Token ranges without atoms, then atoms where they decide the stratum: the ModelServer for the
    #    glycans and the ions a ligand holds, and the assembly file for the polymer's metal ions (rule e).
    #    PoseBusters entries get their ModelServer atoms in any case, for the log.
    for pdb_id, record in records.items():
        finish_tokens(entries[pdb_id], record, None, comps)
    views: dict[str, dict | None] = {}

    def ambiguous(record: dict) -> bool:
        return not record["failures"] and record["stratum"].startswith("ambiguous")

    def safe_atoms(pdb_id: str) -> dict | None:
        try:
            return atoms_of(entries[pdb_id], records[pdb_id], cache)
        except RuntimeError as exc:     # the entry cannot be counted, so it cannot be a candidate
            say(f"ModelServer: {pdb_id} failed: {exc}")
            return None

    todo = [p for p, r in records.items() if needs_view(r) and r["polymer_tokens"] <= LARGE[2]
            and (ambiguous(r) or r["posebusters_ligand"])]
    say(f"ModelServer: {len(todo)} entries whose atoms decide the stratum, or PoseBusters entries")
    with ThreadPoolExecutor(args.workers) as pool:
        for n, (pdb_id, view) in enumerate(zip(todo, pool.map(safe_atoms, todo)), 1):
            views[pdb_id] = view
            if view is None:
                if not records[pdb_id]["failures"]:
                    records[pdb_id]["failures"].append("atoms_unavailable")
            else:
                finish_tokens(entries[pdb_id], records[pdb_id], view, comps)
            if n % 200 == 0 or n == len(todo):
                say(f"  ModelServer {n}/{len(todo)}")
    log["queries"]["modelserver"] = {"url": MODELSERVER_URL, "method": "POST",
                                     "body": {"atom_site": [{"label_asym_id": "<each ligand, ion and glycan chain of assembly 1>"}]}}

    unresolved = [p for p, r in records.items() if ambiguous(r)]
    say(f"Assembly files: {len(unresolved)} candidates whose stratum depends on the polymer's metal ions")

    def resolve(pdb_id: str) -> tuple[list, list[str]] | None:
        try:
            return polymer_held_ions(entries[pdb_id], records[pdb_id], comps,
                                     assembly_cif(pdb_id, cache).decode())
        except RuntimeError as exc:
            say(f"assembly file: {pdb_id} failed: {exc}")
            return None

    with ThreadPoolExecutor(args.workers) as pool:
        for pdb_id, held in zip(unresolved, pool.map(resolve, unresolved)):
            record = records[pdb_id]
            if held is None:
                record["failures"].append("atoms_unavailable")
                continue
            finish_tokens(entries[pdb_id], record, views.get(pdb_id), comps, polymer_held=held[0])
            record.setdefault("notes", []).extend(held[1])
    left = [p for p, r in records.items() if ambiguous(r)]
    if left:
        raise RuntimeError(f"strata still unresolved: {left[:10]}")
    resolved_counts = {"modelserver": len(todo), "assembly_files": len(unresolved)}

    # 6. The candidates and the draw
    candidates = []
    screened = []
    for pdb_id in sorted(records):
        row = row_of(entries[pdb_id], records[pdb_id])
        screened.append({**row, "failures": ";".join(records[pdb_id]["failures"])})
        if not records[pdb_id]["failures"]:
            candidates.append(row)
    candidates.sort(key=stratum_sort)
    grid = collections.Counter((r["category"], r["stratum"]) for r in candidates)
    say(f"Candidates before the draw: {len(candidates)}; " + ", ".join(
        f"{c} {s} {n}" for (c, s), n in sorted(grid.items()) if not s.startswith("none")))

    def sequences_of(pdb_id: str) -> list[tuple[str, str]]:
        entry = entries[pdb_id]
        return [(e, entry["entities"][e]["sequence"]) for e in records[pdb_id]["protein_entities"]]

    say("The draw: rules a, c and d")
    search = DirectSearch(cache, args.search_workers, sequences_of)
    picks, summary, events = draw(candidates, search.check, search.prefetch, args.per_category, args.n_large,
                                  window=2 * args.search_workers)
    verdicts = search.close()
    for row in candidates:
        if row["category"] in NOVELTY_CATEGORIES and row["pdb_id"] in verdicts:
            row["novelty"] = verdicts[row["pdb_id"]][1]
    picks.sort(key=stratum_sort)

    # 7. Fold inputs and structures. Each pick's metal ions are resolved from its assembly file.
    (out / "fold_inputs").mkdir(exist_ok=True)
    (out / "structures").mkdir(exist_ok=True)
    drawn = {row["pdb_id"].lower() for row in picks}
    for stale_file in [*(out / "fold_inputs").glob("*.json"), *(out / "structures").glob("*-assembly1.cif")]:
        if stale_file.name.split(".")[0].split("-")[0] not in drawn:
            stale_file.unlink()
    chain_maps = {}
    by_id = {row["pdb_id"]: row for row in candidates}
    for row in picks:
        pdb_id = row["pdb_id"]
        entry, record = entries[pdb_id], records[pdb_id]
        view = atoms_of(entry, record, cache)
        blob = assembly_cif(pdb_id, cache)
        text = blob.decode()
        held, notes = polymer_held_ions(entry, record, comps, text)
        finish_tokens(entry, record, view, comps, polymer_held=held)
        record.setdefault("notes", []).extend(n for n in notes if n not in record["notes"])
        if not record["resolved"]:
            raise RuntimeError(f"{pdb_id}: tokens not resolved with its atoms")
        if record["stratum"] != row["stratum"]:
            raise RuntimeError(f"{pdb_id}: stratum {row['stratum']} became {record['stratum']}")
        exact = {k: v for k, v in row_of(entry, record).items() if k != "novelty"}
        row.update(exact)
        by_id[pdb_id].update(exact)
        row["novelty"] = by_id[pdb_id]["novelty"]
        structure = out / "structures" / f"{pdb_id.lower()}-assembly1.cif"
        structure.write_bytes(blob)
        chain_map = assembly_chain_map(text)
        doc, chains = fold_input(entry, record, view, chain_map)
        path = out / "fold_inputs" / f"{pdb_id.lower()}.json"
        path.write_text(json.dumps(doc, indent=2) + "\n")
        chain_maps[pdb_id] = chains
        n_polymer_file = len({v for k, v in chain_map.items()
                              if entry["entities"].get(entry["asym_entity"].get(k[0], ""), {}).get("class") == "polymer"})
        n_polymer = sum(1 for c in chains.values() if c["kind"] in ("protein", "dna", "rna"))
        if n_polymer_file != n_polymer:
            record.setdefault("notes", []).append(f"assembly file has {n_polymer_file} polymer chains, fold input {n_polymer}")
        row.update({"fold_input": f"fold_inputs/{path.name}", "structure": f"structures/{structure.name}",
                    "structure_sha256": sha256_bytes(blob), "n_fold_chains": len(chains),
                    "n_bonds": len(doc.get("bondedAtomPairs", []))})

    # 8. Tables
    write_csv(out / "screened.csv", screened, SCREEN_COLUMNS)
    write_csv(out / "candidates.csv", candidates, CANDIDATE_COLUMNS)
    write_csv(out / "targets_v2.csv", picks, TARGET_COLUMNS)
    write_csv(out / "draw_log.csv", events, DRAW_LOG_COLUMNS)
    (out / "chain_maps.json").write_text(json.dumps(chain_maps, indent=1) + "\n")
    first_entity = {}
    for pdb_id in sorted(records):
        for entity_id, sequence in sequences_of(pdb_id):
            first_entity.setdefault(sequence, f"{pdb_id}_{entity_id}")
    novelty_rows = []
    for sequence, result in sorted(search.results.items(), key=lambda kv: first_entity.get(kv[0], "")):
        hit, best = result["hit"] or {}, result["best"] or {}
        novelty_rows.append({
            "entity": first_entity.get(sequence, ""), "length": result["length"],
            "sequence_sha256": sha256_bytes(sequence.encode()),
            "verdict": "fail" if result["hit"] or result["error"] else "pass",
            "similarity_search": result["similarity_search"], "exact_search": result["exact_search"],
            "pre_cutoff_hits": result["total"], "pages": result["pages"], "hit": hit.get("id", ""),
            "hit_identity": hit.get("identity", ""), "hit_coverage": hit.get("coverage", ""),
            "hit_evalue": hit.get("evalue", ""), "hit_how": hit.get("how", ""), "best": best.get("id", ""),
            "best_identity": best.get("identity", ""), "best_coverage": best.get("coverage", ""),
            "error": result["error"] or ""})
    write_csv(out / "novelty.csv", novelty_rows, NOVELTY_COLUMNS)

    # 9. Log
    failure_counts = collections.Counter(f for r in records.values() for f in r["failures"])
    first_failure = collections.Counter(r["failures"][0] if r["failures"] else "pass" for r in records.values())
    pb_combos = collections.Counter()
    for pdb_id in posebusters:
        record = records.get(pdb_id)
        if record is None:
            pb_combos["no Data API record"] += 1
            continue
        fails = list(record["failures"])
        if record["stratum"] not in [s[0] for s in STRATA] + [LARGE[0]]:
            fails.append(f"stratum ({record['stratum']})")
        if "release" in fails and entries[pdb_id]["release"] > TRAINING_CUTOFF:
            fails[fails.index("release")] = "release (after the AF3 cutoff, before 2022-01-02)"
        pb_combos[" + ".join(fails) or "pass"] += 1
    examined = {e["pdb_id"] for e in events}
    cluster_vs_direct = collections.Counter()
    for row in candidates:
        if row["pdb_id"] in examined and row["novelty"][:4] in ("pass", "fail"):
            with_pre = not row["cluster_40_pre_cutoff"].startswith("0/")
            cluster_vs_direct[f"{'a cluster with a pre-cutoff entry' if with_pre else 'clusters without one'}: "
                              f"rule a {row['novelty'][:4]}"] += 1
    log["rules"] = {
        "released_after": RELEASED_AFTER, "training_cutoff": TRAINING_CUTOFF, "max_resolution": MAX_RESOLUTION,
        "methods": list(METHODS),
        "a_novelty": {
            "categories": list(NOVELTY_CATEGORIES),
            "rule": f"a target fails when any of its protein chains has at least {NOVELTY_IDENTITY:.0%} sequence "
                    f"identity over at least {NOVELTY_COVERAGE:.0%} of the chain's length to any polymer entity "
                    f"released before {TRAINING_CUTOFF}",
            "search": f"RCSB sequence search (MMseqs2), evalue_cutoff {SEARCH_EVALUE}, identity_cutoff "
                      f"{NOVELTY_IDENTITY}, joined with rcsb_accession_info.initial_release_date < {TRAINING_CUTOFF}, "
                      "return_type polymer_entity, verbose results, every page read unless a hit decides; "
                      "identity is match_context.sequence_identity, the share of the chain is "
                      "(query_end - query_beg + 1) / query_length",
            "short_chains": f"chains under {SHORT_CHAIN} residues are also searched for an exact whole-chain match "
                            "(seqmotif, pattern_type simple) in pre-cutoff protein entities; a match fails the "
                            f"chain; chains under {SEARCH_MIN_LENGTH} residues, which the sequence service refuses, "
                            "get the exact search alone, so a similar but not identical short chain passes",
            "unsearchable": "a chain that the service refuses for another reason fails the target",
            "example_query": sequence_query("<chain sequence>", 0), "example_motif_query": motif_query("<chain>"),
        },
        "b_protein_ligand": "PoseBusters v2 entries under the release-date, resolution and method rules only; "
                            "no novelty rule, as AF3's evaluation; the PoseBusters ligand is kept",
        "c_one_per_cluster": "no two drawn targets share an RCSB 40% sequence cluster through any protein entity; "
                             "a candidate that clashes with an earlier pick is skipped (draw_log.csv); entities "
                             "missing from the cluster file have no cluster",
        "d_hetero_complexes": f"a hetero-complex has two or more protein entities in different RCSB 40% sequence "
                              f"clusters (different sequences of one cluster do not count; an entity missing from the "
                              f"cluster file counts for no cluster); in each protein-complex stratum the walk first "
                              f"takes hetero-complexes, up to ceil({HETERO_FRACTION} x the stratum's share)",
        "e_nucleic_acids": f"every DNA or RNA chain of a protein-nucleic-acid target has at least {MIN_NUCLEOTIDES} "
                           "nucleotides (entity sequence length)",
        "e_ions": f"an ion is a component with one heavy atom; kept when within {ION_CONTACT} A of a heavy atom of "
                  f"a kept ligand or glycan (PoseBusters cofactor), or, for a metal, within {POLYMER_ION_CONTACT} A "
                  "of a protein or nucleic-acid heavy atom in RCSB's assembly 1 file; other ions are dropped",
        "metal_elements": sorted(METAL_ELEMENTS),
        "metal_elements_source": "posebusters 0.6.5 posebusters/tools/protein.py:11-29 _inorganic_cofactor_elements "
                                 "without Cl and Br; the element comes from the CCD formula",
        "categories": {"protein-ligand": "PoseBusters v2 entry, its ligand in assembly 1, at least 1 protein chain",
                       "protein-nucleic-acid": "at least 1 protein and 1 DNA or RNA chain in assembly 1",
                       "protein-complex": "at least 2 protein chains and no nucleic acid in assembly 1",
                       "priority": "protein-ligand, then protein-nucleic-acid, then protein-complex"},
        "unsupported": "entries with a polymer other than polypeptide(L), DNA or RNA in assembly 1 fail; so do "
                       f"entries with a chain of more than {MAX_UNKNOWN_FRACTION:.0%} unknown residues",
        "additives_dropped": sorted(ADDITIVES), "af3_crystallization_aids": list(AF3_CRYSTALLIZATION_AIDS),
        "peg_family": list(PEG_FAMILY), "other_additives": list(OTHER_ADDITIVES),
        "unknown_ligands_dropped": sorted(UNKNOWN_LIGANDS),
        "tokens": "assembly 1; 1 per standard residue or nucleotide (UNK, N, MSE as MET); CCD heavy atoms of each "
                  "modified residue, ligand and glycan residue; 1 per kept ion. Without atoms an entry gets a range "
                  "(glycan components once, the other glycan residues all lightest or all heaviest; none or all of "
                  "the ions that could be kept); atoms are fetched for candidates whose range spans two strata "
                  "and for every drawn target; the tables give tokens to tokens_max",
        "strata": [list(s) for s in STRATA], "large_group": list(LARGE), "per_category": args.per_category,
        "n_large": args.n_large, "seed": SEED, "draw_order": list(DRAW_ORDER),
        "draw": "per stratum, numpy.random.default_rng([seed, category_index, stratum_index]).permutation of the "
                "stratum's candidates sorted by PDB ID, category_index from category_order; the walk takes each "
                "candidate that passes rules a and c (protein-complex: hetero-complexes first, rule d) until the "
                "stratum has its share; the shares spread the category's per_category targets over the strata as "
                "evenly as the strata allow, and the large group spreads n_large over the categories the same way; the "
                "categories are walked in draw_order, the large group last",
        "category_order": list(CATEGORIES), "model_seeds": list(MODEL_SEEDS),
        "fold_input": "dialect alphafold3, version 4; no unpairedMsa, pairedMsa or templates",
    }
    log["counts"].update({
        "detailed_screen": len(records), "data_api_missing": missing,
        "failures_any": dict(failure_counts), "first_failure": dict(first_failure),
        "candidates_before_draw": len(candidates),
        "candidates_by_category_stratum": {f"{c} | {s}": n for (c, s), n in sorted(grid.items())},
        "strata_resolved_with_atoms": resolved_counts,
        "drawn": len(picks), "draw": summary, "posebusters_v2_rule_outcomes": dict(pb_combos.most_common()),
        "rule_a_examined_by_cluster": dict(cluster_vs_direct),
        "rule_a_targets_checked": len(verdicts), "rule_a_sequences_searched": len(search.results),
        "rule_a_requests": dict(search.requests),
        "cache_hits": dict(cache.hits), "cache_fetches": dict(cache.misses),
    })
    log["notes"] = {pdb_id: r["notes"] for pdb_id, r in records.items() if r.get("notes") and not r["failures"]}
    log["finished_utc"] = utc_now()
    (out / "selection_log.json").write_text(json.dumps(log, indent=1, default=str) + "\n")
    say(f"Candidates {len(candidates)}, drawn {len(picks)}; shortfalls: {summary['shortfalls']}")
    return 0


def cmd_draw(args: argparse.Namespace) -> int:
    with args.candidates.open() as f:
        candidates = list(csv.DictReader(f))
    picks, summary, _ = draw(candidates, recorded_novelty, None, args.per_category, args.n_large)
    picks.sort(key=stratum_sort)
    print(json.dumps(summary, indent=1))
    for row in picks:
        print(row["category"], row["stratum"], row["pdb_id"], row["tokens"], sep="\t")
    if args.check:
        with args.check.open() as f:
            frozen = {(r["category"], r["stratum"], r["pdb_id"]) for r in csv.DictReader(f)}
        mine = {(r["category"], r["stratum"], r["pdb_id"]) for r in picks}
        if frozen != mine:
            print(f"MISMATCH: only in the check file {sorted(frozen - mine)}, only in this draw {sorted(mine - frozen)}")
            return 1
        print(f"the draw matches {args.check} ({len(mine)} targets)")
    return 0


def per_category_counts(values: list[str] | None) -> dict[str, int]:
    """``--per-category`` values: ``N`` sets every category, ``CATEGORY=N`` one category."""
    counts = dict(PER_CATEGORY)
    for value in values or []:
        name, _, number = value.rpartition("=")
        if not number.isdigit() or (name and name not in CATEGORIES):
            raise SystemExit(f"--per-category {value!r}: give N or CATEGORY=N, CATEGORY one of {', '.join(CATEGORIES)}")
        counts.update({name: int(number)} if name else dict.fromkeys(CATEGORIES, int(number)))
    return counts


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    per_category_help = ("targets per category over the three strata: N for every category, or CATEGORY=N; "
                         f"repeatable (default {', '.join(f'{c}={n}' for c, n in PER_CATEGORY.items())})")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="query the RCSB, screen, draw, and write the fold inputs")
    run.add_argument("--out", type=Path, required=True)
    run.add_argument("--cache-dir", type=Path, default=None, help="API responses (default OUT/cache)")
    run.add_argument("--workers", type=int, default=6, help="parallel ModelServer and assembly requests")
    run.add_argument("--search-workers", type=int, default=4, help="parallel sequence searches for rule a")
    run.add_argument("--only", nargs="*", default=None, help="screen only these PDB IDs (a test)")
    run.add_argument("--per-category", action="append", metavar="[CATEGORY=]N", help=per_category_help)
    run.add_argument("--n-large", type=int, default=N_LARGE)
    run.set_defaults(func=cmd_run)
    redo = sub.add_parser("draw", help="redo the draw from a candidates.csv")
    redo.add_argument("--candidates", type=Path, required=True)
    redo.add_argument("--check", type=Path, default=None, help="a targets_v2.csv to compare with")
    redo.add_argument("--per-category", action="append", metavar="[CATEGORY=]N", help=per_category_help)
    redo.add_argument("--n-large", type=int, default=N_LARGE)
    redo.set_defaults(func=cmd_draw)
    args = parser.parse_args()
    args.per_category = per_category_counts(args.per_category)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
