#!/usr/bin/env python3
"""Write the committed Boltz-2 parity inputs of ``inputs/`` and their manifest, deterministically.

Cases (plan 3.3):

- ``protein``: 40 residues with a synthetic MSA of 1,100 distinct rows with gaps and deletions, so the
  native subsample keeps 1,024 of more than 1,024 rows.
- ``complex``: a homodimer of one entity, a second protein entity with a selenomethionine (``MSE``), a DNA
  chain, ``SAH`` by CCD code, a ligand by SMILES and a covalent bond from a cysteine to ``SAH``; paired MSA
  rows by key, about 250 tokens.
- ``cyclic``: the cyclic peptide of ``benchmarks-models/boltz2/examples/cyclic_prot.yaml``, without an MSA.
- ``template``: residues 2-61 of chain A of ``7msr`` with that structure on fuse as a template, not forced.
- ``smoke_n1024``: the Tier 2 control's input on fuse, for the smoke batch only. It is not dumped.
- ``bench_n1024``, ``bench_n2048`` and ``bench_n2560``: the Tier 2 control's converted inputs of 1024, 2048 and 2560
  tokens on fuse, the inputs of the port's benchmark arms (``benchmarks/run/boltz2_model.py``). They are not dumped.
  The 2560-token input is the one that BioIR Boltz-2 ran at that length (gate 11, decisions 682 and 683).

A YAML names its committed alignments as ``@INPUTS@/<file>``; ``batch.py`` resolves it. Files outside the
repository are named by their absolute path on fuse and checked by SHA-256.

    python tools/parity/boltz2/make_inputs.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import sys
from pathlib import Path

INPUTS = Path(__file__).resolve().parent / "inputs"
AMINO = "ACDEFGHIKLMNPQRSTVWY"
SEED = 2026
TEMPLATE_CIF = "/mnt/fuse4_data/tae/inputs/real/targets/superseded_20260928b/structures/7msr-assembly1.cif"
TEMPLATE_SHA256 = "2a7073f7261d3edeedc16392527c4272c27cf50ea4e7336ff0b7c7b44051831b"
# Residues 2-61 of entity 1, chain A, of the template file (its _entity_poly record).
TEMPLATE_SEQUENCE = "SYTASRQHLYVDKNTKIICQGFTGKQGTFHSQQALEYGTKLVGGTTPGKGGQTHLGLPVF"
SMOKE = "/mnt/fuse4_data/tae/bench_v2/native_inputs_adf29398/boltz2/n1024"
SMOKE_FILES = {f"{SMOKE}/input.yaml": "063fb42565a9af16cb5fb4a731ea71ee14edebaeef80250410a21eb54e351d11",
               f"{SMOKE}/query.a3m": "698cb2f5c2694b2a5282ff00957b5646861088f3f3ee542307823a86bdf55c71"}
# The YAML and the alignment of each length, as the record of tools/tier2_reference/inputs.py gives them
TIER2 = "/mnt/fuse4_data/tae/bench_v2/native_inputs_adf29398/boltz2"
BENCH = {1024: ("063fb42565a9af16cb5fb4a731ea71ee14edebaeef80250410a21eb54e351d11",
                "698cb2f5c2694b2a5282ff00957b5646861088f3f3ee542307823a86bdf55c71"),
         2048: ("514abf13edd404c7bbaecdb227c550259cbc0f0f016ad885567ac8bc6d8960e0",
                "e2395c1aa6d1f767628d451aa3b0d12525eb2c710b17bcc5efc5d0ef5c363bdb"),
         2560: ("9b706d28e11f2a85f97e376be9e58eecaa7e0a1c778fcedfb64c6f78e3a3a3d3",
                "e2dcc400781e9af9161502414b5347af8ab219ccaaac871da12c560ef45b28af")}


def sequence(rng: random.Random, length: int, *, fixed: dict[int, str] | None = None) -> str:
    residues = [rng.choice(AMINO) for _ in range(length)]
    for position, residue in (fixed or {}).items():
        residues[position - 1] = residue
    return "".join(residues)


def homolog(rng: random.Random, query: str, *, deletions: bool) -> str:
    """One aligned row: substitutions, gaps and, in A3M, lowercase insertions that native counts as deletions."""
    row = []
    for residue in query:
        roll = rng.random()
        row.append("-" if roll < 0.1 else rng.choice(AMINO) if roll < 0.4 else residue)
        if deletions and rng.random() < 0.05:
            row.append("".join(rng.choice(AMINO).lower() for _ in range(rng.randint(1, 3))))
    return "".join(row)


def distinct_rows(rng: random.Random, query: str, count: int, *, deletions: bool) -> list[str]:
    """``count`` rows whose ungapped sequences differ from each other and from the query, as native drops repeats
    (``benchmarks-models/boltz2/src/boltz/data/parse/csv.py``)."""
    seen, rows = {query}, []
    while len(rows) < count:
        row = homolog(rng, query, deletions=deletions)
        key = row.replace("-", "").upper()
        if key not in seen:
            seen.add(key)
            rows.append(row)
    return rows


def a3m(query: str, rows: list[str]) -> str:
    return "".join(f">{name}\n{row}\n" for name, row in [("query", query)] + [(f"row{i}", r) for i, r in enumerate(rows)])


def paired_csv(query: str, rows: list[str], paired: int) -> str:
    """Native's CSV layout (``benchmarks-models/boltz2/src/boltz/main.py:496-519``): the query and ``paired`` rows keyed
    ``0..paired``, then unpaired rows keyed ``-1``."""
    keys = list(range(paired + 1)) + [-1] * (len(rows) - paired)
    return "key,sequence\n" + "".join(f"{key},{row}\n" for key, row in zip(keys, [query] + rows))


def build() -> dict[str, str]:
    """Every committed input file by name, from one seeded generator."""
    rng = random.Random(SEED)
    files = {}
    protein = sequence(rng, 40)
    files["protein.a3m"] = a3m(protein, distinct_rows(rng, protein, 1099, deletions=True))
    files["protein.yaml"] = (
        f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {protein}\n"
        f"      msa: \"@INPUTS@/protein.a3m\"\n")

    dimer = sequence(rng, 70)
    second = sequence(rng, 60, fixed={5: "C", 10: "M"})
    dna = "".join(rng.choice("ACGT") for _ in range(14))
    files["complex_dimer.csv"] = paired_csv(dimer, distinct_rows(rng, dimer, 100, deletions=False), 40)
    files["complex_second.csv"] = paired_csv(second, distinct_rows(rng, second, 70, deletions=False), 40)
    files["complex.yaml"] = (
        "version: 1\nsequences:\n"
        f"  - protein:\n      id: [A, B]\n      sequence: {dimer}\n      msa: \"@INPUTS@/complex_dimer.csv\"\n"
        f"  - protein:\n      id: C\n      sequence: {second}\n      msa: \"@INPUTS@/complex_second.csv\"\n"
        "      modifications:\n        - position: 10\n          ccd: MSE\n"
        f"  - dna:\n      id: D\n      sequence: {dna}\n"
        "  - ligand:\n      id: E\n      ccd: SAH\n"
        "  - ligand:\n      id: F\n      smiles: \"CC(=O)Oc1ccccc1C(=O)O\"\n"
        "constraints:\n  - bond:\n      atom1: [C, 5, SG]\n      atom2: [E, 1, CB]\n")

    files["cyclic.yaml"] = ("version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: QLEDSEVEAVAKG\n"
                            "      cyclic: true\n      msa: empty\n")
    files["template.yaml"] = (
        f"version: 1\nsequences:\n  - protein:\n      id: A\n      sequence: {TEMPLATE_SEQUENCE}\n      msa: empty\n"
        f"templates:\n  - cif: {TEMPLATE_CIF}\n    chain_id: A\n    template_id: A\n    force: false\n")
    return files


def manifest(files: dict[str, str]) -> dict:
    def digest(text):
        return hashlib.sha256(text.encode()).hexdigest()

    cases = {
        "protein": {"yaml": "protein.yaml", "files": ["protein.yaml", "protein.a3m"]},
        "complex": {"yaml": "complex.yaml", "files": ["complex.yaml", "complex_dimer.csv", "complex_second.csv"]},
        "cyclic": {"yaml": "cyclic.yaml", "files": ["cyclic.yaml"]},
        "template": {"yaml": "template.yaml", "files": ["template.yaml"], "external": {TEMPLATE_CIF: TEMPLATE_SHA256}},
    }
    out = {name: {"yaml": case["yaml"], "files": {f: digest(files[f]) for f in case["files"]} | case.get("external", {})}
           for name, case in cases.items()}
    out["smoke_n1024"] = {"yaml": f"{SMOKE}/input.yaml", "files": SMOKE_FILES, "dump": False}
    for n, (yaml, msa) in BENCH.items():
        out[f"bench_n{n}"] = {"yaml": f"{TIER2}/n{n}/input.yaml",
                              "files": {f"{TIER2}/n{n}/input.yaml": yaml, f"{TIER2}/n{n}/query.a3m": msa}, "dump": False}
    return {"generator": "tools/parity/boltz2/make_inputs.py", "seed": SEED, "cases": out}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--check", action="store_true", help="compare with the committed files, write nothing")
    args = parser.parse_args(argv)
    files = build()
    files["manifest.json"] = json.dumps(manifest(files), indent=1) + "\n"
    if args.check:
        differ = [name for name, text in files.items()
                  if not (INPUTS / name).is_file() or (INPUTS / name).read_text() != text]
        print("\n".join(differ) or "inputs match")
        return 1 if differ else 0
    INPUTS.mkdir(exist_ok=True)
    for name, text in files.items():
        (INPUTS / name).write_text(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
