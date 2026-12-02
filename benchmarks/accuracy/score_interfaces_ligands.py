#!/usr/bin/env python3
"""Score each predicted interface and ligand copy against its experimental structure.

Interfaces use DockQ, with success at 0.23 or above. Chain maps preserve entities and
maximise summed DockQ: enumerate small map sets, otherwise use the declared swap starts.
Count protein–protein and protein–nucleic-acid interfaces, not nucleic-acid-only pairs.
Ligands use sequence-matched backbone pockets, Kabsch superposition and the smallest
one-to-one copy assignment. A missing copy fails; success requires RMSD below 2 angstrom.
PoseBusters validity is separate from that threshold. Reference files keep their occupancy;
predicted files lacking occupancy receive an in-memory column of ones for external parsers.
Scorer faults write error rows and fail the run instead of silently dropping models.
Setup, chain maps, CCD inputs and options: benchmarks/accuracy/README.md.
"""

from __future__ import annotations

import argparse
import csv
import gzip
import hashlib
import importlib.util
import io
import itertools
import json
import math
import pickle
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import NamedTuple

import numpy as np

REPO = Path(__file__).resolve().parents[2]
FIGURES = REPO / "benchmarks/figures/data/streamfold"
BENCH_TARGETS = FIGURES / "bench_v2_targets.csv"
CHAIN_MAPS = FIGURES / "bench_v2_chain_maps.json"


def load_sibling(name):
    spec = importlib.util.spec_from_file_location(f"{name}_rule3", Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SS = load_sibling("score_structures")

DOCKQ_SUCCESS = 0.23              # decision rule 3: an interface succeeds at DockQ >= 0.23
LIGAND_SUCCESS = 2.0              # decision rule 3: a ligand succeeds below 2 angstrom
POCKET_RADIUS = 10.0              # angstrom from a heavy atom of the ligand copy
BACKBONE = ("N", "CA", "C")
POLYMER_KINDS = ("protein", "dna", "rna")
INTERFACE_CATEGORIES = ("protein-complex", "protein-nucleic-acid")
LIGAND_CATEGORY = "protein-ligand"
MAX_EXHAUSTIVE = 400000           # chain maps: 8FFI's 331,776 run whole, 9JM0's 7,962,624 swap
MAX_COPY_ASSIGNMENTS = 40320      # 8 copies; bench_v2 holds at most 6 copies of a PoseBusters ligand
IMPROVE = 1e-9                    # the smallest gain of DockQ's sum that a swap must make
HYDROGEN = ("H", "D")
CCD_KEYS = ("_chem_comp.id", "_chem_comp_atom.atom_id", "_chem_comp_atom.type_symbol", "_chem_comp_atom.charge",
            "_chem_comp_bond.atom_id_1", "_chem_comp_bond.atom_id_2", "_chem_comp_bond.value_order",
            "_chem_comp_bond.pdbx_aromatic_flag")
PICKLE_BUILTINS = frozenset({"NoneType", "bool", "bytes", "dict", "float", "frozenset", "int", "list", "set", "str",
                             "tuple"})   # benchmarks-models/alphafold3/src/alphafold3/common/safe_pickle.py
COLUMNS = ("target", "program", "seed", "sample", "top_ranked", "ranking_score", "kind", "item", "model_item",
           "reference_item", "counted", "dockq", "fnat", "irmsd", "lrmsd", "native_contacts", "ligand_rmsd",
           "pocket_atoms", "ligand_atoms", "reference_pocket_chain", "model_pocket_chain", "pb_valid", "pb_failed",
           "pb_rmsd", "success", "status", "mapping_method", "mapping_evaluations", "dockq_total", "swap_total",
           "swap_crossings", "note", "job", "tools", "model_cif", "reference_cif")


class Chain(NamedTuple):
    model: str       # the fold-input chain ID, the prediction's chain
    native: str      # the reference's auth_asym_id
    label: str       # the reference's label_asym_id
    entity: str
    kind: str


def interface_success(dockq: float) -> bool:
    """Decision rule 3: an interface succeeds at DockQ >= 0.23."""
    return dockq >= DOCKQ_SUCCESS


def ligand_success(rmsd: float) -> bool:
    """Decision rule 3: a ligand succeeds below 2 angstrom. PoseBusters' own RMSD check (<= 2) plays no part."""
    return rmsd < LIGAND_SUCCESS


# ------------------------------------------------------------------ files


def read_atoms(path: Path) -> list[dict]:
    """The rows of ``_atom_site`` of the first model, with the first alternate location of each atom."""
    columns, rows = SS.atom_site(SS.read_text(path))
    col = {name: k for k, name in enumerate(columns)}

    def get(row, *names, default=""):
        for name in names:
            if name in col:
                return row[col[name]]
        return default

    out, seen, first = [], set(), None
    for row in rows:
        model = get(row, "pdbx_PDB_model_num", default="1")
        first = first or model
        if model != first:
            continue
        atom = dict(group=get(row, "group_PDB", default="ATOM"), element=get(row, "type_symbol").upper(),
                    atom=get(row, "label_atom_id", "auth_atom_id"), comp=get(row, "label_comp_id", "auth_comp_id"),
                    label=get(row, "label_asym_id", "auth_asym_id"), auth=get(row, "auth_asym_id", "label_asym_id"),
                    seq=get(row, "label_seq_id", default="."),
                    auth_seq=get(row, "auth_seq_id") + get(row, "pdbx_PDB_ins_code").strip(".?"),
                    xyz=(float(get(row, "Cartn_x")), float(get(row, "Cartn_y")), float(get(row, "Cartn_z"))))
        key = (atom["label"], atom["seq"], atom["auth_seq"], atom["comp"], atom["atom"])
        if key in seen:
            continue
        seen.add(key)
        out.append(atom)
    return out


def with_occupancy(text: str) -> str:
    """The text of a predicted mmCIF file, with an ``_atom_site.occupancy`` column of 1.0 when its ``_atom_site`` loop
    has none, else ``text`` itself. The loop's rows keep their text, with the new value after the last token of each
    row, as ``score_structures.atom_site`` reads the rows."""
    lines = text.splitlines()
    start = next((i for i in range(len(lines) - 1)
                  if lines[i].strip() == "loop_" and lines[i + 1].startswith("_atom_site.")), None)
    if start is None:
        return text   # the parser reports the missing loop
    end = start + 1
    while end < len(lines) and lines[end].startswith("_atom_site."):
        end += 1
    width = end - start - 1
    if any(line.split()[0] == "_atom_site.occupancy" for line in lines[start + 1:end]):
        return text
    out, count, i = lines[:end] + ["_atom_site.occupancy"], 0, end
    while i < len(lines) and not lines[i].startswith(("_", "loop_", "#", "data_")):
        line, cuts = lines[i], []
        for token in SS.TOKEN.finditer(line):
            count += 1
            if count % width == 0:
                cuts.append(token.end())
        for cut in reversed(cuts):
            line = line[:cut] + " 1.0" + line[cut:]
        out.append(line)
        i += 1
    return "\n".join(out + lines[i:]) + "\n"


def polymer(atom: dict) -> bool:
    """An ATOM row, or a HETATM row of MSE: the residue set of score_structures.polymer_ca."""
    return atom["seq"] not in (".", "?") and (atom["group"] == "ATOM" or atom["comp"] in SS.HETATM_POLYMER)


def polymer_chains(entry: dict, ref_atoms: list[dict]) -> list[Chain]:
    """The polymer chains of a target's chain map, in fold-input order, each with its reference auth ID."""
    auth: dict[str, set] = {}
    for a in ref_atoms:
        if a["group"] == "ATOM":
            auth.setdefault(a["label"], set()).add(a["auth"])
    out = []
    for chain, c in entry.items():
        if c["kind"] not in POLYMER_KINDS:
            continue
        names = auth.get(c["assembly_label_asym_id"], set())
        if len(names) != 1:
            raise ValueError(f"reference chain {c['assembly_label_asym_id']} has ATOM rows of auth IDs "
                             f"{sorted(names) or 'none'}")
        out.append(Chain(chain, next(iter(names)), c["assembly_label_asym_id"], c["entity_id"], c["kind"]))
    natives = [c.native for c in out]
    if len(set(natives)) != len(natives):
        raise ValueError(f"two polymer chains share an auth ID: {natives}")
    return out


def residues(atoms: list[dict], chain_key: str, chain: str) -> dict:
    """``{label_seq_id: (residue name, None, stored name)}`` of one chain, the form of score_structures.align_numbers."""
    out = {}
    for a in atoms:
        if a[chain_key] == chain and polymer(a) and a["seq"] not in out:
            out[a["seq"]] = (SS.CANONICAL.get(a["comp"], a["comp"]), None, a["comp"])
    return out


# ------------------------------------------------------------------ the CCD


class RestrictedUnpickler(pickle.Unpickler):
    def find_class(self, module, name):
        if module == "builtins" and name in PICKLE_BUILTINS:
            return super().find_class(module, name)
        raise pickle.UnpicklingError(f"refused to unpickle {module}.{name}")


def read_ccd(path: Path) -> tuple[dict, str]:
    """``(components, source SHA-256)`` of AF3's ccd.pickle or of an extract that --write-ccd-extract wrote."""
    if path.suffix == ".json":
        data = json.loads(path.read_text())
        return data["components"], data["source_sha256"]
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    with path.open("rb") as handle:
        return RestrictedUnpickler(handle).load(), digest.hexdigest()


def write_ccd_extract(ccd: dict, sha: str, codes, out: Path) -> None:
    missing = sorted(set(codes) - set(ccd))
    if missing:
        raise SystemExit(f"the CCD lacks {missing}")
    components = {code: {key: list(ccd[code].get(key, [])) for key in CCD_KEYS} for code in sorted(set(codes))}
    out.write_text(json.dumps({"source_sha256": sha, "components": components}, indent=1, sort_keys=True) + "\n")


def template(component: dict, keep) -> tuple:
    """``(molecule, {atom name: index}, sanitized)``: the CCD component's heavy atoms in ``keep``, with its bonds."""
    from rdkit import Chem

    orders = {"SING": Chem.BondType.SINGLE, "DOUB": Chem.BondType.DOUBLE, "TRIP": Chem.BondType.TRIPLE,
              "QUAD": Chem.BondType.QUADRUPLE, "AROM": Chem.BondType.AROMATIC}
    names = component["_chem_comp_atom.atom_id"]
    elements = component["_chem_comp_atom.type_symbol"]
    charges = component.get("_chem_comp_atom.charge") or ["0"] * len(names)
    mol, index = Chem.RWMol(), {}
    for name, element, charge in zip(names, elements, charges, strict=True):
        if element.upper() in HYDROGEN or name not in keep:
            continue
        atom = Chem.Atom(element.capitalize())
        atom.SetFormalCharge(int(charge) if charge not in (".", "?") else 0)
        index[name] = mol.AddAtom(atom)
    for a1, a2, order in zip(component.get("_chem_comp_bond.atom_id_1", []),
                             component.get("_chem_comp_bond.atom_id_2", []),
                             component.get("_chem_comp_bond.value_order", []), strict=True):
        if a1 in index and a2 in index:
            mol.AddBond(index[a1], index[a2], orders.get(order.upper(), Chem.BondType.SINGLE))
    mol = mol.GetMol()
    try:
        Chem.SanitizeMol(mol)
        sanitized = True
    except Exception:   # RDKit raises several types; the molecule stays usable for the RMSD
        mol.UpdatePropertyCache(strict=False)
        sanitized = False
    return mol, index, sanitized


def placed(mol, index: dict, coords: dict):
    """A copy of ``mol`` with one conformer at ``coords`` (atom name to xyz) and its stereo from 3D."""
    from rdkit import Chem
    from rdkit.Geometry import Point3D

    out = Chem.Mol(mol)
    out.RemoveAllConformers()
    conf = Chem.Conformer(out.GetNumAtoms())
    for name, i in index.items():
        conf.SetAtomPosition(i, Point3D(*map(float, coords[name])))
    out.AddConformer(conf, assignId=True)
    Chem.AssignStereochemistryFrom3D(out)
    return out


def ligand_rmsd(pred_mol, ref_mol) -> float:
    """The RMSD aware of symmetry, in place, with conjugated terminal groups symmetric (PoseBusters' setting)."""
    from rdkit.Chem import rdMolAlign

    return float(rdMolAlign.CalcRMS(pred_mol, ref_mol, symmetrizeConjugatedTerminalGroups=True))


# ------------------------------------------------------------------ interfaces


def interface_kind(a: Chain, b: Chain) -> str:
    proteins = (a.kind == "protein") + (b.kind == "protein")
    return ("protein-protein", "protein-nucleic-acid", "nucleic-acid pair")[2 - proteins]


def entity_groups(chains: list[Chain]) -> list[tuple[list[str], list[str]]]:
    """``[(native chains, predicted chains)]`` of each entity, in order of first occurrence."""
    groups: dict[str, tuple[list, list]] = {}
    for c in chains:
        natives, models = groups.setdefault(c.entity, ([], []))
        natives.append(c.native)
        models.append(c.model)
    return list(groups.values())


def count_maps(groups) -> int:
    return math.prod(math.factorial(len(natives)) for natives, _ in groups)


def check_map(mapping: dict, chains: list[Chain]) -> None:
    """Refuse a map that is not one to one or pairs chains of two entities."""
    entity = {c.native: c.entity for c in chains}
    model_entity = {c.model: c.entity for c in chains}
    if sorted(mapping) != sorted(entity) or len(set(mapping.values())) != len(mapping):
        raise ValueError(f"the chain map {mapping} is not one to one over the native chains")
    crossing = [f"{n}>{m}" for n, m in mapping.items() if model_entity.get(m) != entity[n]]
    if crossing:
        raise ValueError(f"the chain map pairs chains of two entities: {' '.join(crossing)}")


def total_of(mapping: dict, pairs, score) -> float:
    return sum(score(a, b, mapping[a], mapping[b]) for a, b in pairs)


def exhaustive(groups, pairs, score) -> tuple[dict, float, int]:
    """The map with the largest sum of DockQ over ``pairs``, the first on a tie, its sum and the maps tried."""
    best, best_total, tried = None, -math.inf, 0
    for choice in itertools.product(*(itertools.permutations(models) for _, models in groups)):
        mapping = {n: m for (natives, _), perm in zip(groups, choice, strict=True)
                   for n, m in zip(natives, perm, strict=True)}
        total = total_of(mapping, pairs, score)
        tried += 1
        if total > best_total:
            best, best_total = mapping, total
    return best, best_total, tried


def swap_search(starts: list[dict], groups, pairs, score) -> tuple[dict, float, int]:
    """From each start, swap the predicted chains of two native chains of one entity while DockQ's sum grows.

    Returns the best end, the first on a tie, its sum and the maps tried."""
    best, best_total, tried = None, -math.inf, 0
    for start in starts:
        mapping = dict(start)
        total = total_of(mapping, pairs, score)
        tried += 1
        improved = True
        while improved:
            improved = False
            for natives, _ in groups:
                for x, y in itertools.combinations(natives, 2):
                    trial = dict(mapping)
                    trial[x], trial[y] = mapping[y], mapping[x]
                    value = total_of(trial, pairs, score)
                    tried += 1
                    if value > total + IMPROVE:
                        mapping, total, improved = trial, value, True
        if total > best_total + IMPROVE:
            best, best_total = mapping, total
    return best, best_total, tried


def complete_start(pairs: list[tuple[str, str]], chains: list[Chain]) -> tuple[dict, int]:
    """A full map from ``(predicted, native)`` pairs: pairs within one entity stay, and each other native chain takes
    the first free predicted chain of its entity. Returns the map and the number of pairs dropped."""
    entity = {c.native: c.entity for c in chains}
    model_entity = {c.model: c.entity for c in chains}
    mapping, used, dropped = {}, set(), 0
    for model, native in pairs:
        if native in entity and model_entity.get(model) == entity[native] and native not in mapping \
                and model not in used:
            mapping[native] = model
            used.add(model)
        elif model or native:
            dropped += 1
    for natives, models in entity_groups(chains):
        free = [m for m in models if m not in used]
        for n in natives:
            if n not in mapping:
                mapping[n] = free.pop(0)
                used.add(mapping[n])
    return {c.native: mapping[c.native] for c in chains}, dropped


ANCHOR_ATOMS = ("CA", "C3'")   # the representative atom of a residue, as US-align reads it


def anchor_starts(model, native, chains: list[Chain]) -> list[dict]:
    """One start of the swap search per predicted chain of the anchor's entity. The anchor is the first native
    chain of the entity with the most copies. Each start superposes the prediction on the native through the anchor
    and one predicted chain, then pairs the other chains of each entity by the nearest centres, the closest pair
    first. On the real 8SVA model of official AF3, the swap search from US-align's map or the input-order map stops
    at a DockQ sum of 2.98, and from the anchor starts it reaches the exhaustive optimum, 5.80."""
    from DockQ.DockQ import align_chains, format_alignment, get_aligned_residues

    groups = entity_groups(chains)
    natives, models = max(groups, key=lambda g: len(g[0]))
    anchor = natives[0]

    def centre(chain):
        return np.mean([atom.coord for atom in chain.get_atoms()], axis=0)

    native_centre = {c.native: centre(native[c.native]) for c in chains}
    model_centre = {c.model: centre(model[c.model]) for c in chains}
    out = []
    for candidate in models:
        alignment = format_alignment(align_chains(model[candidate], native[anchor]))
        moved, fixed = [], []
        for mres, nres in zip(*get_aligned_residues(model[candidate], native[anchor], tuple(alignment.values())),
                              strict=True):
            name = next((a for a in ANCHOR_ATOMS if a in mres and a in nres), None)
            if name:
                moved.append(mres[name].coord)
                fixed.append(nres[name].coord)
        if len(moved) < 3:
            continue
        rotation, translation = kabsch(np.array(moved, dtype=float), np.array(fixed, dtype=float))
        mapping = {}
        for group_natives, group_models in groups:
            moved_centre = {m: model_centre[m] @ rotation.T + translation for m in group_models}
            pairs = sorted((float(np.linalg.norm(moved_centre[m] - native_centre[n])), i, j)
                           for i, n in enumerate(group_natives) for j, m in enumerate(group_models))
            used_n, used_m = set(), set()
            for _, i, j in pairs:
                if i not in used_n and j not in used_m:
                    mapping[group_natives[i]] = group_models[j]
                    used_n.add(i)
                    used_m.add(j)
        out.append({c.native: mapping[c.native] for c in chains})
    return out


def parse_usalign_map(text: str) -> list[tuple[str, str]]:
    """The ``(predicted, native)`` pairs of a ``chain_map`` cell of score_structures.py, ``A>D B>A ...``."""
    out = []
    for token in (text or "").split():
        model, _, native = token.partition(">")
        out.append((model, native))
    return out


class InterfaceScores:
    """DockQ of one native interface under one pair of predicted chains, computed once and cached."""

    def __init__(self, model, native):
        self.model, self.native, self.cache = model, native, {}

    def info(self, nat_a, nat_b, mod_a, mod_b) -> dict:
        key = (nat_a, nat_b, mod_a, mod_b)
        if key not in self.cache:
            from DockQ.DockQ import run_on_chains

            info = run_on_chains((self.model[mod_a], self.model[mod_b]), (self.native[nat_a], self.native[nat_b]),
                                 small_molecule=False)
            if info is None:
                raise ValueError(f"DockQ finds no native contact between {nat_a} and {nat_b}")
            self.cache[key] = info
        return self.cache[key]

    def __call__(self, nat_a, nat_b, mod_a, mod_b) -> float:
        return float(self.info(nat_a, nat_b, mod_a, mod_b)["DockQ"])


def load_dockq(path: Path, chains: list[str], predicted: bool = False):
    """The polymer chains ``chains`` of an mmCIF file, read by DockQ's parser (ATOM rows, auth chain IDs). A
    ``predicted`` model is read through ``with_occupancy``, as DockQ 2.1.3 reads the column with no default
    (``DockQ/parsers.py:74``).

    DockQ's ``load_PDB`` tries its PDB parser first, which returns an empty model for an mmCIF file when a chain
    filter is given, so this calls the mmCIF parser itself. The model's ID is the path, as ``load_PDB`` sets it:
    Biopython compares chains by their IDs below the structure, and DockQ caches its alignments by chain."""
    from DockQ.parsers import MMCIFParser

    if path.suffix == ".zst":
        raise ValueError(f"{path} is compressed; DockQ reads plain or gzip files")
    with (io.StringIO(with_occupancy(SS.read_text(path))) if predicted
          else (gzip.open if path.suffix == ".gz" else open)(path, "rt")) as handle:
        model = MMCIFParser(QUIET=True).get_structure("-", handle, chains=chains, parse_hetatms=False,
                                                      auth_chains=True)
    model.id = str(path)
    return model


def native_interfaces(native, chains: list[Chain]) -> list[tuple[Chain, Chain, int]]:
    """``(chain, chain, native contacts)`` of each pair of native chains with a contact, in fold-input order."""
    from DockQ.constants import FNAT_THRESHOLD
    from DockQ.DockQ import get_residue_distances

    out = []
    for a, b in itertools.combinations(chains, 2):
        distances = np.asarray(get_residue_distances(native[a.native], native[b.native], "ref"))
        contacts = int(np.count_nonzero(distances < FNAT_THRESHOLD ** 2))   # the count of calc_DockQ
        if contacts:
            out.append((a, b, contacts))
    return out


def score_interfaces(model_path: Path, native, chains, interfaces, max_exhaustive, usalign, compare_swap) -> list[dict]:
    model = load_dockq(model_path, [c.model for c in chains], predicted=True)
    missing = [c.model for c in chains if c.model not in [m.id for m in model]]
    if missing:
        raise ValueError(f"the prediction lacks the polymer chains {missing}")
    scores = InterfaceScores(model, native)
    groups = entity_groups(chains)
    pairs = [(a.native, b.native) for a, b, _ in interfaces]
    starts, names = [], []
    if usalign:
        start, dropped = complete_start(parse_usalign_map(usalign), chains)
        starts.append(start)
        names.append("usalign" + (f" ({dropped} pairs dropped)" if dropped else ""))
    starts.append({c.native: c.model for c in chains})
    names.append("input")
    count = count_maps(groups)
    if count > max_exhaustive or compare_swap:
        anchors = anchor_starts(model, native, chains)
        starts += anchors
        names.append(f"{len(anchors)} anchors")
    swap = None
    if count <= max_exhaustive:
        mapping, total, tried = exhaustive(groups, pairs, scores)
        method = f"exhaustive of {count}"
        if compare_swap:
            swap = swap_search(starts, groups, pairs, scores)
    else:
        mapping, total, tried = swap_search(starts, groups, pairs, scores)
        method = f"swap from {'+'.join(names)}; {count:.3g} maps"
    check_map(mapping, chains)
    compared = {}
    if swap is not None:
        compared = dict(swap_total=swap[1], swap_crossings=sum(
            interface_success(scores(a.native, b.native, mapping[a.native], mapping[b.native]))
            != interface_success(scores(a.native, b.native, swap[0][a.native], swap[0][b.native]))
            for a, b, _ in interfaces))
    rows = []
    for a, b, contacts in interfaces:
        info = scores.info(a.native, b.native, mapping[a.native], mapping[b.native])
        kind = interface_kind(a, b)
        row = dict(kind=kind, item=f"{a.native}:{b.native}", reference_item=f"{a.label}:{b.label}",
                   model_item=f"{mapping[a.native]}:{mapping[b.native]}",
                   counted=kind != "nucleic-acid pair", dockq=float(info["DockQ"]), fnat=float(info["fnat"]),
                   irmsd=float(info["iRMSD"]), lrmsd=float(info["LRMSD"]), native_contacts=contacts,
                   success=interface_success(float(info["DockQ"])), status="scored", mapping_method=method,
                   mapping_evaluations=tried, dockq_total=total, **compared)
        rows.append(row)
    if not interfaces:
        rows.append(dict(kind="interface", counted=False, status="no_interface",
                         note="the native holds no pair of polymer chains with a contact"))
    return rows


# ------------------------------------------------------------------ ligands


def kabsch(moving: np.ndarray, fixed: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``(R, t)`` that minimise the RMSD of ``moving @ R.T + t`` to ``fixed``."""
    pc, qc = moving.mean(axis=0), fixed.mean(axis=0)
    u, _, vt = np.linalg.svd((moving - pc).T @ (fixed - qc))
    d = np.sign(np.linalg.det(vt.T @ u.T))
    r = vt.T @ np.diag([1.0, 1.0, d]) @ u.T
    return r, qc - pc @ r.T


def ligand_copies(atoms: list[dict], code: str) -> dict[str, dict]:
    """``{label_asym_id: {"atoms": {name: xyz}, "auth": ..., "auth_seq": ...}}`` of the heavy atoms of a CCD code."""
    out: dict[str, dict] = {}
    for a in atoms:
        if a["comp"] != code or a["element"] in HYDROGEN or polymer(a):
            continue
        copy = out.setdefault(a["label"], dict(atoms={}, auth=a["auth"], auth_seq=a["auth_seq"]))
        copy["atoms"].setdefault(a["atom"], np.array(a["xyz"]))
    return out


def pockets(ref_atoms, ref_copies, chains) -> dict:
    """The pocket of each reference copy: ``(primary chain, [(residue number, atom name, xyz)])``."""
    proteins = {c.native: c for c in chains if c.kind == "protein"}
    backbone = [a for a in ref_atoms if a["auth"] in proteins and polymer(a) and a["atom"] in BACKBONE]
    xyz = np.array([a["xyz"] for a in backbone]).reshape(-1, 3)
    out = {}
    for label, copy in ref_copies.items():
        ligand = np.array(list(copy["atoms"].values()))
        if not len(xyz) or not len(ligand):
            out[label] = (None, [])
            continue
        near = np.linalg.norm(xyz[:, None] - ligand[None], axis=-1).min(axis=1) < POCKET_RADIUS
        counts = {c: 0 for c in proteins}
        for a, inside in zip(backbone, near, strict=True):
            counts[a["auth"]] += bool(inside)
        primary = max(proteins, key=lambda c: counts[c])   # the first chain on a tie, in fold-input order
        if not counts[primary]:
            out[label] = (None, [])
            continue
        out[label] = (proteins[primary], [(a["seq"], a["atom"], np.array(a["xyz"])) for a, inside
                                          in zip(backbone, near, strict=True) if inside and a["auth"] == primary])
    return out


class Ligands:
    """The ligand scores of one target: its reference copies, pockets and CCD component."""

    def __init__(self, ref_atoms, chains, code, component, posebusters):
        self.code, self.component, self.chains, self.posebusters = code, component, chains, posebusters
        self.ref_atoms = ref_atoms
        self.ref_copies = ligand_copies(ref_atoms, code)
        self.pockets = pockets(ref_atoms, self.ref_copies, chains)
        self.ref_res = {c.native: residues(ref_atoms, "auth", c.native) for c in chains if c.kind == "protein"}
        self.matches = {}

    def match(self, native: str, model: str, pred_res: dict) -> dict:
        """``{reference residue number: predicted residue number}`` from a global alignment of the sequences."""
        key = (native, model, tuple((n, pred_res[n][0]) for n in SS.ordered(pred_res)))
        if key not in self.matches:
            self.matches[key] = dict(SS.align_numbers(pred_res, self.ref_res[native]))
        return self.matches[key]

    def score(self, model_path: Path) -> list[dict]:
        if not self.ref_copies:
            return [dict(kind="ligand", counted=False, status="no_reference_ligand",
                         note=f"the reference holds no copy of {self.code}")]
        atoms = read_atoms(model_path)
        pred_copies = ligand_copies(atoms, self.code)
        backbone = {(a["auth"], a["seq"], a["atom"]): np.array(a["xyz"]) for a in atoms
                    if polymer(a) and a["atom"] in BACKBONE}
        pred_res = {c.model: residues(atoms, "auth", c.model) for c in self.chains if c.kind == "protein"}
        refs, preds = sorted(self.ref_copies), sorted(pred_copies)
        best = {}   # (reference copy, predicted copy) -> result
        for r in refs:
            primary, pocket = self.pockets[r]
            for p in preds:
                best[r, p] = self.copy_rmsd(r, primary, pocket, pred_copies[p], backbone, pred_res)
        assignment = assign(refs, preds, {k: v["rmsd"] for k, v in best.items()})
        rows = []
        for r in refs:
            copy = self.ref_copies[r]
            primary, pocket = self.pockets[r]
            row = dict(kind="ligand", item=r, reference_item=f"{self.code} {copy['auth']} {copy['auth_seq']}",
                       counted=True, reference_pocket_chain=primary.native if primary else "")
            p = assignment.get(r)
            if p is None:
                row.update(status="ligand_missing", success=False,
                           note=f"the prediction holds {len(preds)} copies of {self.code} for {len(refs)}")
                rows.append(row)
                continue
            got = best[r, p]
            row.update(model_item=p, model_pocket_chain=got.get("chain", ""), pocket_atoms=got.get("pocket", 0),
                       ligand_atoms=got.get("atoms", 0))
            if not math.isfinite(got["rmsd"]):
                row.update(status=got.get("status", "no_rmsd"), success=False, note=got.get("note", ""))
                rows.append(row)
                continue
            row.update(ligand_rmsd=got["rmsd"], success=ligand_success(got["rmsd"]), status="scored",
                       note=got.get("note", ""))
            if self.posebusters:
                try:
                    row.update(self.bust(got, model_path))
                except Exception as error:   # the RMSD stands; the checks read as not run
                    row.update(pb_valid="", pb_failed=f"PoseBusters failed: {type(error).__name__}: {error}")
            rows.append(row)
        return rows

    def copy_rmsd(self, r, primary, pocket, pred_copy, backbone, pred_res) -> dict:
        if primary is None:
            return dict(rmsd=math.nan, status="no_pocket", note=f"no backbone atom within {POCKET_RADIUS} angstrom")
        ref_copy = self.ref_copies[r]["atoms"]
        names = set(self.component["_chem_comp_atom.atom_id"])
        common = sorted(set(ref_copy) & set(pred_copy["atoms"]) & names)
        if not common:
            return dict(rmsd=math.nan, status="no_common_atoms", note="the two copies share no heavy atom name")
        mol, index, sanitized = template(self.component, set(common))
        ref_mol = placed(mol, index, ref_copy)
        out = dict(rmsd=math.inf, status="no_superposition", note="fewer than 3 matched pocket atoms")
        for c in self.chains:
            if c.entity != primary.entity:
                continue
            match = self.match(primary.native, c.model, pred_res[c.model])
            moving, fixed = [], []
            for seq, atom, xyz in pocket:
                got = backbone.get((c.model, match.get(seq), atom))
                if got is not None:
                    moving.append(got)
                    fixed.append(xyz)
            if len(moving) < 3:
                continue
            r_mat, t = kabsch(np.array(moving), np.array(fixed))
            coords = {n: pred_copy["atoms"][n] @ r_mat.T + t for n in common}
            pred_mol = placed(mol, index, coords)
            value = ligand_rmsd(pred_mol, ref_mol)
            if value < out["rmsd"]:
                out = dict(rmsd=value, chain=c.model, pocket=len(moving), atoms=len(common), rotation=r_mat,
                           translation=t, pred_mol=pred_mol, ref_mol=ref_mol,
                           note="" if sanitized else "RDKit could not sanitize the CCD component")
        return out

    def bust(self, got: dict, model_path: Path) -> dict:
        from posebusters.modules.rmsd import check_rmsd

        protein = moved_polymer_pdb(model_path, got["rotation"], got["translation"])
        try:
            frame = posebusters_runner().bust([got["pred_mol"]], got["ref_mol"], protein, full_report=False)
        finally:
            Path(protein).unlink(missing_ok=True)
        row = frame.iloc[0]
        checks = [c for c in frame.columns if "rmsd" not in str(c).lower()]   # the rule's own test is the RMSD below 2
        failed = [str(c) for c in checks if not bool(row[c])]
        pb_rmsd = check_rmsd(got["pred_mol"], got["ref_mol"])["results"]["rmsd"]
        return dict(pb_valid=not failed, pb_failed="; ".join(failed), pb_rmsd=float(pb_rmsd))


_POSEBUSTERS = None


def posebusters_runner():
    global _POSEBUSTERS
    if _POSEBUSTERS is None:
        from posebusters import PoseBusters

        _POSEBUSTERS = PoseBusters(config="redock", max_workers=0)   # in this process; --workers spreads targets
    return _POSEBUSTERS


def moved_polymer_pdb(model_path: Path, rotation, translation) -> str:
    """A PDB file of the prediction's polymer residues, moved by the ligand's superposition. Biopython's PDBIO
    writes one character per chain, so a longer chain ID takes a free letter. Biopython 1.88 reads the occupancy
    with no default (``Bio/PDB/MMCIFParser.py:171``), so the parser reads ``with_occupancy``'s text."""
    from Bio.PDB import PDBIO, MMCIFParser, Select

    structure = MMCIFParser(QUIET=True).get_structure("model", io.StringIO(with_occupancy(SS.read_text(model_path))))
    model = next(iter(structure))
    free = iter(c for c in "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789"
                if c not in {ch.id for ch in model})
    for chain in list(model):
        if len(chain.id) > 1:
            chain.id = next(free)
    for atom in model.get_atoms():
        atom.set_coord(np.asarray(atom.get_coord(), dtype=float) @ rotation.T + translation)

    class Polymer(Select):
        def accept_residue(self, residue):
            return residue.id[0] == " " or residue.get_resname() in SS.HETATM_POLYMER

    handle = tempfile.NamedTemporaryFile("w", suffix=".pdb", delete=False)
    handle.close()
    writer = PDBIO()
    writer.set_structure(model)
    writer.save(handle.name, Polymer())
    return handle.name


def assign(refs: list[str], preds: list[str], rmsd: dict) -> dict:
    """``{reference copy: predicted copy}`` with the smallest sum of RMSDs, one to one, the first on a tie. A copy
    without a finite RMSD costs more than any finite one. Reference copies beyond the predicted ones stay out."""
    k = min(len(refs), len(preds))
    if not k:
        return {}
    count = math.comb(len(refs), k) * math.perm(len(preds), k)
    if count > MAX_COPY_ASSIGNMENTS:
        raise ValueError(f"{count} assignments of {len(preds)} predicted to {len(refs)} reference copies")
    big = 1e6

    def cost(r, p):
        value = rmsd[r, p]
        return value if math.isfinite(value) else big

    best, best_cost = None, math.inf
    for chosen in itertools.combinations(refs, k):
        for perm in itertools.permutations(preds, k):
            total = sum(cost(r, p) for r, p in zip(chosen, perm, strict=True))
            if total < best_cost:
                best, best_cost = dict(zip(chosen, perm, strict=True)), total
    return best


# ------------------------------------------------------------------ the run


def usalign_maps(root: Path) -> dict:
    """``{(target, program, seed, sample): chain_map}`` from rule 2's score files in ``root``, if they exist."""
    out = {}
    for name in ("accuracy.csv", "accuracy_all_samples.csv"):
        path = root / name
        if not path.exists():
            continue
        for r in csv.DictReader(path.open(newline="")):
            if r["seed"] != "mean" and r.get("chain_map"):
                out[(r["target"], r["program"], r["seed"], r["sample"])] = r["chain_map"]
    return out


def score_target(job: dict) -> tuple[list[dict], list[str]]:
    """Every row of one target, and the lines to print."""
    target, reference, category = job["target"], Path(job["reference"]), job["category"]
    rows, lines = [], []
    try:
        ref_atoms = read_atoms(reference)
        chains = polymer_chains(job["chain_map"], ref_atoms)
        if category in INTERFACE_CATEGORIES:
            native = load_dockq(reference, [c.native for c in chains])
            interfaces = native_interfaces(native, chains)
            ligands = None
        elif category == LIGAND_CATEGORY:
            ligands = Ligands(ref_atoms, chains, job["code"], job["component"], job["posebusters"])
        else:
            raise ValueError(f"category {category!r} has no score of rule 3")
    except Exception as error:
        label = next(lbl for lbl, folder in SS.PROGRAMS if folder in job["programs"])
        return ([dict(target=target, program=label, status="error", note=f"{type(error).__name__}: {error}",
                      reference_cif=str(reference), tools=job["tools"])],
                [f"{target} {label}: error: {type(error).__name__}: {error}"])
    for label, folder in SS.PROGRAMS:
        if folder not in job["programs"]:
            continue
        program_dir = Path(job["root"]) / folder / target
        try:
            csv_path = SS.ranking_csv(program_dir) if program_dir.exists() else None
        except SystemExit as error:
            rows.append(dict(target=target, program=label, status="error", note=str(error), tools=job["tools"]))
            lines.append(f"{target} {label}: error: {error}")
            continue
        if csv_path is None:
            lines.append(f"{target} {label}: no ranking_scores.csv under {program_dir}, skipped")
            continue
        name = csv_path.name[: -len("_ranking_scores.csv")]
        run_job = SS.job_of(program_dir)
        top = SS.top_samples(csv_path)
        chosen = (SS.every_sample(csv_path) if job["all_samples"]
                  else [(seed, sample, score) for seed, (sample, score) in sorted(top.items())])
        for seed, sample, score in chosen:
            base = dict(target=target, program=label, seed=seed, sample=sample, top_ranked=sample == top[seed][0],
                        ranking_score=score, job=run_job, tools=job["tools"], reference_cif=str(reference))
            try:
                path = SS.model_cif(csv_path.parent, name, seed, sample)
                base["model_cif"] = str(path)
                if ligands is None:
                    usalign = job["usalign"].get((target, label, str(seed), str(sample)), "")
                    got = score_interfaces(path, native, chains, interfaces, job["max_exhaustive"], usalign,
                                           job["compare_swap"])
                else:
                    got = ligands.score(path)
            except (Exception, SystemExit) as error:
                rows.append(dict(base, status="error", note=f"{type(error).__name__}: {error}"))
                lines.append(f"{target} {label} seed {seed} sample {sample}: error: {error}")
                continue
            rows += [dict(base, **r) for r in got]
            counted = [r for r in got if r.get("counted")]
            text = (f"{sum(bool(r.get('success')) for r in counted)} of {len(counted)} counted items succeed"
                    + (f", {got[0].get('mapping_method')}" if ligands is None and got else ""))
            lines.append(f"{target} {label} seed {seed} sample {sample}: {text}")
    return rows, lines


def tools_text(ccd_sha: str) -> str:
    from importlib.metadata import version

    names = (("DockQ", "dockq"), ("RDKit", "rdkit"), ("PoseBusters", "posebusters"), ("Biopython", "biopython"))
    return "; ".join(f"{label} {version(dist)}" for label, dist in names) + f"; CCD {ccd_sha[:12]}"


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--root", type=Path, help="the run folder of score_structures.py")
    parser.add_argument("--targets", type=Path, help="the targets file of score_structures.py")
    parser.add_argument("--csv", type=Path, help="default: <root>/interfaces_ligands.csv")
    parser.add_argument("--bench-targets", type=Path, default=BENCH_TARGETS)
    parser.add_argument("--chain-maps", type=Path, default=CHAIN_MAPS)
    parser.add_argument("--ccd", type=Path, help="AF3's ccd.pickle, or an extract of --write-ccd-extract")
    parser.add_argument("--write-ccd-extract", type=Path,
                        help="write the PoseBusters ligands of --bench-targets from --ccd to this JSON file, and stop")
    parser.add_argument("--programs", nargs="+", choices=[d for _, d in SS.PROGRAMS],
                        default=[d for _, d in SS.PROGRAMS])
    parser.add_argument("--all-samples", action="store_true", help="score every sample")
    parser.add_argument("--max-exhaustive", type=int, default=MAX_EXHAUSTIVE,
                        help="the most chain maps that the exhaustive search tries (default %(default)s); "
                             "above it the swap search runs")
    parser.add_argument("--compare-swap", action="store_true",
                        help="also run the swap search where the exhaustive search runs")
    parser.add_argument("--no-posebusters", action="store_true", help="skip the PoseBusters checks")
    parser.add_argument("--workers", type=int, default=1, help="processes, one target and program at a time each")
    args = parser.parse_args(argv)
    meta = {r["pdb_id"]: r for r in csv.DictReader(args.bench_targets.open(newline=""))}
    if args.write_ccd_extract:
        if not args.ccd:
            parser.error("--write-ccd-extract needs --ccd")
        ccd, sha = read_ccd(args.ccd)
        codes = [r["posebusters_ligand"] for r in meta.values() if r.get("posebusters_ligand")]
        write_ccd_extract(ccd, sha, codes, args.write_ccd_extract)
        print(f"wrote {len(set(codes))} components to {args.write_ccd_extract}")
        return 0
    if not (args.root and args.targets and args.ccd):
        parser.error("--root, --targets and --ccd are required")
    out_csv = args.csv or args.root / ("interfaces_ligands_all_samples.csv" if args.all_samples
                                       else "interfaces_ligands.csv")
    if out_csv.exists() or out_csv.is_symlink():
        raise SystemExit(f"{out_csv} already exists; preserve it and choose a new --csv path")
    chain_maps = json.loads(args.chain_maps.read_text())
    ccd, sha = read_ccd(args.ccd)
    tools = tools_text(sha)
    usalign = usalign_maps(args.root)
    jobs = []
    targets = SS.read_targets(args.targets)
    for target, reference in targets:
        t = meta.get(target)
        if t is None:
            raise SystemExit(f"{target} is not in {args.bench_targets}")
        code = t.get("posebusters_ligand", "")
        if t["category"] == LIGAND_CATEGORY and code not in ccd:
            raise SystemExit(f"{target}: the CCD lacks its PoseBusters ligand {code!r}")
        for _, folder in SS.PROGRAMS:   # one job per target and program, so a large target splits over two workers
            if folder not in args.programs:
                continue
            jobs.append(dict(target=target, reference=str(reference), category=t["category"], code=code,
                             component=ccd.get(code) if code else None, chain_map=chain_maps[target],
                             root=str(args.root), programs=[folder], all_samples=args.all_samples,
                             max_exhaustive=args.max_exhaustive, compare_swap=args.compare_swap,
                             posebusters=not args.no_posebusters, tools=tools,
                             usalign={k: v for k, v in usalign.items() if k[0] == target}))
    if args.workers > 1:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            results = list(pool.map(score_target, jobs))
    else:
        results = [score_target(job) for job in jobs]
    rows = []
    for got, lines in results:
        rows += got
        for line in lines:
            print(line)
    missing = sorted({target for target, _ in targets} - {row["target"] for row in rows})
    if missing:
        print(f"no scored samples for requested targets: {', '.join(missing)}", file=sys.stderr)
        return 1
    out_csv.parent.mkdir(parents=True, exist_ok=True)
    with out_csv.open("x", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(COLUMNS))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: SS.fmt(row.get(key, "")) for key in COLUMNS})
    errors = [r for r in rows if r.get("status") == "error"]
    print(f"wrote {len(rows)} rows to {out_csv}" + (f"; {len(errors)} errors" if errors else ""))
    return 1 if errors else 0


if __name__ == "__main__":
    sys.exit(main())
