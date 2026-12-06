"""Fixed heavy-site geometry for benchmark comparisons, not model inference."""

from __future__ import annotations

import hashlib
import json
import math
from collections import defaultdict
from dataclasses import dataclass
from itertools import pairwise
from pathlib import Path

try:
    import gemmi
except ImportError:
    gemmi = None
import numpy as np
from numpy.typing import NDArray

SiteKey = tuple[str, int, str, str, str]
Bond = tuple[int, int, float, float]
Angle = tuple[int, int, int, float, float]
GEMMI_VERSION = "0.7.5"


@dataclass(frozen=True)
class Sites:
    """Rows sorted by (author chain, residue number, insertion, residue name, atom name)."""

    keys: tuple[SiteKey, ...]
    xyz: NDArray[np.float64]
    elements: tuple[str, ...]
    radii: tuple[float, ...]
    gemmi_version: str = GEMMI_VERSION


@dataclass(frozen=True)
class Coverage:
    sites: int
    residues: int
    bonded_sites: int
    angled_sites: int
    bonds: int
    angles: int
    expected_polymer_links: int


@dataclass(frozen=True)
class FrozenMapping:
    keys: tuple[SiteKey, ...]
    elements: tuple[str, ...]
    radii: tuple[float, ...]
    bonds: tuple[Bond, ...]
    angles: tuple[Angle, ...]
    sha256: str
    coverage: Coverage
    gemmi_version: str = GEMMI_VERSION

    def coordinates(self, path: str | Path) -> NDArray[np.float64]:
        """Read exactly the frozen heavy sites in canonical order, without topology."""
        sites = load_sites(path)
        if sites.keys != self.keys:
            missing = sorted(set(self.keys) - set(sites.keys))
            additional = sorted(set(sites.keys) - set(self.keys))
            raise ValueError(f"{path}: heavy sites differ (missing={missing[:3]}, additional={additional[:3]})")
        if sites.elements != self.elements:
            i = next(i for i, (a, b) in enumerate(zip(self.elements, sites.elements, strict=True)) if a != b)
            raise ValueError(f"{path}: element differs at {self.keys[i]}: {self.elements[i]} != {sites.elements[i]}")
        return sites.xyz


_REQUIRED_ATOM_SITE_FIELDS = [
    "auth_asym_id",
    "auth_seq_id",
    "label_atom_id",
    "label_comp_id",
    "type_symbol",
    "Cartn_x",
    "Cartn_y",
    "Cartn_z",
]


def _validate_mmcif_atom_site(block, cif_mod, path: str | Path) -> None:
    rows = block.find("_atom_site.", [*_REQUIRED_ATOM_SITE_FIELDS, "occupancy"])
    has_occupancy = bool(rows)
    if not has_occupancy:
        # Upstream OpenFold3 (Biotite) mmCIFs omit _atom_site.occupancy; Gemmi defaults omitted occupancy to 1.0.
        if block.find_values("_atom_site.occupancy"):
            raise ValueError(f"{path}: missing required atom_site columns")
        rows = block.find("_atom_site.", _REQUIRED_ATOM_SITE_FIELDS)
    if not rows:
        raise ValueError(f"{path}: missing required atom_site columns")
    for row in rows:
        if any(cif_mod.is_null(value) for value in row):
            raise ValueError(f"{path}: missing atom_site identity, coordinate, element, or occupancy")
        if has_occupancy and cif_mod.as_number(row[8]) != 1.0:
            raise ValueError(f"{path}: non-unit atom_site occupancy")
        if not all(math.isfinite(cif_mod.as_number(row[i])) for i in (5, 6, 7)):
            raise ValueError(f"{path}: nonfinite atom_site coordinates")


def _read(path: str | Path) -> gemmi.Structure:
    if gemmi is None:
        raise ImportError(f"geometry mapping requires Gemmi {GEMMI_VERSION}")
    if gemmi.__version__ != GEMMI_VERSION:
        raise ValueError(f"geometry mapping requires Gemmi {GEMMI_VERSION}, got {gemmi.__version__}")
    document = gemmi.cif.Document()
    structure = gemmi.read_structure(str(path), merge_chain_parts=False, save_doc=document)
    if structure.input_format == gemmi.CoorFormat.Mmcif:
        # Check required source tokens before relying on Gemmi's normalized fields.
        _validate_mmcif_atom_site(document.sole_block(), gemmi.cif, path)
    if len(structure) != 1:
        raise ValueError(f"{path}: expected exactly one model")
    return structure


def _residue_key(chain: gemmi.Chain, residue: gemmi.Residue) -> tuple[str, int, str, str]:
    if not chain.name.strip() or chain.name in {".", "?"} or residue.seqid.num is None:
        raise ValueError("missing author chain or residue number")
    if not residue.name.strip() or residue.name in {".", "?"}:
        raise ValueError("missing residue name")
    return chain.name, residue.seqid.num, residue.seqid.icode.strip(), residue.name


def _heavy_atoms(structure: gemmi.Structure) -> dict[SiteKey, gemmi.Atom]:
    atoms = {}
    positions = set()
    for chain in structure[0]:
        for residue in chain:
            for atom in residue:
                if atom.altloc != "\0":
                    raise ValueError(f"alternate conformer at {chain.name}/{residue.seqid}/{atom.name}")
                if atom.occ != 1.0:
                    raise ValueError(f"non-unit occupancy at {chain.name}/{residue.seqid}/{atom.name}")
            heavy = [atom for atom in residue if atom.element.name not in {"H", "D"}]
            if not heavy:
                continue
            reskey = _residue_key(chain, residue)
            if reskey[:3] in positions:
                raise ValueError(f"duplicate residue position: {reskey[:3]}")
            positions.add(reskey[:3])
            for atom in heavy:
                key = (*reskey, atom.name)
                if not atom.name.strip() or atom.name in {".", "?"} or key in atoms:
                    raise ValueError(f"missing or duplicate heavy atom ID: {key}")
                if atom.element.name not in {"C", "N", "O", "P", "S"}:
                    raise ValueError(f"unsupported heavy element {atom.element.name} at {key}")
                if not all(map(math.isfinite, (atom.pos.x, atom.pos.y, atom.pos.z))):
                    raise ValueError(f"nonfinite coordinates at {key}")
                atoms[key] = atom
    if not atoms:
        raise ValueError("no heavy sites")
    return atoms


def _sites(atoms: dict[SiteKey, gemmi.Atom]) -> Sites:
    keys = tuple(sorted(atoms))
    ordered = [atoms[key] for key in keys]
    xyz = np.array([(a.pos.x, a.pos.y, a.pos.z) for a in ordered], dtype=np.float64)
    return Sites(keys, xyz, tuple(a.element.name for a in ordered), tuple(a.element.vdw_r for a in ordered))


def load_sites(path: str | Path) -> Sites:
    """Load canonical heavy-site IDs, Cartesian Å coordinates, and elemental Å radii."""
    return _sites(_heavy_atoms(_read(path)))


def _neighbors(chain):
    subchains = defaultdict(list)
    for residue in chain:
        subchains[residue.subchain].append(residue)
    for residues in subchains.values():
        labels = [res.label_seq for res in residues]
        if all(n is not None for n in labels):
            if any(n <= 0 for n in labels) or len(set(labels)) != len(labels):
                raise ValueError("invalid polymer sequence labels")
            for left, right in pairwise(sorted(residues, key=lambda r: r.label_seq)):
                yield left, right, right.label_seq == left.label_seq + 1
        elif any(n is not None for n in labels):
            raise ValueError("partially labeled polymer sequence")
        else:
            # Without label_seq_id, author gaps and insertions cannot establish connectivity.
            for left, right in pairwise(sorted(residues, key=lambda r: (r.seqid.num, r.seqid.icode))):
                if left.seqid.icode.strip() or right.seqid.icode.strip() or right.seqid.num != left.seqid.num + 1:
                    raise ValueError("sequence labels required for ambiguous author numbering")
                yield left, right, True


def _polymer_links(structure: gemmi.Structure, library: gemmi.MonLib, indices: dict[SiteKey, int]):
    group = gemmi.ChemComp.Group
    peptide = {group.Peptide, group.PPeptide, group.MPeptide}
    nucleic = {group.Rna, group.DnaRna, group.Dna}
    required, gaps = set(), set()
    for chain in structure[0]:
        for left, right, adjacent in _neighbors(chain):
            a, b = _residue_key(chain, left), _residue_key(chain, right)
            ga, gb = library.monomers[left.name].group, library.monomers[right.name].group
            if ga in peptide and gb in peptide:
                ends = "C", "N"
            elif ga in nucleic and gb in nucleic:
                ends = "O3'", "P"
            else:
                continue
            ka, kb = (*a, ends[0]), (*b, ends[1])
            if ka in indices and kb in indices:
                (required if adjacent else gaps).add(tuple(sorted((indices[ka], indices[kb]))))
    return required, gaps


def _restraints(rules, arity: int, serial_to_index: dict[int, int]):
    rows = {}
    for rule in rules:
        ids = tuple(serial_to_index.get(atom.serial, -1) for atom in rule.atoms)
        if len(ids) != arity or len(set(ids)) != arity or -1 in ids:
            raise ValueError(f"invalid topology atom indices: {ids}")
        ids = min(ids, ids[::-1])
        ideal, esd = float(rule.restr.value), float(rule.restr.esd)
        if not all(math.isfinite(x) and x > 0 for x in (ideal, esd)):
            raise ValueError(f"invalid ideal or ESD in topology restraint at {ids}")
        if ids in rows:
            raise ValueError(f"duplicate topology restraint at {ids}")
        rows[ids] = (*ids, ideal, esd)
    return tuple(rows[ids] for ids in sorted(rows))


def freeze_mapping(path: str | Path, monlib_dir: str | Path) -> FrozenMapping:
    """Use the anchor only to instantiate library restraints, then discard its coordinates."""
    structure = _read(path)
    sites = _sites(_heavy_atoms(structure))
    structure.remove_hydrogens()
    structure.remove_empty_chains()
    atoms = _heavy_atoms(structure)
    names = sorted({key[3] for key in atoms})
    library = gemmi.MonLib()
    directory = Path(monlib_dir).resolve()
    if structure.conect_map:
        raise ValueError("PDB CONECT links are unsupported by this topology mapping")
    if not directory.is_dir():
        raise ValueError(f"monomer library directory not found: {directory}")
    try:
        loaded = library.read_monomer_lib(str(directory), names)
    except (OSError, RuntimeError) as exc:
        raise ValueError(f"cannot read monomer library {directory}: {exc}") from exc
    if not loaded or any(name not in library.monomers for name in names):
        raise ValueError(f"missing or unrecognized monomer in {names} from {directory}")
    for connection in structure.connections:
        if connection.link_id and connection.link_id not in library.links:
            raise ValueError(f"unknown explicit topology link: {connection.link_id!r}")
    for key in sites.keys:
        atom = atoms[key]
        definition = library.monomers[key[3]].find_atom(key[4])
        if definition is None or definition.el != atom.element:
            raise ValueError(f"unrecognized monomer atom or element at {key}")

    indices = {key: i for i, key in enumerate(sites.keys)}
    expected, gaps = _polymer_links(structure, library, indices)
    structure.setup_entities()
    warnings = []
    topology = gemmi.prepare_topology(structure, library, warnings=warnings.append, ignore_unknown_links=False)
    if warnings:
        raise ValueError(f"Gemmi topology warnings: {warnings[:3]}")
    for link in topology.extras:
        if not link.link_id or link.link_id not in library.links:
            raise ValueError(f"unknown explicit topology link: {link.link_id!r}")
        if not link.link_rules:
            raise ValueError(f"empty explicit topology link: {link.link_id!r}")
    # Gemmi renumbers serials during preparation; derive the translation afterwards.
    prepared = _heavy_atoms(structure)
    if prepared.keys() != indices.keys():
        raise ValueError("topology preparation changed heavy site IDs")
    serial_to_index = {atom.serial: indices[key] for key, atom in prepared.items()}
    if len(serial_to_index) != len(indices):
        raise ValueError("duplicate prepared atom serials")
    bonds = _restraints(topology.bonds, 2, serial_to_index)
    angles = _restraints(topology.angles, 3, serial_to_index)
    bond_ids = {row[:2] for row in bonds}
    if gaps & bond_ids:
        raise ValueError("native polymer bond across a labeled sequence gap")
    if expected - bond_ids:
        pair = min(expected - bond_ids)
        raise ValueError(f"missing expected consecutive polymer bond: {tuple(sites.keys[i] for i in pair)}")
    bonded = {i for a, b, _, _ in bonds for i in (a, b)}
    angled = {i for a, b, c, _, _ in angles for i in (a, b, c)}
    residues = {key[:4] for key in sites.keys}
    if len(bonded) != len(sites.keys) or not angles or {sites.keys[i][:4] for i in angled} != residues:
        raise ValueError("empty or incomplete heavy-site bond/angle coverage")
    coverage = Coverage(len(sites.keys), len(residues), len(bonded), len(angled), len(bonds), len(angles), len(expected))
    payload = ["geometry-map-v1", GEMMI_VERSION, sites.keys, sites.elements, sites.radii, bonds, angles]
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return FrozenMapping(sites.keys, sites.elements, sites.radii, bonds, angles, digest, coverage)
