"""Fixed heavy-site geometry for benchmark comparisons, not model inference."""

from __future__ import annotations

import hashlib
import json
import math
import re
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
    repaired_polymer_links: int = 0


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
    repaired_polymer_links: tuple[tuple[SiteKey, SiteKey, str], ...] = ()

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


_CIF_TOKEN = re.compile(r"""'(?:[^']|'(?=\S))*'|"(?:[^"]|"(?=\S))*"|\S+""")


def _polymer_links_with_meta(structure: gemmi.Structure, library: gemmi.MonLib, indices: dict[SiteKey, int]):
    group = gemmi.ChemComp.Group
    peptide = {group.Peptide, group.PPeptide, group.MPeptide}
    nucleic = {group.Rna, group.DnaRna, group.Dna}
    required, gaps = set(), set()
    link_meta: dict[tuple[int, int], tuple[tuple[str, int, str, str], tuple[str, int, str, str], str]] = {}
    for chain in structure[0]:
        for left, right, adjacent in _neighbors(chain):
            a, b = _residue_key(chain, left), _residue_key(chain, right)
            ga, gb = library.monomers[left.name].group, library.monomers[right.name].group
            if ga in peptide and gb in peptide:
                ends = "C", "N"
                if gb == group.PPeptide:
                    link_id = "PTRANS"
                elif gb == group.MPeptide:
                    link_id = "NMTRANS"
                else:
                    link_id = "TRANS"
            elif ga in nucleic and gb in nucleic:
                ends = "O3'", "P"
                link_id = "p"
            else:
                continue
            ka, kb = (*a, ends[0]), (*b, ends[1])
            if ka in indices and kb in indices:
                pair = tuple(sorted((indices[ka], indices[kb])))
                if adjacent:
                    required.add(pair)
                    link_meta[pair] = (a, b, link_id)
                else:
                    gaps.add(pair)
    return required, gaps, link_meta


def _polymer_links(structure: gemmi.Structure, library: gemmi.MonLib, indices: dict[SiteKey, int]):
    required, gaps, _ = _polymer_links_with_meta(structure, library, indices)
    return required, gaps


def _parse_monlib_link_restraints(
    links_cif: Path,
    link_id: str,
) -> tuple[
    list[tuple[int, str, int, str, float, float]],
    list[tuple[int, str, int, str, int, str, float, float]],
]:
    """Parse ``_chem_link_bond`` and ``_chem_link_angle`` rows for ``data_link_<link_id>``."""
    lines = links_cif.read_text(encoding="utf-8").splitlines()
    block_header = f"data_link_{link_id}"
    start = None
    for idx, raw in enumerate(lines):
        if raw.strip() == block_header:
            start = idx + 1
            break
    if start is None:
        raise ValueError(f"missing {block_header} in {links_cif}")

    end = len(lines)
    for idx in range(start, len(lines)):
        if lines[idx].startswith("data_"):
            end = idx
            break

    block_lines = lines[start:end]

    def _read_loop(prefix: str) -> tuple[list[str], list[list[str]]]:
        i = 0
        while i < len(block_lines):
            if block_lines[i].strip() == "loop_" and i + 1 < len(block_lines) and block_lines[i + 1].strip().startswith(prefix):
                i += 1
                cols: list[str] = []
                while i < len(block_lines) and block_lines[i].strip().startswith(prefix):
                    cols.append(block_lines[i].strip().split()[0][len(prefix) :])
                    i += 1
                rows: list[list[str]] = []
                buf: list[str] = []
                while i < len(block_lines):
                    stripped = block_lines[i].strip()
                    if not stripped or stripped.startswith("#"):
                        i += 1
                        continue
                    if stripped.startswith(("_", "loop_", "data_")):
                        break
                    for tok in _CIF_TOKEN.findall(stripped):
                        if len(tok) >= 2 and tok[0] == tok[-1] and tok[0] in "'\"":
                            tok = tok[1:-1]
                        buf.append(tok)
                        if len(buf) == len(cols):
                            rows.append(buf)
                            buf = []
                    i += 1
                return cols, rows
            i += 1
        return [], []

    bond_cols, bond_rows = _read_loop("_chem_link_bond.")
    angle_cols, angle_rows = _read_loop("_chem_link_angle.")
    if not bond_cols or not bond_rows:
        raise ValueError(f"{block_header} in {links_cif} has no _chem_link_bond loop")

    bcol = {name: i for i, name in enumerate(bond_cols)}
    bonds_out: list[tuple[int, str, int, str, float, float]] = []
    for row in bond_rows:
        if row[bcol["link_id"]] != link_id:
            continue
        c1, a1 = int(row[bcol["atom_1_comp_id"]]), row[bcol["atom_id_1"]]
        c2, a2 = int(row[bcol["atom_2_comp_id"]]), row[bcol["atom_id_2"]]
        val, esd = float(row[bcol["value_dist"]]), float(row[bcol["value_dist_esd"]])
        if not (math.isfinite(val) and val > 0 and math.isfinite(esd) and esd > 0):
            raise ValueError(f"invalid bond restraint in {block_header}: {row}")
        bonds_out.append((c1, a1, c2, a2, val, esd))
    if not bonds_out:
        raise ValueError(f"{block_header} in {links_cif} yielded no bond rows")

    angles_out: list[tuple[int, str, int, str, int, str, float, float]] = []
    if angle_cols and angle_rows:
        acol = {name: i for i, name in enumerate(angle_cols)}
        for row in angle_rows:
            if row[acol["link_id"]] != link_id:
                continue
            c1, a1 = int(row[acol["atom_1_comp_id"]]), row[acol["atom_id_1"]]
            c2, a2 = int(row[acol["atom_2_comp_id"]]), row[acol["atom_id_2"]]
            c3, a3 = int(row[acol["atom_3_comp_id"]]), row[acol["atom_id_3"]]
            val, esd = float(row[acol["value_angle"]]), float(row[acol["value_angle_esd"]])
            if not (math.isfinite(val) and 0 < val <= 180 and math.isfinite(esd) and esd > 0):
                raise ValueError(f"invalid angle restraint in {block_header}: {row}")
            angles_out.append((c1, a1, c2, a2, c3, a3, val, esd))

    return bonds_out, angles_out


def _repair_broken_polymer_links(
    *,
    missing: set[tuple[int, int]],
    link_meta: dict[tuple[int, int], tuple[tuple[str, int, str, str], tuple[str, int, str, str], str]],
    indices: dict[SiteKey, int],
    keys: tuple[SiteKey, ...],
    bonds: tuple[Bond, ...],
    angles: tuple[Angle, ...],
    links_cif: Path,
) -> tuple[tuple[Bond, ...], tuple[Angle, ...], tuple[tuple[SiteKey, SiteKey, str], ...]]:
    """Instantiate exact CCP4 link bonds and angles for stretched consecutive polymer links."""
    if not links_cif.is_file():
        raise ValueError(f"cannot repair broken polymer links without {links_cif}")

    bond_rows: dict[tuple[int, int], Bond] = {(a, b): (a, b, ideal, esd) for a, b, ideal, esd in bonds}
    angle_rows: dict[tuple[int, int, int], Angle] = {(a, b, c): (a, b, c, ideal, esd) for a, b, c, ideal, esd in angles}
    link_cache: dict[
        str,
        tuple[
            list[tuple[int, str, int, str, float, float]],
            list[tuple[int, str, int, str, int, str, float, float]],
        ],
    ] = {}
    repaired: list[tuple[SiteKey, SiteKey, str]] = []

    for pair in sorted(missing):
        if pair not in link_meta:
            raise ValueError(f"missing link metadata for consecutive polymer bond: {tuple(keys[i] for i in pair)}")
        left_res, right_res, link_id = link_meta[pair]
        if link_id not in link_cache:
            link_cache[link_id] = _parse_monlib_link_restraints(links_cif, link_id)
        link_bonds, link_angles = link_cache[link_id]
        res_by_comp = {1: left_res, 2: right_res}

        for c1, a1, c2, a2, ideal, esd in link_bonds:
            k1 = (*res_by_comp[c1], a1)
            k2 = (*res_by_comp[c2], a2)
            if k1 not in indices or k2 not in indices:
                continue
            i1, i2 = indices[k1], indices[k2]
            if i1 == i2:
                continue
            bkey = min((i1, i2), (i2, i1))
            if bkey not in bond_rows:
                bond_rows[bkey] = (*bkey, ideal, esd)

        if pair not in bond_rows:
            raise ValueError(
                f"link {link_id!r} did not supply expected consecutive polymer bond: {tuple(keys[i] for i in pair)}"
            )

        for c1, a1, c2, a2, c3, a3, ideal, esd in link_angles:
            k1 = (*res_by_comp[c1], a1)
            k2 = (*res_by_comp[c2], a2)
            k3 = (*res_by_comp[c3], a3)
            if k1 not in indices or k2 not in indices or k3 not in indices:
                continue
            i1, i2, i3 = indices[k1], indices[k2], indices[k3]
            if len({i1, i2, i3}) != 3:
                continue
            akey = min((i1, i2, i3), (i3, i2, i1))
            if akey not in angle_rows:
                angle_rows[akey] = (*akey, ideal, esd)

        repaired.append((keys[pair[0]], keys[pair[1]], link_id))

    return (
        tuple(bond_rows[k] for k in sorted(bond_rows)),
        tuple(angle_rows[k] for k in sorted(angle_rows)),
        tuple(repaired),
    )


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


def freeze_mapping(
    path: str | Path,
    monlib_dir: str | Path,
    *,
    allow_broken_polymer_links: bool = False,
) -> FrozenMapping:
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
    expected, gaps, link_meta = _polymer_links_with_meta(structure, library, indices)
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
    repaired_links: tuple[tuple[SiteKey, SiteKey, str], ...] = ()
    missing = expected - bond_ids
    if missing:
        if not allow_broken_polymer_links:
            pair = min(missing)
            raise ValueError(f"missing expected consecutive polymer bond: {tuple(sites.keys[i] for i in pair)}")
        bonds, angles, repaired_links = _repair_broken_polymer_links(
            missing=missing,
            link_meta=link_meta,
            indices=indices,
            keys=sites.keys,
            bonds=bonds,
            angles=angles,
            links_cif=directory / "links_and_mods.cif",
        )
    bonded = {i for a, b, _, _ in bonds for i in (a, b)}
    angled = {i for a, b, c, _, _ in angles for i in (a, b, c)}
    residues = {key[:4] for key in sites.keys}
    if len(bonded) != len(sites.keys) or not angles or {sites.keys[i][:4] for i in angled} != residues:
        raise ValueError("empty or incomplete heavy-site bond/angle coverage")
    coverage = Coverage(
        len(sites.keys),
        len(residues),
        len(bonded),
        len(angled),
        len(bonds),
        len(angles),
        len(expected),
        len(repaired_links),
    )
    payload = ["geometry-map-v1", GEMMI_VERSION, sites.keys, sites.elements, sites.radii, bonds, angles]
    if repaired_links:
        payload.append(repaired_links)
    digest = hashlib.sha256(json.dumps(payload, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    return FrozenMapping(sites.keys, sites.elements, sites.radii, bonds, angles, digest, coverage, repaired_polymer_links=repaired_links)
