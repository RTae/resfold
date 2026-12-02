"""Small synthetic structures for tests/accuracy/test_score_interfaces_ligands.py, written into a test's tmp_path.

Nothing here comes from a real structure. A reference copies the shape of an RCSB assembly file: its ``label_asym_id``
and ``auth_asym_id`` differ, a generated copy is named ``A-2``, a ligand's rows carry the protein's auth chain, and the
ligand has hydrogen atoms. A prediction copies the shape of AF3's model file: the fold-input chain IDs in both ID
columns, heavy atoms only, and no auth atom or residue names. A prediction moves the reference by a rotation of 90
degrees about z and a whole-number shift, so the coordinates stay exact at 3 decimals and a perfect prediction scores
exactly.

Targets:

- ``HOMO``, a protein-complex: two copies of one 24-residue helix, side by side and offset along the axis, so the
  dimer has no 2-fold symmetry and a swap of its chains changes DockQ;
- ``PDNA``, a protein-nucleic-acid target: one helix and two DNA strands (reference label ``C``, auth ``T``), so it
  has two protein-nucleic-acid interfaces and one nucleic-acid pair;
- ``LIGS``, a protein-ligand target: one helix with two copies of benzene (``BNZ``, symmetric), at two sites;
- ``LIGA``, a protein-ligand target: one helix with one copy of ethanolamine (``ETA``, asymmetric);
- ``LIGD``, a protein-ligand target: the dimer of ``HOMO`` with one copy of ethanolamine beside the second chain,
  ``A-2``, only, so the pocket's primary chain is ``A-2``, not the first chain of the reference.
"""

import csv
import json
import math
from pathlib import Path

import numpy as np

SEQUENCE = "MKTAYIAKQRQISFVKSHFSRQLE"
DNA = "ACGTACGTAC"
BNZ_RING = 1.39
ROTATION = np.array([[0.0, -1.0, 0.0], [1.0, 0.0, 0.0], [0.0, 0.0, 1.0]])   # 90 degrees about z
SHIFT = np.array([10.0, -20.0, 5.0])
THREE = {"A": "ALA", "C": "CYS", "D": "ASP", "E": "GLU", "F": "PHE", "G": "GLY", "H": "HIS", "I": "ILE", "K": "LYS",
         "L": "LEU", "M": "MET", "N": "ASN", "P": "PRO", "Q": "GLN", "R": "ARG", "S": "SER", "T": "THR", "V": "VAL",
         "W": "TRP", "Y": "TYR"}
REF_COLUMNS = ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
               "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
               "B_iso_or_equiv", "auth_seq_id", "auth_comp_id", "auth_asym_id", "auth_atom_id",
               "pdbx_PDB_model_num")
PRED_COLUMNS = ("group_PDB", "id", "type_symbol", "label_atom_id", "label_alt_id", "label_comp_id", "label_asym_id",
                "label_entity_id", "label_seq_id", "pdbx_PDB_ins_code", "Cartn_x", "Cartn_y", "Cartn_z", "occupancy",
                "B_iso_or_equiv", "auth_seq_id", "auth_asym_id", "pdbx_PDB_model_num")


def r3(xyz):
    return np.round(np.asarray(xyz, dtype=float), 3)


def helix(offset=(0.0, 0.0, 0.0), n=len(SEQUENCE)):
    """``[(residue name, {atom: xyz})]`` of an ideal-looking helix along z."""
    out = []
    for i in range(n):
        a = math.radians(100.0 * i)
        def at(radius, turn, dz):
            return r3(np.array([radius * math.cos(a + turn), radius * math.sin(a + turn), 1.5 * i + dz])
                      + np.array(offset))
        atoms = {"N": at(1.6, -0.6, -0.5), "CA": at(2.3, 0.0, 0.0), "C": at(1.7, 0.6, 0.6), "O": at(1.4, 0.9, 1.4),
                 "CB": at(3.6, 0.1, 0.3)}
        out.append((THREE[SEQUENCE[i]], atoms))
    return out


def strand(offset, sequence=DNA):
    """``[(residue name, {atom: xyz})]`` of a straight DNA strand along z."""
    out = []
    for i, base in enumerate(sequence):
        def at(x, y, dz):
            return r3(np.array([x, y, 3.4 * i + dz]) + np.array(offset))
        atoms = {"P": at(0.0, 0.0, 0.0), "C4'": at(0.9, 0.9, 0.6), "C3'": at(1.3, 0.2, 1.4),
                 "C1'": at(2.2, 1.4, 0.9), "N1": at(3.0, 2.1, 1.0)}
        out.append(("D" + base, atoms))
    return out


def benzene(centre, names=("C1", "C2", "C3", "C4", "C5", "C6")):
    out = {}
    for k, name in enumerate(names):
        a = math.radians(60.0 * k)
        out[name] = r3(np.array(centre) + BNZ_RING * np.array([math.cos(a), math.sin(a), 0.0]))
    return out


def benzene_h(centre):
    return {f"H{k + 1}": r3(np.array(centre) + 2.47 * np.array([math.cos(math.radians(60.0 * k)),
                                                               math.sin(math.radians(60.0 * k)), 0.0]))
            for k in range(6)}


def ethanolamine(start):
    """N1-C1-C2-O1, a zigzag in the xz plane."""
    s = np.array(start)
    return {"N1": r3(s), "C1": r3(s + [1.2, 0.0, 0.85]), "C2": r3(s + [2.45, 0.0, 0.0]),
            "O1": r3(s + [3.65, 0.0, 0.8])}


CCD = {
    "BNZ": {"_chem_comp.id": ["BNZ"],
            "_chem_comp_atom.atom_id": ["C1", "C2", "C3", "C4", "C5", "C6", "H1", "H2", "H3", "H4", "H5", "H6"],
            "_chem_comp_atom.type_symbol": ["C"] * 6 + ["H"] * 6,
            "_chem_comp_atom.charge": ["0"] * 12,
            "_chem_comp_bond.atom_id_1": ["C1", "C2", "C3", "C4", "C5", "C6", "C1", "C2", "C3", "C4", "C5", "C6"],
            "_chem_comp_bond.atom_id_2": ["C2", "C3", "C4", "C5", "C6", "C1", "H1", "H2", "H3", "H4", "H5", "H6"],
            "_chem_comp_bond.value_order": ["DOUB", "SING", "DOUB", "SING", "DOUB", "SING"] + ["SING"] * 6,
            "_chem_comp_bond.pdbx_aromatic_flag": ["Y"] * 6 + ["N"] * 6},
    "ETA": {"_chem_comp.id": ["ETA"],
            "_chem_comp_atom.atom_id": ["N1", "C1", "C2", "O1"],
            "_chem_comp_atom.type_symbol": ["N", "C", "C", "O"],
            "_chem_comp_atom.charge": ["0"] * 4,
            "_chem_comp_bond.atom_id_1": ["N1", "C1", "C2"],
            "_chem_comp_bond.atom_id_2": ["C1", "C2", "O1"],
            "_chem_comp_bond.value_order": ["SING"] * 3,
            "_chem_comp_bond.pdbx_aromatic_flag": ["N"] * 3},
}
BNZ_SITES = ((7.5, 0.0, 9.0), (-7.5, 0.0, 24.0))
ETA_SITE = (6.5, 0.0, 15.0)
DOMAIN_RADIUS = 12.0                 # a residue this far from every ETA atom moves in the ``domain_moved`` case
DOMAIN_SHIFT = np.array([3.0, 0.0, 0.0])


def cif(path, rows, columns):
    """An mmCIF file with one ``_atom_site`` loop. ``rows`` hold the columns other than ``id``."""
    lines = ["data_test", "#", "loop_"] + [f"_atom_site.{c}" for c in columns]
    for n, row in enumerate(rows, 1):
        cells = []
        for c in columns:
            value = n if c == "id" else row.get(c, "?")
            if isinstance(value, float):
                value = f"{value:.3f}"
            value = str(value)
            cells.append(f'"{value}"' if "'" in value else value)
        lines.append(" ".join(cells))
    lines.append("#")
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text("\n".join(lines) + "\n")


def element(name):
    return name[0]


def polymer_rows(residues, label, auth, entity, move=None, group="ATOM"):
    rows = []
    for seq, (comp, atoms) in enumerate(residues, 1):
        for name, xyz in atoms.items():
            x, y, z = move(xyz) if move else xyz
            rows.append(dict(group_PDB=group, type_symbol=element(name), label_atom_id=name, label_alt_id=".",
                             label_comp_id=comp, label_asym_id=label, label_entity_id=entity, label_seq_id=seq,
                             pdbx_PDB_ins_code="?", Cartn_x=float(x), Cartn_y=float(y), Cartn_z=float(z),
                             occupancy=1.0, B_iso_or_equiv=30.0, auth_seq_id=seq + 100, auth_comp_id=comp,
                             auth_asym_id=auth, auth_atom_id=name, pdbx_PDB_model_num=1))
    return rows


def ligand_rows(comp, atoms, label, auth, entity, seq, move=None):
    rows = []
    for name, xyz in atoms.items():
        x, y, z = move(xyz) if move else xyz
        rows.append(dict(group_PDB="HETATM", type_symbol=element(name), label_atom_id=name, label_alt_id=".",
                         label_comp_id=comp, label_asym_id=label, label_entity_id=entity, label_seq_id=".",
                         pdbx_PDB_ins_code="?", Cartn_x=float(x), Cartn_y=float(y), Cartn_z=float(z), occupancy=1.0,
                         B_iso_or_equiv=30.0, auth_seq_id=seq, auth_comp_id=comp, auth_asym_id=auth,
                         auth_atom_id=name, pdbx_PDB_model_num=1))
    return rows


def moved(xyz):
    """The prediction's frame: exact at 3 decimals."""
    return np.round(np.asarray(xyz) @ ROTATION.T + SHIFT, 3)


def entry(kind, entity, label):
    return {"entity_id": entity, "kind": kind, "label_asym_id": label.split("-")[0], "operators": ["1"],
            "assembly_label_asym_id": label}


HOMO_B = (8.0, 0.0, 6.0)   # the second copy: beside the first and 6 angstrom up the axis
PDNA_C, PDNA_D = (6.0, -1.0, 2.0), (4.0, 4.0, 2.0)
LIGD_SITE = tuple(np.add(HOMO_B, ETA_SITE))   # beside A-2, on its side away from A


def chain_maps():
    return {
        "HOMO": {"A": entry("protein", "1", "A"), "B": entry("protein", "1", "A-2")},
        "PDNA": {"A": entry("protein", "1", "A"), "B": entry("dna", "2", "C"), "C": entry("dna", "3", "D")},
        "LIGS": {"A": entry("protein", "1", "A"), "B": entry("ligand", "2", "B"), "C": entry("ligand", "2", "C")},
        "LIGA": {"A": entry("protein", "1", "A"), "B": entry("ligand", "2", "B")},
        "LIGD": {"A": entry("protein", "1", "A"), "B": entry("protein", "1", "A-2"),
                 "C": entry("ligand", "2", "B-2")},
    }


def references(folder):
    """The four reference files; returns ``{target: path}``."""
    folder = Path(folder)
    out = {}
    out["HOMO"] = folder / "homo-assembly1.cif"
    cif(out["HOMO"], polymer_rows(helix(), "A", "A", "1") + polymer_rows(helix(HOMO_B), "A-2", "A-2", "1"),
        REF_COLUMNS)
    out["PDNA"] = folder / "pdna-assembly1.cif"
    cif(out["PDNA"], polymer_rows(helix(), "A", "A", "1") + polymer_rows(strand(PDNA_C), "C", "T", "2")
        + polymer_rows(strand(PDNA_D, "GTACGTACGT"), "D", "U", "3"), REF_COLUMNS)
    out["LIGS"] = folder / "ligs-assembly1.cif"
    rows = polymer_rows(helix(), "A", "A", "1")
    for label, site, seq in (("B", BNZ_SITES[0], 301), ("C", BNZ_SITES[1], 302)):
        rows += ligand_rows("BNZ", {**benzene(site), **benzene_h(site)}, label, "A", "2", seq)
    cif(out["LIGS"], rows, REF_COLUMNS)
    out["LIGA"] = folder / "liga-assembly1.cif"
    cif(out["LIGA"], polymer_rows(helix(), "A", "A", "1") + ligand_rows("ETA", ethanolamine(ETA_SITE), "B", "A",
                                                                        "2", 301), REF_COLUMNS)
    out["LIGD"] = folder / "ligd-assembly1.cif"
    cif(out["LIGD"], polymer_rows(helix(), "A", "A", "1") + polymer_rows(helix(HOMO_B), "A-2", "A-2", "1")
        + ligand_rows("ETA", ethanolamine(LIGD_SITE), "B-2", "A-2", "2", 301), REF_COLUMNS)
    return out


def domain_moved(residues):
    """The residues of ``residues`` with every atom farther than ``DOMAIN_RADIUS`` from the ETA copy of LIGA, shifted
    by ``DOMAIN_SHIFT``: the pocket stays, and the rest of the protein moves."""
    ligand = np.array(list(ethanolamine(ETA_SITE).values()))
    out = []
    for comp, atoms in residues:
        far = all(np.linalg.norm(ligand - xyz, axis=1).min() > DOMAIN_RADIUS for xyz in atoms.values())
        out.append((comp, {n: r3(xyz + DOMAIN_SHIFT) for n, xyz in atoms.items()} if far else atoms))
    return out


def prediction(path, target, case="perfect"):
    """One predicted model of ``target``. Cases: ``perfect``; ``swapped`` (HOMO: the two chains trade places;
    LIGS: the two benzene copies trade places); ``shifted`` (LIGA: the ligand 3 angstrom along x); ``renamed`` (LIGS:
    each benzene's atom names turn by one place); ``missing`` (no ligand); ``domain_moved`` (LIGA: the residues far
    from the pocket shift by ``DOMAIN_SHIFT``); ``trimmed`` (LIGA: the first 2 residues are left out and the rest
    number from 1). LIGD's ``swapped`` case trades its two protein chains, and the ligand stays beside the chain
    that holds the second copy's coordinates."""
    rows = []
    if target == "HOMO":
        first, second = (helix(HOMO_B), helix()) if case == "swapped" else (helix(), helix(HOMO_B))
        rows = polymer_rows(first, "A", "A", "1", moved) + polymer_rows(second, "B", "B", "1", moved)
    elif target == "PDNA":
        rows = (polymer_rows(helix(), "A", "A", "1", moved) + polymer_rows(strand(PDNA_C), "B", "B", "2", moved)
                + polymer_rows(strand(PDNA_D, "GTACGTACGT"), "C", "C", "3", moved))
    elif target == "LIGS":
        rows = polymer_rows(helix(), "A", "A", "1", moved)
        sites = BNZ_SITES[::-1] if case == "swapped" else BNZ_SITES
        names = ("C2", "C3", "C4", "C5", "C6", "C1") if case == "renamed" else ("C1", "C2", "C3", "C4", "C5", "C6")
        if case != "missing":
            for label, site, seq in (("B", sites[0], 1), ("C", sites[1], 1)):
                rows += ligand_rows("BNZ", benzene(site, names), label, label, "2", seq, moved)
    elif target == "LIGA":
        protein = helix()
        if case == "domain_moved":
            protein = domain_moved(protein)
        elif case == "trimmed":
            protein = protein[2:]
        rows = polymer_rows(protein, "A", "A", "1", moved)
        site = np.array(ETA_SITE) + ([3.0, 0.0, 0.0] if case == "shifted" else 0.0)
        if case != "missing":
            rows += ligand_rows("ETA", ethanolamine(site), "B", "B", "2", 1, moved)
    elif target == "LIGD":
        first, second = (helix(HOMO_B), helix()) if case == "swapped" else (helix(), helix(HOMO_B))
        rows = (polymer_rows(first, "A", "A", "1", moved) + polymer_rows(second, "B", "B", "1", moved)
                + ligand_rows("ETA", ethanolamine(LIGD_SITE), "C", "C", "2", 1, moved))
    for r in rows:
        r.pop("auth_comp_id", None)
        r.pop("auth_atom_id", None)
        r["auth_seq_id"] = r["label_seq_id"] if r["label_seq_id"] != "." else 1
    cif(path, rows, PRED_COLUMNS)


CATEGORY = {"HOMO": "protein-complex", "PDNA": "protein-nucleic-acid", "LIGS": "protein-ligand",
            "LIGA": "protein-ligand", "LIGD": "protein-ligand"}
LIGAND = {"LIGS": "BNZ", "LIGA": "ETA", "LIGD": "ETA"}


def layout(tmp, cases, seeds=(1,)):
    """A run folder of score_structures.py with one predicted model per seed. ``cases`` maps ``(target, program
    folder)`` to the case of ``prediction``. Returns the scorer's arguments without ``--csv``."""
    tmp = Path(tmp)
    refs = references(tmp / "structures")
    root = tmp / "run"
    for (target, folder), case in cases.items():
        name = target.lower()
        run = root / folder / target / name
        lines = ["seed,sample,ranking_score"]
        for seed in seeds:
            lines.append(f"{seed},0,0.9")
            prediction(run / f"seed-{seed}_sample-0" / f"{name}_seed-{seed}_sample-0_model.cif", target, case)
        (run / f"{name}_ranking_scores.csv").write_text("\n".join(lines) + "\n")
        (root / folder / target / "job.txt").write_text("slurm_job=900001\n")
    targets = sorted({t for t, _ in cases})
    (tmp / "targets.tsv").write_text("".join(f"{t} /x/{t.lower()}.json {refs[t]}\n" for t in targets))
    with open(tmp / "bench_targets.csv", "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=["pdb_id", "category", "stratum", "posebusters_ligand"])
        writer.writeheader()
        for t in sorted(CATEGORY):
            writer.writerow(dict(pdb_id=t, category=CATEGORY[t], stratum="500-1500", posebusters_ligand=LIGAND.get(t, "")))
    (tmp / "chain_maps.json").write_text(json.dumps(chain_maps(), indent=1))
    (tmp / "ccd.json").write_text(json.dumps({"source_sha256": "f" * 64, "components": CCD}))
    return ["--root", str(root), "--targets", str(tmp / "targets.tsv"), "--bench-targets", str(tmp / "bench_targets.csv"),
            "--chain-maps", str(tmp / "chain_maps.json"), "--ccd", str(tmp / "ccd.json")]
