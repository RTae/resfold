"""Tests for mmCIF atom_site validation and occupancy fallback in geometry_mapping."""

from __future__ import annotations

from pathlib import Path

import pytest

from benchmarks.accuracy import geometry_mapping


class _FakeBlock:
    def __init__(self, columns: dict[str, list[str]]) -> None:
        self._columns = columns

    def find_values(self, tag: str) -> list[str]:
        return list(self._columns.get(tag, []))

    def find(self, prefix: str, fields: list[str]) -> list[tuple[str, ...]]:
        keys = [f"{prefix}{field}" for field in fields]
        if any(key not in self._columns for key in keys):
            return []
        return list(zip(*(self._columns[key] for key in keys), strict=True))


class _FakeCif:
    @staticmethod
    def is_null(value: str) -> bool:
        return value in {".", "?"}

    @staticmethod
    def as_number(value: str) -> float:
        return float(value)


def _base_columns() -> dict[str, list[str]]:
    return {
        "_atom_site.auth_asym_id": ["A"],
        "_atom_site.auth_seq_id": ["1"],
        "_atom_site.label_atom_id": ["CA"],
        "_atom_site.label_comp_id": ["ALA"],
        "_atom_site.type_symbol": ["C"],
        "_atom_site.Cartn_x": ["1.0"],
        "_atom_site.Cartn_y": ["2.0"],
        "_atom_site.Cartn_z": ["3.0"],
    }


def test_validate_mmcif_atom_site_occupancy_present_and_omitted() -> None:
    cols_with_occ = {**_base_columns(), "_atom_site.occupancy": ["1.0"]}
    geometry_mapping._validate_mmcif_atom_site(_FakeBlock(cols_with_occ), _FakeCif(), "with_occ.cif")

    # OpenFold3 (Biotite) mmCIF files omit _atom_site.occupancy.
    geometry_mapping._validate_mmcif_atom_site(_FakeBlock(_base_columns()), _FakeCif(), "of3.cif")


def test_validate_mmcif_atom_site_rejects_invalid_values_and_columns() -> None:
    bad_occ = {**_base_columns(), "_atom_site.occupancy": ["0.5"]}
    with pytest.raises(ValueError, match="non-unit atom_site occupancy"):
        geometry_mapping._validate_mmcif_atom_site(_FakeBlock(bad_occ), _FakeCif(), "bad_occ.cif")

    null_occ = {**_base_columns(), "_atom_site.occupancy": ["."]}
    with pytest.raises(ValueError, match="missing atom_site identity, coordinate, element, or occupancy"):
        geometry_mapping._validate_mmcif_atom_site(_FakeBlock(null_occ), _FakeCif(), "null_occ.cif")

    missing_with_occ = {**_base_columns(), "_atom_site.occupancy": ["1.0"]}
    del missing_with_occ["_atom_site.label_comp_id"]
    with pytest.raises(ValueError, match="missing required atom_site columns"):
        geometry_mapping._validate_mmcif_atom_site(_FakeBlock(missing_with_occ), _FakeCif(), "missing_occ.cif")

    missing_no_occ = _base_columns()
    del missing_no_occ["_atom_site.label_comp_id"]
    with pytest.raises(ValueError, match="missing required atom_site columns"):
        geometry_mapping._validate_mmcif_atom_site(_FakeBlock(missing_no_occ), _FakeCif(), "missing.cif")

    nonfinite = {**_base_columns(), "_atom_site.Cartn_x": ["nan"]}
    with pytest.raises(ValueError, match="nonfinite atom_site coordinates"):
        geometry_mapping._validate_mmcif_atom_site(_FakeBlock(nonfinite), _FakeCif(), "nan.cif")


@pytest.mark.skipif(geometry_mapping.gemmi is None, reason="needs gemmi 0.7.5")
def test_read_real_gemmi_accepts_openfold3_cif_without_occupancy(tmp_path: Path) -> None:
    no_occ = tmp_path / "of3_no_occ.cif"
    no_occ.write_text(
        "\n".join([
            "data_structure",
            "#",
            "loop_",
            "_atom_site.group_PDB",
            "_atom_site.type_symbol",
            "_atom_site.label_atom_id",
            "_atom_site.label_alt_id",
            "_atom_site.label_comp_id",
            "_atom_site.label_asym_id",
            "_atom_site.label_seq_id",
            "_atom_site.pdbx_PDB_ins_code",
            "_atom_site.auth_seq_id",
            "_atom_site.auth_asym_id",
            "_atom_site.Cartn_x",
            "_atom_site.Cartn_y",
            "_atom_site.Cartn_z",
            "_atom_site.pdbx_PDB_model_num",
            "_atom_site.id",
            "ATOM N N . MET A 1 . 1 A 0.0 0.0 0.0 1 1",
            "ATOM C CA . MET A 1 . 1 A 1.458 0.0 0.0 1 2",
            "#",
        ]) + "\n",
        encoding="utf-8",
    )
    structure = geometry_mapping._read(no_occ)
    atoms = [atom for chain in structure[0] for res in chain for atom in res]
    assert len(atoms) == 2 and all(atom.occ == 1.0 for atom in atoms)

    bad_occ = tmp_path / "bad_occ.cif"
    bad_occ.write_text(
        no_occ.read_text(encoding="utf-8").replace("_atom_site.id", "_atom_site.id\n_atom_site.occupancy")
        .replace(" 1 1\n", " 1 1 0.5\n")
        .replace(" 1 2\n", " 1 2 1.0\n"),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="non-unit atom_site occupancy"):
        geometry_mapping._read(bad_occ)


_SAMPLE_LINKS_CIF = """data_link_TRANS
loop_
_chem_link_bond.link_id
_chem_link_bond.atom_1_comp_id
_chem_link_bond.atom_id_1
_chem_link_bond.atom_2_comp_id
_chem_link_bond.atom_id_2
_chem_link_bond.type
_chem_link_bond.value_dist
_chem_link_bond.value_dist_esd
TRANS 1 C 2 N SINGLE 1.337 0.011

loop_
_chem_link_angle.link_id
_chem_link_angle.atom_1_comp_id
_chem_link_angle.atom_id_1
_chem_link_angle.atom_2_comp_id
_chem_link_angle.atom_id_2
_chem_link_angle.atom_3_comp_id
_chem_link_angle.atom_id_3
_chem_link_angle.value_angle
_chem_link_angle.value_angle_esd
TRANS 1 CA 1 C 2 N 115.917 1.50
TRANS 1 O 1 C 2 N 123.469 1.50
TRANS 1 C 2 N 2 CA 122.095 1.76
TRANS 1 C 2 N 2 H 119.176 1.83

data_link_PTRANS
loop_
_chem_link_bond.link_id
_chem_link_bond.atom_1_comp_id
_chem_link_bond.atom_id_1
_chem_link_bond.atom_2_comp_id
_chem_link_bond.atom_id_2
_chem_link_bond.type
_chem_link_bond.value_dist
_chem_link_bond.value_dist_esd
PTRANS 1 C 2 N SINGLE 1.352 0.010

loop_
_chem_link_angle.link_id
_chem_link_angle.atom_1_comp_id
_chem_link_angle.atom_id_1
_chem_link_angle.atom_2_comp_id
_chem_link_angle.atom_id_2
_chem_link_angle.atom_3_comp_id
_chem_link_angle.atom_id_3
_chem_link_angle.value_angle
_chem_link_angle.value_angle_esd
PTRANS 1 CA 1 C 2 N 118.415 1.50
PTRANS 1 O 1 C 2 N 121.016 1.53
PTRANS 2 CA 2 N 1 C 120.469 1.50
PTRANS 2 CD 2 N 1 C 124.005 1.50

data_link_p
loop_
_chem_link_bond.link_id
_chem_link_bond.atom_1_comp_id
_chem_link_bond.atom_id_1
_chem_link_bond.atom_2_comp_id
_chem_link_bond.atom_id_2
_chem_link_bond.type
_chem_link_bond.value_dist
_chem_link_bond.value_dist_esd
p 1 "O3'" 2 P SINGLE 1.607 0.0100

loop_
_chem_link_angle.link_id
_chem_link_angle.atom_1_comp_id
_chem_link_angle.atom_id_1
_chem_link_angle.atom_2_comp_id
_chem_link_angle.atom_id_2
_chem_link_angle.atom_3_comp_id
_chem_link_angle.atom_id_3
_chem_link_angle.value_angle
_chem_link_angle.value_angle_esd
p 1 "C3'" 1 "O3'" 2 P 121.082 1.50
p 2 OP1 2 P 1 "O3'" 109.493 1.50
p 2 OP2 2 P 1 "O3'" 109.493 1.50
p 2 "O5'" 2 P 1 "O3'" 100.661 1.50
"""


def test_parse_monlib_link_restraints_peptide_and_nucleic(tmp_path: Path) -> None:
    links_cif = tmp_path / "links_and_mods.cif"
    links_cif.write_text(_SAMPLE_LINKS_CIF, encoding="utf-8")

    t_bonds, t_angles = geometry_mapping._parse_monlib_link_restraints(links_cif, "TRANS")
    assert t_bonds == [(1, "C", 2, "N", 1.337, 0.011)]
    assert len(t_angles) == 4
    assert t_angles[0] == (1, "CA", 1, "C", 2, "N", 115.917, 1.5)

    p_bonds, p_angles = geometry_mapping._parse_monlib_link_restraints(links_cif, "p")
    assert p_bonds == [(1, "O3'", 2, "P", 1.607, 0.01)]
    assert p_angles[0] == (1, "C3'", 1, "O3'", 2, "P", 121.082, 1.5)
    assert p_angles[3] == (2, "O5'", 2, "P", 1, "O3'", 100.661, 1.5)


def test_repair_broken_polymer_links_counts_stretched_bond_as_outlier(tmp_path: Path) -> None:
    from benchmarks.accuracy import geometry_counts

    links_cif = tmp_path / "links_and_mods.cif"
    links_cif.write_text(_SAMPLE_LINKS_CIF, encoding="utf-8")

    left_res = ("A", 359, "", "PRO")
    right_res = ("A", 360, "", "GLU")
    keys = tuple(sorted([
        (*left_res, "CA"),
        (*left_res, "C"),
        (*left_res, "O"),
        (*right_res, "N"),
        (*right_res, "CA"),
        (*right_res, "C"),
    ]))
    indices = {k: i for i, k in enumerate(keys)}
    i_ca1 = indices[(*left_res, "CA")]
    i_c1 = indices[(*left_res, "C")]
    i_o1 = indices[(*left_res, "O")]
    i_n2 = indices[(*right_res, "N")]
    i_ca2 = indices[(*right_res, "CA")]
    i_c2 = indices[(*right_res, "C")]

    base_bonds = (
        (*min((i_ca1, i_c1), (i_c1, i_ca1)), 1.525, 0.021),
        (*min((i_c1, i_o1), (i_o1, i_c1)), 1.231, 0.020),
        (*min((i_n2, i_ca2), (i_ca2, i_n2)), 1.458, 0.019),
        (*min((i_ca2, i_c2), (i_c2, i_ca2)), 1.525, 0.021),
    )
    base_angles = (
        (*min((i_ca1, i_c1, i_o1), (i_o1, i_c1, i_ca1)), 120.8, 1.7),
    )
    missing_pair = min((i_c1, i_n2), (i_n2, i_c1))

    repaired_bonds, repaired_angles, repaired_links = geometry_mapping._repair_broken_polymer_links(
        missing={missing_pair},
        link_meta={missing_pair: (left_res, right_res, "TRANS")},
        indices=indices,
        keys=keys,
        bonds=base_bonds,
        angles=base_angles,
        links_cif=links_cif,
    )

    assert len(repaired_bonds) == len(base_bonds) + 1
    # 3 heavy-atom inter-residue TRANS angles added; hydrogen angle (2 H) skipped.
    assert len(repaired_angles) == len(base_angles) + 3
    assert repaired_links == ((keys[missing_pair[0]], keys[missing_pair[1]], "TRANS"),)

    # Stretch C-N to 3.5 A (ideal 1.337 +/- 0.011 -> > 5*esd): must register as a bond outlier!
    coords = {
        (*left_res, "CA"): (-1.525, 0.0, 0.0),
        (*left_res, "C"): (0.0, 0.0, 0.0),
        (*left_res, "O"): (0.615, 1.066, 0.0),
        (*right_res, "N"): (3.500, 0.0, 0.0),
        (*right_res, "CA"): (4.229, -1.263, 0.0),
        (*right_res, "C"): (5.754, -1.263, 0.0),
    }
    xyz = [coords[k] for k in keys]
    radii = [1.7] * len(keys)
    counts = geometry_counts.score_geometry(xyz, radii, repaired_bonds, repaired_angles)
    assert counts["bond_distance_outliers"]["eligible"] == 5
    assert counts["bond_distance_outliers"]["affected"] == 1
    assert counts["atom_pair_clashes"]["eligible"] == 2
    assert counts["atom_pair_clashes"]["affected"] == 0
