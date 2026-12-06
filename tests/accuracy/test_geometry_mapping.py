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
