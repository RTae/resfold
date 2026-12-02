"""The ``_atom_site`` loop of a native mmCIF file: new coordinates and B-factors in place, and a comparison of atoms.

The port writer takes a native file of the same batch as its template (the gate note 07-port-accuracy, Builder work
item 3) and replaces only the coordinate and B-factor values of each row. Every other byte stays, quotes included, so
a primed atom name of a nucleotide such as ``"C1'"`` reaches the scorer as the native writer wrote it. The rows are
read as the Tier 3 scorer reads them (``benchmarks/accuracy/score_structures.py:75-103``).
"""

import functools
import importlib.util
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
COORDINATES = ("Cartn_x", "Cartn_y", "Cartn_z")
BFACTOR = "B_iso_or_equiv"
# The columns that differ between two predictions of one batch: the position, the pLDDT and the serial numbers
VARIABLE = frozenset((*COORDINATES, BFACTOR, "id", "pdbx_PDB_model_num"))


@functools.cache
def scorer():
    """``benchmarks/accuracy/score_structures.py``, loaded from its file, as ``benchmarks/`` is no package."""
    spec = importlib.util.spec_from_file_location("score_structures", REPO / "benchmarks/accuracy/score_structures.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def loop_lines(lines):
    """The column names of the ``_atom_site`` loop, and the first and the end line of its rows."""
    start = next((i for i, line in enumerate(lines) if line.strip() == "loop_" and i + 1 < len(lines)
                  and lines[i + 1].startswith("_atom_site.")), None)
    if start is None:
        raise ValueError("no _atom_site loop")
    first = start + 1
    columns = []
    while first < len(lines) and lines[first].startswith("_atom_site."):
        columns.append(lines[first].split()[0][len("_atom_site."):])
        first += 1
    end = first
    while end < len(lines) and not lines[end].startswith(("_", "loop_", "#", "data_")):
        end += 1
    return columns, first, end


def rewrite_atom_site(text, xyz, bfactor=None):
    """``text`` with the coordinates of row ``i`` set to ``xyz[i]`` and, if given, its B-factor to ``bfactor[i]``.

    The count of rows must equal the count of positions. Each value replaces its token in place, so the line keeps its
    other tokens and the spaces between them.
    """
    xyz = np.asarray(xyz, dtype=np.float64)
    lines = text.split("\n")
    columns, first, end = loop_lines(lines)
    missing = [name for name in (*COORDINATES, *([BFACTOR] if bfactor is not None else [])) if name not in columns]
    if missing:
        raise ValueError(f"the _atom_site loop has no {missing}")
    rows = sum(len(scorer().TOKEN.findall(line)) for line in lines[first:end]) / len(columns)
    if rows != len(xyz):
        raise ValueError(f"the template holds {rows:g} atoms, the prediction {len(xyz)}")
    if bfactor is not None and len(bfactor) != len(xyz):
        raise ValueError(f"{len(bfactor)} B-factors for {len(xyz)} atoms")
    values = {columns.index(name): (lambda row, axis=axis: f"{xyz[row, axis]:.6f}")
              for axis, name in enumerate(COORDINATES)}
    if bfactor is not None:
        values[columns.index(BFACTOR)] = lambda row: f"{float(bfactor[row]):.2f}"
    row = column = 0
    for i in range(first, end):
        pieces, last = [], 0
        for match in scorer().TOKEN.finditer(lines[i]):
            if column in values:
                pieces += [lines[i][last:match.start()], values[column](row)]
                last = match.end()
            column += 1
            if column == len(columns):
                row, column = row + 1, 0
        lines[i] = "".join(pieces) + lines[i][last:]
    return "\n".join(lines)


def same_atoms(a_text, b_text):
    """The ``_atom_site`` columns in which two files differ, apart from the coordinates, the B-factor and the serial
    numbers. An empty list means that both files hold the same atoms in the same order."""
    a_columns, a_rows = scorer().atom_site(a_text)
    b_columns, b_rows = scorer().atom_site(b_text)
    if a_columns != b_columns:
        return ["columns"]
    if len(a_rows) != len(b_rows):
        return ["rows"]
    return [name for index, name in enumerate(a_columns) if name not in VARIABLE
            and any(a[index] != b[index] for a, b in zip(a_rows, b_rows, strict=True))]
