"""CPU checks of the port writer of the port accuracy test: the ``_atom_site`` rewrite and the scorer's layout.

The fixtures under tests/accuracy/fixtures/port_accuracy/cif/ are native files of earlier runs on fuse, each cut to the first
and the last 12 rows of its ``_atom_site`` loop: Boltz-2 2.2.1, OpenFold3 0.4.3 with a ligand, and OpenDDE 1.2.0.
"""

import json
from pathlib import Path

import numpy as np
import pytest

from tools.port_accuracy import cif, rank, write_samples

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "port_accuracy" / "cif"
PROGRAMS = ("boltz2", "openfold3", "opendde")


def rows_of(text):
    return cif.scorer().atom_site(text)


def coordinates(text):
    columns, rows = rows_of(text)
    return np.array([[float(row[columns.index(name)]) for name in cif.COORDINATES] for row in rows])


def batch_of(program, text, path, *, padded=None, names=None):
    """A batch of ``program``'s keys whose atoms are the template's rows: one token per residue of a polymer and per
    atom of a ligand, and ``padded`` atoms in all, the last ones padding, where the program pads."""
    columns, rows = rows_of(text)
    label = [(row[columns.index("label_asym_id")], row[columns.index("label_seq_id")]) for row in rows]
    names = names or [row[columns.index("label_atom_id")] for row in rows]
    token, keys = [], {}
    for i, key in enumerate(label):
        same = i and key == label[i - 1] and key[1] != "."
        token.append(token[-1] if same else len(token) and token[-1] + 1)
    chains = sorted(set(chain for chain, _ in label))
    asym = np.zeros(token[-1] + 1, dtype=np.int64)
    for i, (chain, _) in enumerate(label):
        asym[token[i]] = chains.index(chain)
    atoms = padded or len(rows)
    chars = np.zeros((atoms, 4, 64), dtype=np.float32)
    for i, name in enumerate(names):
        for j, letter in enumerate(name.ljust(4)[:4]):
            chars[i, j, ord(letter) - 32] = 1
    names_key, token_key, asym_key = write_samples.ATOM_KEYS[program]
    token = np.array(token + [0] * (atoms - len(rows)))
    if program == "boltz2":
        keys[token_key] = np.eye(len(asym), dtype=np.float32)[token][None]
        keys["feat/atom_pad_mask"] = (np.arange(atoms) < len(rows))[None].astype(np.float32)
    elif program == "openfold3-p2":
        keys[token_key] = token[None]
        keys["atom_mask"] = (np.arange(atoms) < len(rows))[None].astype(np.float32)
    else:
        keys[token_key] = token
        # the inputs of the OXT repair (tools/port_accuracy/oxt.py): every atom a protein atom with its residue's
        # number, no reference conformer and no bond
        residue = np.zeros(len(asym), dtype=np.int64)
        for i, (_, seq) in enumerate(label):
            residue[token[i]] = int(seq) if seq != "." else 0
        keys.update({"feat/residue_index": residue, "feat/is_protein": np.ones(atoms, dtype=np.int64),
                     "feat/ref_pos": np.zeros((atoms, 3), dtype=np.float32),
                     "feat/ref_mask": np.ones(atoms, dtype=np.int64),
                     "feat/bond_mask": np.zeros((atoms, atoms), dtype=np.int64)})
    keys[names_key], keys[asym_key] = chars[None] if program != "opendde" else chars, asym[None]
    np.savez(path, **keys)
    return path


def test_check_atoms_refuses_swapped_names_a_moved_chain_and_a_token_over_two_residues(tmp_path):
    text = (FIXTURES / "openfold3_head.cif").read_text()
    columns, rows = rows_of(text)
    names = [row[columns.index("label_atom_id")] for row in rows]
    names[1], names[2] = names[2], names[1]
    batch = batch_of("openfold3-p2", text, tmp_path / "swapped.npz", names=names)
    with pytest.raises(ValueError, match=r"2 template rows name another atom.*first row 1: 'CA' in the template, 'C'"):
        write_samples.check_atoms("openfold3-p2", text, batch)
    # the ligand of chain M starts one row early in the batch
    label = columns.index("label_asym_id")
    first = next(i for i, row in enumerate(rows) if row[label] == "M")
    lines = text.split("\n")
    _, start, _ = cif.loop_lines(lines)
    tokens = lines[start + first - 1].split()
    tokens[label], tokens[columns.index("auth_asym_id")] = "M", "M"
    lines[start + first - 1] = " ".join(tokens)
    batch = batch_of("openfold3-p2", "\n".join(lines), tmp_path / "moved.npz")
    with pytest.raises(ValueError, match=f"change at different rows, first after row {first - 2}"):
        write_samples.check_atoms("openfold3-p2", text, batch)
    # two residues of the template in one token of the batch: the second residue's first atom joins the first
    other = text.split("\n")
    seq = columns.index("label_seq_id")
    second = next(i for i, row in enumerate(rows) if row[seq] != rows[0][seq])
    tokens = other[start + second].split()
    tokens[seq] = rows[0][seq]
    other[start + second] = " ".join(tokens)
    batch = batch_of("openfold3-p2", "\n".join(other), tmp_path / "merged.npz")
    with pytest.raises(ValueError, match="tokens of the batch span two residues"):
        write_samples.check_atoms("openfold3-p2", text, batch)


def port_files(tmp_path, *, atoms=24, padded=26, samples=2, finite=True):
    """A Boltz-2 port's outputs and batch: ``padded`` atoms, the last ones padding, and its ranking."""
    rng = np.random.default_rng(0)
    xyz = rng.normal(size=(samples, padded, 3)) * 10
    if not finite:
        xyz[0, 0, 0] = np.nan
    outputs = tmp_path / "outputs.npz"
    np.savez(outputs, **{write_samples.POSITIONS: xyz})
    batch = batch_of("boltz2", (FIXTURES / "boltz2_head.cif").read_text(), tmp_path / "batch.npz", padded=padded)
    if atoms != 24:   # a batch of another atom count than the template
        with np.load(batch) as data:
            keys = dict(data)
        keys["feat/atom_pad_mask"] = (np.arange(padded) < atoms)[None].astype(np.float32)
        np.savez(batch, **keys)
    ranking = tmp_path / "ranking.json"
    rank.write_ranking(ranking, "boltz2", [{"sample": i, "ranking_score": 0.1 + 0.3 * i} for i in range(samples)],
                       np.full((samples, atoms), 70.0) + np.arange(samples)[:, None])
    return outputs, batch, ranking, xyz[:, :atoms]


def test_write_seed_puts_each_sample_where_the_scorer_finds_it(tmp_path):
    outputs, batch, ranking, xyz = port_files(tmp_path)
    run = tmp_path / "root" / "streamfold" / "7EWL" / "7ewl"
    template = FIXTURES / "boltz2_head.cif"
    write_samples.write_seed("boltz2", template, batch, outputs, ranking, 1, "7ewl", run)
    ss = cif.scorer()
    csv_path = ss.ranking_csv(run.parent)
    assert ss.top_samples(csv_path) == {1: (1, 0.4)}
    for i in range(2):
        written = ss.model_cif(run, "7ewl", 1, i).read_text()
        np.testing.assert_allclose(coordinates(written), xyz[i], atol=1e-6)
        assert cif.same_atoms(template.read_text(), written) == []
        columns, rows = rows_of(written)
        assert {row[columns.index(cif.BFACTOR)] for row in rows} == {f"{70.0 + i:.2f}"}
    record = json.loads((run / "write_seed-1.json").read_text())
    assert record["atoms"] == 24 and len(record["files"]) == 2
    with pytest.raises(ValueError, match="seed 1 already"):
        write_samples.write_seed("boltz2", template, batch, outputs, ranking, 1, "7ewl", run)


def test_the_smoke_path_writes_a_native_files_own_coordinates_back(tmp_path):
    """The smoke's check: the native file's coordinates through the writer give the native file's rows."""
    template = FIXTURES / "opendde_head.cif"
    atoms = len(rows_of(template.read_text())[1])
    ranking = tmp_path / "ranking.json"
    rank.write_ranking(ranking, "opendde", [{"sample": 0, "ranking_score": 0.5}], np.full((1, atoms), 50.0))
    batch = batch_of("opendde", template.read_text(), tmp_path / "batch.npz")
    write_samples.write_seed("opendde", template, batch, template, ranking, 1, "query", tmp_path / "run")
    written = (tmp_path / "run" / "seed-1_sample-0" / "query_seed-1_sample-0_model.cif").read_text()
    assert cif.same_atoms(template.read_text(), written) == []
    np.testing.assert_allclose(coordinates(written), coordinates(template.read_text()), atol=1e-6)


# Native OpenDDE's own OXT repair on the OpenDDE template, made once with its verbatim function (the fixture's "about")
OXT = json.loads((FIXTURES.parent / "oxt_8xeh_glu.json").read_text())
C_ROW, O_ROW, OXT_ROW = (OXT["glu_rows"][i] for i in (2, 3, 9))


def oxt_files(tmp_path, cases, *, bonds=(), masked=()):
    """An OpenDDE batch of the template with 8XEH's GLU conformer, port outputs of one sample per case, a ranking."""
    template = FIXTURES / "opendde_head.cif"
    batch = batch_of("opendde", template.read_text(), tmp_path / "batch.npz")
    with np.load(batch) as data:
        keys = dict(data)
    keys["feat/ref_pos"][OXT["glu_rows"]] = OXT["ref_pos_glu"]
    for i, j in bonds:
        keys["feat/bond_mask"][i, j] = keys["feat/bond_mask"][j, i] = 1
    keys["feat/ref_mask"][list(masked)] = 0
    np.savez(batch, **keys)
    xyz = np.repeat(coordinates(template.read_text()).astype(np.float32)[None], len(cases), axis=0)
    for i, name in enumerate(cases):
        xyz[i, O_ROW], xyz[i, OXT_ROW] = OXT["cases"][name]["o"], OXT["cases"][name]["oxt"]
    outputs = tmp_path / "outputs.npz"
    np.savez(outputs, **{write_samples.POSITIONS: xyz})
    ranking = tmp_path / "ranking.json"
    rank.write_ranking(ranking, "opendde", [{"sample": i, "ranking_score": 0.5} for i in range(len(cases))],
                       np.full((len(cases), xyz.shape[1]), 50.0))
    return template, batch, outputs, ranking, xyz.astype(np.float64)


@pytest.mark.parametrize(("cases", "bonds", "masked"), [(("off_bond", "valid", "short_c_o", "o_oxt_clash"), (), ())], ids=["geometry"])
def test_the_opendde_writer_rebuilds_an_off_bond_oxt_as_native_does(tmp_path, cases, bonds, masked):
    """The port's raw OXT lies off the bond, as in the port's files of set A. Native moves it onto the conformer's
    geometry, and leaves a valid OXT, an invalid C-O, a bond out of the residue and a masked atom as they are."""
    template, batch, outputs, ranking, raw = oxt_files(tmp_path, cases, bonds=bonds, masked=masked)
    run = tmp_path / "run"
    before = {path: path.read_bytes() for path in (outputs, ranking)}
    record = write_samples.write_seed("opendde", template, batch, outputs, ranking, 1, "query", run)
    # the ranking reads the saved outputs, as native ranks its raw coordinates and repairs only the written file
    assert {path: path.read_bytes() for path in before} == before
    rank.append_ranking_csv(tmp_path / "unrepaired.csv", 1, [0.5] * len(cases))
    assert (run / "query_ranking_scores.csv").read_bytes() == (tmp_path / "unrepaired.csv").read_bytes()
    for i, name in enumerate(cases):
        case = OXT["cases"][name]
        written = (run / f"seed-1_sample-{i}" / f"query_seed-1_sample-{i}_model.cif").read_text()
        xyz = coordinates(written)
        np.testing.assert_allclose(xyz[OXT_ROW], case["native_oxt"], atol=1e-5)
        np.testing.assert_allclose(xyz[O_ROW], case["native_o"], atol=1e-5)
        others = np.arange(len(xyz)) != OXT_ROW
        np.testing.assert_allclose(xyz[others], raw[i][others], atol=1e-6)
        if case["native_repaired"]:
            assert 1.0 <= np.linalg.norm(xyz[OXT_ROW] - xyz[C_ROW]) <= 1.7
            assert np.linalg.norm(xyz[OXT_ROW] - xyz[O_ROW]) >= 1.8
        else:   # a sample that native leaves alone is written byte for byte as without the repair
            assert written == cif.rewrite_atom_site(template.read_text(), raw[i], np.full(len(xyz), 50.0))
    assert record["oxt_repaired"] == [OXT["cases"][name]["native_repaired"] for name in cases]


