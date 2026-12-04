"""benchmarks/accuracy/compare_outputs.py on small .npz files: the bit test, the NaN rule, the summary line and the CSV."""

import csv

import numpy as np

from tests.conftest import REPO, load_module

cmp = load_module("compare_outputs", REPO / "benchmarks" / "accuracy" / "compare_outputs.py")
POS = cmp.POSITIONS


def npz(path, **arrays):
    np.savez(path, **arrays)
    return str(path)


def rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def test_identical_outputs_give_a_summary_and_one_csv_header(tmp_path, capsys):
    ref = npz(tmp_path / "a.npz", **{POS: np.arange(6.0).reshape(2, 3), "plddt": np.ones(4, np.float32)})
    out = tmp_path / "rows.csv"
    cmp.main(["run1", ref, ref, str(out)])
    cmp.main(["run2", ref, ref, str(out)])
    lines = capsys.readouterr().out.splitlines()
    assert lines == ["SUMMARY run1: 2/2 arrays bit identical; atom positions max abs diff 0.000e+00",
                     "SUMMARY run2: 2/2 arrays bit identical; atom positions max abs diff 0.000e+00"]
    assert out.read_text().count("label,reference") == 1           # the second run appends without a header
    assert [(r["label"], r["array"], r["status"], r["differing"]) for r in rows(out)] == [
        ("run1", POS, "identical", "0"), ("run1", "plddt", "identical", "0"),
        ("run2", POS, "identical", "0"), ("run2", "plddt", "identical", "0")]


def test_a_nan_on_both_sides_is_equal_and_a_nan_on_one_side_is_counted(tmp_path, capsys):
    nan = np.nan
    ref = npz(tmp_path / "a.npz", **{POS: np.array([0.0, nan, 2.0, 3.0]), "pae": np.array([1.0, 1.0, 1.0])})
    new = npz(tmp_path / "b.npz", **{POS: np.array([0.0, nan, 2.5, 3.0]), "pae": np.array([1.0, nan, 2.25])})
    keys, out, identical, worst, worst_key = cmp.compare(ref, new)
    by = {r["array"]: r for r in out}
    assert keys == ["diffusion_samples/atom_positions", "pae"] and identical == 0
    assert (by[POS]["status"], by[POS]["differing"], by[POS]["max_abs_diff"]) == ("differs", 1, 0.5)
    assert (by["pae"]["status"], by["pae"]["differing"], by["pae"]["max_abs_diff"]) == ("differs (1 NaN mismatches)",
                                                                                       2, 1.25)
    assert (worst, worst_key) == (1.25, "pae")                # the array with the largest difference
    cmp.main(["x", ref, new])
    printed = capsys.readouterr().out.splitlines()
    assert printed[-1] == ("SUMMARY x: 0/2 arrays bit identical; largest max abs diff 1.250e+00 in pae; "
                           "atom positions max abs diff 5.000e-01")
    assert len(printed) == 3 and printed[1].rstrip().endswith("(1 NaN mismatches)")


def test_a_missing_array_and_a_changed_shape_are_rows_not_differences(tmp_path, capsys):
    ref = npz(tmp_path / "a.npz", only_ref=np.zeros(2), shape=np.zeros((2, 2)), dtype=np.zeros(2, np.float32))
    new = npz(tmp_path / "b.npz", shape=np.zeros(4), dtype=np.zeros(2, np.float64))
    _, out, identical, _, worst_key = cmp.compare(ref, new)
    status = {r["array"]: r["status"] for r in out}
    assert status == {"dtype": "dtype_or_shape float32(2,) vs float64(2,)", "only_ref": "missing",
                      "shape": "dtype_or_shape float64(2, 2) vs float64(4,)"}
    assert identical == 0 and worst_key is None
    cmp.main(["y", ref, new])
    assert capsys.readouterr().out == "SUMMARY y: 0/3 arrays bit identical; atom positions missing\n"


def test_all_nan_mismatch_surfaces_in_worst_and_summary(tmp_path, capsys):
    ref = npz(tmp_path / "a.npz", **{POS: np.array([1.0, 2.0])}, pae=np.array([1.0, 2.0]))
    new = npz(tmp_path / "b.npz", **{POS: np.array([1.0, 2.0])}, pae=np.array([np.nan, np.nan]))
    _, rows_out, identical, worst, worst_key = cmp.compare(ref, new)
    by = {r["array"]: r for r in rows_out}
    assert identical == 1
    assert by["pae"]["status"] == "differs (2 NaN mismatches)"
    assert np.isnan(worst) and worst_key == "pae"
    cmp.main(["nan_case", ref, new])
    printed = capsys.readouterr().out.splitlines()
    assert "largest max abs diff nan in pae" in printed[-1]


