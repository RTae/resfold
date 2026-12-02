"""CPU checks of the reference relayout of the port accuracy test on fake native output folders of each program.

Each fake folder holds 5 samples in the native program's own layout and names, with a native structure fixture as
every structure and a native confidence fixture with its score changed per sample.
"""

import json
from pathlib import Path

import pytest

from tools.port_accuracy import cif, relayout

FIXTURES = Path(__file__).resolve().parent / "fixtures" / "port_accuracy"
SCORES = (0.31, 0.72, 0.55, 0.12, 0.49)   # sample 1 is the best


def native_folder(root, program, name, seed, *, samples=5, scores=SCORES):
    """A native output folder of one seed, as each program writes it."""
    for sample in range(samples):
        if program == "boltz2":
            folder = root / f"boltz_results_{name}" / "predictions" / name
            cif_path, conf = folder / f"{name}_model_{sample}.cif", folder / f"confidence_{name}_model_{sample}.json"
            fixture, key = "confidence_boltz2.json", "confidence_score"
        elif program == "openfold3-p2":
            folder = root / name / f"seed_{seed}"
            prefix = folder / f"{name}_seed_{seed}_sample_{sample + 1}"
            cif_path, conf = Path(f"{prefix}_model.cif"), Path(f"{prefix}_confidences_aggregated.json")
            fixture, key = "openfold3_aggregated.json", "sample_ranking_score"
        else:
            folder = root / name / f"seed_{seed}" / "predictions"
            cif_path, conf = folder / f"{name}_sample_{sample}.cif", folder / f"{name}_summary_confidence_sample_{sample}.json"
            fixture, key = "opendde_summary.json", "ranking_score"
        folder.mkdir(parents=True, exist_ok=True)
        cif_path.write_text((FIXTURES / "cif" / "boltz2_head.cif").read_text().replace("data_model", f"data_s{sample}"))
        conf.write_text(json.dumps({**json.loads((FIXTURES / fixture).read_text()), key: scores[sample]}))
    return root


@pytest.mark.parametrize("program", ["openfold3-p2", "opendde"])
def test_a_native_seed_lands_where_the_scorer_reads_it(tmp_path, program):
    native = native_folder(tmp_path / "native", program, "7z1q", 3)
    run = tmp_path / "root" / "official" / "7Z1Q" / "7z1q"
    record = relayout.relayout(program, native, 3, "7z1q", run)
    ss = cif.scorer()
    csv_path = ss.ranking_csv(run.parent)
    assert ss.top_samples(csv_path) == {3: (1, 0.72)}
    assert [score for _, _, score in ss.every_sample(csv_path)] == list(SCORES)
    for sample in range(5):
        assert ss.model_cif(run, "7z1q", 3, sample).read_text().startswith(f"data_s{sample}\n")
    assert [entry["sample"] for entry in record["files"]] == list(range(5))
    assert json.loads((run / "relayout_seed-3.json").read_text()) == record
    native_folder(tmp_path / "native4", program, "7z1q", 4)
    relayout.relayout(program, tmp_path / "native4", 4, "7z1q", run)
    assert sorted(ss.top_samples(csv_path)) == [3, 4]


def raw_run(raw, program, name, seeds):
    """The reference's raw folder as the job script leaves it: one native output folder per seed."""
    for seed in seeds:
        native_folder(raw / f"seed-{seed}", program, name, seed)
    return raw


def check(raw, seed, pair="boltz2"):
    return relayout.main(["--check", "--pair", pair, "--name", "7z1q", "--raw", str(raw), "--seed", str(seed)])


def test_check_exits_4_on_a_nonfinite_coordinate_and_names_the_file(tmp_path, capsys):
    raw = raw_run(tmp_path / "raw", "opendde", "7z1q", [2])
    path = next(raw.rglob("7z1q_sample_3.cif"))
    columns, rows = cif.scorer().atom_site(path.read_text())
    x = rows[0][columns.index("Cartn_x")]
    lines = path.read_text().split("\n")
    first = next(i for i, line in enumerate(lines) if f" {x} " in f" {line} " and line.startswith(("ATOM", "HETATM")))
    lines[first] = lines[first].replace(f" {x} ", " nan ", 1)
    path.write_text("\n".join(lines))
    assert check(raw, 2, "opendde") == 4
    assert str(path) in capsys.readouterr().out.splitlines()[-1]


