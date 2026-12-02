"""CPU checks of the batch maker of the OpenFold3 port's arms (tools/parity/openfold3/bench_batch.py): the converted
input that it featurizes must match its record."""

import hashlib
import json

import pytest

from tools.parity.openfold3 import bench_batch


def converted(root, n, **change):
    folder = root / "openfold3-p2" / f"n{n}"
    folder.mkdir(parents=True)
    (folder / "query.json").write_text('{"queries": {}}')
    (folder / "colabfold_main.a3m").write_text(">query\nAAAA\n")
    record = dict(program="openfold3-p2", tokens=n, input_file=str(folder / "query.json"),
                  msa_file=str(folder / "colabfold_main.a3m"),
                  input_sha256=hashlib.sha256(b'{"queries": {}}').hexdigest(),
                  msa_sha256=hashlib.sha256(b">query\nAAAA\n").hexdigest())
    record.update(change)
    (folder / "metadata.json").write_text(json.dumps(record))
    return folder


def test_the_maker_takes_the_recorded_query_and_alignment(tmp_path):
    folder = converted(tmp_path, 2048)
    query, files, record = bench_batch.tier2_input(tmp_path, 2048)
    assert (query, files, record) == (folder / "query.json", [folder / "colabfold_main.a3m"], folder / "metadata.json")


@pytest.mark.parametrize(("change", "message"), [
    pytest.param(dict(msa_sha256="0" * 64), "SHA-256 mismatch", id="change0-SHA-256 mismatch"),
])
def test_the_maker_refuses_an_input_that_differs_from_its_record(tmp_path, change, message):
    converted(tmp_path, 2048, **change)
    with pytest.raises(RuntimeError, match=message):
        bench_batch.tier2_input(tmp_path, 2048)
