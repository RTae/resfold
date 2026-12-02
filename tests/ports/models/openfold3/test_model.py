"""The OpenFold3 fold driver ``benchmarks/run/openfold3_model.py`` on the CPU: its arguments, its policy, a fold of a tiny
batch with random weights in both modes, and its status file."""

import json
import sys

from tests.conftest import REPO as ROOT

sys.path.insert(0, str(ROOT / "benchmarks" / "run"))

import openfold3_model as driver  # noqa: E402

from tests.helpers.openfold3_driver import contract, contract_argv, tiny  # noqa: F401  (fixtures)


def test_a_warm_forward_holds_no_output_of_the_cold_one(tmp_path, tiny, monkeypatch):  # noqa: F811
    """With ``--repeat 2`` the cold forward's outputs must be gone before the warm forward starts, or they count in
    its peak. The status file gives each run's own result and whether the runs gave the same bits."""
    import gc
    import weakref

    class Outputs(dict):
        pass

    earlier, fold = [], driver.fold

    def tracked_fold(*args, **kwargs):
        gc.collect()
        assert all(ref() is None for ref in earlier), "an earlier forward's outputs are still alive"
        out = Outputs(fold(*args, **kwargs))
        earlier.append(weakref.ref(out))
        return out

    monkeypatch.setattr(driver, "fold", tracked_fold)
    status = tmp_path / "repeat.json"
    code = driver.main(["--batch", str(tiny), "--weights", "unused.pt", "--device", "cpu", "--recycles", "1",
                        "--samples", "2", "--steps", "3", "--repeat", "2", "--status", str(status)])
    assert code == 0 and len(earlier) == 2
    record = json.loads(status.read_text())
    assert len(record["runs"]) == 2 and record["repeats_bit_identical"] is True
    assert record["settings"]["resolved_precision"] == "float32 on the CPU"


def test_the_repeats_compare_every_output(tmp_path, tiny, monkeypatch):  # noqa: F811
    """A second forward that changes one head output and keeps the positions is not a bit-identical repeat."""
    calls, fold = [], driver.fold

    def drifting_fold(*args, **kwargs):
        out = fold(*args, **kwargs)
        calls.append(1)
        if len(calls) == 2:
            out["plddt_logits"] = out["plddt_logits"] + 1
        return out

    monkeypatch.setattr(driver, "fold", drifting_fold)
    status = tmp_path / "drift.json"
    code = driver.main(["--batch", str(tiny), "--weights", "unused.pt", "--device", "cpu", "--recycles", "1",
                        "--samples", "1", "--steps", "2", "--repeat", "2", "--status", str(status)])
    assert code == 0 and json.loads(status.read_text())["repeats_bit_identical"] is False


def test_the_runner_contract_checks_the_input_before_any_load(tmp_path, contract, monkeypatch, capsys):  # noqa: F811
    loads = []
    monkeypatch.setattr(driver, "load_params", lambda *a, **k: loads.append(1))
    assert driver.main(contract_argv(contract, "store", tmp_path / "dry.json", "--dry-run")) == 0
    plan = json.loads(capsys.readouterr().out)
    assert plan["program"] == "streamfold-openfold3" and loads == []
    assert (plan["attention_kernel"], plan["attention_batch_group"]) == ("torch", None)   # the launch: none on the CPU
    contract["msa"].write_text(">query\nACDEFH\n")  # the converted input changed after its record
    status = tmp_path / "changed.json"
    assert driver.main(contract_argv(contract, "store", status)) == 1
    record = json.loads(status.read_text())
    assert (record["status"], record["stage"]) == ("error", "input") and "SHA-256 mismatch" in record["first_error_line"]
    assert loads == []


