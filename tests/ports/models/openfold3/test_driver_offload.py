"""The OpenFold3 driver takes the offload list (``--offload``, ``--chain``), gives ``fold`` its keywords and records it.

The driver's other tests are ``tests/ports/models/openfold3/test_model.py``.
"""

import json

import numpy as np
import pytest

from benchmarks.run import openfold3_model as driver
from src.models.openfold3 import random_params
from tests.ports.models.openfold3.synthetic import fold_batch

SMOKE = ["--batch", "b.npz", "--weights", "w.pt", "--device", "cpu"]


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    path = tmp_path / "batch.npz"
    np.savez(path, **{key: np.asarray(value)[None] for key, value in fold_batch(6).items()})
    monkeypatch.setattr(driver, "load_params", lambda path, release: random_params(seed=5, release=release))
    return path


def test_driver_records_the_offload_list(tmp_path, tiny):
    args = driver.parse_args([*SMOKE, "--offload", "pair:diffusion+confidence"])
    assert driver.offload_keywords(args) == {"offload": args.offload_list}
    assert args.offload_list.text == "pair:diffusion+confidence" and driver.host_batch_inputs(args) == ()
    assert driver.pair_phases(driver.parse_args(SMOKE)) == ()
    every = driver.parse_args([*SMOKE, "--offload", "pair:trunk+diffusion+confidence", "--chain", "none"])
    assert driver.pair_phases(every) == ("trunk", "diffusion", "confidence") and driver.host_batch_inputs(every)
    assert driver.policy_for(every).trimul_band_rows == driver.DEFAULT_TRIMUL_BAND
    outs = {}
    for label, extra in (("store", []), ("offload", ["--offload", "pair:diffusion+confidence"])):
        out, status = tmp_path / f"{label}.npz", tmp_path / f"{label}.json"
        assert driver.main(["--batch", str(tiny), "--weights", "unused.pt", "--device", "cpu", "--recycles", "1",
                            "--samples", "2", "--steps", "3", "--out", str(out), "--status", str(status),
                            *extra]) == 0
        settings = json.loads(status.read_text())["settings"]
        assert settings["offload"] == ("pair:diffusion+confidence" if label == "offload" else "none")
        assert (settings["chain"], settings["sampler_bands"]) == (None, False)
        assert (settings["attention_kernel"], settings["attention_batch_group"]) == ("torch", None)   # CPU: no launch
        outs[label] = np.load(out)
    for key in outs["store"].files:
        assert outs["store"][key].tobytes() == outs["offload"][key].tobytes(), key


@pytest.mark.parametrize("argv", [
    ["--offload-whole"],   # old spelling, kept for the check across the rename
    ["--offload-whole", "--offload-whole-phases", "diffusion,confidence"],   # old spelling, kept for the check across the rename
    ["--offload", "pair:diffusion"], ["--offload", "pair:diffusion+confidence", "--chain", "none"],
])
def test_an_old_flag_or_a_refused_list_exits_2(argv):
    with pytest.raises(SystemExit) as stop:
        driver.parse_args([*SMOKE, *argv])
    assert stop.value.code == 2


def test_a_package_from_before_the_list_runs_none_only(monkeypatch, capsys):
    monkeypatch.setattr(driver, "OFFLOAD_RULES", None)
    assert driver.offload_keywords(driver.parse_args([*SMOKE, "--offload", "none"])) == {}
    with pytest.raises(SystemExit) as stop:
        driver.parse_args([*SMOKE, "--offload", "pair:diffusion+confidence"])
    assert stop.value.code == 2 and "runs --offload none only" in capsys.readouterr().err
