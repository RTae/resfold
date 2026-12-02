"""The OpenFold3 fold driver ``benchmarks/run/openfold3_model.py`` with a tiny batch and random weights, and the
runner contract's converted input, which the driver tests and the port runner tests share."""

import json
import sys

import numpy as np
import pytest
import torch

from tests.conftest import REPO

sys.path.insert(0, str(REPO / "benchmarks" / "run"))

import openfold3_model as driver  # noqa: E402

from src.models.openfold3 import random_params  # noqa: E402
from tests.ports.models.openfold3.synthetic import fake_batch  # noqa: E402


@pytest.fixture
def tiny(tmp_path, monkeypatch):
    batch = fake_batch(n_tok=6, atoms_per_tok=8)
    # protein tokens of the 20 amino acids, so each has its representative atom (heads.representative_atoms)
    batch["restype"] = torch.nn.functional.one_hot(torch.arange(6) % 20, 32).int()
    path = tmp_path / "batch.npz"
    np.savez(path, **{key: np.asarray(value)[None] for key, value in batch.items()})
    monkeypatch.setattr(driver, "load_params", lambda path, release: random_params(seed=5, release=release))
    return path


@pytest.fixture
def contract(tmp_path, tiny):
    """A converted input of 6 tokens with its record, the batch that 'native' made of it, and a weights folder."""
    inputs = tmp_path / "inputs" / "n6"
    inputs.mkdir(parents=True)
    query, msa = inputs / "query.json", inputs / "colabfold_main.a3m"
    query.write_text('{"queries": {}}\n')
    msa.write_text(">query\nACDEFG\n")
    record = {"program": "openfold3-p2", "tokens": 6, "input_file": str(query), "input_sha256": driver.sha256(query),
              "msa_file": str(msa), "msa_sha256": driver.sha256(msa), "alignment": "query-only"}
    (inputs / "metadata.json").write_text(json.dumps(record))
    manifest = json.loads(driver.ASSETS.read_text())
    meta = {"input_files": [str(query), str(msa)], "input_sha256": driver.files_digest([query, msa]),
            "token_count": 6, "atom_count": 48, "msa_rows": 2, "native_version": "0.4.3",
            "checkpoint_sha256": driver.PREVIEW2.sha256, "ccd": {"sha256": manifest["ccd"]["sha256"]},
            "msa_masked_real": 0}
    root = tmp_path / "port_inputs"
    (root / "batch").mkdir(parents=True)
    with np.load(tiny) as data:
        np.savez(root / "batch" / "bench_n6.npz", meta=np.array(json.dumps(meta)), **{k: data[k] for k in data.files})
    weights = tmp_path / "weights"
    weights.mkdir()
    (weights / driver.PREVIEW2.checkpoint).write_bytes(b"not read: load_params is replaced")
    return dict(query=query, msa=msa, root=root, weights=weights, out=tmp_path / "out")


def contract_argv(c, mode, status, *extra):
    return ["--mode", mode, "--precision", "native", "--batch-root", str(c["root"]), "--input-file", str(c["query"]),
            "--output-dir", str(c["out"] / mode), "--weights-dir", str(c["weights"]), "--seed", "1", "--samples", "2",
            "--recycles", "1", "--steps", "3", "--status-json", str(status), "--device", "cpu", *extra]
