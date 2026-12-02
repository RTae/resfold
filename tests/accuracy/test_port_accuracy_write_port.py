"""The port writer hook of the port accuracy job script, ``tools/port_accuracy/write_port.py``, on the CPU.

The Boltz-2 pair runs end to end: a reference run folder from the relayout of fake native seeds, a batch whose atoms
are the native fixture's rows, and port outputs of the driver's keys. The OpenFold3 and OpenDDE pairs rank in their
native environments, so their test checks the command of the native ranker only.
"""


import numpy as np
import pytest

from tests.accuracy.test_port_accuracy_cif import FIXTURES as CIF
from tests.accuracy.test_port_accuracy_cif import batch_of
from tests.accuracy.test_port_accuracy_relayout import native_folder
from tools.port_accuracy import rank, relayout, write_port, write_samples

SEEDS = (1, 2)


def port_outputs(path, seed, *, tokens, padded=26, samples=5):
    """The Boltz-2 driver's saved outputs of one seed: coordinates and the parts of the confidence score."""
    rng = np.random.default_rng(seed)
    complex_plddt = rng.uniform(0.5, 0.9, samples).astype(np.float32)
    iptm, ptm = rng.uniform(0.2, 0.8, samples).astype(np.float32), rng.uniform(0.2, 0.8, samples).astype(np.float32)
    xyz = rng.normal(size=(samples, padded, 3)) * 10
    np.savez(path, plddt=rng.uniform(0.3, 1.0, (samples, tokens)).astype(np.float32), complex_plddt=complex_plddt,
             iptm=iptm, ptm=ptm, confidence_score=rank.boltz2_score(complex_plddt, iptm, ptm).astype(np.float32),
             sample_atom_coords=xyz, **{write_samples.POSITIONS: xyz})
    return xyz


@pytest.fixture
def lab(tmp_path):
    root = tmp_path / "run" / "boltz2_A"
    reference = root / "official" / "7Z1Q"
    for seed in SEEDS:
        native_folder(reference / "raw" / f"seed-{seed}", "boltz2", "7z1q", seed)
    assert relayout.main(["--pair", "boltz2", "--name", "7z1q", "--raw", str(reference / "raw"), "--seeds", "1", "2",
                          "--out-dir", str(reference)]) == 0
    inputs = tmp_path / "inputs" / "7Z1Q" / "boltz2"
    inputs.mkdir(parents=True)
    batch = batch_of("boltz2", (CIF / "boltz2_head.cif").read_text(), inputs / "batch.npz", padded=26)
    with np.load(batch) as data:
        tokens = data["feat/atom_to_token"].shape[-1]
    port = root / "streamfold" / "7Z1Q"
    (port / "raw").mkdir(parents=True)
    xyz = {seed: port_outputs(port / "raw" / f"7z1q_seed-{seed}_output.npz", seed, tokens=tokens) for seed in SEEDS}
    args = ["--pair", "boltz2", "--name", "7z1q", "--inputs", str(inputs), "--weights-dir", str(tmp_path / "w"),
            "--raw", str(port / "raw"), "--seeds", "1", "2", "--reference", str(reference), "--out-dir", str(port)]
    return {"root": root, "reference": reference, "port": port, "xyz": xyz, "args": args, "inputs": inputs}


@pytest.mark.parametrize("pair", ["openfold3", "opendde"])
def test_the_other_pairs_rank_with_their_native_ranker(tmp_path, monkeypatch, pair):
    calls = []
    monkeypatch.setattr(write_port.batch, "run", lambda argv, env, cwd: (calls.append((argv, env, cwd)), (0, "ok"))[1])
    weights = tmp_path / "w"
    write_port.rank_seed(pair, tmp_path / "b.npz", tmp_path / "o.npz", tmp_path / "r.json", weights, tmp_path / "c")
    ((argv, env, cwd),) = calls
    assert argv[1] == str(write_port.REPO / "tools" / "parity" / pair / "rank.py") and cwd == write_port.REPO
    assert argv[2:] == ["--batch", str(tmp_path / "b.npz"), "--outputs", str(tmp_path / "o.npz"), "--out",
                        str(tmp_path / "r.json")]
    if pair == "opendde":
        assert env["OPENDDE_ROOT_DIR"] == str(weights) and env["HF_HUB_OFFLINE"] == "1"
    else:
        assert env["STREAMFOLD_OF3_WEIGHTS"] == str(weights / "of3-p2-155k.pt")
        assert env["OF3_PARITY_CACHE"] == str(tmp_path / "c")
    monkeypatch.setattr(write_port.batch, "run", lambda argv, env, cwd: (1, "RuntimeError: stop rule 2"))
    with pytest.raises(RuntimeError, match="stop rule 2"):
        write_port.rank_seed(pair, tmp_path / "b.npz", tmp_path / "o.npz", tmp_path / "r.json", weights, tmp_path)


