"""The ranking score of each port sample, and the ranking files that the Tier 3 scorer reads.

Each port's ranking score comes from its native program's own summary function (stop rule 2). Native Boltz-2 computes
its score inline in the model, ``(4 complex_plddt + ipTM) / 5`` with pTM when every ipTM is zero
(``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:1085-1094``). The Boltz-2 port copies that function
(``src/models/boltz2/heads.py:382-386``) and saves its ``confidence_score``, so ``rank_boltz2`` computes the score again
from the saved parts and refuses a difference. OpenFold3 and OpenDDE rank in their native environments
(``tools/parity/openfold3/rank.py``, ``tools/parity/opendde/rank.py``), which write the same ``ranking.json``::

    uv run python tools/port_accuracy/rank.py --outputs <port outputs.npz> --batch <batch/<id>.npz> --out ranking.json

``--check-native <seed folder>`` is the check of stop rule 2 for Boltz-2 on a native run, such as the smoke's
``ACC_ROOT/official/7Z1Q/raw/seed-1``: on the ``confidence_<stem>_model_<k>.json`` of the folder's 5 samples, the formula
of every sample's ``complex_plddt``, ``iptm`` and ``ptm`` must give its ``confidence_score``. The native writer copies
those values from the model's outputs (``benchmarks-models/boltz2/src/boltz/data/write/writer.py:183-215``).

``ranking.json`` holds the program, one entry per sample with its ``ranking_score`` and its parts, and the file of the
per-atom pLDDT (0 to 100) that the port writer puts in the B-factor column, as each native writer does. The module
needs NumPy only, so the native environments import it too.
"""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.hashing import sha256  # noqa: E402

RANKING_FIELDS = ("seed", "sample", "ranking_score")   # the scorer's columns (benchmarks/accuracy/score_structures.py:367-381)
BOLTZ2_FORMULA = "benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:1085-1094"
SCORE_TOLERANCE = 1e-6
SAMPLES = 5   # the samples of each seed (the gate's Settings)


def boltz2_score(complex_plddt, iptm, ptm):
    """Native Boltz-2's score of every sample. ``torch.allclose`` with its default tolerances picks pTM."""
    complex_plddt, iptm, ptm = (np.asarray(value, dtype=np.float64) for value in (complex_plddt, iptm, ptm))
    chosen = ptm if np.allclose(iptm, 0.0, rtol=1e-5, atol=1e-8) else iptm
    return (4 * complex_plddt + chosen) / 5


def check_native_boltz2(folder, samples=SAMPLES):
    """Stop rule 2 on a native Boltz-2 seed folder. The formula sees every sample at once, as native's ``allclose``
    over the samples of the batch does. Returns one row per sample, or raises ``ValueError`` on a difference."""
    found = sorted(Path(folder).rglob("confidence_*_model_*.json"), key=lambda path: int(path.stem.rsplit("_", 1)[1]))
    if len(found) != samples:
        raise ValueError(f"{folder} holds {len(found)} confidence files, not {samples}")
    native = [json.loads(path.read_text()) for path in found]
    scores = boltz2_score(*([sample[key] for sample in native] for key in ("complex_plddt", "iptm", "ptm")))
    rows = [{"file": path.name, "native": sample["confidence_score"], "recomputed": float(score)}
            for path, sample, score in zip(found, native, scores)]
    worst = max(abs(row["native"] - row["recomputed"]) for row in rows)
    if worst > SCORE_TOLERANCE:
        raise ValueError(f"stop rule 2: the formula differs from the native run's scores by {worst}: {rows}")
    return rows


def write_ranking(path, program, samples, atom_plddt, **extra):
    """Write ``ranking.json`` and the per-atom pLDDT beside it, ``<stem>_plddt.npz`` with ``atom_plddt`` [S, atoms]."""
    path = Path(path)
    atom_plddt = np.asarray(atom_plddt, dtype=np.float32)
    if atom_plddt.ndim != 2 or atom_plddt.shape[0] != len(samples):
        raise ValueError(f"the pLDDT has shape {atom_plddt.shape}, not [{len(samples)}, atoms]")
    if not np.isfinite(atom_plddt).all() or atom_plddt.min() < 0 or atom_plddt.max() > 100:
        raise ValueError("the per-atom pLDDT must be finite and lie in 0 to 100")
    path.parent.mkdir(parents=True, exist_ok=True)
    plddt = path.with_name(f"{path.stem}_plddt.npz")
    np.savez(plddt, atom_plddt=atom_plddt)
    record = {"program": program, "samples": [{key: float(value) if key != "sample" else int(value)
                                               for key, value in sample.items()} for sample in samples],
              "plddt_npz": str(plddt.resolve()), "plddt_sha256": sha256(plddt), **extra}
    path.write_text(json.dumps(record, indent=1) + "\n")
    return record


def read_ranking(path):
    """``ranking.json`` and its per-atom pLDDT, after a check of the pLDDT file's SHA-256."""
    record = json.loads(Path(path).read_text())
    if sha256(record["plddt_npz"]) != record["plddt_sha256"]:
        raise ValueError(f"{record['plddt_npz']}: SHA-256 differs from {path}")
    with np.load(record["plddt_npz"]) as data:
        return record, data["atom_plddt"]


def append_ranking_csv(path, seed, scores):
    """Add one row per sample to a run's ``<name>_ranking_scores.csv``. A seed that the file holds refuses."""
    path = Path(path)
    rows = []
    if path.is_file():
        with path.open(newline="") as handle:
            reader = csv.DictReader(handle)
            if tuple(reader.fieldnames or ()) != RANKING_FIELDS:
                raise ValueError(f"{path}: columns {reader.fieldnames}, not {RANKING_FIELDS}")
            rows = list(reader)
    if any(int(row["seed"]) == int(seed) for row in rows):
        raise ValueError(f"{path} holds seed {seed} already")
    rows += [{"seed": int(seed), "sample": sample, "ranking_score": repr(float(score))}
             for sample, score in enumerate(scores)]
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=RANKING_FIELDS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    return path


def rank_boltz2(outputs, batch, out):
    """The ranking of the Boltz-2 port's samples, and the pLDDT of each real atom from its token's pLDDT.

    Native Boltz-2 writes the pLDDT of an atom's token, times 100, in the B-factor column
    (``benchmarks-models/boltz2/src/boltz/data/write/mmcif.py:191-208``). The batch's ``atom_to_token`` maps atoms to
    tokens, and ``atom_pad_mask`` keeps the real atoms, in the order of the native writer
    (``benchmarks-models/boltz2/src/boltz/data/write/writer.py:102-108``).
    """
    with np.load(outputs) as data:
        parts = {key: np.asarray(data[key], dtype=np.float64).reshape(-1)
                 for key in ("complex_plddt", "iptm", "ptm", "confidence_score")}
        plddt = np.asarray(data["plddt"], dtype=np.float64)
    with np.load(batch) as data:
        real = np.asarray(data["feat/atom_pad_mask"][0], dtype=bool)
        if "feat/atom_to_token_idx" in data.files:
            tok_idx = np.asarray(data["feat/atom_to_token_idx"][0], dtype=np.int64)
            atom_plddt = None
        else:
            atom_to_token = np.asarray(data["feat/atom_to_token"][0], dtype=np.float64)
            tok_idx = None
    scores = boltz2_score(parts["complex_plddt"], parts["iptm"], parts["ptm"])
    worst = float(np.abs(scores - parts["confidence_score"]).max())
    if worst > SCORE_TOLERANCE:
        raise ValueError(f"the port's confidence_score differs from native's formula by {worst}")
    if plddt.ndim == 1:
        plddt = plddt[None]
    if tok_idx is not None:
        atom_plddt = plddt[:, tok_idx[real]] * 100
    else:
        atom_plddt = (plddt @ atom_to_token.T)[:, real] * 100
    samples = [{"sample": i, "ranking_score": scores[i], "complex_plddt": parts["complex_plddt"][i],
                "iptm": parts["iptm"][i], "ptm": parts["ptm"][i]} for i in range(len(scores))]
    return write_ranking(out, "boltz2", samples, atom_plddt, formula=BOLTZ2_FORMULA, outputs=str(outputs),
                         outputs_sha256=sha256(outputs), batch=str(batch), batch_sha256=sha256(batch))


def main(argv=None):
    parser = argparse.ArgumentParser(description="rank the Boltz-2 port's samples with native Boltz-2's score")
    parser.add_argument("--outputs", type=Path, help="the outputs.npz of the port's --save-outputs")
    parser.add_argument("--batch", type=Path, help="the batch that the port folded")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--check-native", type=Path, metavar="FOLDER", help="a native Boltz-2 seed folder")
    args = parser.parse_args(argv)
    if args.check_native is not None:
        rows = check_native_boltz2(args.check_native)
        print(f"stop rule 2 holds on {args.check_native}: {rows}")
        return 0
    if None in (args.outputs, args.batch, args.out):
        parser.error("give --outputs, --batch and --out, or --check-native")
    record = rank_boltz2(args.outputs, args.batch, args.out)
    print(" ".join(f"{sample['ranking_score']:.6f}" for sample in record["samples"]), "->", args.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
