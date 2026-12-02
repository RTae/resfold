"""The port writer hook of the port accuracy job script: the port's samples of every seed as the scorer reads them.

The job script (``benchmarks/accuracy/port_accuracy.sh``, hook 3) runs this file with the pair's native python once every
seed of the port has its saved outputs::

    python tools/port_accuracy/write_port.py --pair boltz2 --name 7z1q --inputs <inputs> --weights-dir W \\
        --raw ACC_ROOT/streamfold/<id>/raw --seeds 1 2 3 4 5 --reference ACC_ROOT/official/<id> \\
        --out-dir ACC_ROOT/streamfold/<id>

The template of every written file is the reference's own structure of the same converted input, as hook 4 put it in
the reference's run folder (``REF/NAME/seed-<s>_sample-0/NAME_seed-<s>_sample-0_model.cif``, the first in sorted
order). So the hook refuses (exit 2) until the reference of the target is written. For each seed it ranks the port's
samples with the native summary function (stop rule 2) into ``OUT/NAME/ranking_seed-<s>.json``: in this process for
Boltz-2 (``tools/port_accuracy/rank.py``), and with ``tools/parity/<pair>/rank.py`` as a child of the same python for
OpenFold3 and OpenDDE, with the asset paths of ``tools/port_accuracy/batch.py``. Then it writes the seed's samples
(``tools/port_accuracy/write_samples.py``). The hook replaces a partial ``OUT/NAME/`` from a cut job, and it writes
``OUT/NAME/NAME_ranking_scores.csv`` last, after every seed: the job script reads that file as the end of the write.
OpenFold3's ranker builds the native runner and loads the checkpoint on the CPU (``tools/parity/openfold3/rank.py:98-102``,
``tools/parity/openfold3/_common.py:516,553-554``), and its cache is ``ACC_ROOT/cache/openfold3_rank``.
"""

import argparse
import shutil
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.port_accuracy import batch, contract, rank, write_samples  # noqa: E402


def template_of(reference, name):
    """The reference's relayouted structure of seed-<s>_sample-0, the first in sorted order."""
    found = sorted(Path(reference, name).glob(f"seed-*_sample-0/{name}_seed-*_sample-0_model.cif"))
    if not found or not (Path(reference, name) / f"{name}_ranking_scores.csv").is_file():
        raise ValueError(f"the reference run of {name} is not written in {reference}; run its relayout first")
    return found[0]


def rank_seed(pair, batch_file, outputs, ranking, weights_dir, cache):
    """Rank one seed's samples with the pair's native summary function into ``ranking``."""
    if pair == "boltz2":
        return rank.rank_boltz2(outputs, batch_file, ranking)
    argv = [sys.executable, str(REPO / "tools" / "parity" / pair / "rank.py"), "--batch", str(batch_file),
            "--outputs", str(outputs), "--out", str(ranking)]
    code, last = batch.run(argv, batch.child_env(batch.native_env(pair, weights_dir, cache)), REPO)
    if code != 0:
        if last.startswith("ValueError: "):
            raise ValueError(last.removeprefix("ValueError: "))
        raise RuntimeError(f"tools/parity/{pair}/rank.py exited {code}: {last}")
    return None


def write_port(pair, name, inputs, weights_dir, raw, seeds, reference, out_dir):
    program = contract.program_of(pair)
    batch_file = Path(inputs) / "batch.npz"
    if not batch_file.is_file():
        raise ValueError(f"{inputs} holds no batch.npz")
    template = template_of(reference, name)
    outputs = {seed: Path(raw) / f"{name}_seed-{seed}_output.npz" for seed in seeds}
    missing = [str(path) for path in outputs.values() if not path.is_file()]
    if missing:
        raise ValueError(f"no saved outputs {', '.join(missing)}")
    out = Path(out_dir) / name
    shutil.rmtree(out, ignore_errors=True)   # a job cut during the write left a partial folder
    out.mkdir(parents=True)
    cache = Path(out_dir).resolve().parent.parent / "cache" / "openfold3_rank"
    records = []
    for seed in seeds:
        ranking = out / f"ranking_seed-{seed}.json"
        rank_seed(pair, batch_file, outputs[seed], ranking, weights_dir, cache)
        records.append(write_samples.write_seed(program, template, batch_file, outputs[seed], ranking, seed, name, out,
                                                write_csv=False))
        print(f"seed {seed}: {records[-1]['samples']} samples of {records[-1]['atoms']} atoms", flush=True)
    csv_path = out / f"{name}_ranking_scores.csv"
    for record in records:   # the CSV last: the job script reads it as the end of the write
        rank.append_ranking_csv(csv_path, record["seed"], record["scores"])
    return csv_path


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pair", required=True, choices=sorted(contract.PAIR_PROGRAM))
    parser.add_argument("--name", required=True, help="the target's ID in lower case, the name of every file")
    parser.add_argument("--inputs", type=Path, required=True, help="the pair's input folder, with batch.npz")
    parser.add_argument("--weights-dir", type=Path, required=True, help="the pair's weights and assets, W")
    parser.add_argument("--raw", type=Path, required=True, help="ACC_ROOT/streamfold/<id>/raw")
    parser.add_argument("--seeds", type=int, nargs="+", required=True)
    parser.add_argument("--reference", type=Path, required=True, help="ACC_ROOT/official/<id>, written by hook 4")
    parser.add_argument("--out-dir", type=Path, required=True, help="ACC_ROOT/streamfold/<id>")
    args = parser.parse_args(argv)
    csv_path = write_port(args.pair, args.name, args.inputs, args.weights_dir, args.raw, args.seeds, args.reference,
                          args.out_dir)
    print(f"seeds {' '.join(map(str, args.seeds))} -> {csv_path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(contract.run(main))
