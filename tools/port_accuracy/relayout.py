"""Put a native reference run's files of one seed into the Tier 3 scorer's layout.

Each native program writes its samples in its own layout and names. The scorer reads a run folder with one
``<name>_ranking_scores.csv`` and one ``seed-<s>_sample-<i>/<name>_seed-<s>_sample-<i>_model.cif`` per sample
(``benchmarks/accuracy/score_structures.py:360-403``). This script finds the native files of one seed, copies each
structure into that layout, and adds the native ranking score of each sample to the CSV:

- Boltz-2: ``<stem>_model_<k>.cif`` and ``confidence_<stem>_model_<k>.json``, named by rank
  (``benchmarks-models/boltz2/src/boltz/data/write/writer.py:74-76,159-169,183-215``). Sample ``k`` takes rank ``k``,
  and the score is ``confidence_score``.
- OpenFold3 0.4.3: ``<query>/seed_<s>/<query>_seed_<s>_sample_<i>_model.cif`` and
  ``_confidences_aggregated.json``, with ``i`` from 1 (openfold3/core/runners/writer.py:233-262 in 0.4.3). Sample
  ``i - 1``, and the score is ``sample_ranking_score``. The writer's default format is PDB
  (openfold3/core/runners/writer.py:85 in 0.4.3), so the reference's runner YAML must set
  ``output_writer_settings.structure_format: cif``, as the Tier 2 runner does (``tools/openfold3_reference/p2.py:88``).
  The ranking check of stop rule 2 also needs ``write_features`` and ``write_latent_outputs`` there. A seed of PDB
  files refuses by name.
- OpenDDE: ``<name>/seed_<s>/predictions/<name>_sample_<k>.cif`` and ``<name>_summary_confidence_sample_<k>.json``
  (``benchmarks-models/opendde/runner/dumper.py:134,256,325``). Sample ``k``, and the score is ``ranking_score``.

The native files stay where they are, and ``--link`` makes hard links instead of copies::

    uv run python tools/port_accuracy/relayout.py --program boltz2 --native-dir <the seed's output folder> \\
        --seed 1 --name 7z1q --out <ROOT>/official/<id>/7z1q

The job script of the test (``benchmarks/accuracy/port_accuracy.sh``, hook 4) names the pair and the raw folder
``RAW = ACC_ROOT/official/<id>/raw``, which holds ``seed-<s>/`` for each seed. Its relayout replaces a partial
``OUT/NAME/`` from a cut job, puts every seed there and writes the ranking CSV last. Its check of one seed exits 0
when the seed holds 5 structures with finite coordinates and finite scores, 4 on a non-finite coordinate and 1
otherwise, with the reason last::

    python tools/port_accuracy/relayout.py --pair boltz2 --name 7z1q --raw RAW --seeds 1 2 3 4 5 --out-dir OUT
    python tools/port_accuracy/relayout.py --check --pair boltz2 --name 7z1q --raw RAW --seed 1
"""

import argparse
import json
import math
import os
import re
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.port_accuracy import contract  # noqa: E402
from tools.port_accuracy.rank import append_ranking_csv  # noqa: E402
from tools.port_accuracy.write_samples import positions, seeds_of  # noqa: E402
from tools.tier2_reference.inputs import sha256  # noqa: E402

SAMPLES = 5   # the samples of each seed (the gate's Settings)


class NonFinite(ValueError):
    """A native structure with a non-finite coordinate (stop rule 7)."""


def native_files(program, folder, name, seed):
    """``[(sample, structure file, confidence file, score key)]`` of one seed's native output folder."""
    folder = Path(folder)
    if program == "boltz2":
        pattern, key = re.compile(rf"^{re.escape(name)}_model_(\d+)\.cif$"), "confidence_score"
        found = [(int(m.group(1)), path, path.with_name(f"confidence_{name}_model_{m.group(1)}.json"))
                 for path in folder.rglob(f"{name}_model_*.cif") if (m := pattern.match(path.name))]
    elif program == "openfold3-p2":
        pattern, key = re.compile(rf"^{re.escape(name)}_seed_(\d+)_sample_(\d+)_model\.cif$"), "sample_ranking_score"
        found = []
        for path in folder.rglob(f"{name}_seed_*_sample_*_model.cif"):
            if (m := pattern.match(path.name)) is None:
                continue
            if int(m.group(1)) != seed or path.parent.name != f"seed_{seed}":
                raise ValueError(f"{path} belongs to another seed than {seed}")
            found.append((int(m.group(2)) - 1, path,
                          path.with_name(path.name.replace("_model.cif", "_confidences_aggregated.json"))))
    elif program == "opendde":
        pattern, key = re.compile(rf"^{re.escape(name)}_sample_(\d+)\.cif$"), "ranking_score"
        found = []
        for path in folder.rglob(f"{name}_sample_*.cif"):
            if (m := pattern.match(path.name)) is None:
                continue
            if path.parent.parent.name != f"seed_{seed}":
                raise ValueError(f"{path} belongs to another seed than {seed}")
            found.append((int(m.group(1)), path, path.with_name(f"{name}_summary_confidence_sample_{m.group(1)}.json")))
    else:
        raise ValueError(f"no native layout for {program}")
    return [(sample, cif, confidence, key) for sample, cif, confidence in sorted(found)]


def relayout(program, native_dir, seed, name, out, *, link=False, samples=SAMPLES, write_csv=True):
    """Copy (or link) one seed's native files into the scorer's layout, and return the record of the move.
    ``write_csv=False`` leaves the ranking CSV to the caller, which writes it after every seed."""
    out = Path(out)
    found = native_files(program, native_dir, name, seed)
    if [sample for sample, *_ in found] != list(range(samples)):
        pdb = sorted(Path(native_dir).rglob(f"{name}_seed_*_sample_*_model.pdb")) if program == "openfold3-p2" else []
        hint = (f"; it holds {len(pdb)} PDB files, so the runner YAML must set "
                "output_writer_settings.structure_format: cif") if pdb else ""
        raise ValueError(f"{native_dir}: samples {[sample for sample, *_ in found]}, not 0 to {samples - 1}{hint}")
    csv_path = out / f"{name}_ranking_scores.csv"
    if seed in seeds_of(csv_path) or list(out.glob(f"seed-{seed}_sample-*")):
        raise ValueError(f"{out} holds seed {seed} already")
    scores, files = [], []
    for sample, cif, confidence, key in found:
        scores.append(float(json.loads(confidence.read_text())[key]))
        target = out / f"seed-{seed}_sample-{sample}" / f"{name}_seed-{seed}_sample-{sample}_model.cif"
        target.parent.mkdir(parents=True)
        os.link(cif, target) if link else shutil.copyfile(cif, target)
        files.append({"sample": sample, "source": str(cif), "destination": str(target), "sha256": sha256(target),
                      "confidence": str(confidence), "score_key": key, "ranking_score": scores[-1]})
    if write_csv:
        append_ranking_csv(csv_path, seed, scores)
    record = {"program": program, "seed": seed, "name": name, "native_dir": str(Path(native_dir).resolve()),
              "linked": link, "files": files, "ranking_csv": str(csv_path)}
    (out / f"relayout_seed-{seed}.json").write_text(json.dumps(record, indent=1) + "\n")
    return record


def check_seed(program, native_dir, name, seed, samples=SAMPLES):
    """Refuse a seed's native folder without ``samples`` structures, each with a finite ranking score in its
    confidence file and finite coordinates. A non-finite coordinate raises ``NonFinite``."""
    found = native_files(program, native_dir, name, seed)
    if [sample for sample, *_ in found] != list(range(samples)):
        raise ValueError(f"{native_dir}: samples {[sample for sample, *_ in found]}, not 0 to {samples - 1}")
    for _, structure, confidence, key in found:
        if not confidence.is_file():
            raise ValueError(f"{structure} has no confidence file {confidence.name}")
        if not math.isfinite(float(json.loads(confidence.read_text())[key])):
            raise ValueError(f"{confidence}: {key} is not finite")
        if not np.isfinite(positions(program, structure, None)).all():
            raise NonFinite(f"{structure}: a non-finite coordinate")
    return found


def harness(argv):
    """The job script's forms (``benchmarks/accuracy/port_accuracy.sh``, hook 4 and its check)."""
    parser = argparse.ArgumentParser(description="hook 4 of benchmarks/accuracy/port_accuracy.sh")
    parser.add_argument("--pair", required=True, choices=sorted(contract.PAIR_PROGRAM))
    parser.add_argument("--name", required=True, help="the input's name, which the native files carry")
    parser.add_argument("--raw", type=Path, required=True, help="ACC_ROOT/official/<id>/raw, with seed-<s>/")
    parser.add_argument("--check", action="store_true", help="check one seed's native output, --seed")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--seeds", type=int, nargs="+")
    parser.add_argument("--out-dir", type=Path, help="ACC_ROOT/official/<id>; the files go to OUT/NAME/")
    parser.add_argument("--link", action="store_true", help="hard links instead of copies")
    args = parser.parse_args(argv)
    program = contract.program_of(args.pair)
    if args.check:
        if args.seed is None or args.seeds or args.out_dir:
            parser.error("--check takes one --seed and no --seeds or --out-dir")
        # exit 0, 4 on a non-finite coordinate, 1 on any other fault, with the reason last: the script reads it
        try:
            found = check_seed(program, args.raw / f"seed-{args.seed}", args.name, args.seed)
        except NonFinite as error:
            print(error, flush=True)
            return 4
        except Exception as error:  # noqa: BLE001 - every other fault of the native output is exit 1
            print(f"{type(error).__name__}: {error}", flush=True)
            return 1
        print(f"seed {args.seed}: {len(found)} samples, finite", flush=True)
        return 0
    if not args.seeds or args.out_dir is None or args.seed is not None:
        parser.error("the relayout takes --seeds and --out-dir")
    out = args.out_dir / args.name
    shutil.rmtree(out, ignore_errors=True)   # a job cut during the write left a partial folder
    records = [relayout(program, args.raw / f"seed-{seed}", seed, args.name, out, link=args.link, write_csv=False)
               for seed in args.seeds]
    csv_path = out / f"{args.name}_ranking_scores.csv"
    for record in records:   # the CSV last: the job script reads it as the end of the write
        append_ranking_csv(csv_path, record["seed"], [entry["ranking_score"] for entry in record["files"]])
    print(f"seeds {' '.join(map(str, args.seeds))}: {sum(len(r['files']) for r in records)} samples -> {csv_path}",
          flush=True)
    return 0


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if "--pair" in argv:
        return harness(argv)
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--program", required=True, choices=("boltz2", "openfold3-p2", "opendde"))
    parser.add_argument("--native-dir", type=Path, required=True, help="the native output folder of one seed")
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--name", required=True, help="the input's name, which the native files carry")
    parser.add_argument("--out", type=Path, required=True, help="the run folder <ROOT>/official/<id>/<name>")
    parser.add_argument("--link", action="store_true", help="hard links instead of copies")
    parser.add_argument("--samples", type=int, default=SAMPLES)
    args = parser.parse_args(argv)
    record = relayout(args.program, args.native_dir, args.seed, args.name, args.out, link=args.link,
                      samples=args.samples)
    print(f"seed {args.seed}: {len(record['files'])} samples -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(contract.run(main))
