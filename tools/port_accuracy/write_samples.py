"""Write the port's samples of one seed as mmCIF files in the Tier 3 scorer's layout.

The template is a native file of the same converted input, as the relayout put it in the reference's run folder
(``tools/port_accuracy/relayout.py``). Both programs of a pair read one featurised batch, so the native writer's rows
are the batch's real atoms in the batch's order (the gate note 07-port-accuracy, Builder work item 3). This script
puts the port's coordinates of each sample into a copy of that file (``tools/port_accuracy/cif.py``), and the port's
per-atom pLDDT of ``ranking.json`` into its B-factor column, as each native writer does. The template's own B-factors
hold the reference's pLDDT, so a ``ranking.json`` without a pLDDT refuses. It writes::

    <out>/seed-<s>_sample-<i>/<name>_seed-<s>_sample-<i>_model.cif     for each sample i, from 0
    <out>/<name>_ranking_scores.csv                                   one row per sample, added for each seed
    <out>/write_seed-<s>.json                                          the files, their SHA-256 and the inputs

``<out>`` is the run folder ``<ROOT>/streamfold/<id>/<name>`` that ``score_structures.py`` reads
(``benchmarks/accuracy/score_structures.py:360-403``)::

    uv run python tools/port_accuracy/write_samples.py --program opendde --template <reference CIF> \\
        --batch <batch/<id>.npz> --outputs <port outputs.npz> --ranking ranking.json --seed 1 --name 7z1q --out <dir>

Before it writes, the script checks that row i of the template is atom i of the batch (``check_atoms``): the atom
name of each row equals the batch's ``ref_atom_name_chars``, the chain changes at the same rows as the asym id of the
atoms' tokens, and no token spans two residues of the template. The smoke runs this check alone, with no outputs and
no ranking, on a native CIF and the batch of the same input::

    uv run python tools/port_accuracy/write_samples.py --program opendde --template <native CIF> \
        --batch <batch/<id>.npz> --check-atoms

For the OpenDDE port, the script first rebuilds each off-bond OXT atom of a protein chain's C terminus, as native
OpenDDE does before it writes (``tools/port_accuracy/oxt.py``), and the record names the count of each sample. The
other programs' coordinates go into the file as saved.

``--outputs`` may also name a native CIF, whose coordinates then go through the same rewrite. That tests the rewrite
only, as the rows and the coordinates then come from one file. A second proof needs a GPU run: US-align one port
sample written here with the native sample of the same seed.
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
from tools.port_accuracy import oxt  # noqa: E402
from tools.port_accuracy.cif import COORDINATES, rewrite_atom_site, same_atoms, scorer  # noqa: E402
from tools.port_accuracy.rank import append_ranking_csv, read_ranking  # noqa: E402

POSITIONS = "diffusion_samples/atom_positions"   # every port driver saves its samples under this name
# The batch's mask of real atoms: Boltz-2 pads its atoms (benchmarks-models/boltz2/src/boltz/data/write/writer.py:102-108),
# OpenFold3's batch marks its atoms (tools/parity/openfold3/bench_batch.py:87), and OpenDDE's batch holds no padding.
ATOM_MASKS = {"boltz2": "feat/atom_pad_mask", "openfold3-p2": "atom_mask", "opendde": None}
# The batch's atom names, each atom's token and each token's chain. Every native featuriser encodes a name as 4
# characters of ord(c) - 32, one-hot over 64 (benchmarks-models/boltz2/src/boltz/data/feature/featurizerv2.py:38-54,
# benchmarks-models/opendde/opendde/data/core/featurizer.py:108), and each port reads the same key
# (src/models/boltz2/atom_attention.py:116, src/models/openfold3/atom_attention.py:265,
# src/models/opendde/atom_attention.py:182). Boltz-2's atom_to_token is one-hot over the tokens.
ATOM_KEYS = {"boltz2": ("feat/ref_atom_name_chars", "feat/atom_to_token", "feat/asym_id"),
             "openfold3-p2": ("ref_atom_name_chars", "atom_to_token_index", "asym_id"),
             "opendde": ("feat/ref_atom_name_chars", "feat/atom_to_token_idx", "feat/asym_id")}


def batch_atoms(program, batch):
    """The batch's real atoms in its order: each atom's name, token and the token's asym id."""
    names_key, token_key, asym_key = ATOM_KEYS[program]
    with np.load(batch) as data:
        chars = np.asarray(data[names_key]).reshape(-1, 4, 64).argmax(-1)
        asym = np.asarray(data[asym_key]).reshape(-1)
        real = None if ATOM_MASKS[program] is None else np.asarray(data[ATOM_MASKS[program]]).reshape(-1).astype(bool)
        if program == "boltz2" and "feat/atom_to_token_idx" in data.files:
            token = np.asarray(data["feat/atom_to_token_idx"]).reshape(-1)
        else:
            raw_tok = np.asarray(data[token_key])
            token = raw_tok.reshape(-1, raw_tok.shape[-1]).argmax(-1) if program == "boltz2" else raw_tok.reshape(-1)
    names = ["".join(chr(int(c) + 32) for c in row).strip() for row in chars]
    if real is not None:
        names, token = [name for name, keep in zip(names, real, strict=True) if keep], token[real]
    return names, token, asym[token]


def check_atoms(program, text, batch):
    """Refuse a template whose rows are not the batch's atoms in the batch's order, and return the atom count.

    Row i must carry the name of atom i, the chain must change at the same rows as the asym id of the atoms' tokens,
    and two atoms of one token must lie in one residue of the template. The chain IDs may differ, as only the
    boundaries compare.
    """
    names, token, asym = batch_atoms(program, batch)
    columns, rows = scorer().atom_site(text)
    if len(rows) != len(names):
        raise ValueError(f"the template holds {len(rows)} atoms, the batch {len(names)}")
    label = {key: [row[columns.index(f"label_{key}")] for row in rows] for key in ("atom_id", "asym_id", "seq_id")}
    wrong = [i for i, name in enumerate(names) if label["atom_id"][i][:4] != name]
    if wrong:
        i = wrong[0]
        raise ValueError(f"{len(wrong)} template rows name another atom than the batch, first row {i}: "
                         f"{label['atom_id'][i]!r} in the template, {names[i]!r} in the batch")
    chain_cif = [label["asym_id"][i] != label["asym_id"][i + 1] for i in range(len(rows) - 1)]
    chain_batch = (asym[1:] != asym[:-1]).tolist()
    if chain_cif != chain_batch:
        i = next(i for i, (a, b) in enumerate(zip(chain_cif, chain_batch, strict=True)) if a != b)
        raise ValueError(f"the chains of the template and the batch change at different rows, first after row {i}")
    residue = list(zip(label["asym_id"], label["seq_id"], strict=True))
    split = [i for i in range(len(rows) - 1) if token[i] == token[i + 1] and residue[i] != residue[i + 1]]
    if split:
        raise ValueError(f"{len(split)} tokens of the batch span two residues of the template, first after row "
                         f"{split[0]}")
    return len(rows)


def positions(program, outputs, batch):
    """The port's coordinates [samples, real atoms, 3] in the batch's order, or a native file's [1, atoms, 3]."""
    if Path(outputs).suffix in (".cif", ".zst"):
        columns, rows = scorer().atom_site(scorer().read_text(Path(outputs)))
        index = [columns.index(name) for name in COORDINATES]
        return np.array([[[float(row[i]) for i in index] for row in rows]])
    with np.load(outputs) as data:
        xyz = np.asarray(data[POSITIONS], dtype=np.float64)
    xyz = xyz.reshape(-1, *xyz.shape[-2:])
    key = ATOM_MASKS[program]
    if key is not None:
        with np.load(batch) as data:
            real = np.asarray(data[key]).reshape(-1).astype(bool)
        if real.size != xyz.shape[1]:
            raise ValueError(f"the batch masks {real.size} atoms, the outputs hold {xyz.shape[1]}")
        xyz = xyz[:, real]
    return xyz


def seeds_of(path):
    if not Path(path).is_file():
        return set()
    with Path(path).open(newline="") as handle:
        return {int(row["seed"]) for row in csv.DictReader(handle)}


def write_seed(program, template, batch, outputs, ranking, seed, name, out, *, write_csv=True):
    """Write one seed's samples, and return the record of ``write_seed-<s>.json``. ``write_csv=False`` leaves the
    ranking CSV to the caller, which writes it after every seed (``tools/port_accuracy/write_port.py``)."""
    out = Path(out)
    csv_path = out / f"{name}_ranking_scores.csv"
    if seed in seeds_of(csv_path) or list(out.glob(f"seed-{seed}_sample-*")):
        raise ValueError(f"{out} holds seed {seed} already")
    record, plddt = read_ranking(ranking)
    if record["program"] != program:
        raise ValueError(f"{ranking} ranks {record['program']}, not {program}")
    samples = sorted(record["samples"], key=lambda sample: sample["sample"])
    xyz = positions(program, outputs, batch)
    if [sample["sample"] for sample in samples] != list(range(len(xyz))) or plddt.shape[0] != len(xyz):
        raise ValueError(f"{len(xyz)} samples of coordinates, {len(samples)} ranked and {plddt.shape[0]} of pLDDT")
    if plddt.shape[1] != xyz.shape[1]:
        raise ValueError(f"the pLDDT covers {plddt.shape[1]} atoms, the coordinates {xyz.shape[1]}")
    if not np.isfinite(xyz).all():
        raise ValueError("non-finite coordinates (stop rule 7)")
    text = scorer().read_text(Path(template))
    check_atoms(program, text, batch)
    repaired = None
    if program == "opendde":   # native rebuilds an off-bond OXT before it writes (tools/port_accuracy/oxt.py)
        inputs = oxt.inputs_of(batch, batch_atoms(program, batch)[0])
        repaired = [oxt.repair(sample, **inputs) for sample in xyz]
    files = {}
    for i in range(len(xyz)):
        path = out / f"seed-{seed}_sample-{i}" / f"{name}_seed-{seed}_sample-{i}_model.cif"
        path.parent.mkdir(parents=True)
        written = rewrite_atom_site(text, xyz[i], plddt[i])
        if same_atoms(text, written):
            raise RuntimeError(f"{path}: the rewrite changed more than the coordinates and B-factors")
        path.write_text(written)
        files[str(path)] = sha256(path)
    if write_csv:
        append_ranking_csv(csv_path, seed, [sample["ranking_score"] for sample in samples])
    result = {"program": program, "seed": seed, "name": name, "atoms": int(xyz.shape[1]), "samples": len(xyz),
              "template": str(template), "template_sha256": sha256(template), "batch": str(batch),
              "batch_sha256": sha256(batch), "outputs": str(outputs), "outputs_sha256": sha256(outputs),
              "ranking": str(ranking), "ranking_sha256": sha256(ranking), "files": files,
              "ranking_csv": str(csv_path), "scores": [sample["ranking_score"] for sample in samples]}
    if repaired is not None:
        result["oxt_repaired"] = repaired
    (out / f"write_seed-{seed}.json").write_text(json.dumps(result, indent=1) + "\n")
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--program", required=True, choices=sorted(ATOM_MASKS))
    parser.add_argument("--template", type=Path, required=True, help="a native CIF of the same converted input")
    parser.add_argument("--batch", type=Path, required=True, help="the batch that the port folded")
    parser.add_argument("--check-atoms", action="store_true",
                        help="only check that the template's rows are the batch's atoms, and write nothing")
    parser.add_argument("--outputs", type=Path, help="the port's saved outputs of this seed")
    parser.add_argument("--ranking", type=Path, help="the ranking.json of these outputs")
    parser.add_argument("--seed", type=int)
    parser.add_argument("--name", help="the name of the run's files, the fold input's name")
    parser.add_argument("--out", type=Path, help="the run folder <ROOT>/streamfold/<id>/<name>")
    args = parser.parse_args(argv)
    if args.check_atoms:
        atoms = check_atoms(args.program, scorer().read_text(args.template), args.batch)
        print(f"{args.template}: {atoms} rows are the atoms of {args.batch} in its order", flush=True)
        return 0
    missing = [name for name in ("outputs", "ranking", "seed", "name", "out") if getattr(args, name) is None]
    if missing:
        parser.error("a write needs --" + ", --".join(missing))
    result = write_seed(args.program, args.template, args.batch, args.outputs, args.ranking, args.seed, args.name,
                        args.out)
    print(f"seed {args.seed}: {result['samples']} samples of {result['atoms']} atoms -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
