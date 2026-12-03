"""Convert a Tier 3 fold input into the native inputs of the port accuracy test.

A Tier 3 fold input is an AF3 fold input of dialect ``alphafold3``, version 4, with ColabFold's alignments inline
(the gate note 07-port-accuracy, Inputs and the target set). This module writes, for each target, the input of each
native program of the test, each in a folder of its own with its alignment files and a record ``metadata.json``:

- ``boltz2/<name>.yaml``: Boltz's version-1 schema, written as JSON, which is also YAML
  (``tools/tier2_reference/inputs.py:58-61``). Boltz-2 names its outputs by the file's stem.
- ``openfold3-p2/query.json``: OpenFold3 0.4.3's query, with ``use_paired_msas`` off
  (``tools/tier2_reference/inputs.py:64-74``) and one folder per entity, as the pipeline names an entity's alignment
  by its folder (``tools/parity/openfold3/batch.py:100-106``).
- ``opendde/input.json``: OpenDDE's job list, with ``id`` lists, ``CCD_`` prefixes and ``ion`` entities
  (``benchmarks-models/opendde/docs/infer_json_format.md``).

Each protein entity gets one A3M file, the bytes of its fold input's ``unpairedMsa``, query row first. The paired rows
stay out of every program, by the owner's answer (gate, Read-back). The record counts them. Chain IDs pass through
unchanged, as all three programs honour explicit IDs and the scorer maps chains by them. An ion is a ligand entity
whose one CCD code the target's ``ions_kept`` lists in ``bench_v2_targets.csv``.

The converter refuses bonds, a ligand of several components or a SMILES string, templates, user CCD entries, an RNA
alignment beyond its query row, and an input whose chain count differs from the targets CSV. Each refusal is a
``ValueError`` that names the target and the reason (stop rule 1)::

    uv run python tools/port_accuracy/convert.py --fold-inputs <dir> --out <root> --ids 7Z1Q 8G6P

The job script of the test (``benchmarks/accuracy/port_accuracy.sh``, hook 1) converts one target for one pair into the
pair's input folder, with the files named by the target's ID in lower case, and exits 2 on a refusal with the reason
last (``tools/port_accuracy/contract.py``)::

    python tools/port_accuracy/convert.py --pair boltz2 --fold-input <dir>/7z1q.json --out-dir <inputs>/7Z1Q/boltz2

The module uses the standard library only, but it imports the Tier 2 source pins
(``tools/tier2_reference/sources.py``), which need Python 3.10 or later. So run it with the checkout's uv
environment, as above.
"""

import argparse
import csv
import hashlib
import json
import string
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.hashing import sha256  # noqa: E402
from tools.port_accuracy.contract import PAIR_PROGRAM, program_of, run  # noqa: E402

TARGETS_CSV = REPO / "benchmarks/figures/data/streamfold/bench_v2_targets.csv"
PROGRAMS = ("boltz2", "openfold3-p2")
INPUT_FILES = {"boltz2": "{name}.yaml", "openfold3-p2": "query.json"}
POLYMERS = ("protein", "dna", "rna")
NATIVE_SOURCES = {
    "boltz2": {"release": "v2.2.1", "url": "https://github.com/jwohlwend/boltz.git", "model": "boltz2"},
    "openfold3-p2": {"release": "0.4.3", "url": "https://github.com/aqlaboratory/openfold-3.git",
                     "model": "of3-p2-155k.pt"},
}


def records(a3m):
    """The (header, sequence) records of an A3M text. A sequence may run over several lines."""
    found = []
    for line in a3m.splitlines():
        if line.startswith(">"):
            found.append([line, ""])
        elif line.strip() and not line.startswith("#"):
            if not found:
                raise ValueError("an A3M text must start with a header")
            found[-1][1] += line.strip()
    return [tuple(record) for record in found]


LOWER_CASE = str.maketrans("", "", string.ascii_lowercase)


def boltz2_key(row):
    """Boltz-2's key of a repeat: the row without gaps, in capitals
    (benchmarks-models/boltz2/src/boltz/data/parse/a3m.py:57-61)."""
    return row.replace("-", "").upper()


def opendde_key(row):
    """OpenDDE's key of a repeat: the row without its insertions, which A3M writes in lower case, gaps kept
    (benchmarks-models/opendde/opendde/data/msa/msa_utils.py:162-174)."""
    return row.translate(LOWER_CASE)


def unique_rows(a3m, key=boltz2_key):
    """The rows of an A3M text without repeats by ``key``, the first copy kept. The query row counts."""
    seen = {}
    for _, row in records(a3m):
        seen.setdefault(key(row), row)
    return list(seen.values())


def query_row(row):
    """A row's residues on the query: no gaps and no insertions, which A3M writes in lower case."""
    return "".join(letter for letter in row if letter != "-" and not letter.islower())


def ions_of(text):
    """The ion codes of a ``ions_kept`` cell, such as ``ZN x1; K x2``."""
    return {part.split()[0] for part in text.split(";") if part.strip()}


def target_row(target, path=TARGETS_CSV):
    with Path(path).open(newline="") as handle:
        for row in csv.DictReader(handle):
            if row["pdb_id"].upper() == target.upper():
                return row
    raise ValueError(f"{target}: not in {path}")


def as_list(value):
    return [value] if isinstance(value, str) else list(value)


def refuse(target, fold):
    """Refuse an input that the three native formats cannot carry, or that the test leaves out."""
    if fold.get("dialect") != "alphafold3" or fold.get("version") != 4:
        raise ValueError(f"{target}: expected an alphafold3 fold input of version 4")
    if fold.get("bondedAtomPairs"):
        raise ValueError(f"{target}: the input has bonds, which OpenFold3's query cannot carry")
    if fold.get("userCCD") or fold.get("userCCDPath"):
        raise ValueError(f"{target}: the input defines its own CCD entries")
    for entry in fold["sequences"]:
        if len(entry) != 1 or next(iter(entry)) not in (*POLYMERS, "ligand"):
            raise ValueError(f"{target}: an entity of kind {sorted(entry)} is not protein, dna, rna or ligand")
        kind, entity = next(iter(entry.items()))
        if kind == "ligand" and ("smiles" in entity or len(entity.get("ccdCodes") or []) != 1):
            raise ValueError(f"{target}: ligand {entity['id']} is not one CCD component")
        if entity.get("templates"):
            raise ValueError(f"{target}: entity {entity['id']} has templates")
        if entity.get("unpairedMsaPath") or entity.get("pairedMsaPath"):
            raise ValueError(f"{target}: entity {entity['id']} names an alignment file, not an inline alignment")


def modifications(kind, entity):
    """``[[1-based position, CCD code]]`` of a polymer entity."""
    if kind == "protein":
        return [[int(mod["ptmPosition"]), mod["ptmType"]] for mod in entity.get("modifications") or []]
    return [[int(mod["basePosition"]), mod["modificationType"]] for mod in entity.get("modifications") or []]


def entities(target, fold, row):
    """One record per entity of the fold input: its kind (protein, dna, rna, ligand or ion), IDs, sequence,
    modifications, CCD code and the alignment texts."""
    ions = ions_of(row.get("ions_kept") or "")
    found = []
    for entry in fold["sequences"]:
        kind, entity = next(iter(entry.items()))
        item = {"kind": kind, "ids": as_list(entity["id"]), "sequence": entity.get("sequence"),
                "modifications": modifications(kind, entity) if kind in POLYMERS else [], "ccd": None,
                "unpaired": entity.get("unpairedMsa") or "", "paired": entity.get("pairedMsa") or ""}
        if kind == "ligand":
            item["ccd"] = entity["ccdCodes"][0]
            item["kind"] = "ion" if item["ccd"] in ions else "ligand"
        if kind == "protein":
            rows = records(item["unpaired"])
            if not rows or query_row(rows[0][1]) != item["sequence"]:
                raise ValueError(f"{target}: the alignment of {item['ids']} does not start with its query row")
        if kind == "rna" and len(records(item["unpaired"])) > 1:
            raise ValueError(f"{target}: RNA {item['ids']} has alignment rows beyond its query, which no input keeps")
        found.append(item)
    chains = [chain for item in found for chain in item["ids"]]
    if len(set(chains)) != len(chains):
        raise ValueError(f"{target}: a chain ID repeats")
    if row.get("n_fold_chains") and len(chains) != int(row["n_fold_chains"]):
        raise ValueError(f"{target}: {len(chains)} chains, the targets CSV lists {row['n_fold_chains']}")
    return found


def convert_boltz2(name, items, msa):
    sequences = []
    for item, path in zip(items, msa, strict=True):
        if item["kind"] in POLYMERS:
            entry = {"id": item["ids"], "sequence": item["sequence"]}
            if path is not None:
                entry["msa"] = str(path)
            if item["modifications"]:
                entry["modifications"] = [{"position": pos, "ccd": code} for pos, code in item["modifications"]]
            sequences.append({item["kind"]: entry})
        else:
            sequences.append({"ligand": {"id": item["ids"], "ccd": item["ccd"]}})
    return {"version": 1, "sequences": sequences}


def convert_openfold3(name, items, msa):
    chains = []
    for item, path in zip(items, msa, strict=True):
        chain = {"molecule_type": item["kind"] if item["kind"] in POLYMERS else "ligand", "chain_ids": item["ids"]}
        if item["kind"] in POLYMERS:
            chain["sequence"] = item["sequence"]
            if item["modifications"]:
                chain["non_canonical_residues"] = {str(pos): code for pos, code in item["modifications"]}
            if path is not None:
                chain["main_msa_file_paths"] = [str(path)]
        else:
            chain["ccd_codes"] = [item["ccd"]]
        chains.append(chain)
    return {"queries": {name: {"chains": chains, "use_msas": True, "use_main_msas": True, "use_paired_msas": False}}}


def convert_opendde(name, items, msa):
    sequences = []
    for item, path in zip(items, msa, strict=True):
        common = {"count": len(item["ids"]), "id": item["ids"]}
        if item["kind"] == "protein":
            entry = {"sequence": item["sequence"], **common}
            if item["modifications"]:
                entry["modifications"] = [{"ptmType": f"CCD_{code}", "ptmPosition": pos}
                                          for pos, code in item["modifications"]]
            entry["unpairedMsaPath"] = str(path)
            sequences.append({"proteinChain": entry})
        elif item["kind"] in ("dna", "rna"):
            entry = {"sequence": item["sequence"], **common}
            if item["modifications"]:
                entry["modifications"] = [{"modificationType": f"CCD_{code}", "basePosition": pos}
                                          for pos, code in item["modifications"]]
            sequences.append({f"{item['kind']}Sequence": entry})
        elif item["kind"] == "ion":
            sequences.append({"ion": {"ion": item["ccd"], **common}})
        else:
            sequences.append({"ligand": {"ligand": f"CCD_{item['ccd']}", **common}})
    return [{"name": name, "sequences": sequences}]


CONVERTERS = {"boltz2": convert_boltz2, "openfold3-p2": convert_openfold3, "opendde": convert_opendde}


def alignment_path(folder, program, item):
    """The A3M file of a protein entity, named by its first chain. OpenFold3 reads a file by its stem and an entity's
    alignment by its folder (tools/tier2_reference/inputs.py:28-30, tools/parity/openfold3/batch.py:100-106)."""
    if program == "openfold3-p2":
        return folder / item["ids"][0] / "colabfold_main.a3m"
    return folder / f"{item['ids'][0]}.a3m"


def write_program(target, name, program, items, folder, source, row):
    """Write one program's input and alignment files, and its record."""
    folder.mkdir(parents=True, exist_ok=True)
    msa, written = [], {}
    for index, item in enumerate(items):
        if item["kind"] != "protein":
            msa.append(None)
            continue
        twin = next((earlier for earlier in range(index) if items[earlier]["kind"] == "protein"
                     and items[earlier]["sequence"] == item["sequence"]), None)
        if twin is not None:
            # Boltz-2 refuses two entities of one sequence with different alignment files
            # (benchmarks-models/boltz2/src/boltz/data/parse/schema.py:1116-1124)
            if items[twin]["unpaired"] != item["unpaired"]:
                raise ValueError(f"{target}: entities {items[twin]['ids']} and {item['ids']} share a sequence, "
                                 "not an alignment")
            msa.append(msa[twin])
            continue
        path = alignment_path(folder, program, item)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(item["unpaired"])
        written[str(path)] = sha256(path)
        msa.append(path)
    path = folder / INPUT_FILES[program].format(name=name)
    path.write_text(json.dumps(CONVERTERS[program](name, items, msa), indent=2) + "\n")
    described = []
    for item, file in zip(items, msa, strict=True):
        text = item["unpaired"] if file is not None else ""
        described.append({
            "kind": item["kind"], "ids": item["ids"], "ccd": item["ccd"],
            "length": len(item["sequence"]) if item["sequence"] else None,
            "sequence_sha256": hashlib.sha256(item["sequence"].encode()).hexdigest() if item["sequence"] else None,
            "modifications": item["modifications"], "msa_file": None if file is None else str(file),
            "msa_sha256": None if file is None else written[str(file)],
            # every record counts, the query row too: all rows, and the rows without repeats by each program's key
            "msa_rows": len(records(text)),
            "msa_rows_unique_boltz2": len(unique_rows(text, boltz2_key)) if text else 0,
            "msa_rows_unique_opendde": len(unique_rows(text, opendde_key)) if text else 0,
            "paired_rows_dropped": len(records(item["paired"]))})
    chains = [chain for item in items for chain in item["ids"]]
    record = {"kind": "target", "target": target, "name": name, "program": program,
              "tokens": int(row["tokens"]), "tokens_polymer": int(row["tokens_polymer"]),
              "tokens_ligand": int(row["tokens_ligand"]), "chains": len(chains), "chain_ids": chains,
              "entities": described, "input_file": str(path), "input_sha256": sha256(path), "msa_files": written,
              "source": source, "native_source": NATIVE_SOURCES[program], "alignment": "unpaired", "templates": 0}
    (folder / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
    return record


def _polymer_only_row(target, fold):
    """Synthesize a targets-CSV-compatible row for clean polymer-only inputs absent from TARGETS_CSV."""
    if fold.get("bondedAtomPairs"):
        raise ValueError(f"{target}: not in {TARGETS_CSV} and holds bonds")
    total = 0
    chains = 0
    for entry in fold["sequences"]:
        kind, entity = next(iter(entry.items()))
        if kind not in POLYMERS:
            raise ValueError(f"{target}: not in {TARGETS_CSV}; fallback supports polymer-only inputs, got {kind}")
        if entity.get("modifications"):
            raise ValueError(f"{target}: not in {TARGETS_CSV} and polymer chain {entity['id']} has modifications")
        count = len(as_list(entity["id"]))
        total += len(entity["sequence"]) * count
        chains += count
    return {
        "pdb_id": target,
        "tokens": total,
        "tokens_polymer": total,
        "tokens_ligand": 0,
        "ions_kept": "",
        "n_bonds": 0,
        "n_fold_chains": chains,
    }


def _resolve_row(target, fold, targets_csv):
    is_default = targets_csv is None or Path(targets_csv) == TARGETS_CSV
    if targets_csv is not None and Path(targets_csv).is_file():
        try:
            return target_row(target, targets_csv)
        except ValueError:
            if not is_default:
                raise
            return _polymer_only_row(target, fold)
    if is_default:
        return _polymer_only_row(target, fold)
    return target_row(target, targets_csv)


def convert_one(fold_input, program, folder, targets_csv=TARGETS_CSV, name=None):
    """Convert one fold input into one program's ``folder``, and return its record. ``name`` names the files and
    defaults to the fold input's own name."""
    fold_input = Path(fold_input).resolve()
    fold = json.loads(fold_input.read_text())
    target = fold_input.stem.upper()
    refuse(target, fold)
    row = _resolve_row(target, fold, targets_csv)
    if int(row.get("n_bonds") or 0):
        raise ValueError(f"{target}: the targets CSV lists {row['n_bonds']} bonds")
    items = entities(target, fold, row)
    source = {"fold_input": str(fold_input), "sha256": sha256(fold_input)}
    return write_program(target, name or fold["name"], program, items, Path(folder).resolve(), source, row)


def convert(fold_input, out, targets_csv=TARGETS_CSV, programs=PROGRAMS):
    """Convert one fold input into ``<out>/<target>/<program>/`` for each program, and return the records."""
    target = Path(fold_input).stem.upper()
    return [convert_one(fold_input, program, Path(out).resolve() / target / program, targets_csv)
            for program in programs]


def check_record(folder):
    """The record of one converted program folder, after a check of every file's SHA-256."""
    record = json.loads((Path(folder) / "metadata.json").read_text())
    if record.get("kind") != "target":
        raise ValueError(f"{folder}: not a converted target")
    files = {record["input_file"]: record["input_sha256"], **record["msa_files"]}
    for path, digest in files.items():
        if sha256(path) != digest:
            raise ValueError(f"{path}: SHA-256 differs from its record")
    return record


def describe(record):
    return (f"{record['target']} {record['program']}: {record['chains']} chains, {record['tokens']} tokens, "
            f"{len(record['msa_files'])} alignment files -> {record['input_file']}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--fold-inputs", type=Path, help="the folder of the <id>.json fold inputs")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--targets-csv", type=Path, default=TARGETS_CSV)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--ids", nargs="+")
    group.add_argument("--list", type=Path, help="a file of target IDs, one per line")
    job = parser.add_argument_group("the job script's form (benchmarks/accuracy/port_accuracy.sh, hook 1)")
    job.add_argument("--pair", choices=sorted(PAIR_PROGRAM), help="one pair of the job script")
    job.add_argument("--fold-input", type=Path, help="one <id>.json fold input")
    job.add_argument("--out-dir", type=Path, help="the pair's input folder <inputs>")
    args = parser.parse_args(argv)
    many = [args.fold_inputs, args.out, args.ids, args.list]
    one = [args.pair, args.fold_input, args.out_dir]
    if any(value is not None for value in one):
        if None in one or any(value is not None for value in many):
            parser.error("the job script's form takes --pair, --fold-input and --out-dir, and nothing of the other")
        target = args.fold_input.stem.upper()
        record = convert_one(args.fold_input, program_of(args.pair), args.out_dir, args.targets_csv,
                             name=target.lower())
        print(describe(record), flush=True)
        return 0
    if args.fold_inputs is None or args.out is None or (args.ids is None and args.list is None):
        parser.error("give --fold-inputs, --out and --ids or --list, or the job script's --pair form")
    ids = args.ids or [line.split()[0] for line in args.list.read_text().splitlines()
                       if line.strip() and not line.startswith("#")]
    ledger = args.out / "manifest.json"
    kept = json.loads(ledger.read_text()) if ledger.is_file() else []
    done = []
    for target in ids:
        made = convert(args.fold_inputs / f"{target.lower()}.json", args.out, args.targets_csv)
        done += made
        for record in made:
            print(describe(record), flush=True)
    names = {(record["target"], record["program"]) for record in done}
    kept = [record for record in kept if (record["target"], record["program"]) not in names] + done
    args.out.mkdir(parents=True, exist_ok=True)
    ledger.write_text(json.dumps(kept, indent=2) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(run(main))
