"""Convert trusted Tier 1 synthetic batches into each native program's offline input.

The query sequence comes from the batch, not a new random input. AF3 pads its
query-only alignment to 16,384 rows and its empty templates to four slots
(benchmarks/fuse/official_af3_memory.py:403-419). These native inputs preserve
sequence/alignment content, not AF3's program-specific feature padding.
"""

import argparse
import csv
import hashlib
import json
import pickle
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO))

from tools.hashing import sha256  # noqa: E402
from tools.tier2_reference.sources import MODEL_SOURCES, NESTED_SOURCES, source_identity  # noqa: E402

# Official AF3 residue_names.PROTEIN_TYPES_ONE_LETTER order, Apache-2.0.
# benchmarks-models/alphafold3/src/alphafold3/constants/residue_names.py:290-293.
AF3_AMINO_ACIDS = "ARNDCQEGHILKMFPSTWYV"
PROGRAMS = ("lmi4boltz", "boltz2")
OPENFOLD3_PROGRAMS = ("openfold3-p2",)   # both OpenFold3 arms read this input, in a folder of its own
# OpenFold3 reads its query JSON, and it reads an alignment file only when its stem names an alignment it knows
# (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/data/io/sequence/msa.py:274-276). MegaFold reads its own JSON (end of module).
INPUT_FILES = {"openfold3-p2": "query.json", "megafold": "input.json"}   # every other program reads Boltz's YAML
MSA_FILES = {"openfold3-p2": "colabfold_main.a3m"}


def synthetic_sequence(path, length):
    """Read a known synthetic query-only protein cache. Never unpickle untrusted inputs."""
    import numpy as np
    import zstandard

    with zstandard.open(path, "rb") as handle:
        payload = pickle.load(handle)
    if payload.get("format_version") != 1 or payload.get("feature_profile") != "official":
        raise ValueError(f"{path}: expected a Tier 1 official-profile cache")
    if payload.get("seq_len") != length:
        raise ValueError(f"{path}: cache length differs from the manifest")
    info = payload.get("batch_input", {})
    if info.get("source") != "synthetic" or info.get("msa_depth_requested") not in (None, 1):
        raise ValueError(f"{path}: Tier 2 lite requires the synthetic query-only input")
    chains = info.get("chains", [])
    if len(chains) != 1 or chains[0].get("type") != "protein" or chains[0].get("templates") != 0:
        raise ValueError(f"{path}: expected one protein without templates")
    if any(chains[0].get(key) not in (None, 1) for key in ("unpaired_msa_rows", "paired_msa_rows")):
        raise ValueError(f"{path}: a non-query alignment cannot be converted as query-only")
    batch = payload["batch"]
    mask = np.asarray(batch["seq_mask"], dtype=bool)
    residue_types = np.asarray(batch["aatype"])[mask]
    if residue_types.size != length or np.any(residue_types < 0) or np.any(residue_types >= 20):
        raise ValueError(f"{path}: expected {length} standard protein residues")
    sequence = "".join(AF3_AMINO_ACIDS[int(code)] for code in residue_types)
    return sequence


def convert_boltz(sequence, msa_path):
    """Boltz-2 and LMI4Boltz share the Boltz version-1 YAML schema."""
    return {"version": 1, "sequences": [{"protein": {
        "id": "A", "sequence": sequence, "msa": str(msa_path)}}]}


def convert_openfold3(sequence, msa_path):
    """OpenFold3 0.4.3's query JSON: one protein chain A, its main alignment file, no paired alignment, no templates.

    The alignment switches sit on the query, and a chain refuses other fields
    (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/projects/of3_all_atom/config/inference_query_format.py:46-121). The seed
    comes from the runner's settings, not from this file (benchmarks-models/bioir/3rdparty/openfold-3/docs/source/input_format_reference.md:24-26).
    """
    return {"queries": {"query": {
        "chains": [{"molecule_type": "protein", "chain_ids": ["A"], "sequence": sequence,
                    "main_msa_file_paths": [str(msa_path)]}],
        "use_msas": True, "use_main_msas": True, "use_paired_msas": False}}}


def input_path(root, program, length):
    """The converted input of one program at one length.

    Native Boltz-2 and LMI4Boltz read Boltz's version-1 YAML (convert_boltz), each under its own source pin, and
    BioIR Boltz-2 reads the native Boltz-2 file. Both OpenFold3 arms read one OpenFold3 query JSON
    (convert_openfold3), under the pin of the native control.
    """
    return Path(root) / program / f"n{length}" / INPUT_FILES.get(program, "input.yaml")


def prepare(tier1_inputs, output_dir, lengths=None, programs=PROGRAMS):
    """Verify the shared query, then write inputs for the requested pinned models."""
    tier1_inputs = Path(tier1_inputs).resolve()
    output_dir = Path(output_dir).resolve()
    programs = tuple(programs)
    if not programs or any(program not in input_programs() for program in programs):
        raise ValueError("select at least one supported native input program")
    ledger = output_dir / "manifest.json"
    if ledger.is_file() and {record.get("program") for record in json.loads(ledger.read_text())} - set(programs):
        # A run rewrites the ledger with its own records only, so it never shares a folder with other programs
        raise ValueError(f"{ledger} lists the inputs of other programs; write these inputs to a new folder")
    identities = {program: source_identity(program) for program in programs}
    with (tier1_inputs / "manifest.csv").open(newline="") as handle:
        rows = [row for row in csv.DictReader(handle) if row["kind"] == "synthetic"]
    requested = set(lengths) if lengths is not None else {int(row["n"]) for row in rows}
    selected = {int(row["n"]): row for row in rows if int(row["n"]) in requested}
    if set(selected) != requested:
        raise ValueError(f"Tier 1 manifest has no synthetic input for {sorted(requested - set(selected))}")
    records = []
    for length, row in sorted(selected.items()):
        source = (tier1_inputs / row["file"]).resolve()
        if not source.is_relative_to(tier1_inputs):
            raise ValueError(f"manifest input escapes {tier1_inputs}: {row['file']}")
        source_sha = sha256(source)
        if source_sha != row["sha256"]:
            raise ValueError(f"Tier 1 SHA-256 mismatch: {source}")
        sequence = synthetic_sequence(source, length)
        for program in programs:
            if length > {**NESTED_SOURCES, **MODEL_SOURCES}.get(program, {}).get("max_tokens", length):
                continue
            path = input_path(output_dir, program, length)
            path.parent.mkdir(parents=True, exist_ok=True)
            msa = alignment_path(path, program)
            msa.write_text(f">query\n{sequence}\n")
            value = CONVERTERS.get(program, convert_boltz)(sequence, msa)
            # JSON is also valid YAML, with the same scalar/path semantics in both parsers.
            path.write_text(json.dumps(value, indent=2) + "\n")
            record = dict(program=program, tokens=length, source_batch=str(source), source_batch_sha256=source_sha,
                          input_file=str(path), input_sha256=sha256(path), msa_file=str(msa), msa_sha256=sha256(msa),
                          sequence_sha256=hashlib.sha256(sequence.encode()).hexdigest(),
                          source_features_sha256=row.get("features_sha256"),
                          native_source=identities[program], alignment="query-only", templates=0)
            (path.parent / "metadata.json").write_text(json.dumps(record, indent=2) + "\n")
            records.append(record)
    if not records:
        raise ValueError("no selected length is supported by the requested native models")
    (output_dir / "manifest.json").write_text(json.dumps(records, indent=2) + "\n")
    return records


def verify_input(path, program):
    path = Path(path).resolve()
    record = json.loads((path.parent / "metadata.json").read_text())
    if record["program"] != program or Path(record["input_file"]) != path:
        raise ValueError("converted input belongs to another program or directory")
    expected = source_identity(program)
    if any(record.get("native_source", {}).get(key) != expected[key]
           for key in ("commit", "release", "model")):
        raise ValueError("native input was prepared for a different source or model; prepare it again")
    if record["tokens"] > expected.get("max_tokens", record["tokens"]):
        raise ValueError("native input exceeds the model's supported token limit")
    for file_key, hash_key in (("input_file", "input_sha256"), ("msa_file", "msa_sha256")):
        if sha256(record[file_key]) != record[hash_key]:
            raise ValueError(f"converted input SHA-256 mismatch: {record[file_key]}")
    return record


def main():
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--tier1-inputs", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--lengths", help="comma-separated synthetic lengths, otherwise every manifest length")
    parser.add_argument("--programs", nargs="+", choices=input_programs(),
                        default=PROGRAMS, help="models to prepare; BioIR Boltz-2 reads the native Boltz-2 input, and "
                        "BioIR OpenFold3 the openfold3-p2 input. Prepare openfold3-p2, megafold and opendde each in a "
                        "folder of its own")
    args = parser.parse_args()
    lengths = None if args.lengths is None else [int(value) for value in args.lengths.split(",")]
    records = prepare(args.tier1_inputs, args.out, lengths, args.programs)
    print(f"Converted {len(records)} native inputs from verified Tier 1 batches into {args.out}")


# MegaFold inputs need their own folder: prepare rewrites that folder's manifest.
MEGAFOLD_PROGRAMS = ("megafold",)
# MegaFold names its first chain A1 (benchmarks-models/megafold/megafold/utils/data_utils.py:393-404, benchmarks-models/megafold/megafold/inputs.py:2576), and
# it finds that chain's protein alignment by this suffix of the input's ID
MEGAFOLD_MSA_SUFFIX = "A1_protein.a3m"


def megafold_input_id(length):
    """The input ID of one length. MegaFold names the stub mmCIF of an input <ID>.cif and takes the ID from that name
    (benchmarks-models/megafold/megafold/inputs.py:2436,4552). It then finds a chain's alignment only by that ID, as
    <folder>/<ID[1:3]>/<ID><chain>_<type>*.a*m* (benchmarks-models/megafold/megafold/inputs.py:3515-3524), with the chain A1."""
    return f"syn{length}"


def alignment_path(path, program):
    """The alignment file of a converted input: beside it, or for MegaFold in the subfolder that its ID names, which
    this function makes."""
    if program not in MEGAFOLD_PROGRAMS:
        return path.parent / MSA_FILES.get(program, "query.a3m")
    input_id = megafold_input_id(int(path.parent.name.removeprefix("n")))
    folder = path.parent / input_id[1:3]
    folder.mkdir(parents=True, exist_ok=True)
    return folder / f"{input_id}{MEGAFOLD_MSA_SUFFIX}"


def convert_megafold(sequence, msa_path):
    """MegaFold's input: one protein chain, which MegaFold names A1, the input's ID and the alignment folder. The adapter
    builds MegaFoldInput(proteins=[sequence], input_id=ID) and passes the folder to MegaFold's own input conversion
    (tools/megafold_reference/adapter.py). No template file exists, and the adapter skips MegaFold's template search."""
    return {"input_id": msa_path.name.removesuffix(MEGAFOLD_MSA_SUFFIX), "proteins": [sequence],
            "msa_dir": str(msa_path.parent.parent)}


CONVERTERS = {"openfold3-p2": convert_openfold3, "megafold": convert_megafold}   # every other program: convert_boltz


# Released OpenDDE inputs also need their own folder and manifest.
OPENDDE_PROGRAMS = ("opendde",)
INPUT_FILES["opendde"] = "input.json"   # its alignment file is query.a3m, with the bytes of Boltz-2's query.a3m


def convert_opendde(sequence, msa_path):
    """OpenDDE's input JSON: a list of one job with one protein chain and its unpaired alignment, an absolute path
    (benchmarks-models/opendde/docs/infer_json_format.md:42-62). It holds no paired alignment and no template file, and
    no seed: the adapter passes the seed on the command line, which overrides modelSeeds."""
    return [{"name": "query", "sequences": [{"proteinChain": {
        "sequence": sequence, "count": 1, "unpairedMsaPath": str(msa_path)}}]}]


CONVERTERS["opendde"] = convert_opendde


def input_programs():
    """Every program that prepare converts. It reads the tuples at call time, as a test may extend PROGRAMS."""
    return (*PROGRAMS, *OPENFOLD3_PROGRAMS, *MEGAFOLD_PROGRAMS, *OPENDDE_PROGRAMS)


if __name__ == "__main__":
    main()
