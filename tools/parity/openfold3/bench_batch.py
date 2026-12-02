"""Native OpenFold3 batches of Tier 2's converted inputs, which the OpenFold3 port's arms fold (upstream OpenFold3,
Apache 2.0).

The port's driver folds the batch that native OpenFold3 0.4.3 makes of BioIR OpenFold3's converted input at each length,
and checks it against that input's record (benchmarks/run/openfold3_model.py, bench_input). This script makes those
batches. For each length it checks the record's query and alignment by their SHA-256, featurizes them with the native
data pipeline as ``batch.py`` featurizes ``smoke_n1024``, and saves ``<root>/batch/bench_n<N>.npz``. The root is
``STREAMFOLD_OF3_REFERENCE_OUT`` (``_common.select``)::

    cd <checkout> && STREAMFOLD_OF3_REFERENCE_OUT=<root> OMP_NUM_THREADS=8 nice -n 10 \\
        /mnt/fuse4_data/tae/venvs/openfold3-p2-0.4.3/bin/python tools/parity/openfold3/bench_batch.py N [N ...]

The batch must reach the model with the record's tokens and with the 2 alignment rows of stop rule 8, the query row
and the file's one row (tools/tier2_reference/collect.py, OF3_MSA_DEPTH).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.hashing import sha256  # noqa: E402
from tools.parity.openfold3 import _common, batch  # noqa: E402

INPUTS = _common.FUSE / "inputs/native/openfold3_inputs_32fd8899"   # the converted inputs of BioIR OpenFold3 in Tier 2
PROGRAM = "openfold3-p2"
RELEASE = "0.4.3"     # the inputs are preview2's, which the port follows (owner decision 118)
MSA_ROWS = 2


def tier2_input(inputs: Path, n: int) -> tuple[Path, list[Path], Path]:
    """The query and alignment of the converted input at ``n`` tokens, checked against its record, and the record."""
    folder = (Path(inputs) / PROGRAM / f"n{n}").resolve()
    record_path = folder / "metadata.json"
    record = json.loads(record_path.read_text())
    query = Path(record["input_file"])     # as the record names it, which the driver compares with input_files
    if record.get("program") != PROGRAM or record.get("tokens") != n or query.resolve() != folder / "query.json":
        raise RuntimeError(f"{record_path} is not the converted {PROGRAM} input of {n} tokens in its folder")
    for file_key, hash_key in (("input_file", "input_sha256"), ("msa_file", "msa_sha256")):
        if sha256(record[file_key]) != record[hash_key]:
            raise RuntimeError(f"converted input SHA-256 mismatch: {record[file_key]}")
    return query, [Path(record["msa_file"])], record_path


def main(argv: list[str] | None = None) -> int:
    from tools.openfold3_reference.p2 import local_folders

    parser = argparse.ArgumentParser(description="native OpenFold3 batches of Tier 2's converted inputs")
    parser.add_argument("--inputs", type=Path, default=INPUTS)
    parser.add_argument("lengths", nargs="+", type=int)
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    _common.select(RELEASE)
    _common.output_root()      # refuse /home and the repository before any work
    checked = {n: tier2_input(args.inputs, n) for n in args.lengths}
    threads = _common.cpu_settings()
    folders = local_folders(_common.CACHE)
    tools = _common.tools_identity()
    asset = _common.checkpoint_identity()
    source, openfold3 = _common.import_native()
    for n, (query, files, record_path) in checked.items():
        case = f"bench_n{n}"
        settings = _common.runner_settings()
        native, record = batch.featurize(query, Path(folders["TMPDIR"]) / f"parity_batch_{case}", settings)
        batch.refuse_unsupported(native)
        arrays, fields = batch.split_batch(native)
        depth = int(arrays["msa_mask"].shape[-2])
        tokens = int(arrays["token_mask"].sum())
        if (tokens, depth) != (n, MSA_ROWS):
            raise RuntimeError(f"{case}: the batch reached the model with {tokens} tokens and {depth} alignment rows, "
                               f"not {n} and {MSA_ROWS}")
        batch.check_query_rows(case, arrays)
        meta = {"native_release": source["release"], "native_tag": source["tag"], "native_commit": source["commit"],
                "native_version": _common.RELEASE.version, "native_api": _common.api(),
                "openfold3_file": openfold3.__file__, "checkpoint": asset["path"],
                "checkpoint_sha256": asset["sha256"],
                "input_sha256": _common.array_digest({}, (query, *files)),
                "input_files": [str(path) for path in (query, *files)], "tier2_record": str(record_path),
                "settings": {"runner": settings, "dtype": "float32", "device": "cpu", "threads": threads},
                "batch_fields": fields, "msa_rows": depth, "msa_masked_real": batch.masked_msa_entries(arrays),
                "token_count": tokens, "atom_count": int(arrays["atom_mask"].sum()), **record, **tools}
        _common.savez(batch.GROUP, case, arrays, meta)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
