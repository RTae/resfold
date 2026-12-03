"""Featurise a converted target of the port accuracy test with native OpenFold3 0.4.3, and save the port's batch.

The converter (``tools/port_accuracy/convert.py``) writes ``<root>/<id>/openfold3-p2/`` with the query, one alignment
folder per protein entity and the record ``metadata.json``. This script checks every file of the record by its
SHA-256, featurises the query with ``batch.featurize``, as ``bench_batch.py`` featurises a Tier 2 input
(``tools/parity/openfold3/bench_batch.py:65-73``), and checks the batch against the record (stop rule 7): the token
count, the chain count and the alignment rows of each protein chain (``tools/port_accuracy/checks.py``). On the
protein tokens that are not atomised the first alignment row must equal the residue, as ``batch.check_query_rows``
checks it. A modified residue is atomised, so its tokens stay out, and the record counts them. Run it in the native
environment::

    cd <checkout> && STREAMFOLD_OF3_REFERENCE_OUT=<batch root> OMP_NUM_THREADS=8 nice -n 10 \\
        /mnt/fuse4_data/tae/venvs/openfold3-p2-0.4.3/bin/python tools/parity/openfold3/target_batch.py \\
        <root>/<id>/openfold3-p2 [...]

Writes ``<batch root>/batch/<id>.npz`` as ``bench_batch.py`` writes its batches, with the record and the checks in the
meta.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

import numpy as np  # noqa: E402

from tools.parity.openfold3 import _common, batch  # noqa: E402
from tools.port_accuracy.checks import check_target_batch, rows_per_chain  # noqa: E402
from tools.port_accuracy.convert import check_record  # noqa: E402

PROGRAM = "openfold3-p2"
RELEASE = "0.4.3"     # the preview2 weights need 0.4.3 (tools/tier2_reference/sources.py:18-22)


def batch_facts(arrays: dict[str, np.ndarray], gap: int) -> dict:
    """The tokens, the chains, the rows of each protein chain and the first row's agreement with the residues.

    ``msa`` is one-hot with the gap last (openfold3/core/data/resources/residues.py:125 in 0.4.3). A row of gaps that
    pads a shallow chain keeps its mask (``tools/parity/openfold3/batch.py:31-34``), so the gap decides.
    """
    mask = arrays["token_mask"][0].astype(bool)
    letters = arrays["msa_index"][0].astype(np.int64) if "msa_index" in arrays else arrays["msa"][0].argmax(-1)
    real = (letters != gap) & arrays["msa_mask"][0].astype(bool)
    asym = arrays["asym_id"][0]
    depths = rows_per_chain(real, asym, mask)
    protein = mask & arrays["is_protein"][0].astype(bool)
    residue = protein & ~arrays["is_atomized"][0].astype(bool)
    wrong = int((letters[0][residue] != arrays["restype"][0].argmax(-1)[residue]).sum())
    if wrong:
        raise ValueError(f"the first alignment row differs from the residues on {wrong} protein tokens, so a chain "
                         "reads another entity's alignment")
    chains = sorted(int(chain) for chain in np.unique(asym[protein]))
    return {"tokens": int(mask.sum()), "chains": len(depths), "rows_per_chain": depths,
            "protein_depths": [depths[chain] for chain in chains], "atomised_protein_tokens": int((protein & ~residue).sum())}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("converted", nargs="+", type=Path, help="the openfold3-p2 folders of converted targets")
    parser.add_argument(
        "--allow-dirty",
        action="store_true",
        help="Allow dirty repo status when preparing batches for user inference rather than parity records",
    )
    parser.add_argument(
        "--compact",
        action="store_true",
        help="Omit zero template pair grids, sparse token_bonds, and store uint8 msa_index",
    )
    args = parser.parse_args(sys.argv[1:] if argv is None else argv)
    _common.select(RELEASE)
    _common.output_root()      # refuse /home and the repository before any work
    records = [check_record(folder) for folder in args.converted]
    wrong = [record["input_file"] for record in records if record["program"] != PROGRAM]
    if wrong:
        raise ValueError(f"not {PROGRAM} inputs: {wrong}")
    threads = _common.cpu_settings()
    folders = _common.local_folders(_common.CACHE)
    if args.allow_dirty:
        try:
            tools = _common.tools_identity()
        except RuntimeError:
            tools = {"tools_dirty": True}
    else:
        tools = _common.tools_identity()
    asset = _common.checkpoint_identity()
    source, openfold3 = _common.import_native()
    from openfold3.core.data.resources.residues import STANDARD_RESIDUES_WITH_GAP_1

    for record in records:
        case = record["target"]
        settings = _common.runner_settings()
        native, run = batch.featurize(Path(record["input_file"]), Path(folders["TMPDIR"]) / f"pacc_batch_{case}",
                                      settings, compact=args.compact)
        batch.refuse_unsupported(native)
        arrays, fields = batch.split_batch(native, copy=False)
        facts = batch_facts(arrays, len(STANDARD_RESIDUES_WITH_GAP_1) - 1)
        summary = check_target_batch(PROGRAM, record, facts["tokens"], facts["chains"], facts["protein_depths"])
        files = (record["input_file"], *record["msa_files"])
        meta = {"native_release": source["release"], "native_tag": source["tag"], "native_commit": source["commit"],
                "native_version": _common.RELEASE.version, "native_api": _common.api(),
                "openfold3_file": openfold3.__file__, "checkpoint": asset["path"],
                "checkpoint_sha256": asset["sha256"], "input_sha256": _common.array_digest({}, files),
                "input_files": list(files), "converted_input": record, "checks": summary,
                "rows_per_chain": facts["rows_per_chain"], "atomised_protein_tokens": facts["atomised_protein_tokens"],
                "settings": {"runner": settings, "dtype": "float32", "device": "cpu", "threads": threads},
                "batch_fields": fields, "msa_rows": int(arrays["msa_mask"].shape[-2]),
                "msa_masked_real": batch.masked_msa_entries(arrays), "token_count": facts["tokens"],
                "atom_count": int(arrays["atom_mask"].sum()), **run, **tools}
        path = _common.savez(batch.GROUP, case, arrays, meta)
        print(f"{case}: {facts['tokens']} tokens, {facts['chains']} chains, protein rows "
              f"{summary['protein_alignment_rows']} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
