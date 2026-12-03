#!/usr/bin/env python3
"""Featurise a converted target of the port accuracy test with native Boltz-2, and save the port's batch.

The converter (``tools/port_accuracy/convert.py``) writes ``<root>/<id>/boltz2/`` with the YAML, one A3M file per
protein entity and the record ``metadata.json``. This script checks every file of the record by its SHA-256,
featurises the YAML with ``batch.featurize``, as ``batch.py`` featurises a parity case (``tools/parity/boltz2/batch.py:
112-140``), and checks the batch against the record (stop rule 7): the token count, the chain count and the alignment
rows of each protein chain (``tools/port_accuracy/checks.py``). On the residue tokens of a protein chain the first
alignment row must equal the residue. A modified residue, which Boltz-2 keeps as one token of the unknown type
(``benchmarks-models/boltz2/src/boltz/data/tokenize/boltz2.py:309-357``), stays out of that comparison, and the record
counts its tokens. Run it in the native environment::

    cd <checkout> && PYTHONPATH=<checkout> OMP_NUM_THREADS=8 /mnt/fuse4_data/tae/venvs/boltz2/bin/python \\
        tools/parity/boltz2/target_batch.py --converted <root>/<id>/boltz2 --out <batch root>

Writes ``<batch root>/batch/<id>.npz`` with every tensor of the batch as ``feat/<key>``, as ``batch.py`` does, and the
sidecar ``<id>.json`` with the record, the checks and the ``npz_sha256`` that the port's driver checks.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
import batch as saver  # noqa: E402
import torch  # noqa: E402

from tools.hashing import sha256  # noqa: E402
from tools.port_accuracy.checks import check_target_batch, rows_per_chain  # noqa: E402
from tools.port_accuracy.convert import check_record  # noqa: E402

PROGRAM = "boltz2"


def batch_facts(feats: dict, const) -> dict:
    """The tokens, the chains, the rows of each protein chain and the first row's agreement with the residues."""
    mask = feats["token_pad_mask"][0].bool()
    msa = feats["msa"][0]
    real = (msa != const.token_ids["-"]) & (msa != const.token_ids["<pad>"])
    if "msa_mask" in feats:
        real &= feats["msa_mask"][0].bool()
    asym = feats["asym_id"][0]
    depths = rows_per_chain(real.numpy(), asym.numpy(), mask.numpy())
    protein = mask & (feats["mol_type"][0] == const.chain_type_ids["PROTEIN"])
    residues = feats["res_type"][0].argmax(-1)
    standard = protein & (residues != const.token_ids["UNK"])
    wrong = int((msa[0][standard] != residues[standard]).sum())
    if wrong:
        raise ValueError(f"the first alignment row differs from the residues on {wrong} protein tokens")
    chains = sorted(int(chain) for chain in asym[protein].unique())
    return {"tokens": int(mask.sum()), "chains": len(depths), "rows_per_chain": depths,
            "protein_depths": [depths[chain] for chain in chains],
            "unknown_protein_tokens": int((protein & ~standard).sum())}


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--converted", type=Path, required=True, help="the boltz2 folder of a converted target")
    parser.add_argument("--out", type=Path, required=True, help="the batch root, outside the repository")
    parser.add_argument("--assets", type=Path, default=_common.ASSETS, help="the checked asset record")
    parser.add_argument("--threads", type=int, default=8)
    parser.add_argument("--compact", action="store_true",
                        help="Emit 1D index / sparse bond features for inference (avoids O(N^2) CPU allocations)")
    args = parser.parse_args(argv)
    torch.set_num_threads(args.threads)
    record = check_record(args.converted)
    if record["program"] != PROGRAM:
        raise ValueError(f"{args.converted} holds the input of {record['program']}, not {PROGRAM}")
    from boltz.data import const

    assets = _common.verify_boltz2_assets(args.assets)
    manifest = json.loads(args.assets.read_text())
    if (_common.CACHE / "mols").resolve() != Path(manifest["mol_dir"]).resolve():
        raise ValueError(f"native reads {_common.CACHE / 'mols'}, not the asset manifest's {manifest['mol_dir']}")
    spec = {"yaml": record["input_file"],
            "files": {record["input_file"]: record["input_sha256"], **record["msa_files"]}}
    work = args.out.resolve() / "batch" / "work"
    feats, info = saver.featurize(record["name"], spec, work, compact=args.compact)
    facts = batch_facts(feats, const)
    summary = check_target_batch(PROGRAM, record, facts["tokens"], facts["chains"], facts["protein_depths"])
    meta = {**saver.check_batch(feats), **info, "seed": saver.SEED, "files": spec["files"],
            "provenance": _common.provenance(), "chemistry_read": str(_common.CACHE / "mols"),
            "assets": {key: value.get("sha256", value.get("tree_sha256")) for key, value in assets.items()},
            "converted_input": record, "checks": summary, "rows_per_chain": facts["rows_per_chain"],
            "unknown_protein_tokens": facts["unknown_protein_tokens"]}
    path = _common.savez("batch", record["target"], {f"feat/{key}": value for key, value in feats.items()}, meta,
                         root=args.out.resolve(), compressed=True)
    sidecar = json.loads(path.with_suffix(".json").read_text())
    sidecar["npz_sha256"] = sha256(path)
    path.with_suffix(".json").write_text(json.dumps(sidecar, indent=1, default=str) + "\n")
    shutil.rmtree(work, ignore_errors=True)
    print(f"{record['target']}: {facts['tokens']} tokens, {facts['chains']} chains, protein rows "
          f"{summary['protein_alignment_rows']} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
