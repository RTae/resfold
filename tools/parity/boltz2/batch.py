#!/usr/bin/env python3
"""Featurize each parity input with the native Boltz-2 pipeline and store the batch that ``Boltz2.forward`` reads.

It runs ``boltz predict`` in this process on the CPU (``--accelerator cpu --no_kernels --num_workers 0``),
with ``Boltz2.predict_step`` patched to save its batch and return without running the model, as the
Tier 2 adapter patches it (``tools/boltz2_reference/adapter.py:230-235``). The featurizer's own draws,
the conformers and the reference augmentation, end up inside the saved batch.

Writes ``<out>/batch/<case>.npz`` with every top-level tensor of the batch as ``feat/<key>``. A batch with
contact or pocket constraints (a non-empty ``contact_pair_index``) or a forced template refuses, as the
port defers their guidance (plan, decision 97). The YAML of each committed case names its alignments as
``@INPUTS@/<file>``, which this script resolves to the inputs folder of the checkout.

A case whose YAML has the record ``metadata.json`` of ``tools/tier2_reference/inputs.py`` beside it, a converted
input of the Tier 2 control, also records that record, the SHA-256 of its sequence, read from the YAML and decoded
from the batch's residue types, and the alignment depth. Each must equal the record's. The sidecar of every batch
gives the SHA-256 of its ``.npz`` (``npz_sha256``), which ``benchmarks/run/boltz2_model.py`` checks before it folds.
Native Boltz-2 reads its chemistry from the molecule folder of its cache (``benchmarks-models/boltz2/src/boltz/main.py:766-767``),
which must be the molecule folder of BioIR's asset manifest.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
import torch  # noqa: E402

from tools.hashing import sha256  # noqa: E402

SEED = 42
REQUIRED_CACHE = ("boltz2_conf.ckpt", "boltz2_aff.ckpt", "mols.tar", "mols")


def check_batch(feats: dict) -> dict:
    """Refuse the inputs whose guidance the port defers, and describe the rest."""
    pairs = feats.get("contact_pair_index")
    if pairs is not None and pairs.shape[-1] > 0:
        raise ValueError("the batch has contact or pocket constraints, which the port refuses")
    force = feats.get("template_force")
    if force is not None and bool(force.bool().any()):
        raise ValueError("the batch has a forced template, which the port refuses")
    atoms = int(feats["atom_pad_mask"].sum())
    return {"tokens": int(feats["token_pad_mask"].sum()), "padded_tokens": int(feats["token_pad_mask"].shape[-1]),
            "atoms": atoms, "padded_atoms": int(feats["atom_pad_mask"].shape[-1]), "atoms_mod_32": atoms % 32,
            "msa_rows": int(feats["msa"].shape[1]) if "msa" in feats else 0}


def resolve_input(case: str, spec: dict, work: Path) -> Path:
    """The case's YAML with ``@INPUTS@`` resolved, after checking every listed file against the manifest."""
    for name, digest in spec["files"].items():
        path = Path(name) if name.startswith("/") else _common.INPUTS / name
        if sha256(path) != digest:
            raise ValueError(f"SHA-256 of {path} differs from the manifest")
    source = Path(spec["yaml"]) if spec["yaml"].startswith("/") else _common.INPUTS / spec["yaml"]
    text = source.read_text().replace("@INPUTS@", str(_common.INPUTS))
    target = work / f"{case}.yaml"
    target.write_text(text)
    return target


def converted_input(spec: dict) -> dict | None:
    """The Tier 2 record of the case's YAML, checked against the case's files, or None for a committed case."""
    if not spec["yaml"].startswith("/") or not (Path(spec["yaml"]).parent / "metadata.json").is_file():
        return None
    record = json.loads((Path(spec["yaml"]).parent / "metadata.json").read_text())
    files = {record["input_file"]: record["input_sha256"], record["msa_file"]: record["msa_sha256"]}
    if record["input_file"] != spec["yaml"] or files != spec["files"]:
        raise ValueError(f"the record beside {spec['yaml']} names other files or hashes than the manifest")
    return record


def yaml_sequence(path: Path) -> str:
    """The one protein sequence of a converted input (JSON, which is also YAML)."""
    entries = json.loads(Path(path).read_text())["sequences"]
    if len(entries) != 1 or set(entries[0]) != {"protein"}:
        raise ValueError(f"{path} is not one protein chain")
    return entries[0]["protein"]["sequence"]


def batch_sequence(feats: dict, tokens: list[str], letters: dict[str, str]) -> str:
    """The one-letter sequence of the batch's real tokens, from the one-hot ``res_type`` and native's token names."""
    mask = feats["token_pad_mask"][0].bool()
    return "".join(letters[tokens[i]] for i in feats["res_type"][0][mask].argmax(-1).tolist())


def check_converted(record: dict, feats: dict, info: dict, tokens: list[str], letters: dict[str, str]) -> dict:
    """The sequence SHA-256 and the alignment depth of a Tier 2 input's batch, each equal to the record's."""
    digests = {"yaml": hashlib.sha256(yaml_sequence(record["input_file"]).encode()).hexdigest(),
               "batch": hashlib.sha256(batch_sequence(feats, tokens, letters).encode()).hexdigest()}
    if set(digests.values()) != {record["sequence_sha256"]}:
        raise ValueError(f"sequence SHA-256 {digests} differs from the record's {record['sequence_sha256']}")
    rows = Path(record["msa_file"]).read_text().count(">")
    if info["tokens"] != record["tokens"] or info["msa_rows"] != rows:
        raise ValueError(f"the batch holds {info['tokens']} tokens and {info['msa_rows']} alignment rows, the record "
                         f"{record['tokens']} tokens and an alignment of {rows} rows")
    return {"converted_input": record, "sequence_sha256": record["sequence_sha256"], "alignment_rows": rows}


def native_args(yaml: Path, out_dir: Path) -> list[str]:
    return ["predict", str(yaml), "--out_dir", str(out_dir), "--cache", str(_common.CACHE), "--model", "boltz2",
            "--accelerator", "cpu", "--no_kernels", "--num_workers", "0", "--seed", str(SEED),
            "--recycling_steps", str(_common.RECYCLING_STEPS), "--sampling_steps", str(_common.STEPS),
            "--diffusion_samples", str(_common.SAMPLES), "--output_format", "mmcif"]


def featurize(case: str, spec: dict, work: Path, *, compact: bool = False) -> tuple[dict, dict]:
    from unittest.mock import patch

    import boltz.main as native
    from boltz.model.models.boltz2 import Boltz2
    from compact_featurizer import patch_compact_boltz2

    for name in REQUIRED_CACHE:
        if not (_common.CACHE / name).exists():
            raise FileNotFoundError(f"the offline cache needs {_common.CACHE / name}")
    case_dir = work / case
    if case_dir.exists():
        raise FileExistsError(f"refusing a stale work folder {case_dir}")
    case_dir.mkdir(parents=True)
    yaml = resolve_input(case, spec, case_dir)
    saved = {}

    def predict_step(self, batch, *args, **kwargs):
        if saved:
            raise RuntimeError("one input makes one batch")
        saved["feats"] = {key: value.detach() for key, value in batch.items() if torch.is_tensor(value)}
        saved["other_keys"] = sorted(key for key, value in batch.items() if not torch.is_tensor(value))
        return {"exception": True}  # the writer skips it (benchmarks-models/boltz2/src/boltz/data/write/writer.py:60)

    feat_ctx = patch_compact_boltz2() if compact else contextlib.nullcontext()
    with feat_ctx, patch.object(Boltz2, "predict_step", predict_step):
        native.cli.main(args=native_args(yaml, case_dir / "out"), prog_name="boltz", standalone_mode=False)
    if "feats" not in saved:
        raise RuntimeError(f"native made no batch for {case}")
    return saved["feats"], {
        "other_keys": saved["other_keys"],
        "native_args": native_args(yaml, case_dir / "out"),
        "compact": compact,
    }


def main(argv=None) -> int:
    cases = _common.manifest()["cases"]
    args = _common.run_cli(__doc__.split("\n\n")[0], argv, cases=list(cases))
    torch.set_num_threads(args.threads)
    from boltz.data import const

    assets = _common.verify_boltz2_assets(_common.ASSETS)
    manifest = json.loads(_common.ASSETS.read_text())
    if (_common.CACHE / "mols").resolve() != Path(manifest["mol_dir"]).resolve():
        raise ValueError(f"native reads {_common.CACHE / 'mols'}, not the asset manifest's {manifest['mol_dir']}")
    provenance = _common.provenance()
    work = _common.OUT_DIR / "batch" / "work"
    for case in args.case:
        record = converted_input(cases[case])
        feats, info = featurize(case, cases[case], work)
        meta = {**check_batch(feats), **info, "seed": SEED, "files": cases[case]["files"], "provenance": provenance,
                "assets": {key: value.get("sha256", value.get("tree_sha256")) for key, value in assets.items()},
                "chemistry_read": str(_common.CACHE / "mols")}
        if record is not None:
            meta.update(check_converted(record, feats, meta, const.tokens, const.prot_token_to_letter))
        path = _common.savez("batch", case, {f"feat/{key}": value for key, value in feats.items()}, meta)
        sidecar = json.loads(path.with_suffix(".json").read_text())
        sidecar["npz_sha256"] = sha256(path)
        path.with_suffix(".json").write_text(json.dumps(sidecar, indent=1, default=str) + "\n")
        print(f"{case}: {meta['tokens']} tokens, {meta['atoms']} atoms -> {path}", flush=True)
    shutil.rmtree(work, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
