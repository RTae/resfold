#!/usr/bin/env python3
"""Crop protein-only benchmark inputs and write shared-input manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

MSA_KEYS = ("unpairedMsa", "pairedMsa")
FORBIDDEN = ("unpairedMsaPath", "pairedMsaPath")
DROP_INSERTIONS = str.maketrans("", "", "abcdefghijklmnopqrstuvwxyz")


class CropError(ValueError):
    """A fold input that the crop rule refuses."""


def a3m_records(text):
    """The comment lines and the (header, sequence) records of an A3M text. A sequence may run over several lines."""
    comments, records = [], []
    for line in text.splitlines():
        if line.startswith("#"):
            comments.append(line)
        elif line.startswith(">"):
            records.append([line, ""])
        elif line.strip():
            if not records:
                raise CropError("an A3M text must start with a header")
            records[-1][1] += line.strip()
    return comments, records


def cut_row(row, columns):
    """The A3M row ``row`` up to and including its match column number ``columns``: the upper-case letters and the
    gaps are the columns, and the lower-case letters are the insertions between them."""
    out, seen = [], 0
    for char in row:
        if seen == columns:
            break
        out.append(char)
        if char.isupper() or char == "-":
            seen += 1
    if seen != columns:
        raise CropError(f"an A3M row has {seen} columns, fewer than {columns}")
    return "".join(out)


def cut_a3m(text, columns, sequence):
    comments, records = a3m_records(text)
    if not records:
        return text
    cut = [(header, cut_row(row, columns)) for header, row in records]
    if cut[0][1] != sequence:
        raise CropError(f"the query row of a cut alignment is {cut[0][1]!r}, not the cut sequence {sequence!r}")
    seen = {cut[0][1].translate(DROP_INSERTIONS)}
    kept = [cut[0]]
    for header, row in cut[1:]:
        if not any(ch.isupper() for ch in row):
            continue
        aligned = row.translate(DROP_INSERTIONS)
        if aligned in seen:
            continue
        seen.add(aligned)
        kept.append((header, row))
    return "".join(f"{line}\n" for line in comments) + "".join(f"{header}\n{row}\n" for header, row in kept)


def protein_entity(entity, ids, length=None):
    """A copy of one protein entity for ``ids``, cut to its first ``length`` residues when given."""
    source = entity["protein"]
    out = {key: value for key, value in source.items() if key not in ("modifications", "templates")}
    out["id"] = ids if len(ids) > 1 else ids[0]
    out["templates"] = []
    if length is not None:
        out["sequence"] = source["sequence"][:length]
        for key in MSA_KEYS:
            if source.get(key):
                out[key] = cut_a3m(source[key], length, out["sequence"])
    return {"protein": out}


def crop(fold_input, tokens):
    """The fold input cut to exactly ``tokens`` tokens by the crop rule of the module docstring."""
    if fold_input.get("bondedAtomPairs") or fold_input.get("userCCD"):
        raise CropError("the source holds bonds or a user CCD: the crop rule takes protein chains only")
    entities, left = [], tokens
    for entity in fold_input["sequences"]:
        kind = next(iter(entity))
        if kind != "protein":
            raise CropError(f"the source holds a {kind} entity: the crop rule takes protein chains only")
        if any(key in entity["protein"] for key in FORBIDDEN):
            raise CropError("the crop rule takes inline alignments only")
        ids = entity["protein"]["id"]
        ids = [ids] if isinstance(ids, str) else list(ids)
        length = len(entity["protein"]["sequence"])
        whole = []
        for chain in ids:
            if left <= 0:
                break
            if length <= left:
                whole.append(chain)
                left -= length
                continue
            if whole:
                entities.append(protein_entity(entity, whole))
                whole = []
            entities.append(protein_entity(entity, [chain], left))
            left = 0
        if whole:
            entities.append(protein_entity(entity, whole))
        if left <= 0:
            break
    if left > 0:
        raise CropError(f"the source holds {tokens - left} tokens, fewer than {tokens}")
    out = {key: value for key, value in fold_input.items() if key != "sequences"}
    out["name"] = f"{fold_input.get('name', 'input')}_n{tokens}"
    out["sequences"] = entities
    return out


def sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def describe_fields(text):
    """The ``key value`` lines of ``prep_target.py describe``, as a dict of strings."""
    fields = {}
    for line in text.splitlines():
        key, _, value = line.partition(" ")
        fields[key] = value.strip()
    return fields


def number(text):
    return int(text) if text and text.isdigit() else None


def _read_status(path):
    return json.loads(path.read_text()) if path and path.is_file() else None


def _write_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(text)
    tmp.replace(path)


def manifest(args):
    src_meta_path = args.folder / "source_meta.json"
    src_meta = json.loads(src_meta_path.read_text()) if src_meta_path.is_file() else None
    found = {"crop": args.crop, "fold_input_sha256": sha256(args.fold_input),
             "ccd_sha256": sha256(args.ccd) if args.ccd else None}
    if src_meta is not None:
        found.update({
            "pdb_id": src_meta.get("pdb_id"),
            "tokens": src_meta.get("total_tokens"),
            "n_chains": src_meta.get("n_chains"),
            "n_entities": src_meta.get("n_entities"),
            "resolution": src_meta.get("resolution"),
            "release_date": src_meta.get("release_date"),
            "cif_file": src_meta.get("cif_file"),
        })
    if args.af3_describe:
        af3 = describe_fields(args.af3_describe.read_text())
        found["af3"] = {"status": "ok", "tokens": number(af3.get("num_tokens")), "run_bucket": number(af3.get("seq_len")),
                        "sha256": af3.get("file_sha256"), "features_sha256": af3.get("features_sha256")}
    elif args.af3_status:
        found["af3"] = _read_status(args.af3_status)

    if args.boltz2_batch_json:
        batch = json.loads(args.boltz2_batch_json.read_text())
        found["boltz2"] = {"status": "ok", "tokens": batch.get("tokens"), "chains": batch.get("chains"),
                           "sha256": batch.get("npz_sha256")}
    elif args.boltz2_status:
        found["boltz2"] = _read_status(args.boltz2_status)

    if args.openfold3_batch_json:
        batch = json.loads(args.openfold3_batch_json.read_text())
        found["openfold3"] = {"status": "ok", "tokens": batch.get("tokens"), "chains": batch.get("chains"),
                              "sha256": batch.get("npz_sha256")}
    elif args.openfold3_status:
        found["openfold3"] = _read_status(args.openfold3_status)

    expected_tokens = args.crop if args.crop is not None else (src_meta.get("total_tokens") if src_meta else None)
    if expected_tokens is not None:
        mismatches = [f"{name}={found[name].get('tokens')}" for name in ("af3", "boltz2", "openfold3")
                      if isinstance(found.get(name), dict) and found[name].get("status") == "ok"
                      and found[name].get("tokens") != expected_tokens]
        if mismatches:
            label = f"crop of {args.crop}" if args.crop is not None else f"assembly ({expected_tokens})"
            print(f"crop_input.py: {label} tokens mismatched model counts ({', '.join(mismatches)})",
                  file=sys.stderr)
            return 3
    path = args.folder / "manifest.json"
    _write_atomic(path, json.dumps(found, indent=2, sort_keys=True) + "\n")
    print(f"manifest {path}")
    return 0


def _file_entry(root: Path, rel_path: str, info: dict) -> dict:
    entry = dict(info)
    target = root / rel_path
    if info.get("status") == "ok" and target.is_file():
        entry["path"] = rel_path
        entry["bytes"] = target.stat().st_size
    return entry


_BATCH_FILES = {"af3": "af3_batch.pkl.zst", "boltz2": "boltz2/batch.npz", "openfold3": "openfold3/batch.npz"}


def _summary_for_lengths(args, root: Path) -> int:
    lengths = [int(part.strip()) for part in args.lengths.split(",") if part.strip()]
    source = json.loads(args.source_meta.read_text()) if args.source_meta and args.source_meta.is_file() else None
    cases = []
    for n in lengths:
        folder = root / f"n{n}"
        manifest_path = folder / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"crop_input.py summary: missing {manifest_path}")
        case_manifest = json.loads(manifest_path.read_text())
        models = {model: _file_entry(folder, rel, case_manifest[model])
                  for model, rel in _BATCH_FILES.items() if isinstance(case_manifest.get(model), dict)}
        cases.append({
            "tokens": n,
            "dir": f"n{n}",
            "fold_input": f"n{n}/fold_input.json",
            "fold_input_sha256": case_manifest.get("fold_input_sha256"),
            "manifest": f"n{n}/manifest.json",
            "models": models,
        })
    doc = {"root": str(root), "source": source, "lengths": lengths, "cases": cases}
    _write_atomic(args.out, json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"summary {args.out}: {len(cases)} length(s)")
    return 0


def _summary_for_cases(args, root: Path) -> int:
    case_names = [part.strip() for part in args.cases.split(",") if part.strip()]
    if not case_names:
        raise SystemExit("crop_input.py summary: --cases must name at least one folder")
    cases = []
    for case_name in case_names:
        folder = root / case_name
        manifest_path = folder / "manifest.json"
        if not manifest_path.is_file():
            raise SystemExit(f"crop_input.py summary: missing {manifest_path}")
        case_manifest = json.loads(manifest_path.read_text())
        src_path = folder / "source_meta.json"
        src_meta = json.loads(src_path.read_text()) if src_path.is_file() else {}
        models = {model: _file_entry(folder, rel, case_manifest[model])
                  for model, rel in _BATCH_FILES.items() if isinstance(case_manifest.get(model), dict)}
        tokens = src_meta.get("total_tokens") or case_manifest.get("tokens")
        if tokens is None:
            tokens = next(
                (m.get("tokens") for m in models.values() if m.get("status") == "ok" and m.get("tokens") is not None),
                None,
            )
        cif_file = src_meta.get("cif_file") or case_manifest.get("cif_file")
        cases.append({
            "dir": case_name,
            "pdb_id": src_meta.get("pdb_id") or case_manifest.get("pdb_id"),
            "tokens": tokens,
            "n_chains": src_meta.get("n_chains") or case_manifest.get("n_chains"),
            "n_entities": src_meta.get("n_entities") or case_manifest.get("n_entities"),
            "resolution": src_meta.get("resolution") if "resolution" in src_meta else case_manifest.get("resolution"),
            "release_date": src_meta.get("release_date") or case_manifest.get("release_date"),
            "title": src_meta.get("title"),
            "cif_file": f"{case_name}/{cif_file}" if cif_file else None,
            "fold_input": f"{case_name}/fold_input.json",
            "fold_input_sha256": case_manifest.get("fold_input_sha256"),
            "manifest": f"{case_name}/manifest.json",
            "models": models,
        })
    doc = {"root": str(root), "mode": "whole_pdb_assemblies", "case_names": case_names, "cases": cases}
    _write_atomic(args.out, json.dumps(doc, indent=2, sort_keys=True) + "\n")
    print(f"summary {args.out}: {len(cases)} case(s)")
    return 0


def summary(args):
    root = args.root.resolve()
    if args.lengths is not None:
        return _summary_for_lengths(args, root)
    return _summary_for_cases(args, root)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    one = sub.add_parser("crop", help="cut a fold input to exactly --tokens tokens")
    one.add_argument("--fold-input", type=Path, required=True)
    one.add_argument("--tokens", type=int, required=True)
    one.add_argument("--out", type=Path, required=True)
    two = sub.add_parser("manifest", help="write FOLDER/manifest.json")
    two.add_argument("--folder", type=Path, required=True)
    two.add_argument("--fold-input", type=Path, required=True)
    two.add_argument("--af3-describe", type=Path, help="the output of prep_target.py describe")
    two.add_argument("--af3-status", type=Path, help="status JSON if AF3 batch failed/skipped")
    two.add_argument("--boltz2-batch-json", type=Path, help="the batch.json of tools/port_accuracy/batch.py")
    two.add_argument("--boltz2-status", type=Path, help="status JSON if Boltz-2 batch failed/skipped")
    two.add_argument("--openfold3-batch-json", type=Path, help="the openfold3 batch.json of tools/port_accuracy/batch.py")
    two.add_argument("--openfold3-status", type=Path, help="status JSON if OpenFold3 batch failed/skipped")
    two.add_argument("--crop", type=int)
    two.add_argument("--ccd", type=Path, help="the pinned CCD file of the AF3 featurizer")
    three = sub.add_parser("summary", help="write top-level manifest.json across lengths or cases")
    three.add_argument("--root", type=Path, required=True)
    grp = three.add_mutually_exclusive_group(required=True)
    grp.add_argument("--lengths", help="comma-separated token lengths")
    grp.add_argument("--cases", help="comma-separated case folder names")
    three.add_argument("--out", type=Path, required=True)
    three.add_argument("--source-meta", type=Path, help="source_meta.json from fetch_pdb_assembly.py")
    args = parser.parse_args(argv)
    if args.command == "manifest":
        return manifest(args)
    if args.command == "summary":
        return summary(args)
    try:
        cropped = crop(json.loads(args.fold_input.read_text()), args.tokens)
    except CropError as exc:
        print(f"crop_input.py: {exc}", file=sys.stderr)
        return 2
    _write_atomic(args.out, json.dumps(cropped, indent=2) + "\n")
    print(f"crop {args.out}: {args.tokens} tokens in {len(cropped['sequences'])} entities")
    return 0


if __name__ == "__main__":
    sys.exit(main())
