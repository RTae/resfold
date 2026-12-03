#!/usr/bin/env python3
"""Crop protein-only benchmark inputs and write shared-input manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

MSA_KEYS = ("unpairedMsa", "pairedMsa")
FORBIDDEN = ("unpairedMsaPath", "pairedMsaPath")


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
    return "".join(f"{line}\n" for line in comments) + "".join(f"{header}\n{row}\n" for header, row in cut)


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


def manifest(args):
    af3 = describe_fields(args.af3_describe.read_text())
    found = {"crop": args.crop, "fold_input_sha256": sha256(args.fold_input),
             "ccd_sha256": sha256(args.ccd) if args.ccd else None,
             "af3": {"tokens": number(af3.get("num_tokens")), "run_bucket": number(af3.get("seq_len")),
                     "sha256": af3.get("file_sha256"), "features_sha256": af3.get("features_sha256")}}
    if args.boltz2_batch_json:
        batch = json.loads(args.boltz2_batch_json.read_text())
        found["boltz2"] = {"tokens": batch.get("tokens"), "sha256": batch.get("npz_sha256")}
    if args.crop is not None:
        counts = (found["af3"]["tokens"], (found.get("boltz2") or {}).get("tokens", found["af3"]["tokens"]))
        if counts[0] != args.crop or counts[0] != counts[1]:
            print(f"crop_input.py: the crop of {args.crop} tokens has {counts[0]} AF3 tokens and {counts[1]} Boltz-2 "
                  "tokens; a crop needs the same count in both", file=sys.stderr)
            return 3
    path = args.folder / "manifest.json"
    path.write_text(json.dumps(found, indent=2, sort_keys=True) + "\n")
    print(f"manifest {path}")
    return 0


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
    two.add_argument("--af3-describe", type=Path, required=True, help="the output of prep_target.py describe")
    two.add_argument("--boltz2-batch-json", type=Path, help="the batch.json of tools/port_accuracy/batch.py")
    two.add_argument("--crop", type=int)
    two.add_argument("--ccd", type=Path, help="the pinned CCD file of the AF3 featurizer")
    args = parser.parse_args(argv)
    if args.command == "manifest":
        return manifest(args)
    try:
        cropped = crop(json.loads(args.fold_input.read_text()), args.tokens)
    except CropError as exc:
        print(f"crop_input.py: {exc}", file=sys.stderr)
        return 2
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(cropped, indent=2) + "\n")
    print(f"crop {args.out}: {args.tokens} tokens in {len(cropped['sequences'])} entities")
    return 0


if __name__ == "__main__":
    sys.exit(main())
