"""Verify path-only input relocation without rewriting cached feature arrays."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path


def files_digest(files: list[tuple[str, bytes]]) -> str:
    digest = hashlib.sha256()
    for name, content in files:
        digest.update(f"file|{Path(name).name}|".encode())
        digest.update(content)
    return digest.hexdigest()


def previous_input_identity(record: dict) -> dict | None:
    """Return the original identity only after proving an exact MSA-path substitution.

    The original JSON is retained beside the input. Its bytes and the unchanged MSA
    must match their original hashes; no sequence, setting or whitespace edit passes.
    """
    previous = record.get("path_relocation")
    if previous is None:
        return None
    path = Path(record["input_file"])
    msa = Path(record["msa_file"])
    original_path = Path(previous["input_file"])
    original_msa = Path(previous["msa_file"])
    if (
        original_path.name != path.name
        or original_msa.name != msa.name
        or original_path.parent != original_msa.parent
        or path.parent != msa.parent
    ):
        raise ValueError("input relocation changed filenames or the input/MSA relationship")
    backup = path.with_name(path.name + ".before-layout")
    if backup.is_symlink() or not backup.is_file():
        raise ValueError(f"missing regular original input: {backup}")
    before = backup.read_bytes()
    after = path.read_bytes()
    msa_bytes = msa.read_bytes()
    if hashlib.sha256(before).hexdigest() != previous["input_sha256"]:
        raise ValueError("original input does not match its pre-relocation hash")
    if hashlib.sha256(msa_bytes).hexdigest() != record["msa_sha256"]:
        raise ValueError("MSA changed during input relocation")
    old = json.dumps(str(original_msa)).encode()
    new = json.dumps(str(msa)).encode()
    if old not in before or before.replace(old, new) != after:
        raise ValueError("input relocation is not an exact MSA-path-only change")
    if hashlib.sha256(after).hexdigest() != record["input_sha256"]:
        raise ValueError("relocated input does not match its current hash")
    return {
        "input_file": str(original_path),
        "input_files": [str(original_path), str(original_msa)],
        "input_sha256": previous["input_sha256"],
        "files_digest": files_digest([(original_path.name, before), (original_msa.name, msa_bytes)]),
    }
