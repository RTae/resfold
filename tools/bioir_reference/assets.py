"""Verify already authorized local assets, never acquire or convert checkpoints."""

from __future__ import annotations

import hashlib
import json
import re
import tarfile
from pathlib import Path
from typing import Any

from tools.bioir_reference.platform import ARMS
from tools.tier2_reference.inputs import sha256

# BioIR's checked public-release digests, not new conversions or mirrors.
# benchmarks-models/bioir/bionemo_ir/hubs/local.py:46-50; benchmarks-models/bioir/bionemo_ir/hubs/metadata.py:32-33
BOLTZ_SHA256 = {
    "checkpoint": "090e82ac8c92f5e943fa1b39e7410a44027bea7243c0bbb3caa67a77fc1428e1",
    "ccd": "2d3b2f03a3c5665944adba51e33263511e51b21c9cd05d902f9c4b7c1e58d2f4",
    "mols_tar": "39e076d96dbec6b4e86982bbda16f3a53a2a60c9bdc17828d88f6f9a0c7d1fd7",
}


def _record(role: str, data: dict[str, Any], expected: str | None = None) -> dict[str, Any]:
    path = Path(data.get("path", "")).resolve()
    if not path.is_file():
        raise FileNotFoundError(f"Missing local {role}: {path}. Automatic downloads are disabled")
    if data.get("access") != "existing-authorized" or not data.get("publisher"):
        raise PermissionError(f"{role} needs documented existing publisher-authorized access")
    if not re.fullmatch(r"[0-9a-f]{40}", data.get("publisher_revision", "")):
        raise ValueError(f"{role} needs a pinned publisher revision")
    digest = data.get("sha256", "")
    if not re.fullmatch(r"[0-9a-f]{64}", digest):
        raise ValueError(f"{role} needs an independently verified SHA-256")
    if expected is not None and digest != expected:
        raise ValueError(f"{role} manifest differs from the checked BioIR release digest")
    if sha256(path) != digest:
        raise ValueError(f"{role} SHA-256 mismatch: {path}")
    return {**data, "path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def verify_molecules(archive: str | Path, mol_dir: str | Path) -> dict[str, Any]:
    """Compare every staged molecule with the verified tar, without extraction."""
    root = Path(mol_dir).resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Missing local molecule directory: {root}")
    records = []
    seen = set()
    with tarfile.open(archive, "r:*") as handle:
        for member in handle:
            if member.isdir():
                continue
            relative = Path(member.name)
            if relative.is_absolute() or ".." in relative.parts or not member.isfile():
                raise ValueError("Molecule archive contains an unsafe member")
            if relative.parts and relative.parts[0] == "mols":
                relative = Path(*relative.parts[1:])
            if str(relative) in seen:
                raise ValueError("Molecule archive contains duplicate members")
            seen.add(str(relative))
            target = (root / relative).resolve()
            if not target.is_relative_to(root) or not target.is_file():
                raise ValueError(f"Molecule archive member is missing or escapes its directory: {relative}")
            with handle.extractfile(member) as source:
                digest = hashlib.file_digest(source, "sha256").hexdigest()
            if target.stat().st_size != member.size or sha256(target) != digest:
                raise ValueError(f"Molecule differs from the publisher archive: {relative}")
            records.append((str(relative), member.size, digest))
    if not records:
        raise ValueError("Molecule archive is empty")
    actual = {str(path.relative_to(root)) for path in root.rglob("*") if path.is_file()}
    if actual != seen:
        raise ValueError("Molecule directory has files absent from the publisher archive")
    tree_hash = hashlib.sha256(json.dumps(sorted(records), separators=(",", ":")).encode()).hexdigest()
    return {"path": str(root), "files": len(records), "tree_sha256": tree_hash, "archive_matched": True}


def verify_assets(arm: str, manifest: str | Path) -> dict[str, Any]:
    """Validate paths before any native import, so a local miss cannot fall through."""
    if arm not in ARMS:
        raise ValueError(f"Unsupported BioIR arm: {arm}")
    data = json.loads(Path(manifest).read_text())
    ckpt = data.get("checkpoint", {})
    path = Path(ckpt.get("path", ""))
    if not path.is_file():
        raise FileNotFoundError(f"Missing local checkpoint: {path}. Automatic downloads are disabled")
    expected_name = "boltz2_conf.ckpt" if arm == "bioir-boltz2" else "of3-p2-155k.pt"
    if path.name != expected_name:
        raise ValueError(f"This arm requires {expected_name}, never OpenBind or another checkpoint")
    publisher = "boltz-community/boltz-2" if arm == "bioir-boltz2" else "OpenFold/OpenFold3"
    if ckpt.get("publisher") != publisher:
        raise PermissionError(f"Checkpoint provenance must name its publisher: {publisher}")
    checked = {"checkpoint": _record("checkpoint", ckpt, BOLTZ_SHA256.get("checkpoint")
                                     if arm == "bioir-boltz2" else OPENFOLD3_P2_SHA256["checkpoint"])}
    if arm == "bioir-boltz2":
        checked["ccd"] = _record("ccd", data.get("ccd", {}), BOLTZ_SHA256["ccd"])
        checked["mols_tar"] = _record("mols_tar", data.get("mols_tar", {}), BOLTZ_SHA256["mols_tar"])
        checked["mol_dir"] = verify_molecules(checked["mols_tar"]["path"], data.get("mol_dir", ""))
    else:
        # Biotite's chemical component file, which both OpenFold3 arms read for every standard residue
        if Path(data.get("ccd", {}).get("path", "")).name != "components.bcif":
            raise ValueError("The OpenFold3 arms read one chemical component file, components.bcif")
        checked["ccd"] = _record("ccd", data["ccd"], OPENFOLD3_P2_SHA256["ccd"])
    return checked


# The two files of the OpenFold3 arms that the owner approved on 2026-10-06, as the download checked them on fuse:
# the publisher's s3://openfold3-data/openfold3-parameters/of3-p2-155k.pt, whose S3 ETag matched, and
# components.bcif, equal to the copy that OpenFold3's own setup placed in Biotite on 2026-09-28
# (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/setup_openfold.py:41-42,254). Both arms check these digests, as BioIR keeps
# no release digest for this checkpoint.
OPENFOLD3_P2_SHA256 = {
    "checkpoint": "af09eac4f29cef856633af07558cb143226fe95ebbef2c20921769d4a5f4bee4",
    "ccd": "473d845c8b250b188dbed9bf505ae206692a178a2a7c4869bf8f9de707ffcc0c",
}
