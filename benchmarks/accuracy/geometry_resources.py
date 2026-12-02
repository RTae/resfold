"""Pin the public CCP4 scoring restraints. Never read or replace the AF3 CCD."""

from __future__ import annotations

import argparse
import hashlib
import re
from pathlib import Path
from urllib.request import urlopen

REVISION = "15e7134789cc8f835c725eb13483ec61338a30ca"
BASE = f"https://raw.githubusercontent.com/MonomerLibrary/monomers/{REVISION}"
COMPONENTS = "ALA ARG ASN ASP CYS GLN GLU GLY HIS ILE LEU LYS MET PHE PRO SER THR TRP TYR VAL A C G U".split()
FILES = tuple(sorted(["links_and_mods.cif", "ener_lib.cif", *(f"{x[0].lower()}/{x}.cif" for x in COMPONENTS)]))
MAX_BYTES = 12 * 1024 * 1024


def inventory(root: Path) -> str:
    """Return sha256sum-format lines in path order for the complete scoring set."""
    root = Path(root)
    if root.is_symlink() or not root.is_dir():
        raise ValueError("a real scoring dictionary directory is required")
    paths = set()
    for entry in root.rglob("*"):
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise ValueError("scoring dictionary contains a link or special file")
        if entry.is_file():
            paths.add(entry.relative_to(root).as_posix())
    if paths != set(FILES):
        raise ValueError("scoring dictionary file set is incomplete or unexpected")
    lines = []
    for name in FILES:
        path = root / name
        if not 0 < path.stat().st_size <= MAX_BYTES:
            raise ValueError("invalid scoring restraint file size")
        lines.append(f"{hashlib.sha256(path.read_bytes()).hexdigest()}  {name}\n")
    return "".join(lines)


def verify_monlib(root: Path, expected_sha: str) -> str:
    if not re.fullmatch(r"[0-9a-f]{64}", expected_sha):
        raise ValueError("expected the independent SHA-256 of the scoring dictionary inventory")
    actual = hashlib.sha256(inventory(root).encode("ascii")).hexdigest()
    if actual != expected_sha:
        raise ValueError("scoring dictionary does not match its frozen SHA-256")
    return actual


def fetch(root: Path) -> None:
    root.mkdir(mode=0o700, exist_ok=False)
    for name in FILES:
        path = root / name
        path.parent.mkdir(mode=0o700, exist_ok=True)
        # Only fixed, revision-pinned public dictionary paths. No user input leaves the host.
        with urlopen(f"{BASE}/{name}", timeout=20) as response:
            content = response.read(MAX_BYTES + 1)
        if not 0 < len(content) <= MAX_BYTES or b"data_" not in content[:65536]:
            raise ValueError(f"invalid public restraint file: {name}")
        with path.open("xb") as stream:
            stream.write(content)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--expected-sha256", required=True)
    parser.add_argument("--fetch", action="store_true", help="download public data into a new directory first")
    args = parser.parse_args()
    if args.fetch:
        fetch(args.directory)
    print(verify_monlib(args.directory, args.expected_sha256))


if __name__ == "__main__":
    main()
