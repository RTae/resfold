"""The SHA-256 of a file, which the scripts that record an input, a weight file or a batch share.

Import it where the repository is on the import path (``from tools.hashing import sha256``). A script that runs
without the repository on its path, such as one in a native program's environment, keeps its own few lines.
"""

import hashlib
from pathlib import Path


def sha256(path) -> str:
    """The SHA-256 of the file at ``path``, in hexadecimal, read in blocks of 1 MiB."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()
