"""The rule for a data path: absolute and outside /home, or under the cluster's data root SF_DATA.

On fuse, /home is full and shared, and the data root is /mnt/fuse4_data/tae. On ja, the data root is
/home/tae/sf_data, a volume of its own (benchmarks/cluster/gpu_env.sh:16,26). The installers hold the same rule in
benchmarks/programs/data_path.sh.
"""

from __future__ import annotations

import os
from pathlib import Path

HOME = Path("/home")


def _under(path: Path, root: Path) -> bool:
    """The path or its target lies at or under the root or the root's target."""
    return any(p.is_relative_to(r) for p in (path, path.resolve()) for r in (root, root.resolve()))


def data_root() -> Path | None:
    """SF_DATA when it names an absolute folder that does not hold all of /home, else None."""
    value = os.environ.get("SF_DATA", "")
    root = Path(value)
    if not value or not root.is_absolute() or _under(HOME, root):
        return None
    return root


def check_data_path(path: str | Path, what: str, outside: dict[str, Path] | None = None) -> Path:
    """Return the resolved path, or raise ValueError when it breaks the rule or lies in a folder of OUTSIDE.

    OUTSIDE maps a name for the message, such as "the repository", to a folder that the path must stay out of, also
    under SF_DATA. Only the path's target counts for SF_DATA, so a link or a ".." cannot leave the data root.
    """
    path = Path(path)
    outside = outside or {}
    names = "".join(f" and {name}" for name in outside)
    message = f"{what} must lie at an absolute path outside /home{names}, or under the data root SF_DATA: {path}"
    if not path.is_absolute():
        raise ValueError(message)
    root = data_root()
    in_root = root is not None and path.resolve().is_relative_to(root.resolve())
    if (_under(path, HOME) and not in_root) or any(_under(path, folder) for folder in outside.values()):
        raise ValueError(message)
    return path.resolve()
