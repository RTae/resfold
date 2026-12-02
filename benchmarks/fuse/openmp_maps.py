"""Report mapped OpenMP libraries after importing modules in the given order.

Two paths mean two runtimes and thread teams; ldd alone cannot establish this.
Without /proc/self/maps the result is unchecked. Commands: README.md.
"""

from __future__ import annotations

import importlib
import re
import sys
from pathlib import Path

OPENMP = re.compile(r"/lib(gomp|iomp5|omp)\b[^/]*\.so")


def openmp_paths(maps: str) -> list[str]:
    """The distinct paths of the OpenMP libraries in the text of a ``/proc/<pid>/maps`` file."""
    paths = set()
    for line in maps.splitlines():
        fields = line.split(maxsplit=5)
        if len(fields) == 6:
            path = fields[5].removesuffix(" (deleted)").strip()
            if OPENMP.search(path):
                paths.add(path)
    return sorted(paths)


def main(argv=None) -> int:
    names = sys.argv[1:] if argv is None else argv
    for name in names:
        try:
            module = importlib.import_module(name)
        except Exception as error:  # noqa: BLE001 - the record names the module that failed
            print(f"FAIL: import {name}: {type(error).__name__}: {error}")
            return 1
        print(f"import {name}: {getattr(module, '__file__', '')}")
    maps = Path("/proc/self/maps")
    if not maps.is_file():
        print("openmp unchecked: no /proc/self/maps")
        return 0
    paths = openmp_paths(maps.read_text())
    print(f"openmp {len(paths)} path(s) after importing {' then '.join(names)}")
    for path in paths:
        print(f"   {path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
