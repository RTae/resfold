"""The table of models: each model name and its package in ``src/models/``.

A driver picks a model package here. ``af3``, ``openfold3`` and ``boltz2`` are
ported. RESERVED holds the names of later ports, none now, and :func:`package` refuses them with :class:`NotPortedError`. The
table names each package by string and imports it only when asked, so this module loads no model.

``python -m src.models.registry <name>`` prints the package of a ported model. It exits with 2 and
"not ported" for a reserved name, and with 2 for an unknown name.
"""

from __future__ import annotations

import importlib
import sys

__all__ = ["EXIT_NOT_PORTED", "NotPortedError", "PORTED", "RESERVED", "entry", "main", "package"]

PORTED = {"af3": "src.models.af3", "openfold3": "src.models.openfold3", "boltz2": "src.models.boltz2"}
RESERVED: tuple[str, ...] = ()
EXIT_NOT_PORTED = 2


class NotPortedError(LookupError):
    """A reserved model that has no package yet."""


def package(name: str) -> str:
    """The dotted package of model ``name``."""
    if name in PORTED:
        return PORTED[name]
    if name in RESERVED:
        raise NotPortedError(f"model {name!r} is not ported")
    raise KeyError(f"unknown model {name!r}, known: {', '.join([*PORTED, *RESERVED])}")


def entry(name: str):
    """The entry module of model ``name`` (``src.models.protocol.ModelEntry``), imported now."""
    return importlib.import_module(f"{package(name)}.entry")


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("usage: python -m src.models.registry <model>", file=sys.stderr)
        return EXIT_NOT_PORTED
    try:
        print(package(args[0]))
    except NotPortedError as error:
        print(error, file=sys.stderr)
        return EXIT_NOT_PORTED
    except KeyError as error:
        print(error.args[0], file=sys.stderr)
        return EXIT_NOT_PORTED
    return 0


if __name__ == "__main__":
    sys.exit(main())
