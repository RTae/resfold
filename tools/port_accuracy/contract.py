"""The contract that the hooks of the port accuracy job script share (``benchmarks/accuracy/port_accuracy.sh``, header).

The script runs each hook as ``$NATIVE_PY HOOK ARGS`` and reads its exit code and its last output line. A hook exits
0 on success, 2 on a refused input and 1 otherwise, and prints its reason last. A refused input is a ``ValueError``,
as every check of the converter, the batch checks and the writers raises one. argparse also exits 2 on a wrong
argument list. The script names a pair by its port (``boltz2``, ``openfold3``, ``opendde``) and the converter by its
native program, so ``program_of`` maps one onto the other.
"""

import sys
import traceback

PAIR_PROGRAM = {"boltz2": "boltz2", "openfold3": "openfold3-p2", "opendde": "opendde"}


def program_of(pair):
    """The converter's program of a pair of the job script."""
    if pair not in PAIR_PROGRAM:
        raise ValueError(f"pair {pair!r} is not one of {sorted(PAIR_PROGRAM)}")
    return PAIR_PROGRAM[pair]


def run(main, argv=None):
    """Call ``main(argv)`` and return the hook's exit code: 2 on a ``ValueError``, 1 on any other exception (after its
    traceback), with the reason as the last output line."""
    try:
        return main(argv)
    except ValueError as error:
        sys.stderr.flush()
        print(error, flush=True)
        return 2
    except Exception as error:  # noqa: BLE001 - every other failure is exit 1, with its reason last
        traceback.print_exc(file=sys.stdout)
        sys.stderr.flush()
        print(f"{type(error).__name__}: {error}", flush=True)
        return 1
