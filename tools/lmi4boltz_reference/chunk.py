#!/usr/bin/env python3
"""Run pinned native LMI4Boltz with the three flags of the preprint's "+chunk" configuration.

The gate's part "MegaFold at Tier 2's settings and LMI4Boltz at 1 sample" adds this search (2026-10-08). The entry
adds three native options to the adapter's command line (tools/boltz2_reference/adapter.py, command_args) and nothing
else, so every other option keeps LMI4Boltz's default (benchmarks-models/lmi4boltz/src/boltz/main.py:903-938). The run records the
flags in its status. It checks that LMI4Boltz's command line and its model resolved them, and it ends a fit with an
error otherwise. The wrapping happens in install(), so an import of this module changes nothing.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

# The preprint's "+chunk" flags (LMI4Boltz preprint, page 3). LMI4Boltz's defaults are None, 128 and 1
CHUNK_FLAGS = {"chunk_size_transition_z": 32, "chunk_size_tri_attn": 64, "triangle_mult_gate_nchunks": 4}
PROGRAM = "lmi4boltz"


def chunk_argv(flags=CHUNK_FLAGS):
    """The six native words of the flags, in their order."""
    return [word for key, value in flags.items() for word in (f"--{key}", str(value))]


def resolved_problems(metadata, fit):
    """Each flag that LMI4Boltz's command line or its model resolved to another value. The model's settings are its
    predict_args, which a run records in predict_step (tools/boltz2_reference/adapter.py:236,250). A run that failed
    before that has none, so only a fit must hold them."""
    settings = metadata.get("resolved_settings") or {}
    runtime = settings.get("runtime") or {}
    problems = []
    for where, values in (("command line", settings.get("cli")), ("model", runtime.get("predict_args"))):
        if values is None:
            if where == "command line" or fit:
                problems.append(f"the {where} resolved no settings")
            continue
        problems += [f"the {where} resolved {key} {values.get(key)!r}, not {value}"
                     for key, value in CHUNK_FLAGS.items() if values.get(key) != value]
    return problems


def install(adapter):
    """Wrap the adapter's command line and execute for this entry's process only."""
    command_args, execute = adapter.command_args, adapter.execute

    def chunked_args(args):
        if args.program != PROGRAM:
            raise ValueError(f"the preprint's chunk flags apply to LMI4Boltz only, not {args.program}")
        return [*command_args(args), *chunk_argv()]

    def chunked_execute(args, measurement):
        # The record goes into the measurement's metadata first, so a failed run keeps it too
        # (tools/tier2_reference/runner.py:170-172)
        measurement.metadata["lmi_chunk_flags"] = dict(CHUNK_FLAGS)
        try:
            result = execute(args, measurement)
        except BaseException:
            measurement.metadata["lmi_chunk_problems"] = resolved_problems(measurement.metadata, fit=False)
            raise
        problems = resolved_problems(measurement.metadata, fit=True)
        measurement.metadata["lmi_chunk_problems"] = problems
        if problems:
            raise RuntimeError("LMI4Boltz did not run the preprint's chunk flags: " + "; ".join(problems))
        return result

    adapter.command_args, adapter.execute = chunked_args, chunked_execute


if __name__ == "__main__":
    from tools.boltz2_reference import adapter as boltz_adapter
    from tools.tier2_reference.runner import main

    install(boltz_adapter)
    raise SystemExit(main(PROGRAM))
