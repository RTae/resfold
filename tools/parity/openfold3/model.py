"""Native OpenFold3 reference outputs for the model group (upstream OpenFold3, Apache 2.0).

For each batch of batch.py it runs the whole native forward, ``OpenFold3.forward``
(benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:515-727), with 1 recycle (2 trunk passes), 2 samples and 8 steps, with the selected release's
weights, on the CPU in float32. It saves the trunk single and pair, the atom positions and every logit, and every random draw in
call order (``draw/<index>``). The forward then runs again with the draws replayed and another seed, and its outputs
must agree, so the record holds every draw (``_common.py`` holds the paths)::

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/model.py \\
        [--release 0.4.3|0.5.0] [case ...]

Array names: ``out/<output>`` and ``draw/<index>``.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.parity.openfold3 import _common  # noqa: E402

GROUP = "model"
BATCHES = ("peptide", "peptide_deep", "protein", "complex")     # peptide_deep: see trunk.py
RECYCLES, SAMPLES, STEPS = 1, 2, 8
REPLAY_TOLERANCE = 1e-4     # as diffusion.py: a missing draw moves the outputs far above it


def forward(model: Any, case: str, seed: int, replay: list[dict[str, Any]] | None = None) -> tuple[dict, Any]:
    import torch

    batch, _ = _common.load_batch(case)
    torch.manual_seed(seed)
    with torch.no_grad(), _common.Draws(replay=replay) as draws:
        _, output = model(batch)
    return output, draws


def run_case(session: Any, case: str) -> None:
    output, draws = forward(session.model, case, session.seed)
    again, _ = forward(session.model, case, session.seed + 1, replay=draws.record)
    replay = {}
    for key, value in output.items():
        if hasattr(value, "shape"):
            scale = max(float(value.abs().max()), 1.0)
            replay[key] = float((again[key] - value).abs().max())
            if not replay[key] <= REPLAY_TOLERANCE * scale:
                raise RuntimeError(f"{case}: the replayed draws move {key} by {replay[key]}, so a draw is missing")
    arrays: dict[str, np.ndarray] = {}
    fields: dict[str, Any] = {}
    _common.flatten(output, "out", arrays, fields)
    draw_arrays, listing = draws.arrays()
    arrays |= draw_arrays
    inputs, batch_meta = _common.load("batch", case)
    _common.savez(GROUP, case, arrays, session.meta(
        inputs, batch=case, batch_input_sha256=batch_meta["input_sha256"], recycles=RECYCLES, passes=RECYCLES + 1,
        samples=SAMPLES, steps=STEPS, output_fields=fields, draws=listing, replay_max_abs_diff=replay))


def main(argv: list[str] | None = None) -> int:
    cases = _common.cases_from_argv(dict.fromkeys(BATCHES), argv)
    session = _common.Session(GROUP, recycles=RECYCLES, samples=SAMPLES, steps=STEPS)
    for case in cases:
        run_case(session, case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
