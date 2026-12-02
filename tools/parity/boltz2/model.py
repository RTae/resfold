#!/usr/bin/env python3
"""Dump the whole native Boltz-2 forward of each stored batch, with every value-changing draw recorded.

It calls ``Boltz2.forward`` as ``predict_step`` does (``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:1059-1066``),
with 1 recycling step (2 trunk passes), 2 samples and 8 steps, on the CPU in float32 without autocast.
The recorder saves the MSA permutation of each pass and the ``1 + 3 * 8`` normal draws of the sampler in
call order, and refuses any other draw, so the port replays the same forward by injection.

Writes ``<out>/model/<case>.npz``: ``out/<key>`` for every output (trunk single and pair, the distogram,
the coordinates of every padded atom slot, every confidence logit and score) and ``draw/<i>/<kind>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
import torch  # noqa: E402
from heads import confidence_score  # noqa: E402


def run(model, feats: dict) -> tuple[dict, dict]:
    with torch.no_grad(), _common.DrawRecorder() as draws:
        _common.assert_no_autocast()
        out = model(feats, recycling_steps=_common.RECYCLING_STEPS, num_sampling_steps=_common.STEPS,
                    diffusion_samples=_common.SAMPLES, max_parallel_samples=None, run_confidence_sequentially=True)
    draws.expect(randperm=_common.RECYCLING_STEPS + 1, randn=1 + 3 * _common.STEPS)
    arrays, skipped = {}, []
    _common.flatten("out", out, arrays, skipped)
    arrays["out/confidence_score"] = confidence_score(out)
    return arrays | draws.arrays(), {"skipped": skipped, "draw_counts": draws.counts}


def main(argv=None) -> int:
    args = _common.run_cli(__doc__.split("\n\n")[0], argv, cases=_common.structure_cases())
    model = _common.load_model(threads=args.threads)
    provenance = _common.provenance()
    for case in args.case:
        arrays, meta = run(model, _common.load_batch(case))
        path = _common.savez("model", case, arrays, {**meta, "recycling_steps": _common.RECYCLING_STEPS,
                                                     "samples": _common.SAMPLES, "steps": _common.STEPS,
                                                     "inputs": _common.stored_inputs(case, ("batch",)),
                                                     "provenance": provenance})
        print(f"{case} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
