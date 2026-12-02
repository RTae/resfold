#!/usr/bin/env python3
"""Dump the native Boltz-2 confidence module of each stored batch, on the stored trunk outputs and samples.

The module runs as ``Boltz2.forward`` calls it (``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:585-605``), one
sample at a time (``run_confidence_sequentially=True`` in ``predict_step``, ``boltz2.py:1059-1066``), on the
2 samples of ``diffusion.py``. It rebuilds the pair-init terms with its own weights
(``benchmarks-models/boltz2/src/boltz/model/modules/confidencev2.py:157-170``), so the dumps use the released weights.
Hooks save the integer distance bins, the 8-block pairformer and the heads of each sample. ``confidence_score`` follows
``predict_step`` (``boltz2.py:1083-1094``).

Writes ``<out>/heads/<case>.npz``: ``in/{s_inputs,s,z,pdistogram,x_pred}``, the hooked stages and
``out/<key>`` for every output, with the chain-pair ipTM as ``out/pair_chains_iptm/<i>/<j>``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
import torch  # noqa: E402

# ``dist_bins/<sample>/args/0`` holds the integer distance bins that native embeds (confidencev2.py:198-199).
HOOKS = {"dist_bins": "confidence_module.dist_bin_pairwise_embed",
         "pairformer_stack": "confidence_module.pairformer_stack", "heads": "confidence_module.confidence_heads"}
INPUT_GROUPS = ("batch", "trunk", "diffusion")


def confidence_score(out: dict) -> torch.Tensor:
    """``predict_step``'s score: ipTM, or pTM when every ipTM is zero, with 4 parts of the complex pLDDT."""
    iptm = out["iptm"] if not torch.allclose(out["iptm"], torch.zeros_like(out["iptm"])) else out["ptm"]
    return (4 * out["complex_plddt"] + iptm) / 5


def inputs(case: str) -> dict:
    trunk = _common.load_npz(_common.stored_path("trunk", case))
    diffusion = _common.load_npz(_common.stored_path("diffusion", case))
    return {"s_inputs": trunk["s_inputs"], "s": trunk["out/s"], "z": trunk["out/z"],
            "pdistogram": trunk["out/pdistogram"], "x_pred": diffusion["sample/coords"]}


def run(model, feats: dict, x: dict) -> tuple[dict, dict]:
    with _common.DrawRecorder() as draws, _common.Capture(model, HOOKS, outputs_only=("heads",)) as capture:
        _common.assert_no_autocast()
        out = model.confidence_module(
            s_inputs=x["s_inputs"], s=x["s"], z=x["z"], x_pred=x["x_pred"], feats=feats,
            pred_distogram_logits=x["pdistogram"][:, :, :, 0], multiplicity=_common.SAMPLES, run_sequentially=True,
            use_kernels=False)
    draws.expect(randperm=0, randn=0)
    arrays, skipped = {f"in/{key}": value for key, value in x.items()}, list(capture.skipped)
    _common.flatten("out", out, arrays, skipped)
    arrays["out/confidence_score"] = confidence_score(out)
    return arrays | capture.arrays, {"hook_calls": capture.counts, "skipped": skipped, "draw_counts": draws.counts}


def main(argv=None) -> int:
    args = _common.run_cli(__doc__.split("\n\n")[0], argv, cases=_common.structure_cases())
    model = _common.load_model(threads=args.threads)
    provenance = _common.provenance()
    for case in args.case:
        with torch.no_grad():
            arrays, meta = run(model, _common.load_batch(case), inputs(case))
        path = _common.savez("heads", case, arrays, {**meta, "samples": _common.SAMPLES, "provenance": provenance,
                                                     "inputs": _common.stored_inputs(case, INPUT_GROUPS)})
        print(f"{case} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
