#!/usr/bin/env python3
"""Dump the native Boltz-2 trunk of each stored batch: the input embeddings, 2 trunk passes and the trunk heads.

The trunk runs as ``Boltz2.forward`` runs it (``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:414-491,546-548``), with the
native modules called in that order and no kernels. A recorder saves the MSA permutation of each pass
(``benchmarks-models/boltz2/src/boltz/model/modules/trunkv2.py:632``), the only trunk draw that changes values, so the port
replays it. Hooks save the template module, the MSA module, its first block and the pairformer after its
first block and after all 64, per pass.

Writes ``<out>/trunk/<case>.npz``: ``s_inputs``, ``s_init``, ``z_init``, ``rel_pos``, ``pass/<i>/{s,z}``, the
hooked stages, ``out/{s,z,pdistogram,pbfactor}`` and ``draw/<i>/randperm``. ``diffusion.py`` and
``heads.py`` read ``out/*``, ``s_inputs`` and ``rel_pos``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
import torch  # noqa: E402

HOOKS = {
    "template": "template_module",
    "msa": "msa_module",
    "msa_block0": "msa_module.layers.0",
    "pairformer_block0": "pairformer_module.layers.0",
    "pairformer": "pairformer_module",
}
OUTPUTS_ONLY = ("template", "msa", "pairformer")


def run_trunk(model, feats: dict, recycling_steps: int = _common.RECYCLING_STEPS) -> dict:
    """``boltz2.py:414-491,546-548`` without training branches. Returns every stage by name."""
    out = {}
    s_inputs = model.input_embedder(feats)
    s_init = model.s_init(s_inputs)
    z_init = model.z_init_1(s_inputs)[:, :, None] + model.z_init_2(s_inputs)[:, None, :]
    relative_position_encoding = model.rel_pos(feats)
    z_init = z_init + relative_position_encoding
    z_init = z_init + model.token_bonds(feats["token_bonds"].float())
    if model.bond_type_feature:
        z_init = z_init + model.token_bonds_type(feats["type_bonds"].long())
    z_init = z_init + model.contact_conditioning(feats)
    out |= {"s_inputs": s_inputs, "s_init": s_init, "z_init": z_init, "rel_pos": relative_position_encoding}
    s, z = torch.zeros_like(s_init), torch.zeros_like(z_init)
    mask = feats["token_pad_mask"].float()
    pair_mask = mask[:, :, None] * mask[:, None, :]
    for i in range(recycling_steps + 1):
        s = s_init + model.s_recycle(model.s_norm(s))
        z = z_init + model.z_recycle(model.z_norm(z))
        if model.use_templates:
            z = z + model.template_module(z, feats, pair_mask, use_kernels=False)
        z = z + model.msa_module(z, s_inputs, feats, use_kernels=False)
        s, z = model.pairformer_module(s, z, mask=mask, pair_mask=pair_mask, use_kernels=False)
        out |= {f"pass/{i}/s": s, f"pass/{i}/z": z}
    out |= {"out/s": s, "out/z": z, "out/pdistogram": model.distogram_module(z)}
    if model.predict_bfactor:
        out["out/pbfactor"] = model.bfactor_module(s)
    return out


def main(argv=None) -> int:
    args = _common.run_cli(__doc__.split("\n\n")[0], argv, cases=_common.structure_cases())
    model = _common.load_model(threads=args.threads)
    provenance = _common.provenance()
    for case in args.case:
        feats = _common.load_batch(case)
        with torch.no_grad(), _common.DrawRecorder() as draws, \
                _common.Capture(model, HOOKS, outputs_only=OUTPUTS_ONLY) as capture:
            _common.assert_no_autocast()
            stages = run_trunk(model, feats)
        draws.expect(randperm=_common.RECYCLING_STEPS + 1, randn=0)
        arrays = {**stages, **capture.arrays, **draws.arrays()}
        meta = {"recycling_steps": _common.RECYCLING_STEPS, "hook_calls": capture.counts, "skipped": capture.skipped,
                "draw_counts": draws.counts, "inputs": _common.stored_inputs(case, ("batch",)), "provenance": provenance}
        path = _common.savez("trunk", case, arrays, meta)
        print(f"{case} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
