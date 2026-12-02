"""Native OpenFold3 reference outputs for the trunk group (upstream OpenFold3, Apache 2.0).

For each batch of batch.py it runs the native trunk, ``OpenFold3.run_trunk``
(benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:175-325), with 2 passes, with the selected release's weights, on the CPU in float32. Hooks save the inputs
and outputs of each stage of both passes: the input embedder (``s_input``, ``s_init``, ``z_init``), the template
module, the MSA embedder, the MSA module, the first pairformer block and the whole pairformer. The random draws of
the MSA sampler are saved in call order (``draw/<index>``), so the port replays the same row selection. The case
``peptide_deep`` has more rows than the sampler keeps, so its record holds the ``randperm`` of the selection
(benchmarks-models/openfold3/openfold3/core/model/feature_embedders/input_embedders.py:403-405). The case
``<batch>_templates`` runs the template module on synthetic template features with 2 templates, as native inference
without templates only feeds empty ones (``_common.py`` holds the paths)::

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/trunk.py \\
        [--release 0.4.3|0.5.0] [case ...]

Array names: ``<module>/<call>/in/<argument>``, ``<module>/<call>/out[/<index>]``, ``out/{s_input,s,z}`` and
``draw/<index>``. The batch itself stays in batch/<batch>.npz.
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

GROUP = "trunk"
BATCHES = ("peptide", "protein", "complex")
DEEP = "peptide_deep"
PASSES = 2
TEMPLATES = 2
STAGES = ("input_embedder", "template_embedder", "msa_module_embedder", "msa_module", "pairformer_stack.blocks.0",
          "pairformer_stack")
TEMPLATE_STAGES = ("template_embedder.template_pair_embedder", "template_embedder.template_pair_stack.blocks.0",
                   "template_embedder.template_pair_stack")
TEMPLATE_KEYS = ("template_restype", "template_pseudo_beta_mask", "template_backbone_frame_mask",
                 "template_distogram", "template_unit_vector")
OFF = {"use_deepspeed_evo_attention": False, "use_cueq_triangle_kernels": False,
       "use_triton_triangle_kernels": False, "use_lma": False}


def synthetic_templates(batch: dict[str, Any], seed: int, count: int = TEMPLATES) -> dict[str, Any]:
    """Template features with a non-zero distogram, unit vectors and masks with holes, on the real tokens.

    The shapes follow the forward's docstring (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:569-580). Each feature keeps the dtype of the batch's own
    empty template feature when the batch holds one.
    """
    import torch

    generator = torch.Generator().manual_seed(seed)
    token = batch["token_mask"].float()                    # [1, N]
    n = token.shape[-1]
    restype = torch.nn.functional.one_hot(torch.randint(0, 20, (1, count, n), generator=generator), 32).float()
    beta = (torch.rand(1, count, n, generator=generator) > 0.1).float() * token[:, None]
    frame = (torch.rand(1, count, n, generator=generator) > 0.1).float() * token[:, None]
    bins = torch.randint(0, 39, (1, count, n, n), generator=generator)
    distogram = torch.nn.functional.one_hot(bins, 39).float() * (beta[..., :, None] * beta[..., None, :])[..., None]
    vector = torch.randn(1, count, n, n, 3, generator=generator)
    vector = vector / vector.norm(dim=-1, keepdim=True) * (frame[..., :, None] * frame[..., None, :])[..., None]
    features = dict(zip(TEMPLATE_KEYS, (restype, beta, frame, distogram, vector), strict=True))
    return {key: value.to(batch[key].dtype) if key in batch else value for key, value in features.items()}


def trunk_case(session: Any, case: str) -> None:
    import torch

    batch, batch_meta = _common.load_batch(case)
    inputs, _ = _common.load("batch", case)
    with torch.no_grad(), _common.Draws() as draws, \
            _common.Capture(session.model, STAGES, calls=PASSES) as capture:
        s_input, s, z = session.model.run_trunk(batch=batch, num_cycles=PASSES, inplace_safe=True)
    arrays = dict(capture.arrays)
    arrays |= {"out/s_input": _common.to_numpy(s_input), "out/s": _common.to_numpy(s), "out/z": _common.to_numpy(z)}
    draw_arrays, listing = draws.arrays()
    if case == DEEP and not any(draw["fn"] == "randperm" for draw in listing):
        raise RuntimeError(f"{case}: the MSA sampler drew no randperm, so the row selection is not recorded")
    arrays |= draw_arrays
    _common.savez(GROUP, case, arrays, session.meta(
        inputs, batch=case, batch_input_sha256=batch_meta["input_sha256"], passes=PASSES, stages=list(STAGES),
        call_fields=capture.extra, draws=listing))


def template_call(batch: Any, z: Any, pair_mask: Any) -> dict[str, Any]:
    """The keywords of the template module call, as the trunk passes them, every kernel and offload off."""
    return dict(batch=batch, z=z, pair_mask=pair_mask, chunk_size=None, _mask_trans=True, **OFF, inplace_safe=False,
                offload_inference=False)


def template_case(session: Any, case: str) -> None:
    import torch

    name = case.removesuffix("_templates")
    batch, batch_meta = _common.load_batch(name)
    batch |= synthetic_templates(batch, seed=7 + len(name))
    token = batch["token_mask"].float()
    pair_mask = token[..., None] * token[..., None, :]
    width = session.model.layer_norm_z.weight.shape[0]
    z = torch.randn(*pair_mask.shape, width, generator=torch.Generator().manual_seed(11))
    arrays: dict[str, np.ndarray] = {}
    fields: dict[str, Any] = {}
    _common.flatten({key: batch[key] for key in TEMPLATE_KEYS} | {"z": z, "pair_mask": pair_mask}, "in", arrays,
                    fields)
    inputs = dict(arrays)
    with torch.no_grad(), _common.Capture(session.model, TEMPLATE_STAGES) as capture:
        out = session.model.template_embedder(**template_call(batch, z, pair_mask))
    arrays |= capture.arrays | {"out": _common.to_numpy(out)}
    _common.savez(GROUP, case, arrays, session.meta(
        inputs, batch=name, batch_input_sha256=batch_meta["input_sha256"], templates=TEMPLATES,
        stages=list(TEMPLATE_STAGES), call_fields=capture.extra))


def main(argv: list[str] | None = None) -> int:
    available = {name: trunk_case for name in (*BATCHES, DEEP)} | {
        f"{name}_templates": template_case for name in BATCHES}
    cases = _common.cases_from_argv(available, argv)
    session = _common.Session(GROUP, recycles=PASSES - 1)     # so the meta's counts name the passes that ran
    for case in cases:
        available[case](session, case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
