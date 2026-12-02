"""Native OpenFold3 reference outputs for the heads group (upstream OpenFold3, Apache 2.0).

For each batch of batch.py it runs the native auxiliary heads
(benchmarks-models/openfold3/openfold3/core/model/heads/head_modules.py:92-263) with the selected release's weights, on the CPU in
float32, on random trunk outputs and random positions of 2 samples, under the float32 autocast of the forward
(benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:419-439, on "cuda" in 0.4.3 as
benchmarks-models/bioir/3rdparty/openfold-3/openfold3/projects/of3_all_atom/model.py:417-418 enters it). The PAE head exists only when
the config turns it on (benchmarks-models/bioir/3rdparty/openfold-3/openfold3/core/model/heads/head_modules.py:83-90), and the meta
lists each head that the model lacks. Hooks save the inputs and outputs of the distogram head, the pairformer embedding and its 4-block
stack, and the pLDDT, experimentally resolved, PDE and PAE heads (``_common.py`` holds the paths)::

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/heads.py \
        [--release 0.4.3|0.5.0] [case ...]

Array names: ``in/{si_input,si_trunk,zij_trunk,atom_positions_predicted}``, ``<module>/<call>/in|out/...`` and
``out/<logits>``.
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

GROUP = "heads"
BATCHES = ("peptide", "protein", "complex")
SAMPLES = 2
HEADS = ("distogram", "pairformer_embedding", "pairformer_embedding.pairformer_stack", "plddt",
         "experimentally_resolved", "pde", "pae")
OFF = {"use_deepspeed_evo_attention": False, "use_cueq_triangle_kernels": False,
       "use_triton_triangle_kernels": False, "use_lma": False}


def random_trunk(model: Any, batch: dict[str, Any], seed: int) -> dict[str, Any]:
    """Random trunk outputs with the sample axis, and random positions of SAMPLES samples about 8 Angstrom apart."""
    import torch

    generator = torch.Generator().manual_seed(seed)
    n = batch["token_mask"].shape[-1]
    atoms = batch["atom_mask"].shape[-1]
    widths = (model.input_embedder.linear_s.weight.shape[1], model.layer_norm_s.weight.shape[0],
              model.layer_norm_z.weight.shape[0])
    return {"si_input": torch.randn(1, 1, n, widths[0], generator=generator),
            "si_trunk": torch.randn(1, 1, n, widths[1], generator=generator),
            "zij_trunk": torch.randn(1, 1, n, n, widths[2], generator=generator),
            "atom_positions_predicted": 8.0 * torch.randn(1, SAMPLES, atoms, 3, generator=generator)}


def heads_call(batch: Any, trunk: dict[str, Any]) -> dict[str, Any]:
    """The keywords of the heads call, as the forward passes them (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:
    425-437)."""
    output = {key: trunk[key] for key in ("si_trunk", "zij_trunk", "atom_positions_predicted")}
    return dict(batch=batch, si_input=trunk["si_input"], output=output, use_zij_trunk_embedding=True, chunk_size=None,
                **OFF, inplace_safe=True, offload_inference=False, _mask_trans=True)


def present(model: Any) -> tuple[tuple[str, ...], list[str]]:
    """The submodule names of the heads that the model holds, and the heads that it lacks."""
    names = tuple(f"aux_heads.{name}" for name in HEADS if hasattr(model.aux_heads, name.split(".")[0]))
    return names, [name for name in HEADS if f"aux_heads.{name}" not in names]


def run_case(session: Any, case: str) -> None:
    import torch

    model = session.model
    batch, batch_meta = _common.load_batch(case)
    batch = _common.sample_axis(batch)
    trunk = random_trunk(model, batch, seed=31 + len(case))
    arrays: dict[str, np.ndarray] = {}
    fields: dict[str, Any] = {}
    _common.flatten(trunk, "in", arrays, fields)
    inputs, _ = _common.load("batch", case)
    inputs |= arrays
    names, absent = present(model)
    with torch.no_grad(), torch.amp.autocast(device_type=_common.autocast_device(trunk["si_trunk"]),
                                             dtype=trunk["si_trunk"].dtype), \
            _common.Capture(model, names) as capture:
        logits = model.aux_heads(**heads_call(batch, trunk))
    arrays |= capture.arrays
    _common.flatten(logits, "out", arrays, fields)
    _common.savez(GROUP, case, arrays, session.meta(
        inputs, batch=case, batch_input_sha256=batch_meta["input_sha256"], samples=SAMPLES, stages=list(names),
        absent_heads=absent,
        call_fields=capture.extra | fields))


def main(argv: list[str] | None = None) -> int:
    cases = _common.cases_from_argv(dict.fromkeys(BATCHES), argv)
    session = _common.Session(GROUP, samples=SAMPLES)
    for case in cases:
        run_case(session, case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
