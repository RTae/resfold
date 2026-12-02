"""Native OpenFold3 reference outputs for the diffusion group (upstream OpenFold3, Apache 2.0).

For each batch of batch.py it runs the native trunk with 1 pass, adds the sample axis as the forward does
(benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:666-676), and then dumps, with the selected release's weights, on
the CPU in float32:

- ``schedule``: the noise schedules of 8 and of 200 steps (benchmarks-models/openfold3/openfold3/core/model/structure/diffusion_module.py:52-89);
- ``<batch>_sampler``: the sampler with 2 samples and 8 steps
  (benchmarks-models/openfold3/openfold3/core/model/structure/diffusion_module.py:256-482), under the rollout's no-grad and float32
  autocast, with the attention keywords that the rollout passes (benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:
  384-411 in 0.5.0, benchmarks-models/bioir/3rdparty/openfold-3/openfold3/projects/of3_all_atom/model.py:382-406 in 0.4.3). Hooks save the first denoiser call and its stages: the
  conditioning (``si``, ``zij``), the atom encoder (``ql``, ``cl``, ``plm``, ``ai``), the token transformer and the
  decoder. Every random draw is saved in call order (``draw/<index>``): the start noise, the quaternion normals and
  translations of each augmentation and the noise of each step. The run is repeated with the draws replayed and
  another seed, and the outputs must agree, so the record holds every draw;
- ``<batch>_denoise``: one denoiser call at three noise levels, the first and the second-last of the 200-step
  schedule and sigma_data, on noisy positions from a fixed generator.

``_common.py`` holds the paths::

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/diffusion.py \
        [--release 0.4.3|0.5.0] [case ...]

Array names: ``trunk/{s_input,s,z}`` (the inputs, before the sample axis), ``<module>/<call>/in|out/...``,
``out``, ``schedule/<steps>``, ``level/<index>/{t,xl_noisy,out}`` and ``draw/<index>``.
"""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.parity.openfold3 import _common  # noqa: E402

GROUP = "diffusion"
BATCHES = ("peptide", "protein", "complex")
SAMPLES, STEPS, FULL_STEPS = 2, 8, 200
TRUNK_PASSES = 1          # the session's recycle count matches it, so the meta's counts name the trunk that ran
STAGES = ("diffusion_module", "diffusion_module.diffusion_conditioning", "diffusion_module.atom_attn_enc",
          "diffusion_module.diffusion_transformer", "diffusion_module.atom_attn_dec")
KINDS = ("sampler", "denoise")
# The replayed run must equal the recorded one. A missing draw changes the positions by about the noise scale,
# far above this bound, while thread scheduling on the CPU moves them by rounding only.
REPLAY_TOLERANCE = 1e-4


def rollout_context(si_input: Any) -> Any:
    """The rollout's context: no grad and float32 autocast on the release's device type (``_common.autocast_device``).

    As benchmarks-models/openfold3/openfold3/projects/of3_all_atom/model.py:384-389 enters it.
    """
    import contextlib

    import torch

    stack = contextlib.ExitStack()
    stack.enter_context(torch.no_grad())
    stack.enter_context(torch.amp.autocast(device_type=_common.autocast_device(si_input), dtype=torch.float32))
    return stack


def sampler_call(batch: Any, trunk: dict[str, Any], noise: Any) -> dict[str, Any]:
    """The keywords of the sampler call, as the release's rollout passes them."""
    return dict(batch=batch, **trunk, noise_schedule=noise, no_rollout_samples=SAMPLES, use_conditioning=True,
                chunk_size=None, **_common.RELEASE.rollout, _mask_trans=True)


def denoise_call(batch: Any, trunk: dict[str, Any], xl_noisy: Any, t: Any) -> dict[str, Any]:
    """The keywords of one denoiser call, as the release's sampler passes them on."""
    return dict(batch=batch, xl_noisy=xl_noisy, token_mask=batch["token_mask"], atom_mask=batch["atom_mask"], t=t,
                **trunk, use_conditioning=True, chunk_size=None, **_common.RELEASE.rollout, _mask_trans=True)


def schedule(model: Any, steps: int) -> Any:
    import torch
    from openfold3.core.model.structure.diffusion_module import create_noise_schedule

    return create_noise_schedule(no_rollout_steps=steps, **model.config.architecture.noise_schedule,
                                 dtype=torch.float32, device=torch.device("cpu"))


def trunk_inputs(session: Any, name: str) -> tuple[dict[str, Any], dict[str, Any], dict[str, np.ndarray], Any]:
    """The batch with its sample axis, the trunk outputs with theirs, their arrays and the batch's meta."""
    import torch

    batch, batch_meta = _common.load_batch(name)
    with torch.no_grad():
        s_input, s, z = session.model.run_trunk(batch=batch, num_cycles=TRUNK_PASSES, inplace_safe=True)
    arrays = {"trunk/s_input": _common.to_numpy(s_input), "trunk/s": _common.to_numpy(s),
              "trunk/z": _common.to_numpy(z)}
    trunk = {"si_input": s_input.unsqueeze(1), "si_trunk": s.unsqueeze(1), "zij_trunk": z.unsqueeze(1)}
    batch, _ = _common.load_batch(name)     # again: the trunk changed nothing, but the forward starts from a copy
    return _common.sample_axis(batch), trunk, arrays, batch_meta


def run_case(session: Any, case: str) -> None:
    import torch

    model = session.model
    if case == "schedule":
        config = dict(model.config.architecture.noise_schedule)
        arrays = {f"schedule/{steps}": _common.to_numpy(schedule(model, steps)) for steps in (STEPS, FULL_STEPS)}
        digest = hashlib.sha256(json.dumps(config, sort_keys=True).encode()).hexdigest()
        _common.savez(GROUP, case, arrays, session.meta(digest, noise_schedule=config))
        return
    name, kind = case.rsplit("_", 1)
    inputs, _ = _common.load("batch", name)
    batch, trunk, arrays, batch_meta = trunk_inputs(session, name)
    extra: dict[str, Any] = {"batch": name, "batch_input_sha256": batch_meta["input_sha256"], "passes": TRUNK_PASSES}
    if kind == "sampler":
        noise = schedule(model, STEPS)
        call = sampler_call(batch, trunk, noise)
        torch.manual_seed(session.seed)
        with rollout_context(trunk["si_input"]), _common.Draws() as draws, \
                _common.Capture(model, STAGES) as capture:
            out = model.sample_diffusion(**call)
        torch.manual_seed(session.seed + 1)
        with rollout_context(trunk["si_input"]), _common.Draws(replay=draws.record):
            again = model.sample_diffusion(**call)
        scale = float(out.abs().max())
        replay = float((again - out).abs().max())
        if not replay <= REPLAY_TOLERANCE * max(scale, 1.0):
            raise RuntimeError(f"{case}: the replayed draws give positions {replay} away, so a draw is missing")
        draw_arrays, listing = draws.arrays()
        arrays |= capture.arrays | draw_arrays | {"out": _common.to_numpy(out),
                                                  "schedule": _common.to_numpy(noise)}
        extra |= dict(samples=SAMPLES, steps=STEPS, stages=list(STAGES), call_fields=capture.extra, draws=listing,
                      replay_max_abs_diff=replay)
    else:
        full = schedule(model, FULL_STEPS)
        sigma_data = float(model.config.architecture.shared.diffusion.sigma_data)
        levels = (float(full[0]), sigma_data, float(full[-2]))
        generator = torch.Generator().manual_seed(23)
        atoms = batch["atom_mask"].shape[-1]
        for index, level in enumerate(levels):
            t = torch.tensor(level)
            xl_noisy = level * torch.randn(1, SAMPLES, atoms, 3, generator=generator)
            with rollout_context(trunk["si_input"]):
                out = model.diffusion_module(**denoise_call(batch, trunk, xl_noisy, t))
            arrays |= {f"level/{index}/t": _common.to_numpy(t), f"level/{index}/xl_noisy": _common.to_numpy(xl_noisy),
                       f"level/{index}/out": _common.to_numpy(out)}
        extra |= dict(levels=list(levels), samples=SAMPLES)
    _common.savez(GROUP, case, arrays, session.meta(inputs, **extra))


def main(argv: list[str] | None = None) -> int:
    names = ["schedule", *(f"{name}_{kind}" for name in BATCHES for kind in KINDS)]
    cases = _common.cases_from_argv(dict.fromkeys(names), argv)
    session = _common.Session(GROUP, recycles=TRUNK_PASSES - 1, samples=SAMPLES, steps=STEPS)
    for case in cases:
        run_case(session, case)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
