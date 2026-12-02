#!/usr/bin/env python3
"""Dump the native Boltz-2 diffusion of each stored batch, from the stored trunk outputs.

Stages, as ``Boltz2.forward`` and ``AtomDiffusion.sample`` run them
(``benchmarks-models/boltz2/src/boltz/model/models/boltz2.py:505-544``, ``benchmarks-models/boltz2/src/boltz/model/modules/diffusionv2.py:295-529``):

- the diffusion conditioning: the pairwise conditioner, the atom encoder and the six cached outputs
  except ``to_keys``, a function;
- the schedule of 8 and of 200 steps;
- at three noise levels of the 8-step schedule: the single conditioning and one denoiser call of 2
  samples on seeded positions, with the atom encoder, the token transformer and the atom decoder;
- the weighted rigid alignment on a fixed pair of point clouds with a mask;
- the sampler with 2 samples and 8 steps. A recorder saves its ``1 + 3 * 8`` normal draws in call order:
  the start positions, then per step the quaternions, the translation and the noise
  (``diffusionv2.py:344-345,351-353,376-377``, ``benchmarks-models/boltz2/src/boltz/model/modules/utils.py:46-53,263-284``).

Writes ``<out>/diffusion/<case>.npz``. ``heads.py`` reads ``sample/coords``.
"""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import _common  # noqa: E402
import torch  # noqa: E402

SEED = 1
LEVELS = (0, 3, 7)  # indices into the 8-step schedule: the largest, a middle and the smallest nonzero noise
CONDITIONING_HOOKS = {"pairwise_conditioner": "diffusion_conditioning.pairwise_conditioner",
                      "atom_encoder": "diffusion_conditioning.atom_encoder"}
DENOISER_HOOKS = {"atom_attention_encoder": "structure_module.score_model.atom_attention_encoder",
                  "token_transformer": "structure_module.score_model.token_transformer",
                  "atom_attention_decoder": "structure_module.score_model.atom_attention_decoder"}
CONDITIONING_KEYS = ("q", "c", "atom_enc_bias", "atom_dec_bias", "token_trans_bias")


def trunk_outputs(case: str) -> dict:
    stored = _common.load_npz(_common.stored_path("trunk", case))
    return {"s": stored["out/s"], "z": stored["out/z"], "s_inputs": stored["s_inputs"], "rel_pos": stored["rel_pos"]}


def alignment_inputs(seed: int = SEED) -> dict:
    g = _common.generator(seed)
    true = torch.randn(2, 50, 3, generator=g) * 10
    rotation, _ = torch.linalg.qr(torch.randn(3, 3, generator=g))
    pred = true @ rotation + torch.randn(2, 50, 3, generator=g)
    mask = torch.ones(2, 50)
    mask[:, -7:] = 0
    return {"true": true, "pred": pred, "weights": torch.rand(2, 50, generator=g) + 0.5, "mask": mask}


def run(model, feats: dict, trunk: dict) -> tuple[dict, dict]:
    from boltz.model.loss.diffusionv2 import weighted_rigid_align

    diffusion = model.structure_module
    arrays, meta = {}, {}
    with _common.Capture(model, CONDITIONING_HOOKS, outputs_only=CONDITIONING_HOOKS) as capture:
        q, c, to_keys, atom_enc_bias, atom_dec_bias, token_trans_bias = model.diffusion_conditioning(
            s_trunk=trunk["s"], z_trunk=trunk["z"], relative_position_encoding=trunk["rel_pos"], feats=feats)
    conditioning = {"q": q, "c": c, "to_keys": to_keys, "atom_enc_bias": atom_enc_bias,
                    "atom_dec_bias": atom_dec_bias, "token_trans_bias": token_trans_bias}
    arrays |= {f"cond/{key}": conditioning[key] for key in CONDITIONING_KEYS} | capture.arrays
    meta["conditioning_skipped"] = capture.skipped

    schedule = diffusion.sample_schedule(_common.STEPS)
    arrays |= {f"schedule/{_common.STEPS}": schedule, "schedule/200": diffusion.sample_schedule(200)}

    samples, atoms = _common.SAMPLES, feats["atom_pad_mask"].shape[-1]
    g = _common.generator(SEED)
    start = torch.randn(samples, atoms, 3, generator=g)
    kwargs = {"s_trunk": trunk["s"], "s_inputs": trunk["s_inputs"], "feats": feats, "multiplicity": samples,
              "diffusion_conditioning": conditioning}
    for level in LEVELS:
        sigma = float(schedule[level].item())
        times = diffusion.c_noise(torch.full((samples,), sigma))
        single, fourier = diffusion.score_model.single_conditioner(
            times, trunk["s"].repeat_interleave(samples, 0), trunk["s_inputs"].repeat_interleave(samples, 0))
        noised = start * sigma
        with _common.Capture(model, DENOISER_HOOKS, outputs_only=DENOISER_HOOKS) as capture:
            denoised = diffusion.preconditioned_network_forward(noised, sigma, network_condition_kwargs=kwargs)
        arrays |= {f"level/{level}/sigma": torch.tensor(sigma), f"level/{level}/times": times,
                   f"level/{level}/single": single, f"level/{level}/fourier": fourier,
                   f"level/{level}/noised": noised, f"level/{level}/denoised": denoised}
        arrays |= {f"level/{level}/{key}": value for key, value in capture.arrays.items()}

    align = alignment_inputs()
    arrays |= {f"align/{key}": value for key, value in align.items()}
    arrays["align/out"] = weighted_rigid_align(align["true"], align["pred"], align["weights"], align["mask"])

    with _common.DrawRecorder() as draws:
        _common.assert_no_autocast()
        sampled = diffusion.sample(
            atom_mask=feats["atom_pad_mask"].float(), num_sampling_steps=_common.STEPS, multiplicity=samples,
            max_parallel_samples=None, steering_args=model.steering_args, s_trunk=trunk["s"],
            s_inputs=trunk["s_inputs"], feats=feats, diffusion_conditioning=conditioning)
    draws.expect(randperm=0, randn=1 + 3 * _common.STEPS)
    arrays |= {"sample/coords": sampled["sample_atom_coords"], **draws.arrays()}
    meta |= {"levels": list(LEVELS), "draw_counts": draws.counts, "steering_args": dict(model.steering_args)}
    return arrays, meta


def main(argv=None) -> int:
    args = _common.run_cli(__doc__.split("\n\n")[0], argv, cases=_common.structure_cases())
    model = _common.load_model(threads=args.threads)
    provenance = _common.provenance()
    for case in args.case:
        with torch.no_grad():
            _common.assert_no_autocast()
            arrays, meta = run(model, _common.load_batch(case), trunk_outputs(case))
        path = _common.savez("diffusion", case, arrays, {**meta, "samples": _common.SAMPLES, "steps": _common.STEPS,
                                                         "seed": SEED, "inputs": _common.stored_inputs(case, ("batch", "trunk")),
                                                         "provenance": provenance})
        print(f"{case} -> {path}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
