"""Check a native OpenFold3 release for the parity dumps, without a dump (upstream OpenFold3, Apache 2.0).

    cd <checkout> && OMP_NUM_THREADS=8 nice -n 10 <release env>/bin/python tools/parity/openfold3/preflight.py \\
        [--release 0.4.3|0.5.0]

It makes the checks that the dump scripts make before their first forward, and the calls that they make bound to the
native signatures. It runs no forward and writes nothing under the output roots, only OpenFold3's cache folders:

- the session of ``_common.py``: the environment, the clone at the release's commit and tag, the installed version,
  the checkpoint's name, size and SHA-256, the model built and loaded with every kernel, chunk and offload off, and
  the checkpoint's keys;
- Biotite's approved chemical component file;
- every option that batch.py passes to ``run_openfold predict``;
- the keywords of every module call of the groups, bound to the signature of the module that takes them;
- every submodule that a hook names, and the files of the draw sites in the clone.

It prints one JSON report and exits 1 when a check fails.
"""

from __future__ import annotations

import inspect
import json
import sys
import traceback
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[3]
sys.path[:] = [entry for entry in sys.path if Path(entry).resolve() != Path(__file__).resolve().parent]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.parity.openfold3 import _common, batch, diffusion, heads, model, ops, trunk  # noqa: E402


def bind(function: Any, kwargs: dict[str, Any]) -> list[str]:
    """Bind the keywords to the function's signature, which refuses an unknown or a missing argument."""
    inspect.signature(function).bind(**kwargs)
    return sorted(kwargs)


def predict_options(argv: list[str]) -> list[str]:
    """The options of the command line that the release's ``run_openfold predict`` lacks."""
    from openfold3.run_openfold import cli

    known = {option for param in cli.commands["predict"].params for option in param.opts}
    return [arg for arg in argv[1:] if arg.startswith("--") and arg not in known]


def calls(session: Any) -> dict[str, list[str]]:
    """Every module call of the groups, bound to the native signature. The values are the bound keywords."""
    import torch
    from openfold3.core.model.structure.diffusion_module import create_noise_schedule

    native = session.model
    bound: dict[str, list[str]] = {}
    last_msa = f"msa_module.blocks.{len(native.msa_module.blocks) - 1}"
    x = ops.activations(0, ops.widths(native))
    for name, (path, kwargs) in ops.calls(x, ops.masks(0, asymmetric=True), last_msa).items():
        bound[f"ops.{name}"] = bind(native.get_submodule(path).forward, kwargs)
    stub = {"token_mask": None, "atom_mask": None}
    sample = {"si_input": None, "si_trunk": None, "zij_trunk": None}
    bound["trunk.run_trunk"] = bind(native.run_trunk, dict(batch=stub, num_cycles=trunk.PASSES, inplace_safe=True))
    bound["trunk.template_embedder"] = bind(native.template_embedder.forward, trunk.template_call(stub, None, None))
    bound["diffusion.schedule"] = bind(create_noise_schedule, dict(
        no_rollout_steps=diffusion.STEPS, **native.config.architecture.noise_schedule, dtype=torch.float32,
        device=torch.device("cpu")))
    bound["diffusion.sample_diffusion"] = bind(native.sample_diffusion.forward,
                                               diffusion.sampler_call(stub, sample, None))
    bound["diffusion.diffusion_module"] = bind(native.diffusion_module.forward,
                                               diffusion.denoise_call(stub, sample, None, None))
    bound["heads.aux_heads"] = bind(native.aux_heads.forward,
                                    heads.heads_call(stub, {**sample, "atom_positions_predicted": None}))
    bound["model.forward"] = bind(native.forward, {"batch": stub})
    return bound


def hooks(session: Any) -> dict[str, Any]:
    """Every submodule that a group's hooks name, and the heads that the model lacks."""
    names, absent = heads.present(session.model)
    for name in (*trunk.STAGES, *trunk.TEMPLATE_STAGES, *diffusion.STAGES, *names):
        session.model.get_submodule(name)
    return {"stages": len(trunk.STAGES) + len(trunk.TEMPLATE_STAGES) + len(diffusion.STAGES) + len(names),
            "absent_heads": absent}


def main(argv: list[str] | None = None) -> int:
    import torch

    _common.cases_from_argv({}, argv)
    report: dict[str, Any] = {"release": _common.RELEASE.name, "python": sys.prefix, "failures": {},
                              "groups": [group.GROUP for group in (batch, ops, trunk, diffusion, heads, model)]}

    def check(name: str, function: Any) -> Any:
        try:
            report[name] = function()
        except Exception as error:      # every check reports, so one run lists every failure
            report["failures"][name] = f"{type(error).__name__}: {error}"
            traceback.print_exc()
        return report.get(name)

    check("ccd", batch.pin_approved_ccd)
    session = check("session", lambda: _common.Session("preflight"))
    if session is not None:
        report["session"] = {key: value for key, value in session.meta("0" * 64).items()
                             if key not in ("settings", "tools_path")}
        report["session"]["load_s"] = session.load_s
        check("predict_options_missing", lambda: predict_options(
            batch.predict_argv(Path("query.json"), Path("runner.yml"), Path("predict"))))
        check("calls", lambda: calls(session))
        check("hooks", lambda: hooks(session))
        check("draw_sites", lambda: [site for site in _common.DRAW_SITES
                                     if not (Path(session.source["path"]) / site).is_file()])
        check("autocast_device", lambda: _common.autocast_device(torch.zeros(1)))
        check("float32_matmul_precision", torch.get_float32_matmul_precision)
    for name in ("predict_options_missing", "draw_sites"):
        if report.get(name):
            report["failures"][name] = report[name]
    print(json.dumps(report, indent=2, default=str), flush=True)
    return 1 if report["failures"] or session is None else 0


if __name__ == "__main__":
    raise SystemExit(main())
