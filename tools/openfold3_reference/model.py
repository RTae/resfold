"""Run `run_openfold predict` inside this process and report the PyTorch CUDA peaks.

The wrapper preserves the native CLI and checks written structures because
native inference can catch per-query exceptions without a nonzero exit.
Use the OpenBind checkpoint recommended by the pinned v0.5.0 source
(benchmarks-models/openfold3/openfold3/entry_points/parameters.py:38-58).

With OF3_COUNT_KERNELS=1 it also counts the calls of each attention and
triangle-multiplication backend, to show which kernel ran. The counters cost host
time, so do not time a run that counts.

usage: model.py REPORT.json OUTPUT_DIR -- <run_openfold predict arguments>
"""

import collections
import functools
import glob
import json
import os
import sys
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

CALLS: collections.Counter = collections.Counter()


def _count(module, name: str, label: str) -> None:
    fn = getattr(module, name, None)
    if fn is None:
        CALLS[f"{label}:missing"] = 0
        return

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        CALLS[label] += 1
        return fn(*args, **kwargs)

    setattr(module, name, wrapper)


def _install_counters() -> None:
    import openfold3.core.model.layers.triangular_multiplicative_update as tmu
    import openfold3.core.model.primitives.attention as att

    for name in ("_cueq_triangle_attn", "_deepspeed_evo_attn", "_triton_evo_attn",
                 "_lma", "_attention"):
        _count(att, name, f"attention.{name}")
    for name in ("_cueq_triangle_mult", "triton_linear_fused", "triton_layernorm"):
        _count(tmu, name, f"trimul.{name}")


def _option(args: list[str], *names: str) -> str | None:
    value = None
    for index, arg in enumerate(args):
        for name in names:
            if arg == name:
                if index + 1 >= len(args):
                    raise ValueError(f"{name} requires a value")
                value = args[index + 1]
            elif arg.startswith(name + "="):
                value = arg.split("=", 1)[1]
    return value


def prepare_native_args(args: list[str]) -> list[str]:
    """Use installed OpenBind parameters and disable network input services."""
    from openfold3.entry_points.parameters import (
        DEFAULT_CHECKPOINT_NAME,
        LEGACY_CHECKPOINTS,
        OPENFOLD_MODEL_CHECKPOINT_REGISTRY,
        get_default_checkpoint_dir,
    )

    name = _option(args, "--inference-ckpt-name", "--inference_ckpt_name")
    if name is not None and name != DEFAULT_CHECKPOINT_NAME:
        raise ValueError(f"This pinned reference requires {DEFAULT_CHECKPOINT_NAME}, got {name}")
    explicit_path = _option(args, "--inference-ckpt-path", "--inference_ckpt_path")
    path = explicit_path or os.environ.get("OF3_CKPT")
    checkpoint = (
        Path(path) if path
        else get_default_checkpoint_dir()
        / OPENFOLD_MODEL_CHECKPOINT_REGISTRY[DEFAULT_CHECKPOINT_NAME].file_name
    )
    legacy_files = {
        OPENFOLD_MODEL_CHECKPOINT_REGISTRY[name].file_name for name in LEGACY_CHECKPOINTS
    }
    if checkpoint.name in legacy_files:
        raise ValueError(f"Checkpoint {checkpoint.name} is incompatible with OpenFold3 v0.5.0")
    if not checkpoint.is_file():
        raise FileNotFoundError(
            f"OpenBind checkpoint is missing: {checkpoint}. "
            "Run benchmarks/programs/openfold3/download_weights.sh before inference."
        )
    return [
        *args, "--inference-ckpt-name", DEFAULT_CHECKPOINT_NAME,
        "--inference-ckpt-path", str(checkpoint),
        "--use-msa-server", "false", "--use-templates", "false",
    ]


def main() -> int:
    if sys.argv[1:] == ["--help"]:
        print(__doc__)
        return 0
    if len(sys.argv) < 4 or sys.argv[3] != "--":
        raise ValueError("Usage: model.py REPORT.json OUTPUT_DIR -- <predict arguments>")
    report, out_dir = sys.argv[1], sys.argv[2]
    if Path(out_dir).exists() and any(Path(out_dir).iterdir()):
        raise ValueError(f"Prediction output directory must be empty: {out_dir}")
    from tools.tier2_reference.sources import activate_source

    identity = activate_source("openfold3", REPO_ROOT)
    import torch

    if not torch.cuda.is_available() or torch.version.cuda is None:
        raise RuntimeError("OpenFold3 memory measurement requires CUDA, not CPU, MPS, or ROCm.")
    import openfold3

    if not Path(openfold3.__file__).resolve().is_relative_to(Path(identity["path"]).resolve()):
        raise RuntimeError(f"OpenFold3 imported outside its pinned source: {openfold3.__file__}")
    from openfold3.run_openfold import cli

    args = ["predict", *prepare_native_args(sys.argv[4:]), "--output-dir", out_dir]
    torch.cuda.init()
    counting = os.environ.get("OF3_COUNT_KERNELS") == "1"
    if counting:
        _install_counters()
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()
    rc = 0
    error = None
    try:
        cli.main(args=args, standalone_mode=False)
    except SystemExit as e:
        rc = e.code if isinstance(e.code, int) else 1
    except BaseException as e:  # noqa: BLE001
        rc, error = 1, f"{type(e).__name__}: {e}"
    torch.cuda.synchronize()
    wall = time.perf_counter() - t0
    seeds = {}
    for t in sorted(glob.glob(os.path.join(out_dir, "*", "seed_*", "timing.json"))):
        seed_dir = os.path.dirname(t)
        with open(t) as f:
            runtime = json.load(f)["runtime_s"]
        seeds[os.path.relpath(seed_dir, out_dir)] = {
            "predict_step_s": runtime,
            "structures": sorted(
                os.path.basename(p) for p in glob.glob(os.path.join(seed_dir, "*_model.*"))
            ),
        }
    n_struct = sum(len(s["structures"]) for s in seeds.values())
    rec = {
        "program": "openfold3",
        "source": identity,
        "openfold3_file": openfold3.__file__,
        "exit_code": rc,
        "error": error,
        "wall_s_cli_in_process": round(wall, 3),
        "torch_max_memory_allocated_GiB": torch.cuda.max_memory_allocated() / 2**30,
        "torch_max_memory_reserved_GiB": torch.cuda.max_memory_reserved() / 2**30,
        "device": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "seeds": seeds,
        "structures_written": n_struct,
        "kernel_calls": dict(CALLS) if counting else None,
        "args": args,
    }
    Path(report).parent.mkdir(parents=True, exist_ok=True)
    with open(report, "w") as f:
        json.dump(rec, f, indent=2)
    print(json.dumps(rec, indent=2))
    return 0 if (rc == 0 and error is None and n_struct > 0) else 1


if __name__ == "__main__":
    sys.exit(main())
