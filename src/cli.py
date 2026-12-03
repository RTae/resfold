"""The ``resfold`` CLI. ``doctor`` reports the environment and runs no model. ``e2e`` is
``benchmarks/run/resfold_e2e.py``: it compares ResFold arms end-to-end against BF16 offload across AF3, Boltz-2, and
OpenFold3. ``run`` is ``benchmarks/run/streamfold_run.py``: it measures one configuration on one input and writes its
record.

Standalone scripts under ``benchmarks/run/`` remain directly runnable: ``benchmarks/run/fold_target.py`` folds one
featurised target with the AlphaFold 3 port, and ``benchmarks/run/official_model.py`` times the whole forward phase by
phase and reports peak memory.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from src import __version__

E2E = Path(__file__).resolve().parents[1] / "benchmarks" / "run" / "resfold_e2e.py"
RUN = Path(__file__).resolve().parents[1] / "benchmarks" / "run" / "streamfold_run.py"


def _emit(value):
    print(json.dumps(value, indent=2, sort_keys=True))


def _doctor():
    import torch  # here, so that non-model CLI subcommands run without it on a login node

    return {
        "resfold": __version__, "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
        "triton_installed": importlib.util.find_spec("triton") is not None,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def _script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _e2e(argv):
    return _script(E2E, "resfold_e2e").main(argv)


def _run(argv):
    return _script(RUN, "streamfold_run").main(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["e2e"]:       # before argparse, which would read e2e's own options
        return _e2e(argv[1:])
    if argv[:1] == ["run"]:       # the same for run
        return _run(argv[1:])
    parser = argparse.ArgumentParser(
        description="ResFold environment and benchmark CLI. Use `resfold e2e --help` or `resfold run --help`.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Report the environment and hardware without running a model")
    sub.add_parser("e2e", help="Verify ResFold arms end-to-end across token lengths (default 2048,4096,8192): resfold e2e --help")
    sub.add_parser("run", help="Measure one configuration on one input and write its record: resfold run --help")
    parser.parse_args(argv)
    _emit(_doctor())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
