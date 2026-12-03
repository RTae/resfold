"""The ``resfold`` CLI. ``doctor`` reports the environment and runs no model. ``bench`` is
``benchmarks/bench.py``: it passes every argument on unchanged and returns its exit code. ``run`` is
``benchmarks/run/streamfold_run.py``: it measures one configuration on one input and writes its record, and it gets
every argument in the same way.

The model entry points are scripts, not subcommands. ``benchmarks/run/fold_target.py`` folds one
featurised target with the official AlphaFold 3 port and writes the model output. The script
``benchmarks/run/official_model.py`` times the whole forward phase by phase and reports peak memory.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from src import __version__

BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "bench.py"
E2E = Path(__file__).resolve().parents[1] / "benchmarks/run/resfold_e2e.py"
RUN = Path(__file__).resolve().parents[1] / "benchmarks/run/streamfold_run.py"


def _emit(value):
    print(json.dumps(value, indent=2, sort_keys=True))


def _doctor():
    import torch  # here, so that bench runs without it on a login node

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


def _bench(argv):
    return _script(BENCH, "streamfold_bench").main(argv)


def _e2e(argv):
    return _script(E2E, "resfold_e2e").main(argv)


def _run(argv):
    return _script(RUN, "streamfold_run").main(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["bench"]:     # before argparse, which would read bench's own options
        return _bench(argv[1:])
    if argv[:1] == ["e2e"]:       # the same for e2e
        return _e2e(argv[1:])
    if argv[:1] == ["run"]:       # the same for run
        return _run(argv[1:])
    parser = argparse.ArgumentParser(
        description="ResFold environment report. Run benchmarks/run/fold_target.py to fold a target. "
                    "Run benchmarks/run/official_model.py to time the model and measure its memory.")
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Report the environment and hardware without running a model")
    sub.add_parser("bench", help="Rerun one memory or length measurement: benchmarks/bench.py --help")
    sub.add_parser("e2e", help="Compare ResFold arms end-to-end against BF16 offload: resfold e2e --help")
    sub.add_parser("run", help="Measure one configuration on one input and write its record: resfold run --help")
    parser.parse_args(argv)
    _emit(_doctor())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
