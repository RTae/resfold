"""The ``resfold`` CLI. ``doctor`` reports the environment and runs no model. ``run`` folds a single input
(``benchmarks/run/resfold_run.py``), ``viz`` visualizes folding results
(``benchmarks/figures/viz_folding_result.py``), ``e2e`` is ``benchmarks/run/resfold_e2e.py``, and ``bench`` is
``benchmarks/run/resfold_benchmark.py``.
"""

import argparse
import importlib.util
import json
import sys
from pathlib import Path

from src import __version__

RUN = Path(__file__).resolve().parents[1] / "benchmarks" / "run" / "resfold_run.py"
VIZ = Path(__file__).resolve().parents[1] / "benchmarks" / "figures" / "viz_folding_result.py"
E2E = Path(__file__).resolve().parents[1] / "benchmarks" / "run" / "resfold_e2e.py"
BENCH = Path(__file__).resolve().parents[1] / "benchmarks" / "run" / "resfold_benchmark.py"


def _emit(value):
    print(json.dumps(value, indent=2, sort_keys=True))


def _doctor():
    import torch  # here, so that non-model CLI subcommands run without it on a login node

    return {
        "resfold": __version__, "torch": torch.__version__,
        "cuda_available": torch.cuda.is_available(), "cuda_runtime": torch.version.cuda,
        "triton_installed": importlib.util.find_spec("triton") is not None,
        "cute_dsl_installed": importlib.util.find_spec("cutlass") is not None,
        "gpus": [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())],
    }


def _script(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _run(argv):
    return _script(RUN, "resfold_run").main(argv)


def _viz(argv):
    return _script(VIZ, "viz_folding_result").main(argv)


def _e2e(argv):
    return _script(E2E, "resfold_e2e").main(argv)


def _bench(argv):
    return _script(BENCH, "resfold_benchmark").main(argv)


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv[:1] == ["run"]:        # before argparse, which would read the script's own options
        return _run(argv[1:])
    if argv[:1] == ["viz"]:
        return _viz(argv[1:])
    if argv[:1] == ["e2e"]:
        return _e2e(argv[1:])
    if argv[:1] == ["bench"]:
        return _bench(argv[1:])
    parser = argparse.ArgumentParser(
        description="ResFold CLI. Use `resfold run --help`, `resfold viz --help`, `resfold e2e --help`, or `resfold bench --help`."
    )
    parser.add_argument("--version", action="version", version=__version__)
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("doctor", help="Report the environment and hardware without running a model")
    sub.add_parser("run", help="Fold one arbitrary input and emit mmCIF + viz bundle: resfold run --help")
    sub.add_parser("viz", help="Plot and build interactive 3D HTML for a folded structure: resfold viz --help")
    sub.add_parser(
        "e2e",
        help="Verify ResFold arms end-to-end across token lengths (default 2048,4096,8192): resfold e2e --help",
    )
    sub.add_parser(
        "bench",
        help="Run multi-length peak memory, timing, and E2E accuracy benchmark: resfold bench --help",
    )
    parser.parse_args(argv)
    _emit(_doctor())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
