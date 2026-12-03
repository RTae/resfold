"""The featuriser hook of the port accuracy job script: one converted target's batch from its native featuriser.

The job script (``benchmarks/accuracy/port_accuracy.sh``, hook 2) runs this file with the pair's native python::

    python tools/port_accuracy/batch.py --pair boltz2 --inputs <inputs> --weights-dir W --out <inputs>/batch.npz

It checks the converted record, then runs the pair's ``tools/parity/<pair>/target_batch.py`` as a child of the same
python, from the checkout, with the paths of the native assets under ``W`` in its environment. Each featuriser checks
the batch against the record (stop rule 7, ``tools/port_accuracy/checks.py``) and writes ``<work>/batch/<ID>.npz``.
Boltz-2 and OpenDDE write their record beside it as ``<ID>.json``, and OpenFold3 keeps it as the JSON ``meta`` inside
the npz. This hook writes that record as ``<inputs>/batch.json``, with ``tokens``, ``chains`` and ``npz_sha256`` at
the top, and then moves the npz to ``--out``, last: the job script reads ``batch.npz`` as the end of the step. The
work folder ``<inputs>/batch_work`` goes after the move.

A featuriser's refusal ends its output with ``ValueError: <reason>``. The hook then exits 2 with the reason last, and
any other failure exits 1 (``tools/port_accuracy/contract.py``). The environment of each pair:

- boltz2: ``BOLTZ2_CACHE=W``, which ``target_batch.py`` compares with the ``mol_dir`` of its asset record
  (``tools/parity/boltz2/target_batch.py:78-80``). The default asset record holds fuse paths
  (``tools/parity/boltz2/_common.py:53``). So when ``W/assets_boltz2.json`` exists, the hook passes it as
  ``--assets`` (``tools/parity/boltz2/target_batch.py:66``): on ja the operator writes that record with ja's paths.
- openfold3: ``STREAMFOLD_OF3_REFERENCE_OUT=<work>``, ``STREAMFOLD_OF3_WEIGHTS=W/of3-p2-155k.pt``,
  ``OF3_PARITY_CCD=W/components.bcif`` and ``OF3_PARITY_CACHE=<work>/cache``. The writing root must lie outside
  /home or under ``SF_DATA`` (``tools/parity/openfold3/_common.py:210-212``), so ja sets ``SF_DATA=/home/tae/sf_data``.
  The job script sets ``OF3_PARITY_ENV=PACC_ENVS/openfold3``, the release's environment, which this hook passes on.
- opendde: ``OPENDDE_ROOT_DIR=W`` and ``HF_HUB_OFFLINE=1`` (``tools/parity/opendde/_common.py:51``).
"""

import argparse
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
if str(REPO) not in sys.path:
    sys.path.insert(0, str(REPO))

from tools.hashing import sha256  # noqa: E402
from tools.port_accuracy import contract  # noqa: E402
from tools.port_accuracy.convert import check_record  # noqa: E402

WORK = "batch_work"
BOLTZ2_ASSETS = "assets_boltz2.json"   # the asset record of the cluster, beside the Boltz-2 weights


def native_env(pair, weights_dir, cache):
    """The environment that the pair's native tools of ``tools/parity/<pair>/`` read their asset paths from."""
    weights_dir = Path(weights_dir)
    if pair == "boltz2":
        return {"BOLTZ2_CACHE": str(weights_dir)}
    if pair == "opendde":
        return {"OPENDDE_ROOT_DIR": str(weights_dir), "HF_HUB_OFFLINE": "1"}
    if pair == "openfold3":
        return {
            "STREAMFOLD_OF3_WEIGHTS": str(weights_dir / "of3-p2-155k.pt"),
            "OF3_PARITY_CCD": str(weights_dir / "components.bcif"),
            "OF3_PARITY_CACHE": str(cache),
            "OF3_PARITY_ENV": os.environ.get("OF3_PARITY_ENV", sys.prefix),
        }
    raise ValueError(f"pair {pair!r} has no native tools")


def command(pair, inputs, work, weights_dir, *, allow_dirty=False, compact=False):
    """The featuriser's argument list and the environment it adds, for one pair."""
    inputs, work = Path(inputs), Path(work)
    script = REPO / "tools" / "parity" / pair / "target_batch.py"
    extra = native_env(pair, weights_dir, work / "cache")
    if pair == "openfold3":
        argv = [sys.executable, str(script), str(inputs)]
        if allow_dirty:
            argv.append("--allow-dirty")
        if compact:
            argv.append("--compact")
        return argv, {"STREAMFOLD_OF3_REFERENCE_OUT": str(work), **extra}
    argv = [sys.executable, str(script), "--converted", str(inputs), "--out", str(work)]
    record = Path(weights_dir) / BOLTZ2_ASSETS
    if pair == "boltz2" and record.is_file():
        argv += ["--assets", str(record)]
    if compact and pair == "boltz2":
        argv.append("--compact")
    return argv, extra


def child_env(extra):
    """This process's environment with ``extra``, and the checkout first on ``PYTHONPATH``."""
    paths = [p for p in os.environ.get("PYTHONPATH", "").split(os.pathsep) if p]
    return {**os.environ, **extra, "PYTHONPATH": os.pathsep.join([str(REPO), *paths])}


def run(argv, env, cwd):
    """Run the featuriser with its output passed through line by line. Returns its exit code and last line."""
    last = ""
    with subprocess.Popen(argv, env=env, cwd=cwd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True) as proc:
        for line in proc.stdout:
            print(line, end="", flush=True)
            last = line.strip() or last
    return proc.returncode, last


def batch_record(pair, npz):
    """The featuriser's record of the batch: the sidecar JSON, or OpenFold3's ``meta`` inside the npz."""
    sidecar = npz.with_suffix(".json")
    if pair != "openfold3":
        return json.loads(sidecar.read_text())
    import numpy as np

    with np.load(npz, allow_pickle=False) as data:
        return json.loads(str(data["meta"]))


def make_batch(pair, inputs, weights_dir, out, *, work_dir=None, allow_dirty=False, compact=False):
    inputs, out = Path(inputs).resolve(), Path(out).resolve()
    if not (inputs / "metadata.json").is_file():
        raise ValueError(f"{inputs}: no metadata.json, so the folder holds no converted target")
    record = check_record(inputs)
    if record["program"] != contract.program_of(pair):
        raise ValueError(f"{inputs} holds the input of {record['program']}, not of the pair {pair}")
    work = Path(work_dir).resolve() if work_dir is not None else (inputs / WORK)
    shutil.rmtree(work, ignore_errors=True)   # a cut run leaves its files, and a featuriser never replaces one
    argv, extra = command(pair, inputs, work, weights_dir, allow_dirty=allow_dirty, compact=compact)
    code, last = run(argv, child_env(extra), REPO)
    if code != 0:
        if last.startswith("ValueError: "):
            raise ValueError(last.removeprefix("ValueError: "))
        raise RuntimeError(f"{Path(argv[1]).relative_to(REPO)} exited {code}: {last}")
    npz = work / "batch" / f"{record['target']}.npz"
    if not npz.is_file():
        raise RuntimeError(f"the featuriser wrote no {npz}")
    found = batch_record(pair, npz)
    checks = found.get("checks") or {}
    info = {"pair": pair, "target": record["target"], "tokens": checks.get("tokens"), "chains": checks.get("chains"),
            "npz_sha256": sha256(npz), **{key: value for key, value in found.items() if key != "npz_sha256"}}
    if info["tokens"] is None:
        raise RuntimeError(f"the record of {npz} holds no checks.tokens")
    out.parent.mkdir(parents=True, exist_ok=True)
    (out.parent / "batch.json").write_text(json.dumps(info, indent=1, default=str) + "\n")
    tmp_out = out.parent / f".{out.name}.tmp.{os.getpid()}"
    if work_dir is None:
        os.replace(npz, out)
    else:
        # Copy then atomically rename so cross-filesystem scratch dirs (e.g. /tmp -> repo) never hit EXDEV.
        shutil.copy2(npz, tmp_out)
        os.replace(tmp_out, out)
    shutil.rmtree(work, ignore_errors=True)
    return info


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--pair", required=True, choices=sorted(contract.PAIR_PROGRAM))
    parser.add_argument("--inputs", type=Path, required=True, help="the pair's converted input folder <inputs>")
    parser.add_argument("--weights-dir", type=Path, required=True, help="the pair's weights and assets, W")
    parser.add_argument("--out", type=Path, required=True, help="<inputs>/batch.npz")
    parser.add_argument("--work-dir", type=Path, default=None, help="Optional scratch directory for native featurization")
    parser.add_argument("--allow-dirty", action="store_true", help="Allow dirty git tree when creating user batches")
    parser.add_argument("--compact", action="store_true", help="Pass --compact to Boltz-2 / OpenFold3 batch writers")
    args = parser.parse_args(argv)
    info = make_batch(
        args.pair,
        args.inputs,
        args.weights_dir,
        args.out,
        work_dir=args.work_dir,
        allow_dirty=args.allow_dirty,
        compact=args.compact,
    )
    print(f"{info['target']} {args.pair}: {info['tokens']} tokens, {info['chains']} chains -> {args.out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(contract.run(main))
