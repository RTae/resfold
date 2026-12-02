# MegaFold

MegaFold, from the pinned submodule `benchmarks-models/megafold`, joins the comparison with **random weights**, for
length, memory and time only (owner, 2026-10-07). Its trained predictor stays blocked: no publisher-authorized trained
checkpoint is qualified, so MegaFold has no accuracy and no agreement. The arm is `MegaFold-random`.
[tools/megafold_reference/README.md](../../../tools/megafold_reference/README.md) describes the runner and its limits.

## Install

Use an approved CPU job. Set `W=/home/tae/boltz-cp` for merged code with the `megafold` submodule available.
The [benchmark README](../../README.md#where-the-code-runs) covers setup.

```bash
MEGAFOLD_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV=/home/tae/.local/bin/uv \
  bash $W/benchmarks/programs/megafold/install.sh /mnt/fuse4_data/tae/venvs/bench_v2/megafold \
  /mnt/fuse4_data/tae/cache/megafold-install
```

- `install.sh NEW_VENV CACHE` builds the environment from two hash-pinned locks, refuses an existing folder, `/home`
  and relative paths, keeps every cache under CACHE and ends with the CPU check. `MEGAFOLD_PYPI_INDEX` names a mirror
  of PyPI. PyTorch comes from its own index.
- The locks hold the environment of the MegaFold profiling runs: Python 3.12 and PyTorch 2.7.0 for CUDA 12.8
  (`requirements-torch.lock`), with MegaFold's own pins but one, packaging 24.2 where MegaFold asks for 25.0.
  MegaFold's README names Python 3.13 and CUDA 11.8 (`benchmarks-models/megafold/README.md:30-41`).
- `cuda.sh` loads spack's CUDA 12.8 in a job and sets `CUDA_HOME` from its `nvcc`, as DeepSpeed reads it when MegaFold
  imports it.
- `preflight.sh` is the CPU preflight of the trained predictor. It checks the pinned source and stays blocked.

The installer requires Linux x86_64, CPython 3.12.13 (`MEGAFOLD_PYTHON`), uv, and the initialized
`megafold` submodule. `MEGAFOLD_PYPI_INDEX` must use HTTPS. The source check reads the stored upstream URL:
use only the [per-command SSH rewrite](../../README.md#fetch-submodules-on-fuse); never change the stored URL.

The CPU check compares packages with both locks and upstream requirements, allowing the recorded packaging
difference. It writes `env_check.json`; `freeze.txt` records installed packages.
`cuda.sh` requires spack's CUDA 12.8 and checks `nvcc` before a GPU import.


## Where it lives

- The environment `/mnt/fuse4_data/tae/venvs/bench_v2/megafold` on fuse. The arm needs no weights file.
- MegaFold runs from the pinned submodule of the job's checkout, never from a package of the environment. It cannot
  import without a GPU, so the arm's smoke job is its first full import.

## How a job calls it

- `benchmarks/tier2/ceiling.sh MegaFold-random` sources `cuda.sh`, then the length driver
  `benchmarks/fuse/ceiling_probe.py` runs `tools/megafold_reference/model.py` with this environment's Python.
