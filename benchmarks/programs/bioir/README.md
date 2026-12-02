# BioIR

NVIDIA's BioIR v0.1.1, from the pinned submodule `benchmarks-models/bioir`. One environment serves three arms of the
comparison: BioIR Boltz-2 (`BioIR-Boltz2`, and `BioIR-Boltz2-graph` with BioIR's CUDA graph) and BioIR OpenFold3
preview2 (`BioIR-OF3p2`). [tools/bioir_reference/README.md](../../../tools/bioir_reference/README.md) describes the
runner, its settings, its assets and its checks.

## Install

Run on a Linux x86_64 node of fuse. `W` is a job checkout at a pushed commit
([benchmarks/README.md](../../README.md#where-the-code-runs)).

```bash
bash $W/benchmarks/programs/bioir/install.sh /mnt/fuse4_data/tae/venvs/bioir-two-models-20261005-v011 \
  /mnt/fuse4_data/tae/cache/bioir-install
```

- `install.sh NEW_VENV CACHE` makes one new environment and refuses an existing folder and `/home`. It needs glibc
  2.34 or newer, takes CPython `BIOIR_PYTHON` (default 3.12.13) through uv (`UV`), syncs the hash-pinned
  `requirements-linux-x86_64.lock` from pypi.org and ends with `uv pip check`.
- `env.sh CACHE`, which the other two scripts source, hides CUDA, moves every cache under CACHE and keeps Hugging Face
  offline.
- `check.sh REPOSITORY VENV CACHE [arguments]` runs the CPU checks of `tools/bioir_reference/model.py`. On a cluster
  host it refuses a checkout with changes or a HEAD that is not on `origin/main`.
- The environment exists at the path above, so the command serves a rebuild only. A rebuild at another path also
  changes that path in `benchmarks/fuse/ceiling_probe.py` (`ARMS["BioIR-Boltz2"]["python"]`).

## Where it lives

- The environment `/mnt/fuse4_data/tae/venvs/bioir-two-models-20261005-v011` on fuse.
- The asset manifests `tools/bioir_reference/assets_fuse_boltz2.json` and `assets_fuse_openfold3_preview2.json`
  name each file that an arm reads, with its SHA-256: the Boltz-2 and preview2 checkpoints under
  `/mnt/fuse4_data/tae/weights/programs/`, and BioIR's CCD file under
  `/mnt/fuse4_data/tae/bioir-two-models-20261005-v011/assets/`. `assets_ja_openfold3_preview2.json` names ja's files.

## How a job calls it

- The length driver `benchmarks/fuse/ceiling_probe.py` runs the three arms through `tools/bioir_reference/gpu.py`
  with this environment's Python.
- `benchmarks/reference/bioir_kernel.sh --profile nsys --input PREPARED/8AQL --out RUN` profiles BioIR Boltz-2 once,
  for a comparison of its triangle attention kernel with ours. `BIOIR_PY` defaults to this environment.
