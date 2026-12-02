# Boltz-2

Native Boltz-2 v2.2.1, from the pinned submodule `benchmarks-models/boltz2`. It is the reference program of our Boltz-2
port, and the comparison runs it as the arm `Boltz2-cueq`, with cuEquivariance.

## Install

Run both scripts in an approved CPU job. Set `W=/home/tae/boltz-cp` for merged code with the `boltz2` submodule.
The [benchmark README](../../README.md#where-the-code-runs) covers setup. Both scripts take four absolute paths:
the checkout, the environment, a cache folder and the weights folder.

```bash
bash $W/benchmarks/programs/boltz2/install.sh $W /mnt/fuse4_data/tae/venvs/boltz2 \
  /mnt/fuse4_data/tae/cache/boltz2-install /mnt/fuse4_data/tae/weights/programs/boltz2
bash $W/benchmarks/programs/boltz2/download.sh $W /mnt/fuse4_data/tae/venvs/boltz2 \
  /mnt/fuse4_data/tae/cache/boltz2-install /mnt/fuse4_data/tae/weights/programs/boltz2
```

- `env.sh`, which both scripts source, checks the paths and the submodule, keeps the weights outside the repository,
  points `BOLTZ_CACHE` at the weights folder and puts every other cache under the cache folder.
- `install.sh` makes the environment with uv (Python `PYTHON_VERSION`, default 3.12). It installs PyTorch
  `TORCH_VERSION` (default 2.14.0+cu126) from `TORCH_INDEX_URL`, then the submodule in editable mode with its `cuda`
  extra and cuEquivariance `CUEQ_VERSION` (default 0.12.0). It prints the package list.
- `download.sh` is the explicit model-asset download. It fetches `boltz2_conf.ckpt`, `boltz2_aff.ckpt`, `mols.tar`
  and `mols` through the pinned source. Installation also downloads Python packages.

## Where it lives

- fuse: the environment `/mnt/fuse4_data/tae/venvs/boltz2`, the weights
  `/mnt/fuse4_data/tae/weights/programs/boltz2`.
- ja: the environment `/home/tae/sf_data/envs/bench_v2/boltz2-2.2.1`, with the link `boltz2` beside it, as the
  port-accuracy job reads `PACC_ENVS/boltz2/bin/python` (`benchmarks/accuracy/port_accuracy.sh:118,161`).
- Our port reads `boltz2_conf.state_dict.pt` in the same weights folder, which `gpu_env.sh` names in
  `STREAMFOLD_BOLTZ2_WEIGHTS` on fuse. `tools/parity/boltz2/state_dict.py write` makes it from `boltz2_conf.ckpt`
  with this environment's Python, and `state_dict.py check` checks it with StreamFold's.

## How a job calls it

- `benchmarks/reference/native_boltz2.sh --input PREPARED/8AQL --out RUN` folds one prepared input. `B2_PY` and
  `B2_WEIGHTS_DIR` default to the fuse paths above. `measure_all.sh --with-reference` adds it for the model `boltz2`.
- The length driver `benchmarks/fuse/ceiling_probe.py` runs the arm `Boltz2-cueq` through
  `tools/boltz2_reference/model.py` in this environment.
