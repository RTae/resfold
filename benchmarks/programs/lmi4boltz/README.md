# LMI4Boltz

LMI4Boltz is a fork of Boltz-2 that cuts its memory, from the pinned submodule `benchmarks-models/lmi4boltz`. The
comparison runs it with the released Boltz-2 weights as the arms `LMI4Boltz` and `LMI4Boltz-chunk`.

## Install

Run both scripts in an approved CPU job. Set `W=/home/tae/boltz-cp` for merged code with the `lmi4boltz` submodule.
The [benchmark README](../../README.md#where-the-code-runs) covers setup. Both scripts take four absolute paths:
the checkout, the environment, a cache folder and the weights folder.

```bash
bash $W/benchmarks/programs/lmi4boltz/install.sh $W /mnt/fuse4_data/tae/venvs/bench_v2/lmi4boltz \
  /mnt/fuse4_data/tae/cache/lmi4boltz-install /mnt/fuse4_data/tae/weights/programs/lmi4boltz
bash $W/benchmarks/programs/lmi4boltz/download.sh $W /mnt/fuse4_data/tae/venvs/bench_v2/lmi4boltz \
  /mnt/fuse4_data/tae/cache/lmi4boltz-install /mnt/fuse4_data/tae/weights/programs/lmi4boltz
```

The three scripts are those of [Boltz-2](../boltz2/README.md) with the source folder changed. `env.sh` checks the paths
and the submodule and puts every cache under the cache folder. `install.sh` installs PyTorch, the submodule in
editable mode and cuEquivariance. `download.sh` fetches the released Boltz-2 checkpoints and molecule files through
the pinned source.

## Where it lives

- The environment `/mnt/fuse4_data/tae/venvs/bench_v2/lmi4boltz` and the weights
  `/mnt/fuse4_data/tae/weights/programs/lmi4boltz`, both on fuse.

## How a job calls it

- The length driver `benchmarks/fuse/ceiling_probe.py` runs the arm `LMI4Boltz` through
  `tools/lmi4boltz_reference/model.py`, and `LMI4Boltz-chunk` through `tools/lmi4boltz_reference/chunk.py`, in this
  environment. `benchmarks/tier2/ceiling.sh` starts the driver.
