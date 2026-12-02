# The AF3-JAX kit

The `af3_jax` reference program uses revision `f4f62fa` of
`github.com/anthropics/uplifting-biomolecular-modeling`. `install.sh` builds its environments from the PyTorch
kit's install on the same cluster. The installer fetches the pinned source.

`jax_kit_install.py` implements the installer. `requirements.lock` pins packages by hash.

The install takes three files from the PyTorch kit's install, each checked by the SHA-256 in that install's
`install_manifest.json`: the fork's wheel, the dictionary file and the converted weights. Nothing downloads but the
kit's source at `f4f62fa` and the locked packages. Every package comes from `KIT_PYPI_INDEX`, except the PyTorch CPU wheel of the lock, which comes from
`download.pytorch.org` by its digest. Only the kit's weights converter needs it, and this install runs no converter.

Run installation in an approved CPU job with Linux x86_64, CPython 3.12, uv, git, patch, tar, curl,
timeout and df. Use new absolute source and environment folders on the data volume.
`KIT_PYPI_INDEX` must use HTTPS; `KIT_MIN_FREE_GB` defaults to 15.

## Before you install

`../af3_torch_kit/install.sh` must have finished on the same cluster. Its environments folder then holds
`install_manifest.json`, `run/` and the freeze files, and its weights folder holds the converted file. Its cache keeps
the fork's wheel in `wheels/`. Read the wheel's name and the paths from that manifest (`fork.wheel`, `ccd.file`,
`converted.file`) before the dry run.

## Install on fuse

Use the main checkout for merged code. HTTPS to GitHub times out on fuse, so the command uses an SSH rewrite.
Check the data quota first. Follow the [Slurm section of the benchmark README](../../README.md#run-on-slurm) for installation permissions.

The PyTorch install on fuse must first finish with its own `install_manifest.json`. If it stopped early, run it
again into new folders. Set `T` to the environments folder of the finished install and `W` to the `wheels/` folder of
its cache. When the `ls` line fails, do not go on.

```bash
REPO=/home/tae/boltz-cp
df -h /mnt/fuse4_data/tae
T=/mnt/fuse4_data/tae/venvs/kit_af3_torch W=/mnt/fuse4_data/tae/cache/kit_af3_torch-install/wheels
ls -l $T/install_manifest.json $W/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl
KIT_PYTHON=/mnt/fuse4_data/tae/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12 \
  UV=/home/tae/.local/bin/uv KIT_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  KIT_TORCH_MANIFEST=$T/install_manifest.json KIT_FORK_WHEEL=$W/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:.insteadOf GIT_CONFIG_VALUE_0=https://github.com/ \
  bash $REPO/benchmarks/programs/af3_jax_kit/install.sh --dry-run /mnt/fuse4_data/tae/src/ubm_jax \
  /mnt/fuse4_data/tae/envs/kit_af3_jax /mnt/fuse4_data/tae/cache/kit_af3_jax-install
```

Run the same command without `--dry-run` to install. It writes `install_manifest.json` in the environments folder.
The four kit checks may exit 3 only when no NVIDIA GPU is visible and that is their sole refusal.
The manifest's `converted.sha256` must equal the PyTorch install's.

## Install on ja

Use the same command after the PyTorch install on ja, with these values:

```bash
REPO=/home/tae/boltz-cp
df -h /home/tae/sf_data
T=/home/tae/sf_data/envs/kit_af3_torch W=/home/tae/sf_data/cache/kit_af3_torch-install/wheels
SF_DATA=/home/tae/sf_data KIT_PYTHON=/home/tae/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12 \
  UV=/home/tae/.local/bin/uv KIT_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  KIT_TORCH_MANIFEST=$T/install_manifest.json KIT_FORK_WHEEL=$W/alphafold3_open-3.1.4-cp312-cp312-linux_x86_64.whl \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:.insteadOf GIT_CONFIG_VALUE_0=https://github.com/ \
  bash $REPO/benchmarks/programs/af3_jax_kit/install.sh --dry-run /home/tae/sf_data/src/ubm_jax \
  /home/tae/sf_data/envs/kit_af3_jax /home/tae/sf_data/cache/kit_af3_jax-install
```

The installer verifies the same-cluster PyTorch manifest, wheel, dictionary and converted-file digests before
creating folders. It checks the lock, fork tag/commit, source archive and patch 04, then compares every wheel
Python file against the patched source. All caches and temporary files remain under CACHE.

`build_data` uses the verified dictionary in the new `ENVS/stock` environment only.
It never rebuilds official AF3's pinned chemical component file. The installer clears inherited `AF3_JAX_*`
variables and supplies weights through `--model_dir`, not a parameter root that could trigger a checkpoint fetch.

The kit package's build tools are fetched from `KIT_PYPI_INDEX` without hashes; `ENVS/run-freeze.txt` records them.
The manifest also records the lock, wheel, dictionary, converted weights, PyTorch manifest, pin check and mode checks.

`jax_kit_install.py` exposes these diagnostic steps:

| command and arguments | purpose |
|---|---|
| `check-locks KIT_SRC` | verify kit pins, fork, patch and archive |
| `torch-install MANIFEST WHEEL CLUSTER` | verify reused files and print their paths |
| `wheel-source WHEEL SRC` | compare the wheel with patched source |
| `checks DIR SHA256 OUT` | validate all four mode reports |
| `input N NAME OUT` | write a synthetic parser input |
| `manifest OUT key=value` | record installer outputs and digests |


## Where it lives and how a job calls it

- The kit's tree and its environments sit in the folders of the install commands above:
  `/mnt/fuse4_data/tae/src/ubm_jax` and `/mnt/fuse4_data/tae/envs/kit_af3_jax` on fuse, and the same names under
  `/home/tae/sf_data` on ja. It uses the PyTorch kit's converted weights.
- `benchmarks/fuse/kit_time_job.sh` and `benchmarks/fuse/kit_job.sh` take them as `KIT_JAX_SRC` and `KIT_JAX_ENVS`.
