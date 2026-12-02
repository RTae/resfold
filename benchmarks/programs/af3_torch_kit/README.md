# The AF3-torch kit

The `af3_torch` reference program uses revision `f4f62fa` of
`github.com/anthropics/uplifting-biomolecular-modeling`. `install.sh` builds its environments and converted weights.
The installer fetches the pinned source. This repository contains neither the kit's code nor its weights.

`kit_install.py` implements the installer. The two lock files pin packages by hash.

Run installation in an approved CPU job with Linux x86_64, CPython 3.12, uv, git, GCC/G++, make, patch,
zstd, curl, timeout and df. Use new absolute source, environment and parameter folders; keep caches on the data volume.
The installer checks the supplied checkpoint's byte count and SHA-256 before creating folders.

`KIT_PYPI_INDEX` must use HTTPS. `KIT_MIN_FREE_GB` defaults to 40 and `KIT_BUILD_JOBS` to 8.
The dry run checks paths, prerequisites, checkpoint integrity, disk space and network access without creating folders.

## Install on ja

Use the main checkout for merged code. The dry run makes no folder.

```bash
REPO=/home/tae/boltz-cp
df -h /home/tae/sf_data
SF_DATA=/home/tae/sf_data KIT_PYTHON=/home/tae/.local/share/uv/python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12 \
  UV=/home/tae/.local/bin/uv KIT_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  KIT_ASSET_MANIFEST=$REPO/tools/bioir_reference/assets_ja_openfold3_preview2.json \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:.insteadOf GIT_CONFIG_VALUE_0=https://github.com/ \
  bash $REPO/benchmarks/programs/af3_torch_kit/install.sh --dry-run /home/tae/sf_data/src/ubm \
  /home/tae/sf_data/envs/kit_af3_torch /home/tae/sf_data/weights/ubm/af3_torch /home/tae/sf_data/cache/kit_af3_torch-install
```

Run the same command without `--dry-run` to install. It writes `install_manifest.json` in the environments folder.
The manifest records lock, package-list, source-archive, patch, wheel, dictionary, checkpoint and converted-file digests.
Its `weights_line` must read `WEIGHTS OK` or `WEIGHTS UNPINNED`; inspect the recorded digest rather than assuming a pin.

## Install on fuse

Use the main checkout for merged code. HTTPS to GitHub times out on fuse, so the command uses an SSH rewrite.
Check the data quota first. Follow the [Slurm section of the benchmark README](../../README.md#run-on-slurm) for installation permissions.

```bash
REPO=/home/tae/boltz-cp
df -h /mnt/fuse4_data/tae
KIT_PYTHON=/mnt/fuse4_data/tae/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12 \
  UV=/home/tae/.local/bin/uv KIT_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
  GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:.insteadOf GIT_CONFIG_VALUE_0=https://github.com/ \
  bash $REPO/benchmarks/programs/af3_torch_kit/install.sh --dry-run /mnt/fuse4_data/tae/src/ubm \
  /mnt/fuse4_data/tae/venvs/kit_af3_torch /mnt/fuse4_data/tae/weights/ubm/af3_torch \
  /mnt/fuse4_data/tae/cache/kit_af3_torch-install
```

The dry run names each host it cannot reach. Two fallbacks take files from ja's install, each checked by the SHA-256
in ja's `install_manifest.json`:

- **The wwPDB unreachable.** Copy ja's dictionary file, the manifest's `ccd.file`, to
  `/mnt/fuse4_data/tae/cache/kit_ccd/components.cif`. Add `KIT_CCD_FILE=<that path> KIT_CCD_SHA256=<ccd.sha256>`.
- **gitlab.com unreachable, or the build fails.** Copy ja's fork wheel, `<ja cache>/wheels/<fork.wheel>`. Add
  `KIT_FORK_WHEEL=<that path> KIT_FORK_WHEEL_SHA256=<fork.wheel_sha256>`.

Run the same command without `--dry-run` to install. Both clusters' manifests must then name the same `converted`
SHA-256.

The installer builds `ENVS/torch`, `ENVS/jax` and `ENVS/run`. It checks the locks against the kit's own pins,
checks the fork commit and libcifpp pin, applies patch 04, then converts the supplied OpenFold3-preview2 checkpoint.
No checkpoint download is requested.

The fork's `build_data` runs only in this new kit environment, never in official AF3's environment.
It must not replace the pinned chemical component file used by existing accuracy comparisons.
With `KIT_CCD_FILE`, libcifpp uses the verified dictionary instead of fetching it.
With `KIT_FORK_WHEEL`, the patched source is still prepared for the converter and writers.

`kit_install.py` also exposes the installer's steps for diagnosis:

| command and arguments | purpose |
|---|---|
| `check-locks KIT_SRC` | compare package pins and fork provenance |
| `checkpoint MANIFEST` | verify checkpoint size and digest |
| `digest FILE SHA256` | verify a supplied dictionary or wheel |
| `convert KIT_SRC CKPT PARAMS` | run the pinned converter with the JAX interpreter |
| `input N NAME OUT` | write a synthetic parser input, not measurement data |
| `manifest OUT key=value` | record installer outputs and their digests |


## Where it lives and how a job calls it

- The kit's tree, its environments and its converted weights sit in the three folders of the install commands above:
  `/mnt/fuse4_data/tae/src/ubm`, `/mnt/fuse4_data/tae/venvs/kit_af3_torch` and
  `/mnt/fuse4_data/tae/weights/ubm/af3_torch` on fuse. On ja they remain `/home/tae/sf_data/src/ubm`,
  `/home/tae/sf_data/envs/kit_af3_torch` and `/home/tae/sf_data/weights/ubm/af3_torch`.
- `benchmarks/fuse/kit_job.sh` and `benchmarks/fuse/kit_time_job.sh` take `KIT_SRC`, `KIT_ENVS` and `KIT_PARAMS`.
