# OpenFold3

Native OpenFold3 in four forms, each in its own environment. Our OpenFold3 port follows preview2 (0.4.3). The comparison
runs each form as an arm, and the port's CPU parity dumps run in the 0.4.3 and 0.5.0 environments.

| installer | builds | arm |
|---|---|---|
| `install_p2.sh NEW_VENV CACHE` | OpenFold3 0.4.3, the control of BioIR OpenFold3 preview2 | `OF3p2-cueq-ds` |
| `install_release.sh [--dry-run] NEW_VENV CACHE` | OpenFold3 v0.5.0, the release of the `openfold3` submodule | `OF3ob-cueq` |
| `install_pr.sh [--dry-run] PR NEW_VENV CACHE` | the memory pull request #318 or #321 at its pinned head | `OF3p2-pr318`, `OF3ob-pr321` |
| `install.sh`, `env.sh`, `download_weights.sh`, `launch.sh` | the Pixi environment of the submodule, its OpenBind weights and its launcher | the OpenBind control of `tools/openfold3_reference/model.py` |

## Install

Run in an approved CPU job. Set `W=/home/tae/boltz-cp` for merged code.
The [benchmark README](../../README.md#where-the-code-runs) covers setup and GitHub's per-command SSH rewrite.
Use `--dry-run` first where available; remove it from the command to install. A dry run creates no folder.

```bash
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:.insteadOf GIT_CONFIG_VALUE_0=https://github.com/ \
  OF3_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple UV=/home/tae/.local/bin/uv \
  bash $W/benchmarks/programs/openfold3/install_release.sh --dry-run /mnt/fuse4_data/tae/venvs/openfold3-0.5.0 \
  /mnt/fuse4_data/tae/cache/openfold3-0.5.0-install
```

- `install_p2.sh` takes `OF3P2_PYPI_INDEX`; `install_pr.sh` takes `OF3PR_PYPI_INDEX`.
  Both use hash-pinned locks and pinned source, then check the checkpoint's keys on the CPU.
- `OF3_CHECKPOINT` names the OpenBind checkpoint of v0.5.0 (default
  `/mnt/fuse4_data/tae/weights/programs/openfold3/of3-ob-2025-06-30-174k.pt`). The folders must be absolute and
  outside `/home`, or under `SF_DATA` (`../data_path.sh`).
- On ja, install CPython 3.12.13 under `/home/tae/sf_data/cache/uv-python` first, then build 0.4.3 without DeepSpeed:

  ```bash
  SF_DATA=/home/tae/sf_data OF3P2_NO_DEEPSPEED=1 UV=/home/tae/.local/bin/uv \
    OF3P2_PYTHON=/home/tae/sf_data/cache/uv-python/cpython-3.12.13-linux-x86_64-gnu/bin/python3.12 \
    OF3P2_PYPI_INDEX=https://pypi.tuna.tsinghua.edu.cn/simple \
    OF3P2_ASSET_MANIFEST=$W/tools/bioir_reference/assets_ja_openfold3_preview2.json \
    bash $W/benchmarks/programs/openfold3/install_p2.sh /home/tae/sf_data/envs/bench_v2/openfold3 \
    /home/tae/sf_data/cache/openfold3-p2-install
  ```

The lock-based installers require Linux x86_64, CPython 3.12.13, uv, git, curl and timeout.
All environments must be new folders; relative paths and `/home` outside `SF_DATA` are refused.
Every cache, temporary file and build stays under CACHE.

| option | purpose |
|---|---|
| `OF3P2_PYTHON`, `OF3_PYTHON`, `OF3PR_PYTHON` | select the installer's CPython |
| `OF3P2_PYPI_INDEX`, `OF3_PYPI_INDEX`, `OF3PR_PYPI_INDEX` | choose an HTTPS PyPI mirror |
| `OF3P2_NO_DEEPSPEED=1` | omit preview2's DeepSpeed build; its released CLI works, but the benchmark forward wrapper refuses |
| `OF3_DEEPSPEED=1`, `OF3PR_DEEPSPEED=1` | opt into DeepSpeed for release/PR environments |
| `OF3P2_CUDA`, `OF3_CUDA`, `OF3PR_CUDA` | select the recorded CUDA 12.9 toolkit instead of locating it with spack |
| `OF3PR_ASSET_MANIFEST`, `OF3PR_CHECK_INPUT` | select the PR checkpoint manifest and prepared `query.json` |
| `OF3PR_HEAD_MOVED=keep-pinned` | install the pinned commit after a moved PR head; requires explicit owner approval |

Packages are hash-checked. PyTorch comes only from its CUDA 12.9 index, other locked packages from PyPI.
The OpenFold3 build backend is not hash-pinned and comes from the selected mirror.
PR #318 and #321 retain distinct pinned source commits and checkpoint manifests; a moved head is refused by default.

DeepSpeed builds only the H100 `sm_90` Evoformer attention, with the pinned archive, CUTLASS 4.2 and CUDA 12.9.
The CUDA-header digest and `nvcc` are checked before creating folders. The build uses system CUDA headers to
accept glibc 2.41's `noexcept` declarations, and no build isolation so it sees PyTorch.
The preview2 runner checks this kernel against its float32 reference before a forward.

Each installer checks imports and checkpoint keys and writes `freeze.txt`. Preview2 records whether Evoformer
attention was built in `install_record.json`. PR installs also write `install_record.json` and `cpu_check.json`,
which checks the prepared input and resolved native settings before the first forward.

For the submodule's Pixi route, set `SF_REPO_ROOT=$W`, `SF_TIER2_ROOT` to an absolute data-volume folder,
and `OF3_PIXI_ENV` if it is not `openfold3-cuda12`. Run `install.sh`, then explicitly run `download_weights.sh`.
The latter also prepares the upstream Biotite CCD; it does not touch official AF3's chemical component file.
`env.sh` exposes `OF3_PYTHON`, `OF3_WEIGHTS`, `OF3_CKPT` and isolated cache paths.

In an approved GPU allocation, the Pixi launcher takes a report path, an output folder and native arguments:

```bash
bash $W/benchmarks/programs/openfold3/launch.sh run/openfold3/report.json run/openfold3/out -- \
  --query-json run/openfold3/query.json
```

Supply that prepared `query.json` and downloaded OpenBind checkpoint before running.
The wrapper disables MSA/template servers, submits no job and downloads no assets.


## Where it lives

- fuse: the environments `/mnt/fuse4_data/tae/venvs/openfold3-p2-0.4.3`, `openfold3-0.5.0`,
  `openfold3-pr318-f5e8e016` and `openfold3-pr321-5f9f58c4`, and the weights folder
  `/mnt/fuse4_data/tae/weights/programs/openfold3`. Our port reads `of3-p2-155k.pt` there, which `gpu_env.sh` names in
  `STREAMFOLD_OF3_WEIGHTS`.
- ja: the environment `/home/tae/sf_data/envs/bench_v2/openfold3`, named by its pair for the port-accuracy job.

## How a job calls it

- The length driver `benchmarks/fuse/ceiling_probe.py` runs `OF3p2-cueq-ds` through `tools/openfold3_reference/p2.py`,
  and the other three arms through `tools/openfold3_reference/pr.py`, each with its environment's Python.
