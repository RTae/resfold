# Reference program environments

These installers prepare pinned native programs used by the existing benchmark runners.
Run commands from the repository root. Each program's README owns its setup and options.

| program | setup guide |
|---|---|
| Official AF3 | [root installation](../../README.md#install) |
| AF3 PyTorch kit | [af3_torch_kit](af3_torch_kit/README.md) |
| AF3 JAX kit | [af3_jax_kit](af3_jax_kit/README.md), after the PyTorch kit |
| BioIR | [bioir](bioir/README.md) |
| Native Boltz-2 | [boltz2](boltz2/README.md) |
| LMI4Boltz | [lmi4boltz](lmi4boltz/README.md) |
| MegaFold | [megafold](megafold/README.md), random-weight measurements only |
| OpenDDE | [opendde](opendde/README.md) |
| OpenFold3 | [openfold3](openfold3/README.md), preview2, release, pinned PRs or Pixi |

## Install

Use an approved CPU job on a cluster, not the login node. The [benchmark README](../README.md#where-the-code-runs)
covers checkout preparation and the [per-command SSH rewrite](../README.md#fetch-submodules-on-fuse). Never change a stored upstream URL or a source pin.
A dry run can contact upstream hosts and read checkpoint files; it is not an offline syntax check.

Keep environments, weights, caches and build files outside the repository and off `/home` on fuse.
`data_path.sh` requires absolute paths without empty, `.` or `..` components, outside `/home` or under `SF_DATA`.
It checks path text, not symlink targets (`benchmarks/programs/data_path.sh:8-22`). BioIR applies stricter resolved-path checks.

An installer that requires a new folder refuses an existing one. Do not remove or overwrite another environment
to satisfy that check. Keep all hash-pinned locks and the source manifest checks; a package mirror does not relax them.

## How to run

Model execution stays in the [benchmark runners](../README.md#measure-a-comparison), with each program's Python
and weights selected as its guide describes. Setup does not authorize downloads, GPU computation or submission.
Never publish AF3 weights, converted checkpoints or reference dumps made with those weights.
