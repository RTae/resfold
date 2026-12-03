# End-to-end ResFold verification (`resfold e2e`)

Run multi-length ResFold end-to-end checks (`resfold e2e`) across AF3, Boltz-2, and OpenFold3. Run commands from the repository root, and run GPU compute inside approved Slurm jobs.

## Install

Build the environment as described in [../../README.md](../../README.md#install) and set the checkpoint variables when folding real inputs:

```bash
export STREAMFOLD_AF3_WEIGHTS=/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst
export STREAMFOLD_BOLTZ2_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt
export STREAMFOLD_OF3_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/openfold3/of3-p2-155k.pt
```

Inside a Slurm job on `fuse`, [../cluster/gpu_env.sh](../cluster/gpu_env.sh) sets these weight variables, `TRITON_CACHE_DIR`, and `PY`, and sources the PCIe card guard. Hardware rows and data paths live in [../cluster/README.md](../cluster/README.md).

## How to run

`resfold e2e` ([resfold_e2e.py](resfold_e2e.py)) is the functional verification driver for AF3, Boltz-2, and OpenFold3. By default it tests three sequence lengths (`2048,4096,8192`) in a single pass per arm (`--recycles 0`, `--steps 3`, `--samples 1`) and verifies finite coordinates, packed diffusion cache telemetry parity, and coordinate drift relative to `control_bf16`. It returns exit status `0` only when every requested length and arm passes.

1. Run a local CPU smoke verification across small synthetic batches:

   ```bash
   uv run resfold e2e --model af3 --synthetic --tokens 16,24 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
   ```

2. Run real multi-length AF3 verification inside an approved GPU Slurm job using `--input-template`:

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --input-template /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst --tokens 2048,4096,8192 --recycles 0 --steps 3 --samples 1 --device cuda --backend triton --out /mnt/fuse4_data/tae/measure/runs/af3_e2e.json
   ```

3. Submit the full-family (`af3`, `boltz2`, `openfold3`) verification job [../cluster/resfold_e2e_job.sh](../cluster/resfold_e2e_job.sh) on `fuse3` (`pro6000`) or `fuse1` (`h100`) after checking queues with `squeue -a` and receiving owner approval.

Supported arms are `control_bf16`, `resfold_mxfp8_int4`, `resfold_mxfp8_u2max3d`, `resfold_mxfp8_res`, `resfold_mxfp8_tiered`, and `resfold_int4_tiered`. Every `resfold_*` arm runs through `ResFoldConfig` and each model's `resfold_fold` entrypoint, while `control_bf16` is isolated inside `_run_af3_legacy_control`, `_run_boltz2_legacy_control`, and `_run_of3_legacy_control` as the legacy BF16 comparison baseline.

## Test

Run E2E driver, `ResFoldConfig`, and multi-model unit tests from the repository root:

```bash
uv run pytest tests/core/test_resfold_e2e_driver.py tests/core/runtime/test_resfold.py tests/core/models/test_resfold_e2e_all_models.py
```
