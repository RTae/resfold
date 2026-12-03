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

### Multi-length memory, timing, and E2E accuracy benchmark (`resfold bench`)

`resfold bench` ([resfold_benchmark.py](resfold_benchmark.py)) runs each `(model, arm, case, seed)` cell in an isolated subprocess over all prepared complexes under `--prepared-dir` (or an explicit list passed via `--cases`, with optional `--stop-after-oom`), records per-phase trunk/diffusion/heads memory peaks (`max_memory_allocated` and `max_memory_reserved`) and cold/warm times, exports heavy-atom mmCIF structures, and scores TM-score, CA lDDT, and optional local geometry against experimental references.

1. Run an offline CPU smoke benchmark:

   ```bash
   uv run resfold bench --synthetic --tokens 16,24,32 --models af3 --arms control_bf16,resfold_mxfp8_tiered --band-rows 16 --trimul-band 16 --recycles 0 --steps 2 --samples 1 --device cpu --backend torch --out runs/smoke_bench_af3
   ```

2. Submit the RTX PRO 6000 (`fuse3`) GPU benchmark + score + figure job [../cluster/resfold_benchmark_job.sh](../cluster/resfold_benchmark_job.sh) after owner approval (pass `BENCH_CASES` before `sbatch` to select a subset such as `2k_30gd,4k_10fd,8k_8vb4,12k_9r9h`, or omit it to run all prepared cases):

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd,8k_8vb4,12k_9r9h sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G -t 08:00:00 -J resfold-bench -o /mnt/fuse4_data/tae/measure/logs/resfold-bench-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-bench-af3-pro6000 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
   ```

Supported arms are `control_bf16`, `resfold_mxfp8_int4`, `resfold_mxfp8_u2max3d`, `resfold_mxfp8_res`, `resfold_mxfp8_tiered`, and `resfold_int4_tiered`. Every `resfold_*` arm runs through `ResFoldConfig` and each model's `resfold_fold` entrypoint, while `control_bf16` is isolated inside `resfold_e2e.py` / `resfold_benchmark.py` as the legacy BF16 comparison baseline.

## Test

Run E2E driver, ceiling benchmark, `ResFoldConfig`, and multi-model unit tests from the repository root:

```bash
uv run pytest tests/core/test_resfold_benchmark.py tests/core/test_resfold_e2e_driver.py tests/core/runtime/test_resfold.py tests/core/models/test_resfold_e2e_all_models.py
```
