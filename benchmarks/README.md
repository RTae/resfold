# Benchmarks

Verify ResFold end-to-end across AF3, Boltz-2, and OpenFold3, measure single model runs, prepare shared benchmark inputs, run kernel probes, score predicted structures, and render figures. Run commands from the repository root, and run all GPU compute, model loads, compilation, and scoring inside approved Slurm jobs.

## Install

Build the environment as described in [../README.md](../README.md#install) and point the checkpoint variables to your local or cluster weights:

```bash
export STREAMFOLD_AF3_WEIGHTS=/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst
export STREAMFOLD_BOLTZ2_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt
export STREAMFOLD_OF3_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/openfold3/of3-p2-155k.pt
```

Inside a Slurm job on `fuse`, [cluster/gpu_env.sh](cluster/gpu_env.sh) sets these checkpoint paths, `TRITON_CACHE_DIR`, and `PY`, and sources the card guard. Hardware rows, PCIe rates, and test data paths live in [cluster/README.md](cluster/README.md).

## How to run

### Run end-to-end verification (`resfold e2e`)

Verify `control_bf16` alongside ResFold arms (`resfold_mxfp8_int4`, `resfold_mxfp8_u2max3d`, `resfold_mxfp8_res`, `resfold_mxfp8_tiered`, `resfold_int4_tiered`) at sequence lengths `2048,4096,8192` using `resfold e2e`:

1. Run a local CPU smoke check on small deterministic synthetic batches:

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --synthetic --tokens 16,24 --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
   ```

2. Run real multi-length AF3 verification inside an approved Slurm GPU job:

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_res,resfold_mxfp8_tiered --input-template /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst --tokens 2048,4096,8192 --recycles 0 --steps 3 --samples 1 --band-rows 64 --device cuda --backend triton --out /mnt/fuse4_data/tae/measure/runs/af3_e2e.json
   ```

3. Submit the full-family (`af3`, `boltz2`, `openfold3`) Slurm job [cluster/resfold_e2e_job.sh](cluster/resfold_e2e_job.sh) on `fuse3` (`pro6000`) or `fuse1` (`h100`): generate the `sbatch` prefix locally (`node_cards.py` must not run on login node `fuse0`), check queues for all users with `squeue -a`, keep total running plus pending jobs per cluster at most 10, and submit after owner approval:

   ```bash
   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000 --mem 240G
   ```

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --mem=240G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 -J resfold-e2e -t 01:00:00 -o /mnt/fuse4_data/tae/measure/logs/resfold-e2e-%j.log /home/tae/resfold/benchmarks/cluster/resfold_e2e_job.sh'
   ```

### Run one configuration (`resfold run`)

Measure a single AF3 or Boltz-2 configuration and write `record.json`, `status.json`, and `run.log` with `resfold run`:

```bash
uv run resfold run --model af3 --mode recompute --offload pair:trunk+diffusion+confidence --input /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n1024_c0f97eda2f1f.pkl.zst --samples 1 --passes 1 --steps 20 --warmup 1 --repeats 1 --out runs/test_single
```

On Slurm, wrap the command with [run_job.sh](run_job.sh) and include `SF_REPO=/home/tae/resfold` plus `--open-mode=append` in `sbatch` so card-guard retries preserve logs and execute the cluster checkout cleanly. Pass `--dry-run` to print the resolved runner command without running it.

## Benchmark

Prepare inputs on a CPU job, score predicted structures, and collect records with [collect.py](collect.py):

```bash
bash benchmarks/inputs/prepare_inputs.sh --fold-inputs FOLD_INPUTS_DIR --out OUT_DIR --complexes 8AQL --dry-run
bash benchmarks/accuracy/score.sh all AF3:RUN_DIR:TARGETS.tsv
uv run python benchmarks/collect.py runs RUNS_DIR --out runs.csv --ceilings ceilings.csv
uv run python benchmarks/collect.py ratio RUN_A RUN_B --metric time --quantity seconds --forward warm
```

Report primary `max_memory_allocated` alongside secondary `max_memory_reserved` per named stage, synchronize before reading timers, and pair timing comparisons within one job on one card. Use [accuracy/compare_outputs.py](accuracy/compare_outputs.py) for numerical output comparisons and [accuracy/verdict.py](accuracy/verdict.py) for accuracy gates.

Source [cluster/job_monitor.sh](cluster/job_monitor.sh) inside a job to sample GPU state (`SF_CARD_BUS`) and detect PCIe link drops. Use [cluster/cuda_tool.sh](cluster/cuda_tool.sh) to resolve `nsys` or `ncu`, [cluster/node_load.sh](cluster/node_load.sh) to sample node CPU load, and [cluster/pcie_probe.py](cluster/pcie_probe.py) to measure pinned host-device transfer rates inside an approved GPU job.

## Folder map

| Folder | Purpose | Documentation |
| --- | --- | --- |
| `cluster/` | Hardware table, PCIe card guard, GPU env, and Slurm E2E job script | [cluster/README.md](cluster/README.md) |
| `inputs/` | Target selection, ColabFold MSA queries, cropping, AF3 featurization, mmCIF export | [inputs/README.md](inputs/README.md) |
| `run/` | Multi-length E2E verifier, `resfold run`, per-model runners, records, and probes | [run/README.md](run/README.md) |
| `accuracy/` | Structure and ligand scorers, geometry counters, target tables, verdict checks | [accuracy/score.sh](accuracy/score.sh) |
| `kernels/` | Triangle-attention timing harnesses, SM90 probes, and offload copy bench | [kernels/README.md](kernels/README.md) |
| `figures/` | `figures4papers` style rules and plotting scripts | [figures/README.md](figures/README.md) |

## Test

Run accuracy, bucket, and E2E driver checks locally, or run CUDA/Triton kernel suites inside an approved Slurm GPU job:

```bash
bash -n benchmarks/run_job.sh benchmarks/cluster/resfold_e2e_job.sh benchmarks/inputs/prepare_inputs.sh benchmarks/accuracy/score.sh
uv run pytest tests/core/test_resfold_e2e_driver.py tests/accuracy/
```
