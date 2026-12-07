# Benchmarks

Run end-to-end verification across AF3, Boltz-2, and OpenFold3, prepare shared inputs, profile Host-GPU transfers, score structures, and render figures. Run commands from the repository root, and run all GPU compute, model loads, compilation, and scoring inside approved Slurm jobs.

| Folder | Purpose | Documentation |
| --- | --- | --- |
| `cluster/` | Hardware table, PCIe card guard, GPU env, and Slurm job wrappers | [cluster/README.md](cluster/README.md) |
| `inputs/` | Target selection, ColabFold MSA queries, cropping, AF3 featurization, mmCIF export | [inputs/README.md](inputs/README.md) |
| `run/` | Multi-length verifier (`resfold e2e`) and scaling benchmark (`resfold bench`) | [run/README.md](run/README.md) |
| `accuracy/` | Structure scorers, official baseline runner, comparators, target tables | [accuracy/README.md](accuracy/README.md) |
| `kernels/` | Host-device copy timing, Trunk and Diffusion comm profiling, CUDA timing helpers | [kernels/README.md](kernels/README.md) |
| `figures/` | Plotting style rules and paper figure scripts | [figures/README.md](figures/README.md) |
| `result-data/` | Audited JSON and CSV benchmark tables backing paper figures | [figures/README.md](figures/README.md) |

## Install

Build the environment as described in [../README.md](../README.md#install) and set the checkpoint variables before running standalone drivers.

```bash
export STREAMFOLD_AF3_WEIGHTS=/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst
export STREAMFOLD_BOLTZ2_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt
export STREAMFOLD_OF3_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/openfold3/of3-p2-155k.pt
```

Inside a Slurm job on `fuse`, [cluster/gpu_env.sh](cluster/gpu_env.sh) sets these weight paths, `TRITON_CACHE_DIR`, and `PY`, and loads the PCIe card guard from [cluster/README.md](cluster/README.md).

## How to run

### Preprocess data

Prepare the shared `9` whole-PDB assemblies (`2k:30GD` to `32k:9E7Z`) into `/home/tae/protein-sequence-input-data`, which both `resfold bench` and the official baselines read (see [inputs/README.md](inputs/README.md)).

```bash
bash benchmarks/inputs/prepare_inputs.sh --pdb-list 2k:30GD,4k:10FD,8k:8VB4,12k:9R9H,16k:8WHT,20k:31LI,24k:9K09,28k:9CBA,32k:9E7Z --models af3,openfold3,boltz2 --layout flat --out /home/tae/protein-sequence-input-data --dry-run
```

### Run

Verify `control_bf16` beside ResFold split-precision arms (`resfold_mxfp8_int4`, `resfold_mxfp8_u2_3d`, `resfold_mxfp8_u2_pruned`, `resfold_mxfp8_head_mixed`, `resfold_int4_int4`, `resfold_int4_head_mixed`, `resfold_int4_u2_only`) with `resfold e2e`.

1. Run a local CPU smoke check on deterministic synthetic batches.

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed --synthetic --tokens 16,24 --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
   ```

2. Run real multi-length AF3 verification inside an approved Slurm GPU job.

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed --input-template /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst --tokens 2048,4096,8192 --recycles 0 --steps 3 --samples 1 --band-rows 64 --device cuda --backend triton --out /mnt/fuse4_data/tae/measure/runs/af3_e2e.json
   ```

3. Generate the `sbatch` prefix locally (`node_cards.py` must not run on login node `fuse0`), check all users with `squeue -a` to keep running plus pending jobs at most `10`, and submit [cluster/resfold_e2e_job.sh](cluster/resfold_e2e_job.sh) after owner approval.

   ```bash
   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000-any --mem 240G
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --mem=240G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any -J resfold-e2e -t 01:00:00 -o /mnt/fuse4_data/tae/measure/logs/resfold-e2e-%j.log /home/tae/resfold/benchmarks/cluster/resfold_e2e_job.sh'
   ```

## Benchmark

Run full sequence-length sweeps with [run/README.md](run/README.md) or official baseline runs with [accuracy/README.md](accuracy/README.md), and score finished outputs against resolved target tables.

```bash
bash benchmarks/accuracy/score.sh all AF3:/mnt/fuse4_data/tae/runs/official_baseline_pro6000:/mnt/fuse4_data/tae/runs/official_baseline_pro6000/targets_resolved.tsv
```

Report `max_memory_allocated` alongside `max_memory_reserved` per stage, synchronize clocks before reading timers, and pair timing ratios inside one job on one card. Use [accuracy/compare_outputs.py](accuracy/compare_outputs.py) for numerical output comparisons and [accuracy/verdict.py](accuracy/verdict.py) for accuracy gates. Inside a job, source [cluster/job_monitor.sh](cluster/job_monitor.sh) to sample GPU state, resolve profilers with [cluster/cuda_tool.sh](cluster/cuda_tool.sh), sample node load with [cluster/node_load.sh](cluster/node_load.sh), and measure PCIe bandwidth with [cluster/pcie_probe.py](cluster/pcie_probe.py).

## Test

Run shell syntax, benchmark driver, and accuracy checks locally, or run CUDA and Triton suites inside an approved Slurm GPU job.

```bash
bash -n benchmarks/cluster/resfold_e2e_job.sh benchmarks/cluster/resfold_benchmark_job.sh benchmarks/cluster/resfold_comm_bench_job.sh benchmarks/cluster/official_baseline_job.sh benchmarks/cluster/setup_official_af3_venv_job.sh benchmarks/cluster/setup_official_boltz2_venv_job.sh benchmarks/cluster/setup_official_bioir_venv_job.sh benchmarks/inputs/prepare_inputs.sh benchmarks/accuracy/score.sh benchmarks/accuracy/run_official_baseline.sh
uv run pytest tests/core/test_resfold_benchmark.py tests/core/test_resfold_e2e_driver.py tests/accuracy/
```
