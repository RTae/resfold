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
   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000 --mem 240G
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --mem=240G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 -J resfold-e2e -t 01:00:00 -o /mnt/fuse4_data/tae/measure/logs/resfold-e2e-%j.log /home/tae/resfold/benchmarks/cluster/resfold_e2e_job.sh'
   ```

## Benchmark

Run full sequence-length sweeps with [run/README.md](run/README.md) or official baseline runs with [accuracy/README.md](accuracy/README.md), and score finished outputs against resolved target tables.

```bash
bash benchmarks/accuracy/score.sh all AF3:/mnt/fuse4_data/tae/runs/official_baseline_pro6000:/mnt/fuse4_data/tae/runs/official_baseline_pro6000/targets_resolved.tsv
```

Report `max_memory_allocated` alongside `max_memory_reserved` per stage, synchronize clocks before reading timers, and pair timing ratios inside one job on one card. Use [accuracy/compare_outputs.py](accuracy/compare_outputs.py) for numerical output comparisons and [accuracy/verdict.py](accuracy/verdict.py) for accuracy gates. Inside a job, source [cluster/job_monitor.sh](cluster/job_monitor.sh) to sample GPU state, resolve profilers with [cluster/cuda_tool.sh](cluster/cuda_tool.sh), sample node load with [cluster/node_load.sh](cluster/node_load.sh), and measure PCIe bandwidth with [cluster/pcie_probe.py](cluster/pcie_probe.py).

### Two-stage minimum-bit diffusion sweep

**Why not the full Cartesian grid.** Crossing every trunk and diffusion choice wastes GPU hours because trunk precision and diffusion precision decouple cleanly.

- **Trunk options (3).** `BF16` (`16` bits), `mxfp8_i4lo` (`8`-bit GPU plus `4`-bit host), and `int4_i8lo` (`4`-bit GPU plus `8`-bit host).
- **Diffusion options (6).** `BF16` (`16` bits), `int4` (`4.50` bits), `head_mixed` `15%/15%` (`3.225` bits), `head_mixed` `5%/10%` (`3.075` bits), `head_mixed` `0%/10%` (`3.00` bits plus `10%` 3D tiles), and `u2_only` `0%/0%` (`3.00` bits, `0` PCIe), plus optional `u2_pruned` (`3.00` bits plus top `35%` tiles).
- **Exhaustive cost (13, or 15 with `u2_pruned`).** A full grid runs `1` `BF16` baseline plus `2` quantized trunks times `6` diffusion choices. A two-stage design runs `7` fast cliff settings first and carries only `4` lines across the full length ladder.

**Stage A (minimum-bit accuracy cliff, `7` settings on `2k_30gd` and `4k_10fd`).**

| # | Setting | Trunk (`GPU + Host`) | Diffusion GPU bits | Diffusion host 3D | What it proves |
| ---: | --- | --- | --- | --- | --- |
| 1 | `control_bf16` | `16b BF16` | `16.00 b` | none | Exact accuracy reference |
| 2 | `resfold_mxfp8_head_mixed` | `8b MXFP8 + 4b` | `3.225 b` (`15%/15%`) | `15%` heads | `8`-bit trunk reference |
| 3 | `resfold_int4_int4` | `4b INT4 + 8b` | `4.50 b` (`100%` INT4) | `0%` (`0` PCIe) | Pure `4`-bit end-to-end |
| 4 | `resfold_int4_head_mixed` (`15%/15%`) | `4b INT4 + 8b` | `3.225 b` | `15%` heads | `4`-bit trunk plus default mixed diffusion |
| 5 | `resfold_int4_head_mixed` (`5%/10%`) | `4b INT4 + 8b` | `3.075 b` | `10%` heads | Tighter mixed diffusion |
| 6 | `resfold_int4_head_mixed` (`0%/10%`) | `4b INT4 + 8b` | `3.00 b` (`0%` INT4) | `10%` heads | Pure `2`-bit GPU base plus minimal 3D healing |
| 7 | `resfold_int4_u2_only` (`0%/0%`) | `4b INT4 + 8b` | `3.00 b` (`0%` INT4) | `0%` (`0` PCIe) | Pure `2`-bit cliff control (tests whether 3D healing is necessary) |

Optional setting `#8` (`resfold_mxfp8_int4`) isolates `8`-bit and `4`-bit trunks under identical `4`-bit diffusion. Submit settings `#1`, `#2`, `#3`, `#4`, and `#7` together, and run `#5` and `#6` under separate `BENCH_OUT_DIR` paths with [cluster/resfold_benchmark_job.sh](cluster/resfold_benchmark_job.sh) so `--resume` keeps each tier fraction distinct.

```bash
# Stage A batch 1 (settings #1, #2, #3, #4, #7 on 2k_30gd and 4k_10fd)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_int4_int4,resfold_int4_head_mixed,resfold_int4_u2_only sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-cliff-a -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-a-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-a-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A setting #5 (4-bit trunk + 5%/10% mixed diffusion, 3.075 b GPU)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-cliff-5-10 -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-5-10-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_TIER_INT4_FRAC=0.05,BENCH_TIER_U2_3D_FRAC=0.10,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-5-10-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A setting #6 (4-bit trunk + 0%/10% pure 2-bit GPU base + 10% 3D healing, 3.00 b GPU)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-cliff-0-10 -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-0-10-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_TIER_INT4_FRAC=0.0,BENCH_TIER_U2_3D_FRAC=0.10,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-0-10-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

**Stage B (full length-ladder scaling, `4` settings from `2k_30gd` to `32k_9e7z` with `BENCH_STOP_AFTER_OOM=1`).**

Carry forward only the `4` lines needed for memory, speed, and length-ceiling plots beside the `5` official baselines.

1. `control_bf16` (`16`-bit baseline)
2. `resfold_mxfp8_head_mixed` (`8`-bit trunk reference)
3. `resfold_int4_int4` (pure `4`-bit end-to-end)
4. Stage-A minimum-bit winner (the lowest-bit `#4` to `#7` setting that preserves TM-score, CA lDDT, and local covalent geometry)

```bash
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_int4_int4,resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-stageb-af3 -o /mnt/fuse4_data/tae/measure/logs/resfold-stageb-af3-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_STOP_AFTER_OOM=1,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-stageb-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

Set `BENCH_TIER_INT4_FRAC` and `BENCH_TIER_U2_3D_FRAC` above if Stage-A winner is `#5` or `#6`, or swap `resfold_int4_head_mixed` for `resfold_int4_u2_only` if `#7` wins.

## Test

Run shell syntax, benchmark driver, and accuracy checks locally, or run CUDA and Triton suites inside an approved Slurm GPU job.

```bash
bash -n benchmarks/cluster/resfold_e2e_job.sh benchmarks/cluster/resfold_benchmark_job.sh benchmarks/cluster/resfold_comm_bench_job.sh benchmarks/cluster/official_baseline_job.sh benchmarks/cluster/setup_official_af3_venv_job.sh benchmarks/cluster/setup_official_boltz2_venv_job.sh benchmarks/cluster/setup_official_bioir_venv_job.sh benchmarks/inputs/prepare_inputs.sh benchmarks/accuracy/score.sh benchmarks/accuracy/run_official_baseline.sh
uv run pytest tests/core/test_resfold_benchmark.py tests/core/test_resfold_e2e_driver.py tests/accuracy/
```
