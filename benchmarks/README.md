# Benchmarks

Verify ResFold end-to-end across AF3, Boltz-2, and OpenFold3, prepare shared benchmark inputs, run host-device copy probes, score predicted structures, and render figures. Run commands from the repository root, and run all GPU compute, model loads, compilation, and scoring inside approved Slurm jobs.

## Install

Build the environment as described in [../README.md](../README.md#install) and point the checkpoint variables to your local or cluster weights:

```bash
export STREAMFOLD_AF3_WEIGHTS=/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst
export STREAMFOLD_BOLTZ2_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt
export STREAMFOLD_OF3_WEIGHTS=/mnt/fuse4_data/tae/weights/bench_v2/openfold3/of3-p2-155k.pt
```

Inside a Slurm job on `fuse`, [cluster/gpu_env.sh](cluster/gpu_env.sh) sets these checkpoint paths, `TRITON_CACHE_DIR`, and `PY`, and sources the card guard. Hardware rows, PCIe rates, and test data paths live in [cluster/README.md](cluster/README.md).

## How to run

Verify `control_bf16` alongside ResFold CPU-GPU split-precision arms (`resfold_mxfp8_int4`, `resfold_mxfp8_u2_3d`, `resfold_mxfp8_u2_pruned`, `resfold_mxfp8_head_mixed`, `resfold_int4_int4`, `resfold_int4_head_mixed`, `resfold_int4_u2_only`) at sequence lengths `2048,4096,8192` using `resfold e2e`:

1. Run a local CPU smoke check on small deterministic synthetic batches:

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed --synthetic --tokens 16,24 --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
   ```

2. Run real multi-length AF3 verification inside an approved Slurm GPU job:

   ```bash
   uv run resfold e2e --model af3 --arms control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed --input-template /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/query_only_official_n{tokens}_c0f97eda2f1f.pkl.zst --tokens 2048,4096,8192 --recycles 0 --steps 3 --samples 1 --band-rows 64 --device cuda --backend triton --out /mnt/fuse4_data/tae/measure/runs/af3_e2e.json
   ```

3. Submit the full-family (`af3`, `boltz2`, `openfold3`) Slurm job [cluster/resfold_e2e_job.sh](cluster/resfold_e2e_job.sh) on `fuse3` (`pro6000`) or `fuse1` (`h100`): generate the `sbatch` prefix locally (`node_cards.py` must not run on login node `fuse0`), check queues for all users with `squeue -a`, keep total running plus pending jobs per cluster at most 10, and submit after owner approval:

   ```bash
   uv run python benchmarks/cluster/node_cards.py head --node fuse3 --card pro6000 --mem 240G
   ```

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --mem=240G --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000 -J resfold-e2e -t 01:00:00 -o /mnt/fuse4_data/tae/measure/logs/resfold-e2e-%j.log /home/tae/resfold/benchmarks/cluster/resfold_e2e_job.sh'
   ```

## Benchmark

Prepare the shared 9 whole-PDB assemblies into `/home/tae/protein-sequence-input-data` (read by both `resfold bench` and the optional 5-model official baselines), run ResFold multi-length benchmarks, or score predicted structures with standalone utilities:

```bash
bash benchmarks/inputs/prepare_inputs.sh --pdb-list 2k:30GD,4k:10FD,8k:8VB4,12k:9R9H,16k:8WHT,20k:31LI,24k:9K09,28k:9CBA,32k:9E7Z --models af3,openfold3,boltz2 --layout flat --out /home/tae/protein-sequence-input-data --dry-run
bash benchmarks/accuracy/score.sh all AF3:RUN_DIR:TARGETS.tsv
```

See [inputs/README.md](inputs/README.md) for shared input preparation, [run/README.md](run/README.md) for `resfold run` and `resfold bench`, and [accuracy/README.md](accuracy/README.md) for structure scoring and reproducing the optional 5-model official baseline sweep.

Report primary `max_memory_allocated` alongside secondary `max_memory_reserved` per named stage, synchronize before reading timers, and pair timing comparisons within one job on one card. Use [accuracy/compare_outputs.py](accuracy/compare_outputs.py) for numerical output comparisons and [accuracy/verdict.py](accuracy/verdict.py) for accuracy checks.

Source [cluster/job_monitor.sh](cluster/job_monitor.sh) inside a job to sample GPU state (`SF_CARD_BUS`) and detect PCIe link drops. Use [cluster/cuda_tool.sh](cluster/cuda_tool.sh) to resolve `nsys` or `ncu`, [cluster/node_load.sh](cluster/node_load.sh) to sample node CPU load, and [cluster/pcie_probe.py](cluster/pcie_probe.py) to measure pinned host-device transfer rates inside an approved GPU job.

### Optional 4-bit and minimum-bit diffusion sweep

To measure the lowest AlphaFold 3 diffusion bit-width that preserves TM-score, CA lDDT, RMSD, and covalent geometry (`BENCH_MONLIB` when available) without an exhaustive 13-arm Cartesian sweep, run a two-stage sweep with [cluster/resfold_benchmark_job.sh](cluster/resfold_benchmark_job.sh):

**Stage A — Minimum-bit accuracy cliff (`7` settings, run only on `2k_30gd,4k_10fd`):**

| # | Setting | Trunk (`GPU + Host`) | Diffusion GPU bits | Diffusion host 3D | What it proves |
| ---: | --- | --- | --- | --- | --- |
| 1 | `control_bf16` | `16b BF16` | `16.00 b` | none | Exact accuracy reference |
| 2 | `resfold_mxfp8_head_mixed` | `8b MXFP8 + 4b` | `3.225 b (15%/15%)` | `15%` heads | `8`-bit trunk reference |
| 3 | `resfold_int4_int4` | `4b INT4 + 8b` | `4.50 b (100% INT4)` | `0%` (`0` PCIe) | Pure `4`-bit end-to-end |
| 4 | `resfold_int4_head_mixed` (`15%/15%`) | `4b INT4 + 8b` | `3.225 b` | `15%` heads | `4`-bit trunk + default mixed diffusion |
| 5 | `resfold_int4_head_mixed` (`5%/10%`) | `4b INT4 + 8b` | `3.075 b` | `10%` heads | Tighter mixed diffusion |
| 6 | `resfold_int4_head_mixed` (`0%/10%`) | `4b INT4 + 8b` | `3.00 b (0% INT4)` | `10%` heads | Pure `2`-bit GPU base + minimal 3D healing |
| 7 | `resfold_int4_u2_only` (`0%/0%`) | `4b INT4 + 8b` | `3.00 b (0% INT4)` | `0%` (`0` PCIe) | Pure `2`-bit cliff control (tests whether 3D healing is necessary) |

*(Optional #8: add `resfold_mxfp8_int4` to isolate `8`-bit vs `4`-bit trunk with identical `4`-bit diffusion.)*

Run Stage A settings #1, #2, #3, #4, and #7 in one sweep, and run settings #5 and #6 with separate `BENCH_OUT_DIR` paths so `--resume` keeps each tier fraction distinct:

```bash
# Stage A batch 1 (settings #1, #2, #3, #4, #7 on 2k_30gd and 4k_10fd)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_int4_int4,resfold_int4_head_mixed,resfold_int4_u2_only sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G -t 08:00:00 -J resfold-cliff-a -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-a-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-a-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A setting #5 (4-bit trunk + 5%/10% mixed diffusion, 3.075 b GPU)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G -t 08:00:00 -J resfold-cliff-5-10 -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-5-10-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_TIER_INT4_FRAC=0.05,BENCH_TIER_U2_3D_FRAC=0.10,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-5-10-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A setting #6 (4-bit trunk + 0%/10% pure 2-bit GPU base + 10% 3D healing, 3.00 b GPU)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G -t 08:00:00 -J resfold-cliff-0-10 -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-0-10-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_TIER_INT4_FRAC=0.0,BENCH_TIER_U2_3D_FRAC=0.10,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-0-10-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

**Stage B — Full length-ladder scaling (`4` settings across `2k_30gd` through `32k_9e7z` with `BENCH_STOP_AFTER_OOM=1`):**

Carry forward only the `4` lines needed for memory, speed, and length-ceiling figures alongside the 5 official baselines:

1. `control_bf16` (`16`-bit baseline)
2. `resfold_mxfp8_head_mixed` (`8`-bit trunk reference)
3. `resfold_int4_int4` (pure `4`-bit end-to-end)
4. Stage-A minimum-bit winner (the lowest-bit `#4`–`#7` setting that preserves TM-score, CA lDDT, and local covalent geometry)

## Folder map

| Folder | Purpose | Documentation |
| --- | --- | --- |
| `cluster/` | Hardware table, PCIe card guard, GPU env, and Slurm E2E job script | [cluster/README.md](cluster/README.md) |
| `inputs/` | Target selection, ColabFold MSA queries, cropping, AF3 featurization, mmCIF export | [inputs/README.md](inputs/README.md) |
| `run/` | Multi-length ResFold E2E verifier (`resfold e2e`) and sequence-length memory/speed/accuracy benchmark (`resfold bench`) | [run/README.md](run/README.md) |
| `accuracy/` | Structure and ligand scorers, official baseline runner, numerical comparators, target tables | [accuracy/README.md](accuracy/README.md) |
| `kernels/` | Host-device band copy timing and shared CUDA timing helpers | [kernels/README.md](kernels/README.md) |
| `figures/` | `figures4papers` style rules and plotting scripts | [figures/README.md](figures/README.md) |
| `result-data/` | Audited benchmark result tables (JSON/CSV) backing paper figures | [figures/README.md](figures/README.md) |

## Test

Run shell syntax, accuracy, and E2E driver checks locally, or run CUDA and Triton kernel suites inside an approved Slurm GPU job:

```bash
bash -n benchmarks/cluster/resfold_e2e_job.sh benchmarks/cluster/resfold_benchmark_job.sh benchmarks/cluster/official_baseline_job.sh benchmarks/cluster/setup_official_af3_venv_job.sh benchmarks/cluster/setup_official_boltz2_venv_job.sh benchmarks/cluster/setup_official_bioir_venv_job.sh benchmarks/inputs/prepare_inputs.sh benchmarks/accuracy/score.sh benchmarks/accuracy/run_official_baseline.sh
uv run pytest tests/core/test_resfold_benchmark.py tests/core/test_resfold_e2e_driver.py tests/accuracy/
```
