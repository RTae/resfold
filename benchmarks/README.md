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

### Funnelled minimum-bit diffusion sweep

**Why not the full Cartesian grid.** Crossing every trunk and diffusion choice across all `9` lengths (`2k`–`32k`) wastes GPU hours. Official baselines in [result-data/official_baselines_pro6000_9real.json](result-data/official_baselines_pro6000_9real.json) (`official-af3`, `native-boltz2`, `bioir-boltz2`, `native-openfold3`, `bioir-openfold3`) are the `1.00x` headline reference; all `5` OOM at `8k_8vb4` (`8,256` tokens). `control_bf16` serves as the `16`-bit internal offload tier.

- **Trunk options (3).** `BF16` (`16` bits), `mxfp8_i4lo` (`8`-bit GPU plus `4`-bit host), and `int4_i8lo` (`4`-bit GPU plus `8`-bit host).
- **Diffusion options (6).** `BF16` (`16` bits), `int4` (`4.50` bits), `head_mixed` `15%/15%` (`3.225` bits), `head_mixed` `5%/10%` (`3.075` bits), `head_mixed` `0%/10%` (`3.00` bits plus `10%` 3D tiles), and `u2_only` `0%/0%` (`3.00` bits, `0` PCIe), plus optional `u2_pruned` (`3.00` bits plus top `35%` tiles).
- **Main metrics (4).** Peak VRAM (`max_memory_allocated` primary, `max_memory_reserved` secondary), PCIe traffic (`H2D`/`D2H` GiB and exposed wait share), wall time (paired ratio against `1.00x` official baselines), and max length (`[largest fit, smallest GPU OOM)`).
- **Funnelled layout.** Screen candidate configs on `2k_30gd` and `4k_10fd` (`Stage A1`, `BENCH_BACKEND=cute`, `5`-sample and 4-tool geometry scoring), promote surviving finalists to `8k_8vb4` (`Stage A2`) to lock one winner per bit tier (`16`-bit, `8`-bit, `4`-bit), then sweep those `3` locked tiers across the `9`-target ladder (`2k_30gd` to `32k_9e7z`) in `Stage B` on one pinned final commit after P1 closes.

**Stage A1 (fast `2k_30gd` and `4k_10fd` filter, `8` settings, `BENCH_BACKEND=cute`).**

| # | Setting | Trunk (`GPU + Host`) | Diffusion GPU bits | Diffusion host 3D | What it proves |
| ---: | --- | --- | --- | --- | --- |
| 1 | `control_bf16` | `16b BF16` (`af3`, `boltz2`, `openfold3`) | `16.00 b` | none | `16`-bit internal offload tier |
| 2 | `resfold_mxfp8_head_mixed` | `8b MXFP8 + 4b` | `3.225 b` (`15%/15%`) | `15%` heads | Primary `8`-bit trunk line |
| 3 | `resfold_mxfp8_int4` | `8b MXFP8 + 4b` | `4.50 b` (`100%` INT4) | `0%` (`0` PCIe) | Isolates `8`-bit and `4`-bit trunks under identical diffusion |
| 4 | `resfold_int4_int4` | `4b INT4 + 8b` | `4.50 b` (`100%` INT4) | `0%` (`0` PCIe) | Pure `4`-bit end-to-end |
| 5 | `resfold_int4_head_mixed` (`15%/15%`) | `4b INT4 + 8b` | `3.225 b` | `15%` heads | `4`-bit trunk plus default mixed diffusion |
| 6 | `resfold_int4_head_mixed` (`5%/10%`) | `4b INT4 + 8b` | `3.075 b` | `10%` heads | Tighter mixed diffusion |
| 7 | `resfold_int4_head_mixed` (`0%/10%`) | `4b INT4 + 8b` | `3.00 b` (`0%` INT4) | `10%` heads | Pure `2`-bit GPU base plus minimal 3D healing |
| 8 | `resfold_int4_u2_only` (`0%/0%`) | `4b INT4 + 8b` | `3.00 b` (`0%` INT4) | `0%` (`0` PCIe) | Pure `2`-bit cliff control (tests whether 3D healing is necessary) |

Submit settings `#1`, `#2`, `#3`, `#4`, `#5`, and `#8` together, and run `#6` and `#7` under separate `BENCH_OUT_DIR` paths with [cluster/resfold_benchmark_job.sh](cluster/resfold_benchmark_job.sh) so `--resume` keeps each tier fraction distinct.

```bash
# Stage A batch 1 (settings #1-#5 and #8 on 2k_30gd and 4k_10fd, CuTe backend)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_mxfp8_int4,resfold_int4_int4,resfold_int4_head_mixed,resfold_int4_u2_only sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-cliff-a -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-a-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-a-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A setting #6 (4-bit trunk + 5%/10% mixed diffusion, 3.075 b GPU)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-cliff-5-10 -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-5-10-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_TIER_INT4_FRAC=0.05,BENCH_TIER_U2_3D_FRAC=0.10,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-5-10-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A setting #7 (4-bit trunk + 0%/10% pure 2-bit GPU base + 10% 3D healing, 3.00 b GPU)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-cliff-0-10 -o /mnt/fuse4_data/tae/measure/logs/resfold-cliff-0-10-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_TIER_INT4_FRAC=0.0,BENCH_TIER_U2_3D_FRAC=0.10,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-0-10-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

**Stage A2 (`8k_8vb4` post-OOM finalist check, `BENCH_BACKEND=cute`).**

Promote surviving Stage-A1 finalists (`16`-bit `control_bf16` plus top `8`-bit and `4`-bit candidates that pass `2k`/`4k` accuracy and CCP4 geometry gates) to `8k_8vb4` with 4-tool scoring, and lock one winner per bit tier (`16b`, `8b`, `4b`).

```bash
# Stage A2 finalists on 8k_8vb4 (adjust BENCH_ARMS to surviving finalists on the frozen commit)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=8k_8vb4 BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-stagea2-af3 -o /mnt/fuse4_data/tae/measure/logs/resfold-stagea2-af3-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-stageb-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

**Stage B (3-tier `16b`, `8b`, and `4b` `9`-target ladder, `2k_30gd` to `32k_9e7z`, `BENCH_BACKEND=cute`, `BENCH_STOP_AFTER_OOM=1`).**

Carry the `3` locked tier winners (`16`-bit `control_bf16`, `8`-bit winning `mxfp8_i4lo` arm, `4`-bit winning `int4_i8lo` arm) across `2k_30gd` to `32k_9e7z` on one pinned final commit after P1 closes. Use the same `BENCH_OUT_DIR` as `Stage A1` and `Stage A2` on that frozen commit so `--resume` reuses verified `2k`, `4k`, and `8k` cells and reports peak VRAM, PCIe traffic, wall time, and max length (`[largest fit, smallest GPU OOM)`).

```bash
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J resfold-stageb-af3 -o /mnt/fuse4_data/tae/measure/logs/resfold-stageb-af3-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_STOP_AFTER_OOM=1,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-stageb-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

Set `BENCH_TIER_INT4_FRAC` and `BENCH_TIER_U2_3D_FRAC` above if the Stage-A1/A2 winner uses tighter fractions (`#6` or `#7`), or swap `resfold_int4_head_mixed` for `resfold_int4_u2_only` if `#8` wins.

### Benchmark TODO and consistency checklist

Work strictly in priority order: close all **P1 (correctness and accuracy)** items and freeze one clean commit before running **P2 (final benchmarks)** or **P3 (further improvements)**.

| Priority | Item | Scope | Status | Inconsistency or dependency to resolve |
| --- | --- | --- | --- | --- |
| P1 | Cross-GPU RNG invariance and SM120 parity check | `src/models/boltz2/diffusion.py`, `src/models/openfold3/trunk.py`, `run/resfold_benchmark.py`, `run/resfold_e2e.py` | `[~]` local CPU-tested | CPU-seeded RNG implemented and tested on CPU (`test_resfold_benchmark.py`); pending commit/push and one paired `cute` vs `triton` check on `fuse3` (`af3` `2k_30gd`) to rule out any SM120 trunk discrepancy |
| P1 | Boltz-2 trunk bond-outlier audit | `boltz2` `resfold_mxfp8_*` vs `control_bf16` on `2k_30gd` (`8046f72`, `29785`/`29911`) | `[ ]` todo | All three `mxfp8_i4lo` diffusion arms (`int4`, `u2_pruned`, `head_mixed`) carry elevated CCP4 monlib bond outliers relative to `control_bf16`; isolate trunk `mxfp8_i4lo` vs diffusion contribution before freezing the final commit |
| P1 | Official baseline 4-tool and 5-sample scoring | `2k_30gd`, `4k_10fd` across all `5` official baselines (`0` GPU-h CPU) | `[~]` running | [result-data/official_baselines_pro6000_9real.json](result-data/official_baselines_pro6000_9real.json) has `geometry_status=not_requested` and top-1 only; `rf-official-score` (`29971`) is running on `fuse3` via [cluster/crosscheck_third_party_job.sh](cluster/crosscheck_third_party_job.sh) for all `8` fit `2k`/`4k` baseline cells |
| P1 | OpenFold3 control precision alignment | `src/models/openfold3/trunk.py`, `run/resfold_benchmark.py:1275`, `run/resfold_e2e.py` | `[~]` local CPU-tested | Host-memory `control_bf16` updated from `float32` to `bfloat16` and verified on CPU (`test_openfold3_bf16_host_trunk_control_matches_gpu_bf16_on_cpu`); pending commit/push and GPU confirmation |
| P1 | Post-fix `LocalBandResidual` and SM90 4-tool accuracy (`2k`, `4k`) | `af3`, `boltz2`, `openfold3` on `2k_30gd`, `4k_10fd` (`8046f72`/`b506a2f`, CuTe) | `[~]` running | `af3` `2k`/`4k` (`29785`/`29911`, `29813`/`29842`, `29843`/`29844`) and `boltz2` `2k` (`29785`/`29911`) done; `boltz2`+`openfold3` `2k`/`4k` (`29913`→`29917`) and `af3` Stage-A1 cliff `#3,#4,#5,#8` (`29914`→`29918`) active; add multi-seed (`seed=1,2,3`) checks after CPU-RNG commit |
| P1 | Stage-A1 tighter diffusion fractions (`#6`, `#7`) and `boltz2`/`openfold3` cliff survivors | `2k_30gd`, `4k_10fd` (`BENCH_BACKEND=cute`, 4-tool scoring) | `[ ]` todo | Wait for `29913`–`29918` and P1 fixes; run `#6` (`5%/10%`) and `#7` (`0%/10%`) only if `#5`/`#8` leave the minimum-bit cliff open |
| P2 | Exploratory `8k`–`16k` scaling check (`b506a2f`) | `af3` `resfold_mxfp8_head_mixed` on `8k_8vb4`, `12k_9r9h`, `16k_8wht` (`29919`, `fuse3`) | `[~]` running | Tracks active-tile scaling and peak VRAM past the `8k` official OOM wall; non-final until re-run on the frozen commit |
| P2 | Stage A2 (`8k` finalists) and Stage B (`16b`/`8b`/`4b` `9`-target ladder) | `af3`, `boltz2`, `openfold3` across `2k_30gd` to `32k_9e7z` (`BENCH_BACKEND=cute`) | `[ ]` after P1 freeze | Freeze one final commit after P1 closes; screen Stage-A1 survivors at `8k_8vb4` (`Stage A2`) to lock one winner per bit tier (`16b`, `8b`, `4b`), then sweep `2k`–`32k` (`Stage B`) measuring peak VRAM, PCIe traffic, wall time, and max length |
| P3 | Further kernel and offload improvements | Triton/CuTe kernels and runtime after P1+P2 baseline freeze | `[ ]` after P2 | Hold new optimizations until P1 correctness and P2 reproducible baselines are locked |

## Test

Run shell syntax, benchmark driver, and accuracy checks locally, or run CUDA and Triton suites inside an approved Slurm GPU job.

```bash
bash -n benchmarks/cluster/resfold_e2e_job.sh benchmarks/cluster/resfold_benchmark_job.sh benchmarks/cluster/resfold_comm_bench_job.sh benchmarks/cluster/official_baseline_job.sh benchmarks/cluster/setup_official_af3_venv_job.sh benchmarks/cluster/setup_official_boltz2_venv_job.sh benchmarks/cluster/setup_official_bioir_venv_job.sh benchmarks/inputs/prepare_inputs.sh benchmarks/accuracy/score.sh benchmarks/accuracy/run_official_baseline.sh
uv run pytest tests/core/test_resfold_benchmark.py tests/core/test_resfold_e2e_driver.py tests/accuracy/
```
