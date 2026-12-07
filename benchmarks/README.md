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

### Funnelled minimum-bit diffusion sweep

**Why not the full Cartesian grid.** Crossing every trunk and diffusion choice across all `9` lengths (`2k`–`32k`) wastes GPU hours. Official baselines in [result-data/official_baselines_pro6000_9real.json](result-data/official_baselines_pro6000_9real.json) (`official-af3`, `native-boltz2`, `bioir-boltz2`, `native-openfold3`, `bioir-openfold3`) are the `1.00x` headline reference; all `5` OOM at `8k_8vb4` (`8,256` tokens). `control_bf16` serves as the `16`-bit internal offload tier.

- **Trunk options (3).** `BF16` (`16` bits), `mxfp8_i4lo` (`8`-bit GPU plus `4`-bit host), and `int4_i8lo` (`4`-bit GPU plus `8`-bit host).
- **Diffusion options (6).** `BF16` (`16` bits), `int4` (`4.50` bits), `head_mixed` `15%/15%` (`3.225` bits), `head_mixed` `5%/10%` (`3.075` bits), `head_mixed` `0%/10%` (`3.00` bits plus `10%` 3D tiles), and `u2_only` `0%/0%` (`3.00` bits, `0` PCIe), plus optional `u2_pruned` (`3.00` bits plus top `35%` tiles).
- **Main metrics (4).** Peak VRAM (`max_memory_allocated` primary, `max_memory_reserved` secondary), PCIe traffic (`H2D`/`D2H` GiB and exposed wait share), wall time (paired ratio against `1.00x` official baselines), and max length (`[largest fit, smallest GPU OOM)`).
- **Funnelled layout.** Focus active stability and Stage A runs on **RTX PRO 6000 (Blackwell SM120, `fuse3`)** with `BENCH_BACKEND=cute` and split `fold` (`fuse3`, guarded by `BENCH_MIN_FREE_RAM_GIB`) plus `0`-GPU `score` (`fuse1`, `bioir-0.2.2` with `ccp4_monlib`). Complete `Stage A1` (`2k_30gd`, `4k_10fd`) and `Stage A2` (`8k_8vb4`) first on one frozen SM120 foundation commit before building new SM120 improvements, and defer `Stage B` (`12k`–`32k`) until after Stage A and those improvements land.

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

Submit settings `#1`, `#2`, `#3`, `#4`, `#5`, and `#8` together, and run `#6` and `#7` under separate `BENCH_OUT_DIR` paths with [cluster/resfold_benchmark_job.sh](cluster/resfold_benchmark_job.sh) so `--resume` keeps each tier fraction distinct. Split `BENCH_STAGE=fold` (`fuse3`, `PRO6000:1`, `BENCH_MIN_FREE_RAM_GIB=48` for `af3`/`boltz2` or `80` for `openfold3`) from `BENCH_STAGE=score` (`fuse1`, `0` GPU, `bioir-0.2.2`, `ccp4_monlib`, chained via `--dependency=afterok:FOLD_JOB_ID`).

```bash
# Stage A1 fold batch 1 (settings #1-#5 and #8 on 2k_30gd and 4k_10fd, SM120 CuTe)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_mxfp8_int4,resfold_int4_int4,resfold_int4_head_mixed,resfold_int4_u2_only sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G --open-mode=append -t 03:00:00 -J rf-sa1-af3-fold -o /mnt/fuse4_data/tae/measure/logs/rf-sa1-af3-fold-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,BENCH_STAGE=fold,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_SEEDS=1,BENCH_PLOT=0,BENCH_MIN_FREE_RAM_GIB=48,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-a-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A1 0-GPU score step on fuse1 (replace FOLD_JOB_ID with the returned Slurm ID)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_mxfp8_int4,resfold_int4_int4,resfold_int4_head_mixed,resfold_int4_u2_only sbatch -p Star --nodelist=fuse1 --cpus-per-task=16 --mem=64G --dependency=afterok:FOLD_JOB_ID -t 00:45:00 -J rf-sa1-af3-score -o /mnt/fuse4_data/tae/measure/logs/rf-sa1-af3-score-%j.log --export=ALL,BENCH_STAGE=score,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_SEEDS=1,BENCH_PLOT=0,PY=/mnt/fuse4_data/tae/venvs/bench_v2/bioir-0.2.2/bin/python,BENCH_MONLIB=/mnt/fuse4_data/tae/data/ccp4_monlib,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-a-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'

# Stage A1 optional tighter diffusion fractions (#6 5%/10% or #7 0%/10%) under separate BENCH_OUT_DIR
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd BENCH_ARMS=resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=160G --open-mode=append -t 03:00:00 -J rf-cliff-5-10 -o /mnt/fuse4_data/tae/measure/logs/rf-cliff-5-10-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,BENCH_STAGE=fold,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_SEEDS=1,BENCH_PLOT=0,BENCH_MIN_FREE_RAM_GIB=48,BENCH_TIER_INT4_FRAC=0.05,BENCH_TIER_U2_3D_FRAC=0.10,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-cliff-5-10-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

**Stage A2 (`8k_8vb4` post-OOM finalist check, `BENCH_BACKEND=cute`).**

Promote surviving Stage A1 finalists (`16`-bit `control_bf16` plus top `8`-bit and `4`-bit candidates passing accuracy and CCP4 geometry gates) to `8k_8vb4` with split `fold` (`fuse3`) and `score` (`fuse1`), locking one winner per bit tier (`16b`, `8b`, `4b`) as the frozen Stage A foundation.

```bash
# Stage A2 fold on 8k_8vb4 (set BENCH_ARMS to surviving finalists on the frozen commit)
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=8k_8vb4 BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=240G --open-mode=append -t 08:00:00 -J rf-sa2-af3-fold -o /mnt/fuse4_data/tae/measure/logs/rf-sa2-af3-fold-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,BENCH_STAGE=fold,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_SEEDS=1,BENCH_PLOT=0,BENCH_MIN_FREE_RAM_GIB=160,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-stagea2-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

**Stage B (`9`-target ladder, `2k_30gd` to `32k_9e7z`, deferred until after Stage A + P3 improvements).**

Run the `3` locked tiers across `2k_30gd` to `32k_9e7z` (`BENCH_STOP_AFTER_OOM=1`) on one pinned commit after P1, Stage A, and P3 improvements close. Reuse `BENCH_OUT_DIR` across lengths so `--resume` keeps prior fitted cells.

```bash
ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_ARMS=control_bf16,resfold_mxfp8_head_mixed,resfold_int4_head_mixed sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=320G --open-mode=append -t 08:00:00 -J rf-stageb-af3 -o /mnt/fuse4_data/tae/measure/logs/rf-stageb-af3-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-any,BENCH_STAGE=fold,BENCH_BACKEND=cute,BENCH_MODELS=af3,BENCH_STOP_AFTER_OOM=1,BENCH_MIN_FREE_RAM_GIB=180,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-stageb-af3 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
```

### Benchmark TODO and consistency checklist

Work in strict phase order: stabilize **P1 (SM120 correctness and parity)** first, freeze one SM120 foundation commit and finish **P2 (Stage A1 + A2)**, build **P3 (new SM120 research improvements)** on that frozen Stage A baseline, and run **P4 (Stage B `12k`–`32k`)** afterward. Keep H100 (`SM90`) work disabled while stabilizing SM120 on `fuse3`.

| Priority | Item | Scope | Status | Next action or dependency |
| --- | --- | --- | --- | --- |
| P1 | SM120 CuTe parity and BF16 offload gate (`fuse3`, `0` H100) | `tests/core/models/af3/{test_fast_trunk,test_model}.py`, `test_residual_pair_stream.py`, `test_packed_bias_tiered.py`, `tests/core/test_resfold_benchmark.py`, `tests/core/models/boltz2` | `[~]` running (`30129`, `3106bb2`) | Wait for `rf-sm120-gate` (`30129`) to pass (`0` failures); builds on Boltz-2 (`30075`), AF3 FP32 (`30076`), and AF3 BF16 diag (`30122`) |
| P1 | Boltz-2 trunk bond-outlier audit | `boltz2` `resfold_mxfp8_*` vs `control_bf16` on `2k_30gd` | `[x]` resolved (`29971`) | Native and BioIR Boltz-2 baselines verified under matching CCP4 monlib checks |
| P1 | Multi-seed (`n=5`) accuracy gates and `8`-complex AF3 validation | `af3`, `boltz2`, `openfold3` on `2k_30gd`, `4k_10fd`, and `tier3_8xval` | `[x]` passed (`30055`, `30065`, `30072`/`30073`, `30043`/`30074`) | Optional paired `control_bf16` vs `resfold_mxfp8` geometry check on `7VF5` queued after `30129` |
| P1 | Foundation hardening: nucleic mmCIF export and host RAM guard | `benchmarks/run/resfold_benchmark.py`, `benchmarks/cluster/resfold_benchmark_job.sh`, tests | `[x]` landed (`2930b7b`) | Emits `RNA`/`DNA` `ATOM` records and checks `MemAvailable >= BENCH_MIN_FREE_RAM_GIB` before `fold` |
| P1 | Official baseline `result-data` backfill (`native-openfold3-2k`) | [result-data/official_baselines_pro6000_9real.json](result-data/official_baselines_pro6000_9real.json) | `[ ]` todo (`0` GPU CPU rerun) | Rerun `0`-GPU scoring after occupancy fix `5c2a4c0` and backfill `result-data` table |
| P2 | Stage A1 cliff sweep (`2k_30gd`, `4k_10fd`, `BENCH_BACKEND=cute`) | `boltz2` (`4` arms), `af3` (`6` arms + optional `#6`/`#7`), `openfold3` (`6` arms, `BENCH_MIN_FREE_RAM_GIB=80`) | `[ ]` next after `30129` | Split `fold` (`fuse3`) and `0`-GPU `score` (`fuse1`, `bioir-0.2.2`, `ccp4_monlib`); launch only after `30129` passes |
| P2 | Stage A2 finalist lock (`8k_8vb4`, `BENCH_BACKEND=cute`) | Surviving `16b`, `8b`, and `4b` finalists across `af3`, `boltz2`, `openfold3` | `[ ]` after Stage A1 | Promote Stage A1 survivors to `8k_8vb4`, lock one winner per tier, and freeze Stage A foundation |
| P3 | New SM120 research improvements | CuTe kernels, compression/caching, and offload schedule on frozen Stage A | `[ ]` after Stage A2 | Implement and compare improvements strictly against the frozen Stage A baseline |
| P4 | Stage B `9`-target scaling ladder (`2k_30gd`–`32k_9e7z`) | `af3`, `boltz2`, `openfold3` across `16b`/`8b`/`4b` tiers (`BENCH_STOP_AFTER_OOM=1`) | `[ ]` deferred | Run full `2k`–`32k` ceiling sweep on `fuse3` after Stage A and P3 improvements land, checking `FreeMem` for `12k+` |

## Test

Run shell syntax, benchmark driver, and accuracy checks locally, or run CUDA and Triton suites inside an approved Slurm GPU job.

```bash
bash -n benchmarks/cluster/resfold_e2e_job.sh benchmarks/cluster/resfold_benchmark_job.sh benchmarks/cluster/resfold_comm_bench_job.sh benchmarks/cluster/official_baseline_job.sh benchmarks/cluster/setup_official_af3_venv_job.sh benchmarks/cluster/setup_official_boltz2_venv_job.sh benchmarks/cluster/setup_official_bioir_venv_job.sh benchmarks/inputs/prepare_inputs.sh benchmarks/accuracy/score.sh benchmarks/accuracy/run_official_baseline.sh
uv run pytest tests/core/test_resfold_benchmark.py tests/core/test_resfold_e2e_driver.py tests/accuracy/
```
