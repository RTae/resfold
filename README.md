# ResFold

Physics- and geometry-guided 2D pair memory, CPU-GPU split-precision residual quantization, and native kernels for the AlphaFold 3 family (`af3`, `boltz2`, `openfold3`). Branched from the frozen `streamfold` baseline at `/Users/rtae/workspace/thu/lab/streamfold`.

Workflow: (1) install ResFold, (2) prepare the shared 9-target protein input folder used by both ResFold and all official baselines, (3) run normal single-input folding (`resfold run` and `resfold viz`), (4) run ResFold benchmarks (`resfold e2e` and `resfold bench`), and (5) optionally reproduce the 5-model official baseline sweep (`af3`, `boltz2`, `openfold3`, `bioir_boltz2`, `bioir_openfold3`). See [benchmarks/README.md](benchmarks/README.md), [benchmarks/cluster/README.md](benchmarks/cluster/README.md), and [docs/run_and_viz.md](docs/run_and_viz.md). Cite the [AF3 paper](https://doi.org/10.1038/s41586-024-07487-w) when publishing work that uses AF3 weights or outputs; `boltz2` (MIT) and `openfold3` (Apache 2.0) provide open-weight targets.

## Repository layout

| path | holds |
| --- | --- |
| `src/kernels/` | Hopper SM90 CUTLASS CuTe FP16-accumulator triangle attention, residual-pair and packed-bias Triton kernels with `cute` dispatch hooks, FlashAttention, TriMul, and PyTorch references |
| `src/ops/` | Model-independent banded operations taking typed weights |
| `src/runtime/` | `ResFoldConfig`, `BandStream`, `ResidualPairStream`, `PackedLogitSession`, CUDA graphs, and isolated `src/runtime/legacy/` offload planners |
| `src/stacks/` | Shared Pairformer and MSA trunk blocks composed from `ops/` and `runtime/` |
| `src/models/` | Config, weight binding, and `resfold_fold` entrypoints for `af3`, `boltz2`, and `openfold3` |
| `benchmarks/` | Single-input runner (`resfold run`), multi-length verifier (`resfold e2e`), memory/speed/accuracy benchmark (`resfold bench`), official baseline scripts, cluster wrappers, and visualizer (`resfold viz`) |
| `docs/` | End-user guides including [docs/run_and_viz.md](docs/run_and_viz.md) |
| `tools/` | `parity/` writers, `port_accuracy/`, and `official_baseline/` adapters and scorer |
| `tests/` | `tests/core/` mirroring `src/`, `tests/ports/models/openfold3/`, and `tests/accuracy/` |
| `autoresearch/` | Local scratchpads and raw JSON experiment outputs |

## Install

Install ResFold and verify the local environment and GPU driver (omit `--extra cuda` on macOS):

```bash
uv sync --locked --extra dev --extra cuda --extra official
uv run resfold doctor
```

Checkpoint paths (`STREAMFOLD_AF3_WEIGHTS`, `STREAMFOLD_BOLTZ2_WEIGHTS`, `STREAMFOLD_OF3_WEIGHTS`) are exported automatically inside `fuse` Slurm jobs by [benchmarks/cluster/gpu_env.sh](benchmarks/cluster/gpu_env.sh); see [benchmarks/README.md](benchmarks/README.md#install) for manual exports.

## How to run

### Preprocess data

ResFold (`resfold run`, `resfold bench`) and all 5 official baselines (`af3`, `boltz2`, `openfold3`, `bioir_boltz2`, `bioir_openfold3`) read the same shared input folder `/home/tae/protein-sequence-input-data`, holding 9 whole-PDB assemblies (`2k:30GD,4k:10FD,8k:8VB4,12k:9R9H,16k:8WHT,20k:31LI,24k:9K09,28k:9CBA,32k:9E7Z` in [prep_real_inputs_job.sh](benchmarks/cluster/prep_real_inputs_job.sh#L17-L19)) with ColabFold MSAs, AF3/OpenFold3/Boltz-2 inputs, experimental reference mmCIFs, and `manifest.json`.

1. Preview the shared 9-assembly preparation locally without fetching or writing files:

   ```bash
   bash benchmarks/inputs/prepare_inputs.sh --pdb-list 2k:30GD,4k:10FD,8k:8VB4,12k:9R9H,16k:8WHT,20k:31LI,24k:9K09,28k:9CBA,32k:9E7Z --models af3,openfold3,boltz2 --layout flat --out /home/tae/protein-sequence-input-data --dry-run
   ```

2. Run CPU-only preparation on `fuse` via Slurm after owner approval to populate `/home/tae/protein-sequence-input-data`:

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --cpus-per-task=16 --mem=180G -t 08:00:00 -J prep-real-inputs -o /home/tae/protein-sequence-input-data/logs/prep-real-inputs-%j.log /home/tae/resfold/benchmarks/cluster/prep_real_inputs_job.sh'
   ```

3. Prepare a single PDB or FASTA target on CPU (`--prep-only`), or see [benchmarks/inputs/README.md](benchmarks/inputs/README.md) for custom token crops:

   ```bash
   uv run resfold run --pdb-id 30GD --msa-mode colabfold --model af3 --prep-only --out runs/30gd_prep
   ```

### Run

Follow [docs/run_and_viz.md](docs/run_and_viz.md) to fold FASTA, inline sequences, AF3 JSON, PDB IDs, or prepared folders into `top_model.cif`, `viz/fig-fold-overview.png`, `viz/fig-fold-overview.pdf`, and `viz/structure_3d.html`:

1. Run an offline CPU smoke fold with visualization using a deterministic synthetic input:

   ```bash
   MPLCONFIGDIR=/tmp/mpl-cache uv run resfold run --synthetic --tokens 32 --model af3 --arm resfold_mxfp8_head_mixed --band-rows 16 --trimul-band 16 --recycles 0 --steps 2 --samples 1 --device cpu --backend torch --viz --out runs/smoke_run
   ```

2. Regenerate plots and interactive 3D HTML from an existing run folder:

   ```bash
   MPLCONFIGDIR=/tmp/mpl-cache uv run resfold viz --run-dir runs/smoke_run
   ```

3. Fold one real prepared assembly (`2k_30gd`) on `fuse3` RTX PRO 6000 via Slurm after owner approval:

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=180G -t 02:00:00 -J resfold-run -o /mnt/fuse4_data/tae/measure/logs/resfold-run-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,RUN_INPUT=/home/tae/protein-sequence-input-data/2k_30gd,RUN_MODEL=af3,RUN_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-run-2k_30gd /home/tae/resfold/benchmarks/cluster/resfold_run_job.sh'
   ```

## Benchmark

### ResFold benchmarks

See [benchmarks/README.md](benchmarks/README.md) and [benchmarks/run/README.md](benchmarks/run/README.md) for arm definitions, scoring flags, and cluster placement rules.

1. Run a local CPU multi-length functional check across ResFold arms (`resfold e2e`):

   ```bash
   uv run resfold e2e --model af3 --synthetic --tokens 16,24 --arms control_bf16,resfold_mxfp8_u2_pruned,resfold_mxfp8_head_mixed --band-rows 16 --trimul-band 16 --device cpu --backend torch --out runs/smoke_af3.json
   ```

2. Run the multi-length ResFold peak-memory, compute-time, and accuracy sweep (`resfold bench`) on `fuse3` RTX PRO 6000 over `/home/tae/protein-sequence-input-data` (omit `BENCH_CASES` to sweep all 9 assemblies):

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'BENCH_CASES=2k_30gd,4k_10fd,8k_8vb4,12k_9r9h sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=320G -t 08:00:00 -J resfold-bench -o /mnt/fuse4_data/tae/measure/logs/resfold-bench-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BENCH_STAGE=all,BENCH_MODELS=af3,BENCH_OUT_DIR=/mnt/fuse4_data/tae/measure/runs/resfold-bench-af3-pro6000 /home/tae/resfold/benchmarks/cluster/resfold_benchmark_job.sh'
   ```

### Official 5-model baseline (optional)

This step is optional because the 5-model official baseline sweep (`af3`, `boltz2`, `openfold3`, `bioir_boltz2`, `bioir_openfold3`) across the shared 9 assemblies on `fuse3` RTX PRO 6000 is already collected. See [benchmarks/accuracy/README.md](benchmarks/accuracy/README.md) for upstream virtual environments, precision/recycle flags, and measurement rules.

1. Initialize the four pinned upstream submodules under `benchmarks-models/`:

   ```bash
   git submodule update --init benchmarks-models/alphafold3 benchmarks-models/boltz2 benchmarks-models/openfold3 benchmarks-models/bioir
   ```

2. Run the CPU baseline prep stage against `/home/tae/protein-sequence-input-data` to write `targets_resolved.tsv` and converted model inputs under `BASELINE_OUT`:

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --cpus-per-task=8 --mem=64G -t 02:00:00 -J baseline-prep -o /mnt/fuse4_data/tae/logs/baseline-prep-%j.log --export=ALL,BASELINE_STAGE=prep,BASELINE_MODELS=all,BASELINE_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000,BASELINE_PREPARED_DIR=/home/tae/protein-sequence-input-data /home/tae/resfold/benchmarks/cluster/official_baseline_job.sh'
   ```

3. Run the GPU fold stage on `fuse3` RTX PRO 6000 (`SF_CARD=pro6000`, `Star` `MaxTime=08:00:00`) across all 5 models with `--stop-after-oom` to record length ceilings cleanly:

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:2 --cpus-per-task=16 --mem=256G --open-mode=append -t 08:00:00 -J baseline-fold -o /mnt/fuse4_data/tae/logs/baseline-fold-%j.log --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000,BASELINE_STAGE=fold,BASELINE_MODELS=all,BASELINE_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000,BASELINE_PREPARED_DIR=/home/tae/protein-sequence-input-data,BASELINE_STOP_AFTER_OOM=1,BASELINE_ALLOW_PARTIAL=1 /home/tae/resfold/benchmarks/cluster/official_baseline_job.sh'
   ```

4. Run the CPU score stage to compute TM-score, CA lDDT, and RMSD into `summary/baseline_summary.csv`, `summary/baseline_summary.json`, and `official_baselines.md`:

   ```bash
   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse 'sbatch -p Star --nodelist=fuse3 --cpus-per-task=8 --mem=64G -t 01:00:00 -J baseline-score -o /mnt/fuse4_data/tae/logs/baseline-score-%j.log --export=ALL,BASELINE_STAGE=score,BASELINE_MODELS=all,BASELINE_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000,BASELINE_ALLOW_PARTIAL=1,BASELINE_MARKDOWN_OUT=/mnt/fuse4_data/tae/runs/official_baseline_pro6000/official_baselines.md /home/tae/resfold/benchmarks/cluster/official_baseline_job.sh'
   ```

## Test

```bash
uv run pytest
uv run pytest tests/ports/models/openfold3/ tests/accuracy/
uv run ruff check src/ tests/core/ tests/ports/
```
