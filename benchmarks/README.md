# Benchmarks

Measure one configuration, search the longest input that fits, compare configurations, then collect the records.
Every measurement needs a CUDA GPU. Run commands from the repository root.

There are two ways to run a measurement. [Run it directly](#run-one-configuration) on a machine with a GPU, or
[submit it with `sbatch`](#run-on-slurm) on a cluster. Both use the same options.

## Set up once

Build the environment and get the weights as the [root README](../README.md#install) says. Then name the weights file:

```bash
export STREAMFOLD_AF3_WEIGHTS=/absolute/path/to/af3.bin.zst
```

Inside a Slurm job, `benchmarks/cluster/gpu_env.sh` sets this variable. The [cluster README](cluster/README.md#where-things-live) lists where the weights, the environments, the data and the test inputs sit.

### Prepare your own complexes

Put the AF3 JSON input of each complex, with its MSAs, in one folder, such as `fold_inputs/8AQL.json`.
The folder must exist before you run the command. Otherwise `prepare_inputs.sh` stops with `No such file or directory`.
The [root README](../README.md#preprocess-data) covers input creation and MSA searches. Then prepare the inputs in a CPU job, not on a login node:

```bash
AF3_PY=benchmarks-models/alphafold3/.venv/bin/python \
  bash benchmarks/prepare_inputs.sh --fold-inputs fold_inputs --complexes 8AQL --out prepared
```

Use `--dry-run` first. Each prepared folder holds `af3_batch.pkl.zst`, `boltz2_input/` and `manifest.json`.
Share the same prepared batch and chemical component file between compared programs.

A length search needs crops of one source complex. Add `--crop-source 8ADL --crops 1024:16384:128` to cut 8ADL from
1024 to 16384 tokens in steps of 128. Add `--boltz2-crops 1024:12288:128` for the Boltz-2 port.
On a cluster, run this step in a CPU job.

Crops are measurement inputs, not biological assemblies. The source must contain protein chains with inline MSAs,
no bonds and no user CCD. Chains keep input order. Whole chains fit first, then one chain is cut to reach the exact
token count. `crop_input.py` writes the manifest with token counts and checksums. It refuses mismatched AF3 and
Boltz-2 token counts.

To extend an existing synthetic ladder in a CPU job on fuse:

```bash
W=/home/tae/boltz-cp; P=/mnt/fuse4_data/tae/measure
BOLTZ_CP_REPO=$W PREP_OLD=/mnt/fuse4_data/tae/inputs/synthetic/ladder-20261002 \
  PREP_OUT=$P/synthetic bash $W/benchmarks/prepare_synthetic_inputs.sh \
  --node fuse2 --first 12416 --last 14848 --step 128
```

Keep the CPU model and chemical component file identical to the original ladder. Inspect with `PREP_DRY_RUN=1`.

## Run one configuration

On a machine with a GPU, from the repository root:

```bash
uv run streamfold run --model af3 --mode recompute --offload pair:trunk+diffusion+confidence \
  --input prepared/8AQL --samples 1 --passes 1 --steps 20 --out runs/test
```

This quick run uses 1 sample, 1 trunk pass and 20 steps. The command defaults to 5 samples, 4 trunk passes and 200 steps.
DeepMind's setting is 11 trunk passes. The run writes `record.json` and `run.log` to `--out`. Choose a new folder for
each run. Add `--dry-run` to print the driver command and run nothing.

| Option | Use |
|---|---|
| `--model af3` or `boltz2` | Pick the model |
| `--mode store` or `recompute` | Keep the pair logits, or rebuild them in each denoiser call |
| `--offload LIST` | Keep tensors in host memory. The default `none` keeps every tensor on the GPU |
| `--samples N --passes N --steps N` | Set the prediction workload |
| `--crop N` | Use the prepared crop of N tokens in the `--input` folder |
| `--warmup 1 --repeats N` | Separate the cold forward from repeated warm forwards |
| `--allocator expandable` | Use expandable segments, the default. `default` selects PyTorch's allocator |
| `--weights PATH` | Select a checkpoint instead of the weights environment variable |
| `--save-outputs` | Save prediction arrays for comparison |
| `--same-bits-as RUN` | Compare against a saved run on the same card |
| `--memory-history` | Capture an AF3 allocator trace separately from timing runs |

Use `uv run streamfold run --help` for every option.

## Run on Slurm

Each cluster keeps the merged code at `/home/tae/boltz-cp`. The [cluster README](cluster/README.md) lists the nodes and cards.
Jobs need explicit owner approval. Submit them on the cluster login node.
Keep at most 10 running or pending jobs on each cluster. A requeued job counts.
Run computation in Slurm jobs, never on a login node. Keep data, logs and caches off `/home` on fuse.

`benchmarks/run_job.sh` runs `streamfold run` inside a job. It takes the same options as `streamfold run`.
It first sources `benchmarks/cluster/gpu_env.sh`, which runs the card guard and sets the Python, the weights and the caches.
The guard and `node_cards.py` read the [card table](cluster/README.md#runtime-table) through `SF_NODE` and `SF_CARD`.
Slurm runs a spooled script, so set `SF_REPO` to the repository that holds the code. On the clusters it is `/home/tae/boltz-cp`.

### Where the code runs

Each cluster keeps the repository and its environments at `/home/tae/boltz-cp`. Jobs run the code that this folder holds.
Pull the branch that you want to run there with SSH agent forwarding. Create no worktree and no per-run checkout.
The README of each program in [`programs/`](programs/) installs that program's environment.
In the commands below, `W` is `/home/tae/boltz-cp`.

### Fetch submodules on fuse

HTTPS to github.com times out on fuse and ja. Inside `ssh -A`, use a command-local SSH rewrite:

```bash
GIT_CONFIG_COUNT=1 GIT_CONFIG_KEY_0=url.git@github.com:.insteadOf GIT_CONFIG_VALUE_0=https://github.com/ \
  git -C "$W" submodule update --init benchmarks-models/megafold
git -C "$W" submodule status benchmarks-models/megafold        # a commit with no leading -
```

Never export the rewrite, and never change the stored URL (`tools/megafold_reference/preflight.py:37-38`).

### Run a quick test

A quick test on fuse1's H100 card of record, with 1 sample, 1 trunk pass and 20 steps:

```bash
W=/home/tae/boltz-cp; R=/mnt/fuse4_data/tae/runs; mkdir -p $R/logs
sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --mem=96G --open-mode=append \
  --export=ALL,SF_NODE=fuse1,SF_CARD=h100,SF_REPO=$W --cpus-per-task=8 --time=00:30:00 \
  --output=$R/logs/test-%j.log $W/benchmarks/run_job.sh --model af3 --mode recompute \
  --offload pair:trunk+diffusion+confidence --samples 1 --passes 1 --steps 20 \
  --input /mnt/fuse4_data/tae/inputs/synthetic/ladder-20261002/query_only_official_n1024_c0f97eda2f1f.pkl.zst \
  --out $R/output/test
```

Read `$R/logs/test-<jobid>.log` first. It shows the guard line, then `record <path>/record.json: fit` when the run ends.
The run folder holds `record.json`, `status.json` and `run.log`, which lists the time and peak memory of each phase.
Choose a new `--out` folder for each run.

For fuse1's RTX 4090, use `--gres=gpu:4090:1` and `SF_CARD=rtx4090` in the same line.
A quick run of that line ended with status `fit`.
If the log says `is not on an allowed bus`, see [Pin the H100 card of record](#pin-the-h100-card-of-record).

### Submit a configuration

Print the start of the `sbatch` line for one card on your local clone. The login nodes run no Python:

```bash
python3 benchmarks/cluster/node_cards.py head --node fuse1 --card h100 --mem 96G
python3 benchmarks/cluster/node_cards.py row --node fuse2 --card h100
```

`head` prints the start of the `sbatch` line. `row` prints the columns of one card row.

Then submit on the cluster login node. `W` is the repository, `P` holds prepared inputs and profiles, and `R` holds run outputs and logs:

```bash
W=/home/tae/boltz-cp
P=/mnt/fuse4_data/tae/measure; R=/mnt/fuse4_data/tae/runs
mkdir -p $R/logs
sbatch -p Star --nodelist=fuse1 --gres=gpu:H100:1 --mem=96G --open-mode=append \
  --export=ALL,SF_NODE=fuse1,SF_CARD=h100,SF_REPO=$W \
  --cpus-per-task=8 --time=02:00:00 --output=$R/logs/one-%j.log \
  $W/benchmarks/run_job.sh --model af3 --mode recompute --offload pair:trunk+diffusion+confidence \
  --input $P/prepared/8AQL --out $R/output/one
```

- The first line is the printed prefix. It names the partition, node, GPU type and the card guard variables.
- `SF_REPO=$W` joins the same `--export`. A second `--export` replaces the first.
- Everything after `run_job.sh` is `streamfold run` options. Use absolute paths, as the job starts in `$W`.
- Ask for a tight `--time`. A time limit does not bound a memory ceiling.
- `--input` takes a prepared folder or one batch file. Without a prepared folder, pass a batch file from the [test inputs on fuse](cluster/README.md#test-inputs-on-fuse).
- On a wrong card the guard puts the job back in the queue with the same job ID. After `guard_tries` tries it exits 69.
  The [guard contract](cluster/README.md#reader-and-guard-contract) lists every exit code.

Watch the job with `squeue -u $USER`, then read `$R/logs/one-<jobid>.log`.

### Pin the H100 card of record

Time runs take fuse1's H100 at bus `27:00.0`, which links at PCIe generation 5.
The row `fuse1 h100` of the [card table](cluster/README.md#runtime-table) names it.
Without the table, submit with `--nodelist=fuse1 --open-mode=append --export=ALL,SF_REQUIRE_PCI_BUS=27:00.0`. Keep
`--open-mode=append`, as fuse empties the log of a requeued job. Fix the output folder at submission, so that every
try writes to one folder. A requeued job counts toward the 10 jobs. Ask the owner to cancel a job that waits with
`afterok` on a job that exited 69.

Another user's job can hold the card of record. Slurm then gives the other H100, the guard requeues the job, and the
next try starts 10 minutes or more later. Before you submit, run `squeue -a -w fuse1 -o "%i %u %T %b"`, then
`scontrol show job -d JOBID` for any job that holds an H100, to see which card it has.

### Monitor jobs and links

A job can source the monitor without starting duplicate samplers in a nested process:

```bash
. "$W/benchmarks/cluster/job_monitor.sh"
sf_monitor_start "$RUN/monitor"
trap 'sf_monitor_stop' EXIT
from=$(sf_monitor_mark)
# Run the measured command here, then capture the final sample index.
to=$(sf_monitor_mark)
sf_monitor_link_check "$from" "$to" "$SF_CARD_BUS"
```

The monitor writes GPU identity, GPU samples and node-load records with the job ID.
`SF_MONITOR_GPU_S` and `SF_MONITOR_NODE_S` default to 10 and 60 seconds.
`SF_EXPECT_LINK=GEN:WIDTH` overrides the expected busy PCIe link.
Only P0/P1/P2 samples at 50% utilization or more count. Two consecutive low-link busy samples fail the check;
no busy sample returns 3. Do not treat that result as a passing timing record.

Run the node-load sampler inside an approved Slurm CPU job, not on a login node. Choose an explicit new output location:

```bash
benchmarks/cluster/node_load.sh OUTPUT.txt octave 120
```

`cuda_tool.sh nsys|ncu` prints the profiler from `SF_SPACK_CUDA` without loading it.
`CUDA_TOOL_SPACK_SETUP` selects a non-default spack setup when needed.
Run `pcie_probe.py OUTPUT.csv` only inside an approved GPU job; whole-node audits follow the [hardware notes](cluster/README.md#hardware-and-card-settings).

## Search a length ceiling

Run this from the local repository to print a submission line for fuse2's H100:

```bash
benchmarks/length_search.sh --from 9984 --node fuse2 --card h100 --mem 200G --time 08:00:00 --checkout $W \
  --out $R/output/search -- streamfold run --model af3 --mode recompute \
  --offload pair:trunk+diffusion+confidence --input $P/prepared/8ADL
```

Submit the printed line on the cluster login node. Use `--dry-run` to inspect the probes.
Report the ceiling as `[largest fit, smallest GPU OOM)`. A time limit does not bound a ceiling.

## Measure a comparison

Print a job line for the H100 timing card on fuse1:

```bash
benchmarks/measure_all.sh --models af3,boltz2 --modes store,recompute --offload none \
  --offload pair:diffusion+confidence --offload pair:trunk+diffusion+confidence \
  --inputs 7TSF,8AQL,7SUC,8WET,8ZSH,8FNV --with-reference --node fuse1 --card h100 \
  --mem 200G --time 08:00:00 --checkout $W --out $R/output/all
```

For a single reference run inside a GPU job:

```bash
bash $W/benchmarks/reference/official_af3.sh --input $P/prepared/8AQL --out $R/output/official
```

The reference runners accept the same workload options and `--dry-run`:

```bash
bash $W/benchmarks/reference/native_boltz2.sh --input $P/prepared/8AQL --out $R/output/native-boltz2
bash $W/benchmarks/reference/bioir_kernel.sh --profile nsys --input $P/prepared/8AQL --out $P/profiles/bioir
```

Set `AF3_PY` and `AF3_MODEL_DIR` for official AF3, or `B2_PY` and `B2_WEIGHTS_DIR` for native Boltz-2.
Set `BIOIR_PY` for BioIR. Use official AF3's `--memory docker` or `--memory unified-docker` explicitly.
Native Boltz-2 featurizes the converted input itself. It does not consume the port's prepared batch.

## Collect and compare records

Run on a local copy of the outputs, or in a CPU job on the cluster:

```bash
python3 benchmarks/collect.py runs runs/ --out runs.csv --ceilings ceilings.csv
python3 benchmarks/collect.py ratio runs/A runs/B --metric time --quantity seconds --forward warm
```

Keep peak allocated memory primary and reserved memory secondary. Name the counter, allocator, input and workload.
Compare time only between paired runs from one job on one card. Do not compare PyTorch peaks with XLA pool readings.
The collector excludes profiled runs and rejects incompatible ratios. Inspect `accepted` and `reasons` in the CSV.

## Profile kernels

Run the capture inside a GPU job, then aggregate its report locally or in a CPU job:

```bash
uv run streamfold run --model af3 --mode recompute --input $P/prepared/8AQL \
  --profile nsys --out $P/profiles/af3
python3 benchmarks/aggregate_profile.py $P/profiles/af3 --out profiles.csv
```

For Nsight Compute, use `--profile ncu --kernel-filter REGEX`.
Keep profiler durations separate from unprofiled run times. Counter permissions and unsupported reports fail explicitly.

## Rerun an existing configuration

```bash
uv run streamfold bench --list
uv run streamfold bench --explain n=1024 mode=recompute
uv run streamfold bench n=1024 mode=recompute
```

Outside Slurm, `bench` prints a submission line and submits nothing. It supports memory and length reruns.
The card request and bus guard come from [the cluster README](cluster/README.md).

## Code map

| Folder | Purpose |
|---|---|
| `run/`, `reference/` | Model drivers and measurement records |
| `accuracy/` | [Prediction scoring and bit checks](accuracy/README.md) |
| `cluster/` | [Hardware and card settings](cluster/README.md), with the card guard and job tools |
| `kernels/` | Operation and kernel experiments |
| `programs/` | Pinned installers, each with its own README |
| `targets/` | Target selection and MSA preparation |
| `figures/` | Plotting scripts and shared figure style |
| `fuse/`, `tier2/` | [Shared legacy helpers and specialized runners](fuse/README.md) |
| `records/` | Immutable copies of scripts that ran |
