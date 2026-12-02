# Specialized benchmark helpers

Shared loaders, scientific tools and legacy interfaces live here. Use the [benchmark](../README.md), [cluster](../cluster/README.md) and [native-tool](../../tools/tier2_reference/README.md) guides for their normal workflows.

## Install

Use the root environment and each program's existing [installer](../programs/); AF3 preparation/writing needs its own environment and pinned CCD.
Never regenerate an existing comparison's CCD or share weights, converted checkpoints or derived dumps.

Commands start at the repository root. Use approved CPU Slurm jobs for preparation/readback/collection and GPU jobs for measurements.
CPU-only jobs must not enable the GPU guard. Examples use:

```bash
W=/home/tae/boltz-cp; P=/mnt/fuse4_data/tae; AF3_PY=$W/benchmarks-models/alphafold3/.venv/bin/python
```

## How to run

### Preprocess data

1. Supply 7TSF with real MSAs using the [root guide](../../README.md#preprocess-data), then inline its MSAs/templates:

   ```bash
   JAX_PLATFORMS=cpu $AF3_PY benchmarks/fuse/prep_target.py stage --fold-input msa/7tsf.json --seeds 1 --out run/7tsf/input.json
   ```

2. Featurize once for both programs; repeating this checks existing arrays/digests instead of replacing files:

   ```bash
   JAX_PLATFORMS=cpu $AF3_PY benchmarks/fuse/prep_target.py featurise --fold-input run/7tsf/input.json --out-dir run/7tsf/features
   ```

`prep_target.py --af3-repo` selects the checkout. `featurise --extra-bucket --name --against` checks real entries before saving.
`pad --batch --bucket --name --out-dir` zero-pads arrays, leaving new atom subsets empty; `check --batch --against` compares real entries and `describe --batch` prints metadata.

The existing ladder uses `prep_tier1_inputs_20261002.sh`, `tier1_manifest_20261002.py` and `tier1_sf_readback_20261002.py`
to reuse checked CCD/batches, prove determinism and read both loaders. Supply `$P/inputs/synthetic/ladder-20261002`, `manifest.csv`, `SHA256SUMS`.
Its real complexes are 7SUC, 9RVY and 9LAY at buckets 3072, 4096 and 4608.
`tier1_readback.sh` uses `AF3_PY`, `SF_PY`, `AF3_REPO`, `TIER1_COMPLEXES`; `prep_batches.sh N` makes comparison-profile caches.
Use [prepare_synthetic_inputs.sh](../prepare_synthetic_inputs.sh) for a new ladder extension.

### Run

Fold the staged batch with [fold_target.py](../run/fold_target.py), then write the official post-processing:

```bash
JAX_PLATFORMS=cpu $AF3_PY benchmarks/fuse/write_mmcif.py --fold-input run/7tsf/input.json \
  --features run/7tsf/features --results run/7tsf/raw --output-dir run/7tsf/out
```

The writer validates input/seed/bucket/digests/layouts before ranking; the top structure is `run/7tsf/out/7tsf/7tsf_model.cif`.

## Benchmark

### Length and paired timing

`ceiling_probe.py` remains the shared arm registry, loader and isolated-process driver; the fuse/ja gate scripts forward its flags.
Use `ceiling_probe.py --help` for the complete arm list, including official shards, unified memory and port variants.

- Set `BOLTZ_CP_REPO`, `CEILING_COMMIT`, `CEILING_RUN_ROOT` and the card selection before a real job.
  `CEILING_ALLOW_DIRTY` explicitly overrides the clean-tree guard; do not use it for measurements of record.
- `--inputs-dir --feature-profile official --no-prepare` reuses checked synthetic batches.
  `--batch-file --input-name --lengths` selects a real complex at its own bucket.
- `--samples`, `--recycles`, `--steps`, `--allocator`, `--exact-bucket`, `--warmup` and `--fresh-caches`
  preserve the declared workload and timing scope. Recycles count additional trunk passes.
- `--known-fit --known-fail` resumes a bracket; `--lengths` probes explicit lengths.
  `--require-fit` and `--require-allocated` retain their nonzero gate exits.
- A ceiling is `[fit, memory failure)`. Time limits, host OOM and GPU OOM remain different classes.
  Keep 200-step confirmations and allocator reruns separate from the search bracket.

Inside a GPU job, pair AF3 configurations using the same inputs and card:

```bash
BOLTZ_CP_REPO=$W TIMING_ROOT=$P/run/legacy-timing TIMING_INPUTS=$P/inputs/synthetic/ladder-20261002 \
  bash benchmarks/fuse/tier1_timing.sh 2048 3 S-recompute C-docker
```

`tier1_timing.sh N REPEATS ID[@INPUT][=N]` alternates order; `TIMING_FIRST_REPEAT` continues repeat numbering.
Defaults are 5 samples, 10 recycles and 200 steps; `TIMING_SAMPLES`, `TIMING_RECYCLES`, `TIMING_STEPS`,
`TIMING_INPUTS`, `TIMING_CLUSTER`, `TIMING_EXACT_BUCKET` and `TIMING_ALTERNATE` select the existing variants.
`TIMING_NATIVE_IDS` with `TIMING_NATIVE_INPUTS` mixes native arms; `TIMING_REAL_INPUTS` supplies native real inputs.
`TIMING_RUNS=both` records cold and warm in one process; `cold` records only the first.
Cold includes compilation, warm is the second forward, and neither includes weight loading.
Fresh caches, node isolation, card/link samples and `runs_JOB.tsv` are part of the record.
`TIMING_REQUIRE_FIT`/`TIMING_REQUIRE_ALLOCATED` stop the chain on a failed required run;
`TIMING_LINK_STOP`, `TIMING_ALLOW_SHARED` and `TIMING_SQUEUE_RETRY_S` retain explicit diagnostic controls.

`tier1_queues.py` provides `write`, `check`, `simulate`, `inputs`, `collect`, `collect-bits` and a generated run README.
Simulation uses the local fake controller, never real Slurm. `sf_ceiling.sh N` feeds development memory calibration,
not ceilings of record; use `SF_CEILING_ARM`, `SF_CEILING_STEPS`, `SF_CEILING_SAMPLES`, `SF_CEILING_GRAPH`, `SF_CEILING_CONFIRM`, `SF_CEILING_OUT`.
`sf_benchmark_gate.sh REPEATS` keeps older warm-up policies; use `GATE_N`, `GATE_ARMS`, `GATE_STEPS`, `GATE_REPEAT_FROM`, `GATE_ROOT`.
`ceiling_next.sh bisect|confirm LABEL KNOWN_FAIL ID` uses `CEILING_NEXT_DRIVER`, `NEXT_BISECT_FLAGS`, `NEXT_TIME_LIMIT` to continue CSV history.

### Host, copy and kernel experiments

| Entry point | Arguments/options |
|---|---|
| `band_copy.sh` | Optional lengths (4096, 8192 by default); `OUT`, `SF_REPO`, `BAND_COPY_ARGS`, `BAND_COPY_LINK_MS`, `BAND_COPY_CONTROL_TOKENS` |
| `prefetch_onoff.sh` | `--node --gpu LABEL BATCH ORDER`; `ONOFF_REPO`, `ONOFF_ROOT`, `ONOFF_SAMPLES`, `ONOFF_RECYCLES`, `ONOFF_STEPS`, `ONOFF_OUTPUTS` |
| `cpu_band_rate.sh` | `--node`, `--card` or `--numa`, `--out`, `--bindings`, `--rounds`, `--plan rates|ceiling|census`; `CPU_RATE_TPP`, `CPU_RATE_ARGS` |
| `tpp_build.sh` | `--src`, `--commit`, `--out`; `MAX_JOBS`, `TPP_BUILD_TOOLS`; build a checked copy, never the original environment |
| `openmp_maps.py` | Module names in import order; report mapped OpenMP runtimes, unchecked without `/proc/self/maps` |
| `triattn_sparsity.sh` | `--node --gpu`, optional `--checks`, real complex IDs with optional `:M1,M2,M3`; `TSP_ROOT`, `TSP_COMMIT`, `TSP_FEATURES`, `TSP_SUMS`, `TSP_SUMS_BASE`, `TSP_ARGS` |

Prefetch `ORDER` joins 0/1 depths, such as `0+1+0+1`, and also compares saved outputs. CPU bindings use job affinity/sysfs.
Compiled CPU rows run last; optional TPP records its library hash and OpenMP imports. Copy runs keep bit checks, link samples and a whole-grid control.
Do not run CPU benchmarks/builds beside our time jobs. Dry controls: `ONOFF_DRY_RUN`, `CPU_RATE_DRY_RUN`, `TPP_BUILD_DRY_RUN`, `TSP_DRY_RUN`.
Attention probes check real batch hashes and the named card row; no extra bus pin may accompany it.
`SF_TRACE_PRETEST=1` permits trace pretests, which are excluded from data of record.

### Official memory plans and supplied traces

`official_af3_memory.py prepare` makes CPU batches; `full` profiles; `validate` checks inputs. `--model-dir` loads released weights.
`--status-json`, `--output-json`, `--executions` and `--config-overrides` select statuses/results/repeats/shards.
Random weights establish shapes/memory only; a fitting status still needs `coords_finite`.

`official_af3_live_range.py --dump --full-json --out-dir --tag` reads live-range, buffer-assignment and optimized-HLO dumps;
`live_range_TAG.csv`/`.json` use schedule position. The distinct `official_af3_timed_curve.py` joins that same compile to GPU time
with `--sqlite --hlo --live-range-csv --live-range-json --out-dir --tag`, writing `timed_TAG.csv.gz`/`.json` with every loop trip.
Capture with `--xla_gpu_enable_command_buffer=` so each operation has its thunk range; compile/ownership/phase/loop mismatches fail.
`trace_analyze.py SQLITE --config --n --out-json` analyzes overlap; `--cut nvtx` selects synchronized phases.
`--marker`, repeatable `--op`, `--names` and `--meta` control layer cuts.

### Communication, external kits and collection

`nccl_probe.sh LABEL=BUS+BUS@ARMS` takes rank-ordered buses and arms A (default), B (SYS) or C (P2P disabled).
Set `NCCL_PROBE_ROOT`; `_SIZES`, `_OPS`, `_WARMUP`, `_TIMED` and `_PY` select existing probe options.
Each arm runs in its own process. `NCCL_PROBE_DRY_RUN=1` prints launches; the real job records topology,
transport logs, monitor windows and each launch exit without silently accepting a failed launch.

`kit_job.sh calls CALLS.tsv` reads `label mode n_gpu length items recycles steps hooks`,
then optional `kit=`, `devices=`, `samples=`, `cache=fresh`, `cache_from=` and NCCL/ROWPAIR assignments.
Set `KIT_SRC`, `KIT_ENVS`, `KIT_PARAMS`, `KIT_CONFIG`, `KIT_RUN_ROOT`, and JAX equivalents for JAX calls.
`KIT_NODE_FREE`, `KIT_MONITOR`, `KIT_BLOCK_TIMER`, `KIT_EXPECT_LINK`, `KIT_KEEP_CACHE` and `KIT_EXTRA_META`
retain their recorded scopes. JAX calls use one card, 200 steps and no operation hooks.
`kit_job.sh search h100|a100|jax_s5|jax_s1|torch` resumes per-length history; never infer OOM from a time limit.
`kit_time_job.sh N REPEAT PROG` pairs S, C-docker and the kit's off/exact/fast modes at 5 samples, 4 passes, 200 steps.
`kitbench_queues.py write|check` takes the queue folder, `--checkout`, `--date`, `--inputs-dir` and prior-fit options.
The checkout name must end in its commit, and queue folder/run root must agree. Inspect smoke results before timing.
`kit_lines.py` supplies log parsing, input/shape checks, final statuses and next-length selection; it is not another runner.

Supply real run mirrors, queues, submission/chain records, Slurm logs and monitors.
`tier1_stage1.py --h100 RUNS QUEUE SUBMITTED` (also `--rtx4090`, `--a100`) collects ceiling/peak/time rows;
repeat `--GPU-chain QUEUE RECORD` for later records. A shared fuse mirror needs both GPUs' records.
`--a100-sacct` takes JobID|JobName|State|ExitCode|Elapsed|Timelimit|NodeList|Start|End|ReqMem|Partition|Submit|Restarts.
`af3_complex_time.py MIRROR QUEUE RECORD --out CSV` reads complex time jobs; `kit_collect.py ROOT --records DIR --out DIR` writes kit rows/profiles.
`--bench` selects paired kits, `--smoke` a separate smoke root. `nccl_collect.py --run fuse=DIR --records DIR --out CSV` reads link jobs.
Keep ROOT before list-valued `--records`.

Generated figure CSVs default to `benchmarks/figures/data/streamfold`, profiling rows to `data/profiling`,
and communication-kit rows to `data/multigpu-pcie`. Existing `--out`, `--csv` and `--v-out` overrides remain.
These data are generated from records or supplied separately, never read from an external notes tree.
`provenance.csv` is historical evidence, not an operational dependency. Filter accepted timing rows, including
`time_record` for kits; never compare XLA pools with PyTorch peaks or profiled with unprofiled time.

## Test

Use each Python CLI's `--help`. `TIMING_DRY_RUN=1` prints timing commands without model work.
`ceiling_probe.py --arm S-recompute --dry-run --fake-ceiling 2048` checks search control flow on the CPU.
Port smoke/parity jobs retain the real model/numerical checks; no removed `tests/scripts` suite is required.
CPU checks and dry runs establish no GPU speed, memory or accuracy result.
