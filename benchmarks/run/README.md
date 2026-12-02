# Model drivers and analysis

These files run model measurements and read their scientific records. Use [the benchmark guide](../README.md) for the main workflow.
Run commands from the repository root. Cluster computation belongs in an approved Slurm job, never on a login node.

| Files | Purpose |
|---|---|
| `streamfold_run.py` | Implementation of `streamfold run`; selects the existing driver and writes one measurement record |
| `official_model.py`, `boltz2_model.py` | AF3 and Boltz-2 model measurements, with the existing batch loaders |
| `openfold3_model.py`, `opendde_model.py` | OpenFold3 and OpenDDE measurements, including their native runner contracts |
| `fold_target.py`, `record_fold.py` | Accuracy folds and optional trunk records |
| `record.py`, `gate_status.py` | Measurement records, status files and shared failure classification |
| `attention_kernel.py` | Triangle-attention launch and tile options; not a standalone command |
| `official_trunk.py` | Standalone fused/reference Pairformer comparison |
| `host_memory.py` | Host-memory checks before a length or job starts |
| `memory_marks.py`, `nvtx_marks.py`, `op_marks.py` | Temporary measurement hooks; not standalone commands |
| `trace_to_curve.py`, `allocator_replay.py`, `sm_idle.py` | Allocator-trace and GPU-profile analysis |
| `triattn_sparsity.py`, `update_margin_probe.py`, `attn_density.py` | Attention sparsity, update, margin and density analysis |
| `collect_onoff.py`, `every_mode_curves.py`, `fit_memory_model.py`, `configuration_ids.py` | Paired-run collection, curves, calibration and historical ID conversion |
| `nccl_probe.py`, `mgpu_desk.py`, `mgpu_readings.py` | Link measurements and multi-GPU efficiency analysis |
| `kit_hook/sitecustomize.py`, `kit_hook/kit_op_profile.py` | Opt-in startup and operation hooks for the AF3-torch kit |

## Install

Use the [repository environment](../../README.md#install). Model drivers need their model's checkpoint and native features.
The [program guides](../programs/) describe reference environments. CPU collectors do not establish GPU performance.

## How to run

### Preprocess data

Follow [input preparation](../README.md#set-up-once) for shared measurement inputs.
For accuracy folds, follow [target preprocessing](../../README.md#preprocess-data); keep the same chemical component file and featurized batch.
AF3 consumes official feature pickles. Other ports consume batches from `tools/parity/boltz2/`, `tools/parity/openfold3/` or `tools/parity/opendde/`.

Supplied datasets belong under `benchmarks/figures/data/`, with their original filenames:

| Folder | Inputs read here |
|---|---|
| `streamfold/` | Measurement CSVs, target metadata, fold records and attention summaries |
| `profiling/` | `roofline_mfu_af3.csv`, `roofline_mfu_evo-triton_fusion-on.csv`, `roofline_mfu_official_af3.csv` |
| `multigpu-pcie/` | `nccl_pair_rates.csv`, `v_timing_rows.csv`, `kit_op_profile.csv`, `kit_runs.csv`, `desk_cells.csv` |

Supply these files before running their readers. No reader copies data from an external research vault.
Explicit input and output options still select supplied files or run folders.

### Run

1. Fold the prepared 8AQL accuracy batch; `STREAMFOLD_AF3_WEIGHTS` selects the released checkpoint:

   ```bash
   uv run python benchmarks/run/fold_target.py --batch run/8aql/features/8aql_seed-1_batch.pkl.zst --out run/8aql/raw/8aql_seed-1_output.npz
   ```

2. Write mmCIF files with [the existing post-processing step](../../README.md#run).

`fold_target.py` defaults to 11 trunk passes, 5 samples, 200 steps and automatic mode selection.
`official_model.py` defaults to store mode, 3 passes, 1 sample and 200 steps; `--cuda-graph` enables graph replay.
Boltz-2 and OpenFold3 default to 4 passes, 5 samples and 200 steps. OpenDDE defaults to 10 passes with 5 samples in one chunk.
Boltz-2 requires at least two diffusion steps; AF3 still permits one.
The other drivers keep their existing `--help` interfaces, checkpoint checks and explicit workload overrides.

`record_fold.py` takes `--record-dir`, `--record-name` and `--record-target`, followed by the fold options.
It accepts `--recycles 10` or `--recycles 3`. Optional `--records update,margins,dump` requires the 11-pass control.
`--dump-passes` and `--dump-layers` override the recorded locations. Keep the record directory outside the fold's raw-output directory.
The driver draws all 11 MSA-noise rows before selecting passes, preserving the control's sampler state.

## Benchmark

Use [one-configuration measurement](../README.md#run-one-configuration) and [reference runners](../reference/README.md) for end-to-end records.
`record.py` exposes `run`, `convert`, `refuse`, `status`, `get` and `time-left`; it is the existing shared record writer.
A record represents one run. Keep allocated and reserved peaks separate, and never compare an XLA pool with a PyTorch peak.
Warm measurements follow a warm-up. A driver's first forward includes compilation and graph capture when its compile caches are empty.
The phase clocks synchronize at their boundaries, and each phase resets its peak counters.

A nonzero child exit turns an otherwise-fit record into an error, retaining its return code and `run.log`.
OOM, host OOM, nonfinite output, timeout, cancellation and refusal keep their failure classes.

Ratios require matching, nonempty batch digests for shared batches, including comparisons with official AF3.
Different native formats instead require a matching recorded fold-input or source-batch digest.
Names and dimensions alone do not prove input identity. Missing common source metadata refuses the ratio.
Known CCD digests must match within one model; a digest missing on only one side also refuses.

Some producers omit both CCD digests. Those comparisons establish input identity, not independently checked CCD provenance.

The model drivers select expandable segments before importing torch unless an allocator variable is already set.
Use `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False` to select PyTorch's default allocator explicitly.
Automatic AF3 mode selection requires a matching sample-count and allocator table, official precision, Triton kernels and the calibration protocol.
Unmatched settings refuse rather than silently selecting another protocol.
AF3 recompute bands promise store-mode bits only for the fixed-tile Triton contraction and aligned buckets.
Saving AF3 outputs retains the distogram through confidence and can increase its allocated peak.

### Collect supplied data

Set the local data paths once:

```bash
D=benchmarks/figures/data/streamfold; M=benchmarks/figures/data/multigpu-pcie
```

1. Collect every-mode curves from `timing_of_record_h100.csv`, `timing_store_offload_whole_h100.csv` and `timing_of_record_a100.csv`:

   ```bash
   python3 benchmarks/run/every_mode_curves.py --summary-out "$D/every_mode_summary_n2048.csv"
   ```

2. Collect downloaded prefetch jobs into the figure dataset:

   ```bash
   uv run python benchmarks/run/collect_onoff.py run/prefetch --batch-root run/batches --csv "$D/prefetch_onoff_h100.csv"
   ```

   Each job folder is named `LABEL_jJOB` and holds `runs.tsv`, `job.txt`, status files and any required `compare.txt`.
   Keep chain, queue, Slurm and neighboring-job records beside the job folders when the recorded protocol requires them.
   `--batch-root` remaps the recorded `/mnt/fuse4_data/tae/bench_v2/` prefix to a local copy without changing relative names.
   Without `--csv`, the collector prints only the table. Batch digests, token counts and paired-job ratios remain checked.

3. Fit memory tables from explicit calibration CSVs, writing a separate candidate rather than replacing the package table:

   ```bash
   uv run python benchmarks/run/fit_memory_model.py fit src/models/af3/memory_calibration_h100.csv src/models/af3/memory_calibration_a100.csv --out run/memory_model.json
   ```

   `collect RUN_ROOT --out CSV` reads existing ceiling-run folders. The historical `--vault` flag adds six CSVs from the local `streamfold/` data folder.
   Those files are `ceiling_probes_triton.csv`, `ceiling_probes_lifetime_fixes.csv`, `ceiling_probes_offload.csv`,
   `benchmark_runs_timing_20260926.csv`, `cache_release_n4096.csv` and `offload_host_memory_whole_run_h100.csv`.

4. Print the historical configuration map with `python3 benchmarks/run/configuration_ids.py table`.
   `check FILE` reads explicit files; `rewrite FILE` changes configuration cells in place. Without files, both use `FILES`, including package calibration files.

### Profiles and scientific probes

`trace_to_curve.py HISTORY --out-dir DIR --tag NAME --peak-frames` writes a curve, phase bounds and peak-frame groups.
`allocator_replay.py RUN OTHER` also swaps two traces' starting layouts. An own-layout replay mismatch exits 1.
`sm_idle.py read --repo CHECKOUT --root RUN_ROOT` exports Nsight reports and writes `RUN_ROOT/read/`; `--only NAME` limits exports.
Traces and profile windows describe profiled work, not unprofiled speed. Requested bytes retain pending frees until completion; allocated bytes do not.

`triattn_sparsity.py probe --complex NAME BATCH M1,M2,M3 --weights PATH --out-dir DIR --checks` reads real attention inputs.
Its `--fold-records` and `gain --figures` options override the local `streamfold/` datasets. `verdict DIR` reads the recorded checks and bars.
`attn_density.py RUN --extra CSV --data OUT` uses `bench_v2_targets.csv`, `tier3_folds.csv` and the sparse-attention summary from that same folder.
Its default extra metadata is `sparse_attention_density_inputs.csv`. Each target and its core stay together in bootstrap draws.

`mgpu_desk.py --cells-out "$M/desk_cells.csv"` reads the three data projects above.
`--nccl`, `--v` and `--kit-profile` override measured inputs; `--profile-card`, `--profile-length` and `--L` select their scope.
`--report` uses the declared report inputs; absent-profile stand-ins remain labelled. These estimates are not measured deployment gains.
`mgpu_readings.py --runs CSV --cells CSV --out OUT` compares paired time records with the desk bands; its input defaults use `multigpu-pcie/`.
`nccl_probe.py run` takes rank-ordered `--buses BUS+BUS`, `--arm A|B|C`, `--ops`, `--sizes`, `--warmup`, `--timed` and `--out`.
Each arm starts fresh ranks. Timing excludes the barrier and uses the slowest synchronized rank. `topology` and `transports` read separate evidence.
`official_trunk.py --n 512 1024 --repeats 3` compares fused/reference passes; `--weights` replaces random parameters and `--skip-reference` omits the control.

| Switch | Scope |
|---|---|
| `SF_TIMED_FORWARDS=K` | Additional timed forwards; top-level values remain the first timed forward's |
| `SF_OFFLOAD_EVENTS=1` | AF3 copy/wait-event evidence, separate from timing |
| `SF_NVTX_PHASES=1`, `SF_NVTX_MARKS=1` | AF3 phase, denoiser, block and track ranges |
| `SF_NSYS_CAPTURE=1` | A separate final forward inside the CUDA profiler range |
| `SF_OP_MARKS=1` or `smoke`, `SF_PROFILE_WINDOW=1` | Port operation ranges and a separate zero-recycle, 10-step profile window |
| `B2_PACKAGE_ROOT`, `OF3_PACKAGE_ROOT` | Explicit package checkout for existing two-revision comparisons |
| `KIT_KEEP_WORK=1`, `KIT_OPPROF_DIR=DIR`, `KIT_COMM_STATS=1` | Kit work preservation, event-based operation profiles and rank communication counters |

`benchmarks/fuse/kit_job.sh` places `kit_hook/` on `PYTHONPATH`; do not execute `sitecustomize.py` as a CLI.
`host_memory.py check --length N -- RUNNER` checks one length; `free --min-gib GIB --node NODE --out DIR` checks a job's starting headroom.
`SF_MEMINFO` overrides `/proc/meminfo`; `SF_HOST_FREE_WAIT` controls retry spacing. Host-memory refusal writes a record and exits 7.
Model drivers keep exit codes 3 for memory failure, 4 for nonfinite output and 5 for refusal. A wall-time kill does not establish an OOM ceiling.

## Test

The integration owner runs validation after the complete cleanup. No test is required merely to pin a header or default path.
The scientific CPU paths exercise real probes without weights:

```bash
uv run python -m benchmarks.run.triattn_sparsity probe --dry --checks --out-dir /tmp/streamfold-sparsity
uv run python -m benchmarks.run.update_margin_probe --dry --out-dir /tmp/streamfold-margins
uv run python benchmarks/run/nccl_probe.py run --backend gloo --cpu-ranks 2 --arm A --ops sendrecv --sizes 1024 --warmup 1 --timed 3 --out /tmp/streamfold-gloo
```

Use fresh output folders. Run lint on changed Python files and use the [retained numerical and accuracy tests](../../README.md#test).
