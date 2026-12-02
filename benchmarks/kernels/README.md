# Kernel benchmarks

These tools measure operations, check numerical behavior and interpret profiler records. Run from the repository root.
GPU work needs an approved Slurm job on the [selected card](../cluster/README.md). CPU checks prove no GPU benefit.

| Tools | Purpose |
|---|---|
| `triattn_bench.py`, `triattn_job.sh`, `triattn_bundle.sh` | Attention correctness, paired timing, profiles and bundled runs |
| `cute_sm90_probe.py`, `cute_sm90_probe.sh`, `cute_sm90_kernels.py`, `triattn_int8_probe.py` | CuTe compile, feature, INT8 capability, cache, replica and race checks |
| `cueq_arch.py`, `cueq_arch.sh` | CPU inspection of native sm_120 support in candidate environments |
| `triattn_floors.py`, `sass_roles.py`, `triattn_sm90_regions.py` | CPU readers of traffic, throughput floors, warp roles and waits |
| `triattn_l2_model.py`, `triattn_sm90_time_model.py`, `triattn_sm90_emulate.py` | LRU traffic, key-step time and arithmetic models |
| `card_profile.sh`, `matmul_rates.py`, `matmul_rates_kernels.py` | Card facts, native instruction/read rates and phase shares |
| `tune_kernels.py`, `ab_flash_tiles.py`, `fast_trunk_parts.py` | Isolated settings screen, real-operation A/B and trunk-operation timing |
| `trimul_contraction.py`, `trimul_tile_schedule.py`, `trimul_tile_schedule.sh` | Contraction tiles/bits and host-grid schedule comparisons |
| `offload_copy_bench.py`, `cuda_timing.py` | Whole-grid/band copy measurements and shared CUDA-event timing |
| `cpu_band_rate.py`, `cpu_partner_saving.py`, `cpu_partner_desk.py` | Bound CPU-operation rates and measured-data analyses |
| `bioir_store_offset.py`, `bioir_store_offset.sh` | Pinned BioIR pair-bias store/overflow checks |
| [`premise/`](premise/README.md) | Instruction-mix and packed-exponential probes, compiler setup and CPU readers |

## Install

Use [project setup](../../README.md#install) for ordinary Triton tools. Keep CuTe separate in a Python 3.12 environment off `/home`, created in an approved Linux x86_64 CPU job:

```bash
W=/home/tae/boltz-cp
R=/mnt/fuse4_data/tae/run/kernel_bench
V=/mnt/fuse4_data/tae/venvs/streamfold-cute020-py312-20261028
uv venv --python 3.12 "$V"
uv pip sync --python "$V/bin/python" --index-url https://pypi.tuna.tsinghua.edu.cn/simple --require-hashes "$W/benchmarks/kernels/requirements-cute.txt"
uv pip install --python "$V/bin/python" --index-url https://pypi.tuna.tsinghua.edu.cn/simple --require-hashes --no-deps --reinstall-package nvidia-cutlass-dsl-libs-cu13 -r "$W/benchmarks/kernels/requirements-cute-cu13.txt"
```

Install the overlay last: libs-base and libs-cu13 overwrite shared paths with different bytes.
The probe verifies wheel RECORD hashes before compiling. The lock preserves BioIR 0.2.0,
CUTLASS DSL 4.5.2, PyTorch 2.14.0 and Triton 3.8.0; do not update packages during a comparison.
The pinned standalone SASS readers can use a separate environment:

```bash
SASS_V=$R/sass-env
uv venv --python 3.12 "$SASS_V"
uv pip sync --python "$SASS_V/bin/python" --index-url https://pypi.tuna.tsinghua.edu.cn/simple --require-hashes "$W/benchmarks/kernels/requirements-sass.txt"
```

These readers alone provide no compiler. The CuTe compile stage also needs ptxas; use the complete
[CUDA 13.0 build environment](premise/README.md#install), whose tools include both pinned readers.
Outside attention runs require cuEquivariance 0.12.0 and PyTorch native code for the chosen GPU.
`TRIATTN_OUTSIDE_PY` selects that Python; `TRIATTN_KIT_DIR` optionally selects k10's hash-pinned checkout.

## How to run

### Preprocess data

Most probes generate seeded tensors. `fast_trunk_parts.py` accepts `--weights`, otherwise random weights.
`trimul_tile_schedule.py` needs `STREAMFOLD_AF3_WEIGHTS` unless `--random-weights` is explicit.
Card profiles use [prepared synthetic batches](../README.md#set-up-once) from `PROFILE_PREPARED`, defaulting to store/BF16, 5 samples, 4 passes and 200 steps.
Real attention uses the prepared seed-1 L1 (7uxt), 9RVY and 9GK2 batches in the [cluster input table](../cluster/README.md#real-complexes).
L1 has a pinned batch SHA-256. For the other targets, supply an independent `TRIATTN_REAL_SHA256` or `TRIATTN_REAL_SUMS` manifest.
The capture checks the pin before loading. Do not regenerate features, CCD or a pin from the input being checked.

CPU analyses consume supplied measurement files, not weights. Put the CPU-partner inputs in
`benchmarks/figures/data/streamfold/`: `offload_trace_layer_h100.csv`, `trunk_operation_times_h100.csv`,
`timing_of_record_h100.csv`, `cpu_kernel_rate_fuse2.csv` and `cpu_partner_rows_fuse1.csv`, with their original schemas.
`cpu_partner_saving.py` retains explicit `--trace`/`--transition` overrides. `cpu_partner_desk.py` reads that directory;
its `--collect CSV` writes selected rows there byte for byte. No data is bundled or substituted when files are missing.

### Run

Inside an approved GPU allocation, check attention before timing it:

```bash
BOLTZ_CP_REPO=$W TRIATTN_ROOT=$R/attention SF_PY=$V/bin/python bash "$W/benchmarks/kernels/triattn_job.sh" --node fuse2 --gpu h100 check
BOLTZ_CP_REPO=$W TRIATTN_ROOT=$R/attention SF_PY=$V/bin/python TRIATTN_REAL_TARGET=L1 bash "$W/benchmarks/kernels/triattn_job.sh" --node fuse2 --gpu h100 real
```

`TRIATTN_DRY_RUN=1` prints the same commands without running them. Each stage writes `job.txt`, process logs and
its verdicts under `TRIATTN_ROOT`; timed stages also keep `runs.tsv`, raw rows, card samples and `points.csv`.

| Stage | Work and environment |
|---|---|
| `cudatests` | Existing core kernel/triangle tests in `SF_PY`; failure, no tests or an unexpected skip fails |
| `check` | Untimed kernel/reference checks in BioIR 0.2.0, or the pinned outside environment |
| `smoke` | Paired operation timing and reference verdicts in BioIR 0.2.0 |
| `steady` | Generated-input operation timing in alternating per-kernel stretches, with clock records |
| `real` | In-memory real trunk capture, band accuracy and settled-clock operation verdicts |
| `order`, `order-long`, `order-short` | Launch-order timing and bit verdicts in the project environment; unset `SF_PY` |
| `tiles`, `rows` | Tile/shared-bias screens with bit verdicts; unset `SF_PY` |
| `rows-smoke` | Outside comparison; `TRIATTN_TILE` can add a choosable variant |
| `ncu` | Warm call plus measured/attn_start profile, with strict launch/counter/log acceptance |

Use `SF_NODE`/`SF_CARD` instead of node/card arguments when supplied by the cluster row.
`TRIATTN_ARGS` forwards benchmark options; `TRIATTN_PYTEST_K` is one identifier for `cudatests` only.
`TRIATTN_OUT` selects the merged CSV; `TRIATTN_RUN_TAG` separates repeated stages in one job.
Caches stay under `TRIATTN_ROOT/cache`; CUDA-wheel environments run without spack's CUDA libraries.
Legacy real capture stops at trunk pass 3, layer 36, before diffusion and reuses the starting-node capture for both orientations.
The [INT8 experiment guide](README-triattn-int8.md) covers natural-length, independently captured nodes and capability checks.
Only scalar provenance is written. No activation dump is saved; missing accuracy or unsettled clocks cannot support a win.

For ncu, `TRIATTN_NCU_KERNEL` names one kernel or joins rows with `+`; `TRIATTN_NCU_SET` is `full` or `short`.
`TRIATTN_NCU_CLOCK` is `none` or `base`; `TRIATTN_NCU_LAUNCHES` restricts main launches (even for k10).
Profiles retain raw pages, clocks, pass checks and SASS counts. `TRIATTN_NCU_TMP_ROOT` selects an existing,
physical, writable, owned parent off `/home`, or defaults to sticky `/tmp` on Linux. The wrapper allocates a
private child before the first profiler query and removes only that child after the run.
Missing counters, incomplete launches, unsupported reports and family mismatches do not pass.
Timed stages refuse another running job of ours on the node.
Variants that fail their allowed bits/register/launch checks leave only that card's candidate set;
`128x64s2w8` is timed-only and cannot be selected. Missing required cases still fail.

`triattn_bundle.sh MODE` holds one allocation across child runs; set `BOLTZ_CP_REPO` and `TRIATTN_BUNDLE_ROOT`.
Modes `kept` and `pf` run build tests and profiles; `order-floors` runs rates/profiles/order;
`floors-tiles` runs profiles/tiles; `rows-pro6000` runs variant checks/profiles/timing and optional outside runs;
`rows-h100` needs `SF_PY` and `TRIATTN_TILE` for profiles and smoke. Card/node failures stop all modes.
Omitted optional runs produce exit 5, not success; `TRIATTN_DRY_RUN=1` prints each child's plan.

CuTe `cute_sm90_probe.sh compile` runs in a CPU job with `SF_NODE` and `SF_CARD` unset.
Set `BOLTZ_CP_REPO`, `SF_PY`, `PROBE_ROOT`; `PROBE_NVDISASM`/`PROBE_PTXAS` select the build tools,
and `PROBE_SASS_REF` optionally compares a prior SASS directory. GPU stages `run`, `replica`, `diag` and `race`
take `--node`/`--gpu`. `PROBE_DRY_RUN=1` prints their plans. Default process limits are 240 s for run,
50 s for cache and 150 s for replica cases, then SIGKILL after 10 s; override with
`PROBE_RUN_TIMEOUT_S`, `PROBE_CACHE_TIMEOUT_S` and `PROBE_CASE_TIMEOUT_S` without bypassing checks.
Race uses `PROBE_RACE_A`, optional `PROBE_RACE_B`, separate caches and matching probe files with differing kernels.
`PROBE_RACE_A_CHANGES`/`PROBE_RACE_B_CHANGES` join changes with `+`; set `PROBE_RACE_T_S` or
`PROBE_RACE_ROUNDS`, with `PROBE_RACE_BUDGET_S` defaulting to 2700. Records stay under `PROBE_ROOT`.

`cueq_arch.sh` takes no arguments: set `BOLTZ_CP_REPO`, `CUEQ_ARCH_ROOT` and optional colon-separated `CUEQ_PYS`.
Use a CPU job with no card variables. `CUEQ_CUOBJDUMP` selects the library reader; `CUEQ_ARCH_DRY_RUN=1` prints
plans. Each candidate keeps architecture, version and plan records; none accepted gives exit 9.

## Benchmark

Run these examples only inside an approved GPU allocation after the cluster card guard:

```bash
"$PY" benchmarks/kernels/ab_flash_tiles.py --n 1024
"$PY" benchmarks/kernels/tune_kernels.py --n 1024 --kernels flash transition ln_linear gated trimul
"$PY" benchmarks/kernels/fast_trunk_parts.py --n 1024 --band 128 256
"$PY" benchmarks/kernels/trimul_contraction.py tiles --out "$R/tiles.csv"
"$PY" benchmarks/kernels/trimul_contraction.py bands --out "$R/bands.csv"
"$PY" benchmarks/kernels/offload_copy_bench.py --tokens 2560 5120 7680 9088 --rounds 3 --out "$R/copies.csv"
"$PY" benchmarks/kernels/offload_copy_bench.py bands --tokens 4096 8192 --rounds 3 --out "$R/band_copies.csv"
```

`ab_flash_tiles.py` keeps one seeded activation unchanged and restores its working copy before every warm-up and timed call.
The restore copies complete before the CUDA timing events start.

`trimul_contraction.py --channels` screens other channel widths; `--shapes` sets N:rows pairs for tiles.
An isolated winner is not deployment evidence: require the real operation and a paired whole-model run.
`trimul_tile_schedule.sh --node fuse1 --card h100 --out "$R/schedules"` uses `SF_REPO=$W`;
arguments after `--` select lengths, schedules and repeats. `TTS_DRY_RUN=1` prints its plan without weights.
The trial retains both orientations, per-call host bit checks, separate timing/peak/copy calls and host-memory refusals.

`SF_REPO=$W PROFILE_ROOT=$R/card` configures `card_profile.sh --node fuse3 --gpu pro6000 --chip gb202`.
`--lengths` is an increasing comma list; `--no-shares` omits phase traces and the index-based link probe.
`--dry-run` prints plans. `PROFILE_GPU_METRICS=auto|0|1`, `PROFILE_GRAPH_FROM=4096` and
`PROFILE_MIN_FREE_GB=60` control tracing; keep no-report/no-kernel and disk-space stops.
`matmul_rates.py --out "$R/rates.csv"` accepts repeated `--case`, `--cube`, `--repeats`, `--warm-s`,
`--case-timeout`, `--triton-iters`, `--exp2-iters`, `--programs-per-sm`, `--l2-tokens`, `--l2-passes` and `--copy-gib`.

CPU rates use `cpu_band_rate.py bindings --numa 0` and `run --out rates.csv --binding near --round 1`;
the [CPU job wrapper](../fuse/cpu_band_rate.sh) applies actual CPU/memory bindings. Keep explicit `--cpus`
under OpenMP pinning, thread-team checks, numerical checks and AMX/compiled-template evidence.
`bioir_store_offset.sh --node fuse1 --gpu h100 11904 12032 12288` uses `BOLTZ_CP_REPO`, `BIOIR_OFFSET_ROOT`,
`BIOIR_OFFSET_VERSION=0.1.1|0.2.0`, optional `BIOIR_PY` and `BIOIR_OFFSET_TIMEOUT_S` (240 s).
`BIOIR_OFFSET_DRY_RUN=1` prints plans; each path/length gets a fresh process and a guarded buffer.

## Test

CPU/CLI verification, not GPU validation:

```bash
PYTHONPATH=. uv run python benchmarks/kernels/triattn_bench.py --step order-short --env ours --dry-run
uv run python benchmarks/kernels/triattn_sm90_time_model.py --phase 2
uv run python benchmarks/kernels/triattn_sm90_emulate.py --changes b1 --case 32 1 0 start none
python3 benchmarks/kernels/premise/mix.py target
uv run pytest tests/core/kernels/test_triattn_sm90_finish_bits.py tests/accuracy/test_attention_inputs_verdict.py
```

Use each Python CLI's `--help` for options, including CPU record readers `merge`, `rule1`, `bits`, `left`,
`group-size`, `ncu-check`, `clocks`, `sass-ops`, floors `rule10`/`rule11`/`kept`/`flash`, SASS roles and regions.
GPU validation remains the existing `triattn_job.sh cudatests`, `check` and profiler pass checks, never CPU emulation.
