# INT8 attention experiments

These checks prepare an opt-in INT8 experiment. They do not install an INT8 production attention kernel or establish a speed or accuracy benefit. The [scalar evidence gate](../accuracy/README-triattn-int8-gate.md) documents final acceptance separately from descriptive benchmark records.

## Install

Use the pinned CuTe environment from the [kernel guide](README.md#install), without upgrading it during a comparison. Obtain an approved fuse2 H100 allocation through the [cluster guide](../cluster/README.md). All commands below that load a model, compile or run a GPU belong inside that allocation, not on the login node.

```bash
export W=/home/tae/boltz-cp R=/mnt/fuse4_data/tae/runs/output/triattn_int8 V=/mnt/fuse4_data/tae/venvs/streamfold-cute020-py312-20261028
```

## How to run

### Preprocess data

Reuse the original prepared seed-1 batches and pinned CCD. Do not regenerate features or create a checksum from the input being checked. `benchmarks/run/triattn_capture.py:35-46` defines the input paths and these dimensions:

| Target | Natural operation N | Inherited capture bucket | Independent checksum source |
|---|---:|---:|---|
| L1 / 7UXT | 1872 | 2048 | Built-in original batch pin |
| 9RVY | 3708 | 4096 | `/mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/SHA256SUMS` |
| 9GK2 | 7776 | 7808 | `/mnt/fuse4_data/tae/long_input/run_whole/SHA256SUMS.targets_whole` |

For 9RVY or 9GK2, set `TRIATTN_REAL_SUMS` to the corresponding existing manifest, or supply an independently recorded `TRIATTN_REAL_SHA256`. The capture checks it before loading. Missing inputs or pins fail instead of falling back to generated tensors.

### Run

1. Check actual INT8 compiler support before modifying the attention operation:

   ```bash
   BOLTZ_CP_REPO=$W PROBE_ROOT=$R/capability SF_PY=$V/bin/python bash "$W/benchmarks/kernels/cute_sm90_probe.sh" --node fuse2 --gpu h100 int8
   ```

   The probe requires signed INT8/INT32 WGMMA in shared and register operand forms, matching PTX and disassembled IGMMA instructions, exact CPU integer-dot answers for six synthetic cases, deterministic repeats and the existing BF16 control. It saves scalar results, PTX and cubins under a physical off-home root. A compile, instruction-family or correctness failure returns nonzero, never a BF16 fallback labeled INT8. Process timeouts and write-free `PROBE_DRY_RUN=1` are documented in the kernel guide.

   For the scaled QK tile, set `PROBE_EXPECT_COMMIT` to the full run commit. In the same guarded H100 allocation, use a fresh output directory:

   ```bash
   BOLTZ_CP_REPO=$W PROBE_ROOT=$R/scaled_qk SF_PY=$V/bin/python PROBE_EXPECT_COMMIT="$PROBE_EXPECT_COMMIT" bash "$W/benchmarks/kernels/cute_sm90_probe.sh" --node fuse2 --gpu h100 int8-scaled
   ```

   The host packs synthetic Q and K in 64-token scale groups. The GPU executes register/shared signed INT8 WGMMA and an FP32 score epilogue with two separate scale multiplies and a bias add. `int8-scaled_j<job-id>/int8_scaled_qk.json` records exact integer-dot and score comparisons, a native BF16 control, repeated outputs, and the instruction checks. This does not measure GPU packing, softmax, PV or speed.

   Use `int8-mixed-slice` instead of `int8-scaled` and a separate fresh `PROBE_ROOT` to pass the native QK scores into a two-chunk Triton FP32 softmax and BF16 PV kernel. `int8-mixed-slice_j<job-id>/int8_mixed_slice.json` records each arm against an independent CPU reference, including finite logical masks, physical padding and rescaling after a later maximum. This is an untimed, separate-kernel integration check, not fused or complete triangle attention.

   Use `int8-device-pack` and another fresh `PROBE_ROOT` to move Q/K packing onto the GPU. `int8-device-pack_j<job-id>/int8_device_pack.json` checks signed code bytes and FP32 scale bits against the host packer, including ties, masked outliers, tail groups, subnormals and rejection of valid nonfinite inputs. The same native slice then compares the resulting INT32 dots, FP32 scores and BF16 outputs against the host-packed path. This stage does not time packing or claim that a separate pack is faster.

   For a matched FP8 comparison use `fp8-mixed-slice` with the same full commit pin and a fresh `PROBE_ROOT`. The host packs Q and K into E4M3FN. The H100 executes native FP8 QK, with separate FP32 scales and bias, then the unchanged FP32 softmax and BF16 value multiply. The three exact tile fixtures and five masked attention cases run beside the INT8 and BF16 controls. `fp8-mixed-slice_j<job-id>/fp8_mixed_slice.json` separates errors against each arm's own reference from differences between formats. A missing FP8 instruction or failed control is not a speed or accuracy verdict.

   To diagnose the FP8 outlier/tail failure, use `fp8-score-cross` in place of `fp8-mixed-slice` in the guarded H100 job. Set `PROBE_EXPECT_COMMIT` to the full tested commit and choose a fresh off-home `PROBE_ROOT`. The untimed probe crosses native and independent FP32 scores with the reference and GPU consumers for `ordinary` (K64) and `outlier_tail` (K45), retaining the exact tile checks and matched INT8/BF16 controls. Read `fp8-score-cross_j<job-id>/fp8_score_cross.json`. `diagnostic_complete` means the diagnostic ran, not that FP8 passed the original gate. `not_reproduced` gives no attribution. Failed controls or runtime errors return nonzero without fallback.

   To check whether a single H100 kernel can consume native INT8 QK scores without a staged score buffer, run the benchmark-only `int8-fused-slice` stage. Use a fresh off-home output root and set `PROBE_EXPECT_COMMIT` to the full tested commit SHA:

   ```bash
   BOLTZ_CP_REPO=$W PROBE_ROOT=$R/fused_slice SF_PY=$V/bin/python PROBE_EXPECT_COMMIT="$PROBE_EXPECT_COMMIT" bash "$W/benchmarks/kernels/cute_sm90_probe.sh" --node fuse2 --gpu h100 int8-fused-slice
   ```

   Read `int8-fused-slice_j<job-id>/int8_fused_slice.json`. `fused_slice_passed_not_operation_accuracy` means the fused candidate passed the synthetic slice checks against the unchanged staged INT8 path and independent controls. A missing backend, failed candidate or failed control returns nonzero without falling back. Q/K packing remains separate. This probe does not measure timing, memory traffic, peak memory, complete operation accuracy or model accuracy, and it does not change production dispatch.

   For the separate masked multi-group INT8 slice, use `int8-group-slice` with a fresh off-home root and the full lowercase commit SHA of the guarded H100 checkout:

   ```bash
   BOLTZ_CP_REPO=$W PROBE_ROOT=$R/group_slice SF_PY=$V/bin/python PROBE_EXPECT_COMMIT="$PROBE_EXPECT_COMMIT" bash "$W/benchmarks/kernels/cute_sm90_probe.sh" --node fuse2 --gpu h100 int8-group-slice
   ```

   Read `int8-group-slice_j<job-id>/int8_group_slice.json`. The synthetic checks span multiple 64-token key scale groups, with masked keys and tail padding, and compare the candidate with staged INT8 and independent controls. A missing backend or failed check returns nonzero without fallback. `group_slice_passed_not_operation_accuracy` records only a pass on these checks. This untimed probe does not establish operation or model accuracy, speed, or memory savings, and does not change production dispatch.

   Use `int8-query-scale` with the same full commit pin and a fresh off-home `PROBE_ROOT` to compare one INT8 scale per query with one per 64 queries on synthetic inputs. The keys and the on-card staged BF16 reference are shared. Read `int8-query-scale_j<job-id>/int8_query_scale.json`. `query_scale_comparison_complete` returns zero for either verdict: `favor_q1_for_further_study` requires lower pooled held-out RMS and no worse maximum absolute error on any held-out fixture, while `no_win` means the checks passed but that rule did not. Insufficient evidence or an execution error fails without fallback. This is an untimed comparison, not an operation or model accuracy result.

2. Record a real natural-length starting node, with the prepared biological input unchanged:

   ```bash
   BOLTZ_CP_REPO=$W TRIATTN_ROOT=$R/L1_starting SF_PY=$V/bin/python TRIATTN_REAL_TARGET=L1 TRIATTN_REAL_SIZE=natural TRIATTN_REAL_NODE=starting bash "$W/benchmarks/kernels/triattn_job.sh" --node fuse2 --gpu h100 real
   ```

   Repeat for `ending` with a distinct output root, then for 9RVY and 9GK2 with their independent pins. Each process captures the actual requested node and its weights. The defaults remain pass 3 and zero-based layer 36. `TRIATTN_ARGS` can pass `--capture-pass` and `--capture-layer` for explicitly frozen held-out captures. Seed expansion is not implemented by these options.

3. Screen arithmetic with the separate CPU API in `benchmarks/accuracy/triattn_int8_screen.py`.
   `read_cell` takes supplied BF16 Q, K and V tensors shaped `[rows, heads, N, 32]`, shared BF16 bias `[heads, N, N]`, a boolean key mask `[rows, N]` and a boolean sequence mask `[N]`. Set `chunk_keys`, `key_tile`, at least three distinct `null_seeds`, and a bounded `rows_per_step`. Enabled keys must be sequence-valid. The key tile must be a multiple of the recurrence chunk.

   The candidate quantizes valid Q and K values per 64-token group, checks actual INT32 dots against an INT64 oracle, then applies Q and K scales in separately ordered FP32 multiplications. Bias staging uses FP32 division. The unchanged historical kept arm uses reciprocal-multiply staging, so a staging-only control reports that difference separately. P, V and the existing recurrence are not quantized to INT8.

   Results include the arithmetic version, each Q/K null seed and descriptive error ratios. Nonfinite errors or staging diagnostics fail. Undefined ratios are `None`, not acceptance. This API has no capture loader, command-line runner or automatic scientific verdict. Synthetic CPU tests do not establish accuracy on pinned real captures, GPU equivalence or a speedup. Run real-data screening inside an approved cluster job without exporting activation dumps.

## Benchmark

The separate [natural L1 A/A pilot](README-triattn-aa.md) tests wall-time repeatability of the unchanged CuTe operation. It does not replace failed clock gates or establish an INT8 benefit.

Natural sizing removes only verified trailing invalid rows and columns. Internal masks and all real tokens remain. Rows distinguish feature bucket, capture bucket, natural N and backend launch metadata. Backend-internal padding is not a changed biological input, but its cost stays inside the operation measurement.

The natural run first compares padded and natural outputs with the existing reference adapter. It records maximum and RMS differences over valid outputs. `--natural-padding-atol` is diagnostic only, not calibrated acceptance. Natural `real-settled` cells remain `record` and return exit 3, which the job wrapper preserves as exit 10. Missing calibration cannot establish transform equivalence or a performance win. Retain these records as diagnostics, not accepted results. Natural child-process prechecks are not implemented, so the wrapper explicitly passes `--no-precheck` instead of running unrelated generated cases.

Profile one captured node in a separate descriptive run:

```bash
BOLTZ_CP_REPO=$W TRIATTN_ROOT=$R/L1_ending_ncu SF_PY=$V/bin/python TRIATTN_REAL_TARGET=L1 TRIATTN_REAL_SIZE=natural TRIATTN_REAL_NODE=ending TRIATTN_NCU_KERNEL=sm90-fab1-n8-pv TRIATTN_NCU_SET=short bash "$W/benchmarks/kernels/triattn_job.sh" --node fuse2 --gpu h100 ncu
```

Use `TRIATTN_DRY_RUN=1` first. NCU warms the operation, restores its working copy and synchronizes before the measured range. Capture and reset are not timed as kernel work. Profiler time does not replace native timing. Keep the unchanged clock, card, launch and counter checks. Each scoped node report is only that node's result, not coverage of all three targets and both orientations.

## Test

Run CPU harness checks on the local development machine:

```bash
uv run pytest tests/accuracy/test_triattn_natural.py tests/accuracy/test_triattn_capture.py tests/accuracy/test_triattn_bench.py tests/accuracy/test_triattn_job.py tests/accuracy/test_triattn_int8_probe.py tests/accuracy/test_int8_probe_job.py tests/accuracy/test_triattn_int8_gate.py tests/accuracy/test_triattn_int8_emulate.py tests/accuracy/test_triattn_int8_screen.py tests/accuracy/test_triattn_int8_pack.py -q
```

These tests do not prove GPU compilation, exact GPU arithmetic, natural-length equivalence, memory savings or speed. Only scalar provenance leaves the capture process. Do not commit or share model weights or activation dumps.
