# Triangle-attention Systems trace

The `nsys` stage of `triattn_job.sh` captures the unchanged CuTe `sm90-fab1-n8-pv` operation on fuse2's guarded H100 only. It uses natural L1, the starting orientation, pass 3 and layer 36. It is a descriptive one-warm-up, one-operation trace for operation time shares, not a native-speed comparison, accuracy gate or deployment-benefit measurement.

## Inspect before submission

Use the pinned CuTe Python environment used by `aa`. Set `BOLTZ_CP_REPO`, an absolute off-home `TRIATTN_ROOT`, `SF_PY` and a full lowercase 40-character `TRIATTN_EXPECT_COMMIT`. Set `TRIATTN_NCU_TMP_ROOT` to an existing, owned, writable physical off-home directory with no symlink or dot components. The wrapper allocates its own private child before any profiler call and removes only that child during normal cleanup. A preflight failure before monitor setup retains the child and prints its path.

```bash
TRIATTN_DRY_RUN=1 bash benchmarks/kernels/triattn_job.sh --node fuse2 --gpu h100 nsys
```

Dry-run prints the environment check, resolver, version, profile and export commands without creating files or invoking a tool. The resolved tool path is necessarily symbolic until execution. Submission requires explicit owner approval and the card-table Slurm settings from [the cluster guide](../cluster/README.md). This wrapper submits nothing.

## Capture contract

The wrapper resolves the absolute `nsys` executable with `benchmarks/cluster/cuda_tool.sh`, logs its actual path and version, and does not load or install its CUDA environment into the Python process. `NSYS_NVTX_PROFILER_REGISTER_ONLY=0` permits the producer's plain-string PyTorch NVTX range. Profiling uses CUDA and NVTX only, no sampling or CPU context switches, starts at `attn_start`, and stops at its end.

The child command is the existing `triattn_bench.py ncu --kernel sm90-fab1-n8-pv --real-target L1 --real-size natural --real-node starting --out DIR/operation.json`, without `--launches`. Here `ncu` names the reusable operation producer. No Nsight Compute executable runs. The producer warms once, clones and resets outside NVTX, and synchronizes inside `measured/attn_start`. Its JSON is not evidence that Nsight Compute ran.

Each job uses a fresh `nsys_jJOB` folder, with an optional existing wrapper run tag. Existing folders are refused, including on restart. Workload arguments, row overrides, shared-node overrides and restarts are refused. The pinned CuTe file check, clean expected commit, card guard, cache isolation, node-sharing check, one-second monitor and provenance records follow `aa` safety checks.

## Retained records and limits

Keep `operation.nsys-rep`, `operation.sqlite`, `operation.json`, `profile.log`, `export.log`, `nsys_version.txt`, `trace_check.txt`, `trace_summary.json`, `job.txt`, `runs.tsv` and `monitor/` together. Both profile and SQLite export disable overwrite. Missing or empty outputs, tool/process/export errors, log-write failures and monitor/link failures stop the stage. There is no retry or fallback.

After successful export and monitor stop, the wrapper runs the read-only SQLite acceptance reader and requires both a successful reader/log pipeline and a nonempty summary:

```bash
"$PY" "$REPO/benchmarks/accuracy/triattn_trace.py" "$DIR/operation.sqlite" "$DIR/operation.json" \
  --job "$JOB" --commit "$TRIATTN_EXPECT_COMMIT" --bus "$SF_CARD_BUS" \
  --out "$DIR/trace_summary.json" 2>&1 | tee "$DIR/trace_check.txt"
```

`DESCRIPTIVE_TRACE_ONLY` means the reader accepted trace structure, operation provenance, launch coverage and synchronization, not output accuracy or whole-model performance. The final device or context synchronization must return success on the range's thread, inside the range and after the last GPU activity. Exact API names and their numeric `_vNNNN` suffixes are supported. The accepted call is retained as `final_synchronization` in the summary. The summary separates summed kernel durations, interval unions and the NVTX wall-time window. Summed durations can overlap. Family fractions of the kernel sum and NVTX window have different denominators. Time without recorded GPU activity is not automatically CPU overhead. Unknown kernels remain explicit. Keep profiled durations separate from unprofiled timings and do not infer native speed or accuracy from this trace.

If capture and export succeeded but the reader failed, preserve the original failure. Diagnose the saved SQLite before considering another GPU run. A corrected reader can inspect that export with the command above and a new output filename. Record the reader revision separately from the captured commit, and keep the original job's failed scheduler status.
