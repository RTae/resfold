# Natural L1 A/A timing pilot

This pilot measures repeated wall times of the **same** CuTe triangle-attention operation, not an INT8 candidate.
It changes no kernel and establishes neither prediction accuracy nor a speedup. The
[INT8 campaign](README-triattn-int8.md) still needs its operation, task-accuracy and deployment gates.

`triattn_aa.py` produces scalar records. `../accuracy/triattn_aa_gate.py` reads them independently.
`triattn_job.sh aa` owns the guarded job. Previous native-clock failures and existing CSV readers stay unchanged.

## Install

Use the [pinned CuTe environment](README.md#install), without an upgrade during this comparison. Follow the
[cluster instructions](../README.md#run-on-slurm) for placement and approval. No new dependency is needed.

## How to run

### Preprocess data

Reuse the original pinned L1/7uxt seed-1 batch and chemical component file. Do not regenerate features or hashes.
`benchmarks/run/triattn_capture.py:35-46` specifies the input and independent digest. The operation has 1,872 real
tokens. Capture keeps its prepared 2,048-token bucket, then removes only verified trailing invalid padding.
It captures starting attention at pass 3, layer 36. No synthetic substitute or biological crop is used.

### Run

1. From the tested development checkout, set the approved current commit and output root, then print the plan.
   The dry run writes nothing and performs no GPU work. The commit must already be owner-approved and tested.

   ```bash
   export BOLTZ_CP_REPO=$PWD
   export SF_NODE=fuse2 SF_CARD=h100
   export SF_PY=/mnt/fuse4_data/tae/venvs/streamfold-cute020-py312-20261028/bin/python
   export TRIATTN_ROOT=/mnt/fuse4_data/tae/runs/output/triattn_aa_L1
   export TRIATTN_EXPECT_COMMIT=$(git -C "$BOLTZ_CP_REPO" rev-parse HEAD)
   TRIATTN_DRY_RUN=1 bash "$BOLTZ_CP_REPO/benchmarks/kernels/triattn_job.sh" aa
   ```

2. Before a submission, read the all-user node queue and quota, reserve 20 GPU-minutes and get owner approval.
   Derive the card prefix locally with:

   ```bash
   uv run python benchmarks/cluster/node_cards.py head --node fuse2 --card h100 --mem 96G
   ```

   For submission set `BOLTZ_CP_REPO=/home/tae/boltz-cp`. Use that prefix and the remaining environment above to
   submit `triattn_job.sh aa` as the cluster guide describes.
   Set `--time=00:20:00` and `--no-requeue`. Submit one job with one GPU, never an automatic retry.
   The runtime guard requires fuse2's H100 at D8:00.0, the exact clean commit, environment hash checks and no other
   running job of ours on the node. Shared-node overrides, timing/size arguments and output overrides are rejected.
   Use a fresh job folder. The fixed input needs no target flags.

3. Read the scalar artifacts from the new `aa_j` job directory under `TRIATTN_ROOT`.
   It holds `aa.json`, an incrementally flushed `aa.jsonl`, `aa_verdict.json`, `aa.log`, `runs.tsv`, `job.txt`
   and monitor records. No activations or weights are serialized. A failed process, missing record, monitor/link
   failure or unresolved reader verdict makes the job nonzero. A partial journal is diagnostic, never acceptance.

## Benchmark

### Timing method

The operation uses BF16, head dimension 32 and band size 128. A and B use the same `sm90-fab1-n8-pv` adapter instance,
implementation, input and settings. GPU clock, power and persistence settings are not changed.

Capture, compilation, an untimed actual-kernel profiler check and finite/bit checks precede warm-up. Warm the full
real operation for at least 60 seconds, then call A/B/B/A without timing. Measure eight paired rounds, AB then BA
alternately, with a 30-second sustained stretch per arm. Reset the working input, clear diagnostic history and
synchronize before each timer. Include projections, bias staging, masks, attention, output writes and final CUDA
synchronization in the monotonic wall time. Keep the original input unchanged.

There are no correctness copies or profiler calls between stretches. Check the final output after all stretches.
Write per-call reset/timing boundaries, resolved order, position, predecessor, unique stretch ID, requested/actual
duration, overrun, full provenance and UTC offset. Flush the scalar journal after each completed stretch.

This differs intentionally from the older CUDA-event protocol and its synthetic warm-up. Do not combine their
measurements. Repeatable wall time under varying clocks is not evidence of fewer instructions or cycles.

### Acceptance

`PROTOCOL` in `benchmarks/accuracy/triattn_aa_gate.py` fixes these settings; each record stores its SHA-256.
The reader rejects changed settings, incomplete runs, mismatched identity, missing checks, nonfinite values,
invalid reset/timing boundaries and absent or overlapping stretches. Timestamp arithmetic allows 2 microseconds
of round-off. Final stretch bookkeeping may take at most 10 milliseconds after its last synchronized call.

All 16 stretches must run for at least 30 seconds and contain at least 20 calls. At most the final call's reset and
execution, plus bounded bookkeeping, may overrun. Keep every call. Performance conditions are:

- Each stretch's last-half versus first-half median time differs by at most 2%. Its interpolated p95/p05 ratio is
  at most 1.05, so equal medians alone cannot hide large oscillation.
- Across eight rounds, each arm's largest/smallest stretch-median ratio is at most 1.02. Its median of the last
  four rounds versus the first four differs by at most 2%. Report median, count and min/max spread.
- Each paired median A/B ratio is in [0.98, 1.02]. The geometric mean and its two-sided 95% Student-t interval on
  eight paired log ratios must lie wholly inside that interval. Pairs, not calls, are the statistical units.
  This small pilot assumes the paired-log model and does not establish general statistical equivalence.
- Repeat the timing decision after dropping the first call from every stretch. Both decisions must pass.

Join one-second telemetry using the run's explicit UTC offset and exact stretch boundaries. Each stretch needs at
least 20 samples, a sample within three seconds of each edge, and no gap over three seconds. Bus and UUID must match.
SM MHz, power, power limit and temperature must be valid. Changing power limits or unknown throttle reasons fail.
Only no throttle, GPU-idle bit `0x1` and software power-cap bit `0x4` are allowed. Clock medians in the first and second
halves must differ by at most 2%. Report full clock range, power, temperature, reasons and paired clock ratios.
Clock range is descriptive here, not a replacement pass for the old 2% clock-span gate. No sampled-clock proxy is
independent cycle evidence.

Outcomes: `CALIBRATED_L1_PILOT_ONLY` (exit 0), `UNRESOLVED` (exit 3), or `INVALID` (exit 2). A pass applies only to
this L1 starting-node control in this job. It authorizes no optimization claim or further job. Keep the terminal
scheduler state, runtime and restarts before releasing a reservation. Missing accounting stays reserved.

Re-read copied scalar records locally. From the copied job directory, set `MONITOR` to its saved GPU CSV path
(the filename contains that job's ID), then write a new verdict without overwriting the original:

```bash
uv run python -m benchmarks.accuracy.triattn_aa_gate --record aa.json --monitor "$MONITOR" --out local_verdict.json
```

Do not change thresholds or rerun a failed pilot without a new owner decision.

## Test

Run deterministic producer, reader and shell tests on the development machine:

```bash
uv run pytest tests/accuracy/test_triattn_aa.py tests/accuracy/test_triattn_aa_gate.py tests/accuracy/test_triattn_job.py -q
```

These CPU checks prove record and orchestration behavior, not GPU stability, attention accuracy or model benefit.
