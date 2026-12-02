# Independent-row softmax scheduling screen

This is an opt-in BF16 scheduling experiment, not an INT8 kernel or a production default.
It compares `sm90-fab1-n8-pv` with `sm90-fab1-n8-pv-rm` on the guarded fuse2 H100.
The `rm` change computes four independent thread-local maxima before the per-row
updates and exponentials. Each row keeps its original reduction order, arithmetic,
masking and synchronization. The compiler can still produce identical instructions.

## Acceptance sequence

1. Capture existing pinned seed-1 batches at trunk pass 3, layer 36. Use natural
   lengths: 9RVY has 3,708 tokens and L1 has 1,872 tokens. Check both starting and
   ending attention. Internal masks remain intact. Captures may originate from
   padded trunk buckets, but the measured operation uses the natural token count.
2. Run each complete operation ten times and once under kernel-name profiling.
   Compare the entire output grids as raw BF16 bits, including signed zeros.
   Reject nonfinite outputs, a changed output, failed waits or fence timeouts.
   Require the actual folded-mask build and the expected full-band and tail launches.
3. Export the actual compiled full-band and tail cubins and inspect their resources.
   Reject spills, missing resources or an increase in candidate registers, stack,
   static shared memory or local memory. Keep ordered SASS instruction hashes to
   distinguish a changed schedule from identical generated instructions.
4. Calibrate the current control with the unchanged A/A protocol in this same job
   and process on L1 starting attention. Then warm each A/B arm for at least 60
   seconds and run untimed ABBA calls. Measure eight alternating AB/BA rounds,
   each with two sustained 30-second stretches. Reset the pair grid outside each
   synchronized wall-clock interval. The timed operation includes staging, all
   bands, output projection and residual update. Compilation and profiling are untimed.
5. Apply the same clock, ordering, telemetry and within-arm stability checks to the
   paired record. Report all calls and the sensitivity to dropping each stretch's
   first call. A promising screen needs a speed ratio confidence interval entirely
   above 1.02 and a separation outside the range of the eight arm medians, with
   both sensitivity calculations passing. Ratios mean times as fast as.

`PROMISING_L1_SCREEN_ONLY` does not establish a model-level improvement. The screen
covers one seed and one pass/layer. It does not measure task accuracy, a memory
ceiling, energy savings or whole-model latency. The final timed outputs are checked,
not every intermediate output of every timed call. A candidate needs the larger
natural 7,776-token input and paired whole-model validation before adoption.
No fresh float32-reference or task-accuracy score is produced by this screen. Its
accuracy requirement is exact equality to the current BF16 operation, not a relaxed
error tolerance. The independent INT8 accuracy and task gates remain unchanged.

## Run the bounded screen

Use the card table and placement rules in [the cluster README](../cluster/README.md).
Read the all-user node queue first. Set the exact tested and published commit, use
one unrestarted job and keep caches and records off `/home`. The wrapper checks
node isolation and the installed CuTe environment. It does not install tools or
change GPU clocks. The following is an example submission, not authorization to run:

```bash
COMMIT=$(git rev-parse HEAD)
SHORT=$(git rev-parse --short=8 HEAD)
sbatch --parsable --no-requeue -p Star --nodelist=fuse2 --gres=gpu:H100:1 \
  --mem=96G --cpus-per-task=8 --time=00:40:00 \
  --job-name=rm-screen --comment="$SHORT-rm-screen" \
  --chdir=/home/tae/boltz-cp \
  --output=/mnt/fuse4_data/tae/runs/logs/rm-screen-%j.log \
  --export=ALL,SF_NODE=fuse2,SF_CARD=h100,BOLTZ_CP_REPO=/home/tae/boltz-cp,SF_PY=/mnt/fuse4_data/tae/venvs/streamfold-cute020-py312-20261028/bin/python,TRIATTN_EXPECT_COMMIT="$COMMIT",TRIATTN_ROOT=/mnt/fuse4_data/tae/runs/output/triattn_schedule,TRIATTN_REAL_SUMS=/mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/SHA256SUMS \
  /home/tae/boltz-cp/benchmarks/kernels/triattn_job.sh schedule
```

The output directory is `<TRIATTN_ROOT>/<8-character-commit>-rm-screen`. It must not
exist. The fixed workload accepts no size, kernel, seed or sharing overrides.
`TRIATTN_REAL_SUMS` is an independent manifest for 9RVY, not a digest generated from
the input under test. L1 retains its built-in pin. To inspect commands without writes,
set `TRIATTN_DRY_RUN=1` and invoke the same wrapper locally with the required environment.

## Baseline diagnostic

Set `TRIATTN_SCHEDULE_MODE=baseline` with the same submission to run the current
control alone. Nothing is timed and the candidate never runs. For each of the four
fixed cases it runs ten ordinary calls, one profiled call and one separate call that
compares each band with our Triton kernel (`max_abs_diff_ours`). The record keeps the
fence-timeout count of every band of every call and the barrier-wait failures. A
timeout is recorded, not a stop, so all four cases are reported. Inconsistent band
counters, a wrong mask build or a changed input still stop the run.

The output directory is `<TRIATTN_ROOT>/<8-character-commit>-rm-baseline`. The
wrapper runs no timing gate for this mode. `all_clean` is true only when every case
is finite, bit-repeatable, has zero fence timeouts in its ordinary and profiled calls,
has zero barrier-wait failures and has a finite reference difference. The reference
call's own timeout count is reported but not gated, because its extra work changes the
spacing between launches. A clean baseline is required before the paired screen is
rerun. It is not accuracy against an experimental structure or a speed result.

## Fence detail diagnostic

Set `TRIATTN_SCHEDULE_MODE=detail` to run the baseline diagnostic plus build
`sm90-fab1-n8-pv-fd`. Change `fd` keeps the control's fence loop, memory ordering,
barriers and first timeout count unchanged. After a wait has already crossed the
20 µs deadline, it adds three counts: whether the previous wave was still short at
the last poll, how many blocks it was short by, and the wait's nanoseconds. The FD
build runs right after each ordinary control call and once profiled, on the same
input. Its output bits must equal the control's. Its first count must equal its own
fence-timeout count, and inconsistent counts stop the run.

The output directory is `<TRIATTN_ROOT>/<8-character-commit>-fence-detail`. Nothing is
timed, the wrapper runs no timing gate, and the FD build is never a speed candidate.
Its extra atomics run only after a late wait, so its own timeout counts may differ
slightly from the control's. Compare its split, not its totals, with the control.

## Fence timeline diagnostic

Set `TRIATTN_SCHEDULE_MODE=timeline` to run five untimed control/trace pairs for
each of the same four fixed cases. Use one unrestarted job capped at 20 minutes.
The trace build `sm90-fab1-n8-pv-tl` samples each producer just before it signals
its wave. It records each wait's original start and last-poll state after the
loop. It does not change the deadline, counter operations or barrier order.
Changed output bits, failed barrier waits, or incomplete/inconsistent traces stop
the diagnostic. The row-max candidate does not run.

The output folder is `<TRIATTN_ROOT>/<8-character-commit>-fence-timeline`. The
JSON and journal report signed nanoseconds past 20 µs, per call and band, from
the latest producer signal minus the wait start and the deadline. They report the
percentiles separately for all timeouts and those still short at the last poll.
The per-cell `binary/timeline-*.npz` files keep the raw samples, indexed by pair
and band with planes `signal_ns`, `wait_start_ns` and `wait_code`. Code 0 means no
timeout, 1 means complete at a late poll, and higher values are 1 plus the missing
blocks. Unused slots are -1. The trace measures the instrumented build's producer
signal times, not when peers see the counter increment or how a longer deadline
would change subsequent waves. Use the control counts to check for perturbation.
There is no speed result or timing verdict.

## Records and failures

- `schedule.jsonl` is the flushed progress journal. A failed run preserves it.
- `schedule.json` contains four correctness cells, paired binary/resource records,
  a genuine current A/A record and the separate A/B record.
- `schedule_verdict.json` contains validity, timing sensitivity and the limited verdict.
- The wrapper records one-second GPU telemetry, environment identity and link checks.
- `binary/` contains kernel code only. Never copy or publish weights or activation captures.

Read an existing record without rerunning a GPU workload:

```bash
uv run python benchmarks/accuracy/triattn_schedule_gate.py \
  --record /absolute/run/schedule.json --monitor /absolute/run/monitor.csv \
  --out /absolute/run/new-verdict.json
```

The reader refuses to overwrite its output. Invalid evidence exits 2. Unresolved
stability exits 3. `NO_GAIN` and `PROMISING_L1_SCREEN_ONLY` exit 0. The wrapper maps
reader failures to its existing invalid/unresolved exit codes. A failed scheduler
record remains a failure even if a later reader can recover saved evidence.

## Compare fence deadlines on the control

Set `TRIATTN_SCHEDULE_MODE=deadline` for the separate control-only trial. It compares
`sm90-fab1-n8-pv` at 20 µs with `sm90-fab1-n8-pv-d35` at 35 µs. It uses both
orientations of natural 9RVY (3,708 tokens), with no instrumentation build. It does
not run L1 or the row-max candidate, set a production policy, or invoke the screen gate.

For each orientation, two untimed calls per arm warm both builds and establish the
finite BF16 control output. Each of 12 timed rounds runs an adjacent 20/20 µs pair
for local measurement noise and an adjacent 20/35 µs pair for the comparison. Even
rounds reverse the order of all four calls. Synchronized wall times include the whole
triangle-attention operation, but exclude the input reset, counter reads and output
comparison. The journal holds every timing and band's fence count. All calls must
use the folded mask, match the control output bit for bit and report no barrier-wait
failures. Fence timeouts in either arm are recorded, not hidden or treated as a
producer error. Records and compiled resources go into `<commit8>-fence-deadline`.

Compare the median paired time change and its spread in each orientation against
the same-job control/control spread and check the GPU's clock and link samples. A
difference inside that spread is unresolved. This measures the operation, not the model.

## Diagnose the last band at 35 µs

Set `TRIATTN_SCHEDULE_MODE=tail-detail` to compare `sm90-fab1-n8-pv-d35` with
`sm90-fab1-n8-pv-d35-fd` on natural 9RVY ending attention only (3,708 tokens).
Use one unrestarted job capped at 20 minutes. Both builds retain the 35 µs trial
deadline. The diagnostic build records the last-poll state only after a timeout,
using the same counters as FD. It does not change production or run the row-max
candidate, a profiler, or the timing gate.

Warm each arm twice, then run 64 untimed pairs with alternating arm order. Record
every band's count and require finite bit-identical outputs, zero barrier-wait
failures and matching per-band timeout and detail counts. The summary includes
only the last 124-row band after warm-up. Its two classes are still short at the
last poll and complete at the last poll. Neither class tells when the final block
signaled relative to the deadline. Only the diagnostic build can classify its own
misses. Use the uninstrumented counts to check reproduction and look for a change
caused by the counters. If there are no diagnostic misses, there is no split to
interpret. Read the JSON, journal and compile records in `<commit8>-fence-tail-detail`.

## Compare wave orders at 20 µs

Set `TRIATTN_SCHEDULE_MODE=wave-order` for an opt-in comparison of the `(14, 8)`
control `sm90-fab1-n8-pv` and the `(11, 10)` trial `sm90-fab1-n8-pv-o11x10`.
The four fixed cells are starting and ending attention for natural 9RVY (`N=3708`)
and natural L1 (`N=1872`). Both arms use four BF16 heads of dimension 32, band
width 128, and the same 20 µs fence. Only the wave order differs. Kernel code,
launch and staging paths, and precision are unchanged.

In each cell, warm up in ABBA order (control, trial, trial, control). Then run
12 untimed pairs, reversing the order each round. Every call must use the
folded mask, produce finite output with matching bits, and report zero
barrier-wait failures. Record every call's per-band counts. Export compiled
resources once per cell and verify that both arms use the same compiled binaries.

Read the JSON, journal and binary records in `<TRIATTN_ROOT>/<commit8>-fence-wave-order`.
Compare the full-band and tail counts separately. A reduced count is not a
pass: the trial needs zero misses in every call. This mode does not invoke or
change the screen gate, select a production policy, or measure speed.
