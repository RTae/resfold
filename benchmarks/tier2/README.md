# Native and port launchers

These shell entry points reuse the shared length driver and timing support; they do not load a second model.
Use the [benchmark guide](../README.md) for new measurements and the
[native-tool guide](../../tools/tier2_reference/README.md) for conversion, queue writers and collection.

## Install

Use the existing environments in [programs](../programs/) and the [Slurm setup](../README.md#where-the-code-runs).
Set `BOLTZ_CP_REPO` to the job checkout. Keep input batches, weights, output and caches outside the checkout.
On fuse, keep data and caches off `/home`.

## How to run

### Preprocess data

Convert the checked synthetic inputs with `tools/tier2_reference/inputs.py`, as the native-tool guide describes.
`CEILING_RUN_ROOT` fixes the output root; native input paths and checkpoint defaults come from the shared driver's
arm registry. A measurement never silently prepares a missing converted input.

### Run

Inside an approved GPU Slurm job, run one supported arm:

```bash
CEILING_COMMIT=$(git -C /home/tae/boltz-cp rev-parse HEAD) BOLTZ_CP_REPO=/home/tae/boltz-cp \
  CEILING_RUN_ROOT=/mnt/fuse4_data/tae/run/native-smoke \
  bash benchmarks/tier2/ceiling.sh Boltz2-cueq --lengths 1024 --no-confirm
```

`ceiling.sh` forwards driver flags unchanged. `CEILING_DRY_RUN=1` bypasses job setup;
also pass `--dry-run --fake-ceiling` to keep the driver non-computing.
`tools/tier2_reference/ceiling.py --help` lists arm IDs and driver options.
`CEILING_COMMIT`, `CEILING_GPU`, `CEILING_DRIVER_PYTHON` and `SF_MONITOR_DIR` retain their shared meanings.
The real launch checks the checkout and uses the existing card guard and program-specific environments.

## Benchmark

### Smoke and identity gates

| Entry point | Input and decision |
|---|---|
| `smoke_ok.sh ARM` | `TIER2_SMOKE_ROOT`; require ARM and the Boltz-2 control to fit, or every arm of `TIER2_SMOKE_GROUP` |
| `port_ok.sh ARM` | `TIER2_PORT_SMOKE_ROOT` plus `TIER2_PORT_PAIR` or `TIER2_PORT_GROUP`, never both; require fitting smokes and exact saved-output identity |
| `timing.sh N REPEATS ARM` | Delegate to shared alternating cold/warm timing with native settings and `TIMING_GATE=ceiling.sh` |
| `switch_next.sh bisect\|confirm LABEL KNOWN_FAIL ARM` | Continue a recorded search, then optionally probe above one precision switch |

Arm groups use `+`, not commas, in Slurm exports. `TIER2_MAIN_SMOKE_ROOT` selects prior main-queue smokes.
A native smoke fits only when its last 1024-token row for `ARM-fresh` says `fit`.
A missing or failing smoke leaves the arm out, not a successful measurement.
The gate helpers return 0 to run, 1 to skip and 2 for bad configuration; `ceiling.sh` converts a skip to a clean no-work exit.
Port groups list store mode first. A store/recompute mismatch skips the port; an offload mismatch skips offload arms.
`TIER2_PORT_PYTHON` selects the comparer environment.

`SWITCH_POINTS` and `SWITCH_PROBES` pair `+`-separated lengths. Only a memory failure in the 384-token window
below a probe can trigger it; the extra record goes to `CEILING_RUN_ROOT/switch`, never into the original bracket.
Without those variables, the launcher only continues the search. Time limits and cancellations are not OOM.

## Test

Inspect argument forwarding locally without a GPU:

```bash
CEILING_DRY_RUN=1 BOLTZ_CP_REPO="$PWD" CEILING_RUN_ROOT=runs/native-dry-run \
  bash benchmarks/tier2/ceiling.sh Boltz2-cueq --dry-run --fake-ceiling 2048 --lengths 1024 --no-confirm
```

These dry runs submit no jobs and prove no GPU accuracy, memory or time result.
