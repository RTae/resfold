#!/usr/bin/env bash
# Reuse the cluster timing/isolation support with the native Tier 2 launch path.
set -euo pipefail
ROOT=${BOLTZ_CP_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
export BOLTZ_CP_REPO="$ROOT" TIMING_CLUSTER=fuse
export TIMING_GATE="$ROOT/benchmarks/tier2/ceiling.sh" TIMING_NATIVE=1
# tier1_timing.sh records each run's exit and goes on, so the smoke filter's exit 2 for a missing folder of the main
# queue's smokes (benchmarks/tier2/smoke_ok.sh) would not fail the job. The job fails here instead, before any run.
[[ -z "${TIER2_MAIN_SMOKE_ROOT:-}" || -d "$TIER2_MAIN_SMOKE_ROOT" ]] || {
  echo "FAIL: TIER2_MAIN_SMOKE_ROOT=$TIER2_MAIN_SMOKE_ROOT is not a folder, so no arm can read its smoke" >&2
  exit 2; }
exec bash "$ROOT/benchmarks/fuse/tier1_timing.sh" "$@"
