#!/usr/bin/env bash
# Run `streamfold run ARGS...` inside a Slurm job. Details: benchmarks/README.md
set -euo pipefail
: "${SF_REPO:?add SF_REPO=CHECKOUT to the export list of the job: Slurm runs a spooled copy of this script}"
set +eu
# shellcheck source=/dev/null
source "$SF_REPO/benchmarks/cluster/gpu_env.sh"   # checks the card, sets PY, the weights and the caches
set -eu
: "${PY:?gpu_env.sh sets PY, the Python of the job checkout}"
exec "$PY" -m src.cli run "$@"
