#!/usr/bin/env bash
# Run within an already allocated CUDA job. Never submits or downloads assets.
# The wrapper disables MSA/template servers and uses the prepared OpenBind weights.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
if [[ $# -eq 1 && "$1" == --help ]]; then
    exec "$OF3_PYTHON" "$SF_REPO_ROOT/tools/openfold3_reference/model.py" --help
fi
if [[ $# -lt 3 || "$3" != -- ]]; then
    echo 'Usage: launch.sh REPORT.json OUTPUT_DIR -- --query-json INPUT.json [native flags]' >&2
    exit 2
fi
REPORT=$1
OUTPUT=$2
shift 3
mkdir -p "$OF3_CACHE_DIR"
exec "$OF3_PYTHON" "$SF_REPO_ROOT/tools/openfold3_reference/model.py" \
    "$REPORT" "$OUTPUT" -- "$@"
