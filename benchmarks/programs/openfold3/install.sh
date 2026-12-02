#!/usr/bin/env bash
# Explicit preparation only. Use the pinned upstream lock and editable source.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"${SOURCE_PYTHON:-python3}" - "$SF_REPO_ROOT" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.tier2_reference.sources import activate_source
print(activate_source("openfold3", Path(sys.argv[1])))
PY
"${PIXI:-pixi}" install --frozen --manifest-path "$OF3_SRC/pixi.toml" \
    --environment "$OF3_PIXI_ENV"
