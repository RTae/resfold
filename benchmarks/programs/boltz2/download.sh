#!/usr/bin/env bash
# Optional network action: fetch the released checkpoints and CCD through pinned upstream.
set -euo pipefail
HERE=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
source "$HERE/env.sh" "$@"
[[ $# -eq 4 ]] || { echo "download.sh takes exactly four paths" >&2; exit 2; }
"$VENV/bin/python" - "$SOURCE" "$WEIGHTS" <<'PY'
import inspect
import sys
from pathlib import Path

source = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(source / "src"))
import boltz.main as native

if Path(inspect.getfile(native)).resolve() != source / "src/boltz/main.py":
    raise RuntimeError("Boltz import is outside the pinned submodule")
print("Released confidence checkpoint:", native.BOLTZ2_URL_WITH_FALLBACK)
# Native predict checks boltz2_conf.ckpt, boltz2_aff.ckpt, mols.tar and mols.
native.download_boltz2(Path(sys.argv[2]))
PY
