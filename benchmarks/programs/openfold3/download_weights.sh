#!/usr/bin/env bash
# Explicit download only. The upstream setup also prepares its Biotite CCD.
set -euo pipefail
source "$(dirname "${BASH_SOURCE[0]}")/env.sh"
"$OF3_PYTHON" - "$SF_REPO_ROOT" "$OF3_WEIGHTS" <<'PY'
import sys
from pathlib import Path
sys.path.insert(0, sys.argv[1])
from tools.tier2_reference.sources import activate_source
identity = activate_source("openfold3", Path(sys.argv[1]))
import openfold3
if not Path(openfold3.__file__).resolve().is_relative_to(Path(identity["path"]).resolve()):
    raise RuntimeError(f"OpenFold3 imported outside pinned source: {openfold3.__file__}")
from openfold3.setup_openfold import OpenFoldSetupConfig, run_setup
from openfold3.entry_points.parameters import DEFAULT_CHECKPOINT_NAME
run_setup(OpenFoldSetupConfig(
    openfold_cache=Path(sys.argv[2]),
    param_directory=Path(sys.argv[2]),
    selected_parameters=DEFAULT_CHECKPOINT_NAME,
    force_download_parameters=False,
    run_integration_tests=False,
))
PY
