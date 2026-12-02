"""The setup that the official AlphaFold 3 reference scripts of this folder share.

Each script runs official AlphaFold 3 (the ``alphafold3`` submodule,
revision c0f97ed, Apache 2.0) on CPU with the float32 policy and writes the ``.npz`` files that the
parity tests read. Run each script as a file from the repository root on fuse, so that Python puts this
folder on ``sys.path`` and ``import _common`` works::

    cd /home/tae/boltz-cp && JAX_PLATFORMS=cpu \\
        /home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python tools/parity/af3/<group>.py [args]

Run order: ``features.py`` first, because ``evoformer.py``, ``diffusion.py``, ``heads.py`` and
``model.py`` read its batches. Then ``trunk.py``, ``evoformer.py``, ``diffusion.py``, ``heads.py`` and
``model.py``, in any order.

Environment variables:

- ``AF3_MODEL_DIR``: the weights directory, default ``/mnt/fuse4_data/tae/weights/af3``.
- ``STREAMFOLD_AF3_REFERENCE_DIR``: the reference root that the scripts read their inputs from,
  default ``/mnt/fuse4_data/tae/streamfold-reference``.
- ``STREAMFOLD_AF3_REFERENCE_OUT``: the root that the scripts write to, default the reading root. A
  test run can then write elsewhere and still read the stored inputs.

A script writes group ``<group>`` to ``<write root>/<group>/`` and reads another group's files from
``<read root>/<group>/``.
"""

import os
import time

import numpy as np
from alphafold3.model import model_config
from alphafold3.model import params as af3_params

WEIGHTS = os.environ.get("AF3_MODEL_DIR", "/mnt/fuse4_data/tae/weights/af3")
REFERENCE_DIR = os.environ.get("STREAMFOLD_AF3_REFERENCE_DIR", "/mnt/fuse4_data/tae/streamfold-reference")
OUT_DIR = os.environ.get("STREAMFOLD_AF3_REFERENCE_OUT", REFERENCE_DIR)
GC = model_config.GlobalConfig(bfloat16="none", flash_attention_implementation="xla")

_RAW = None


def raw_params():
    """The official parameters as ``get_model_haiku_params`` returns them, loaded once."""
    global _RAW
    if _RAW is None:
        start = time.time()
        _RAW = af3_params.get_model_haiku_params(WEIGHTS)
        print(f"loaded weights in {time.time() - start:.1f} s", flush=True)
    return _RAW


def reference_path(group, name):
    """The stored file ``<name>.npz`` of ``group`` under the reading root."""
    return os.path.join(REFERENCE_DIR, group, f"{name}.npz")


def savez(group, name, /, **arrays):
    """``np.savez`` of ``arrays`` to ``<name>.npz`` of ``group`` under the writing root."""
    directory = os.path.join(OUT_DIR, group)
    os.makedirs(directory, exist_ok=True)
    np.savez(os.path.join(directory, f"{name}.npz"), **arrays)
