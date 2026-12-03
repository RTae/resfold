# Configure the job environment after validating its GPU selection.

. "$(dirname "${BASH_SOURCE[0]}")/card_guard.sh"
if [[ -d /mnt/fuse4_data/tae ]]; then   # fuse: /home is full, so data and caches live on the mount
  source /home/spack/spack/share/spack/setup-env.sh >/dev/null 2>&1
  # The one place that names spack's CUDA of the jobs on fuse. Every other script that loads, unloads or looks it
  # up reads SF_SPACK_CUDA. cuda_tool.sh reads this line when the variable is not set, so keep its form.
  export SF_SPACK_CUDA=cuda@12.9.0
  spack load "$SF_SPACK_CUDA" >/dev/null 2>&1
  export SF_DATA=${SF_DATA:-/mnt/fuse4_data/tae}
  export STREAMFOLD_AF3_WEIGHTS=${STREAMFOLD_AF3_WEIGHTS:-$SF_DATA/alphafold3-weights/af3.bin.zst}
  # The preview2 checkpoint and the native OpenFold3 0.4.3 dumps of tools/parity/openfold3/ (fuse only)
  export STREAMFOLD_OF3_WEIGHTS=${STREAMFOLD_OF3_WEIGHTS:-$SF_DATA/weights/bench_v2/openfold3/of3-p2-155k.pt}
  export STREAMFOLD_OF3_REFERENCE_DIR=$SF_DATA/streamfold-reference-openfold3-p2
  # The Boltz-2 checkpoint and the native Boltz-2 dumps of tools/parity/boltz2/ (fuse only), unless the job sets them
  export STREAMFOLD_BOLTZ2_WEIGHTS=${STREAMFOLD_BOLTZ2_WEIGHTS:-$SF_DATA/weights/bench_v2/boltz2/boltz2_conf.state_dict.pt}
  export STREAMFOLD_BOLTZ2_REFERENCE_DIR=${STREAMFOLD_BOLTZ2_REFERENCE_DIR:-$SF_DATA/streamfold-reference-boltz2}
  SF_INPUTS=$SF_DATA/alphafold3-memory/inputs
else                                    # ja: the torch wheel brings its own CUDA libraries
  export SF_DATA=${SF_DATA:-/home/tae/sf_data}
  export STREAMFOLD_AF3_WEIGHTS=${STREAMFOLD_AF3_WEIGHTS:-/home/tae/alphafold3-weights/af3.bin.zst}
  SF_INPUTS=$SF_DATA/inputs
fi
export SF_REPO=${SF_REPO:-/home/tae/resfold}
# Use the CuTe DSL 4.5.2 / CUDA 13 environment when BACKEND=cute on fuse;
# otherwise reuse the preinstalled CUDA/Triton environment on the cluster unless PY is set.
if [[ -d /mnt/fuse4_data/tae ]] && [[ "${BACKEND:-}" == "cute" || "${RESFOLD_BACKEND:-}" == "cute" ]]; then
  export PY=${PY:-/mnt/fuse4_data/tae/venvs/streamfold-cute020-py312-20261028/bin/python}
else
  export PY=${PY:-/home/tae/boltz-cp/.venv/bin/python}
fi
export TRITON_CACHE_DIR=$SF_DATA/cache/triton-resfold
export STREAMFOLD_AF3_REFERENCE_DIR=$SF_DATA/streamfold-reference
# The venv installs streamfold in editable mode from /home. Import the package from SF_REPO
# instead, so a job runs the code of SF_REPO.
export PYTHONPATH="$SF_REPO${PYTHONPATH:+:$PYTHONPATH}"
# Some environments run on a Python under /home; writing no bytecode keeps jobs out of it.
export PYTHONDONTWRITEBYTECODE=1
batch_for() { echo "$SF_INPUTS/query_only_comparison_n$1_c0f97eda2f1f.pkl.zst"; }
mkdir -p "$TRITON_CACHE_DIR"
cd "$SF_REPO"
