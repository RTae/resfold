#!/bin/bash
# Run one official AF3 or StreamFold length search in a ja GPU job.
# Reuse checked inputs with --no-prepare. Commands and options: README.md.
set -euo pipefail

ARM="${1:-}"
[[ "$ARM" =~ ^(C|C-docker|D|E|E-docker|T1-docker|T2-docker|T3-docker|T1-E-docker|S|S-recompute|S(-recompute)?-offload-[a-z0-9-]+|S-recompute-exact|S-auto)$ ]] || {
  echo "usage: ceiling_gate_ja.sh ID [ceiling_probe.py flags], where ID is an official or StreamFold" \
    "configuration of ceiling_probe.py"
  exit 2; }
shift

CODE_REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
HOME_REPO=/home/tae/boltz-cp        # the AF3 checkout and its environment live here
AF3_REPO="${AF3_REPO:-$HOME_REPO/benchmarks-models/alphafold3}"
DRIVER="$CODE_REPO/benchmarks/fuse/ceiling_probe.py"
RUN_ROOT="${CEILING_RUN_ROOT:-/home/tae/run/ceiling_$(date +%Y%m%d)}"

[[ -n "${SLURM_JOB_ID:-}" ]] || {
  echo "FAIL: submit with sbatch. The driver sizes each probe from the job's time limit."; exit 1; }
[[ -f "$DRIVER" ]] || { echo "FAIL: no driver at $DRIVER"; exit 1; }

# every job names its commit, and a modified tracked file breaks that name
COMMIT=$(git -C "$CODE_REPO" describe --always --dirty --abbrev=7)
MODIFIED=$(git -C "$CODE_REPO" status --porcelain --untracked-files=no | wc -l)
echo "== git $COMMIT, $MODIFIED modified tracked files"
if (( MODIFIED > 0 )); then
  git -C "$CODE_REPO" status --porcelain --untracked-files=no
  [[ "${CEILING_ALLOW_DIRTY:-0}" == 1 ]] || {
    echo "FAIL: modified tracked files. Commit or discard them, or set CEILING_ALLOW_DIRTY=1."
    exit 1; }
fi
if [[ -n "${CEILING_COMMIT:-}" ]]; then
  WANT=$(git -C "$CODE_REPO" rev-parse --verify --quiet "${CEILING_COMMIT}^{commit}") || {
    echo "FAIL: $CEILING_COMMIT is not a commit in $CODE_REPO"; exit 1; }
  [[ "$WANT" == "$(git -C "$CODE_REPO" rev-parse HEAD)" ]] || {
    echo "FAIL: the checkout is on $COMMIT, not the gate commit $CEILING_COMMIT"; exit 1; }
fi

# gpu_env.sh's ja branch: $SF_DATA=/home/tae/sf_data, $PY the StreamFold venv, $STREAMFOLD_AF3_WEIGHTS, and
# the Triton cache. The torch wheel brings its own CUDA libraries there.
SF_REPO="$CODE_REPO"
set +u
source "$SF_REPO/benchmarks/cluster/gpu_env.sh"
set -u
EXTRA=(--code-repo "$CODE_REPO" --af3-repo "$AF3_REPO" --run-root "$RUN_ROOT" --csv ""
       --model-dir "$(dirname "$STREAMFOLD_AF3_WEIGHTS")" --inputs-dir "$SF_DATA/inputs")
[[ -x "$AF3_REPO/.venv/bin/python" ]] || { echo "FAIL: no uv environment at $AF3_REPO/.venv"; exit 1; }
export PYTHONPATH="$AF3_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
case "$ARM" in
  S*)
    unset PYTORCH_CUDA_ALLOC_CONF
    EXTRA+=(--streamfold-python "$PY")
    echo "node=$(hostname) job=$SLURM_JOB_ID streamfold python $PY"
    ;;
  *)
    # as ceiling_gate_fuse.sh: the AF3 folder must be its own git checkout (a submodule), not an empty
    # folder inside the parent repository, because its commit names the input caches
    AF3_TOP=$(git -C "$AF3_REPO" rev-parse --show-toplevel 2>/dev/null) || AF3_TOP=
    [[ -z "$AF3_TOP" ]] || AF3_TOP=$(cd "$AF3_TOP" 2>/dev/null && pwd -P) || AF3_TOP=
    AF3_REAL=$(cd "$AF3_REPO" 2>/dev/null && pwd -P) || AF3_REAL=
    [[ -n "$AF3_TOP" && "$AF3_TOP" == "$AF3_REAL" ]] || {
      echo "FAIL: no AF3 checkout at $AF3_REPO (git's top level there: ${AF3_TOP:-none})"; exit 1; }
    # the driver strips every XLA_* and TF_* variable and sets the configuration's own for each probe
    unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR TF_GPU_ALLOCATOR \
      TF_FORCE_UNIFIED_MEMORY JAX_PLATFORMS
    export XDG_CACHE_HOME=/home/tae/cache/xdg
    export TRITON_CACHE_DIR="/tmp/tae_triton_${SLURM_JOB_ID}"
    mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"
    trap 'rm -rf "$TRITON_CACHE_DIR"' EXIT
    CPUS="${SLURM_CPUS_PER_TASK:-8}"
    export OMP_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" \
      NUMEXPR_NUM_THREADS="$CPUS"
    EXTRA+=(--allow-non-h100)
    echo "node=$(hostname) job=$SLURM_JOB_ID af3=$(git -C "$AF3_REPO" rev-parse --short=12 HEAD)"
    ;;
esac

nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q A100 || {
  echo "FAIL: this script runs on ja's A100, and Slurm gave another GPU"; exit 1; }

mkdir -p "$RUN_ROOT"
# The records of the audit of 2026-10-02 (job_monitor.sh): the card, its link, clocks, power and temperature,
# and the node's jobs and free host memory. A timing job that runs this script already samples, so it starts none.
MONITOR=0
if [[ -n "${SF_MONITOR_DIR:-}" ]]; then
  . "$CODE_REPO/benchmarks/cluster/job_monitor.sh"
  sf_monitor_start "$SF_MONITOR_DIR"
  MONITOR=1
fi
DRIVER_PY="${CEILING_DRIVER_PYTHON:-python3}"      # standard library only, any Python 3.9+
echo "== $DRIVER_PY ceiling_probe.py --arm $ARM $*"
set +e
# as in ceiling_gate_fuse.sh: the driver runs in the background so a SIGTERM reaches the trap during wait,
# and later flags in "$@" (--inputs-dir, --csv) override EXTRA's
"$DRIVER_PY" "$DRIVER" --arm "$ARM" "${EXTRA[@]}" "$@" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' TERM
wait "$pid"
rc=$?
while (( rc > 128 )) && kill -0 "$pid" 2>/dev/null; do
  wait "$pid"
  rc=$?
done
set -e
if [[ "$MONITOR" == 1 ]]; then sf_monitor_stop; fi
echo "== driver exit $rc (0 done, 2 bad arguments or CSV, 5 stopped by SIGTERM, 6 control gave no peak," \
  "7 --require-fit and a probe did not fit)"
exit "$rc"
