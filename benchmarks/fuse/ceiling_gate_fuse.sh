#!/bin/bash
# Run one official AF3 or StreamFold length search in a fuse GPU job.
# One process per length; time limits never bound memory. Commands: README.md.
set -euo pipefail

ARM="${1:-}"
[[ "$ARM" =~ ^([CDE]|C-docker|E-docker|E-docker-10x|S|S-recompute|S(-recompute)?-offload-[a-z0-9-]+|S-recompute-exact|S-recompute-samplerbands|S-auto|S-torch-kernels|S-no-graph|S-band64|S-band256|S-band512|T1-docker|T2-docker|T3-docker|T1-E-docker)$ ]] || {
  echo "usage: ceiling_gate_fuse.sh ID [--control] [ceiling_probe.py flags], where ID names the configuration:" \
    "C|C-docker|D|E|E-docker|E-docker-10x|S|S-recompute|S-offload-diffusion|S-recompute-offload-diffusion|S-recompute-exact|S-recompute-offload-whole|S-offload-whole|S-recompute-sampler-bands|S-auto|S-torch-kernels|S-no-graph|S-band64|S-band256|S-band512|T1-docker|T2-docker|T3-docker|T1-E-docker" \
    "(the header names each one)"
  exit 2; }
shift

CODE_REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
HOME_REPO=/home/tae/boltz-cp        # the AF3 checkout and its environment live only here
AF3_REPO="${AF3_REPO:-$HOME_REPO/benchmarks-models/alphafold3}"
MOUNT="${DATA_ENDPOINT_MOUNT:-/mnt/fuse4_data/tae}"
DRIVER="$CODE_REPO/benchmarks/fuse/ceiling_probe.py"
RUN_ROOT="${CEILING_RUN_ROOT:-$MOUNT/run/ceiling_$(date +%Y%m%d)}"
GPU_TYPE="${CEILING_GPU:-H100}"
[[ "$GPU_TYPE" =~ ^(H100|4090)$ ]] || { echo "FAIL: CEILING_GPU is H100 or 4090, not $GPU_TYPE"; exit 2; }

[[ -n "${SLURM_JOB_ID:-}" ]] || {
  echo "FAIL: submit with sbatch. The driver sizes each probe from the job's time limit."; exit 1; }
[[ -f "$DRIVER" ]] || { echo "FAIL: no driver at $DRIVER"; exit 1; }

# stop rule 6: every job names its commit, and a modified tracked file breaks that name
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

EXTRA=()
case "$ARM" in
  S|S-recompute|S-offload-*|S-recompute-offload-*|S-recompute-exact|S-recompute-samplerbands|S-auto|S-torch-kernels|S-no-graph|S-band64|S-band256|S-band512)
    # gpu_env.sh loads CUDA, puts the Triton cache on /mnt, sets $PY to the StreamFold venv, and
    # imports the package from SF_REPO. The driver prepares missing input caches with the AF3
    # checkout's environment, which needs its source on PYTHONPATH. StreamFold never imports it.
    SF_REPO="$CODE_REPO"
    set +u
    source "$SF_REPO/benchmarks/cluster/gpu_env.sh"
    set -u
    unset PYTORCH_CUDA_ALLOC_CONF
    export PYTHONPATH="$AF3_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
    [[ -x "$AF3_REPO/.venv/bin/python" ]] || {
      echo "FAIL: no uv environment at $AF3_REPO/.venv for the input caches"; exit 1; }
    EXTRA=(--streamfold-python "$PY")
    echo "node=$(hostname) job=$SLURM_JOB_ID streamfold python $PY"
    ;;
  C|C-docker|D|E|E-docker|E-docker-10x|T1-docker|T2-docker|T3-docker|T1-E-docker)
    # These configurations do not source gpu_env.sh, so they run its card guard here (SF_REQUIRE_PCI_BUS).
    . "$CODE_REPO/benchmarks/cluster/card_guard.sh"
    # as job 8028: the AF3 checkout's own uv environment.
    # JAX brings its CUDA as pip wheels, so no spack toolkit is loaded.
    # a submodule's .git is a file (since cb322f5; alphafold3/ at the root since 2026-09-28), so ask git, not the file type.
    # An empty submodule folder would name the parent repository, so its top level must be the folder itself.
    AF3_TOP=$(git -C "$AF3_REPO" rev-parse --show-toplevel 2>/dev/null) || AF3_TOP=
    [[ -z "$AF3_TOP" ]] || AF3_TOP=$(cd "$AF3_TOP" 2>/dev/null && pwd -P) || AF3_TOP=
    AF3_REAL=$(cd "$AF3_REPO" 2>/dev/null && pwd -P) || AF3_REAL=
    [[ -n "$AF3_TOP" && "$AF3_TOP" == "$AF3_REAL" ]] || {
      echo "FAIL: no AF3 checkout at $AF3_REPO (git's top level there: ${AF3_TOP:-none})"; exit 1; }
    [[ -x "$AF3_REPO/.venv/bin/python" ]] || {
      echo "FAIL: no uv environment at $AF3_REPO/.venv"; exit 1; }
    [[ "$GPU_TYPE" == H100 ]] || EXTRA=(--allow-non-h100)
    export PYTHONPATH="$AF3_REPO/src${PYTHONPATH:+:$PYTHONPATH}"
    # The driver strips every XLA_* and TF_* variable and sets the configuration's own for each probe,
    # with a fresh compilation cache, CUDA cache and TMPDIR under the probe's folder on /mnt.
    unset XLA_FLAGS XLA_PYTHON_CLIENT_PREALLOCATE XLA_PYTHON_CLIENT_MEM_FRACTION \
      XLA_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR TF_GPU_ALLOCATOR \
      TF_FORCE_UNIFIED_MEMORY JAX_PLATFORMS
    export XDG_CACHE_HOME="$MOUNT/alphafold3-memory/cache/xdg"
    export TRITON_CACHE_DIR="/tmp/tae_triton_${SLURM_JOB_ID}"
    mkdir -p "$XDG_CACHE_HOME" "$TRITON_CACHE_DIR"
    trap 'rm -rf "$TRITON_CACHE_DIR"' EXIT
    CPUS="${SLURM_CPUS_PER_TASK:-8}"
    export OMP_NUM_THREADS="$CPUS" OPENBLAS_NUM_THREADS="$CPUS" MKL_NUM_THREADS="$CPUS" \
      NUMEXPR_NUM_THREADS="$CPUS"
    echo "node=$(hostname) job=$SLURM_JOB_ID af3=$(git -C "$AF3_REPO" rev-parse --short=12 HEAD)"
    ;;
esac

nvidia-smi --query-gpu=index,name,uuid,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q "$GPU_TYPE" || {
  echo "FAIL: this job runs on an $GPU_TYPE (CEILING_GPU), and Slurm gave another GPU"; exit 1; }
# gate §2: fuse2 only after the configuration's N=1024 control reproduces note 1 there
[[ "$(hostname -s)" == fuse1 ]] || \
  echo "WARN: node $(hostname -s), not fuse1. Use it only after this configuration's control passes there."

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
# --csv "" keeps the rows out of the checkout; a later --csv in "$@" overrides it.
# The driver runs in the background so a SIGTERM reaches bash's trap during `wait`. A foreground
# child would let bash exit at once and run its EXIT trap while the driver still records (bash
# 5.2.37 on fuse). The trap forwards the signal and bash waits until the driver has finished.
"$DRIVER_PY" "$DRIVER" --arm "$ARM" --code-repo "$CODE_REPO" --af3-repo "$AF3_REPO" \
  --run-root "$RUN_ROOT" --csv "" "${EXTRA[@]}" "$@" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' TERM
wait "$pid"
rc=$?
# a trapped signal ends `wait` with a status above 128 while the driver still runs
while (( rc > 128 )) && kill -0 "$pid" 2>/dev/null; do
  wait "$pid"
  rc=$?
done
set -e
if [[ "$MONITOR" == 1 ]]; then sf_monitor_stop; fi
echo "== driver exit $rc (0 done, 2 bad arguments or CSV, 4 control failed, 5 stopped by SIGTERM," \
  "6 control gave no peak, 7 --require-fit and a probe did not fit)"
exit "$rc"
