#!/bin/bash
# Probe requested lengths for StreamFold memory-model calibration.
# This development probe is not the ceiling search of record. See README.md.
set -uo pipefail
export PYTHONUNBUFFERED=1
(( $# > 0 )) || { echo "usage: sf_ceiling.sh N [N ...]"; exit 2; }
set +u
source /home/tae/boltz-cp/benchmarks/cluster/gpu_env.sh   # $PY, $SF_DATA, batch_for, the weights
set -u

ARM="${SF_CEILING_ARM:-S-recompute}"
STEPS="${SF_CEILING_STEPS:-20}"
SAMPLES="${SF_CEILING_SAMPLES:-1}"
OUT="${SF_CEILING_OUT:-$SF_DATA/run/sf_ceiling_$(date +%Y%m%d)}"
JOB="${SLURM_JOB_ID:-local}"
FLAGS=(--kernels triton --band 128 --recycles 2 --samples "$SAMPLES" --no-warmup)
case "$ARM" in
  S) NAME="StreamFold store mode"; FLAGS+=(--mode store) ;;
  S-recompute) NAME="StreamFold recompute mode"; FLAGS+=(--mode recompute --trimul-band 256) ;;
  S-offload-pair-diffusion) NAME="StreamFold store mode with the pair in host memory in the diffusion phase"
    FLAGS+=(--mode store --offload pair:diffusion) ;;
  S-recompute-offload-pair-diffusion) NAME="StreamFold recompute mode with the pair in host memory in the diffusion phase"
    FLAGS+=(--mode recompute --trimul-band 256 --offload pair:diffusion) ;;
  S-recompute-offload-pair-trunk-diffusion-confidence)
    NAME="StreamFold recompute mode with the pair in host memory in every phase"
    FLAGS+=(--mode recompute --trimul-band 256 --offload pair:trunk+diffusion+confidence) ;;
  # store mode keeps one band of triangle multiplication unless the pair is in host memory in the trunk
  S-offload-pair-trunk-diffusion-confidence) NAME="StreamFold store mode with the pair in host memory in every phase"
    FLAGS+=(--mode store --trimul-band 256 --offload pair:trunk+diffusion+confidence) ;;
  S-offload-pair-diffusion-confidence) NAME="StreamFold store mode with the pair in host memory after the trunk"
    FLAGS+=(--mode store --offload pair:diffusion+confidence) ;;
  auto) NAME="StreamFold --mode auto"; FLAGS+=(--mode auto) ;;
  *) echo "FAIL: SF_CEILING_ARM=$ARM is not a configuration ID: S, S-recompute, S-offload-pair-diffusion," \
       "S-recompute-offload-pair-diffusion, S-recompute-offload-pair-trunk-diffusion-confidence," \
       "S-offload-pair-trunk-diffusion-confidence, S-offload-pair-diffusion-confidence or auto"
     exit 2 ;;
esac
[[ -z "${SF_CEILING_EXPANDABLE:-}${SF_CEILING_ALLOCATOR:-}" ]] || {
  echo "FAIL: set PYTORCH_CUDA_ALLOC_CONF instead: unset for expandable segments, expandable_segments:False" \
       "for PyTorch's default allocator"
  exit 2; }
# The allocator in effect, as official_model.py will see it (src/runtime/allocator.py). The folder
# suffix -expandable marks expandable segments, and no suffix PyTorch's default allocator.
# With no allocator variable set, export StreamFold's default here, so command.txt records what runs.
[[ -n "${PYTORCH_CUDA_ALLOC_CONF+x}${PYTORCH_HIP_ALLOC_CONF+x}${PYTORCH_ALLOC_CONF+x}" ]] \
  || export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
ALLOCATOR=$("$PY" -c "from src.runtime.allocator import allocator_in_effect; print(allocator_in_effect())") \
  || { echo "FAIL: cannot read the allocator setting"; exit 2; }
VARIANT=""
case "$ALLOCATOR" in
  expandable_segments) VARIANT+="-expandable" ;;
  default) ;;
  *) VARIANT+="-$ALLOCATOR" ;;
esac
if [[ "${SF_CEILING_GRAPH:-1}" == 1 ]]; then
  FLAGS+=(--cuda-graph)
else
  VARIANT+="-nograph"
fi
(( SAMPLES == 1 )) || VARIANT+="-samples$SAMPLES"
[[ -z "${SF_CEILING_OFFLOAD_WHOLE_PHASES:-}" ]] || {
  echo "FAIL: SF_CEILING_OFFLOAD_WHOLE_PHASES is gone: set SF_CEILING_ARM to the configuration of the offload list"
  exit 2; }

# every job names its commit, and a modified tracked file breaks that name
COMMIT=$(git -C "$SF_REPO" describe --always --dirty --abbrev=7)
MODIFIED=$(git -C "$SF_REPO" status --porcelain --untracked-files=no | wc -l)
echo "== git $COMMIT in $SF_REPO, $MODIFIED modified tracked files, job $JOB"
(( MODIFIED == 0 )) || [[ "${SF_ALLOW_DIRTY:-0}" == 1 ]] || {
  echo "FAIL: modified tracked files. Commit them or set SF_ALLOW_DIRTY=1"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
echo "== configuration $ARM ($NAME), steps $STEPS, samples $SAMPLES, allocator $ALLOCATOR (PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF-unset}), output $OUT"

probe() {   # N steps. Prints one summary line and returns the exit code of the run.
  local n=$1 steps=$2 batch dir rc
  batch=$(batch_for "$n")
  [[ -s "$batch" ]] || { echo "N=$n: no batch $batch. prep_batches.sh $n makes it"; return 2; }
  dir="$OUT/$ARM/${ARM}${VARIANT}_n${n}_s${steps}_j$JOB"
  mkdir -p "$dir"
  local cmd=("$PY" benchmarks/run/official_model.py --batch "$batch" --weights "$STREAMFOLD_AF3_WEIGHTS"
             "${FLAGS[@]}" --steps "$steps" --status-json "$dir/status.json")
  printf '%s\n' "commit $COMMIT" "PYTORCH_CUDA_ALLOC_CONF=${PYTORCH_CUDA_ALLOC_CONF:-}" "${cmd[*]}" \
    > "$dir/command.txt"
  echo "== $ARM ($NAME) N=$n steps=$steps in $dir"
  "${cmd[@]}" 2>&1 | tee "$dir/probe.log"
  rc=${PIPESTATUS[0]}
  "$PY" - "$dir/status.json" "$rc" <<'EOF'
import json, sys
path, rc = sys.argv[1:]
try:
    st = json.load(open(path))
except (OSError, ValueError):
    st = {}
keys = ("status", "failure_class", "stage", "allocated_peak_gib", "reserved_peak_gib", "peak_phase",
        "execute_s", "mode", "offload_pair", "offload", "bit_identical_to_store", "nontorch_gib", "allocator")
pred = st.get("mode_prediction") or {}
rung = (pred.get("rungs") or {}).get(pred.get("rung")) or {}
print(f"exit {rc}", " ".join(f"{k}={st.get(k)}" for k in keys),
      f"rung={pred.get('rung')} predicted_need_gib={rung.get('device_need_gib')}",
      f"margin_gib={rung.get('margin_gib')} headroom_gib={pred.get('device_headroom_gib')}",
      f"nontorch_at_decision_gib={pred.get('device_nontorch_gib')} fits={pred.get('fits')}", flush=True)
EOF
  return "$rc"
}

FIT=0
for N in "$@"; do
  if probe "$N" "$STEPS" && (( N > FIT )); then FIT=$N; fi
done
if [[ "${SF_CEILING_CONFIRM:-0}" == 1 ]] && (( FIT > 0 && STEPS != 200 )); then
  echo "== confirm the largest fit, N=$FIT, at 200 steps"
  probe "$FIT" 200
fi
