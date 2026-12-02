#!/bin/bash
# Probe attention density on checked real batches using a named card-table row.
# Output and caches stay under TSP_ROOT. Commands and options: README.md.
set -uo pipefail
export PYTHONUNBUFFERED=1
usage="usage: triattn_sparsity.sh [--node NODE --gpu CARD] [--checks] COMPLEX[:M1,M2,M3] ..."
ALLOWED="fuse1:h100-gen2 fuse1:h100-gen2-both fuse2:h100"   # the gate's Settings, GPU, and the two-card row of 38:00.0
OPT_NODE="" OPT_CARD="" CHECKS=""
while (( $# )); do
  case $1 in
    --node) (( $# >= 2 )) || { echo "$usage"; exit 2; }; OPT_NODE=$2; shift 2 ;;
    --gpu) (( $# >= 2 )) || { echo "$usage"; exit 2; }; OPT_CARD=$2; shift 2 ;;
    --checks) CHECKS=1; shift ;;
    --) shift; break ;;
    -*) echo "FAIL: unknown option $1. $usage"; exit 2 ;;
    *) break ;;
  esac
done
(( $# >= 1 )) || { echo "$usage"; exit 2; }
NAMES=() MEASURES=()
for spec in "$@"; do
  [[ "$spec" =~ ^([0-9A-Z]{4}(_core)?)(:(M[123](,M[123]){0,2}))?$ ]] || {
    echo "FAIL: '$spec' is not COMPLEX or COMPLEX:MEASURES, such as 9Q1E:M1,M2 or 7N5D_core"; exit 2; }
  for name in ${NAMES[@]+"${NAMES[@]}"}; do
    [[ "$name" != "${BASH_REMATCH[1]}" ]] || { echo "FAIL: $name is named twice"; exit 2; }
  done
  NAMES+=("${BASH_REMATCH[1]}")
  MEASURES+=("${BASH_REMATCH[4]:-M1,M2,M3}")
done
[[ -z "$OPT_NODE" || -z "${SF_NODE:-}" || "$OPT_NODE" == "$SF_NODE" ]] || {
  echo "FAIL: --node $OPT_NODE differs from the exported SF_NODE=$SF_NODE"; exit 2; }
[[ -z "$OPT_CARD" || -z "${SF_CARD:-}" || "$OPT_CARD" == "$SF_CARD" ]] || {
  echo "FAIL: --gpu $OPT_CARD differs from the exported SF_CARD=$SF_CARD"; exit 2; }
export SF_NODE=${OPT_NODE:-${SF_NODE:-}} SF_CARD=${OPT_CARD:-${SF_CARD:-}}
[[ -n "$SF_NODE" && -n "$SF_CARD" ]] || { echo "FAIL: name the card with --node and --gpu, or SF_NODE and SF_CARD"; exit 2; }
[[ " $ALLOWED " == *" $SF_NODE:$SF_CARD "* ]] || {
  echo "FAIL: the gate runs on fuse1's h100-gen2 or fuse2's h100, not $SF_NODE's $SF_CARD"; exit 2; }
[[ -z "${SF_REQUIRE_PCI_BUS:-}${SF_REQUIRE_PCI_BUS_TRIES:-}" ]] || {
  echo "FAIL: a bus pin beside the row of $SF_NODE $SF_CARD (stop rule S5); unset SF_REQUIRE_PCI_BUS and its tries"
  exit 2; }
[[ -n "${TSP_ROOT:-}" ]] || { echo "FAIL: set TSP_ROOT, the run folder"; exit 2; }
[[ "$TSP_ROOT" == /* && "$TSP_ROOT" != /home && "$TSP_ROOT" != /home/* ]] || {
  echo "FAIL: TSP_ROOT=$TSP_ROOT must be an absolute folder off /home"; exit 2; }
[[ -n "${BOLTZ_CP_REPO:-}" ]] || { echo "FAIL: set BOLTZ_CP_REPO, the job's checkout"; exit 2; }
REPO=$BOLTZ_CP_REPO
# Slurm runs a spooled copy of this script, so the check compares its bytes, not its path
cmp -s "${BASH_SOURCE[0]}" "$REPO/benchmarks/fuse/triattn_sparsity.sh" || {
  echo "FAIL: BOLTZ_CP_REPO=$REPO does not hold this script"; exit 2; }
# The card's row, validated by node_cards.py as well as the guard
CARD_ROW=$(python3 "$REPO/benchmarks/cluster/node_cards.py" row --node "$SF_NODE" --card "$SF_CARD" \
  --table "${SF_NODE_CARDS:-$REPO/benchmarks/cluster/README.md}" 2>&1) || {
  echo "FAIL: node card table: $CARD_ROW"; exit 2; }
BUS=$(printf '%s\n' "$CARD_ROW" | awk -F= '$1 == "bus" {print $2}')
FEATURES=${TSP_FEATURES:-/mnt/fuse4_data/tae/run/accuracy_t3/features}
SUMS=${TSP_SUMS:-/mnt/fuse4_data/tae/run/accuracy_t3/SHA256SUMS.targets_fuse}
SUMS_BASE=${TSP_SUMS_BASE:-/mnt/fuse4_data/tae}
DRY=${TSP_DRY_RUN:-0}
JOB=${SLURM_JOB_ID:-dry}
PROBE=$REPO/benchmarks/run/triattn_sparsity.py
read -r -a EXTRA <<< "${TSP_ARGS:-}"

batch_of() {   # COMPLEX: its seed-1 batch
  echo "$FEATURES/$1/$(tr '[:upper:]' '[:lower:]' <<< "$1")_seed-1_batch.pkl.zst"
}

probe_args() {   # ARGS: the probe's arguments; the weights come from gpu_env.sh
  local i
  ARGS=(probe --weights "${STREAMFOLD_AF3_WEIGHTS:-\$STREAMFOLD_AF3_WEIGHTS}" --out-dir "$TSP_ROOT" --job "$JOB")
  [[ -z "$CHECKS" ]] || ARGS+=(--checks)
  for i in "${!NAMES[@]}"; do ARGS+=(--complex "${NAMES[i]}" "$(batch_of "${NAMES[i]}")" "${MEASURES[i]}"); done
  ARGS+=(${EXTRA[@]+"${EXTRA[@]}"})
}

if [[ "$DRY" == 1 ]]; then
  echo "card $SF_NODE $SF_CARD bus $BUS root $TSP_ROOT sums $SUMS base $SUMS_BASE"
  probe_args
  printf 'probe %q' "$PROBE"; printf ' %q' "${ARGS[@]}"; printf '\n'
  exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 1; }
[[ -n "${TSP_COMMIT:-}" ]] || { echo "FAIL: set TSP_COMMIT, the commit that the job runs"; exit 2; }
COMMIT=$(git -C "$REPO" rev-parse HEAD) || { echo "FAIL: $REPO is no checkout"; exit 1; }
WANT=$(git -C "$REPO" rev-parse --verify --quiet "${TSP_COMMIT}^{commit}") || {
  echo "FAIL: $TSP_COMMIT is not a commit in $REPO"; exit 1; }
[[ "$WANT" == "$COMMIT" ]] || { echo "FAIL: the checkout is on $COMMIT, not $TSP_COMMIT"; exit 1; }
MODIFIED=$(git -C "$REPO" status --porcelain --untracked-files=no | wc -l | tr -d ' ')
(( MODIFIED == 0 )) || { echo "FAIL: $MODIFIED modified tracked files in $REPO"; exit 1; }
[[ -f "$SUMS" ]] || { echo "FAIL: no sums file $SUMS"; exit 1; }
HASHES=()
for name in "${NAMES[@]}"; do
  batch=$(batch_of "$name")
  [[ -f "$batch" ]] || { echo "FAIL: no batch $batch"; exit 1; }
  rel=${batch#"$SUMS_BASE"/}
  [[ "$rel" != "$batch" ]] || { echo "FAIL: $batch is outside $SUMS_BASE, the base of the sums' paths"; exit 1; }
  want=$(awk -v f="$rel" '$2 == f {print $1}' "$SUMS")
  [[ -n "$want" && "$want" != *$'\n'* ]] || { echo "FAIL: $SUMS holds no single line for $rel"; exit 1; }
  got=$(sha256sum "$batch" | cut -d ' ' -f 1)
  [[ "$got" == "$want" ]] || { echo "FAIL: $batch has SHA-256 $got, not $want as $SUMS says"; exit 1; }
  HASHES+=("$got  $batch")
done
mkdir -p "$TSP_ROOT" || { echo "FAIL: cannot make $TSP_ROOT"; exit 1; }

# gpu_env.sh runs the card guard of SF_NODE and SF_CARD first, then sets $PY, the weights, spack's CUDA, the Triton
# cache under $SF_DATA and PYTHONPATH, and changes to the checkout. A wrong card ends the job there.
SF_REPO="$REPO"
set +u
source "$REPO/benchmarks/cluster/gpu_env.sh"
set -u
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF PYTORCH_HIP_ALLOC_CONF   # the probe then sets expandable segments
for pair in XDG_CACHE_HOME=xdg TORCH_EXTENSIONS_DIR=torch_extensions MPLCONFIGDIR=matplotlib \
    TORCHINDUCTOR_CACHE_DIR=inductor CUDA_CACHE_PATH=cuda; do
  export "${pair%%=*}=$TSP_ROOT/cache/${pair#*=}"
  mkdir -p "$TSP_ROOT/cache/${pair#*=}"
done
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-8}
[[ -s "$STREAMFOLD_AF3_WEIGHTS" ]] || { echo "FAIL: no weights at $STREAMFOLD_AF3_WEIGHTS"; exit 1; }
NODE=$(hostname -s)
{
  echo "job $JOB restart ${SLURM_RESTART_COUNT:-0} node $NODE SF_NODE $SF_NODE SF_CARD $SF_CARD bus $BUS" \
       "SF_CARD_BUS ${SF_CARD_BUS:-}"
  echo "commit $COMMIT modified $MODIFIED repo $REPO"
  echo "allocator expandable_segments (PYTORCH_CUDA_ALLOC_CONF unset in the job, set by the probe)"
  echo "complexes ${NAMES[*]} measures ${MEASURES[*]} checks ${CHECKS:-0} extra ${TSP_ARGS:-none}"
  nvidia-smi ${SF_CARD_BUS:+--id=$SF_CARD_BUS} --query-gpu=index,name,uuid,pci.bus_id,driver_version,compute_cap,pcie.link.gen.current,pcie.link.width.current \
    --format=csv,noheader 2>&1
  "$PY" "$PROBE" versions 2>&1
  printf 'batch %s\n' "${HASHES[@]}"
  echo "sums $SUMS base $SUMS_BASE"
  echo "other jobs on the node:"; squeue -a -h -w "$NODE" -o "%i %u %j %T %b" 2>&1
} | tee -a "$TSP_ROOT/job_$JOB.txt"
probe_args
echo "== $(date -Iseconds) probe: ${ARGS[*]}"
"$PY" "$PROBE" "${ARGS[@]}"
rc=$?
echo "== $(date -Iseconds) probe exit $rc, rows in $TSP_ROOT"
exit "$rc"
