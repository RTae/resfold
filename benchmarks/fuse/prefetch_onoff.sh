#!/bin/bash
# Pair prefetch-off/on timings and output identity on one prepared batch/card.
# Each timed process warms once; accuracy folds use one seed. See README.md.
set -uo pipefail
export PYTHONUNBUFFERED=1
usage="usage: prefetch_onoff.sh [--node NODE --gpu CARD] LABEL BATCH ORDER"
OPT_NODE="" OPT_CARD=""
while (( $# )); do
  case $1 in
    --node) (( $# >= 2 )) || { echo "$usage"; exit 2; }; OPT_NODE=$2; shift 2 ;;
    --gpu) (( $# >= 2 )) || { echo "$usage"; exit 2; }; OPT_CARD=$2; shift 2 ;;
    --) shift; break ;;
    -*) echo "FAIL: unknown option $1. $usage"; exit 2 ;;
    *) break ;;
  esac
done
(( $# == 3 )) || { echo "$usage"; exit 2; }
LABEL=$1 BATCH=$2 ORDER=$3
[[ "$LABEL" =~ ^[A-Za-z0-9._-]+$ ]] || { echo "FAIL: LABEL is letters, digits, '.', '_' or '-', not '$LABEL'"; exit 2; }
[[ "$ORDER" =~ ^[01](\+[01])*$ ]] || { echo "FAIL: ORDER is depths 0 or 1 joined by +, not '$ORDER'"; exit 2; }
for pair in "node:$OPT_NODE:${SF_NODE:-}" "gpu:$OPT_CARD:${SF_CARD:-}"; do
  IFS=: read -r name opt env <<< "$pair"
  [[ -z "$opt" || -z "$env" || "$opt" == "$env" ]] || {
    echo "FAIL: --$name $opt differs from the exported $( [[ $name == node ]] && echo SF_NODE || echo SF_CARD)=$env"; exit 2; }
done
export SF_NODE=${OPT_NODE:-${SF_NODE:-}} SF_CARD=${OPT_CARD:-${SF_CARD:-}}
[[ -n "$SF_NODE" && -n "$SF_CARD" ]] || { echo "FAIL: name the card with --node and --gpu, or SF_NODE and SF_CARD"; exit 2; }
[[ -n "${ONOFF_ROOT:-}" && -n "${ONOFF_REPO:-}" ]] || { echo "FAIL: set ONOFF_ROOT and ONOFF_REPO"; exit 2; }
SAMPLES=${ONOFF_SAMPLES:-5} RECYCLES=${ONOFF_RECYCLES:-2} STEPS=${ONOFF_STEPS:-20} OUTPUTS=${ONOFF_OUTPUTS:-1}
for v in SAMPLES RECYCLES STEPS; do
  [[ "${!v}" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: ONOFF_$v is a whole number of 1 or more, not '${!v}'"; exit 2; }
done
[[ "$OUTPUTS" == 0 || "$OUTPUTS" == 1 ]] || { echo "FAIL: ONOFF_OUTPUTS is 0 or 1, not '$OUTPUTS'"; exit 2; }
DRY=${ONOFF_DRY_RUN:-0}
JOB=${SLURM_JOB_ID:-dry}
DIR=$ONOFF_ROOT/${LABEL}_j$JOB
MODE_FLAGS=(--mode recompute --trimul-band 256 --offload pair:trunk+diffusion+confidence --trimul-contraction triton
            --samples "$SAMPLES" --recycles "$RECYCLES" --steps "$STEPS")
TIME_FLAGS=(--kernels triton --band 128 --cuda-graph "${MODE_FLAGS[@]}")
IFS=+ read -r -a DEPTHS <<< "$ORDER"

card_row() {   # the row of SF_NODE and SF_CARD in benchmarks/cluster/README.md: sets CARD_BUS and CARD_NUMA, or stops
  local row line
  row=$("${PY:-python3}" -I "$ONOFF_REPO/benchmarks/cluster/node_cards.py" row --node "$SF_NODE" --card "$SF_CARD" --table "${SF_NODE_CARDS:-$ONOFF_REPO/benchmarks/cluster/README.md}" 2>&1) || {
    echo "FAIL: node_cards.py has no usable row: $row"; exit 2; }
  while IFS= read -r line; do
    case $line in
      bus=*) CARD_BUS=${line#bus=} ;;
      numa=*) CARD_NUMA=${line#numa=} ;;
    esac
  done <<< "$row"
}

if [[ "$DRY" == 1 ]]; then
  card_row
  echo "card $SF_NODE $SF_CARD bus $CARD_BUS numa $CARD_NUMA bind numactl --cpunodebind=$CARD_NUMA --preferred=$CARD_NUMA"
  k=0
  for d in "${DEPTHS[@]}"; do
    k=$((k+1))
    printf 'time %d %s %s --batch %s' "$k" '$PY' "$ONOFF_REPO/benchmarks/run/official_model.py" "$BATCH"
    printf ' %s' "${TIME_FLAGS[@]}"; printf ' --prefetch %s --status-json %s/run%d_d%s.status.json\n' "$d" "$DIR" "$k" "$d"
  done
  if [[ "$OUTPUTS" == 1 ]]; then
    for side in off:0 on:1; do
      printf 'output %s %s %s --batch %s --seed 1' "${side%:*}" '$PY' "$ONOFF_REPO/benchmarks/run/fold_target.py" "$BATCH"
      printf ' %s' "${MODE_FLAGS[@]}"; printf ' --prefetch %s --out %s/%s.npz\n' "${side#*:}" "$DIR" "${side%:*}"
    done
    echo "compare $DIR/on.npz $DIR/off.npz"
  fi
  exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 1; }
[[ -s "$BATCH" ]] || { echo "FAIL: no batch $BATCH"; exit 1; }
COMMIT=$(git -C "$ONOFF_REPO" rev-parse HEAD) || { echo "FAIL: $ONOFF_REPO is no checkout"; exit 1; }
MODIFIED=$(git -C "$ONOFF_REPO" status --porcelain --untracked-files=no | wc -l)
(( MODIFIED == 0 )) || { echo "FAIL: $MODIFIED modified tracked files in $ONOFF_REPO"; exit 1; }
SF_REPO="$ONOFF_REPO"
# gpu_env.sh runs the card guard of SF_NODE and SF_CARD first, then sets $PY, the weights and the caches
set +u
source "$ONOFF_REPO/benchmarks/cluster/gpu_env.sh"
set -u
card_row
unset PYTORCH_CUDA_ALLOC_CONF SF_TIMED_FORWARDS SF_OFFLOAD_EVENTS SF_NSYS_CAPTURE SF_NVTX_PHASES
mkdir -p "$DIR" || { echo "FAIL: cannot make $DIR"; exit 1; }
BUS=$(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | head -1)
NODE=$(hostname -s)
BIND=()
MINE=$(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status)
if command -v numactl >/dev/null; then
  NODE_CPUS=$(cat "/sys/devices/system/node/node$CARD_NUMA/cpulist" 2>/dev/null)
  SHARED=$("$PY" -I -c 'import sys
def cpus(text):
    out = set()
    for part in filter(None, text.split(",")):
        a, _, b = part.partition("-")
        out.update(range(int(a), int(b or a) + 1))
    return out
print(len(cpus(sys.argv[1]) & cpus(sys.argv[2])))' "${NODE_CPUS:-}" "${MINE:-}")
  if (( SHARED > 0 )); then BIND=(numactl --cpunodebind="$CARD_NUMA" --preferred="$CARD_NUMA")
  else BIND=(numactl --preferred="$CARD_NUMA"); fi
fi
SHA=$(sha256sum "$BATCH" | cut -c1-64)
{
  echo "job $JOB label $LABEL node $NODE SF_NODE $SF_NODE SF_CARD $SF_CARD card_bus $CARD_BUS card_numa $CARD_NUMA"
  echo "commit $COMMIT modified $MODIFIED"
  echo "batch $BATCH sha256 $SHA"
  echo "order $ORDER samples $SAMPLES recycles $RECYCLES steps $STEPS outputs $OUTPUTS"
  echo "gpus $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader | wc -l) bus $BUS SF_CARD_BUS ${SF_CARD_BUS:-}"
  nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version,pcie.link.gen.current,pcie.link.width.current \
    --format=csv,noheader
  echo "job_cpus ${MINE:-?} bind ${BIND[*]:-none}"
  echo "other jobs on the node:"; squeue -h -u "$USER" -w "$NODE" -o "%i %j %b" 2>&1
  [[ ${#BIND[@]} -gt 0 ]] && "${BIND[@]}" --show
} | tee "$DIR/job.txt"
RUNS=$DIR/runs.tsv
printf 'job\tlabel\tkind\trun\tprefetch_depth\tnode\tcard\tbus\tnuma\tbind\tsamples\trecycles\tsteps\tbatch_sha256\tcommit\texit\tstatus\tlog\toutput\n' \
  > "$RUNS"
record() {   # KIND RUN DEPTH EXIT STATUS LOG OUTPUT: one row of runs.tsv
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$JOB" "$LABEL" "$1" "$2" "$3" \
    "$NODE" "$SF_CARD" "$BUS" "$CARD_NUMA" "${BIND[*]:-none}" "$SAMPLES" "$RECYCLES" "$STEPS" "$SHA" "$COMMIT" "$4" \
    "$5" "$6" "$7" >> "$RUNS"
}
status=0 k=0
for d in "${DEPTHS[@]}"; do
  k=$((k+1))
  base=$DIR/run${k}_d$d
  echo "== $(date -Is) time run $k, --prefetch $d"
  env ${BIND[@]+"${BIND[@]}"} "$PY" "$ONOFF_REPO/benchmarks/run/official_model.py" \
    --batch "$BATCH" --weights "$STREAMFOLD_AF3_WEIGHTS" "${TIME_FLAGS[@]}" --prefetch "$d" --status-json "$base.status.json" \
    > "$base.log" 2>&1
  rc=$?
  record time "$k" "$d" "$rc" "$base.status.json" "$base.log" ""
  echo "   exit $rc"; tail -3 "$base.log" | sed 's/^/   /'
  (( rc == 0 )) || status=8
done
if [[ "$OUTPUTS" == 1 ]]; then
  for side in off:0 on:1; do
    name=${side%:*} d=${side#*:}
    rm -f "$DIR/$name.npz" "$DIR/$name.json" "$DIR/$name.status.json"   # fold_target.py refuses an output that exists
    echo "== $(date -Is) output $name, --prefetch $d"
    env ${BIND[@]+"${BIND[@]}"} "$PY" "$ONOFF_REPO/benchmarks/run/fold_target.py" \
      --batch "$BATCH" --weights "$STREAMFOLD_AF3_WEIGHTS" --seed 1 "${MODE_FLAGS[@]}" --prefetch "$d" --out "$DIR/$name.npz" \
      > "$DIR/$name.log" 2>&1
    rc=$?
    record output "$name" "$d" "$rc" "$DIR/$name.status.json" "$DIR/$name.log" "$DIR/$name.npz"
    echo "   exit $rc"
    (( rc == 0 )) || status=8
  done
  if [[ -s "$DIR/on.npz" && -s "$DIR/off.npz" ]]; then
    "$PY" "$ONOFF_REPO/benchmarks/accuracy/compare_outputs.py" "$LABEL on against off" "$DIR/on.npz" "$DIR/off.npz" \
      "$DIR/compare.csv" | tee "$DIR/compare.txt"
    [[ "$(cat "$DIR/compare.txt")" =~ SUMMARY[^:]*:\ ([0-9]+)/([0-9]+)\ arrays\ bit\ identical ]] \
      && (( BASH_REMATCH[2] > 0 && BASH_REMATCH[1] == BASH_REMATCH[2] )) || status=8
  else
    echo "FAIL: an output is missing, so off and on are not compared"; status=8
  fi
fi
echo "== $(date -Is) exit $status"
exit "$status"
