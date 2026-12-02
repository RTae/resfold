#!/bin/bash
# Measure host band operations under explicit CPU and NUMA bindings.
# This is a CPU-only job: do not enable the GPU guard. Commands: README.md.
set -uo pipefail
export PYTHONUNBUFFERED=1
usage="usage: cpu_band_rate.sh --node NODE (--card CARD | --numa K) --out DIR [--bindings near,socket,all] [--rounds 2]"
usage+=" [--plan rates|ceiling|census]"
NODE="" CARD="" NUMA="" OUT="" BINDINGS="near,socket,all" ROUNDS=2 PLAN=rates
while (( $# )); do
  case $1 in
    --node|--card|--numa|--out|--bindings|--rounds|--plan)
      (( $# >= 2 )) || { echo "FAIL: $1 needs a value. $usage"; exit 2; }
      case $1 in
        --node) NODE=$2 ;; --card) CARD=$2 ;; --numa) NUMA=$2 ;; --out) OUT=$2 ;; --bindings) BINDINGS=$2 ;;
        --rounds) ROUNDS=$2 ;; --plan) PLAN=$2 ;;
      esac
      shift 2 ;;
    *) echo "FAIL: unknown argument $1. $usage"; exit 2 ;;
  esac
done
[[ -n "$NODE" && -n "$OUT" ]] || { echo "FAIL: name --node and --out. $usage"; exit 2; }
[[ -n "$CARD" && -z "$NUMA" || -z "$CARD" && -n "$NUMA" ]] || {
  echo "FAIL: name the card with --card, or its NUMA node with --numa, not both and not neither. $usage"; exit 2; }
[[ -z "$NUMA" || "$NUMA" =~ ^[0-9]+$ ]] || { echo "FAIL: --numa is a NUMA node number, not '$NUMA'"; exit 2; }
[[ "$BINDINGS" =~ ^(near|socket|all)(,(near|socket|all))*$ ]] || {
  echo "FAIL: --bindings lists near, socket and all joined by commas, not '$BINDINGS'"; exit 2; }
[[ "$ROUNDS" == 1 || "$ROUNDS" == 2 ]] || { echo "FAIL: --rounds is 1 or 2, not '$ROUNDS'"; exit 2; }
[[ "$PLAN" =~ ^(rates|ceiling|census)$ ]] || { echo "FAIL: --plan is rates, ceiling or census, not '$PLAN'"; exit 2; }
for v in SF_NODE SF_CARD SF_REQUIRE_PCI_BUS; do
  [[ -z "${!v:-}" ]] || {
    echo "FAIL: $v=${!v} is set. It makes gpu_env.sh run the card guard, which needs a GPU, and this job has none."
    echo "      Name the card with --node and --card instead."; exit 2; }
done
CODE_REPO=${BOLTZ_CP_REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}
SCRIPT=$CODE_REPO/benchmarks/kernels/cpu_band_rate.py
[[ -f "$SCRIPT" && -f "$CODE_REPO/benchmarks/cluster/gpu_env.sh" ]] || {
  echo "FAIL: no $SCRIPT: export BOLTZ_CP_REPO=<the checkout>, as Slurm runs a copy of this script from its spool"; exit 1; }

if [[ -n "$CARD" ]]; then   # the card's NUMA node from its row of benchmarks/cluster/README.md
  row=$("${PY:-python3}" -I "$CODE_REPO/benchmarks/cluster/node_cards.py" row --node "$NODE" --card "$CARD" --table "${SF_NODE_CARDS:-$CODE_REPO/benchmarks/cluster/README.md}" 2>&1) || {
    echo "FAIL: node_cards.py has no usable row: $row"; exit 2; }
  NUMA=$(sed -n 's/^numa=//p' <<< "$row")
  [[ "$NUMA" =~ ^[0-9]+$ ]] || { echo "FAIL: the row of $NODE $CARD gives the NUMA node '$NUMA'"; exit 2; }
fi
ROWS1=stream,triattn,trimul_contract,trimul_proj,trimul_epilogue,transition,ln
ROWS2=triattn,trimul_contract,trimul_proj,trimul_epilogue,transition,ln
# TPP's rows run when CPU_RATE_TPP holds a build: TPP's package with its _C library, which a failed build lacks. A dry
# run elsewhere than the cluster cannot see the folder, so it takes the rows and says that the job checks them.
TPP="" TPP_SEEN=""
if [[ $PLAN == ceiling && -n "${CPU_RATE_TPP:-}" ]]; then
  if compgen -G "$CPU_RATE_TPP/site/tpp_pytorch_extension/_C*.so" > /dev/null; then
    TPP=$CPU_RATE_TPP/site TPP_SEEN="its _C is there"
  elif [[ "${CPU_RATE_DRY_RUN:-0}" == 1 && ! -e "$CPU_RATE_TPP" ]]; then
    TPP=$CPU_RATE_TPP/site TPP_SEEN="not on this machine: the job looks for its _C"
  fi
fi
tpp_sha() {   # the SHA-256 and the path of each _C library of TPP's build, so the records name the build that ran
  local f out=""
  for f in "$TPP"/tpp_pytorch_extension/_C*.so; do
    [[ -e $f ]] && out+="${out:+; }sha256 $(sha256sum "$f" | awk '{print $1}') $f"
  done
  echo "${out:-not here}"
}
# TPP's AMX children run at 2560 and 8192 tokens, the lengths of prediction P5 of gate 20
CEILING=(--precisions bfloat16 --rows "triattn${TPP:+,triattn_tpp},ln,triattn_flex,ln_compiled" --paths lean
         --tokens 8192,2560 ${TPP:+--row-tokens triattn_tpp=8192,2560,2048 --tpp-probe-tokens 2560,8192}
         --band-rows 128 --longest-first --check-tokens 1024 --attention-alone)
CENSUS=(--precisions bfloat16 --rows triattn,trimul_contract,trimul_proj,trimul_epilogue,transition,ln,ln_compiled
        --paths lean --tokens 8192 --band-rows 1024 --longest-first)
TPP_NOTE=""
[[ $PLAN != ceiling || -n $TPP ]] || TPP_NOTE="NOTE: no TPP build at CPU_RATE_TPP='${CPU_RATE_TPP:-}' (no site/tpp_pytorch_extension/_C*.so), so the ceiling plan runs without TPP's rows (stop rule 7 of gate 20)"
IFS=, read -r -a NAMES <<< "$BINDINGS"
JOB=${SLURM_JOB_ID:-dry}
CSV=$OUT/cpu_band_rate_${NODE}_$JOB.csv
INDUCTOR=${TORCHINDUCTOR_CACHE_DIR:-$OUT/cpu_band_rate_${NODE}_${JOB}_inductor}   # each run's cache is a folder in it
export PYTHONPATH="$CODE_REPO${PYTHONPATH:+:$PYTHONPATH}"

PLAN_NAME=() PLAN_CPUS=() PLAN_COUNT=() PLAN_ARGS=() PLAN_MEMORY=()
plan() {   # the bindings of this job's CPUs: fills the PLAN_ arrays in the order of NAMES, or stops
  local text name cpus count args memory
  text=$("${PY:-python3}" "$SCRIPT" bindings --numa "$NUMA" --names "$BINDINGS" "$@" 2>&1) || {
    echo "FAIL: no bindings: $text"; exit 1; }
  while IFS=$'\t' read -r name cpus count args memory; do
    PLAN_NAME+=("$name") PLAN_CPUS+=("$cpus") PLAN_COUNT+=("$count") PLAN_ARGS+=("$args") PLAN_MEMORY+=("$memory")
  done <<< "$text"
}
order() {   # ROUND: the indexes of the plan in the round's order, the given one in round 1 and its reverse in round 2
  local i
  if [[ $1 == 1 ]]; then for (( i = 0; i < ${#PLAN_NAME[@]}; i++ )); do echo "$i"; done
  else for (( i = ${#PLAN_NAME[@]} - 1; i >= 0; i-- )); do echo "$i"; done; fi
}
command_of() {   # ROUND INDEX: the words of one run, one per line
  local r=$1 i=$2 word
  printf '%s\n' env "OMP_NUM_THREADS=${PLAN_COUNT[$i]}" OMP_PROC_BIND=close OMP_PLACES=cores OPENBLAS_NUM_THREADS=1 \
    "TORCHINDUCTOR_CACHE_DIR=$INDUCTOR/r${r}_${PLAN_NAME[$i]}"
  [[ $PLAN != ceiling ]] || echo OMP_STACKSIZE=16M
  echo numactl
  for word in ${PLAN_ARGS[$i]}; do echo "$word"; done
  printf '%s\n' "${PY:-python3}" "$SCRIPT" run --out "$CSV" --binding "${PLAN_NAME[$i]}" --round "$r" \
    --memory "${PLAN_MEMORY[$i]}" --cpus "${PLAN_CPUS[$i]}" --threads "${PLAN_COUNT[$i]}"
  if [[ $PLAN == ceiling ]]; then printf '%s\n' "${CEILING[@]}"
  elif [[ $PLAN == census ]]; then printf '%s\n' "${CENSUS[@]}"
  elif [[ $r == 1 ]]; then printf '%s\n' --precisions bfloat16,float32 --rows "$ROWS1"
  else printf '%s\n' --precisions bfloat16 --rows "$ROWS2"; fi
  for word in ${CPU_RATE_ARGS:-}; do echo "$word"; done
}

if [[ "${CPU_RATE_DRY_RUN:-0}" == 1 ]]; then
  echo "card $NODE ${CARD:--} numa $NUMA plan $PLAN out $OUT checkout $CODE_REPO"
  [[ -z $TPP ]] || echo "tpp $TPP ($TPP_SEEN), _C $(tpp_sha)"
  [[ -z $TPP_NOTE ]] || echo "$TPP_NOTE"
  if [[ -n "${CPU_RATE_SYSFS:-}" || -d /sys/devices/system/node ]]; then
    plan --sysfs "${CPU_RATE_SYSFS:-/sys}" ${CPU_RATE_CPUS:+--cpus "$CPU_RATE_CPUS"}
  else   # no sysfs here: the job reads its bindings from sysfs
    for name in "${NAMES[@]}"; do
      PLAN_NAME+=("$name") PLAN_CPUS+=("<$name CPUs>") PLAN_COUNT+=("<count>") PLAN_MEMORY+=("<$name memory>")
      PLAN_ARGS+=("<$name numactl options>")
    done
  fi
  for (( i = 0; i < ${#PLAN_NAME[@]}; i++ )); do
    echo "binding ${PLAN_NAME[$i]} cpus ${PLAN_CPUS[$i]} threads ${PLAN_COUNT[$i]} numactl ${PLAN_ARGS[$i]} memory ${PLAN_MEMORY[$i]}"
  done
  for (( r = 1; r <= ROUNDS; r++ )); do
    for i in $(order "$r"); do
      printf 'run %s %s:' "$r" "${PLAN_NAME[$i]}"; command_of "$r" "$i" | while IFS= read -r word; do printf ' %s' "$word"; done
      echo
    done
  done
  echo "done"
  exit 0
fi

[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 1; }
COMMIT=$(git -C "$CODE_REPO" rev-parse HEAD) || { echo "FAIL: $CODE_REPO is no checkout"; exit 1; }
DESCRIBE=$(git -C "$CODE_REPO" describe --always --dirty --abbrev=7)
MODIFIED=$(git -C "$CODE_REPO" status --porcelain --untracked-files=no | wc -l)
(( MODIFIED == 0 )) || { echo "FAIL: $MODIFIED modified tracked files in $CODE_REPO"; exit 1; }
HOST=$(hostname -s)
ME=${USER:-$(id -un)}
others() {   # our other running jobs on this node, as "ID NAME" lines. Fails when squeue fails.
  local out
  out=$(squeue -a -h -u "$ME" -w "$HOST" -t RUNNING -o "%i %j") || return 1
  awk -v me="$SLURM_JOB_ID" 'NF && $1 != me' <<< "$out"
}
tries=0
until OTHERS=$(others); do
  tries=$((tries + 1))
  (( tries < 3 )) || { echo "FAIL: squeue failed $tries times, so the node's other jobs are unknown; no run started"; exit 4; }
  echo "WARN: squeue failed; trying again in ${CPU_RATE_SQUEUE_RETRY_S:-30} s"
  sleep "${CPU_RATE_SQUEUE_RETRY_S:-30}"
done
if [[ -n "$OTHERS" ]]; then
  echo "== other jobs of $ME on $HOST: $(tr '\n' ';' <<< "$OTHERS")"
  [[ "${CPU_RATE_ALLOW_SHARED:-0}" == 1 ]] || {
    echo "FAIL: the CPU rate needs the node free of $ME's other jobs, and a time job must not run beside it;" \
      "set CPU_RATE_ALLOW_SHARED=1 to run anyway"; exit 3; }
fi
# A oneDNN or OpenMP setting from the submitting shell would reach every row (ONEDNN_MAX_CPU_ISA caps the ISA), and an
# OpenMP binding would pin the bindings step to one CPU when torch loads. Each run sets its own OMP words (command_of).
for v in $(env | sed -n 's/^\(\(ONEDNN\|DNNL\|OMP\|GOMP\|KMP\)_[A-Za-z0-9_]*\)=.*/\1/p'); do
  echo "== unset $v=${!v}"; unset "$v"
done
SF_REPO="$CODE_REPO"
set +u
source "$CODE_REPO/benchmarks/cluster/gpu_env.sh"   # $PY, $SF_DATA and PYTHONPATH=$SF_REPO; it changes to $SF_REPO
set -u
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache/xdg}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
[[ -z $TPP ]] || export PYTHONPATH="$TPP:$PYTHONPATH"   # TPP's package, built by benchmarks/fuse/tpp_build.sh
[[ -z $TPP_NOTE ]] || echo "$TPP_NOTE"
command -v numactl >/dev/null || { echo "FAIL: numactl not found; the bindings need it"; exit 1; }
command -v taskset >/dev/null || { echo "FAIL: taskset not found; the AMX children start under it"; exit 1; }
mkdir -p "$OUT" || { echo "FAIL: cannot make $OUT"; exit 1; }
export TORCHINDUCTOR_CACHE_DIR=$INDUCTOR
RECORDS=$OUT/cpu_band_rate_${NODE}_${JOB}_records.txt
RUNS=$OUT/cpu_band_rate_${NODE}_${JOB}_runs.tsv

records() {   # LABEL: the node's state, into the records file and the log
  {
    echo "== $1 $(date -Is) job $JOB node $HOST card ${CARD:--} numa $NUMA plan $PLAN"
    echo "inductor cache $INDUCTOR/r<round>_<binding> g++ $(g++ -dumpfullversion 2>&1 | head -1) tpp ${TPP:-none}"
    [[ -z $TPP ]] || echo "tpp _C $(tpp_sha)"
    echo "commit $COMMIT describe $DESCRIBE checkout $CODE_REPO python $PY"
    echo "cpu $(lscpu | sed -n 's/^Model name: *//p') | $(lscpu | grep -E '^(Socket|Core|Thread)\(s\)' | tr -s ' ' | paste -sd';' -)"
    echo "kernel $(uname -r) flags $(grep -owE 'amx_bf16|amx_tile|avx512_bf16' /proc/cpuinfo | sort -u | paste -sd' ' -)"
    echo "job cpus $(awk '/Cpus_allowed_list/ {print $2}' /proc/self/status) mems $(awk '/Mems_allowed_list/ {print $2}' /proc/self/status)"
    echo "loadavg $(cat /proc/loadavg)"
    free -g
    echo "-- numactl -H"; numactl -H
    echo "-- every job on $HOST: job, user, state, CPUs, memory, GPUs, name"
    squeue -a -h -w "$HOST" -o "%i %u %T %C %m %b %j" 2>&1 | awk -v me="$JOB" '{print "   " $0 ($1 == me ? "   <- this job" : "")}'
    scontrol -d show node "$HOST" 2>&1 | grep -oE "(CPUAlloc|CPULoad|AllocMem|FreeMem|GresUsed|AllocTRES)=[^ ]*" | paste -sd' ' -
    echo "-- lscpu"; lscpu
  } 2>&1 | tee -a "$RECORDS"
}
records start
# The node's load and its jobs every 60 s while the runs go, so a record shows any job that starts beside them. The
# node line counts every job; the job lines miss the partitions that squeue hides without -a.
bash "$CODE_REPO/benchmarks/cluster/node_load.sh" "$OUT/cpu_band_rate_${NODE}_${JOB}_load.txt" "$HOST" 60 > /dev/null 2>&1 &
LOAD=$!
trap 'kill $LOAD 2>/dev/null' EXIT
trap 'exit 143' TERM INT   # a time limit or a kill still stops the sampler
plan
printf 'job\tnode\tround\tbinding\tcpus\tthreads\tnumactl\tmemory\tstart\tend\texit\n' > "$RUNS"
status=0
for (( r = 1; r <= ROUNDS; r++ )); do
  for i in $(order "$r"); do
    words=()
    while IFS= read -r word; do words+=("$word"); done < <(command_of "$r" "$i")
    echo "== $(date -Is) round $r binding ${PLAN_NAME[$i]}: ${words[*]}"
    # shellcheck disable=SC2086  # the binding's numactl options are separate words
    numactl ${PLAN_ARGS[$i]} --show 2>&1 | sed 's/^/   /'
    start=$(date -Is)
    "${words[@]}"
    rc=$?
    printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$JOB" "$HOST" "$r" "${PLAN_NAME[$i]}" "${PLAN_CPUS[$i]}" \
      "${PLAN_COUNT[$i]}" "${PLAN_ARGS[$i]}" "${PLAN_MEMORY[$i]}" "$start" "$(date -Is)" "$rc" >> "$RUNS"
    echo "   exit $rc"
    (( rc == 0 )) || status=8
  done
done
records end
echo "== exit $status, csv $CSV"
echo "done"
exit $status
