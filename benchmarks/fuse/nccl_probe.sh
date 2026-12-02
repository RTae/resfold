#!/bin/bash
# Probe GPU groups with one process per NCCL setting and per-launch records.
# Rank order follows the named buses. Commands and options: README.md.
set -uo pipefail
[[ $# -ge 1 ]] || { echo "usage: nccl_probe.sh LABEL=BUS+BUS[+BUS...]@ARMS [...]"; exit 2; }
[[ -n "${NCCL_PROBE_ROOT:-}" ]] || { echo "FAIL: set NCCL_PROBE_ROOT"; exit 2; }
ROOT=$NCCL_PROBE_ROOT
DRY="${NCCL_PROBE_DRY_RUN:-0}"
[[ -n "${SLURM_JOB_ID:-}" || "$DRY" == 1 ]] || { echo "FAIL: submit with sbatch"; exit 1; }
CODE_REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
PY="${NCCL_PROBE_PY:-/home/tae/boltz-cp/.venv/bin/python}"
PROBE="$CODE_REPO/benchmarks/run/nccl_probe.py"
SIZES="${NCCL_PROBE_SIZES:-grid+kit}" WARMUP="${NCCL_PROBE_WARMUP:-5}" TIMED="${NCCL_PROBE_TIMED:-20}"
[[ "$SIZES" =~ ^[a-z0-9+]+$ ]] || { echo "FAIL: NCCL_PROBE_SIZES joins grid, kit and byte counts with +"; exit 2; }
[[ "$WARMUP" =~ ^[1-9][0-9]*$ && "$TIMED" =~ ^[1-9][0-9]*$ ]] || {
  echo "FAIL: NCCL_PROBE_WARMUP and NCCL_PROBE_TIMED are positive whole numbers"; exit 2; }
[[ -z "${NCCL_PROBE_OPS:-}" || "$NCCL_PROBE_OPS" =~ ^[a-z_+]+$ ]] || {
  echo "FAIL: NCCL_PROBE_OPS joins operations with +"; exit 2; }
export PYTHONDONTWRITEBYTECODE=1

LAUNCHES=() BUSES=() LABELS=" "
for spec in "$@"; do
  [[ "$spec" =~ ^([a-z0-9][a-z0-9_-]*)=([0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7](\+[0-9A-Fa-f]{2}:[0-9A-Fa-f]{2}\.[0-7])+)@([ABC]+)$ ]] || {
    echo "FAIL: $spec is not LABEL=BUS+BUS[+BUS...]@ARMS, with ARMS of A, B and C"; exit 2; }
  label=${BASH_REMATCH[1]} group=$(tr 'abcdef' 'ABCDEF' <<<"${BASH_REMATCH[2]}") arms=${BASH_REMATCH[4]}
  [[ "$LABELS" != *" $label "* ]] || { echo "FAIL: the label $label comes twice"; exit 2; }
  LABELS+="$label "
  IFS=+ read -r -a members <<<"$group"
  [[ $(printf '%s\n' "${members[@]}" | sort -u | wc -l) -eq ${#members[@]} ]] || {
    echo "FAIL: $spec names a bus twice"; exit 2; }
  seen=""
  for (( i = 0; i < ${#arms}; i++ )); do
    arm=${arms:i:1}
    [[ "$seen" != *"$arm"* ]] || { echo "FAIL: $spec names arm $arm twice"; exit 2; }
    seen+=$arm
    LAUNCHES+=("$label|$group|$arm|${#members[@]}")
  done
  for b in "${members[@]}"; do
    [[ " ${BUSES[*]:-} " == *" $b "* ]] || BUSES+=("$b")
  done
done
ROW=""
if [[ -n "${SF_NODE:-}${SF_CARD:-}" ]]; then   # the guard reads the row, and the row must hold every named bus
  [[ -n "${SF_NODE:-}" && -n "${SF_CARD:-}" ]] || { echo "FAIL: set both SF_NODE and SF_CARD, or neither"; exit 2; }
  [[ -z "${SF_REQUIRE_PCI_BUS:-}${SF_REQUIRE_PCI_BUS_TRIES:-}" ]] || {
    echo "FAIL: SF_REQUIRE_PCI_BUS or its tries beside SF_NODE and SF_CARD: set the row or the pin, not both"; exit 2; }
  TABLE="${SF_NODE_CARDS:-$CODE_REPO/benchmarks/cluster/README.md}"
  [[ -r "$TABLE" ]] || { echo "FAIL: no node table at $TABLE; set BOLTZ_CP_REPO or SF_NODE_CARDS"; exit 2; }
  CARD_ROW=$(python3 "$CODE_REPO/benchmarks/cluster/node_cards.py" row --node "$SF_NODE" --card "$SF_CARD" --table "$TABLE" 2>&1) || {
    echo "FAIL: node card table: $CARD_ROW"; exit 2; }
  ROW=$(printf '%s\n' "$CARD_ROW" | awk -F= '$1 == "guard_buses" {print $2}' | tr 'abcdef' 'ABCDEF')
  for b in "${BUSES[@]}"; do
    [[ " $ROW " == *" $b "* ]] || {
      echo "FAIL: bus $b is not among the guard_buses '$ROW' of SF_NODE=$SF_NODE SF_CARD=$SF_CARD"; exit 2; }
  done
  GUARD="SF_NODE=$SF_NODE SF_CARD=$SF_CARD, the row's guard_buses $ROW"
else
  export SF_REQUIRE_PCI_BUS="${BUSES[*]}"
  GUARD="SF_REQUIRE_PCI_BUS=$SF_REQUIRE_PCI_BUS"
fi

launch_args() {   # label|buses|arm|ranks -> ARGS of nccl_probe.py run
  local label group arm ranks ops
  IFS='|' read -r label group arm ranks <<<"$1"
  ops=${NCCL_PROBE_OPS:-}
  if [[ -z "$ops" ]]; then
    if (( ranks == 2 )); then ops=sendrecv+oneway+all_gather+all_to_all; else ops=sendrecv+all_gather+all_to_all; fi
  fi
  ARGS=("$PROBE" run --buses "$group" --arm "$arm" --ops "$ops" --sizes "$SIZES" --warmup "$WARMUP"
        --timed "$TIMED" --out "$ROOT/${label}_$arm")
}
if [[ "$DRY" == 1 ]]; then
  echo "guard $GUARD"
  for l in "${LAUNCHES[@]}"; do
    launch_args "$l"
    printf 'launch %s %s %s' "${l%%|*}" "$(cut -d'|' -f3 <<<"$l")" "$PY"; printf ' %q' "${ARGS[@]}"; printf '\n'
  done
  exit 0
fi
[[ -f "$PROBE" ]] || { echo "FAIL: no $PROBE"; exit 1; }
# The card guard runs in this job's own shell and ends the job itself when it refuses a card.
. "$CODE_REPO/benchmarks/cluster/card_guard.sh" || { echo "FAIL: no card guard in $CODE_REPO"; exit 1; }
# The row's guard points CUDA at the row's one card (benchmarks/cluster/card_guard.sh:276). Each launch names its own cards
# (nccl_probe.py:428), and the topology probe below reads every GPU of the job.
[[ -z "$ROW" ]] || unset CUDA_DEVICE_ORDER CUDA_VISIBLE_DEVICES SF_CARD_BUS
. "$CODE_REPO/benchmarks/cluster/job_monitor.sh" || { echo "FAIL: no job_monitor.sh in $CODE_REPO"; exit 1; }
HAVE=" $(nvidia-smi --query-gpu=pci.bus_id --format=csv,noheader 2>/dev/null | awk '{print toupper(substr($1, length($1) - 6))}' | tr '\n' ' ')"
for b in "${BUSES[@]}"; do
  [[ "$HAVE" == *" $b "* ]] || { echo "FAIL: bus $b is no GPU of this job; its GPUs:$HAVE"; exit 5; }
done
NODE=$(hostname -s)
ME=${USER:-$(id -un)}
echo "== job $SLURM_JOB_ID on $NODE: ${#LAUNCHES[@]} launches of $*; guard on ${SF_REQUIRE_PCI_BUS:-$GUARD}"
others() {   # the user's other running jobs on this node, as "ID NAME" lines. Fails when squeue fails.
  local out
  out=$(squeue -a -h -u "$ME" -w "$NODE" -t RUNNING -o "%i %j") || return 1
  awk -v me="$SLURM_JOB_ID" 'NF && $1 != me' <<<"$out"
}
everyone() {   # every user's jobs on the node, and the node's GPUs and CPUs in use
  squeue -a -h -w "$NODE" -o "%i %u %P %T %M %b %C %j" 2>&1
  scontrol show node -d "$NODE" 2>/dev/null | grep -oE "(GresUsed|CPUAlloc|AllocTRES)=[^ ]*" | tr '\n' ' '
  echo
}
tries=0
until OTHERS=$(others); do
  tries=$((tries + 1))
  if (( tries >= 3 )); then
    echo "FAIL: squeue failed $tries times, so the node's other jobs are unknown; no launch started"
    exit 4
  fi
  echo "WARN: squeue failed; trying again in ${NCCL_PROBE_SQUEUE_RETRY_S:-30} s"
  sleep "${NCCL_PROBE_SQUEUE_RETRY_S:-30}"
done
if [[ -n "$OTHERS" ]]; then
  echo "FAIL: the probe needs the node free of $ME's other jobs (stop rule 1): $(tr '\n' ';' <<<"$OTHERS")"
  exit 3
fi
mkdir -p "$ROOT"
echo "== commit $(git -C "$CODE_REPO" rev-parse HEAD 2>/dev/null || echo unknown) of $CODE_REPO"
echo "== tracked files changed in $CODE_REPO: $(s=$(git -C "$CODE_REPO" status --porcelain --untracked-files=no 2>/dev/null) && awk 'NF {n++} END {print n + 0}' <<<"$s" || echo unknown)"
echo "== driver $(nvidia-smi --query-gpu=driver_version --format=csv,noheader 2>/dev/null | head -1)"
for view in "topo -m" "topo -p2p r" "topo -p2p w"; do
  echo "== nvidia-smi $view"
  # shellcheck disable=SC2086
  nvidia-smi $view 2>&1
done
echo "== /proc/cmdline: $(cat /proc/cmdline 2>/dev/null || echo unreadable)"
echo "== the IOMMU lines of dmesg"
if lines=$(dmesg 2>/dev/null); then grep -i -E 'iommu|dmar|amd-vi' <<<"$lines" | head -40; else echo "dmesg unreadable"; fi
echo "== CUDA's peer access over the job's GPUs"
"$PY" "$PROBE" topology --out "$ROOT/topology_${SLURM_JOB_ID}.json" || echo "WARN: the topology probe failed"
sf_monitor_start "${SF_MONITOR_DIR:-$ROOT/monitor}"
trap 'sf_monitor_stop' EXIT
ARMLOG="$ROOT/arms_${SLURM_JOB_ID}.tsv"
[[ -s "$ARMLOG" ]] || printf 'label\tarm\tbuses\tstart\tend\texit\tsamples_from\tsamples_to\n' > "$ARMLOG"
FAILED=""
for l in "${LAUNCHES[@]}"; do
  IFS='|' read -r label group arm _ <<<"$l"
  if ! o=$(others); then
    echo "$(date -Is) job $SLURM_JOB_ID, launch $label $arm: squeue failed, so the node's other jobs are unknown;" \
      "the job stops before this launch" | tee -a "$ROOT/isolation.log"
    exit 4
  fi
  if [[ -n "$o" ]]; then
    echo "$(date -Is) job $SLURM_JOB_ID, launch $label $arm: other jobs of $ME on $NODE: $(tr '\n' ';' <<<"$o");" \
      "the job stops before this launch (stop rule 1)" | tee -a "$ROOT/isolation.log"
    exit 3
  fi
  launch_args "$l"
  mkdir -p "$ROOT/${label}_$arm"
  echo "===== before $label $arm: every job on $NODE"
  everyone
  start=$(date -Is)
  from=$(sf_monitor_mark)
  echo "===== $start launch $label arm $arm on $group: $PY ${ARGS[*]}"
  "$PY" "${ARGS[@]}"
  rc=$?
  end=$(date -Is)
  to=$(sf_monitor_mark)
  printf '%s\t%s\t%s\t%s\t%s\t%s\t%s\t%s\n' "$label" "$arm" "$group" "$start" "$end" "$rc" "$from" "$to" >> "$ARMLOG"
  echo "===== $end exit $rc"
  echo "===== after $label $arm: every job on $NODE"
  everyone
  [[ "$rc" == 0 ]] || { FAILED+=" ${label}_$arm"; echo "WARN: launch $label $arm failed with exit $rc; the job goes on"; }
done
echo "== done $(date -Is); rows in $ARMLOG${FAILED:+; failed:$FAILED}"
