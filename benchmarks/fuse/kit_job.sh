#!/bin/bash
# Run AF3 kit calls or isolated length probes, preserving per-item evidence.
# Resume unfinished labels without treating time limits as OOM. See README.md.
set -uo pipefail
CODE_REPO=${BOLTZ_CP_REPO:-$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/../.." && pwd -P)}
[[ -f "$CODE_REPO/benchmarks/cluster/gpu_env.sh" ]] || {
  echo "FAIL: no $CODE_REPO/benchmarks/cluster/gpu_env.sh: export BOLTZ_CP_REPO=<the checkout>, as Slurm runs a copy" \
    "of this script from its spool folder" >&2; exit 1; }
KIT_COMMIT=f4f62fa6592ae4938d49b1757bea0cfeff9f468e
usage() {
  printf '%s\n' 'Usage: kit_job.sh calls FILE | search {h100|a100|jax_s5|jax_s1|torch}' \
    'Details: benchmarks/fuse/README.md' >&2
  exit 2
}
[[ $# -eq 2 ]] || usage
CMD=$1 ARG=$2
case "$CMD" in
  calls) [[ -f "$ARG" ]] || { echo "FAIL: no calls file $ARG" >&2; exit 2; } ;;
  search) [[ "$ARG" =~ ^(h100|a100|jax_s5|jax_s1|torch)$ ]] || usage ;;
  *) usage ;;
esac
for v in KIT_SRC KIT_ENVS KIT_PARAMS KIT_CONFIG KIT_RUN_ROOT; do
  [[ -n "${!v:-}" ]] || { echo "FAIL: set $v" >&2; exit 2; }
done
[[ "$KIT_CONFIG" == h100 || "$KIT_CONFIG" == a100 ]] || { echo "FAIL: KIT_CONFIG is h100 or a100" >&2; exit 2; }
DRY=${KIT_DRY_RUN:-0}
MANIFEST=$KIT_ENVS/install_manifest.json
[[ -f "$MANIFEST" || "$DRY" == 1 ]] || {
  echo "FAIL: no $MANIFEST: run benchmarks/programs/af3_torch_kit/install.sh first" >&2; exit 2; }
NODE_FREE=${KIT_NODE_FREE:-1} BLOCK_TIMER=${KIT_BLOCK_TIMER:-1}
[[ "$NODE_FREE" =~ ^(0|1|record|log)$ ]] || { echo "FAIL: KIT_NODE_FREE is 0, 1, record or log" >&2; exit 2; }
read -ra EXTRA_META <<<"${KIT_EXTRA_META:-}"
for w in ${EXTRA_META[@]+"${EXTRA_META[@]}"}; do
  [[ "$w" =~ ^[a-z][a-z0-9_]*=[^[:space:]]*$ ]] || { echo "FAIL: KIT_EXTRA_META holds '$w', not key=value" >&2; exit 2; }
done

calls_buses() {   # CALLS: the union of the calls' devices= buses, one per line, or exit 1 when a call names none
  local label rest w spec b words=() one=() seen=" "
  while read -r label _ _ _ _ _ _ _ rest; do
    [[ -z "${label:-}" || "$label" == \#* ]] && continue
    spec=""
    read -ra words <<<"${rest:-}"
    for w in ${words[@]+"${words[@]}"}; do
      [[ "$w" == \#* ]] && break
      [[ "$w" == devices=* ]] && { spec=${w#devices=}; break; }
    done
    [[ -n "$spec" ]] || return 1
    IFS=, read -ra one <<<"$spec"
    for b in "${one[@]}"; do
      b=$(tr '[:lower:]' '[:upper:]' <<<"${b: -7}")
      [[ "$seen" == *" $b "* ]] || { seen+="$b "; echo "$b"; }
    done
  done < "$1"
}
if [[ "$CMD" == calls && -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  if ! guard=$(calls_buses "$ARG"); then
    echo "== card guard: none, as a call of $ARG names no devices="
  elif [[ "$DRY" == 1 ]]; then
    echo "== dry run: a job of exactly the GPUs at $(paste -sd' ' - <<<"$guard") guards them"
  else
    n_job=$(nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version --format=csv,noheader 2>/dev/null | grep -c .)
    if [[ $n_job -eq 0 ]]; then   # as card_guard.sh does: no GPU listed, so no check
      echo "FAIL: nvidia-smi gives no GPU, so the card guard cannot check the buses of $ARG"; exit 1
    elif [[ $n_job -gt $(grep -c . <<<"$guard") ]]; then
      echo "== card guard: none, as the calls name $(grep -c . <<<"$guard") buses and the job has $n_job GPUs"
    else
      export SF_REQUIRE_PCI_BUS="$(paste -sd' ' - <<<"$guard")"
    fi
  fi
fi
if [[ "$DRY" == 1 ]]; then   # the guard would read this machine's GPUs
  echo "== dry run: card guard SF_REQUIRE_PCI_BUS='${SF_REQUIRE_PCI_BUS:-}'"
  SF_REQUIRE_PCI_BUS=""
fi
. "$CODE_REPO/benchmarks/cluster/gpu_env.sh"   # the card guard, SF_DATA
. "$CODE_REPO/benchmarks/cluster/job_monitor.sh"
JOB=${SLURM_JOB_ID:-nojob}
NODE=$(hostname -s)
EXPECT_LINK=${KIT_EXPECT_LINK-$([[ "$NODE" == fuse1 ]] && echo 38:00.0=2:16)}
ME=${USER:-$(id -un)}
HOOK=$CODE_REPO/benchmarks/run/kit_hook
LINES=$CODE_REPO/benchmarks/fuse/kit_lines.py
PARSE_PY=$KIT_ENVS/run/bin/python
[[ "$DRY" == 1 && ! -x "$PARSE_PY" ]] && PARSE_PY=python3
export MODEL_OPT_JIT_ROOT=$SF_DATA/cache/kit_af3_torch/jit TMPDIR=$SF_DATA/tmp/kit_$JOB
unset TRITON_CACHE_DIR   # gpu_env.sh's StreamFold cache; the kit keeps its own under MODEL_OPT_JIT_ROOT
mkdir -p "$TMPDIR"   # under SF_DATA, which a dry run may write: its search copies its history here
[[ "$DRY" == 1 ]] || mkdir -p "$MODEL_OPT_JIT_ROOT" "$KIT_RUN_ROOT"
FRESH=$SF_DATA/cache/kit_fresh/$JOB   # the new compile-cache roots of cache=fresh, one per call
[[ "${KIT_KEEP_CACHE:-0}" == 1 ]] || trap 'rm -rf "$FRESH"' EXIT
now() { echo "${EPOCHREALTIME:-$(date +%s)}"; }
CALL_INDEX=0 DRY_LABELS=" "
JAX_READY=""
jax_ready() {   # the JAX kit's tree, revision and manifest, checked once for the job's first kit=jax call
  [[ -n "$JAX_READY" ]] && return 0
  local v rev
  for v in KIT_JAX_SRC KIT_JAX_ENVS; do
    [[ -n "${!v:-}" ]] || { echo "FAIL: set $v for a kit=jax call"; return 2; }
  done
  JAX_MANIFEST=$KIT_JAX_ENVS/install_manifest.json
  if [[ "$DRY" == 1 ]]; then
    JAX_MODEL_DIR=$("$PARSE_PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["model_dir"])' \
      "$JAX_MANIFEST" 2>/dev/null) || JAX_MODEL_DIR="<model_dir of $JAX_MANIFEST>"
    JAX_UNSET=(-u PYTHONPATH) JAX_READY=1
    return 0
  fi
  [[ -f "$JAX_MANIFEST" ]] || { echo "FAIL: no $JAX_MANIFEST: run benchmarks/programs/af3_jax_kit/install.sh first"; return 2; }
  rev=$(git -C "$KIT_JAX_SRC" rev-parse HEAD 2>/dev/null)
  [[ "$rev" == "$KIT_COMMIT" ]] || { echo "FAIL: the JAX kit at $KIT_JAX_SRC is at '$rev', not $KIT_COMMIT"; return 2; }
  [[ -z "$(git -C "$KIT_JAX_SRC" status --porcelain --untracked-files=no)" ]] || {
    echo "FAIL: the JAX kit at $KIT_JAX_SRC has changed tracked files"; return 2; }
  JAX_MODEL_DIR=$("$PARSE_PY" -I -c 'import json, sys; print(json.load(open(sys.argv[1]))["model_dir"])' "$JAX_MANIFEST") ||
    { echo "FAIL: $JAX_MANIFEST names no model_dir"; return 2; }
  JAX_UNSET=(-u PYTHONPATH)
  for v in $(compgen -e | grep -E '^(AF3_JAX_|XLA_|JAX_)'); do JAX_UNSET+=(-u "$v"); done
  echo "== JAX kit revision $rev at $KIT_JAX_SRC, environments $KIT_JAX_ENVS, weights $JAX_MODEL_DIR"
  JAX_READY=1
}
lines() { "$PARSE_PY" -I "$LINES" "$@"; }

echo "== job $JOB on $NODE: kit_job.sh $CMD $ARG, config $KIT_CONFIG, run root $KIT_RUN_ROOT"
echo "== commit $(git -C "$CODE_REPO" rev-parse HEAD)"
echo "== tracked files changed in $CODE_REPO: $(s=$(git -C "$CODE_REPO" status --porcelain --untracked-files=no) && awk 'NF {n++} END {print n + 0}' <<<"$s" || echo unknown)"
kit_rev=$(git -C "$KIT_SRC" rev-parse HEAD 2>/dev/null)
[[ "$DRY" == 1 ]] && kit_rev=${kit_rev:-$KIT_COMMIT}
[[ "$kit_rev" == "$KIT_COMMIT" ]] || { echo "FAIL: the kit at $KIT_SRC is at '$kit_rev', not $KIT_COMMIT"; exit 1; }
[[ "$DRY" == 1 || -z "$(git -C "$KIT_SRC" status --porcelain --untracked-files=no)" ]] || {
  echo "FAIL: the kit at $KIT_SRC has changed tracked files"; exit 1; }
echo "== kit revision $kit_rev"
[[ "$DRY" == 1 ]] || echo "== torch, CUDA, NCCL: $("$KIT_ENVS/torch/bin/python" -I -c 'import torch; print(torch.__version__, torch.version.cuda, ".".join(map(str, torch.cuda.nccl.version())))' 2>&1 | tail -1)"
if [[ "$DRY" == 1 ]]; then
  KIT_MONITOR=0 NODE_FREE=0 GPUS=""
else
  GPUS=$(nvidia-smi --query-gpu=index,name,pci.bus_id,driver_version --format=csv,noheader 2>&1)
fi
echo "== GPUs (index, name, bus, driver):"; sed 's/^/   /' <<<"$GPUS"
[[ "${KIT_MONITOR:-1}" == 1 ]] && sf_monitor_start "${KIT_MONITOR_DIR:-$KIT_RUN_ROOT/monitor}"

others() {   # the user's other running jobs on this node, as "ID NAME" lines (benchmarks/fuse/tier1_timing.sh:231-235)
  local out
  out=$(squeue -a -h -u "$ME" -w "$NODE" -t RUNNING -o "%i %j") || return 1
  awk -v me="$JOB" 'NF && $1 != me' <<<"$out"
}
ISOLATION=$KIT_RUN_ROOT/isolation.log
NODE_FREE_NOW=null
node_check() {   # [LABEL]: stop rule 1, as benchmarks/fuse/tier1_timing.sh:239-254 does; sets NODE_FREE_NOW
  local tries=0 out
  NODE_FREE_NOW=null
  until out=$(others); do
    tries=$((tries + 1))
    if [[ -n "${1:-}" && ( "$NODE_FREE" == record || "$NODE_FREE" == log ) ]]; then
      echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $JOB, call $1: squeue failed, so the node's other jobs are unknown" \
        | tee -a "$ISOLATION"
      return 0
    fi
    (( tries >= 3 )) && { echo "FAIL: squeue failed $tries times, so the node's other jobs are unknown"; exit 3; }
    sleep "${KIT_SQUEUE_RETRY_S:-30}"
  done
  echo "== jobs on $NODE: $(squeue -a -h -w "$NODE" -t RUNNING -o '%i %u %j' 2>/dev/null | tr '\n' ';')"
  NODE_FREE_NOW=true
  [[ -z "$out" ]] && return 0
  NODE_FREE_NOW=false
  if [[ "$NODE_FREE" == 1 || ( "$NODE_FREE" == log && -z "${1:-}" ) ]]; then
    echo "FAIL (stop rule 1): other jobs of $ME on $NODE: $(tr '\n' ';' <<<"$out")"; exit 3
  fi
  echo "$(date -u +%Y-%m-%dT%H:%M:%SZ) job $JOB${1:+, call $1}: other jobs of $ME on $NODE: $(tr '\n' ';' <<<"$out")" \
    | tee -a "$ISOLATION"
}

KIT_ENV=(PATH="$KIT_ENVS/run/bin:$PATH" AF3_TORCH_PY="$KIT_ENVS/torch/bin/python" AF3_TORCH_JAX_PY="$KIT_ENVS/jax/bin/python"
         AF3_TORCH_JAX_REPO="$KIT_ENVS/alphafold" AF3_TORCH_PARAMS_DIR="$KIT_PARAMS" PYTHONHASHSEED=0
         PYTHONPATH="$HOOK" KIT_KEEP_WORK=1)
RUNNING=() RUN_DIR="" CHILD=""
on_term() {   # a time limit is never a memory result: the items still running get the class time_limit
  trap '' TERM
  [[ -n "$CHILD" ]] && kill -TERM "$CHILD" 2>/dev/null
  if [[ -n "$RUN_DIR" && ${#RUNNING[@]} -gt 0 ]]; then
    lines mark "$RUN_DIR" "$(IFS=,; echo "${RUNNING[*]-}")" status=fail failure_class=time_limit only_status=running \
      "first_error_line=SIGTERM at $(date -u +%Y-%m-%dT%H:%M:%SZ), the job's time limit or a cancel"
  fi
  echo "== SIGTERM: the running items are marked time_limit"
  exit 1
}
trap on_term TERM

call_cards() {   # P DEVSPEC: the call's cards as "index<TAB>name<TAB>bus" lines of $GPUS, in rank order
  local P=$1 spec=$2 b line n want=()
  if [[ -z "$spec" ]]; then
    head -n "$P" <<<"$GPUS" | awk -F', ' '{print $1 "\t" $2 "\t" $3}'
    [[ $(grep -c . <<<"$GPUS") -ge $P ]] || { echo "FAIL: the job has fewer than $P GPUs" >&2; return 2; }
    return 0
  fi
  IFS=, read -ra want <<<"$spec"
  [[ ${#want[@]} -eq $P ]] || { echo "FAIL: devices=$spec names ${#want[@]} cards for n_gpu $P" >&2; return 2; }
  [[ $(printf '%s\n' "${want[@]}" | sort -u | grep -c .) -eq $P ]] || { echo "FAIL: devices=$spec repeats a card" >&2; return 2; }
  for b in "${want[@]}"; do
    line=$(awk -F', ' -v b="$b" 'length(b) && toupper(substr($3, length($3) - length(b) + 1)) == toupper(b) {
      print $1 "\t" $2 "\t" $3}' <<<"$GPUS")
    n=$(grep -c . <<<"$line")
    [[ $n -eq 1 ]] || { echo "FAIL: bus $b matches $n GPUs of this job" >&2; return 2; }
    echo "$line"
  done
}

run_call() {   # label mode n_gpu length items recycles steps hooks [words]; returns 4 on the weights stop
  local label=$1 mode=$2 P=$3 N=$4 K=$5 R=$6 S=$7 hooks=$8 k items=() args=() extra=() rc prc
  local w spec="" call_env=() cards dev card bus samples=1 cache="" root state t0 t1 index=$CALL_INDEX kit=torch
  CALL_INDEX=$((CALL_INDEX + 1))
  [[ "$mode" =~ ^(big|fast|exact|off)$ && "$P" =~ ^[1248]$ && "$N" =~ ^[0-9]+$ && "$K" =~ ^[1-9][0-9]*$ &&
     "$R" =~ ^[0-9]+$ && "$S" =~ ^[0-9]+$ && "$hooks" =~ ^[01]$ ]] || {
    echo "FAIL: bad call line: $*"; return 2; }
  for w in "${@:9}"; do
    [[ "$w" == \#* ]] && break   # a comment ends the call line's words
    if [[ "$w" == devices=* && -z "$spec" ]]; then
      spec=${w#devices=}
    elif [[ "$w" =~ ^kit=(torch|jax)$ ]]; then
      kit=${w#kit=}
    elif [[ "$w" =~ ^samples=[1-9][0-9]*$ ]]; then
      samples=${w#samples=}
    elif [[ -z "$cache" && ( "$w" == cache=fresh || "$w" =~ ^cache_from=[A-Za-z0-9_.-]+$ ) ]]; then
      cache=$w
    elif [[ "$w" =~ ^(NCCL|TORCH_NCCL|ROWPAIR)_[A-Z0-9_]+=[^[:space:]]+$ ]]; then
      call_env+=("$w")
    else
      echo "FAIL: bad word '$w' in call $label: kit=torch|jax, devices=BUS,..., samples=S, cache=fresh," \
        "cache_from=LABEL or an NCCL_, TORCH_NCCL_ or ROWPAIR_ variable"; return 2
    fi
  done
  if [[ "$kit" == jax ]]; then
    [[ "$S" == 200 && "$P" == 1 && "$hooks" == 0 ]] || {
      echo "FAIL: bad call line: a JAX call runs 200 steps (the kit has no step flag), one card and no hooks: $*"; return 2; }
    jax_ready || return 2
  fi
  case "$cache" in
    "") root=$MODEL_OPT_JIT_ROOT ;;
    cache=fresh) root=$FRESH/$label ;;
    *) root=$FRESH/${cache#cache_from=}
       [[ -d "$root" || ( "$DRY" == 1 && "$DRY_LABELS" == *" ${cache#cache_from=} "* ) ]] || {
         echo "FAIL: $cache in call $label: no earlier call of this job made $root"; return 2; } ;;
  esac
  DRY_LABELS+=" $label "
  if [[ "$DRY" == 1 ]]; then
    cards=$(printf '%s\t%s\t%s\n' "<cards ${spec:-1 to $P}>" card "${spec:-the first $P of the job}")
  else
    cards=$(call_cards "$P" "$spec" 2>&1) || { echo "$cards"; return 2; }
  fi
  dev=$(cut -f1 <<<"$cards" | paste -sd, -)
  card=$(cut -f2 <<<"$cards" | tr ' ' '_' | paste -sd+ -)
  bus=$(cut -f3 <<<"$cards" | paste -sd+ -)
  call_env=(CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$dev" ${call_env[@]+"${call_env[@]}"})
  # Above P=1 the call log holds NCCL's connection lines, from which kit_lines.py reads the transport. A NCCL_DEBUG
  # word of the call comes later in the environment and wins.
  nccl_dbg=(); [[ "$P" -gt 1 ]] && nccl_dbg=(NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT)
  for ((k = 0; k < K; k++)); do items+=("n${N}_i$k"); done
  RUN_DIR=${CALL_ROOT:-$KIT_RUN_ROOT}/$label
  if [[ -e "$RUN_DIR" && "$DRY" != 1 ]]; then   # a job that stopped or hit its time limit runs again on the same run root
    if lines final "$RUN_DIR" "$(IFS=,; echo "${items[*]}")"; then
      echo "== skip $label: every item has its final status"; RUN_DIR=""; return 0
    fi
    k=1; while [[ -e "$RUN_DIR.try$k" ]]; do k=$((k + 1)); done
    mv "$RUN_DIR" "$RUN_DIR.try$k" && echo "== $label ran before without a final status: kept as $label.try$k"
  fi
  [[ "$NODE_FREE" != 0 ]] && node_check "$label"
  state=empty
  if [[ "$DRY" != 1 ]]; then
    mkdir -p "$RUN_DIR/inputs"
    [[ "$cache" == cache=fresh ]] && rm -rf "$root"   # a call that runs again in the same job starts cold again
    mkdir -p "$root"
    [[ -n "$(ls -A "$root" 2>/dev/null)" ]] && state=filled
  fi
  # MODEL_OPT_JIT_IMAGE names a folder that does not exist, so run.sh seeds nothing into a fresh root
  local cache_env=(MODEL_OPT_JIT_ROOT="$root")
  [[ -n "$cache" ]] && cache_env+=(MODEL_OPT_JIT_IMAGE="$root/.no_image")
  local ngpu=(); [[ "$P" -gt 1 ]] && ngpu=(--n_gpu "$P")
  local run_env check_cmd pred_cmd manifest=$MANIFEST kit_word=() seeds=""
  if [[ "$kit" == jax ]]; then
    manifest=$JAX_MANIFEST kit_word=(kit=jax)
    run_env=(env "${JAX_UNSET[@]}" PATH="$KIT_JAX_ENVS/run/bin:$PATH" AF3_JAX_PY="$KIT_JAX_ENVS/stock/bin/python"
             AF3_JAX_REPO="$KIT_JAX_ENVS/alphafold" AF3_JAX_CACHE_ROOT="$root" PYTHONHASHSEED=0 "${cache_env[@]}"
             "${call_env[@]}")
    check_cmd=(bash "$KIT_JAX_SRC/af3_jax/run.sh" check --config "$KIT_CONFIG" --variant p2 --mode "$mode"
               --model_dir "$JAX_MODEL_DIR")
    for ((k = 1; k <= K; k++)); do seeds+="${seeds:+,}$k"; done
    [[ "$DRY" == 1 ]] || lines input "$N" "n$N" "$RUN_DIR/inputs/n$N.json" "$seeds" || return 1
    args=(--json_path "$RUN_DIR/inputs/n$N.json" --buckets "$N")
    if [[ "$cache" == cache=fresh && "$mode" == off ]]; then
      args+=(--cache_dir "$root/off")
    elif [[ "$cache" == cache_from=* ]]; then
      local class
      class=$(sed -n 's/^\[af3-jax-opt\] ACTIVE .* cache=\([^ ]*\).*$/\1/p' \
              "${CALL_ROOT:-$KIT_RUN_ROOT}/${cache#cache_from=}/call.log" 2>/dev/null | tail -1)
      [[ "$DRY" == 1 ]] && class="<cache= of the ACTIVE line of ${cache#cache_from=}>"
      [[ -n "$class" && "$class" != None ]] || { echo "FAIL: $cache in call $label: that call's ACTIVE line names no cache="; return 2; }
      args+=(--cache_dir "$class")
    fi
    pred_cmd=(bash "$KIT_JAX_SRC/af3_jax/run.sh" pred --config "$KIT_CONFIG" --variant p2 --mode "$mode"
              --model_dir "$JAX_MODEL_DIR" --norun_data_pipeline --output_dir "$RUN_DIR/out"
              --num_diffusion_samples "$samples" --num_recycles "$R" "${args[@]}")
  else
    run_env=(env "${KIT_ENV[@]}" "${cache_env[@]}" ${nccl_dbg[@]+"${nccl_dbg[@]}"} "${call_env[@]}")
    check_cmd=(bash "$KIT_SRC/af3_torch/run.sh" check --config "$KIT_CONFIG" --mode "$mode" ${ngpu[@]+"${ngpu[@]}"})
    for ((k = 0; k < K; k++)); do
      [[ "$DRY" == 1 ]] || lines input "$N" "n${N}_i$k" "$RUN_DIR/inputs/n${N}_i$k.json" || return 1
      args+=(--json_path "$RUN_DIR/inputs/n${N}_i$k.json")
    done
    pred_cmd=(bash "$KIT_SRC/af3_torch/run.sh" pred --config "$KIT_CONFIG" --mode "$mode" ${ngpu[@]+"${ngpu[@]}"}
              --norun_data_pipeline --num_diffusion_samples "$samples" --num_recycles "$R" --diffusion_steps "$S"
              "${args[@]}" --output_dir "$RUN_DIR/out")
  fi
  if [[ "$DRY" == 1 ]]; then
    echo "== dry check $label: $(printf '%q ' "${run_env[@]}" "${check_cmd[@]}")"
    echo "== dry pred $label: $(printf '%q ' "${run_env[@]}" "${pred_cmd[@]}")"
    return 0
  fi
  echo "== check $label: kit $kit, mode $mode, P=$P, cards $card at $bus (indices $dev)${call_env[2]:+, ${call_env[*]:2}}"
  "${run_env[@]}" "${check_cmd[@]}" > "$RUN_DIR/check.log" 2>&1
  sed 's/^/   /' "$RUN_DIR/check.log" | tail -5
  lines active "$RUN_DIR/check.log" "$manifest" ${kit_word[@]+"${kit_word[@]}"}; rc=$?
  [[ $rc -eq 4 ]] && { echo "FAIL (stop rule 6): the weights token of $label"; return 4; }
  [[ $rc -eq 5 ]] && { echo "FAIL: the kit's cache root of $label lies under /home"; return 5; }
  # The call's settings, in the running mark and the parse call: a time-limited item, and each .try<n> folder,
  # still names its run.
  local meta=(label="$label" config="$KIT_CONFIG" mode="$mode" n_gpu="$P" length="$N" recycles="$R" steps="$S"
              hooks="$hooks" card="$card" bus="$bus" slurm_job="$JOB" commit="$(git -C "$CODE_REPO" rev-parse HEAD)"
              node="$NODE" kit_revision="$kit_rev" samples="$samples" call_index="$index" cache_dir="$root"
              cache_state="$state" node_free="$NODE_FREE_NOW" kit="$kit" ${EXTRA_META[@]+"${EXTRA_META[@]}"})
  [[ "$kit" == jax ]] && meta+=(buckets="$N" kit_src="$KIT_JAX_SRC")
  RUNNING=("${items[@]}")
  for ((k = 0; k < K; k++)); do
    lines mark "$RUN_DIR" "${items[k]}" status=running index="$k" first_in_call="$([[ $k -eq 0 ]] && echo 1 || echo 0)" \
      "${meta[@]}"
  done
  [[ "$hooks" == 1 ]] && extra+=(KIT_OPPROF_DIR="$RUN_DIR/opprof")
  [[ "$kit" == jax ]] && extra=()
  if [[ "$P" -gt 1 ]]; then
    extra+=(KIT_COMM_STATS=1)
    [[ "$BLOCK_TIMER" == 1 ]] && extra+=(ROWPAIR_PAIRSTACK_TIMES=1)
  fi
  local from; from=$(sf_monitor_mark 2>/dev/null || echo 0)
  echo "== pred $label: kit $kit, $K items of $N tokens, mode $mode, P=$P, $samples samples, $R recycles, $S steps," \
    "hooks $hooks, cache $root ($state), $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  t0=$(now)
  "${run_env[@]}" ${extra[@]+"${extra[@]}"} "${pred_cmd[@]}" > "$RUN_DIR/call.log" 2>&1 &
  CHILD=$!
  wait "$CHILD"; prc=$?
  CHILD=""
  t1=$(now)
  echo "== pred $label ended with exit $prc at $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  grep -E '\] (ACTIVE|NOT ACTIVE|ITEM|PHASE|PEAK|KERNELS|WEIGHTS|FAILED|PARTIAL|DONE) |UNPINNED|kept work' "$RUN_DIR/call.log" |
    cut -c1-400 | sed 's/^/   /'
  local link_ok=unchecked link="" b one want to
  if [[ "${KIT_MONITOR:-1}" == 1 ]]; then
    link_ok=yes to=$(sf_monitor_mark)
    for b in ${bus//+/ }; do
      want=""
      for w in $EXPECT_LINK; do
        [[ "$(tr '[:lower:]' '[:upper:]' <<<"$b")" == *"$(tr '[:lower:]' '[:upper:]' <<<"${w%%=*}")" ]] && want=${w#*=}
      done
      one=$(SF_EXPECT_LINK=$want sf_monitor_link_check "$from" "$to" "$b") || link_ok=no
      link+="${link:+; }$b $one"
    done
    echo "== $link_ok: $link"
    [[ "$link_ok" == no ]] && echo "WARN (stop rule 3): $label has two busy samples in a row below its card's link, or none: no time record"
  fi
  local work=$RUN_DIR/out/.af3_torch_opt_work why
  if [[ -d "$work" ]]; then
    mkdir -p "$RUN_DIR/kit_logs"
    for f in forward.log featurise.log postprocess.log forward.json featurise.json postprocess.json; do
      [[ -f "$work/$f" ]] && cp -p "$work/$f" "$RUN_DIR/kit_logs/"
    done
    cp -p "$work"/forward.json.rank*.json "$RUN_DIR/kit_logs/" 2>/dev/null
    [[ -d "$work/ranks" ]] && cp -pr "$work/ranks" "$RUN_DIR/kit_logs/"
    # P3's shapes come from each item's batch before the job removes the batches, which hold the alignment
    "$KIT_ENVS/jax/bin/python" -I "$LINES" shapes-npz "$work" "$RUN_DIR/shapes.json" ||
      echo "WARN: no batch shapes of $label (kit_lines.py shapes-npz)"
    find "$work" \( -name '*.npz' -o -name 'batch.pkl' \) -type f -delete
  fi
  if [[ "$kit" == jax ]]; then   # P3's shapes: the fork's featuriser on the CPU, once per length in a job
    local shapes=$TMPDIR/shapes_jax_n$N.json
    [[ -s "$shapes" ]] || env "${JAX_UNSET[@]}" JAX_PLATFORMS=cpu "$KIT_JAX_ENVS/stock/bin/python" -I "$LINES" \
      shapes-fold "$RUN_DIR/inputs/n$N.json" "$N" "$shapes" > "$RUN_DIR/shapes.log" 2>&1 ||
      echo "WARN: no batch shapes of $label: $(tail -1 "$RUN_DIR/shapes.log")"
    [[ -s "$shapes" ]] && cp "$shapes" "$RUN_DIR/shapes.json"
  fi
  lines parse "$RUN_DIR/call.log" "$manifest" "$RUN_DIR" "items=$(IFS=,; echo "${items[*]}")" \
    "logs=$RUN_DIR/kit_logs" rc="$prc" exit_code="$prc" "${meta[@]}" devices="$dev" out="$RUN_DIR/out" \
    shapes="$RUN_DIR/shapes.json" \
    process_wall_s="$(awk -v a="$t0" -v b="$t1" 'BEGIN { printf "%.3f", b - a }')" \
    call_env="$(IFS=';'; echo "${call_env[*]:2}")" link_ok="$link_ok" link="$link" jit_root="$root" \
    block_timer_on="$([[ $P -gt 1 ]] && echo "$BLOCK_TIMER" || echo 0)"; rc=$?
  RUNNING=()
  # A probe of a search keeps the digests of its full confidence files, not the files: they grow as N^2
  [[ "$label" == search_* && -d "$RUN_DIR/out" ]] &&
    find "$RUN_DIR/out" -name '*_confidences.json' ! -name '*_summary_confidences.json' -type f -delete
  # A fit without the kit's work folder lost its reserved peak, which is what runs out of memory. A hooked fit
  # needs every block operation of every block in the model process's profile.
  if [[ "$kit" == torch && ! -d "$work" ]]; then
    echo "FAIL: no kit work folder at $work: the fit items lose their reserved peak and rank logs"
    lines mark "$RUN_DIR" "$(IFS=,; echo "${items[*]}")" status=fail failure_class=error only_status=fit \
      "first_error_line=work folder absent: $work, so no reserved peak"
  fi
  if [[ "$hooks" == 1 ]] && ! why=$(lines hooks "$RUN_DIR/opprof" "$RUN_DIR" "$(IFS=,; echo "${items[*]}")"); then
    echo "FAIL: hooks=1 but $why"
    local bad
    for bad in $(sed -n 's/^incomplete: //p' <<<"$why" | tr ',' ' '); do   # only the fit items that the check names
      lines mark "$RUN_DIR" "$bad" status=fail failure_class=error only_status=fit \
        "first_error_line=$(grep -m1 -F "item $bad:" <<<"$why" || head -1 <<<"$why")"
    done
  fi
  [[ $rc -eq 4 ]] && { echo "FAIL (stop rule 6): the weights token of $label"; return 4; }
  return 0
}

probe_result() {   # DIR K: fit, fail (a memory class), or the class or status of the first item that did not fit
  local N=${1##*_n} k
  "$PARSE_PY" -I -c '
import json, sys
recs = [json.load(open(p)) for p in sys.argv[1:]]
bad = next((r for r in recs if r["status"] != "fit"), None)
print("fit" if bad is None else "fail" if bad["failure_class"] in ("framework_oom", "outside_allocator")
      else bad["failure_class"] or bad["status"])' \
    $(for ((k = 0; k < $2; k++)); do echo "$1/n${N}_i$k.status.json"; done)
}

[[ "$NODE_FREE" == 1 || "$NODE_FREE" == log ]] && node_check
status=0
if [[ "$CMD" == calls ]]; then
  while read -r label mode P N K R S hooks rest; do
    [[ -z "${label:-}" || "$label" == \#* ]] && continue
    [[ -n "${hooks:-}" ]] || { echo "FAIL: a call line has 8 fields before its words: $label $mode $P $N $K $R $S"; status=2; break; }
    read -ra words <<<"${rest:-}"
    run_call "$label" "$mode" "$P" "$N" "$K" "$R" "$S" "$hooks" ${words[@]+"${words[@]}"}; rc=$?
    [[ $rc -eq 0 ]] || { status=$rc; break; }
  done < "$ARG"
elif [[ "$ARG" != h100 && "$ARG" != a100 ]]; then
  parts=("$ARG"); [[ "$ARG" == torch ]] && parts=(torch_s1 torch_s5)
  for part in "${parts[@]}"; do
    CALL_ROOT=$KIT_RUN_ROOT/$part HISTORY=$KIT_RUN_ROOT/$part/search.history opts=()
    if [[ "$DRY" == 1 ]]; then   # the next length from a copy of the history, which the dry run leaves as it is
      copy=$(mktemp) || { echo "FAIL: mktemp could not make a file in TMPDIR=$TMPDIR"; status=2; break; }
      [[ -f "$HISTORY" ]] && cp "$HISTORY" "$copy"
      [[ -f "$KIT_RUN_ROOT/jax_s5/search.history" || "$part" != jax_s1 ]] || printf '6016 fit\n' > "$copy.s5"
      HISTORY=$copy
    else
      mkdir -p "$CALL_ROOT" && touch "$HISTORY"
    fi
    case "$part" in
      jax_s1) opts=(from="$KIT_RUN_ROOT/jax_s5/search.history")
              [[ -f "$HISTORY.s5" ]] && opts=(from="$HISTORY.s5")
              [[ -s "${opts[0]#from=}" ]] || { echo "FAIL: jax_s1 starts from jax_s5's history, ${opts[0]#from=}"; status=2; break; }
              if [[ ! -f "$HISTORY.s5" ]]; then   # a search that a time limit cut gives no 5-sample fit to start from
                s5=$(lines next-length jax_s5 "${opts[0]#from=}")
                [[ "$s5" == stop ]] || { echo "FAIL: jax_s1 starts after jax_s5's search ends, and its next length is $s5"; status=2; break; }
              fi ;;
      torch_s1) [[ -n "${KIT_PRIOR_FIT:-}" ]] && opts+=(prior_fit="$KIT_PRIOR_FIT")
                [[ -n "${KIT_PRIOR_FAIL:-}" ]] && opts+=(prior_fail="$KIT_PRIOR_FAIL") ;;
      torch_s5) opts=(from="$KIT_RUN_ROOT/torch_s1/search.history")
                [[ "$DRY" == 1 && ! -s "${opts[0]#from=}" ]] && { echo "== dry torch_s5: after torch_s1"; continue; } ;;
    esac
    while true; do
      N=$(lines next-length "$part" "$HISTORY" ${opts[@]+"${opts[@]}"}) || { echo "FAIL: $N"; status=1; break 2; }
      [[ "$N" == stop ]] && break
      run_call "search_n$N" big 1 "$N" 1 3 200 0 "kit=${part%_s*}" "samples=${part#*_s}" cache=fresh; rc=$?
      [[ $rc -eq 0 ]] || { status=$rc; break 2; }
      [[ "$DRY" == 1 ]] && break
      result=$(probe_result "$CALL_ROOT/search_n$N" 1)
      echo "$N $result" >> "$HISTORY"
      echo "== search $part: $N $result"
    done
    echo "== search $part: $(tr '\n' ' ' < "$HISTORY")"
    [[ "$DRY" == 1 ]] && rm -f "$HISTORY" "$HISTORY.s5"
  done
else
  HISTORY=$KIT_RUN_ROOT/search_$ARG.history
  touch "$HISTORY"
  mode=${KIT_SEARCH_MODE:-big} R=${KIT_SEARCH_RECYCLES:-2} S=${KIT_SEARCH_STEPS:-20}
  if [[ "$ARG" == h100 ]]; then fit_mode=${KIT_FIT_MODE:-fast} first_k=2; else fit_mode=${KIT_FIT_MODE:-$mode} first_k=1; fi
  while N=$(lines next-length "$ARG" "$HISTORY") && [[ "$N" != stop ]]; do
    K=1; [[ -s "$HISTORY" ]] || K=$first_k   # the first length, in a first run or a rerun
    run_call "search_n$N" "$mode" 1 "$N" "$K" "$R" "$S" 0; rc=$?
    [[ $rc -eq 0 ]] || { status=$rc; break; }
    result=$(probe_result "$KIT_RUN_ROOT/search_n$N" "$K")
    echo "$N $result" >> "$HISTORY"
    echo "== search $ARG: $N $result"
  done
  fit=$(awk '$2 == "fit" {print $1}' "$HISTORY" | sort -n | tail -1)
  if [[ $status -eq 0 && -n "$fit" ]]; then
    run_call "search_fit_n$fit" "$fit_mode" 1 "$fit" 2 "$R" "$S" 0 || status=$?
  fi
fi
[[ "${KIT_MONITOR:-1}" == 1 ]] && sf_monitor_stop
echo "== done: exit $status"
exit "$status"
