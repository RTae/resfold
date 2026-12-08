#!/usr/bin/env bash
# Prepare shared real-protein inputs and batches on the CPU for AF3, OpenFold3, and Boltz-2.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)

default_py() {
  local cand
  for cand in "$@"; do
    if [[ -x $cand ]]; then
      printf '%s\n' "$cand"
      return 0
    fi
  done
  printf '%s\n' "$1"
}

AF3_PY=${AF3_PY:-$(default_py \
  "$REPO/benchmarks-models/alphafold3/.venv/bin/python" \
  "/home/tae/boltz-cp/benchmarks-models/alphafold3/.venv/bin/python")}
SF_PY=${SF_PY:-${PY:-$(default_py \
  "$REPO/.venv/bin/python" \
  "/home/tae/boltz-cp/.venv/bin/python" \
  "$(command -v python3 || echo python3)")}}
B2_PY=${B2_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/boltz2/bin/python}
B2_WEIGHTS_DIR=${B2_WEIGHTS_DIR:-/mnt/fuse4_data/tae/weights/bench_v2/boltz2}
OF3_PY=${OF3_PY:-/mnt/fuse4_data/tae/venvs/bench_v2/openfold3-p2-0.4.3/bin/python}
OF3_WEIGHTS_DIR=${OF3_WEIGHTS_DIR:-/mnt/fuse4_data/tae/weights/bench_v2/openfold3}

FETCH=$REPO/benchmarks/inputs/fetch_pdb_assembly.py
MSA=$REPO/benchmarks/inputs/colabfold_msa.py
PREP=$REPO/benchmarks/inputs/prep_target.py
CROP=$REPO/benchmarks/inputs/crop_input.py
CONVERT=$REPO/tools/port_accuracy/convert.py
BATCH=$REPO/tools/port_accuracy/batch.py

FOLD_INPUTS="" COMPLEXES="" PDB_ID="" PDB_LIST="" MIN_TOKENS="" SOURCE="" CROPS="" B2_CROPS="" MODELS="" LAYOUT="" OUT="" DRY_RUN=0 COMPACT=0 ALLOW_DROP_NONPOLYMER=0 CANONICALIZE_MODIFIED=0

usage() {
  printf '%s\n' \
    'Usage: prepare_inputs.sh --out DIR [--pdb-list SPEC | --pdb-id ID | --fold-inputs DIR] [options]' \
    'Options: --pdb-list SPEC (comma list of LABEL:PDB_ID or PDB_ID)' \
    '         --min-tokens N (minimum assembly tokens for --pdb-list, default 1000)' \
    '         --allow-drop-nonpolymer --canonicalize-modified' \
    '         --complexes IDS --crop-source ID' \
    '         --crops SPEC (comma list or START:END:STEP)' \
    '         --models LIST (comma subset of af3,openfold3,boltz2)' \
    '         --boltz2-crops SPEC --layout flat|nested --compact --dry-run' \
    'Details: benchmarks/inputs/README.md'
}
fail() { echo "prepare_inputs.sh: $1" >&2; exit 2; }
need() { (($# >= 2)) || fail "$1 needs a value"; }

while (($#)); do
  case $1 in
    --pdb-id) need "$@"; PDB_ID=$2; shift 2 ;;
    --pdb-list) need "$@"; PDB_LIST=$2; shift 2 ;;
    --min-tokens) need "$@"; MIN_TOKENS=$2; shift 2 ;;
    --allow-drop-nonpolymer) ALLOW_DROP_NONPOLYMER=1; shift ;;
    --canonicalize-modified) CANONICALIZE_MODIFIED=1; shift ;;
    --fold-inputs) need "$@"; FOLD_INPUTS=$2; shift 2 ;;
    --complexes) need "$@"; COMPLEXES=$2; shift 2 ;;
    --crop-source) need "$@"; SOURCE=$2; shift 2 ;;
    --crops) need "$@"; CROPS=$2; shift 2 ;;
    --models) need "$@"; MODELS=$2; shift 2 ;;
    --boltz2-crops) need "$@"; B2_CROPS=$2; shift 2 ;;
    --layout) need "$@"; LAYOUT=$2; shift 2 ;;
    --out) need "$@"; OUT=$2; shift 2 ;;
    --compact) COMPACT=1; shift ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown option $1" ;;
  esac
done

[[ -n $OUT ]] || fail "--out is required"
COLABFOLD_CACHE_DIR="${COLABFOLD_CACHE_DIR:-$OUT/colabfold_cache}"
if [[ -n $PDB_LIST ]]; then
  [[ -z $PDB_ID ]] || fail "--pdb-list cannot be combined with --pdb-id"
  [[ -z $FOLD_INPUTS ]] || fail "--pdb-list cannot be combined with --fold-inputs"
  [[ -z $SOURCE ]] || fail "--pdb-list cannot be combined with --crop-source"
  [[ -z $CROPS ]] || fail "--pdb-list cannot be combined with --crops"
  [[ -z $B2_CROPS ]] || fail "--pdb-list cannot be combined with --boltz2-crops"
  MIN_TOKENS=${MIN_TOKENS:-1000}
  LAYOUT=${LAYOUT:-flat}
elif [[ -n $PDB_ID ]]; then
  [[ -z $FOLD_INPUTS ]] || fail "--pdb-id cannot be combined with --fold-inputs"
  [[ -z $SOURCE ]] || fail "--pdb-id cannot be combined with --crop-source"
  [[ -n $CROPS ]] || fail "--pdb-id requires --crops"
  LAYOUT=${LAYOUT:-flat}
else
  [[ -n $FOLD_INPUTS ]] || fail "--fold-inputs, --pdb-id, or --pdb-list is required"
  [[ -z $CROPS || -n $SOURCE ]] || fail "--crops needs --crop-source"
  LAYOUT=${LAYOUT:-nested}
fi
[[ $LAYOUT == flat || $LAYOUT == nested ]] || fail "--layout must be flat or nested, got $LAYOUT"

USE_AF3=0 USE_OF3=0 USE_B2=0
if [[ -n $MODELS ]]; then
  IFS=, read -r -a MODEL_ARR <<< "$MODELS"
  for m in ${MODEL_ARR[@]+"${MODEL_ARR[@]}"}; do
    m=${m//[[:space:]]/}
    case $m in
      af3) USE_AF3=1 ;;
      openfold3) USE_OF3=1 ;;
      boltz2) USE_B2=1 ;;
      "") ;;
      *) fail "unknown model $m (expected af3, openfold3, boltz2)" ;;
    esac
  done
  ((USE_AF3 || USE_OF3 || USE_B2)) || fail "--models selected no models"
elif [[ -n $B2_CROPS ]]; then
  USE_AF3=1
  USE_B2=1
else
  USE_AF3=1
  USE_OF3=1
  USE_B2=1
fi

run() {
  if ((DRY_RUN)); then
    printf '%q ' "$@"
    echo
  else
    "$@"
  fi
}

run_to() {
  local file=$1
  shift
  if ((DRY_RUN)); then
    printf '%q ' "$@"
    echo "> $(printf '%q' "$file")"
  else
    "$@" > "$file"
  fi
}

expand_spec() {
  local spec=$1 start end step rest n item
  [[ -n $spec ]] || return 0
  if [[ $spec == *:* ]]; then
    IFS=: read -r start end step rest <<< "$spec"
    if [[ -n ${rest:-} || ! $start =~ ^[1-9][0-9]*$ || ! $end =~ ^[1-9][0-9]*$ || ! $step =~ ^[1-9][0-9]*$ ]]; then
      echo "error: invalid range spec '$spec' (expected start:end:step of positive integers)" >&2
      return 1
    fi
    if ((10#$start > 10#$end)); then
      echo "error: invalid range spec '$spec' (start > end)" >&2
      return 1
    fi
    for ((n = 10#$start; n <= 10#$end; n += 10#$step)); do
      printf '%s\n' "$n"
    done
  else
    IFS=, read -r -a parts <<< "$spec"
    for item in ${parts[@]+"${parts[@]}"}; do
      item=${item//[[:space:]]/}
      if [[ -n $item ]]; then
        if [[ ! $item =~ ^[1-9][0-9]*$ ]]; then
          echo "error: invalid token count '$item' in '$spec'" >&2
          return 1
        fi
        printf '%s\n' "$((10#$item))"
      fi
    done
  fi
}

B2_CROP_MATCH=""
if [[ -n $B2_CROPS ]]; then
  b2_expanded=$(expand_spec "$B2_CROPS")
  while IFS= read -r n; do
    [[ -n $n ]] || continue
    B2_CROP_MATCH="$B2_CROP_MATCH $n "
  done <<< "$b2_expanded"
fi

in_b2_crops() {
  [[ -n $B2_CROP_MATCH && $B2_CROP_MATCH == *" $1 "* ]]
}

FETCH_EXTRA_ARGS=()
if ((ALLOW_DROP_NONPOLYMER)); then
  FETCH_EXTRA_ARGS+=(--allow-drop-nonpolymer)
fi
if ((CANONICALIZE_MODIFIED)); then
  FETCH_EXTRA_ARGS+=(--canonicalize-modified)
fi

if [[ -n $PDB_ID ]]; then
  PDB_UPPER=$(printf '%s' "$PDB_ID" | tr '[:lower:]' '[:upper:]')
  PDB_LOWER=$(printf '%s' "$PDB_ID" | tr '[:upper:]' '[:lower:]')
  SRC_DIR="$OUT/source/$PDB_LOWER"
  run "$SF_PY" "$FETCH" --pdb-id "$PDB_UPPER" ${FETCH_EXTRA_ARGS[@]+"${FETCH_EXTRA_ARGS[@]}"} --out "$SRC_DIR"
  run "$SF_PY" "$MSA" --out-dir "$SRC_DIR" --cache-dir "$COLABFOLD_CACHE_DIR" "$SRC_DIR/raw/$PDB_LOWER.json"
  SOURCE=$PDB_LOWER
  FOLD_INPUTS=$SRC_DIR
fi

CASE_NAMES=()
CASE_SRC=()
CASE_DESTS=()
CASE_CROPS=()
CASE_B2=()
CASE_FOLD_JSON=()
CROP_LENGTHS=()
WHOLE_CASE_DIRS=()

if [[ -n $PDB_LIST ]]; then
  IFS=, read -r -a PDB_ENTRIES <<< "$PDB_LIST"
  for item in ${PDB_ENTRIES[@]+"${PDB_ENTRIES[@]}"}; do
    item=${item//[[:space:]]/}
    [[ -n $item ]] || continue
    if [[ $item == *:* ]]; then
      label=${item%%:*}
      pdb_raw=${item#*:}
      pdb_upper=$(printf '%s' "$pdb_raw" | tr '[:lower:]' '[:upper:]')
      pdb_lower=$(printf '%s' "$pdb_raw" | tr '[:upper:]' '[:lower:]')
      case_dir_name="${label}_${pdb_lower}"
    else
      pdb_upper=$(printf '%s' "$item" | tr '[:lower:]' '[:upper:]')
      pdb_lower=$(printf '%s' "$item" | tr '[:upper:]' '[:lower:]')
      case_dir_name="$pdb_lower"
    fi
    [[ -n $pdb_upper ]] || fail "empty PDB ID in --pdb-list entry '$item'"
    dest="$OUT/$case_dir_name"
    run mkdir -p "$dest"
    run "$SF_PY" "$FETCH" --pdb-id "$pdb_upper" --min-tokens "$MIN_TOKENS" ${FETCH_EXTRA_ARGS[@]+"${FETCH_EXTRA_ARGS[@]}"} --out "$dest"
    run "$SF_PY" "$MSA" --out-dir "$dest" --cache-dir "$COLABFOLD_CACHE_DIR" "$dest/raw/$pdb_lower.json"
    CASE_NAMES+=("$pdb_lower")
    CASE_SRC+=("$dest/$pdb_lower.json")
    CASE_DESTS+=("$dest")
    CASE_CROPS+=("")
    CASE_B2+=("$USE_B2")
    WHOLE_CASE_DIRS+=("$case_dir_name")
  done
fi

IFS=, read -r -a IDS <<< "$COMPLEXES"
for id in ${IDS[@]+"${IDS[@]}"}; do
  id=${id//[[:space:]]/}
  [[ -n $id ]] || continue
  CASE_NAMES+=("$id")
  CASE_SRC+=("$FOLD_INPUTS/$id.json")
  CASE_DESTS+=("$OUT/$id")
  CASE_CROPS+=("")
  CASE_B2+=("$USE_B2")
done

if [[ -n $CROPS ]]; then
  crop_expanded=$(expand_spec "$CROPS")
  while IFS= read -r n; do
    [[ -n $n ]] || continue
    CROP_LENGTHS+=("$n")
    if [[ $LAYOUT == flat ]]; then
      dest="$OUT/n$n"
    else
      dest="$OUT/$SOURCE/crops/n$n"
    fi
    b2_on=0
    if ((USE_B2)); then
      if [[ -z $B2_CROPS ]] || in_b2_crops "$n"; then
        b2_on=1
      fi
    fi
    CASE_NAMES+=("${SOURCE}_n${n}")
    CASE_SRC+=("$FOLD_INPUTS/$SOURCE.json")
    CASE_DESTS+=("$dest")
    CASE_CROPS+=("$n")
    CASE_B2+=("$b2_on")
  done <<< "$crop_expanded"
fi

((${#CASE_NAMES[@]} > 0)) || fail "no complexes or crop lengths specified"

# Stage 0: Create folders and cropped fold inputs.
for i in "${!CASE_NAMES[@]}"; do
  dest=${CASE_DESTS[$i]}
  src=${CASE_SRC[$i]}
  crop=${CASE_CROPS[$i]}
  name=${CASE_NAMES[$i]}
  run mkdir -p "$dest"
  if [[ -n $crop ]]; then
    cropped="$dest/${name}.json"
    if ((!DRY_RUN)) && [[ -f $cropped ]]; then
      echo "crop done: $cropped"
    else
      run "$SF_PY" "$CROP" crop --fold-input "$src" --tokens "$crop" --out "$cropped" || exit 3
    fi
    run ln -sf "${name}.json" "$dest/fold_input.json"
    CASE_FOLD_JSON+=("$cropped")
  else
    [[ -z $PDB_LIST ]] || run ln -sf "$(basename "$src")" "$dest/fold_input.json"
    CASE_FOLD_JSON+=("$src")
  fi
done

# Stage 1: AF3 staging + CPU featurization.
if ((USE_AF3)); then
  for i in "${!CASE_NAMES[@]}"; do
    dest=${CASE_DESTS[$i]}
    fold_json=${CASE_FOLD_JSON[$i]}
    if ((!DRY_RUN)) && [[ -e $dest/af3_batch.pkl.zst && -f $dest/af3_batch.txt ]]; then
      echo "af3 done: $dest"
      continue
    fi
    run env JAX_PLATFORMS=cpu "$AF3_PY" "$PREP" stage --fold-input "$fold_json" --seeds 1 --out "$dest/af3_input.json"
    run env JAX_PLATFORMS=cpu "$AF3_PY" "$PREP" featurise --fold-input "$dest/af3_input.json" \
      --out-dir "$dest/af3_features"
    if ((DRY_RUN)); then
      batch="$dest/af3_features/${CASE_NAMES[$i]}_seed-1_batch.pkl.zst"
    else
      shopt -s nullglob
      matches=("$dest"/af3_features/*_seed-1_batch.pkl.zst)
      shopt -u nullglob
      ((${#matches[@]} == 1)) || fail "expected 1 AF3 batch under $dest/af3_features, found ${#matches[@]}"
      batch=${matches[0]}
    fi
    run ln -sf "${batch#"$dest"/}" "$dest/af3_batch.pkl.zst"
    run_to "$dest/af3_batch.txt" env JAX_PLATFORMS=cpu "$AF3_PY" "$PREP" describe --batch "$dest/af3_batch.pkl.zst"
  done
fi

write_status_json() {
  local file=$1 status=$2 rc=$3 tokens=$4
  mkdir -p "$(dirname "$file")"
  printf '{\n  "status": "%s",\n  "exit_code": %d,\n  "tokens": %s\n}\n' \
    "$status" "$rc" "${tokens:-null}" > "$file"
}

run_native_pair_batch() {
  local pair=$1 py=$2 weights=$3 dest=$4 fold_json=$5 crop=$6 oom_var=$7
  local sub=$dest/$pair
  if ((!DRY_RUN)) && [[ -f $sub/batch.npz && -f $sub/batch.json ]]; then
    echo "$pair done: $dest"
    return 0
  fi
  if ((!DRY_RUN)) && ((${!oom_var})); then
    write_status_json "$sub/status.json" "skipped_after_oom" 137 "$crop"
    echo "$pair skipped after earlier OOM: $dest"
    return 0
  fi
  run "$SF_PY" "$CONVERT" --pair "$pair" --fold-input "$fold_json" --out-dir "$sub" || exit 3
  local compact_args=()
  if ((COMPACT)) && [[ $pair == openfold3 || $pair == boltz2 ]]; then
    compact_args=(--compact)
  fi
  if ((DRY_RUN)); then
    if [[ $pair == openfold3 ]]; then
      local of3_env
      of3_env=$(dirname "$(dirname "$py")")
      run env SF_DATA="$OUT" OF3_PARITY_ENV="$of3_env" "$py" "$BATCH" \
        --pair "$pair" --inputs "$sub" --weights-dir "$weights" --out "$sub/batch.npz" \
        ${compact_args[@]+"${compact_args[@]}"}
    else
      run "$py" "$BATCH" --pair "$pair" --inputs "$sub" --weights-dir "$weights" --out "$sub/batch.npz" \
        ${compact_args[@]+"${compact_args[@]}"}
    fi
    return 0
  fi
  local rc=0 status="failed"
  set +e
  if [[ $pair == openfold3 ]]; then
    local of3_env
    of3_env=$(cd "$(dirname "$(dirname "$py")")" && pwd)
    SF_DATA="$OUT" OF3_PARITY_ENV="$of3_env" "$py" "$BATCH" \
      --pair "$pair" --inputs "$sub" --weights-dir "$weights" --out "$sub/batch.npz" \
      ${compact_args[@]+"${compact_args[@]}"}
    rc=$?
  else
    "$py" "$BATCH" --pair "$pair" --inputs "$sub" --weights-dir "$weights" --out "$sub/batch.npz" \
      ${compact_args[@]+"${compact_args[@]}"}
    rc=$?
  fi
  set -e
  if ((rc != 0)); then
    if ((rc == 137)); then
      status="oom"
      eval "$oom_var=1"
    fi
    write_status_json "$sub/status.json" "$status" "$rc" "$crop"
    echo "WARNING: $pair featurization failed ($status, rc=$rc) for $dest" >&2
  elif [[ -f $sub/status.json ]]; then
    rm -f "$sub/status.json"
  fi
}

# Stage 2: OpenFold3 conversion + CPU featurization.
if ((USE_OF3)); then
  OF3_OOM=0
  for i in "${!CASE_NAMES[@]}"; do
    run_native_pair_batch openfold3 "$OF3_PY" "$OF3_WEIGHTS_DIR" \
      "${CASE_DESTS[$i]}" "${CASE_FOLD_JSON[$i]}" "${CASE_CROPS[$i]}" OF3_OOM
  done
fi

# Stage 3: Boltz-2 conversion + CPU featurization.
if ((USE_B2)); then
  B2_OOM=0
  for i in "${!CASE_NAMES[@]}"; do
    [[ ${CASE_B2[$i]} == 1 ]] || continue
    run_native_pair_batch boltz2 "$B2_PY" "$B2_WEIGHTS_DIR" \
      "${CASE_DESTS[$i]}" "${CASE_FOLD_JSON[$i]}" "${CASE_CROPS[$i]}" B2_OOM
  done
fi

# Stage 4: Per-length manifests and top-level summary.
for i in "${!CASE_NAMES[@]}"; do
  dest=${CASE_DESTS[$i]}
  fold_json=${CASE_FOLD_JSON[$i]}
  crop=${CASE_CROPS[$i]}
  manifest_args=(--folder "$dest" --fold-input "$fold_json")
  if ((DRY_RUN)); then
    ((USE_AF3)) && manifest_args+=(--af3-describe "$dest/af3_batch.txt")
    ((USE_OF3)) && manifest_args+=(--openfold3-batch-json "$dest/openfold3/batch.json")
    [[ ${CASE_B2[$i]} == 1 ]] && manifest_args+=(--boltz2-batch-json "$dest/boltz2/batch.json")
  else
    if [[ -f $dest/af3_batch.txt ]]; then
      manifest_args+=(--af3-describe "$dest/af3_batch.txt")
    elif [[ -f $dest/af3_status.json ]]; then
      manifest_args+=(--af3-status "$dest/af3_status.json")
    fi
    if [[ -f $dest/openfold3/batch.json ]]; then
      manifest_args+=(--openfold3-batch-json "$dest/openfold3/batch.json")
    elif [[ -f $dest/openfold3/status.json ]]; then
      manifest_args+=(--openfold3-status "$dest/openfold3/status.json")
    fi
    if [[ -f $dest/boltz2/batch.json ]]; then
      manifest_args+=(--boltz2-batch-json "$dest/boltz2/batch.json")
    elif [[ -f $dest/boltz2/status.json ]]; then
      manifest_args+=(--boltz2-status "$dest/boltz2/status.json")
    fi
  fi
  [[ -z $crop ]] || manifest_args+=(--crop "$crop")
  run "$SF_PY" "$CROP" manifest ${manifest_args[@]+"${manifest_args[@]}"} || exit 3
done

if [[ $LAYOUT == flat ]] && ((${#WHOLE_CASE_DIRS[@]} > 0)); then
  cases_csv=$(IFS=,; echo "${WHOLE_CASE_DIRS[*]}")
  run "$SF_PY" "$CROP" summary --root "$OUT" --cases "$cases_csv" --out "$OUT/manifest.json" || exit 3
elif [[ $LAYOUT == flat ]] && ((${#CROP_LENGTHS[@]} > 0)); then
  lengths_csv=$(IFS=,; echo "${CROP_LENGTHS[*]}")
  summary_args=(--root "$OUT" --lengths "$lengths_csv" --out "$OUT/manifest.json")
  [[ -z $PDB_ID ]] || summary_args+=(--source-meta "$SRC_DIR/source_meta.json")
  run "$SF_PY" "$CROP" summary ${summary_args[@]+"${summary_args[@]}"} || exit 3
fi
