#!/usr/bin/env bash
# Prepare shared AF3 and Boltz-2 benchmark inputs on the CPU.
set -euo pipefail

REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
AF3_PY=${AF3_PY:-$REPO/benchmarks-models/alphafold3/.venv/bin/python}
SF_PY=${SF_PY:-${PY:-python3}}
B2_PY=${B2_PY:-/mnt/fuse4_data/tae/venvs/boltz2/bin/python}
B2_WEIGHTS_DIR=${B2_WEIGHTS_DIR:-/mnt/fuse4_data/tae/weights/programs/boltz2}
PREP=$REPO/benchmarks/inputs/prep_target.py
CROP=$REPO/benchmarks/inputs/crop_input.py
FOLD_INPUTS="" COMPLEXES="" SOURCE="" CROPS="" B2_CROPS="" OUT="" DRY_RUN=0

usage() {
  printf '%s\n' \
    'Usage: prepare_inputs.sh --fold-inputs DIR --out DIR [options]' \
    'Options: --complexes IDS --crop-source ID --crops START:END:STEP' \
    '         --boltz2-crops START:END:STEP --dry-run' \
    'Details: benchmarks/README.md'
}
fail() { echo "prepare_inputs.sh: $1" >&2; exit 2; }
need() { (($# >= 2)) || fail "$1 needs a value"; }

while (($#)); do
  case $1 in
    --fold-inputs) need "$@"; FOLD_INPUTS=$2; shift 2 ;;
    --complexes) need "$@"; COMPLEXES=$2; shift 2 ;;
    --crop-source) need "$@"; SOURCE=$2; shift 2 ;;
    --crops) need "$@"; CROPS=$2; shift 2 ;;
    --boltz2-crops) need "$@"; B2_CROPS=$2; shift 2 ;;
    --out) need "$@"; OUT=$2; shift 2 ;;
    --dry-run) DRY_RUN=1; shift ;;
    -h|--help) usage; exit 0 ;;
    *) fail "unknown option $1" ;;
  esac
done
[[ -n $FOLD_INPUTS && -n $OUT ]] || fail "--fold-inputs and --out are required"
[[ -z $CROPS || -n $SOURCE ]] || fail "--crops needs --crop-source"

run() {   # run a command, or print it in a dry run
  if ((DRY_RUN)); then printf '%q ' "$@"; echo; else "$@"; fi
}

run_to() {   # run_to FILE COMMAND...: the command's output goes to FILE
  local file=$1
  shift
  if ((DRY_RUN)); then printf '%q ' "$@"; echo "> $(printf '%q' "$file")"; else "$@" > "$file"; fi
}

in_range() {   # in_range N START:END:STEP: whether N is one of the range's lengths
  local n=$1 start end step
  [[ -n $2 ]] || return 1
  IFS=: read -r start end step <<< "$2"
  ((n >= start && n <= end && (n - start) % step == 0))
}

# prepare FOLD_INPUT DEST CROP WITH_BOLTZ2: one folder of the module comment. CROP is empty for a complex.
prepare() {
  local fold_input=$1 dest=$2 crop=$3 boltz2=$4 batch manifest_args=()
  if [[ -f $dest/manifest.json ]]; then
    echo "done: $dest"
    return 0
  fi
  run mkdir -p "$dest"
  if [[ -n $crop ]]; then
    run "$SF_PY" "$CROP" crop --fold-input "$fold_input" --tokens "$crop" --out "$dest/fold_input.json" || exit 3
    fold_input=$dest/fold_input.json
  fi
  run env JAX_PLATFORMS=cpu "$AF3_PY" "$PREP" stage --fold-input "$fold_input" --seeds 1 --out "$dest/af3_input.json"
  run env JAX_PLATFORMS=cpu "$AF3_PY" "$PREP" featurise --fold-input "$dest/af3_input.json" \
    --out-dir "$dest/af3_features"
  if ((DRY_RUN)); then
    batch="$dest/af3_features/<name>_seed-1_batch.pkl.zst"
  else
    batch=$(ls "$dest"/af3_features/*_seed-1_batch.pkl.zst)
  fi
  run ln -sf "${batch#"$dest"/}" "$dest/af3_batch.pkl.zst"
  run_to "$dest/af3_batch.txt" env JAX_PLATFORMS=cpu "$AF3_PY" "$PREP" describe --batch "$dest/af3_batch.pkl.zst"
  if ((boltz2)); then
    run "$SF_PY" "$REPO/tools/port_accuracy/convert.py" --pair boltz2 --fold-input "$fold_input" \
      --out-dir "$dest/boltz2_input" || exit 3
    run "$B2_PY" "$REPO/tools/port_accuracy/batch.py" --pair boltz2 --inputs "$dest/boltz2_input" \
      --weights-dir "$B2_WEIGHTS_DIR" --out "$dest/boltz2_input/batch.npz" || exit 3
    manifest_args+=(--boltz2-batch-json "$dest/boltz2_input/batch.json")
  fi
  [[ -z $crop ]] || manifest_args+=(--crop "$crop")
  run "$SF_PY" "$CROP" manifest --folder "$dest" --fold-input "$fold_input" --af3-describe "$dest/af3_batch.txt" \
    ${manifest_args[@]+"${manifest_args[@]}"} || exit 3
}

IFS=, read -r -a IDS <<< "$COMPLEXES"
for id in ${IDS[@]+"${IDS[@]}"}; do
  prepare "$FOLD_INPUTS/$id.json" "$OUT/$id" "" 1
done
if [[ -n $CROPS ]]; then
  IFS=: read -r start end step <<< "$CROPS"
  for ((n = start; n <= end; n += step)); do
    with_boltz2=0
    if in_range "$n" "$B2_CROPS"; then with_boltz2=1; fi
    prepare "$FOLD_INPUTS/$SOURCE.json" "$OUT/$SOURCE/crops/n$n" "$n" "$with_boltz2"
  done
fi
