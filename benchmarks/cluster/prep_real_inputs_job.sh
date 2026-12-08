#!/usr/bin/env bash
# CPU-only Slurm job to prepare 9 real whole-PDB assemblies (2k..32k) into /home/tae/protein-sequence-input-data.
#
# Submit after owner approval:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --cpus-per-task=16 --mem=180G -t 08:00:00 -J prep-real-inputs -o /home/tae/protein-sequence-input-data/logs/prep-real-inputs-%j.log /home/tae/resfold/benchmarks/cluster/prep_real_inputs_job.sh'
#
# Optional environment overrides:
#   PREP_OUT=/home/tae/protein-sequence-input-data
#   PREP_PDB_LIST=2k:30GD,4k:10FD,8k:8VB4,12k:9R9H,16k:8WHT,20k:31LI,24k:9K09,28k:9CBA,32k:9E7Z
#   PREP_MODELS=af3,openfold3,boltz2
#   PREP_MIN_TOKENS=
#   PREP_ALLOW_DROP_NONPOLYMER=0|1
#   PREP_CANONICALIZE_MODIFIED=0|1
#   PREP_COMPACT=0|1

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
PREP_OUT="${PREP_OUT:-/home/tae/protein-sequence-input-data}"
PREP_PDB_LIST="${PREP_PDB_LIST:-2k:30GD,4k:10FD,8k:8VB4,12k:9R9H,16k:8WHT,20k:31LI,24k:9K09,28k:9CBA,32k:9E7Z}"
PREP_MODELS="${PREP_MODELS:-af3,openfold3,boltz2}"
PREP_MIN_TOKENS="${PREP_MIN_TOKENS:-}"
PREP_ALLOW_DROP_NONPOLYMER="${PREP_ALLOW_DROP_NONPOLYMER:-0}"
PREP_CANONICALIZE_MODIFIED="${PREP_CANONICALIZE_MODIFIED:-0}"
PREP_COMPACT="${PREP_COMPACT:-0}"

export CUDA_VISIBLE_DEVICES=""
export JAX_PLATFORMS=cpu
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-16}"
export MKL_NUM_THREADS="$OMP_NUM_THREADS"

DATA_SCRATCH="${SF_DATA:-/mnt/fuse4_data/tae}"
export TMPDIR="${TMPDIR:-$DATA_SCRATCH/tmp/prep_real_inputs}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$DATA_SCRATCH/cache}"
export TORCH_HOME="${TORCH_HOME:-$DATA_SCRATCH/cache/torch}"
export HF_HOME="${HF_HOME:-$DATA_SCRATCH/cache/hf}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$DATA_SCRATCH/cache/matplotlib}"
export COLABFOLD_CACHE_DIR="${COLABFOLD_CACHE_DIR:-$DATA_SCRATCH/cache/colabfold}"

mkdir -p "$PREP_OUT/logs" "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR" "$COLABFOLD_CACHE_DIR"

echo "=== ResFold Real-Protein Input Prep ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Out: $PREP_OUT  PDB list: $PREP_PDB_LIST  Models: $PREP_MODELS"
df -h "$PREP_OUT"

EXTRA_ARGS=()
if [[ -n $PREP_MIN_TOKENS ]]; then
  EXTRA_ARGS+=(--min-tokens "$PREP_MIN_TOKENS")
fi
if [[ $PREP_ALLOW_DROP_NONPOLYMER == 1 ]]; then
  EXTRA_ARGS+=(--allow-drop-nonpolymer)
fi
if [[ $PREP_CANONICALIZE_MODIFIED == 1 ]]; then
  EXTRA_ARGS+=(--canonicalize-modified)
fi
if [[ $PREP_COMPACT == 1 ]]; then
  EXTRA_ARGS+=(--compact)
fi

bash "$REPO/benchmarks/inputs/prepare_inputs.sh" \
  --pdb-list "$PREP_PDB_LIST" \
  --models "$PREP_MODELS" \
  --layout flat \
  ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} \
  --out "$PREP_OUT"

if [[ -f $PREP_OUT/manifest.json ]]; then
  echo "=== Top-Level Manifest Summary ($PREP_OUT/manifest.json) ==="
  cat "$PREP_OUT/manifest.json"
fi
