#!/usr/bin/env bash
# CPU-only Slurm job to prepare 2k..32k real-protein inputs into /home/tae/protein-sequence-input-data.
#
# Submit after owner approval:
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse1 --cpus-per-task=16 --mem=600G -t 08:00:00 -J prep-real-inputs -o /home/tae/protein-sequence-input-data/logs/prep-real-inputs-%j.log /home/tae/resfold/benchmarks/cluster/prep_real_inputs_job.sh'
#
# Optional environment overrides:
#   PREP_OUT=/home/tae/protein-sequence-input-data
#   PREP_PDB=8TU1
#   PREP_TOKENS=2048,4096,8192,12288,16384,20480,24576,28672,32768
#   PREP_MODELS=af3,openfold3,boltz2

set -euo pipefail

REPO="${SF_REPO:-/home/tae/resfold}"
PREP_OUT="${PREP_OUT:-/home/tae/protein-sequence-input-data}"
PREP_PDB="${PREP_PDB:-8TU1}"
PREP_TOKENS="${PREP_TOKENS:-2048,4096,8192,12288,16384,20480,24576,28672,32768}"
PREP_MODELS="${PREP_MODELS:-af3,openfold3,boltz2}"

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

mkdir -p "$PREP_OUT/logs" "$TMPDIR" "$XDG_CACHE_HOME" "$TORCH_HOME" "$HF_HOME" "$MPLCONFIGDIR"

echo "=== ResFold Real-Protein Input Prep ==="
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-local}  Job: ${SLURM_JOB_ID:-local}"
echo "Commit: $(git -C "$REPO" rev-parse --short HEAD 2>/dev/null || echo unknown)"
echo "Out: $PREP_OUT  PDB: $PREP_PDB  Tokens: $PREP_TOKENS  Models: $PREP_MODELS"
df -h "$PREP_OUT"

bash "$REPO/benchmarks/inputs/prepare_inputs.sh" \
  --pdb-id "$PREP_PDB" \
  --crops "$PREP_TOKENS" \
  --models "$PREP_MODELS" \
  --layout flat \
  --out "$PREP_OUT"

if [[ -f $PREP_OUT/manifest.json ]]; then
  echo "=== Top-Level Manifest Summary ($PREP_OUT/manifest.json) ==="
  cat "$PREP_OUT/manifest.json"
fi
