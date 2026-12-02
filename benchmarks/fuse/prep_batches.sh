#!/bin/bash
# Official AF3 comparison batches (query-only, MSA and templates padded to 1) for the length ceiling.
set -eu
CODE_REPO=/home/tae/boltz-cp
AF3_REPO=$CODE_REPO/benchmarks-models/alphafold3
export PYTHONPATH="$AF3_REPO/src"
export OMP_NUM_THREADS=8 OPENBLAS_NUM_THREADS=8 MKL_NUM_THREADS=8 JAX_PLATFORMS=cpu
REV=$(git -C $AF3_REPO rev-parse HEAD)
for N in "$@"; do
  OUT=${SF_DATA:-/mnt/fuse4_data/tae}/alphafold3-memory/inputs/query_only_comparison_n${N}_${REV:0:12}.pkl.zst
  [ -s "$OUT" ] && { echo "exists $OUT"; continue; }
  $AF3_REPO/.venv/bin/python $CODE_REPO/benchmarks/fuse/official_af3_memory.py prepare \
    --batch-cache "$OUT" --af3-revision "$REV" --seq-len "$N" --feature-profile comparison --seed 1 | tail -3
done
