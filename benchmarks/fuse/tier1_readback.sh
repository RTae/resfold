#!/bin/bash
# Read checked complex batches through both loaders and print their GPU commands.
# Run in a CPU job before measurement. Commands and input paths: README.md.
set -uo pipefail
CODE_REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
HOME_REPO=/home/tae/boltz-cp
AF3_REPO="${AF3_REPO:-$HOME_REPO/benchmarks-models/alphafold3}"
AF3_PY="${AF3_PY:-$AF3_REPO/.venv/bin/python}"
SF_PY="${SF_PY:-$HOME_REPO/.venv/bin/python}"
INPUTS="${1:-/mnt/fuse4_data/tae/inputs/synthetic/ladder-20261002}"
COMPLEXES="${TIER1_COMPLEXES:-7suc:3072 9rvy:4096 9lay:4608}"
REV=$(git -C "$AF3_REPO" rev-parse HEAD) || { echo "FAIL: no AF3 checkout at $AF3_REPO"; exit 1; }
SUMS="$INPUTS/SHA256SUMS"
[[ -f "$SUMS" ]] || SUMS="$INPUTS/SHA256SUMS_20261002"
echo "== code $(git -C "$CODE_REPO" rev-parse HEAD) in $CODE_REPO, AF3 $REV, inputs $INPUTS, sums $SUMS"
export PYTHONDONTWRITEBYTECODE=1 JAX_PLATFORMS=cpu CUDA_VISIBLE_DEVICES=""
fail=0
for spec in $COMPLEXES; do
  name=${spec%%:*} bucket=${spec#*:}
  rel="complexes/$name/${name}_seed-1_batch.pkl.zst"
  batch="$INPUTS/$rel"
  echo "== $name at bucket $bucket: $batch"
  want=$(awk -v f="$rel" '{p = $2; sub(/^\.\//, "", p)} p == f {print $1}' "$SUMS" 2>/dev/null)
  have=$(sha256sum "$batch" 2>/dev/null | cut -c1-64)
  if [[ -n "$want" && "$have" == "$want" ]]; then
    echo "   1. sha256 $have, as in $(basename "$SUMS")"
  else
    echo "   1. FAIL: sha256 '${have:-no file}', the sums file holds '${want:-no line}'"; fail=1; continue
  fi
  if PYTHONPATH="$AF3_REPO/src" "$AF3_PY" - "$CODE_REPO/benchmarks/fuse" "$batch" "$bucket" "$REV" <<'EOF'
import argparse
import sys

sys.path.insert(0, sys.argv[1])
import official_af3_memory as harness  # noqa: E402

args = argparse.Namespace(batch_cache=sys.argv[2], feature_profile="fold_input", seq_len=int(sys.argv[3]),
                          af3_revision=sys.argv[4])
batch, info = harness._load_batch(args)
assert info["source"] == "fold_input", info
print(f"   2. official AF3 harness: target {info['name']}, {info['num_tokens']} tokens, msa rows "
      f"{info['msa_rows_in_batch']}, features {info['features_sha256'][:16]}")
EOF
  then :; else echo "   2. FAIL: official AF3's _load_batch refused the batch"; fail=1; fi
  if PYTHONPATH="$CODE_REPO:$CODE_REPO/benchmarks/run" "$SF_PY" - "$batch" "$bucket" <<'EOF'
import sys

from official_model import load_batch

from src.models.af3.features import batch_from_arrays

payload = load_batch(sys.argv[1])
batch = batch_from_arrays(payload["batch"], device="cpu")
bucket, tokens = int(batch["seq_mask"].shape[0]), int(batch["seq_mask"].sum())
assert bucket == int(sys.argv[2]), f"bucket {bucket}, expected {sys.argv[2]}"
assert tokens == int(payload["num_tokens"]), f"tokens {tokens} against {payload['num_tokens']}"
assert payload.get("feature_profile") == "fold_input", payload.get("feature_profile")
print(f"   3. StreamFold: bucket {bucket}, {tokens} tokens, msa {list(batch['msa'].shape)}")
EOF
  then :; else echo "   3. FAIL: StreamFold's loader refused the batch"; fail=1; fi
  ok=1
  for arm in S-recompute T1-docker; do
    python3 "$CODE_REPO/benchmarks/fuse/ceiling_probe.py" --arm "$arm" --code-repo "$CODE_REPO" \
      --af3-repo "$AF3_REPO" --dry-run --fake-ceiling 16384 --batch-file "$batch" --input-name "$name" \
      --lengths "$bucket" --no-confirm --no-prepare --samples 5 --recycles 2 --steps 20 > /dev/null || ok=0
  done
  line=$(TIMING_DRY_RUN=1 TIMING_ROOT=/tmp/tier1_readback TIMING_INPUTS="$INPUTS" TIMING_CLUSTER=fuse \
    BOLTZ_CP_REPO="$CODE_REPO" bash "$CODE_REPO/benchmarks/fuse/tier1_timing.sh" "$bucket" 1 "S@$name")
  [[ "$line" == *"--batch-file $batch "* ]] || ok=0
  if (( ok )); then
    echo "   4. ceiling_probe.py --dry-run --batch-file and tier1_timing.sh take this file"
  else
    echo "   4. FAIL: the driver or the timing job does not take $batch"; fail=1
  fi
done
(( fail )) && { echo "FAIL: a complex did not read back"; exit 1; }
echo "== every complex reads back with the code at $(git -C "$CODE_REPO" rev-parse --short=8 HEAD)"
