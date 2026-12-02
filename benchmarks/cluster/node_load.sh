#!/bin/bash
# Record a node's resource use and jobs over time.

OUT=${1:?usage: node_load.sh OUT_FILE [NODE] [PERIOD]}
NODE=${2:-octave}
PERIOD=${3:-120}
while true; do
  T=$(date -Is)
  echo "$T node $(scontrol -d show node "$NODE" | grep -oE '(GresUsed|CPUAlloc|AllocMem)=[^ ]*' | paste -sd' ' -)" >> "$OUT"
  squeue -h -w "$NODE" -t RUNNING -o '%i %u %j %b %m' | sed "s|^|$T job |" >> "$OUT"
  sleep "$PERIOD"
done
