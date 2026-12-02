#!/usr/bin/env bash
# Launch native/ported models through the shared length driver and smoke gates.
# Commands, supported arm discovery and dry-run options: README.md.
set -euo pipefail
ARM=${1:-}
ARMS='LMI4Boltz|Boltz2-cueq|BioIR-Boltz2|BioIR-Boltz2-graph|BioIR-OF3p2|OF3p2-cueq-ds|LMI4Boltz-chunk|MegaFold-random|MegaFold-random-batch5|OpenDDE-cueq|OF3p2-S|OF3p2-S-bf16|OF3p2-S-recompute|Boltz2-S|Boltz2-S-tf32|Boltz2-S-recompute|OpenDDE-S|OpenDDE-S-recompute|OF3p2-pr318|OF3ob-pr321|OF3ob-cueq|Boltz2-S-offload-pair-diffusion|Boltz2-S-offload-pair-diffusion-confidence|Boltz2-S-offload-pair-trunk-diffusion-confidence|Boltz2-S-recompute-offload-pair-diffusion|Boltz2-S-recompute-offload-pair-diffusion-confidence|Boltz2-S-recompute-offload-pair-trunk-diffusion-confidence|OF3p2-S-offload-pair-diffusion-confidence|OF3p2-S-offload-pair-trunk-diffusion-confidence|OF3p2-S-recompute-offload-pair-diffusion-confidence|OF3p2-S-recompute-offload-pair-trunk-diffusion-confidence|OpenDDE-S-offload-pair-diffusion-confidence|OpenDDE-S-offload-pair-trunk-diffusion-confidence|OpenDDE-S-recompute-offload-pair-diffusion-confidence|OpenDDE-S-recompute-offload-pair-trunk-diffusion-confidence'   # the last ones: 2026-10-08, 2026-10-07, 2026-10-11, 2026-10-12, 2026-10-15, and each port's offload lists 2026-10-30
case "$ARM" in LMI4Boltz|Boltz2-cueq|BioIR-Boltz2|BioIR-Boltz2-graph|BioIR-OF3p2|OF3p2-cueq-ds|LMI4Boltz-chunk|OpenDDE-cueq|OF3p2-S|OF3p2-S-bf16|OF3p2-S-recompute|Boltz2-S|Boltz2-S-tf32|Boltz2-S-recompute|OpenDDE-S|OpenDDE-S-recompute|OF3p2-pr318|OF3ob-pr321|OF3ob-cueq|Boltz2-S-offload-pair-diffusion|Boltz2-S-offload-pair-diffusion-confidence|Boltz2-S-offload-pair-trunk-diffusion-confidence|Boltz2-S-recompute-offload-pair-diffusion|Boltz2-S-recompute-offload-pair-diffusion-confidence|Boltz2-S-recompute-offload-pair-trunk-diffusion-confidence|OF3p2-S-offload-pair-diffusion-confidence|OF3p2-S-offload-pair-trunk-diffusion-confidence|OF3p2-S-recompute-offload-pair-diffusion-confidence|OF3p2-S-recompute-offload-pair-trunk-diffusion-confidence|OpenDDE-S-offload-pair-diffusion-confidence|OpenDDE-S-offload-pair-trunk-diffusion-confidence|OpenDDE-S-recompute-offload-pair-diffusion-confidence|OpenDDE-S-recompute-offload-pair-trunk-diffusion-confidence|MegaFold-random|MegaFold-random-batch5) ;;
  *) echo "usage: ceiling.sh $ARMS [search flags]" >&2; exit 2 ;; esac
shift
CODE_REPO=${BOLTZ_CP_REPO:-$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd -P)}
DRIVER="$CODE_REPO/tools/tier2_reference/ceiling.py"
MOUNT=${DATA_ENDPOINT_MOUNT:-/mnt/fuse4_data/tae}
RUN_ROOT=${CEILING_RUN_ROOT:-$MOUNT/run/tier2}
DRIVER_PY=${CEILING_DRIVER_PYTHON:-python3}
GATED=$ARM; [[ -z ${TIER2_PORT_GROUP:-} ]] || GATED=$("$DRIVER_PY" -c 'import sys; sys.path[:0] = sys.argv[1:2]; from fuse.ceiling_probe import port_configuration as c; sys.exit(c(sys.argv[2:]))' "$CODE_REPO/benchmarks" "$ARM" "$@") || exit 2   # gate 11: the configuration of the run (port_ok.sh)
if [[ -n ${TIER2_SMOKE_ROOT:-} || "+${TIER2_PORT_PAIR:-}+${TIER2_PORT_GROUP:-}+" == *"+$GATED+"* ]]; then
  smoke=0; SMOKE_GATE=smoke_ok.sh; [[ "+${TIER2_PORT_PAIR:-}+${TIER2_PORT_GROUP:-}+" != *"+$GATED+"* ]] || SMOKE_GATE=port_ok.sh   # rule 10, part 4
  CEILING_DRIVER_PYTHON="$DRIVER_PY" bash "$CODE_REPO/benchmarks/tier2/$SMOKE_GATE" "${GATED%-batch5}" || smoke=$?   # the batch probe reads MegaFold's smoke
  case $smoke in 0) ;; 1) exit 0 ;; *) exit "$smoke" ;; esac; fi   # 1: the script printed SKIP, and the job leaves ARM out
if [[ ${CEILING_DRY_RUN:-0} == 1 ]]; then
  exec "$DRIVER_PY" "$DRIVER" --arm "$ARM" --code-repo "$CODE_REPO" --run-root "$RUN_ROOT" --csv '' "$@"
fi
[[ -n ${SLURM_JOB_ID:-} ]] || { echo 'FAIL: submit with sbatch' >&2; exit 1; }
GPU_TYPE=${CEILING_GPU:-H100}; [[ $GPU_TYPE == H100 || $GPU_TYPE == 4090 ]] || { echo "FAIL: CEILING_GPU is H100 or 4090, not $GPU_TYPE" >&2; exit 2; }
ACTUAL=$(git -C "$CODE_REPO" rev-parse HEAD)
[[ -n ${CEILING_COMMIT:-} && "$ACTUAL" == "$CEILING_COMMIT" ]] || { echo 'FAIL: set CEILING_COMMIT to this pushed checkout' >&2; exit 1; }
git -C "$CODE_REPO" diff --quiet HEAD -- || { echo 'FAIL: the job checkout has modified tracked files' >&2; exit 1; }
SF_REPO="$CODE_REPO"
set +u
source "$CODE_REPO/benchmarks/cluster/gpu_env.sh"
case "$ARM" in
  BioIR-*) [[ -z $SF_SPACK_CUDA ]] || spack unload "$SF_SPACK_CUDA" >/dev/null 2>&1 ;;   # BioIR's CUDA 13 wheels bring their own libraries
  # The control's DeepSpeed attention was built with CUDA 12.9 for its PyTorch build (benchmarks/programs/openfold3/install_p2.sh)
  OF3p2-cueq-ds) [[ -z $SF_SPACK_CUDA ]] || spack unload "$SF_SPACK_CUDA" >/dev/null 2>&1; spack load cuda@12.9.0 >/dev/null 2>&1
                 echo "== CUDA toolkit of $ARM: $(command -v nvcc || echo none)" ;;
esac; [[ "$ARM" != MegaFold-random* ]] || source "$CODE_REPO/benchmarks/programs/megafold/cuda.sh"   # CUDA 12.8 for DeepSpeed
set -u
unset PYTORCH_CUDA_ALLOC_CONF PYTORCH_ALLOC_CONF
CACHE="$RUN_ROOT/cache/$SLURM_JOB_ID"
export TIER2_JOB_CACHE="$CACHE"   # BioIR puts every cache of a probe here without --fresh-caches
export TRITON_CACHE_DIR="$CACHE/triton" CUDA_CACHE_PATH="$CACHE/cuda"
export TORCH_EXTENSIONS_DIR="$MOUNT/cache/torch_extensions/tier2"
export TORCHINDUCTOR_CACHE_DIR="$CACHE/inductor" XDG_CACHE_HOME="$CACHE/xdg"
export UV_CACHE_DIR="$MOUNT/cache/uv" MPLCONFIGDIR="$CACHE/mpl" NUMBA_CACHE_DIR="$CACHE/numba"
export TORCH_HOME="$MOUNT/cache/torch" HF_HOME="$MOUNT/cache/hf" PIP_CACHE_DIR="$MOUNT/cache/pip"
export PYTHONDONTWRITEBYTECODE=1 WANDB_MODE=disabled OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
mkdir -p "$RUN_ROOT" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$TORCH_EXTENSIONS_DIR" "$XDG_CACHE_HOME" "$MPLCONFIGDIR"
source "$CODE_REPO/benchmarks/cluster/card_guard.sh"
nvidia-smi --query-gpu=name ${SF_NODE:+${SF_CARD:+${SF_CARD_BUS:+--id=$SF_CARD_BUS}}} --format=csv,noheader | grep -q "$GPU_TYPE" || { echo "FAIL: Slurm did not allocate $GPU_TYPE" >&2; exit 1; }   # the card guard's card
echo "== host memory: $(free -g | awk '/^Mem:/ {print $2 " GiB total, " $7 " GiB available"}'), locked-memory limit $(ulimit -l)"   # gate 11, builder item 6, as benchmarks/fuse/band_copy.sh:70
MONITOR=0
if [[ -n ${SF_MONITOR_DIR:-} ]]; then
  source "$CODE_REPO/benchmarks/cluster/job_monitor.sh"
  sf_monitor_start "$SF_MONITOR_DIR"
  MONITOR=1
fi
set +e
"$DRIVER_PY" "$DRIVER" --arm "$ARM" --code-repo "$CODE_REPO" --run-root "$RUN_ROOT" --csv '' "$@" &
pid=$!
trap 'kill -TERM "$pid" 2>/dev/null' TERM
wait "$pid"
rc=$?
while (( rc > 128 )) && kill -0 "$pid" 2>/dev/null; do wait "$pid"; rc=$?; done
set -e
if [[ "$MONITOR" == 1 ]]; then sf_monitor_stop; fi
exit "$rc"
