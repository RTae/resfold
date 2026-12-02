#!/bin/bash
# Pair StreamFold and official AF3 memory/time runs on one H100.
# Their existing warm-up policies differ; report the scope. Commands: README.md.
set -uo pipefail
export PYTHONUNBUFFERED=1

REPEATS="${1:-3}"
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 1; }
CODE_REPO="${BOLTZ_CP_REPO:-/home/tae/boltz-cp}"
HOME_REPO=/home/tae/boltz-cp        # the AF3 submodule and its environment live only here
AF3_REPO="${AF3_REPO:-$HOME_REPO/benchmarks-models/alphafold3}"
SF_REPO="$CODE_REPO"
set +u
source "$SF_REPO/benchmarks/cluster/gpu_env.sh"   # $PY, $SF_DATA, the weights, the Triton cache
set -u
# PYTORCH_CUDA_ALLOC_CONF passes through to official_model.py, which records the allocator in effect
ROOT="${GATE_ROOT:-$SF_DATA/run/benchmark_$(date +%Y%m%d)}"
CSV="$ROOT/benchmark_runs.csv"
N="${GATE_N:-1024}"
BATCH=$(batch_for $N)
MODEL_DIR=$(dirname "$STREAMFOLD_AF3_WEIGHTS")
mkdir -p "$ROOT"
REPEAT_FROM="${GATE_REPEAT_FROM:-1}"
[[ -z "${GATE_OFFLOAD_WHOLE_PHASES:-}" ]] || {
  echo "FAIL: GATE_OFFLOAD_WHOLE_PHASES is gone: name the configuration of the offload list in GATE_ARMS"; exit 2; }
[[ "$REPEAT_FROM" =~ ^[1-9][0-9]*$ ]] || { echo "FAIL: GATE_REPEAT_FROM is a positive number, not $REPEAT_FROM"; exit 2; }

# stop rule 4: every job names its commit, and a modified tracked file breaks that name
COMMIT=$(git -C "$CODE_REPO" describe --always --dirty --abbrev=7)
MODIFIED=$(git -C "$CODE_REPO" status --porcelain --untracked-files=no | wc -l)
AF3_REV=$(git -C "$AF3_REPO" rev-parse HEAD)
echo "== git $COMMIT in $CODE_REPO, $MODIFIED modified tracked files, af3 ${AF3_REV:0:12}, job $SLURM_JOB_ID"
(( MODIFIED == 0 )) || [[ "${GATE_ALLOW_DIRTY:-0}" == 1 ]] || {
  echo "FAIL: modified tracked files; commit them or set GATE_ALLOW_DIRTY=1"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader
nvidia-smi --query-gpu=name --format=csv,noheader | grep -q H100 || { echo "FAIL: not an H100"; exit 1; }
[[ -s "$BATCH" ]] || { echo "FAIL: no input cache $BATCH; ceiling_gate_fuse.sh C prepares it"; exit 1; }
[[ "$BATCH" == *"_${AF3_REV:0:12}.pkl.zst" ]] || {
  echo "FAIL: $BATCH is not the cache of af3 ${AF3_REV:0:12}"; exit 1; }

row() {   # ID steps repeat run_dir exit_code
  python3 - "$CSV" "$@" "$SLURM_JOB_ID" "$COMMIT" "$N" <<'EOF'
import csv, json, os, sys
path, arm, steps, repeat, rdir, rc, job, commit, n = sys.argv[1:]
st = {}
try:
    st = json.load(open(os.path.join(rdir, "status.json")))
except (OSError, ValueError):
    pass
full = {}
try:
    full = json.load(open(os.path.join(rdir, "full.json")))
except (OSError, ValueError):
    pass
phase = st.get("phase_seconds") or {}
timing = full.get("timing_seconds") or {}
cols = ["arm", "N", "steps", "repeat", "status", "failure_class", "allocated_peak_gib",
        "reserved_peak_gib", "peak_phase", "trunk_s", "diffusion_s", "whole_run_s", "compile_s",
        "exit_code", "job", "commit", "first_error_line", "allocator"]
out = dict(arm=arm, N=int(n), steps=steps, repeat=repeat, status=st.get("status") or f"exit {rc}",
           failure_class=st.get("failure_class"), allocated_peak_gib=st.get("allocated_peak_gib"),
           reserved_peak_gib=st.get("reserved_peak_gib"), peak_phase=st.get("peak_phase"),
           trunk_s=phase.get("trunk"), diffusion_s=phase.get("diffusion"),
           whole_run_s=st.get("execute_s") if st.get("execute_s") is not None else timing.get("execute"),
           compile_s=st.get("compile_s") if st.get("compile_s") is not None else timing.get("compile"),
           exit_code=rc, job=job, commit=commit, first_error_line=st.get("first_error_line"),
           allocator=st.get("allocator"))
new = not os.path.exists(path)
with open(path, "a", newline="") as f:
    w = csv.DictWriter(f, fieldnames=cols)
    if new:
        w.writeheader()
    w.writerow(out)
print(" ".join(f"{k}={out[k]}" for k in cols[:13]), flush=True)
EOF
}

run_streamfold() {   # ID steps repeat dir. Every StreamFold configuration names its mode.
  local flags=(--mode store)
  [[ "$1" == S-recompute* ]] && flags=(--mode recompute --trimul-band 256)
  # the list of each ID (ceiling_probe.py ARMS); store mode keeps one band of triangle multiplication unless the pair
  # is in host memory in the trunk
  case "$1" in
    S-offload-pair-diffusion | S-recompute-offload-pair-diffusion) flags+=(--offload pair:diffusion) ;;
    S-offload-pair-diffusion-confidence) flags+=(--offload pair:diffusion+confidence) ;;
    S-offload-pair-trunk-diffusion-confidence) flags+=(--trimul-band 256 --offload pair:trunk+diffusion+confidence) ;;
    S-recompute-offload-pair-trunk-diffusion-confidence) flags+=(--offload pair:trunk+diffusion+confidence) ;;
  esac
  ( cd "$SF_REPO" && "$PY" benchmarks/run/official_model.py --batch "$BATCH" --weights "$STREAMFOLD_AF3_WEIGHTS" \
      --kernels triton --band 128 --recycles 2 --samples 1 --steps "$2" --cuda-graph "${flags[@]}" \
      --status-json "$4/status.json" ) > "$4/run.log" 2>&1
}

run_official() {   # steps dir xla_flags; ceiling_probe.py's command and memory settings of C or C-docker
  ( unset XLA_FLAGS XLA_PYTHON_CLIENT_MEM_FRACTION XLA_PYTHON_CLIENT_ALLOCATOR TF_GPU_ALLOCATOR \
      TF_FORCE_UNIFIED_MEMORY JAX_PLATFORMS
    export PYTHONPATH="$AF3_REPO/src" XLA_PYTHON_CLIENT_PREALLOCATE=true XLA_CLIENT_MEM_FRACTION=0.95
    [[ -z "$3" ]] || export XLA_FLAGS="$3"
    mkdir -p "$2/cache/jax" "$2/cache/cuda" "$2/cache/xdg" "$2/tmp"
    export JAX_COMPILATION_CACHE_DIR="$2/cache/jax" CUDA_CACHE_PATH="$2/cache/cuda" \
      XDG_CACHE_HOME="$2/cache/xdg" TMPDIR="$2/tmp" TRITON_CACHE_DIR="$2/tmp/triton"
    "$AF3_REPO/.venv/bin/python" "$SF_REPO/benchmarks/fuse/official_af3_memory.py" full \
      --batch-cache "$BATCH" --output-json "$2/full.json" --status-json "$2/status.json" \
      --af3-revision "$AF3_REV" --seq-len $N --samples 1 --steps "$1" --recycles 2 \
      --feature-profile comparison --flash-attention triton --no-hbm-sampler --seed 1 \
      --parameter-seed 20260921 --model-dir "$MODEL_DIR" ) > "$2/run.log" 2>&1
  local rc=$?
  rm -rf "$2/cache" "$2/tmp"
  return $rc
}

name_of() {   # ID. The configuration's name, for the printed lines.
  case "$1" in
    S) echo "StreamFold store mode" ;;
    S-recompute) echo "StreamFold recompute mode" ;;
    S-offload-pair-diffusion) echo "StreamFold store mode with the pair in host memory in the diffusion phase" ;;
    S-recompute-offload-pair-diffusion)
      echo "StreamFold recompute mode with the pair in host memory in the diffusion phase" ;;
    S-offload-pair-diffusion-confidence)
      echo "StreamFold store mode with the pair in host memory in the diffusion and confidence phases" ;;
    S-offload-pair-trunk-diffusion-confidence)
      echo "StreamFold store mode with the pair in host memory in the trunk, diffusion and confidence phases" ;;
    S-recompute-offload-pair-trunk-diffusion-confidence)
      echo "StreamFold recompute mode with the pair in host memory in the trunk, diffusion and confidence phases" ;;
    C) echo "official AF3 without the Docker XLA flag" ;;
    C-docker) echo "official AF3 with the Docker XLA flag" ;;
    *) echo "unknown configuration" ;;
  esac
}

for steps in ${GATE_STEPS:-20 200}; do
  for arm in ${GATE_ARMS:-S S-recompute C C-docker}; do
    label="$arm"   # the ID
    for (( r = REPEAT_FROM; r < REPEAT_FROM + REPEATS; r++ )); do
      dir="$ROOT/$label/n${N}_s${steps}_r${r}_j$SLURM_JOB_ID"
      [[ ! -e "$dir" ]] || { echo "FAIL: $dir exists. Give each run of this job its own GATE_REPEAT_FROM"; exit 2; }
      mkdir -p "$dir"
      echo "== $label ($(name_of "$arm")) N=$N steps=$steps repeat $r"
      case "$arm" in
        C) run_official "$steps" "$dir" "" ;;
        C-docker) run_official "$steps" "$dir" "--xla_gpu_enable_triton_gemm=false" ;;
        *) run_streamfold "$arm" "$steps" "$r" "$dir" ;;
      esac
      row "$label" "$steps" "$r" "$dir" $?
    done
  done
done

# stop rule 1: store mode (S) at 200 steps against the earlier H100 run's 9.42 s, within 5%, at N=1024 only
python3 - "$CSV" "$SLURM_JOB_ID" "$N" <<'EOF'
import csv, statistics, sys
rows = [r for r in csv.DictReader(open(sys.argv[1])) if r["job"] == sys.argv[2]]
n = int(sys.argv[3])
NAMES = {"S": "StreamFold store mode", "S-recompute": "StreamFold recompute mode",
         "C": "official AF3 without the Docker XLA flag", "C-docker": "official AF3 with the Docker XLA flag"}
def median(arm, steps, key):
    vals = [float(r[key]) for r in rows if r["arm"] == arm and r["steps"] == steps and r[key]]
    return (statistics.median(vals), len(vals)) if vals else (None, 0)
for arm in ("S", "S-recompute", "C", "C-docker"):
    for steps in ("20", "200"):
        t, k = median(arm, steps, "whole_run_s")
        a, _ = median(arm, steps, "allocated_peak_gib")
        print(f"median {NAMES[arm]} ({arm}) steps={steps:>3s}: whole run {t} s, allocated peak {a} GiB "
              f"({k} runs)")
t, _ = median("S", "200", "whole_run_s")
if n != 1024:
    print(f"stop rule 1 applies at N=1024 only, this run is N={n}")
elif t is None:
    print("stop rule 1: store mode (S) gave no 200-step time")
else:
    rel = t / 9.42 - 1
    print(f"stop rule 1: store mode (S) whole run {t:.3f} s against 9.42 s, {100 * rel:+.1f}%, "
          f"{'within' if abs(rel) <= 0.05 else 'OUTSIDE'} 5%")
EOF
echo "== done, rows in $CSV"
