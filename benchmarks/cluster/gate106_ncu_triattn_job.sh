#!/usr/bin/env bash
# Ready-to-submit Slurm wrapper for Gate 106 Tier 2 Check C: Isolated SM120 (gb202) Nsight Compute TriAttn Profile.
#
# Defaults to fuse2 RTX 5090 (SM120 gb202, isolated allocation); override to fuse3/pro6000-16 once fuse3 recovers.
# Submit ONLY after explicit owner approval (use '+' instead of ',' inside --export because Slurm splits commas):
# 1) Isolated fuse2 RTX 5090 (default):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse2 --gres=gpu:5090:2 --cpus-per-task=16 --mem=180G -t 01:00:00 -J rf-g106-ncu -o /mnt/fuse4_data/tae/measure/logs/rf-g106-ncu-%j.log --open-mode=append --export=ALL,SF_NODE=fuse2,SF_CARD=5090,NCU_N=3802,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate106_ncu_triattn /home/tae/resfold/benchmarks/cluster/gate106_ncu_triattn_job.sh'
#
# 2) Isolated fuse3 RTX PRO 6000 (override):
#   ssh -n -o ConnectTimeout=15 -o ServerAliveInterval=10 -o ServerAliveCountMax=2 fuse \
#     'sbatch -p Star --nodelist=fuse3 --gres=gpu:PRO6000:1 --cpus-per-task=16 --mem=180G -t 01:00:00 -J rf-g106-ncu -o /mnt/fuse4_data/tae/measure/logs/rf-g106-ncu-%j.log --open-mode=append --export=ALL,SF_NODE=fuse3,SF_CARD=pro6000-16,NCU_N=3802,OUT_DIR=/mnt/fuse4_data/tae/measure/runs/gate106_ncu_triattn /home/tae/resfold/benchmarks/cluster/gate106_ncu_triattn_job.sh'

set -euo pipefail
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

REPO="${SF_REPO:-/home/tae/resfold}"
export BACKEND="${BACKEND:-cute}"
if [[ -z "${SF_REQUIRE_PCI_BUS:-}" ]]; then
  export SF_NODE="${SF_NODE:-fuse2}"
  export SF_CARD="${SF_CARD:-5090}"
fi

# Source card_guard.sh explicitly before gpu_env.sh (re-sourcing is idempotent per card_guard.sh:124).
source "$REPO/benchmarks/cluster/card_guard.sh"
source "$REPO/benchmarks/cluster/gpu_env.sh"

if [[ -z "${CUDA_HOME:-}" ]] && command -v nvcc >/dev/null 2>&1; then
  export CUDA_HOME="$(dirname "$(dirname "$(command -v nvcc)")")"
fi

JOB_TAG="${SLURM_JOB_ID:-local}"
RUN_TAG="${RUN_TAG:-$(date +%Y%m%d-%H%M%S)-${JOB_TAG}}"
OUT_DIR="${OUT_DIR:-$SF_DATA/measure/runs/gate106_ncu_triattn_${RUN_TAG}}"

# Keep all caches, logs, temp dirs, and outputs strictly under $SF_DATA (never /home on fuse).
if [[ -d /mnt/fuse4_data/tae ]]; then
  case "$OUT_DIR/" in
    /home/*)
      echo "ERROR: OUT_DIR='$OUT_DIR' must be under \$SF_DATA, not /home" >&2
      exit 2
      ;;
  esac
fi

export TRITON_CACHE_DIR="${TRITON_CACHE_DIR:-$SF_DATA/cache/triton-resfold}"
export CUDA_CACHE_PATH="${CUDA_CACHE_PATH:-$SF_DATA/cache/nv_compute}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache}"
export TORCH_HOME="${TORCH_HOME:-$SF_DATA/cache/torch}"
export HF_HOME="${HF_HOME:-$SF_DATA/cache/hf}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions_gate106}"
export RESFOLD_CUTE_CACHE_DIR="${RESFOLD_CUTE_CACHE_DIR:-$SF_DATA/cache/cute-resfold}"
mkdir -p \
  "$SF_DATA/tmp" \
  "$TRITON_CACHE_DIR" \
  "$CUDA_CACHE_PATH" \
  "$MPLCONFIGDIR" \
  "$XDG_CACHE_HOME" \
  "$TORCH_HOME" \
  "$HF_HOME" \
  "$TORCH_EXTENSIONS_DIR" \
  "$RESFOLD_CUTE_CACHE_DIR" \
  "$SF_DATA/measure/logs" \
  "$OUT_DIR"

# Private ncu TMPDIR allocated before the first ncu call; trap removes only this child directory.
NCU_TMP_PARENT="$(cd -P -- "${SF_DATA}/tmp" && pwd -P)"
[[ -d "$NCU_TMP_PARENT" && -w "$NCU_TMP_PARENT" && -x "$NCU_TMP_PARENT" ]] || {
  echo "ERROR: ncu tmp parent is not writable: $NCU_TMP_PARENT" >&2
  exit 2
}
TMPDIR="$(mktemp -d "${NCU_TMP_PARENT}/gate106_ncu_${JOB_TAG}.XXXXXX")"
export TMPDIR
trap 'rm -rf "$TMPDIR"' EXIT

# Enforce isolated node policy for ncu profiles of record unless explicitly overridden.
NODE_SHORT="$(hostname -s)"
if [[ -n "${SLURM_JOB_ID:-}" ]] && command -v squeue >/dev/null 2>&1; then
  ME="${USER:-$(id -un)}"
  OTHERS="$(squeue -a -h -u "$ME" -w "$NODE_SHORT" -t RUNNING -o "%i %j" | awk -v me="$SLURM_JOB_ID" 'NF && $1 != me' || true)"
  if [[ -n "$OTHERS" ]]; then
    if [[ "${SF_ALLOW_SHARED_NODE_NCU:-0}" == "1" ]]; then
      echo "WARN: SF_ALLOW_SHARED_NODE_NCU=1: sharing $NODE_SHORT with: $OTHERS"
    else
      echo "ERROR: another running job of $ME shares $NODE_SHORT ($OTHERS); refusing non-isolated ncu run" >&2
      exit 3
    fi
  fi
fi

# Fail loudly if kernel driver restricts GPU hardware counters to admin only.
if grep -qs '^RmProfilingAdminOnly: *1' /proc/driver/nvidia/params 2>/dev/null && (( EUID != 0 )); then
  echo "ERROR: RmProfilingAdminOnly=1 in /proc/driver/nvidia/params (ERR_NVGPUCTRPERM); GPU performance counters are admin-only on $(hostname)" >&2
  exit 2
fi

if [[ ! -x "$PY" ]]; then
  echo "ERROR: Python executable not found or not executable: $PY" >&2
  exit 2
fi

# Resolve Nsight Compute from spack CUDA via cuda_tool.sh (cd "$SF_REPO" already ran in gpu_env.sh).
NCU_BIN="$(bash benchmarks/cluster/cuda_tool.sh ncu)" || {
  echo "ERROR: failed to resolve ncu via benchmarks/cluster/cuda_tool.sh" >&2
  exit 2
}
[[ "$NCU_BIN" == /* && -x "$NCU_BIN" ]] || {
  echo "ERROR: resolved ncu path is not executable: '$NCU_BIN'" >&2
  exit 2
}

GIT_HEAD="$(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
GPU_CC="$(nvidia-smi ${SF_CARD_BUS:+--id="$SF_CARD_BUS"} --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1 | tr -d ' \t')"
DEFAULT_CHIP="gb202"
case "$GPU_CC" in
  12.0) DEFAULT_CHIP="gb202" ;;
  9.0) DEFAULT_CHIP="gh100" ;;
  8.9) DEFAULT_CHIP="ad102" ;;
  8.0) DEFAULT_CHIP="ga100" ;;
esac
NCU_CHIP="${NCU_CHIP:-$DEFAULT_CHIP}"
NCU_N="${NCU_N:-3802}"
NCU_KERNELS="${NCU_KERNELS:-bf16_cute+fp8_cute+nvfp4_gate91+biaslse_20}"

echo "=== ResFold Gate 106 NCU TriAttn Profile ($RUN_TAG) ==="
echo "Commit: $GIT_HEAD"
echo "Host: $(hostname)  Node: ${SLURM_NODELIST:-$NODE_SHORT}  SLURM_JOB_ID: $JOB_TAG"
echo "SF_NODE: ${SF_NODE:-unset}  SF_CARD: ${SF_CARD:-unset}  SF_CARD_BUS: ${SF_CARD_BUS:-unset}  SF_SPACK_CUDA: ${SF_SPACK_CUDA:-unset}"
echo "NCU_BIN: $NCU_BIN  NCU_CHIP: $NCU_CHIP (CC=${GPU_CC:-unknown})  TMPDIR: $TMPDIR  NCU_N: $NCU_N  Out: $OUT_DIR"

echo "=== Preflight: ncu --version ==="
NCU_VERSION_OUT="$("$NCU_BIN" --version 2>&1)"
printf '%s\n' "$NCU_VERSION_OUT"

{
  echo "commit=$GIT_HEAD"
  echo "host=$(hostname)"
  echo "slurm_job_id=$JOB_TAG"
  echo "sf_node=${SF_NODE:-unset}"
  echo "sf_card=${SF_CARD:-unset}"
  echo "sf_card_bus=${SF_CARD_BUS:-unset}"
  echo "sf_spack_cuda=${SF_SPACK_CUDA:-unset}"
  echo "ncu_bin=$NCU_BIN"
  echo "ncu_version=$(printf '%s\n' "$NCU_VERSION_OUT" | tail -n 1)"
  echo "compute_cap=${GPU_CC:-unknown}"
  echo "ncu_chip=$NCU_CHIP"
  echo "tmpdir=$TMPDIR"
  echo "ncu_n=$NCU_N"
  nvidia-smi ${SF_CARD_BUS:+--id="$SF_CARD_BUS"} --query-gpu=index,name,uuid,pci.bus_id,driver_version,compute_cap --format=csv,noheader
} | tee "$OUT_DIR/ncu_env.txt"

# Preflight: query metrics by chip (capture stderr separately without swallowing it).
METRICS_QUERY_FILE="$OUT_DIR/ncu_${NCU_CHIP}_metrics.txt"
METRICS_QUERY_ERR="$OUT_DIR/ncu_${NCU_CHIP}_metrics.err"
echo "=== Preflight: ncu --query-metrics --chip $NCU_CHIP ==="
set +e
"$NCU_BIN" --query-metrics --chip "$NCU_CHIP" > "$METRICS_QUERY_FILE" 2> "$METRICS_QUERY_ERR"
QUERY_RC=$?
set -e
head -n 40 "$METRICS_QUERY_FILE"
if [[ -s "$METRICS_QUERY_ERR" ]]; then
  echo "=== ncu --query-metrics stderr (first 40 lines) ===" >&2
  head -n 40 "$METRICS_QUERY_ERR" >&2
fi

if grep -qiE 'ERR_NVGPUCTRPERM|RmProfilingAdminOnly' "$METRICS_QUERY_FILE" "$METRICS_QUERY_ERR"; then
  echo "ERROR: ERR_NVGPUCTRPERM during ncu --query-metrics --chip $NCU_CHIP (see $METRICS_QUERY_FILE and $METRICS_QUERY_ERR)" >&2
  exit 2
fi
if (( QUERY_RC != 0 )) || grep -qE '==ERROR==|ERR_' "$METRICS_QUERY_FILE" \
    || grep -qiE 'lock|\bERR\b|ERR_|==ERROR==' "$METRICS_QUERY_ERR" || [[ ! -s "$METRICS_QUERY_FILE" ]]; then
  echo "ERROR: ncu --query-metrics --chip $NCU_CHIP failed (rc=$QUERY_RC; see $METRICS_QUERY_FILE and $METRICS_QUERY_ERR)" >&2
  exit 2
fi

LISTED_METRICS="$(awk 'NF { print $1 }' "$METRICS_QUERY_FILE" | sort -u)"

# Exact metric set covering every limiter regex in ncu_limiter_summary.py plus clocks, DRAM bytes
# (both gh100 dram__bytes_read and gb202 dram__bytes_op_read), L2/L1TEX, residency, and warp stalls.
NCU_METRICS_WANT_LIST=(
  "gpu__time_duration.sum"
  "sm__cycles_elapsed.avg.per_second"
  "lts__cycles_elapsed.avg.per_second"
  "dram__cycles_elapsed.avg.per_second"
  "sm__throughput.avg.pct_of_peak_sustained_elapsed"
  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_elapsed"
  "sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_xu.sum"
  "sm__inst_executed_pipe_xu.avg.pct_of_peak_sustained_elapsed"
  "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_elapsed"
  "sm__inst_executed_pipe_fma.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_elapsed"
  "sm__inst_executed_pipe_alu.avg.pct_of_peak_sustained_active"
  "sm__inst_executed_pipe_uniform.avg.pct_of_peak_sustained_elapsed"
  "sm__issue_active.avg.pct_of_peak_sustained_elapsed"
  "smsp__issue_active.avg.pct_of_peak_sustained_active"
  "smsp__inst_executed.sum"
  "sm__warps_active.avg.pct_of_peak_sustained_active"
  "sm__warps_active.avg.per_cycle_active"
  "dram__throughput.avg.pct_of_peak_sustained_elapsed"
  "dram__bytes_read.sum"
  "dram__bytes_write.sum"
  "dram__bytes_op_read.sum"
  "dram__bytes_op_write.sum"
  "lts__t_bytes.sum"
  "lts__throughput.avg.pct_of_peak_sustained_elapsed"
  "l1tex__m_xbar2l1tex_read_bytes.sum.pct_of_peak_sustained_elapsed"
  "l1tex__throughput.avg.pct_of_peak_sustained_elapsed"
  "launch__registers_per_thread"
  "launch__shared_mem_per_block_dynamic"
  "launch__shared_mem_per_block_static"
  "launch__block_size"
  "launch__grid_size"
  "launch__occupancy_limit_registers"
  "launch__occupancy_limit_shared_mem"
  "launch__occupancy_limit_warps"
  "launch__occupancy_limit_blocks"
  "smsp__average_warps_issue_stalled_long_scoreboard_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_short_scoreboard_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_math_pipe_throttle_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_mio_throttle_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_wait_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_barrier_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_lg_throttle_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_tex_throttle_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_not_selected_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_selected_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_branch_resolving_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_dispatch_stall_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_drain_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_membar_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_no_instruction_per_issue_active.ratio"
  "smsp__average_warps_issue_stalled_sleeping_per_issue_active.ratio"
  "smsp__warp_issue_stalled_long_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_short_scoreboard_per_warp_active.pct"
  "smsp__warp_issue_stalled_math_pipe_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_mio_throttle_per_warp_active.pct"
  "smsp__warp_issue_stalled_wait_per_warp_active.pct"
  "smsp__warp_issue_stalled_barrier_per_warp_active.pct"
)

NCU_METRICS=""
NCU_DROPPED=""
for m in "${NCU_METRICS_WANT_LIST[@]}"; do
  base="${m%%.*}"
  if grep -qx "$base" <<< "$LISTED_METRICS"; then
    NCU_METRICS+="${NCU_METRICS:+,}${m}"
  else
    NCU_DROPPED+=" ${m}"
  fi
done

# Fallback for gb202 / future chips whose DRAM read bytes counter uses a different dram*bytes*read base name.
if ! grep -qE "dram__bytes(_op)?_read\.sum" <<< "$NCU_METRICS"; then
  EXTRA_DRAM_BASE="$(grep -E '^dram[a-z0-9_]*bytes[a-z0-9_]*read[a-z0-9_]*$' <<< "$LISTED_METRICS" | head -n 1 || true)"
  if [[ -n "$EXTRA_DRAM_BASE" ]]; then
    NCU_METRICS+="${NCU_METRICS:+,}${EXTRA_DRAM_BASE}.sum"
  fi
fi

echo "ncu_metrics=$NCU_METRICS" | tee -a "$OUT_DIR/ncu_env.txt"
echo "ncu_dropped=${NCU_DROPPED:-none}" | tee -a "$OUT_DIR/ncu_env.txt"

if [[ -z "$NCU_METRICS" ]] || ! grep -q "gpu__time_duration.sum" <<< "$NCU_METRICS"; then
  echo "ERROR: queried metrics for chip '$NCU_CHIP' lack required gpu__time_duration.sum (see $METRICS_QUERY_FILE)" >&2
  exit 2
fi
if ! grep -qE "dram[a-z0-9_]*bytes[a-z0-9_]*read[a-z0-9_]*\.sum" <<< "$NCU_METRICS"; then
  echo "ERROR: queried metrics for chip '$NCU_CHIP' lack any DRAM read bytes metric (see $METRICS_QUERY_FILE)" >&2
  exit 2
fi

KERNELS_CSV="${NCU_KERNELS//+/,}"
IFS=',' read -r -a KERNEL_LIST <<< "$KERNELS_CSV"

for kern in "${KERNEL_LIST[@]}"; do
  kern="${kern// /}"
  [[ -n "$kern" ]] || continue

  CSV_OUT="$OUT_DIR/ncu_${kern}.csv"
  RAW_LOG="$OUT_DIR/ncu_${kern}.ncu.log"
  STD_LOG="$OUT_DIR/ncu_${kern}.stdout.log"

  echo "=== Profiling kernel=$kern ncu_n=$NCU_N chip=$NCU_CHIP -> $CSV_OUT ==="
  set +e
  "$NCU_BIN" \
    --clock-control base \
    --nvtx \
    --nvtx-include "gate106_triattn/" \
    --target-processes all \
    --page raw \
    --csv \
    --print-units base \
    --metrics "$NCU_METRICS" \
    --log-file "$CSV_OUT" \
    "$PY" -u "$REPO/benchmarks/accuracy/gate106_covgraph_biaslse_probe.py" \
      --stage ncu_bench \
      --ncu-kernel "$kern" \
      --ncu-n "$NCU_N" \
    2>&1 | tee "$STD_LOG"
  NCU_RC="${PIPESTATUS[0]}"
  set -e

  # Never swallow ERR_NVGPUCTRPERM or RmProfilingAdminOnly from either terminal output or ncu log-file.
  if grep -qiE 'ERR_NVGPUCTRPERM|RmProfilingAdminOnly' "$STD_LOG" "$CSV_OUT" 2>/dev/null; then
    echo "ERROR: ERR_NVGPUCTRPERM blocked hardware counters for kernel=$kern (see $STD_LOG and $CSV_OUT)" >&2
    grep -iE 'ERR_NVGPUCTRPERM|RmProfilingAdminOnly|==ERROR==' "$STD_LOG" "$CSV_OUT" 2>/dev/null | head -n 20 >&2 || true
    exit 2
  fi

  # Warn (do not abort) on benign consumer-GPU clock-lock "not supported" warnings (e.g., RTX 5090).
  if grep -hiE 'clock.*not supported|not supported.*clock|clock-control.*not supported' "$STD_LOG" "$CSV_OUT" 2>/dev/null; then
    echo "WARN: clock-control locking not supported for kernel=$kern; continuing to pass-check raw counters" >&2
  fi

  NON_CLOCK_UNSUP="$(
    grep -hiE 'not supported' "$STD_LOG" "$CSV_OUT" 2>/dev/null \
      | grep -ivE 'clock.*not supported|not supported.*clock|clock-control' \
      || true
  )"

  if (( NCU_RC != 0 )) || grep -qE '==ERROR==|ERR_|No kernels were profiled' "$STD_LOG" "$CSV_OUT" 2>/dev/null \
      || [[ -n "$NON_CLOCK_UNSUP" ]]; then
    echo "ERROR: ncu failed for kernel=$kern (rc=$NCU_RC; see $STD_LOG and $CSV_OUT)" >&2
    tail -n 30 "$STD_LOG" >&2 || true
    tail -n 30 "$CSV_OUT" >&2 || true
    exit 8
  fi

  # Preserve untouched ncu --log-file output, then normalize CSV so row 1=header, row 2=units, rows 3+=launches
  # matching .agents/skills/ncu-raw-csv-limiter-read/scripts/ncu_limiter_summary.py.
  cp "$CSV_OUT" "$RAW_LOG"
  "$PY" - "$RAW_LOG" "$CSV_OUT" "$kern" <<'PYEOF'
import csv
import sys
from pathlib import Path

raw_log = Path(sys.argv[1])
csv_out = Path(sys.argv[2])
kern = sys.argv[3]

lines = raw_log.read_text(encoding="utf-8", errors="replace").splitlines()
start_idx = next((i for i, ln in enumerate(lines) if ln.startswith('"ID",') or ln.startswith("ID,")), None)
if start_idx is None:
    print(f"ERROR: no raw CSV header ('ID',...) found in {raw_log} for kernel={kern}", file=sys.stderr)
    sys.exit(8)

parsed = list(csv.reader(lines[start_idx:]))
if len(parsed) < 3:
    print(f"ERROR: raw CSV for kernel={kern} has only {len(parsed)} rows (need header, units, and >=1 launch)", file=sys.stderr)
    sys.exit(8)

header, units = parsed[0], parsed[1]
if "Kernel Name" not in header:
    print(f"ERROR: 'Kernel Name' column missing from {raw_log}", file=sys.stderr)
    sys.exit(8)

data = [r for r in parsed[2:] if len(r) == len(header) and r[0].strip().isdigit()]
if not data:
    print(f"ERROR: 0 profiled kernel launches in {raw_log} for kernel={kern}", file=sys.stderr)
    sys.exit(8)

with csv_out.open("w", newline="", encoding="utf-8") as fh:
    writer = csv.writer(fh, quoting=csv.QUOTE_ALL)
    writer.writerow(header)
    writer.writerow(units)
    writer.writerows(data)

dram_col = None
for cand in ("dram__bytes_read.sum", "dram__bytes_op_read.sum"):
    if cand in header:
        dram_col = cand
        break
if dram_col is None:
    for col in header:
        if "dram" in col and "bytes" in col and "read" in col and col.endswith(".sum"):
            dram_col = col
            break
if dram_col is None:
    print(f"ERROR: no DRAM read bytes column found in {csv_out} for kernel={kern}", file=sys.stderr)
    sys.exit(8)

d_idx = header.index(dram_col)
k_idx = header.index("Kernel Name")
reads = []
for r in data:
    try:
        reads.append(float(r[d_idx].replace(",", "")))
    except ValueError:
        reads.append(0.0)
if not reads or any(v <= 0.0 for v in reads):
    print(f"ERROR: zero or non-numeric {dram_col} in {csv_out} for kernel={kern}: {reads}", file=sys.stderr)
    sys.exit(8)

unique_kernels = sorted({r[k_idx] for r in data})
print(
    f"[ncu-pass] kernel={kern} launches={len(data)} dram_col={dram_col} "
    f"dram_read_total_bytes={sum(reads):.0f} unique_kernels={len(unique_kernels)}"
)
PYEOF
done

echo "=== Completed Gate 106 NCU TriAttn Profile ($OUT_DIR) ==="
