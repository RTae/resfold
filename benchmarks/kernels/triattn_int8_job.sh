#!/bin/bash
# Guarded H100 Slurm runner for benchmarks/kernels/triattn_int8_bench.py.
# Supports verify|real|all|ncu|verify-ncu, off-home caches, card_guard.sh, spack CUDA (without leaking into ncu), and pinned CuTe environment.
set -euo pipefail
export PYTHONUNBUFFERED=1

STAGE=${1:-all}
shift || true
case "$STAGE" in
  verify|real|all|ncu|verify-ncu|diag-skip|breakthrough|fp16pv-probe|bigleap-probe) ;;
  *) echo "FAIL: STAGE must be verify|real|all|ncu|verify-ncu|diag-skip|breakthrough|fp16pv-probe|bigleap-probe, not '$STAGE'"; exit 2 ;;
esac

REPO=${SF_REPO:-/home/tae/boltz-cp}
DATA=${SF_DATA:-/mnt/fuse4_data/tae}
OUT=${INT8_BENCH_OUT:?set INT8_BENCH_OUT to an off-home output directory}
PY=${SF_PY:-$DATA/venvs/streamfold-cute020-py312-20261028/bin/python}

case "$OUT/" in
  /home/*|*/../*|*/./*) echo "FAIL: keep INT8_BENCH_OUT off /home"; exit 2 ;;
esac
mkdir -p "$OUT/.scratch"

# Card guard first (no spack load yet so ncu never inherits CUDA 12.9 libraries into CUDA 13 processes)
export SF_REPO="$REPO"
export SF_DATA="$DATA"
export SF_NODE_CARDS="$REPO/benchmarks/cluster/README.md"
source "$REPO/benchmarks/cluster/card_guard.sh"

export STREAMFOLD_AF3_WEIGHTS="${STREAMFOLD_AF3_WEIGHTS:-$DATA/alphafold3-weights/af3.bin.zst}"
export PYTHONPATH="$REPO${PYTHONPATH:+:$PYTHONPATH}"
export PYTHONDONTWRITEBYTECODE=1
export NVIDIA_TF32_OVERRIDE=0
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export HOME="$OUT/.scratch/home"
export TMPDIR="$OUT/.scratch/tmp"
export TRITON_CACHE_DIR="$OUT/.scratch/triton"
export CUDA_CACHE_PATH="$OUT/.scratch/cuda"
export CUTE_DSL_ARCH=sm_90a
export CUTE_DSL_KEEP=ptx,cubin
export CUTE_DSL_DUMP_DIR="$OUT/.scratch/cute_dump"
export CUTE_DSL_CACHE_DIR="$OUT/.scratch/cute_dsl"
export XDG_CACHE_HOME="$OUT/.scratch/xdg"
export TORCH_EXTENSIONS_DIR="$OUT/.scratch/extensions"
export TORCHINDUCTOR_CACHE_DIR="$OUT/.scratch/inductor"
export TORCH_HOME="$OUT/.scratch/torch"
export HF_HOME="$OUT/.scratch/hf"
export HF_HUB_CACHE="$OUT/.scratch/hf/hub"
export HF_HUB_OFFLINE=1 HF_HUB_DISABLE_IMPLICIT_TOKEN=1 TRANSFORMERS_OFFLINE=1
export BIOIR_CACHE="$OUT/.scratch/bioir"
export BIOIR_CHECKPOINTS="$OUT/.scratch/checkpoints"
export BIOIR_METADATA="$OUT/.scratch/metadata"
export BIOIR_KERNEL_CACHE_DIR="$OUT/.scratch/bioir_kernels"
export MODEL_OPT_JIT_ROOT="$OUT/.scratch/kit_jit"
mkdir -p "$HOME" "$TMPDIR" "$TRITON_CACHE_DIR" "$CUDA_CACHE_PATH" "$CUTE_DSL_CACHE_DIR" "$CUTE_DSL_DUMP_DIR" \
  "$XDG_CACHE_HOME" "$TORCH_EXTENSIONS_DIR" "$TORCHINDUCTOR_CACHE_DIR" "$TORCH_HOME" "$HF_HUB_CACHE" \
  "$BIOIR_CACHE" "$BIOIR_CHECKPOINTS" "$BIOIR_METADATA" "$BIOIR_KERNEL_CACHE_DIR" "$MODEL_OPT_JIT_ROOT"

if [[ -z "${SF_PTXAS:-}" ]]; then
  for cand in \
    "$(dirname "$PY")/../lib/python3.12/site-packages/nvidia/cu13/bin/ptxas" \
    "$DATA/venvs/nvcc13-20261027/lib/python3.12/site-packages/nvidia/cu13/bin/ptxas"
  do
    if [[ -x "$cand" ]]; then
      export SF_PTXAS="$cand"
      break
    fi
  done
fi

cd "$REPO"
echo "=== triattn_int8_job: commit=$(git rev-parse --short HEAD) host=$(hostname) bus=${SF_CARD_BUS:-unset} stage=$STAGE ==="
nvidia-smi --query-gpu=pci.bus_id,name,uuid,compute_cap --format=csv,noheader

if [[ "$STAGE" == verify || "$STAGE" == real || "$STAGE" == all ]]; then
  if [[ -f /home/spack/spack/share/spack/setup-env.sh ]]; then
    source /home/spack/spack/share/spack/setup-env.sh >/dev/null 2>&1 || true
    spack load cuda@12.9.0 >/dev/null 2>&1 || true
  fi
  NVDISASM=$(CUDA_TOOL_SPACK_SETUP=/home/spack/spack/share/spack/setup-env.sh bash "$REPO/benchmarks/cluster/cuda_tool.sh" nvdisasm 2>/dev/null || true)
  if [[ -n "$NVDISASM" ]]; then
    export PATH="$(dirname "$NVDISASM"):$PATH"
  fi
  "$PY" -B "$REPO/benchmarks/kernels/triattn_int8_bench.py" "$STAGE" --out "$OUT" "$@"
  echo "=== done triattn_int8_job stage=$STAGE ==="
  exit 0
fi

if [[ "$STAGE" == diag-skip ]]; then
  "$PY" -B "$REPO/benchmarks/kernels/triattn_diag_skip_probe.py" --out "$OUT" "$@"
  echo "=== done triattn_int8_job stage=$STAGE ==="
  exit 0
fi

if [[ "$STAGE" == breakthrough ]]; then
  "$PY" -B "$REPO/benchmarks/kernels/triattn_breakthrough_probe.py" --out "$OUT" "$@"
  echo "=== done triattn_int8_job stage=$STAGE ==="
  exit 0
fi

if [[ "$STAGE" == fp16pv-probe ]]; then
  "$PY" -B "$REPO/benchmarks/kernels/triattn_fp16pv_probe.py" --out "$OUT" "$@"
  echo "=== done triattn_int8_job stage=$STAGE ==="
  exit 0
fi

if [[ "$STAGE" == bigleap-probe ]]; then
  "$PY" -B "$REPO/benchmarks/kernels/triattn_bigleap_probe.py" --out "$OUT" "$@"
  echo "=== done triattn_int8_job stage=$STAGE ==="
  exit 0
fi

# ncu / verify-ncu: follow ncu-raw-csv-limiter-read strictly
NVDISASM=$(CUDA_TOOL_SPACK_SETUP=/home/spack/spack/share/spack/setup-env.sh bash "$REPO/benchmarks/cluster/cuda_tool.sh" nvdisasm) || {
  echo "FAIL: cannot resolve nvdisasm"; exit 2; }
if [[ "$STAGE" == verify-ncu ]]; then
  PATH="$(dirname "$NVDISASM"):$PATH" "$PY" -B "$REPO/benchmarks/kernels/triattn_int8_bench.py" verify --out "$OUT" "$@"
fi

NODE=$(hostname -s)
ME=${USER:-$(id -un)}
JOB=${SLURM_JOB_ID:-local}
tries=0
until OTHERS=$(squeue -a -h -u "$ME" -w "$NODE" -t RUNNING -o "%i %j"); do
  tries=$((tries + 1))
  if (( tries >= 3 )); then
    echo "FAIL: squeue failed $tries times on $NODE; refusing to run ncu"
    exit 4
  fi
  echo "WARN: squeue failed; retrying in 30s"
  sleep 30
done
OTHERS=$(awk -v me="$JOB" 'NF && $1 != me' <<< "$OTHERS")
if [[ -n "$OTHERS" ]]; then
  if [[ "${SF_ALLOW_SHARED_NODE_NCU:-0}" == "1" ]]; then
    echo "WARN: SF_ALLOW_SHARED_NODE_NCU=1: sharing $NODE with $OTHERS (diagnostic in-loop ncu only)"
  else
    echo "FAIL: another running job of $ME shares $NODE ($OTHERS)"
    exit 3
  fi
fi

if grep -qs '^RmProfilingAdminOnly: *1' /proc/driver/nvidia/params 2>/dev/null && (( EUID != 0 )); then
  echo "FAIL: RmProfilingAdminOnly: 1 in /proc/driver/nvidia/params (ERR_NVGPUCTRPERM)"
  exit 2
fi

NCU=$(CUDA_TOOL_SPACK_SETUP=/home/spack/spack/share/spack/setup-env.sh bash "$REPO/benchmarks/cluster/cuda_tool.sh" ncu) || {
  echo "FAIL: cannot resolve ncu"; exit 2; }
[[ "$NCU" == /* && -x "$NCU" ]] || { echo "FAIL: invalid ncu path '$NCU'"; exit 2; }

NCU_TMP_ROOT=/tmp
[[ ! -L "$NCU_TMP_ROOT" && -d "$NCU_TMP_ROOT" && -w "$NCU_TMP_ROOT" && -x "$NCU_TMP_ROOT" ]] || {
  echo "FAIL: /tmp must be writable non-symlink"; exit 2; }
NCU_TMP_PARENT=$(cd -P -- "$NCU_TMP_ROOT" && pwd -P) || exit 2
NCU_TMP=$(mktemp -d "$NCU_TMP_PARENT/streamfold-mp-ncu.XXXXXXXX") || exit 1
NCU_TMP_INODE=$(ls -di "$NCU_TMP" | awk '{print $1}')
cleanup_ncu_tmp() {
  [[ -n "${NCU_TMP:-}" && ! -L "$NCU_TMP" && -d "$NCU_TMP" && -O "$NCU_TMP" ]] || return 0
  [[ "${NCU_TMP%/*}" == "$NCU_TMP_PARENT" && "${NCU_TMP##*/}" == streamfold-mp-ncu.* ]] || return 0
  [[ "$(cd -P -- "$NCU_TMP" && pwd -P)" == "$NCU_TMP" ]] || return 0
  [[ "$(ls -di "$NCU_TMP" | awk '{print $1}')" == "$NCU_TMP_INODE" ]] || return 0
  rm -rf -- "$NCU_TMP"
}
trap cleanup_ncu_tmp EXIT
export TMPDIR="$NCU_TMP"

NCU_VER=$("$NCU" --version 2>&1 | tail -n 1)
CC=$(nvidia-smi ${SF_CARD_BUS:+--id=$SF_CARD_BUS} --query-gpu=compute_cap --format=csv,noheader 2>/dev/null | head -n 1)
CHIP=gh100
if [[ "$CC" == "12.0" ]]; then CHIP=gb202; elif [[ "$CC" == "8.9" ]]; then CHIP=ad102; elif [[ "$CC" == "8.0" ]]; then CHIP=ga100; fi

{
  echo "ncu_bin=$NCU"
  echo "ncu_version=$NCU_VER"
  echo "spack_cuda=cuda@12.9.0"
  echo "node=$NODE sf_card_bus=${SF_CARD_BUS:-unset} compute_cap=$CC chip=$CHIP tmpdir=$NCU_TMP"
  nvidia-smi ${SF_CARD_BUS:+--id=$SF_CARD_BUS} --query-gpu=index,name,uuid,pci.bus_id,driver_version,compute_cap --format=csv,noheader
} | tee "$OUT/ncu_env.txt"

QUERY_ERR="$NCU_TMP/query_metrics.err"
set +e
LISTED=$("$NCU" --query-metrics --chip "$CHIP" 2> "$QUERY_ERR" | awk 'NF { print $1 }' | sort -u)
QUERY_RC=${PIPESTATUS[0]}
set -e
if (( QUERY_RC != 0 )) || grep -qiE 'lock|\bERR\b|ERR_' "$QUERY_ERR" || [[ -z "$LISTED" ]]; then
  echo "FAIL: ncu --query-metrics --chip $CHIP failed (rc=$QUERY_RC)"
  head -n 20 "$QUERY_ERR"
  exit 2
fi
if ! grep -qx "dram__bytes_read" <<< "$LISTED" || ! grep -qx "smsp__inst_executed" <<< "$LISTED"; then
  echo "FAIL: ncu --query-metrics --chip $CHIP missing required dram__bytes_read / smsp__inst_executed"
  head -n 20 "$QUERY_ERR"
  exit 2
fi

NCU_METRICS_WANT="smsp__sass_thread_inst_executed_op_fadd_pred_on.sum"
NCU_METRICS_WANT+=",smsp__sass_thread_inst_executed_op_fmul_pred_on.sum"
NCU_METRICS_WANT+=",smsp__sass_thread_inst_executed_op_ffma_pred_on.sum"
NCU_METRICS_WANT+=",sm__inst_executed_pipe_xu.sum"
NCU_METRICS_WANT+=",dram__bytes_read.sum,dram__bytes_write.sum,lts__t_bytes.sum"
NCU_METRICS_WANT+=",sm__cycles_elapsed.avg.per_second,lts__cycles_elapsed.avg.per_second,dram__cycles_elapsed.avg.per_second"
NCU_METRICS_WANT+=",sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active"
NCU_METRICS_WANT+=",sm__inst_issued.avg.pct_of_peak_sustained_active"
NCU_METRICS_WANT+=",sm__ops_path_tensor_op_hgmma_src_bf16_dst_fp32_sparsity_off.sum"
NCU_METRICS_WANT+=",sm__ops_path_tensor_op_hgmma_src_fp16_sparsity_off.sum"
NCU_METRICS_WANT+=",sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active"
NCU_METRICS_WANT+=",sm__inst_executed_pipe_fma_type_fp16.avg.pct_of_peak_sustained_active"
NCU_METRICS_WANT+=",smsp__inst_executed.sum"

NCU_METRICS="" DROPPED=""
for m in ${NCU_METRICS_WANT//,/ }; do
  base=${m%%.*}
  if grep -qx "$base" <<< "$LISTED"; then
    NCU_METRICS+=${NCU_METRICS:+,}$m
  else
    DROPPED+=" $m"
  fi
done
echo "ncu_metrics=$NCU_METRICS" | tee -a "$OUT/ncu_env.txt"
echo "ncu_dropped=${DROPPED:-none}" | tee -a "$OUT/ncu_env.txt"

NCU_KERNELS=${NCU_KERNELS:-bf16qk-b16step-k32-smma-q2b2,bf16qk-b16step-k32-smma-q2b2-rawmax,claude-kit-copy}
NCU_TARGET=${NCU_TARGET:-9RVY}
NCU_NODE=${NCU_NODE:-starting}
NCU_LAUNCHES=${NCU_LAUNCHES:-4}
NCU_CACHE=${NCU_CACHE:-$DATA/run/sm90_mp_capture_cache}

IFS=',:' read -r -a KERNEL_LIST <<< "$NCU_KERNELS"
for K in "${KERNEL_LIST[@]}"; do
  K="${K// /}"
  [[ -n "$K" ]] || continue
  KDIR="$OUT/ncu/$K"
  mkdir -p "$KDIR"
  if [[ "$K" == claude-kit* ]]; then
    PAT="triangle_attention_kernel"
  elif [[ "$K" == sm90-fab1* ]]; then
    PAT="Attention_object_at"
  elif [[ "$K" == fp16acc* ]]; then
    PAT="Fp16AccAttention_object_at"
  else
    PAT="MixedPrecAttention_object_at"
  fi
  echo "=== ncu profiling kernel=$K pattern=$PAT target=$NCU_TARGET/$NCU_NODE launches=$NCU_LAUNCHES ==="
  set +o pipefail
  "$NCU" --nvtx --nvtx-include "measured/attn_start/" --set full --metrics "$NCU_METRICS" \
    --clock-control base --kernel-name "regex:$PAT" --launch-count "$NCU_LAUNCHES" \
    -f -o "$KDIR/attn_start" \
    "$PY" -B "$REPO/benchmarks/kernels/triattn_int8_bench.py" ncu-call \
      --out "$KDIR" --ncu-kernel "$K" --ncu-target "$NCU_TARGET" --ncu-node "$NCU_NODE" --cache-dir "$NCU_CACHE" \
    2>&1 | tee "$KDIR/ncu.log"
  NCU_RC=${PIPESTATUS[0]}
  set -o pipefail
  if grep -q "ERR_NVGPUCTRPERM" "$KDIR/ncu.log"; then
    echo "FAIL: ERR_NVGPUCTRPERM for $K"
    exit 2
  fi
  if (( NCU_RC != 0 )) || grep -qiE "ERR_|not supported|No kernels were profiled" "$KDIR/ncu.log"; then
    echo "FAIL: ncu failed for $K (rc=$NCU_RC)"
    tail -n 30 "$KDIR/ncu.log"
    exit 8
  fi

  "$NCU" --import "$KDIR/attn_start.ncu-rep" --page raw --csv --print-units base > "$KDIR/attn_start.raw.csv"
  SASS_SRC="$KDIR/sass.csv"
  if ! "$NCU" --import "$KDIR/attn_start.ncu-rep" --page source --print-source sass --csv --kernel-name "regex:$PAT" > "$KDIR/sass.csv" 2> "$KDIR/sass_import.log" || [[ ! -s "$KDIR/sass.csv" ]]; then
    rm -f "$KDIR/sass.csv"
    "$NCU" --import "$KDIR/attn_start.ncu-rep" --page source --print-source sass --csv > "$NCU_TMP/sass_all.csv" 2>> "$KDIR/sass_import.log"
    SASS_SRC="$NCU_TMP/sass_all.csv"
  fi
  "$PY" -B "$REPO/benchmarks/kernels/triattn_bench.py" clocks "$KDIR/attn_start.raw.csv" --out "$KDIR/clocks.tsv" --label "$K, clock-control base"
  "$PY" -B "$REPO/benchmarks/kernels/triattn_bench.py" sass-ops "$SASS_SRC" --kernels "$PAT" --out "$KDIR/sass_ops.csv"
  rm -f "$NCU_TMP/sass_all.csv"

  N_TOK=$("$PY" -B -c "import json,sys; print(json.load(open(sys.argv[1]))['n'])" "$KDIR/ncu_meta.json")
  "$PY" -B "$REPO/benchmarks/kernels/triattn_floors.py" flash --card h100 --page "${N_TOK}=$KDIR/attn_start.raw.csv" --kernel "$PAT" --out "$KDIR/floors.json"

  "$PY" -B -c "
import csv, re, sys
from pathlib import Path
raw_path, pat, want_n = Path(sys.argv[1]), sys.argv[2], int(sys.argv[3])
lines = raw_path.read_text(encoding='utf-8').splitlines()
first = next((i for i, ln in enumerate(lines) if ln.startswith('\"ID\"')), None)
assert first is not None, f'no ID header in {raw_path}'
reader = csv.reader(lines[first:])
header = next(reader)
rows = [dict(zip(header, c)) for c in reader if len(c) == len(header) and c[0].strip().isdigit()]
matched = [r for r in rows if re.search(pat, r.get('Kernel Name', ''))]
assert len(matched) == want_n, f'expected {want_n} launches matching {pat}, got {len(matched)}'
reads = [float(r['dram__bytes_read.sum'].replace(',', '')) for r in matched]
assert all(v > 0 for v in reads), f'zero dram__bytes_read.sum in {reads}'
print(f'[ncu-pass] {raw_path.parent.name}: {len(matched)}/{want_n} launches, dram_reads={sum(reads)/1e6:.2f} MB')
" "$KDIR/attn_start.raw.csv" "$PAT" "$NCU_LAUNCHES"
done

echo "=== done triattn_int8_job stage=$STAGE ==="
