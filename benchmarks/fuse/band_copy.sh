#!/bin/bash
# Measure band copies with round-trip bit checks and PCIe/node records.
# Commands and environment options: README.md.
set -uo pipefail
export PYTHONUNBUFFERED=1
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "FAIL: submit with sbatch"; exit 1; }
REPO="${SF_REPO:-/home/tae/boltz-cp}"
set +u
source "$REPO/benchmarks/cluster/gpu_env.sh"   # $PY, $SF_DATA, the Triton cache; it changes to $SF_REPO
set -u
# Keep the other caches off /home, which is full on fuse.
export XDG_CACHE_HOME="${XDG_CACHE_HOME:-$SF_DATA/cache/xdg}"
export TORCH_EXTENSIONS_DIR="${TORCH_EXTENSIONS_DIR:-$SF_DATA/cache/torch_extensions}"
export MPLCONFIGDIR="${MPLCONFIGDIR:-$SF_DATA/cache/matplotlib}"

LENGTHS=("$@")
(( ${#LENGTHS[@]} )) || LENGTHS=(4096 8192)
for n in "${LENGTHS[@]}"; do
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "usage: band_copy.sh [N ...], got $n"; exit 2; }
done
OUT="${OUT:-$SF_DATA/run/band_copies_$(date +%Y%m%d)}"
mkdir -p "$OUT"

# every job names its commit, and a modified tracked file breaks that name
COMMIT=$(git -C "$SF_REPO" describe --always --dirty --abbrev=7)
MODIFIED=$(git -C "$SF_REPO" status --porcelain --untracked-files=no | wc -l)
echo "== git $COMMIT in $SF_REPO, $MODIFIED modified tracked files, job $SLURM_JOB_ID on $(hostname -s), out $OUT"
(( MODIFIED == 0 )) || [[ "${BAND_COPY_ALLOW_DIRTY:-0}" == 1 ]] || {
  echo "FAIL: modified tracked files; commit them or set BAND_COPY_ALLOW_DIRTY=1"; exit 1; }
nvidia-smi --query-gpu=name,memory.total,driver_version,pcie.link.gen.max,pcie.link.width.max \
  --format=csv,noheader
echo "== host memory: $(free -g | awk '/^Mem:/ {print $2 " GiB total, " $7 " GiB available"}'), locked-memory limit $(ulimit -l)"

GPU=$("$PY" -c "import torch; print(torch.cuda.get_device_name())") || { echo "FAIL: no CUDA device"; exit 1; }
case "$GPU" in
  *H100*) TAG=h100 ;;
  *A100*) TAG=a100 ;;
  *4090*) TAG=4090 ;;
  *5090*) TAG=5090 ;;
  *"PRO 6000"*) TAG=pro6000 ;;
  *A10*) TAG=a10 ;;
  *) TAG=$(tr -c 'a-zA-Z0-9\n' '_' <<<"$GPU" | tr 'A-Z' 'a-z') ;;
esac
CONTROL_TOKENS=${BAND_COPY_CONTROL_TOKENS-5120}
for n in $CONTROL_TOKENS; do
  [[ "$n" =~ ^[1-9][0-9]*$ ]] || { echo "BAND_COPY_CONTROL_TOKENS must hold lengths, got $n"; exit 2; }
done

node_jobs() {  # every job on this node with its GPUs, and the node's allocated resources
  local node
  node=$(hostname -s)
  command -v squeue >/dev/null || { echo "== jobs on $node ($1): squeue not found"; return; }
  echo "== jobs on $node ($1): job, user, state, GPUs, name"
  # -a also lists the jobs of hidden partitions. Without it, squeue on fuse missed a job on an H100.
  squeue -a -h -w "$node" -o "%i %u %T %b %j" \
    | awk -v me="$SLURM_JOB_ID" '{print "   " $0 ($1 == me ? "   <- this job" : "")}'
  # -d adds GresUsed, the GPUs in use by index
  scontrol -d show node "$node" | grep -oE "(Gres|GresUsed|AllocTRES)=[^ ]*" | sed 's/^/   /'
}
node_jobs "start"
echo "== GPU topology and CPU affinity of this job:"
nvidia-smi topo -m 2>&1 | sed 's/^/   /'
echo "   job CPUs: $(taskset -cp $$ 2>&1)"
lscpu | grep -E "^NUMA node[0-9]+ CPU" | sed 's/^/   /'

# The link state while the job copies. A GPU lowers its link generation when idle, so read the samples
# taken during the copies, in P0.
LINK_FIELDS=timestamp,index,pci.bus_id,pstate,utilization.gpu,pcie.link.gen.current,pcie.link.gen.max
LINK_FIELDS+=,pcie.link.width.current,pcie.link.width.max
LINK_CSV="$OUT/pcie_link_${TAG}_${SLURM_JOB_ID}.csv"
echo "== PCIe link now: $(nvidia-smi --query-gpu="$LINK_FIELDS" --format=csv,noheader 2>&1)"
nvidia-smi --query-gpu="$LINK_FIELDS" --format=csv -lms "${BAND_COPY_LINK_MS:-500}" > "$LINK_CSV" 2>&1 &
LINK_PID=$!
trap 'kill "$LINK_PID" 2>/dev/null' EXIT
echo "== sampling the PCIe link every ${BAND_COPY_LINK_MS:-500} ms (pid $LINK_PID) -> $LINK_CSV"

control_rc=0
if [[ -n "$CONTROL_TOKENS" ]]; then
  CONTROL_CSV="$OUT/offload_copies_${TAG}_${SLURM_JOB_ID}.csv"
  echo "== control: whole-grid copies at N=$CONTROL_TOKENS ($(date +%T)) -> $CONTROL_CSV"
  # shellcheck disable=SC2086  # CONTROL_TOKENS holds several lengths
  "$PY" benchmarks/kernels/offload_copy_bench.py --tokens $CONTROL_TOKENS --rounds 3 --out "$CONTROL_CSV"
  control_rc=$?
  echo "== control exit code $control_rc. Rates (a pinned round 1 includes the page locking):"
  [[ -f "$CONTROL_CSV" ]] && awk -F, 'NR > 1 {printf "   N=%s %-8s round %s: to host %6.2f GiB/s, to GPU %6.2f GiB/s\n",
    $1, $3, $4, $2 / $5, $2 / $6}' "$CONTROL_CSV"
fi

CSV="$OUT/band_copies_${TAG}_${SLURM_JOB_ID}.csv"
echo "== $GPU: band copies at N=${LENGTHS[*]} ($(date +%T)) -> $CSV"
# shellcheck disable=SC2086  # BAND_COPY_ARGS holds several flags
"$PY" benchmarks/kernels/offload_copy_bench.py bands --tokens "${LENGTHS[@]}" --out "$CSV" ${BAND_COPY_ARGS:-}
rc=$?
echo "== exit code $rc ($(date +%T))"

node_jobs "end"
kill "$LINK_PID" 2>/dev/null
wait "$LINK_PID" 2>/dev/null
echo "== PCIe link states while the job ran: samples, pstate, generation current/max, width current/max"
awk -F', ' '$1 != "timestamp" && NF >= 9 {print $4 "  gen " $6 "/" $7 "  width x" $8 "/x" $9}' "$LINK_CSV" \
  | sort | uniq -c | sed 's/^/   /'
(( rc != 0 )) || rc=$control_rc
exit $rc
