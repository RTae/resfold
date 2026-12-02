# Sample job provenance and check busy PCIe links.
# Nested callers share the owning shell's monitor rather than starting duplicate samplers.

sf_monitor_start() {
  local dir=${1:?sf_monitor_start DIR}
  local job=${SLURM_JOB_ID:-nojob} node reason f
  # SF_MONITOR_OWNER is "<job>:<pid>" of the shell that samples. sbatch --export=ALL copies the submitting
  # shell's variables, so a value from another job does not count.
  if [[ "${SF_MONITOR_OWNER:-}" == "$job":* ]] && kill -0 "${SF_MONITOR_OWNER#*:}" 2>/dev/null; then
    echo "== monitor: the job's shell ${SF_MONITOR_OWNER#*:} already samples into ${SF_MONITOR_DIR_ACTIVE:-?}"
    return 0
  fi
  mkdir -p "$dir" || { echo "WARN: monitor: cannot make $dir; no samples"; return 0; }
  node=$(hostname -s)
  export SF_MONITOR_OWNER="$job:$$" SF_MONITOR_DIR_ACTIVE=$dir
  SF_MONITOR_GPU_CSV="$dir/gpu_${job}.csv"
  SF_MONITOR_NODE_LOG="$dir/node_${job}.log"
  SF_MONITOR_ID_TXT="$dir/gpu_${job}.txt"
  reason=""
  for f in clocks_event_reasons.active clocks_throttle_reasons.active; do
    if nvidia-smi --query-gpu="$f" --format=csv,noheader >/dev/null 2>&1; then reason=$f; break; fi
  done
  SF_MONITOR_FIELDS="timestamp,index,uuid,pci.bus_id,pstate,clocks.sm,clocks.mem,clocks.max.sm,power.draw"
  SF_MONITOR_FIELDS+=",power.limit,temperature.gpu${reason:+,$reason},utilization.gpu,memory.used"
  SF_MONITOR_FIELDS+=",pcie.link.gen.current,pcie.link.gen.max,pcie.link.width.current,pcie.link.width.max"
  [[ -s "$SF_MONITOR_GPU_CSV" ]] || echo "$SF_MONITOR_FIELDS" > "$SF_MONITOR_GPU_CSV"
  {
    echo "== try $(( ${SLURM_RESTART_COUNT:-0} + 1 )) of job $job at $(date -Is)"
    echo "node=$node"
    echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-unset} SLURM_JOB_GPUS=${SLURM_JOB_GPUS:-unset}"
    echo "cpus=$(sed -n 's/^Cpus_allowed_list:[[:space:]]*//p' /proc/self/status 2>/dev/null || true)"
    echo "gpus (index, name, uuid, pci.bus_id, driver_version):"
    nvidia-smi --query-gpu=index,name,uuid,pci.bus_id,driver_version --format=csv,noheader 2>&1 || true
  } >> "$SF_MONITOR_ID_TXT"
  local owner=$$ every=${SF_MONITOR_GPU_S:-10} node_every=${SF_MONITOR_NODE_S:-60}
  (
    set +e
    while kill -0 "$owner" 2>/dev/null; do
      # nvidia-smi prints its own failures on stdout, so only a successful query reaches the file
      row=$(nvidia-smi --query-gpu="$SF_MONITOR_FIELDS" --format=csv,noheader,nounits 2>/dev/null) \
        && echo "$row" >> "$SF_MONITOR_GPU_CSV"
      sleep "$every"
    done
  ) &
  SF_MONITOR_GPU_PID=$!
  (
    set +e
    while kill -0 "$owner" 2>/dev/null; do
      {
        echo "== $(date -Is)"
        free -m 2>/dev/null
        squeue -a -h -w "$node" -o "%i %u %P %T %M %b %C %j" 2>&1
        scontrol -d show node "$node" 2>&1 | grep -oE "(GresUsed|AllocTRES|CPULoad|FreeMem)=[^ ]*"
      } >> "$SF_MONITOR_NODE_LOG"
      sleep "$node_every"
    done
  ) &
  SF_MONITOR_NODE_PID=$!
  echo "== monitor: samples every ${every} s into $SF_MONITOR_GPU_CSV, the node every ${node_every} s into" \
    "$SF_MONITOR_NODE_LOG, the card in $SF_MONITOR_ID_TXT"
}

sf_monitor_mark() {   # the number of sample rows so far, the header excluded
  local n=0
  [[ -n "${SF_MONITOR_GPU_CSV:-}" && -f "$SF_MONITOR_GPU_CSV" ]] && n=$(( $(wc -l < "$SF_MONITOR_GPU_CSV") - 1 ))
  echo "$(( n < 0 ? 0 : n ))"
}

sf_monitor_expected_link() {   # [BUS]: "GEN WIDTH" that a busy sample must reach on this job's GPU, or nothing
  if [[ -n "${SF_EXPECT_LINK:-}" ]]; then
    [[ "$SF_EXPECT_LINK" =~ ^([0-9]+):([0-9]+)$ ]] && echo "${BASH_REMATCH[1]} ${BASH_REMATCH[2]}"
    return 0
  fi
  local name bus=${1:-}
  if [[ -n "$bus" ]]; then
    name=$(nvidia-smi --query-gpu=pci.bus_id,name --format=csv,noheader 2>/dev/null | awk -F', *' -v b="$bus" '
      toupper(substr($1, length($1) - length(b) + 1)) == toupper(b) { print $2; exit }' || true)
  else
    name=$(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null | head -1 || true)
  fi
  case "$name" in
    *H100*) echo "5 16" ;;
    *4090*|*A100*) echo "4 16" ;;
  esac
}

sf_monitor_link_check() {   # FROM TO [BUS]: one line; 1 if two busy samples in a row are below the link, 3 if none
  local from=${1:?} to=${2:?} bus=${3:-} want gen width
  [[ -n "${SF_MONITOR_GPU_CSV:-}" && -f "$SF_MONITOR_GPU_CSV" ]] || { echo "link: no samples"; return 0; }
  want=$(sf_monitor_expected_link "$bus")
  read -r gen width <<<"${want:-0 0}"
  awk -F', *' -v from="$from" -v to="$to" -v gen="$gen" -v width="$width" -v bus="$bus" '
    NR == 1 { for (i = 1; i <= NF; i++) col[$i] = i; next }
    NR - 1 <= from || NR - 1 > to { next }
    bus != "" && toupper(substr($col["pci.bus_id"], length($col["pci.bus_id"]) - length(bus) + 1)) != toupper(bus) { next }
    {
      n++; card = $col["pci.bus_id"]; was = last[card]; last[card] = 0   # was: its last sample was busy and low
      g = $col["pcie.link.gen.current"] + 0; w = $col["pcie.link.width.current"] + 0
      if (n == 1 || g < gmin) gmin = g; if (g > gmax) gmax = g
      if (n == 1 || w < wmin) wmin = w; if (w > wmax) wmax = w
      if ($col["pstate"] ~ /^P[0-2]$/ && $col["utilization.gpu"] + 0 >= 50) {
        busy++
        if (g < gen || w < width) { low++; last[card] = 1; if (was) twice++ }
      }
    }
    END {
      printf "link: %d samples, %d busy, generation %s to %s, width x%s to x%s; expected generation %s x%s; %d busy samples below it%s%s\n",
        n, busy, (n ? gmin : "-"), (n ? gmax : "-"), (n ? wmin : "-"), (n ? wmax : "-"), (gen ? gen : "unchecked"),
        (width ? width : "-"), low, (low ? "; " (twice + 0) " of them right after another" : ""),
        (gen && !busy ? "; FAIL: no busy sample, so the link under load is unknown" : "")
      exit (twice > 0 ? 1 : (gen && !busy) ? 3 : 0)
    }' "$SF_MONITOR_GPU_CSV"
}

sf_monitor_stop() {
  local pid
  for pid in ${SF_MONITOR_GPU_PID:-} ${SF_MONITOR_NODE_PID:-}; do
    kill "$pid" 2>/dev/null || true
    wait "$pid" 2>/dev/null || true
  done
  SF_MONITOR_GPU_PID="" SF_MONITOR_NODE_PID=""
}
