#!/bin/sh
# Validate allocated PCI buses before any job computation.
# Source in the job shell so requeue signals cannot interrupt its delay update.

_sfcg_stop() {  # exit code, message. An interactive shell only returns, so it stays open.
  printf '%s\n' "$2"
  case $- in *i*) return "$1" ;; esac
  exit "$1"
}

_sfcg_key() {  # a PCI bus ID -> DOMAIN:BB:DD.F in capitals, the domain without leading zeros
  _sfcg_id=$(printf '%s' "$1" | tr -d ' \t' | tr 'abcdef' 'ABCDEF')
  case $_sfcg_id in
    *:*:*:*) return 1 ;;
    *:*:*) _sfcg_dom=${_sfcg_id%%:*} _sfcg_rest=${_sfcg_id#*:} ;;
    *) _sfcg_dom=0 _sfcg_rest=$_sfcg_id ;;
  esac
  case $_sfcg_dom in ''|*[!0-9A-F]*) return 1 ;; esac
  case $_sfcg_rest in [0-9A-F][0-9A-F]:[0-9A-F][0-9A-F].[0-7]) ;; *) return 1 ;; esac
  _sfcg_dom=${_sfcg_dom#"${_sfcg_dom%%[!0]*}"}
  printf '%s\n' "${_sfcg_dom:-0}:$_sfcg_rest"
}

sf_card_guard() {
  [ -n "${SF_REQUIRE_PCI_BUS:-}" ] || return 0
  _sfcg_tries=${SF_REQUIRE_PCI_BUS_TRIES:-12}
  _sfcg_delay=${SF_REQUIRE_PCI_BUS_DELAY:-10}
  case $_sfcg_tries in ''|*[!0-9]*) _sfcg_n=0 ;; *) _sfcg_n=$_sfcg_tries ;; esac
  if [ "$_sfcg_n" -lt 1 ]; then
    _sfcg_stop 2 "FAIL: card guard: SF_REQUIRE_PCI_BUS_TRIES is '$_sfcg_tries', not a whole number of 1 or more"
    return
  fi
  case $_sfcg_delay in ''|*[!0-9]*)
    _sfcg_stop 2 "FAIL: card guard: SF_REQUIRE_PCI_BUS_DELAY is '$_sfcg_delay', not a whole number of minutes"
    return ;;
  esac
  _sfcg_allowed=
  while IFS= read -r _sfcg_b; do
    [ -n "$_sfcg_b" ] || continue
    _sfcg_k=$(_sfcg_key "$_sfcg_b") || {
      _sfcg_stop 2 "FAIL: card guard: SF_REQUIRE_PCI_BUS holds '$_sfcg_b', not a PCI bus such as 00000000:27:00.0 or 27:00.0"
      return; }
    _sfcg_allowed="$_sfcg_allowed $_sfcg_k"
  done <<EOF
$(printf '%s\n' "$SF_REQUIRE_PCI_BUS" | tr ', \t' '\n\n\n')
EOF
  [ -n "$_sfcg_allowed" ] || { _sfcg_stop 2 "FAIL: card guard: SF_REQUIRE_PCI_BUS='$SF_REQUIRE_PCI_BUS' names no bus"; return; }

  # Only stdout makes the list. The `|| _sfcg_rc=$?` keeps a caller's set -e from ending the job here.
  _sfcg_rc=0
  _sfcg_gpus=$(nvidia-smi --query-gpu=pci.bus_id,name,uuid --format=csv,noheader) || _sfcg_rc=$?
  if [ "$_sfcg_rc" -ne 0 ] || [ -z "$_sfcg_gpus" ]; then
    _sfcg_stop 1 "FAIL: card guard: nvidia-smi exited $_sfcg_rc and printed '$(printf '%s' "$_sfcg_gpus" | tr '\n' ' ')', so the guard cannot check the card. Any stderr of nvidia-smi is in the job's log."
    return
  fi
  _sfcg_good= _sfcg_bad=
  while IFS= read -r _sfcg_line; do
    [ -n "$_sfcg_line" ] || continue
    _sfcg_k=$(_sfcg_key "${_sfcg_line%%,*}") || {
      _sfcg_stop 1 "FAIL: card guard: nvidia-smi gave '$_sfcg_line', which starts with no PCI bus"; return; }
    case "$_sfcg_allowed " in
      *" $_sfcg_k "*) _sfcg_good="$_sfcg_good${_sfcg_good:+; }$_sfcg_line" ;;
      *) _sfcg_bad="$_sfcg_bad${_sfcg_bad:+; }$_sfcg_line" ;;
    esac
  done <<EOF
$_sfcg_gpus
EOF

  _sfcg_restarts=${SLURM_RESTART_COUNT:-0}
  case $_sfcg_restarts in ''|*[!0-9]*) _sfcg_restarts=0 ;; esac
  _sfcg_try=$((_sfcg_restarts + 1))
  if [ -n "${SLURM_JOB_ID:-}" ]; then
    _sfcg_job="job $SLURM_JOB_ID${SLURM_JOB_GPUS:+ (Slurm GPU index $SLURM_JOB_GPUS)}, try $_sfcg_try of $_sfcg_tries"
  else
    _sfcg_job="outside Slurm"
  fi
  if [ -z "$_sfcg_bad" ]; then
    printf '%s\n' "== card guard: every GPU is on an allowed bus (SF_REQUIRE_PCI_BUS=$SF_REQUIRE_PCI_BUS): $_sfcg_good, $_sfcg_job"
    return 0
  fi
  _sfcg_why="$_sfcg_bad is not on an allowed bus (SF_REQUIRE_PCI_BUS=$SF_REQUIRE_PCI_BUS), $_sfcg_job."
  if [ -z "${SLURM_JOB_ID:-}" ]; then
    _sfcg_stop 69 "FAIL: card guard: $_sfcg_why Only a Slurm job can go back to the queue, so the guard stops here."
    return
  fi
  if [ "$_sfcg_try" -ge "$_sfcg_n" ]; then
    _sfcg_stop 69 "FAIL: card guard: $_sfcg_why That was the last try (SF_REQUIRE_PCI_BUS_TRIES), so the job stops before any work."
    return
  fi
  printf '%s\n' "== card guard: $_sfcg_why"
  # Slurm sends SIGTERM to every process of the job at the requeue. The job's shell must live to set the delay.
  trap '' TERM
  if ! _sfcg_out=$(scontrol requeue "$SLURM_JOB_ID" 2>&1); then
    trap - TERM  # an interactive shell (srun --pty bash) only returns, so it must take SIGTERM again
    _sfcg_stop 69 "FAIL: card guard: Slurm refused to requeue job $SLURM_JOB_ID ($_sfcg_out). A job submitted with --no-requeue cannot go back to the queue."
    return
  fi
  _sfcg_next="after Slurm's own wait of about 2 minutes"
  if [ "$_sfcg_delay" -gt 0 ]; then
    if _sfcg_out=$(scontrol update JobId="$SLURM_JOB_ID" StartTime="now+${_sfcg_delay}minutes" 2>&1); then
      _sfcg_next="in $_sfcg_delay minutes or later"
    else
      printf '%s\n' "WARN: card guard: Slurm refused the delay of $_sfcg_delay minutes ($_sfcg_out)."
    fi
  fi
  _sfcg_stop 75 "== card guard: Slurm requeued job $SLURM_JOB_ID. The next try starts $_sfcg_next, and this try stops here."
}

# The node cards. benchmarks/cluster/README.md holds one row for each card of each node, so one job script
# runs on every node. With SF_NODE and SF_CARD set, the guard takes the allowed buses and the tries from the row of
# that card, in place of SF_REQUIRE_PCI_BUS and SF_REQUIRE_PCI_BUS_TRIES.
#
#   SF_NODE        the node of the row, such as fuse1 or fuse2. With SF_NODE and SF_CARD unset or empty, the
#                  guard works as above.
#   SF_CARD        the card of the row, such as h100 or h100-gen2.
#   SF_NODE_CARDS  the path of the Markdown table. Unset, bash finds it relative to card_guard.sh. dash cannot
#                  find the path of a file that it sources, so dash reads benchmarks/cluster/README.md under
#                  the current folder, as `sbatch --wrap` above runs it.
#
# SF_REQUIRE_PCI_BUS_DELAY still sets the delay. A nonempty SF_REQUIRE_PCI_BUS or SF_REQUIRE_PCI_BUS_TRIES beside
# SF_NODE or SF_CARD stops the job, so the guard never guesses which setting wins. After its check, the guard sets
# those two variables back as they were, so a second source in the same shell passes again.
#
# After the check passes, the guard points CUDA at the card of the row by its bus. It exports
# CUDA_DEVICE_ORDER=PCI_BUS_ID and CUDA_VISIBLE_DEVICES, the index of the card in nvidia-smi's list. It also exports
# SF_CARD_BUS, the bus of the card as nvidia-smi gives it, such as 00000000:D8:00.0. nvidia-smi ignores
# CUDA_VISIBLE_DEVICES and lists every GPU of the job, so a script that asks nvidia-smi about the card names it
# with --id=$SF_CARD_BUS. Without SF_NODE and SF_CARD, the guard sets no SF_CARD_BUS. Only a sourced guard can
# export the three variables to the job. So with SF_NODE or SF_CARD set, a guard run as its own script ($0 names
# card_guard.sh) stops with exit 2 before any check. Else the job would go on, and CUDA would see every GPU of the job.
# The Slurm request of a row can give a job a second card (table columns gres and guard_buses). The
# guard then allows every bus of guard_buses, and selects the first visible candidate from bus (either
# one PCI bus or a space-separated priority list).
#
# Exit codes of the node cards, beside those above:
#   1   nvidia-smi failed, or gave no single whole index for the card, so the guard cannot select it.
#   2   SF_NODE or SF_CARD alone, a pin beside them, the guard run as its own script, no table, or no row or
#       a malformed row for the card.
#   69  no GPU of the job is on the bus of the row, so the guard cannot select the card. The job does not go
#       back to the queue.

_sfnc_path() {  # SF_NODE_CARDS, else the checkout root relative to this file (bash) or cwd (dash)
  if [ -n "${SF_NODE_CARDS:-}" ]; then printf '%s\n' "$SF_NODE_CARDS"; return 0; fi
  case ${BASH_SOURCE:-} in
    */card_guard.sh) printf '%s\n' "${BASH_SOURCE%/*}/README.md" ;;
    card_guard.sh) printf '%s\n' README.md ;;
    *) printf '%s\n' benchmarks/cluster/README.md ;;
  esac
}

sf_node_card() {
  _sfnc_names="SF_NODE=${SF_NODE:-} SF_CARD=${SF_CARD:-}"
  case $0 in */card_guard.sh|card_guard.sh)
    _sfcg_stop 2 "FAIL: card guard: run as its own script ($0) with $_sfnc_names. Its exports of CUDA_VISIBLE_DEVICES would end with it, so the job would see every card. Source the guard: . benchmarks/cluster/card_guard.sh"
    return ;;
  esac
  _sfnc_pins=
  [ -z "${SF_REQUIRE_PCI_BUS:-}" ] || _sfnc_pins="SF_REQUIRE_PCI_BUS=$SF_REQUIRE_PCI_BUS"
  [ -z "${SF_REQUIRE_PCI_BUS_TRIES:-}" ] ||
    _sfnc_pins="$_sfnc_pins${_sfnc_pins:+ and }SF_REQUIRE_PCI_BUS_TRIES=$SF_REQUIRE_PCI_BUS_TRIES"
  if [ -n "$_sfnc_pins" ]; then
    _sfcg_stop 2 "FAIL: card guard: $_sfnc_pins beside $_sfnc_names. benchmarks/cluster/README.md gives the buses and the tries of SF_NODE and SF_CARD, so set those two or the pin, not both. The guard does not guess which wins."
    return
  fi
  if [ -z "${SF_NODE:-}" ] || [ -z "${SF_CARD:-}" ]; then
    _sfcg_stop 2 "FAIL: card guard: $_sfnc_names. Set both to name a row of benchmarks/cluster/README.md, or neither."
    return
  fi
  _sfnc_table=$(_sfnc_path)
  if [ ! -f "$_sfnc_table" ] || [ ! -r "$_sfnc_table" ]; then
    _sfcg_stop 2 "FAIL: card guard: no table of node cards at '$_sfnc_table', so the guard cannot read the card of $_sfnc_names. Set SF_NODE_CARDS to the path of the Markdown table."
    return
  fi
  # Only the unique, closed tsv fence supplies rows. Validate the whole wrapper before selecting a card.
  _sfnc_rc=0
  _sfnc_row=$(awk -F '\t' -v node="$SF_NODE" -v card="$SF_CARD" -v table="$_sfnc_table" \
      -v want="node card bus gres guard_buses guard_tries numa roles max_mem" '
    { sub(/\r$/, "") }
    $0 == "```tsv" { fences++; inside = 1; next }
    inside && $0 == "```" { inside = 0; closed++; next }
    !inside || /^#/ || $0 == "" { next }
    !seen {
      seen = 1; head = $1; for (i = 2; i <= NF; i++) head = head " " $i
      if (head != want) bad = 1
      next
    }
    { rows = rows (rows == "" ? "" : ", ") $1 " " $2 }
    $1 == node && $2 == card {
      n++; nf = NF; row = $3 "|" $6 "|" $5
      for (i = 1; i <= NF; i++) if ($i == "") empty = 1
    }
    END {
      if (fences != 1 || closed != 1 || inside) {
        print "ERR " table " must contain exactly one complete literal tsv fence."; exit
      }
      if (bad) { print "ERR the column names of " table " are \"" head "\", not \"" want "\""; exit }
      where = "the row of SF_NODE=" node " SF_CARD=" card " in " table
      if (n == 0) print "ERR " table " has no row for SF_NODE=" node " SF_CARD=" card ". Its rows: " rows "."
      else if (n > 1) print "ERR " table " has " n " rows for SF_NODE=" node " SF_CARD=" card "."
      else if (nf != 9) print "ERR " where " has " nf " fields, not 9."
      else if (empty) print "ERR " where " has an empty field."
      else print "ROW " row
    }' "$_sfnc_table") || _sfnc_rc=$?
  case $_sfnc_rc:$_sfnc_row in
    "0:ROW "*) ;;
    "0:ERR "*) _sfcg_stop 2 "FAIL: card guard: ${_sfnc_row#ERR }"; return ;;
    *) _sfcg_stop 2 "FAIL: card guard: awk exited $_sfnc_rc on '$_sfnc_table' and printed '$(printf '%s' "$_sfnc_row" | tr '\n' ' ')'"
       return ;;
  esac
  _sfnc_rest=${_sfnc_row#ROW }
  _sfnc_bus=${_sfnc_rest%%|*} _sfnc_rest=${_sfnc_rest#*|}
  _sfnc_tries=${_sfnc_rest%%|*} _sfnc_buses=${_sfnc_rest#*|}
  _sfnc_where="the row of $_sfnc_names in $_sfnc_table"
  _sfnc_want_list=
  while IFS= read -r _sfnc_b; do
    [ -n "$_sfnc_b" ] || continue
    _sfnc_k=$(_sfcg_key "$_sfnc_b") || {
      _sfcg_stop 2 "FAIL: card guard: $_sfnc_where has the bus '$_sfnc_bus', not a PCI bus such as 27:00.0"
      return; }
    _sfnc_want_list="${_sfnc_want_list:+$_sfnc_want_list }$_sfnc_k"
  done <<EOF
$(printf '%s\n' "$_sfnc_bus" | tr ' ' '\n')
EOF
  if [ -z "$_sfnc_want_list" ]; then
    _sfcg_stop 2 "FAIL: card guard: $_sfnc_where has the bus '$_sfnc_bus', not a PCI bus such as 27:00.0"
    return
  fi
  case $_sfnc_tries in ''|*[!0-9]*) _sfnc_ok= ;; *) _sfnc_ok=1 ;; esac
  if [ -z "$_sfnc_ok" ] || [ "$_sfnc_tries" -lt 1 ]; then
    _sfcg_stop 2 "FAIL: card guard: $_sfnc_where has guard_tries '$_sfnc_tries', not a whole number of 1 or more"
    return
  fi
  _sfnc_keys=
  while IFS= read -r _sfnc_b; do
    [ -n "$_sfnc_b" ] || continue
    _sfnc_k=$(_sfcg_key "$_sfnc_b") || {
      _sfcg_stop 2 "FAIL: card guard: $_sfnc_where has guard_buses '$_sfnc_buses', and '$_sfnc_b' is not a PCI bus such as 27:00.0"
      return; }
    _sfnc_keys="$_sfnc_keys $_sfnc_k"
  done <<EOF
$(printf '%s\n' "$_sfnc_buses" | tr ' ' '\n')
EOF
  for _sfnc_w in $_sfnc_want_list; do
    case "$_sfnc_keys " in
      *" $_sfnc_w "*) ;;
      *) _sfcg_stop 2 "FAIL: card guard: $_sfnc_where has the bus $_sfnc_bus, which is not among its guard_buses '$_sfnc_buses'"
         return ;;
    esac
  done

  # The check of the card, with the row's buses and tries. A wrong card ends the job's shell in sf_card_guard.
  _sfnc_had_bus=${SF_REQUIRE_PCI_BUS+set} _sfnc_had_tries=${SF_REQUIRE_PCI_BUS_TRIES+set}
  SF_REQUIRE_PCI_BUS=$_sfnc_buses SF_REQUIRE_PCI_BUS_TRIES=$_sfnc_tries
  _sfnc_rc=0
  sf_card_guard || _sfnc_rc=$?
  if [ -n "$_sfnc_had_bus" ]; then SF_REQUIRE_PCI_BUS=; else unset SF_REQUIRE_PCI_BUS; fi
  if [ -n "$_sfnc_had_tries" ]; then SF_REQUIRE_PCI_BUS_TRIES=; else unset SF_REQUIRE_PCI_BUS_TRIES; fi
  [ "$_sfnc_rc" -eq 0 ] || return "$_sfnc_rc"

  # The selection: nvidia-smi's index of the first visible candidate GPU in priority order
  _sfnc_rc=0
  _sfnc_gpus=$(nvidia-smi --query-gpu=index,pci.bus_id --format=csv,noheader) || _sfnc_rc=$?
  _sfnc_list=$(printf '%s' "$_sfnc_gpus" | tr '\n' ' ')
  if [ "$_sfnc_rc" -ne 0 ]; then
    _sfcg_stop 1 "FAIL: card guard: nvidia-smi exited $_sfnc_rc and printed '$_sfnc_list', so the guard cannot select bus $_sfnc_bus, the card of $_sfnc_names"
    return
  fi
  _sfnc_index= _sfnc_found= _sfnc_n=0
  for _sfnc_w in $_sfnc_want_list; do
    _sfnc_c_index= _sfnc_c_found= _sfnc_c_n=0
    while IFS= read -r _sfnc_line; do
      [ -n "$_sfnc_line" ] || continue
      _sfnc_k=$(_sfcg_key "${_sfnc_line#*,}") || continue
      [ "$_sfnc_k" = "$_sfnc_w" ] || continue
      _sfnc_c_index=$(printf '%s' "${_sfnc_line%%,*}" | tr -d ' \t')
      _sfnc_c_found=$(printf '%s' "${_sfnc_line#*,}" | tr -d ' \t')
      _sfnc_c_n=$((_sfnc_c_n + 1))
    done <<EOF
$_sfnc_gpus
EOF
    if [ "$_sfnc_c_n" -gt 1 ]; then
      _sfcg_stop 1 "FAIL: card guard: nvidia-smi gave $_sfnc_c_n GPUs on bus $_sfnc_w ($_sfnc_list), so the guard cannot select one"
      return
    fi
    if [ "$_sfnc_c_n" -eq 1 ]; then
      _sfnc_index=$_sfnc_c_index _sfnc_found=$_sfnc_c_found _sfnc_n=1
      break
    fi
  done
  if [ "$_sfnc_n" -eq 0 ]; then
    _sfcg_stop 69 "FAIL: card guard: no GPU of the job is on bus $_sfnc_bus, so the guard cannot select the card of $_sfnc_names (nvidia-smi: $_sfnc_list). The job does not go back to the queue."
    return
  fi
  case $_sfnc_index in ''|*[!0-9]*)
    _sfcg_stop 1 "FAIL: card guard: '$_sfnc_index' is not a GPU index, in nvidia-smi's line for bus $_sfnc_found ($_sfnc_list)"
    return ;;
  esac
  export CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES="$_sfnc_index" SF_CARD_BUS="$_sfnc_found"
  printf '%s\n' "== card guard: CUDA_DEVICE_ORDER=PCI_BUS_ID CUDA_VISIBLE_DEVICES=$_sfnc_index, the GPU at bus $_sfnc_found, the card of $_sfnc_names in $_sfnc_table. SF_CARD_BUS=$_sfnc_found"
  return 0
}

if [ -n "${SF_NODE:-}${SF_CARD:-}" ]; then sf_node_card; else sf_card_guard; fi
