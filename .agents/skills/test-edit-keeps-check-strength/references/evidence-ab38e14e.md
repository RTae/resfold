Full test_triattn_job.py is explicitly NOT_RUN due to external temporary cleanup boundary.

trap 'sf_monitor_stop; [[ -z "$NCU_TMP" ]] || rm -rf "$NCU_TMP"' EXIT
if [[ "$STAGE" == ncu ]]; then
  NCU_TMP=/tmp/tae_profile_$JOB   # another user owns /tmp/nsight-compute-lock (profile_job.sh:132-133)
  export TMPDIR=$NCU_TMP
  mkdir -p "$TMPDIR" || { echo "FAIL: cannot make $TMPDIR"; exit 1; }