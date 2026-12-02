[Subagent hand-back] **Not a PASS: the script needs five fixes before the launch yes.** I did not run the script. `bash -n` passes. In the fixes below, `ssh …` means the command already at that line.

**Blocking (risk 6: a failed read lets the step continue)**
  1. **`launch_e1_mac.sh:22`.** The Mac's only bash is 3.2.57, and it does not carry errexit into `$(count_cap)`. A failed squeue read returns 0 jobs, so the cap check passes (reproduced in `errexit_test.sh`). Fix: `J=$(ssh …) || return 1`.
  2. **`:41`.** A failed ssh or git call reads as "clean". Fix: `S=$(ssh …)`, then `[[ -z $S ]]`.
  3. **`:54`.** With `2>/dev/null` and `-z`, any failure reads as "ended". Fix: `L=$(ssh fuse 'squeue -h -u tae -o "%i %j"')`.
  4. **`:55`.** The script prints the dry run's tail but checks nothing before it submits the install. Fix: require a last line matching `== done *: dry-run exit 0`, and require the `commit` line to name `$T`.
  5. **`:53`.** `J0` goes into the remote commands without a check. Fix: `[[ $J0 =~ ^[0-9]+$ ]] || STOP`.

**For the owner:** any failure after `uv venv` leaves `$VENV` behind. A retry then needs that folder deleted or a new `CUTE_VENV`.