# Keep cancelled, time-limit and out-of-memory stops apart

Take each probe's stop reason from the driver's own failure class. Never infer it from a bare Slurm marker. A `CANCELLED AT ... ***` line is not a time limit.

- Record `end=cancelled` when the driver reports `(cancelled)`. Skip the time-limit note for that row.
- Keep three outcomes in every record: time limit, out-of-memory and cancelled. Do not merge them.
- A time-limited probe has empty counters, because its allocated peak is None. A figure check must read the time limit from the record's failure class, not assert on those counters.
- A 200-step check that reaches its time limit is an expected outcome, not an error. Record it as a time limit, and let the figure print it.
- An out-of-memory error at the reference settings must show as a failure in the figure. A bracket that marks the bar as checked hides it.
- A run that the lead cancels before its time limit ends as `cancelled`, not as a time limit. Its end text names the reason, for example "cancelled by the lead to pre-empt a time limit, not OOM".
- The harness can still write `time_limit` into the job record of a cancelled run. Read the log's `CANCELLED` line and the lead's reason, and trust those over the record. Never put a cancelled unit on a retry list that is keyed to time limits, because the retry would fold the unit against the wrong limit.
- A shared marker regex can match a line from another cause. Check it against a cancelled log before you trust it.
- A shared log tag can cover several stacks or modules. Keep only the owner's lines, selected by its own count (for example the trunk's block count), before you split a call's time per item.
- Do not copy a call's totals (comm stats, block timers, reserved peak) into every item row. Mark them call-scoped, or split them by item only when every rank's line count matches.
- Exit codes are not failure classes. Classify by the driver's own failure line. For a multi-rank call, use the item's own FAILED line, not the launcher's text such as `rank_failed`.
- A bare `Killed` line with no out-of-memory text is not an OOM claim. Record it as `killed, exit 137` and name the job. Do not record it as a time limit either.
- A collector that reduces several forwards of one probe to one row drops the rows of the others. Write one row per forward, with a `forward` and `forward_kind` (cold or warm) column, so a warm peak reaches the CSV. Test it with a two-forward fixture whose peaks differ.
- When you fix a collector, add a test that fails without the fix. Then rebuild the existing data files from their inputs and confirm they match byte for byte.
- Mention moved collector lines in every note that cites them. A check that covers only `src/` misses `tools/` and `benchmarks/`.
- A paused search cancels its running probe, so that row ends `cancelled` and has no fit or out-of-memory result. A resume must re-run that cancelled probe before it bisects. The bracket must not count a cancelled row as a boundary. Test the resume chooser on a cancelled row, and check it fails without the fix.
