# Length brackets: records and collectors

## Record fields

- Every ceiling row carries its options: host logits, offload phases, diffusion cache, template bands, step count, sample count and allocator. A row without them reads like another configuration's bracket.
- Name each field by what it holds. "Phase that failed" and "phase of the peak" are different fields.
- Carry the phase peaks of a failed length into a row marked as from a failed run. A note can then say which phase bound the failure.
- Record for each failed length whether a time limit or an out-of-memory error stopped it, before the bracket enters a note.
- A record with no status is unknown, not a value. A collector that reads a missing flag as `False` makes a killed check look like a second configuration. Return `None`, skip it in the comparison, and test a check that a time limit stopped, so its row names the time limit.
- Resolve run folders relative to the search file. A copied tree must not form a bracket with an empty configuration. Refuse it with a clear message.
- A time-limited check that resumes moves its killed folder aside as `<name>.stopped-N`. A collector must read that folder as a time limit.
- Read an out-of-memory gap from the warning's own reserved figure, not from the requested size. Quote both numbers and their source line. Beside each failed length, record the memory held outside our processes at that time. When that memory is larger than the gap to the card, name it in the row as a possible cause.
- An out-of-memory error inside a CUDA graph capture: read the graph's private pool size from the failure before you name a cause. Name the failing op with its file and line, the phase and the pool size.
- Name the sample count in every bracket and in every sentence that quotes its peaks. The phase that sets the peak can change with the sample count.

## Search runs and time

- Each length of a search gets the time left less 600 s (`benchmarks/length_search.sh:213-220`). Size the job's `--time` for the high case plus that reserve. A short `--time` ends the top length as a time limit, so the top stays unmeasured.
- Estimate a search's wall time from every failure it may hit, not from its first length. When the trunk runs before the diffusion phase, each failed length pays a full trunk first.
- A bracket at a reduced step count holds at that step count only. A full-step check at the fit length is its own run. Size its `--time` from the probes' measured phase times.
- A time limit at a check bounds no ceiling. Record it as `time_limit`, keep the bracket at the probe's step count, and leave the full-step claim unresolved until a check fits.
- A search that shares a code path with a run never run at its sample count is untested at that count. Chain it behind the first search's first length.
- A bracket holds at the commit it ran. When a later commit changes the binding stage, the bracket may move. Name the commit in the row, and rerun the top length before the note calls it the bracket of record.

## Comparisons and claims

- Answer "which configuration is longest" from measured brackets only. Compare brackets at the same settings, and name the settings that differ. An option that a mode refuses cannot match exactly. Say so beside the comparison.
- List each untested option as an estimate, with the gate that would measure it. Do not rank an estimate above a bracket.
- A claim that a change gives or costs no length is an estimate too. Name the gate that tests it. Do not state "no length gain" without a measured bracket.
- A stage model that forecasts the next length is an estimate. Check it against a measured per-phase peak before any forecast enters a table. When a measured peak sits above the model, withdraw every forecast stacked on that model, and name the phase and its peak.
- Before you attribute a length gain to one flag, list every setting that differs between the two brackets: code version, template bands, trunk passes, step count, input profile, feature profile and record format. If any setting differs, the gain is not that flag's gain. Rerun the control in the same campaign before you quote a gain.
- Cite a bracket in a note only when a committed data file holds it. Confirm that two runs share an input by the feature checksum in each run's record, not by the folder name.
- When a trace refutes an out-of-memory cause that an earlier note gave, grep every note for the old cause's words, and rewrite each hit in the same edit.
