---
name: benchmark-records-and-scoring
description: Use when a benchmark CLI, collector or scorer changes.
---

# Benchmark records and scoring: keep every row honest

Each collected row keeps its own stop reason and its own settings. A collector never drops a job silently, and a scorer never passes a partial list as complete.

## Timeout diagnostics

- Preserve captured stdout and stderr on every timeout, even when stdout parses as a valid passing JSON and the caller supplies no output folder. Force failure independently of the payload. Test the legacy no-folder route with valid JSON stdout and nonempty stderr, as well as malformed output and durable-output routes.

## Stop reasons

- Keep time limit, out-of-memory and cancelled stops apart in every record. A record of a failed job names its class from `scontrol` `Reason` and `ExitCode`, or from the driver's failure class. A bare `JobState=FAILED` is not a class: a signal exit after 1 s of a 45 min limit is neither a time limit nor an out-of-memory error, and the record says so. Take each stop reason from the driver's own failure class. Details: `references/stop-reasons.md`.
- A driver status of `error` does not replace a time limit. When a probe ends on its time limit, the row's `status` cell reads `time limit`, and its reasons name the limit. Grep every reader of `status` before changing the value.
- A job row says "ran it again" only when no scored seed comes from that job. When a seed row keeps a seed that an earlier job folded, the reason names that job as the one that kept its seeds.
- A job cancelled before it started has no log, and its sacct row shows no start time and no node. Record it as never run, not as a missing log. A job that started and has no log stays a problem.
- A timed job can stop before its first run, when `squeue` fails on its first check. Give that stop its own failure class, separate from a time limit and an out-of-memory error. Test the collector on that case. Each failure gets exactly one class.
- A failed host-memory lock (page-lock or pinned allocation) is a host setup failure, not a GPU out-of-memory error. Classify it from its error line, and keep it out of every length bracket and every OOM count. Test the classifier on that log line before a gate reads it.
- A run record names the kernel of each arm, such as `triangle_attention_kernel`. A collector checks that name against the arm. A mismatch is a failure class, never a row. When a new kernel switch is added, record it in the mode protocol too. Then an explicit run with the new kernel reports a protocol mismatch instead of a prediction from the default tables.
- Before a rerun of a failed arm is queued, check how the collector pairs a second job of the same line. The rerun's native-arm times must pair with the port times of their own job, not with the first attempt. Confirm this with a verifier check before the chain starts.
- A rerun that reuses the `-J` names and the output folder of a collected job makes the collector exit on duplicate keys. Give the rerun its own output folder with unique `-J` names. Run the collector in a dry run on the new queue list before the chain starts. Keep the first attempt's rows and name the rerun's folder in the note.

## Coverage of new jobs

- Before a note cites a new job kind, confirm that the collector reads its name, its record kind and its row. Details: `references/collector-coverage.md`.
- Before a wave of a new configuration is queued, its scorer program entry and its verdict pair must exist. Otherwise its folds finish with no score and no error. Add a test on synthetic folds for each, and name in the gate which entry reads each wave's folds.
- An arm with its own fixed phase set, such as only `diffusion`, breaks any join that treats an empty phase column as all five phases. Pass the arm's own set into every join and collector. Never compare a run with a program's fixed phase constant, such as AF3's five offload phases: OpenDDE's every-phase offload records six, and a fixed-five check made the whole ports collection exit, even on synthetic runs. Read each configuration's phase set from one place, its driver's arm entry. Add a test that a run of that arm with an empty phase column joins its probe record.

## Recorded fixtures

- Before a reader counts records in a job folder copied from a cluster, list its symlinks on the Mac. A symlink inside the copy, such as a `_keecurrent` alias of `_kee7`, is counted as a second record. A reader then refuses the folder with "N cases in M records" and gives no verdict. Remove the alias, then rerun the reader.

- A status that a real job wrote stays as recorded. When a driver adds keys, add a second fixture that holds the new keys, and test that each collector reads both. Editing the recorded fixture to hold old and new keys gives a mix that no driver writes.

## Child-process record integrity

- Refuse pre-existing output artifacts before starting a child, including native JSON, judged results, diagnostics and symlinks. Preserve their bytes rather than deleting or overwriting them. A malformed stdout record must never fall back to an earlier passing JSON. Permit disk fallback only for a producer that writes it, with fresh output and matching input/build identity for this invocation. Do not enable fallback for a bit-check producer that has no such contract.
- Keep producer-native JSON immutable and write the judged wrapper result under a distinct name. Check every promised record-reading path when introducing that name. Test stale and foreign records, malformed output, nonzero exits, conflicting artifacts and fresh valid native records through unchanged acceptance assertions. Prove the regressions fail on the old helper before accepting the fix.

## Resource evidence acceptance

- A hash proves byte identity, not that an artifact supports a resource claim. Parse versioned, typed evidence and compare its target, exact kernel entry, specialization and counters with the accepted row. Bind helper artifacts independently rather than reusing the main kernel's proof.
- Reject boolean values wherever integer counters are required, including nested fields. Refuse contradictions between native spill evidence and claimed usable controls. Missing producer support remains unresolved, never an inferred resource pass.
- Add independent counterexamples for unrelated artifacts, hash-valid contradictory evidence, positive native spills and nested boolean counters. Each regression must fail on the old reader. CPU reader acceptance establishes no actual compiler or GPU resource certificate.

## Limits encoded in collectors

- A drop rule written in a gate note drops nothing until the collector applies it. Make the collector drop the whole pair, both runs, on each condition the gate names, such as a foreign PID, memory outside our processes above the threshold, or zero memory samples. Print each dropped pair with its reason, and test each condition on the old code first. Set a memory threshold from a measured baseline of the card, and name that baseline and its sample count in the gate. A foreign PID drops the pair at any memory level. A second process's share stays an estimate until a probe measures it.

- When a record gains a field that changes a run's behavior, every reader of that record enforces it. That includes each collector, each verdict, the length-ceiling path and each CSV reader. A reader stops on a status whose field differs from its arm's mode. Interpret a missing field as an old value only when the historical schema explicitly defines that meaning. Missing mandatory comparison identity stays UNKNOWN or causes refusal, never an inferred default. Each new stop needs a test that fails on the old code.
- A reader can enforce only the fields that reach its input. A driver that copies a subset of its status keys into the probe record hides a new switch from every CSV, summary and collector built on that record, so no guard can apply. Add the field to the driver's record and to each reader's status keys first. Name in the note each CSV that stays unguarded until then.

- When a driver fix lifts a limit, such as an input-size rule, the collector's own "no" mark for that limit stays until the fix passes on a card. Then one commit drops both the mark and its test. Until then, the collector keeps the old rule. A differing array under the stale rule would otherwise pass as a note.

- When an existing field changes its meaning, such as `peak_phase` naming the phase of the peak instead of the phase that failed, list every reader of that field in the collectors, the figures and the notes before landing. Check that each reader still reads the meaning it needs. Add a field for the other meaning, such as `failed_phase`, rather than reusing the old name. The same holds for a run option name. When a new default takes an old name such as `triton`, earlier records with that name read as the new launch. Give the new launch its own name, or have each record name its launch and its mask, and make the collector refuse a search that mixes the two. Rebuild each committed data file on the branch tip and list any file whose bytes change, with the reason.

## Table consistency

- Every row of a table uses the same allocator, GPU, link generation, precision, weights and seeds. Details: `references/table-consistency.md`.
- A switch that is on by default, such as a template-band switch, gets its own column. The collector reads it from each run record. A row written before the switch existed reads as the old setting, never as the new one.
- When neither the run record nor its status names the switch, the collector reads it as unknown, not as False, and leaves that row out of every comparison.
- A driver writes every option that changes a kernel into its status, the default value included. A default that writes no field leaves the default run unnamed, so two runs that differ in that option look alike in the CSV. Add a test that the default run's status holds the field. A time-limited check with no status otherwise looks like a second configuration and hides the real stop. Test that case on the old code first.
- Each data row carries the program name that its gate's Method names. Before a final collection, read the program column of the file and compare it with the gate. A verdict that pairs rows on an internal label must map that label to the public name only when it reads the rows.

## Scoring passes

- Run each partial scoring pass with step `pre`. Run step `all` once, on the complete list, as the last pass. Details: `references/scoring-passes.md`.
- A recount that takes a maximum over rows must give one answer in any row order. Test the recount on the same rows in two orders. On the old recount code, the same two rows gave a high of 34.13 in one order and 39.73 in the other. A smoke run's measured wall replaces only that smoke's own modelled cost, never the other smokes' costs.
- Give each scoring run its own `--csv` file, in parallel or in sequence. `benchmarks/accuracy/score_structures.py` creates its CSV exclusively and exits when the file already exists, so a second run into the same `accuracy.csv` fails and adds no rows. The accuracy gate scoring step writes `$ROOT/accuracy.csv` on every call, so scoring target L2 after target L1 in one folder fails. Name the file per target, such as `accuracy_<target>_core.csv`, and check that each file holds the seed rows and the mean row.
- A scorer that writes its CSV once, at its end, loses every row of its band when a time limit kills it. Give each target its own scoring job and its own CSV, so one time limit loses one target. Read where the scorer opens its CSV before a band of many targets is queued.
- Before a scoring job reads a fold, count the fold's output: each core fold had 26 non-empty mmCIF files and a `ranking_scores.csv` of 25 rows plus a header. A fold with fewer files is unfinished or failed, and a scorer run on it still writes a verdict without an error.
- A context line that prints a verdict-like state, such as `pass`, applies the same guard as the verdict. A rule applied only at one index, such as a bias code applied at `i == 0`, leaves the context line wrong for every other entry. Drop the state from context lines, or apply the rule there too. Test a context line on an arm the rule rejects.
- A verdict that averages rows must refuse a mix of GPU types when the owner has not named one. Pooling the A100 rows with the H100 rows gives a mean that no card produced. Make the default path exit with an error that names the GPU types and the filter flag. Add a test that the unfiltered call on mixed rows fails.

## Identity rows

- A bit-identity row says SAME only when its compared arrays include the outputs that the claim names, such as the atom positions.
- A compare that matches zero fields by name is not a SAME. Read the real field names from the records first, then rerun the compare, and make it exit non-zero when it compares nothing.
- Count the compared arrays at each length. A count that shrinks with length means the saved set changed. Find the code that saves it before you accept the row.
- A row whose positions were not compared is not a SAME verdict.
- A compare may treat a NaN as equal only in the named arrays that official AF3 defines as NaN by design. ipTM on a one-chain input is one: `confidences.py:621,624-625` at `c0f97ed` returns `np.nan` when no inter-chain pair is left, and our port copies it (`src/models/af3/heads.py:768-770`, with the average at `heads.py:816`). The per-chain-pair ipTM table, `chain_pair_iptm`, is another: a chain with ill-defined frames, such as an ion, gets NaN there (`confidences.py:623-625` through `:664-670` at `c0f97ed`; our port `src/models/af3/heads.py:768-770,791-794`). The NaN passes in that table only at the same places on both sides, and an inf in it still fails. Name those arrays once, beside the comparer, with the citation. A NaN passes only where both sides hold it at the same places. Any other NaN, any inf, and a NaN on one side only still fail. Never convert a NaN to 0. Prove each rule with a mutant test.
- A timed job of `measure_all.sh` ends with exit 0 even when its bit check differs, so the job state does not show a bit mismatch. Read `bits_differ` in the record line of the compare step (`measure_all.sh:329` per the line check). A compare script's non-zero exit code can come from a rule other than a bit difference. Read the script's exit-code rules before you report a non-zero exit as a mismatch. Exit 8 in the bit check comes only from the peak rule: a row is marked different only when a peak differs. Check the arrays and the peaks separately and report each.
- A check field that reads `null` is a missing check unless the gate names it as not applicable. Before a verdict reads the row, name each null field as planned or missing.
- An identity row carries the `accepted` flag of its time row. When a rerun supersedes a time row, mark the identity rows that depend on it too. A rejected time row states its reason in the collector's reject text, such as an upstream-pin mismatch, not only a flag.
- Prove equal inputs with the feature hash, such as `features_sha256`, not with the input file's SHA-256. A writer that stamps `created_utc` into each input file changes the file hash while the features stay equal.
- A checksum file that a job writes at its start pins the inputs that the job read that day. It does not prove a match with an earlier run's inputs. Compare the new file with the earlier run's own checksum record, using `cmp` or `sha256sum -c`, before a note calls the inputs the same.
- A bit-identity compare must skip fields keyed by memory addresses, such as memory-pool entries. Those keys change in every process, so compare the tensors that the keys point to, not the keys.

## The CLI measures and records; the wrapper only calls it

- One CLI command runs one setup: one program, one mode, each option on or off, and one input.
- The CLI measures every number itself and writes the record file, with its commit, card, counter and settings. A shell wrapper may set options or pick the node. A wrapper must not time, count or copy results.
- One script serves every node. Take the node and the card as options, never a copy per node.
- Before a result relies on a new CLI, run it once on the card of record and read the record file it wrote.
- The record names its input: the token count and the SHA-256 of the input file, for every input kind.
- A script that prints a Slurm job line must not find its checkout from `BASH_SOURCE`. Slurm runs a spooled copy of the script. Take the checkout from an option or `SF_REPO`, and name it in each printed line.
- Resolve the Python interpreter inside the job, from the environment script, before any command runs. Never fall back to the system `python3`.
- A timing loop or wrapper refuses to run outside a Slurm job, except for a dry run or a call that only prints the job line. It also refuses when no CUDA device is visible, except under `--dry-run`. Otherwise a timed run can start on a login node or the Mac and record a card it never held.
- The wrapper runs no `mkdir` on the machine that prints the job line. Print `mkdir -p <OUT> && sbatch ...` as one line, so the folder is made where the line runs. Give each job line its weight and reference variables with `${VAR:-default}`.
- A test that asserts printed lines must also pass them through the driver's own refusal rules. A text-only test can pin a line that the driver refuses.
- When a wrapper inspects long options for preflight or routing, reject abbreviations in both wrapper and Python parser before dispatch, including dry dispatch. Set argparse abbreviation handling explicitly. Test shortened options with equals and separate values, then canonical options through input preflight and profiler-range selection. Otherwise Python can accept a real target or orientation that the shell never recognized.
- A shell wrapper that builds an item list, such as the bit-check list in `commit_bits.sh`, must refuse every item and every combination that its driver refuses. A dry run that exits 0 proves nothing when the driver would refuse the same list. Test each driver refusal through the wrapper, for example a port's offload item or a duplicate item for one tensor.

## Additive timing instrumentation

- Treat added host timestamps as work, even when the acceptance formula is unchanged. A duration-bounded stretch can cover fewer calls after instrumentation. Test with a fake clock that charges each timestamp and exposes changed coverage; a zero-cost clock cannot establish this.
- Replay legacy headers, scalar cells and derived outputs against the baseline when adding record columns. Keep absent real-job record kinds explicitly UNVERIFIED. CPU compatibility proves neither GPU settling nor calibrated duration.
- Equal medians across clock windows do not establish steady clocks: oscillation can preserve the median. Keep that limitation visible rather than treating the fixture as stability evidence.

## Timed regions

- In a job that holds two cards, a monitor keeps only the samples of its own line's card. Read that card's bus from `line["card_row"]["bus"]` when it is set. Unfiltered, a row shows the other card's bus and a false reason. Filter only the busy and link checks to that card. Take the bus list from the whole window, `win or full`, so a run that went to the wrong card keeps the bus it ran on. Test a two-card monitor and a wrong-card run on the old code first.

- A CPU timing row records the thread count its kernel ran with. Compare that count with the CPU list the job bound, such as `numactl --physcpubind`. A job bound to 29 CPUs whose rows read one thread measured one thread. Reject the whole set, read the count from the rows on the Mac before a note cites them, and rerun with the thread count set after the process pins its CPUs.
- The pin can come from the libraries, not from the job shell. Torch's bundled OpenMP (`libgomp`) pins the calling thread to one CPU when `import torch` runs under `OMP_PROC_BIND=close` and `OMP_PLACES=cores`. The driver then reports 1 CPU and 1 thread while `numactl --show` lists 29. Pass `--cpus` and `--threads` from the job shell. Make the driver refuse to start when OpenMP is already pinned and `--cpus` is missing. Read the CPU and thread counts in the first lines of each run's log before any row is accepted.
- A thread-team check counts the workers before the parallel call starts. A check that counts after the call passes an idle pool, because idle threads still count. Require the count to grow by at least threads minus one, and test the check on a pool that never starts.
- A memory-trace dump (`--memory-history`) inside a phase timer adds its dump time to that phase's wall time. A collector rejects the time rows of traced runs and keeps their memory rows. Match the trace option by its real string, such as `memory_history=diffusion` or `memory_history=trunk`. A check that compares the option with the bare name `memory_history` misses every real record. Read the timer's span in the driver with `file:line` before a collector admits any time row.
- A paired time comparison of two launch orders (`o0`, `o1`) on one card needs a drift check. Compare a phase that the change does not touch across the two runs, such as diffusion for a trunk-only switch. Agreement to about 0.01% shows no order skew. Read the bar as the larger of each run's own spread over its repeats and the control's drift against an earlier pair with the same setup. A difference under that bar is unresolved, and the note states the bar beside the ratio.
- A monitor that samples once per second misses a node call shorter than about 1 s. A join that takes the nearest sample then reads a neighbour's sample. Mark each such join as nearest-match, and read no decision from its clock. Test the join at a call length below the sampling step.
- Keep every added check out of the timed region. A check that loads a checkpoint or copies a file inside a timed span changes the measured wall time. Run the check before the timer starts, and add a test that the timed path loads once.

## Program-specific file layouts

- A scorer reads each program's own structure file. Test the scorer on one output from every program in the comparison before a full pass. A missing optional column, such as `_atom_site.occupancy`, must not stop the whole pass. Read the field by name, handle its absence, and count each such case in the record.
- A third-party parser may read a column with no default, so a missing column fails inside the library, not in our code. DockQ and Biopython's mmCIF parsers both read `_atom_site.occupancy` with no default. Give the parser an in-memory copy of each predicted model with the column added (occupancy 1.0), and leave each reference file as it is. Check that files which already have the column come back unchanged.
- A failure that the scorer catches writes empty columns and no error. Read the error column of each row after a pass, and add a test that fails on the base code for each program's layout.

## Reproducible collection

- Run every collection as a committed Slurm job script, never on a login node. A reproduce command that runs a collector on the login node breaks the cluster rule. Point the command at the job script, and keep its output in the job's record.
- Write each job's sbatch `--time` and `--mem` lines into its record. On ja, Slurm forgets an ended job after 300 s, so a later audit cannot read the limit from `scontrol`.
- Record the build hash of every timed library in the run's record, such as the kernel library of a CPU rate run. A shell script that records none forces a later audit to match the build by hand. Each reproduce section names the job whose data its note cites. A reproduce section that names another job's data is a stale link, so fix it in the same change.
- Keep the exact collector and verdict commands of each results folder in a committed file or its README. Never rebuild a command from agent transcripts. The window needed a search of subagent logs to recover the set A collect command.
- A rerun's committed record manifest can still name the old queues, sacct listings and score logs. Then the collector takes the rerun's inputs. Write that substitution in the collection report, and fix the README in the same change. An independent check reads the data before a note cites it, and confirms the substitution changed only the inputs.
- Check a collection by running the same command from a clean checkout into a scratch folder, then `cmp` each output with the saved one. Read only the diff, and report any difference first.
- A dirty check such as `describe --dirty` reads tracked files only, so an untracked collector passes as clean. Make the collector refuse to run when its own script, or a module it imports, is untracked or modified. Exempt read-only modes such as `--from-rows`. Each row names a commit that holds the script. Rerun the full collection from a clean checkout after that commit, and compare every column except the commit.
- A copy command that feeds a collector must carry every file the collector reads. A filter that excludes one file type, such as `*.npz`, makes the collector rebuild a different output with no error. Copy the inputs, then compare the rebuilt output with `cmp`.
- When an invariant should hold across collections, such as a metric that no code change touched, assert it equal across them before reading any new effect.
- Two queue files can share one file name. Then two jobs get one `queue_line` label. Key each row on its `job` column, never on `queue_line` alone, and say in the note which job each label names.
- Before a collector drops a listing's first line as a header, check that the listing has one. `sacct -n` output has no header. A `tail -n +2` on each such listing silently drops one job row per file. Count the rows against the job IDs in the record, and check that a TIMEOUT row survives.

- A count of compiled files under a shared cache, such as TorchInductor's template cache, also counts other runs' files. Count only the files this run wrote: give the run its own cache directory, or diff the listing before and after the run. Test the count on a cache that already holds another run's files.

## Rebuilt data files

- Run each note's rebuild command as written, end to end, before a commit. A figure script can crash on an old unpack even while its data file rebuilds the right bytes. Fix the crash in the same change, and confirm the command runs.

- After a collector fix, rebuild the committed data file with the fixed collector before you commit. Diff the rebuild against the committed file. Commit it only when the diff holds exactly the cells that the fix names.
- A collector's `main` writes both CSVs of `--out` from the `--mirror`/`--queue` pairs it receives, and it never reads the existing CSV. A collect over one queue therefore writes only that queue's rows and drops the rest. To change a few cells, run the collect over every queue folder of the file, with monitors in each, into a scratch `--out`. Then copy back only the changed file and diff it against the committed one.
- Before a timing or collect bundle appends to a shared results CSV, compare that file's header with the columns the current code writes. A file written before a later commit added columns refuses the append. Point the new run at its own output path and leave the old file unchanged. A merge into a missing file writes a fresh file.
- After the rebuild, run every test that reads that data file. A test that pins an old batch's value fails on the new rows. Update that test in the same commit, or do not commit. Never commit with a known failing test.
- When a new data file replaces an old one, grep the old file's name before the change lands. Fix each plot script that reads it, each Reproduce bullet and each note's data line in the same change. A plot that still reads the replaced file draws the old rows with no error.
- A test fixture for a file that now holds real rows starts from the rows of its own batch. A fixture that adds rows on top of the real rows counts each row twice, and a test that counts panels or axes then fails. Filter the real rows by commit or batch, then add the fixture rows.

## Ratios and resumed searches

- A ratio refuses to pair a cold time with a warm time. Each record names its timing scope, such as compile included or not. The collector exits with an error on a mismatch.
- A ratio also refuses runs that differ in an option that changes what is kept or moved, such as host logits or array keeping. Each row names that option, and the ratio pairs only runs that share it. Compare such a pair with other runs only after the note names the option difference beside the number.
- A ratio helper applies the same drop rule as the runs list. Pass each pair's card and memory conditions as `dropped` into the ratio, so a pair that the runs list drops never yields a ratio. Test one kept pair and one dropped pair on the old code first.
- When a drop rule removes a run's partner, the ratio of that run must refuse too, even when the two runs it names are clear. Read the dropped partners from each run's peer records. Test a clear pair whose partner is dropped, and keep a clear cross-program pair in one job.
- A ratio refuses padded sizes that differ. Each record names its padded token count. Two programs at different padded sizes give no ratio.
- A `--resume` refuses to reuse records when the stored configuration differs from the current one. Otherwise one ceiling mixes two configurations under one label.
- A length search labels its bracket open when the check fails at the cap and fits one step down. Test that case on the old code before the fix.
- A length search refuses to put banded and whole-product runs in one bracket. Record the template-product setting of each run in its own column, such as `template_output_in_bands`. A row written before the setting existed reads as whole-product, never as banded.
- A new refusal rule in a ratio or collector must still admit the pair that the script is built to make. Test the legitimate pair first: ours against official AF3 in one job on one card, from `measure_all.sh --with-reference`, must still give a ratio. Then test that a busy partner is refused. A rule that blocks the normal pair removes the comparison the script exists for.

## Accepting a data file by rebuild
- Rebuild the CSV with the committed collector from the job's own records, once with python3 and once with the project venv. Both must give the same bytes. Then `cmp` against the committed file. Accept only on a match.
- Check each row's provenance: node, PCI bus, card ID and a commit with no dirty suffix. Confirm that no other job of ours shared the card.
- Recompute each ratio from raw columns, pairing runs of one job on one card. Name each failed run and its failure class. A failed run gets no ratio.
- Compare each mirrored record file with its job copy.

## Collect commands name every record root
- A Reproduce collect command passes every run-record root that the data file reads, in one fixed order. A collector given one root drops the other roots' jobs with no error.
- A different root order can change the output bytes. Fix the order in the command.
- After a run adds rows, count the rows, records and jobs from the rebuilt file, not from the run's report. Compare the printed row count with the data-file line.
- Run the Collect command as the note prints it, into a scratch folder. Write "matches the committed file" only when `shasum -a 256` of both files is equal. Run the note's Draw command the same way.

## Arm flags match the arm name
- An arm name states its settings. Every script that runs the arm (the probe, the trace, the timing runner and the bit check) passes exactly the flags the name states. Compare the flags line by line before you edit an arm.
- When a flag's default changes, pin each old arm to its old value by name, and give the new behaviour its own arm name. An old arm that inherits the new default times different code.
- Check each driver's own arm list and each selector that reads the changed flag. A test reads the setting back from the object the driver builds.
- Before a verdict scores an arm, grep its flag in the job record and the setting in each raw output. A folder named for the arm can run the default.
- Diff the full flag set of two runs before you compare them, including flags that a run wrapper adds itself.

## Verdicts and scripts fail loud
- A caveat about what a metric means on a card, such as an unverified hardware counter, goes in the script's printed output and its JSON. A code comment alone does not reach the reader. A reviewer found the gb202 tensor-counter caveat only in a comment, and the fix moved it into the printed line and a `caveat` JSON field.
- A verdict, scorer or figure script exits non-zero when it loses a pick, a root or a record. A silent drop that exits 0 invalidates the verdict.
- A job script's exit code folds in the exit code of every verdict reader its gate names. A script that tees one reader's verdict and exits on another reader's code can exit 0 with a prediction refuted. Write each reader's verdict to its own file, fold each exit code into the job's, and test the folded code.
- A scorer that skips a target with no ranking CSV counts each skip and exits non-zero unless the list names the skipped target. Compare the scored targets with the full list before a verdict reads the rows. A partial band passed as complete is a silent drop.
- A bit-check or test gate must count skipped tests. A gate that treats skips as passes can exit 0 with every test skipped. Make it exit non-zero on any skip outside the named allowlist, and check the skip count before it reports a pass.
- A scorer that reads a CSV with several variant rows filters on the variant column. Without the filter it returns the rows of the `alone` variant with no error, and its rates look plausible. Test the scorer on a CSV that holds two variants, and check that its output keeps one variant only.
- A verdict that picks one run per length, such as the trunk run, skips any run whose own checks failed, and passes that run's result to the row. A row that prints `pass` for a run with a failed block check breaks the stop rule. Test a failed-check run on the old code first.
- A pair verdict takes its expected targets and seeds as explicit arguments, such as `--targets L1 L2` and the seed range. Where a target manifest such as `kit_accuracy_targets.csv` names the targets, the verdict reads its categories from that file. A target that the collector leaves out reads as unresolved, never as passed. It never takes them from the rows present. It exits non-zero with one problem line for each missing target, missing seed, empty side or seed-count mismatch. A verdict that takes its targets from the rows reads a missing target, nine seeds on both sides, one seed on both sides or an empty file as a pass. Test each case on the old code before the fix.
- A setup error, such as a missing submodule, is not a memory or time limit. Classify it as setup, and do not write a bracket for it.
- A report row comes from the run's own bracket. Exit non-zero when a row and its bracket disagree.
- A check job that fits at one length reports `[fit, None)`, not a bracket. Write `[fit, fail)` only after the next length fails, and name that failure's stop reason, time limit or out-of-memory. A confirmed fit alone is not a ceiling, and a note must not cite a fail value that no run measured.
- A watcher that waits for a scoring job to leave `squeue` must check the job's CSV before it reads it. A job that exits 0 can write no CSV, and the watcher then fails at `scp` with "No such file or directory". Treat the missing file as a failed score.
- A verdict that gates the next job exits non-zero when any entry of its short list has no rows, is unfinished, or is not judged. Exit 0 means every named entry was judged. Example from review: "The verdict returns 0 when a short complex has no rows at all. Example: J1 finishes 8APQ, then a crash or the time limit stops it before 7TSF writes a row."
- A job counts as finished only when its checks entry is at least as new as its newest row. A requeued try that dies partway stays unfinished, and its rows stay out of every rule. Test a first try and a requeued try, each at a passing and a failing value.
- An A/B verdict checks that each side ran its own configuration. Grep the configuration field of every raw output on both sides, such as `"diffusion_cache"`, and expect the file count per target on each side. Scoring alone does not catch a mix-up: two folders of one configuration give identical folds, which pass.
- A go/no-go check rejects a run that is not a record: one repeat where a spread is needed, another GPU UUID, a memory stop, or the wrong baseline. Test each case with a synthetic job folder.
- Read each array file in both C and Fortran memory order in tests.

## Commit every result script before a run
- Commit and push a script before a cluster runs it. Never copy a script to a cluster with scp. Run it from the clone at a named commit, and have the job print that commit.
- Accept the `git describe` commit form, `tag-count-gSHA`, and refuse a `-dirty` suffix. Test the tag form, a bare SHA, a dirty form and a mismatch.
- Scan a legacy cluster script for credentials before you commit it. If one is found, report its path and line, and do not commit the file.
- Collectors copy provenance, never compute it. A value the job did not record stays empty, and the note names the gap.

## Derived numbers
- Recompute every derived report cell with a print-only script from named inputs. Each cell prints OK, DIFF or NOT REPRODUCIBLE. Cite a number only when a data file holds it. A number that a job prints but no data file holds is provisional: name it as printed, not as a result, until the scorer writes its CSV. A job cut by its time limit can print scores that never reach the CSV.
- Report a max-abs error with the reference value and the row or token index where it occurs. Judge it by its relative size against the reference at that index, and name the index in the note. A record that keeps only the max value cannot show whether the error sits on a near-zero value.
- Compute from unrounded inputs. Name the source of every constant.
- A ratio pairs runs of one job and one card. The two runs may name different programs, such as ours and official AF3 under `measure_all.sh --with-reference`. Print the program and settings of each run from the data rows before the note states the ratio.
- Ratios against different yardsticks do not chain. Before a cross-ratio enters a note, recompute it from per-case rows that share one yardstick. Print the case set and the mean of each side, and drop the cross-ratio when the two sets differ.
- A setting that a sentence states beside a number comes from that number's data row, not from the Method's default.
- A correction measured at one length applies only at that length. A reader that reuses one run's correction for another length, such as the 1,024-token trace's inflation in a 4,096-token verdict, reports a verdict that no run measured. Each correction names its run and its length, and the reader refuses a length that differs. Read the verdict's `inflation_run` field before a note cites it.
- A figure script that draws a derived cell rechecks it, and exits non-zero on a mismatch. Test it with one stored cell edited in a scratch copy.
- When a fix marks one row kind as an upper bound, find every row that reads the same quantity, and mark each one. A reviewer found a trunk kernel-free row still labelled `pass` after its siblings were fixed.
- Rebuild a reader's output from the branch tip after its last fix. A rebuild made before a later reader fix holds the old verdicts, so the note must cite the newer rebuild.
- Sum float shares with `math.fsum`, so a rebuild writes the same bytes on Python 3.11, 3.12 and 3.13.
- Two outputs of one reader must never share a file name. A per-run JSON and a per-length JSON that both write `sm_idle_n2048.json` overwrite each other with no error, and the later write wins. Give each output its own name, or read the per-run numbers from the row CSV, and test the name clash before the collection.
- A reader's verdict constants belong to one card. A reader built with the H100's constants returns `unresolved` ("no run of record") on another card. Report such a result as raw shares only, with no verdict, until that card's constants are measured.
- Before a data file built from an audit copy is committed, count the empty cells of every column. An empty column names an input folder the reader opens and the copy lacks, such as `logs/`. Trace each empty column to its input, fix the copy, and rebuild before the commit. A hand-back that reports rows "done" with an empty column is not finished.
- Recount a plan's counts, such as near ties under a tolerance, from the data with the rule the reader applies. A plan that says 7 near ties can hold 8 under the same rule, and the interval that depends on the tie set moves with it.
- A row's `sources` and `job` cells name every run its value came from. A value read from a run of record, such as a floor, a bar or a trunk limit, names that record's job too, not only the profile runs behind the other cells.
- After a fix that changes only provenance cells, rerun the reader and `cmp` each value file against the old output. Only the named cells may differ, and every JSON must stay byte-identical.

- A reader that writes a note's data file runs the same code path as its printed verdict. Its stdout must equal the run's verdict file byte for byte, with and without the rows option. It refuses a sample file whose top-ranked rows differ from the summary CSV. Test each refusal on the old code first.

## Reading one run's record folder

- A run's records sit under its `--out` folder, in `r1/<record-name>/`. Each folder holds `status.json`, `record.json`, `phases_<kind>.json` and `peak_frames_<kind>.json`. Find the run by its name in the job line file, then read the `--out` path from that line.
- Take the headline peak from the `runner_status` block of `status.json`, such as `runner_status.allocated_peak_gib`. A phase file's `measured_peak_allocated_gib` can read `None` for a run that fit. Use the phase file for the split by phase, not for the headline peak.
- Read the timing and the bit check of a pair record from `record.json`, not from the job log. The log may carry no bit line at all. Warm forwards are `runner_status.timed_forwards[].seconds`, each with its `phase_seconds`, when the record keeps that list. A pair record may keep no `timed_forwards` key. Then the timed total is `runner_status.execute_s`, the phase split is `runner_status.phase_seconds`, and `runner_status.warmup` reads `True`. A median over an empty `timed_forwards` raises "no median for empty data", so list the record's `runner_status` keys before you pick a key. The cold forward is `runner_status.first_forward_s`. Phase memory is `runner_status.phase_allocated_gib` and `runner_status.phase_reserved_gib`. Bits are `outcome.bits_promise` (the claim the run makes) and `outcome.differing_arrays` (an empty list means identical). The record's top-level `values` list also holds the bit rows, for example `metric: same_bits` with `quantity: identical_arrays` (the count of compared arrays) and `quantity: max_abs_diff`. Search `values` by its `metric` field. A search of the key paths for `same_bits` misses them. A run can carry `bits_promise: False` and still report identical arrays, so read the claim and the result as two fields. Use `python3 -I` on the Mac, and copy each record folder first.
- Read the exact keys of a record by name in the reader's tuple. A broad keyword filter over flattened keys printed about 30 KB and was saved to a persisted file, so the read had to be redone.
- A run with a different padded run bucket has its own bit claim. Its record can read `bits_promise: False` with `bits_rule = run_bucket changed, and no rule promises the same bits`. Compare bits only between runs that share the bucket, and state the bucket difference beside any ratio that pairs them.
- A pair of arms in one job (for example an old and a new launch order, `o0` and `o1`) takes its median over that job's warm forwards only. Report each length's two medians and their ratio, and the bit result of each length, in one table.

## Superseded score logs

- When a scorer or a data rewrite replaces a score log, name the replaced logs in the collection's inputs and exclude them. Use only the logs the current scorer wrote, and say which log each rule-3 row came from.

## Chain-map pairing

- Release a US-align chain pair only when its residues differ in name and their sequence identity is below 0.9. Details: `references/chain-map.md`.
- Long inputs can fail the default residue match. When the scorer stops with "matched residues differ in name, so the residue numbers do not agree", rescore that pair with `--residue-match align`, with its own `--csv` file. The long-input accuracy gate scores these inputs that way. Keep the default-mode file as a failed record, and never read it as a score. The align mode can change which residues count. In one 1,900-residue pair it moved 134 residues and changed seed 1's lDDT from 0.754 to 0.681, with TM-score unchanged. Rescore that pair with the default map too, and report both lDDT values before a note cites one.
- When a question arises about a scorer's chain map, rescore the affected pairs with the other map. If no pair's outcome changes, keep the scorer and state the limit with the measured per-target numbers.
- Record that decision in the owner-decisions file with its number. A 10-seed verdict reports the alternate rescore beside its result, and reads unresolved if the two disagree.
