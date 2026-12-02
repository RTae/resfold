# Run acceptance checks

## Busy rule and power state

- The busy rule counts only P0 samples. Some cards compute at P2, so the rule rejects every run on them.
- Before you accept a timing run from a non-record card, read its power-state samples, not only the busy count.
- Decide a P2 rule for that card before collecting, and record it once in the gate note's Answers. Apply it to that card only, keyed on the collector's card option. Every other card keeps the P0-only rule. Do not relax it silently.
- Grep every caller of the busy check before you extend the P2 rule. A collector that keeps the P0-only default rejects every row of its card.
- Add a test that fails before the fix. A run of the non-record card whose busy samples are all P2 is accepted. The same samples on the record card are rejected. A P0 run on the record card is still accepted.
- When the rule rejects every row of a run that is otherwise complete, repair the collector and recollect from the copied monitor data, read-only. Do not rerun the jobs. Only the accepted and reason columns may change.
- Report which rows pass and which fail in a dry run before the real collection.
- When every row fails with "no busy sample", do not call the card idle. Read the monitor's samples for the card's bus against each forward's window, and check the sample interval against the forward length.
- When every busy sample sits at the power cap (throttle reason 0x4), a ratio between two arms can reflect the card's power state, not the code. Compare the median SM clock of each arm in the same job before you read the ratio.
- When a run's throughput is a fraction of a spec-sheet peak, read the median SM clock of that run and give the peak at that clock beside the spec peak. A card that held 1.1 to 1.4 GHz reads the fraction about 30 percent higher than against its boost-clock peak.

## PCIe link

- Read the link line of each timed job, such as `link: 25 samples, 0 busy, generation 1 to 4, width x16 to x16; expected generation 4 x16`.
- A busy sample below the expected generation or width fails the run. The line names the expected value.

## Foreign memory on the card

- Compute the gap: card total minus our reserved peak minus non-PyTorch memory. A gap of many GiB, absent at the start or the end of the run, marks a foreign holder. Name the holder when Slurm can show it. Otherwise record it as unknown.
- A held-outside reading near the sampler's noise, such as 0.1 GiB at the failing length, names no co-tenant. Record that out-of-memory as our own limit.
- Allocated peaks and the verdict stay valid when only the reserved peak is affected and no allocation failed. Say so, and block only the citations of reserved peaks for that run.
- The isolation check reads our own jobs only. It cannot prove a card is free. Sample the memory of other programs on the card during both runs of every timed pair.
- If Slurm accounting is off, `sacct` cannot name the holder. Mark the holder unknown, with the window and the gap. Do not log into a compute node to look.
- Drop rule for timed pairs: when either run of a pair shows memory held by another process, drop both runs of that pair. Name each dropped pair in the note. Set the threshold near the reading noise, not at 1 GiB, because a small co-tenant can still slow a run.
- A drop rule is unverified until its memory sampler has written a nonzero sample on that card. Before the first timed pair, run one probe on the target card and read the sample count and the foreign-PID field of its record. Zero samples means every pair would drop, so keep the timed job held until a probe shows samples.
- An empty foreign-PID list does not clear the card. Set the drop line from the idle-card baseline that the probe shows, not from an estimate of another program's footprint.
- When the holder cannot be named and the owner will not ask the administrator, run the timed pair on the card of record under the drop rule. Allow one rerun of a dropped pair only inside the approved GPU-hours. Send each dropped pair to the owner as a decision when no rerun fits.
- If the owner has not decided, offer three options with one suggestion: ask the administrator for the holder, rerun and drop dropped pairs, or drop the time test.
- A length search is less exposed. A foreign holder can make a length fail that would fit. Read the failure message before you mark that length as a failure.

## Out-of-memory classification

- An out-of-memory message does not always mean the GPU is full. A failed host page-lock, such as `cudaHostRegister`, also reads "out of memory". Classify it as a host-memory failure, so it never bounds a GPU length bracket.

## Pass line and decision rule

- A job that exits 0 and prints `verdict: pass` has passed its launch check only. A decision rule that uses the job's numbers needs its own reader.
- Run the committed reader on the profile pages, and report its output as the rule's verdict.
- Before you report a verdict, name the reader and the command that computed it. Write "launch checks pass, rule verdict pending reader" when the reader has not run.
- A per-build or per-run verdict that a later decision reads must land in a file under the job's output folder. A line printed only to stdout is lost when the job ends.

## Bit check for a memory-lifetime fix

- Write the acceptance rule before the job runs. Arrays and atom positions must match bit for bit. Only the peak of the phase that the fix touches may fall. Each setup states the largest fall it expects.
- No peak may rise. A fall of 0 passes, because at a short length the peak can sit in a phase that the fix does not touch.
- Pick setups so that every changed branch runs in at least one setup. Name each setup and the branch it covers.
- Cost the check in H100-hours before the launch. Get the owner's yes if it passes the approved hours.

## GPU test job skips

- Find the skips with the job's test line once. Read each skip reason.
- Accept a skip only when its reason names a limit that the job cannot meet, such as a card architecture or a test that runs in another environment. Treat any other skip as a failure, even when the code is correct.
- Name the other environment in the report. Example: the CuTe DSL kernel test runs in `triattn_job.sh cudatests`, which sets its own environment.
- Do not accept a skip that hides a missing weight, a missing card or a failed import of the project.
- A passing job does not cover tests that run only in the separate environment. Name them in the report.
- A skip whose reason names a GPU architecture, such as `needs an sm_90a GPU`, is a card skip. Submit that job on a card of that architecture. A pass on another card, such as an RTX 5090 (sm_120), covers nothing. Name the card the job got.
