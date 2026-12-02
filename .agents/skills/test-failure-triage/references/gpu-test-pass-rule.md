# GPU test job pass rule

A GPU test job gates a merge only with a pass rule written before submit.

- Set the expected `passed` and `skipped` counts from a whole-set job that ran on the same selection. Name that reference job in the rule.
- A collect-only count shows the tests that could run. It does not show the skips that a card or size limit causes.
- When a rule and a log disagree, the rule is wrong until a reference job shows otherwise. Fix the rule before the merge.
- A skip passes only when its reason is an accepted skip, as the gpu-run-placement-and-acceptance skill lists them. Check that `passed + allowed skips` equals the collected total.
- A merge report without a reason check says "skips unchecked" beside its pass count. It does not call the gate clean.
- For a newer commit, derive the job line from the last verified line. Change only the commit and the checkout. Check each new test's skip reason against the accepted skips.
- A failed test still fails the job. List each failing case with `grep -E '^FAILED '` on the log. Check that the count equals the pytest summary's `failed` total. Report the summary's counts, then group the names by test before you name a cause.
- A dtype case that fails on the cluster and passes on the Mac may test code that computes in one dtype. Read the module's compute dtype before you change a tolerance.
- A job that waits on a test job takes `--dependency=afterok:<test job>` and `--kill-on-invalid-dep=yes` on the same line. Without the flag, a failed test leaves the child PENDING.
- A bundle that runs a test stage before its timing stages stops at the first failing test. List every test in that stage. Set a deciding count only with the owner's decision.
- A claim that a named test ran needs its own `PASSED` line in the log: `grep -a -c -E '<test name>.*PASSED' <log>`. A count of 0 means not verified.
- A CUDA test that has only skipped on the Mac has never run its CUDA checks. Run it alone on one card before any bundle that waits on it.
