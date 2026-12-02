---
name: test-failure-triage
description: Use when a test fails in the full run, a GPU pass count, or a combined check script shows a nonzero rc for one suite.
---
# Triage a failing test and prove a new test guards its bug

Directive: a test that fails only in the full run has leaked state from another test. A test that passes on the bug it guards proves nothing. Never widen a bound, drop an assertion or pin a new value to make a run pass. Find the cause, then prove the guard with a mutant.

## Fails only in the full run
- Replay the failing order: run the file alone, then after each earlier test file. The order that fails names the leak.
- Read the recorded calls first. A patched `time.sleep` or a mock can hold calls the test never made.
- Patch the module under test's own name, not the global module. `monkeypatch.setattr(host.time, "sleep", ...)` patches `time` for every caller, and `subprocess` `Popen._wait` also calls `time.sleep` while a git child exits. Fix: `monkeypatch.setattr(host, "time", SimpleNamespace(sleep=slept.append))`, so only the module's own sleeps are recorded.
- Reproduce a suspected cause before you accept or report it. Blaming machine load or a flaky order is a guess until a probe triggers the same extra calls on demand, for example a slowed child process run in a loop.
- Fix the source: scope the patch to the test's own thread, or join worker threads in a fixture that runs after each test.
- Details: `references/full-run-leaks.md`.

## GPU peak-bytes bounds
- Measure each call from a clean allocator state, and name the allocator the test runs under.
- A solo pass on another card does not clear the bound. Rerun the full order on the card of record.
- Details: `references/gpu-peak-bytes.md`.

## Non-destructive pytest commands
- Omit `--basetemp` from reproduce commands unless isolation requires it. Pytest clears an existing basetemp directory before use.
- If a runner needs an explicit basetemp, allocate a unique, fresh, run-owned directory. Never use a fixed shared temporary path or point pytest at evidence or another run's files.
- Review documented test commands for this deletion risk as well as functional correctness. Do not run an unsafe old command or delete its directory to fix the documentation.

## Combined check runs hide failing suites
- A wrapper that runs several suites can exit 0 while one suite prints `rc=1`. Read each suite's own `rc=` and pass count line before you report anything. Never report the run as clean from the final exit code alone.
- Name every failing suite, its failed count and its hard-rule hits in the reply, for example `notes rc=1, 1 failed`, before you say the merge or the run is in.
- Triage the failing suite with the steps above before you rerun the wrapper.

## GPU test job pass rule
- Set the expected pass and skip counts from a whole-set reference job, never from a collect-only count.
- A skip passes only when its reason is on the allowlist. Passed plus allowed skips must equal the collected total.
- A job exit code of 0 does not show that no case skipped. Read the job's `pytest.log` for each skipped case, and name each one in the report.
- A single-test rerun selected with `-k` needs its own pass count. Require one `PASSED` line per expected case in `pytest.log`, and check that the `-k` expression selects only those cases. An allowlisted skip can make the job exit 0, so exit 0 alone does not prove the cases ran.
- Details: `references/gpu-test-pass-rule.md`.

## Numerical failure diagnostics
- Validate the diagnostic arithmetic separately from the computation under test. Finite BF16 values can overflow when subtracted in float32.
- Convert both operands to float64 before subtraction when reporting BF16 or float32 absolute error. Test opposite largest finite values, true NaN/inf, signed zero and bit mismatches independently.
- Keep true non-finite inputs distinct from overflow in the error calculation. Serialize NaN/inf explicitly rather than emitting non-standard JSON numbers.
- A repaired CPU diagnostic does not establish the original GPU failure's cause. Preserve the original assertions and launch arguments, and keep GPU/compiler verification open.

## Checkout-independent shell tests
- When a frozen source export fails but a developer checkout passes, trace environment and interpreter selection before changing production code.
- Dry-run and refusal tests must not depend on an installed checkout-local virtual environment. Use a fixture-owned checkout with byte-identical script inputs and an inert executable at the expected default interpreter path.
- Add a sentinel that fails if the stand-in executes. Preserve default-path assertions and refusal cases, and scope fixture patches to these tests.
- Validate in a fresh export without a virtual environment. Do not repair the test by adding a real environment or symlink to the reviewed source tree, globally overriding its interpreter, or weakening assertions.

## Test IDs after a merge
- A test ID present in one parent and absent from the merged tree can be a renumbered case, not a lost test. Inserted parametrize cases renumber position-numbered IDs such as `args3-env4`.
- Normalize the position numbers on both ID lists, then compare them. Check that each missing ID's test function still exists in the merged file.
- Report a test as lost only when its function is gone or a case has no renumbered twin. Save the comparison as a record file.

## Proving a new guard
- Break the guarded code on purpose in a scratch copy, run the test on each mutant, and report how many mutants survive.
- Pick inputs that expose each mutant: sizes with a remainder, a non-default value for each branch, a partial tail band.
- Details: `references/mutant-patterns.md`.
