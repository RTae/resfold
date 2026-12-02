# Full-run-only failures: find the leaked state

A test that passes alone and fails in the full run reads state that another test or thread left behind. Find that state before you change any expected value.

- Record the failing order, the extra entries and the solo count in the status line.
- Example: the host-memory start check saw 15 small waits from another thread, beside the 2 expected waits.
- Rerun the test file alone, then after the tests that ran before it. The order that fails names the leaking test or thread.
- Scope the patch to calls from the test's own thread, or stop and join worker threads in a fixture that runs after each test.
- Never widen the expected list or drop an assertion. The expected list is the guard.
- Rerun the full suite on the exact tip. One passing run does not prove the leak is gone.
