# Mutant patterns for new tests

Break the guarded code on purpose in a scratch copy, run the test file on each mutant, and confirm each mutant fails. Keep mutants out of the repository.

- Pick mutants of the bug class: a wrong rounding size, a free counted too early, a skipped branch, or an off-by-one bound.
- Choose inputs that expose the mutant. A rounding bug hides when every size is a multiple of the granule. Use a remainder, such as `8*MIB+100`.
- A GPU bit-identity test can miss a shape mutant, because two shapes can give the same bits. Add a CPU test with a stand-in function whose values encode the shape.
- A branch is guarded only when one fixture takes it. Give each branch a fixture with a non-default value, then mutate the branch.
- A checker that compares a list must count the items it compared. When the count is zero, print "not checked", never "pass".
- A test that guards a name-to-value map must mutate a value, not only a key. A key-presence check passes on both.
- A probe that looks up a name needs a source-only test that resolves each name in its module. A missing import otherwise fails only in a queued job.
- A reuse probe must run every configuration the real path takes, and wrap every function that path calls.
- A mark that compares a build with itself can never fail. Make the reference a fixed, separate listing, and add a bad case that must fail.
- A stand-in fixture can pass every check that a real record fails. Replay the job's own recorded output as a mutant.
- A test that calls a script's stage in-process misses a missing import path. Run the script as a subprocess from an empty folder with `PYTHONPATH` cleared.
- A test of a verdict needs inputs where each wrong reading flips the verdict. Include a case whose share lies between the two readings.
- A test that asserts a source string or a pinned log string guards no behavior. Assert the output and the row fields instead.
- A test of an error message asserts the outcome and one fragment that names the cause, not the whole sentence.
- A pair or ordering map needs an uneven fixture, such as `'A>A B> C> >D'`. A symmetric fixture passes a swapped direction.
- A test that checks a drawn element must replace that element's call with a no-op and confirm the test fails.
- A fixture that copies recorded rows with frozen values can keep a wrong divisor alive. Scale the copied rows.
- A banded loop test must cover the partial tail band. Assert each band's row count and call count.
- A reader that maps failing test names to a configuration must match whole names. A name that prefixes another must never match it.
- A test that formats a number with a fixed width needs an input at the real width.
- A guard that must run before the first row needs a test that moves its call. Place the check after the row's call and confirm the test fails.
- Report a surviving mutant that changes a pinned constant as by design, when the project forbids pinning constants.
