---
name: long-test-suite-exit-code
description: Use when a long test suite runs or its exit code is lost.
---
# Write a long suite's exit code into its own log

Directive: put the exit code into the suite's output file in the same command, so a stopped shell cannot lose it. Report a suite result only with its `rc=` line, or as "exit code not read".

- Start the suite in the background with output to a file: `<python> -m pytest <args> > <out>.txt 2>&1; echo "rc=$?" >> <out>.txt`.
- After it ends, read `tail -n 3 <out>.txt`. Report the summary line, the `rc=` line and the wall time.
- If the `rc=` line is missing, write "exit code not read" beside the summary. Name the rerun that settles it.
- Use the main checkout's interpreter for a worktree without a `.venv`, as the git-commit-and-landing skill describes.
