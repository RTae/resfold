---
name: test-edit-keeps-check-strength
description: Use when a test edit narrows which files or cases it checks.
---
# Keep a test's strength when its scope changes

Directive: when an edit narrows the list, file set or parametrized cases that a test reads, keep the old check on the items it covered. Then prove the narrowed test still fails on a planted case before you report it.

- Name each item the new list drops, and say which check now misses it.
- Point the check at the full list the note or script defines, so the test stays as strict as before.
- Add one made-up entry to the list the test reads and run the test. It must fail. Remove the entry and rerun. Report both counts.
- When a change adds several checks, plant one fault per check, one at a time. Each new check must fail on its own fault. Restore the file and confirm it by hash.
- For executable mutation evidence, run each unchanged contract against a clean baseline first, then against its single-fault scratch mutant. Require failure at the intended assertion, not an import, setup or syntax error. Scope text mutations to the intended function and require a unique match. Keep original assertions unchanged and record baseline results, mutant results, import provenance and source hashes.
- Name the remaining gap in the reply, if the narrowed check still misses one item.

## Scratch isolation must include subprocess cleanup
- Before running job-script tests locally, trace subprocess writes and EXIT traps as well as pytest fixtures. A fresh `--basetemp` does not contain a script that assigns its own absolute temporary directory.
- Check the resolved cleanup target before execution. A predictable directory under shared `/tmp` is not proven fresh or owned by this test.
- Keep an unsafe full-file test NOT_RUN until a reviewed scratch-isolated approach contains both creation and cleanup. Do not replace it silently with selected passing cases or weaken its assertions.
- Report the selected checks and the unrun full-file check separately. CPU test success does not establish a real GPU profile.
- Allocate one exclusive child under an existing, physically resolved absolute parent. Clear inherited temporary-path overrides. A dry run must exit before allocation. Keep the parent's ownership and cleanup separate from the child's.
- In fake-profiler fixtures, verify physical containment before every dispatch, including query, version, imports and profiling. Reject symlinks outside the parent, symlinks to the parent and nested-prefix lookalikes. Keep a sibling sentinel and verify it survives teardown.
- Prove isolation without weakening the contract: compare original test IDs, bodies and decorators, hash each copied wrapper, and change only assertions made obsolete by the new child path. Run unchanged-wrapper dry controls and single-fault escape probes separately from the complete-file replay.
- Preserve existing query-status and cleanup policy during an isolation-only repair. Deliberately retained early-failure output is not successful cleanup, and CPU fake-profiler checks do not validate production filesystem or real profiler behavior.
