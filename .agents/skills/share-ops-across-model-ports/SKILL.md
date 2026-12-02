---
name: share-ops-across-model-ports
description: Use when sharing ops or offload code across model ports.
---

# Share common ops across the model ports in src/

When asked to improve `src/`, move code that two or more model ports repeat into the shared layer that owns it (`kernels/`, `ops/`, `runtime/` or `stacks/`). Keep the arithmetic and its order unchanged. Keep each `src/models/<name>/` folder to its config, weight binding, wiring and its own conventions.

- Compare the ports model by model before you plan: offload (whole-run offload, host grid, phases, prefetch, events), mode logic (store and recompute, resolver, flag parsing), band loops, padding and bucket helpers, head and stack wiring, weight readers, memory-model or auto-mode code. Cite `file:line` for every candidate.
- Add no layer and no interface that serves one caller. A convention that one model uses becomes a required keyword that raises `NotImplementedError` for other values.
- A change that reorders a reduction, changes a dtype or changes a kernel choice is not a refactor. Name it as a numerics change and keep it out of the refactor branch.
- Plan read-only first. Then build one logical change per commit, and keep the port tests green at each commit.
- The Mac skips every kernel and parity test. A `src/` refactor is proven only by GPU runs that compare outputs bit for bit on one card, so name those tests before the merge.
- Do not touch `src/cli.py` while another branch owns it.
- Keep the plan simple. When the owner asks to abstract as much as possible, list every shared op with the ports that repeat it, then cut only the ones with one caller. Breadth of the owner's wish does not license a layer that serves one caller.
- Read what the shared layer already holds before you list candidates. Often the ports already share the stacks, the pair stream and the host grid, and the work left is the duplicate code in each port.
- Do not merge two loops whose tensor lifetimes differ, even when the code looks alike. Moving a lifetime moves the peak memory, so that change is a memory change, not a refactor.
- Do not share one driver across a whole trunk pass when each model orders its steps differently. Keep the shared part to helpers that each port calls in its own order.
- Freeze the expected values as literals before a move. A port test that compares its function with the shared function that replaces it becomes circular after the move, and then passes any change. Write the literals from the old code at the base commit, and show that a mutant of the new translator fails the frozen test.
- Before you move a class or function, grep the tests and tools for its module path. A test that counts instances through the old path keeps that class where it is, so leave it there.
- Each re-export that a test or tool imports must still resolve after a move. Grep the old import path before you commit.
- The GPU proof list names every changed function that a listed GPU test reaches. Name any changed function that no listed test reaches before the merge.
- A checkpoint loader moves only when each port loads the same tensors under the same names, with the same tensor and element counts and the same draw order.
- A builder that needs a new public function in a shared port API does not add it on its own branch. The function lands as one commit on the integration branch, and the dependent branches take it with a plain merge, never a rebase. The hand-back lists the function as an addition to the interface spec.
- When a driver needs a port's `fold` keywords from one offload list, add a public mapping function per port and leave every `fold` signature unchanged. Test it over every legal list against the output of the old flags.
