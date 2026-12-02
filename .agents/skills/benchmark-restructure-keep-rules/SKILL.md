---
name: benchmark-restructure-keep-rules
description: Use when restructuring benchmark scripts, tests or notes, or when writing a new benchmark script or experiment runner.
---
# Benchmark restructure: keep correctness, re-measure speed, archive last

When the owner asks to simplify benchmarks, keep the correctness results and their scripts, re-measure only memory, time and length, and archive an old note only after new numbers replace it.

- Keep accuracy and correctness results (bit identity, parity with official AF3, task accuracy) and their scripts. Move the scripts to one clearly named folder that stays runnable.
- Re-measure memory, time and length with the new scripts. Restart unfinished runs in the new scripts, not in the old ones.
- Move an old memory, time or length note to the archive only after a new note holds its numbers. Git keeps every old script and note.
- Use few scripts: one script per question, with a `--program` option for each program. Every program writes one CSV schema with the fields that CLAUDE.md requires for every number: metric, counter, program, mode, samples, trunk passes, steps, input, GPU, allocator and flags.
- While our ideas are still open, make each script run one configuration per command: one program, one mode, one option on or off, one input or one length. Its output is memory, time and the same-bits check. The full benchmark is a loop over that command, and it runs last.
- Read run time and peak memory inside the process that runs the model, never from the shell. A shell wrapper (`time`, `nvidia-smi`) only calls the CLI. Process start-up, imports and compile fall into the shell's time, and `nvidia-smi` does not show the allocator's peak counters. The CLI runs one warm-up, then synchronizes the device before each timed repeat, and writes cold, compile and warm times apart, with the median and repeat count.
- Expose each benchmark as a subcommand of the project CLI (for example `streamfold run`, `streamfold search`). The `.sh` runner calls one CLI line per configuration and adds only the card guard. Official-program runners in their own environment write the same record format.
- Keep the core test groups short: parity with official AF3 and native Boltz-2, same bits across modes, kernels against the PyTorch reference, and the import rules. Run note checks as a separate command.
- Keep cluster setup and GPU checks (environment loading, card guard, node facts, queue and chain tools, input checksums) in one cluster-only folder. Benchmark scripts call that folder and never copy its logic. Keep the benchmark runners apart from the setup scripts, so a reader can tell which files run a benchmark and which prepare a cluster.
- Build the keep list from importers, not from the README alone. Grep the whole tree for every kept file's name, including the figure scripts and collectors. A README list of kept files missed one script that a figure script still imported, and the list needed a fix at the final review.
- Prefer a simple move to a rewrite. The owner asked for simple structure, not a complicated design.
- Present the plan first. Name each delete path and its copy, and wait for the owner to approve before any delete.
- When the owner asks for a structure example, show the new layout as a folder tree, one line per folder with its purpose and its test or case counts. Add two or three planned command lines beneath it, and label the whole block "planned shape" until the build lands and its flags are final.
