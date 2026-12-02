---
name: readme-plain-structure
description: Use when editing README.md or a run-script README.
---
# Keep a README to its plain structure, with no measured numbers

Write a README in this order, and stop there: intro (what the project is, with the design and results links, then the repository layout, documentation and references), `## Install`, `## How to run` (`### Preprocess data`, then `### Run`), `## Benchmark`, and `## Test` as the last section. Nothing comes after `## Test`.

- Under `## How to run`, `### Preprocess data` comes before `### Run`, because a fold needs its alignments first. Preprocess names the steps that make a real input ready, and Run folds it.
- `## Benchmark` covers only the benchmark steps. Move prediction steps out of it.

- Two or three sentences say what the project is. Link the design note and the results index. Do not repeat results.
- Give one command per step, with one short line on what it does. Do not add a second way to do the same step.
- Check every command and flag against the script's `--help` or argparse before you write it.
- When a README is split or moved, diff the old file against the new one before you commit. Every rule the old file held must survive in the new file or in a linked note, because a split can drop rules silently.
- Each count or ID in a README must match its data file or the code that encodes it. Name the file and the column or line the number comes from, and name any exception the code encodes for one input.
- Check every relative link. The file must exist on the branch you edit.
- Use plain words and short sentences. Drop internal labels, such as tier names, from reader text.
- Target about 120 to 180 lines. If a section grows past its job, move the detail to the folder that owns it and link it.
- If the draft runs past the target, trim it before you call it done, and report the final line count, not "about the target".
- Check each README command against the CLAUDE.md rules as well as the script. Where a rule forbids a command that an install step runs (for example `build_data` in the official AF3 environment), reword the step or state its reason in the README, and name the conflict to the owner in the reply.
- A run or benchmark README names the real inputs, never placeholders. Copy the complex IDs, the AF3 token counts and the crop source from the design table or the `--help` of the prepare script, and say where the fold inputs and alignments come from.
- Write the steps of a benchmark README as numbered lines, one command each, using the real IDs. Each line says what the step produces. A reader must not need the design note to run step 1.
- A root README links the benchmark folder's README for detail. It keeps its own "run the benchmark" section short but complete: the full prepare command with every real input, not a one-complex example.
- Before a README is final, reread it as a newcomer would. Any step that needs a file the reader cannot see is missing a line.
- Before you report a README done, grep it for `<`, `...` and `e.g.`. Each hit is a placeholder to replace with the real input, or a stated reason it stays. Read the count back.
- Do not add a separate install script copy for each model. Write how to install a model in a README in that model's benchmark folder (for example `benchmarks/programs/<name>/README.md`), and point to its existing `install.sh`, `download.sh` or `env.sh`, which the README explains and does not duplicate.
