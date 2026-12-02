# Offload ceilings: measured brackets and schedules

## Rules

- The ceiling is set by the phase with the largest peak. An offload variant lengthens the ceiling only when it frees memory in that phase.
- Before a single-phase fix claims a longer length, convert the failure's bytes per pair to a named trunk pass. If shared trunk code binds at the same pass, fixing one phase gains about one step. Measure the trunk too.
- A known fail measured under one allocator does not cap a search under another. A default-allocator failure at length N says nothing about expandable segments at N. Remove that `--known-fail` cap from an expandable search, or run one decision probe at N first.
- Before you say an offload mode gives a longer length, list each bracket with and without the offload at the same samples, trunk passes, steps, allocator and GPU. Name the failure stage of each bracket.
- The whole-run offload moves only the pair grid (`N x N x c`). A diffusion cache built from the pair grid can still bind the peak. Store mode gains little. Recompute mode gains more.
- Name an offload after the trunk as a schedule, not as a mode. Store mode's peak is the cache build in diffusion, so an offload after the trunk buys store mode no length and only costs time. Show every schedule's ceiling and time in one table.
- When the owner expects one offload mode to be the longest, check the expectation against the brackets. Report a tie in plain words.
- Answer "does this always give a longer length?" with the bracket table first, with every GPU and sample count and the failure stage. Then state the limit of the evidence. A tie on the synthetic input does not cover real inputs with templates or deep alignments.
- Compare run time only between warm runs of one job on one card. State the ratio in words, with its sample count.
- When a note calls a mode's cause a hypothesis, read the records first. Each probe names its `peak_phase`, `stage` and `first_error_line`. Tabulate the top fit and the first failure of each arm from those fields.

## Measured brackets

Source: the tier-1 ceiling probes. Settings: synthetic input, 3 trunk passes, 20 diffusion steps, H100 PCIe, expandable segments.

| mode | samples | no offload | whole-run offload | failure stage |
|---|---|---|---|---|
| store | 1 | [5632, 5760) | [6528, 6656) | diffusion |
| store | 5 | [5632, 5760) | [6016, 6144) | diffusion |
| recompute | 1 | [8320, 8448) | [11392, 11520) | diffusion |
| recompute | 5 | [8064, 8192) | [9984, 10112) | diffusion |

Store mode with the offload only after the trunk gives the same brackets as the whole-run offload at 1 and 5 samples.

## Measured time

Warm, same job and card, 5 samples, 11 passes, 200 steps:

- H100 PCIe, 5376 tokens: whole-run offload 2031.5 s, after-trunk variant 1877.3 s (1.08 times).
- RTX 4090, 2688 tokens: whole-run offload 488.7 s, after-trunk variant 361.3 s (1.35 times).
