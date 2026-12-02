---
name: localize-gpu-peak-by-stage-marks
description: Use when tracing GPU peak memory or a length ceiling.
---
# Localize GPU peak memory and length ceilings before claiming a fix

Directive: mark each stage with its allocated peak, find the stage that sets the peak, and tie a fix or a longer length to that stage before any note claims it.

## Localize the peak by stage

- Predict each stage's peak from its big tensors before the GPU run. Reset peak stats before each marked region.
- Fix only the binding stage, then re-mark. A stage that is not the binding peak saves nothing, even when its tensors shrink.
- Read each phase's own peak. A run-level summary can name the wrong phase.
- Read the binding phase from the run's own record before you accept a report's guess of the stage that fails. The record gives `failure_phase`, the allocated GiB of each finished phase and the pools at failure. A guess in a prior report is not a measurement. A 22,784-token probe failed in diffusion at 76.5 GiB allocated, after trunk finished at 73.1 GiB, where the report had guessed the triangle multiplication.
- Count memory outside PyTorch's counters at each mark. Details and worked examples: `references/stage-marks.md`.

## Read the binding phase before claiming a longer length

- A ceiling is set by the phase with the largest peak. An offload lengthens the ceiling only if it frees memory in that phase.
- Name the allocator of every bracket. A failure under one allocator does not cap a search under another.
- The measured brackets and the schedule rules for each offload mode: `references/offload-ceiling-table.md`.

## Length brackets

- Every ceiling row carries its options, its sample count and its allocator. A bracket is `[fit, fail)`. An open top `[fit, None)` is not a ceiling.
- Record for each failed length whether a time limit or an out-of-memory error stopped it. A time limit bounds no ceiling.
- Set a search's start length from the gate's own model form. A fixed part plus c·N² drops the linear atom-attention term, and in one check it gave 22,144 tokens where the gate's form gave 23,040 at 77.71 GiB. Fit a + b·N + c·N² through the measured stage peaks, and state the start with its basis before a probe is queued.
- Details and collector rules: `references/length-brackets.md`.

## Reserved peak differs but allocated peak matches

- Change no code first. Record the CUDA memory requests of both commits. Only a request that differs names a code cause.
- Write "cause not proven" until a replay shows the mechanism. Repeat each run first to measure the reserved spread.
- Details: `references/allocator-trace.md`.
