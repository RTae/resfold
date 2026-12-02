---
name: gpu-card-precision-support
description: Use when asked which GPU card supports FP8, INT8 or FP4.
---
# Answer GPU precision-support questions from a source you have read

Directive: before you say which card runs FP8, INT8, INT4 or FP4, name the source you read for that card and that format: a rate probe on the card, a run on it, or the vendor specification. Mark any claim without such a source as unverified.

- Native FP8 is on H100 and Blackwell cards, and not on A100. Say "not verified" for an INT8 or INT4 claim on a card until you read a source for that card. The H100 rate probe below covers INT8 on that card only.
- Blackwell cards (RTX 5090, RTX PRO 6000) have native FP4. Plain E2M1 FP4 has no working path in local probes.
- The owner chose the RTX PRO 6000 as the one card for mixed-precision work (owner note of 2026-11-04). Name it as the card for the next precision step. The H100 stays the card of record for time and length runs.
- A format that a card supports is not a format gain. A card with native support still needs a measured run before a speed claim.
- Before you recommend an 8-bit product path on a card, quote that card's rate probe: operations per SM per clock for each product. Only a probe on that card counts.
- H100 rate probe (cuBLAS, 8,192 cubed, 2026-11-11): BF16 3,525 per SM per clock at 1,035 MHz; INT8 3,528 at 1,365 MHz (1.00 times BF16 per clock); FP8 E4M3 6,080 at 945 MHz (1.72 times). INT8 gains on this card only through the clock that the 350 W cap allows, so an INT8 cycle gain is unproven. Read the ratio per clock before you call an 8-bit product a cycle gain.
- The same H100 probe marked Triton's FP8 and FP16 `tl.dot` rows `not_runnable: emulated`, and it gave Triton BF16 at 3,612 (q.k shape) and 2,588 (p.v shape) per SM per clock. Only cuBLAS gave the FP8 and INT8 rates. A Triton FP8 path needs its own runnable probe before any rate is quoted for it. A probe's refusal is a claim about the toolchain as well as the card. Before a refusal is written as a hardware limit, grep the installed CuTe DSL for its 8-bit product and dtype names, and cite each with file:line. On the H100 the rate probe's FP8 and FP16 refusal was false: those products are native Hopper tensor-core instructions.
- Give the counter-evidence beside any INT8 gain claim. On the H100, our own kernel read 0.34 and 0.50 times ClaudeKit's bytes yet took 2.07 and 2.10 times its cycles. Fewer bytes did not buy speed there.
- Say that an INT8 or FP8 bias needs no special matrix hardware only with a `file:line` of the kernel that reads it.
- When the owner asks which card a result used, name the card that computed the numbers first. If the format ran as a CPU emulation, say no card computed in that format, whatever the card supports.
