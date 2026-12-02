# Allocator trace for a reserved-only peak difference

## Screen and recorder

- When arrays and allocated peaks match but the reserved peak differs, do not change code. Record the CUDA memory requests of both commits and compare them.
- A CPU trace of the operations is a cheap screen only. It cannot see when a copy stream returns a buffer.
- Likely cause to test: a buffer freed on a copy stream returns to the pool only when its copy ends. If it returns after the next request, the reserved peak rises while the allocated peak stays equal.
- Record with `torch.cuda.memory._record_memory_history(stacks="python")` around each fold, one snapshot per fold, at the length that shows the difference.
- Start the recorder only after CUDA starts. A recorder that starts before CUDA can make the driver skip the expandable-segments setting. Read the allocator setting in each traced log.
- Before the first traced fold, check that the trace reports a small tensor and a large tensor at their exact sizes, and shows the segment map. A trace that misreads sizes proves nothing.
- The trace logs allocation and free requests only. A change that adds or removes a copy-stream mark or an event wait changes no request. Search the diff for `record_stream` and event waits on the traced path, and name each hit as outside the trace's reach.
- Compare blocks by allocation order and stream, never by address. Report "requests identical" or the first request that differs, with its stack.
- If a request differs, restore that line and add a CUDA test. If all requests are identical, keep outputs, positions and allocated peaks exact. Accept the reserved-only difference only with the trace attached, and record both reserved peaks.
- Name the card in every trace line. A trace on one card does not cover a run on another card.

## Repeats and spread

- Measure the spread of the traced reserved peak across the repeats of one commit first. A gap between commits smaller than that spread is unresolved.
- Compare requests, not event positions. Event order can differ between repeats of one commit while every request matches.
- A reserved-peak difference that appears only with the recorder on, while the same commit repeats its peak exactly without it, is an observer effect. Write "cause not proven" and quote both the traced and untraced repeats.
- Reserved peaks can sit in one of two states across repeats of one commit. Tally every repeat of both commits by state before a verdict. A match on one fold proves nothing. Repeat the matched length on both commits and tally the matches.
- Test whether an inherited layout decides the peak. Find the earlier phase that left cached blocks, such as a CUDA graph's private pool. Swap the starting layouts of the two runs. If the outcome swaps with the layout, no code line is the cause.
- Read the reserved peak at the stage's start mark. A reserved reading taken later can include the allocator's own pages. Do not name a co-tenant job as the outside memory unless a segment map shows it.
- Replay the allocator on both recorded traces before you name a mechanism. A replay that matches every address and both reserved peaks shows the mechanism, not which code change built the layout.
- The trace proves only that no logged request changed. Before you write a cause, list the requests it cannot see.
- Traced runs are diagnostic only. Keep their peaks out of the SAME or DIFF verdict. Label the row DIAGNOSTIC. A DIAGNOSTIC row can exit 0 while its arrays differ, so read its arrays and position columns too.
- Use the comparer of `ab-bit-identity-across-commits` for the arrays.
