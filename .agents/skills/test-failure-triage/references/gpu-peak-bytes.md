# GPU peak-bytes bounds: measure from a clean state

A test that bounds `torch.cuda.max_memory_allocated` measures its own call from a clean allocator state.

- Before each measured call: `gc.collect()`, `torch.cuda.synchronize()`, `torch.cuda.empty_cache()`, then `torch.cuda.reset_peak_memory_stats()`. Take `base = torch.cuda.memory_allocated()` after the reset. The peak is `max_memory_allocated() - base`.
- Build every input tensor before the measured loop. A tensor kept from an earlier loop pass can raise a later peak.
- Name the allocator, `PYTORCH_CUDA_ALLOC_CONF`. Expandable segments and the default allocator reuse cached blocks differently.
- The default allocator hands a cached large block whole when it would leave 1 MiB or less free. The peak then counts the whole block.
- Check the over-count before you touch the bound. Sum the live tensors, each rounded to 512 bytes. A control that matches the sum, with the default path over by a few hundred kilobytes, points to this cause.
- Keep the bound's arithmetic in a comment in the test, such as the mask's bytes over the control.
- After the fix, add a mutant that allocates one extra n-by-n buffer on the default path. The test must fail on it.
- Record three numbers for each check: the fixed control's peak, the default path's peak and the bound.
- A failure in the full run is a GPU-test failure. Judge its rerun with `references/gpu-test-pass-rule.md`.
- Example: one case failed by 196,079 bytes in the full run on the card of record, and it passed alone on another GPU.
