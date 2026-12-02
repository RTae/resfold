---
name: triton-cache-ptx-form-diagnosis
description: Use when a Triton kernel fails on one shape or form.
---

# Read the old run's Triton cache before a new GPU rerun

Directive: when a kernel test fails on one form and passes on another, copy the failed run's Triton cache into an empty scratch folder and compare its compiled programs by form before you spend GPU time. Never write into the failed run folder. Its cache is the only copy of the failed programs.

- Find the cache under the run folder, then check its size with `du -sh` before you copy it.
- Copy it with `scp -q -r` into the scratch folder. Search the copy, never the original.
- Run `python3 -I scripts/sort_triton_cache.py <scratch>/triton`. It groups each rows-kernel program by pointer form, warp count, row count and length divisibility, and it counts the bias products that fuse into one fused multiply-add.
- A group that differs from the passing group in its fused-product count is the first lead. Name it as a desk finding until a GPU run confirms it.
- Record the cache's path and the script output in the diagnosis note. Do not state a cause from the text alone.
- Before a repeat run that must use the default compiler behavior, unset `TRITON_DEFAULT_FP_FUSION` and `TRITON_STORE_BINARY_ONLY` in the job's environment. The first turns fused-multiply-add contraction off for the whole process, so a repeat that sets it does not test the default.
- Give every repeat its own run folder. The failed run's folder holds the only copy of its compiled programs, so a repeat never writes into it.
- When the PTX text of the two forms holds the same arithmetic, the difference lies in `ptxas` or in the binaries. Then disassemble the compiled binaries of both forms on a GPU host. The Mac cannot do this, so keep the question as an open read-back item until that run.

Details and the first-check order: `references/cache-check-order.md`.
