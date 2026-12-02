"""Compare one fused 48-layer AF3 Pairformer pass with the reference port.

Report median synchronized time after warm-up and incremental allocated and reserved peaks.
See README.md for execution and checkpoint options.
"""

import argparse
import statistics

import torch

from src.models.af3 import load_official_params, random_official_params
from src.models.af3.fast_trunk import fast_pairformer_stack
from src.models.af3.trunk import pairformer_stack
from src.runtime.policy import FastPolicy


def run(fn, repeats):
    fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end) / 1e3)
    # Empty the cache first: a warm pool already holds the pass's blocks, so reserved would not grow.
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    base_alloc, base_res = torch.cuda.memory_allocated(), torch.cuda.memory_reserved()
    fn()
    torch.cuda.synchronize()
    peak_alloc = (torch.cuda.max_memory_allocated() - base_alloc) / 2**30
    peak_res = (torch.cuda.max_memory_reserved() - base_res) / 2**30
    return statistics.median(times), peak_alloc, peak_res


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, nargs="+", default=[512, 1024])
    parser.add_argument("--weights")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--skip-reference", action="store_true")
    args = parser.parse_args()
    params = load_official_params(args.weights) if args.weights else random_official_params(seed=0)
    params = params.to(device="cuda")
    print(f"gpu {torch.cuda.get_device_name()}  bf16  48-layer pairformer pass with single track")
    for n in args.n:
        g = torch.Generator(device="cuda").manual_seed(n)
        pair = torch.randn(n, n, 128, device="cuda", generator=g).to(torch.bfloat16)
        single = torch.randn(n, 384, device="cuda", generator=g).to(torch.bfloat16)
        seq_mask = torch.ones(n, device="cuda")
        pair_mask = torch.ones(n, n, device="cuda")
        fast = lambda: fast_pairformer_stack(params, pair, single, pair_mask, seq_mask,  # noqa: E731
                                             policy=FastPolicy(backend="triton", dtype=torch.bfloat16))
        sec, alloc, res = run(fast, args.repeats)
        print(f"N={n:5d}  fused      {sec:8.3f} s  peak +{alloc:7.2f} GiB allocated  +{res:7.2f} GiB reserved")
        if not args.skip_reference:
            try:
                ref = lambda: pairformer_stack(params, pair, single, pair_mask, seq_mask)  # noqa: E731
                sec, alloc, res = run(ref, args.repeats)
                print(f"N={n:5d}  reference  {sec:8.3f} s  peak +{alloc:7.2f} GiB allocated  +{res:7.2f} GiB reserved")
            except torch.OutOfMemoryError:
                print(f"N={n:5d}  reference  out of memory")
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
