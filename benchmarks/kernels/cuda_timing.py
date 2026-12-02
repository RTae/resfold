"""CUDA-event timing shared by the benchmark scripts."""

import statistics

import torch


def median_ms(fn, repeats, warmup=1):
    """The median milliseconds of ``repeats`` synchronized calls of ``fn``, after ``warmup`` untimed calls."""
    for _ in range(warmup):
        fn()
    torch.cuda.synchronize()
    times = []
    for _ in range(repeats):
        start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        start.record()
        fn()
        end.record()
        torch.cuda.synchronize()
        times.append(start.elapsed_time(end))
    return statistics.median(times)
