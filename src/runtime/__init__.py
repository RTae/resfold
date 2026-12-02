"""Execution policy and memory lifetime, shared by every model.

    policy      how a fused path runs: backend, dtype, row bands and the triangle contraction
    memory      working copies of activations, and a pair grid moved to the host and back
    host_grid   a tensor in page-locked host memory with two views: a pair grid with its row and column band
                copies to the GPU, and a stack of square slices read in groups
    pair_stream the pair operations on a grid in host memory, one round trip or chained round trips each
    cuda_graph  one denoiser call captured in a CUDA graph and replayed
    residency   where each large tensor lives in each phase, the chained builders and the copy plan
    offload_list the --offload list of tensors in host memory: its checks, run IDs and reader names, without
                torch
    modes       the ladder of store and recompute rungs, and the free device and host memory that pick one
    allocator   the CUDA memory allocator that the environment selects, read without importing torch
    constants   the sizes, margins and buffer counts of these modules, each named once with its source

A module here imports only ``src.kernels``, ``src.ops`` and ``src.runtime``, never a
model package (``tests/core/test_layering.py``). This package exports no names. Import the submodules directly.
"""
