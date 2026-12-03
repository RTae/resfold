"""Execution policy, ResFold split-precision runtime, and memory lifetime, shared by every model.

    resfold              ResFoldConfig and the decoupled BandStream interface for split-precision runs
    residual_pair_stream two-stage GPU-base + pinned-host-residual BandStream for trunk pair state
    packed_logits        low-bit and 3D-pruned diffusion pair-logit storage, writer, and pipelined session
    policy               how a fused path runs: backend, dtype, row bands, and the triangle contraction
    memory               working copies of activations, and a pair grid moved to the host and back
    host_grid            a tensor in page-locked host memory with row, column, slab, and whole views
    pair_stream          pair operations on a BandStream grid in host memory
    cuda_graph           one denoiser call captured in a CUDA graph and replayed
    allocator            the CUDA memory allocator selected by environment variables, without torch
    constants            sizes, margins, and buffer counts named once with their source
    legacy               legacy StreamFold full-BF16 offload and recompute-mode planners (offload_list, residency, modes)

A module here imports only ``src.kernels``, ``src.ops`` and ``src.runtime``, never a
model package (``tests/core/test_layering.py``). This package exports no names. Import the submodules directly.
"""
