"""One denoiser call captured in a CUDA graph and replayed for every step and sample.

Any denoiser ``(positions, noise_level) -> output`` qualifies when every call has the same shapes: the
replay then runs the same kernels without launching each one from Python.
"""

from __future__ import annotations

from collections.abc import Callable

import torch

__all__ = ["graphed_denoiser"]


def graphed_denoiser(denoising_step: Callable, shape, device, *, release_cache: bool = True) -> Callable:
    """``denoising_step`` on positions of ``shape``, captured once in a CUDA graph with static buffers."""
    if device.type != "cuda":
        raise RuntimeError("cuda_graph needs CUDA tensors")
    static_positions = torch.zeros(shape, device=device)
    static_level = torch.ones((), device=device)
    if release_cache:
        # Free blocks of the default stream cannot serve the side stream below, so hand them back.
        torch.cuda.empty_cache()
    # Warm up on a side stream first: Triton compiles its kernels and cuBLAS makes its handles.
    side = torch.cuda.Stream(device)
    side.wait_stream(torch.cuda.current_stream(device))
    with torch.cuda.stream(side):
        for _ in range(2):
            denoising_step(static_positions, static_level)
    torch.cuda.current_stream(device).wait_stream(side)
    graph = torch.cuda.CUDAGraph()
    with torch.cuda.graph(graph):
        static_out = denoising_step(static_positions, static_level)

    def replay(positions_noisy, noise_level):
        static_positions.copy_(positions_noisy)
        static_level.copy_(noise_level)
        graph.replay()
        return static_out.clone()

    return replay
