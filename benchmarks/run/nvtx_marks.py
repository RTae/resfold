"""Add AF3 denoiser, graph-replay, Pairformer-block and track NVTX ranges.

Wrappers patch the callers' module globals and restore them without adding synchronization.
Track ranges open only inside a Pairformer block; template and MSA calls stay outside.
Each graph numbers its own denoiser calls and replays.
"""

from __future__ import annotations

import contextlib
import functools
import importlib

DIFFUSION, GPU = "src.models.af3.diffusion", "src.stacks.gpu"
BLOCK = "sf::block:pairformer"
# (function of src.stacks.gpu, range, whether its act must be 2-D): the tracks of a block
TRACKS = (("pair_updates", "sf::track:pair", False), ("_single_pair_logits", "sf::track:single_logits", False),
          ("single_attention", "sf::track:single_attention", False),
          ("transition", "sf::track:single_transition", True))
MARKED = "_sf_nvtx_marked"   # a wrapper keeps the function that it wraps here


@contextlib.contextmanager
def _range(nvtx, name):
    nvtx.range_push(name)
    try:
        yield
    finally:
        nvtx.range_pop()


def _graphed(fn, nvtx):
    @functools.wraps(fn)
    def graphed(denoising_step, *args, **kwargs):
        calls, replays = [0], [0]

        def step(*a, **k):
            calls[0] += 1
            with _range(nvtx, f"sf::denoiser_call:{calls[0]}"):
                return denoising_step(*a, **k)

        replay = fn(step, *args, **kwargs)

        def marked_replay(*a, **k):
            replays[0] += 1
            with _range(nvtx, f"sf::denoiser_replay:{replays[0]}"):
                return replay(*a, **k)
        return marked_replay
    setattr(graphed, MARKED, fn)
    return graphed


def _block(fn, nvtx, state):
    @functools.wraps(fn)
    def block(*args, **kwargs):
        single = args[3] if len(args) > 3 else kwargs.get("single_act")
        if single is None:   # a pair-only layer
            return fn(*args, **kwargs)
        state["blocks"] += 1
        try:
            with _range(nvtx, BLOCK):
                return fn(*args, **kwargs)
        finally:
            state["blocks"] -= 1
    setattr(block, MARKED, fn)
    return block


def _track(fn, name, two_d, nvtx, state):
    @functools.wraps(fn)
    def track(*args, **kwargs):
        act = args[1] if len(args) > 1 else None
        if not state["blocks"] or state["track"] or (two_d and getattr(act, "ndim", None) != 2):
            return fn(*args, **kwargs)
        state["track"] = True
        try:
            with _range(nvtx, name):
                return fn(*args, **kwargs)
        finally:
            state["track"] = False
    setattr(track, MARKED, fn)
    return track


def install(nvtx=None):
    """Wrap each function of the module docstring's table, and return the function that restores them. ``nvtx`` has
    ``range_push`` and ``range_pop``: ``torch.cuda.nvtx`` by default."""
    if nvtx is None:
        import torch

        nvtx = torch.cuda.nvtx
    state = {"blocks": 0, "track": False}
    diffusion, gpu = importlib.import_module(DIFFUSION), importlib.import_module(GPU)
    wraps = [(diffusion, "graphed_denoiser", lambda fn: _graphed(fn, nvtx)),
             (gpu, "_pairformer_iteration", lambda fn: _block(fn, nvtx, state))]
    wraps += [(gpu, function, functools.partial(_track, name=name, two_d=two_d, nvtx=nvtx, state=state))
              for function, name, two_d in TRACKS]
    saved = []
    for module, function, wrap in wraps:
        fn = getattr(module, function)
        if hasattr(fn, MARKED):
            raise RuntimeError(f"{module.__name__}.{function} is marked already")
        saved.append((module, function, fn))
        setattr(module, function, wrap(fn))

    def restore():
        for module, function, fn in reversed(saved):
            setattr(module, function, fn)
    return restore


@contextlib.contextmanager
def marks(nvtx=None):
    """The ranges of :func:`install` inside the block, then the functions as they were."""
    restore = install(nvtx)
    try:
        yield
    finally:
        restore()
