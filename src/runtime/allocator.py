"""The CUDA memory allocator of a process, read from its environment without importing torch.

PyTorch reads its allocator setting from the first of :data:`VARIABLES` that is set, even when the value
is empty, and ignores the others. The header ``torch/include/c10/core/AllocatorConfig.h:157-160`` calls
``PYTORCH_ALLOC_CONF`` the primary variable, but torch 2.14.0 (CPU build, measured 2026-09-28) does not
parse it when ``PYTORCH_CUDA_ALLOC_CONF`` or ``PYTORCH_HIP_ALLOC_CONF`` is set. The setting is a
comma-separated list of ``key:value`` pairs. Two keys choose the allocator, which this module names:

    expandable_segments  ``expandable_segments:True``: the caching allocator grows a segment in place
    default              no ``expandable_segments:True``: PyTorch's default caching allocator
    cudaMallocAsync      ``backend:cudaMallocAsync``: CUDA's own allocator

``benchmarks/run/official_model.py`` and ``benchmarks/run/fold_target.py`` set :data:`SCRIPT_DEFAULT` before torch
loads when no variable of :data:`VARIABLES` is set. Each memory table of ``--mode auto`` holds one
allocator (``src/models/af3/modes.py``). The scripts import this module before torch, so neither it
nor ``src/__init__.py`` and ``src/runtime/__init__.py`` import torch.

"""

from __future__ import annotations

import os
import re
from collections.abc import Mapping

__all__ = [
    "ALLOCATORS", "CUDA_MALLOC_ASYNC", "EXPANDABLE_SEGMENTS", "PYTORCH_DEFAULT", "SCRIPT_DEFAULT", "SETTINGS",
    "VARIABLES", "allocator_in_effect", "allocator_name", "parse_allocator", "selecting", "setting",
]

# The variables that PyTorch reads, in the order that it reads them.
VARIABLES = ("PYTORCH_CUDA_ALLOC_CONF", "PYTORCH_HIP_ALLOC_CONF", "PYTORCH_ALLOC_CONF")
EXPANDABLE_SEGMENTS = "expandable_segments"
PYTORCH_DEFAULT = "default"
CUDA_MALLOC_ASYNC = "cudaMallocAsync"
ALLOCATORS = (EXPANDABLE_SEGMENTS, PYTORCH_DEFAULT, CUDA_MALLOC_ASYNC)
# The PYTORCH_CUDA_ALLOC_CONF value that selects each allocator.
SETTINGS = {EXPANDABLE_SEGMENTS: "expandable_segments:True", PYTORCH_DEFAULT: "expandable_segments:False",
            CUDA_MALLOC_ASYNC: "backend:cudaMallocAsync"}
# What official_model.py and fold_target.py set when no variable is set.
SCRIPT_DEFAULT = SETTINGS[EXPANDABLE_SEGMENTS]
_NAMES = {EXPANDABLE_SEGMENTS: "expandable segments", PYTORCH_DEFAULT: "PyTorch's default allocator",
          CUDA_MALLOC_ASYNC: "cudaMallocAsync"}


def setting(environ: Mapping[str, str] | None = None) -> tuple[str | None, str | None]:
    """The variable that PyTorch reads and its value, or ``(None, None)`` when no variable is set."""
    environ = os.environ if environ is None else environ
    for name in VARIABLES:
        if name in environ:
            return name, environ[name]
    return None, None


def parse_allocator(value: str | None) -> str:
    """The allocator that a setting selects, one of :data:`ALLOCATORS`. None or ``""`` selects the default.

    A list value in brackets, such as ``roundup_power2_divisions:[256:4,>:1]``, cannot hide a key. PyTorch
    accepts only ``True`` and ``False`` for ``expandable_segments``, so another value raises ``ValueError``.
    """
    options = {}
    for item in re.sub(r"\[[^\]]*\]", "", value or "").split(","):
        key, colon, option = item.partition(":")
        if colon:
            options[key.strip()] = option.strip()          # a later key wins, as in PyTorch
    if options.get("backend") == CUDA_MALLOC_ASYNC:
        return CUDA_MALLOC_ASYNC
    expandable = options.get("expandable_segments", "False")
    if expandable not in ("True", "False"):
        raise ValueError(f"expandable_segments must be True or False, not {expandable!r}")
    return EXPANDABLE_SEGMENTS if expandable == "True" else PYTORCH_DEFAULT


def allocator_in_effect(environ: Mapping[str, str] | None = None) -> str:
    """The allocator that PyTorch runs in a process with this environment (``os.environ`` by default)."""
    name, value = setting(environ)
    try:
        return parse_allocator(value)
    except ValueError as exc:
        raise ValueError(f"{name}={value}: {exc}") from None


def selecting(allocator: str) -> str:
    """The environment setting that selects ``allocator``: ``PYTORCH_CUDA_ALLOC_CONF=expandable_segments:False``."""
    return f"{VARIABLES[0]}={SETTINGS[allocator]}"


def allocator_name(allocator: str) -> str:
    """The allocator in words: "expandable segments" or "PyTorch's default allocator"."""
    return _NAMES.get(allocator, allocator)
