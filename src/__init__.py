"""Inference for the official AlphaFold 3 model in PyTorch, with fused Triton kernels.

The package has five layers. A module imports only its own layer and the layers above it here, and no
shared layer imports a model (``tests/core/test_layering.py``):

    kernels   the Triton kernels, their PyTorch references and the reference primitives
    ops       the banded operations that every model shares, with typed weights
    runtime   the execution policy, and the memory lifetime helpers
    stacks    the trunk blocks that AF3-family models share, with typed block weights and conventions
    models    one package per model. ``models.af3`` is the port of official AlphaFold 3
"""

__version__ = "0.1.0"
__all__ = ["__version__"]
