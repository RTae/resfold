"""Fused inference kernels, shared by every model in ``src.models``.

Each submodule runs its operations with a PyTorch reference or a Triton path:

    flash_attention          attention with a pair bias and a key mask
    fused_linear             LayerNorm then projection, and gate then projection then residual
    fused_transition         LayerNorm, gated linear unit and output projection
    projection               a float32 projection on one fixed tile, so bands of rows keep its bits
    triangle_multiplication  triangle multiplication, outgoing and incoming

``primitives`` holds the reference operations with Haiku's semantics that the PyTorch paths compose.
``constants`` names every number of these modules once, with its meaning and its source.
A submodule imports its Triton launcher (``_*_triton.py``) only when a caller asks for the Triton
backend. ``_triton_common`` holds the helpers that they share, and it imports no Triton. No module here
imports another StreamFold package (``tests/core/test_layering.py``). This package exports no names. Import
the submodules directly.
"""
