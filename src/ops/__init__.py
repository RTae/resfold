"""Banded operations shared by every model, built on ``src.kernels``.

    bands       run a row-wise function one band of rows at a time
    weights     the typed weights of the operations, which a model's ``bind.py`` fills
    triangle    triangle multiplication and triangle attention on the pair grid, in bands
    transition  the fused transition, added in place
    attention   per-head pair logits, a fixed-tile pair bias, the single track's pair-biased attention, a
                flash attention core that can run in bands of query rows
    msa         the outer product mean in bands of rows, and the MSA attention
    constants   every number of these modules, named once with its meaning and its source

A module here imports only ``src.kernels`` and ``src.ops``, never a model package
(``tests/core/test_layering.py``). This package exports no names. Import the submodules directly.
"""
