"""The models, one package each. ``af3`` is the port of official AlphaFold 3.

A model package may import the shared layers ``src.kernels``, ``src.ops`` and
``src.runtime``. No shared layer imports a model, and no model imports another model
(``tests/core/test_layering.py``). ``registry`` maps each model name to its package,
``protocol`` names what each model's ``entry.py`` holds, and ``checkpoint`` holds the checkpoint store
that the PyTorch ports share. This package exports no names.
"""
