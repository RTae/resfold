"""The trunk stacks that every AF3-family model shares: the block orders, on the GPU or with the pair in host memory.

``gpu`` runs the pairformer and MSA blocks on a pair grid on the GPU, and ``host`` on a pair grid in host memory
(``runtime/pair_stream.py``). A model binds its checkpoint to the typed block weights of ``weights`` and names its
numeric conventions in a :class:`~src.stacks.conventions.TrunkConventions`. The stacks then call the shared
operations of ``src.ops`` and ``src.runtime`` with those values. This layer imports ``kernels``, ``ops`` and
``runtime`` only, never a model.
"""
