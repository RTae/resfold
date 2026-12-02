"""Dimensions and inference settings of Boltz-2 at Boltz v2.2.1 (cb04aec).

The widths and depths are the release checkpoint's ``hyper_parameters``. The inference settings are
the ones that ``boltz predict`` passes: ``PairformerArgsV2`` and ``MSAModuleArgs``
(``benchmarks-models/boltz2/src/boltz/main.py:79-105``), ``Boltz2DiffusionParams`` with ``step_scale`` 1.5
(``main.py:128-144,1229-1244``) and the CLI defaults of ``--recycling_steps``, ``--sampling_steps`` and
``--diffusion_samples`` (``main.py:852-869``). The modules take their widths from the stored weights.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Boltz2Config:
    # widths
    token_s: int = 384
    token_z: int = 128
    atom_s: int = 128
    atom_z: int = 16
    msa_s: int = 64
    template_dim: int = 64
    atom_feature_dim: int = 388
    # stacks
    pairformer_blocks: int = 64
    pairformer_heads: int = 16
    msa_blocks: int = 4
    msa_pairwise_heads: int = 8
    template_blocks: int = 2
    confidence_pairformer_blocks: int = 8
    token_transformer_depth: int = 24
    token_transformer_heads: int = 16
    atom_encoder_depth: int = 3
    atom_decoder_depth: int = 3
    atom_heads: int = 4
    atoms_per_window_queries: int = 32
    atoms_per_window_keys: int = 128
    # inputs
    num_subsampled_msa: int = 1024
    num_bins: int = 64
    num_dist_bins: int = 64
    min_dist: float = 2.0
    max_dist: float = 22.0
    # diffusion (Boltz2DiffusionParams with the CLI's step_scale)
    sigma_min: float = 0.0001
    sigma_max: float = 160.0
    sigma_data: float = 16.0
    rho: float = 7.0
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    # CLI defaults; native runs recycling_steps + 1 trunk passes
    recycling_steps: int = 3
    sampling_steps: int = 200
    diffusion_samples: int = 1
