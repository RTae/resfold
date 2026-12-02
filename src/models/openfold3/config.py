"""Dimensions and inference settings of OpenFold3 (Apache 2.0), and the two releases that the port can follow.

The widths of both releases are the same. Values follow the architecture block of ``benchmarks-models/openfold3/openfold3/projects/of3_all_atom/config/model_config.py:32-43,172-420``.
The modules take their widths from the stored weights, not from this config. The other fields record the native
values that the forward reads: the recycles, the MSA rows, the relative encoding and the sampler.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

__all__ = ["DEFAULT_RELEASE", "OpenFold3Config", "OpenFold3Release", "PREVIEW2", "PrecisionPolicy", "RELEASES", "V050"]


@dataclass(frozen=True)
class OpenFold3Release:
    """One release of the model: its checkpoint and the three places where 0.4.3 and v0.5.0 compute differently.

    ``ending_bias_from_untransposed``: the ending-node triangle attention takes its pair bias from the untransposed
    grid (v0.5.0) or from the transposed grid (0.4.3). ``shared_token_pair_norm``: the token diffusion transformer
    normalizes the pair once for all 24 blocks (v0.5.0) or once per block (0.4.3). ``confidence_single_mask``: the
    confidence pairformer masks the single track with the token mask (v0.5.0) or with the representative-atom mask
    (0.4.3). Checkpoint keys and shapes are in ``inventory``, next to this file.
    """

    name: str
    native_version: str
    checkpoint: str
    sha256: str
    inventory: str
    ending_bias_from_untransposed: bool
    shared_token_pair_norm: bool
    confidence_single_mask: Literal["token", "representative_atom"]


# v0.5.0 (c4771653) with the OpenBind checkpoint, its default (benchmarks-models/openfold3/openfold3/entry_points/parameters.py:38-54).
# The ending node builds its bias from the untransposed grid (benchmarks-models/openfold3/openfold3/core/model/latent/base_blocks.py:394-397,
# benchmarks-models/openfold3/openfold3/core/model/layers/triangular_attention.py:163-169); the token transformer shares one pair
# LayerNorm (benchmarks-models/openfold3/openfold3/core/model/layers/diffusion_transformer.py:246,303); the confidence single mask is the
# token mask (benchmarks-models/openfold3/openfold3/core/model/heads/head_modules.py:183,206).
V050 = OpenFold3Release(
    name="v0.5.0", native_version="0.5.0", checkpoint="of3-ob-2025-06-30-174k.pt",
    sha256="bd43301c011d5f87580d3e8b548658869433e4488399feb03035ba248f8e29e4", inventory="param_inventory.json",
    ending_bias_from_untransposed=True, shared_token_pair_norm=True, confidence_single_mask="token")
# 0.4.3 (0bb17be5) with the preview2 checkpoint, the model that BioIR OpenFold3 runs. In 0.4.3 the ending node
# transposes the grid and builds its bias from it (openfold3 0.4.3: openfold3/core/model/latent/base_blocks.py:387-408,
# openfold3/core/model/layers/triangular_attention.py:141); each token transformer block keeps its own pair LayerNorm
# (openfold3/core/model/layers/attention_pair_bias.py:107-108); the confidence single mask is the representative-atom
# mask (openfold3/core/model/heads/head_modules.py:182-184,205).
PREVIEW2 = OpenFold3Release(
    name="preview2", native_version="0.4.3", checkpoint="of3-p2-155k.pt",
    sha256="af09eac4f29cef856633af07558cb143226fe95ebbef2c20921769d4a5f4bee4",
    inventory="param_inventory_preview2.json", ending_bias_from_untransposed=False, shared_token_pair_norm=False,
    confidence_single_mask="representative_atom")
RELEASES = {release.name: release for release in (V050, PREVIEW2)}
# The port follows preview2 by default, the model of BioIR OpenFold3 (owner decision 118). v0.5.0 is a switch.
DEFAULT_RELEASE = PREVIEW2


@dataclass(frozen=True)
class OpenFold3Config:
    release: OpenFold3Release = DEFAULT_RELEASE
    # trunk widths
    c_s: int = 384
    c_z: int = 128
    c_m: int = 64
    c_t: int = 64
    c_s_input: int = 449  # 384 atom encoder + 32 restype + 32 profile + 1 deletion mean (input_embedders.py:142-150)
    max_relative_idx: int = 32
    max_relative_chain: int = 2
    # stacks
    pairformer_blocks: int = 48
    msa_blocks: int = 4
    template_blocks: int = 2
    confidence_pairformer_blocks: int = 4
    # atom attention
    c_atom: int = 128
    c_atom_pair: int = 16
    atom_heads: int = 4
    atom_blocks: int = 3
    n_query: int = 32
    n_key: int = 128
    # diffusion
    c_token_diffusion: int = 768
    diffusion_blocks: int = 24
    diffusion_heads: int = 16
    c_fourier: int = 256
    sigma_data: float = 16.0
    s_max: float = 160.0
    s_min: float = 4e-4
    p: float = 7.0
    gamma_0: float = 0.8
    gamma_min: float = 1.0
    noise_scale: float = 1.003
    step_scale: float = 1.5
    # inference defaults: 3 recycles run 4 trunk passes (model.py:226), 1024 MSA rows (model_config.py:259-261)
    num_recycles: int = 3
    num_msa: int = 1024
    num_samples: int = 5
    diffusion_steps: int = 200


@dataclass(frozen=True)
class PrecisionPolicy:
    """Where the forward computes. ``native`` is float32 with TF32 products, as native inference runs
    (``benchmarks-models/openfold3/openfold3/entry_points/validator.py:127``, ``import_utils.py:23-33``). ``fp32`` is float32 with TF32 off,
    the parity path. ``bf16`` runs the trunk stacks in BF16 on the fused kernels."""

    mode: Literal["native", "fp32", "bf16"] = "fp32"

    @property
    def trunk_dtype(self):
        import torch

        return torch.bfloat16 if self.mode == "bf16" else torch.float32

    @property
    def allow_tf32(self) -> bool:
        return self.mode == "native"
