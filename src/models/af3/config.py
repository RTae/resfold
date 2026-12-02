"""Dimensions and settings of official AlphaFold 3 at revision c0f97ed.

Values follow ``alphafold3/model/network/evoformer.py:46-74``, ``model/model_config.py:34-44``,
``model/model.py:233-239`` and ``network/diffusion_head.py:119-127``. The modules take their widths
from the stored weights, not from this config. :class:`.model.Model` reads only ``seq_channel``,
``pair_channel``, ``num_msa``, ``max_relative_idx``, ``max_relative_chain``, ``num_recycles``,
``num_samples`` and ``diffusion_steps``. The other fields record the official values.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal


@dataclass(frozen=True)
class OfficialAF3Config:
    # trunk widths
    seq_channel: int = 384
    pair_channel: int = 128
    msa_channel: int = 64
    num_msa: int = 1024
    max_relative_idx: int = 32
    max_relative_chain: int = 2
    target_feat_channel: int = 447  # 31 aatype + 31 profile + 1 deletion mean + 384 atom conditioning
    relative_encoding_channel: int = 139
    # stacks
    pairformer_layers: int = 48
    msa_stack_layers: int = 4
    template_stack_layers: int = 2
    confidence_pairformer_layers: int = 4
    # atom-level conditioning
    per_atom_channels: int = 128
    per_atom_pair_channels: int = 16
    per_token_channels: int = 384
    atom_transformer_blocks: int = 3
    atom_transformer_heads: int = 4
    atom_queries_per_subset: int = 32
    atom_keys_per_subset: int = 128
    atoms_per_token: int = 24
    # diffusion
    diffusion_token_channel: int = 768
    diffusion_transformer_blocks: int = 24
    diffusion_super_block_size: int = 4
    diffusion_heads: int = 16
    noise_embedding_channel: int = 256
    sigma_data: float = 16.0
    # inference defaults of the official runner
    num_recycles: int = 10
    num_samples: int = 5
    diffusion_steps: int = 200
    # memory chunking of the official model (model_config.py:36-40)
    pair_attention_chunk_size: tuple[tuple[int | None, int], ...] = ((1536, 128), (None, 32))
    pair_transition_shard_spec: tuple[tuple[int | None, int | None], ...] = ((2048, None), (None, 1024))


@dataclass(frozen=True)
class PrecisionPolicy:
    """Where each part of the forward computes.

    ``official`` matches ``GlobalConfig.bfloat16='all'``: the trunk and confidence pairformer run in
    BF16 with float32 LayerNorm statistics and float32 accumulation. Diffusion, atom attention and
    the output heads run in float32. ``fp32`` runs everything in float32 and is the verification path.
    """

    mode: Literal["official", "fp32"] = "fp32"

    @property
    def trunk_dtype(self):
        import torch

        return torch.bfloat16 if self.mode == "official" else torch.float32


def shard_size(num_tokens: int, spec) -> int | None:
    """``get_shard_size`` of ``alphafold3/model/network/modules.py:36-47``."""
    size = spec[0][-1]
    for upper, shard in spec:
        size = shard
        if upper is None or num_tokens <= upper:
            break
    return size
