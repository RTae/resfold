"""The numeric conventions of one model's trunk blocks (``TrunkConventions``).

Each field is the value of one keyword of a shared operation. The operation refuses a value that it does not
implement, so a new model never inherits another model's convention silently.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["TrunkConventions"]


@dataclass(frozen=True)
class TrunkConventions:
    """The keywords that the trunk stacks pass to the shared operations, one model's values.

    ``*_fast_variance`` selects the LayerNorm variance of one operation: the fast ``mean(x^2) - mean(x)^2``, or
    the two-pass ``mean((x - mean)^2)``. ``key_mask_swapped``, ``bias_from_untransposed`` and
    ``triangle_mask_mode`` are those of ``ops.triangle.triangle_attention``. ``single_attention_mask_mode`` is that
    of ``ops.attention.pair_bias_attention``, ``outer_product_mean_normalization`` that of
    ``ops.msa.outer_product_mean``, and ``msa_mask_mode`` that of ``ops.msa.msa_attention``, which then reads the
    token pair mask for ``"pair_additive"``.

    ``msa_transition_masked`` multiplies the MSA transition's update by the MSA mask (``ops.transition``'s
    ``update_mask``). Every other transition adds its whole update. ``skip_last_msa_update`` makes the last block
    of an MSA stack run its outer product mean and its pair updates only, without the MSA attention and the MSA
    transition.

    ``msa_block_order`` names the order of an MSA block before its pair updates: ``"opm_first"``, AF3's and
    OpenFold3's, runs the outer product mean, then the MSA attention and the MSA transition. ``"opm_after_msa"``,
    Boltz-2's, runs the MSA attention and the MSA transition, then the outer product mean on the updated MSA
    (``trunkv2.py:744-756`` at v2.2.1).
    """

    triangle_multiplication_fast_variance: bool
    triangle_attention_fast_variance: bool
    key_mask_swapped: bool
    bias_from_untransposed: bool
    triangle_mask_mode: str
    transition_fast_variance: bool
    single_logits_fast_variance: bool
    single_attention_fast_variance: bool
    single_attention_mask_mode: str
    outer_product_mean_fast_variance: bool
    outer_product_mean_normalization: str
    msa_attention_fast_variance: bool
    msa_mask_mode: str
    msa_transition_masked: bool
    skip_last_msa_update: bool
    msa_block_order: str

    def triangle_attention(self) -> dict:
        """The keywords of ``ops.triangle.triangle_attention`` and of the pair stream's triangle attention."""
        return dict(fast_variance=self.triangle_attention_fast_variance, key_mask_swapped=self.key_mask_swapped,
                    bias_from_untransposed=self.bias_from_untransposed, mask_mode=self.triangle_mask_mode)

    def msa_pair_mask(self, pair_mask):
        """The ``pair_mask`` argument of ``ops.msa.msa_attention``: the token pair mask, or ``None``."""
        return pair_mask if self.msa_mask_mode == "pair_additive" else None
