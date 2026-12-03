"""The execution policy of a fused path: how it runs, not what it computes.

:class:`FastPolicy` sets the backend, the dtype, the row bands and the triangle-multiplication
contraction. A model's numerics, for example its LayerNorm variance, are not part of it. The model
passes them to each operation itself.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

import torch

from src.kernels.constants import TRITON_DIVISIBILITY
from src.runtime.constants import DEFAULT_BAND_ROWS

__all__ = ["FastPolicy"]


@dataclass(frozen=True)
class FastPolicy:
    """``band_rows`` bands triangle attention. ``trimul_band_rows`` bands triangle multiplication, and
    ``None`` there runs it as one band. ``trimul_contraction`` runs its contraction on the fixed-tile
    ``"triton"`` kernel (the default) or on ``"cublas"``. With ``"triton"``, bands of a multiple of 16 rows
    give the bits of one band when the token count is a multiple of 16 too.

    ``single_dtype`` runs a pairformer's single track in its own dtype, and ``None`` in ``dtype``. Boltz-2 runs a
    float32 single track beside a BF16 pair, and builds its pair logits from the pair upcast to float32
    (``pairformer.py:105-111`` at v2.2.1). ``transition_band_rows`` runs each transition in bands of that many
    rows of its first axis (``ops.transition``), as OpenDDE's 384 channels need, and ``None`` in one call."""

    backend: Literal["torch", "triton", "cute"] = "triton"
    dtype: torch.dtype = torch.bfloat16
    band_rows: int = DEFAULT_BAND_ROWS
    trimul_band_rows: int | None = None
    trimul_contraction: Literal["cublas", "triton"] = "triton"
    single_dtype: torch.dtype | None = None
    transition_band_rows: int | None = None
    triangle_attention_cute: str | dict | None = None
    stream_pair_logits: bool = False
    trimul_tile_a_budget_gib: float | None = None

    def __post_init__(self):
        if self.backend not in ("torch", "triton", "cute"):
            raise ValueError("backend must be 'torch', 'triton', or 'cute'")
        if self.triangle_attention_cute is not None and not isinstance(
            self.triangle_attention_cute, (str, dict)
        ):
            raise ValueError("triangle_attention_cute must be a preset name, config dict, or None")
        if isinstance(self.triangle_attention_cute, str) and not self.triangle_attention_cute.strip():
            raise ValueError("triangle_attention_cute string must be non-empty")
        if self.trimul_tile_a_budget_gib is not None and self.trimul_tile_a_budget_gib <= 0.0:
            raise ValueError("trimul_tile_a_budget_gib must be positive")
        if self.dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("dtype must be float32 or bfloat16")
        if self.single_dtype is not None and self.single_dtype not in (torch.float32, torch.bfloat16):
            raise ValueError("single_dtype must be None, float32 or bfloat16")
        if self.band_rows < 1 or any(rows is not None and rows < 1
                                     for rows in (self.trimul_band_rows, self.transition_band_rows)):
            raise ValueError("band sizes must be positive")
        if self.trimul_contraction not in ("cublas", "triton"):
            raise ValueError("trimul_contraction must be 'cublas' or 'triton'")
        if (self.backend in ("triton", "cute") and self.trimul_contraction == "triton" and self.trimul_band_rows is not None
                and self.trimul_band_rows % TRITON_DIVISIBILITY):
            raise ValueError(f"with the Triton/CuTe contraction, trimul_band_rows must be a multiple of "
                             f"{TRITON_DIVISIBILITY}")

    @property
    def single_track_dtype(self) -> torch.dtype:
        """The dtype of a pairformer's single track: ``single_dtype``, or ``dtype`` when it is ``None``."""
        return self.dtype if self.single_dtype is None else self.single_dtype
