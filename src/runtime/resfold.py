"""Core CPU-GPU split-precision configuration and band-stream contract for ResFold.

Defines:
  - :class:`BandStream`: model-independent interface for streaming ``[N, N, C]`` pair grids
    band-by-band through a compute device without tying split-precision execution to legacy
    full-BF16 offload planners.
  - :class:`ResFoldConfig`: typed configuration combining Layer 1 trunk residual-pair compression
    (:class:`~src.runtime.residual_pair_stream.ResidualPairStream`) and Layer 3 packed/3D-pruned
    diffusion caches (:class:`~src.runtime.packed_logits.PackedLogitSession`).
"""

from __future__ import annotations

import math
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import torch

from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.runtime.constants import DEFAULT_BAND_ROWS
from src.runtime.packed_logits import (
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
    PACKED_LOGIT_FORMATS,
)
from src.runtime.policy import FastPolicy

__all__ = ["BandStream", "RESFOLD_BACKENDS", "ResFoldConfig"]

RESFOLD_BACKENDS = ("torch", "triton", "cute")


class BandStream:
    """Shared contract for streaming an ``[N, N, C]`` pair grid in row or column bands."""

    device: torch.device
    band_rows: int
    prefetch_depth: int
    slabs: Any = None

    @property
    def n(self) -> int:
        raise NotImplementedError

    @property
    def channels(self) -> int:
        raise NotImplementedError

    @property
    def dtype(self) -> torch.dtype:
        raise NotImplementedError

    def bands(
        self,
        axis: str = "rows",
        band_rows: int | None = None,
        *,
        load: bool = True,
        write_back: bool = True,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        raise NotImplementedError

    def read(self, band_rows: int | None = None):
        """Iterate every band of rows for reading only."""
        return self.bands("rows", band_rows, write_back=False)

    def update(self, axis: str = "rows", band_rows: int | None = None):
        """Iterate every band of ``axis``, loaded, updated in place, and stored."""
        return self.bands(axis, band_rows)

    def write(self, band_rows: int | None = None):
        """Iterate every band of rows without loading: body overwrites the band and pass stores it."""
        return self.bands("rows", band_rows, load=False)

    def whole(self) -> torch.Tensor:
        """Gather the whole ``[N, N, C]`` grid into a fresh tensor on ``self.device``."""
        out = torch.empty((self.n, self.n, self.channels), dtype=self.dtype, device=self.device)
        for start, stop, band in self.read():
            out[start:stop].copy_(band)
        return out

    def write_whole(self, values: torch.Tensor) -> None:
        """Write a whole ``[N, N, C]`` tensor on ``self.device`` into the stream band by band."""
        for start, stop, band in self.write():
            band.copy_(values[start:stop])


def _check_positive_int(value: int, name: str) -> None:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")


@dataclass(frozen=True)
class ResFoldConfig:
    """Split-precision ResFold inference settings across trunk pair compression and packed diffusion."""

    residual_pair_format: str = "mxfp8_i4lo"
    packed_cache: str = "u2max-3d-tiered"
    read_only_hi_bypass: bool | None = None
    r_cut: float = DEFAULT_CONTACT_RADIUS
    sigma_cut: float = DEFAULT_SIGMA_CUT
    res_keep_frac: float | None = None
    tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC
    tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC
    band_rows: int = DEFAULT_BAND_ROWS
    trimul_band_rows: int = 256
    backend: str = "triton"

    def __post_init__(self) -> None:
        if self.residual_pair_format not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(
                f"residual_pair_format must be one of {tuple(RESIDUAL_PAIR_FORMATS)}, "
                f"got {self.residual_pair_format!r}"
            )
        if self.packed_cache not in PACKED_LOGIT_FORMATS:
            raise ValueError(
                f"packed_cache must be one of {PACKED_LOGIT_FORMATS}, got {self.packed_cache!r}"
            )
        if self.backend not in RESFOLD_BACKENDS:
            raise ValueError(f"backend must be one of {RESFOLD_BACKENDS}, got {self.backend!r}")
        _check_positive_int(self.band_rows, "band_rows")
        _check_positive_int(self.trimul_band_rows, "trimul_band_rows")
        if not math.isfinite(self.r_cut) or self.r_cut <= 0.0:
            raise ValueError(f"r_cut must be finite and positive, got {self.r_cut!r}")
        if not math.isfinite(self.sigma_cut) or self.sigma_cut < 0.0:
            raise ValueError(f"sigma_cut must be finite and >= 0, got {self.sigma_cut!r}")
        if self.res_keep_frac is not None and not (0.0 < float(self.res_keep_frac) <= 1.0):
            raise ValueError(f"res_keep_frac must lie in (0, 1], got {self.res_keep_frac!r}")
        if not (0.0 <= float(self.tier_int4_frac) <= 1.0):
            raise ValueError(f"tier_int4_frac must lie in [0, 1], got {self.tier_int4_frac!r}")
        if not (0.0 <= float(self.tier_u2_3d_frac) <= 1.0):
            raise ValueError(f"tier_u2_3d_frac must lie in [0, 1], got {self.tier_u2_3d_frac!r}")
        if float(self.tier_int4_frac) + float(self.tier_u2_3d_frac) > 1.0 + 1e-9:
            raise ValueError(
                f"tier_int4_frac + tier_u2_3d_frac must be <= 1.0, got "
                f"{self.tier_int4_frac} + {self.tier_u2_3d_frac}"
            )

    def fast_policy(self, *, dtype: torch.dtype = torch.bfloat16) -> FastPolicy:
        """Build the trunk/head :class:`FastPolicy` matching this configuration."""
        if self.backend == "cute":
            raise NotImplementedError(
                "CUTLASS CuTe backend for full-model ResFold execution is not yet implemented; "
                "use backend='triton' on CUDA or 'torch' on CPU"
            )
        return FastPolicy(
            backend=self.backend,
            dtype=dtype,
            band_rows=self.band_rows,
            trimul_band_rows=self.trimul_band_rows,
        )
