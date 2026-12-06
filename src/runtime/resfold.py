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
from typing import Any, Literal

import torch

from src.kernels._cute_common import check_cute_device as _check_cute_device
from src.kernels.residual_pair import RESIDUAL_PAIR_FORMATS
from src.kernels.triattn_cute import CHAMPION_PRESET
from src.runtime.constants import DEFAULT_BAND_ROWS, GIB
from src.runtime.packed_logits import (
    DEFAULT_CONTACT_RADIUS,
    DEFAULT_SIGMA_CUT,
    DEFAULT_TIER_INT4_FRAC,
    DEFAULT_TIER_U2_3D_FRAC,
    PACKED_LOGIT_FORMATS,
)
from src.runtime.policy import FastPolicy

__all__ = [
    "BandStream",
    "PACKED_BASE_PLACEMENTS",
    "PAIR_HI_PLACEMENTS",
    "RESFOLD_BACKENDS",
    "ResFoldConfig",
    "ResFoldMemoryPlan",
    "TRIMUL_TILE_MODES",
]

RESFOLD_BACKENDS = ("torch", "triton", "cute")
PAIR_HI_PLACEMENTS = ("auto", "gpu", "host")
PACKED_BASE_PLACEMENTS = ("auto", "gpu", "host")
TRIMUL_TILE_MODES = ("auto", "off", "on")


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

    def copy_stream(self, kind: Literal["load", "store"]) -> Any:
        """Return the asynchronous copy stream for ``'load'`` or ``'store'`` transfers."""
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
class ResFoldMemoryPlan:
    """Resolved memory-tier placement and streaming policy for one sequence length and device."""

    pair_hi_on_host: bool
    packed_bases_on_host: bool
    trimul_tiles: bool
    trimul_tile_a_budget_gib: float | None
    stream_pair_logits: bool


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
    pair_hi_placement: str = "auto"
    packed_bases: str = "auto"
    trimul_tiles: str = "auto"
    trimul_tile_a_budget_gib: float | None = 12.0
    stream_pair_logits: bool | None = None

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
        if self.pair_hi_placement not in PAIR_HI_PLACEMENTS:
            raise ValueError(
                f"pair_hi_placement must be one of {PAIR_HI_PLACEMENTS}, got {self.pair_hi_placement!r}"
            )
        if self.packed_bases not in PACKED_BASE_PLACEMENTS:
            raise ValueError(
                f"packed_bases must be one of {PACKED_BASE_PLACEMENTS}, got {self.packed_bases!r}"
            )
        if self.trimul_tiles not in TRIMUL_TILE_MODES:
            raise ValueError(
                f"trimul_tiles must be one of {TRIMUL_TILE_MODES}, got {self.trimul_tiles!r}"
            )
        if self.trimul_tile_a_budget_gib is not None and (
            isinstance(self.trimul_tile_a_budget_gib, bool)
            or not math.isfinite(float(self.trimul_tile_a_budget_gib))
            or float(self.trimul_tile_a_budget_gib) <= 0.0
        ):
            raise ValueError(
                f"trimul_tile_a_budget_gib must be finite and positive, got {self.trimul_tile_a_budget_gib!r}"
            )
        if self.stream_pair_logits is not None and not isinstance(self.stream_pair_logits, bool):
            raise ValueError(
                f"stream_pair_logits must be bool or None, got {self.stream_pair_logits!r}"
            )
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

    def check_cute_device(self, device) -> str | None:
        """Verify that ``device`` supports SM90+ CuTe execution when ``backend='cute'``.

        Returns the Hopper SM90 attention preset when ``cap == (9, 0)``, or ``None`` on
        Blackwell SM100/SM120+ (which runs pure CuTe DSL kernels directly).
        """
        if self.backend != "cute":
            return None
        cap = _check_cute_device(device)
        return CHAMPION_PRESET if cap == (9, 0) else None

    def resolve_plan(
        self,
        n: int,
        device,
        *,
        channels: int = 128,
        diffusion_blocks: int = 24,
        diffusion_heads: int = 16,
    ) -> ResFoldMemoryPlan:
        """Resolve trunk hi-grid placement, trimul tiling, logit streaming, and packed-base placement."""
        _check_positive_int(n, "n")
        _check_positive_int(channels, "channels")
        _check_positive_int(diffusion_blocks, "diffusion_blocks")
        _check_positive_int(diffusion_heads, "diffusion_heads")
        dev = torch.device(device)
        if dev.type == "cuda" and torch.cuda.is_available():
            idx = dev.index if dev.index is not None else torch.cuda.current_device()
            total_vram = int(torch.cuda.get_device_properties(idx).total_memory)
        else:
            # Nominal 80 GiB H100 budget when resolving plans off-GPU (e.g. CPU planning tests).
            total_vram = 80 * GIB

        hi_per_128, _ = RESIDUAL_PAIR_FORMATS[self.residual_pair_format]
        hi_per_pair = -(-hi_per_128 * channels // 128)
        z_hi_bytes = n * n * hi_per_pair
        a_full_bytes = n * n * channels * 2

        n_pad = -(-n // 32) * 32
        i4_bpe = 0.5 + 2.0 / 32.0
        u2_bpe = 0.25 + 4.0 / 32.0
        if self.packed_cache == "int4":
            base_bpe = i4_bpe
        elif self.packed_cache in ("u2max", "u2max-3d"):
            base_bpe = u2_bpe
        else:
            i4_frac = float(self.tier_int4_frac)
            base_bpe = i4_frac * i4_bpe + (1.0 - i4_frac) * u2_bpe
        packed_base_bytes = int(n_pad * n_pad * diffusion_blocks * diffusion_heads * base_bpe)

        if self.pair_hi_placement == "auto":
            pair_hi_on_host = z_hi_bytes > int(0.45 * total_vram)
        else:
            pair_hi_on_host = self.pair_hi_placement == "host"

        if self.packed_bases == "auto":
            packed_bases_on_host = packed_base_bytes > int(0.36 * total_vram)
        else:
            packed_bases_on_host = self.packed_bases == "host"

        if self.trimul_tiles == "auto":
            z_hi_gpu_bytes = 0 if pair_hi_on_host else z_hi_bytes
            trimul_tiles = (
                a_full_bytes > int(0.50 * total_vram)
                or (a_full_bytes + z_hi_gpu_bytes) > int(0.70 * total_vram)
            )
        else:
            trimul_tiles = self.trimul_tiles == "on"

        if self.stream_pair_logits is None:
            stream_pair_logits = bool(trimul_tiles or (n * n * 16 * 4 > int(0.15 * total_vram)))
        else:
            stream_pair_logits = bool(self.stream_pair_logits)

        tile_a_budget_gib = (
            float(self.trimul_tile_a_budget_gib)
            if trimul_tiles and self.trimul_tile_a_budget_gib is not None
            else None
        )
        return ResFoldMemoryPlan(
            pair_hi_on_host=pair_hi_on_host,
            packed_bases_on_host=packed_bases_on_host,
            trimul_tiles=trimul_tiles,
            trimul_tile_a_budget_gib=tile_a_budget_gib,
            stream_pair_logits=stream_pair_logits,
        )

    def fast_policy(
        self,
        *,
        dtype: torch.dtype = torch.bfloat16,
        device=None,
        plan: ResFoldMemoryPlan | None = None,
        allow_sm90_cute_fp16: bool = True,
    ) -> FastPolicy:
        """Build the trunk/head :class:`FastPolicy` matching this configuration."""
        cute_preset: str | None = None
        kernel_backend = self.backend
        if self.backend == "cute":
            if device is None:
                if not torch.cuda.is_available():
                    raise RuntimeError(
                        "ResFold backend='cute' requires a CUDA SM90+ device (pass device='cuda' on H100/RTX PRO 6000)"
                    )
                device = torch.device("cuda", torch.cuda.current_device())
            detected_preset = self.check_cute_device(device)
            cute_preset = detected_preset if allow_sm90_cute_fp16 else None
            kernel_backend = "cute"
        if plan is None:
            stream_logits = bool(self.stream_pair_logits)
            tile_budget = (
                float(self.trimul_tile_a_budget_gib)
                if self.trimul_tiles == "on" and self.trimul_tile_a_budget_gib is not None
                else None
            )
        else:
            stream_logits = plan.stream_pair_logits
            tile_budget = plan.trimul_tile_a_budget_gib
        return FastPolicy(
            backend=kernel_backend,  # type: ignore[arg-type]
            dtype=dtype,
            band_rows=self.band_rows,
            trimul_band_rows=self.trimul_band_rows,
            triangle_attention_cute=cute_preset,
            stream_pair_logits=stream_logits,
            trimul_tile_a_budget_gib=tile_budget,
        )
