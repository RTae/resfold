"""Packed low-bit pair bias containers, row-band packers, and fused FlashAttention.

Implements the Layer 1 primitives of Gate 54 / Gate 54b for AlphaFold 3's diffusion attention:
  - ``PackedInt4Bias``: signed symmetric ``INT4 (1x32)`` pair bias (2 codes/byte, biased +7, FP16 scale).
  - ``PackedU2MaxBias``: peak-anchored ``u2_max (1x32)`` pair bias (4 codes/byte, BF16 ``hi`` and ``step``).
  - ``SparseResidualTiles``: active ``16x16`` 4-bit INT4 residual tiles staged with O(1) lookup tables
    (``slot_map`` and ``64x64`` fast-skip ``blk_has_res``).
  - ``PackedBlockBias``: frozen wrapper pairing a packed base bias with optional sparse residual tiles.

Both ``pack_int4_bias_rows`` and ``pack_u2max_and_residual_rows`` provide an exact PyTorch reference
and a fused single-pass Triton GPU kernel (no dense FP32 residual tensor materialized). ``packed_bias_attention``
unpacks directly into attention score registers on Triton and delegates to ``reference_attention`` on PyTorch.
No backend falls back silently.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F

from src.kernels._cute_common import cute_launcher
from src.kernels._triton_common import triton_launcher
from src.kernels.constants import (
    ADDITIVE_MASK_VALUE,
    PACKED_BIAS_BLOCK_K,
    PACKED_BIAS_FP16_MAX,
    PACKED_BIAS_GROUP,
    PACKED_BIAS_INT4_BIAS,
    PACKED_BIAS_ROWS,
    PACKED_BIAS_SCALE_FLOOR,
    PACKED_BIAS_TILE,
)
from src.kernels.flash_attention import reference_attention

__all__ = [
    "BIAS_TIER_INT4",
    "BIAS_TIER_U2_3D",
    "BIAS_TIER_U2_ONLY",
    "LocalBandResidual",
    "PackedBlockBias",
    "PackedInt4Bias",
    "PackedTieredBias",
    "PackedU2MaxBias",
    "SparseResidualTiles",
    "pack_int4_bias",
    "pack_int4_bias_rows",
    "pack_int4_local_band_rows",
    "pack_u2max_and_residual_rows",
    "pack_u2max_and_residuals",
    "packed_bias_attention",
    "padded_size",
    "unpack_int4_bias",
    "unpack_local_band_residual",
    "unpack_sparse_residual",
    "unpack_tiered_bias",
    "unpack_u2max_bias",
]

BIAS_TIER_U2_ONLY = 0
BIAS_TIER_U2_3D = 1
BIAS_TIER_INT4 = 2


def _check_pos_int(value: int, name: str, *, allow_zero: bool = False) -> None:
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"{name} must be an integer, got {value!r}")
    minimum = 0 if allow_zero else 1
    if value < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {value!r}")


def padded_size(n: int, multiple: int = PACKED_BIAS_GROUP) -> int:
    """Smallest positive multiple of ``multiple`` that is at least ``n``."""
    _check_pos_int(n, "n")
    _check_pos_int(multiple, "multiple")
    return ((n + multiple - 1) // multiple) * multiple


def _validate_local_res(
    local_res: LocalBandResidual | None,
    *,
    n: int,
    num_heads: int,
    device: torch.device,
    owner: str,
) -> None:
    if local_res is None:
        return
    if not isinstance(local_res, LocalBandResidual):
        raise TypeError(f"local_res must be LocalBandResidual or None, got {type(local_res).__name__}")
    if local_res.codes.device != device:
        raise ValueError(f"local_res and {owner} must share a device")
    if local_res.num_heads != num_heads:
        raise ValueError(f"local_res heads ({local_res.num_heads}) != {owner} ({num_heads})")
    expected_nt = math.ceil(n / PACKED_BIAS_TILE)
    if local_res.nt != expected_nt:
        raise ValueError(f"local_res nt={local_res.nt} != ceil({n} / {PACKED_BIAS_TILE})={expected_nt}")


@dataclass(frozen=True)
class PackedInt4Bias:
    """Bit-packed 4-bit signed symmetric ``INT4 (1x32)`` pair bias for ``[H, N, N]``."""

    codes: torch.Tensor  # [H, N_pad, N_pad // 2] uint8 (2 x 4-bit codes per byte, biased +7 in 0..14)
    scale: torch.Tensor  # [H, N_pad, N_pad // 32] float16
    n: int
    local_res: LocalBandResidual | None = None

    def __post_init__(self) -> None:
        _check_pos_int(self.n, "n")
        if self.codes.ndim != 3 or self.codes.dtype != torch.uint8:
            raise ValueError(f"codes must be 3D uint8, got {tuple(self.codes.shape)} {self.codes.dtype}")
        if self.scale.ndim != 3 or self.scale.dtype != torch.float16:
            raise ValueError(f"scale must be 3D float16, got {tuple(self.scale.shape)} {self.scale.dtype}")
        if self.codes.device != self.scale.device:
            raise ValueError(f"codes ({self.codes.device}) and scale ({self.scale.device}) must share a device")
        h, n_pad, n_half = self.codes.shape
        if n_pad < self.n or n_pad % PACKED_BIAS_GROUP != 0:
            raise ValueError(f"codes N_pad={n_pad} must be a multiple of {PACKED_BIAS_GROUP} and >= n={self.n}")
        if n_half != n_pad // 2:
            raise ValueError(f"codes shape must be ({h}, {n_pad}, {n_pad // 2}), got {tuple(self.codes.shape)}")
        expected_scale = (h, n_pad, n_pad // PACKED_BIAS_GROUP)
        if tuple(self.scale.shape) != expected_scale:
            raise ValueError(f"scale shape must be {expected_scale}, got {tuple(self.scale.shape)}")
        _validate_local_res(self.local_res, n=self.n, num_heads=h, device=self.codes.device, owner="int4 codes")

    @property
    def num_heads(self) -> int:
        return int(self.codes.shape[0])

    @property
    def n_pad(self) -> int:
        return int(self.codes.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scale.nbytes) + (
            self.local_res.nbytes if self.local_res is not None else 0
        )


@dataclass(frozen=True)
class LocalBandResidual:
    """GPU-resident ``O(N)`` ``16x16`` INT4 residual tiles along the sequence band ``|tk - tq| <= band_tiles``."""

    codes: torch.Tensor  # [H_u2, NT, 2 * band_tiles + 1, 16, 8] uint8 (biased +7)
    scales: torch.Tensor  # [H_u2, NT, 2 * band_tiles + 1, 16] float16
    nt: int
    band_tiles: int = 1

    def __post_init__(self) -> None:
        _check_pos_int(self.nt, "nt")
        _check_pos_int(self.band_tiles, "band_tiles")
        bw = 2 * self.band_tiles + 1
        if self.codes.ndim != 5 or self.codes.dtype != torch.uint8:
            raise ValueError(f"codes must be 5D uint8, got {tuple(self.codes.shape)} {self.codes.dtype}")
        if self.codes.shape[0] < 1:
            raise ValueError(f"codes must have at least 1 head, got shape {tuple(self.codes.shape)}")
        expected_codes = (self.codes.shape[0], self.nt, bw, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2)
        if tuple(self.codes.shape) != expected_codes:
            raise ValueError(f"codes shape must be {expected_codes}, got {tuple(self.codes.shape)}")
        expected_scales = (self.codes.shape[0], self.nt, bw, PACKED_BIAS_TILE)
        if self.scales.dtype != torch.float16 or tuple(self.scales.shape) != expected_scales:
            raise ValueError(
                f"scales must be float16 {expected_scales}, got {tuple(self.scales.shape)} {self.scales.dtype}"
            )
        if self.scales.device != self.codes.device:
            raise ValueError(f"codes ({self.codes.device}) and scales ({self.scales.device}) must share a device")

    @property
    def num_heads(self) -> int:
        return int(self.codes.shape[0])

    @property
    def band_width(self) -> int:
        return 2 * self.band_tiles + 1

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.scales.nbytes)


@dataclass(frozen=True)
class PackedU2MaxBias:
    """Bit-packed 2-bit peak-anchored ``u2_max (1x32)`` pair bias for ``[H, N, N]``."""

    codes: torch.Tensor  # [H, N_pad, N_pad // 4] uint8 (4 x 2-bit codes per byte in 0..3)
    hi: torch.Tensor  # [H, N_pad, N_pad // 32] bfloat16
    step: torch.Tensor  # [H, N_pad, N_pad // 32] bfloat16
    n: int
    local_res: LocalBandResidual | None = None

    def __post_init__(self) -> None:
        _check_pos_int(self.n, "n")
        if self.codes.ndim != 3 or self.codes.dtype != torch.uint8:
            raise ValueError(f"codes must be 3D uint8, got {tuple(self.codes.shape)} {self.codes.dtype}")
        if self.hi.ndim != 3 or self.hi.dtype != torch.bfloat16:
            raise ValueError(f"hi must be 3D bfloat16, got {tuple(self.hi.shape)} {self.hi.dtype}")
        if self.step.ndim != 3 or self.step.dtype != torch.bfloat16:
            raise ValueError(f"step must be 3D bfloat16, got {tuple(self.step.shape)} {self.step.dtype}")
        if not (self.codes.device == self.hi.device == self.step.device):
            raise ValueError("codes, hi and step must share a device")
        h, n_pad, n_quarter = self.codes.shape
        if n_pad < self.n or n_pad % PACKED_BIAS_GROUP != 0:
            raise ValueError(f"codes N_pad={n_pad} must be a multiple of {PACKED_BIAS_GROUP} and >= n={self.n}")
        if n_quarter != n_pad // 4:
            raise ValueError(f"codes shape must be ({h}, {n_pad}, {n_pad // 4}), got {tuple(self.codes.shape)}")
        expected_stat = (h, n_pad, n_pad // PACKED_BIAS_GROUP)
        if tuple(self.hi.shape) != expected_stat:
            raise ValueError(f"hi shape must be {expected_stat}, got {tuple(self.hi.shape)}")
        if tuple(self.step.shape) != expected_stat:
            raise ValueError(f"step shape must be {expected_stat}, got {tuple(self.step.shape)}")
        _validate_local_res(self.local_res, n=self.n, num_heads=h, device=self.codes.device, owner="u2 codes")

    @property
    def num_heads(self) -> int:
        return int(self.codes.shape[0])

    @property
    def n_pad(self) -> int:
        return int(self.codes.shape[1])

    @property
    def nbytes(self) -> int:
        return int(self.codes.nbytes + self.hi.nbytes + self.step.nbytes) + (
            self.local_res.nbytes if self.local_res is not None else 0
        )


@dataclass(frozen=True)
class SparseResidualTiles:
    """Active ``K`` ``16x16`` 4-bit INT4 residual tiles staged with O(1) lookup tables."""

    codes: torch.Tensor  # [max(K, 1), H_res, 16, 8] uint8 (biased +7)
    scales: torch.Tensor  # [max(K, 1), H_res, 16] float16
    slot_map: torch.Tensor  # [NT, NT] int32 (-1 if inactive, else 0..K-1)
    blk_has_res: torch.Tensor  # [ceil(N_pad / 64), ceil(N_pad / 64)] uint8 (0 or 1)
    k_active: int
    nt: int
    head_to_res_slot: torch.Tensor | None = None  # optional [H] int32 (-1 skips head, else 0..H_res-1)

    def _validate_meta(self) -> None:
        _check_pos_int(self.k_active, "k_active", allow_zero=True)
        _check_pos_int(self.nt, "nt")
        if self.codes.ndim != 4 or self.codes.dtype != torch.uint8:
            raise ValueError(f"codes must be 4D uint8, got {tuple(self.codes.shape)} {self.codes.dtype}")
        if self.codes.shape[2:] != (PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2):
            raise ValueError(
                f"codes trailing shape must be ({PACKED_BIAS_TILE}, {PACKED_BIAS_TILE // 2}), "
                f"got {tuple(self.codes.shape[2:])}"
            )
        if self.codes.shape[0] < max(self.k_active, 1):
            raise ValueError(f"codes capacity {self.codes.shape[0]} < max(k_active, 1)={max(self.k_active, 1)}")
        expected_scales = (self.codes.shape[0], self.codes.shape[1], PACKED_BIAS_TILE)
        if self.scales.dtype != torch.float16 or tuple(self.scales.shape) != expected_scales:
            raise ValueError(f"scales must be float16 {expected_scales}, got {tuple(self.scales.shape)} {self.scales.dtype}")
        if self.slot_map.dtype != torch.int32 or tuple(self.slot_map.shape) != (self.nt, self.nt):
            raise ValueError(
                f"slot_map must be int32 ({self.nt}, {self.nt}), got {tuple(self.slot_map.shape)} {self.slot_map.dtype}"
            )
        n_blk = math.ceil(self.nt / (PACKED_BIAS_BLOCK_K // PACKED_BIAS_TILE))
        if self.blk_has_res.dtype != torch.uint8 or tuple(self.blk_has_res.shape) != (n_blk, n_blk):
            raise ValueError(
                f"blk_has_res must be uint8 ({n_blk}, {n_blk}), got {tuple(self.blk_has_res.shape)} {self.blk_has_res.dtype}"
            )
        dev = self.codes.device
        if not (self.scales.device == dev and self.slot_map.device == dev and self.blk_has_res.device == dev):
            raise ValueError("codes, scales, slot_map and blk_has_res must share a device")
        if self.head_to_res_slot is not None:
            if self.head_to_res_slot.ndim != 1 or self.head_to_res_slot.dtype != torch.int32:
                raise ValueError(
                    f"head_to_res_slot must be 1D int32, got {tuple(self.head_to_res_slot.shape)} "
                    f"{self.head_to_res_slot.dtype}"
                )
            if self.head_to_res_slot.shape[0] < 1:
                raise ValueError("head_to_res_slot must be non-empty")
            if self.head_to_res_slot.device != dev:
                raise ValueError("head_to_res_slot must share a device with codes")

    def __post_init__(self) -> None:
        self._validate_meta()
        if self.head_to_res_slot is not None:
            h_res = self.codes.shape[1]
            if not bool(((self.head_to_res_slot >= -1) & (self.head_to_res_slot < h_res)).all()):
                raise ValueError(f"head_to_res_slot entries must lie in [-1, {h_res})")

    @classmethod
    def from_validated(
        cls,
        *,
        codes: torch.Tensor,
        scales: torch.Tensor,
        slot_map: torch.Tensor,
        blk_has_res: torch.Tensor,
        k_active: int,
        nt: int,
        head_to_res_slot: torch.Tensor | None = None,
    ) -> SparseResidualTiles:
        """Construct staged residual tiles without device-syncing metadata validation."""
        obj = object.__new__(cls)
        object.__setattr__(obj, "codes", codes)
        object.__setattr__(obj, "scales", scales)
        object.__setattr__(obj, "slot_map", slot_map)
        object.__setattr__(obj, "blk_has_res", blk_has_res)
        object.__setattr__(obj, "k_active", int(k_active))
        object.__setattr__(obj, "nt", int(nt))
        object.__setattr__(obj, "head_to_res_slot", head_to_res_slot)
        obj._validate_meta()
        return obj

    @property
    def nbytes(self) -> int:
        extra = self.head_to_res_slot.nbytes if self.head_to_res_slot is not None else 0
        return int(self.codes.nbytes + self.scales.nbytes + self.slot_map.nbytes + self.blk_has_res.nbytes + extra)


@dataclass(frozen=True)
class PackedTieredBias:
    """Heterogeneous per-head container mixing ``u2_max (1x32)`` and ``INT4 (1x32)`` pair biases."""

    u2_base: PackedU2MaxBias | None
    int4_base: PackedInt4Bias | None
    head_tier: torch.Tensor  # [H] uint8 in {0=u2_only, 1=u2+3D, 2=INT4}
    head_slot: torch.Tensor  # [H] int32 slot inside int4_base (tier==2) or u2_base (tier in {0, 1})
    n: int
    local_res: LocalBandResidual | None = None

    def __post_init__(self) -> None:
        _check_pos_int(self.n, "n")
        if self.u2_base is None and self.int4_base is None:
            raise ValueError("PackedTieredBias requires at least one of u2_base or int4_base")
        if self.u2_base is not None and not isinstance(self.u2_base, PackedU2MaxBias):
            raise TypeError(f"u2_base must be PackedU2MaxBias or None, got {type(self.u2_base).__name__}")
        if self.int4_base is not None and not isinstance(self.int4_base, PackedInt4Bias):
            raise TypeError(f"int4_base must be PackedInt4Bias or None, got {type(self.int4_base).__name__}")
        if self.head_tier.ndim != 1 or self.head_tier.dtype != torch.uint8 or self.head_tier.numel() < 1:
            raise ValueError(
                f"head_tier must be non-empty 1D uint8, got {tuple(self.head_tier.shape)} {self.head_tier.dtype}"
            )
        if self.head_slot.dtype != torch.int32 or self.head_slot.shape != self.head_tier.shape:
            raise ValueError(
                f"head_slot must be int32 {tuple(self.head_tier.shape)}, got {tuple(self.head_slot.shape)} "
                f"{self.head_slot.dtype}"
            )
        dev = self.head_tier.device
        if self.head_slot.device != dev:
            raise ValueError("head_tier and head_slot must share a device")
        if self.u2_base is not None:
            if self.u2_base.codes.device != dev:
                raise ValueError("u2_base and head_tier must share a device")
            if self.u2_base.n != self.n:
                raise ValueError(f"u2_base.n={self.u2_base.n} != n={self.n}")
        if self.int4_base is not None:
            if self.int4_base.codes.device != dev:
                raise ValueError("int4_base and head_tier must share a device")
            if self.int4_base.n != self.n:
                raise ValueError(f"int4_base.n={self.int4_base.n} != n={self.n}")
        if self.u2_base is not None and self.int4_base is not None and self.u2_base.n_pad != self.int4_base.n_pad:
            raise ValueError(f"u2_base.n_pad={self.u2_base.n_pad} != int4_base.n_pad={self.int4_base.n_pad}")
        if self.local_res is not None:
            _validate_local_res(
                self.local_res, n=self.n, num_heads=self.num_heads, device=dev, owner="tiered head_tier"
            )
            if (self.u2_base is not None and self.u2_base.local_res is not None) or (
                self.int4_base is not None and self.int4_base.local_res is not None
            ):
                raise ValueError("PackedTieredBias cannot combine unified local_res with per-base local_res")
        elif self.int4_base is not None and self.int4_base.local_res is not None:
            raise ValueError("PackedTieredBias with INT4 local_res must pass unified PackedTieredBias.local_res")

        is_int4 = self.head_tier == BIAS_TIER_INT4
        is_u2 = (self.head_tier == BIAS_TIER_U2_ONLY) | (self.head_tier == BIAS_TIER_U2_3D)
        if not bool((is_int4 | is_u2).all()):
            raise ValueError("head_tier entries must be in {0, 1, 2}")
        n_i4 = int(is_int4.sum().item())
        n_u2 = int(is_u2.sum().item())
        exp_i4 = 0 if self.int4_base is None else self.int4_base.num_heads
        exp_u2 = 0 if self.u2_base is None else self.u2_base.num_heads
        if n_i4 != exp_i4 or n_u2 != exp_u2:
            raise ValueError(
                f"head_tier counts (u2={n_u2}, int4={n_i4}) do not match base heads (u2={exp_u2}, int4={exp_i4})"
            )
        if n_i4 > 0:
            i4_slots = self.head_slot[is_int4]
            if not bool(((i4_slots >= 0) & (i4_slots < exp_i4)).all()):
                raise ValueError(f"int4 head_slot entries must lie in [0, {exp_i4})")
        if n_u2 > 0:
            u2_slots = self.head_slot[is_u2]
            if not bool(((u2_slots >= 0) & (u2_slots < exp_u2)).all()):
                raise ValueError(f"u2 head_slot entries must lie in [0, {exp_u2})")

        ident = torch.arange(self.num_heads, dtype=torch.int32, device=dev)
        is_ident = bool(torch.equal(self.head_slot, ident))
        object.__setattr__(self, "_u2_identity", self.int4_base is None and is_ident)
        object.__setattr__(self, "_i4_identity", self.u2_base is None and is_ident)

    @property
    def num_heads(self) -> int:
        return int(self.head_tier.shape[0])

    @property
    def n_pad(self) -> int:
        return self.u2_base.n_pad if self.u2_base is not None else self.int4_base.n_pad  # type: ignore[union-attr]

    @classmethod
    def from_validated(
        cls,
        template: PackedTieredBias,
        *,
        u2_base: PackedU2MaxBias | None,
        int4_base: PackedInt4Bias | None,
        head_tier: torch.Tensor,
        head_slot: torch.Tensor,
        local_res: LocalBandResidual | None = None,
    ) -> PackedTieredBias:
        """Construct a staged copy on another device without device-syncing metadata validation."""
        if not isinstance(template, cls):
            raise TypeError(f"template must be PackedTieredBias, got {type(template).__name__}")
        if (u2_base is None) != (template.u2_base is None) or (int4_base is None) != (template.int4_base is None):
            raise ValueError("staged u2_base/int4_base presence must match template")
        if (local_res is None) != (template.local_res is None):
            raise ValueError("staged local_res presence must match template")
        if head_tier.dtype != torch.uint8 or tuple(head_tier.shape) != tuple(template.head_tier.shape):
            raise ValueError(
                f"head_tier must be uint8 {tuple(template.head_tier.shape)}, got {head_tier.dtype} {tuple(head_tier.shape)}"
            )
        if head_slot.dtype != torch.int32 or tuple(head_slot.shape) != tuple(template.head_slot.shape):
            raise ValueError(
                f"head_slot must be int32 {tuple(template.head_slot.shape)}, got {head_slot.dtype} {tuple(head_slot.shape)}"
            )
        dev = head_tier.device
        if head_slot.device != dev:
            raise ValueError("head_tier and head_slot must share a device")
        if u2_base is not None:
            if not isinstance(u2_base, PackedU2MaxBias) or u2_base.codes.device != dev:
                raise ValueError("u2_base must be PackedU2MaxBias sharing device with head_tier")
            assert template.u2_base is not None
            if u2_base.n != template.n or u2_base.num_heads != template.u2_base.num_heads or u2_base.n_pad != template.u2_base.n_pad:
                raise ValueError("u2_base geometry does not match template")
            if (u2_base.local_res is None) != (template.u2_base.local_res is None):
                raise ValueError("staged u2_base.local_res presence must match template")
            if u2_base.local_res is not None and template.u2_base.local_res is not None:
                if (
                    u2_base.local_res.nt != template.u2_base.local_res.nt
                    or u2_base.local_res.band_tiles != template.u2_base.local_res.band_tiles
                ):
                    raise ValueError("staged u2_base.local_res geometry does not match template")
        if int4_base is not None:
            if not isinstance(int4_base, PackedInt4Bias) or int4_base.codes.device != dev:
                raise ValueError("int4_base must be PackedInt4Bias sharing device with head_tier")
            assert template.int4_base is not None
            if (
                int4_base.n != template.n
                or int4_base.num_heads != template.int4_base.num_heads
                or int4_base.n_pad != template.int4_base.n_pad
            ):
                raise ValueError("int4_base geometry does not match template")
            if int4_base.local_res is not None:
                raise ValueError("staged int4_base inside PackedTieredBias must not carry separate local_res")
        if local_res is not None and template.local_res is not None:
            _validate_local_res(
                local_res, n=template.n, num_heads=template.num_heads, device=dev, owner="tiered head_tier"
            )
            if local_res.band_tiles != template.local_res.band_tiles:
                raise ValueError("staged local_res geometry does not match template")
        obj = object.__new__(cls)
        object.__setattr__(obj, "u2_base", u2_base)
        object.__setattr__(obj, "int4_base", int4_base)
        object.__setattr__(obj, "head_tier", head_tier)
        object.__setattr__(obj, "head_slot", head_slot)
        object.__setattr__(obj, "n", template.n)
        object.__setattr__(obj, "local_res", local_res)
        object.__setattr__(obj, "_u2_identity", getattr(template, "_u2_identity"))
        object.__setattr__(obj, "_i4_identity", getattr(template, "_i4_identity"))
        return obj

    @property
    def nbytes(self) -> int:
        total = int(self.head_tier.nbytes + self.head_slot.nbytes)
        if self.u2_base is not None:
            total += self.u2_base.nbytes
        if self.int4_base is not None:
            total += self.int4_base.nbytes
        if self.local_res is not None:
            total += self.local_res.nbytes
        return total


@dataclass(frozen=True)
class PackedBlockBias:
    """Packed low-bit base pair bias with optional sparse ``16x16`` residual tiles."""

    base: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias
    sparse_res: SparseResidualTiles | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.base, (PackedInt4Bias, PackedU2MaxBias, PackedTieredBias)):
            raise TypeError(
                f"base must be PackedInt4Bias, PackedU2MaxBias or PackedTieredBias, got {type(self.base).__name__}"
            )
        if self.sparse_res is not None:
            if not isinstance(self.sparse_res, SparseResidualTiles):
                raise TypeError(f"sparse_res must be SparseResidualTiles or None, got {type(self.sparse_res).__name__}")
            base_dev = self.base.head_tier.device if isinstance(self.base, PackedTieredBias) else self.base.codes.device
            if self.sparse_res.codes.device != base_dev:
                raise ValueError("base and sparse_res must share a device")
            if self.sparse_res.head_to_res_slot is not None:
                if self.sparse_res.head_to_res_slot.shape[0] != self.base.num_heads:
                    raise ValueError(
                        f"sparse_res head_to_res_slot len {self.sparse_res.head_to_res_slot.shape[0]} "
                        f"!= base heads {self.base.num_heads}"
                    )
            elif self.sparse_res.codes.shape[1] != self.base.num_heads:
                raise ValueError(
                    f"sparse_res heads {self.sparse_res.codes.shape[1]} != base heads {self.base.num_heads}"
                )
            expected_nt = math.ceil(self.base.n / PACKED_BIAS_TILE)
            if self.sparse_res.nt != expected_nt:
                raise ValueError(f"sparse_res nt={self.sparse_res.nt} != ceil({self.base.n} / 16)={expected_nt}")

    @property
    def n(self) -> int:
        return self.base.n

    @property
    def nbytes(self) -> int:
        return self.base.nbytes + (self.sparse_res.nbytes if self.sparse_res is not None else 0)


# ------------------------------------------------------------------ Exact Quantization Helpers


def _ieee_div_const(x: torch.Tensor, divisor: float) -> torch.Tensor:
    """IEEE division by a constant on ``x.device`` (avoids ATen CUDA's scalar reciprocal multiply)."""
    return torch.div(x, torch.full((1,), divisor, device=x.device, dtype=x.dtype))


def _bf16_ceil(x: torch.Tensor) -> torch.Tensor:
    """Smallest BF16 value >= x (exact directed rounding in FP32, matching Gate 49/54)."""
    xf = x.to(torch.float32)
    b = xf.to(torch.bfloat16)
    bf = b.to(torch.float32)
    up = torch.nextafter(b, torch.full_like(b, math.inf)).to(torch.float32)
    return torch.where(bf < xf, up, bf)


def _quantize_sym_int4_last_dim(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Quantize ``x [..., G]`` (even ``G``) to biased-7 ``uint8`` codes ``[..., G // 2]`` + ``float16`` scales."""
    amax = x.abs().amax(dim=-1, keepdim=True)
    nz = amax > 0.0
    raw_scale = torch.where(
        nz,
        _ieee_div_const(amax, float(PACKED_BIAS_INT4_BIAS)).clamp_max(PACKED_BIAS_FP16_MAX),
        torch.ones_like(amax),
    )
    sc_f16 = raw_scale.to(torch.float16).float()
    scale = torch.where(
        nz,
        torch.where(sc_f16 > 0.0, sc_f16, raw_scale.clamp_min(PACKED_BIAS_SCALE_FLOOR)),
        torch.ones_like(amax),
    )
    q_signed = torch.where(
        nz,
        torch.clamp(torch.round(x / scale), -float(PACKED_BIAS_INT4_BIAS), float(PACKED_BIAS_INT4_BIAS)),
        torch.zeros_like(x),
    )
    prefix = x.shape[:-1]
    g = x.shape[-1]
    q_u4 = (q_signed + float(PACKED_BIAS_INT4_BIAS)).to(torch.uint8).reshape(*prefix, g // 2, 2)
    codes = q_u4[..., 0] | (q_u4[..., 1] << 4)
    scales = torch.where(nz, scale, torch.zeros_like(scale)).squeeze(-1).to(torch.float16)
    return codes, scales


def _check_bias_rows(bias_rows: torch.Tensor, valid_k: torch.Tensor | None) -> tuple[int, int, int]:
    if bias_rows.ndim != 3:
        raise ValueError(f"bias_rows must be [H, R, N], got {tuple(bias_rows.shape)}")
    if bias_rows.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError(f"bias_rows must be float32, bfloat16 or float16, got {bias_rows.dtype}")
    h, r, n = bias_rows.shape
    if h < 1 or n < 1:
        raise ValueError(f"bias_rows H and N must be positive, got {tuple(bias_rows.shape)}")
    if valid_k is not None:
        if valid_k.ndim != 1 or valid_k.shape[0] != n:
            raise ValueError(f"valid_k must have shape ({n},), got {tuple(valid_k.shape)}")
    return h, r, n


def _effective_valid_k(n: int, n_pad: int, valid_k: torch.Tensor | None, device: torch.device) -> torch.Tensor:
    """Boolean ``[n_pad]`` validity mask: True only for keys ``k < n`` allowed by ``valid_k``."""
    pad_k = n_pad - n
    if valid_k is not None:
        vk = valid_k.to(device=device, dtype=torch.bool)
        if pad_k:
            vk = F.pad(vk, (0, pad_k), value=False)
        return vk
    if pad_k:
        return torch.arange(n_pad, device=device) < n
    return torch.ones((n_pad,), dtype=torch.bool, device=device)


# ------------------------------------------------------------------ INT4 (1x32) Pack / Unpack


def pack_int4_bias_rows(
    bias_rows: torch.Tensor,
    out_codes: torch.Tensor,
    out_scale: torch.Tensor,
    row_start: int,
    *,
    valid_k: torch.Tensor | None = None,
    backend: str = "torch",
) -> None:
    """Pack a row band ``bias_rows [H, R, N]`` into ``out_codes[:, row_start:row_stop]`` & ``out_scale``."""
    h, r, n = _check_bias_rows(bias_rows, valid_k)
    _check_pos_int(row_start, "row_start", allow_zero=True)
    row_stop = row_start + r
    if row_stop > n:
        raise ValueError(f"row_start + R ({row_stop}) exceeds N ({n})")
    if out_codes.ndim != 3 or out_codes.dtype != torch.uint8:
        raise ValueError(f"out_codes must be 3D uint8, got {tuple(out_codes.shape)} {out_codes.dtype}")
    if out_scale.ndim != 3 or out_scale.dtype != torch.float16:
        raise ValueError(f"out_scale must be 3D float16, got {tuple(out_scale.shape)} {out_scale.dtype}")
    if out_codes.ndim != 3:
        raise ValueError(f"out_codes must be 3D [H, rows, N_pad//2], got {tuple(out_codes.shape)}")
    n_pad = out_codes.shape[2] * 2
    out_rows = out_codes.shape[1]
    if n_pad < n or n_pad % PACKED_BIAS_GROUP != 0:
        raise ValueError(f"out_codes N_pad={n_pad} must be a multiple of {PACKED_BIAS_GROUP} and >= N={n}")
    if out_rows < row_stop:
        raise ValueError(f"out_codes rows={out_rows} must be >= row_stop={row_stop}")
    if tuple(out_codes.shape) != (h, out_rows, n_pad // 2):
        raise ValueError(f"out_codes must be ({h}, {out_rows}, {n_pad // 2}), got {tuple(out_codes.shape)}")
    if tuple(out_scale.shape) != (h, out_rows, n_pad // PACKED_BIAS_GROUP):
        raise ValueError(
            f"out_scale must be ({h}, {out_rows}, {n_pad // PACKED_BIAS_GROUP}), got {tuple(out_scale.shape)}"
        )
    if not (bias_rows.device == out_codes.device == out_scale.device):
        raise ValueError("bias_rows, out_codes and out_scale must share a device")
    if backend not in ("torch", "triton", "cute"):
        raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")

    if backend in ("triton", "cute"):
        kernels = (
            cute_launcher("_packed_bias_cute", bias_rows)
            if backend == "cute"
            else triton_launcher("_packed_bias_triton", bias_rows)
        )
        if r == 0:
            return
        kernels.launch_pack_int4_rows(bias_rows, out_codes, out_scale, row_start, valid_k)
        return

    if r == 0:
        return
    pad_k = n_pad - n
    ng = n_pad // PACKED_BIAS_GROUP
    xf = bias_rows.to(torch.bfloat16).to(torch.float32)
    if pad_k:
        xf = F.pad(xf, (0, pad_k), value=0.0)
    g = xf.reshape(h, r, ng, PACKED_BIAS_GROUP)
    vk = _effective_valid_k(n, n_pad, valid_k, bias_rows.device).reshape(1, 1, ng, PACKED_BIAS_GROUP)
    clean = torch.where(vk, g, torch.zeros_like(g))
    codes, sc_out = _quantize_sym_int4_last_dim(clean)
    out_codes[:, row_start:row_stop, :].copy_(codes.reshape(h, r, n_pad // 2))
    out_scale[:, row_start:row_stop, :].copy_(sc_out)


def pack_int4_bias(
    bias: torch.Tensor,
    *,
    valid_k: torch.Tensor | None = None,
    backend: str = "torch",
) -> PackedInt4Bias:
    """Bit-pack ``bias [H, N, N]`` into signed symmetric ``INT4 (1x32)``."""
    if bias.ndim != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"expected [H, N, N] bias, got {tuple(bias.shape)}")
    h, n, _ = bias.shape
    n_pad = padded_size(n, PACKED_BIAS_GROUP)
    out_codes = torch.zeros((h, n_pad, n_pad // 2), dtype=torch.uint8, device=bias.device)
    out_scale = torch.zeros((h, n_pad, n_pad // PACKED_BIAS_GROUP), dtype=torch.float16, device=bias.device)
    pack_int4_bias_rows(bias, out_codes, out_scale, 0, valid_k=valid_k, backend=backend)
    return PackedInt4Bias(codes=out_codes, scale=out_scale, n=n)


def unpack_int4_bias(packed: PackedInt4Bias) -> torch.Tensor:
    """Reference FP32 unpack of :class:`PackedInt4Bias` (plus optional local-band residual) to ``[H, N, N]``."""
    if not isinstance(packed, PackedInt4Bias):
        raise TypeError(f"expected PackedInt4Bias, got {type(packed).__name__}")
    h, n_pad, n2 = packed.codes.shape
    c0 = (packed.codes & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    c1 = ((packed.codes >> 4) & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    q = torch.stack([c0, c1], dim=-1).reshape(h, n_pad, (n2 * 2) // PACKED_BIAS_GROUP, PACKED_BIAS_GROUP)
    rec = q * packed.scale.float().unsqueeze(-1)
    out = rec.reshape(h, n_pad, n_pad)[:, : packed.n, : packed.n].contiguous()
    if packed.local_res is not None:
        out = out + unpack_local_band_residual(packed.local_res, packed.n)
    return out


def pack_int4_local_band_rows(
    bias_rows: torch.Tensor,
    codes_band: torch.Tensor,
    scale_band: torch.Tensor,
    row_start: int,
    n: int,
    band_tiles: int,
    out_loc_codes: torch.Tensor,
    out_loc_scales: torch.Tensor,
    *,
    code_row_start: int = 0,
    valid_k: torch.Tensor | None = None,
) -> None:
    """Quantize local-band ``16x16`` INT4 residuals ``|tk - tq| <= band_tiles`` from ``bias_rows - dequant(int4)``."""
    h, r, n_cols = _check_bias_rows(bias_rows, valid_k)
    _check_pos_int(n, "n")
    if n_cols != n:
        raise ValueError(f"bias_rows width {n_cols} != n={n}")
    _check_pos_int(row_start, "row_start", allow_zero=True)
    _check_pos_int(band_tiles, "band_tiles", allow_zero=True)
    _check_pos_int(code_row_start, "code_row_start", allow_zero=True)
    row_stop = row_start + r
    if row_stop > n:
        raise ValueError(f"row_start + R ({row_stop}) exceeds N ({n})")
    if r == 0 or band_tiles == 0:
        return

    nt = math.ceil(n / PACKED_BIAS_TILE)
    bw = 2 * band_tiles + 1
    exp_loc_c = (h, nt, bw, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2)
    exp_loc_s = (h, nt, bw, PACKED_BIAS_TILE)
    if out_loc_codes.dtype != torch.uint8 or tuple(out_loc_codes.shape) != exp_loc_c:
        raise ValueError(
            f"out_loc_codes must be uint8 {exp_loc_c}, got {tuple(out_loc_codes.shape)} {out_loc_codes.dtype}"
        )
    if out_loc_scales.dtype != torch.float16 or tuple(out_loc_scales.shape) != exp_loc_s:
        raise ValueError(
            f"out_loc_scales must be float16 {exp_loc_s}, got {tuple(out_loc_scales.shape)} {out_loc_scales.dtype}"
        )
    if out_loc_scales.device != out_loc_codes.device:
        raise ValueError("out_loc_codes and out_loc_scales must share a device")
    if codes_band.ndim != 3 or codes_band.dtype != torch.uint8:
        raise ValueError(f"codes_band must be 3D uint8, got {tuple(codes_band.shape)} {codes_band.dtype}")
    if scale_band.ndim != 3 or scale_band.dtype != torch.float16:
        raise ValueError(f"scale_band must be 3D float16, got {tuple(scale_band.shape)} {scale_band.dtype}")
    n_pad = codes_band.shape[2] * 2
    if n_pad < n or n_pad % PACKED_BIAS_GROUP != 0:
        raise ValueError(f"codes_band N_pad={n_pad} must be a multiple of {PACKED_BIAS_GROUP} and >= n={n}")
    if codes_band.shape[0] != h or codes_band.shape[1] < code_row_start + r:
        raise ValueError(f"codes_band shape {tuple(codes_band.shape)} too small for H={h}, end={code_row_start + r}")
    if tuple(scale_band.shape) != (h, codes_band.shape[1], n_pad // PACKED_BIAS_GROUP):
        raise ValueError(f"scale_band shape {tuple(scale_band.shape)} incompatible with codes_band")

    dev = bias_rows.device
    tq_min = row_start // PACKED_BIAS_TILE
    tq_max = (row_stop - 1) // PACKED_BIAS_TILE
    tk_min = max(0, tq_min - band_tiles)
    tk_max = min(nt - 1, tq_max + band_tiles)
    tiles_per_group = PACKED_BIAS_GROUP // PACKED_BIAS_TILE
    g0 = tk_min // tiles_per_group
    g1 = math.ceil((tk_max + 1) / tiles_per_group)
    col_start = g0 * PACKED_BIAS_GROUP
    col_stop = g1 * PACKED_BIAS_GROUP
    width = col_stop - col_start
    ng_sl = g1 - g0

    c_sl = codes_band[:, code_row_start : code_row_start + r, col_start // 2 : col_stop // 2].to(dev)
    s_sl = scale_band[:, code_row_start : code_row_start + r, g0:g1].to(dev).float()
    q0 = (c_sl & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    q1 = ((c_sl >> 4) & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    i4_rec = (torch.stack([q0, q1], dim=-1).reshape(h, r, ng_sl, PACKED_BIAS_GROUP) * s_sl.unsqueeze(-1)).reshape(
        h, r, width
    )

    col_valid_end = min(n, col_stop)
    xf = bias_rows[:, :, col_start:col_valid_end].to(torch.float32)
    if col_stop > n:
        xf = F.pad(xf, (0, col_stop - n), value=0.0)
    vk_slice = torch.arange(col_start, col_stop, device=dev) < n
    if valid_k is not None and col_valid_end > col_start:
        vk_local = torch.zeros((width,), dtype=torch.bool, device=dev)
        vk_local[: col_valid_end - col_start] = valid_k[col_start:col_valid_end].to(device=dev, dtype=torch.bool)
        vk_slice = vk_slice & vk_local

    rem = torch.where(vk_slice.reshape(1, 1, width), xf - i4_rec, torch.zeros_like(xf))
    rem_tiles = rem.reshape(h, r, width // PACKED_BIAS_TILE, PACKED_BIAS_TILE)

    out_dev = out_loc_codes.device
    for tq in range(tq_min, tq_max + 1):
        r0_t = max(row_start, tq * PACKED_BIAS_TILE)
        r1_t = min(row_stop, (tq + 1) * PACKED_BIAS_TILE)
        loc_q0 = r0_t - tq * PACKED_BIAS_TILE
        loc_q1 = r1_t - tq * PACKED_BIAS_TILE
        band_r0 = r0_t - row_start
        band_r1 = r1_t - row_start
        d0 = max(0, band_tiles - tq)
        d1 = min(bw, nt + band_tiles - tq)
        if d0 >= d1:
            continue
        local_t0 = (tq + d0 - band_tiles) - g0 * tiles_per_group
        local_t1 = (tq + d1 - band_tiles) - g0 * tiles_per_group
        vals = rem_tiles[:, band_r0:band_r1, local_t0:local_t1, :]
        rc, rs = _quantize_sym_int4_last_dim(vals)
        out_loc_codes[:, tq, d0:d1, loc_q0:loc_q1, :].copy_(rc.permute(0, 2, 1, 3).to(out_dev))
        out_loc_scales[:, tq, d0:d1, loc_q0:loc_q1].copy_(rs.permute(0, 2, 1).to(out_dev))


# ------------------------------------------------------------------ u2_max (1x32) + 16x16 Residual Pack / Unpack


def pack_u2max_and_residual_rows(
    bias_rows: torch.Tensor,
    out_codes: torch.Tensor,
    out_hi: torch.Tensor,
    out_step: torch.Tensor,
    out_res_codes: torch.Tensor,
    out_res_scales: torch.Tensor,
    row_start: int,
    *,
    valid_k: torch.Tensor | None = None,
    backend: str = "torch",
    allow_tail: bool = False,
) -> None:
    """Pack a row band ``bias_rows [H, R, N]`` into ``u2_max (1x32)`` base + ``16x16`` INT4 residual tiles.

    Requires ``row_start % 16 == 0`` and ``(row_stop % 16 == 0 or row_stop == N or allow_tail)``. Writes
    ``out_codes/out_hi/out_step[:, row_start:row_stop]`` and populates ``out_res_codes``
    (``[n_row_tiles * NT, H, 16, 8]``) and ``out_res_scales`` (``[n_row_tiles * NT, H, 16]``) in
    row-major ``(ti, tj)`` tile order. On ``backend="triton"``, computes ``rem = bias - dequant(u2)``
    in registers in one fused pass without materializing a dense FP32 residual tensor.
    """
    h, r, n = _check_bias_rows(bias_rows, valid_k)
    _check_pos_int(row_start, "row_start", allow_zero=True)
    row_stop = row_start + r
    if row_stop > n:
        raise ValueError(f"row_start + R ({row_stop}) exceeds N ({n})")
    if row_start % PACKED_BIAS_TILE != 0:
        raise ValueError(f"row_start must be a multiple of {PACKED_BIAS_TILE}, got {row_start}")
    if row_stop % PACKED_BIAS_TILE != 0 and row_stop != n and not allow_tail:
        raise ValueError(
            f"row_stop ({row_stop}) must be a multiple of {PACKED_BIAS_TILE} or equal to N ({n})"
        )

    if out_codes.ndim != 3 or out_codes.dtype != torch.uint8:
        raise ValueError(f"out_codes must be 3D uint8, got {tuple(out_codes.shape)} {out_codes.dtype}")
    if out_hi.ndim != 3 or out_hi.dtype != torch.bfloat16:
        raise ValueError(f"out_hi must be 3D bfloat16, got {tuple(out_hi.shape)} {out_hi.dtype}")
    if out_step.ndim != 3 or out_step.dtype != torch.bfloat16:
        raise ValueError(f"out_step must be 3D bfloat16, got {tuple(out_step.shape)} {out_step.dtype}")
    if out_codes.ndim != 3:
        raise ValueError(f"out_codes must be 3D [H, rows, N_pad//4], got {tuple(out_codes.shape)}")
    n_pad = out_codes.shape[2] * 4
    out_rows = out_codes.shape[1]
    if n_pad < n or n_pad % PACKED_BIAS_GROUP != 0:
        raise ValueError(f"out_codes N_pad={n_pad} must be a multiple of {PACKED_BIAS_GROUP} and >= N={n}")
    if out_rows < row_stop:
        raise ValueError(f"out_codes rows={out_rows} must be >= row_stop={row_stop}")
    if tuple(out_codes.shape) != (h, out_rows, n_pad // 4):
        raise ValueError(f"out_codes must be ({h}, {out_rows}, {n_pad // 4}), got {tuple(out_codes.shape)}")
    expected_stat = (h, out_rows, n_pad // PACKED_BIAS_GROUP)
    if tuple(out_hi.shape) != expected_stat:
        raise ValueError(f"out_hi must be {expected_stat}, got {tuple(out_hi.shape)}")
    if tuple(out_step.shape) != expected_stat:
        raise ValueError(f"out_step must be {expected_stat}, got {tuple(out_step.shape)}")

    nt = math.ceil(n / PACKED_BIAS_TILE)
    n_row_tiles = math.ceil(r / PACKED_BIAS_TILE)
    expected_res_codes = (n_row_tiles * nt, h, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2)
    expected_res_scales = (n_row_tiles * nt, h, PACKED_BIAS_TILE)
    if out_res_codes.dtype != torch.uint8 or tuple(out_res_codes.shape) != expected_res_codes:
        raise ValueError(
            f"out_res_codes must be uint8 {expected_res_codes}, got {tuple(out_res_codes.shape)} {out_res_codes.dtype}"
        )
    if out_res_scales.dtype != torch.float16 or tuple(out_res_scales.shape) != expected_res_scales:
        raise ValueError(
            f"out_res_scales must be float16 {expected_res_scales}, "
            f"got {tuple(out_res_scales.shape)} {out_res_scales.dtype}"
        )
    dev = bias_rows.device
    if not (
        out_codes.device == dev
        and out_hi.device == dev
        and out_step.device == dev
        and out_res_codes.device == dev
        and out_res_scales.device == dev
    ):
        raise ValueError("bias_rows and all output tensors must share a device")
    if backend not in ("torch", "triton", "cute"):
        raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")

    if backend in ("triton", "cute"):
        kernels = (
            cute_launcher("_packed_bias_cute", bias_rows)
            if backend == "cute"
            else triton_launcher("_packed_bias_triton", bias_rows)
        )
        if r == 0:
            return
        kernels.launch_pack_u2max_and_residual_rows(
            bias_rows, out_codes, out_hi, out_step, out_res_codes, out_res_scales, row_start, valid_k
        )
        return

    if r == 0:
        return
    pad_k = n_pad - n
    ng = n_pad // PACKED_BIAS_GROUP
    xf = bias_rows.to(torch.float32)
    bf = xf.to(torch.bfloat16).to(torch.float32)
    if pad_k:
        xf = F.pad(xf, (0, pad_k), value=0.0)
        bf = F.pad(bf, (0, pad_k), value=0.0)
    g = bf.reshape(h, r, ng, PACKED_BIAS_GROUP)

    vk = _effective_valid_k(n, n_pad, valid_k, dev)
    vk_g = vk.reshape(1, 1, ng, PACKED_BIAS_GROUP)
    has_valid = vk_g.any(dim=-1, keepdim=True)
    hi = g.masked_fill(~vk_g, -math.inf).amax(dim=-1, keepdim=True)
    lo = g.masked_fill(~vk_g, math.inf).amin(dim=-1, keepdim=True)
    hi = torch.where(has_valid, hi, torch.zeros_like(hi))
    lo = torch.where(has_valid, lo, torch.zeros_like(lo))

    step = _bf16_ceil(_ieee_div_const(hi - lo, 3.0).clamp_min(PACKED_BIAS_SCALE_FLOOR))
    for _ in range(4):
        short = (hi - 3.0 * step) > lo
        if not bool(short.any()):
            break
        step = torch.where(short, _bf16_ceil(step * (1.0 + 2.0**-8)), step)

    q_f = torch.where(vk_g, torch.clamp(torch.round((hi - g) / step), 0.0, 3.0), torch.zeros_like(g))
    q_u2 = q_f.to(torch.uint8).reshape(h, r, n_pad // 4, 4)
    packed = q_u2[..., 0] | (q_u2[..., 1] << 2) | (q_u2[..., 2] << 4) | (q_u2[..., 3] << 6)
    out_codes[:, row_start:row_stop, :].copy_(packed)
    out_hi[:, row_start:row_stop, :].copy_(hi.squeeze(-1).to(torch.bfloat16))
    out_step[:, row_start:row_stop, :].copy_(step.squeeze(-1).to(torch.bfloat16))

    u2_rec = (hi - q_f * step).reshape(h, r, n_pad)
    rem = torch.where(vk.reshape(1, 1, n_pad), xf - u2_rec, torch.zeros_like(xf))
    rem_tiles_w = rem[:, :, : nt * PACKED_BIAS_TILE]
    pad_r = n_row_tiles * PACKED_BIAS_TILE - r
    if pad_r:
        rem_tiles_w = F.pad(rem_tiles_w, (0, 0, 0, pad_r), value=0.0)
    tiles = (
        rem_tiles_w.reshape(h, n_row_tiles, PACKED_BIAS_TILE, nt, PACKED_BIAS_TILE)
        .permute(1, 3, 0, 2, 4)
        .reshape(n_row_tiles * nt, h, PACKED_BIAS_TILE, PACKED_BIAS_TILE)
    )
    res_codes, res_scales = _quantize_sym_int4_last_dim(tiles)
    out_res_codes.copy_(res_codes)
    out_res_scales.copy_(res_scales)


def pack_u2max_and_residuals(
    bias: torch.Tensor,
    *,
    valid_k: torch.Tensor | None = None,
    backend: str = "torch",
) -> tuple[PackedU2MaxBias, torch.Tensor, torch.Tensor]:
    """Bit-pack ``bias [H, N, N]`` into ``PackedU2MaxBias`` plus all ``[NT*NT, H, 16, 8]`` INT4 residual tiles."""
    if bias.ndim != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"expected [H, N, N] bias, got {tuple(bias.shape)}")
    h, n, _ = bias.shape
    n_pad = padded_size(n, PACKED_BIAS_GROUP)
    nt = math.ceil(n / PACKED_BIAS_TILE)
    out_codes = torch.zeros((h, n_pad, n_pad // 4), dtype=torch.uint8, device=bias.device)
    out_hi = torch.zeros((h, n_pad, n_pad // PACKED_BIAS_GROUP), dtype=torch.bfloat16, device=bias.device)
    out_step = torch.zeros((h, n_pad, n_pad // PACKED_BIAS_GROUP), dtype=torch.bfloat16, device=bias.device)
    out_res_codes = torch.empty((nt * nt, h, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), dtype=torch.uint8, device=bias.device)
    out_res_scales = torch.empty((nt * nt, h, PACKED_BIAS_TILE), dtype=torch.float16, device=bias.device)
    pack_u2max_and_residual_rows(
        bias, out_codes, out_hi, out_step, out_res_codes, out_res_scales, 0, valid_k=valid_k, backend=backend
    )
    return PackedU2MaxBias(codes=out_codes, hi=out_hi, step=out_step, n=n), out_res_codes, out_res_scales


def unpack_sparse_residual(sparse_res: SparseResidualTiles, n: int) -> torch.Tensor:
    """Reference FP32 dense reconstruction of active sparse ``16x16`` residual tiles to ``[H, N, N]``."""
    if not isinstance(sparse_res, SparseResidualTiles):
        raise TypeError(f"expected SparseResidualTiles, got {type(sparse_res).__name__}")
    _check_pos_int(n, "n")
    expected_nt = math.ceil(n / PACKED_BIAS_TILE)
    if sparse_res.nt != expected_nt:
        raise ValueError(f"sparse_res nt={sparse_res.nt} != ceil({n} / {PACKED_BIAS_TILE})={expected_nt}")
    h_res = sparse_res.codes.shape[1]
    h_map = sparse_res.head_to_res_slot
    h_total = h_res if h_map is None else int(h_map.shape[0])
    nt = sparse_res.nt
    device = sparse_res.codes.device
    if sparse_res.k_active == 0:
        return torch.zeros((h_total, n, n), dtype=torch.float32, device=device)
    k = sparse_res.k_active
    c = sparse_res.codes[:k]
    s = sparse_res.scales[:k].float()
    c0 = (c & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    c1 = ((c >> 4) & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    q = torch.stack([c0, c1], dim=-1).reshape(k, h_res, PACKED_BIAS_TILE, PACKED_BIAS_TILE)
    tiles = q * s.unsqueeze(-1)
    grid = torch.zeros((nt * nt, h_res, PACKED_BIAS_TILE, PACKED_BIAS_TILE), dtype=torch.float32, device=device)
    slot_flat = sparse_res.slot_map.reshape(-1)
    active_pos = torch.nonzero(slot_flat >= 0, as_tuple=False).squeeze(-1)
    if active_pos.numel() > 0:
        slot_idx = slot_flat[active_pos].to(torch.long)
        grid[active_pos] = tiles[slot_idx]
    dense = grid.reshape(nt, nt, h_res, PACKED_BIAS_TILE, PACKED_BIAS_TILE).permute(2, 0, 3, 1, 4)
    dense_res = dense.reshape(h_res, nt * PACKED_BIAS_TILE, nt * PACKED_BIAS_TILE)[:, :n, :n].contiguous()
    if h_map is None:
        return dense_res
    out = torch.zeros((h_total, n, n), dtype=torch.float32, device=device)
    active_h = h_map >= 0
    if bool(active_h.any()):
        out[active_h] = dense_res.index_select(0, h_map[active_h].to(torch.long))
    return out


def unpack_local_band_residual(local_res: LocalBandResidual, n: int) -> torch.Tensor:
    """Reference FP32 dense reconstruction of GPU-resident ``16x16`` sequence-band residuals to ``[H_u2, N, N]``."""
    if not isinstance(local_res, LocalBandResidual):
        raise TypeError(f"expected LocalBandResidual, got {type(local_res).__name__}")
    _check_pos_int(n, "n")
    expected_nt = math.ceil(n / PACKED_BIAS_TILE)
    if local_res.nt != expected_nt:
        raise ValueError(f"local_res nt={local_res.nt} != ceil({n} / {PACKED_BIAS_TILE})={expected_nt}")
    h_u2 = local_res.num_heads
    nt = local_res.nt
    b = local_res.band_tiles
    bw = local_res.band_width
    dev = local_res.codes.device
    c = local_res.codes
    s = local_res.scales.float()
    c0 = (c & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    c1 = ((c >> 4) & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
    tiles = torch.stack([c0, c1], dim=-1).reshape(h_u2, nt, bw, PACKED_BIAS_TILE, PACKED_BIAS_TILE) * s.unsqueeze(-1)
    grid = torch.zeros((h_u2, nt, nt, PACKED_BIAS_TILE, PACKED_BIAS_TILE), dtype=torch.float32, device=dev)
    tq_all = torch.arange(nt, device=dev)
    for d_idx in range(bw):
        tk_all = tq_all + (d_idx - b)
        valid = (tk_all >= 0) & (tk_all < nt)
        if bool(valid.any()):
            tq_v = tq_all[valid]
            tk_v = tk_all[valid]
            grid[:, tq_v, tk_v] = tiles[:, tq_v, d_idx]
    dense = grid.permute(0, 1, 3, 2, 4).reshape(h_u2, nt * PACKED_BIAS_TILE, nt * PACKED_BIAS_TILE)
    return dense[:, :n, :n].contiguous()


def _mask_out_local_band_tiles(dense_res: torch.Tensor, n: int, band_tiles: int) -> torch.Tensor:
    """Zero out residual entries whose ``16x16`` tile coordinates satisfy ``|tk - tq| <= band_tiles``."""
    if band_tiles < 0:
        return dense_res
    t_idx = torch.arange(n, device=dense_res.device) // PACKED_BIAS_TILE
    out_band = (t_idx[:, None] - t_idx[None, :]).abs() > band_tiles
    return torch.where(out_band.unsqueeze(0), dense_res, torch.zeros_like(dense_res))


def unpack_tiered_bias(
    packed: PackedTieredBias,
    sparse_res: SparseResidualTiles | None = None,
) -> torch.Tensor:
    """Reference FP32 unpack of :class:`PackedTieredBias` (plus optional local-band / sparse residuals) to ``[H, N, N]``."""
    if not isinstance(packed, PackedTieredBias):
        raise TypeError(f"expected PackedTieredBias, got {type(packed).__name__}")
    h = packed.num_heads
    n = packed.n
    dev = packed.head_tier.device
    out = torch.empty((h, n, n), dtype=torch.float32, device=dev)
    is_int4 = packed.head_tier == BIAS_TIER_INT4
    is_u2 = ~is_int4
    if bool(is_int4.any()):
        assert packed.int4_base is not None
        i4 = unpack_int4_bias(packed.int4_base)
        out[is_int4] = i4.index_select(0, packed.head_slot[is_int4].to(torch.long))
    if bool(is_u2.any()):
        assert packed.u2_base is not None
        u2 = unpack_u2max_bias(packed.u2_base)
        out[is_u2] = u2.index_select(0, packed.head_slot[is_u2].to(torch.long))
    if packed.local_res is not None:
        out = out + unpack_local_band_residual(packed.local_res, n)
    if sparse_res is not None:
        if not isinstance(sparse_res, SparseResidualTiles):
            raise TypeError(f"expected SparseResidualTiles, got {type(sparse_res).__name__}")
        if sparse_res.codes.device != dev:
            raise ValueError("packed and sparse_res must share a device")
        if sparse_res.head_to_res_slot is not None:
            if sparse_res.head_to_res_slot.shape[0] != h:
                raise ValueError(
                    f"sparse_res head_to_res_slot len {sparse_res.head_to_res_slot.shape[0]} != packed heads {h}"
                )
        elif sparse_res.codes.shape[1] != h:
            raise ValueError(f"sparse_res heads {sparse_res.codes.shape[1]} != packed heads {h}")
        expected_nt = math.ceil(n / PACKED_BIAS_TILE)
        if sparse_res.nt != expected_nt:
            raise ValueError(f"sparse_res nt={sparse_res.nt} != ceil({n} / {PACKED_BIAS_TILE})={expected_nt}")
        if sparse_res.k_active > 0:
            sp = unpack_sparse_residual(sparse_res, n)
            if packed.local_res is not None:
                sp = _mask_out_local_band_tiles(sp, n, packed.local_res.band_tiles)
            elif bool(is_u2.any()) and packed.u2_base is not None and packed.u2_base.local_res is not None:
                sp = sp.clone()
                sp[is_u2] = _mask_out_local_band_tiles(sp[is_u2], n, packed.u2_base.local_res.band_tiles)
            out = out + sp
    return out


def unpack_u2max_bias(
    packed: PackedU2MaxBias,
    sparse_res: SparseResidualTiles | None = None,
) -> torch.Tensor:
    """Reference FP32 unpack of :class:`PackedU2MaxBias` (plus optional local-band / sparse residuals) to ``[H, N, N]``."""
    if not isinstance(packed, PackedU2MaxBias):
        raise TypeError(f"expected PackedU2MaxBias, got {type(packed).__name__}")
    h, n_pad, n4 = packed.codes.shape
    c0 = (packed.codes & 3).to(torch.float32)
    c1 = ((packed.codes >> 2) & 3).to(torch.float32)
    c2 = ((packed.codes >> 4) & 3).to(torch.float32)
    c3 = ((packed.codes >> 6) & 3).to(torch.float32)
    q = torch.stack([c0, c1, c2, c3], dim=-1).reshape(h, n_pad, (n4 * 4) // PACKED_BIAS_GROUP, PACKED_BIAS_GROUP)
    rec = (packed.hi.float().unsqueeze(-1) - q * packed.step.float().unsqueeze(-1)).reshape(h, n_pad, n_pad)
    out = rec[:, : packed.n, : packed.n].contiguous()
    if packed.local_res is not None:
        out = out + unpack_local_band_residual(packed.local_res, packed.n)
    if sparse_res is not None:
        if sparse_res.codes.device != packed.codes.device:
            raise ValueError("packed and sparse_res must share a device")
        h_map = sparse_res.head_to_res_slot
        if h_map is not None:
            if tuple(h_map.shape) != (h,):
                raise ValueError(f"sparse_res head_to_res_slot shape {tuple(h_map.shape)} != ({h},)")
        elif sparse_res.codes.shape[1] != h:
            raise ValueError(f"sparse_res heads {sparse_res.codes.shape[1]} != packed heads {h}")
        if sparse_res.k_active > 0:
            sp = unpack_sparse_residual(sparse_res, packed.n)
            if packed.local_res is not None:
                sp = _mask_out_local_band_tiles(sp, packed.n, packed.local_res.band_tiles)
            out = out + sp
    return out


# ------------------------------------------------------------------ Fused Packed-Bias FlashAttention


def _unwrap_packed_bias(
    packed_bias: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias | PackedBlockBias,
) -> tuple[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias, SparseResidualTiles | None]:
    if isinstance(packed_bias, PackedBlockBias):
        return packed_bias.base, packed_bias.sparse_res
    if isinstance(packed_bias, (PackedInt4Bias, PackedU2MaxBias, PackedTieredBias)):
        return packed_bias, None
    raise TypeError(
        "packed_bias must be PackedInt4Bias, PackedU2MaxBias, PackedTieredBias or PackedBlockBias, "
        f"got {type(packed_bias).__name__}"
    )


def packed_bias_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    packed_bias: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias | PackedBlockBias,
    key_mask: torch.Tensor | None = None,
    *,
    mask_mode: str,
    scale: float | None = None,
    mask_value: float = ADDITIVE_MASK_VALUE,
    allow_tf32: bool = False,
    rows: int = 1,
    backend: str = "torch",
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """FlashAttention on ``[B, H, N, D]`` reading a packed ``INT4`` or ``u2_max`` (+ sparse residual) bias.

    ``mask_mode`` is required and only ``"additive"`` (AF3's diffusion additive ``1e9`` mask) is implemented.
    ``rows`` in ``(1, 2, 3)`` serves ``rows`` samples per Triton CTA sharing one bias unpack; ``float32``
    requires ``rows=1`` so shared memory fits ``RTX_4090_SHARED_MEMORY``. ``backend="torch"`` unpacks in FP32
    and delegates to ``reference_attention``. ``backend="triton"`` requires CUDA (or ``TRITON_INTERPRET=1``)
    and never falls back silently.
    """
    if mask_mode != "additive":
        raise NotImplementedError(
            f"packed_bias_attention only implements mask_mode='additive', got {mask_mode!r}"
        )
    if isinstance(rows, bool) or not isinstance(rows, int) or rows not in PACKED_BIAS_ROWS:
        raise ValueError(f"rows must be one of {PACKED_BIAS_ROWS}, got {rows!r}")
    if q.ndim != 4 or k.ndim != 4 or v.ndim != 4:
        raise ValueError("q, k, v must be [B, H, N, D]")
    if k.shape != q.shape or v.shape != q.shape:
        raise ValueError(f"q, k, v must share shape [B, H, N, D], got {tuple(q.shape)}, {tuple(k.shape)}, {tuple(v.shape)}")
    if not (q.dtype == k.dtype == v.dtype) or q.dtype not in (torch.float32, torch.bfloat16, torch.float16):
        raise TypeError("q, k, v must share a float32, bfloat16 or float16 dtype")
    if q.dtype == torch.float32 and rows > 1:
        raise ValueError(f"float32 packed_bias_attention requires rows=1, got rows={rows}")
    if not (q.device == k.device == v.device):
        raise ValueError("q, k, v must share a device")

    b, h, n, d = q.shape
    base, sparse_res = _unwrap_packed_bias(packed_bias)
    if base.n != n or base.num_heads != h:
        raise ValueError(
            f"packed_bias has (H={base.num_heads}, N={base.n}), incompatible with q {tuple(q.shape)}"
        )
    base_dev = base.head_tier.device if isinstance(base, PackedTieredBias) else base.codes.device
    if base_dev != q.device:
        raise ValueError(f"packed_bias ({base_dev}) and q ({q.device}) must share a device")
    if sparse_res is not None:
        if sparse_res.codes.device != q.device:
            raise ValueError("sparse_res and q must share a device")
        res_h_ok = (
            sparse_res.head_to_res_slot.shape[0] == h
            if sparse_res.head_to_res_slot is not None
            else sparse_res.codes.shape[1] == h
        )
        if not res_h_ok or sparse_res.nt != math.ceil(n / PACKED_BIAS_TILE):
            raise ValueError("sparse_res dimensions are incompatible with q")
    if key_mask is not None:
        if key_mask.shape != (b, n):
            raise ValueError(f"key_mask must be ({b}, {n}), got {tuple(key_mask.shape)}")
        if key_mask.device != q.device:
            raise ValueError("key_mask and q must share a device")
    if out is not None:
        if out.shape != q.shape or out.dtype != q.dtype or out.device != q.device:
            raise ValueError(f"out must match q shape/dtype/device, got {tuple(out.shape)} {out.dtype} {out.device}")

    if backend == "torch":
        if isinstance(base, PackedTieredBias):
            bias = unpack_tiered_bias(base, sparse_res)
        elif isinstance(base, PackedU2MaxBias):
            bias = unpack_u2max_bias(base, sparse_res)
        else:
            bias = unpack_int4_bias(base)
            if sparse_res is not None and sparse_res.k_active > 0:
                sp = unpack_sparse_residual(sparse_res, n)
                if base.local_res is not None:
                    sp = _mask_out_local_band_tiles(sp, n, base.local_res.band_tiles)
                bias = bias + sp
        result = reference_attention(
            q,
            k,
            v,
            bias=bias[None].expand(b, h, n, n),
            key_mask=key_mask,
            scale=scale,
            mask_mode="additive",
            mask_value=mask_value,
        )
        return result if out is None else out.copy_(result)

    if backend not in ("triton", "cute"):
        raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")

    kernels = (
        cute_launcher("_packed_bias_cute", q)
        if backend == "cute"
        else triton_launcher("_packed_bias_triton", q)
    )
    eff_scale = 1.0 / math.sqrt(d) if scale is None else float(scale)
    return kernels.launch_attention(
        q,
        k,
        v,
        base,
        sparse_res,
        key_mask,
        eff_scale,
        float(mask_value),
        is_u2max=isinstance(base, PackedU2MaxBias),
        is_tiered=isinstance(base, PackedTieredBias),
        allow_tf32=allow_tf32,
        rows=rows,
        out=out,
    )
