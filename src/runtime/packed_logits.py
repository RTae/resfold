"""Packed low-bit diffusion pair-logit storage, row-band writer, and 3-way pipelined session.

Model-independent Layer 3 runtime for Gate 54 / Gate 54b / Gate 56:
  - ``"int4"``: GPU-resident signed symmetric ``INT4 (1x32)`` bases for every block (4.5 bits/entry),
    zero host memory, zero PCIe traffic, and zero host synchronization (compatible with CUDA graphs).
  - ``"u2max-3d"``: GPU-resident peak-anchored ``u2_max (1x32)`` bases (3.0 bits/entry) paired with
    pageable host ``16x16`` 4-bit INT4 residual tiles. High-noise steps (``sigma > sigma_cut``) and
    step 0 run base-only with zero PCIe; low-noise steps select active 3D-contact tiles within
    ``r_cut`` and stream only those ``K`` tiles per block through exact-size double-buffered pinned
    :class:`~src.runtime.host_grid.HostTensor` slabs overlapped with GPU attention.
"""

from __future__ import annotations

import math
from collections.abc import Iterator, Sequence

import torch
import torch.nn.functional as F

from src.kernels.constants import (
    PACKED_BIAS_BLOCK_K,
    PACKED_BIAS_GROUP,
    PACKED_BIAS_INT4_BIAS,
    PACKED_BIAS_TILE,
)
from src.kernels.packed_bias_attention import (
    BIAS_TIER_INT4,
    BIAS_TIER_U2_3D,
    BIAS_TIER_U2_ONLY,
    PackedBlockBias,
    PackedInt4Bias,
    PackedTieredBias,
    PackedU2MaxBias,
    SparseResidualTiles,
    pack_int4_bias_rows,
    pack_u2max_and_residual_rows,
    padded_size,
)
from src.runtime.host_grid import HostTensor
from src.runtime.offload_events import get_recorder

__all__ = [
    "DEFAULT_CONTACT_RADIUS",
    "DEFAULT_RES_KEEP_FRAC",
    "DEFAULT_SIGMA_CUT",
    "DEFAULT_TIER_INT4_FRAC",
    "DEFAULT_TIER_U2_3D_FRAC",
    "DYNAMIC_3D_FORMATS",
    "PACKED_LOGIT_FORMATS",
    "PackedLogitCache",
    "PackedLogitSession",
    "PackedLogitWriter",
    "build_sparse_tile_tables",
    "compute_3d_contact_tiles",
    "prune_active_tiles_by_residual",
    "rank_head_tiers",
]

DYNAMIC_3D_FORMATS = ("u2max-3d", "u2max-3d-res", "u2max-3d-tiered")
PACKED_LOGIT_FORMATS = ("int4", *DYNAMIC_3D_FORMATS)
DEFAULT_CONTACT_RADIUS = 12.0
DEFAULT_SIGMA_CUT = 16.0
DEFAULT_RES_KEEP_FRAC = 0.35
DEFAULT_TIER_INT4_FRAC = 0.15
DEFAULT_TIER_U2_3D_FRAC = 0.15
_CDIST_ROW_STRIP = 1024  # multiple of PACKED_BIAS_TILE; bounds pairwise distance peak at <= 48 MiB at N=12288


def _cuda_device(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def compute_3d_contact_tiles(
    centroids: torch.Tensor,
    valid_mask: torch.Tensor,
    *,
    r_cut: float = DEFAULT_CONTACT_RADIUS,
    tile: int = PACKED_BIAS_TILE,
) -> torch.Tensor:
    """Sorted 1D CPU ``int64`` linear indices of ``tile x tile`` tiles with any valid pair within ``r_cut``.

    Accepts ``centroids`` of shape ``(N, 3)`` or ``(S, N, 3)`` (taking the union of contacts across
    samples) and ``valid_mask`` of shape ``(N,)``. Strip-chunked along rows so peak memory stays small
    even at ``N >= 8192`` while remaining bit-identical to full pairwise ``torch.cdist``.
    """
    if centroids.ndim == 2 and centroids.shape[1] == 3:
        batched = centroids.unsqueeze(0)
    elif centroids.ndim == 3 and centroids.shape[2] == 3:
        batched = centroids
    else:
        raise ValueError(f"centroids must be (N, 3) or (S, N, 3), got {tuple(centroids.shape)}")
    n = batched.shape[1]
    if valid_mask.ndim != 1 or valid_mask.shape[0] != n:
        raise ValueError(f"valid_mask must have shape ({n},), got {tuple(valid_mask.shape)}")
    if tile <= 0 or r_cut <= 0.0:
        raise ValueError(f"tile and r_cut must be positive, got tile={tile}, r_cut={r_cut}")

    device = batched.device
    tv = valid_mask.to(device=device, dtype=torch.bool)
    if not bool(tv.any()):
        return torch.empty((0,), dtype=torch.long)

    nt = math.ceil(n / tile)
    pad_k = nt * tile - n
    strip = max(tile, (_CDIST_ROW_STRIP // tile) * tile)
    active_grid = torch.zeros((nt, nt), dtype=torch.bool, device=device)
    r_cut_f = float(r_cut)

    for s in range(batched.shape[0]):
        c_s = torch.where(tv[:, None], batched[s].float(), torch.zeros((1, 3), device=device, dtype=torch.float32))
        for r0 in range(0, n, strip):
            r1 = min(n, r0 + strip)
            n_rt = math.ceil((r1 - r0) / tile)
            pad_r = n_rt * tile - (r1 - r0)
            dist = torch.cdist(c_s[r0:r1], c_s)
            v_strip = tv[r0:r1, None] & tv[None, :]
            dist = dist.masked_fill(~v_strip, float("inf"))
            if pad_k or pad_r:
                dist = F.pad(dist, (0, pad_k, 0, pad_r), value=float("inf"))
            tile_min = dist.reshape(n_rt, tile, nt, tile).amin(dim=(1, 3))
            ti0 = r0 // tile
            active_grid[ti0 : ti0 + n_rt] |= tile_min < r_cut_f

    return torch.nonzero(active_grid.reshape(-1), as_tuple=False).squeeze(-1).to(device="cpu", dtype=torch.long)


def build_sparse_tile_tables(
    active_ids: torch.Tensor,
    *,
    nt: int,
    tile: int = PACKED_BIAS_TILE,
    block_size: int = PACKED_BIAS_BLOCK_K,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build CPU ``slot_map [NT, NT] int32`` and ``blk_has_res [ceil(NT/4), ceil(NT/4)] uint8``."""
    if nt <= 0 or tile <= 0 or block_size <= 0 or block_size % tile != 0:
        raise ValueError(f"invalid table geometry: nt={nt}, tile={tile}, block_size={block_size}")
    idx = active_ids.to(device="cpu", dtype=torch.long).reshape(-1)
    k = int(idx.numel())
    slot_flat = torch.full((nt * nt,), -1, dtype=torch.int32)
    if k > 0:
        slot_flat[idx] = torch.arange(k, dtype=torch.int32)
    slot_map = slot_flat.reshape(nt, nt).contiguous()

    sub = block_size // tile
    n_blk = math.ceil(nt / sub)
    nt_pad = n_blk * sub
    active_2d = slot_map >= 0
    if nt_pad > nt:
        active_2d = F.pad(active_2d, (0, nt_pad - nt, 0, nt_pad - nt), value=False)
    blk_has_res = active_2d.reshape(n_blk, sub, n_blk, sub).any(dim=(1, 3)).to(torch.uint8).contiguous()
    return slot_map, blk_has_res


def rank_head_tiers(
    scores_bh: Sequence[Sequence[float]],
    *,
    int4_frac: float = DEFAULT_TIER_INT4_FRAC,
    u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
) -> tuple[list[list[int]], dict[str, int]]:
    """Deterministically rank ``B x H`` heads descending into ``{2=INT4, 1=u2+3D, 0=u2_only}`` tiers."""
    num_blocks = len(scores_bh)
    if num_blocks < 1:
        raise ValueError("scores_bh must have at least 1 block")
    num_heads = len(scores_bh[0])
    if num_heads < 1:
        raise ValueError("scores_bh blocks must have at least 1 head")
    if not (0.0 <= int4_frac <= 1.0) or not (0.0 <= u2_3d_frac <= 1.0) or (int4_frac + u2_3d_frac > 1.0 + 1e-12):
        raise ValueError(
            f"tier fractions must satisfy 0 <= int4_frac ({int4_frac}), u2_3d_frac ({u2_3d_frac}) and sum <= 1.0"
        )

    flat: list[tuple[float, int, int]] = []
    for b, row in enumerate(scores_bh):
        if len(row) != num_heads:
            raise ValueError(f"block {b} has {len(row)} heads, expected {num_heads}")
        for h, val in enumerate(row):
            fv = float(val)
            if not math.isfinite(fv):
                raise ValueError(f"non-finite tier score at block={b}, head={h}")
            flat.append((fv, b, h))

    total = num_blocks * num_heads
    n_int4 = min(total, max(0, round(float(int4_frac) * total)))
    n_u2_3d = min(total - n_int4, max(0, round(float(int4_frac + u2_3d_frac) * total) - n_int4))
    flat.sort(key=lambda item: (-item[0], item[1], item[2]))

    tier_grid = [[BIAS_TIER_U2_ONLY for _ in range(num_heads)] for _ in range(num_blocks)]
    for _, b, h in flat[:n_int4]:
        tier_grid[b][h] = BIAS_TIER_INT4
    for _, b, h in flat[n_int4 : n_int4 + n_u2_3d]:
        tier_grid[b][h] = BIAS_TIER_U2_3D

    counts = {
        "int4": n_int4,
        "u2_3d": n_u2_3d,
        "u2_only": total - n_int4 - n_u2_3d,
        "total": total,
    }
    return tier_grid, counts


def prune_active_tiles_by_residual(
    active_ids: torch.Tensor,
    tile_res_max: torch.Tensor,
    *,
    keep_frac: float,
) -> torch.Tensor:
    """Keep the top ``ceil(keep_frac * len(active_ids))`` tiles from ``active_ids`` ordered by ``tile_res_max``."""
    if not (0.0 < keep_frac <= 1.0):
        raise ValueError(f"keep_frac must lie in (0, 1], got {keep_frac}")
    idx = active_ids.to(device="cpu", dtype=torch.long).reshape(-1)
    k = int(idx.numel())
    if k == 0 or keep_frac >= 1.0:
        return idx
    k_keep = max(1, min(k, math.ceil(float(keep_frac) * k)))
    if k_keep == k:
        return idx
    scores = tile_res_max.to(device="cpu", dtype=torch.float32).reshape(-1).index_select(0, idx)
    # idx is ascending; stable argsort preserves smaller tile index first on exact ties.
    top_pos = scores.argsort(dim=0, descending=True, stable=True)[:k_keep]
    return idx.index_select(0, top_pos).sort().values


class PackedLogitCache:
    """Packed pair-logit store for ``num_blocks`` transformer blocks.

    - ``"int4"``: GPU-resident :class:`PackedInt4Bias` bases only (zero host memory).
    - ``"u2max-3d"`` / ``"u2max-3d-res"``: GPU-resident :class:`PackedU2MaxBias` bases paired with
      pageable host ``16x16`` INT4 residual tiles and per-tile residual scale summaries.
    - ``"u2max-3d-tiered"``: GPU-resident :class:`PackedTieredBias` bases mixing ``INT4``, ``u2+3D``,
      and ``u2_only`` heads alongside compacted host residuals for ``u2+3D`` heads only.
    """

    def __init__(
        self,
        num_blocks: int,
        num_heads: int,
        n: int,
        fmt: str,
        device,
        bases: list[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias],
        *,
        host_res_codes: list[torch.Tensor | None] | None = None,
        host_res_scales: list[torch.Tensor | None] | None = None,
        host_tile_res_max: list[torch.Tensor | None] | None = None,
        head_to_res_slot: list[torch.Tensor | None] | None = None,
        tier_grid: list[list[int]] | None = None,
        tier_counts: dict[str, int] | None = None,
    ) -> None:
        if fmt not in PACKED_LOGIT_FORMATS:
            raise ValueError(f"fmt must be one of {PACKED_LOGIT_FORMATS}, got {fmt!r}")
        if len(bases) != num_blocks:
            raise ValueError(f"expected {num_blocks} packed bases, got {len(bases)}")
        if fmt in DYNAMIC_3D_FORMATS:
            if host_res_codes is None or host_res_scales is None:
                raise ValueError(f"{fmt} PackedLogitCache requires host_res_codes and host_res_scales")
            if len(host_res_codes) != num_blocks or len(host_res_scales) != num_blocks:
                raise ValueError("host residual lists must match num_blocks")
            for b, (c, s) in enumerate(zip(host_res_codes, host_res_scales, strict=True)):
                if (c is None) != (s is None):
                    raise ValueError(f"block {b} host_res_codes and host_res_scales must match presence")
                if fmt != "u2max-3d-tiered" and c is None:
                    raise ValueError(f"{fmt} requires non-None host residuals for block {b}")
            if host_tile_res_max is not None and len(host_tile_res_max) != num_blocks:
                raise ValueError("host_tile_res_max must match num_blocks")
            if head_to_res_slot is not None and len(head_to_res_slot) != num_blocks:
                raise ValueError("head_to_res_slot must match num_blocks")
        elif any(x is not None for x in (host_res_codes, host_res_scales, host_tile_res_max, head_to_res_slot)):
            raise ValueError("int4 PackedLogitCache takes no host residuals or head residual maps")

        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.n = int(n)
        self.nt = math.ceil(self.n / PACKED_BIAS_TILE)
        self.fmt = fmt
        self.device = _cuda_device(device)
        self.bases: list[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias] = list(bases)
        self.host_res_codes: list[torch.Tensor | None] | None = None if host_res_codes is None else list(host_res_codes)
        self.host_res_scales: list[torch.Tensor | None] | None = (
            None if host_res_scales is None else list(host_res_scales)
        )
        self.host_tile_res_max: list[torch.Tensor | None] | None = (
            None if host_tile_res_max is None else list(host_tile_res_max)
        )
        self.head_to_res_slot: list[torch.Tensor | None] | None = (
            None if head_to_res_slot is None else list(head_to_res_slot)
        )
        self.tier_grid: list[list[int]] | None = None if tier_grid is None else [list(row) for row in tier_grid]
        self.tier_counts: dict[str, int] | None = None if tier_counts is None else dict(tier_counts)
        self._pinned: list[HostTensor] = []
        self._streams: list[torch.cuda.Stream] = []
        self._closed = False

    @property
    def closed(self) -> bool:
        return self._closed

    @property
    def gpu_nbytes(self) -> int:
        return sum(b.nbytes for b in self.bases)

    @property
    def host_nbytes(self) -> int:
        if self.host_res_codes is None or self.host_res_scales is None:
            return 0
        total = 0
        for c, s in zip(self.host_res_codes, self.host_res_scales, strict=True):
            if c is not None and s is not None:
                total += int(c.nbytes + s.nbytes)
        return total

    def close(self) -> None:
        """Wait for any owned streams, unlock any owned pinned buffers, and release all references."""
        if self._closed:
            return
        for stream in self._streams:
            stream.synchronize()
        self._streams.clear()
        for host_buf in self._pinned:
            host_buf.close()
        self._pinned.clear()
        self.bases = []
        self.host_res_codes = None
        self.host_res_scales = None
        self.host_tile_res_max = None
        self.head_to_res_slot = None
        self.tier_grid = None
        self.tier_counts = None
        self._closed = True

    def __enter__(self) -> PackedLogitCache:
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class PackedLogitWriter:
    """Row-band writer populating a :class:`PackedLogitCache` without materializing dense FP32 residuals.

    Mirrors :class:`~src.runtime.host_grid.SliceWriter`: allocates the packed base buffers up front and,
    for ``"u2max-3d"`` on CUDA, double-buffers band residual packing through two small GPU staging slabs
    and two exact-size pinned :class:`~src.runtime.host_grid.HostTensor` D2H staging buffers before
    storing into pageable host memory.
    """

    def __init__(
        self,
        num_blocks: int,
        num_heads: int,
        n: int,
        fmt: str,
        device,
        *,
        band_rows: int,
        tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
        tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
        tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
    ) -> None:
        if fmt not in PACKED_LOGIT_FORMATS:
            raise ValueError(f"fmt must be one of {PACKED_LOGIT_FORMATS}, got {fmt!r}")
        if num_blocks <= 0 or num_heads <= 0 or n <= 0 or band_rows <= 0:
            raise ValueError(
                f"num_blocks, num_heads, n and band_rows must be positive, got {(num_blocks, num_heads, n, band_rows)}"
            )
        if fmt in DYNAMIC_3D_FORMATS and band_rows < n and band_rows % PACKED_BIAS_TILE != 0:
            raise ValueError(
                f"{fmt} writer needs band_rows to be a multiple of {PACKED_BIAS_TILE} (or >= n={n}), got {band_rows}"
            )
        if not (0.0 <= tier_int4_frac <= 1.0) or not (0.0 <= tier_u2_3d_frac <= 1.0) or (
            tier_int4_frac + tier_u2_3d_frac > 1.0 + 1e-12
        ):
            raise ValueError(
                f"tier fractions must satisfy 0 <= int4_frac ({tier_int4_frac}), "
                f"u2_3d_frac ({tier_u2_3d_frac}) and sum <= 1.0"
            )
        scores_list = (
            tier_scores.detach().cpu().tolist()
            if isinstance(tier_scores, torch.Tensor)
            else tier_scores
        )
        if scores_list is not None:
            if len(scores_list) != num_blocks or any(len(row) != num_heads for row in scores_list):
                raise ValueError(f"tier_scores must have shape ({num_blocks}, {num_heads})")
            for row in scores_list:
                if any(not math.isfinite(float(x)) for x in row):
                    raise ValueError("tier_scores entries must be finite")

        self.num_blocks = int(num_blocks)
        self.num_heads = int(num_heads)
        self.n = int(n)
        self.fmt = fmt
        self.device = _cuda_device(device)
        self.band_rows = int(band_rows)
        self.tier_int4_frac = float(tier_int4_frac)
        self.tier_u2_3d_frac = float(tier_u2_3d_frac)
        self.tier_scores = None if scores_list is None else [[float(x) for x in row] for row in scores_list]
        self.n_pad = padded_size(self.n, PACKED_BIAS_GROUP)
        self.nt = math.ceil(self.n / PACKED_BIAS_TILE)
        self._written = [torch.zeros(self.n, dtype=torch.bool) for _ in range(self.num_blocks)]
        self._valid_k: list[torch.Tensor | None] = [None] * self.num_blocks
        self._pack_backend: str = "torch"
        self._closed = False
        self._finished = False

        # Base GPU-resident tensors allocated once up front.
        if fmt == "int4":
            self._codes = [
                torch.zeros((self.num_heads, self.n_pad, self.n_pad // 2), dtype=torch.uint8, device=self.device)
                for _ in range(self.num_blocks)
            ]
            self._scale = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.float16,
                    device=self.device,
                )
                for _ in range(self.num_blocks)
            ]
            self._hi = self._step = None
            self._host_res_codes = self._host_res_scales = None
        else:
            self._codes = [
                torch.zeros((self.num_heads, self.n_pad, self.n_pad // 4), dtype=torch.uint8, device=self.device)
                for _ in range(self.num_blocks)
            ]
            self._hi = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for _ in range(self.num_blocks)
            ]
            self._step = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.bfloat16,
                    device=self.device,
                )
                for _ in range(self.num_blocks)
            ]
            self._scale = None
            self._host_res_codes = [
                torch.empty(
                    (self.nt * self.nt, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                    dtype=torch.uint8,
                )
                for _ in range(self.num_blocks)
            ]
            self._host_res_scales = [
                torch.empty((self.nt * self.nt, self.num_heads, PACKED_BIAS_TILE), dtype=torch.float16)
                for _ in range(self.num_blocks)
            ]

        # Double-buffered GPU + exact-size pinned D2H staging for u2max-3d on CUDA.
        self._gpu_res_codes: list[torch.Tensor] = []
        self._gpu_res_scales: list[torch.Tensor] = []
        self._pin_res_codes: list[HostTensor] = []
        self._pin_res_scales: list[HostTensor] = []
        self._store_stream: torch.cuda.Stream | None = None
        self._d2h_done: list[torch.cuda.Event | None] = [None, None]
        self._pending: list[tuple[int, int, int, int] | None] = [None, None]
        self._next_slot = 0

        if self.fmt in DYNAMIC_3D_FORMATS and self.device.type == "cuda":
            max_row_tiles = math.ceil(min(self.band_rows, self.n) / PACKED_BIAS_TILE)
            self._max_band_tiles = max(1, max_row_tiles * self.nt)
            code_elems = self._max_band_tiles * self.num_heads * PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2)
            scale_elems = self._max_band_tiles * self.num_heads * PACKED_BIAS_TILE
            try:
                for _ in range(2):
                    self._pin_res_codes.append(HostTensor(code_elems, torch.uint8, pin=True))
                    self._pin_res_scales.append(HostTensor(scale_elems, torch.float16, pin=True))
                    gc = torch.empty(
                        (self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                        dtype=torch.uint8,
                        device=self.device,
                    )
                    gs = torch.empty(
                        (self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE),
                        dtype=torch.float16,
                        device=self.device,
                    )
                    self._gpu_res_codes.append(gc)
                    self._gpu_res_scales.append(gs)
                self._store_stream = self._pin_res_codes[0].stream("store", self.device)
                for gc, gs in zip(self._gpu_res_codes, self._gpu_res_scales, strict=True):
                    gc.record_stream(self._store_stream)
                    gs.record_stream(self._store_stream)
            except BaseException:
                self.close()
                raise
        else:
            self._max_band_tiles = 0

    def _flush_slot(self, slot: int) -> None:
        pending = self._pending[slot]
        if pending is None:
            return
        done = self._d2h_done[slot]
        if done is not None:
            done.synchronize()
            self._d2h_done[slot] = None
        blk_idx, t0, t1, n_tiles = pending
        pin_c = self._pin_res_codes[slot].data.view(
            self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2
        )
        pin_s = self._pin_res_scales[slot].data.view(self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE)
        assert self._host_res_codes is not None and self._host_res_scales is not None
        self._host_res_codes[blk_idx][t0:t1].copy_(pin_c[:n_tiles])
        self._host_res_scales[blk_idx][t0:t1].copy_(pin_s[:n_tiles])
        self._pending[slot] = None

    def write_band(
        self,
        block_idx: int,
        row_start: int,
        bias_rows: torch.Tensor,
        *,
        valid_k: torch.Tensor | None = None,
        backend: str = "torch",
    ) -> None:
        """Pack one row band ``bias_rows [H, R, N]`` of block ``block_idx`` starting at ``row_start``."""
        if self._closed or self._finished:
            raise RuntimeError("PackedLogitWriter is already finished or closed")
        if not 0 <= block_idx < self.num_blocks:
            raise ValueError(f"block_idx {block_idx} out of range [0, {self.num_blocks})")
        if bias_rows.ndim != 3 or bias_rows.shape[0] != self.num_heads or bias_rows.shape[2] != self.n:
            raise ValueError(
                f"bias_rows must be ({self.num_heads}, R, {self.n}), got {tuple(bias_rows.shape)}"
            )
        r = bias_rows.shape[1]
        row_stop = row_start + r
        if row_start < 0 or row_stop > self.n:
            raise ValueError(f"band [{row_start}, {row_stop}) outside [0, {self.n})")
        self._pack_backend = backend

        if self.fmt == "int4":
            assert self._scale is not None
            pack_int4_bias_rows(
                bias_rows,
                self._codes[block_idx],
                self._scale[block_idx],
                row_start,
                valid_k=valid_k,
                backend=backend,
            )
            self._written[block_idx][row_start:row_stop] = True
            return

        if valid_k is not None and self._valid_k[block_idx] is None:
            self._valid_k[block_idx] = valid_k.detach().to(device=self.device, dtype=torch.bool).clone()

        assert self._hi is not None and self._step is not None
        assert self._host_res_codes is not None and self._host_res_scales is not None
        if row_start % PACKED_BIAS_TILE != 0:
            raise ValueError(f"{self.fmt} row_start must be a multiple of {PACKED_BIAS_TILE}, got {row_start}")
        if row_stop % PACKED_BIAS_TILE != 0 and row_stop != self.n:
            raise ValueError(
                f"{self.fmt} row_stop ({row_stop}) must be a multiple of {PACKED_BIAS_TILE} or equal to N ({self.n})"
            )
        ti0 = row_start // PACKED_BIAS_TILE
        n_row_tiles = math.ceil(r / PACKED_BIAS_TILE)
        n_tiles = n_row_tiles * self.nt
        t0 = ti0 * self.nt
        t1 = t0 + n_tiles

        if self.device.type != "cuda":
            pack_u2max_and_residual_rows(
                bias_rows,
                self._codes[block_idx],
                self._hi[block_idx],
                self._step[block_idx],
                self._host_res_codes[block_idx][t0:t1],
                self._host_res_scales[block_idx][t0:t1],
                row_start,
                valid_k=valid_k,
                backend=backend,
            )
            self._written[block_idx][row_start:row_stop] = True
            return

        if n_tiles > self._max_band_tiles:
            raise ValueError(f"band tiles {n_tiles} exceed writer staging capacity {self._max_band_tiles}")
        slot = self._next_slot & 1
        self._next_slot += 1
        self._flush_slot(slot)

        current = torch.cuda.current_stream(self.device)
        assert self._store_stream is not None
        gpu_c = self._gpu_res_codes[slot][:n_tiles]
        gpu_s = self._gpu_res_scales[slot][:n_tiles]
        pack_u2max_and_residual_rows(
            bias_rows,
            self._codes[block_idx],
            self._hi[block_idx],
            self._step[block_idx],
            gpu_c,
            gpu_s,
            row_start,
            valid_k=valid_k,
            backend=backend,
        )
        pin_c = self._pin_res_codes[slot].data.view(
            self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2
        )[:n_tiles]
        pin_s = self._pin_res_scales[slot].data.view(self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE)[:n_tiles]

        self._store_stream.wait_stream(current)
        recorder = get_recorder()
        if recorder is not None and _capturing():
            recorder = None
        with torch.cuda.device(self.device), torch.cuda.stream(self._store_stream):
            if recorder is not None:
                start_ev = recorder.event(self._store_stream)
            pin_c.copy_(gpu_c, non_blocking=True)
            pin_s.copy_(gpu_s, non_blocking=True)
            done = torch.cuda.Event()
            done.record(self._store_stream)
            if recorder is not None:
                recorder.copy(
                    "store",
                    start_ev,
                    recorder.event(self._store_stream),
                    int(gpu_c.nbytes + gpu_s.nbytes),
                    item="slice",
                )
        self._d2h_done[slot] = done
        self._pending[slot] = (block_idx, t0, t1, n_tiles)
        self._written[block_idx][row_start:row_stop] = True

    def _release_staging(self) -> None:
        if self._store_stream is not None:
            self._store_stream.synchronize()
            self._store_stream = None
        for buf in self._pin_res_codes:
            buf.close()
        for buf in self._pin_res_scales:
            buf.close()
        self._pin_res_codes.clear()
        self._pin_res_scales.clear()
        self._gpu_res_codes.clear()
        self._gpu_res_scales.clear()
        self._d2h_done = [None, None]
        self._pending = [None, None]

    def _repack_int4_heads_banded(
        self,
        i4_heads: list[int],
        u2_codes_b: torch.Tensor,
        u2_hi_b: torch.Tensor,
        u2_step_b: torch.Tensor,
        hres_c: torch.Tensor,
        hres_s: torch.Tensor,
        valid_k: torch.Tensor | None,
    ) -> PackedInt4Bias:
        """Reconstruct ``u2_max + INT4 residual`` band-by-band for ``i4_heads`` only and pack into ``PackedInt4Bias``."""
        h_i4 = len(i4_heads)
        idx_cpu = torch.tensor(i4_heads, dtype=torch.long)
        idx_dev = idx_cpu.to(self.device)
        sub_c = u2_codes_b.index_select(0, idx_dev)
        sub_hi = u2_hi_b.index_select(0, idx_dev)
        sub_st = u2_step_b.index_select(0, idx_dev)

        out_codes = torch.zeros((h_i4, self.n_pad, self.n_pad // 2), dtype=torch.uint8, device=self.device)
        out_scale = torch.zeros(
            (h_i4, self.n_pad, self.n_pad // PACKED_BIAS_GROUP), dtype=torch.float16, device=self.device
        )
        chunk = min(
            self.n,
            max(PACKED_BIAS_TILE, (self.band_rows // PACKED_BIAS_TILE) * PACKED_BIAS_TILE),
        )
        ng = self.n_pad // PACKED_BIAS_GROUP
        pack_backend = self._pack_backend

        for r0 in range(0, self.n, chunk):
            r1 = min(self.n, r0 + chunk)
            r = r1 - r0
            ti0 = r0 // PACKED_BIAS_TILE
            ti1 = math.ceil(r1 / PACKED_BIAS_TILE)
            n_rt = ti1 - ti0
            t0, t1 = ti0 * self.nt, ti1 * self.nt

            c_band = sub_c[:, r0:r1, :]
            q = torch.stack(
                [
                    (c_band & 3).to(torch.float32),
                    ((c_band >> 2) & 3).to(torch.float32),
                    ((c_band >> 4) & 3).to(torch.float32),
                    ((c_band >> 6) & 3).to(torch.float32),
                ],
                dim=-1,
            ).reshape(h_i4, r, ng, PACKED_BIAS_GROUP)
            hi_f = sub_hi[:, r0:r1, :].float().unsqueeze(-1)
            st_f = sub_st[:, r0:r1, :].float().unsqueeze(-1)
            u2_rec = (hi_f - q * st_f).reshape(h_i4, r, self.n_pad)[:, :, :self.n]

            rc = hres_c[t0:t1].index_select(1, idx_cpu).to(self.device)
            rs = hres_s[t0:t1].index_select(1, idx_cpu).to(self.device).float()
            rq0 = (rc & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
            rq1 = ((rc >> 4) & 15).to(torch.float32) - float(PACKED_BIAS_INT4_BIAS)
            rtiles = torch.stack([rq0, rq1], dim=-1).reshape(
                n_rt, self.nt, h_i4, PACKED_BIAS_TILE, PACKED_BIAS_TILE
            ) * rs.reshape(n_rt, self.nt, h_i4, PACKED_BIAS_TILE, 1)
            res_rec = (
                rtiles.permute(2, 0, 3, 1, 4)
                .reshape(h_i4, n_rt * PACKED_BIAS_TILE, self.nt * PACKED_BIAS_TILE)[:, :r, :self.n]
            )
            band_bf16 = (u2_rec + res_rec).to(torch.bfloat16).contiguous()
            pack_int4_bias_rows(band_bf16, out_codes, out_scale, r0, valid_k=valid_k, backend=pack_backend)
        return PackedInt4Bias(codes=out_codes, scale=out_scale, n=self.n)

    def finish(self) -> PackedLogitCache:
        """Finalize pending copies, verify every row of every block was written, and return :class:`PackedLogitCache`."""
        if self._closed or self._finished:
            raise RuntimeError("PackedLogitWriter is already finished or closed")
        try:
            for slot in (0, 1):
                self._flush_slot(slot)
            self._release_staging()
            for blk_idx, mask in enumerate(self._written):
                if not bool(mask.all()):
                    missing = int((~mask).sum().item())
                    raise ValueError(f"block {blk_idx} is incomplete: {missing} of {self.n} rows were not written")
            if self.fmt == "int4":
                assert self._scale is not None
                bases: list[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias] = [
                    PackedInt4Bias(codes=c, scale=s, n=self.n)
                    for c, s in zip(self._codes, self._scale, strict=True)
                ]
                cache = PackedLogitCache(self.num_blocks, self.num_heads, self.n, self.fmt, self.device, bases)
            elif self.fmt in ("u2max-3d", "u2max-3d-res"):
                assert self._hi is not None and self._step is not None
                assert self._host_res_codes is not None and self._host_res_scales is not None
                bases = [
                    PackedU2MaxBias(codes=c, hi=h, step=st, n=self.n)
                    for c, h, st in zip(self._codes, self._hi, self._step, strict=True)
                ]
                tile_res_max: list[torch.Tensor | None] = [
                    sc.amax(dim=(1, 2)).contiguous() for sc in self._host_res_scales
                ]
                cache = PackedLogitCache(
                    self.num_blocks,
                    self.num_heads,
                    self.n,
                    self.fmt,
                    self.device,
                    bases,
                    host_res_codes=self._host_res_codes,
                    host_res_scales=self._host_res_scales,
                    host_tile_res_max=tile_res_max,
                )
            else:
                assert self._hi is not None and self._step is not None
                assert self._host_res_codes is not None and self._host_res_scales is not None
                if self.tier_scores is not None:
                    scores = self.tier_scores
                else:
                    scores = [
                        [float(sc[:, h, :].float().pow(2).mean().item()) for h in range(self.num_heads)]
                        for sc in self._host_res_scales
                    ]
                tier_grid, tier_counts = rank_head_tiers(
                    scores, int4_frac=self.tier_int4_frac, u2_3d_frac=self.tier_u2_3d_frac
                )
                tiered_bases: list[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias] = []
                compact_codes: list[torch.Tensor | None] = []
                compact_scales: list[torch.Tensor | None] = []
                tile_res_max_t: list[torch.Tensor | None] = []
                head_maps: list[torch.Tensor | None] = []

                for b in range(self.num_blocks):
                    row_tiers = tier_grid[b]
                    i4_heads = [h for h, t in enumerate(row_tiers) if t == BIAS_TIER_INT4]
                    u2_heads = [h for h, t in enumerate(row_tiers) if t != BIAS_TIER_INT4]
                    res_heads = [h for h, t in enumerate(row_tiers) if t == BIAS_TIER_U2_3D]

                    u2_codes_b = self._codes[b]
                    u2_hi_b = self._hi[b]
                    u2_step_b = self._step[b]
                    hres_c = self._host_res_codes[b]
                    hres_s = self._host_res_scales[b]
                    # Drop full-head references immediately after aliasing so block b frees incrementally.
                    self._codes[b] = None  # type: ignore[call-overload]
                    self._hi[b] = None  # type: ignore[call-overload]
                    self._step[b] = None  # type: ignore[call-overload]
                    self._host_res_codes[b] = None  # type: ignore[call-overload]
                    self._host_res_scales[b] = None  # type: ignore[call-overload]

                    i4_base = (
                        self._repack_int4_heads_banded(
                            i4_heads, u2_codes_b, u2_hi_b, u2_step_b, hres_c, hres_s, self._valid_k[b]
                        )
                        if i4_heads
                        else None
                    )
                    if u2_heads:
                        u2_idx = torch.tensor(u2_heads, dtype=torch.long, device=self.device)
                        u2_base: PackedU2MaxBias | None = PackedU2MaxBias(
                            codes=u2_codes_b.index_select(0, u2_idx).contiguous(),
                            hi=u2_hi_b.index_select(0, u2_idx).contiguous(),
                            step=u2_step_b.index_select(0, u2_idx).contiguous(),
                            n=self.n,
                        )
                    else:
                        u2_base = None
                    del u2_codes_b, u2_hi_b, u2_step_b

                    u2_slot_of = {h: i for i, h in enumerate(u2_heads)}
                    i4_slot_of = {h: i for i, h in enumerate(i4_heads)}
                    head_tier_t = torch.tensor(row_tiers, dtype=torch.uint8, device=self.device)
                    head_slot_t = torch.tensor(
                        [i4_slot_of[h] if row_tiers[h] == BIAS_TIER_INT4 else u2_slot_of[h] for h in range(self.num_heads)],
                        dtype=torch.int32,
                        device=self.device,
                    )
                    tiered_bases.append(
                        PackedTieredBias(
                            u2_base=u2_base,
                            int4_base=i4_base,
                            head_tier=head_tier_t,
                            head_slot=head_slot_t,
                            n=self.n,
                        )
                    )

                    if res_heads:
                        res_idx_cpu = torch.tensor(res_heads, dtype=torch.long)
                        c_sub = hres_c.index_select(1, res_idx_cpu).contiguous()
                        s_sub = hres_s.index_select(1, res_idx_cpu).contiguous()
                        rmax = s_sub.amax(dim=(1, 2)).contiguous()
                        res_slot_of = {h: i for i, h in enumerate(res_heads)}
                        hmap = torch.tensor(
                            [res_slot_of.get(h, -1) for h in range(self.num_heads)],
                            dtype=torch.int32,
                            device=self.device,
                        )
                    else:
                        c_sub = s_sub = rmax = hmap = None
                    del hres_c, hres_s
                    compact_codes.append(c_sub)
                    compact_scales.append(s_sub)
                    tile_res_max_t.append(rmax)
                    head_maps.append(hmap)

                cache = PackedLogitCache(
                    self.num_blocks,
                    self.num_heads,
                    self.n,
                    self.fmt,
                    self.device,
                    tiered_bases,
                    host_res_codes=compact_codes,
                    host_res_scales=compact_scales,
                    host_tile_res_max=tile_res_max_t,
                    head_to_res_slot=head_maps,
                    tier_grid=tier_grid,
                    tier_counts=tier_counts,
                )
        except BaseException:
            self.close()
            raise
        self._finished = True
        self._codes = []
        self._scale = self._hi = self._step = None
        self._host_res_codes = self._host_res_scales = None
        self._valid_k = []
        return cache

    def close(self) -> None:
        """Abort or release temporary staging and any unreturned buffers. Idempotent."""
        if self._closed:
            return
        self._release_staging()
        self._codes = []
        self._scale = self._hi = self._step = None
        self._host_res_codes = self._host_res_scales = None
        self._valid_k = []
        self._closed = True

    def __enter__(self) -> PackedLogitWriter:
        return self

    def __exit__(self, *exc) -> None:
        if not self._finished:
            self.close()


class PackedLogitSession:
    """Per-sampling-run session streaming :class:`PackedBlockBias` objects per block from :class:`PackedLogitCache`.

    - ``"int4"``: yields fixed GPU-resident :class:`PackedBlockBias` objects with zero host work or
      stream synchronization (compatible with CUDA graph capture).
    - ``"u2max-3d"``, ``"u2max-3d-res"``, ``"u2max-3d-tiered"``: skip residuals on step 0 or when
      ``sigma > sigma_cut``; on low-noise steps select active 3D-contact tiles within ``r_cut`` (with
      optional residual magnitude pruning via ``res_keep_frac``) and stage per-block residuals over
      exact-size double-buffered pinned slabs on CUDA.
    """

    def __init__(
        self,
        cache: PackedLogitCache,
        *,
        r_cut: float = DEFAULT_CONTACT_RADIUS,
        sigma_cut: float = DEFAULT_SIGMA_CUT,
        res_keep_frac: float | None = None,
        tile: int = PACKED_BIAS_TILE,
    ) -> None:
        if cache.closed:
            raise RuntimeError("cannot open PackedLogitSession on a closed PackedLogitCache")
        if r_cut <= 0.0:
            raise ValueError(f"r_cut must be positive, got {r_cut}")
        if tile != PACKED_BIAS_TILE:
            raise ValueError(f"tile must be {PACKED_BIAS_TILE}, got {tile}")
        eff_keep = (
            DEFAULT_RES_KEEP_FRAC if cache.fmt == "u2max-3d-res" else 1.0
        ) if res_keep_frac is None else float(res_keep_frac)
        if not (0.0 < eff_keep <= 1.0):
            raise ValueError(f"res_keep_frac must lie in (0, 1], got {eff_keep}")

        self.cache = cache
        self.r_cut = float(r_cut)
        self.sigma_cut = float(sigma_cut)
        self.res_keep_frac = eff_keep
        self.tile = int(tile)
        self._closed = False
        self._prev_centroids: dict[int, torch.Tensor] = {}
        self._valid_mask: torch.Tensor | None = None

        self._steps_total = 0
        self._steps_with_res = 0
        self._active_tile_frac_sum = 0.0
        self._pcie_h2d_bytes = 0

        # Static block wrappers for int4 (zero dynamic state, safe under CUDA graph capture).
        self._static_blocks: tuple[PackedBlockBias, ...] = (
            tuple(PackedBlockBias(base, None) for base in cache.bases) if cache.fmt == "int4" else ()
        )

        # Lazy double-buffered CUDA staging resources for dynamic 3D formats.
        self._load_stream: torch.cuda.Stream | None = None
        self._pin_slots: list[HostTensor] = []
        self._pin_blks: list[HostTensor] = []
        self._gpu_slots: list[torch.Tensor] = []
        self._gpu_blks: list[torch.Tensor] = []

        self._unit_cap = 0  # max (k_active * h_res) capacity in 16x16 tiles
        self._pin_codes: list[HostTensor] = []
        self._pin_scales: list[HostTensor] = []
        self._gpu_codes: list[torch.Tensor] = []
        self._gpu_scales: list[torch.Tensor] = []
        self._pin_free: list[torch.cuda.Event | None] = [None, None]

    @property
    def closed(self) -> bool:
        return self._closed

    def telemetry(self) -> dict[str, object]:
        """Return compact session execution & bandwidth telemetry."""
        return {
            "fmt": self.cache.fmt,
            "steps_total": int(self._steps_total),
            "steps_with_res": int(self._steps_with_res),
            "mean_active_tile_frac": (
                round(self._active_tile_frac_sum / self._steps_with_res, 6)
                if self._steps_with_res > 0
                else 0.0
            ),
            "pcie_h2d_bytes": int(self._pcie_h2d_bytes),
            "gpu_base_nbytes": int(self.cache.gpu_nbytes),
            "host_res_nbytes": int(self.cache.host_nbytes),
            "tier_counts": None if self.cache.tier_counts is None else dict(self.cache.tier_counts),
        }

    def update_centroids(self, centroids: torch.Tensor, valid_mask: torch.Tensor, *, slot: int = 0) -> None:
        """Record denoised 3D token centroids ``(N, 3)`` or ``(S, N, 3)`` for the next step's contact selection."""
        if self._closed:
            raise RuntimeError("PackedLogitSession is closed")
        if centroids.ndim not in (2, 3) or centroids.shape[-1] != 3 or centroids.shape[-2] != self.cache.n:
            raise ValueError(
                f"centroids must have shape ({self.cache.n}, 3) or (S, {self.cache.n}, 3), got {tuple(centroids.shape)}"
            )
        if valid_mask.ndim != 1 or valid_mask.shape[0] != self.cache.n:
            raise ValueError(f"valid_mask must have shape ({self.cache.n},), got {tuple(valid_mask.shape)}")
        self._prev_centroids[slot] = centroids.detach()
        self._valid_mask = valid_mask.detach().to(dtype=torch.bool)

    def active_tiles_for_step(
        self,
        sigma: float | torch.Tensor,
        *,
        slot: int = 0,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None:
        """Return ``(active_ids, slot_map_cpu, blk_has_res_cpu)`` on low-noise steps with prior centroids, else None."""
        if self._closed:
            raise RuntimeError("PackedLogitSession is closed")
        if self.cache.fmt not in DYNAMIC_3D_FORMATS:
            return None
        sigma_val = float(sigma.item()) if isinstance(sigma, torch.Tensor) else float(sigma)
        if sigma_val > self.sigma_cut or slot not in self._prev_centroids or self._valid_mask is None:
            return None
        active_ids = compute_3d_contact_tiles(
            self._prev_centroids[slot], self._valid_mask, r_cut=self.r_cut, tile=self.tile
        )
        slot_cpu, blk_cpu = build_sparse_tile_tables(active_ids, nt=self.cache.nt, tile=self.tile)
        return active_ids, slot_cpu, blk_cpu

    def _ensure_cuda_tables(self) -> None:
        if self._pin_slots:
            return
        nt = self.cache.nt
        n_blk = math.ceil(nt / (PACKED_BIAS_BLOCK_K // PACKED_BIAS_TILE))
        dev = self.cache.device
        slot0 = HostTensor(nt * nt, torch.int32, pin=True)
        self._load_stream = slot0.stream("load", dev)
        self._pin_slots = [slot0, HostTensor(nt * nt, torch.int32, pin=True)]
        self._pin_blks = [HostTensor(n_blk * n_blk, torch.uint8, pin=True) for _ in range(2)]
        for _ in range(2):
            gs = torch.empty((nt, nt), dtype=torch.int32, device=dev)
            gb = torch.empty((n_blk, n_blk), dtype=torch.uint8, device=dev)
            gs.record_stream(self._load_stream)
            gb.record_stream(self._load_stream)
            self._gpu_slots.append(gs)
            self._gpu_blks.append(gb)

    def _ensure_cuda_slabs(self, units_need: int) -> None:
        u_alloc = max(units_need, 1)
        if self._unit_cap >= u_alloc:
            return
        # Synchronize before replacing existing pinned slabs so no in-flight H2D reads freed pages.
        if self._load_stream is not None:
            self._load_stream.synchronize()
        if self._gpu_codes:
            torch.cuda.current_stream(self.cache.device).synchronize()
        for buf in self._pin_codes:
            buf.close()
        for buf in self._pin_scales:
            buf.close()
        self._pin_codes.clear()
        self._pin_scales.clear()
        self._gpu_codes.clear()
        self._gpu_scales.clear()
        self._pin_free = [None, None]
        self._unit_cap = 0

        max_units = max(1, self.cache.nt * self.cache.nt * self.cache.num_heads)
        new_cap = min(max_units, max(u_alloc, int(u_alloc * 1.25) + 32))
        dev = self.cache.device
        code_elems = new_cap * PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2)
        scale_elems = new_cap * PACKED_BIAS_TILE
        assert self._load_stream is not None
        for _ in range(2):
            self._pin_codes.append(HostTensor(code_elems, torch.uint8, pin=True))
            self._pin_scales.append(HostTensor(scale_elems, torch.float16, pin=True))
            gc = torch.empty((new_cap, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), dtype=torch.uint8, device=dev)
            gs = torch.empty((new_cap, PACKED_BIAS_TILE), dtype=torch.float16, device=dev)
            gc.record_stream(self._load_stream)
            gs.record_stream(self._load_stream)
            self._gpu_codes.append(gc)
            self._gpu_scales.append(gs)
        self._unit_cap = new_cap

    def blocks_for_step(self, sigma: float | torch.Tensor, *, slot: int = 0) -> Iterator[PackedBlockBias]:
        """Return an iterator yielding one :class:`PackedBlockBias` per transformer block for this step."""
        if self._closed:
            raise RuntimeError("PackedLogitSession is closed")
        if self.cache.closed:
            raise RuntimeError("PackedLogitCache is closed")
        if self.cache.fmt == "int4":
            self._steps_total += 1
            return iter(self._static_blocks)
        return self._iter_u2max_blocks(sigma, slot=slot)

    def _iter_u2max_blocks(self, sigma: float | torch.Tensor, *, slot: int = 0) -> Iterator[PackedBlockBias]:
        self._steps_total += 1
        tables = self.active_tiles_for_step(sigma, slot=slot)
        if tables is None:
            for base in self.cache.bases:
                yield PackedBlockBias(base, None)
            return

        active_3d, base_slot_cpu, base_blk_cpu = tables
        k_3d = int(active_3d.numel())
        if k_3d == 0:
            for base in self.cache.bases:
                yield PackedBlockBias(base, None)
            return

        assert self.cache.host_res_codes is not None and self.cache.host_res_scales is not None
        host_codes = self.cache.host_res_codes
        host_scales = self.cache.host_res_scales
        host_res_max = self.cache.host_tile_res_max
        head_maps = self.cache.head_to_res_slot
        num_blocks = len(self.cache.bases)
        nt = self.cache.nt

        blk_active_ids: list[torch.Tensor | None] = [None] * num_blocks
        blk_slot_cpu: list[torch.Tensor | None] = [None] * num_blocks
        blk_has_cpu: list[torch.Tensor | None] = [None] * num_blocks
        active_indices: list[int] = []
        active_bh_tiles = 0
        max_units = 0

        for b in range(num_blocks):
            hc_b = host_codes[b]
            if hc_b is None:
                continue
            h_res_b = int(hc_b.shape[1])
            if self.res_keep_frac < 1.0 and host_res_max is not None and host_res_max[b] is not None:
                ids_b = prune_active_tiles_by_residual(active_3d, host_res_max[b], keep_frac=self.res_keep_frac)
                sc_b, bh_b = build_sparse_tile_tables(ids_b, nt=nt, tile=self.tile)
            else:
                ids_b = active_3d
                sc_b, bh_b = base_slot_cpu, base_blk_cpu
            k_b = int(ids_b.numel())
            if k_b == 0:
                continue
            blk_active_ids[b] = ids_b
            blk_slot_cpu[b] = sc_b
            blk_has_cpu[b] = bh_b
            active_indices.append(b)
            active_bh_tiles += k_b * h_res_b
            max_units = max(max_units, k_b * h_res_b)

        if not active_indices:
            for base in self.cache.bases:
                yield PackedBlockBias(base, None)
            return

        self._steps_with_res += 1
        total_bh_tiles = max(1, num_blocks * self.cache.num_heads * nt * nt)
        self._active_tile_frac_sum += active_bh_tiles / float(total_bh_tiles)

        if self.cache.device.type != "cuda":
            for blk_idx, base in enumerate(self.cache.bases):
                ids_b = blk_active_ids[blk_idx]
                hc_b = host_codes[blk_idx]
                hs_b = host_scales[blk_idx]
                if ids_b is None or hc_b is None or hs_b is None:
                    yield PackedBlockBias(base, None)
                    continue
                sc_b = blk_slot_cpu[blk_idx]
                bh_b = blk_has_cpu[blk_idx]
                assert sc_b is not None and bh_b is not None
                codes_slab = hc_b.index_select(0, ids_b).contiguous()
                scales_slab = hs_b.index_select(0, ids_b).contiguous()
                self._pcie_h2d_bytes += int(codes_slab.nbytes + scales_slab.nbytes)
                hmap = None if head_maps is None else head_maps[blk_idx]
                sp = SparseResidualTiles(
                    codes=codes_slab,
                    scales=scales_slab,
                    slot_map=sc_b,
                    blk_has_res=bh_b,
                    k_active=int(ids_b.numel()),
                    nt=nt,
                    head_to_res_slot=hmap,
                )
                yield PackedBlockBias(base, sp)
            return

        # CUDA 3-way pipeline: CPU index_select -> pinned HostTensor -> async H2D -> GPU attention.
        self._ensure_cuda_tables()
        self._ensure_cuda_slabs(max_units)
        assert self._load_stream is not None
        assert len(self._pin_slots) == 2 and len(self._gpu_slots) == 2

        dev = self.cache.device
        n_blk = base_blk_cpu.shape[0]
        compute_stream = torch.cuda.current_stream(dev)
        load_stream = self._load_stream
        recorder = get_recorder()
        if recorder is not None and _capturing():
            recorder = None

        step_start = torch.cuda.Event()
        step_start.record(compute_stream)
        gpu_free: list[torch.cuda.Event] = [step_start, step_start]
        copy_done: list[torch.cuda.Event | None] = [None, None]
        staged_shape: list[tuple[int, int] | None] = [None, None]

        def _stage(blk_i: int, buf_slot: int) -> None:
            ids_b = blk_active_ids[blk_i]
            hc_b = host_codes[blk_i]
            hs_b = host_scales[blk_i]
            sc_b = blk_slot_cpu[blk_i]
            bh_b = blk_has_cpu[blk_i]
            assert ids_b is not None and hc_b is not None and hs_b is not None
            assert sc_b is not None and bh_b is not None

            prev_pin = self._pin_free[buf_slot]
            if prev_pin is not None:
                prev_pin.synchronize()

            k_b = int(ids_b.numel())
            h_res_b = int(hc_b.shape[1])
            units = k_b * h_res_b

            pin_slot_v = self._pin_slots[buf_slot].data.view(nt, nt)
            pin_blk_v = self._pin_blks[buf_slot].data.view(n_blk, n_blk)
            pin_slot_v.copy_(sc_b)
            pin_blk_v.copy_(bh_b)

            pin_c = self._pin_codes[buf_slot].data[: units * PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2)].view(
                k_b, h_res_b, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2
            )
            pin_s = self._pin_scales[buf_slot].data[: units * PACKED_BIAS_TILE].view(k_b, h_res_b, PACKED_BIAS_TILE)
            torch.index_select(hc_b, 0, ids_b, out=pin_c)
            torch.index_select(hs_b, 0, ids_b, out=pin_s)

            gpu_c = self._gpu_codes[buf_slot][:units].view(k_b, h_res_b, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2)
            gpu_s = self._gpu_scales[buf_slot][:units].view(k_b, h_res_b, PACKED_BIAS_TILE)
            self._pcie_h2d_bytes += int(pin_c.nbytes + pin_s.nbytes)

            with torch.cuda.device(dev), torch.cuda.stream(load_stream):
                load_stream.wait_event(gpu_free[buf_slot])
                if recorder is not None:
                    c_start = recorder.event(load_stream)
                self._gpu_slots[buf_slot].copy_(pin_slot_v, non_blocking=True)
                self._gpu_blks[buf_slot].copy_(pin_blk_v, non_blocking=True)
                gpu_c.copy_(pin_c, non_blocking=True)
                gpu_s.copy_(pin_s, non_blocking=True)
                done = torch.cuda.Event()
                done.record(load_stream)
                if recorder is not None:
                    recorder.copy(
                        "load",
                        c_start,
                        recorder.event(load_stream),
                        int(pin_c.nbytes + pin_s.nbytes + self._gpu_slots[buf_slot].nbytes + self._gpu_blks[buf_slot].nbytes),
                        item="slice",
                    )
            self._pin_free[buf_slot] = done
            copy_done[buf_slot] = done
            staged_shape[buf_slot] = (k_b, h_res_b)

        try:
            active_pos = 0
            _stage(active_indices[0], 0)
            for blk_idx, base in enumerate(self.cache.bases):
                if active_pos >= len(active_indices) or blk_idx != active_indices[active_pos]:
                    yield PackedBlockBias(base, None)
                    continue
                cur = active_pos & 1
                nxt = cur ^ 1
                assert copy_done[cur] is not None and staged_shape[cur] is not None
                compute_stream.wait_event(copy_done[cur])
                k_b, h_res_b = staged_shape[cur]
                units = k_b * h_res_b
                hmap = None if head_maps is None else head_maps[blk_idx]
                sp_gpu = SparseResidualTiles(
                    codes=self._gpu_codes[cur][:units].view(k_b, h_res_b, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                    scales=self._gpu_scales[cur][:units].view(k_b, h_res_b, PACKED_BIAS_TILE),
                    slot_map=self._gpu_slots[cur],
                    blk_has_res=self._gpu_blks[cur],
                    k_active=k_b,
                    nt=nt,
                    head_to_res_slot=hmap,
                )
                yield PackedBlockBias(base, sp_gpu)
                used = torch.cuda.Event()
                used.record(compute_stream)
                gpu_free[cur] = used
                active_pos += 1
                if active_pos < len(active_indices):
                    _stage(active_indices[active_pos], nxt)
        finally:
            compute_stream.wait_stream(load_stream)

    def close(self) -> None:
        """Synchronize streams, unlock and close all owned pinned staging slabs, and drop GPU buffers."""
        if self._closed:
            return
        if self._load_stream is not None:
            self._load_stream.synchronize()
            torch.cuda.current_stream(self.cache.device).synchronize()
            self._load_stream = None
        for buf in self._pin_codes:
            buf.close()
        for buf in self._pin_scales:
            buf.close()
        for buf in self._pin_slots:
            buf.close()
        for buf in self._pin_blks:
            buf.close()
        self._pin_codes.clear()
        self._pin_scales.clear()
        self._pin_slots.clear()
        self._pin_blks.clear()
        self._gpu_codes.clear()
        self._gpu_scales.clear()
        self._gpu_slots.clear()
        self._gpu_blks.clear()
        self._pin_free = [None, None]
        self._unit_cap = 0
        self._prev_centroids.clear()
        self._valid_mask = None
        self._static_blocks = ()
        self._closed = True

    def __enter__(self) -> PackedLogitSession:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
