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
import time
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
    LocalBandResidual,
    PackedBlockBias,
    PackedInt4Bias,
    PackedTieredBias,
    PackedU2MaxBias,
    SparseResidualTiles,
    pack_int4_bias_rows,
    pack_int4_local_band_rows,
    pack_u2max_and_residual_rows,
    padded_size,
)
from src.runtime.host_grid import HostTensor
from src.runtime.offload_events import band_position, get_recorder

__all__ = [
    "DEFAULT_CONTACT_RADIUS",
    "DEFAULT_LOCAL_BAND_TILES",
    "DEFAULT_RANK_TOP_K",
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
    "score_head_residuals",
]

DYNAMIC_3D_FORMATS = ("u2max-3d", "u2max-3d-res", "u2max-3d-tiered")
PACKED_LOGIT_FORMATS = ("int4", *DYNAMIC_3D_FORMATS)
DEFAULT_CONTACT_RADIUS = 12.0
DEFAULT_SIGMA_CUT = 16.0
DEFAULT_RES_KEEP_FRAC = 0.35
DEFAULT_TIER_INT4_FRAC = 0.15
DEFAULT_TIER_U2_3D_FRAC = 0.15
DEFAULT_LOCAL_BAND_TILES = 1
DEFAULT_RANK_TOP_K = 16
_CDIST_ROW_STRIP = 1024  # multiple of PACKED_BIAS_TILE; bounds pairwise distance peak at <= 48 MiB at N=12288


def _base_local_res(base: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias) -> LocalBandResidual | None:
    if isinstance(base, PackedTieredBias):
        if base.local_res is not None:
            return base.local_res
        return None if base.u2_base is None else base.u2_base.local_res
    return base.local_res


def _cuda_device(device) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    return dev


def _capturing() -> bool:
    return torch.cuda.is_available() and torch.cuda.is_current_stream_capturing()


def _wait_recorded(
    recorder,
    compute_stream: torch.cuda.Stream,
    band: str,
    *,
    event: torch.cuda.Event | None = None,
    stream: torch.cuda.Stream | None = None,
) -> None:
    """Wait on ``compute_stream`` for a staged H2D transfer and record any exposed stall."""
    if recorder is not None:
        before = recorder.event(compute_stream)
    if event is not None:
        compute_stream.wait_event(event)
    elif stream is not None:
        compute_stream.wait_stream(stream)
    if recorder is not None:
        recorder.stall("read_only", band, before, recorder.event(compute_stream))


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


def score_head_residuals(
    host_res_scales: Sequence[torch.Tensor],
    *,
    nt: int,
    local_band_tiles: int = 0,
    top_k: int = DEFAULT_RANK_TOP_K,
) -> list[list[float]]:
    """Compute scale-invariant per-(block, head) residual energy from top-``k`` tiles per row tile.

    When ``local_band_tiles > 0`` and off-band tiles exist (``min_off > 0``), restricts scoring to
    ``|tk - tq| > local_band_tiles`` so purely local diagonal heads do not displace 3D-contact heads.
    """
    if nt <= 0 or local_band_tiles < 0 or top_k <= 0:
        raise ValueError(
            f"nt and top_k must be positive and local_band_tiles >= 0, got {(nt, top_k, local_band_tiles)}"
        )
    if len(host_res_scales) < 1:
        raise ValueError("host_res_scales must have at least 1 block")

    t_idx = torch.arange(nt)
    off_mask = (t_idx[:, None] - t_idx[None, :]).abs() > local_band_tiles
    min_off = int(off_mask.sum(dim=1).min().item())
    use_off = local_band_tiles > 0 and min_off > 0
    m = min(int(top_k), min_off if use_off else nt)
    off_3d = off_mask.unsqueeze(-1)

    scores: list[list[float]] = []
    for b_idx, sc in enumerate(host_res_scales):
        if sc.ndim != 3 or sc.shape[0] != nt * nt or sc.shape[1] < 1:
            raise ValueError(f"block {b_idx} host_res_scales shape {tuple(sc.shape)} incompatible with nt={nt}")
        tile_e = sc.float().pow(2).mean(dim=-1).reshape(nt, nt, sc.shape[1])
        if use_off:
            tile_e = tile_e.masked_fill(~off_3d, -1.0)
        head_scores = tile_e.topk(m, dim=1).values.mean(dim=(0, 1))
        scores.append([float(v) for v in head_scores.tolist()])
    return scores


def _extract_local_band_residual(
    hres_c: torch.Tensor,
    hres_s: torch.Tensor,
    head_indices: Sequence[int],
    *,
    nt: int,
    band_tiles: int,
    device: torch.device,
) -> LocalBandResidual:
    """Gather ``|tk - tq| <= band_tiles`` ``16x16`` residual tiles for ``head_indices`` onto ``device``."""
    h_u2 = len(head_indices)
    bw = 2 * band_tiles + 1
    zero_code = PACKED_BIAS_INT4_BIAS | (PACKED_BIAS_INT4_BIAS << 4)
    codes = torch.full((h_u2, nt, bw, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), zero_code, dtype=torch.uint8)
    scales = torch.zeros((h_u2, nt, bw, PACKED_BIAS_TILE), dtype=torch.float16)
    idx_cpu = torch.tensor(list(head_indices), dtype=torch.long)
    tq_all = torch.arange(nt, dtype=torch.long)
    for d_idx in range(bw):
        tk_all = tq_all + (d_idx - band_tiles)
        valid = (tk_all >= 0) & (tk_all < nt)
        if bool(valid.any()):
            tq_v = tq_all[valid]
            tile_ids = tq_v * nt + tk_all[valid]
            codes[:, tq_v, d_idx] = hres_c.index_select(0, tile_ids).index_select(1, idx_cpu).permute(1, 0, 2, 3)
            scales[:, tq_v, d_idx] = hres_s.index_select(0, tile_ids).index_select(1, idx_cpu).permute(1, 0, 2)
    return LocalBandResidual(
        codes=codes.to(device).contiguous(),
        scales=scales.to(device).contiguous(),
        nt=nt,
        band_tiles=band_tiles,
    )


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
        bases_on_host: bool = False,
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
        self.bases_on_host = bool(bases_on_host)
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
        return 0 if self.bases_on_host else sum(b.nbytes for b in self.bases)

    @property
    def host_base_nbytes(self) -> int:
        return sum(b.nbytes for b in self.bases) if self.bases_on_host else 0

    @property
    def host_res_nbytes(self) -> int:
        if self.host_res_codes is None or self.host_res_scales is None:
            return 0
        total = 0
        for c, s in zip(self.host_res_codes, self.host_res_scales, strict=True):
            if c is not None and s is not None:
                total += int(c.nbytes + s.nbytes)
        return total

    @property
    def host_nbytes(self) -> int:
        return self.host_base_nbytes + self.host_res_nbytes

    @property
    def local_band_nbytes(self) -> int:
        total = 0
        for base in self.bases:
            lr = _base_local_res(base)
            if lr is not None:
                total += int(lr.nbytes)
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
        host_bases: bool = False,
        tier_int4_frac: float = DEFAULT_TIER_INT4_FRAC,
        tier_u2_3d_frac: float = DEFAULT_TIER_U2_3D_FRAC,
        tier_scores: Sequence[Sequence[float]] | torch.Tensor | None = None,
        local_band_tiles: int | None = None,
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
        eff_local_band = (
            DEFAULT_LOCAL_BAND_TILES if fmt in ("u2max-3d-tiered", "int4") else 0
        ) if local_band_tiles is None else int(local_band_tiles)
        if isinstance(local_band_tiles, bool) or (
            local_band_tiles is not None and not isinstance(local_band_tiles, int)
        ) or eff_local_band < 0:
            raise ValueError(f"local_band_tiles must be a non-negative integer, got {local_band_tiles!r}")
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
        self.host_bases = bool(host_bases)
        self.base_device = torch.device("cpu") if self.host_bases else self.device
        self.band_rows = int(band_rows)
        self.tier_int4_frac = float(tier_int4_frac)
        self.tier_u2_3d_frac = float(tier_u2_3d_frac)
        self.local_band_tiles = eff_local_band
        self.tier_scores = None if scores_list is None else [[float(x) for x in row] for row in scores_list]
        self.n_pad = padded_size(self.n, PACKED_BIAS_GROUP)
        self.nt = math.ceil(self.n / PACKED_BIAS_TILE)
        self._written = [torch.zeros(self.n, dtype=torch.bool) for _ in range(self.num_blocks)]
        self._valid_k: list[torch.Tensor | None] = [None] * self.num_blocks
        self._pack_backend: str = "torch"
        self._closed = False
        self._finished = False

        # Base storage lives on ``self.base_device`` (GPU by default, CPU when host_bases=True).
        if fmt == "int4":
            self._codes = [
                torch.zeros((self.num_heads, self.n_pad, self.n_pad // 2), dtype=torch.uint8, device=self.base_device)
                for _ in range(self.num_blocks)
            ]
            self._scale = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.float16,
                    device=self.base_device,
                )
                for _ in range(self.num_blocks)
            ]
            self._hi = self._step = None
            self._host_res_codes = self._host_res_scales = None
            if self.local_band_tiles > 0:
                bw = 2 * self.local_band_tiles + 1
                zero_code = PACKED_BIAS_INT4_BIAS | (PACKED_BIAS_INT4_BIAS << 4)
                self._loc_codes: list[torch.Tensor] | None = [
                    torch.full(
                        (self.num_heads, self.nt, bw, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                        zero_code,
                        dtype=torch.uint8,
                        device=self.base_device,
                    )
                    for _ in range(self.num_blocks)
                ]
                self._loc_scales: list[torch.Tensor] | None = [
                    torch.zeros(
                        (self.num_heads, self.nt, bw, PACKED_BIAS_TILE),
                        dtype=torch.float16,
                        device=self.base_device,
                    )
                    for _ in range(self.num_blocks)
                ]
            else:
                self._loc_codes = self._loc_scales = None
        else:
            self._loc_codes = self._loc_scales = None
            self._codes = [
                torch.zeros((self.num_heads, self.n_pad, self.n_pad // 4), dtype=torch.uint8, device=self.base_device)
                for _ in range(self.num_blocks)
            ]
            self._hi = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.bfloat16,
                    device=self.base_device,
                )
                for _ in range(self.num_blocks)
            ]
            self._step = [
                torch.zeros(
                    (self.num_heads, self.n_pad, self.n_pad // PACKED_BIAS_GROUP),
                    dtype=torch.bfloat16,
                    device=self.base_device,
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

        # Double-buffered GPU + pinned D2H staging for 3D residuals and optional host bases on CUDA.
        self._gpu_res_codes: list[torch.Tensor] = []
        self._gpu_res_scales: list[torch.Tensor] = []
        self._pin_res_codes: list[HostTensor] = []
        self._pin_res_scales: list[HostTensor] = []
        self._base_row_cap = 0
        self._gpu_base_codes: list[torch.Tensor] = []
        self._gpu_base_scale: list[torch.Tensor] = []
        self._gpu_base_hi: list[torch.Tensor] = []
        self._gpu_base_step: list[torch.Tensor] = []
        self._pin_base_codes: list[HostTensor] = []
        self._pin_base_scale: list[HostTensor] = []
        self._pin_base_hi: list[HostTensor] = []
        self._pin_base_step: list[HostTensor] = []
        self._store_stream: torch.cuda.Stream | None = None
        self._d2h_done: list[torch.cuda.Event | None] = [None, None]
        self._pending: list[tuple[int, int, int, int, int, int, int] | None] = [None, None]
        self._next_slot = 0
        self._max_band_tiles = 0

        if self.device.type == "cuda" and (self.fmt in DYNAMIC_3D_FORMATS or self.host_bases):
            try:
                if self.fmt in DYNAMIC_3D_FORMATS:
                    max_row_tiles = math.ceil(min(self.band_rows, self.n) / PACKED_BIAS_TILE)
                    self._max_band_tiles = max(1, max_row_tiles * self.nt)
                    code_elems = self._max_band_tiles * self.num_heads * PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2)
                    scale_elems = self._max_band_tiles * self.num_heads * PACKED_BIAS_TILE
                    for _ in range(2):
                        self._pin_res_codes.append(HostTensor(code_elems, torch.uint8, pin=True))
                        self._pin_res_scales.append(HostTensor(scale_elems, torch.float16, pin=True))
                        self._gpu_res_codes.append(
                            torch.empty(
                                (self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                                dtype=torch.uint8,
                                device=self.device,
                            )
                        )
                        self._gpu_res_scales.append(
                            torch.empty(
                                (self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE),
                                dtype=torch.float16,
                                device=self.device,
                            )
                        )
                if self.host_bases:
                    self._ensure_base_staging(min(self.band_rows, self.n))
                stream_host = self._pin_res_codes[0] if self._pin_res_codes else self._pin_base_codes[0]
                self._store_stream = stream_host.stream("store", self.device)
                for buf in (*self._gpu_res_codes, *self._gpu_res_scales):
                    buf.record_stream(self._store_stream)
                for buf in (*self._gpu_base_codes, *self._gpu_base_scale, *self._gpu_base_hi, *self._gpu_base_step):
                    buf.record_stream(self._store_stream)
            except BaseException:
                self.close()
                raise

    def _release_base_staging(self) -> None:
        for buf in (*self._pin_base_codes, *self._pin_base_scale, *self._pin_base_hi, *self._pin_base_step):
            buf.close()
        self._pin_base_codes.clear()
        self._pin_base_scale.clear()
        self._pin_base_hi.clear()
        self._pin_base_step.clear()
        self._gpu_base_codes.clear()
        self._gpu_base_scale.clear()
        self._gpu_base_hi.clear()
        self._gpu_base_step.clear()
        self._base_row_cap = 0

    def _ensure_base_staging(self, rows_need: int) -> None:
        if rows_need <= self._base_row_cap:
            return
        for s in (0, 1):
            self._flush_slot(s)
        if self._store_stream is not None:
            self._store_stream.synchronize()
        self._release_base_staging()
        cap = max(1, rows_need)
        ng = self.n_pad // PACKED_BIAS_GROUP
        stat_elems = self.num_heads * cap * ng
        if self.fmt == "int4":
            code_elems = self.num_heads * cap * (self.n_pad // 2)
            for _ in range(2):
                self._pin_base_codes.append(HostTensor(code_elems, torch.uint8, pin=True))
                self._pin_base_scale.append(HostTensor(stat_elems, torch.float16, pin=True))
                gc = torch.empty(code_elems, dtype=torch.uint8, device=self.device)
                gs = torch.empty(stat_elems, dtype=torch.float16, device=self.device)
                if self._store_stream is not None:
                    gc.record_stream(self._store_stream)
                    gs.record_stream(self._store_stream)
                self._gpu_base_codes.append(gc)
                self._gpu_base_scale.append(gs)
        else:
            code_elems = self.num_heads * cap * (self.n_pad // 4)
            for _ in range(2):
                self._pin_base_codes.append(HostTensor(code_elems, torch.uint8, pin=True))
                self._pin_base_hi.append(HostTensor(stat_elems, torch.bfloat16, pin=True))
                self._pin_base_step.append(HostTensor(stat_elems, torch.bfloat16, pin=True))
                gc = torch.empty(code_elems, dtype=torch.uint8, device=self.device)
                gh = torch.empty(stat_elems, dtype=torch.bfloat16, device=self.device)
                gst = torch.empty(stat_elems, dtype=torch.bfloat16, device=self.device)
                if self._store_stream is not None:
                    gc.record_stream(self._store_stream)
                    gh.record_stream(self._store_stream)
                    gst.record_stream(self._store_stream)
                self._gpu_base_codes.append(gc)
                self._gpu_base_hi.append(gh)
                self._gpu_base_step.append(gst)
        self._base_row_cap = cap

    def _flush_slot(self, slot: int) -> None:
        pending = self._pending[slot]
        if pending is None:
            return
        done = self._d2h_done[slot]
        if done is not None:
            done.synchronize()
            self._d2h_done[slot] = None
        blk_idx, r0, r1, r, t0, t1, n_tiles = pending
        if self.fmt in DYNAMIC_3D_FORMATS and n_tiles > 0:
            pin_c = self._pin_res_codes[slot].data.view(
                self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2
            )
            pin_s = self._pin_res_scales[slot].data.view(self._max_band_tiles, self.num_heads, PACKED_BIAS_TILE)
            assert self._host_res_codes is not None and self._host_res_scales is not None
            self._host_res_codes[blk_idx][t0:t1].copy_(pin_c[:n_tiles])
            self._host_res_scales[blk_idx][t0:t1].copy_(pin_s[:n_tiles])
        if self.host_bases and r > 0:
            ng = self.n_pad // PACKED_BIAS_GROUP
            if self.fmt == "int4":
                assert self._scale is not None
                code_cols = self.n_pad // 2
                pc = self._pin_base_codes[slot].data[: self.num_heads * r * code_cols].view(
                    self.num_heads, r, code_cols
                )
                ps = self._pin_base_scale[slot].data[: self.num_heads * r * ng].view(self.num_heads, r, ng)
                self._codes[blk_idx][:, r0:r1, :].copy_(pc)
                self._scale[blk_idx][:, r0:r1, :].copy_(ps)
            else:
                assert self._hi is not None and self._step is not None
                code_cols = self.n_pad // 4
                pc = self._pin_base_codes[slot].data[: self.num_heads * r * code_cols].view(
                    self.num_heads, r, code_cols
                )
                ph = self._pin_base_hi[slot].data[: self.num_heads * r * ng].view(self.num_heads, r, ng)
                pst = self._pin_base_step[slot].data[: self.num_heads * r * ng].view(self.num_heads, r, ng)
                self._codes[blk_idx][:, r0:r1, :].copy_(pc)
                self._hi[blk_idx][:, r0:r1, :].copy_(ph)
                self._step[blk_idx][:, r0:r1, :].copy_(pst)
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
            if not self.host_bases or self.device.type != "cuda":
                bias_in = bias_rows if bias_rows.device == self.base_device else bias_rows.to(self.base_device)
                pack_int4_bias_rows(
                    bias_in,
                    self._codes[block_idx],
                    self._scale[block_idx],
                    row_start,
                    valid_k=valid_k,
                    backend="torch" if self.host_bases else backend,
                )
                if self._loc_codes is not None and self._loc_scales is not None and r > 0:
                    pack_int4_local_band_rows(
                        bias_in,
                        self._codes[block_idx],
                        self._scale[block_idx],
                        row_start,
                        self.n,
                        self.local_band_tiles,
                        self._loc_codes[block_idx],
                        self._loc_scales[block_idx],
                        code_row_start=row_start,
                        valid_k=valid_k,
                    )
                self._written[block_idx][row_start:row_stop] = True
                return
            if r == 0:
                self._written[block_idx][row_start:row_stop] = True
                return
            self._ensure_base_staging(r)
            slot = self._next_slot & 1
            self._next_slot += 1
            self._flush_slot(slot)
            current = torch.cuda.current_stream(self.device)
            assert self._store_stream is not None
            ng = self.n_pad // PACKED_BIAS_GROUP
            code_cols = self.n_pad // 2
            gpu_c = self._gpu_base_codes[slot][: self.num_heads * r * code_cols].view(self.num_heads, r, code_cols)
            gpu_s = self._gpu_base_scale[slot][: self.num_heads * r * ng].view(self.num_heads, r, ng)
            pack_int4_bias_rows(bias_rows, gpu_c, gpu_s, 0, valid_k=valid_k, backend=backend)
            if self._loc_codes is not None and self._loc_scales is not None:
                pack_int4_local_band_rows(
                    bias_rows,
                    gpu_c,
                    gpu_s,
                    row_start,
                    self.n,
                    self.local_band_tiles,
                    self._loc_codes[block_idx],
                    self._loc_scales[block_idx],
                    code_row_start=0,
                    valid_k=valid_k,
                )
            pin_c = self._pin_base_codes[slot].data[: self.num_heads * r * code_cols].view(
                self.num_heads, r, code_cols
            )
            pin_s = self._pin_base_scale[slot].data[: self.num_heads * r * ng].view(self.num_heads, r, ng)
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
            self._pending[slot] = (block_idx, row_start, row_stop, r, 0, 0, 0)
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
        if self.host_bases and r > 0:
            self._ensure_base_staging(r)
        slot = self._next_slot & 1
        self._next_slot += 1
        self._flush_slot(slot)

        current = torch.cuda.current_stream(self.device)
        assert self._store_stream is not None
        gpu_c = self._gpu_res_codes[slot][:n_tiles]
        gpu_s = self._gpu_res_scales[slot][:n_tiles]
        if not self.host_bases:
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
            gpu_bc = gpu_bh = gpu_bst = None
        else:
            ng = self.n_pad // PACKED_BIAS_GROUP
            code_cols = self.n_pad // 4
            gpu_bc = self._gpu_base_codes[slot][: self.num_heads * r * code_cols].view(self.num_heads, r, code_cols)
            gpu_bh = self._gpu_base_hi[slot][: self.num_heads * r * ng].view(self.num_heads, r, ng)
            gpu_bst = self._gpu_base_step[slot][: self.num_heads * r * ng].view(self.num_heads, r, ng)
            if r > 0:
                pack_u2max_and_residual_rows(
                    bias_rows,
                    gpu_bc,
                    gpu_bh,
                    gpu_bst,
                    gpu_c,
                    gpu_s,
                    0,
                    valid_k=valid_k,
                    backend=backend,
                    allow_tail=(row_start + r == self.n),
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
            d2h_bytes = int(gpu_c.nbytes + gpu_s.nbytes)
            if self.host_bases and r > 0:
                ng = self.n_pad // PACKED_BIAS_GROUP
                code_cols = self.n_pad // 4
                assert gpu_bc is not None and gpu_bh is not None and gpu_bst is not None
                pin_bc = self._pin_base_codes[slot].data[: self.num_heads * r * code_cols].view(
                    self.num_heads, r, code_cols
                )
                pin_bh = self._pin_base_hi[slot].data[: self.num_heads * r * ng].view(self.num_heads, r, ng)
                pin_bst = self._pin_base_step[slot].data[: self.num_heads * r * ng].view(self.num_heads, r, ng)
                pin_bc.copy_(gpu_bc, non_blocking=True)
                pin_bh.copy_(gpu_bh, non_blocking=True)
                pin_bst.copy_(gpu_bst, non_blocking=True)
                d2h_bytes += int(gpu_bc.nbytes + gpu_bh.nbytes + gpu_bst.nbytes)
            done = torch.cuda.Event()
            done.record(self._store_stream)
            if recorder is not None:
                recorder.copy(
                    "store",
                    start_ev,
                    recorder.event(self._store_stream),
                    d2h_bytes,
                    item="slice",
                )
        self._d2h_done[slot] = done
        self._pending[slot] = (block_idx, row_start, row_stop, r, t0, t1, n_tiles)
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
        self._release_base_staging()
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
    ) -> tuple[PackedInt4Bias, torch.Tensor | None, torch.Tensor | None]:
        """Reconstruct ``u2_max + INT4 residual`` band-by-band for ``i4_heads`` and pack ``INT4`` (+ local band)."""
        h_i4 = len(i4_heads)
        idx_cpu = torch.tensor(i4_heads, dtype=torch.long)
        idx_base = idx_cpu.to(self.base_device)
        sub_c = u2_codes_b.index_select(0, idx_base)
        sub_hi = u2_hi_b.index_select(0, idx_base)
        sub_st = u2_step_b.index_select(0, idx_base)

        out_codes = torch.zeros((h_i4, self.n_pad, self.n_pad // 2), dtype=torch.uint8, device=self.base_device)
        out_scale = torch.zeros(
            (h_i4, self.n_pad, self.n_pad // PACKED_BIAS_GROUP), dtype=torch.float16, device=self.base_device
        )
        i4_loc_c: torch.Tensor | None = None
        i4_loc_s: torch.Tensor | None = None
        if self.local_band_tiles > 0:
            bw = 2 * self.local_band_tiles + 1
            zero_code = PACKED_BIAS_INT4_BIAS | (PACKED_BIAS_INT4_BIAS << 4)
            i4_loc_c = torch.full(
                (h_i4, self.nt, bw, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                zero_code,
                dtype=torch.uint8,
                device=self.base_device,
            )
            i4_loc_s = torch.zeros(
                (h_i4, self.nt, bw, PACKED_BIAS_TILE),
                dtype=torch.float16,
                device=self.base_device,
            )
        chunk = min(
            self.n,
            max(PACKED_BIAS_TILE, (self.band_rows // PACKED_BIAS_TILE) * PACKED_BIAS_TILE),
        )
        ng = self.n_pad // PACKED_BIAS_GROUP
        pack_backend = self._pack_backend
        tmp_codes_flat = tmp_scale_flat = None
        if self.host_bases and self.device.type == "cuda":
            tmp_codes_flat = torch.empty(h_i4 * chunk * (self.n_pad // 2), dtype=torch.uint8, device=self.device)
            tmp_scale_flat = torch.empty(h_i4 * chunk * ng, dtype=torch.float16, device=self.device)

        for r0 in range(0, self.n, chunk):
            r1 = min(self.n, r0 + chunk)
            r = r1 - r0
            ti0 = r0 // PACKED_BIAS_TILE
            ti1 = math.ceil(r1 / PACKED_BIAS_TILE)
            n_rt = ti1 - ti0
            t0, t1 = ti0 * self.nt, ti1 * self.nt

            c_band = sub_c[:, r0:r1, :].to(self.device)
            q = torch.stack(
                [
                    (c_band & 3).to(torch.float32),
                    ((c_band >> 2) & 3).to(torch.float32),
                    ((c_band >> 4) & 3).to(torch.float32),
                    ((c_band >> 6) & 3).to(torch.float32),
                ],
                dim=-1,
            ).reshape(h_i4, r, ng, PACKED_BIAS_GROUP)
            hi_f = sub_hi[:, r0:r1, :].to(self.device).float().unsqueeze(-1)
            st_f = sub_st[:, r0:r1, :].to(self.device).float().unsqueeze(-1)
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
            if tmp_codes_flat is not None and tmp_scale_flat is not None:
                tc = tmp_codes_flat[: h_i4 * r * (self.n_pad // 2)].view(h_i4, r, self.n_pad // 2)
                ts = tmp_scale_flat[: h_i4 * r * ng].view(h_i4, r, ng)
                pack_int4_bias_rows(band_bf16, tc, ts, 0, valid_k=valid_k, backend=pack_backend)
                if i4_loc_c is not None and i4_loc_s is not None:
                    pack_int4_local_band_rows(
                        band_bf16, tc, ts, r0, self.n, self.local_band_tiles, i4_loc_c, i4_loc_s,
                        code_row_start=0, valid_k=valid_k,
                    )
                out_codes[:, r0:r1, :].copy_(tc.cpu())
                out_scale[:, r0:r1, :].copy_(ts.cpu())
            else:
                pack_int4_bias_rows(band_bf16, out_codes, out_scale, r0, valid_k=valid_k, backend=pack_backend)
                if i4_loc_c is not None and i4_loc_s is not None:
                    pack_int4_local_band_rows(
                        band_bf16, out_codes, out_scale, r0, self.n, self.local_band_tiles, i4_loc_c, i4_loc_s,
                        code_row_start=r0, valid_k=valid_k,
                    )
        return PackedInt4Bias(codes=out_codes, scale=out_scale, n=self.n), i4_loc_c, i4_loc_s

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
                loc_c_list = self._loc_codes if self._loc_codes is not None else [None] * self.num_blocks
                loc_s_list = self._loc_scales if self._loc_scales is not None else [None] * self.num_blocks
                bases: list[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias] = [
                    PackedInt4Bias(
                        codes=c,
                        scale=s,
                        n=self.n,
                        local_res=(
                            LocalBandResidual(codes=lc, scales=ls, nt=self.nt, band_tiles=self.local_band_tiles)
                            if lc is not None and ls is not None
                            else None
                        ),
                    )
                    for c, s, lc, ls in zip(self._codes, self._scale, loc_c_list, loc_s_list, strict=True)
                ]
                cache = PackedLogitCache(
                    self.num_blocks,
                    self.num_heads,
                    self.n,
                    self.fmt,
                    self.device,
                    bases,
                    bases_on_host=self.host_bases,
                )
            elif self.fmt in ("u2max-3d", "u2max-3d-res"):
                assert self._hi is not None and self._step is not None
                assert self._host_res_codes is not None and self._host_res_scales is not None
                all_heads = list(range(self.num_heads))
                bases = [
                    PackedU2MaxBias(
                        codes=c,
                        hi=h,
                        step=st,
                        n=self.n,
                        local_res=(
                            _extract_local_band_residual(
                                hrc,
                                hrs,
                                all_heads,
                                nt=self.nt,
                                band_tiles=self.local_band_tiles,
                                device=self.base_device,
                            )
                            if self.local_band_tiles > 0
                            else None
                        ),
                    )
                    for c, h, st, hrc, hrs in zip(
                        self._codes,
                        self._hi,
                        self._step,
                        self._host_res_codes,
                        self._host_res_scales,
                        strict=True,
                    )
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
                    bases_on_host=self.host_bases,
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
                    scores = score_head_residuals(
                        self._host_res_scales,
                        nt=self.nt,
                        local_band_tiles=self.local_band_tiles,
                    )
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

                    if i4_heads:
                        i4_base, i4_loc_c, i4_loc_s = self._repack_int4_heads_banded(
                            i4_heads, u2_codes_b, u2_hi_b, u2_step_b, hres_c, hres_s, self._valid_k[b]
                        )
                    else:
                        i4_base = None
                        i4_loc_c = i4_loc_s = None
                    all_loc_c: torch.Tensor | None = None
                    all_loc_s: torch.Tensor | None = None
                    if self.local_band_tiles > 0:
                        bw = 2 * self.local_band_tiles + 1
                        zero_code = PACKED_BIAS_INT4_BIAS | (PACKED_BIAS_INT4_BIAS << 4)
                        all_loc_c = torch.full(
                            (self.num_heads, self.nt, bw, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                            zero_code,
                            dtype=torch.uint8,
                            device=self.base_device,
                        )
                        all_loc_s = torch.zeros(
                            (self.num_heads, self.nt, bw, PACKED_BIAS_TILE),
                            dtype=torch.float16,
                            device=self.base_device,
                        )
                        if i4_loc_c is not None and i4_loc_s is not None:
                            i4_idx_base = torch.tensor(i4_heads, dtype=torch.long, device=self.base_device)
                            all_loc_c.index_copy_(0, i4_idx_base, i4_loc_c)
                            all_loc_s.index_copy_(0, i4_idx_base, i4_loc_s)
                    del i4_loc_c, i4_loc_s

                    if u2_heads:
                        u2_idx = torch.tensor(u2_heads, dtype=torch.long, device=self.base_device)
                        if all_loc_c is not None and all_loc_s is not None:
                            u2_loc = _extract_local_band_residual(
                                hres_c,
                                hres_s,
                                u2_heads,
                                nt=self.nt,
                                band_tiles=self.local_band_tiles,
                                device=self.base_device,
                            )
                            all_loc_c.index_copy_(0, u2_idx, u2_loc.codes)
                            all_loc_s.index_copy_(0, u2_idx, u2_loc.scales)
                            del u2_loc
                        u2_base: PackedU2MaxBias | None = PackedU2MaxBias(
                            codes=u2_codes_b.index_select(0, u2_idx).contiguous(),
                            hi=u2_hi_b.index_select(0, u2_idx).contiguous(),
                            step=u2_step_b.index_select(0, u2_idx).contiguous(),
                            n=self.n,
                            local_res=None,
                        )
                    else:
                        u2_base = None
                    del u2_codes_b, u2_hi_b, u2_step_b

                    tiered_loc = (
                        LocalBandResidual(
                            codes=all_loc_c.contiguous(),
                            scales=all_loc_s.contiguous(),
                            nt=self.nt,
                            band_tiles=self.local_band_tiles,
                        )
                        if all_loc_c is not None and all_loc_s is not None
                        else None
                    )
                    del all_loc_c, all_loc_s

                    u2_slot_of = {h: i for i, h in enumerate(u2_heads)}
                    i4_slot_of = {h: i for i, h in enumerate(i4_heads)}
                    head_tier_t = torch.tensor(row_tiers, dtype=torch.uint8, device=self.base_device)
                    head_slot_t = torch.tensor(
                        [i4_slot_of[h] if row_tiers[h] == BIAS_TIER_INT4 else u2_slot_of[h] for h in range(self.num_heads)],
                        dtype=torch.int32,
                        device=self.base_device,
                    )
                    tiered_bases.append(
                        PackedTieredBias(
                            u2_base=u2_base,
                            int4_base=i4_base,
                            head_tier=head_tier_t,
                            head_slot=head_slot_t,
                            n=self.n,
                            local_res=tiered_loc,
                        )
                    )

                    if res_heads:
                        res_idx_cpu = torch.tensor(res_heads, dtype=torch.long)
                        c_sub = hres_c.index_select(1, res_idx_cpu).contiguous()
                        s_sub = hres_s.index_select(1, res_idx_cpu).contiguous()
                        rmax = s_sub.amax(dim=(1, 2)).contiguous()
                        res_slot_of = {h: i for i, h in enumerate(res_heads)}
                        hmap_vals = [res_slot_of.get(h, -1) for h in range(self.num_heads)]
                        h_res_len = len(res_heads)
                        if not all(-1 <= v < h_res_len for v in hmap_vals):
                            raise ValueError(f"head_to_res_slot entries must lie in [-1, {h_res_len})")
                        hmap = torch.tensor(hmap_vals, dtype=torch.int32, device=self.device)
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
                    bases_on_host=self.host_bases,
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
        self._loc_codes = self._loc_scales = None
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
        self._loc_codes = self._loc_scales = None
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
        overlap: bool = True,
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
        self.overlap = bool(overlap)
        self.tile = int(tile)
        loc_bands: set[int] = set()
        for base in cache.bases:
            lr = _base_local_res(base)
            if isinstance(base, (PackedInt4Bias, PackedU2MaxBias, PackedTieredBias)):
                loc_bands.add(0 if lr is None else int(lr.band_tiles))
        if len(loc_bands) > 1:
            raise ValueError(f"cache blocks have mismatched local_res band_tiles: {sorted(loc_bands)}")
        self._local_band_tiles = next(iter(loc_bands)) if loc_bands else 0
        self._closed = False
        self._prev_centroids: dict[int, torch.Tensor] = {}
        self._valid_mask: torch.Tensor | None = None

        self._steps_total = 0
        self._steps_with_res = 0
        self._active_tile_frac_sum = 0.0
        self._pcie_h2d_bytes = 0

        # Static block wrappers for GPU-resident int4 (safe under CUDA graph capture).
        self._static_blocks: tuple[PackedBlockBias, ...] = (
            tuple(PackedBlockBias(base, None) for base in cache.bases)
            if cache.fmt == "int4" and not cache.bases_on_host
            else ()
        )

        # Lazy double-buffered CUDA staging resources for dynamic 3D formats and host_bases.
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

        # Lazy double-buffered CUDA staging slots when cache.bases_on_host is enabled.
        self._base_pin_i4_codes: list[HostTensor] = []
        self._base_pin_i4_scale: list[HostTensor] = []
        self._base_gpu_i4_codes: list[torch.Tensor] = []
        self._base_gpu_i4_scale: list[torch.Tensor] = []
        self._base_pin_u2_codes: list[HostTensor] = []
        self._base_pin_u2_hi: list[HostTensor] = []
        self._base_pin_u2_step: list[HostTensor] = []
        self._base_gpu_u2_codes: list[torch.Tensor] = []
        self._base_gpu_u2_hi: list[torch.Tensor] = []
        self._base_gpu_u2_step: list[torch.Tensor] = []
        self._base_pin_loc_codes: list[HostTensor] = []
        self._base_pin_loc_scales: list[HostTensor] = []
        self._base_gpu_loc_codes: list[torch.Tensor] = []
        self._base_gpu_loc_scales: list[torch.Tensor] = []
        self._base_gpu_tier: list[torch.Tensor | None] = []
        self._base_gpu_hslot: list[torch.Tensor | None] = []
        self._base_pin_free: list[torch.cuda.Event | None] = [None, None]
        self._base_slots_ready = False

    @property
    def closed(self) -> bool:
        return self._closed

    def telemetry(self) -> dict[str, object]:
        """Return compact session execution & bandwidth telemetry."""
        return {
            "fmt": self.cache.fmt,
            "overlap": bool(self.overlap),
            "steps_total": int(self._steps_total),
            "steps_with_res": int(self._steps_with_res),
            "mean_active_tile_frac": (
                round(self._active_tile_frac_sum / self._steps_with_res, 6)
                if self._steps_with_res > 0
                else 0.0
            ),
            "pcie_h2d_bytes": int(self._pcie_h2d_bytes),
            "gpu_base_nbytes": int(self.cache.gpu_nbytes),
            "host_base_nbytes": int(self.cache.host_base_nbytes),
            "host_res_nbytes": int(self.cache.host_res_nbytes),
            "local_band_tiles": int(self._local_band_tiles),
            "local_band_nbytes": int(self.cache.local_band_nbytes),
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
        new_pins: list[HostTensor] = []
        try:
            slot0 = HostTensor(nt * nt, torch.int32, pin=True)
            new_pins.append(slot0)
            self._load_stream = slot0.stream("load", dev)
            slot1 = HostTensor(nt * nt, torch.int32, pin=True)
            new_pins.append(slot1)
            self._pin_slots = [slot0, slot1]
            self._pin_blks = []
            for _ in range(2):
                pb = HostTensor(n_blk * n_blk, torch.uint8, pin=True)
                new_pins.append(pb)
                self._pin_blks.append(pb)
            for _ in range(2):
                gs = torch.empty((nt, nt), dtype=torch.int32, device=dev)
                gb = torch.empty((n_blk, n_blk), dtype=torch.uint8, device=dev)
                gs.record_stream(self._load_stream)
                gb.record_stream(self._load_stream)
                self._gpu_slots.append(gs)
                self._gpu_blks.append(gb)
        except BaseException:
            for p in new_pins:
                p.close()
            self._pin_slots.clear()
            self._pin_blks.clear()
            self._gpu_slots.clear()
            self._gpu_blks.clear()
            raise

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
        new_pins: list[HostTensor] = []
        try:
            for _ in range(2):
                pc = HostTensor(code_elems, torch.uint8, pin=True)
                new_pins.append(pc)
                ps = HostTensor(scale_elems, torch.float16, pin=True)
                new_pins.append(ps)
                self._pin_codes.append(pc)
                self._pin_scales.append(ps)
                gc = torch.empty((new_cap, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2), dtype=torch.uint8, device=dev)
                gs = torch.empty((new_cap, PACKED_BIAS_TILE), dtype=torch.float16, device=dev)
                gc.record_stream(self._load_stream)
                gs.record_stream(self._load_stream)
                self._gpu_codes.append(gc)
                self._gpu_scales.append(gs)
        except BaseException:
            for p in new_pins:
                p.close()
            self._pin_codes.clear()
            self._pin_scales.clear()
            self._gpu_codes.clear()
            self._gpu_scales.clear()
            raise
        self._unit_cap = new_cap

    def _ensure_cuda_base_slots(self) -> None:
        if self._base_slots_ready or not self.cache.bases_on_host or self.cache.device.type != "cuda":
            return
        dev = self.cache.device
        max_i4 = 0
        max_u2 = 0
        max_loc_u2 = 0
        loc_bw = 0
        has_tiered = False
        n_pad = self.cache.bases[0].n_pad
        for base in self.cache.bases:
            lr = _base_local_res(base)
            if lr is not None:
                max_loc_u2 = max(max_loc_u2, lr.num_heads)
                loc_bw = max(loc_bw, lr.band_width)
            if isinstance(base, PackedInt4Bias):
                max_i4 = max(max_i4, base.num_heads)
            elif isinstance(base, PackedU2MaxBias):
                max_u2 = max(max_u2, base.num_heads)
            elif isinstance(base, PackedTieredBias):
                has_tiered = True
                if base.int4_base is not None:
                    max_i4 = max(max_i4, base.int4_base.num_heads)
                if base.u2_base is not None:
                    max_u2 = max(max_u2, base.u2_base.num_heads)
        ng = n_pad // PACKED_BIAS_GROUP
        new_pins: list[HostTensor] = []
        try:
            if max_i4 > 0:
                c_elems = max_i4 * n_pad * (n_pad // 2)
                s_elems = max_i4 * n_pad * ng
                for _ in range(2):
                    p_c = HostTensor(c_elems, torch.uint8, pin=True)
                    new_pins.append(p_c)
                    p_s = HostTensor(s_elems, torch.float16, pin=True)
                    new_pins.append(p_s)
                    if self._load_stream is None:
                        self._load_stream = p_c.stream("load", dev)
                    g_c = torch.empty(c_elems, dtype=torch.uint8, device=dev)
                    g_s = torch.empty(s_elems, dtype=torch.float16, device=dev)
                    g_c.record_stream(self._load_stream)
                    g_s.record_stream(self._load_stream)
                    self._base_pin_i4_codes.append(p_c)
                    self._base_pin_i4_scale.append(p_s)
                    self._base_gpu_i4_codes.append(g_c)
                    self._base_gpu_i4_scale.append(g_s)
            if max_u2 > 0:
                c_elems = max_u2 * n_pad * (n_pad // 4)
                s_elems = max_u2 * n_pad * ng
                for _ in range(2):
                    p_c = HostTensor(c_elems, torch.uint8, pin=True)
                    new_pins.append(p_c)
                    p_hi = HostTensor(s_elems, torch.bfloat16, pin=True)
                    new_pins.append(p_hi)
                    p_st = HostTensor(s_elems, torch.bfloat16, pin=True)
                    new_pins.append(p_st)
                    if self._load_stream is None:
                        self._load_stream = p_c.stream("load", dev)
                    g_c = torch.empty(c_elems, dtype=torch.uint8, device=dev)
                    g_hi = torch.empty(s_elems, dtype=torch.bfloat16, device=dev)
                    g_st = torch.empty(s_elems, dtype=torch.bfloat16, device=dev)
                    g_c.record_stream(self._load_stream)
                    g_hi.record_stream(self._load_stream)
                    g_st.record_stream(self._load_stream)
                    self._base_pin_u2_codes.append(p_c)
                    self._base_pin_u2_hi.append(p_hi)
                    self._base_pin_u2_step.append(p_st)
                    self._base_gpu_u2_codes.append(g_c)
                    self._base_gpu_u2_hi.append(g_hi)
                    self._base_gpu_u2_step.append(g_st)
            if max_loc_u2 > 0:
                nt = self.cache.nt
                lc_elems = max_loc_u2 * nt * loc_bw * PACKED_BIAS_TILE * (PACKED_BIAS_TILE // 2)
                ls_elems = max_loc_u2 * nt * loc_bw * PACKED_BIAS_TILE
                for _ in range(2):
                    p_lc = HostTensor(lc_elems, torch.uint8, pin=True)
                    new_pins.append(p_lc)
                    p_ls = HostTensor(ls_elems, torch.float16, pin=True)
                    new_pins.append(p_ls)
                    if self._load_stream is None:
                        self._load_stream = p_lc.stream("load", dev)
                    g_lc = torch.empty(lc_elems, dtype=torch.uint8, device=dev)
                    g_ls = torch.empty(ls_elems, dtype=torch.float16, device=dev)
                    g_lc.record_stream(self._load_stream)
                    g_ls.record_stream(self._load_stream)
                    self._base_pin_loc_codes.append(p_lc)
                    self._base_pin_loc_scales.append(p_ls)
                    self._base_gpu_loc_codes.append(g_lc)
                    self._base_gpu_loc_scales.append(g_ls)
            if has_tiered:
                for base in self.cache.bases:
                    if isinstance(base, PackedTieredBias):
                        self._base_gpu_tier.append(base.head_tier.to(dev))
                        self._base_gpu_hslot.append(base.head_slot.to(dev))
                    else:
                        self._base_gpu_tier.append(None)
                        self._base_gpu_hslot.append(None)
        except BaseException:
            for p in new_pins:
                p.close()
            self._base_pin_i4_codes.clear()
            self._base_pin_i4_scale.clear()
            self._base_gpu_i4_codes.clear()
            self._base_gpu_i4_scale.clear()
            self._base_pin_u2_codes.clear()
            self._base_pin_u2_hi.clear()
            self._base_pin_u2_step.clear()
            self._base_gpu_u2_codes.clear()
            self._base_gpu_u2_hi.clear()
            self._base_gpu_u2_step.clear()
            self._base_pin_loc_codes.clear()
            self._base_pin_loc_scales.clear()
            self._base_gpu_loc_codes.clear()
            self._base_gpu_loc_scales.clear()
            self._base_gpu_tier.clear()
            self._base_gpu_hslot.clear()
            raise
        self._base_slots_ready = True

    def _stage_base_to_slot(
        self,
        blk_idx: int,
        base: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias,
        buf_slot: int,
        load_stream: torch.cuda.Stream,
        gpu_free_ev: torch.cuda.Event,
    ) -> tuple[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias, torch.cuda.Event]:
        recorder = get_recorder()
        if recorder is not None and _capturing():
            recorder = None
        prev = self._base_pin_free[buf_slot]
        if prev is not None:
            if recorder is not None:
                t_w = time.perf_counter()
                prev.synchronize()
                recorder.host_wait(time.perf_counter() - t_w)
            else:
                prev.synchronize()

        n = self.cache.n
        n_pad = base.n_pad
        ng = n_pad // PACKED_BIAS_GROUP
        dev = self.cache.device
        t_cpu = time.perf_counter() if recorder is not None else 0.0

        # Copy CPU pageable tensors into pinned staging BEFORE queuing non_blocking H2D on load_stream.
        def _pin_loc_res(lr: LocalBandResidual):
            lcn = lr.codes.numel()
            lsn = lr.scales.numel()
            plc = self._base_pin_loc_codes[buf_slot].data[:lcn].view_as(lr.codes)
            pls = self._base_pin_loc_scales[buf_slot].data[:lsn].view_as(lr.scales)
            plc.copy_(lr.codes)
            pls.copy_(lr.scales)
            return plc, pls, lcn, lsn, lr.nt, lr.band_tiles

        def _pin_u2(u2: PackedU2MaxBias):
            hu2 = u2.num_heads
            cn = hu2 * n_pad * (n_pad // 4)
            sn = hu2 * n_pad * ng
            pc = self._base_pin_u2_codes[buf_slot].data[:cn].view_as(u2.codes)
            ph = self._base_pin_u2_hi[buf_slot].data[:sn].view_as(u2.hi)
            pst = self._base_pin_u2_step[buf_slot].data[:sn].view_as(u2.step)
            pc.copy_(u2.codes)
            ph.copy_(u2.hi)
            pst.copy_(u2.step)
            pin_loc = None if u2.local_res is None else _pin_loc_res(u2.local_res)
            return pc, ph, pst, cn, sn, pin_loc

        pin_i4 = None
        pin_tier_loc = None
        if isinstance(base, PackedInt4Bias):
            hi4 = base.num_heads
            cn = hi4 * n_pad * (n_pad // 2)
            sn = hi4 * n_pad * ng
            pc = self._base_pin_i4_codes[buf_slot].data[:cn].view_as(base.codes)
            ps = self._base_pin_i4_scale[buf_slot].data[:sn].view_as(base.scale)
            pc.copy_(base.codes)
            ps.copy_(base.scale)
            pin_i4_loc = None if base.local_res is None else _pin_loc_res(base.local_res)
            pin_i4 = (pc, ps, cn, sn, pin_i4_loc)
        elif isinstance(base, PackedU2MaxBias):
            pin_u2 = _pin_u2(base)
        else:
            pin_u2 = None
            if base.u2_base is not None:
                pin_u2 = _pin_u2(base.u2_base)
            if base.int4_base is not None:
                i4 = base.int4_base
                hi4 = i4.num_heads
                cn = hi4 * n_pad * (n_pad // 2)
                sn = hi4 * n_pad * ng
                pc = self._base_pin_i4_codes[buf_slot].data[:cn].view_as(i4.codes)
                ps = self._base_pin_i4_scale[buf_slot].data[:sn].view_as(i4.scale)
                pc.copy_(i4.codes)
                ps.copy_(i4.scale)
                pin_i4_loc = None if i4.local_res is None else _pin_loc_res(i4.local_res)
                pin_i4 = (pc, ps, cn, sn, pin_i4_loc)
            if base.local_res is not None:
                pin_tier_loc = _pin_loc_res(base.local_res)

        if recorder is not None:
            recorder.cpu_pack(time.perf_counter() - t_cpu)

        def _copy_loc_res(lr: LocalBandResidual, staged_loc) -> LocalBandResidual:
            plc, pls, lcn, lsn, lnt, lband = staged_loc
            glc = self._base_gpu_loc_codes[buf_slot][:lcn].view_as(lr.codes)
            gls = self._base_gpu_loc_scales[buf_slot][:lsn].view_as(lr.scales)
            glc.copy_(plc, non_blocking=True)
            gls.copy_(pls, non_blocking=True)
            return LocalBandResidual(codes=glc, scales=gls, nt=lnt, band_tiles=lband)

        def _copy_i4(i4: PackedInt4Bias, staged_i4) -> PackedInt4Bias:
            pc, ps, cn, sn, pin_loc = staged_i4
            gc = self._base_gpu_i4_codes[buf_slot][:cn].view_as(i4.codes)
            gs = self._base_gpu_i4_scale[buf_slot][:sn].view_as(i4.scale)
            gc.copy_(pc, non_blocking=True)
            gs.copy_(ps, non_blocking=True)
            gpu_loc = None if (i4.local_res is None or pin_loc is None) else _copy_loc_res(i4.local_res, pin_loc)
            return PackedInt4Bias(codes=gc, scale=gs, n=n, local_res=gpu_loc)

        def _copy_u2(u2: PackedU2MaxBias, staged_u2) -> PackedU2MaxBias:
            pc, ph, pst, cn, sn, pin_loc = staged_u2
            gc = self._base_gpu_u2_codes[buf_slot][:cn].view_as(u2.codes)
            gh = self._base_gpu_u2_hi[buf_slot][:sn].view_as(u2.hi)
            gst = self._base_gpu_u2_step[buf_slot][:sn].view_as(u2.step)
            gc.copy_(pc, non_blocking=True)
            gh.copy_(ph, non_blocking=True)
            gst.copy_(pst, non_blocking=True)
            gpu_loc = None if (u2.local_res is None or pin_loc is None) else _copy_loc_res(u2.local_res, pin_loc)
            return PackedU2MaxBias(codes=gc, hi=gh, step=gst, n=n, local_res=gpu_loc)

        self._pcie_h2d_bytes += int(base.nbytes)
        with torch.cuda.device(dev), torch.cuda.stream(load_stream):
            load_stream.wait_event(gpu_free_ev)
            if recorder is not None:
                c_start = recorder.event(load_stream)
            if isinstance(base, PackedInt4Bias):
                gpu_base: PackedInt4Bias | PackedU2MaxBias | PackedTieredBias = _copy_i4(base, pin_i4)
            elif isinstance(base, PackedU2MaxBias):
                gpu_base = _copy_u2(base, pin_u2)
            else:
                g_u2 = None if base.u2_base is None else _copy_u2(base.u2_base, pin_u2)
                g_i4 = None if base.int4_base is None else _copy_i4(base.int4_base, pin_i4)
                g_tier_loc = (
                    None
                    if (base.local_res is None or pin_tier_loc is None)
                    else _copy_loc_res(base.local_res, pin_tier_loc)
                )
                gt = self._base_gpu_tier[blk_idx]
                gs = self._base_gpu_hslot[blk_idx]
                assert gt is not None and gs is not None
                gpu_base = PackedTieredBias.from_validated(
                    base, u2_base=g_u2, int4_base=g_i4, head_tier=gt, head_slot=gs, local_res=g_tier_loc
                )
            done = torch.cuda.Event()
            done.record(load_stream)
            if recorder is not None:
                recorder.copy(
                    "load",
                    c_start,
                    recorder.event(load_stream),
                    int(base.nbytes),
                    item="slice",
                )
        self._base_pin_free[buf_slot] = done
        return gpu_base, done

    def _iter_host_base_only(self) -> Iterator[PackedBlockBias]:
        if self.cache.device.type != "cuda":
            for base in self.cache.bases:
                self._pcie_h2d_bytes += int(base.nbytes)
                yield PackedBlockBias(base, None)
            return
        self._ensure_cuda_base_slots()
        assert self._load_stream is not None
        dev = self.cache.device
        compute_stream = torch.cuda.current_stream(dev)
        load_stream = self._load_stream
        recorder = get_recorder()
        if recorder is not None and _capturing():
            recorder = None
        step_start = torch.cuda.Event()
        step_start.record(compute_stream)
        gpu_free: list[torch.cuda.Event] = [step_start, step_start]
        staged: list[tuple[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias, torch.cuda.Event] | None] = [
            None,
            None,
        ]
        try:
            if self.overlap:
                staged[0] = self._stage_base_to_slot(0, self.cache.bases[0], 0, load_stream, gpu_free[0])
            for blk_idx in range(len(self.cache.bases)):
                if self.overlap:
                    cur = blk_idx & 1
                    nxt = cur ^ 1
                    cur_entry = staged[cur]
                    assert cur_entry is not None
                    gpu_base, done = cur_entry
                    if blk_idx + 1 < len(self.cache.bases):
                        staged[nxt] = self._stage_base_to_slot(
                            blk_idx + 1, self.cache.bases[blk_idx + 1], nxt, load_stream, gpu_free[nxt]
                        )
                else:
                    cur = 0
                    gpu_base, done = self._stage_base_to_slot(
                        blk_idx, self.cache.bases[blk_idx], 0, load_stream, gpu_free[0]
                    )
                _wait_recorded(
                    recorder, compute_stream, band_position(blk_idx, len(self.cache.bases)), event=done
                )
                if recorder is not None:
                    c_start = recorder.event(compute_stream)
                yield PackedBlockBias(gpu_base, None)
                if recorder is not None:
                    used = recorder.event(compute_stream)
                    recorder.compute("diffusion", c_start, used)
                else:
                    used = torch.cuda.Event()
                    used.record(compute_stream)
                gpu_free[cur] = used
        finally:
            _wait_recorded(recorder, compute_stream, "end", stream=load_stream)

    def _iter_recorded_static_blocks(self) -> Iterator[PackedBlockBias]:
        blocks: Sequence[PackedBlockBias] | Iterator[PackedBlockBias] = (
            self._static_blocks if self._static_blocks else (PackedBlockBias(base, None) for base in self.cache.bases)
        )
        recorder = get_recorder()
        if recorder is None or self.cache.device.type != "cuda" or _capturing():
            yield from blocks
            return
        compute_stream = torch.cuda.current_stream(self.cache.device)
        for blk in blocks:
            c_start = recorder.event(compute_stream)
            yield blk
            recorder.compute("diffusion", c_start, recorder.event(compute_stream))

    def blocks_for_step(self, sigma: float | torch.Tensor, *, slot: int = 0) -> Iterator[PackedBlockBias]:
        """Return an iterator yielding one :class:`PackedBlockBias` per transformer block for this step."""
        if self._closed:
            raise RuntimeError("PackedLogitSession is closed")
        if self.cache.closed:
            raise RuntimeError("PackedLogitCache is closed")
        if self.cache.fmt == "int4":
            self._steps_total += 1
            if not self.cache.bases_on_host:
                if self.cache.device.type == "cuda" and get_recorder() is not None and not _capturing():
                    return self._iter_recorded_static_blocks()
                return iter(self._static_blocks)
            return self._iter_host_base_only()
        return self._iter_u2max_blocks(sigma, slot=slot)

    def _iter_u2max_blocks(self, sigma: float | torch.Tensor, *, slot: int = 0) -> Iterator[PackedBlockBias]:
        self._steps_total += 1
        recorder = get_recorder()
        if recorder is not None and (self.cache.device.type != "cuda" or _capturing()):
            recorder = None
        t_sel0 = time.perf_counter() if recorder is not None else 0.0
        tables = self.active_tiles_for_step(sigma, slot=slot)
        if recorder is not None:
            recorder.cpu_pack(time.perf_counter() - t_sel0)
        if tables is None:
            if not self.cache.bases_on_host:
                yield from self._iter_recorded_static_blocks()
            else:
                yield from self._iter_host_base_only()
            return

        active_3d, base_slot_cpu, base_blk_cpu = tables
        nt = self.cache.nt
        if self._local_band_tiles > 0 and int(active_3d.numel()) > 0:
            tq = active_3d // nt
            tk = active_3d % nt
            active_3d = active_3d[(tq - tk).abs() > self._local_band_tiles]
            if int(active_3d.numel()) > 0:
                base_slot_cpu, base_blk_cpu = build_sparse_tile_tables(active_3d, nt=nt, tile=self.tile)
        k_3d = int(active_3d.numel())
        if k_3d == 0:
            if not self.cache.bases_on_host:
                yield from self._iter_recorded_static_blocks()
            else:
                yield from self._iter_host_base_only()
            return

        assert self.cache.host_res_codes is not None and self.cache.host_res_scales is not None
        host_codes = self.cache.host_res_codes
        host_scales = self.cache.host_res_scales
        host_res_max = self.cache.host_tile_res_max
        head_maps = self.cache.head_to_res_slot
        num_blocks = len(self.cache.bases)

        t_prune0 = time.perf_counter() if recorder is not None else 0.0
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
        if recorder is not None:
            recorder.cpu_pack(time.perf_counter() - t_prune0)

        if not active_indices:
            if not self.cache.bases_on_host:
                yield from self._iter_recorded_static_blocks()
            else:
                yield from self._iter_host_base_only()
            return

        self._steps_with_res += 1
        total_bh_tiles = max(1, num_blocks * self.cache.num_heads * nt * nt)
        self._active_tile_frac_sum += active_bh_tiles / float(total_bh_tiles)

        if self.cache.device.type != "cuda":
            for blk_idx, base in enumerate(self.cache.bases):
                if self.cache.bases_on_host:
                    self._pcie_h2d_bytes += int(base.nbytes)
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
                sp = SparseResidualTiles.from_validated(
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
        if self.cache.bases_on_host:
            self._ensure_cuda_base_slots()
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
        base_gpu_free: list[torch.cuda.Event] = [step_start, step_start]
        staged_base: list[tuple[PackedInt4Bias | PackedU2MaxBias | PackedTieredBias, torch.cuda.Event] | None] = [
            None,
            None,
        ]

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
                if recorder is not None:
                    t_w = time.perf_counter()
                    prev_pin.synchronize()
                    recorder.host_wait(time.perf_counter() - t_w)
                else:
                    prev_pin.synchronize()

            t_pack = time.perf_counter() if recorder is not None else 0.0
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
            if recorder is not None:
                recorder.cpu_pack(time.perf_counter() - t_pack)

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
            if self.overlap:
                _stage(active_indices[0], 0)
                if self.cache.bases_on_host:
                    staged_base[0] = self._stage_base_to_slot(
                        0, self.cache.bases[0], 0, load_stream, base_gpu_free[0]
                    )
            for blk_idx, base in enumerate(self.cache.bases):
                if self.cache.bases_on_host:
                    if self.overlap:
                        b_cur = blk_idx & 1
                        b_nxt = b_cur ^ 1
                        b_entry = staged_base[b_cur]
                        assert b_entry is not None
                        cur_base, base_done = b_entry
                        if blk_idx + 1 < num_blocks:
                            staged_base[b_nxt] = self._stage_base_to_slot(
                                blk_idx + 1, self.cache.bases[blk_idx + 1], b_nxt, load_stream, base_gpu_free[b_nxt]
                            )
                    else:
                        b_cur = 0
                        cur_base, base_done = self._stage_base_to_slot(
                            blk_idx, self.cache.bases[blk_idx], 0, load_stream, base_gpu_free[0]
                        )
                    _wait_recorded(
                        recorder, compute_stream, band_position(blk_idx, num_blocks), event=base_done
                    )
                else:
                    b_cur = 0
                    cur_base = base

                if active_pos >= len(active_indices) or blk_idx != active_indices[active_pos]:
                    if recorder is not None:
                        c_start = recorder.event(compute_stream)
                    yield PackedBlockBias(cur_base, None)
                    if recorder is not None:
                        b_used = recorder.event(compute_stream)
                        recorder.compute("diffusion", c_start, b_used)
                        if self.cache.bases_on_host:
                            base_gpu_free[b_cur] = b_used
                    elif self.cache.bases_on_host:
                        b_used = torch.cuda.Event()
                        b_used.record(compute_stream)
                        base_gpu_free[b_cur] = b_used
                    continue
                if not self.overlap:
                    _stage(blk_idx, 0)
                    cur = 0
                else:
                    cur = active_pos & 1
                    nxt = cur ^ 1
                assert copy_done[cur] is not None and staged_shape[cur] is not None
                _wait_recorded(
                    recorder, compute_stream, band_position(active_pos, len(active_indices)), event=copy_done[cur]
                )
                k_b, h_res_b = staged_shape[cur]
                units = k_b * h_res_b
                hmap = None if head_maps is None else head_maps[blk_idx]
                sp_gpu = SparseResidualTiles.from_validated(
                    codes=self._gpu_codes[cur][:units].view(k_b, h_res_b, PACKED_BIAS_TILE, PACKED_BIAS_TILE // 2),
                    scales=self._gpu_scales[cur][:units].view(k_b, h_res_b, PACKED_BIAS_TILE),
                    slot_map=self._gpu_slots[cur],
                    blk_has_res=self._gpu_blks[cur],
                    k_active=k_b,
                    nt=nt,
                    head_to_res_slot=hmap,
                )
                if recorder is not None:
                    c_start = recorder.event(compute_stream)
                yield PackedBlockBias(cur_base, sp_gpu)
                if recorder is not None:
                    used = recorder.event(compute_stream)
                    recorder.compute("diffusion", c_start, used)
                else:
                    used = torch.cuda.Event()
                    used.record(compute_stream)
                gpu_free[cur] = used
                if self.cache.bases_on_host:
                    base_gpu_free[b_cur] = used
                active_pos += 1
                if self.overlap and active_pos < len(active_indices):
                    _stage(active_indices[active_pos], nxt)
        finally:
            _wait_recorded(recorder, compute_stream, "end", stream=load_stream)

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
        for buf in (
            *self._base_pin_i4_codes,
            *self._base_pin_i4_scale,
            *self._base_pin_u2_codes,
            *self._base_pin_u2_hi,
            *self._base_pin_u2_step,
            *self._base_pin_loc_codes,
            *self._base_pin_loc_scales,
        ):
            buf.close()
        self._pin_codes.clear()
        self._pin_scales.clear()
        self._pin_slots.clear()
        self._pin_blks.clear()
        self._gpu_codes.clear()
        self._gpu_scales.clear()
        self._gpu_slots.clear()
        self._gpu_blks.clear()
        self._base_pin_i4_codes.clear()
        self._base_pin_i4_scale.clear()
        self._base_gpu_i4_codes.clear()
        self._base_gpu_i4_scale.clear()
        self._base_pin_u2_codes.clear()
        self._base_pin_u2_hi.clear()
        self._base_pin_u2_step.clear()
        self._base_gpu_u2_codes.clear()
        self._base_gpu_u2_hi.clear()
        self._base_gpu_u2_step.clear()
        self._base_pin_loc_codes.clear()
        self._base_pin_loc_scales.clear()
        self._base_gpu_loc_codes.clear()
        self._base_gpu_loc_scales.clear()
        self._base_gpu_tier.clear()
        self._base_gpu_hslot.clear()
        self._base_pin_free = [None, None]
        self._base_slots_ready = False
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
