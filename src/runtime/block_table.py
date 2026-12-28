"""Algorithm 1: VirtualFold Block Table Layout, Entry Guard, VirtualPairTable, and Streaming Un-sharing.

Implements the pure-CS virtual pair memory contract shared across all AF3-family models:

* :class:`BlockTableLayout`: maps logical ``(u, v)`` copy pairs to physical block slots via
  ``block_lut [M, M] -> phys_block_id in [0, K_phys)``, covering ``"pure_am"`` (``M >= 2``),
  ``"dense_m1"`` (``M == 1`` fallback), and reserved ``"partial_am_b1"`` (extensible for repeating
  copies plus an asymmetric tail).
* :func:`detect_block_table`: ~0.05 ms vectorized Entry Guard inspecting chain stoichiometry
  ``(asym_id, entity_id, sym_id)`` to construct :class:`BlockTableLayout`.
* :class:`HostOrbitTable`: pinned host-resident ``[M, L, L, C]`` pair table backed by a single
  :class:`~src.runtime.host_grid.HostSlabs` (exact ``S_d / M`` bytes, deterministic cleanup).
* :class:`VirtualPairTable`: unified GPU-resident or pinned host-resident virtual pair container.
* :class:`VirtualBandReader`: Phase-Triggered Streaming Un-sharing expanding row/column bands
  directly from :class:`VirtualPairTable` into a :class:`~src.runtime.host_grid.HostGrid` without
  materializing dense ``[N, N, C]`` on GPU.
"""

from __future__ import annotations

import dataclasses
import math
import time
from collections.abc import Iterator
from typing import Any

import torch

from src.runtime.constants import DEFAULT_BAND_ROWS
from src.runtime.host_grid import HostGrid, HostSlabs, band_bounds

__all__ = [
    "BLOCK_TABLE_MODES",
    "DEFAULT_HOST_ORBIT_ROW_BAND",
    "GROUP_TYPES",
    "BlockTableLayout",
    "HostOrbitTable",
    "VirtualBandReader",
    "VirtualPairTable",
    "copy_consistency_rmse",
    "detect_block_table",
    "expand_table_to_dense",
    "expand_unit_to_1d",
    "extract_entity_chains",
    "project_1d_to_unit",
    "project_dense_to_table",
    "wrap_entity_cyclic_rel_sym",
]

BLOCK_TABLE_MODES: tuple[str, ...] = ("pure_am", "dense_m1", "partial_am_b1")
GROUP_TYPES: tuple[str, ...] = ("cyclic", "toeplitz_exact", "m2_exact", "d2", "dense")
DEFAULT_HOST_ORBIT_ROW_BAND: int = 256


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _is_contiguous_valid_unit_idx(unit_idx: torch.Tensor) -> bool:
    u_flat = unit_idx.detach().cpu().reshape(-1).long()
    n_val = int(u_flat.numel())
    return bool(torch.equal(u_flat, torch.arange(n_val, dtype=torch.long)))


def extract_entity_chains(
    asym_id: torch.Tensor,
    entity_id: torch.Tensor,
    sym_id: torch.Tensor,
) -> list[dict[str, Any]]:
    """Group valid token indices by chain (``asym_id``), recording ``entity_id`` and ``sym_id``.

    Uses vectorized change-point detection when chains occupy contiguous spans (~0.05 ms even at
    ``N = 32k``), falling back transparently to ``torch.unique`` if chain IDs are interleaved.
    """
    a_cpu = asym_id.detach().cpu().reshape(-1).long()
    e_cpu = entity_id.detach().cpu().reshape(-1).long()
    s_cpu = sym_id.detach().cpu().reshape(-1).long()
    n = int(a_cpu.numel())
    if n == 0:
        return []
    if int(e_cpu.numel()) != n or int(s_cpu.numel()) != n:
        raise ValueError(
            f"asym_id ({n}), entity_id ({int(e_cpu.numel())}), and sym_id ({int(s_cpu.numel())}) must share length"
        )

    # Fast path: contiguous chain spans (standard in AF3 / Boltz-2 / OpenFold3 featurization).
    if n == 1:
        starts = [0]
        stops = [1]
    else:
        boundaries = (torch.nonzero(a_cpu[1:] != a_cpu[:-1], as_tuple=False).squeeze(-1) + 1).tolist()
        starts = [0, *boundaries]
        stops = [*boundaries, n]

    run_aids = [int(a_cpu[s].item()) for s in starts]
    if len(set(run_aids)) == len(run_aids):
        chains: list[dict[str, Any]] = []
        for s, e, aid in zip(starts, stops, run_aids, strict=True):
            chains.append({
                "asym_id": aid,
                "entity_id": int(e_cpu[s].item()),
                "sym_id": int(s_cpu[s].item()),
                "length": int(e - s),
                "indices": torch.arange(s, e, dtype=torch.long),
            })
        chains.sort(key=lambda c: c["asym_id"])
        return chains

    # General fallback for interleaved chain IDs.
    chains = []
    for aid in torch.unique(a_cpu, sorted=True).tolist():
        idx = torch.nonzero(a_cpu == aid, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        first = int(idx[0].item())
        chains.append({
            "asym_id": int(aid),
            "entity_id": int(e_cpu[first].item()),
            "sym_id": int(s_cpu[first].item()),
            "length": int(idx.numel()),
            "indices": idx,
        })
    return chains


@dataclasses.dataclass(frozen=True)
class BlockTableLayout:
    """Algorithm 1 virtual pair block table layout mapping logical ``(u, v)`` blocks to physical slots."""

    mode: str  # "pure_am" | "dense_m1" | "partial_am_b1"
    group_type: str  # "cyclic" | "toeplitz_exact" | "m2_exact" | "d2" | "dense"
    m: int
    k_phys: int
    unit_len: int
    n_valid: int
    n_pad: int
    unit_idx: torch.Tensor  # [M, L] int64 global token indices in [0, n_pad)
    block_lut: torch.Tensor  # [M, M] int32 entries in [0, k_phys)
    rep_pairs: tuple[tuple[int, int], ...]  # k_phys representative (u, v) pairs with block_lut[u, v] == k
    tok_to_copy: torch.Tensor  # [n_pad] int64 (-1 for padded/tail tokens)
    tok_to_local: torch.Tensor  # [n_pad] int64 (0 for padded tokens)
    tok_valid: torch.Tensor  # [n_pad] bool (True for tokens mapped by unit_idx)
    entity_copy_counts: dict[int, int]
    entity_copies_per_unit: dict[int, int]
    entity_lengths: dict[int, int]
    m_gcd: int
    tail_len: int = 0
    tail_idx: torch.Tensor | None = None
    detect_ms: float = 0.0

    def __post_init__(self) -> None:
        if self.mode not in BLOCK_TABLE_MODES:
            raise ValueError(f"mode must be one of {BLOCK_TABLE_MODES}, got {self.mode!r}")
        if self.group_type not in GROUP_TYPES:
            raise ValueError(f"group_type must be one of {GROUP_TYPES}, got {self.group_type!r}")
        if self.m < 1 or self.k_phys < 1 or self.unit_len < 1 or self.n_valid < 1 or self.n_pad < self.n_valid:
            raise ValueError(
                f"invalid BlockTableLayout dimensions: m={self.m}, k_phys={self.k_phys}, "
                f"unit_len={self.unit_len}, n_valid={self.n_valid}, n_pad={self.n_pad}"
            )
        if self.tail_len < 0:
            raise ValueError(f"tail_len must be non-negative, got {self.tail_len}")
        if self.m * self.unit_len + self.tail_len != self.n_valid:
            raise ValueError(
                f"m * unit_len + tail_len ({self.m} * {self.unit_len} + {self.tail_len}) "
                f"!= n_valid ({self.n_valid})"
            )
        if self.tail_idx is not None and tuple(self.tail_idx.shape) != (self.tail_len,):
            raise ValueError(f"tail_idx shape {tuple(self.tail_idx.shape)} != ({self.tail_len},)")
        if tuple(self.unit_idx.shape) != (self.m, self.unit_len):
            raise ValueError(f"unit_idx shape {tuple(self.unit_idx.shape)} != {(self.m, self.unit_len)}")
        if tuple(self.block_lut.shape) != (self.m, self.m):
            raise ValueError(f"block_lut shape {tuple(self.block_lut.shape)} != {(self.m, self.m)}")
        if len(self.rep_pairs) != self.k_phys:
            raise ValueError(f"rep_pairs len {len(self.rep_pairs)} != k_phys {self.k_phys}")
        if tuple(self.tok_to_copy.shape) != (self.n_pad,) or tuple(self.tok_to_local.shape) != (self.n_pad,):
            raise ValueError("tok_to_copy and tok_to_local must have shape (n_pad,)")
        if tuple(self.tok_valid.shape) != (self.n_pad,):
            raise ValueError("tok_valid must have shape (n_pad,)")

    @property
    def is_virtual(self) -> bool:
        """True when ``mode == 'pure_am'`` with ``M >= 2`` repeating copies."""
        return self.mode == "pure_am" and self.m >= 2

    @property
    def is_cyclic(self) -> bool:
        """True when physical slots follow cyclic indexing (``k_phys == m``)."""
        return (self.group_type == "cyclic" and self.k_phys == self.m) or (self.m == 1 and self.k_phys == 1)

    @property
    def k_orb(self) -> int:
        """Alias for ``k_phys`` (physical block count)."""
        return self.k_phys

    @property
    def orbit_lut(self) -> torch.Tensor:
        """Alias for ``block_lut``."""
        return self.block_lut

    def as_cyclic(self) -> BlockTableLayout:
        """Return a cyclic (``k_phys == m``) layout sharing ``unit_idx``."""
        if self.is_cyclic:
            return self
        m = self.m
        dev = self.unit_idx.device
        u_g = torch.arange(m, device=dev, dtype=torch.int32)[:, None]
        v_g = torch.arange(m, device=dev, dtype=torch.int32)[None, :]
        lut = ((v_g - u_g) % m).to(torch.int32).contiguous()
        rep_pairs = tuple((0, k) for k in range(m))
        return dataclasses.replace(self, group_type="cyclic", k_phys=m, block_lut=lut, rep_pairs=rep_pairs)

    def to(self, device: torch.device | str) -> BlockTableLayout:
        """Move all index tensors to ``device``."""
        dev = _resolve_device(device)
        return dataclasses.replace(
            self,
            unit_idx=self.unit_idx.to(device=dev),
            block_lut=self.block_lut.to(device=dev),
            tok_to_copy=self.tok_to_copy.to(device=dev),
            tok_to_local=self.tok_to_local.to(device=dev),
            tok_valid=self.tok_valid.to(device=dev),
            tail_idx=None if self.tail_idx is None else self.tail_idx.to(device=dev),
        )


def _build_lut(m: int, group_type: str) -> tuple[int, torch.Tensor, tuple[tuple[int, int], ...]]:
    if group_type == "cyclic":
        u_g = torch.arange(m, dtype=torch.int32)[:, None]
        v_g = torch.arange(m, dtype=torch.int32)[None, :]
        return m, ((v_g - u_g) % m).to(torch.int32), tuple((0, k) for k in range(m))
    if group_type == "toeplitz_exact":
        k_phys = 2 * m - 1
        u_g = torch.arange(m, dtype=torch.int32)[:, None]
        v_g = torch.arange(m, dtype=torch.int32)[None, :]
        lut = ((v_g - u_g) + (m - 1)).to(torch.int32)
        reps = tuple((0, k - (m - 1)) if k >= (m - 1) else ((m - 1) - k, 0) for k in range(k_phys))
        return k_phys, lut, reps
    if group_type == "m2_exact":
        if m != 2:
            raise ValueError(f"group_type='m2_exact' requires m==2, got {m}")
        return 3, torch.tensor([[0, 1], [2, 0]], dtype=torch.int32), ((0, 0), (0, 1), (1, 0))
    if group_type == "d2":
        if m != 4:
            raise ValueError(f"group_type='d2' requires m==4, got {m}")
        u_g = torch.arange(4, dtype=torch.int32)[:, None]
        v_g = torch.arange(4, dtype=torch.int32)[None, :]
        return 4, torch.bitwise_xor(u_g, v_g).to(torch.int32), ((0, 0), (0, 1), (0, 2), (0, 3))
    raise ValueError(
        f"unsupported group_type {group_type!r}; expected 'cyclic', 'toeplitz_exact', 'm2_exact', or 'd2'"
    )


def detect_block_table(
    asym_id: torch.Tensor,
    entity_id: torch.Tensor,
    sym_id: torch.Tensor,
    *,
    valid_mask: torch.Tensor | None = None,
    valid_idx: torch.Tensor | None = None,
    n_pad: int | None = None,
    device: torch.device | str | None = None,
    group_type: str | None = None,
    use_cyclic_relsym: bool = True,
) -> BlockTableLayout:
    """Algorithm 1 Entry Guard: detect exact repeating stoichiometry and construct :class:`BlockTableLayout`.

    Returns ``mode='pure_am'`` when ``M_gcd = gcd_e(m_e) >= 2`` with uniform per-entity copy lengths,
    and ``mode='dense_m1'`` (``M = 1, K_phys = 1``) otherwise.
    """
    t0 = time.perf_counter()
    if valid_mask is not None and valid_idx is not None:
        raise ValueError("pass at most one of valid_mask or valid_idx")
    if asym_id.ndim != 1 or entity_id.ndim != 1 or sym_id.ndim != 1:
        raise ValueError("asym_id, entity_id, and sym_id must be 1D tensors")
    if not (asym_id.shape == entity_id.shape == sym_id.shape):
        raise ValueError(
            f"asym_id {tuple(asym_id.shape)}, entity_id {tuple(entity_id.shape)}, "
            f"and sym_id {tuple(sym_id.shape)} must share the exact same shape"
        )

    n_in = int(asym_id.shape[0])
    eff_dev = _resolve_device(asym_id.device if device is None else device)

    if valid_mask is not None:
        if valid_mask.ndim != 1:
            raise ValueError(f"valid_mask must be 1D, got {tuple(valid_mask.shape)}")
        mask_cpu = valid_mask.detach().cpu().to(torch.bool)
        mask_len = int(mask_cpu.shape[0])
        v_cpu = torch.nonzero(mask_cpu, as_tuple=False).squeeze(-1).long()
        n_valid = int(v_cpu.numel())
        eff_n_pad = mask_len if n_pad is None else int(n_pad)
        if eff_n_pad < mask_len:
            raise ValueError(f"n_pad ({eff_n_pad}) must be >= valid_mask length ({mask_len})")
        if n_in == mask_len:
            a_val = asym_id.detach().cpu()[v_cpu]
            e_val = entity_id.detach().cpu()[v_cpu]
            s_val = sym_id.detach().cpu()[v_cpu]
        elif n_in == n_valid:
            a_val = asym_id.detach().cpu()
            e_val = entity_id.detach().cpu()
            s_val = sym_id.detach().cpu()
        else:
            raise ValueError(
                f"asym_id length ({n_in}) must match valid_mask length ({mask_len}) "
                f"or valid token count ({n_valid})"
            )
    elif valid_idx is not None:
        if valid_idx.ndim != 1:
            raise ValueError(f"valid_idx must be 1D, got {tuple(valid_idx.shape)}")
        if valid_idx.is_floating_point() or valid_idx.dtype == torch.bool:
            raise TypeError(f"valid_idx must be an integer tensor, got {valid_idx.dtype}")
        v_cpu = valid_idx.detach().cpu().long()
        n_valid = int(v_cpu.numel())
        if n_valid == 0:
            raise ValueError("detect_block_table requires at least one valid token")
        v_min = int(v_cpu.min().item())
        v_max = int(v_cpu.max().item())
        if v_min < 0:
            raise ValueError(f"valid_idx entries must be non-negative, got min={v_min}")
        if int(torch.unique(v_cpu).numel()) != n_valid:
            raise ValueError("valid_idx entries must be unique")
        eff_n_pad = max(v_max + 1, n_in) if n_pad is None else int(n_pad)
        if eff_n_pad < n_valid or v_max >= eff_n_pad:
            raise ValueError(f"valid_idx entries [{v_min}, {v_max}] must lie in [0, {eff_n_pad})")
        if n_in == eff_n_pad:
            a_val = asym_id.detach().cpu()[v_cpu]
            e_val = entity_id.detach().cpu()[v_cpu]
            s_val = sym_id.detach().cpu()[v_cpu]
        elif n_in == n_valid and n_pad is not None:
            # Pre-filtered [n_valid] feature arrays paired with explicit global valid_idx and n_pad.
            a_val = asym_id.detach().cpu()
            e_val = entity_id.detach().cpu()
            s_val = sym_id.detach().cpu()
        elif n_in == n_valid and v_max >= n_in:
            a_val = asym_id.detach().cpu()
            e_val = entity_id.detach().cpu()
            s_val = sym_id.detach().cpu()
        else:
            raise ValueError(
                f"ambiguous valid_idx/asym_id lengths: asym_id length={n_in}, valid_idx length={n_valid}, "
                f"max(valid_idx)={v_max}, n_pad={eff_n_pad}"
            )
    else:
        v_cpu = torch.arange(n_in, dtype=torch.long)
        n_valid = n_in
        eff_n_pad = n_in if n_pad is None else int(n_pad)
        a_val = asym_id.detach().cpu()
        e_val = entity_id.detach().cpu()
        s_val = sym_id.detach().cpu()

    if n_valid == 0:
        raise ValueError("detect_block_table requires at least one valid token")
    if int(a_val.numel()) != n_valid:
        raise ValueError(f"resolved asym_id length ({int(a_val.numel())}) != valid token count ({n_valid})")
    if eff_n_pad < n_valid or int(v_cpu.max().item()) >= eff_n_pad or int(v_cpu.min().item()) < 0:
        raise ValueError(f"valid_idx entries must lie in [0, {eff_n_pad})")

    chains = extract_entity_chains(a_val, e_val, s_val)
    by_entity: dict[int, list[dict[str, Any]]] = {}
    for ch in chains:
        by_entity.setdefault(int(ch["entity_id"]), []).append(ch)
    counts = {eid: len(chs) for eid, chs in sorted(by_entity.items())}
    m_gcd = math.gcd(*counts.values())

    ent_lens: dict[int, int] = {}
    uniform = True
    sorted_by_ent: dict[int, list[dict[str, Any]]] = {}
    for eid in sorted(by_entity.keys()):
        chs = sorted(by_entity[eid], key=lambda c: (c["sym_id"], c["asym_id"]))
        lens = {int(c["length"]) for c in chs}
        if len(lens) != 1:
            uniform = False
        ent_lens[eid] = int(chs[0]["length"])
        sorted_by_ent[eid] = chs

    if m_gcd < 2 or not uniform:
        # Dense M=1 fallback: single physical block covering all valid tokens.
        unit_idx_cpu = v_cpu.unsqueeze(0).contiguous()
        lut_cpu = torch.zeros((1, 1), dtype=torch.int32)
        tok_to_copy_cpu = torch.full((eff_n_pad,), -1, dtype=torch.long)
        tok_to_local_cpu = torch.zeros((eff_n_pad,), dtype=torch.long)
        tok_to_copy_cpu[v_cpu] = 0
        tok_to_local_cpu[v_cpu] = torch.arange(n_valid, dtype=torch.long)
        detect_ms = (time.perf_counter() - t0) * 1e3
        return BlockTableLayout(
            mode="dense_m1",
            group_type="dense",
            m=1,
            k_phys=1,
            unit_len=n_valid,
            n_valid=n_valid,
            n_pad=eff_n_pad,
            unit_idx=unit_idx_cpu.to(device=eff_dev),
            block_lut=lut_cpu.to(device=eff_dev),
            rep_pairs=((0, 0),),
            tok_to_copy=tok_to_copy_cpu.to(device=eff_dev),
            tok_to_local=tok_to_local_cpu.to(device=eff_dev),
            tok_valid=(tok_to_copy_cpu >= 0).to(device=eff_dev, dtype=torch.bool),
            entity_copy_counts=counts,
            entity_copies_per_unit=dict(counts),
            entity_lengths=ent_lens,
            m_gcd=1,
            detect_ms=detect_ms,
        )

    copies_per_unit = {eid: int(cnt // m_gcd) for eid, cnt in counts.items()}
    unit_rows: list[torch.Tensor] = []
    for u in range(m_gcd):
        parts: list[torch.Tensor] = []
        for eid in sorted(sorted_by_ent.keys()):
            k_e = copies_per_unit[eid]
            chs = sorted_by_ent[eid]
            for r in range(k_e):
                parts.append(v_cpu[chs[u * k_e + r]["indices"]])
        unit_rows.append(torch.cat(parts, dim=0))
    unit_idx_cpu = torch.stack(unit_rows, dim=0).contiguous()  # [M, L]
    unit_len = int(unit_idx_cpu.shape[1])

    eff_group = ("cyclic" if use_cyclic_relsym else "toeplitz_exact") if group_type is None else group_type
    k_phys, lut_cpu, rep_pairs = _build_lut(m_gcd, eff_group)

    tok_to_copy_cpu = torch.full((eff_n_pad,), -1, dtype=torch.long)
    tok_to_local_cpu = torch.zeros((eff_n_pad,), dtype=torch.long)
    local_arange = torch.arange(unit_len, dtype=torch.long)
    for u in range(m_gcd):
        tok_to_copy_cpu[unit_idx_cpu[u]] = u
        tok_to_local_cpu[unit_idx_cpu[u]] = local_arange

    detect_ms = (time.perf_counter() - t0) * 1e3
    return BlockTableLayout(
        mode="pure_am",
        group_type=eff_group,
        m=int(m_gcd),
        k_phys=int(k_phys),
        unit_len=unit_len,
        n_valid=n_valid,
        n_pad=eff_n_pad,
        unit_idx=unit_idx_cpu.to(device=eff_dev),
        block_lut=lut_cpu.to(device=eff_dev),
        rep_pairs=rep_pairs,
        tok_to_copy=tok_to_copy_cpu.to(device=eff_dev),
        tok_to_local=tok_to_local_cpu.to(device=eff_dev),
        tok_valid=(tok_to_copy_cpu >= 0).to(device=eff_dev, dtype=torch.bool),
        entity_copy_counts=counts,
        entity_copies_per_unit=copies_per_unit,
        entity_lengths=ent_lens,
        m_gcd=int(m_gcd),
        detect_ms=detect_ms,
    )


@torch.no_grad()
def project_dense_to_table(
    pair: torch.Tensor,  # [N_pad, N_pad, C] or [1, N_pad, N_pad, C]
    layout: BlockTableLayout,
    *,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Average dense pair grid onto ``[K_phys, L, L, C]`` according to ``layout.block_lut``."""
    p3 = pair[0] if pair.ndim == 4 else pair
    if p3.ndim != 3:
        raise ValueError(f"pair must be [N, N, C] or [1, N, N, C], got {tuple(pair.shape)}")
    dev = _resolve_device(p3.device if device is None else device)
    dt = p3.dtype if dtype is None else dtype
    m, k_phys, unit_len, c = layout.m, layout.k_phys, layout.unit_len, int(p3.shape[-1])
    lut_cpu = layout.block_lut.detach().cpu().long()
    u_dev = layout.unit_idx.to(device=dev)

    slice_counts = [0] * k_phys
    for u in range(m):
        for v in range(m):
            slice_counts[int(lut_cpu[u, v].item())] += 1

    z_table = torch.zeros((k_phys, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    for u in range(m):
        rows_u = p3.index_select(0, u_dev[u].to(device=p3.device)).to(device=dev, dtype=torch.float32)
        for v in range(m):
            k = int(lut_cpu[u, v].item())
            z_table[k].add_(rows_u.index_select(1, u_dev[v]))
        del rows_u
    for k in range(k_phys):
        if slice_counts[k] > 1:
            z_table[k].div_(float(slice_counts[k]))
    return z_table.to(dtype=dt).contiguous()


@torch.no_grad()
def expand_table_to_dense(
    z_table: torch.Tensor,  # [K_phys, L, L, C]
    layout: BlockTableLayout,
    *,
    dst: torch.Tensor | None = None,
    device: torch.device | str | None = None,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Expand compact ``z_table [K_phys, L, L, C]`` into dense ``[N_pad, N_pad, C]``."""
    if z_table.ndim != 4 or tuple(z_table.shape[:3]) != (layout.k_phys, layout.unit_len, layout.unit_len):
        raise ValueError(
            f"z_table shape {tuple(z_table.shape)} incompatible with layout "
            f"(K_phys={layout.k_phys}, L={layout.unit_len})"
        )
    c = int(z_table.shape[-1])
    if dst is None:
        dev = _resolve_device(z_table.device if device is None else device)
        dt = z_table.dtype if dtype is None else dtype
        out = torch.zeros((layout.n_pad, layout.n_pad, c), device=dev, dtype=dt)
    else:
        out = dst
        if tuple(out.shape) != (layout.n_pad, layout.n_pad, c):
            raise ValueError(f"dst shape {tuple(out.shape)} != {(layout.n_pad, layout.n_pad, c)}")

    u_idx = layout.unit_idx.to(device=out.device)
    lut_cpu = layout.block_lut.detach().cpu().long()
    for u in range(layout.m):
        for v in range(layout.m):
            k = int(lut_cpu[u, v].item())
            out[u_idx[u][:, None], u_idx[v][None, :]] = z_table[k].to(device=out.device, dtype=out.dtype)
    return out


def _wrap_cyclic_rel_sym(sym_diff: torch.Tensor, m: int) -> torch.Tensor:
    """Wrap integer ``sym_i - sym_j`` onto the shortest cyclic arc for copy count ``m``."""
    if m < 2:
        return sym_diff
    if m == 2:
        return torch.remainder(sym_diff, 2)
    half = m // 2
    return torch.remainder(sym_diff + half, m) - half


def wrap_entity_cyclic_rel_sym(
    sym_diff: torch.Tensor,
    entity_q: torch.Tensor,
    entity_same: torch.Tensor,
    layout: BlockTableLayout,
) -> torch.Tensor:
    """Wrap ``sym_diff`` per entity copy count ``m_e`` (reduces to ``layout.m`` when uniform)."""
    if all(v == layout.m for v in layout.entity_copy_counts.values()):
        return _wrap_cyclic_rel_sym(sym_diff, layout.m)
    out = sym_diff.clone()
    for eid, m_e in layout.entity_copy_counts.items():
        sel = entity_same & (entity_q == int(eid))
        if bool(sel.any()):
            out = torch.where(sel, _wrap_cyclic_rel_sym(sym_diff, int(m_e)), out)
    return out


@torch.no_grad()
def copy_consistency_rmse(feat: torch.Tensor, layout: BlockTableLayout) -> float:
    """RMS difference across copies ``u = 1..M-1`` vs copy ``0`` on 1D token features ``[..., N_pad, C]``."""
    f2 = feat[0] if feat.ndim == 3 else feat
    if layout.m <= 1:
        return 0.0
    u_idx = layout.unit_idx.to(device=f2.device)
    f0 = f2.index_select(0, u_idx[0]).float()
    diffs = [f2.index_select(0, u_idx[u]).float() - f0 for u in range(1, layout.m)]
    stacked = torch.stack(diffs, dim=0)
    return float(torch.sqrt((stacked * stacked).mean()).item())


@torch.no_grad()
def project_1d_to_unit(feat: torch.Tensor, layout: BlockTableLayout) -> torch.Tensor:
    """Average 1D token feature ``[N_pad, C]`` (or ``[1, N_pad, C]``) across copies -> ``[L, C]`` / ``[1, L, C]``."""
    has_batch = feat.ndim == 3
    f2 = feat[0] if has_batch else feat
    u_idx = layout.unit_idx.to(device=f2.device)
    acc = f2.index_select(0, u_idx[0]).float()
    for u in range(1, layout.m):
        acc = acc + f2.index_select(0, u_idx[u]).float()
    unit = (acc / float(layout.m)).to(dtype=f2.dtype).contiguous()
    return unit.unsqueeze(0) if has_batch else unit


@torch.no_grad()
def expand_unit_to_1d(
    unit: torch.Tensor,
    layout: BlockTableLayout,
    *,
    dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Expand unit 1D feature ``[L, C]`` (or ``[1, L, C]``) to ``[N_pad, C]`` / ``[1, N_pad, C]``."""
    has_batch = unit.ndim == 3
    u2 = unit[0] if has_batch else unit
    dt = u2.dtype if dtype is None else dtype
    out = torch.zeros((layout.n_pad, int(u2.shape[-1])), device=u2.device, dtype=dt)
    u_idx = layout.unit_idx.to(device=u2.device)
    u2_cast = u2.to(dtype=dt)
    for u in range(layout.m):
        out.index_copy_(0, u_idx[u], u2_cast)
    return out.unsqueeze(0) if has_batch else out


# ------------------------------------------------------------------ Pinned HostOrbitTable


class HostOrbitTable:
    """Pinned host-resident physical pair table ``[M, L, L, C]`` backed by one :class:`HostSlabs`.

    Stores row slabs ``(i0, i1)`` of shape ``[M, i1 - i0, L, C]`` contiguously inside
    ``HostSlabs(n=L, channels=M * C, dtype=dtype, slab=row_band, pin=pin)``, consuming exactly
    ``S_d / M = M * L^2 * C * elem_size`` bytes with deterministic cleanup on :meth:`close`.
    """

    def __init__(
        self,
        m: int,
        unit_len: int,
        channels: int,
        dtype: torch.dtype,
        *,
        row_band: int = DEFAULT_HOST_ORBIT_ROW_BAND,
        pin: bool = True,
    ) -> None:
        if m <= 0 or unit_len <= 0 or channels <= 0 or row_band <= 0:
            raise ValueError(
                f"m, unit_len, channels, row_band must be positive, got ({m}, {unit_len}, {channels}, {row_band})"
            )
        self.m = int(m)
        self.unit_len = int(unit_len)
        self.channels = int(channels)
        self.dtype = dtype
        self.row_band = min(int(unit_len), int(row_band))
        self.slabs = HostSlabs(self.unit_len, self.m * self.channels, dtype, slab=self.row_band, pin=pin)

    @property
    def shape(self) -> tuple[int, int, int, int]:
        return (self.m, self.unit_len, self.unit_len, self.channels)

    @property
    def nbytes(self) -> int:
        return int(self.slabs.nbytes)

    @property
    def page_lock_s(self) -> float:
        return float(self.slabs.register_s)

    @property
    def pinned(self) -> bool:
        return bool(self.slabs.pinned)

    @property
    def closed(self) -> bool:
        return bool(self.slabs.closed)

    @torch.no_grad()
    def copy_from_tensor(self, z_table: torch.Tensor) -> None:
        """Copy a ``[M, L, L, C]`` tensor (CPU or GPU) slab-by-slab without allocating a whole host copy.

        CUDA sources route through :meth:`HostSlabs.store` with per-slab event synchronization so active
        :mod:`src.runtime.offload_events` recorders account for every D2H transfer and deferred-free
        staging blocks never accumulate.
        """
        if self.closed or self.slabs.data is None:
            raise RuntimeError("HostOrbitTable is closed")
        if tuple(z_table.shape) != self.shape or z_table.dtype != self.dtype:
            raise ValueError(
                f"expected {self.dtype} tensor of shape {self.shape}, got {z_table.dtype} {tuple(z_table.shape)}"
            )
        z_src = z_table.detach()
        if z_src.device.type == "cuda":
            max_rb = max(i1 - i0 for i0, i1 in self.slabs.bounds)
            stage_flat = torch.empty(
                (self.m * max_rb * self.unit_len * self.channels,),
                device=z_src.device,
                dtype=self.dtype,
            )
            for i0, i1 in self.slabs.bounds:
                rb = i1 - i0
                stage = stage_flat[: self.m * rb * self.unit_len * self.channels].view(
                    self.m, rb, self.unit_len, self.channels,
                )
                stage.copy_(z_src[:, i0:i1, :, :])
                ev = self.slabs.store(i0, i1, stage)
                if ev is not None:
                    torch.cuda.current_stream(z_src.device).wait_event(ev)
                    ev.synchronize()
            del stage_flat
            return
        row_elems = self.m * self.channels * self.unit_len
        for i0, i1 in self.slabs.bounds:
            rb = i1 - i0
            dst = self.slabs.data[i0 * row_elems : i1 * row_elems].view(self.m, rb, self.unit_len, self.channels)
            dst.copy_(z_src[:, i0:i1, :, :])

    @torch.no_grad()
    def copy_to_tensor(self, dst_z_table: torch.Tensor) -> torch.Tensor:
        """Copy host row slabs back into ``dst_z_table [M, L, L, C]`` (CPU or GPU).

        CUDA targets route through :meth:`HostSlabs.load` via one reusable contiguous staging buffer with
        per-slab synchronization so active :mod:`src.runtime.offload_events` recorders capture every H2D
        transfer without deferred-free block pileup.
        """
        if self.closed or self.slabs.data is None:
            raise RuntimeError("HostOrbitTable is closed")
        if tuple(dst_z_table.shape) != self.shape or dst_z_table.dtype != self.dtype:
            raise ValueError(
                f"expected {self.dtype} tensor of shape {self.shape}, got {dst_z_table.dtype} {tuple(dst_z_table.shape)}"
            )
        if dst_z_table.device.type == "cuda":
            max_rb = max(i1 - i0 for i0, i1 in self.slabs.bounds)
            stage_flat = torch.empty(
                (self.m * max_rb * self.unit_len * self.channels,),
                device=dst_z_table.device,
                dtype=self.dtype,
            )
            for i0, i1 in self.slabs.bounds:
                rb = i1 - i0
                stage = stage_flat[: self.m * rb * self.unit_len * self.channels].view(
                    self.m, rb, self.unit_len, self.channels,
                )
                ev = self.slabs.load(i0, i1, stage)
                if ev is not None:
                    torch.cuda.current_stream(dst_z_table.device).wait_event(ev)
                    ev.synchronize()
                dst_z_table[:, i0:i1, :, :].copy_(stage)
            del stage_flat
            return dst_z_table
        row_elems = self.m * self.channels * self.unit_len
        for i0, i1 in self.slabs.bounds:
            rb = i1 - i0
            src = self.slabs.data[i0 * row_elems : i1 * row_elems].view(self.m, rb, self.unit_len, self.channels)
            dst_z_table[:, i0:i1, :, :].copy_(src)
        return dst_z_table

    @torch.no_grad()
    def to_tensor(self, *, device: torch.device | str = "cpu") -> torch.Tensor:
        out = torch.empty(self.shape, dtype=self.dtype, device=device)
        return self.copy_to_tensor(out)

    @torch.no_grad()
    def gather_local_rows_cpu(self, local_rows: torch.Tensor) -> torch.Tensor:
        """Read selected local rows ``local_rows [R]`` on CPU -> ``[M, R, L, C]`` without full table copy."""
        if self.closed or self.slabs.data is None:
            raise RuntimeError("HostOrbitTable is closed")
        rows_cpu = local_rows.detach().cpu().reshape(-1).long()
        r_len = int(rows_cpu.numel())
        out = torch.empty((self.m, r_len, self.unit_len, self.channels), dtype=self.dtype)
        if r_len == 0:
            return out
        row_elems = self.m * self.channels * self.unit_len
        for i0, i1 in self.slabs.bounds:
            mask = (rows_cpu >= i0) & (rows_cpu < i1)
            if not bool(mask.any()):
                continue
            pos = torch.nonzero(mask, as_tuple=False).squeeze(-1)
            rel = rows_cpu[pos] - i0
            slab = self.slabs.data[i0 * row_elems : i1 * row_elems].view(self.m, i1 - i0, self.unit_len, self.channels)
            out[:, pos, :, :] = slab.index_select(1, rel)
        return out

    @torch.no_grad()
    def gather_local_cols_cpu(self, local_cols: torch.Tensor) -> torch.Tensor:
        """Read selected local columns ``local_cols [R]`` on CPU -> ``[M, L, R, C]`` without full table copy."""
        if self.closed or self.slabs.data is None:
            raise RuntimeError("HostOrbitTable is closed")
        cols_cpu = local_cols.detach().cpu().reshape(-1).long()
        c_len = int(cols_cpu.numel())
        out = torch.empty((self.m, self.unit_len, c_len, self.channels), dtype=self.dtype)
        if c_len == 0:
            return out
        row_elems = self.m * self.channels * self.unit_len
        for i0, i1 in self.slabs.bounds:
            slab = self.slabs.data[i0 * row_elems : i1 * row_elems].view(self.m, i1 - i0, self.unit_len, self.channels)
            out[:, i0:i1, :, :] = slab.index_select(2, cols_cpu)
        return out

    def close(self) -> None:
        self.slabs.close()

    def __enter__(self) -> HostOrbitTable:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


# ------------------------------------------------------------------ VirtualPairTable & VirtualBandReader


class VirtualPairTable:
    """Persistent virtual pair representation backed by either a GPU tensor or pinned :class:`HostOrbitTable`."""

    def __init__(
        self,
        data: torch.Tensor | HostOrbitTable,
        layout: BlockTableLayout,
        *,
        device: torch.device | str | None = None,
        meta: dict[str, Any] | None = None,
    ) -> None:
        self.layout = layout
        self.meta: dict[str, Any] = {} if meta is None else dict(meta)
        if isinstance(data, HostOrbitTable):
            if data.closed:
                raise RuntimeError("HostOrbitTable is closed")
            if (data.m, data.unit_len) != (layout.k_phys, layout.unit_len):
                raise ValueError(
                    f"HostOrbitTable shape {data.shape} mismatches layout "
                    f"(k_phys={layout.k_phys}, unit_len={layout.unit_len})"
                )
            self._data: torch.Tensor | HostOrbitTable = data
            self._device = _resolve_device("cpu" if device is None else device)
        elif isinstance(data, torch.Tensor):
            if data.ndim != 4 or tuple(data.shape[:3]) != (layout.k_phys, layout.unit_len, layout.unit_len):
                raise ValueError(
                    f"z_table shape {tuple(data.shape)} mismatches layout "
                    f"(k_phys={layout.k_phys}, unit_len={layout.unit_len})"
                )
            self._data = data
            self._device = _resolve_device(data.device if device is None else device)
        else:
            raise TypeError(f"data must be torch.Tensor or HostOrbitTable, got {type(data).__name__}")

    @classmethod
    def from_dense(
        cls,
        dense_pair: torch.Tensor,
        layout: BlockTableLayout,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
        on_host: bool = False,
        row_band: int = DEFAULT_HOST_ORBIT_ROW_BAND,
        pin: bool | None = None,
    ) -> VirtualPairTable:
        """Project dense ``[N_pad, N_pad, C]`` into a GPU- or host-backed :class:`VirtualPairTable`."""
        eff_dev = _resolve_device(dense_pair.device if device is None else device)
        z = project_dense_to_table(dense_pair, layout, device="cpu" if on_host else eff_dev, dtype=dtype)
        if not on_host:
            return cls(z, layout, device=eff_dev)
        eff_pin = (eff_dev.type == "cuda") if pin is None else bool(pin)
        host = HostOrbitTable(
            layout.k_phys, layout.unit_len, int(z.shape[-1]), z.dtype, row_band=row_band, pin=eff_pin,
        )
        try:
            host.copy_from_tensor(z)
        except BaseException:
            host.close()
            raise
        return cls(host, layout, device=eff_dev)

    @property
    def is_host_backed(self) -> bool:
        return isinstance(self._data, HostOrbitTable)

    @property
    def z_table(self) -> torch.Tensor:
        if isinstance(self._data, HostOrbitTable):
            raise RuntimeError("VirtualPairTable is host-backed; stream via host_table or call to_tensor()")
        return self._data

    @property
    def host_table(self) -> HostOrbitTable:
        if not isinstance(self._data, HostOrbitTable):
            raise RuntimeError("VirtualPairTable is GPU/tensor-backed, not host-backed")
        return self._data

    @property
    def m(self) -> int:
        return self.layout.m

    @property
    def k_phys(self) -> int:
        return self.layout.k_phys

    @property
    def unit_len(self) -> int:
        return self.layout.unit_len

    @property
    def n(self) -> int:
        return self.layout.n_pad

    @property
    def channels(self) -> int:
        return self._data.channels if isinstance(self._data, HostOrbitTable) else int(self._data.shape[-1])

    @property
    def dtype(self) -> torch.dtype:
        return self._data.dtype

    @property
    def device(self) -> torch.device:
        return self._device if isinstance(self._data, HostOrbitTable) else self._data.device

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n, self.n, self.channels)

    @property
    def table_shape(self) -> tuple[int, int, int, int]:
        return (self.k_phys, self.unit_len, self.unit_len, self.channels)

    @property
    def nbytes(self) -> int:
        if isinstance(self._data, HostOrbitTable):
            return self._data.nbytes
        return int(self._data.numel() * self._data.element_size())

    @property
    def closed(self) -> bool:
        return self._data.closed if isinstance(self._data, HostOrbitTable) else False

    @torch.no_grad()
    def to_tensor(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Materialize ``[K_phys, L, L, C]`` on ``device``."""
        dev = self.device if device is None else _resolve_device(device)
        dt = self.dtype if dtype is None else dtype
        if isinstance(self._data, HostOrbitTable):
            t = self._data.to_tensor(device=dev)
            return t if t.dtype == dt else t.to(dtype=dt)
        return self._data.to(device=dev, dtype=dt)

    @torch.no_grad()
    def to_dense(
        self,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Explicitly materialize dense ``[N_pad, N_pad, C]`` (tests and un-sharing verification)."""
        dev = self.device if device is None else _resolve_device(device)
        dt = self.dtype if dtype is None else dtype
        return expand_table_to_dense(self.to_tensor(device=dev, dtype=dt), self.layout, device=dev, dtype=dt)

    @torch.no_grad()
    def rebind_layout(
        self,
        target_layout: BlockTableLayout,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Re-index cyclic ``[M, L, L, C]`` onto a target ``BlockTableLayout`` (e.g. ``M=2 -> K_phys=3``)."""
        if (
            self.layout.m != target_layout.m
            or self.layout.unit_len != target_layout.unit_len
            or self.layout.n_pad != target_layout.n_pad
        ):
            raise ValueError(
                f"source layout (M={self.layout.m}, L={self.layout.unit_len}, N={self.layout.n_pad}) "
                f"incompatible with target layout (M={target_layout.m}, L={target_layout.unit_len}, "
                f"N={target_layout.n_pad})"
            )
        z = self.to_tensor(device=device, dtype=dtype)
        if self.layout.group_type == target_layout.group_type and self.layout.k_phys == target_layout.k_phys:
            return z
        lut_src = self.layout.block_lut.detach().cpu().long()
        idx = torch.tensor(
            [int(lut_src[u_rep, v_rep].item()) for (u_rep, v_rep) in target_layout.rep_pairs],
            device=z.device,
            dtype=torch.long,
        )
        return z.index_select(0, idx).contiguous()

    def close(self) -> None:
        if isinstance(self._data, HostOrbitTable):
            self._data.close()

    def __enter__(self) -> VirtualPairTable:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class VirtualBandReader:
    """Phase-Triggered Streaming Un-sharing: expand row/column bands directly from :class:`VirtualPairTable`.

    Reads bands of shape ``[stop - start, N_pad, C]`` (rows) or ``[N_pad, stop - start, C]``
    (columns) directly from either a GPU-resident or host-backed :class:`VirtualPairTable` and
    writes them into a :class:`~src.runtime.host_grid.HostGrid` without ever allocating a dense
    ``[N_pad, N_pad, C]`` tensor on GPU.
    """

    def __init__(self, pair_table: VirtualPairTable) -> None:
        self.pair_table = pair_table
        self.layout = pair_table.layout
        self.n = int(self.layout.n_pad)
        self.channels = int(pair_table.channels)
        self.dtype = pair_table.dtype
        self.device = pair_table.device
        self._contiguous_valid = _is_contiguous_valid_unit_idx(self.layout.unit_idx)
        self._u_flat_cache: dict[str, torch.Tensor] = {}

    def _u_flat(self, device: torch.device) -> torch.Tensor:
        key = str(device)
        t = self._u_flat_cache.get(key)
        if t is None:
            t = self.layout.unit_idx.reshape(-1).to(device=device, dtype=torch.long)
            self._u_flat_cache[key] = t
        return t

    @torch.no_grad()
    def row_band(
        self,
        start: int,
        stop: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Expand row band ``[start:stop, N_pad, C]`` directly from :class:`VirtualPairTable`."""
        if not 0 <= start <= stop <= self.n:
            raise ValueError(f"row band [{start}, {stop}) outside [0, {self.n}]")
        dev = self.device if device is None else _resolve_device(device)
        dt = self.dtype if dtype is None else dtype
        m, unit_len, c = self.layout.m, self.layout.unit_len, self.channels
        n_pad = self.n
        n_val = m * unit_len
        r_len = stop - start
        out = torch.zeros((r_len, n_pad, c), device=dev, dtype=dt)
        if r_len == 0:
            return out

        if self.pair_table.is_host_backed:
            ru = self.layout.tok_to_copy[start:stop].detach().cpu()
            ri = self.layout.tok_to_local[start:stop].detach().cpu()
            lut_cpu = self.layout.block_lut.detach().cpu().long()
            host = self.pair_table.host_table
            for u in range(m):
                sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
                if sel.numel() == 0:
                    continue
                li = ri[sel]
                gathered = host.gather_local_rows_cpu(li)  # [K_phys, len(sel), L, C]
                h_order = lut_cpu[u]  # [M]
                block = (
                    gathered.index_select(0, h_order)
                    .permute(1, 0, 2, 3)
                    .reshape(int(sel.numel()), n_val, c)
                    .to(device=dev, dtype=dt)
                )
                del gathered
                sel_dev = sel.to(dev)
                if self._contiguous_valid:
                    out[sel_dev, :n_val, :] = block
                else:
                    out[sel_dev[:, None], self._u_flat(dev)[None, :]] = block
                del block
            return out

        z = self.pair_table.z_table
        z_dev = z.device
        ru = self.layout.tok_to_copy[start:stop].to(z_dev)
        ri = self.layout.tok_to_local[start:stop].to(z_dev)
        lut = self.layout.block_lut.to(device=z_dev, dtype=torch.long)
        for u in range(m):
            sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            li = ri[sel]
            h_order = lut[u]
            # Select local rows first so the intermediate is strictly band-sized, never full S_d / M.
            block = (
                z.index_select(1, li)
                .index_select(0, h_order)
                .permute(1, 0, 2, 3)
                .reshape(int(sel.numel()), n_val, c)
                .to(device=dev, dtype=dt)
            )
            sel_dev = sel.to(dev)
            if self._contiguous_valid:
                out[sel_dev, :n_val, :] = block
            else:
                out[sel_dev[:, None], self._u_flat(dev)[None, :]] = block
            del block
        return out

    @torch.no_grad()
    def col_band(
        self,
        start: int,
        stop: int,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Expand column band ``[N_pad, start:stop, C]`` directly from :class:`VirtualPairTable`."""
        if not 0 <= start <= stop <= self.n:
            raise ValueError(f"col band [{start}, {stop}) outside [0, {self.n}]")
        dev = self.device if device is None else _resolve_device(device)
        dt = self.dtype if dtype is None else dtype
        m, unit_len, c = self.layout.m, self.layout.unit_len, self.channels
        n_pad = self.n
        n_val = m * unit_len
        c_len = stop - start
        out = torch.zeros((n_pad, c_len, c), device=dev, dtype=dt)
        if c_len == 0:
            return out

        if self.pair_table.is_host_backed:
            cv = self.layout.tok_to_copy[start:stop].detach().cpu()
            cj = self.layout.tok_to_local[start:stop].detach().cpu()
            lut_cpu = self.layout.block_lut.detach().cpu().long()
            host = self.pair_table.host_table
            for v in range(m):
                sel = torch.nonzero(cv == v, as_tuple=False).squeeze(-1)
                if sel.numel() == 0:
                    continue
                lj = cj[sel]
                gathered = host.gather_local_cols_cpu(lj)  # [K_phys, L, len(sel), C]
                h_order = lut_cpu[:, v]  # [M]
                block = (
                    gathered.index_select(0, h_order)
                    .reshape(n_val, int(sel.numel()), c)
                    .to(device=dev, dtype=dt)
                )
                del gathered
                sel_dev = sel.to(dev)
                if self._contiguous_valid:
                    out[:n_val, sel_dev, :] = block
                else:
                    out[self._u_flat(dev)[:, None], sel_dev[None, :]] = block
                del block
            return out

        z = self.pair_table.z_table
        z_dev = z.device
        cv = self.layout.tok_to_copy[start:stop].to(z_dev)
        cj = self.layout.tok_to_local[start:stop].to(z_dev)
        lut = self.layout.block_lut.to(device=z_dev, dtype=torch.long)
        for v in range(m):
            sel = torch.nonzero(cv == v, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            lj = cj[sel]
            h_order = lut[:, v]
            # Select local columns first so the intermediate is strictly band-sized, never full S_d / M.
            block = (
                z.index_select(2, lj)
                .index_select(0, h_order)
                .reshape(n_val, int(sel.numel()), c)
                .to(device=dev, dtype=dt)
            )
            sel_dev = sel.to(dev)
            if self._contiguous_valid:
                out[:n_val, sel_dev, :] = block
            else:
                out[self._u_flat(dev)[:, None], sel_dev[None, :]] = block
            del block
        return out

    def read_row_bands(
        self,
        band_rows: int | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        """Yield ``(start, stop, row_band)`` across ``[0, n_pad)``."""
        step = self.n if (band_rows is None or int(band_rows) <= 0) else int(band_rows)
        for start, stop in band_bounds(self.n, step):
            yield start, stop, self.row_band(start, stop, device=device, dtype=dtype)

    def read_row_and_col_bands(
        self,
        band_rows: int | None = None,
        *,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
        """Yield ``(start, stop, row_band, col_band)`` across ``[0, n_pad)``."""
        step = self.n if (band_rows is None or int(band_rows) <= 0) else int(band_rows)
        for start, stop in band_bounds(self.n, step):
            yield (
                start,
                stop,
                self.row_band(start, stop, device=device, dtype=dtype),
                self.col_band(start, stop, device=device, dtype=dtype),
            )

    @torch.no_grad()
    def unshare_to_host_grid(
        self,
        host_grid: HostGrid,
        *,
        band_rows: int = DEFAULT_BAND_ROWS,
        device: torch.device | str | None = None,
    ) -> HostGrid:
        """Stream expanded row bands straight into ``host_grid`` without allocating dense ``[N, N, C]`` on GPU.

        When the underlying :class:`VirtualPairTable` is host-backed and ``device`` is ``None``,
        bands expand directly on CPU to avoid a redundant host->GPU->host PCIe round trip. On CUDA,
        each band's store event is synchronized before freeing the band so deferred-free blocks never
        pile up in the caching allocator.
        """
        if host_grid.closed:
            raise RuntimeError("host_grid is closed")
        if host_grid.n != self.n or host_grid.channels != self.channels:
            raise ValueError(
                f"host_grid ({host_grid.n}, {host_grid.channels}) mismatches reader ({self.n}, {self.channels})"
            )
        step = max(1, int(band_rows))
        if host_grid.layout == "tiles":
            # Tiled HostGrid requires bands aligned to host_grid.tile.
            step = max(host_grid.tile, ((step + host_grid.tile - 1) // host_grid.tile) * host_grid.tile)
        if device is None:
            eff_dev = torch.device("cpu") if self.pair_table.is_host_backed else _resolve_device(self.device)
        else:
            eff_dev = _resolve_device(device)
        for start, stop in band_bounds(self.n, step):
            band = self.row_band(start, stop, device=eff_dev, dtype=host_grid.dtype).contiguous()
            done = host_grid.store_rows(start, stop, band)
            if done is not None:
                if eff_dev.type == "cuda":
                    torch.cuda.current_stream(eff_dev).wait_event(done)
                done.synchronize()
            del band
        return host_grid

    @torch.no_grad()
    def materialize_host_grid(
        self,
        *,
        band_rows: int = DEFAULT_BAND_ROWS,
        layout: str = "rows",
        pin: bool | None = None,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> HostGrid:
        """Allocate a :class:`HostGrid` and populate it via :meth:`unshare_to_host_grid` (safe on error)."""
        if device is None:
            eff_dev = torch.device("cpu") if self.pair_table.is_host_backed else _resolve_device(self.device)
            eff_pin = (self.device.type == "cuda") if pin is None else bool(pin)
        else:
            eff_dev = _resolve_device(device)
            eff_pin = (eff_dev.type == "cuda") if pin is None else bool(pin)
        eff_dt = self.dtype if dtype is None else dtype
        grid = HostGrid(self.n, self.channels, eff_dt, layout=layout, pin=eff_pin)
        try:
            return self.unshare_to_host_grid(grid, band_rows=band_rows, device=eff_dev)
        except BaseException:
            grid.close()
            raise
