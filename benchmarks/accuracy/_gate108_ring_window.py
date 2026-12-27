"""Gate 108 Stage 3 (P3a & P3b): Pure-CS Channel-Chunked Zero-Copy Ring-Window TriMul & Pure-Spatial MSAAttention.

Zero ``torch.fft``, zero Butterfly / Group-DFT transforms, zero complex numbers, and zero index gathers.
Reuses ``src/runtime/host_grid.py`` (:class:`HostSlabs`, :func:`band_bounds`, :func:`active_pinned_bytes`)
and ``src/runtime/offload_events.py`` (:func:`get_recorder`) cleanly via public APIs strictly outside ``src/``.

Exact cyclic-orbit contraction identities (where ``Z_orb[h, i, j] = Z[(u, i), ((u + h) % M, j)]``):
  - Outgoing (``einsum("cik,cjk->cij", a, b)``):
      ``O_orb[c, r, i, j] = sum_{t=0..M-1} sum_{k=0..L-1} A_orb[c, t, i, k] * B_orb[c, (t - r) % M, j, k]``
  - Incoming (``einsum("ckj,cki->cij", a, b)``):
      ``O_orb[c, r, i, j] = sum_{t=0..M-1} sum_{k=0..L-1} B_orb[c, (t - r) % M, k, i] * A_orb[c, t, k, j]``

Both directions share the exact same cyclic shift ``start = (M - r) % M`` into a contiguous ``2 * M``-block
double buffer ``B_ring`` of shape ``[cc, 2 * N, L]`` (with ``N = M * L``):
  - Slicing ``B_win = B_ring[:, start * L : (start + M) * L, :]`` yields a zero-copy ``[cc, N, L]`` view
    whose per-channel ``[N, L]`` slices are contiguous (stride ``(2 * N * L, L, 1)``), consumed directly by
    one batched ``torch.bmm`` per output orbit ``r``.

Out-of-core ``T_A = 1`` PCIe accounting (``U = S_d / M = M * L^2 * C * elem_bytes``):
  - Default ``store_gate=False`` (recomputes ``g`` from ``Z_table`` in Stage 3, matching fused epilogue):
      * Host slabs: ``a_slabs`` (reused in place as ``o_slabs``) + ``b_slabs`` = ``2 * U`` (``<= 3 * U``).
      * Stage 1: ``1 * U`` H2D (``Z``) + ``2 * U`` D2H (``a, b``).
      * Stage 2: ``2 * U`` H2D (``a, b`` once, ``T_A = 1``) + ``1 * U`` D2H (``o`` overwriting ``a``).
      * Stage 3: ``2 * U`` H2D (``o, Z``) + ``1 * U`` D2H (updated ``Z``).
      * Total: ``5 * U`` H2D + ``4 * U`` D2H = ``9 * S_d / M``.
  - Optional ``store_gate=True`` (persists ``g_slabs`` across Stages 1 and 3):
      * Host slabs: ``a_slabs`` (reused as ``o_slabs``) + ``b_slabs`` + ``g_slabs`` = ``3 * U``.
      * Stage 1: ``1 * U`` H2D + ``3 * U`` D2H; Stage 2: ``2 * U`` H2D + ``1 * U`` D2H;
        Stage 3: ``(3 if residual else 2) * U`` H2D + ``1 * U`` D2H.
      * Total: ``11 * S_d / M`` (``residual=True``) or ``10 * S_d / M`` (``residual=False``).
"""

from __future__ import annotations

import os
import time
from typing import Any

import torch

from src.kernels.constants import ADDITIVE_MASK_VALUE
from src.kernels.primitives import layer_norm, linear
from src.kernels.triangle_multiplication import (
    TriangleMultiplicationStages,
    TriangleMultiplicationWeights,
)
from src.ops import attention as attention_ops
from src.ops import msa as msa_ops
from src.ops.weights import MSAAttentionWeights
from src.runtime.host_grid import HostSlabs, active_pinned_bytes, band_bounds
from src.runtime.offload_events import get_recorder
from src.runtime.policy import FastPolicy
from src.stacks.conventions import TrunkConventions

__all__ = [
    "DEFAULT_OOC_CHANNEL_CHUNK",
    "DEFAULT_OOC_ROW_BAND",
    "DEFAULT_RING_CHANNEL_CHUNK",
    "GIB",
    "HostOrbitTable",
    "HostRingScratchSlabs",
    "active_pinned_bytes",
    "contract_orbit_chunk_ring_window",
    "orbit_msa_attention_spatial",
    "orbit_trimul_ring_window",
    "orbit_trimul_ring_window_ooc",
    "ring_window_start_index",
]

DEFAULT_RING_CHANNEL_CHUNK: int = 32
DEFAULT_OOC_CHANNEL_CHUNK: int = 16
DEFAULT_OOC_ROW_BAND: int = 256
GIB: float = float(2**30)


def _resolve_device(device: torch.device | str) -> torch.device:
    dev = torch.device(device)
    if dev.type == "cuda" and dev.index is None:
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _validate_backend(backend: str, device: torch.device) -> str:
    if backend not in ("torch", "triton", "cute"):
        raise ValueError(f"backend must be 'torch', 'triton', or 'cute', got {backend!r}")
    if backend == "cute" and device.type != "cuda":
        raise RuntimeError(f"backend 'cute' requires a CUDA device, got {device}; no fallback")
    if backend == "triton" and device.type != "cuda" and os.environ.get("TRITON_INTERPRET") != "1":
        raise RuntimeError(
            f"backend 'triton' requires a CUDA device (or TRITON_INTERPRET=1), got {device}; no fallback"
        )
    return backend


def _weights_on_device(
    w: TriangleMultiplicationWeights,
    device: torch.device,
) -> TriangleMultiplicationWeights:
    if w.ln_scale.device == device:
        return w
    return TriangleMultiplicationWeights(
        ln_scale=w.ln_scale.to(device=device),
        ln_offset=w.ln_offset.to(device=device),
        w_projection=w.w_projection.to(device=device),
        w_gate=w.w_gate.to(device=device),
        center_scale=w.center_scale.to(device=device),
        center_offset=w.center_offset.to(device=device),
        w_output=w.w_output.to(device=device),
        w_gating=w.w_gating.to(device=device),
    )


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def ring_window_start_index(m: int, r: int) -> int:
    """Return cyclic window start offset ``(m - r) % m`` in the ``2 * m`` double buffer for output orbit ``r``.

    At block index ``t in 0..m-1`` inside slice ``[start : start + m]``, ``(start + t) % m == (t - r) % m``,
    matching both outgoing ``sum_t A[t] B[(t - r) % m]^T`` and incoming ``sum_t B[(t - r) % m]^T A[t]``.
    """
    if m < 1:
        raise ValueError(f"m must be positive, got {m}")
    return (int(m) - int(r)) % int(m)


# ------------------------------------------------------------------ 1. In-VRAM Pure-CS Ring-Window TriMul


@torch.no_grad()
def contract_orbit_chunk_ring_window(
    ac: torch.Tensor,  # [cc, M, L, L]
    bc: torch.Tensor,  # [cc, M, L, L]
    *,
    outgoing: bool,
    gemm_dt: torch.dtype,
    out_dt: torch.dtype,
) -> torch.Tensor:
    """Pure-CS zero-copy Ring-Window contraction on one channel chunk ``[cc, M, L, L] -> [cc, M, L, L]``.

    Builds one contiguous ``2 * M`` double buffer ``b_ring [cc, 2 * N, L]`` (``N = M * L``) and runs
    ``M`` fat ``torch.bmm`` calls over zero-copy ``[cc, N, L]`` slices with zero gathers, zero copies,
    and zero FFT/Butterfly transforms.
    """
    cc, m, unit_len, unit_len_2 = (int(x) for x in ac.shape)
    if unit_len != unit_len_2 or tuple(bc.shape) != (cc, m, unit_len, unit_len):
        raise ValueError(f"expected matching [cc, M, L, L] tensors, got {tuple(ac.shape)} and {tuple(bc.shape)}")
    dev = ac.device
    n_tot = m * unit_len

    ac_g = ac if ac.dtype == gemm_dt else ac.to(dtype=gemm_dt)
    bc_g = bc if bc.dtype == gemm_dt else bc.to(dtype=gemm_dt)

    if outgoing:
        # A_mat[c, i, t * L + k] = A_orb[c, t, i, k] -> [cc, L, N]
        a_mat = ac_g.permute(0, 2, 1, 3).reshape(cc, unit_len, n_tot).contiguous()
        # B_block[c, s, k, j] = B_orb[c, s, j, k] -> double buffer [cc, 2 * N, L]
        b_t = bc_g.transpose(2, 3)
        b_ring = torch.cat([b_t, b_t], dim=1).reshape(cc, 2 * n_tot, unit_len)
        del b_t
    else:
        # A_mat[c, t * L + k, j] = A_orb[c, t, k, j] -> [cc, N, L]
        a_mat = ac_g.reshape(cc, n_tot, unit_len).contiguous()
        # B_block[c, s, k, i] = B_orb[c, s, k, i] -> double buffer [cc, 2 * N, L]
        b_ring = torch.cat([bc_g, bc_g], dim=1).reshape(cc, 2 * n_tot, unit_len)
    del ac_g, bc_g

    out = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=out_dt)
    elem_bytes = b_ring.element_size()
    ring_ptr = b_ring.data_ptr()
    direct_out = gemm_dt == out_dt

    for r in range(m):
        start = ring_window_start_index(m, r)
        # Single zero-copy [cc, N, L] window with contiguous per-channel [N, L] stride (2 * N * L, L, 1).
        b_win = b_ring[:, start * unit_len : (start + m) * unit_len, :]
        if b_win.data_ptr() != ring_ptr + start * unit_len * unit_len * elem_bytes or not b_win[0].is_contiguous():
            raise RuntimeError("Ring-Window slice unexpectedly copied or lost inner contiguity")
        if outgoing:
            if direct_out:
                torch.bmm(a_mat, b_win, out=out[:, r])
            else:
                out[:, r] = torch.bmm(a_mat, b_win).to(dtype=out_dt)
        else:
            if direct_out:
                torch.bmm(b_win.transpose(1, 2), a_mat, out=out[:, r])
            else:
                out[:, r] = torch.bmm(b_win.transpose(1, 2), a_mat).to(dtype=out_dt)

    del a_mat, b_ring
    return out


@torch.no_grad()
def orbit_trimul_ring_window(
    w: TriangleMultiplicationWeights,
    z_orb: torch.Tensor,  # [M, L, L, C], updated in place!
    *,
    outgoing: bool,
    fast_variance: bool,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = DEFAULT_RING_CHANNEL_CHUNK,
    backend: str = "torch",
) -> torch.Tensor:
    """In-VRAM Pure-CS Channel-Chunked Zero-Copy Ring-Window Triangle Multiplication on ``z_orb [M, L, L, C]``.

    Matches ``gate103.orbit_trimul_fft_fast`` conventions and fused CuTe/Triton Stage-1/Stage-3 kernels
    while executing Stage 2 purely in spatial domain via zero-copy Ring-Window ``torch.bmm``s (zero FFT,
    zero Butterfly, zero complex numbers).
    """
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if z_orb.ndim != 4 or z_orb.shape[1] != z_orb.shape[2]:
        raise ValueError(f"z_orb must be [M, L, L, C], got {tuple(z_orb.shape)}")
    m, unit_len, _, c = (int(x) for x in z_orb.shape)
    dev = z_orb.device
    dt = z_orb.dtype
    _validate_backend(backend, dev)
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    chunk = max(1, min(c, int(channel_chunk)))

    if backend in ("triton", "cute") and dt in (torch.bfloat16, torch.float16):
        w_dev = _weights_on_device(w, dev)
        stages = TriangleMultiplicationStages(
            w_dev, z_orb, contraction="cublas", fast_variance=fast_variance, backend=backend,
        )
        z_flat = z_orb.reshape(m * unit_len, unit_len, c)
        mask_ones = torch.ones((m * unit_len, unit_len), device=dev, dtype=dt)
        a = stages.operand_a(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        b = stages.operand(z_flat, mask_ones).view(c, m, unit_len, unit_len)
        del mask_ones

        for c0 in range(0, c, chunk):
            c1 = min(c0 + chunk, c)
            out_c = contract_orbit_chunk_ring_window(
                a[c0:c1], b[c0:c1], outgoing=outgoing, gemm_dt=gemm_dt, out_dt=dt,
            )
            a[c0:c1].copy_(out_c)
            del out_c
        del b

        stages._epilogue(a.view(c, m * unit_len, unit_len), z_flat, z_flat, residual=True)
        del a
        return z_orb

    # Pure PyTorch / CPU / FP32 3-stage Ring-Window path.
    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    x = layer_norm(z_orb, ln_s, ln_o, fast_variance=fast_variance)  # [M, L, L, C], dt

    w_ga_all = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa_all = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb_all = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb_all = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()

    raw_out = torch.empty((m, unit_len, unit_len, c), device=dev, dtype=torch.float32)
    for c0 in range(0, c, chunk):
        c1 = min(c0 + chunk, c)
        a = torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float()
        b = torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float()
        ac = a.permute(3, 0, 1, 2).contiguous()  # [cc, M, L, L]
        bc = b.permute(3, 0, 1, 2).contiguous()
        del a, b

        out_c = contract_orbit_chunk_ring_window(
            ac, bc, outgoing=outgoing, gemm_dt=gemm_dt, out_dt=torch.float32,
        )
        del ac, bc
        raw_out[:, :, :, c0:c1] = out_c.permute(1, 2, 3, 0)
        del out_c

    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    normed = layer_norm(raw_out, cs, co, fast_variance=fast_variance).to(dtype=dt)
    del raw_out
    out_proj = linear(normed, w.w_output.to(device=dev, dtype=dt))
    del normed
    out_gate = torch.sigmoid(linear(x, w.w_gating.to(device=dev, dtype=dt)))
    del x
    z_orb.add_(out_proj * out_gate)
    del out_proj, out_gate
    return z_orb


# ------------------------------------------------------------------ 2. Out-of-Core T_A = 1 Ring-Window TriMul


class HostOrbitTable:
    """Pinned host-resident cyclic-orbit pair table ``[M, L, L, C]`` backed by one public :class:`HostSlabs`.

    Stores row slabs ``(i0, i1)`` of shape ``[M, i1 - i0, L, C]`` contiguously inside
    ``HostSlabs(n=L, channels=M * C, dtype=dtype, slab=row_band, pin=pin)``, consuming exactly
    ``S_d / M = M * L^2 * C * elem_size`` bytes with zero duplicate staging copy.
    """

    def __init__(
        self,
        m: int,
        unit_len: int,
        channels: int,
        dtype: torch.dtype,
        *,
        row_band: int = DEFAULT_OOC_ROW_BAND,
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
    def fill_uniform_(self, low: float = -0.2, high: float = 0.2, *, seed: int = 108) -> None:
        """Fill the host table in place in bounded chunks without allocating a second host copy."""
        if self.closed or self.slabs.data is None:
            raise RuntimeError("HostOrbitTable is closed")
        gen = torch.Generator(device="cpu").manual_seed(int(seed))
        flat = self.slabs.data
        chunk_elems = 1 << 24  # 16M elements (~32 MiB BF16) per chunk
        for off in range(0, int(flat.numel()), chunk_elems):
            flat[off : off + chunk_elems].uniform_(low, high, generator=gen)

    @torch.no_grad()
    def copy_from_tensor(self, z_orb: torch.Tensor) -> None:
        """Copy a ``[M, L, L, C]`` tensor (CPU or GPU) into host row slabs without extra whole-table copies."""
        if self.closed:
            raise RuntimeError("HostOrbitTable is closed")
        if tuple(z_orb.shape) != self.shape or z_orb.dtype != self.dtype:
            raise ValueError(
                f"expected {self.dtype} tensor of shape {self.shape}, got {z_orb.dtype} {tuple(z_orb.shape)}"
            )
        z_cpu = z_orb.detach().cpu()
        assert self.slabs.data is not None
        row_elems = self.m * self.channels * self.unit_len
        for i0, i1 in self.slabs.bounds:
            rb = i1 - i0
            dst = self.slabs.data[i0 * row_elems : i1 * row_elems].view(self.m, rb, self.unit_len, self.channels)
            dst.copy_(z_cpu[:, i0:i1, :, :])

    @torch.no_grad()
    def copy_to_tensor(self, dst_z_orb: torch.Tensor) -> torch.Tensor:
        """Copy host row slabs back into ``dst_z_orb [M, L, L, C]`` (CPU or GPU)."""
        if self.closed or self.slabs.data is None:
            raise RuntimeError("HostOrbitTable is closed")
        if tuple(dst_z_orb.shape) != self.shape or dst_z_orb.dtype != self.dtype:
            raise ValueError(
                f"expected {self.dtype} tensor of shape {self.shape}, got {dst_z_orb.dtype} {tuple(dst_z_orb.shape)}"
            )
        row_elems = self.m * self.channels * self.unit_len
        for i0, i1 in self.slabs.bounds:
            rb = i1 - i0
            src = self.slabs.data[i0 * row_elems : i1 * row_elems].view(self.m, rb, self.unit_len, self.channels)
            dst_z_orb[:, i0:i1, :, :].copy_(src.to(device=dst_z_orb.device))
        return dst_z_orb

    @torch.no_grad()
    def to_tensor(self, *, device: torch.device | str = "cpu") -> torch.Tensor:
        out = torch.empty(self.shape, dtype=self.dtype, device=device)
        return self.copy_to_tensor(out)

    def close(self) -> None:
        self.slabs.close()

    def __enter__(self) -> HostOrbitTable:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


class HostRingScratchSlabs:
    """Pre-allocated channel-chunked pinned :class:`HostSlabs` workspace for :func:`orbit_trimul_ring_window_ooc`.

    Mirrors ``pair_stream.py``'s pre-pinned :class:`HostSlabs` so callers can separate one-time
    ``cudaHostRegister`` page-lock cost from steady-state compute + PCIe wall time.
    """

    def __init__(
        self,
        m: int,
        unit_len: int,
        channels: int,
        dtype: torch.dtype,
        *,
        channel_chunk: int = DEFAULT_OOC_CHANNEL_CHUNK,
        row_band: int = DEFAULT_OOC_ROW_BAND,
        store_gate: bool = False,
        pin: bool = True,
    ) -> None:
        if m <= 0 or unit_len <= 0 or channels <= 0 or channel_chunk <= 0 or row_band <= 0:
            raise ValueError(
                f"m, unit_len, channels, channel_chunk, row_band must be positive, "
                f"got ({m}, {unit_len}, {channels}, {channel_chunk}, {row_band})"
            )
        self.m = int(m)
        self.unit_len = int(unit_len)
        self.channels = int(channels)
        self.dtype = dtype
        self.channel_chunk = max(1, min(self.channels, int(channel_chunk)))
        self.row_band = min(self.unit_len, int(row_band))
        self.store_gate = bool(store_gate)
        self.chunk_bounds = band_bounds(self.channels, self.channel_chunk)
        self.a_chunk_slabs: list[HostSlabs] = []
        self.b_chunk_slabs: list[HostSlabs] = []
        self.g_slabs: HostSlabs | None = None
        try:
            for c0, c1 in self.chunk_bounds:
                cc = c1 - c0
                self.a_chunk_slabs.append(HostSlabs(self.unit_len, self.m * cc, dtype, slab=self.row_band, pin=pin))
                self.b_chunk_slabs.append(HostSlabs(self.unit_len, self.m * cc, dtype, slab=self.row_band, pin=pin))
            if self.store_gate:
                self.g_slabs = HostSlabs(self.unit_len, self.m * self.channels, dtype, slab=self.row_band, pin=pin)
        except BaseException:
            self.close()
            raise

    @property
    def nbytes(self) -> int:
        return (
            sum(int(s.nbytes) for s in self.a_chunk_slabs)
            + sum(int(s.nbytes) for s in self.b_chunk_slabs)
            + (0 if self.g_slabs is None else int(self.g_slabs.nbytes))
        )

    @property
    def page_lock_s(self) -> float:
        return (
            sum(float(s.register_s) for s in self.a_chunk_slabs)
            + sum(float(s.register_s) for s in self.b_chunk_slabs)
            + (0.0 if self.g_slabs is None else float(self.g_slabs.register_s))
        )

    @property
    def closed(self) -> bool:
        slabs = [*self.a_chunk_slabs, *self.b_chunk_slabs]
        if self.g_slabs is not None:
            slabs.append(self.g_slabs)
        return all(sl.closed for sl in slabs)

    def close(self) -> None:
        for sl in self.a_chunk_slabs:
            sl.close()
        for sl in self.b_chunk_slabs:
            sl.close()
        if self.g_slabs is not None:
            self.g_slabs.close()

    def __enter__(self) -> HostRingScratchSlabs:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()


def _sync_event(device: torch.device, event: Any) -> None:
    """Order ``current_stream`` after ``event`` and synchronize on host so reused staging buffers never pile up."""
    if event is None:
        return
    if device.type == "cuda":
        torch.cuda.current_stream(device).wait_event(event)
    sync_fn = getattr(event, "synchronize", None)
    if callable(sync_fn):
        sync_fn()


def _wait_store_streams(device: torch.device, slabs_list: list[HostSlabs]) -> None:
    if device.type != "cuda":
        return
    cur = torch.cuda.current_stream(device)
    for sl in slabs_list:
        cur.wait_stream(sl.stream("store", device))


@torch.no_grad()
def orbit_trimul_ring_window_ooc(
    w: TriangleMultiplicationWeights,
    z_table: torch.Tensor | HostOrbitTable,
    *,
    outgoing: bool,
    fast_variance: bool,
    device: torch.device | str | None = None,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = DEFAULT_OOC_CHANNEL_CHUNK,
    row_band: int = DEFAULT_OOC_ROW_BAND,
    backend: str = "torch",
    residual: bool = True,
    store_gate: bool = False,
    pin: bool | None = None,
    scratch_slabs: HostRingScratchSlabs | None = None,
    recorder_phase_prefix: str | None = None,
) -> tuple[torch.Tensor | HostOrbitTable, dict[str, Any]]:
    """Out-of-Core ``T_A = 1`` Channel-Chunked Zero-Copy Ring-Window ``TriMul`` over pinned :class:`HostSlabs`.

    Streams ``Z_table [M, L, L, C]`` between pinned host slabs and ``device`` across three exact stages
    using fixed pre-allocated GPU staging buffers synchronized per slot/chunk so ``CUDACachingAllocator``
    deferred-free blocks never pile up (Stage 1/3 ``<= 8 GiB``, Stage 2 ``<= 20 GiB`` at ``16k M=2``):
      - Stage 1: stream ``Z_table`` row bands -> GPU, project ``a, b`` (and ``g`` when ``store_gate=True``),
        store into channel-chunked pinned ``HostSlabs`` via 2-slot ping-pong staging buffers.
      - Stage 2 (``T_A = 1``): for each channel chunk ``c0:c1``, load ``a_c`` and ``b_c`` ONCE into one
        reusable ``[L, cc, M, L]`` staging buffer, build ``B_ring [cc, 2 * N, L]`` in GPU HBM, execute ``M``
        contiguous zero-copy Ring-Window ``torch.bmm``s, and overwrite ``a_c`` slab in place with ``o_c``.
      - Stage 3: stream ``o`` + ``Z_table`` (plus ``g`` if ``store_gate=True``) row bands -> GPU via 2-slot
        ping-pong ``Z`` staging buffers, apply CenterNorm + output linear + gate (+ residual), and store
        updated ``Z_table`` back to pinned host.

    Accepts optional pre-allocated ``scratch_slabs`` (:class:`HostRingScratchSlabs`) so callers can exclude
    one-time ``cudaHostRegister`` cost from steady-state timings. Closes every owned pinned buffer in
    ``finally:`` so ``active_pinned_bytes() == 0`` on exit or error.
    """
    if not isinstance(fast_variance, bool):
        raise TypeError(f"fast_variance must be True or False, got {fast_variance!r}")
    if store_gate and backend in ("triton", "cute"):
        raise NotImplementedError(
            f"orbit_trimul_ring_window_ooc with store_gate=True is not supported on backend={backend!r}; "
            f"fused triton/cute epilogue recomputes gate in Stage 3 (use store_gate=False or backend='torch')"
        )
    if isinstance(z_table, HostOrbitTable):
        if z_table.closed:
            raise RuntimeError("z_table HostOrbitTable is closed")
        own_z_table = False
        host_z = z_table
        m, unit_len, c = z_table.m, z_table.unit_len, z_table.channels
        dt = z_table.dtype
        eff_row_band = z_table.row_band
        dev = _resolve_device("cuda:0" if (device is None and torch.cuda.is_available()) else (device or "cpu"))
    else:
        if z_table.ndim != 4 or z_table.shape[1] != z_table.shape[2]:
            raise ValueError(f"z_table must be [M, L, L, C], got {tuple(z_table.shape)}")
        own_z_table = True
        m, unit_len, _, c = (int(x) for x in z_table.shape)
        dt = z_table.dtype
        eff_row_band = min(unit_len, max(1, int(row_band)))
        dev = _resolve_device(z_table.device if device is None else device)
        host_z = None

    _validate_backend(backend, dev)
    eff_pin = (dev.type == "cuda") if pin is None else bool(pin)
    eff_chunk = max(1, min(c, int(channel_chunk)))
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    elem_bytes = int(torch.empty((), dtype=dt).element_size())
    unit_bytes = m * unit_len * unit_len * c * elem_bytes  # S_d / M
    dense_s_d_bytes = m * unit_bytes
    n_tot = m * unit_len

    chunk_bounds = band_bounds(c, eff_chunk)
    max_cc = max(c1 - c0 for c0, c1 in chunk_bounds)
    row_bounds = band_bounds(unit_len, eff_row_band)

    if scratch_slabs is not None:
        if scratch_slabs.closed:
            raise RuntimeError("scratch_slabs HostRingScratchSlabs is closed")
        expected_spec = (m, unit_len, c, dt, eff_chunk, eff_row_band, bool(store_gate))
        actual_spec = (
            scratch_slabs.m,
            scratch_slabs.unit_len,
            scratch_slabs.channels,
            scratch_slabs.dtype,
            scratch_slabs.channel_chunk,
            scratch_slabs.row_band,
            scratch_slabs.store_gate,
        )
        if actual_spec != expected_spec:
            raise ValueError(f"scratch_slabs spec {actual_spec} mismatches expected {expected_spec}")

    w_dev = _weights_on_device(w, dev)
    use_fused_stages = backend in ("triton", "cute") and dt in (torch.bfloat16, torch.float16)
    stage13_backend = backend if use_fused_stages else "torch"
    stages = (
        TriangleMultiplicationStages(
            w_dev, torch.empty(0, device=dev, dtype=dt), contraction="cublas", fast_variance=fast_variance,
            backend=backend,
        )
        if use_fused_stages
        else None
    )

    if not use_fused_stages:
        ln_s = w_dev.ln_scale
        ln_o = w_dev.ln_offset
        w_ga_all = w_dev.w_gate[:, 0::2].to(dtype=dt).contiguous()
        w_pa_all = w_dev.w_projection[:, 0::2].to(dtype=dt).contiguous()
        w_gb_all = w_dev.w_gate[:, 1::2].to(dtype=dt).contiguous()
        w_pb_all = w_dev.w_projection[:, 1::2].to(dtype=dt).contiguous()
        cs_f32 = w_dev.center_scale.to(dtype=torch.float32)
        co_f32 = w_dev.center_offset.to(dtype=torch.float32)
        w_out_dt = w_dev.w_output.to(dtype=dt)
        w_gating_dt = w_dev.w_gating.to(dtype=dt)

    own_scratch = scratch_slabs is None
    active_scratch: HostRingScratchSlabs | None = scratch_slabs

    stage1_h2d = 0
    stage1_d2h = 0
    stage2_h2d = 0
    stage2_d2h = 0
    stage3_h2d = 0
    stage3_d2h = 0
    stage1_s = 0.0
    stage2_s = 0.0
    stage3_s = 0.0
    peak_slab_bytes = 0
    peak_pinned_observed = active_pinned_bytes()
    page_lock_s = 0.0
    rec = get_recorder() if dev.type == "cuda" else None

    try:
        if own_z_table:
            assert isinstance(z_table, torch.Tensor)
            host_z = HostOrbitTable(m, unit_len, c, dt, row_band=eff_row_band, pin=eff_pin)
            host_z.copy_from_tensor(z_table)
            page_lock_s += host_z.page_lock_s
        assert host_z is not None
        z_slabs = host_z.slabs

        if own_scratch:
            active_scratch = HostRingScratchSlabs(
                m, unit_len, c, dt, channel_chunk=eff_chunk, row_band=eff_row_band,
                store_gate=store_gate, pin=eff_pin,
            )
            page_lock_s += active_scratch.page_lock_s
        assert active_scratch is not None
        a_chunk_slabs = active_scratch.a_chunk_slabs
        b_chunk_slabs = active_scratch.b_chunk_slabs
        g_slabs = active_scratch.g_slabs

        peak_slab_bytes = active_scratch.nbytes
        peak_pinned_observed = max(peak_pinned_observed, active_pinned_bytes())

        # ---------------- Stage 1: Z_table -> GPU (1 * S_d / M H2D), project a, b (, g) -> HostSlabs
        # Fixed pre-allocated staging buffers (1 Z band + 2-slot ping-pong D2H) keep VRAM <= 8 GiB at 16k M=2.
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage1")
        _sync_if_cuda(dev)
        t1_0 = time.perf_counter()

        band_max_elems = m * eff_row_band * unit_len * c
        z_band_flat = torch.empty(band_max_elems, device=dev, dtype=dt)
        a_d2h_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)]
        b_d2h_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)]
        g_d2h_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)] if g_slabs is not None else None
        slot_events: list[list[Any]] = [[], []]
        mask_ones_buf = (
            torch.ones((m * eff_row_band, unit_len), device=dev, dtype=dt) if use_fused_stages else None
        )

        for k, (i0, i1) in enumerate(row_bounds):
            rb = i1 - i0
            slot = k % 2
            rb_elems = m * rb * unit_len * c

            # Synchronize slot's previous D2H stores (2 iterations ago) on CPU before reusing staging memory.
            for ev in slot_events[slot]:
                _sync_event(dev, ev)
            slot_events[slot] = []

            z_band = z_band_flat[:rb_elems].view(m, rb, unit_len, c)
            ev_z = z_slabs.load(i0, i1, z_band)
            stage1_h2d += int(rb_elems * elem_bytes)
            _sync_event(dev, ev_z)

            if use_fused_stages:
                assert stages is not None and mask_ones_buf is not None
                z_flat = z_band.view(m * rb, unit_len, c)
                m_ones = mask_ones_buf[: m * rb]
                a_all = stages.operand_a(z_flat, m_ones).view(c, m, rb, unit_len)
                b_all = stages.operand(z_flat, m_ones).view(c, m, rb, unit_len)
                del z_flat
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    a_sub = a_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    b_sub = b_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    a_sub.copy_(a_all[c0:c1].permute(2, 0, 1, 3))
                    b_sub.copy_(b_all[c0:c1].permute(2, 0, 1, 3))
                    ev_a = a_chunk_slabs[ci].store(i0, i1, a_sub)
                    ev_b = b_chunk_slabs[ci].store(i0, i1, b_sub)
                    stage1_d2h += int(2 * sub_elems * elem_bytes)
                    slot_events[slot].extend((ev_a, ev_b))
                del a_all, b_all
            else:
                x = layer_norm(z_band, ln_s, ln_o, fast_variance=fast_variance)  # [M, rb, L, C]
                if g_slabs is not None and g_d2h_slots is not None:
                    g_band = g_d2h_slots[slot][:rb_elems].view(m, rb, unit_len, c)
                    g_band.copy_(torch.sigmoid(linear(x, w_gating_dt)).to(dtype=dt))
                    ev_g = g_slabs.store(i0, i1, g_band)
                    stage1_d2h += int(rb_elems * elem_bytes)
                    slot_events[slot].append(ev_g)
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    off = c0 * rb * m * unit_len
                    sub_elems = cc * rb * m * unit_len
                    a_f = (
                        torch.sigmoid(linear(x, w_ga_all[:, c0:c1]).float()) * linear(x, w_pa_all[:, c0:c1]).float()
                    ).to(dtype=dt)
                    b_f = (
                        torch.sigmoid(linear(x, w_gb_all[:, c0:c1]).float()) * linear(x, w_pb_all[:, c0:c1]).float()
                    ).to(dtype=dt)
                    a_sub = a_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    b_sub = b_d2h_slots[slot][off : off + sub_elems].view(rb, cc, m, unit_len)
                    a_sub.copy_(a_f.permute(1, 3, 0, 2))
                    b_sub.copy_(b_f.permute(1, 3, 0, 2))
                    del a_f, b_f
                    ev_a = a_chunk_slabs[ci].store(i0, i1, a_sub)
                    ev_b = b_chunk_slabs[ci].store(i0, i1, b_sub)
                    stage1_d2h += int(2 * sub_elems * elem_bytes)
                    slot_events[slot].extend((ev_a, ev_b))
                del x

        for evs in slot_events:
            for ev in evs:
                _sync_event(dev, ev)
        wait_list = [*a_chunk_slabs, *b_chunk_slabs]
        if g_slabs is not None:
            wait_list.append(g_slabs)
        _wait_store_streams(dev, wait_list)
        _sync_if_cuda(dev)
        del z_band_flat, a_d2h_slots, b_d2h_slots, g_d2h_slots, slot_events, mask_ones_buf
        stage1_s = time.perf_counter() - t1_0

        # ---------------- Stage 2: T_A = 1 Channel-Chunked Zero-Copy Ring-Window Contraction
        # Single reusable io_stage_flat [L, max_cc, M, L] synchronized per H2D/D2H keeps peak <= 20 GiB at 16k M=2.
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage2")
        _sync_if_cuda(dev)
        t2_0 = time.perf_counter()

        io_stage_flat = torch.empty(unit_len * max_cc * m * unit_len, device=dev, dtype=dt)

        for ci, (c0, c1) in enumerate(chunk_bounds):
            cc = c1 - c0
            stage_elems = unit_len * cc * m * unit_len
            a_stage = io_stage_flat[:stage_elems].view(unit_len, cc, m, unit_len)
            ev_a = None
            for i0, i1 in row_bounds:
                ev_a = a_chunk_slabs[ci].load(i0, i1, a_stage[i0:i1])
                stage2_h2d += int(a_stage[i0:i1].numel() * elem_bytes)
            _sync_event(dev, ev_a)

            if outgoing:
                # a_stage[i, c, t, k] -> a_mat[c, i, t * L + k]
                a_mat = a_stage.permute(1, 0, 2, 3).reshape(cc, unit_len, n_tot).to(dtype=gemm_dt).contiguous()
            else:
                # a_stage[k, c, t, j] -> a_mat[c, t * L + k, j]
                a_mat = a_stage.permute(1, 2, 0, 3).reshape(cc, n_tot, unit_len).to(dtype=gemm_dt).contiguous()
            if a_mat.data_ptr() == io_stage_flat.data_ptr():
                a_mat = a_mat.clone()

            # Reuse io_stage_flat for b_c (load waits on current_stream finishing a_mat!).
            b_stage = io_stage_flat[:stage_elems].view(unit_len, cc, m, unit_len)
            ev_b = None
            for i0, i1 in row_bounds:
                ev_b = b_chunk_slabs[ci].load(i0, i1, b_stage[i0:i1])
                stage2_h2d += int(b_stage[i0:i1].numel() * elem_bytes)
            _sync_event(dev, ev_b)

            if outgoing:
                # b_stage[j, c, s, k] -> b_t[c, s, k, j] -> b_ring[cc, 2 * N, L]
                b_t = b_stage.permute(1, 2, 3, 0)
                b_ring = torch.cat([b_t, b_t], dim=1).reshape(cc, 2 * n_tot, unit_len)
                del b_t
            else:
                # b_stage[k, c, s, i] -> b_p[c, s, k, i] -> b_ring[cc, 2 * N, L]
                b_p = b_stage.permute(1, 2, 0, 3)
                b_ring = torch.cat([b_p, b_p], dim=1).reshape(cc, 2 * n_tot, unit_len)
                del b_p
            if b_ring.dtype != gemm_dt:
                b_ring = b_ring.to(dtype=gemm_dt)

            # Execute M zero-copy Ring-Window bmm calls in GPU HBM.
            o_chunk = torch.empty((cc, m, unit_len, unit_len), device=dev, dtype=dt)
            b_elem = b_ring.element_size()
            ring_ptr = b_ring.data_ptr()
            direct_out = gemm_dt == dt
            for r in range(m):
                start = ring_window_start_index(m, r)
                b_win = b_ring[:, start * unit_len : (start + m) * unit_len, :]
                if b_win.data_ptr() != ring_ptr + start * unit_len * unit_len * b_elem or not b_win[0].is_contiguous():
                    raise RuntimeError("OOC Ring-Window slice unexpectedly copied or lost inner contiguity")
                if outgoing:
                    if direct_out:
                        torch.bmm(a_mat, b_win, out=o_chunk[:, r])
                    else:
                        o_chunk[:, r] = torch.bmm(a_mat, b_win).to(dtype=dt)
                else:
                    if direct_out:
                        torch.bmm(b_win.transpose(1, 2), a_mat, out=o_chunk[:, r])
                    else:
                        o_chunk[:, r] = torch.bmm(b_win.transpose(1, 2), a_mat).to(dtype=dt)
            del a_mat, b_ring

            # Copy o_chunk into reusable io_stage_flat and overwrite a_chunk_slabs[ci] in place.
            o_stage = io_stage_flat[:stage_elems].view(unit_len, cc, m, unit_len)
            o_stage.copy_(o_chunk.permute(2, 0, 1, 3))
            del o_chunk
            ev_o = None
            for i0, i1 in row_bounds:
                ev_o = a_chunk_slabs[ci].store(i0, i1, o_stage[i0:i1])
                stage2_d2h += int(o_stage[i0:i1].numel() * elem_bytes)
            _sync_event(dev, ev_o)

        _wait_store_streams(dev, a_chunk_slabs)
        _sync_if_cuda(dev)
        del io_stage_flat
        if own_scratch:
            # Release owned b_chunk_slabs immediately after Stage 2 completes.
            for sl in b_chunk_slabs:
                sl.close()
        stage2_s = time.perf_counter() - t2_0

        # ---------------- Stage 3: CenterNorm + Output Projection + Gate + Residual -> Z_table
        # Fixed pre-allocated staging buffers (2-slot Z ping-pong + 1 reusable o_sub/o_band) keep VRAM <= 8 GiB.
        if rec is not None and recorder_phase_prefix is not None:
            rec.phase(f"{recorder_phase_prefix}_stage3")
        _sync_if_cuda(dev)
        t3_0 = time.perf_counter()

        z_band_slots = [torch.empty(band_max_elems, device=dev, dtype=dt) for _ in range(2)]
        z_slot_events: list[Any] = [None, None]
        o_sub_flat = torch.empty(eff_row_band * max_cc * m * unit_len, device=dev, dtype=dt)
        o_band_flat = torch.empty(band_max_elems, device=dev, dtype=dt)
        g_band_flat = torch.empty(band_max_elems, device=dev, dtype=dt) if g_slabs is not None else None

        for k, (i0, i1) in enumerate(row_bounds):
            rb = i1 - i0
            slot = k % 2
            rb_elems = m * rb * unit_len * c

            _sync_event(dev, z_slot_events[slot])
            z_slot_events[slot] = None
            z_band = z_band_slots[slot][:rb_elems].view(m, rb, unit_len, c)

            if use_fused_stages:
                assert stages is not None
                o_cmrl = o_band_flat[:rb_elems].view(c, m, rb, unit_len)
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    sub_elems = rb * cc * m * unit_len
                    o_sub = o_sub_flat[:sub_elems].view(rb, cc, m, unit_len)
                    ev_o = a_chunk_slabs[ci].load(i0, i1, o_sub)
                    stage3_h2d += int(sub_elems * elem_bytes)
                    _sync_event(dev, ev_o)
                    o_cmrl[c0:c1].copy_(o_sub.permute(1, 2, 0, 3))
                ev_z = z_slabs.load(i0, i1, z_band)
                stage3_h2d += int(rb_elems * elem_bytes)
                _sync_event(dev, ev_z)
                z_flat = z_band.view(m * rb, unit_len, c)
                stages._epilogue(o_cmrl.view(c, m * rb, unit_len), z_flat, z_flat, residual=residual)
                del z_flat
            else:
                o_band = o_band_flat[:rb_elems].view(m, rb, unit_len, c)
                for ci, (c0, c1) in enumerate(chunk_bounds):
                    cc = c1 - c0
                    sub_elems = rb * cc * m * unit_len
                    o_sub = o_sub_flat[:sub_elems].view(rb, cc, m, unit_len)
                    ev_o = a_chunk_slabs[ci].load(i0, i1, o_sub)
                    stage3_h2d += int(sub_elems * elem_bytes)
                    _sync_event(dev, ev_o)
                    o_band[:, :, :, c0:c1] = o_sub.permute(2, 0, 3, 1)
                normed = layer_norm(o_band.float(), cs_f32, co_f32, fast_variance=fast_variance).to(dtype=dt)
                out_proj = linear(normed, w_out_dt)
                del normed

                if g_slabs is not None and g_band_flat is not None:
                    g_band = g_band_flat[:rb_elems].view(m, rb, unit_len, c)
                    ev_g = g_slabs.load(i0, i1, g_band)
                    stage3_h2d += int(rb_elems * elem_bytes)
                    _sync_event(dev, ev_g)
                    upd = out_proj * g_band
                    del out_proj
                    if residual:
                        ev_z = z_slabs.load(i0, i1, z_band)
                        stage3_h2d += int(rb_elems * elem_bytes)
                        _sync_event(dev, ev_z)
                        z_band.add_(upd)
                    else:
                        z_band.copy_(upd)
                    del upd
                else:
                    ev_z = z_slabs.load(i0, i1, z_band)
                    stage3_h2d += int(rb_elems * elem_bytes)
                    _sync_event(dev, ev_z)
                    x_band = layer_norm(z_band, ln_s, ln_o, fast_variance=fast_variance)
                    g_band = torch.sigmoid(linear(x_band, w_gating_dt))
                    del x_band
                    upd = out_proj * g_band
                    del out_proj, g_band
                    if residual:
                        z_band.add_(upd)
                    else:
                        z_band.copy_(upd)
                    del upd

            z_slot_events[slot] = z_slabs.store(i0, i1, z_band)
            stage3_d2h += int(rb_elems * elem_bytes)

        for ev in z_slot_events:
            _sync_event(dev, ev)
        _wait_store_streams(dev, [z_slabs])
        _sync_if_cuda(dev)
        del z_band_slots, z_slot_events, o_sub_flat, o_band_flat, g_band_flat
        stage3_s = time.perf_counter() - t3_0

        if own_z_table:
            assert isinstance(z_table, torch.Tensor)
            host_z.copy_to_tensor(z_table)
    finally:
        if own_scratch and active_scratch is not None:
            active_scratch.close()
        if own_z_table and host_z is not None:
            host_z.close()

    total_h2d = stage1_h2d + stage2_h2d + stage3_h2d
    total_d2h = stage1_d2h + stage2_d2h + stage3_d2h
    total_pcie = total_h2d + total_d2h
    telemetry: dict[str, Any] = {
        "m_copies": m,
        "unit_len": unit_len,
        "n_tokens": n_tot,
        "channels": c,
        "outgoing": bool(outgoing),
        "fast_variance": bool(fast_variance),
        "residual": bool(residual),
        "store_gate": bool(store_gate),
        "backend": backend,
        "stage13_backend": stage13_backend,
        "page_lock_s": round(page_lock_s, 6),
        "dtype": str(dt).removeprefix("torch."),
        "bmm_dtype": str(gemm_dt).removeprefix("torch."),
        "channel_chunk": eff_chunk,
        "row_band": eff_row_band,
        "t_a_sweeps": 1,
        "dense_s_d_bytes": dense_s_d_bytes,
        "unit_bytes": unit_bytes,
        "peak_slab_bytes": peak_slab_bytes,
        "peak_slab_multiple_of_unit": round(float(peak_slab_bytes) / float(unit_bytes), 4),
        "peak_pinned_bytes_observed": peak_pinned_observed,
        "active_pinned_bytes_after": active_pinned_bytes(),
        "stage1_h2d_bytes": stage1_h2d,
        "stage1_d2h_bytes": stage1_d2h,
        "stage2_h2d_bytes": stage2_h2d,
        "stage2_d2h_bytes": stage2_d2h,
        "stage3_h2d_bytes": stage3_h2d,
        "stage3_d2h_bytes": stage3_d2h,
        "total_h2d_bytes": total_h2d,
        "total_d2h_bytes": total_d2h,
        "total_pcie_bytes": total_pcie,
        "total_h2d_gib": round(float(total_h2d) / GIB, 6),
        "total_d2h_gib": round(float(total_d2h) / GIB, 6),
        "total_pcie_gib": round(float(total_pcie) / GIB, 6),
        "pcie_multiple_of_unit": round(float(total_pcie) / float(unit_bytes), 4),
        "stage1_s": round(stage1_s, 6),
        "stage2_s": round(stage2_s, 6),
        "stage3_s": round(stage3_s, 6),
        "total_s": round(stage1_s + stage2_s + stage3_s, 6),
    }
    return z_table, telemetry


# ------------------------------------------------------------------ 3. Pure-Spatial Banded MSAAttention (Zero DFT)


def _is_contiguous_valid_layout(layout: Any) -> bool:
    u_flat = layout.unit_idx.detach().cpu().reshape(-1)
    n_val = int(layout.m * layout.unit_len)
    if int(u_flat.numel()) != n_val:
        return False
    return bool(torch.equal(u_flat, torch.arange(n_val, dtype=torch.long)))


@torch.no_grad()
def orbit_msa_attention_spatial(
    w: MSAAttentionWeights,
    msa_act: torch.Tensor,  # [S, N_pad, Cm]
    msa_mask: torch.Tensor,  # [S, N_pad]
    z_orb: torch.Tensor,  # [M, L, L, Cz]
    layout: Any,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    pair_mask: torch.Tensor | None = None,
    bmm_dtype: torch.dtype | None = None,
    seq_chunk: int | None = None,
    q_band: int | None = None,
    inplace: bool = False,
    telemetry: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Pure-spatial banded ``MSAAttention`` reading ``logits_orb [H, M, L, L]`` (zero DFT, zero ``[H, N, N]``).

    Handles both ``pair_additive`` (Boltz-2 / OpenFold3) and ``max_additive`` (AF3) key masks cleanly via
    zero-copy cyclic Ring-Window slices along ``q_band`` query bands and ``seq_chunk`` sequence chunks.
    """
    m, unit_len = int(layout.m), int(layout.unit_len)
    s_tot, _n_pad, cm = (int(x) for x in msa_act.shape)
    dev = msa_act.device
    act_dt = msa_act.dtype
    gemm_dt = act_dt if bmm_dtype is None else bmm_dtype
    n_val = m * unit_len
    contiguous_valid = _is_contiguous_valid_layout(layout)
    u_flat = None if contiguous_valid else layout.unit_idx.reshape(-1).to(device=dev, dtype=torch.long)

    if conventions.msa_mask_mode not in ("max_additive", "pair_additive"):
        raise NotImplementedError(f"unsupported msa_mask_mode {conventions.msa_mask_mode!r}")

    # 1. Project orbit pair logits [H, M, L, L] (M-fold faster, zero [H, N, N] matrix).
    cz = int(z_orb.shape[-1])
    logits_flat = attention_ops.project_pair_logits(
        z_orb.reshape(m * unit_len, unit_len, cz),
        w.pair_logits,
        backend=policy.backend,
        fast_variance=conventions.msa_attention_fast_variance,
    )
    h_heads = int(logits_flat.shape[0])
    logits_orb = logits_flat.view(h_heads, m, unit_len, unit_len)
    del logits_flat

    # 2. Prepare pure-spatial cyclic Ring-Window weights (copy-invariant) or logits (general mask).
    weights_ring: torch.Tensor | None = None
    logits_ring: torch.Tensor | None = None
    key_bias_full: torch.Tensor | None = None
    pm_valid: torch.Tensor | None = None

    if conventions.msa_mask_mode == "max_additive":
        km_src = msa_mask[:, :n_val] if contiguous_valid else msa_mask.index_select(1, u_flat)  # type: ignore[arg-type]
        km_u = km_src.to(logits_orb.dtype).amax(dim=0).view(m, unit_len)
        mask_copy_invariant = bool((km_u == km_u[0:1]).all().item())
        if mask_copy_invariant:
            key_bias_unit = ADDITIVE_MASK_VALUE * (km_u[0] - 1.0)
            logits_orb = logits_orb + key_bias_unit[None, None, None, :]
            w_orb = (
                torch.softmax(logits_orb.permute(0, 2, 1, 3).reshape(h_heads, unit_len, n_val), dim=-1)
                .view(h_heads, unit_len, m, unit_len)
            )
            del logits_orb
            weights_ring = torch.cat([w_orb, w_orb], dim=2).reshape(h_heads, unit_len, 2 * n_val).to(dtype=gemm_dt)
            del w_orb
        else:
            key_bias_full = ADDITIVE_MASK_VALUE * (km_u.reshape(n_val) - 1.0)
            l_hild = logits_orb.permute(0, 2, 1, 3)
            logits_ring = torch.cat([l_hild, l_hild], dim=2).reshape(h_heads, unit_len, 2 * n_val)
            del logits_orb, l_hild
    else:
        # pair_additive: on valid unit_idx pairs, pair_mask is all ones unless an explicit pair_mask is given.
        if pair_mask is None:
            w_orb = (
                torch.softmax(logits_orb.permute(0, 2, 1, 3).reshape(h_heads, unit_len, n_val), dim=-1)
                .view(h_heads, unit_len, m, unit_len)
            )
            del logits_orb
            weights_ring = torch.cat([w_orb, w_orb], dim=2).reshape(h_heads, unit_len, 2 * n_val).to(dtype=gemm_dt)
            del w_orb
        else:
            pm_valid = (
                pair_mask[:n_val, :n_val]
                if contiguous_valid
                else pair_mask.index_select(0, u_flat).index_select(1, u_flat)  # type: ignore[arg-type]
            ).to(device=dev, dtype=logits_orb.dtype)
            l_hild = logits_orb.permute(0, 2, 1, 3)
            logits_ring = torch.cat([l_hild, l_hild], dim=2).reshape(h_heads, unit_len, 2 * n_val)
            del logits_orb, l_hild

    c_head = int(w.v.shape[-1])
    eff_q_band = max(1, min(unit_len, int(q_band if q_band is not None else (policy.band_rows or 64))))
    chunk = msa_ops.resolve_seq_chunk(s_tot, n_val, seq_chunk)
    out_buf = msa_act if inplace else torch.zeros_like(msa_act)

    if telemetry is not None:
        telemetry["msa_attn_spatial_calls"] = int(telemetry.get("msa_attn_spatial_calls", 0)) + 1

    # 3. Stream sequence chunks and query bands using pure-spatial batched GEMMs (zero DFT, zero [H, N, N]).
    for s0 in range(0, s_tot, chunk):
        s1 = min(s0 + chunk, s_tot)
        sc = s1 - s0
        m_c = msa_act[s0:s1, :n_val] if contiguous_valid else msa_act[s0:s1].index_select(1, u_flat)  # type: ignore[arg-type]
        x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=conventions.msa_attention_fast_variance)
        v = linear(x, w.v)  # [sc, N_val, H, c_head]
        v_mat = v.permute(2, 1, 0, 3).reshape(h_heads, n_val, sc * c_head).to(dtype=gemm_dt).contiguous()
        del v

        v_avg = torch.empty((sc, m, unit_len, h_heads, c_head), device=dev, dtype=act_dt)
        for u in range(m):
            start = ring_window_start_index(m, u)
            k0 = start * unit_len
            k1 = (start + m) * unit_len
            for i0 in range(0, unit_len, eff_q_band):
                i1 = min(i0 + eff_q_band, unit_len)
                qb = i1 - i0
                if weights_ring is not None:
                    wb = weights_ring[:, i0:i1, k0:k1].contiguous()  # [H, qb, N_val] in gemm_dt
                else:
                    assert logits_ring is not None
                    lb = logits_ring[:, i0:i1, k0:k1]
                    if key_bias_full is not None:
                        lb = lb + key_bias_full[None, None, :]
                    elif pm_valid is not None:
                        q_off = u * unit_len
                        pm_b = pm_valid[q_off + i0 : q_off + i1, :]
                        lb = lb + ADDITIVE_MASK_VALUE * (pm_b[None, :, :] - 1.0)
                    wb = torch.softmax(lb, dim=-1).to(dtype=gemm_dt).contiguous()
                    del lb
                out_h = torch.bmm(wb, v_mat)  # [H, qb, sc * c_head]
                del wb
                v_avg[:, u, i0:i1] = (
                    out_h.view(h_heads, qb, sc, c_head).permute(2, 1, 0, 3).to(dtype=act_dt)
                )
                del out_h
        del v_mat

        v_avg_flat = v_avg.reshape(sc, n_val, h_heads * c_head) * torch.sigmoid(linear(x, w.gate))
        del v_avg, x
        upd = linear(v_avg_flat, w.output)
        del v_avg_flat

        if inplace:
            if contiguous_valid:
                msa_act[s0:s1, :n_val].add_(upd)
            else:
                msa_act[s0:s1].index_add_(1, u_flat, upd)  # type: ignore[arg-type]
        else:
            if contiguous_valid:
                out_buf[s0:s1, :n_val].copy_(upd)
            else:
                out_buf[s0:s1].index_copy_(1, u_flat, upd)  # type: ignore[arg-type]
        del upd

    del weights_ring, logits_ring, key_bias_full, pm_valid
    return out_buf
