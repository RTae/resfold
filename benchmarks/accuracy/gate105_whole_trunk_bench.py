"""Gate 105: Whole-Trunk Symmetry Factoring on ``Z_phys`` (Templates, Asymmetric MSA, Persistent Recycling).

Standalone benchmark and verification harness strictly outside ``src/`` implementing:

  - **Persistent ``OrbitPair`` & ``OrbitBandReader``:**
      Keeps the trunk pair grid in cyclic-orbit representation ``Z_phys [M, L, L, 128]`` across all
      recycles, templates, MSA blocks, Pairformer blocks, distogram, and Stage 1B factored diffusion
      handoff — zero dense ``[N, N, 128]`` allocation in the trunk, unlocking 100% GPU-resident trunk
      execution for ``4k_10fd``, ``8k_8vb4``, ``12k_9r9h``, and ``16k_8wht`` on a single 80 GB H100.
  - **Factored Templates on ``Z_phys`` (AF3 & Boltz-2):**
      * Reuses ``af3_templates.template_slot_runs`` for bit-exact deduplication of identical slots.
      * Verifies copy invariance via fast raw-coord equality OR SE(3)-invariant intra-chain ``dgram``
        and ``backbone_unit_vectors`` matching within ``atol=1e-4`` (handles rigidly rotated copies),
        falling back cleanly to dense templates if copies are asymmetric.
      * Captures the exact AF3 ``multichain_mask_2d`` boundary (``src/models/af3/templates.py:173-175``):
        geometry terms live only on ``h = 0`` while row/col ``aatype`` one-hots broadcast to all ``h``.
      * Implements Boltz-2's exact zero fast path (when ``not has_template``) and full ``Z_phys``
        template stack with Boltz-2's doubled residual ``v_orb + (v_orb + sum_delta)``.
  - **Asymmetric Full-``N`` MSA Stack on ``Z_phys`` (Zero Copy-Identity Assumption on MSA Rows):**
      * ``orbit_msa_attention_dft``: pure-real Group-DFT ``W_hat = S_inv^T @ W_orb``, ``V_hat = Q @ V``,
        conjugate frequency GEMMs, ``Q^T @ O_hat``, chunked along ``S``, with exact key-mask invariance
        check (``pair_additive`` / ``max_additive``) and banded fallback on ``logits_orb``.
      * ``orbit_outer_product_mean_dft``: pure-real Group-DFT with frequency-space ``W_out`` projection
        (8x IDFT scratch cut), exact AF3 ``bias_then_divide`` and Boltz-2 ``divide_then_bias``,
        ``rel_norm_spread > 0.15`` runtime guard, and ``--opm-mode exact_per_copy`` fallback.
      * ``orbit_msa_stack``: exact AF3 ``opm_first`` and Boltz-2 ``opm_after_msa`` + doubled MSA
        residual ``(z_before_f32 + z_msa.float()).to(policy.dtype)``.
  - **Distogram, Zero-Copy Stage 1B Diffusion Handoff, and Streamed Confidence Guard:**
      * ``af3_distogram_orbit`` & ``boltz2_distogram_orbit`` symmetrizing ``Z_phys[h]`` with
        ``Z_phys[(-h) % M]^T`` and expanding only 2D ``[N, N]`` contact probabilities.
      * Zero-copy ``OrbitPair`` fast path inside patched ``gate104.project_pair_to_orbit_layout``
        (with exact ``M = 2`` ``K_orb = 3`` / Toeplitz broadcast), ``gate104._boltz2_confidence_no_host_logits``,
        and default ``--l-orb-backend cute``.
      * ``OrbitBandReader`` feeding existing ``HostGrid``-streamed confidence automatically for
        ``N >= 6,000`` (``8k_8vb4``, ``12k_9r9h``, ``16k_8wht``) with ``HostSlabs`` /
        ``trimul_tiles=True`` / ``stream_pair_logits=True`` and zero symmetry assumption on 3D coordinates.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES, allocator_in_effect  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Callable, Iterator, Mapping, Sequence  # noqa: E402
from dataclasses import dataclass, field  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import _gate108_ring_window as gate108_ring  # noqa: E402
from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate97_compute_on_split_probe as gate97  # noqa: E402
from benchmarks.accuracy import gate102_symmetry_factored_l3_gate as gate102  # noqa: E402
from benchmarks.accuracy import gate103_symfold_e2e_bench as gate103  # noqa: E402
from benchmarks.accuracy import gate104_symfold_whole_bench as gate104  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE  # noqa: E402
from src.kernels.primitives import full_float32_matmul, layer_norm, linear  # noqa: E402
from src.models.af3 import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.af3 import diffusion as af3_dm  # noqa: E402
from src.models.af3 import evoformer as af3_evo  # noqa: E402
from src.models.af3 import fast_trunk as af3_fast_trunk  # noqa: E402
from src.models.af3 import features as af3_features  # noqa: E402
from src.models.af3 import heads as af3_heads  # noqa: E402
from src.models.af3 import model as af3_model_mod  # noqa: E402
from src.models.af3 import stream_trunk as af3_stream_trunk  # noqa: E402
from src.models.af3 import templates as af3_templates  # noqa: E402
from src.models.af3 import trunk as af3_trunk  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.weights import ParamScope as AF3ParamScope  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom_attn  # noqa: E402
from src.models.boltz2 import bands as boltz2_bands  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import heads as boltz2_heads  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2 import trunk as boltz2_trunk  # noqa: E402
from src.models.boltz2.config import Boltz2Config  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops import msa as msa_ops  # noqa: E402
from src.ops.constants import OUTER_PRODUCT_MEAN_COUNT_FLOOR, OUTER_PRODUCT_MEAN_EPS  # noqa: E402
from src.ops.weights import MSAAttentionWeights, OuterProductMeanWeights  # noqa: E402
from src.runtime.constants import DEFAULT_PREFETCH_DEPTH  # noqa: E402
from src.runtime.host_grid import HostGrid, HostSlabs, band_bounds, lockstep  # noqa: E402
from src.runtime.legacy.offload_list import Offload  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.pair_stream import PairStream  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from src.stacks.conventions import TrunkConventions  # noqa: E402
from src.stacks.weights import MSABlockWeights, PairUpdateWeights  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = (
    "check",
    "bench_l4",
    "worker_l4",
    "score_l3",
    "bench_and_score",
)
BASELINE_ARMS: tuple[str, ...] = ("ctrl_bf16", "ctrl_bf16_offload")
STAGE1_ARMS: tuple[str, ...] = ("stage1_symdiff", "stage1_symdiff_cyclic")
STAGE2_ARMS: tuple[str, ...] = (
    "stage2_whole_trunk",
    "stage2_whole_trunk_cyclic",
    "stage2_whole_trunk_cyclic_exact_opm",
)
VALID_ARMS: tuple[str, ...] = (*BASELINE_ARMS, *STAGE1_ARMS, *STAGE2_ARMS)
CYCLIC_ARMS: tuple[str, ...] = (
    "stage1_symdiff_cyclic",
    "stage2_whole_trunk_cyclic",
    "stage2_whole_trunk_cyclic_exact_opm",
)
OPM_MODES: tuple[str, ...] = ("auto", "dft_pooled", "exact_per_copy")
TRIMUL_ENGINES: tuple[str, ...] = ("fft", "ring_window")
MSA_ENGINES: tuple[str, ...] = ("dft", "spatial")
DEFAULT_ARMS: tuple[str, ...] = ("stage2_whole_trunk_cyclic",)
DEFAULT_CTRL_FOLDS_DIR: str = "/mnt/fuse4_data/tae/measure/runs/gate97_4k_ab_pro6000/l3_folds"
DEFAULT_USALIGN_BIN: str = "/mnt/fuse4_data/tae/tools/USalign/USalign"
DEFAULT_MONLIB_DIR: str = "/mnt/fuse4_data/tae/data/ccp4_monlib"

STREAM_CONFIDENCE_TOKEN_THRESHOLD: int = 6000
STREAM_CONFIDENCE_TILE_A_BUDGET_GIB: float = 12.0
OPM_REL_NORM_SPREAD_THRESHOLD: float = 0.15
GIB: float = float(2**30)
_MSA_ATTN_OHAT_MAX_BYTES: int = 1 * 1024**3  # cap MSA attention frequency buffer at 1 GiB
_OPM_CACHE_MAX_BYTES: int = 2 * 1024**3  # cache DFT(left/right) across L bands when <= 2 GiB
_OPM_STREAM_CHUNK_BYTES: int = 512 * 1024**2  # 512 MiB per streaming S-chunk at 12k-16k
_ORBIT_Z_INIT_SENTINEL: object = object()


def _split_items(text: str) -> list[str]:
    return [tok for tok in re.split(r"[,+\s]+", str(text).strip()) if tok]


def _sync_if_cuda(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def _dtype_label(dt: torch.dtype | None) -> str:
    if dt is None:
        return "auto"
    return str(dt).removeprefix("torch.")


def _parse_l_orb_dtype(name: str) -> torch.dtype:
    key = str(name).strip().lower()
    if key in ("bf16", "bfloat16"):
        return torch.bfloat16
    if key in ("fp32", "float32"):
        return torch.float32
    raise ValueError(f"unsupported L_orb dtype {name!r}; expected 'bf16' or 'fp32'")


def resolve_pure_cs_engines(
    trimul_engine: str = "fft",
    msa_engine: str = "dft",
    opm_mode: str = "auto",
    *,
    pure_cs: bool = False,
) -> tuple[str, str, str, bool]:
    """Validate and resolve ``(trimul_engine, msa_engine, opm_mode, pure_cs)`` flags."""
    if trimul_engine not in TRIMUL_ENGINES:
        raise ValueError(f"trimul_engine must be one of {TRIMUL_ENGINES}, got {trimul_engine!r}")
    if msa_engine not in MSA_ENGINES:
        raise ValueError(f"msa_engine must be one of {MSA_ENGINES}, got {msa_engine!r}")
    if opm_mode not in OPM_MODES:
        raise ValueError(f"opm_mode must be one of {OPM_MODES}, got {opm_mode!r}")
    if pure_cs:
        return "ring_window", "spatial", "exact_per_copy", True
    eff_pure_cs = (trimul_engine == "ring_window") and (msa_engine == "spatial") and (opm_mode == "exact_per_copy")
    return trimul_engine, msa_engine, opm_mode, eff_pure_cs


def _is_contiguous_valid_layout(layout: gate104.OrbitLayout) -> bool:
    u_flat = layout.unit_idx.detach().cpu().reshape(-1)
    n_val = int(layout.m * layout.unit_len)
    if int(u_flat.numel()) != n_val:
        return False
    return bool(torch.equal(u_flat, torch.arange(n_val, dtype=torch.long)))


def _layouts_compatible(src: gate104.OrbitLayout, dst: gate104.OrbitLayout) -> bool:
    return (
        int(src.m) == int(dst.m)
        and int(src.unit_len) == int(dst.unit_len)
        and int(src.n_pad) == int(dst.n_pad)
        and bool(torch.equal(src.unit_idx.detach().cpu(), dst.unit_idx.detach().cpu()))
    )


def _ensure_cyclic_layout(layout: gate104.OrbitLayout) -> gate104.OrbitLayout:
    """Return a cyclic ``OrbitLayout`` (``k_orb == m``) sharing ``layout``'s unit bijection."""
    if layout.group_type == "cyclic" and layout.k_orb == layout.m:
        return layout
    m = int(layout.m)
    dev = layout.unit_idx.device
    u_g = torch.arange(m, device=dev, dtype=torch.int32)[:, None]
    v_g = torch.arange(m, device=dev, dtype=torch.int32)[None, :]
    lut = ((v_g - u_g) % m).to(torch.int32).contiguous()
    rep_pairs = tuple((0, k) for k in range(m))
    return dataclasses.replace(layout, group_type="cyclic", k_orb=m, orbit_lut=lut, rep_pairs=rep_pairs)


# ------------------------------------------------------------------ Core Containers: OrbitPair & OrbitBandReader


@dataclass
class OrbitPair:
    """Persistent cyclic-orbit pair grid ``Z_phys [M, L, L, C]`` replacing dense ``[N, N, C]`` across the trunk."""

    z_orb: torch.Tensor  # [M, L, L, C]
    layout: gate104.OrbitLayout  # cyclic (k_orb == m)
    meta: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.z_orb.ndim != 4:
            raise ValueError(f"OrbitPair.z_orb must be 4D [M, L, L, C], got {tuple(self.z_orb.shape)}")
        if int(self.z_orb.shape[0]) != int(self.layout.m) or int(self.z_orb.shape[1]) != int(self.layout.unit_len):
            raise ValueError(
                f"OrbitPair.z_orb shape {tuple(self.z_orb.shape)} mismatches layout M={self.layout.m}, "
                f"L={self.layout.unit_len}"
            )

    @property
    def n(self) -> int:
        return int(self.layout.n_pad)

    @property
    def channels(self) -> int:
        return int(self.z_orb.shape[-1])

    @property
    def dtype(self) -> torch.dtype:
        return self.z_orb.dtype

    @property
    def device(self) -> torch.device:
        return self.z_orb.device

    @property
    def is_cuda(self) -> bool:
        return bool(self.z_orb.is_cuda)

    @property
    def shape(self) -> tuple[int, int, int]:
        return (self.n, self.n, self.channels)

    def __getitem__(self, key: Any) -> OrbitPair:
        # Boltz-2 _fold_body indexes z[0] and pair[None]; keep OrbitPair unexpanded.
        if key is None or key == 0:
            return self
        raise TypeError(f"OrbitPair supports only [0] / [None] pass-through indexing, got {key!r}")

    def to(self, *args: Any, **kwargs: Any) -> OrbitPair:
        return OrbitPair(self.z_orb.to(*args, **kwargs), self.layout, dict(self.meta))

    def close(self) -> None:
        return None

    @torch.no_grad()
    def to_dense(
        self,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Explicitly materialize dense ``[N_pad, N_pad, C]`` (tests / return_embeddings only)."""
        dev = self.device if device is None else torch.device(device)
        dt = self.dtype if dtype is None else dtype
        out = torch.zeros((self.n, self.n, self.channels), device=dev, dtype=dt)
        return gate104.expand_orbit_layout_to_pair(self.z_orb, out, self.layout)


class OrbitBandReader:
    """On-the-fly row/column band reader over ``OrbitPair`` with zero dense ``[N, N, C]`` allocation."""

    def __init__(self, orbit_pair: OrbitPair) -> None:
        self.orbit_pair = orbit_pair
        self.layout = _ensure_cyclic_layout(orbit_pair.layout)
        self.n = int(self.layout.n_pad)
        self.channels = int(orbit_pair.channels)
        self.dtype = orbit_pair.dtype
        self.device = orbit_pair.device
        self._contiguous_valid = _is_contiguous_valid_layout(self.layout)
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
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Expand row band ``[start:stop, N_pad, C]`` directly from ``Z_phys [M, L, L, C]``."""
        dev = self.device if device is None else torch.device(device)
        dt = self.dtype if dtype is None else dtype
        z = self.orbit_pair.z_orb
        z_dev = z.device
        m, unit_len, c = int(self.layout.m), int(self.layout.unit_len), self.channels
        n_pad = self.n
        r_len = max(0, int(stop) - int(start))
        out = torch.zeros((r_len, n_pad, c), device=dev, dtype=dt)
        if r_len == 0:
            return out

        ru = self.layout.tok_to_copy[start:stop].to(z_dev)
        ri = self.layout.tok_to_local[start:stop].to(z_dev)
        m_arange = torch.arange(m, device=z_dev, dtype=torch.long)
        n_val = m * unit_len
        for u in range(m):
            sel = torch.nonzero(ru == u, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            li = ri[sel]
            # For query copy u and key copy v, cyclic slice is h = (v - u) % M.
            h_order = (m_arange - u) % m
            block = (
                z.index_select(0, h_order)
                .index_select(1, li)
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
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> torch.Tensor:
        """Expand column band ``[N_pad, start:stop, C]`` directly from ``Z_phys [M, L, L, C]``."""
        dev = self.device if device is None else torch.device(device)
        dt = self.dtype if dtype is None else dtype
        z = self.orbit_pair.z_orb
        z_dev = z.device
        m, unit_len, c = int(self.layout.m), int(self.layout.unit_len), self.channels
        n_pad = self.n
        c_len = max(0, int(stop) - int(start))
        out = torch.zeros((n_pad, c_len, c), device=dev, dtype=dt)
        if c_len == 0:
            return out

        cv = self.layout.tok_to_copy[start:stop].to(z_dev)
        cj = self.layout.tok_to_local[start:stop].to(z_dev)
        m_arange = torch.arange(m, device=z_dev, dtype=torch.long)
        n_val = m * unit_len
        for v in range(m):
            sel = torch.nonzero(cv == v, as_tuple=False).squeeze(-1)
            if sel.numel() == 0:
                continue
            lj = cj[sel]
            # For query copy u and key copy v, cyclic slice is h = (v - u) % M.
            h_order = (v - m_arange) % m
            block = (
                z.index_select(0, h_order)
                .index_select(2, lj)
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
        band_rows: int | None,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor]]:
        step = self.n if (band_rows is None or int(band_rows) <= 0) else int(band_rows)
        for start, stop in band_bounds(self.n, step):
            yield start, stop, self.row_band(start, stop, device=device, dtype=dtype)

    def read_row_and_col_bands(
        self,
        band_rows: int | None,
        *,
        device: torch.device | None = None,
        dtype: torch.dtype | None = None,
    ) -> Iterator[tuple[int, int, torch.Tensor, torch.Tensor]]:
        step = self.n if (band_rows is None or int(band_rows) <= 0) else int(band_rows)
        for start, stop in band_bounds(self.n, step):
            yield (
                start,
                stop,
                self.row_band(start, stop, device=device, dtype=dtype),
                self.col_band(start, stop, device=device, dtype=dtype),
            )


@torch.no_grad()
def project_pair_to_orbit_layout_g105(
    pair: Any,
    layout: gate104.OrbitLayout,
    device: torch.device,
    *,
    dtype: torch.dtype = torch.float32,
    band_rows: int = 64,
    prefetch_depth: int = DEFAULT_PREFETCH_DEPTH,
    orig_fn: Callable | None = None,
) -> torch.Tensor:
    """Zero-copy ``OrbitPair`` fast path for ``gate104.project_pair_to_orbit_layout`` (including ``M=2`` bridge)."""
    if isinstance(pair, OrbitPair):
        if not _layouts_compatible(pair.layout, layout):
            raise ValueError(
                f"OrbitPair layout (M={pair.layout.m}, L={pair.layout.unit_len}, N={pair.layout.n_pad}) "
                f"incompatible with target layout (M={layout.m}, L={layout.unit_len}, N={layout.n_pad})"
            )
        if layout.group_type == "cyclic" and layout.k_orb == pair.layout.m:
            return pair.z_orb.to(device=device, dtype=dtype)
        # Broadcast cyclic Z_phys [M, L, L, C] onto K_orb slices (e.g. M=2 K_orb=3 / toeplitz_exact).
        m = int(pair.layout.m)
        h_indices = torch.tensor(
            [(int(v_rep) - int(u_rep)) % m for (u_rep, v_rep) in layout.rep_pairs],
            device=pair.z_orb.device,
            dtype=torch.long,
        )
        return pair.z_orb.index_select(0, h_indices).to(device=device, dtype=dtype).contiguous()
    fn = gate104.project_pair_to_orbit_layout if orig_fn is None else orig_fn
    return fn(pair, layout, device, dtype=dtype, band_rows=band_rows, prefetch_depth=prefetch_depth)


# ------------------------------------------------------------------ Shared Orbit Pair Updates


@torch.no_grad()
def orbit_pair_updates_fast(
    w_pair: PairUpdateWeights,
    z_orb: torch.Tensor,  # [M, L, L, C], updated in place!
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    trimul_engine: str = "fft",
) -> torch.Tensor:
    """Run all five pair updates (TriMulOut/In, TriAttnStart/End, PairTransition) in place on ``Z_phys``."""
    if trimul_engine not in TRIMUL_ENGINES:
        raise ValueError(f"trimul_engine must be one of {TRIMUL_ENGINES}, got {trimul_engine!r}")
    m, unit_len, _, c = z_orb.shape
    eff_chunk = min(max(1, int(channel_chunk)), int(c))
    trimul_fn = (
        gate108_ring.orbit_trimul_ring_window
        if trimul_engine == "ring_window"
        else gate103.orbit_trimul_fft_fast
    )
    trimul_fn(
        w_pair.triangle_multiplication_outgoing,
        z_orb,
        outgoing=True,
        fast_variance=conventions.triangle_multiplication_fast_variance,
        bmm_dtype=bmm_dtype,
        channel_chunk=eff_chunk,
        backend=policy.backend,
    )
    trimul_fn(
        w_pair.triangle_multiplication_incoming,
        z_orb,
        outgoing=False,
        fast_variance=conventions.triangle_multiplication_fast_variance,
        bmm_dtype=bmm_dtype,
        channel_chunk=eff_chunk,
        backend=policy.backend,
    )
    gate102.orbit_triattn(
        w_pair.triangle_attention_starting,
        z_orb,
        transpose=False,
        policy=policy,
        conventions=conventions,
    )
    gate102.orbit_triattn(
        w_pair.triangle_attention_ending,
        z_orb,
        transpose=True,
        policy=policy,
        conventions=conventions,
    )
    trunk_gpu.transition(w_pair.pair_transition, z_orb.reshape(m * unit_len, unit_len, c), policy, conventions)
    return z_orb


@torch.no_grad()
def orbit_pairformer_stack(
    blocks: Sequence[gate103.PairformerBlockWeights],
    z_orb: torch.Tensor,  # [M, L, L, C]
    s_orb: torch.Tensor | None,  # [L, C_s]
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    trimul_engine: str = "fft",
) -> tuple[torch.Tensor, torch.Tensor | None]:
    """Run all Pairformer blocks on ``Z_phys`` using ``fft`` (Butterfly) or ``ring_window`` (Pure-CS)."""
    if trimul_engine not in TRIMUL_ENGINES:
        raise ValueError(f"trimul_engine must be one of {TRIMUL_ENGINES}, got {trimul_engine!r}")
    if trimul_engine == "fft":
        return gate103.orbit_pairformer_stack_fast(
            blocks,
            z_orb,
            s_orb,
            policy=policy,
            conventions=conventions,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
        )
    z_orb = z_orb.to(dtype=policy.dtype).contiguous()
    if s_orb is not None:
        s_orb = s_orb.to(dtype=policy.single_track_dtype).contiguous().clone()
    for w in blocks:
        orbit_pair_updates_fast(
            w.pair,
            z_orb,
            policy=policy,
            conventions=conventions,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            trimul_engine=trimul_engine,
        )
        if s_orb is not None:
            gate103.orbit_single_attention_and_transition(
                w, z_orb, s_orb, policy=policy, conventions=conventions,
            )
    return z_orb, s_orb


# ------------------------------------------------------------------ 2.1 Templates on Z_phys (AF3 & Boltz-2)


@torch.no_grad()
def _af3_unit_se3_features(
    aatype_u: torch.Tensor,  # [L]
    atom_positions_u: torch.Tensor,  # [L, 24, 3]
    atom_mask_u: torch.Tensor,  # [L, 24]
    mc_u: torch.Tensor,  # [L, L] bool/float
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute SE(3)-invariant intra-unit AF3 template features ``(dgram, pb_mask_2d, unit_vec, bb_mask_2d)``."""
    positions = atom_positions_u * atom_mask_u.to(atom_positions_u.dtype)[..., None]
    pb_pos, pb_mask = af3_templates.pseudo_beta(aatype_u, positions, atom_mask_u)
    pb_mask_2d = (pb_mask[:, None] * pb_mask[None, :]) * mc_u.to(pb_mask.dtype)
    dgram = af3_templates.dgram_from_positions(pb_pos) * pb_mask_2d[..., None]
    rot, trans, bb_mask = af3_templates.backbone_frames(aatype_u, positions, atom_mask_u)
    unit_vec = af3_templates._backbone_unit_vectors(rot, trans)
    bb_mask_2d = (bb_mask[:, None] * bb_mask[None, :]) * mc_u.to(bb_mask.dtype)
    unit_vec_masked = unit_vec * bb_mask_2d[..., None]
    return dgram, pb_mask_2d, unit_vec_masked, bb_mask_2d


@torch.no_grad()
def check_af3_template_copy_invariance(
    aatype: torch.Tensor,  # [T, N_pad]
    atom_positions: torch.Tensor,  # [T, N_pad, 24, 3]
    atom_mask: torch.Tensor,  # [T, N_pad, 24]
    asym_id: torch.Tensor,  # [N_pad]
    layout: gate104.OrbitLayout,
    *,
    slots: Sequence[tuple[int, int]],
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Check AF3 template copy invariance across ``u = 0..M-1`` (raw coord match OR SE(3)-invariant geometry match)."""
    m = int(layout.m)
    u_idx = layout.unit_idx.to(device=aatype.device)
    asym_0 = asym_id.index_select(0, u_idx[0])
    mc_0 = asym_0[:, None] == asym_0[None, :]

    # Verify distinct copies carry distinct asym_ids (required for multichain_mask_2d == 0 on h != 0).
    all_asym = asym_id.index_select(0, u_idx.reshape(-1)).view(m, int(layout.unit_len))
    copy_chain_sets = [set(all_asym[u].tolist()) for u in range(m)]
    inter_copy_disjoint = sum(len(s) for s in copy_chain_sets) == len(set().union(*copy_chain_sets))
    if not inter_copy_disjoint:
        return {"invariant": False, "mode": "shared_asym_across_copies", "max_se3_diff": None}

    for u in range(1, m):
        asym_u = all_asym[u]
        if not torch.equal(asym_u[:, None] == asym_u[None, :], mc_0):
            return {"invariant": False, "mode": "intra_unit_chain_mismatch", "max_se3_diff": None}

    used_se3 = False
    max_se3_diff = 0.0
    for t, _count in slots:
        aa_0 = aatype[t].index_select(0, u_idx[0])
        am_0 = atom_mask[t].index_select(0, u_idx[0])
        ap_0 = atom_positions[t].index_select(0, u_idx[0])
        se3_0: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None = None
        for u in range(1, m):
            aa_u = aatype[t].index_select(0, u_idx[u])
            am_u = atom_mask[t].index_select(0, u_idx[u])
            if not (torch.equal(aa_u, aa_0) and torch.equal(am_u, am_0)):
                return {"invariant": False, "mode": "aatype_or_mask_mismatch", "max_se3_diff": None}
            ap_u = atom_positions[t].index_select(0, u_idx[u])
            if torch.equal(ap_u, ap_0):
                continue
            # Fast raw-coord match failed -> check SE(3)-invariant dgram + backbone_unit_vectors.
            used_se3 = True
            if se3_0 is None:
                se3_0 = _af3_unit_se3_features(aa_0, ap_0, am_0, mc_0)
            se3_u = _af3_unit_se3_features(aa_u, ap_u, am_u, mc_0)
            dgram_diff = float((se3_u[0] - se3_0[0]).abs().max().item())
            uv_diff = float((se3_u[2] - se3_0[2]).abs().max().item())
            diff = max(dgram_diff, uv_diff)
            max_se3_diff = max(max_se3_diff, diff)
            if diff > atol:
                return {"invariant": False, "mode": "se3_geometry_mismatch", "max_se3_diff": diff}
    return {
        "invariant": True,
        "mode": "se3_invariant" if used_se3 else "raw_bit_identical",
        "max_se3_diff": round(max_se3_diff, 8),
    }


@torch.no_grad()
def af3_single_template_embedding_orbit(
    p_single: AF3ParamScope,
    z_orb: torch.Tensor,  # [M, L, L, C_z]
    aatype_t: torch.Tensor,  # [N_pad]
    atom_positions_t: torch.Tensor,  # [N_pad, 24, 3]
    atom_mask_t: torch.Tensor,  # [N_pad, 24]
    asym_id: torch.Tensor,  # [N_pad]
    layout: gate104.OrbitLayout,
    *,
    policy: FastPolicy,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    trimul_engine: str = "fft",
) -> torch.Tensor:
    """Exact AF3 ``SingleTemplateEmbedding`` directly on ``act_orb [M, L, L, 64]``."""
    m, unit_len = int(layout.m), int(layout.unit_len)
    dtype = z_orb.dtype
    u0 = layout.unit_idx[0].to(device=z_orb.device)

    aa_0 = aatype_t.index_select(0, u0)
    ap_0 = atom_positions_t.index_select(0, u0)
    am_0 = atom_mask_t.index_select(0, u0)
    asym_0 = asym_id.index_select(0, u0)
    mc_0 = (asym_0[:, None] == asym_0[None, :]).to(dtype)

    # Exact feature order from src/models/af3/templates.py:157-193:
    #   0: dgram (h=0 only), 1: pb_mask_2d (h=0 only),
    #   2: one_hot_col (ALL h!), 3: one_hot_row (ALL h!),
    #   4..6: unit_vector[0..2]*bb_mask_2d (h=0 only), 7: bb_mask_2d (h=0 only),
    #   8: LN(z_orb[h]) (ALL h).
    feats_0 = af3_templates.template_pair_features(aa_0, ap_0, am_0, mc_0, dtype=dtype)
    # Broadcast aatype row/col projections (indices 2 and 3) across ALL h = 0..M-1 (NOT masked by multichain_mask_2d!).
    w2 = p_single.get("template_pair_embedding_2", "weights")
    w3 = p_single.get("template_pair_embedding_3", "weights")
    aa_col = linear(feats_0[2][0], w2, num_input_dims=1)  # [1, L, 64]
    aa_row = linear(feats_0[3][0], w3, num_input_dims=1)  # [L, 1, 64]
    aa_base = (aa_col + aa_row).contiguous()  # [L, L, 64]

    # Geometry terms (0, 1, 4, 5, 6, 7) are nonzero ONLY on h = 0 because multichain_mask_2d == 0 for u != v.
    geom_h0: torch.Tensor | None = None
    for idx in (0, 1, 4, 5, 6, 7):
        x_f, n_dims = feats_0[idx]
        term = linear(x_f, p_single.get(f"template_pair_embedding_{idx}", "weights"), num_input_dims=n_dims)
        geom_h0 = term if geom_h0 is None else (geom_h0 + term)
    assert geom_h0 is not None
    del feats_0

    num_channels = int(aa_base.shape[-1])
    qn_scale = p_single.get("query_embedding_norm", "scale")
    qn_offset = p_single.get("query_embedding_norm", "offset")
    w8 = p_single.get("template_pair_embedding_8", "weights")

    act_orb = torch.empty((m, unit_len, unit_len, num_channels), device=z_orb.device, dtype=dtype)
    for h in range(m):
        q_norm = layer_norm(z_orb[h], qn_scale, qn_offset, fast_variance=True)
        q_proj = linear(q_norm, w8, num_input_dims=1)
        del q_norm
        if h == 0:
            act_orb[0] = geom_h0 + aa_base + q_proj
        else:
            act_orb[h] = aa_base + q_proj
        del q_proj
    del geom_h0, aa_base

    # 2-layer C=64 pair-only pairformer stack on act_orb [M, L, L, 64].
    stack = p_single.full_scope(af3_templates.TEMPLATE_ITERATION_SUBSCOPE)
    depth = af3_trunk.stack_depth(p_single.params, stack)
    tmpl_policy = dataclasses.replace(policy, dtype=dtype)
    for layer in range(depth):
        blk = af3_fast_trunk.pairformer_block(AF3ParamScope(p_single.params, stack, layer), single=False)
        orbit_pair_updates_fast(
            blk.pair,
            act_orb,
            policy=tmpl_policy,
            conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            trimul_engine=trimul_engine,
        )

    return af3_templates._output_layer_norm(p_single, act_orb)


@torch.no_grad()
def af3_template_embedding_orbit(
    p_tmpl: AF3ParamScope,
    z_orb: torch.Tensor,  # [M, L, L, C_z]
    aatype: torch.Tensor,
    atom_positions: torch.Tensor,
    atom_mask: torch.Tensor,
    asym_id: torch.Tensor,
    layout: gate104.OrbitLayout,
    *,
    policy: FastPolicy,
    ops: af3_trunk.TrunkOps | None = None,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    trimul_engine: str = "fft",
    fallback_mode: str = "dense_band",
    telemetry: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Factored AF3 ``template_embedding`` on ``Z_phys`` with ``template_slot_runs`` + SE(3) copy check."""
    cyc_layout = _ensure_cyclic_layout(layout)
    num_templates = int(aatype.shape[0])
    runs = af3_templates.template_slot_runs(aatype, atom_positions, atom_mask)
    slots: list[tuple[int, int]] = []
    start = 0
    for count in runs:
        slots.append((start, count))
        start += count

    inv = check_af3_template_copy_invariance(
        aatype, atom_positions, atom_mask, asym_id, cyc_layout, slots=slots,
    )
    if telemetry is not None:
        telemetry["template_slot_runs"] = list(runs)
        telemetry["template_invariance"] = inv

    if not inv["invariant"]:
        if telemetry is not None:
            telemetry["template_factored"] = False
            telemetry["template_copy_asymmetric"] = True
        if fallback_mode == "strict_auto":
            raise RuntimeError(f"AF3 templates are not copy-invariant ({inv['mode']}); strict_auto requires C_1 dense")
        # Exact dense fallback: expand Z_phys, run unmodified template_embedding, project back to Z_phys.
        n_pad = int(cyc_layout.n_pad)
        dense_pair = torch.zeros((n_pad, n_pad, int(z_orb.shape[-1])), device=z_orb.device, dtype=z_orb.dtype)
        gate104.expand_orbit_layout_to_pair(z_orb, dense_pair, cyc_layout)
        seq_m = cyc_layout.tok_valid.to(device=z_orb.device, dtype=z_orb.dtype)
        pair_mask = seq_m[:, None] * seq_m[None, :]
        mc_mask = (asym_id[:, None] == asym_id[None, :]).to(z_orb.dtype)
        eff_ops = ops if ops is not None else af3_fast_trunk.fast_trunk_ops(dataclasses.replace(policy, dtype=z_orb.dtype))
        tmpl_dense = af3_templates.template_embedding(
            p_tmpl, dense_pair, aatype, atom_positions, atom_mask, pair_mask, mc_mask, ops=eff_ops,
        )
        del dense_pair, pair_mask, mc_mask
        out_orb = gate104.project_pair_to_orbit_layout(
            tmpl_dense, cyc_layout, z_orb.device, dtype=z_orb.dtype,
        )
        del tmpl_dense
        return out_orb

    if telemetry is not None:
        telemetry["template_factored"] = True
        telemetry["template_copy_asymmetric"] = False

    single = p_tmpl.child("single_template_embedding")
    num_channels = int(single.get("output_layer_norm", "scale").shape[0])
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    summed = z_orb.new_zeros((m, unit_len, unit_len, num_channels))
    for t, count in slots:
        embedded = af3_single_template_embedding_orbit(
            single, z_orb, aatype[t], atom_positions[t], atom_mask[t], asym_id, cyc_layout,
            policy=policy, bmm_dtype=bmm_dtype, channel_chunk=channel_chunk,
            trimul_engine=trimul_engine,
        )
        for _ in range(count):
            summed = summed + embedded
        del embedded
    embedding = summed / (af3_templates.TEMPLATE_COUNT_EPS + num_templates)
    del summed
    embedding = torch.relu(embedding)
    return linear(embedding, p_tmpl.get("output_linear", "weights"))


@torch.no_grad()
def _boltz2_unit_se3_features(
    feats: Mapping[str, torch.Tensor],
    u_tok: torch.Tensor,  # [L]
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Compute SE(3)-invariant Boltz-2 intra-unit template features ``(distogram, cb_mask_2d, unit_vec, fr_mask_2d)``."""
    cb = feats["template_cb"][:, :, u_tok]  # [B, T, L, 3]
    ca = feats["template_ca"][:, :, u_tok]  # [B, T, L, 3]
    cb_mask = feats["template_mask_cb"][:, :, u_tok]  # [B, T, L]
    fr_mask = feats["template_mask_frame"][:, :, u_tok]  # [B, T, L]
    vis = feats["visibility_ids"][:, :, u_tok]  # [B, T, L]
    f_rot = feats["template_frame_rot"][:, :, u_tok].unsqueeze(2).transpose(-1, -2)  # [B, T, 1, L, 3, 3]
    f_t = feats["template_frame_t"][:, :, u_tok].unsqueeze(2).unsqueeze(-1)  # [B, T, 1, L, 3, 1]

    cb_dists = torch.cdist(cb, cb)
    boundaries = torch.linspace(
        boltz2_embedders.TEMPLATE_MIN_DIST,
        boltz2_embedders.TEMPLATE_MAX_DIST,
        boltz2_embedders.TEMPLATE_BINS - 1,
        device=cb_dists.device,
    )
    distogram = F.one_hot(
        (cb_dists.unsqueeze(-1) > boundaries).sum(dim=-1).long(),
        num_classes=boltz2_embedders.TEMPLATE_BINS,
    ).float()
    b_cb_mask = (cb_mask[:, :, :, None] * cb_mask[:, :, None, :])[..., None].float()
    b_fr_mask = (fr_mask[:, :, :, None] * fr_mask[:, :, None, :])[..., None].float()
    tmlp_pair_mask = (vis[:, :, :, None] == vis[:, :, None, :]).float()[..., None]
    vector = torch.matmul(f_rot, ca.unsqueeze(3).unsqueeze(-1) - f_t)
    norm = torch.norm(vector, dim=-1, keepdim=True)
    unit_vec = torch.where(norm > 0, vector / norm, torch.zeros_like(vector)).squeeze(-1)
    return distogram * tmlp_pair_mask, b_cb_mask * tmlp_pair_mask, unit_vec * tmlp_pair_mask, b_fr_mask * tmlp_pair_mask


@torch.no_grad()
def check_boltz2_template_copy_invariance(
    feats: Mapping[str, torch.Tensor],
    layout: gate104.OrbitLayout,
    *,
    atol: float = 1e-4,
) -> dict[str, Any]:
    """Check Boltz-2 template copy invariance across ``u = 0..M-1`` (raw coord OR SE(3)-invariant check)."""
    m, unit_len = int(layout.m), int(layout.unit_len)
    u_idx = layout.unit_idx.to(device=feats["template_restype"].device)
    vis_all = feats["visibility_ids"][0][:, u_idx.reshape(-1)].view(-1, m, unit_len)  # [T, M, L]
    num_t = int(vis_all.shape[0])
    # Require disjoint visibility_ids across distinct copies so inter-copy tmlp_pair_mask == 0.
    for t in range(num_t):
        sets = [set(vis_all[t, u].tolist()) for u in range(m)]
        if sum(len(s) for s in sets) != len(set().union(*sets)):
            return {"invariant": False, "mode": "shared_visibility_across_copies", "max_se3_diff": None}
        mc_0 = vis_all[t, 0, :, None] == vis_all[t, 0, None, :]
        for u in range(1, m):
            if not torch.equal(vis_all[t, u, :, None] == vis_all[t, u, None, :], mc_0):
                return {"invariant": False, "mode": "intra_unit_visibility_mismatch", "max_se3_diff": None}

    for key in ("template_mask", "template_restype", "template_mask_cb", "template_mask_frame"):
        t0 = feats[key][:, :, u_idx[0]]
        for u in range(1, m):
            if not torch.equal(feats[key][:, :, u_idx[u]], t0):
                return {"invariant": False, "mode": f"{key}_mismatch", "max_se3_diff": None}

    raw_keys = ("template_cb", "template_ca", "template_frame_rot", "template_frame_t")
    if all(torch.equal(feats[k][:, :, u_idx[u]], feats[k][:, :, u_idx[0]]) for k in raw_keys for u in range(1, m)):
        return {"invariant": True, "mode": "raw_bit_identical", "max_se3_diff": 0.0}

    se3_0 = _boltz2_unit_se3_features(feats, u_idx[0])
    max_diff = 0.0
    for u in range(1, m):
        se3_u = _boltz2_unit_se3_features(feats, u_idx[u])
        diff = max(float((se3_u[0] - se3_0[0]).abs().max().item()), float((se3_u[2] - se3_0[2]).abs().max().item()))
        max_diff = max(max_diff, diff)
        if diff > atol:
            return {"invariant": False, "mode": "se3_geometry_mismatch", "max_se3_diff": diff}
    return {"invariant": True, "mode": "se3_invariant", "max_se3_diff": round(max_diff, 8)}


@torch.no_grad()
def boltz2_template_module_orbit(
    params: Any,
    z_orb: torch.Tensor,  # [M, L, L, C_z] FP32
    feats: Mapping[str, torch.Tensor],
    layout: gate104.OrbitLayout,
    *,
    num_blocks: int = 2,
    policy: FastPolicy = boltz2_trunk.PARITY_POLICY,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    trimul_engine: str = "fft",
    telemetry: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Factored Boltz-2 ``template_module`` on ``Z_phys`` with exact zero fast path and doubled residual."""
    if not boltz2_embedders.has_template(feats):
        if telemetry is not None:
            telemetry["template_factored"] = True
            telemetry["template_skipped_empty"] = True
        return torch.zeros_like(z_orb)

    cyc_layout = _ensure_cyclic_layout(layout)
    inv = check_boltz2_template_copy_invariance(feats, cyc_layout)
    if telemetry is not None:
        telemetry["template_invariance"] = inv

    if not inv["invariant"]:
        if telemetry is not None:
            telemetry["template_factored"] = False
            telemetry["template_copy_asymmetric"] = True
        n_pad = int(cyc_layout.n_pad)
        z_dense = torch.zeros((1, n_pad, n_pad, int(z_orb.shape[-1])), device=z_orb.device, dtype=z_orb.dtype)
        gate104.expand_orbit_layout_to_pair(z_orb, z_dense[0], cyc_layout)
        tok = feats["token_pad_mask"].float()
        pm = tok[:, :, None] * tok[:, None, :]
        out_dense = boltz2_trunk.template_module(params, z_dense, feats, pm, num_blocks=num_blocks, policy=policy)
        del z_dense, pm
        return gate104.project_pair_to_orbit_layout(out_dense, cyc_layout, z_orb.device, dtype=z_orb.dtype)

    if telemetry is not None:
        telemetry["template_factored"] = True
        telemetry["template_copy_asymmetric"] = False

    p = params.scope(boltz2_trunk.TEMPLATE_MODULE)
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    u0 = cyc_layout.unit_idx[0].to(device=z_orb.device)

    dgram_0, cb_m0, uv_0, fr_m0 = _boltz2_unit_se3_features(feats, u0)
    a_geom_0 = torch.cat([dgram_0, cb_m0, uv_0, fr_m0], dim=-1)[0]  # [T, L, L, 43]
    res_u = feats["template_restype"][0, :, u0].float()  # [T, L, 33]
    num_t = int(res_u.shape[0])
    res_i = res_u[:, :, None, :].expand(num_t, unit_len, unit_len, -1)
    res_j = res_u[:, None, :, :].expand(num_t, unit_len, unit_len, -1)

    a_proj_h0 = boltz2_atom_attn._linear(p, "a_proj", torch.cat([a_geom_0, res_i, res_j], dim=-1))  # [T, L, L, Ct]
    a_proj_hother = boltz2_atom_attn._linear(
        p, "a_proj", torch.cat([torch.zeros_like(a_geom_0), res_i, res_j], dim=-1),
    )
    del a_geom_0, res_i, res_j

    z_proj_orb = boltz2_atom_attn._linear(p, "z_proj", boltz2_atom_attn._ln(p, "z_norm", z_orb))  # [M, L, L, Ct]
    blocks = boltz2_trunk._blocks(params, f"{boltz2_trunk.TEMPLATE_MODULE}.pairformer", num_blocks, single=False)

    template_mask = feats["template_mask"][0].any(dim=1).float()  # [T]
    num_valid_t = template_mask.sum().clamp(min=1.0)
    u_sum = torch.zeros((m, unit_len, unit_len, int(z_proj_orb.shape[-1])), device=z_orb.device, dtype=z_orb.dtype)

    for t in range(num_t):
        v_t = z_proj_orb.clone()
        v_t[0].add_(a_proj_h0[t])
        if m > 1:
            v_t[1:].add_(a_proj_hother[t].unsqueeze(0))
        stacked = v_t.to(policy.dtype).contiguous().clone()
        for blk in blocks:
            orbit_pair_updates_fast(
                blk.pair,
                stacked,
                policy=policy,
                conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
                bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk,
                trimul_engine=trimul_engine,
            )
        # Boltz-2 doubled residual: v + (v + sum_delta) (src/models/boltz2/trunk.py:150).
        out_t = v_t + stacked.to(v_t.dtype)
        del v_t, stacked
        vr_t = boltz2_atom_attn._ln(p, "v_norm", out_t)
        del out_t
        u_sum.add_(vr_t * template_mask[t].to(vr_t.dtype))
        del vr_t

    u_mean = u_sum / num_valid_t.to(u_sum.dtype)
    del u_sum, z_proj_orb, a_proj_h0, a_proj_hother
    return boltz2_atom_attn._linear(p, "u_proj", F.relu(u_mean))


# ------------------------------------------------------------------ 2.2 Asymmetric Full-N MSA Stack on Z_phys


@torch.no_grad()
def orbit_msa_attention_dft(
    w: MSAAttentionWeights,
    msa_act: torch.Tensor,  # [S, N_pad, Cm]
    msa_mask: torch.Tensor,  # [S, N_pad]
    z_orb: torch.Tensor,  # [M, L, L, Cz]
    layout: gate104.OrbitLayout,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    seq_chunk: int | None = None,
    inplace: bool = False,
    telemetry: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Exact pure-real Group-DFT ``MSAAttention`` on arbitrary asymmetric full-``N`` ``msa_act`` + ``Z_phys``."""
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    s_tot, n_pad, cm = (int(x) for x in msa_act.shape)
    dev = msa_act.device
    act_dt = msa_act.dtype
    gemm_dt = act_dt if bmm_dtype is None else bmm_dtype
    n_val = m * unit_len
    contiguous_valid = _is_contiguous_valid_layout(cyc_layout)
    u_flat = None if contiguous_valid else cyc_layout.unit_idx.reshape(-1).to(device=dev, dtype=torch.long)

    # 1. Orbit pair logits: [H, M, L, L] (M-fold faster, zero [H, N, N] allocation).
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

    # 2. Exact key-mask invariance check (pair_additive always invariant on unit_idx; max_additive checked in 0.01 ms).
    km_u: torch.Tensor | None = None
    mask_copy_invariant = True
    if conventions.msa_mask_mode == "max_additive":
        km_src = msa_mask[:, :n_val] if contiguous_valid else msa_mask.index_select(1, u_flat)  # type: ignore[arg-type]
        km_u = (km_src.amax(dim=0) > 0).view(m, unit_len)
        mask_copy_invariant = bool((km_u == km_u[0:1]).all().item())
        if mask_copy_invariant:
            key_bias = ADDITIVE_MASK_VALUE * (km_u[0].to(logits_orb.dtype) - 1.0)
            logits_orb = logits_orb + key_bias[None, None, None, :]
    elif conventions.msa_mask_mode != "pair_additive":
        raise NotImplementedError(f"unsupported msa_mask_mode {conventions.msa_mask_mode!r}")

    c_head = int(w.v.shape[-1])
    # Bound S_chunk by both resolve_seq_chunk and 1 GiB frequency-space O_hat scratch cap.
    base_chunk = msa_ops.resolve_seq_chunk(s_tot, n_val, seq_chunk)
    ohat_cap_chunk = max(1, _MSA_ATTN_OHAT_MAX_BYTES // max(1, 4 * n_val * h_heads * c_head))
    chunk = min(base_chunk, ohat_cap_chunk) if seq_chunk is None else base_chunk
    out_buf = msa_act if inplace else torch.zeros_like(msa_act)

    if not mask_copy_invariant:
        # Exact banded fallback from logits_orb (still zero [H, N, N] matrix and zero dense pair!).
        assert km_u is not None
        if telemetry is not None:
            telemetry["msa_attn_banded_fallbacks"] = int(telemetry.get("msa_attn_banded_fallbacks", 0)) + 1
        key_bias_full = ADDITIVE_MASK_VALUE * (km_u.reshape(n_val).to(logits_orb.dtype) - 1.0)
        m_arange = torch.arange(m, device=dev, dtype=torch.long)
        q_band = max(1, min(unit_len, int(policy.band_rows or 64)))
        for s0 in range(0, s_tot, chunk):
            s1 = min(s0 + chunk, s_tot)
            sc = s1 - s0
            m_c = msa_act[s0:s1, :n_val] if contiguous_valid else msa_act[s0:s1].index_select(1, u_flat)  # type: ignore[arg-type]
            x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=conventions.msa_attention_fast_variance)
            v = linear(x, w.v)  # [sc, n_val, H, c_head]
            v_avg = torch.empty((sc, m, unit_len, h_heads, c_head), device=dev, dtype=v.dtype)
            for u in range(m):
                h_order = (m_arange - u) % m
                l_u = logits_orb.index_select(1, h_order)  # [H, M, L, L]
                for i0 in range(0, unit_len, q_band):
                    i1 = min(i0 + q_band, unit_len)
                    lb = l_u[:, :, i0:i1, :].permute(0, 2, 1, 3).reshape(h_heads, i1 - i0, n_val)
                    wb = torch.softmax(lb + key_bias_full[None, None, :], dim=-1)
                    del lb
                    v_avg[:, u, i0:i1] = torch.einsum("hqk,skhc->sqhc", wb.to(v.dtype), v)
                    del wb
                del l_u
            del v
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
        return out_buf

    # 3. Exact block-circulant softmax over all (d, j) keys jointly -> weights_orb [H, M, L, L].
    weights_orb = (
        torch.softmax(logits_orb.permute(0, 2, 1, 3).reshape(h_heads, unit_len, n_val), dim=-1)
        .view(h_heads, unit_len, m, unit_len)
        .permute(0, 2, 1, 3)
        .contiguous()
    )
    del logits_orb

    # 4. Pure-real Group-DFT transform W_hat = S_inv^T @ W_orb (computed once per block).
    q_f32, s_inv_f32 = gate103._real_cyclic_dft_matrices(m, dev)
    w_hat = (
        torch.matmul(s_inv_f32.t(), weights_orb.float().reshape(h_heads, m, -1))
        .view(h_heads, m, unit_len, unit_len)
        .to(dtype=gemm_dt)
        .contiguous()
    )
    del weights_orb
    q_g = q_f32.to(dtype=gemm_dt)
    q_t_f32 = q_f32.t().contiguous()
    n_pairs = (m - 1) // 2
    even_m = (m % 2) == 0

    for s0 in range(0, s_tot, chunk):
        s1 = min(s0 + chunk, s_tot)
        sc = s1 - s0
        m_c = (
            msa_act[s0:s1, :n_val].view(sc, m, unit_len, cm)
            if contiguous_valid
            else msa_act[s0:s1].index_select(1, u_flat).view(sc, m, unit_len, cm)  # type: ignore[arg-type]
        )
        x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=conventions.msa_attention_fast_variance)
        v = linear(x, w.v)  # [sc, M, L, H, c_head]

        # V_hat = Q @ V along copy axis M -> [sc, M, L, H, c_head]
        v_hat = (
            torch.matmul(q_g, v.to(dtype=gemm_dt).reshape(sc, m, -1))
            .view(sc, m, unit_len, h_heads, c_head)
        )
        del v

        # Multiply conjugate frequency blocks: [H, L, L] @ [H, L, sc * c_head]
        o_hat = torch.empty((m, h_heads, unit_len, sc * c_head), device=dev, dtype=torch.float32)

        # DC (f = 0)
        v0 = v_hat[:, 0].permute(2, 1, 0, 3).reshape(h_heads, unit_len, sc * c_head)
        o_hat[0] = torch.bmm(w_hat[:, 0], v0).float()
        del v0

        # Interior conjugate pairs: (w_r - i w_i)(v_r + i v_i) = (w_r v_r + w_i v_i) + i(w_r v_i - w_i v_r)
        for f in range(1, n_pairs + 1):
            r_idx = 2 * f - 1
            i_idx = 2 * f
            vr = v_hat[:, r_idx].permute(2, 1, 0, 3).reshape(h_heads, unit_len, sc * c_head)
            vi = v_hat[:, i_idx].permute(2, 1, 0, 3).reshape(h_heads, unit_len, sc * c_head)
            wr = w_hat[:, r_idx]
            wi = w_hat[:, i_idx]
            o_hat[r_idx] = torch.bmm(wr, vr).float() + torch.bmm(wi, vi).float()
            o_hat[i_idx] = torch.bmm(wr, vi).float() - torch.bmm(wi, vr).float()
            del vr, vi

        # Even Nyquist (f = M / 2)
        if even_m:
            vn = v_hat[:, m - 1].permute(2, 1, 0, 3).reshape(h_heads, unit_len, sc * c_head)
            o_hat[m - 1] = torch.bmm(w_hat[:, m - 1], vn).float()
            del vn
        del v_hat

        # Inverse transform Q^T @ O_hat -> [M, H, L, sc, c_head] -> [sc, M, L, H*c_head]
        v_avg = (
            torch.matmul(q_t_f32, o_hat.reshape(m, -1))
            .view(m, h_heads, unit_len, sc, c_head)
            .permute(3, 0, 2, 1, 4)
            .reshape(sc, m, unit_len, h_heads * c_head)
            .to(dtype=x.dtype)
        )
        del o_hat

        v_avg = v_avg * torch.sigmoid(linear(x, w.gate))
        del x
        upd = linear(v_avg, w.output)  # [sc, M, L, Cm]
        del v_avg
        if inplace:
            if contiguous_valid:
                msa_act[s0:s1, :n_val].add_(upd.reshape(sc, n_val, cm))
            else:
                msa_act[s0:s1].index_add_(1, u_flat, upd.reshape(sc, n_val, cm))  # type: ignore[arg-type]
        else:
            if contiguous_valid:
                out_buf[s0:s1, :n_val].copy_(upd.reshape(sc, n_val, cm))
            else:
                out_buf[s0:s1].index_copy_(1, u_flat, upd.reshape(sc, n_val, cm))  # type: ignore[arg-type]
        del upd
    del w_hat
    return out_buf


@torch.no_grad()
def compute_opm_rel_norm_spread(
    msa_mask: torch.Tensor,  # [S, N_pad]
    layout: gate104.OrbitLayout,
) -> float:
    """Compute ``max_u |norm_u - norm_mean| / max(norm_mean, 1.0)`` on ``h = 0`` in ``< 0.5 ms``."""
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    n_val = m * unit_len
    contiguous_valid = _is_contiguous_valid_layout(cyc_layout)
    if contiguous_valid:
        m_u = msa_mask[:, :n_val].float().view(-1, m, unit_len)
    else:
        u_flat = cyc_layout.unit_idx.reshape(-1).to(device=msa_mask.device, dtype=torch.long)
        m_u = msa_mask.index_select(1, u_flat).float().view(-1, m, unit_len)
    # [M, L, S] @ [M, S, L] -> [M, L, L]
    norm_h0 = torch.bmm(m_u.permute(1, 2, 0), m_u.permute(1, 0, 2))
    norm_mean = norm_h0.mean(dim=0, keepdim=True)
    spread = ((norm_h0 - norm_mean).abs() / norm_mean.clamp(min=1.0)).max().item()
    return float(spread)


@torch.no_grad()
def orbit_outer_product_mean_exact_per_copy(
    w: OuterProductMeanWeights,
    msa_act: torch.Tensor,  # [S, N_pad, Cm]
    msa_mask: torch.Tensor,  # [S, N_pad]
    z_orb: torch.Tensor,  # [M, L, L, Cz], updated in place!
    layout: gate104.OrbitLayout,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    seq_chunk: int | None = None,
) -> torch.Tensor:
    """Exact per-copy orbit average ``(1/M) sum_u OPM(u, (u+h)%M)`` with zero dense ``[N, N, 128]`` allocation."""
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    s_tot = int(msa_act.shape[0])
    n_val = m * unit_len
    dev = z_orb.device
    dt = z_orb.dtype
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    num_left = int(w.left.shape[1])
    num_right = int(w.right.shape[1])
    cz = int(z_orb.shape[-1])
    w_out_f32 = w.output.to(device=dev, dtype=torch.float32).reshape(num_left * num_right, cz)
    b_out_f32 = w.output_bias.to(device=dev, dtype=torch.float32)
    normalization = conventions.outer_product_mean_normalization
    fv = conventions.outer_product_mean_fast_variance
    contiguous_valid = _is_contiguous_valid_layout(cyc_layout)
    u_flat = None if contiguous_valid else cyc_layout.unit_idx.reshape(-1).to(device=dev, dtype=torch.long)

    # Project left/right once when small enough, otherwise stream S-chunks.
    elem_bytes = torch.empty(0, dtype=gemm_dt).element_size()
    mat_bytes = s_tot * n_val * (num_left + num_right) * elem_bytes
    band_rows = max(1, min(unit_len, int(policy.band_rows or 64)))
    s_chunk = msa_ops.resolve_seq_chunk(s_tot, n_val, seq_chunk)

    left_all: torch.Tensor | None = None
    right_all: torch.Tensor | None = None
    mask_all: torch.Tensor | None = None
    if seq_chunk is None and mat_bytes <= _OPM_CACHE_MAX_BYTES:
        left_all = torch.empty((s_tot, m, unit_len, num_left), device=dev, dtype=gemm_dt)
        right_all = torch.empty((s_tot, m, unit_len, num_right), device=dev, dtype=gemm_dt)
        mask_all = (
            msa_mask[:, :n_val].view(s_tot, m, unit_len).to(device=dev, dtype=torch.float32)
            if contiguous_valid
            else msa_mask.index_select(1, u_flat).view(s_tot, m, unit_len).to(device=dev, dtype=torch.float32)  # type: ignore[arg-type]
        )
        for s0 in range(0, s_tot, s_chunk):
            s1 = min(s0 + s_chunk, s_tot)
            m_c = (
                msa_act[s0:s1, :n_val].view(s1 - s0, m, unit_len, -1)
                if contiguous_valid
                else msa_act[s0:s1].index_select(1, u_flat).view(s1 - s0, m, unit_len, -1)  # type: ignore[arg-type]
            )
            x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=fv)
            mc = mask_all[s0:s1, :, :, None].to(x.dtype)
            left_all[s0:s1] = (mc * linear(x, w.left)).to(dtype=gemm_dt)
            right_all[s0:s1] = (mc * linear(x, w.right)).to(dtype=gemm_dt)
            del x

    inv_m = 1.0 / float(m)
    for h in range(m):
        for i0 in range(0, unit_len, band_rows):
            i1 = min(i0 + band_rows, unit_len)
            rb = i1 - i0
            acc_band = torch.zeros((rb, unit_len, cz), device=dev, dtype=torch.float32)
            for u in range(m):
                v = (u + h) % m
                if left_all is not None and right_all is not None and mask_all is not None:
                    lu = left_all[:, u, i0:i1, :].reshape(s_tot, rb * num_left)
                    rv = right_all[:, v, :, :].reshape(s_tot, unit_len * num_right)
                    outer_uv = (lu.t() @ rv).float()
                    norm_uv = mask_all[:, u, i0:i1].t() @ mask_all[:, v, :]
                else:
                    outer_uv = torch.zeros((rb * num_left, unit_len * num_right), device=dev, dtype=torch.float32)
                    norm_uv = torch.zeros((rb, unit_len), device=dev, dtype=torch.float32)
                    for s0 in range(0, s_tot, s_chunk):
                        s1 = min(s0 + s_chunk, s_tot)
                        sc = s1 - s0
                        idx_u = cyc_layout.unit_idx[u, i0:i1].to(dev)
                        idx_v = cyc_layout.unit_idx[v].to(dev)
                        mu_c = msa_mask[s0:s1].index_select(1, idx_u).to(device=dev, dtype=torch.float32)
                        mv_c = msa_mask[s0:s1].index_select(1, idx_v).to(device=dev, dtype=torch.float32)
                        xu = layer_norm(msa_act[s0:s1].index_select(1, idx_u), w.norm_scale, w.norm_offset, fast_variance=fv)
                        xv = layer_norm(msa_act[s0:s1].index_select(1, idx_v), w.norm_scale, w.norm_offset, fast_variance=fv)
                        lu_c = (mu_c[..., None].to(xu.dtype) * linear(xu, w.left)).to(dtype=gemm_dt)
                        rv_c = (mv_c[..., None].to(xv.dtype) * linear(xv, w.right)).to(dtype=gemm_dt)
                        del xu, xv
                        outer_uv.add_((lu_c.reshape(sc, rb * num_left).t() @ rv_c.reshape(sc, unit_len * num_right)).float())
                        norm_uv.add_(mu_c.t() @ mv_c)
                        del lu_c, rv_c, mu_c, mv_c
                outer_flat = outer_uv.view(rb, num_left, unit_len, num_right).permute(0, 2, 1, 3).reshape(rb * unit_len, -1)
                del outer_uv
                proj_uv = (outer_flat @ w_out_f32).view(rb, unit_len, cz)
                del outer_flat
                if normalization == "divide_then_bias":
                    acc_band.add_(proj_uv / norm_uv.clamp(min=OUTER_PRODUCT_MEAN_COUNT_FLOOR)[..., None] + b_out_f32)
                else:
                    acc_band.add_((proj_uv + b_out_f32) / (OUTER_PRODUCT_MEAN_EPS + norm_uv[..., None]))
                del proj_uv, norm_uv
            z_orb[h, i0:i1].add_((acc_band * inv_m).to(dtype=dt))
            del acc_band
    del left_all, right_all, mask_all
    return z_orb


def _opm_freq_contract_band(
    left_hat: torch.Tensor,  # [M, sc, rb, num_left]
    right_hat: torch.Tensor,  # [M, sc, L, num_right]
    mask_hat_l: torch.Tensor,  # [M, sc, rb] FP32
    mask_hat_r: torch.Tensor,  # [M, sc, L] FP32
    w_out_f32: torch.Tensor,  # [num_left * num_right, Cz] FP32
    o_proj_acc: torch.Tensor,  # [M, rb, L, Cz] FP32, accumulated in place
    n_acc: torch.Tensor,  # [M, rb, L] FP32, accumulated in place
) -> None:
    """Accumulate conjugate frequency-space OPM projected through ``W_out`` (8x IDFT scratch cut)."""
    m, sc, rb, num_left = left_hat.shape
    unit_len = int(right_hat.shape[2])
    num_right = int(right_hat.shape[3])
    cz = int(w_out_f32.shape[1])
    n_pairs = (m - 1) // 2
    even_m = (m % 2) == 0

    def _project_add(slot: int, outer_mat: torch.Tensor) -> None:
        flat = outer_mat.view(rb, num_left, unit_len, num_right).permute(0, 2, 1, 3).reshape(rb * unit_len, -1)
        o_proj_acc[slot].add_((flat @ w_out_f32).view(rb, unit_len, cz))

    # DC (f = 0)
    l0 = left_hat[0].reshape(sc, rb * num_left)
    r0 = right_hat[0].reshape(sc, unit_len * num_right)
    _project_add(0, (l0.t() @ r0).float())
    n_acc[0].add_(mask_hat_l[0].t() @ mask_hat_r[0])

    # Interior conjugate pairs: L^* R = (L_r - i L_i)(R_r + i R_i) = (L_r^T R_r + L_i^T R_i) + i(L_r^T R_i - L_i^T R_r)
    for f in range(1, n_pairs + 1):
        r_idx = 2 * f - 1
        i_idx = 2 * f
        lr = left_hat[r_idx].reshape(sc, rb * num_left)
        li = left_hat[i_idx].reshape(sc, rb * num_left)
        rr = right_hat[r_idx].reshape(sc, unit_len * num_right)
        ri = right_hat[i_idx].reshape(sc, unit_len * num_right)
        _project_add(r_idx, (lr.t() @ rr).float() + (li.t() @ ri).float())
        _project_add(i_idx, (lr.t() @ ri).float() - (li.t() @ rr).float())
        mr_l, mi_l = mask_hat_l[r_idx], mask_hat_l[i_idx]
        mr_r, mi_r = mask_hat_r[r_idx], mask_hat_r[i_idx]
        n_acc[r_idx].add_(mr_l.t() @ mr_r + mi_l.t() @ mi_r)
        n_acc[i_idx].add_(mr_l.t() @ mi_r - mi_l.t() @ mr_r)

    # Even Nyquist (f = M / 2)
    if even_m:
        ln_m = left_hat[m - 1].reshape(sc, rb * num_left)
        rn_m = right_hat[m - 1].reshape(sc, unit_len * num_right)
        _project_add(m - 1, (ln_m.t() @ rn_m).float())
        n_acc[m - 1].add_(mask_hat_l[m - 1].t() @ mask_hat_r[m - 1])


@torch.no_grad()
def orbit_outer_product_mean_dft(
    w: OuterProductMeanWeights,
    msa_act: torch.Tensor,  # [S, N_pad, Cm]
    msa_mask: torch.Tensor,  # [S, N_pad]
    z_orb: torch.Tensor,  # [M, L, L, Cz], updated in place!
    layout: gate104.OrbitLayout,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    seq_chunk: int | None = None,
    opm_mode: str = "auto",
    spread_threshold: float = OPM_REL_NORM_SPREAD_THRESHOLD,
    telemetry: dict[str, Any] | None = None,
) -> torch.Tensor:
    """Exact pure-real Group-DFT frequency-projected ``OuterProductMean`` on ``Z_phys`` with ``rel_norm_spread`` guard."""
    if opm_mode not in OPM_MODES:
        raise ValueError(f"opm_mode must be one of {OPM_MODES}, got {opm_mode!r}")
    cyc_layout = _ensure_cyclic_layout(layout)
    spread = compute_opm_rel_norm_spread(msa_mask, cyc_layout)
    if telemetry is not None:
        telemetry["max_opm_rel_norm_spread"] = max(float(telemetry.get("max_opm_rel_norm_spread", 0.0)), spread)

    use_exact = (opm_mode == "exact_per_copy") or (opm_mode == "auto" and spread > float(spread_threshold))
    if use_exact:
        if telemetry is not None:
            telemetry["opm_exact_fallbacks"] = int(telemetry.get("opm_exact_fallbacks", 0)) + 1
            telemetry["opm_last_mode"] = "exact_per_copy"
        return orbit_outer_product_mean_exact_per_copy(
            w, msa_act, msa_mask, z_orb, cyc_layout,
            policy=policy, conventions=conventions, bmm_dtype=bmm_dtype, seq_chunk=seq_chunk,
        )

    if telemetry is not None:
        telemetry["opm_last_mode"] = "dft_pooled"

    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    s_tot = int(msa_act.shape[0])
    n_val = m * unit_len
    dev = z_orb.device
    dt = z_orb.dtype
    gemm_dt = dt if bmm_dtype is None else bmm_dtype
    num_left = int(w.left.shape[1])
    num_right = int(w.right.shape[1])
    cz = int(z_orb.shape[-1])
    w_out_f32 = w.output.to(device=dev, dtype=torch.float32).reshape(num_left * num_right, cz)
    b_out_f32 = w.output_bias.to(device=dev, dtype=torch.float32)
    normalization = conventions.outer_product_mean_normalization
    fv = conventions.outer_product_mean_fast_variance
    contiguous_valid = _is_contiguous_valid_layout(cyc_layout)
    u_flat = None if contiguous_valid else cyc_layout.unit_idx.reshape(-1).to(device=dev, dtype=torch.long)

    q_f32, s_inv_f32 = gate103._real_cyclic_dft_matrices(m, dev)
    q_g = q_f32.to(dtype=gemm_dt)
    band_rows = max(1, min(unit_len, int(policy.band_rows or 64)))
    elem_bytes = torch.empty(0, dtype=gemm_dt).element_size()
    cache_bytes = s_tot * n_val * (num_left + num_right) * elem_bytes

    if seq_chunk is None and cache_bytes <= _OPM_CACHE_MAX_BYTES:
        # Cached-S path (4k/8k): 1 pass over msa_act, <= 0.51 GiB IDFT band scratch.
        s_chunk = msa_ops.resolve_seq_chunk(s_tot, n_val)
        left_hat = torch.empty((m, s_tot, unit_len, num_left), device=dev, dtype=gemm_dt)
        right_hat = torch.empty((m, s_tot, unit_len, num_right), device=dev, dtype=gemm_dt)
        mask_hat = torch.empty((m, s_tot, unit_len), device=dev, dtype=torch.float32)
        for s0 in range(0, s_tot, s_chunk):
            s1 = min(s0 + s_chunk, s_tot)
            sc = s1 - s0
            m_c = (
                msa_act[s0:s1, :n_val].view(sc, m, unit_len, -1)
                if contiguous_valid
                else msa_act[s0:s1].index_select(1, u_flat).view(sc, m, unit_len, -1)  # type: ignore[arg-type]
            )
            mk_c = (
                msa_mask[s0:s1, :n_val].view(sc, m, unit_len).to(device=dev, dtype=torch.float32)
                if contiguous_valid
                else msa_mask[s0:s1].index_select(1, u_flat).view(sc, m, unit_len).to(device=dev, dtype=torch.float32)  # type: ignore[arg-type]
            )
            x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=fv)
            mk_x = mk_c[..., None].to(x.dtype)
            lc = (mk_x * linear(x, w.left)).to(dtype=gemm_dt).permute(1, 0, 2, 3).reshape(m, -1)
            rc = (mk_x * linear(x, w.right)).to(dtype=gemm_dt).permute(1, 0, 2, 3).reshape(m, -1)
            del x, mk_x
            left_hat[:, s0:s1] = torch.matmul(q_g, lc).view(m, sc, unit_len, num_left)
            right_hat[:, s0:s1] = torch.matmul(q_g, rc).view(m, sc, unit_len, num_right)
            mask_hat[:, s0:s1] = torch.matmul(q_f32, mk_c.permute(1, 0, 2).reshape(m, -1)).view(m, sc, unit_len)
            del lc, rc, mk_c

        for i0 in range(0, unit_len, band_rows):
            i1 = min(i0 + band_rows, unit_len)
            rb = i1 - i0
            o_proj_band = torch.zeros((m, rb, unit_len, cz), device=dev, dtype=torch.float32)
            n_band = torch.zeros((m, rb, unit_len), device=dev, dtype=torch.float32)
            _opm_freq_contract_band(
                left_hat[:, :, i0:i1, :], right_hat, mask_hat[:, :, i0:i1], mask_hat,
                w_out_f32, o_proj_band, n_band,
            )
            proj_avg = torch.matmul(s_inv_f32, o_proj_band.reshape(m, -1)).view(m, rb, unit_len, cz) / float(m)
            norm_avg = torch.matmul(s_inv_f32, n_band.reshape(m, -1)).view(m, rb, unit_len) / float(m)
            del o_proj_band, n_band
            if normalization == "divide_then_bias":
                upd = proj_avg / norm_avg.clamp(min=OUTER_PRODUCT_MEAN_COUNT_FLOOR)[..., None] + b_out_f32
            else:
                upd = (proj_avg + b_out_f32) / (OUTER_PRODUCT_MEAN_EPS + norm_avg.clamp(min=0.0)[..., None])
            del proj_avg, norm_avg
            z_orb[:, i0:i1].add_(upd.to(dtype=dt))
            del upd
        del left_hat, right_hat, mask_hat
        return z_orb

    # Streaming-S path (12k/16k Boltz-2 with S=8192): 1 pass over msa_act, bounded <= 512 MiB per S-chunk.
    s_cap = max(1, _OPM_STREAM_CHUNK_BYTES // max(1, n_val * (num_left + num_right) * elem_bytes))
    s_chunk = msa_ops.resolve_seq_chunk(s_tot, n_val, seq_chunk) if seq_chunk is not None else min(s_tot, s_cap)
    o_proj_full = torch.zeros((m, unit_len, unit_len, cz), device=dev, dtype=torch.float32)
    n_full = torch.zeros((m, unit_len, unit_len), device=dev, dtype=torch.float32)
    for s0 in range(0, s_tot, s_chunk):
        s1 = min(s0 + s_chunk, s_tot)
        sc = s1 - s0
        m_c = (
            msa_act[s0:s1, :n_val].view(sc, m, unit_len, -1)
            if contiguous_valid
            else msa_act[s0:s1].index_select(1, u_flat).view(sc, m, unit_len, -1)  # type: ignore[arg-type]
        )
        mk_c = (
            msa_mask[s0:s1, :n_val].view(sc, m, unit_len).to(device=dev, dtype=torch.float32)
            if contiguous_valid
            else msa_mask[s0:s1].index_select(1, u_flat).view(sc, m, unit_len).to(device=dev, dtype=torch.float32)  # type: ignore[arg-type]
        )
        x = layer_norm(m_c, w.norm_scale, w.norm_offset, fast_variance=fv)
        mk_x = mk_c[..., None].to(x.dtype)
        lc = (mk_x * linear(x, w.left)).to(dtype=gemm_dt).permute(1, 0, 2, 3).reshape(m, -1)
        rc = (mk_x * linear(x, w.right)).to(dtype=gemm_dt).permute(1, 0, 2, 3).reshape(m, -1)
        del x, mk_x
        left_hat_c = torch.matmul(q_g, lc).view(m, sc, unit_len, num_left)
        right_hat_c = torch.matmul(q_g, rc).view(m, sc, unit_len, num_right)
        mask_hat_c = torch.matmul(q_f32, mk_c.permute(1, 0, 2).reshape(m, -1)).view(m, sc, unit_len)
        del lc, rc, mk_c
        for i0 in range(0, unit_len, band_rows):
            i1 = min(i0 + band_rows, unit_len)
            _opm_freq_contract_band(
                left_hat_c[:, :, i0:i1, :], right_hat_c, mask_hat_c[:, :, i0:i1], mask_hat_c,
                w_out_f32, o_proj_full[:, i0:i1], n_full[:, i0:i1],
            )
        del left_hat_c, right_hat_c, mask_hat_c

    for i0 in range(0, unit_len, band_rows):
        i1 = min(i0 + band_rows, unit_len)
        rb = i1 - i0
        proj_avg = torch.matmul(s_inv_f32, o_proj_full[:, i0:i1].reshape(m, -1)).view(m, rb, unit_len, cz) / float(m)
        norm_avg = torch.matmul(s_inv_f32, n_full[:, i0:i1].reshape(m, -1)).view(m, rb, unit_len) / float(m)
        if normalization == "divide_then_bias":
            upd = proj_avg / norm_avg.clamp(min=OUTER_PRODUCT_MEAN_COUNT_FLOOR)[..., None] + b_out_f32
        else:
            upd = (proj_avg + b_out_f32) / (OUTER_PRODUCT_MEAN_EPS + norm_avg.clamp(min=0.0)[..., None])
        del proj_avg, norm_avg
        z_orb[:, i0:i1].add_(upd.to(dtype=dt))
        del upd
    del o_proj_full, n_full
    return z_orb


@torch.no_grad()
def orbit_msa_stack(
    blocks: Sequence[MSABlockWeights],
    msa: torch.Tensor | list[torch.Tensor],
    z_orb: torch.Tensor,  # [M, L, L, Cz]
    msa_mask: torch.Tensor,  # [S, N_pad]
    layout: gate104.OrbitLayout,
    *,
    policy: FastPolicy,
    conventions: TrunkConventions,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    opm_mode: str = "auto",
    spread_threshold: float = OPM_REL_NORM_SPREAD_THRESHOLD,
    trimul_engine: str = "fft",
    msa_engine: str = "dft",
    inplace: bool = False,
    telemetry: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Full-``N`` asymmetric MSA stack on ``Z_phys`` honoring exact AF3/Boltz-2 block orders."""
    if trimul_engine not in TRIMUL_ENGINES:
        raise ValueError(f"trimul_engine must be one of {TRIMUL_ENGINES}, got {trimul_engine!r}")
    if msa_engine not in MSA_ENGINES:
        raise ValueError(f"msa_engine must be one of {MSA_ENGINES}, got {msa_engine!r}")
    if opm_mode not in OPM_MODES:
        raise ValueError(f"opm_mode must be one of {OPM_MODES}, got {opm_mode!r}")
    cyc_layout = _ensure_cyclic_layout(layout)
    z_work = working_copy(z_orb, policy.dtype, inplace=inplace)
    owned = isinstance(msa, list)
    held = trunk_gpu.msa_holder(msa)
    if not owned:
        held = [working_copy(held.pop(), policy.dtype, inplace=False)]

    def _run_opm(w_opm: OuterProductMeanWeights, msa_in: torch.Tensor) -> None:
        if opm_mode == "exact_per_copy":
            if telemetry is not None:
                telemetry["opm_exact_fallbacks"] = int(telemetry.get("opm_exact_fallbacks", 0)) + 1
                telemetry["opm_last_mode"] = "exact_per_copy"
            orbit_outer_product_mean_exact_per_copy(
                w_opm, msa_in, msa_mask, z_work, cyc_layout,
                policy=policy, conventions=conventions, bmm_dtype=bmm_dtype,
            )
        else:
            orbit_outer_product_mean_dft(
                w_opm, msa_in, msa_mask, z_work, cyc_layout,
                policy=policy, conventions=conventions, bmm_dtype=bmm_dtype,
                opm_mode=opm_mode, spread_threshold=spread_threshold, telemetry=telemetry,
            )

    for k, w in enumerate(blocks):
        skip = conventions.skip_last_msa_update and k == len(blocks) - 1
        trunk_gpu.check_msa_block_order(conventions, skip)
        opm_first = conventions.msa_block_order == "opm_first"
        msa_act = working_copy(held.pop(), policy.dtype, inplace=True)

        if opm_first:
            _run_opm(w.outer_product_mean, msa_act)
        if not skip:
            if msa_engine == "spatial":
                msa_act = gate108_ring.orbit_msa_attention_spatial(
                    w.msa_attention, msa_act, msa_mask, z_work, cyc_layout,
                    policy=policy, conventions=conventions, bmm_dtype=bmm_dtype,
                    inplace=True, telemetry=telemetry,
                )
            else:
                msa_act = orbit_msa_attention_dft(
                    w.msa_attention, msa_act, msa_mask, z_work, cyc_layout,
                    policy=policy, conventions=conventions, bmm_dtype=bmm_dtype,
                    inplace=True, telemetry=telemetry,
                )
            trunk_gpu.transition(
                w.msa_transition,
                msa_act,
                policy,
                conventions,
                update_mask=msa_mask if conventions.msa_transition_masked else None,
                band_rows=trunk_gpu._msa_transition_band_rows(msa_act, policy, conventions),
            )
        if not opm_first:
            _run_opm(w.outer_product_mean, msa_act)
        orbit_pair_updates_fast(
            w.pair, z_work, policy=policy, conventions=conventions,
            bmm_dtype=bmm_dtype, channel_chunk=channel_chunk,
            trimul_engine=trimul_engine,
        )
        held.append(msa_act)

    return held.pop(), z_work


# ------------------------------------------------------------------ 2.3 Persistent OrbitPair Recycling, Distogram & Confidence


def _copy_consistency_rmse(feat: torch.Tensor, layout: gate104.OrbitLayout) -> float:
    """Measure RMS copy difference across ``u = 1..M-1`` vs copy ``0`` on 1D token features ``[..., N, C]``."""
    f2 = feat[0] if feat.ndim == 3 else feat
    u_idx = layout.unit_idx.to(device=f2.device)
    f0 = f2.index_select(0, u_idx[0]).float()
    if int(layout.m) <= 1:
        return 0.0
    diffs = [f2.index_select(0, u_idx[u]).float() - f0 for u in range(1, int(layout.m))]
    stacked = torch.stack(diffs, dim=0)
    return float(torch.sqrt((stacked * stacked).mean()).item())


def _project_1d_to_unit(feat: torch.Tensor, layout: gate104.OrbitLayout) -> torch.Tensor:
    """Average 1D token feature ``[N_pad, C]`` (or ``[1, N_pad, C]``) across copies -> ``[L, C]`` / ``[1, L, C]``."""
    has_batch = feat.ndim == 3
    f2 = feat[0] if has_batch else feat
    u_idx = layout.unit_idx.to(device=f2.device)
    acc = f2.index_select(0, u_idx[0]).float()
    for u in range(1, int(layout.m)):
        acc = acc + f2.index_select(0, u_idx[u]).float()
    unit = (acc / float(layout.m)).to(dtype=f2.dtype).contiguous()
    return unit.unsqueeze(0) if has_batch else unit


@torch.no_grad()
def af3_relative_encoding_orb_trunk(
    batch: Mapping[str, torch.Tensor],
    layout: gate104.OrbitLayout,
    *,
    max_relative_idx: int = 32,
    max_relative_chain: int = 2,
    use_cyclic_relsym: bool = False,
) -> torch.Tensor:
    """AF3 relative encoding on cyclic trunk ``[M, L, L, 139]`` (with exact orbit mean when unwrapped)."""
    cyc_layout = _ensure_cyclic_layout(layout)
    if use_cyclic_relsym:
        return gate104.af3_relative_encoding_orb(
            batch, cyc_layout, max_relative_idx=max_relative_idx,
            max_relative_chain=max_relative_chain, use_cyclic_relsym=True,
        )
    # Exact unwrapped orbit mean: for each h in 1..M-1, (M-h) pairs have v-u=+h and h pairs have v-u=-(M-h).
    # For M = 2, h = 1 is exactly 0.5 * (rel(0, 1) + rel(1, 0)).
    m = int(cyc_layout.m)
    toep_layout = dataclasses.replace(
        cyc_layout,
        group_type="toeplitz_exact",
        k_orb=2 * m - 1,
        rep_pairs=tuple((0, k - (m - 1)) if k >= (m - 1) else ((m - 1) - k, 0) for k in range(2 * m - 1)),
    )
    rel_toep = gate104.af3_relative_encoding_orb(
        batch, toep_layout, max_relative_idx=max_relative_idx,
        max_relative_chain=max_relative_chain, use_cyclic_relsym=False,
    )
    slices: list[torch.Tensor] = [rel_toep[m - 1]]  # h = 0 -> (0, 0)
    for h in range(1, m):
        # k_pos = +h + (m - 1) represents (0, h), count = m - h
        # k_neg = (h - m) + (m - 1) = h - 1 represents (m - h, 0), count = h
        pos = rel_toep[h + (m - 1)]
        neg = rel_toep[h - 1]
        slices.append((float(m - h) * pos + float(h) * neg) / float(m))
    return torch.stack(slices, dim=0)


@torch.no_grad()
def boltz2_relative_encoding_orb_trunk(
    p_rel_pos: Any,
    feats: Mapping[str, torch.Tensor],
    layout: gate104.OrbitLayout,
    *,
    fix_sym_check: bool = True,
    cyclic_pos_enc: bool = True,
    use_cyclic_relsym: bool = False,
) -> torch.Tensor:
    """Boltz-2 relative position encoding on cyclic trunk ``[M, L, L, Cz]`` (exact orbit mean when unwrapped)."""
    cyc_layout = _ensure_cyclic_layout(layout)
    if use_cyclic_relsym:
        return gate104.boltz2_relative_encoding_orb(
            p_rel_pos, feats, cyc_layout, fix_sym_check=fix_sym_check,
            cyclic_pos_enc=cyclic_pos_enc, use_cyclic_relsym=True,
        )
    m = int(cyc_layout.m)
    toep_layout = dataclasses.replace(
        cyc_layout,
        group_type="toeplitz_exact",
        k_orb=2 * m - 1,
        rep_pairs=tuple((0, k - (m - 1)) if k >= (m - 1) else ((m - 1) - k, 0) for k in range(2 * m - 1)),
    )
    rel_toep = gate104.boltz2_relative_encoding_orb(
        p_rel_pos, feats, toep_layout, fix_sym_check=fix_sym_check,
        cyclic_pos_enc=cyclic_pos_enc, use_cyclic_relsym=False,
    )
    slices: list[torch.Tensor] = [rel_toep[m - 1]]
    for h in range(1, m):
        slices.append((float(m - h) * rel_toep[h + (m - 1)] + float(h) * rel_toep[h - 1]) / float(m))
    return torch.stack(slices, dim=0)


@torch.no_grad()
def af3_contact_orb(
    batch: Mapping[str, torch.Tensor],
    layout: gate104.OrbitLayout,
    *,
    device: torch.device,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Sparse orbit bond contact matrix ``[M, L, L]`` matching ``af3_features.contact_matrix`` without ``[N, N]``."""
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    contact = torch.zeros((m, unit_len, unit_len), device=device, dtype=torch.float32)
    tok_copy = cyc_layout.tok_to_copy.detach().cpu()
    tok_local = cyc_layout.tok_to_local.detach().cpu()
    n_pad = int(cyc_layout.n_pad)

    unique_pairs: set[tuple[int, int]] = set()
    for prefix in ("tokens_to_polymer_ligand_bonds", "tokens_to_ligand_ligand_bonds"):
        idx_key = f"{prefix}:gather_idxs"
        mask_key = f"{prefix}:gather_mask"
        if idx_key not in batch or mask_key not in batch:
            continue
        gather = batch[idx_key].detach().cpu().long()
        valid = batch[mask_key].detach().cpu().long().prod(dim=1)
        for row_idx in range(int(gather.shape[0])):
            if int(valid[row_idx].item()) == 0:
                continue
            i_g, j_g = int(gather[row_idx, 0].item()), int(gather[row_idx, 1].item())
            if i_g == 0 and j_g == 0:
                continue  # features.py:454 forces contact[0, 0] = 0.0
            if 0 <= i_g < n_pad and 0 <= j_g < n_pad:
                unique_pairs.add((i_g, j_g))

    if unique_pairs:
        inv_m = 1.0 / float(m)
        for i_g, j_g in unique_pairs:
            u = int(tok_copy[i_g].item())
            v = int(tok_copy[j_g].item())
            if u < 0 or v < 0:
                continue
            h = (v - u) % m
            li = int(tok_local[i_g].item())
            lj = int(tok_local[j_g].item())
            contact[h, li, lj] += inv_m
    return contact.to(dtype=dtype)


@torch.no_grad()
def boltz2_token_bonds_orb(
    p_root: Any,
    feats: Mapping[str, torch.Tensor],
    layout: gate104.OrbitLayout,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Sparse orbit Boltz-2 token bonds ``[M, L, L, Cz]`` without allocating ``[N, N, Cz]``."""
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    type_w = p_root.get("token_bonds_type.weight").to(device=device, dtype=torch.float32)
    base_emb = type_w[0]
    cz = int(base_emb.shape[-1])

    if "token_bonds" not in feats and "token_bond_edges" in feats:
        out = base_emb.view(1, 1, 1, cz).expand(m, unit_len, unit_len, cz).clone()
        edges = feats["token_bond_edges"][0].detach().cpu().long()
        if int(edges.shape[0]) == 0:
            return out
        tok_copy = cyc_layout.tok_to_copy.detach().cpu()
        tok_local = cyc_layout.tok_to_local.detach().cpu()
        bond_one = boltz2_atom_attn._linear(
            p_root, "token_bonds", torch.ones((1, 1), device=device, dtype=torch.float32),
        ).squeeze(0)
        inv_m = 1.0 / float(m)
        for e_i in range(int(edges.shape[0])):
            i_g, j_g, b_type = int(edges[e_i, 0].item()), int(edges[e_i, 1].item()), int(edges[e_i, 2].item())
            u = int(tok_copy[i_g].item())
            v = int(tok_copy[j_g].item())
            if u < 0 or v < 0:
                continue
            h = (v - u) % m
            li = int(tok_local[i_g].item())
            lj = int(tok_local[j_g].item())
            delta = (bond_one + type_w[b_type] - base_emb) * inv_m
            out[h, li, lj].add_(delta)
        return out

    # Dense token_bonds/type_bonds (tiny synthetic tests): project blockwise without building [N, N, Cz].
    u_idx = cyc_layout.unit_idx.to(device=device)
    tb = feats["token_bonds"][0].to(device=device, dtype=torch.float32)
    ty = feats["type_bonds"][0].to(device=device, dtype=torch.long)
    out = torch.zeros((m, unit_len, unit_len, cz), device=device, dtype=torch.float32)
    for h in range(m):
        for u in range(m):
            v = (u + h) % m
            b_uv = tb.index_select(0, u_idx[u]).index_select(1, u_idx[v])
            t_uv = ty.index_select(0, u_idx[u]).index_select(1, u_idx[v])
            out[h].add_(boltz2_atom_attn._linear(p_root, "token_bonds", b_uv) + F.embedding(t_uv, type_w))
        out[h].div_(float(m))
    return out


@torch.no_grad()
def boltz2_contact_conditioning_orb(
    p_cc: Any,
    feats: Mapping[str, torch.Tensor],
    layout: gate104.OrbitLayout,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Boltz-2 contact conditioning on ``[M, L, L, Cz]`` (fast broadcast when unspecified)."""
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len = int(cyc_layout.m), int(cyc_layout.unit_len)
    if not boltz2_embedders.has_constraints(feats):
        enc = p_cc.get("encoding_unspecified").to(device=device, dtype=torch.float32)
        return enc.view(1, 1, 1, -1).expand(m, unit_len, unit_len, -1).clone()
    cc_full = boltz2_embedders.contact_conditioning(p_cc, feats, shortcut=False)[0].to(device=device, dtype=torch.float32)
    return gate104.project_pair_to_orbit_layout(cc_full, cyc_layout, device, dtype=torch.float32)


@torch.no_grad()
def af3_recycle_trunk_orbit(
    p: AF3ParamScope,
    batch: Mapping[str, torch.Tensor],
    target_feat: torch.Tensor,  # [N_pad, 447]
    permutations: Sequence[torch.Tensor],
    *,
    layout: gate104.OrbitLayout,
    policy: FastPolicy,
    pair_channel: int = 128,
    seq_channel: int = 384,
    num_msa: int = 1024,
    max_relative_idx: int = 32,
    max_relative_chain: int = 2,
    on_pass: af3_model_mod.PassCallback | None = None,
    ops: af3_trunk.TrunkOps = af3_trunk.REFERENCE_TRUNK_OPS,
    use_cyclic_relsym: bool = False,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    opm_mode: str = "auto",
    spread_threshold: float = OPM_REL_NORM_SPREAD_THRESHOLD,
    trimul_engine: str = "fft",
    msa_engine: str = "dft",
    num_pairformer_layers: int | None = None,
    telemetry: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """100% GPU-resident AF3 ``recycle_trunk`` persisting ``OrbitPair`` across all recycles (zero dense ``[N,N,128]``)."""
    perms = list(permutations)
    if not perms:
        raise ValueError("the trunk needs at least one pass, got no MSA permutation")
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len, n_pad = int(cyc_layout.m), int(cyc_layout.unit_len), int(cyc_layout.n_pad)
    device = target_feat.device
    dtype = target_feat.dtype
    pair_dtype = dtype if ops.keep_16bit_pair else torch.float32

    copy_rmse = _copy_consistency_rmse(target_feat, cyc_layout)
    target_feat_orb = _project_1d_to_unit(target_feat, cyc_layout)  # [L, 447]
    if telemetry is not None:
        telemetry["target_feat_copy_rmse"] = round(copy_rmse, 8)

    # Precompute recycle-invariant orbit pair terms (seq pair + rel encoding + bonds).
    left_s = linear(target_feat_orb, p.get("left_single", "weights"))[:, None]  # [L, 1, 128]
    right_s = linear(target_feat_orb, p.get("right_single", "weights"))[None]  # [1, L, 128]
    seq_pair_unit = (left_s + right_s).contiguous()  # [L, L, 128]
    del left_s, right_s

    rel_orb = af3_relative_encoding_orb_trunk(
        batch, cyc_layout, max_relative_idx=max_relative_idx,
        max_relative_chain=max_relative_chain, use_cyclic_relsym=use_cyclic_relsym,
    ).to(dtype=dtype)
    rel_proj_orb = linear(rel_orb, p.get("~_relative_encoding/position_activations", "weights"))
    del rel_orb

    contact_orb = af3_contact_orb(batch, cyc_layout, device=device, dtype=dtype)
    bond_proj_orb = linear(contact_orb.unsqueeze(-1), p.get("bond_embedding", "weights"))
    del contact_orb

    # Static base per pass = seq_pair + rel_proj + bond_proj (matches evoformer.py order up to float additivity;
    # keep exact per-pass order: seq_pair -> prev_pair -> rel -> bonds so FP32 tests match < 1e-4!).
    msa_scope = p.full_scope(af3_evo.MSA_STACK_SUBSCOPE)
    msa_blocks = [
        af3_fast_trunk.msa_block(AF3ParamScope(p.params, msa_scope, layer))
        for layer in af3_trunk._layers(p.params, msa_scope, None)
    ]
    pf_scope = p.full_scope(af3_evo.PAIRFORMER_SUBSCOPE)
    pf_blocks = [
        af3_fast_trunk.pairformer_block(AF3ParamScope(p.params, pf_scope, layer), single=True)
        for layer in af3_trunk._layers(p.params, pf_scope, num_pairformer_layers)
    ]
    msa_obj = af3_features.MSA.from_batch(batch)
    eff_policy = dataclasses.replace(policy, dtype=dtype)

    prev_z_orb: torch.Tensor | None = torch.zeros((m, unit_len, unit_len, pair_channel), dtype=pair_dtype, device=device)
    prev_s_orb = torch.zeros((unit_len, seq_channel), dtype=torch.float32, device=device)

    for index, permutation in enumerate(perms):
        # 1. Sequence pair + recycled pair + rel encoding + bonds directly on Z_phys [M, L, L, 128].
        t_embed0 = time.perf_counter()
        assert prev_z_orb is not None
        z_orb = seq_pair_unit.unsqueeze(0).expand(m, unit_len, unit_len, pair_channel).clone()
        prev_ln = af3_evo._ln(p, "prev_embedding_layer_norm", prev_z_orb.to(dtype))
        prev_z_orb = None  # release previous pass Z_phys before templates/MSA/pairformer
        z_orb.add_(linear(prev_ln, p.get("prev_embedding", "weights")))
        del prev_ln
        z_orb.add_(rel_proj_orb)
        z_orb.add_(bond_proj_orb)
        if telemetry is not None:
            _sync_if_cuda(device)
            telemetry["embed_recycle_s"] = float(telemetry.get("embed_recycle_s", 0.0)) + (time.perf_counter() - t_embed0)

        # 2. Templates on Z_phys.
        t_tmpl0 = time.perf_counter()
        tmpl_upd = af3_template_embedding_orbit(
            p.child("template_embedding"),
            z_orb,
            batch["template_aatype"],
            batch["template_atom_positions"],
            batch["template_atom_mask"],
            batch["asym_id"],
            cyc_layout,
            policy=eff_policy,
            ops=ops,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            trimul_engine=trimul_engine,
            telemetry=telemetry,
        )
        z_orb.add_(tmpl_upd)
        del tmpl_upd
        if telemetry is not None:
            _sync_if_cuda(device)
            telemetry["templates_s"] = float(telemetry.get("templates_s", 0.0)) + (time.perf_counter() - t_tmpl0)

        # 3. Full-N asymmetric MSA stack on Z_phys.
        t_msa0 = time.perf_counter()
        msa_act, msa_mask = af3_features.embed_msa(p, msa_obj, target_feat, permutation=permutation, num_msa=num_msa)
        held_msa = [msa_act]
        del msa_act
        _, z_orb = orbit_msa_stack(
            msa_blocks,
            held_msa,
            z_orb,
            msa_mask,
            cyc_layout,
            policy=eff_policy,
            conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            opm_mode=opm_mode,
            spread_threshold=spread_threshold,
            trimul_engine=trimul_engine,
            msa_engine=msa_engine,
            inplace=True,
            telemetry=telemetry,
        )
        del held_msa, msa_mask
        if telemetry is not None:
            _sync_if_cuda(device)
            telemetry["msa_stack_s"] = float(telemetry.get("msa_stack_s", 0.0)) + (time.perf_counter() - t_msa0)

        # 4. Single embedding + 48-block Orbit Pairformer on Z_phys.
        s_orb = af3_evo.embed_single(p, target_feat_orb, prev_s_orb)
        t_pf0 = time.perf_counter()
        z_orb, s_out = orbit_pairformer_stack(
            pf_blocks,
            z_orb,
            s_orb,
            policy=eff_policy,
            conventions=af3_fast_trunk.AF3_TRUNK_CONVENTIONS,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            trimul_engine=trimul_engine,
        )
        assert s_out is not None
        if telemetry is not None:
            _sync_if_cuda(device)
            telemetry["pairformer_s"] = float(telemetry.get("pairformer_s", 0.0)) + (time.perf_counter() - t_pf0)
            telemetry["passes_factored"] = int(telemetry.get("passes_factored", 0)) + 1

        if not (ops.keep_16bit_pair and z_orb.dtype in (torch.bfloat16, torch.float16)):
            z_orb = z_orb.to(torch.float32)
        s_orb_next = s_out.to(torch.float32)
        del s_orb, s_out
        prev_z_orb = z_orb
        prev_s_orb = s_orb_next

        if on_pass is not None:
            s_full_pass = torch.zeros((n_pad, seq_channel), dtype=torch.float32, device=device)
            gate102.expand_orbit_to_single(prev_s_orb, s_full_pass, cyc_layout.as_cyclic_layout())
            on_pass(index, {"single": s_full_pass, "pair": OrbitPair(prev_z_orb, cyc_layout), "target_feat": target_feat})

    del seq_pair_unit, rel_proj_orb, bond_proj_orb
    assert prev_z_orb is not None
    single_full = torch.zeros((n_pad, seq_channel), dtype=torch.float32, device=device)
    gate102.expand_orbit_to_single(prev_s_orb, single_full, cyc_layout.as_cyclic_layout())
    orbit_pair = OrbitPair(
        prev_z_orb,
        cyc_layout,
        meta={"model": "af3", "target_feat_copy_rmse": round(copy_rmse, 8)},
    )
    return {"single": single_full, "pair": orbit_pair, "target_feat": target_feat}


@torch.no_grad()
def boltz2_trunk_orbit(
    params: Any,
    feats: Mapping[str, torch.Tensor],
    s_inputs: torch.Tensor,  # [1, N_pad, 384]
    msa_indices: Sequence[torch.Tensor | None],
    *,
    layout: gate104.OrbitLayout,
    policy: FastPolicy = boltz2_trunk.PARITY_POLICY,
    config: Boltz2Config = Boltz2Config(),
    use_cyclic_relsym: bool = False,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    opm_mode: str = "auto",
    spread_threshold: float = OPM_REL_NORM_SPREAD_THRESHOLD,
    trimul_engine: str = "fft",
    msa_engine: str = "dft",
    telemetry: dict[str, Any] | None = None,
) -> tuple[torch.Tensor, OrbitPair]:
    """100% GPU-resident Boltz-2 trunk on ``OrbitPair`` (zero HostGrid trunk offload, exact doubled MSA residual)."""
    cyc_layout = _ensure_cyclic_layout(layout)
    m, unit_len, n_pad = int(cyc_layout.m), int(cyc_layout.unit_len), int(cyc_layout.n_pad)
    device = s_inputs.device
    p_root = params.scope("")

    copy_rmse = _copy_consistency_rmse(s_inputs, cyc_layout)
    s_inputs_orb = _project_1d_to_unit(s_inputs, cyc_layout)  # [1, L, 384]
    if telemetry is not None:
        telemetry["s_inputs_copy_rmse"] = round(copy_rmse, 8)

    t_init0 = time.perf_counter()
    s_init_orb = boltz2_atom_attn._linear(p_root, "s_init", s_inputs_orb)  # [1, L, 384]
    left = boltz2_atom_attn._linear(p_root, "z_init_1", s_inputs_orb)[0]  # [L, 128]
    right = boltz2_atom_attn._linear(p_root, "z_init_2", s_inputs_orb)[0]  # [L, 128]
    z_init_orb = (left[:, None] + right[None]).unsqueeze(0).expand(m, unit_len, unit_len, -1).clone()
    del left, right
    z_init_orb.add_(
        boltz2_relative_encoding_orb_trunk(
            p_root.child("rel_pos"), feats, cyc_layout, use_cyclic_relsym=use_cyclic_relsym,
        )
    )
    z_init_orb.add_(boltz2_token_bonds_orb(p_root, feats, cyc_layout, device=device))
    z_init_orb.add_(boltz2_contact_conditioning_orb(p_root.child("contact_conditioning"), feats, cyc_layout, device=device))
    if telemetry is not None:
        _sync_if_cuda(device)
        telemetry["embed_recycle_s"] = float(telemetry.get("embed_recycle_s", 0.0)) + (time.perf_counter() - t_init0)

    msa_blocks = [
        boltz2_trunk.msa_block(params.scope(f"{boltz2_trunk.MSA_MODULE}.layers.{i}"))
        for i in range(config.msa_blocks)
    ]
    pf_blocks = boltz2_trunk._blocks(params, boltz2_trunk.PAIRFORMER, config.pairformer_blocks)

    s_orb = torch.zeros_like(s_init_orb)  # [1, L, 384] FP32
    z_orb = torch.zeros_like(z_init_orb)  # [M, L, L, 128] FP32
    has_tmpl = boltz2_embedders.has_template(feats)

    for indices in msa_indices:
        t_rec0 = time.perf_counter()
        s_orb = boltz2_embedders.recycle_single(params, s_init_orb, s_orb)
        z_orb = boltz2_embedders.recycle_rows(params, z_init_orb, z_orb)
        if telemetry is not None:
            _sync_if_cuda(device)
            telemetry["embed_recycle_s"] = float(telemetry.get("embed_recycle_s", 0.0)) + (time.perf_counter() - t_rec0)

        if has_tmpl:
            t_tmpl0 = time.perf_counter()
            z_orb = z_orb + boltz2_template_module_orbit(
                params, z_orb, feats, cyc_layout, num_blocks=config.template_blocks,
                policy=policy, bmm_dtype=bmm_dtype, channel_chunk=channel_chunk,
                trimul_engine=trimul_engine, telemetry=telemetry,
            )
            if telemetry is not None:
                _sync_if_cuda(device)
                telemetry["templates_s"] = float(telemetry.get("templates_s", 0.0)) + (time.perf_counter() - t_tmpl0)

        # Full-N asymmetric Boltz-2 MSA stack + exact doubled MSA residual (trunk.py:12-16, 198).
        t_msa0 = time.perf_counter()
        m_emb, msa_mask = boltz2_embedders.msa_embedding(
            params.scope(boltz2_trunk.MSA_MODULE), s_inputs, feats, indices, dtype=policy.dtype,
        )
        held_m = [m_emb[0]]
        del m_emb
        _, z_msa = orbit_msa_stack(
            msa_blocks,
            held_m,
            z_orb,
            msa_mask[0].float(),
            cyc_layout,
            policy=policy,
            conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            opm_mode=opm_mode,
            spread_threshold=spread_threshold,
            trimul_engine=trimul_engine,
            msa_engine=msa_engine,
            inplace=False,  # preserve z_orb for Boltz-2's doubled residual!
            telemetry=telemetry,
        )
        del held_m, msa_mask
        z_orb = (z_orb.float() + z_msa.float()).to(policy.dtype)
        del z_msa
        if telemetry is not None:
            _sync_if_cuda(device)
            telemetry["msa_stack_s"] = float(telemetry.get("msa_stack_s", 0.0)) + (time.perf_counter() - t_msa0)

        # 64-block Orbit Pairformer on GPU.
        t_pf0 = time.perf_counter()
        z_pf, s_pf = orbit_pairformer_stack(
            pf_blocks,
            z_orb,
            s_orb[0],
            policy=policy,
            conventions=boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS,
            bmm_dtype=bmm_dtype,
            channel_chunk=channel_chunk,
            trimul_engine=trimul_engine,
        )
        assert s_pf is not None
        s_orb = s_pf.float().unsqueeze(0)
        z_orb = z_pf.float()
        del z_pf, s_pf
        if telemetry is not None:
            _sync_if_cuda(device)
            telemetry["pairformer_s"] = float(telemetry.get("pairformer_s", 0.0)) + (time.perf_counter() - t_pf0)
            telemetry["passes_factored"] = int(telemetry.get("passes_factored", 0)) + 1

    del z_init_orb, s_init_orb
    s_full = torch.zeros((1, n_pad, int(s_orb.shape[-1])), dtype=torch.float32, device=device)
    gate102.expand_orbit_to_single(s_orb[0], s_full[0], cyc_layout.as_cyclic_layout())
    # Keep final OrbitPair in policy.dtype (BF16 on native GPU: exact in FP32 and halves memory to 1.35-2.21 GiB).
    z_final = z_orb.to(dtype=policy.dtype).contiguous() if policy.dtype != torch.float32 else z_orb
    orbit_pair = OrbitPair(
        z_final,
        cyc_layout,
        meta={"model": "boltz2", "s_inputs_copy_rmse": round(copy_rmse, 8)},
    )
    return s_full, orbit_pair


@torch.no_grad()
def af3_distogram_orbit(
    p: AF3ParamScope,
    orbit_pair: OrbitPair,
    seq_mask: torch.Tensor,
    *,
    return_distogram: bool = False,
) -> dict[str, torch.Tensor]:
    """Exact AF3 ``distogram_head`` on ``OrbitPair`` expanding only 2D ``[N, N]`` ``contact_probs``."""
    cyc_layout = _ensure_cyclic_layout(orbit_pair.layout)
    m, unit_len, n_pad = int(cyc_layout.m), int(cyc_layout.unit_len), int(cyc_layout.n_pad)
    device = seq_mask.device
    weights = p.get("half_logits", "weights")
    left_orb = linear(orbit_pair.z_orb.to(device=device, dtype=torch.float32), weights)  # [M, L, L, 64]
    num_bins = int(left_orb.shape[-1])
    breaks = af3_heads.distogram_bin_edges(num_bins=num_bins, device=device)
    is_contact_bin = af3_heads.contact_bin_mask(breaks).to(torch.float32)

    contact_orb = torch.empty((m, unit_len, unit_len), device=device, dtype=torch.float32)
    logits_orb = torch.empty((m, unit_len, unit_len, num_bins), device=device, dtype=torch.float32) if return_distogram else None
    for h in range(m):
        h_neg = (-h) % m
        logits_h = left_orb[h] + left_orb[h_neg].transpose(0, 1)
        if logits_orb is not None:
            logits_orb[h] = logits_h
        probs_h = torch.softmax(logits_h, dim=-1)
        del logits_h
        with af3_heads.full_float32_matmul():
            contact_orb[h] = torch.einsum("ijk,k->ij", probs_h, is_contact_bin)
        del probs_h
    del left_orb

    contact_probs = torch.zeros((n_pad, n_pad), device=device, dtype=torch.float32)
    u_idx = cyc_layout.unit_idx.to(device=device)
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            contact_probs[u_idx[u][:, None], u_idx[v][None, :]] = contact_orb[h]
    del contact_orb
    sm = seq_mask.to(torch.bool)
    contact_probs = (sm[:, None] & sm[None, :]) * contact_probs
    out: dict[str, torch.Tensor] = {"bin_edges": breaks, "contact_probs": contact_probs}
    if logits_orb is not None:
        logits_full = torch.zeros((n_pad, n_pad, num_bins), device=device, dtype=torch.float32)
        gate104.expand_orbit_layout_to_pair(logits_orb, logits_full, cyc_layout)
        out["distogram"] = logits_full
    return out


@torch.no_grad()
def boltz2_distogram_orbit(
    params: Any,
    orbit_pair: OrbitPair,
    device: torch.device,
    *,
    return_logits_orb: bool = False,
) -> tuple[torch.Tensor | None, torch.Tensor]:
    """Exact Boltz-2 ``_distogram`` on ``OrbitPair`` expanding only 2D ``[1, N, N]`` ``contact`` mass."""
    cyc_layout = _ensure_cyclic_layout(orbit_pair.layout)
    m, unit_len, n_pad = int(cyc_layout.m), int(cyc_layout.unit_len), int(cyc_layout.n_pad)
    p = params.scope("distogram_module")
    z_orb = orbit_pair.z_orb

    contact_orb = torch.empty((m, unit_len, unit_len), device=device, dtype=torch.float32)
    logits_slices: list[torch.Tensor] | None = [] if return_logits_orb else None
    for h in range(m):
        h_neg = (-h) % m
        sym_h = (z_orb[h].to(device=device, dtype=torch.float32) + z_orb[h_neg].to(device=device, dtype=torch.float32).transpose(0, 1)).contiguous()
        part_h = boltz2_atom_attn._linear(p, "distogram", sym_h, bias=True)
        del sym_h
        contact_orb[h] = boltz2_heads.contact_mass(part_h)
        if logits_slices is not None:
            logits_slices.append(part_h)
        else:
            del part_h

    contact = torch.zeros((1, n_pad, n_pad), device=device, dtype=torch.float32)
    u_idx = cyc_layout.unit_idx.to(device=device)
    for u in range(m):
        for v in range(m):
            h = (v - u) % m
            contact[0, u_idx[u][:, None], u_idx[v][None, :]] = contact_orb[h]
    del contact_orb
    if logits_slices is not None:
        return torch.stack(logits_slices, dim=0), contact
    return None, contact


def _streamed_confidence_config(
    base_policy: FastPolicy,
    *,
    dtype: torch.dtype | None = None,
    band_rows: int | None = None,
) -> tuple[FastPolicy, bool, bool]:
    """Return ``(eff_policy, use_trimul_tiles, chained)`` for streamed confidence on GPU or CPU.

    Mirrors ``src/runtime/resfold.py:260-285`` so ``8k``/``12k``/``16k`` confidence never holds whole
    operand ``b [128, N, N]`` or dense ``PairLogits [N, N, H]`` on GPU:
    - On ``triton`` / ``cute``: ``trimul_tiles=True``, ``chained=False``, ``trimul_band_rows=None``,
      ``stream_pair_logits=True``, ``trimul_tile_a_budget_gib=12.0``.
    - On ``torch`` (CPU reference): ``trimul_tiles=False``, ``chained=False``, ``stream_pair_logits=True``.
    """
    eff_dtype = base_policy.dtype if dtype is None else dtype
    eff_band_rows = base_policy.band_rows if band_rows is None else int(band_rows)
    use_tiles = base_policy.backend in ("triton", "cute")
    if use_tiles:
        eff_policy = dataclasses.replace(
            base_policy,
            dtype=eff_dtype,
            band_rows=eff_band_rows,
            trimul_band_rows=None,
            stream_pair_logits=True,
            trimul_tile_a_budget_gib=STREAM_CONFIDENCE_TILE_A_BUDGET_GIB,
        )
        return eff_policy, True, False
    eff_policy = dataclasses.replace(
        base_policy,
        dtype=eff_dtype,
        band_rows=eff_band_rows,
        stream_pair_logits=True,
    )
    return eff_policy, False, False


@torch.no_grad()
def af3_confidence_head_orbit(
    p: AF3ParamScope,
    dense_atom_positions: torch.Tensor,
    embeddings: Mapping[str, Any],
    seq_mask: torch.Tensor,
    token_atoms_to_pseudo_beta: af3_features.GatherInfo,
    asym_id: torch.Tensor,
    *,
    dtype: torch.dtype = torch.float32,
    num_layers: int | None = None,
    return_intermediates: bool = False,
    ops: af3_trunk.TrunkOps = af3_trunk.REFERENCE_TRUNK_OPS,
    host_grid: HostGrid | None = None,
    slabs: HostSlabs | None = None,
    stream_policy: FastPolicy | None = None,
    stream_threshold: int = STREAM_CONFIDENCE_TOKEN_THRESHOLD,
    force_streamed: bool = False,
    telemetry: dict[str, Any] | None = None,
) -> dict[str, torch.Tensor]:
    """AF3 ``confidence_head`` reading ``OrbitPair`` via ``OrbitBandReader`` with automatic ``N >= 6,000`` streaming."""
    if p.scope != af3_heads.CONFIDENCE_HEAD_SCOPE or p.layer is not None:
        raise ValueError(f"the confidence head runs under {af3_heads.CONFIDENCE_HEAD_SCOPE!r}, got {p.scope!r}")
    orbit_pair = embeddings["pair"]
    assert isinstance(orbit_pair, OrbitPair)
    if return_intermediates:
        raise ValueError("af3_confidence_head_orbit does not return dense pair intermediates")

    seq_mask_cast = seq_mask.to(dtype)
    pair_mask = (seq_mask_cast[:, None] * seq_mask_cast[None, :]).to(dtype)
    single_act = embeddings["single"].to(dtype)
    target_feat = embeddings["target_feat"].to(dtype)
    device = single_act.device
    reader = OrbitBandReader(orbit_pair)
    n, channels = reader.n, reader.channels
    band_rows = ops.band_rows or min(64, n)
    embed = af3_heads._feature_rows(p, dense_atom_positions, token_atoms_to_pseudo_beta, pair_mask, target_feat, dtype)

    use_streamed = bool(force_streamed or ops.offload_whole_trunk or (n >= int(stream_threshold)))
    if telemetry is not None:
        telemetry["confidence_streamed"] = use_streamed

    if not use_streamed:
        if telemetry is not None:
            telemetry["confidence_trimul_tiles"] = False
            telemetry["confidence_stream_pair_logits"] = False
        pair_act = torch.empty((n, n, channels), dtype=dtype, device=device)
        for start, stop, band in reader.read_row_bands(band_rows, device=device, dtype=dtype):
            torch.add(band, embed(slice(start, stop)), out=pair_act[start:stop])
            del band
        pair_act, single_act = ops.pairformer_stack(
            p.params, pair_act, single_act, pair_mask, seq_mask,
            scope=af3_heads.CONFIDENCE_PAIRFORMER_SCOPE, num_layers=num_layers,
        )
        row_outputs = af3_heads._row_outputs_to_host(p, pair_act, seq_mask, asym_id, band_rows)
        pde, average_pde = af3_heads._pde_by_rows(p, pair_act, pair_mask, band_rows)
        del pair_act
        return {**af3_heads._single_outputs(p, single_act), "full_pde": af3_heads._to_host(pde), "average_pde": average_pde, **row_outputs}

    # Streamed HostGrid + HostSlabs confidence (zero dense [N, N, 128] or operand b / PairLogits on GPU).
    base_pol = stream_policy
    if base_pol is None:
        kw = getattr(ops.pairformer_stack, "keywords", None) or {}
        base_pol = kw.get("policy") or FastPolicy(backend="torch", dtype=dtype, band_rows=band_rows)
    eff_policy, use_tiles, chained = _streamed_confidence_config(base_pol, dtype=dtype, band_rows=band_rows)
    if slabs is not None:
        chained = False
        if eff_policy.backend in ("triton", "cute"):
            eff_policy = dataclasses.replace(
                eff_policy,
                trimul_band_rows=None,
                stream_pair_logits=True,
                trimul_tile_a_budget_gib=STREAM_CONFIDENCE_TILE_A_BUDGET_GIB,
            )

    pin = device.type == "cuda"
    own_grid = host_grid is None
    if own_grid:
        host_grid = HostGrid(n, channels, dtype, pin=pin)
    own_slabs = slabs is None and use_tiles
    if own_slabs:
        slabs = HostSlabs(n, channels, dtype, pin=pin)
    if telemetry is not None:
        telemetry["confidence_trimul_tiles"] = bool(slabs is not None)
        telemetry["confidence_stream_pair_logits"] = bool(eff_policy.stream_pair_logits)
    try:
        depth = ops.copy.depth("confidence")
        confidence = PairStream(host_grid, device, band_rows, prefetch_depth=depth, slabs=slabs)
        for (start, stop, band), (_, _, pair_rows) in lockstep(
            reader.read_row_bands(band_rows, device=device, dtype=dtype),
            confidence.write(),
        ):
            torch.add(band, embed(slice(start, stop)), out=pair_rows)
            del band
        del pair_rows
        confidence, single_act = af3_stream_trunk.stream_pairformer_stack(
            p.params, confidence, single_act, pair_mask, seq_mask,
            scope=af3_heads.CONFIDENCE_PAIRFORMER_SCOPE, num_layers=num_layers,
            policy=eff_policy, chained=chained,
        )
        row_outputs = af3_heads._row_outputs_to_host(p, confidence, seq_mask, asym_id, band_rows)
        del confidence
        pde, average_pde = af3_heads._pde_by_rows(p, host_grid, pair_mask, band_rows, depth)
    finally:
        if own_slabs and slabs is not None:
            slabs.close()
        if own_grid and host_grid is not None:
            host_grid.close()
    return {**af3_heads._single_outputs(p, single_act), "full_pde": af3_heads._to_host(pde), "average_pde": average_pde, **row_outputs}


# ------------------------------------------------------------------ Non-Invasive Runtime Context Manager


@contextlib.contextmanager
def patch_gate105_whole_trunk_runtime(
    model_name: str,
    *,
    layout: gate104.OrbitLayout,
    l_orb_dtype: torch.dtype,
    use_cyclic_relsym: bool = False,
    policy: FastPolicy | None = None,
    bmm_dtype: torch.dtype | None = None,
    channel_chunk: int = gate103.FAST_TRIMUL_CHANNEL_CHUNK,
    opm_mode: str = "auto",
    spread_threshold: float = OPM_REL_NORM_SPREAD_THRESHOLD,
    trimul_engine: str = "fft",
    msa_engine: str = "dft",
    pure_cs: bool = False,
    l_orb_backend: str | None = None,
    stream_confidence_threshold: int = STREAM_CONFIDENCE_TOKEN_THRESHOLD,
    force_streamed_confidence: bool = False,
    num_pairformer_layers: int | None = None,
    l_orb_offload: str = gate104.DEFAULT_L_ORB_OFFLOAD,
    l_orb_offload_max_gib: float = gate104.DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    l_orb_prefetch_depth: int = gate104.DEFAULT_L_ORB_PREFETCH_DEPTH,
    profile_l_orb_offload: bool = False,
):
    """Non-invasive ``_patched_attrs`` context wiring Gate 105 Whole-Trunk ``OrbitPair`` + Gate 104 Stage 1B."""
    eff_offload_mode, eff_offload_max_gib, eff_l_orb_prefetch = gate104.validate_l_orb_offload_policy(
        l_orb_offload, l_orb_offload_max_gib, l_orb_prefetch_depth,
    )
    eff_trimul_engine, eff_msa_engine, eff_opm_mode, eff_pure_cs = resolve_pure_cs_engines(
        trimul_engine, msa_engine, opm_mode, pure_cs=pure_cs,
    )
    cyc_layout = _ensure_cyclic_layout(layout)
    state: dict[str, Any] = {
        "passes_factored": 0,
        "embed_recycle_s": 0.0,
        "templates_s": 0.0,
        "msa_stack_s": 0.0,
        "pairformer_s": 0.0,
        "diffusion_static_s": 0.0,
        "diffusion_token_attn_s": 0.0,
        "diffusion_static_calls": 0,
        "diffusion_token_attn_calls": 0,
        "distogram_calls": 0,
        "confidence_streamed": False,
        "confidence_trimul_tiles": False,
        "confidence_stream_pair_logits": False,
        "template_factored": None,
        "template_copy_asymmetric": False,
        "msa_attn_banded_fallbacks": 0,
        "msa_attn_spatial_calls": 0,
        "opm_exact_fallbacks": 0,
        "max_opm_rel_norm_spread": 0.0,
        "opm_mode": eff_opm_mode,
        "trimul_engine": eff_trimul_engine,
        "msa_engine": eff_msa_engine,
        "pure_cs": eff_pure_cs,
        "l_orb_dtype": _dtype_label(l_orb_dtype),
        "l_orb_offload_mode": eff_offload_mode,
        "l_orb_offload_max_gib": eff_offload_max_gib,
        "l_orb_prefetch_depth": eff_l_orb_prefetch,
        "l_orb_offloaded": False,
        "l_orb_gib": None,
        "l_orb_host_gib": 0.0,
        "l_orb_gpu_buf_gib": 0.0,
        "l_orb_load_wait_ms": None,
        "l_orb_overlap_telemetry": None,
        "k_orb": int(layout.k_orb),
        "m_copies": int(cyc_layout.m),
        "group_type": layout.group_type,
    }

    orig_project = gate104.project_pair_to_orbit_layout
    orig_flash = gate104.offset_l_orb_flash_attention

    def w_project(pair, target_layout, device, *, dtype=torch.float32, band_rows=64, prefetch_depth=DEFAULT_PREFETCH_DEPTH):
        return project_pair_to_orbit_layout_g105(
            pair, target_layout, device, dtype=dtype, band_rows=band_rows,
            prefetch_depth=prefetch_depth, orig_fn=orig_project,
        )

    def w_flash(*args, backend="triton", **kwargs):
        eff_b = backend
        if l_orb_backend is not None and backend in ("cute", "triton"):
            eff_b = l_orb_backend
        return orig_flash(*args, backend=eff_b, **kwargs)

    patches: list[tuple[Any, str, Any]] = [
        (gate104, "project_pair_to_orbit_layout", w_project),
        (gate104, "offset_l_orb_flash_attention", w_flash),
    ]

    if model_name == "af3":
        orig_pair_to_host = af3_dm.pair_to_host_grid
        orig_offload_pair = af3_dm.offload_pair_to_host
        orig_pair_tokens = af3_dm.pair_tokens
        orig_restore = af3_model_mod.restore_pair
        orig_close = af3_model_mod.close_pair
        orig_distogram = af3_heads.distogram_head
        orig_conf_head = af3_heads.confidence_head
        orig_conf_heads_method = AF3Model.confidence_heads

        def w_af3_recycle(
            p, batch, target_feat, permutations, *,
            pair_channel=128, seq_channel=384, num_msa=1024,
            max_relative_idx=32, max_relative_chain=2, on_pass=None, ops=af3_trunk.REFERENCE_TRUNK_OPS,
        ):
            eff_pol = policy
            if eff_pol is None:
                kw = getattr(ops.pairformer_stack, "keywords", None) or {}
                eff_pol = kw.get("policy") or FastPolicy(
                    backend="torch", dtype=target_feat.dtype, band_rows=ops.band_rows or 64,
                )
            return af3_recycle_trunk_orbit(
                p, batch, target_feat, permutations,
                layout=cyc_layout,
                policy=eff_pol,
                pair_channel=pair_channel,
                seq_channel=seq_channel,
                num_msa=num_msa,
                max_relative_idx=max_relative_idx,
                max_relative_chain=max_relative_chain,
                on_pass=on_pass,
                ops=ops,
                use_cyclic_relsym=use_cyclic_relsym,
                bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk,
                opm_mode=eff_opm_mode,
                spread_threshold=spread_threshold,
                trimul_engine=eff_trimul_engine,
                msa_engine=eff_msa_engine,
                num_pairformer_layers=num_pairformer_layers,
                telemetry=state,
            )

        def w_pair_to_host(embeddings, *, layout="rows"):
            if isinstance(embeddings.get("pair"), OrbitPair):
                return None
            return orig_pair_to_host(embeddings, layout=layout)

        def w_offload_pair(embeddings):
            if isinstance(embeddings.get("pair"), OrbitPair):
                return None
            return orig_offload_pair(embeddings)

        def w_pair_tokens(pair):
            if isinstance(pair, OrbitPair):
                return pair.n
            return orig_pair_tokens(pair)

        def w_restore(embeddings, device):
            if isinstance(embeddings.get("pair"), OrbitPair):
                return None
            return orig_restore(embeddings, device)

        def w_close(embeddings):
            if isinstance(embeddings.get("pair"), OrbitPair):
                embeddings["pair"].close()
                return None
            return orig_close(embeddings)

        def w_af3_distogram(p, pair_act, seq_mask, *, return_distogram=False, band_rows=None, prefetch_depth=DEFAULT_PREFETCH_DEPTH):
            if isinstance(pair_act, OrbitPair):
                state["distogram_calls"] += 1
                return af3_distogram_orbit(p, pair_act, seq_mask, return_distogram=return_distogram)
            return orig_distogram(
                p, pair_act, seq_mask, return_distogram=return_distogram,
                band_rows=band_rows, prefetch_depth=prefetch_depth,
            )

        def w_af3_conf_head(
            p, dense_atom_positions, embeddings, seq_mask, token_atoms_to_pseudo_beta, asym_id, *,
            dtype=torch.float32, num_layers=None, return_intermediates=False,
            ops=af3_trunk.REFERENCE_TRUNK_OPS, host_grid=None, slabs=None,
        ):
            if isinstance(embeddings.get("pair"), OrbitPair):
                return af3_confidence_head_orbit(
                    p, dense_atom_positions, embeddings, seq_mask, token_atoms_to_pseudo_beta, asym_id,
                    dtype=dtype, num_layers=num_layers, return_intermediates=return_intermediates,
                    ops=ops, host_grid=host_grid, slabs=slabs,
                    stream_policy=policy,
                    stream_threshold=stream_confidence_threshold,
                    force_streamed=force_streamed_confidence,
                    telemetry=state,
                )
            return orig_conf_head(
                p, dense_atom_positions, embeddings, seq_mask, token_atoms_to_pseudo_beta, asym_id,
                dtype=dtype, num_layers=num_layers, return_intermediates=return_intermediates,
                ops=ops, host_grid=host_grid, slabs=slabs,
            )

        def w_af3_conf_heads(self_model, batch, embeddings, atom_positions):
            pair = embeddings.get("pair")
            if isinstance(pair, OrbitPair):
                need_stream = bool(
                    force_streamed_confidence
                    or self_model.trunk_ops.offload_whole_trunk
                    or (pair.n >= int(stream_confidence_threshold))
                )
                if need_stream:
                    base_pol = policy or getattr(self_model, "fast_policy", None)
                    if base_pol is None:
                        kw = getattr(self_model.trunk_ops.pairformer_stack, "keywords", None) or {}
                        base_pol = kw.get("policy") or FastPolicy(
                            backend="torch", dtype=self_model.policy.trunk_dtype,
                            band_rows=self_model.trunk_ops.band_rows or min(64, pair.n),
                        )
                    eff_pol, use_tiles, _ = _streamed_confidence_config(
                        base_pol, dtype=self_model.policy.trunk_dtype,
                        band_rows=self_model.trunk_ops.band_rows or base_pol.band_rows,
                    )
                    pin = embeddings["single"].device.type == "cuda"
                    grid = HostGrid(pair.n, pair.channels, eff_pol.dtype, pin=pin)
                    slabs = (
                        HostSlabs(pair.n, pair.channels, eff_pol.dtype, pin=pin)
                        if (use_tiles or self_model.trunk_ops.trimul_tiles)
                        else None
                    )
                    kw = {"host_grid": grid, **({} if slabs is None else {"slabs": slabs})}
                    try:
                        return af3_model_mod.stack_samples(
                            [self_model.confidence_head(batch, embeddings, pos, **kw) for pos in atom_positions]
                        )
                    finally:
                        if slabs is not None:
                            slabs.close()
                        grid.close()
            return orig_conf_heads_method(self_model, batch, embeddings, atom_positions)

        patches.extend([
            (af3_model_mod, "recycle_trunk", w_af3_recycle),
            (af3_dm, "pair_to_host_grid", w_pair_to_host),
            (af3_dm, "offload_pair_to_host", w_offload_pair),
            (af3_dm, "pair_tokens", w_pair_tokens),
            (af3_model_mod, "restore_pair", w_restore),
            (af3_model_mod, "close_pair", w_close),
            (af3_heads, "distogram_head", w_af3_distogram),
            (af3_heads, "confidence_head", w_af3_conf_head),
            (AF3Model, "confidence_heads", w_af3_conf_heads),
        ])
    elif model_name == "boltz2":
        orig_b2_to_host = boltz2_model.to_host_grid
        orig_b2_offload = boltz2_model.offload_pair_to_host
        orig_b2_restore = boltz2_model.restore_pair
        orig_b2_distogram = boltz2_model._distogram
        orig_bands_grid_of = boltz2_bands.grid_of
        orig_bands_size = boltz2_bands.size
        orig_bands_channels = boltz2_bands.channels
        orig_bands_rows = boltz2_bands.rows
        orig_bands_rc = boltz2_bands.rows_and_columns
        active_b2_policy: list[FastPolicy] = []

        def w_b2_pair_whole(self_init, band_rows):
            del self_init, band_rows
            return _ORBIT_Z_INIT_SENTINEL

        def w_b2_trunk(
            params, feats, s_inputs, s_init, z_init, msa_indices, *,
            policy=boltz2_trunk.PARITY_POLICY, config=Boltz2Config(),
        ):
            del s_init, z_init
            active_b2_policy.clear()
            active_b2_policy.append(policy)
            return boltz2_trunk_orbit(
                params, feats, s_inputs, msa_indices,
                layout=cyc_layout, policy=policy, config=config,
                use_cyclic_relsym=use_cyclic_relsym, bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk, opm_mode=eff_opm_mode,
                spread_threshold=spread_threshold, trimul_engine=eff_trimul_engine,
                msa_engine=eff_msa_engine, telemetry=state,
            )

        def w_b2_trunk_host(
            params, feats, s_inputs, init, msa_indices, *,
            policy=boltz2_trunk.PARITY_POLICY, config=Boltz2Config(), **_kwargs,
        ):
            del init, _kwargs
            active_b2_policy.clear()
            active_b2_policy.append(policy)
            return boltz2_trunk_orbit(
                params, feats, s_inputs, msa_indices,
                layout=cyc_layout, policy=policy, config=config,
                use_cyclic_relsym=use_cyclic_relsym, bmm_dtype=bmm_dtype,
                channel_chunk=channel_chunk, opm_mode=eff_opm_mode,
                spread_threshold=spread_threshold, trimul_engine=eff_trimul_engine,
                msa_engine=eff_msa_engine, telemetry=state,
            )

        def w_b2_to_host(pair, **kwargs):
            if isinstance(pair, OrbitPair):
                return pair
            return orig_b2_to_host(pair, **kwargs)

        def w_b2_offload(store):
            if isinstance(store.get("pair"), OrbitPair):
                return None
            return orig_b2_offload(store)

        def w_b2_restore(store, device):
            if isinstance(store.get("pair"), OrbitPair):
                return None
            return orig_b2_restore(store, device)

        def w_b2_distogram(params, pair, band_rows, device, *, host=False):
            if isinstance(pair, OrbitPair):
                state["distogram_calls"] += 1
                return boltz2_distogram_orbit(params, pair, device)
            return orig_b2_distogram(params, pair, band_rows, device, host=host)

        def w_bands_grid_of(pair):
            if isinstance(pair, (OrbitPair, OrbitBandReader)):
                return pair
            return orig_bands_grid_of(pair)

        def w_bands_size(pair):
            if isinstance(pair, (OrbitPair, OrbitBandReader)):
                return int(pair.n)
            return orig_bands_size(pair)

        def w_bands_channels(pair):
            if isinstance(pair, (OrbitPair, OrbitBandReader)):
                return int(pair.channels)
            return orig_bands_channels(pair)

        def w_bands_rows(pair, band_rows, device):
            if isinstance(pair, OrbitPair):
                yield from OrbitBandReader(pair).read_row_bands(band_rows, device=device)
                return
            if isinstance(pair, OrbitBandReader):
                yield from pair.read_row_bands(band_rows, device=device)
                return
            yield from orig_bands_rows(pair, band_rows, device)

        def w_bands_rc(pair, band_rows, device):
            if isinstance(pair, OrbitPair):
                yield from OrbitBandReader(pair).read_row_and_col_bands(band_rows, device=device)
                return
            if isinstance(pair, OrbitBandReader):
                yield from pair.read_row_and_col_bands(band_rows, device=device)
                return
            yield from orig_bands_rc(pair, band_rows, device)

        def w_b2_confidence(
            params, s_inputs, s, z, x_pred, feats, pred_distogram_logits, pairformer, probe=None, *,
            contact=None, band_rows=None, prefetch_depth=DEFAULT_PREFETCH_DEPTH, trimul_tiles=False,
        ):
            n_tok = w_bands_size(z)
            eff_pf = pairformer
            eff_trimul_tiles = bool(trimul_tiles)
            eff_stream_logits = False
            need_stream = bool(force_streamed_confidence or (n_tok >= int(stream_confidence_threshold)))
            if need_stream:
                base_pol = policy or (active_b2_policy[0] if active_b2_policy else boltz2_trunk.PARITY_POLICY)
                eff_pol, use_tiles, chained = _streamed_confidence_config(
                    base_pol,
                    dtype=getattr(pairformer, "dtype", base_pol.dtype),
                    band_rows=band_rows or base_pol.band_rows,
                )
                eff_trimul_tiles = bool(trimul_tiles or use_tiles)
                if eff_trimul_tiles and eff_pol.backend in ("triton", "cute"):
                    chained = False
                    eff_pol = dataclasses.replace(
                        eff_pol,
                        trimul_band_rows=None,
                        stream_pair_logits=True,
                        trimul_tile_a_budget_gib=STREAM_CONFIDENCE_TILE_A_BUDGET_GIB,
                    )
                eff_stream_logits = bool(eff_pol.stream_pair_logits)
                # Detect confidence block count from weights so both tiny and full Boltz-2 configs work cleanly.
                conf_scope = f"{boltz2_heads.CONFIDENCE}.pairformer_stack"
                n_conf_blocks = 0
                while True:
                    try:
                        params.scope(f"{conf_scope}.layers.{n_conf_blocks}.tri_mul_out").get("norm_in.weight")
                    except KeyError:
                        break
                    n_conf_blocks += 1
                if n_conf_blocks == 0:
                    n_conf_blocks = 8
                eff_pf = boltz2_heads.confidence_pairformer(
                    params, num_blocks=n_conf_blocks, policy=eff_pol, streamed=True, chained=chained,
                )
            state["confidence_streamed"] = bool(getattr(eff_pf, "streamed", False))
            state["confidence_trimul_tiles"] = bool(
                state["confidence_streamed"] and eff_trimul_tiles and getattr(eff_pf, "backend", "torch") in ("triton", "cute")
            )
            state["confidence_stream_pair_logits"] = bool(state["confidence_streamed"] and eff_stream_logits)
            return gate104._boltz2_confidence_no_host_logits(
                params, s_inputs, s, z, x_pred, feats, pred_distogram_logits, eff_pf, probe=probe,
                contact=contact, band_rows=band_rows, prefetch_depth=prefetch_depth, trimul_tiles=eff_trimul_tiles,
            )

        patches.extend([
            (boltz2_embedders.PairInit, "whole", w_b2_pair_whole),
            (boltz2_trunk, "trunk", w_b2_trunk),
            (boltz2_trunk, "trunk_in_host_memory", w_b2_trunk_host),
            (boltz2_model, "to_host_grid", w_b2_to_host),
            (boltz2_model, "offload_pair_to_host", w_b2_offload),
            (boltz2_model, "restore_pair", w_b2_restore),
            (boltz2_model, "_distogram", w_b2_distogram),
            (boltz2_bands, "grid_of", w_bands_grid_of),
            (boltz2_bands, "size", w_bands_size),
            (boltz2_bands, "channels", w_bands_channels),
            (boltz2_bands, "rows", w_bands_rows),
            (boltz2_bands, "rows_and_columns", w_bands_rc),
            (boltz2_heads, "confidence", w_b2_confidence),
        ])
    else:
        raise ValueError(f"unsupported model {model_name!r}; expected 'af3' or 'boltz2'")

    # Compose Gate 104 Stage 1B factored diffusion (patch_pairformer=False because Gate 105 owns the whole trunk!).
    s1_ctx = gate104.patch_gate104_stage1_runtime(
        model_name,
        layout=layout,
        l_orb_dtype=l_orb_dtype,
        use_cyclic_relsym=use_cyclic_relsym,
        patch_pairformer=False,
        l_orb_offload=eff_offload_mode,
        l_orb_offload_max_gib=eff_offload_max_gib,
        l_orb_prefetch_depth=eff_l_orb_prefetch,
        profile_l_orb_offload=profile_l_orb_offload,
    )
    # Apply Gate 105 patches INSIDE Gate 104 so w_b2_confidence overrides Gate 104's confidence wrapper cleanly.
    # Copy s1_state AFTER s1_ctx.__exit__ completes so profile_l_orb_offload telemetry is already finalized.
    s1_state_ref: Mapping[str, Any] | None = None
    try:
        with s1_ctx as s1_state, _patched_attrs(patches):
            s1_state_ref = s1_state
            yield state
    finally:
        if isinstance(s1_state_ref, Mapping):
            state["diffusion_static_s"] = float(s1_state_ref.get("diffusion_static_s", 0.0))
            state["diffusion_token_attn_s"] = float(s1_state_ref.get("diffusion_token_attn_s", 0.0))
            state["diffusion_static_calls"] = int(s1_state_ref.get("diffusion_static_calls", 0))
            state["diffusion_token_attn_calls"] = int(s1_state_ref.get("diffusion_token_attn_calls", 0))
            state["l_orb_offloaded"] = bool(s1_state_ref.get("l_orb_offloaded", False))
            state["l_orb_gib"] = s1_state_ref.get("l_orb_gib")
            state["l_orb_host_gib"] = float(s1_state_ref.get("l_orb_host_gib", 0.0))
            state["l_orb_gpu_buf_gib"] = float(s1_state_ref.get("l_orb_gpu_buf_gib", 0.0))
            state["l_orb_load_wait_ms"] = s1_state_ref.get("l_orb_load_wait_ms")
            state["l_orb_overlap_telemetry"] = s1_state_ref.get("l_orb_overlap_telemetry")


# ------------------------------------------------------------------ Stage: check (L1 Exactness Self-Checks)


def _error_metrics(got: torch.Tensor, ref: torch.Tensor) -> dict[str, float]:
    diff = got.float() - ref.float()
    max_abs = float(diff.abs().max().item())
    ref_norm = max(1e-12, float(torch.linalg.vector_norm(ref.float()).item()))
    rel_rmse = float(torch.linalg.vector_norm(diff).item()) / ref_norm
    return {"max_abs": round(max_abs, 8), "rel_rmse": round(rel_rmse, 8)}


def _make_random_msa_weights(cm: int, cz: int, h: int, c_head: int, c_opm: int, device: torch.device, seed: int):
    g = torch.Generator(device="cpu").manual_seed(seed)

    def _r(*shape: int, scale: float = 0.25) -> torch.Tensor:
        return (torch.randn(shape, generator=g, dtype=torch.float32) * scale).to(device)

    w_attn = MSAAttentionWeights(
        norm_scale=torch.ones(cm, device=device),
        norm_offset=torch.zeros(cm, device=device),
        pair_logits=attention_ops.PairLogitsWeights(
            norm_scale=torch.ones(cz, device=device),
            norm_offset=torch.zeros(cz, device=device),
            projection=_r(cz, h),
        ),
        v=_r(cm, h, c_head),
        gate=_r(cm, h * c_head),
        output=_r(h * c_head, cm),
    )
    w_opm = OuterProductMeanWeights(
        norm_scale=torch.ones(cm, device=device),
        norm_offset=torch.zeros(cm, device=device),
        left=_r(cm, c_opm),
        right=_r(cm, c_opm),
        output=_r(c_opm, c_opm, cz),
        output_bias=_r(cz, scale=0.1),
    )
    return w_attn, w_opm


def run_stage_check(*, device_str: str = "cpu", backend: str | None = None) -> dict[str, Any]:
    """Run Gate 105 L1 exactness checks for MSA Attention DFT, OPM DFT, and OrbitBandReader."""
    dev = torch.device(device_str if (device_str == "cpu" or torch.cuda.is_available()) else "cpu")
    eff_backend = "torch" if dev.type == "cpu" else str(backend or "cute")
    policy = FastPolicy(backend=eff_backend, dtype=torch.float32, band_rows=8)
    metrics: dict[str, Any] = {}

    with full_float32_matmul():
        for m_copies in (2, 5, 6):
            unit_len = 7
            n_val = m_copies * unit_len
            n_pad = n_val + 2
            asym = torch.repeat_interleave(torch.arange(m_copies, dtype=torch.long), unit_len)
            ent = torch.zeros(n_val, dtype=torch.long)
            sym = asym + 1
            layout = gate104.build_orbit_layout(
                asym, ent, sym, torch.arange(n_val), n_pad, device=dev, use_cyclic_relsym=True,
            )
            assert layout is not None

            w_attn, w_opm = _make_random_msa_weights(cm=16, cz=16, h=4, c_head=8, c_opm=8, device=dev, seed=1050 + m_copies)
            g = torch.Generator(device="cpu").manual_seed(2050 + m_copies)
            s_rows = 12
            msa_act = (torch.randn((s_rows, n_pad, 16), generator=g) * 0.4).to(dev)
            msa_act[:, n_val:] = 0.0
            # Asymmetric full-N msa_act with copy-constant pair mask counts across copies
            msa_mask = torch.zeros((s_rows, n_pad), device=dev, dtype=torch.float32)
            for u in range(m_copies):
                for i in range(unit_len):
                    row_sel = (torch.arange(6) + i) % s_rows
                    msa_mask[row_sel, u * unit_len + i] = 1.0

            z_orb = (torch.randn((m_copies, unit_len, unit_len, 16), generator=g) * 0.3).to(dev)
            z_dense = torch.zeros((n_pad, n_pad, 16), device=dev, dtype=torch.float32)
            gate104.expand_orbit_layout_to_pair(z_orb, z_dense, layout)
            seq_m = torch.zeros(n_pad, device=dev, dtype=torch.float32)
            seq_m[:n_val] = 1.0
            pair_mask = seq_m[:, None] * seq_m[None, :]

            # Check MSA Attention (AF3 max_additive and Boltz-2 pair_additive)
            for tag, conv in (("af3", af3_fast_trunk.AF3_TRUNK_CONVENTIONS), ("boltz2", boltz2_trunk.BOLTZ2_TRUNK_CONVENTIONS)):
                ref_a = trunk_gpu.msa_attention(w_attn, msa_act, msa_mask, z_dense, pair_mask, policy, conv)
                got_a = orbit_msa_attention_dft(w_attn, msa_act, msa_mask, z_orb, layout, policy=policy, conventions=conv)
                err_a = _error_metrics(got_a[:, :n_val], ref_a[:, :n_val])
                assert err_a["max_abs"] < 1e-4, f"{tag} M={m_copies} msa_attn_dft mismatch: {err_a}"
                metrics[f"{tag}_msa_attn_M{m_copies}"] = err_a

                # Check OPM DFT
                ref_z = z_dense.clone()
                trunk_gpu.outer_product_mean(w_opm, msa_act, msa_mask, ref_z, policy, conv)
                ref_z_orb = gate104.project_pair_to_orbit_layout(ref_z, layout, dev, dtype=torch.float32)
                got_z_orb = z_orb.clone()
                orbit_outer_product_mean_dft(
                    w_opm, msa_act, msa_mask, got_z_orb, layout,
                    policy=policy, conventions=conv, opm_mode="dft_pooled",
                )
                err_o = _error_metrics(got_z_orb, ref_z_orb)
                assert err_o["max_abs"] < 1e-4, f"{tag} M={m_copies} opm_dft mismatch: {err_o}"
                metrics[f"{tag}_opm_dft_M{m_copies}"] = err_o

            # Check OrbitBandReader exact match against dense
            reader = OrbitBandReader(OrbitPair(z_orb, layout))
            for start, stop, rb, cb in reader.read_row_and_col_bands(5, device=dev, dtype=torch.float32):
                assert torch.equal(rb, z_dense[start:stop])
                assert torch.equal(cb, z_dense[:, start:stop])

    res = {"status": "PASS", "device": str(dev), "backend": eff_backend, "l1_exactness": metrics}
    print(json.dumps(res, indent=2), flush=True)
    return res


# ------------------------------------------------------------------ Stage: worker_l4 / bench_l4 (E2E Subprocess)


def _run_gate105_fold_forward(
    model_name: str,
    arm_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    ns: argparse.Namespace,
    *,
    tokens_actual: int,
    recycles: int,
    steps: int,
    samples: int,
    tracker: e2e_driver._PhaseTracker,
    af3_l_orb_dtype: torch.dtype,
    atom_layout: str = "padded",
) -> dict[str, Any]:
    """Run one Gate 105 E2E arm with paired RNG draws and ``_PhaseTracker`` hooks."""
    if arm_name in BASELINE_ARMS or arm_name in STAGE1_ARMS:
        return gate104._run_gate104_fold_forward(
            model_name, arm_name, params, config, batch, ns,
            tokens_actual=tokens_actual, recycles=recycles, steps=steps, samples=samples,
            tracker=tracker, af3_l_orb_dtype=af3_l_orb_dtype,
        )
    if arm_name in STAGE2_ARMS:
        if model_name == "af3":
            policy = FastPolicy(
                backend=ns.backend,
                dtype=torch.bfloat16,
                band_rows=int(ns.band_rows),
                trimul_band_rows=int(ns.trimul_band),
            )
            af3_model = AF3Model(
                params, config, AF3PrecisionPolicy("official"),
                fast_policy=policy, offload_whole_trunk=False, atom_layout=atom_layout,
            )
            gen = torch.Generator(device="cpu").manual_seed(int(ns.seed))
            sampling: dict[str, Any] = {
                "num_steps": steps,
                "num_samples": samples,
                "attention_backend": ns.backend,
                "token_bias_projection": "triton",
                "band_rows": int(ns.band_rows),
                "offload_whole": True,
                "cache_dtype": af3_l_orb_dtype,
                "generator": gen,
            }
            return af3_model._forward(
                batch, num_recycles=recycles, generator=gen, sampling=sampling, on_phase=tracker.mark,
            )
        # Boltz-2 Stage 2 Whole-Trunk: 100% GPU-resident OrbitPair trunk (zero trunk HostGrid offload!).
        # Confidence automatically streams via OrbitBandReader + HostGrid + HostSlabs when N >= stream_confidence_threshold.
        precision = boltz2_model.Boltz2Precision(
            "native", ns.backend, band_rows=int(ns.band_rows), trimul_band_rows=int(ns.trimul_band),
        )
        draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(ns.seed) + 1))
        return boltz2_model.fold(
            params,
            batch,
            recycling_steps=recycles,
            sampling_steps=steps,
            samples=samples,
            draws=draws,
            mode="store",
            precision=precision,
            config=config,
            offload=Offload(),
            phase_hook=tracker.mark,
        )
    raise ValueError(f"unsupported Gate 105 arm {arm_name!r}; expected one of {VALID_ARMS}")


def _resume_matches_g105(
    status_path: Path,
    record_path: Path,
    *,
    arm_name: str,
    seed: int,
    samples: int,
    steps: int,
    recycles: int,
    bmm_dtype_label: str | None,
    l_orb_dtype_label: str | None,
    opm_mode: str,
    trimul_engine: str = "fft",
    msa_engine: str = "dft",
    pure_cs: bool = False,
    atom_layout: str = "padded",
    l_orb_backend: str = "cute",
    backend: str | None = None,
    l_orb_offload: str = gate104.DEFAULT_L_ORB_OFFLOAD,
    l_orb_offload_max_gib: float = gate104.DEFAULT_L_ORB_OFFLOAD_MAX_GIB,
    l_orb_prefetch_depth: int = gate104.DEFAULT_L_ORB_PREFETCH_DEPTH,
) -> bool:
    if not (status_path.is_file() and record_path.is_file()):
        return False
    st = json.loads(status_path.read_text(encoding="utf-8"))
    rec = json.loads(record_path.read_text(encoding="utf-8"))
    return (
        st.get("status") == "fit"
        and st.get("arm") == arm_name
        and rec.get("status") == "fit"
        and rec.get("gate105_arm") == arm_name
        and rec.get("seed") == int(seed)
        and rec.get("samples") == int(samples)
        and rec.get("steps") == int(steps)
        and rec.get("recycles") == int(recycles)
        and rec.get("bmm_dtype") == bmm_dtype_label
        and rec.get("l_orb_dtype") == l_orb_dtype_label
        and rec.get("opm_mode") == opm_mode
        and rec.get("trimul_engine", "fft") == str(trimul_engine)
        and rec.get("msa_engine", "dft") == str(msa_engine)
        and bool(rec.get("pure_cs", False)) == bool(pure_cs)
        and rec.get("atom_layout") == str(atom_layout)
        and rec.get("l_orb_backend") == str(l_orb_backend)
        and (backend is None or rec.get("backend") == str(backend))
        and rec.get("l_orb_offload_mode", gate104.DEFAULT_L_ORB_OFFLOAD) == str(l_orb_offload)
        and float(rec.get("l_orb_offload_max_gib", gate104.DEFAULT_L_ORB_OFFLOAD_MAX_GIB)) == float(l_orb_offload_max_gib)
        and int(rec.get("l_orb_prefetch_depth", gate104.DEFAULT_L_ORB_PREFETCH_DEPTH)) == int(l_orb_prefetch_depth)
        and bool((rec.get("structures") or {}).get("structure_root"))
    )


def _run_worker_l4(args: argparse.Namespace) -> int:
    model_name = args.worker_model
    arm_name = args.worker_arm
    if arm_name not in VALID_ARMS:
        raise ValueError(f"unknown Gate 105 arm {arm_name!r}; expected one of {VALID_ARMS}")
    dir_arm = gate83._dir_arm_label(arm_name)
    device = torch.device(args.device)
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    status_path = cell_dir / "status.json"
    record_path = cell_dir / "record.json"

    bmm_dt = gate103._parse_bmm_dtype(args.bmm_dtype)
    bmm_dtype_label: str | None = None if arm_name in BASELINE_ARMS else gate103._dtype_label(bmm_dt or torch.bfloat16)
    af3_l_orb_dt = _parse_l_orb_dtype(args.af3_l_orb_dtype)
    b2_l_orb_dt = _parse_l_orb_dtype(args.boltz2_l_orb_dtype)
    eff_l_orb_dt = af3_l_orb_dt if model_name == "af3" else b2_l_orb_dt
    l_orb_dtype_label = _dtype_label(eff_l_orb_dt) if (arm_name in STAGE1_ARMS or arm_name in STAGE2_ARMS) else None
    raw_opm_mode = "exact_per_copy" if arm_name == "stage2_whole_trunk_cyclic_exact_opm" else str(args.opm_mode)
    eff_trimul_engine, eff_msa_engine, eff_opm_mode, eff_pure_cs = resolve_pure_cs_engines(
        str(args.trimul_engine),
        str(args.msa_engine),
        raw_opm_mode,
        pure_cs=bool(args.pure_cs),
    )
    if (eff_pure_cs or eff_trimul_engine != "fft" or eff_msa_engine != "dft") and arm_name not in STAGE2_ARMS:
        raise ValueError(
            f"--pure-cs / --trimul-engine={eff_trimul_engine!r} / --msa-engine={eff_msa_engine!r} "
            f"requires a Stage 2 whole-trunk arm ({STAGE2_ARMS}), got {arm_name!r}"
        )
    eff_recycles = (10 if model_name == "af3" else 3) if args.recycles is None else int(args.recycles)

    if args.resume and _resume_matches_g105(
        status_path, record_path,
        arm_name=arm_name, seed=int(args.seed), samples=int(args.samples), steps=int(args.steps),
        recycles=eff_recycles, bmm_dtype_label=bmm_dtype_label,
        l_orb_dtype_label=l_orb_dtype_label, opm_mode=eff_opm_mode,
        trimul_engine=eff_trimul_engine, msa_engine=eff_msa_engine, pure_cs=eff_pure_cs,
        atom_layout=str(args.atom_layout), l_orb_backend=str(args.l_orb_backend),
        backend=str(args.backend),
        l_orb_offload=str(args.l_orb_offload),
        l_orb_offload_max_gib=float(args.l_orb_offload_max_gib),
        l_orb_prefetch_depth=int(args.l_orb_prefetch_depth),
    ):
        print(f"[Gate105] RESUME hit {model_name}/{arm_name}/{args.worker_case}", flush=True)
        return 0

    wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
    assert wpath is not None
    ns = argparse.Namespace(
        model=model_name, weights=args.weights, backend=args.backend,
        seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
    )
    params, config = e2e_driver._load_model_params(ns, device, wpath)
    batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)

    use_cyclic = arm_name in CYCLIC_ARMS
    layout = gate104.build_orbit_layout_from_batch(model_name, batch, device=device, use_cyclic_relsym=use_cyclic)
    if (arm_name in STAGE1_ARMS or arm_name in STAGE2_ARMS) and layout is None:
        raise ValueError(f"case {args.worker_case} has M_gcd < 2 (no symmetry layout for {arm_name})")

    pdb_id = args.worker_pdb_id or (args.worker_case.split("_")[-1].upper() if args.worker_case else None)
    case_spec = bench_driver.CaseSpec(
        name=args.worker_case,
        pdb_id=pdb_id,
        tokens=int(args.worker_tokens) if int(args.worker_tokens) > 0 else int(tokens_actual),
        case_dir=Path(args.worker_batch).parent,
        af3_batch=Path(args.worker_batch) if model_name == "af3" else None,
        boltz2_batch=Path(args.worker_batch) if model_name == "boltz2" else None,
        openfold3_batch=None,
        reference_cif=Path(args.worker_ref_cif) if args.worker_ref_cif else None,
        fold_input=Path(args.worker_fold_input) if args.worker_fold_input else None,
    )
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    allocator = allocator_in_effect()
    commit = e2e_driver._git_commit()

    tracker = e2e_driver._PhaseTracker(device)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    tracker.start_run()

    if arm_name in STAGE2_ARMS:
        assert layout is not None
        pol = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            single_dtype=torch.float32 if model_name == "boltz2" else None,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
        )
        ctx = patch_gate105_whole_trunk_runtime(
            model_name,
            layout=layout,
            l_orb_dtype=eff_l_orb_dt,
            use_cyclic_relsym=use_cyclic,
            policy=pol,
            bmm_dtype=bmm_dt,
            channel_chunk=int(args.channel_chunk),
            opm_mode=eff_opm_mode,
            trimul_engine=eff_trimul_engine,
            msa_engine=eff_msa_engine,
            pure_cs=eff_pure_cs,
            l_orb_backend=args.l_orb_backend,
            stream_confidence_threshold=int(args.stream_confidence_threshold),
            force_streamed_confidence=bool(args.force_streamed_confidence),
            l_orb_offload=str(args.l_orb_offload),
            l_orb_offload_max_gib=float(args.l_orb_offload_max_gib),
            l_orb_prefetch_depth=int(args.l_orb_prefetch_depth),
        )
    elif arm_name in STAGE1_ARMS:
        assert layout is not None
        ctx = gate104.patch_gate104_stage1_runtime(
            model_name,
            layout=layout,
            l_orb_dtype=eff_l_orb_dt,
            use_cyclic_relsym=use_cyclic,
            patch_pairformer=True,
            bmm_dtype=bmm_dt,
            channel_chunk=int(args.channel_chunk),
            l_orb_offload=str(args.l_orb_offload),
            l_orb_offload_max_gib=float(args.l_orb_offload_max_gib),
            l_orb_prefetch_depth=int(args.l_orb_prefetch_depth),
        )
    else:
        ctx = gate103._timer_only_pairformer_runtime()

    try:
        with ctx as pstate:
            out = _run_gate105_fold_forward(
                model_name, arm_name, params, config, batch, ns,
                tokens_actual=int(tokens_actual),
                recycles=eff_recycles, steps=int(args.steps), samples=int(args.samples),
                tracker=tracker, af3_l_orb_dtype=af3_l_orb_dt, atom_layout=args.atom_layout,
            )
    except torch.OutOfMemoryError as exc:
        err_line = str(exc).splitlines()[0] if str(exc) else "CUDA out of memory"
        wall_s = float(tracker.wall_seconds())
        phases = {k: dict(v) for k, v in tracker.phases.items()}
        whole_alloc = tracker.max_peak("peak_allocated_gib")
        whole_res = tracker.max_peak("peak_reserved_gib")
        if device.type == "cuda":
            whole_alloc = max(whole_alloc or 0.0, round(float(torch.cuda.max_memory_allocated(device)) / GIB, 6))
            whole_res = max(whole_res or 0.0, round(float(torch.cuda.max_memory_reserved(device)) / GIB, 6))
        oom_record: dict[str, Any] = {
            "schema_version": bench_driver.SCHEMA_VERSION,
            "program": f"resfold-gate105-{arm_name}",
            "commit": commit,
            "resfold_commit": commit,
            "gate": "gate105_whole_trunk",
            "model": model_name,
            "arm": dir_arm,
            "gate79_arm": arm_name,
            "gate105_arm": arm_name,
            "status": "oom",
            "failure_class": "oom",
            "first_error_line": err_line,
            "coords_finite": False,
            "atoms": None,
            "backend": args.backend,
            "l_orb_backend": args.l_orb_backend,
            "atom_layout": args.atom_layout,
            "opm_mode": eff_opm_mode,
            "trimul_engine": eff_trimul_engine,
            "msa_engine": eff_msa_engine,
            "pure_cs": eff_pure_cs,
            "case": case_spec.name,
            "pdb_id": case_spec.pdb_id,
            "tokens": int(tokens_actual),
            "seed": int(args.seed),
            "recycles": eff_recycles,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "device": str(device),
            "hostname": socket.gethostname(),
            "gpu_name": gpu_name,
            "allocator": allocator,
            "memory_counter": "torch.cuda.max_memory_allocated (primary) / max_memory_reserved (secondary) via _PhaseTracker.max_peak",
            "wall_s": round(wall_s, 6),
            "phases": phases,
            "phase_seconds": {k: v.get("seconds") for k, v in phases.items()},
            "whole_e2e_peak_allocated_gib": whole_alloc,
            "whole_e2e_peak_reserved_gib": whole_res,
            "trunk_s": gate103._phase_metric(phases, ("trunk",), "seconds"),
            "diffusion_s": gate103._phase_metric(phases, ("diffusion",), "seconds"),
            "confidence_s": gate103._phase_metric(phases, ("confidence", "heads"), "seconds"),
            "trunk_peak_alloc_gib": gate103._phase_metric(phases, ("embedding", "trunk"), "peak_allocated_gib"),
            "diffusion_peak_alloc_gib": gate103._phase_metric(phases, ("diffusion",), "peak_allocated_gib"),
            "confidence_peak_alloc_gib": gate103._phase_metric(phases, ("confidence", "heads"), "peak_allocated_gib"),
            "m_copies": int(layout.m) if layout is not None else 1,
            "k_orb": int(layout.k_orb) if layout is not None else 1,
            "group_type": layout.group_type if layout is not None else "c1",
            "unit_len": int(layout.unit_len) if layout is not None else int(tokens_actual),
            "bmm_dtype": bmm_dtype_label,
            "l_orb_dtype": l_orb_dtype_label,
            "l_orb_offload_mode": str(args.l_orb_offload),
            "l_orb_offload_max_gib": float(args.l_orb_offload_max_gib),
            "l_orb_prefetch_depth": int(args.l_orb_prefetch_depth),
            "structures": None,
            "reference_cif": None if case_spec.reference_cif is None else str(case_spec.reference_cif),
            "fold_input": None if case_spec.fold_input is None else str(case_spec.fold_input),
        }
        bench_driver._write_json_atomic(record_path, oom_record)
        bench_driver._write_json_atomic(
            status_path, {"status": "oom", "arm": arm_name, "failure_class": "oom", "first_error_line": err_line},
        )
        print(f"[Gate105] OOM {model_name}/{arm_name}/{case_spec.name}: {err_line}", flush=True)
        del params, config, batch
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        return 0

    wall_s = float(tracker.wall_seconds())
    coords = e2e_driver._extract_coords(model_name, out)
    if not bool(coords.isfinite().all().item()):
        raise ValueError(f"nonfinite coordinates in Gate 105 ({model_name}/{arm_name}/{args.worker_case})")

    struct_info = bench_driver.write_predicted_structures(
        model_name=model_name,
        case_name=case_spec.name,
        seed=int(args.seed),
        batch=batch,
        out=out,
        structures_dir=cell_dir / "structures",
        fold_input_path=case_spec.fold_input,
    )
    phases = {k: dict(v) for k, v in tracker.phases.items()}
    whole_alloc = tracker.max_peak("peak_allocated_gib")
    whole_res = tracker.max_peak("peak_reserved_gib")
    trunk_s = gate103._phase_metric(phases, ("trunk",), "seconds")
    diffusion_s = gate103._phase_metric(phases, ("diffusion",), "seconds")
    confidence_s = gate103._phase_metric(phases, ("confidence", "heads"), "seconds")
    trunk_peak_alloc = gate103._phase_metric(phases, ("embedding", "trunk"), "peak_allocated_gib")
    diff_peak_alloc = gate103._phase_metric(phases, ("diffusion",), "peak_allocated_gib")
    conf_peak_alloc = gate103._phase_metric(phases, ("confidence", "heads"), "peak_allocated_gib")

    record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate105-{arm_name}",
        "commit": commit,
        "resfold_commit": commit,
        "gate": "gate105_whole_trunk",
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_name,
        "gate105_arm": arm_name,
        "status": "fit",
        "failure_class": None,
        "first_error_line": None,
        "coords_finite": True,
        "atoms": struct_info.get("real_atoms"),
        "backend": args.backend,
        "l_orb_backend": args.l_orb_backend,
        "atom_layout": args.atom_layout,
        "opm_mode": eff_opm_mode,
        "trimul_engine": eff_trimul_engine,
        "msa_engine": eff_msa_engine,
        "pure_cs": eff_pure_cs,
        "case": case_spec.name,
        "pdb_id": case_spec.pdb_id,
        "tokens": int(tokens_actual),
        "seed": int(args.seed),
        "recycles": eff_recycles,
        "steps": int(args.steps),
        "samples": int(args.samples),
        "device": str(device),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "allocator": allocator,
        "memory_counter": "torch.cuda.max_memory_allocated (primary) / max_memory_reserved (secondary) via _PhaseTracker.max_peak",
        "wall_s": round(wall_s, 6),
        "phases": phases,
        "phase_seconds": {k: v.get("seconds") for k, v in phases.items()},
        "whole_e2e_peak_allocated_gib": whole_alloc,
        "whole_e2e_peak_reserved_gib": whole_res,
        "trunk_s": trunk_s,
        "diffusion_s": diffusion_s,
        "confidence_s": confidence_s,
        "trunk_peak_alloc_gib": trunk_peak_alloc,
        "diffusion_peak_alloc_gib": diff_peak_alloc,
        "confidence_peak_alloc_gib": conf_peak_alloc,
        "embed_recycle_s": round(float(pstate.get("embed_recycle_s", 0.0)), 6),
        "templates_s": round(float(pstate.get("templates_s", 0.0)), 6),
        "msa_stack_s": round(float(pstate.get("msa_stack_s", 0.0)), 6),
        "pairformer_s": round(float(pstate.get("pairformer_s", 0.0)), 6),
        "diffusion_static_s": round(float(pstate.get("diffusion_static_s", 0.0)), 6),
        "diffusion_token_attn_s": round(float(pstate.get("diffusion_token_attn_s", 0.0)), 6),
        "passes_factored": int(pstate.get("passes_factored", 0)),
        "template_factored": pstate.get("template_factored"),
        "template_copy_asymmetric": bool(pstate.get("template_copy_asymmetric", False)),
        "msa_attn_banded_fallbacks": int(pstate.get("msa_attn_banded_fallbacks", 0)),
        "msa_attn_spatial_calls": int(pstate.get("msa_attn_spatial_calls", 0)),
        "opm_exact_fallbacks": int(pstate.get("opm_exact_fallbacks", 0)),
        "max_opm_rel_norm_spread": round(float(pstate.get("max_opm_rel_norm_spread", 0.0)), 6),
        "confidence_streamed": bool(pstate.get("confidence_streamed", False)),
        "confidence_trimul_tiles": bool(pstate.get("confidence_trimul_tiles", False)),
        "confidence_stream_pair_logits": bool(pstate.get("confidence_stream_pair_logits", False)),
        "m_copies": int(layout.m) if layout is not None else 1,
        "k_orb": int(layout.k_orb) if layout is not None else 1,
        "group_type": layout.group_type if layout is not None else "c1",
        "unit_len": int(layout.unit_len) if layout is not None else int(tokens_actual),
        "bmm_dtype": bmm_dtype_label,
        "l_orb_dtype": l_orb_dtype_label,
        "l_orb_gib": pstate.get("l_orb_gib"),
        "l_orb_offload_mode": str(args.l_orb_offload),
        "l_orb_offload_max_gib": float(args.l_orb_offload_max_gib),
        "l_orb_prefetch_depth": int(args.l_orb_prefetch_depth),
        "l_orb_offloaded": bool(pstate.get("l_orb_offloaded", False)),
        "l_orb_host_gib": pstate.get("l_orb_host_gib"),
        "l_orb_gpu_buf_gib": pstate.get("l_orb_gpu_buf_gib"),
        "l_orb_load_wait_ms": pstate.get("l_orb_load_wait_ms"),
        "structures": struct_info,
        "reference_cif": None if case_spec.reference_cif is None else str(case_spec.reference_cif),
        "fold_input": None if case_spec.fold_input is None else str(case_spec.fold_input),
        "timing": timing_summary([wall_s], warmup=False),
    }
    bench_driver._write_json_atomic(record_path, record)
    bench_driver._write_json_atomic(status_path, {"status": "fit", "arm": arm_name})
    print(
        f"[Gate105] DONE {model_name}/{arm_name}/{case_spec.name}: wall={wall_s:.2f}s "
        f"trunk={trunk_s}s (tmpl={record['templates_s']:.2f}s msa={record['msa_stack_s']:.2f}s "
        f"pf={record['pairformer_s']:.2f}s) diff={diffusion_s}s "
        f"trunk_alloc={trunk_peak_alloc}GiB whole_alloc={whole_alloc}GiB "
        f"stream_conf={record['confidence_streamed']}",
        flush=True,
    )
    del params, config, batch, out
    gc.collect()
    return 0


def run_stage_bench_l4(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l4_folds")
    folds_dir.mkdir(parents=True, exist_ok=True)
    models = gate83.validate_models(_split_items(args.models))
    arms = _split_items(args.arms)
    if not arms:
        raise ValueError("--arms must name at least one arm")
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown Gate 105 arm {a!r}; expected one of {VALID_ARMS}")
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), _split_items(args.cases))

    runs: list[dict[str, Any]] = []
    for case in cases:
        for model_name in models:
            bpath = case.batch_for(model_name)
            assert bpath is not None
            recycles = (10 if model_name == "af3" else 3) if args.recycles is None else int(args.recycles)
            for arm_name in arms:
                dir_arm = gate83._dir_arm_label(arm_name)
                cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(args.seed)}"
                cmd = [
                    sys.executable,
                    str(Path(__file__).resolve()),
                    "--stage", "worker_l4",
                    "--worker-model", model_name,
                    "--worker-arm", arm_name,
                    "--worker-case", case.name,
                    "--worker-pdb-id", str(case.pdb_id or ""),
                    "--worker-tokens", str(int(case.tokens)),
                    "--worker-batch", str(bpath),
                    "--worker-cell-dir", str(cell_dir),
                    "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                    "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                    "--seed", str(int(args.seed)),
                    "--recycles", str(recycles),
                    "--steps", str(int(args.steps)),
                    "--samples", str(int(args.samples)),
                    "--backend", args.backend,
                    "--l-orb-backend", args.l_orb_backend,
                    "--device", args.device,
                    "--band-rows", str(int(args.band_rows)),
                    "--trimul-band", str(int(args.trimul_band)),
                    "--bmm-dtype", args.bmm_dtype,
                    "--channel-chunk", str(int(args.channel_chunk)),
                    "--af3-l-orb-dtype", args.af3_l_orb_dtype,
                    "--boltz2-l-orb-dtype", args.boltz2_l_orb_dtype,
                    "--l-orb-offload", str(args.l_orb_offload),
                    "--l-orb-offload-max-gib", str(float(args.l_orb_offload_max_gib)),
                    "--l-orb-prefetch-depth", str(int(args.l_orb_prefetch_depth)),
                    "--opm-mode", args.opm_mode,
                    "--trimul-engine", args.trimul_engine,
                    "--msa-engine", args.msa_engine,
                    "--atom-layout", args.atom_layout,
                    "--stream-confidence-threshold", str(int(args.stream_confidence_threshold)),
                ]
                if args.pure_cs:
                    cmd.append("--pure-cs")
                if args.force_streamed_confidence:
                    cmd.append("--force-streamed-confidence")
                if args.resume:
                    cmd.append("--resume")
                if args.weights:
                    cmd.extend(["--weights", args.weights])
                p = subprocess.run(cmd, check=False)
                runs.append({
                    "case": case.name,
                    "model": model_name,
                    "arm": arm_name,
                    "rc": int(p.returncode),
                    "cell_dir": str(cell_dir),
                })
                if p.returncode != 0:
                    raise RuntimeError(f"worker_l4 failed for {case.name}/{model_name}/{arm_name} rc={p.returncode}")

    manifest = {"gate": "gate105_bench_l4", "commit": _git_head(), "runs": runs}
    bench_driver._write_json_atomic(out_dir / "gate105_bench_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score_l3 + Report


def render_gate105_report(doc: Mapping[str, Any]) -> str:
    """Render Gate 105 Level-4 Speed/VRAM and Level-3 Accuracy/Geometry Markdown report."""
    lines = [
        "# Gate 105 — Whole-Trunk Symmetry Factoring on `Z_phys`",
        "",
        "## Provenance",
        f"- **Commit:** `{doc.get('commit')}`",
        f"- **Host:** `{doc.get('hostname')}`",
        f"- **Models:** `{', '.join(doc.get('models') or [])}`",
        f"- **Cases:** `{', '.join(doc.get('cases') or [])}`",
        f"- **Arms:** `{', '.join(doc.get('arms') or [])}`",
        f"- **Seed / Samples / Steps:** `{doc.get('seed')}` / `{doc.get('samples')}` / `{doc.get('steps')}`",
        "",
        "## Table 1 — Level-4 E2E Speed & Peak VRAM",
        "",
        "| Case | Model | Arm | Status | M/K/L | E2E (s) | Trunk (s) | Tmpl (s) | MSA (s) | PF (s) | Diff (s) | Trunk Alloc (GiB) | Diff Alloc (GiB) | Whole Alloc (GiB) | Whole Res (GiB) | Stream Conf |",
        "| :--- | :--- | :--- | :---: | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in doc.get("l4_rows") or []:
        st = str(r.get("status") or "fit")
        is_oom = st == "oom"
        mkl = f"{r.get('m_copies')}/{r.get('k_orb')}/{r.get('unit_len')}" if r.get("m_copies") else "—"
        lines.append(
            f"| `{r['case']}` | `{r['model']}` | `{r['arm']}` | `{'OOM' if is_oom else st}` | `{mkl}` | "
            f"{'OOM' if is_oom else gate103._fmt_num(r.get('wall_s'), 2)} | "
            f"{gate103._fmt_num(r.get('trunk_s'), 2)} | "
            f"{gate103._fmt_num(r.get('templates_s'), 2)} | "
            f"{gate103._fmt_num(r.get('msa_stack_s'), 2)} | "
            f"{gate103._fmt_num(r.get('pairformer_s'), 2)} | "
            f"{gate103._fmt_num(r.get('diffusion_s'), 2)} | "
            f"{gate103._fmt_num(r.get('trunk_peak_alloc_gib'), 2)} | "
            f"{gate103._fmt_num(r.get('diffusion_peak_alloc_gib'), 2)} | "
            f"{gate103._fmt_num(r.get('whole_e2e_peak_allocated_gib'), 2)} | "
            f"{gate103._fmt_num(r.get('whole_e2e_peak_reserved_gib'), 2)} | "
            f"{'yes' if r.get('confidence_streamed') else 'no'} |"
        )

    lines.extend([
        "",
        "## Table 2 — Level-3 Structural Accuracy & Geometry",
        "",
        "| Case | Model | Arm | Status | TM-score | lDDT | Clashes | Bond Outliers | Angle Outliers | Geometry |",
        "| :--- | :--- | :--- | :---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ])
    for r in doc.get("l3_rows") or []:
        st = str(r.get("status") or "fit")
        is_oom = st == "oom"
        lines.append(
            f"| `{r['case']}` | `{r['model']}` | `{r['arm']}` | `{'OOM' if is_oom else st}` | "
            f"{'OOM' if is_oom else gate103._fmt_num(r.get('tm_score'), 4)} | "
            f"{'OOM' if is_oom else gate103._fmt_num(r.get('lddt'), 4)} | "
            f"{gate103._fmt_num(r.get('clashes'), 1)} | "
            f"{gate103._fmt_num(r.get('bond_outliers'), 2)} | "
            f"{gate103._fmt_num(r.get('angle_outliers'), 2)} | "
            f"`{'OOM' if is_oom else (r.get('geometry_status') or '—')}` |"
        )
    lines.append("")
    return "\n".join(lines)


def run_stage_score_l3(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (out_dir / "l4_folds")
    ctrl_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else Path(DEFAULT_CTRL_FOLDS_DIR)
    models = gate83.validate_models(_split_items(args.models))
    arms = _split_items(args.arms)
    for a in arms:
        if a not in VALID_ARMS:
            raise ValueError(f"unknown Gate 105 arm {a!r}; expected one of {VALID_ARMS}")
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), _split_items(args.cases))
    seeds = [int(args.seed)]

    score_arms = list(dict.fromkeys(arms))
    dir_arms = list(dict.fromkeys(gate83._dir_arm_label(a) for a in score_arms))
    stage_root = out_dir / "_score_stage_105"
    src_map = gate97._stage_97b_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_dir if ctrl_dir.is_dir() else None,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )
    usalign_fast = bool(getattr(args, "usalign_fast", False))
    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=models,
        arms=dir_arms,
        cases=cases,
        seeds=tuple(seeds),
        usalign_bin=str(args.usalign),
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
        usalign_fast=usalign_fast,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )

    l4_rows: list[dict[str, Any]] = []
    l3_rows: list[dict[str, Any]] = []
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        rec: dict[str, Any] = {}
        if orig_rec is not None and orig_rec.is_file():
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
        elif row.get("status") in (None, "missing"):
            continue
        arm_label = str(rec.get("gate105_arm") or rec.get("gate104_arm") or rec.get("gate79_arm") or row.get("arm"))
        rec_status = str(rec.get("status") or row.get("status") or "fit")
        l4_rows.append({
            "case": str(row["case"]),
            "model": str(row["model"]),
            "arm": arm_label,
            "status": rec_status,
            "m_copies": rec.get("m_copies"),
            "k_orb": rec.get("k_orb"),
            "unit_len": rec.get("unit_len"),
            "wall_s": rec.get("wall_s"),
            "trunk_s": rec.get("trunk_s"),
            "templates_s": rec.get("templates_s"),
            "msa_stack_s": rec.get("msa_stack_s"),
            "pairformer_s": rec.get("pairformer_s"),
            "diffusion_s": rec.get("diffusion_s"),
            "trunk_peak_alloc_gib": rec.get("trunk_peak_alloc_gib"),
            "diffusion_peak_alloc_gib": rec.get("diffusion_peak_alloc_gib"),
            "whole_e2e_peak_allocated_gib": rec.get("whole_e2e_peak_allocated_gib"),
            "whole_e2e_peak_reserved_gib": rec.get("whole_e2e_peak_reserved_gib"),
            "confidence_streamed": rec.get("confidence_streamed"),
        })
        l3_rows.append({
            "case": str(row["case"]),
            "model": str(row["model"]),
            "arm": arm_label,
            "status": rec_status,
            "tm_score": row.get("tm_score"),
            "lddt": row.get("lddt"),
            "usalign_options": row.get("usalign_options"),
            "clashes": row.get("clashes_top", row.get("clashes")),
            "bond_outliers": row.get("bond_outliers_top", row.get("bond_outliers")),
            "angle_outliers": row.get("angle_outliers_top", row.get("angle_outliers")),
            "geometry_status": row.get("geometry_status"),
        })

    doc = {
        "gate": "gate105_whole_trunk",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": models,
        "cases": [c.name for c in cases],
        "arms": score_arms,
        "seed": int(args.seed),
        "samples": int(args.samples),
        "steps": int(args.steps),
        "usalign_fast": usalign_fast,
        "l4_rows": l4_rows,
        "l3_rows": l3_rows,
    }
    bench_driver._write_json_atomic(out_dir / "gate105_summary.json", doc)
    (out_dir / "gate105_report.md").write_text(render_gate105_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Gate 105: Whole-Trunk Symmetry Factoring on Z_phys (Templates, Asymmetric MSA, Persistent Recycling)",
    )
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=Path(DEFAULT_CTRL_FOLDS_DIR))
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--cases", default="8k_8vb4")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--arms", default=",".join(DEFAULT_ARMS))
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--samples", type=int, default=5)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--backend", default="cute")
    p.add_argument("--l-orb-backend", default="cute", choices=("cute", "triton", "torch"))
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--bmm-dtype", default="bf16", choices=("bf16", "fp32", "auto"))
    p.add_argument("--channel-chunk", type=int, default=gate103.FAST_TRIMUL_CHANNEL_CHUNK)
    p.add_argument("--af3-l-orb-dtype", default="fp32", choices=("bf16", "fp32"))
    p.add_argument("--boltz2-l-orb-dtype", default="fp32", choices=("fp32", "bf16"))
    p.add_argument("--l-orb-offload", default=gate104.DEFAULT_L_ORB_OFFLOAD, choices=gate104.VALID_L_ORB_OFFLOAD_MODES)
    p.add_argument("--l-orb-offload-max-gib", type=float, default=gate104.DEFAULT_L_ORB_OFFLOAD_MAX_GIB)
    p.add_argument("--l-orb-prefetch-depth", type=int, default=gate104.DEFAULT_L_ORB_PREFETCH_DEPTH)
    p.add_argument("--opm-mode", default="auto", choices=OPM_MODES)
    p.add_argument("--trimul-engine", default="fft", choices=TRIMUL_ENGINES)
    p.add_argument("--msa-engine", default="dft", choices=MSA_ENGINES)
    p.add_argument(
        "--pure-cs",
        action="store_true",
        help="Pure-CS zero-FFT/zero-Butterfly mode: forces --trimul-engine ring_window --msa-engine spatial --opm-mode exact_per_copy",
    )
    p.add_argument("--atom-layout", default="padded", choices=("padded", "packed"))
    p.add_argument("--stream-confidence-threshold", type=int, default=STREAM_CONFIDENCE_TOKEN_THRESHOLD)
    p.add_argument("--force-streamed-confidence", action="store_true")
    p.add_argument("--resume", action="store_true")
    # Scoring args
    p.add_argument("--usalign", default=DEFAULT_USALIGN_BIN)
    p.add_argument(
        "--usalign-fast",
        action="store_true",
        help="Pass -fast to US-align (opt-in heuristic alignment for large >=30-chain complexes)",
    )
    p.add_argument("--monlib", type=Path, default=Path(DEFAULT_MONLIB_DIR))
    p.add_argument("--dockq-bin", default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=4)
    p.add_argument("--score-workers", type=int, default=1)
    # Worker-only args
    p.add_argument("--worker-model", default=None)
    p.add_argument("--worker-arm", default=None)
    p.add_argument("--worker-case", default=None)
    p.add_argument("--worker-pdb-id", default="")
    p.add_argument("--worker-tokens", type=int, default=0)
    p.add_argument("--worker-batch", default=None)
    p.add_argument("--worker-cell-dir", default=None)
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-fold-input", default="")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check(device_str=args.device, backend=args.backend)
        return 0
    if args.stage == "worker_l4":
        return _run_worker_l4(args)
    if args.out is None:
        raise ValueError("--out is required")
    if args.stage == "bench_l4":
        run_stage_bench_l4(args)
    elif args.stage == "score_l3":
        run_stage_score_l3(args)
    elif args.stage == "bench_and_score":
        run_stage_bench_l4(args)
        run_stage_score_l3(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
