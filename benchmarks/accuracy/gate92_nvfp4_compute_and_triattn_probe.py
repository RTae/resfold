"""Gate 92: Whole-Pipeline NVFP4 Compute & Algorithmic TriAttn Sparsity Diagnostic.

Standalone diagnostic and Level-3 falsification harness strictly outside ``src/`` for AlphaFold 3
and Boltz-2:

  1. ``--stage profile_triattn`` (Stage A — Unmodified BF16 E2E Sub-Op Map + TriAttn Sparsity):
     Runs an unmodified BF16 forward fold with two non-interfering instrumentations:
       - ``ExclusiveOpTimer`` (nesting-aware, CUDA-synchronized, with ``.pause()`` subtracting
         observer wall time from all active frames) decomposing total E2E wall time across
         trunk, diffusion, and head sub-ops, plus Amdahl speedups under measured Blackwell rates.
       - Read-only ``TriAttn`` observer on sampled Pairformer blocks (``[0,7,15,23,31,39,45,47]``
         for 48-block AF3; ``[0,10,21,31,42,53,60,63]`` for 64-block Boltz-2) on pass 0 and the
         final recycle, computing chunked FP32 softmax concentration (``k_frac_90/95/99``,
         normalized entropy), shared-bias ``B_{j,k}`` selectivity, ``64x64`` block oracle /
         ``max(B)`` / SpargeAttn-style coarse ``Q_blk K_blk^T + B_blk_max`` recall, and
         cross-recycle stability.

  2. ``--stage nvfp4_fold`` / ``nvfp4_worker`` & ``--stage score`` (Stage B — Whole-Pipeline
     NVFP4 GEMM Accuracy Sweep on Clean BF16 State Z):
     Evaluates NVFP4 (``1x16`` E2M1 + UE4M3 fake-quant on both activations and weights along ``K``,
     FP32 accumulation) with clean BF16 pair state ``Z`` across five candidate arms paired against
     cached ``ctrl_bf16`` via BioIR / USalign / CCP4 MonLib / DockQ v2:
       - ``trunk_all_gemms_nvfp4``: all trunk GEMMs (TriMul, Transitions, MSA, TriAttn/SingleAttn
         projections) in NVFP4 + FP8 E4M3 TriAttn core; diffusion stays BF16.
       - ``trunk_depth80_nvfp4``: same, keeping the final 20% of Pairformer blocks in BF16.
       - ``diff_all_gemms_nvfp4``: clean BF16 trunk; all diffusion GEMMs (skipping ``highest=True``
         and ``< 16`` coordinate/scalar layers) in NVFP4 across all steps.
       - ``diff_noise16_nvfp4``: clean BF16 trunk; diffusion NVFP4 GEMMs only when ``t_hat > 16.0``.
       - ``e2e_traj_nvfp4``: combines ``trunk_depth80_nvfp4`` + ``diff_noise16_nvfp4``.

Emulates compute precision numerically for Level-3 accuracy and covalent geometry falsification
only (no Level-4 GPU wall-time or VRAM deployment claims from fake-quant runs).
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
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import statistics  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections import defaultdict  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate71_blackwell_nvfp4_co_design as gate71  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate88_async_cpu_feedback_l3_gate as gate88  # noqa: E402
from benchmarks.accuracy import gate90_bf16_dynamics_and_sr_probe as gate90  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import (  # noqa: E402
    _patched_attrs,
    _query_gpu_stats,
)
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels import constants as kconst  # noqa: E402
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import layer_norm_linear  # noqa: E402
from src.kernels.primitives import gated_linear_unit, layer_norm, linear  # noqa: E402
from src.models.af3 import atom_attention as af3_atom  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_diff  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS  # noqa: E402
from src.models.af3.model import Model as AF3Model  # noqa: E402
from src.models.af3.model import PrecisionPolicy as AF3PrecisionPolicy  # noqa: E402
from src.models.boltz2 import atom_attention as boltz2_atom  # noqa: E402
from src.models.boltz2 import bind as boltz2_bind  # noqa: E402
from src.models.boltz2 import diffusion as boltz2_dm  # noqa: E402
from src.models.boltz2 import embedders as boltz2_embedders  # noqa: E402
from src.models.boltz2 import heads as boltz2_heads  # noqa: E402
from src.models.boltz2 import model as boltz2_model  # noqa: E402
from src.models.boltz2.trunk import BOLTZ2_TRUNK_CONVENTIONS  # noqa: E402
from src.ops import attention as attention_ops  # noqa: E402
from src.ops import msa as msa_ops  # noqa: E402
from src.ops.constants import OUTER_PRODUCT_MEAN_COUNT_FLOOR, OUTER_PRODUCT_MEAN_EPS  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.legacy.offload_list import parse as parse_offload  # noqa: E402
from src.runtime.memory import close_pair, restore_pair  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

# ------------------------------------------------------------------ Constants & Arms

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "profile_triattn", "nvfp4_fold", "nvfp4_worker", "score")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
NVFP4_GROUP: int = gate90.NVFP4_GROUP  # 16
DEFAULT_CTRL_FOLDS_DIR = Path("/mnt/fuse4_data/tae/measure/runs/gate79_4k_generalization/l3_folds")

AF3_SAMPLE_BLOCKS: tuple[int, ...] = (0, 7, 15, 23, 31, 39, 45, 47)
BOLTZ2_SAMPLE_BLOCKS: tuple[int, ...] = (0, 10, 21, 31, 42, 53, 60, 63)
DEFAULT_TOP_FRACS: tuple[float, ...] = (0.05, 0.10, 0.20, 0.30)

TRUNK_OP_LABELS: tuple[str, ...] = (
    "trunk_triattn_start",
    "trunk_triattn_end",
    "trunk_trimul_out",
    "trunk_trimul_in",
    "trunk_pair_transition",
    "trunk_single_attn",
    "trunk_single_transition",
    "trunk_msa_opm",
    "trunk_msa_attn",
    "trunk_msa_transition",
    "trunk_other",
)
DIFF_OP_LABELS: tuple[str, ...] = (
    "diff_static_cond",
    "diff_token_attn",
    "diff_token_mlp_linear",
    "diff_atom_enc_dec",
    "diff_other",
)
HEADS_OP_LABELS: tuple[str, ...] = ("heads_total",)
ALL_OP_LABELS: tuple[str, ...] = TRUNK_OP_LABELS + DIFF_OP_LABELS + HEADS_OP_LABELS


@dataclass(frozen=True)
class Gate92Arm:
    name: str
    trunk_nvfp4: bool = False
    trunk_depth_frac: float = 1.0  # 1.0 => all Pairformer blocks; 0.8 => first 80% blocks NVFP4, final 20% BF16
    diff_nvfp4: bool = False
    diff_noise_cutoff: float | None = None  # None => all steps NVFP4; float => NVFP4 only when t_hat > cutoff

    def __post_init__(self) -> None:
        if not (0.0 < self.trunk_depth_frac <= 1.0):
            raise ValueError(f"trunk_depth_frac must lie in (0, 1], got {self.trunk_depth_frac}")
        if self.diff_noise_cutoff is not None and self.diff_noise_cutoff < 0.0:
            raise ValueError(f"diff_noise_cutoff must be >= 0 or None, got {self.diff_noise_cutoff}")
        if not self.diff_nvfp4 and self.diff_noise_cutoff is not None:
            raise ValueError("diff_noise_cutoff requires diff_nvfp4=True")

    @property
    def is_ctrl(self) -> bool:
        return (not self.trunk_nvfp4) and (not self.diff_nvfp4)


GATE92_ARMS: tuple[Gate92Arm, ...] = (
    Gate92Arm("ctrl_bf16", trunk_nvfp4=False, trunk_depth_frac=1.0, diff_nvfp4=False, diff_noise_cutoff=None),
    Gate92Arm(
        "trunk_all_gemms_nvfp4", trunk_nvfp4=True, trunk_depth_frac=1.0, diff_nvfp4=False, diff_noise_cutoff=None
    ),
    Gate92Arm(
        "trunk_depth80_nvfp4", trunk_nvfp4=True, trunk_depth_frac=0.8, diff_nvfp4=False, diff_noise_cutoff=None
    ),
    Gate92Arm(
        "diff_all_gemms_nvfp4", trunk_nvfp4=False, trunk_depth_frac=1.0, diff_nvfp4=True, diff_noise_cutoff=None
    ),
    Gate92Arm("diff_noise16_nvfp4", trunk_nvfp4=False, trunk_depth_frac=1.0, diff_nvfp4=True, diff_noise_cutoff=16.0),
    Gate92Arm("e2e_traj_nvfp4", trunk_nvfp4=True, trunk_depth_frac=0.8, diff_nvfp4=True, diff_noise_cutoff=16.0),
)
GATE92_ARM_MAP: dict[str, Gate92Arm] = {a.name: a for a in GATE92_ARMS}
DEFAULT_SCREEN_ARMS: tuple[str, ...] = (
    "trunk_all_gemms_nvfp4",
    "trunk_depth80_nvfp4",
    "diff_all_gemms_nvfp4",
    "diff_noise16_nvfp4",
)


def _dir_arm_label(arm_name: str) -> str:
    return gate88._dir_arm_label(arm_name)


def validate_arms(arms: Sequence[str]) -> list[str]:
    out: list[str] = []
    for raw in arms:
        a = "ctrl_bf16" if raw in ("ctrl_bf16", "control_bf16") else str(raw)
        if a not in GATE92_ARM_MAP:
            raise ValueError(f"unsupported arm {raw!r}; expected subset of {tuple(GATE92_ARM_MAP)}")
        if a not in out:
            out.append(a)
    if not out:
        raise ValueError("--arms must specify at least one arm")
    return out


def resolve_ctrl_dir(ctrl_dir: Path | None) -> Path | None:
    """Resolve cached ``ctrl_bf16`` folds directory, falling back to Gate 79/88/90 cache when present."""
    if ctrl_dir is not None:
        return Path(ctrl_dir)
    if DEFAULT_CTRL_FOLDS_DIR.is_dir():
        return DEFAULT_CTRL_FOLDS_DIR
    return None


def trunk_nvfp4_depth_cutoff(num_blocks: int, depth_frac: float = 0.8) -> int:
    """First Pairformer block index that stays pure BF16 (``38`` for 48 blocks, ``51`` for 64 blocks at ``0.8``)."""
    n = int(num_blocks)
    if n <= 0:
        return 0
    if depth_frac >= 1.0:
        return n
    return max(0, min(n, int(round(float(depth_frac) * n))))


def is_trunk_block_nvfp4(block_idx: int, num_blocks: int, *, depth_frac: float = 1.0) -> bool:
    """Return True when Pairformer ``block_idx`` runs NVFP4 GEMMs under ``depth_frac``."""
    return int(block_idx) < trunk_nvfp4_depth_cutoff(num_blocks, depth_frac)


def extract_noise_level(noise_level: torch.Tensor | float | int) -> float:
    """Extract scalar denoising noise level ``t_hat`` (in angstroms) from a float, int, or scalar tensor."""
    if isinstance(noise_level, torch.Tensor):
        if noise_level.numel() == 0:
            raise ValueError("noise_level tensor must be non-empty")
        return float(noise_level.detach().reshape(-1)[0].item())
    return float(noise_level)


def is_diffusion_step_nvfp4(noise_level: torch.Tensor | float | int, *, cutoff: float | None) -> bool:
    """Return True when diffusion denoising step ``t_hat`` should run NVFP4 GEMMs (``t_hat > cutoff``)."""
    t_hat = extract_noise_level(noise_level)
    if cutoff is None:
        return True
    return t_hat > float(cutoff)


def select_triattn_sample_blocks(num_blocks: int) -> list[int]:
    """Return sampled Pairformer block indices for Stage A TriAttn sparsity observation."""
    n = int(num_blocks)
    if n <= 0:
        return []
    if n == 48:
        return list(AF3_SAMPLE_BLOCKS)
    if n == 64:
        return list(BOLTZ2_SAMPLE_BLOCKS)
    if n <= 8:
        return list(range(n))
    return sorted({int(round(i * (n - 1) / 7.0)) for i in range(8)})


# ------------------------------------------------------------------ ExclusiveOpTimer with Pause


def _sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


class ExclusiveOpTimer:
    """Nesting-aware CUDA-synchronized timer with ``.pause()`` exclusion for read-only observers.

    Maintains the exact conservation identity ``sum(exclusive_s) + paused_s == outer_wall_s`` across
    arbitrarily nested ``.measure(label)`` and ``.pause()`` blocks, while ignoring any ``.measure()``
    invocations executed inside an active ``.pause()``.
    """

    def __init__(self, device: torch.device | str = "cpu") -> None:
        self.device = torch.device(device)
        self.enabled: bool = True
        self.exclusive_s: dict[str, float] = defaultdict(float)
        self.calls: dict[str, int] = defaultdict(int)
        self.paused_s: float = 0.0
        self.pause_calls: int = 0
        self._stack: list[list[Any]] = []  # [label, t_start, child_active_s, paused_in_frame_s]
        self._pause_depth: int = 0

    @contextlib.contextmanager
    def measure(self, label: str):
        if not self.enabled or self._pause_depth > 0:
            yield
            return
        if self._stack and self._stack[-1][0] == label:
            yield
            return
        _sync(self.device)
        t0 = time.perf_counter()
        frame = [str(label), t0, 0.0, 0.0]
        self._stack.append(frame)
        try:
            yield
        finally:
            _sync(self.device)
            dt = time.perf_counter() - frame[1]
            self._stack.pop()
            active_dt = max(0.0, dt - frame[3])
            excl = max(0.0, active_dt - frame[2])
            self.exclusive_s[frame[0]] += excl
            self.calls[frame[0]] += 1
            if self._stack:
                self._stack[-1][2] += active_dt

    @contextlib.contextmanager
    def pause(self):
        """Exclude observer/analysis wall time from ALL active frames on the timer stack."""
        if not self.enabled:
            yield
            return
        self._pause_depth += 1
        if self._pause_depth > 1:
            try:
                yield
            finally:
                self._pause_depth -= 1
            return
        _sync(self.device)
        t0 = time.perf_counter()
        try:
            yield
        finally:
            _sync(self.device)
            p_dt = max(0.0, time.perf_counter() - t0)
            self._pause_depth -= 1
            self.paused_s += p_dt
            self.pause_calls += 1
            for frame in self._stack:
                frame[3] += p_dt

    def reset(self) -> None:
        self.exclusive_s.clear()
        self.calls.clear()
        self.paused_s = 0.0
        self.pause_calls = 0
        self._stack.clear()
        self._pause_depth = 0

    def snapshot(self, ordered_labels: Sequence[str] = ALL_OP_LABELS) -> dict[str, Any]:
        total_s = sum(self.exclusive_s.values())
        seen: list[str] = list(ordered_labels)
        for lbl in sorted(self.exclusive_s):
            if lbl not in seen:
                seen.append(lbl)
        ops: dict[str, dict[str, Any]] = {}
        for lbl in seen:
            secs = float(self.exclusive_s.get(lbl, 0.0))
            ops[lbl] = {
                "calls": int(self.calls.get(lbl, 0)),
                "exclusive_s": round(secs, 6),
                "pct_e2e": round((100.0 * secs / total_s) if total_s > 0.0 else 0.0, 3),
            }
        return {
            "total_e2e_s": round(total_s, 6),
            "observer_paused_s": round(self.paused_s, 6),
            "observer_pause_calls": int(self.pause_calls),
            "ops": ops,
        }


# ------------------------------------------------------------------ Stage A: TriAttn Sparsity & Amdahl


def _frac_key(p: float) -> str:
    return f"{float(p):.2f}"


def _lookup_recall(mapping: Mapping[Any, Any], frac: float = 0.20) -> float | None:
    for key in (frac, _frac_key(frac), str(frac), f"top_{int(round(100 * frac)):02d}pct"):
        if key in mapping and mapping[key] is not None:
            return float(mapping[key])
    return None


@torch.no_grad()
def compute_triattn_sparsity_metrics(
    q: torch.Tensor,
    k: torch.Tensor,
    bias: torch.Tensor,
    block_size: int = 64,
    top_fracs: Sequence[float] = DEFAULT_TOP_FRACS,
    *,
    q_chunk_blocks: int = 4,
    r_chunk: int = 4,
    return_top20_masks: bool = False,
    ref_pass0_masks: Mapping[str, torch.Tensor] | None = None,
) -> dict[str, Any]:
    """Compute chunked FP32 TriAttn softmax concentration, shared-``B`` selectivity, and block routing recall.

    Inputs:
      - ``q``, ``k``: ``[R, H, N_valid, D]`` for ``R`` sampled valid outer indices.
      - ``bias``: ``[H, N_valid, N_valid]`` (or ``[1, H, N_valid, N_valid]``) shared across all ``R``.

    Processes ``(r_chunk, q_chunk_blocks * block_size)`` tiles so extra VRAM stays well under 1.5 GiB at 4k.
    """
    if q.ndim != 4 or k.ndim != 4 or q.shape != k.shape:
        raise ValueError(f"q and k must be matching 4D [R, H, N, D], got {tuple(q.shape)} vs {tuple(k.shape)}")
    if bias.ndim == 4 and bias.shape[0] == 1:
        bias = bias.squeeze(0)
    r_tot, heads, n_val, dim = (int(s) for s in q.shape)
    if bias.ndim != 3 or tuple(bias.shape) != (heads, n_val, n_val):
        raise ValueError(f"bias must be {(heads, n_val, n_val)}, got {tuple(bias.shape)}")
    if n_val == 0 or r_tot == 0:
        raise ValueError(f"q/k/bias must be non-empty, got shape {tuple(q.shape)}")
    blk = max(1, int(block_size))
    fracs = tuple(sorted({float(p) for p in top_fracs}))
    if not fracs or any(not (0.0 < p <= 1.0) for p in fracs):
        raise ValueError(f"top_fracs must lie in (0, 1], got {top_fracs}")

    dev = q.device
    qf = q.to(torch.float32)
    kf = k.to(torch.float32)
    bf = bias.to(device=dev, dtype=torch.float32)
    scale = dim**-0.5

    n_blk = (n_val + blk - 1) // blk
    n_pad = n_blk * blk
    pad = n_pad - n_val

    # Shared O(N^2) bias-only key ranking (computed once, reused across all R outer rows).
    k_counts = {p: max(1, min(n_val, int(math.ceil(p * n_val)))) for p in fracs}
    k_max = max(k_counts.values())
    bias_top_idx = torch.topk(bf, k=k_max, dim=-1, largest=True, sorted=True).indices  # [H, N, k_max]

    # Shared O(N^2) 64x64 block-max bias B_blk_max [H, T, T] (padded tail filled with -inf).
    b_pad = F.pad(bf, (0, pad, 0, pad), value=float("-inf")) if pad else bf
    b_blk_max = b_pad.view(heads, n_blk, blk, n_blk, blk).amax(dim=(2, 4))  # [H, T, T]
    del b_pad
    b_blk_order = torch.argsort(b_blk_max, dim=-1, descending=True)  # [H, T, T]

    # Block counts & valid lengths per 64-token block.
    blk_lens = torch.full((n_blk,), blk, device=dev, dtype=torch.float32)
    if pad:
        blk_lens[-1] = float(n_val - (n_blk - 1) * blk)
    t_counts = {p: max(1, min(n_blk, int(math.ceil(p * n_blk)))) for p in fracs}
    t_20 = max(1, min(n_blk, int(math.ceil(0.20 * n_blk))))

    # SpargeAttn-style mean-pooled Q_blk, K_blk [R, H, T, D] + Cauchy-Schwarz deviation bounds.
    q_pad = F.pad(qf, (0, 0, 0, pad), value=0.0) if pad else qf
    k_pad = F.pad(kf, (0, 0, 0, pad), value=0.0) if pad else kf
    q_blks = q_pad.view(r_tot, heads, n_blk, blk, dim)
    k_blks = k_pad.view(r_tot, heads, n_blk, blk, dim)
    q_mean = q_blks.sum(dim=3) / blk_lens.view(1, 1, n_blk, 1)  # [R, H, T, D]
    k_mean = k_blks.sum(dim=3) / blk_lens.view(1, 1, n_blk, 1)  # [R, H, T, D]

    valid_in_blk = torch.ones((n_blk, blk), device=dev, dtype=torch.bool)
    if pad:
        valid_in_blk[-1, int(blk_lens[-1].item()) :] = False
    vm_blk = valid_in_blk.view(1, 1, n_blk, blk)

    q_dev = torch.linalg.vector_norm(q_blks - q_mean.unsqueeze(3), dim=-1).masked_fill(~vm_blk, 0.0).amax(dim=-1)
    k_dev = torch.linalg.vector_norm(k_blks - k_mean.unsqueeze(3), dim=-1).masked_fill(~vm_blk, 0.0).amax(dim=-1)
    q_mean_norm = torch.linalg.vector_norm(q_mean, dim=-1)
    k_mean_norm = torch.linalg.vector_norm(k_mean, dim=-1)
    del q_pad, k_pad, q_blks, k_blks

    # Accumulators (chunked over R and query blocks).
    k_need_90 = torch.empty((r_tot, heads, n_val), device="cpu", dtype=torch.int32)
    k_need_95 = torch.empty((r_tot, heads, n_val), device="cpu", dtype=torch.int32)
    k_need_99 = torch.empty((r_tot, heads, n_val), device="cpu", dtype=torch.int32)
    ent_sum = 0.0
    total_rows = float(r_tot * heads * n_val)
    log_n = math.log(float(n_val)) if n_val > 1 else 1.0

    bias_only_sum: dict[float, float] = {p: 0.0 for p in fracs}
    blk_oracle_sum: dict[float, float] = {p: 0.0 for p in fracs}
    blk_bmax_sum: dict[float, float] = {p: 0.0 for p in fracs}
    blk_coarse_sum: dict[float, float] = {p: 0.0 for p in fracs}
    blk_bound_sum: dict[float, float] = {p: 0.0 for p in fracs}

    oracle_top20_mask_out: torch.Tensor | None = (
        torch.zeros((r_tot, heads, n_blk, n_blk), device="cpu", dtype=torch.bool) if return_top20_masks else None
    )
    need_cur_oracle_mask = return_top20_masks or (ref_pass0_masks is not None and "oracle_top20_mask" in ref_pass0_masks)
    cur_oracle_top20: torch.Tensor | None = (
        torch.zeros((r_tot, heads, n_blk, n_blk), device="cpu", dtype=torch.bool) if need_cur_oracle_mask else None
    )

    ref_bmax_mask: torch.Tensor | None = None
    ref_oracle_mask: torch.Tensor | None = None
    ref_bmax_recall_sum = 0.0
    ref_oracle_recall_sum = 0.0
    if ref_pass0_masks is not None:
        if "bmax_top20_mask" in ref_pass0_masks and tuple(ref_pass0_masks["bmax_top20_mask"].shape) == (
            heads,
            n_blk,
            n_blk,
        ):
            ref_bmax_mask = ref_pass0_masks["bmax_top20_mask"].to(device=dev, dtype=torch.bool)
        if "oracle_top20_mask" in ref_pass0_masks and tuple(ref_pass0_masks["oracle_top20_mask"].shape) == (
            r_tot,
            heads,
            n_blk,
            n_blk,
        ):
            ref_oracle_mask = ref_pass0_masks["oracle_top20_mask"].to(device=dev, dtype=torch.bool)

    r_step = max(1, int(r_chunk))
    qb_step = max(1, int(q_chunk_blocks))

    for r0 in range(0, r_tot, r_step):
        r1 = min(r0 + r_step, r_tot)
        rb = r1 - r0

        # Coarse block scores [rb, H, T, T] (mean-pooled QK + B_blk_max, plus Cauchy-Schwarz upper bound).
        s_qk_mean = torch.einsum("rhqd,rhkd->rhqk", q_mean[r0:r1], k_mean[r0:r1]) * scale
        s_coarse = s_qk_mean + b_blk_max[None]
        s_bound = s_coarse + (
            q_dev[r0:r1, :, :, None] * k_mean_norm[r0:r1, :, None, :]
            + q_mean_norm[r0:r1, :, :, None] * k_dev[r0:r1, :, None, :]
            + q_dev[r0:r1, :, :, None] * k_dev[r0:r1, :, None, :]
        ) * scale
        coarse_order = torch.argsort(s_coarse, dim=-1, descending=True)  # [rb, H, T, T]
        bound_order = torch.argsort(s_bound, dim=-1, descending=True)  # [rb, H, T, T]
        del s_qk_mean, s_coarse, s_bound

        for jb0 in range(0, n_blk, qb_step):
            jb1 = min(jb0 + qb_step, n_blk)
            j0 = jb0 * blk
            j1 = min(jb1 * blk, n_val)
            jb_rows = j1 - j0
            jb_cnt = jb1 - jb0

            logits = torch.einsum("rhqd,rhkd->rhqk", qf[r0:r1, :, j0:j1], kf[r0:r1]) * scale
            logits.add_(bf[None, :, j0:j1, :])
            probs = torch.softmax(logits, dim=-1)
            del logits

            # 1. Exact k_frac_90 / 95 / 99 & normalized entropy.
            ent_chunk = -(probs * torch.log(probs.clamp_min(1e-30))).sum(dim=-1)
            ent_sum += float(ent_chunk.sum(dtype=torch.float64).item())
            del ent_chunk

            p_sorted = torch.sort(probs, dim=-1, descending=True).values
            p_cum = torch.cumsum(p_sorted, dim=-1)
            del p_sorted
            k90 = ((p_cum < (0.90 - 1e-7)).sum(dim=-1) + 1).clamp(max=n_val).to(torch.int32)
            k95 = ((p_cum < (0.95 - 1e-7)).sum(dim=-1) + 1).clamp(max=n_val).to(torch.int32)
            k99 = ((p_cum < (0.99 - 1e-7)).sum(dim=-1) + 1).clamp(max=n_val).to(torch.int32)
            k_need_90[r0:r1, :, j0:j1].copy_(k90.cpu())
            k_need_95[r0:r1, :, j0:j1].copy_(k95.cpu())
            k_need_99[r0:r1, :, j0:j1].copy_(k99.cpu())
            del p_cum, k90, k95, k99

            # 2. Bias-only per-token key recall.
            idx_b = bias_top_idx[None, :, j0:j1, :].expand(rb, heads, jb_rows, k_max)
            b_gath = torch.gather(probs, dim=-1, index=idx_b)
            b_cum = torch.cumsum(b_gath, dim=-1)
            for p in fracs:
                kp = k_counts[p]
                bias_only_sum[p] += float(b_cum[..., kp - 1].sum(dtype=torch.float64).item())
            del idx_b, b_gath, b_cum

            # 3. 64x64 block probability mass [rb, H, jb_cnt, T] (weighted by valid query count in each block).
            pad_q = jb_cnt * blk - jb_rows
            p_pad = F.pad(probs, (0, pad, 0, pad_q), value=0.0) if (pad or pad_q) else probs
            del probs
            # Sum over both query rows in block and key cols in block => total mass contributed by this query block.
            # Note: summing (rather than dividing by q_len and re-multiplying by q_len) weights every valid query
            # row equally so dividing by total_rows gives exact per-query probability mass!
            blk_mass_sum = p_pad.view(rb, heads, jb_cnt, blk, n_blk, blk).sum(dim=(3, 5))  # [rb, H, jb_cnt, T]
            del p_pad

            # Oracle block recall + top-20% exact block mask.
            ora_order = torch.argsort(blk_mass_sum, dim=-1, descending=True)
            ora_sorted = torch.gather(blk_mass_sum, dim=-1, index=ora_order)
            ora_cum = torch.cumsum(ora_sorted, dim=-1)
            for p in fracs:
                tp = t_counts[p]
                blk_oracle_sum[p] += float(ora_cum[..., tp - 1].sum(dtype=torch.float64).item())
            if cur_oracle_top20 is not None:
                m_ora = torch.zeros_like(blk_mass_sum, dtype=torch.bool)
                m_ora.scatter_(-1, ora_order[..., :t_20], True)
                cur_oracle_top20[r0:r1, :, jb0:jb1, :].copy_(m_ora.cpu())
                del m_ora
            del ora_order, ora_sorted, ora_cum

            # Block bias-max recall.
            bm_ord = b_blk_order[None, :, jb0:jb1, :].expand(rb, heads, jb_cnt, n_blk)
            bm_cum = torch.cumsum(torch.gather(blk_mass_sum, dim=-1, index=bm_ord), dim=-1)
            for p in fracs:
                tp = t_counts[p]
                blk_bmax_sum[p] += float(bm_cum[..., tp - 1].sum(dtype=torch.float64).item())
            del bm_ord, bm_cum

            # Coarse Q_blk K_blk^T + B_blk_max recall.
            c_ord = coarse_order[:, :, jb0:jb1, :]
            c_cum = torch.cumsum(torch.gather(blk_mass_sum, dim=-1, index=c_ord), dim=-1)
            for p in fracs:
                tp = t_counts[p]
                blk_coarse_sum[p] += float(c_cum[..., tp - 1].sum(dtype=torch.float64).item())
            del c_ord, c_cum

            # Cauchy-Schwarz upper-bound coarse recall.
            bd_ord = bound_order[:, :, jb0:jb1, :]
            bd_cum = torch.cumsum(torch.gather(blk_mass_sum, dim=-1, index=bd_ord), dim=-1)
            for p in fracs:
                tp = t_counts[p]
                blk_bound_sum[p] += float(bd_cum[..., tp - 1].sum(dtype=torch.float64).item())
            del bd_ord, bd_cum

            # Cross-recycle pass-0 mask evaluation on pass-last.
            if ref_bmax_mask is not None:
                rm = ref_bmax_mask[None, :, jb0:jb1, :].expand_as(blk_mass_sum)
                ref_bmax_recall_sum += float(torch.where(rm, blk_mass_sum, 0.0).sum(dtype=torch.float64).item())
            if ref_oracle_mask is not None:
                rm_o = ref_oracle_mask[r0:r1, :, jb0:jb1, :]
                ref_oracle_recall_sum += float(torch.where(rm_o, blk_mass_sum, 0.0).sum(dtype=torch.float64).item())
            del blk_mass_sum

        del coarse_order, bound_order

    bmax_top20_mask = torch.zeros((heads, n_blk, n_blk), device=dev, dtype=torch.bool)
    bmax_top20_mask.scatter_(-1, b_blk_order[..., :t_20], True)
    bmax_top20_cpu = bmax_top20_mask.cpu()
    if oracle_top20_mask_out is not None and cur_oracle_top20 is not None:
        oracle_top20_mask_out.copy_(cur_oracle_top20)

    def _k_stats(k_int: torch.Tensor) -> dict[str, float]:
        frac = k_int.to(torch.float32) / float(n_val)
        return {
            "mean": round(float(frac.mean().item()), 6),
            "median": round(float(frac.median().item()), 6),
        }

    out: dict[str, Any] = {
        "n_valid": n_val,
        "sample_rows": r_tot,
        "heads": heads,
        "block_size": blk,
        "num_blocks": n_blk,
        "k_frac_90": _k_stats(k_need_90),
        "k_frac_95": _k_stats(k_need_95),
        "k_frac_99": _k_stats(k_need_99),
        "norm_entropy": round((ent_sum / total_rows) / log_n, 6),
        "bias_only_recall": {_frac_key(p): round(min(1.0, bias_only_sum[p] / total_rows), 6) for p in fracs},
        "block_oracle_recall": {_frac_key(p): round(min(1.0, blk_oracle_sum[p] / total_rows), 6) for p in fracs},
        "block_bias_max_recall": {_frac_key(p): round(min(1.0, blk_bmax_sum[p] / total_rows), 6) for p in fracs},
        "block_coarse_qkb_recall": {_frac_key(p): round(min(1.0, blk_coarse_sum[p] / total_rows), 6) for p in fracs},
        "block_coarse_qkb_bound_recall": {
            _frac_key(p): round(min(1.0, blk_bound_sum[p] / total_rows), 6) for p in fracs
        },
    }

    if ref_pass0_masks is not None:
        xrec: dict[str, Any] = {}
        if ref_bmax_mask is not None:
            ref_b_cpu = ref_pass0_masks["bmax_top20_mask"].to(dtype=torch.bool, device="cpu")
            xrec["bmax_top20_jaccard"] = round(gate90._bool_jaccard(ref_b_cpu, bmax_top20_cpu), 6)
            xrec["bmax_top20_recall_on_last"] = round(min(1.0, ref_bmax_recall_sum / total_rows), 6)
        if ref_oracle_mask is not None and cur_oracle_top20 is not None:
            ref_o_cpu = ref_pass0_masks["oracle_top20_mask"].to(dtype=torch.bool, device="cpu")
            xrec["oracle_top20_jaccard"] = round(gate90._bool_jaccard(ref_o_cpu, cur_oracle_top20), 6)
            xrec["oracle_top20_recall_on_last"] = round(min(1.0, ref_oracle_recall_sum / total_rows), 6)
        out["cross_recycle_pass0_to_last"] = xrec

    if return_top20_masks:
        out["_top20_masks"] = {
            "bmax_top20_mask": bmax_top20_cpu,
            "oracle_top20_mask": oracle_top20_mask_out,
        }
    return out


def diagnose_stagea_triattn(summary: Mapping[str, Any]) -> dict[str, Any]:
    """Classify Stage A TriAttn sparsity verdict from aggregated or single-observation metrics.

    Rules:
      - ``GO_SPARSE_TRIATTN`` if median ``block_bias_max_recall[0.20] >= 0.97`` or
        ``block_coarse_qkb_recall[0.20] >= 0.97`` or ``bias_only_recall[0.20] >= 0.97``.
      - ``STOP_SPARSE_TRIATTN_DENSE`` if median ``k_frac_95 > 0.50``.
      - ``SELECTIVE_NEEDS_FINE_ROUTING`` otherwise.
    """
    k95_raw = summary.get("k_frac_95_median", summary.get("k_frac_95"))
    if isinstance(k95_raw, Mapping):
        k95_med = float(k95_raw.get("median", k95_raw.get("mean", 1.0)))
    elif k95_raw is not None:
        k95_med = float(k95_raw)
    else:
        k95_med = 1.0

    bmax20 = _lookup_recall(
        summary.get("block_bias_max_recall_median", summary.get("block_bias_max_recall") or {}), 0.20
    )
    coarse20 = _lookup_recall(
        summary.get("block_coarse_qkb_recall_median", summary.get("block_coarse_qkb_recall") or {}), 0.20
    )
    bias20 = _lookup_recall(summary.get("bias_only_recall_median", summary.get("bias_only_recall") or {}), 0.20)

    best_route = max(v for v in (bmax20, coarse20, bias20) if v is not None) if any(
        v is not None for v in (bmax20, coarse20, bias20)
    ) else 0.0

    if (bmax20 is not None and bmax20 >= 0.97) or (coarse20 is not None and coarse20 >= 0.97) or (
        bias20 is not None and bias20 >= 0.97
    ):
        verdict = "GO_SPARSE_TRIATTN"
        go = True
        reason = (
            f"Top-20% routing captures >=97% exact TriAttn softmax mass "
            f"(block_bias_max={bmax20}, block_coarse_qkb={coarse20}, bias_only={bias20})"
        )
    elif k95_med > 0.50:
        verdict = "STOP_SPARSE_TRIATTN_DENSE"
        go = False
        reason = f"Softmax is diffuse (median k_frac_95={k95_med:.4f} > 0.50); sparse TriAttn cannot reach 3x safely"
    else:
        verdict = "SELECTIVE_NEEDS_FINE_ROUTING"
        go = False
        reason = (
            f"Softmax is selective (median k_frac_95={k95_med:.4f} <= 0.50) but top-20% coarse/bias routing "
            f"reaches only {best_route:.4f} < 0.97"
        )

    return {
        "verdict": verdict,
        "go": go,
        "k_frac_95_median": round(k95_med, 6),
        "block_bias_max_recall_20": None if bmax20 is None else round(bmax20, 6),
        "block_coarse_qkb_recall_20": None if coarse20 is None else round(coarse20, 6),
        "bias_only_recall_20": None if bias20 is None else round(bias20, 6),
        "reason": reason,
    }


def compute_amdahl_projections(exclusive_s: Mapping[str, float]) -> dict[str, Any]:
    """Compute transparent Amdahl E2E speedup projections under measured Blackwell op rates."""
    total = float(sum(float(v) for v in exclusive_s.values()))
    if total <= 0.0:
        return {"total_e2e_s": 0.0, "group_shares_pct": {}, "scenarios": {}}

    triattn_s = float(exclusive_s.get("trunk_triattn_start", 0.0)) + float(exclusive_s.get("trunk_triattn_end", 0.0))
    trunk_gemm_s = (
        float(exclusive_s.get("trunk_trimul_out", 0.0))
        + float(exclusive_s.get("trunk_trimul_in", 0.0))
        + float(exclusive_s.get("trunk_pair_transition", 0.0))
        + float(exclusive_s.get("trunk_single_transition", 0.0))
        + float(exclusive_s.get("trunk_msa_opm", 0.0))
        + float(exclusive_s.get("trunk_msa_transition", 0.0))
    )
    trunk_other_attn_s = float(exclusive_s.get("trunk_single_attn", 0.0)) + float(exclusive_s.get("trunk_msa_attn", 0.0))
    trunk_other_s = float(exclusive_s.get("trunk_other", 0.0))
    trunk_total_s = triattn_s + trunk_gemm_s + trunk_other_attn_s + trunk_other_s

    diff_gemm_s = float(exclusive_s.get("diff_token_mlp_linear", 0.0)) + float(exclusive_s.get("diff_atom_enc_dec", 0.0))
    diff_attn_s = float(exclusive_s.get("diff_token_attn", 0.0))
    diff_static_other_s = float(exclusive_s.get("diff_static_cond", 0.0)) + float(exclusive_s.get("diff_other", 0.0))
    diff_total_s = diff_gemm_s + diff_attn_s + diff_static_other_s
    heads_s = float(exclusive_s.get("heads_total", 0.0))

    def _speedup(
        *,
        trunk_gemm_r: float = 1.0,
        trunk_gemm_cov: float = 1.0,
        diff_gemm_r: float = 1.0,
        diff_gemm_cov: float = 1.0,
        triattn_r: float = 1.0,
        triattn_cov: float = 1.0,
    ) -> float:
        t_tg = trunk_gemm_s * ((1.0 - trunk_gemm_cov) + trunk_gemm_cov / trunk_gemm_r)
        t_dg = diff_gemm_s * ((1.0 - diff_gemm_cov) + diff_gemm_cov / diff_gemm_r)
        t_ta = triattn_s * ((1.0 - triattn_cov) + triattn_cov / triattn_r)
        t_rest = trunk_other_attn_s + trunk_other_s + diff_attn_s + diff_static_other_s + heads_s
        t_new = t_tg + t_dg + t_ta + t_rest
        return round(total / max(t_new, 1e-12), 4)

    def _pct(x: float) -> float:
        return round(100.0 * x / total, 2)

    return {
        "total_e2e_s": round(total, 4),
        "group_shares_pct": {
            "trunk_total_pct": _pct(trunk_total_s),
            "trunk_triattn_pct": _pct(triattn_s),
            "trunk_gemms_pct": _pct(trunk_gemm_s),
            "diff_total_pct": _pct(diff_total_s),
            "diff_gemms_pct": _pct(diff_gemm_s),
            "diff_token_attn_pct": _pct(diff_attn_s),
            "heads_total_pct": _pct(heads_s),
        },
        "scenarios": {
            "nvfp4_trunk_gemms_1p8x": _speedup(trunk_gemm_r=1.8),
            "nvfp4_trunk_gemms_2p0x": _speedup(trunk_gemm_r=2.0),
            "nvfp4_all_gemms_1p8x_fp8_triattn_1p25x": _speedup(trunk_gemm_r=1.8, diff_gemm_r=1.8, triattn_r=1.25),
            "nvfp4_all_gemms_2p0x_fp8_triattn_1p25x": _speedup(trunk_gemm_r=2.0, diff_gemm_r=2.0, triattn_r=1.25),
            "nvfp4_all_gemms_1p8x_sparse_triattn_3p0x": _speedup(trunk_gemm_r=1.8, diff_gemm_r=1.8, triattn_r=3.0),
            "nvfp4_all_gemms_2p0x_sparse_triattn_3p0x": _speedup(trunk_gemm_r=2.0, diff_gemm_r=2.0, triattn_r=3.0),
            "traj_depth80_noise16_nvfp4_1p9x_fp8_triattn_1p25x": _speedup(
                trunk_gemm_r=1.9, trunk_gemm_cov=0.80, diff_gemm_r=1.9, diff_gemm_cov=0.66, triattn_r=1.25, triattn_cov=0.80
            ),
            "traj_depth80_noise16_nvfp4_1p9x_sparse_triattn_3p0x": _speedup(
                trunk_gemm_r=1.9, trunk_gemm_cov=0.80, diff_gemm_r=1.9, diff_gemm_cov=0.66, triattn_r=3.0, triattn_cov=0.80
            ),
        },
    }


def _extract_valid_triattn_qkb(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    transpose: bool,
    conventions: Any,
    sample_rows: int,
    bias_row_chunk: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, int] | None:
    """Read-only projection of ``(Q, K, B)`` on valid tokens for ``R`` evenly spaced outer rows."""
    dev = act.device
    pm = pair_mask.to(device=dev)
    pm_bool = pm if pm.dtype == torch.bool else (pm > 0.5)
    m1d = pm_bool.diagonal()
    if not bool(m1d.any()):
        m1d = pm_bool.any(dim=1)
    valid_idx = torch.nonzero(m1d, as_tuple=False).squeeze(-1)
    n_valid = int(valid_idx.numel())
    if n_valid == 0:
        return None

    r_cnt = max(1, min(int(sample_rows), n_valid))
    if r_cnt == 1:
        pos = torch.tensor([0], device=dev, dtype=torch.long)
    else:
        pos = torch.tensor([(i * (n_valid - 1)) // (r_cnt - 1) for i in range(r_cnt)], device=dev, dtype=torch.long)
    outer_idx = valid_idx[pos]

    fv = bool(conventions.triangle_attention_fast_variance)
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    # 1. Shared bias [H, N_valid, N_valid] from untransposed act (chunked over rows for low VRAM).
    bias_valid = torch.empty((heads, n_valid, n_valid), device=dev, dtype=torch.float32)
    w_bias_t = w.pair_bias.to(device=dev, dtype=act.dtype)
    ln_s = w.norm_scale.to(device=dev)
    ln_o = w.norm_offset.to(device=dev)
    for v0 in range(0, n_valid, bias_row_chunk):
        v1 = min(v0 + bias_row_chunk, n_valid)
        r_ids = valid_idx[v0:v1]
        sub = act.index_select(0, r_ids).index_select(1, valid_idx)
        xn = layer_norm(sub, ln_s, ln_o, fast_variance=fv)
        b_sub = linear(xn, w_bias_t).to(torch.float32)  # [vr, N_valid, H]
        bias_valid[:, v0:v1, :] = b_sub.permute(2, 0, 1)
        del sub, xn, b_sub

    if transpose and not bool(conventions.bias_from_untransposed):
        bias_valid = bias_valid.transpose(-1, -2).contiguous()

    # 2. Sampled Q, K [R, H, N_valid, D] respecting starting-node vs ending-node transpose orientation.
    if transpose:
        # Ending node: outer axis is column (dim 1), inner attention axis is row (dim 0).
        rows_v = act.index_select(1, outer_idx).index_select(0, valid_idx).transpose(0, 1).contiguous()
    else:
        # Starting node: outer axis is row (dim 0), inner attention axis is column (dim 1).
        rows_v = act.index_select(0, outer_idx).index_select(1, valid_idx).contiguous()

    xn_r = layer_norm(rows_v, ln_s, ln_o, fast_variance=fv)
    q = linear(xn_r, w.q.to(device=dev, dtype=act.dtype)).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    k = linear(xn_r, w.k.to(device=dev, dtype=act.dtype)).unflatten(-1, (heads, dim)).permute(0, 2, 1, 3).contiguous()
    del rows_v, xn_r
    return q, k, bias_valid, n_valid


def summarize_stagea_observations(observations: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Aggregate Stage A TriAttn sparsity observations across sampled blocks, orientations, and passes."""
    if not observations:
        return {"num_observations": 0, "verdict": diagnose_stagea_triattn({})}

    def _med(vals: list[float]) -> float:
        return round(float(statistics.median(vals)), 6) if vals else 0.0

    def _mean(vals: list[float]) -> float:
        return round(float(sum(vals) / len(vals)), 6) if vals else 0.0

    k90_meds = [float(o["k_frac_90"]["median"]) for o in observations]
    k95_meds = [float(o["k_frac_95"]["median"]) for o in observations]
    k99_meds = [float(o["k_frac_99"]["median"]) for o in observations]
    ents = [float(o["norm_entropy"]) for o in observations]

    frac_keys = list((observations[0].get("bias_only_recall") or {}).keys())

    def _agg_recall(field: str) -> dict[str, float]:
        return {fk: _med([float(o[field][fk]) for o in observations if fk in o.get(field, {})]) for fk in frac_keys}

    xrec_obs = [o["cross_recycle_pass0_to_last"] for o in observations if o.get("cross_recycle_pass0_to_last")]
    xrec_summary: dict[str, Any] | None = None
    if xrec_obs:
        xrec_summary = {
            "count": len(xrec_obs),
            "bmax_top20_jaccard_median": _med(
                [float(x["bmax_top20_jaccard"]) for x in xrec_obs if "bmax_top20_jaccard" in x]
            ),
            "bmax_top20_recall_on_last_median": _med(
                [float(x["bmax_top20_recall_on_last"]) for x in xrec_obs if "bmax_top20_recall_on_last" in x]
            ),
            "oracle_top20_jaccard_median": _med(
                [float(x["oracle_top20_jaccard"]) for x in xrec_obs if "oracle_top20_jaccard" in x]
            ),
            "oracle_top20_recall_on_last_median": _med(
                [float(x["oracle_top20_recall_on_last"]) for x in xrec_obs if "oracle_top20_recall_on_last" in x]
            ),
        }

    summary = {
        "num_observations": len(observations),
        "k_frac_90_median": _med(k90_meds),
        "k_frac_95_median": _med(k95_meds),
        "k_frac_99_median": _med(k99_meds),
        "k_frac_95_mean": _mean([float(o["k_frac_95"]["mean"]) for o in observations]),
        "norm_entropy_median": _med(ents),
        "bias_only_recall_median": _agg_recall("bias_only_recall"),
        "block_oracle_recall_median": _agg_recall("block_oracle_recall"),
        "block_bias_max_recall_median": _agg_recall("block_bias_max_recall"),
        "block_coarse_qkb_recall_median": _agg_recall("block_coarse_qkb_recall"),
        "block_coarse_qkb_bound_recall_median": _agg_recall("block_coarse_qkb_bound_recall"),
        "cross_recycle_summary": xrec_summary,
    }
    summary["diagnosis"] = diagnose_stagea_triattn(summary)
    return summary


@contextlib.contextmanager
def patch_stagea_profile_and_triattn(
    *,
    model_name: str,
    timer: ExclusiveOpTimer,
    total_passes_expected: int,
    sample_rows: int,
    observations: list[dict[str, Any]],
    phase_state: dict[str, Any],
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Install Stage A non-interfering E2E exclusive sub-op timer + read-only TriAttn sparsity observer."""
    orig_pf_stack = trunk_gpu.pairformer_stack
    orig_msa_stack = trunk_gpu.msa_stack
    orig_msa_iter = trunk_gpu._msa_iteration
    orig_pair_updates = trunk_gpu.pair_updates
    orig_trimul = trunk_gpu.triangle_multiplication
    orig_triattn = trunk_gpu.triangle_attention
    orig_trans = trunk_gpu.transition
    orig_single_logits = trunk_gpu._single_pair_logits
    orig_single_attn = trunk_gpu.single_attention
    orig_opm = trunk_gpu.outer_product_mean
    orig_msa_attn = trunk_gpu.msa_attention

    state = {
        "pf_pass_idx": -1,
        "in_main_pf": False,
        "cur_pf_block": -1,
        "cur_pf_sample_blocks": set(),
        "in_pair_updates": False,
        "in_msa_iter": False,
        "in_diff_static": False,
        "in_diff_atom": False,
    }
    pass0_masks_cache: dict[tuple[int, str], dict[str, torch.Tensor]] = {}
    last_pass = max(0, int(total_passes_expected) - 1)

    def _in_trunk() -> bool:
        return phase_state.get("phase") == "trunk"

    def _in_diff() -> bool:
        return phase_state.get("phase") == "diffusion"

    @torch.no_grad()
    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        is_main = _in_trunk() and len(blocks) >= min_blocks
        if not is_main:
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )
        state["pf_pass_idx"] += 1
        state["in_main_pf"] = True
        state["cur_pf_sample_blocks"] = set(select_triattn_sample_blocks(len(blocks)))
        pair_w = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_w = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False)
        try:
            for b_idx, w in enumerate(blocks):
                state["cur_pf_block"] = b_idx
                pair_w, single_w = trunk_gpu._pairformer_iteration(
                    w, pair_w, pair_mask, single_w, seq_mask, policy, conventions, extra_logit_bias
                )
            return pair_w, single_w
        finally:
            state["in_main_pf"] = False
            state["cur_pf_block"] = -1

    def wrapped_msa_stack(*args, **kwargs):
        return orig_msa_stack(*args, **kwargs)

    def wrapped_msa_iter(*args, **kwargs):
        prev = state["in_msa_iter"]
        state["in_msa_iter"] = True
        try:
            return orig_msa_iter(*args, **kwargs)
        finally:
            state["in_msa_iter"] = prev

    def wrapped_pair_updates(*args, **kwargs):
        prev = state["in_pair_updates"]
        state["in_pair_updates"] = True
        try:
            return orig_pair_updates(*args, **kwargs)
        finally:
            state["in_pair_updates"] = prev

    def wrapped_trimul(w, act, pair_mask, *, outgoing: bool, policy, conventions):
        if _in_trunk():
            lbl = "trunk_trimul_out" if outgoing else "trunk_trimul_in"
            with timer.measure(lbl):
                return orig_trimul(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)
        return orig_trimul(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

    def wrapped_triattn(w, act, pair_mask, *, transpose: bool, policy, conventions):
        p_idx = int(state["pf_pass_idx"])
        b_idx = int(state["cur_pf_block"])
        should_observe = (
            state["in_main_pf"]
            and b_idx in state["cur_pf_sample_blocks"]
            and p_idx in (0, last_pass)
        )
        if should_observe:
            orient = "end" if transpose else "start"
            with timer.pause():
                extracted = _extract_valid_triattn_qkb(
                    act, pair_mask, w, transpose=transpose, conventions=conventions, sample_rows=sample_rows
                )
                if extracted is not None:
                    q_s, k_s, b_s, _ = extracted
                    need_save = p_idx == 0 and last_pass > 0
                    ref_masks = pass0_masks_cache.get((b_idx, orient)) if (p_idx == last_pass and last_pass > 0) else None
                    met = compute_triattn_sparsity_metrics(
                        q_s,
                        k_s,
                        b_s,
                        block_size=64,
                        top_fracs=DEFAULT_TOP_FRACS,
                        return_top20_masks=need_save,
                        ref_pass0_masks=ref_masks,
                    )
                    if need_save and "_top20_masks" in met:
                        pass0_masks_cache[(b_idx, orient)] = met.pop("_top20_masks")
                    met["pass_idx"] = p_idx
                    met["block_idx"] = b_idx
                    met["orientation"] = orient
                    observations.append(met)
                    del q_s, k_s, b_s

        if _in_trunk():
            lbl = "trunk_triattn_end" if transpose else "trunk_triattn_start"
            with timer.measure(lbl):
                return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)
        return orig_triattn(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    def wrapped_trans(w, act, policy, conventions, *, update_mask=None, band_rows=None):
        if _in_trunk():
            if state["in_pair_updates"]:
                lbl = "trunk_pair_transition"
            elif state["in_msa_iter"]:
                lbl = "trunk_msa_transition"
            else:
                lbl = "trunk_single_transition"
            with timer.measure(lbl):
                return orig_trans(w, act, policy, conventions, update_mask=update_mask, band_rows=band_rows)
        return orig_trans(w, act, policy, conventions, update_mask=update_mask, band_rows=band_rows)

    def wrapped_single_logits(*args, **kwargs):
        if _in_trunk():
            with timer.measure("trunk_single_attn"):
                return orig_single_logits(*args, **kwargs)
        return orig_single_logits(*args, **kwargs)

    def wrapped_single_attn(*args, **kwargs):
        if _in_trunk():
            with timer.measure("trunk_single_attn"):
                return orig_single_attn(*args, **kwargs)
        return orig_single_attn(*args, **kwargs)

    def wrapped_opm(*args, **kwargs):
        if _in_trunk():
            with timer.measure("trunk_msa_opm"):
                return orig_opm(*args, **kwargs)
        return orig_opm(*args, **kwargs)

    def wrapped_msa_attn(*args, **kwargs):
        if _in_trunk():
            with timer.measure("trunk_msa_attn"):
                return orig_msa_attn(*args, **kwargs)
        return orig_msa_attn(*args, **kwargs)

    patches: list[tuple[Any, str, Any]] = [
        (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
        (trunk_gpu, "msa_stack", wrapped_msa_stack),
        (trunk_gpu, "_msa_iteration", wrapped_msa_iter),
        (trunk_gpu, "pair_updates", wrapped_pair_updates),
        (trunk_gpu, "triangle_multiplication", wrapped_trimul),
        (trunk_gpu, "triangle_attention", wrapped_triattn),
        (trunk_gpu, "transition", wrapped_trans),
        (trunk_gpu, "_single_pair_logits", wrapped_single_logits),
        (trunk_gpu, "single_attention", wrapped_single_attn),
        (trunk_gpu, "outer_product_mean", wrapped_opm),
        (trunk_gpu, "msa_attention", wrapped_msa_attn),
    ]

    if model_name == "af3":
        orig_af3_static = af3_diff.diffusion_static
        orig_af3_pcond = af3_diff.pair_conditioning
        orig_af3_scond = af3_diff.single_conditioning
        orig_af3_enc = af3_diff.atom_cross_att_encoder
        orig_af3_dec = af3_diff.atom_cross_att_decoder
        orig_af3_sa = af3_diff.self_attention
        orig_af3_tb = af3_diff.transition_block
        orig_flash_sa = attention_ops.flash_self_attention

        def w_af3_static(*args, **kwargs):
            prev = state["in_diff_static"]
            state["in_diff_static"] = True
            try:
                with timer.measure("diff_static_cond"):
                    return orig_af3_static(*args, **kwargs)
            finally:
                state["in_diff_static"] = prev

        def w_af3_pcond(*args, **kwargs):
            if _in_diff() and not state["in_diff_static"]:
                with timer.measure("diff_static_cond"):
                    return orig_af3_pcond(*args, **kwargs)
            return orig_af3_pcond(*args, **kwargs)

        def w_af3_scond(*args, **kwargs):
            if _in_diff():
                with timer.measure("diff_token_mlp_linear"):
                    return orig_af3_scond(*args, **kwargs)
            return orig_af3_scond(*args, **kwargs)

        def w_af3_enc(*args, **kwargs):
            if _in_diff() and not state["in_diff_static"]:
                prev = state["in_diff_atom"]
                state["in_diff_atom"] = True
                try:
                    with timer.measure("diff_atom_enc_dec"):
                        return orig_af3_enc(*args, **kwargs)
                finally:
                    state["in_diff_atom"] = prev
            return orig_af3_enc(*args, **kwargs)

        def w_af3_dec(*args, **kwargs):
            if _in_diff() and not state["in_diff_static"]:
                prev = state["in_diff_atom"]
                state["in_diff_atom"] = True
                try:
                    with timer.measure("diff_atom_enc_dec"):
                        return orig_af3_dec(*args, **kwargs)
                finally:
                    state["in_diff_atom"] = prev
            return orig_af3_dec(*args, **kwargs)

        def w_af3_sa(*args, **kwargs):
            if _in_diff() and not state["in_diff_atom"] and not state["in_diff_static"]:
                # Outer self_attention is timed as diff_token_mlp_linear; inner flash_self_attention
                # deducts into diff_token_attn so GEMM projections and attention core split cleanly.
                lbl = "diff_token_attn" if kwargs.get("attention_backend") is None else "diff_token_mlp_linear"
                with timer.measure(lbl):
                    return orig_af3_sa(*args, **kwargs)
            return orig_af3_sa(*args, **kwargs)

        def w_af3_tb(*args, **kwargs):
            if _in_diff() and not state["in_diff_atom"] and not state["in_diff_static"]:
                with timer.measure("diff_token_mlp_linear"):
                    return orig_af3_tb(*args, **kwargs)
            return orig_af3_tb(*args, **kwargs)

        def w_flash_sa(*args, **kwargs):
            if _in_diff() and not state["in_diff_atom"] and not state["in_diff_static"]:
                with timer.measure("diff_token_attn"):
                    return orig_flash_sa(*args, **kwargs)
            return orig_flash_sa(*args, **kwargs)

        patches.extend(
            [
                (af3_diff, "diffusion_static", w_af3_static),
                (af3_diff, "pair_conditioning", w_af3_pcond),
                (af3_diff, "single_conditioning", w_af3_scond),
                (af3_diff, "atom_cross_att_encoder", w_af3_enc),
                (af3_diff, "atom_cross_att_decoder", w_af3_dec),
                (af3_diff, "self_attention", w_af3_sa),
                (af3_diff, "transition_block", w_af3_tb),
                (attention_ops, "flash_self_attention", w_flash_sa),
            ]
        )
    else:
        orig_b2_dcond = boltz2_dm.diffusion_conditioning
        orig_b2_sample = boltz2_dm.sample
        orig_b2_scond = boltz2_dm.single_conditioning
        orig_b2_enc = boltz2_dm.atom_attention_encoder
        orig_b2_dec = boltz2_dm.atom_attention_decoder
        orig_b2_dtl = boltz2_dm.diffusion_transformer_layer
        orig_b2_apb = boltz2_atom.attention_pair_bias
        orig_b2_adaln = boltz2_atom.adaln
        orig_b2_ctrans = boltz2_atom.conditioned_transition
        orig_b2_linear = boltz2_atom._linear
        orig_b2_dist = boltz2_model._distogram
        orig_b2_bfactor = boltz2_embedders.bfactor
        orig_b2_conf = boltz2_heads.confidence

        def w_b2_dcond(*args, **kwargs):
            prev_p = phase_state.get("phase")
            prev_s = state["in_diff_static"]
            phase_state["phase"] = "diffusion"
            state["in_diff_static"] = True
            try:
                with timer.measure("diff_static_cond"):
                    return orig_b2_dcond(*args, **kwargs)
            finally:
                state["in_diff_static"] = prev_s
                phase_state["phase"] = prev_p

        def w_b2_sample(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "diffusion"
            try:
                with timer.measure("diff_other"):
                    return orig_b2_sample(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        def w_b2_scond(*args, **kwargs):
            if _in_diff() and not state["in_diff_static"]:
                with timer.measure("diff_token_mlp_linear"):
                    return orig_b2_scond(*args, **kwargs)
            return orig_b2_scond(*args, **kwargs)

        def w_b2_enc(*args, **kwargs):
            if _in_diff() and not state["in_diff_static"]:
                prev = state["in_diff_atom"]
                state["in_diff_atom"] = True
                try:
                    with timer.measure("diff_atom_enc_dec"):
                        return orig_b2_enc(*args, **kwargs)
                finally:
                    state["in_diff_atom"] = prev
            return orig_b2_enc(*args, **kwargs)

        def w_b2_dec(*args, **kwargs):
            if _in_diff() and not state["in_diff_static"]:
                prev = state["in_diff_atom"]
                state["in_diff_atom"] = True
                try:
                    with timer.measure("diff_atom_enc_dec"):
                        return orig_b2_dec(*args, **kwargs)
                finally:
                    state["in_diff_atom"] = prev
            return orig_b2_dec(*args, **kwargs)

        def w_b2_dtl(*args, **kwargs):
            if _in_diff() and not state["in_diff_atom"] and not state["in_diff_static"]:
                with timer.measure("diff_token_mlp_linear"):
                    return orig_b2_dtl(*args, **kwargs)
            return orig_b2_dtl(*args, **kwargs)

        def w_b2_apb(*args, **kwargs):
            if _in_diff() and not state["in_diff_atom"] and not state["in_diff_static"]:
                with timer.measure("diff_token_attn"):
                    return orig_b2_apb(*args, **kwargs)
            return orig_b2_apb(*args, **kwargs)

        def w_b2_adaln(*args, **kwargs):
            if _in_diff() and not state["in_diff_atom"] and not state["in_diff_static"]:
                with timer.measure("diff_token_mlp_linear"):
                    return orig_b2_adaln(*args, **kwargs)
            return orig_b2_adaln(*args, **kwargs)

        def w_b2_ctrans(*args, **kwargs):
            if _in_diff() and not state["in_diff_atom"] and not state["in_diff_static"]:
                with timer.measure("diff_token_mlp_linear"):
                    return orig_b2_ctrans(*args, **kwargs)
            return orig_b2_ctrans(*args, **kwargs)

        def w_b2_linear(*args, **kwargs):
            # Deduct Q/K/V/G/O projections inside attention_pair_bias from diff_token_attn into diff_token_mlp_linear.
            if (
                _in_diff()
                and not state["in_diff_atom"]
                and not state["in_diff_static"]
                and timer._stack
                and timer._stack[-1][0] == "diff_token_attn"
            ):
                with timer.measure("diff_token_mlp_linear"):
                    return orig_b2_linear(*args, **kwargs)
            return orig_b2_linear(*args, **kwargs)

        def w_b2_dist(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "heads"
            try:
                with timer.measure("heads_total"):
                    return orig_b2_dist(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        def w_b2_bfactor(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "heads"
            try:
                with timer.measure("heads_total"):
                    return orig_b2_bfactor(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        def w_b2_conf(*args, **kwargs):
            prev_p = phase_state.get("phase")
            phase_state["phase"] = "heads"
            try:
                with timer.measure("heads_total"):
                    return orig_b2_conf(*args, **kwargs)
            finally:
                phase_state["phase"] = prev_p

        patches.extend(
            [
                (boltz2_dm, "diffusion_conditioning", w_b2_dcond),
                (boltz2_dm, "sample", w_b2_sample),
                (boltz2_dm, "single_conditioning", w_b2_scond),
                (boltz2_dm, "atom_attention_encoder", w_b2_enc),
                (boltz2_dm, "atom_attention_decoder", w_b2_dec),
                (boltz2_dm, "diffusion_transformer_layer", w_b2_dtl),
                (boltz2_atom, "attention_pair_bias", w_b2_apb),
                (boltz2_atom, "adaln", w_b2_adaln),
                (boltz2_atom, "conditioned_transition", w_b2_ctrans),
                (boltz2_atom, "_linear", w_b2_linear),
                (boltz2_model, "_distogram", w_b2_dist),
                (boltz2_embedders, "bfactor", w_b2_bfactor),
                (boltz2_heads, "confidence", w_b2_conf),
            ]
        )

    with _patched_attrs(patches):
        yield


# ------------------------------------------------------------------ Stage B: NVFP4 Compute Emulation


def should_nvfp4_linear(
    in_features: int,
    out_features: int,
    *,
    highest: bool = False,
    min_dim: int = NVFP4_GROUP,
) -> bool:
    """Return True when a linear layer qualifies for NVFP4 GEMM simulation (not ``highest`` and both dims >= 16)."""
    if highest:
        return False
    return int(in_features) >= int(min_dim) and int(out_features) >= int(min_dim)


@torch.no_grad()
def _quant_nvfp4_1x16_f32(
    x: torch.Tensor,
    *,
    global_amax: torch.Tensor | float | None = None,
    use_triton: bool = True,
) -> torch.Tensor:
    """Quantize/dequantize ``x[..., K]`` along the last axis in NVFP4 (1x16 E2M1 + UE4M3), returning FP32."""
    if x.numel() == 0:
        return x.to(torch.float32)
    orig_k = int(x.shape[-1])
    if (
        use_triton
        and global_amax is None
        and x.is_cuda
        and gate71._ensure_triton_fp4_verified(x.device)
    ):
        xp, orig_n = gate71._pad_last_contiguous(x, NVFP4_GROUP)
        dst = torch.empty(xp.shape, device=x.device, dtype=torch.float32)
        gate71._launch_triton_nvfp4_raw(xp, group_size=NVFP4_GROUP, per_channel=False, out=dst)
        return dst[..., :orig_n] if orig_n != xp.shape[-1] else dst
    dq = gate90.nvfp4_e2m1_quantize_1x16(
        x, stochastic=False, global_amax=global_amax, use_e4m3_scale=True, return_step=False
    )
    assert isinstance(dq, torch.Tensor)
    return dq[..., :orig_k] if dq.shape[-1] != orig_k else dq


@torch.no_grad()
def nvfp4_linear_fakequant(
    x: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    *,
    num_input_dims: int = 1,
    transpose_weight: bool = False,
    highest: bool = False,
    min_dim: int = NVFP4_GROUP,
    row_chunk: int = 131072,
    use_triton: bool = True,
) -> torch.Tensor:
    """Simulate NVFP4 ``1x16`` E2M1 + UE4M3 GEMM along reduction axis ``K`` with FP32 accumulation.

    Skips ``highest=True``, ``num_input_dims == 0``, and tiny layers with ``K < min_dim`` or
    ``N_out < min_dim``, falling back cleanly to exact :func:`src.kernels.primitives.linear`.
    Processes large ``M`` in chunks of ``row_chunk`` rows to keep temporary FP32 VRAM bounded.
    """
    if num_input_dims == 0:
        return linear(x, weight, bias, num_input_dims=0, transpose=transpose_weight, highest=highest)

    in_shape = tuple(int(s) for s in x.shape[x.ndim - num_input_dims :])
    k = math.prod(in_shape)
    lead = tuple(int(s) for s in x.shape[: x.ndim - num_input_dims])
    if transpose_weight:
        out_shape = tuple(int(s) for s in weight.shape[: weight.ndim - num_input_dims])
        if tuple(int(s) for s in weight.shape[weight.ndim - num_input_dims :]) != in_shape:
            raise ValueError(f"weight {tuple(weight.shape)} does not match input axes {in_shape}")
        n_out = math.prod(out_shape)
        w_nk = weight.reshape(n_out, k)
    else:
        out_shape = tuple(int(s) for s in weight.shape[num_input_dims:])
        if tuple(int(s) for s in weight.shape[:num_input_dims]) != in_shape:
            raise ValueError(f"weight {tuple(weight.shape)} does not match input axes {in_shape}")
        n_out = math.prod(out_shape)
        w_nk = weight.reshape(k, n_out).transpose(0, 1)

    if not should_nvfp4_linear(k, n_out, highest=highest, min_dim=min_dim) or x.numel() == 0:
        return linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose_weight, highest=highest)

    orig_dtype = x.dtype
    w_q_t = _quant_nvfp4_1x16_f32(w_nk.to(device=x.device).contiguous(), use_triton=use_triton).transpose(0, 1).contiguous()
    x_2d = x.reshape(-1, k)
    m = int(x_2d.shape[0])
    bias_f = None if bias is None else bias.to(device=x.device, dtype=torch.float32).reshape(n_out)

    if m <= row_chunk:
        x_q = _quant_nvfp4_1x16_f32(x_2d.contiguous(), use_triton=use_triton)
        out_2d = torch.matmul(x_q, w_q_t)
        if bias_f is not None:
            out_2d = out_2d + bias_f
        return out_2d.to(orig_dtype).reshape(*lead, *out_shape)

    out_2d = torch.empty((m, n_out), device=x.device, dtype=orig_dtype)
    use_triton_eff = bool(use_triton and x.is_cuda and gate71._ensure_triton_fp4_verified(x.device))
    gmax_x: torch.Tensor | None = None
    if not use_triton_eff:
        gmax_x = torch.zeros((), device=x.device, dtype=torch.float32)
        for m0 in range(0, m, row_chunk):
            m1 = min(m0 + row_chunk, m)
            gmax_x = torch.maximum(gmax_x, x_2d[m0:m1].float().abs().amax())
    for m0 in range(0, m, row_chunk):
        m1 = min(m0 + row_chunk, m)
        x_q = _quant_nvfp4_1x16_f32(x_2d[m0:m1].contiguous(), global_amax=gmax_x, use_triton=use_triton_eff)
        y_c = torch.matmul(x_q, w_q_t)
        if bias_f is not None:
            y_c = y_c + bias_f
        out_2d[m0:m1].copy_(y_c.to(orig_dtype))
        del x_q, y_c
    return out_2d.reshape(*lead, *out_shape)


@torch.no_grad()
def _nvfp4_linear_with_wq_t(
    x: torch.Tensor,
    w_q_t: torch.Tensor,
    bias_f: torch.Tensor | None = None,
    *,
    row_chunk: int = 131072,
    use_triton: bool = True,
) -> torch.Tensor:
    """Fast path of :func:`nvfp4_linear_fakequant` reusing a pre-quantized ``[K, N_out]`` FP32 weight."""
    orig_dtype = x.dtype
    k, n_out = int(w_q_t.shape[0]), int(w_q_t.shape[1])
    lead = x.shape[:-1]
    x_2d = x.reshape(-1, k)
    m = int(x_2d.shape[0])
    if m <= row_chunk:
        x_q = _quant_nvfp4_1x16_f32(x_2d.contiguous(), use_triton=use_triton)
        y = torch.matmul(x_q, w_q_t)
        if bias_f is not None:
            y = y + bias_f
        return y.to(orig_dtype).reshape(*lead, n_out)
    out_2d = torch.empty((m, n_out), device=x.device, dtype=orig_dtype)
    for m0 in range(0, m, row_chunk):
        m1 = min(m0 + row_chunk, m)
        x_q = _quant_nvfp4_1x16_f32(x_2d[m0:m1].contiguous(), use_triton=use_triton)
        y = torch.matmul(x_q, w_q_t)
        if bias_f is not None:
            y = y + bias_f
        out_2d[m0:m1].copy_(y.to(orig_dtype))
        del x_q, y
    return out_2d.reshape(*lead, n_out)


@torch.no_grad()
def nvfp4_gated_linear_unit_fakequant(
    x: torch.Tensor,
    weight: torch.Tensor,
    activation: str,
    *,
    min_dim: int = NVFP4_GROUP,
    use_triton: bool = True,
) -> tuple[torch.Tensor, int, int]:
    """NVFP4 fake-quant of ``primitives.gated_linear_unit(x, weight [K, 2, N], activation)``.

    Returns ``(output, nvfp4_gemm_calls, bf16_gemm_calls)``.
    """
    if weight.ndim != 3 or weight.shape[1] != 2:
        raise ValueError("GLU weights must have shape [K, 2, N]")
    k, _, n_out = (int(s) for s in weight.shape)
    if not should_nvfp4_linear(k, n_out, highest=False, min_dim=min_dim):
        return gated_linear_unit(x, weight, activation), 0, 2
    gate = nvfp4_linear_fakequant(x, weight[:, 0, :], min_dim=min_dim, use_triton=use_triton).float()
    proj = nvfp4_linear_fakequant(x, weight[:, 1, :], min_dim=min_dim, use_triton=use_triton).float()
    if activation == "swish":
        gate = F.silu(gate)
    elif activation == "sigmoid":
        gate = torch.sigmoid(gate)
    else:
        raise ValueError(f"unsupported GLU activation {activation!r}")
    return (gate * proj).to(x.dtype), 2, 0


# ------------------------------------------------------------------ NVFP4 Trunk Operations (Clean BF16 State Z)


@torch.no_grad()
def nvfp4_triangle_multiplication_all_gemms(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    outgoing: bool,
    band_rows: int | None,
    fast_variance: bool,
    telemetry: dict[str, int],
) -> torch.Tensor:
    """In-place ``act += TriMul(act)`` with NVFP4 fake-quant on ALL projections + contraction."""
    n, _, c = (int(s) for s in act.shape)
    dev = act.device
    dtype = act.dtype
    mask_t = pair_mask.to(device=dev, dtype=dtype)
    band = n if band_rows is None else min(int(band_rows), n)
    use_triton = act.is_cuda

    # Pre-quantize all 6 projection weight matrices along K=C once.
    w_ag_q = _quant_nvfp4_1x16_f32(w.w_gate[:, 0::2].to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_ap_q = _quant_nvfp4_1x16_f32(w.w_projection[:, 0::2].to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_bg_q = _quant_nvfp4_1x16_f32(w.w_gate[:, 1::2].to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_bp_q = _quant_nvfp4_1x16_f32(w.w_projection[:, 1::2].to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_out_q = _quant_nvfp4_1x16_f32(w.w_output.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_gating_q = _quant_nvfp4_1x16_f32(w.w_gating.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()

    def _quant_k_inplace(op: torch.Tensor, axis_k: int, c_chunk: int = 32) -> None:
        view = op if axis_k == 2 else op.transpose(1, 2)  # [C, Outer, K]
        for c0 in range(0, c, c_chunk):
            c1 = min(c0 + c_chunk, c)
            q_sub = gate79.quant_nvfp4_bulk(view[c0:c1].contiguous(), group_size=NVFP4_GROUP)
            view[c0:c1].copy_(q_sub)
            del q_sub

    axis_k = 2 if outgoing else 1

    # Stage 1: Build operand b [C, N, N] in row bands with NVFP4 projections, then quantize along K.
    b = torch.empty((c, n, n), device=dev, dtype=dtype)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        x_r = layer_norm(act[r0:r1], w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        x_q = _quant_nvfp4_1x16_f32(x_r.reshape(-1, c).contiguous(), use_triton=use_triton)
        bg = torch.matmul(x_q, w_bg_q)
        bp = torch.matmul(x_q, w_bp_q)
        del x_r, x_q
        b_band = (torch.sigmoid(bg) * bp).to(dtype).view(r1 - r0, n, c) * mask_t[r0:r1, :, None]
        b[:, r0:r1, :].copy_(b_band.permute(2, 0, 1))
        del bg, bp, b_band
    _quant_k_inplace(b, axis_k)

    # Stage 2 & 3: Stream bands for operand a, NVFP4 contraction, and NVFP4 output/gating epilogue.
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        rows = act[r0:r1] if outgoing else act[:, r0:r1]
        mask_rows = mask_t[r0:r1] if outgoing else mask_t[:, r0:r1]
        rb_h, rb_w = int(rows.shape[0]), int(rows.shape[1])

        x_r = layer_norm(rows, w.ln_scale, w.ln_offset, fast_variance=fast_variance)
        x_q = _quant_nvfp4_1x16_f32(x_r.reshape(-1, c).contiguous(), use_triton=use_triton)
        ag = torch.matmul(x_q, w_ag_q)
        ap = torch.matmul(x_q, w_ap_q)
        y_gate = torch.matmul(x_q, w_gating_q).view(rb_h, rb_w, c)
        del x_r, x_q

        a = ((torch.sigmoid(ag) * ap).to(dtype).view(rb_h, rb_w, c) * mask_rows[..., None]).permute(2, 0, 1).contiguous()
        del ag, ap
        _quant_k_inplace(a, axis_k)

        if outgoing:
            cij = torch.bmm(a, b.transpose(1, 2)) if act.is_cuda else torch.bmm(a.float(), b.float().transpose(1, 2)).to(dtype)
        else:
            cij = torch.bmm(b.transpose(1, 2), a) if act.is_cuda else torch.bmm(b.float().transpose(1, 2), a.float()).to(dtype)
        del a

        out_c = layer_norm(cij.permute(1, 2, 0).contiguous(), w.center_scale, w.center_offset, fast_variance=fast_variance)
        del cij
        y_out = _nvfp4_linear_with_wq_t(out_c, w_out_q, use_triton=use_triton)
        del out_c
        upd = (y_out.float() * torch.sigmoid(y_gate)).to(dtype)
        rows.add_(upd)
        del y_out, y_gate, upd

    del b
    telemetry["trunk_nvfp4_gemm_calls"] += 7  # b_gate, b_proj, a_gate, a_proj, contraction, output, gating
    return act


@torch.no_grad()
def nvfp4_fp8_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    transpose: bool,
    band_rows: int,
    backend: str,
    fast_variance: bool,
    key_mask_swapped: bool,
    bias_from_untransposed: bool,
    mask_mode: str,
    telemetry: dict[str, int],
) -> torch.Tensor:
    """In-place ``act += TriAttn(act)`` with NVFP4 ``q/k/v/g/o`` GEMMs + FP8 E4M3 attention core."""
    n, _, c = (int(s) for s in act.shape)
    dev = act.device
    dtype = act.dtype
    eff_backend = backend if act.is_cuda else "torch"
    use_triton = act.is_cuda

    attn = TriangleAttentionBands(
        pair_mask,
        w,
        dtype=dtype,
        backend=eff_backend,
        fast_variance=fast_variance,
        key_mask_swapped=key_mask_swapped,
        bias_from_untransposed=bias_from_untransposed,
        mask_mode=mask_mode,
    )
    bias = attn.new_bias(n, dev)
    w_bias_log2 = (w.pair_bias.float() * float(kconst.LOG2_E)).to(dtype).contiguous()
    layer_norm_linear(
        act,
        w.norm_scale,
        w.norm_offset,
        w_bias_log2,
        out=bias.permute(1, 2, 0),
        fast_variance=fast_variance,
        backend=eff_backend,
    )
    telemetry["trunk_bf16_gemm_calls"] += 1  # tiny [C, H=4] pair_bias projection
    bias_eff = bias.transpose(-1, -2).contiguous() if (transpose and not bias_from_untransposed) else bias
    if eff_backend == "cute":
        bias_eff = attn.prepare_bias(bias, transpose=transpose)
    km_bool = pair_mask.transpose(0, 1).to(torch.bool) if key_mask_swapped else pair_mask.to(torch.bool)
    if transpose and not key_mask_swapped:
        km_bool = km_bool.transpose(0, 1)
    km_bool = km_bool.contiguous()

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    wq_q = _quant_nvfp4_1x16_f32(w.q.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    wk_q = _quant_nvfp4_1x16_f32(w.k.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    wv_q = _quant_nvfp4_1x16_f32(w.v.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    wg_q = _quant_nvfp4_1x16_f32(w.gate.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    wo_q = _quant_nvfp4_1x16_f32(w.output.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_qkvg_q = torch.cat([wq_q, wk_q, wv_q, wg_q], dim=1).contiguous()

    def _by_head(t: torch.Tensor) -> torch.Tensor:
        u = t.unflatten(-1, (heads, dim))
        return u.permute(1, 2, 0, 3) if transpose else u.permute(0, 2, 1, 3)

    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        r1 = r0 + band
        rows = act[:, r0:r1] if transpose else act[r0:r1]
        xn = layer_norm(rows, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        proj = _nvfp4_linear_with_wq_t(xn, w_qkvg_q, use_triton=use_triton)
        del xn
        q, k, v, gate = proj.split(hd, dim=-1)
        out_bh = gate79.fp8_qkvp_flash_attention(
            _by_head(q),
            _by_head(k),
            _by_head(v),
            bias=bias_eff[None].expand(band, heads, n, n),
            key_mask=km_bool[r0:r1],
            mask_mode=mask_mode,
            bias_prescaled_log2=True,
            out_dtype=dtype,
            backend=eff_backend,
        )
        out_band = (
            out_bh.permute(2, 0, 1, 3).reshape(n, band, hd)
            if transpose
            else out_bh.permute(0, 2, 1, 3).reshape(band, n, hd)
        ).contiguous()
        gated = (out_band.float() * torch.sigmoid(gate.float())).to(dtype)
        upd = _nvfp4_linear_with_wq_t(gated, wo_q, use_triton=use_triton)
        rows.add_(upd)
        del proj, q, k, v, gate, out_bh, out_band, gated, upd

    del bias, bias_eff, attn
    telemetry["trunk_nvfp4_gemm_calls"] += 5  # q, k, v, gate, output
    telemetry["trunk_triattn_fp8_calls"] = telemetry.get("trunk_triattn_fp8_calls", 0) + 1
    return act


@torch.no_grad()
def nvfp4_transition_inplace(
    act: torch.Tensor,
    w: Any,
    *,
    fast_variance: bool,
    update_mask: torch.Tensor | None,
    band_rows: int | None,
    telemetry: dict[str, int],
    tel_key: str = "trunk_nvfp4_gemm_calls",
) -> torch.Tensor:
    """In-place ``act += Transition(act)`` with NVFP4 fake-quant on SwiGLU ``w1`` and ``w2`` GEMMs."""
    dev = act.device
    dtype = act.dtype
    use_triton = act.is_cuda
    w_gate_q = _quant_nvfp4_1x16_f32(w.glu[:, 0, :].to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_val_q = _quant_nvfp4_1x16_f32(w.glu[:, 1, :].to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_out_q = _quant_nvfp4_1x16_f32(w.output.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w1_q = torch.cat([w_gate_q, w_val_q], dim=1).contiguous()
    hidden = int(w_gate_q.shape[1])

    def _run_band(sub: torch.Tensor, mask_sub: torch.Tensor | None) -> None:
        xn = layer_norm(sub, w.norm_scale, w.norm_offset, fast_variance=fast_variance)
        gv = _nvfp4_linear_with_wq_t(xn, w1_q, use_triton=use_triton)
        del xn
        g, v = gv.split(hidden, dim=-1)
        h = (F.silu(g.float()) * v.float()).to(dtype)
        del gv, g, v
        upd = _nvfp4_linear_with_wq_t(h, w_out_q, use_triton=use_triton)
        del h
        if mask_sub is not None:
            upd = upd * mask_sub.unsqueeze(-1).to(dtype)
        sub.add_(upd)
        del upd

    if act.ndim >= 3:
        b_step = int(band_rows) if band_rows is not None else 64
        n0 = int(act.shape[0])
        for r0 in range(0, n0, b_step):
            r1 = min(r0 + b_step, n0)
            m_sub = None if update_mask is None else update_mask[r0:r1]
            _run_band(act[r0:r1], m_sub)
    else:
        _run_band(act, update_mask)

    telemetry[tel_key] += 3  # w1_gate, w1_val, w2_out
    return act


@torch.no_grad()
def nvfp4_single_attention_inplace(
    w: Any,
    single: torch.Tensor,
    seq_mask: torch.Tensor,
    pair_logits: torch.Tensor,
    policy: FastPolicy,
    conventions: Any,
    telemetry: dict[str, int],
) -> torch.Tensor:
    """In-place ``single += PairBiasAttention(single)`` with NVFP4 ``q/k/v/g/o`` GEMMs."""
    dev = single.device
    dtype = single.dtype
    eff_backend = policy.backend if single.is_cuda else "torch"
    use_triton = single.is_cuda
    heads = int(w.num_heads)
    hd = int(w.q.shape[1])
    dim = hd // heads

    xn = layer_norm(single, w.norm_scale, w.norm_offset, fast_variance=conventions.single_attention_fast_variance)
    q = nvfp4_linear_fakequant(xn, w.q, w.q_bias, use_triton=use_triton)
    k = nvfp4_linear_fakequant(xn, w.k, use_triton=use_triton)
    v = nvfp4_linear_fakequant(xn, w.v, use_triton=use_triton)
    gate = nvfp4_linear_fakequant(xn, w.gate, use_triton=use_triton)
    del xn

    by_head = lambda t: t.unflatten(-1, (heads, dim)).permute(1, 0, 2)[None]  # noqa: E731
    out = torch.empty((single.shape[0], hd), device=dev, dtype=dtype)
    flash_attention(
        by_head(q),
        by_head(k),
        by_head(v),
        bias=pair_logits[None],
        key_mask=seq_mask.to(torch.bool)[None],
        mask_mode="additive",
        mask_value=kconst.ADDITIVE_MASK_VALUE,
        backend=eff_backend,
        out=by_head(out),
    )
    gated = (out.float() * torch.sigmoid(gate.float())).to(dtype)
    upd = nvfp4_linear_fakequant(gated, w.output, use_triton=use_triton)
    single.add_(upd)
    telemetry["trunk_nvfp4_gemm_calls"] += 5
    return single


@torch.no_grad()
def nvfp4_single_pair_logits(
    w_block: Any,
    act: torch.Tensor,
    policy: FastPolicy,
    conventions: Any,
    telemetry: dict[str, int],
) -> torch.Tensor:
    """Compute ``single_pair_logits [H, N, N]`` using NVFP4 when ``H >= 16`` (else exact BF16)."""
    w_pl = w_block.single_pair_logits
    n = int(act.shape[0])
    h = int(w_pl.projection.shape[1])
    c = int(act.shape[-1])
    dtype = policy.single_track_dtype
    if not should_nvfp4_linear(c, h, highest=False):
        telemetry["trunk_bf16_gemm_calls"] += 1
        return trunk_gpu._single_pair_logits(w_block, act, policy, conventions)

    dev = act.device
    use_triton = act.is_cuda
    wq_t = _quant_nvfp4_1x16_f32(w_pl.projection.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    logits = torch.empty((h, n, int(act.shape[1])), device=dev, dtype=dtype)
    band = int(policy.band_rows)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        rows = act[r0:r1] if act.dtype == dtype else act[r0:r1].to(dtype)
        xn = layer_norm(rows, w_pl.norm_scale, w_pl.norm_offset, fast_variance=conventions.single_logits_fast_variance)
        part = _nvfp4_linear_with_wq_t(xn, wq_t, use_triton=use_triton)
        logits[:, r0:r1, :].copy_(part.permute(2, 0, 1))
        del rows, xn, part
    telemetry["trunk_nvfp4_gemm_calls"] += 1
    return logits


@torch.no_grad()
def nvfp4_outer_product_mean_inplace(
    w: Any,
    msa_act: torch.Tensor,
    msa_mask: torch.Tensor,
    pair_act: torch.Tensor,
    policy: FastPolicy,
    conventions: Any,
    telemetry: dict[str, int],
) -> torch.Tensor:
    """In-place ``pair_act += OuterProductMean(msa_act)`` with NVFP4 fake-quant on all OPM GEMMs."""
    num_seq, n = int(msa_act.shape[0]), int(msa_act.shape[1])
    num_left = int(w.left.shape[1])
    num_right = int(w.right.shape[1])
    dev = pair_act.device
    dtype = pair_act.dtype
    use_triton = pair_act.is_cuda
    fv = bool(conventions.outer_product_mean_fast_variance)
    norm_mode = str(conventions.outer_product_mean_normalization)
    band_rows = int(policy.band_rows)
    seq_chunk = msa_ops.resolve_seq_chunk(num_seq, n)

    mask = msa_mask.to(device=dev, dtype=dtype)
    w_left_q = _quant_nvfp4_1x16_f32(w.left.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_right_q = _quant_nvfp4_1x16_f32(w.right.to(dev).t().contiguous(), use_triton=use_triton).t().contiguous()
    w_out_2d = w.output.to(dev).reshape(num_left * num_right, -1)
    w_out_q = _quant_nvfp4_1x16_f32(w_out_2d.t().contiguous(), use_triton=use_triton).t().contiguous()
    b_out_f = w.output_bias.to(device=dev, dtype=torch.float32)

    left = torch.empty((num_seq, n, num_left), device=dev, dtype=dtype)
    right = torch.empty((num_seq, n, num_right), device=dev, dtype=dtype)
    for s0 in range(0, num_seq, seq_chunk):
        s1 = min(s0 + seq_chunk, num_seq)
        xn = layer_norm(msa_act[s0:s1], w.norm_scale, w.norm_offset, fast_variance=fv)
        mc = mask[s0:s1, :, None]
        left[s0:s1] = mc * _nvfp4_linear_with_wq_t(xn, w_left_q, use_triton=use_triton)
        right[s0:s1] = mc * _nvfp4_linear_with_wq_t(xn, w_right_q, use_triton=use_triton)
        del xn

    # Quantize outer-product contraction operands along S if S >= 16.
    if should_nvfp4_linear(num_seq, n * num_right):
        right_q_flat = _quant_nvfp4_1x16_f32(
            right.reshape(num_seq, -1).t().contiguous(), use_triton=use_triton
        ).t().contiguous()
        contraction_nvfp4 = True
    else:
        right_q_flat = right.reshape(num_seq, -1).float()
        contraction_nvfp4 = False
    del right

    for r0 in range(0, n, band_rows):
        r1 = min(r0 + band_rows, n)
        rb = r1 - r0
        l_band = left[:, r0:r1].reshape(num_seq, rb * num_left).t().contiguous()  # [rb * num_left, S]
        l_q = _quant_nvfp4_1x16_f32(l_band, use_triton=use_triton) if contraction_nvfp4 else l_band.float()
        outer = torch.matmul(l_q, right_q_flat).to(dtype)
        del l_band, l_q
        outer = outer.view(rb, num_left, n, num_right).permute(0, 2, 1, 3).reshape(rb * n, num_left * num_right)
        norm = mask[:, r0:r1].t() @ mask
        if norm_mode == "divide_then_bias":
            outer = outer / norm.clamp(min=OUTER_PRODUCT_MEAN_COUNT_FLOOR).reshape(rb * n, 1)
            upd = _nvfp4_linear_with_wq_t(outer, w_out_q, b_out_f, use_triton=use_triton).view(rb, n, -1)
            pair_act[r0:r1].add_(upd)
        else:
            out = _nvfp4_linear_with_wq_t(outer, w_out_q, b_out_f, use_triton=use_triton).view(rb, n, -1)
            pair_act[r0:r1].add_(out / (OUTER_PRODUCT_MEAN_EPS + norm[..., None]))
        del outer, norm

    del left, right_q_flat
    telemetry["trunk_nvfp4_gemm_calls"] += 4 if contraction_nvfp4 else 3
    if not contraction_nvfp4:
        telemetry["trunk_bf16_gemm_calls"] += 1
    return pair_act


@torch.no_grad()
def nvfp4_msa_attention(
    w: Any,
    msa_act: torch.Tensor,
    msa_mask: torch.Tensor,
    pair_act: torch.Tensor,
    pair_mask: torch.Tensor | None,
    policy: FastPolicy,
    conventions: Any,
    telemetry: dict[str, int],
    *,
    inplace: bool = False,
) -> torch.Tensor:
    """``MSAAttention`` with NVFP4 fake-quant on ``v``, ``gate``, and ``output`` GEMMs."""
    s, n = int(msa_act.shape[0]), int(msa_act.shape[1])
    eff_backend = policy.backend if msa_act.is_cuda else "torch"
    use_triton = msa_act.is_cuda
    fv = bool(conventions.msa_attention_fast_variance)
    mask_mode = str(conventions.msa_mask_mode)
    pair_mask_arg = conventions.msa_pair_mask(pair_mask)
    chunk = msa_ops.resolve_seq_chunk(s, n)

    logits = attention_ops.project_pair_logits(pair_act, w.pair_logits, backend=eff_backend, fast_variance=fv)
    telemetry["trunk_bf16_gemm_calls"] += 1  # tiny [Cz, H=8] pair logits
    if mask_mode == "max_additive":
        logits = logits + kconst.ADDITIVE_MASK_VALUE * (msa_mask.to(logits.dtype).amax(dim=0) - 1.0)
    else:
        assert pair_mask_arg is not None
        logits = logits + kconst.ADDITIVE_MASK_VALUE * (pair_mask_arg.to(logits.dtype) - 1.0)
    weights = torch.softmax(logits, dim=-1)
    del logits

    out = msa_act if inplace else None
    for s0 in range(0, s, chunk):
        s1 = min(s0 + chunk, s)
        xn = layer_norm(msa_act[s0:s1], w.norm_scale, w.norm_offset, fast_variance=fv)
        v = nvfp4_linear_fakequant(xn, w.v, use_triton=use_triton)
        v_avg = torch.einsum("hqk,bkhc->bqhc", weights, v)
        del v
        v_avg = v_avg.reshape(*v_avg.shape[:-2], -1)
        gate = nvfp4_linear_fakequant(xn, w.gate, use_triton=use_triton)
        del xn
        v_avg = (v_avg.float() * torch.sigmoid(gate.float())).to(msa_act.dtype)
        del gate
        upd = nvfp4_linear_fakequant(v_avg, w.output, use_triton=use_triton)
        del v_avg
        if inplace:
            msa_act[s0:s1].add_(upd)
        else:
            if out is None:
                out = torch.empty((s, n, upd.shape[-1]), device=upd.device, dtype=upd.dtype)
            out[s0:s1] = upd
        del upd
    telemetry["trunk_nvfp4_gemm_calls"] += 3  # v, gate, output
    return msa_act if inplace else (out if out is not None else torch.zeros_like(msa_act))


# ------------------------------------------------------------------ Stage B: Unified Trunk + Diffusion Patcher


def new_nvfp4_telemetry() -> dict[str, int]:
    return {
        "trunk_nvfp4_gemm_calls": 0,
        "trunk_bf16_gemm_calls": 0,
        "trunk_triattn_fp8_calls": 0,
        "trunk_pf_blocks_nvfp4": 0,
        "trunk_pf_blocks_bf16": 0,
        "trunk_msa_blocks_nvfp4": 0,
        "diff_nvfp4_gemm_calls": 0,
        "diff_bf16_gemm_calls": 0,
        "diff_steps_nvfp4": 0,
        "diff_steps_bf16": 0,
    }


def verify_arm_telemetry(arm: Gate92Arm, telemetry: Mapping[str, int]) -> None:
    """Assert that every expected NVFP4 / BF16 hook fired for ``arm`` (catch silent no-ops)."""
    if arm.is_ctrl:
        if int(telemetry.get("trunk_nvfp4_gemm_calls", 0)) != 0 or int(telemetry.get("diff_nvfp4_gemm_calls", 0)) != 0:
            raise RuntimeError(f"ctrl_bf16 recorded unexpected NVFP4 calls: {dict(telemetry)}")
        return

    if arm.trunk_nvfp4:
        if int(telemetry.get("trunk_nvfp4_gemm_calls", 0)) <= 0:
            raise RuntimeError(f"arm {arm.name!r} fired 0 trunk_nvfp4_gemm_calls: {dict(telemetry)}")
        if arm.trunk_depth_frac < 1.0 and int(telemetry.get("trunk_bf16_gemm_calls", 0)) <= 0:
            raise RuntimeError(f"arm {arm.name!r} fired 0 trunk_bf16_gemm_calls for late BF16 tail: {dict(telemetry)}")
    else:
        if int(telemetry.get("trunk_nvfp4_gemm_calls", 0)) != 0:
            raise RuntimeError(f"arm {arm.name!r} unexpectedly fired trunk_nvfp4_gemm_calls: {dict(telemetry)}")

    if arm.diff_nvfp4:
        if int(telemetry.get("diff_nvfp4_gemm_calls", 0)) <= 0:
            raise RuntimeError(f"arm {arm.name!r} fired 0 diff_nvfp4_gemm_calls: {dict(telemetry)}")
        if int(telemetry.get("diff_steps_nvfp4", 0)) <= 0:
            raise RuntimeError(f"arm {arm.name!r} fired 0 diff_steps_nvfp4: {dict(telemetry)}")
        if arm.diff_noise_cutoff is not None and int(telemetry.get("diff_steps_bf16", 0)) <= 0:
            raise RuntimeError(
                f"arm {arm.name!r} (cutoff={arm.diff_noise_cutoff}) fired 0 diff_steps_bf16: {dict(telemetry)}"
            )
    else:
        if int(telemetry.get("diff_nvfp4_gemm_calls", 0)) != 0:
            raise RuntimeError(f"arm {arm.name!r} unexpectedly fired diff_nvfp4_gemm_calls: {dict(telemetry)}")


@contextlib.contextmanager
def patch_gate92_nvfp4(
    arm: Gate92Arm | str,
    *,
    telemetry: dict[str, int],
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Monkeypatch trunk (clean BF16 state Z) and/or diffusion GEMMs for Gate 92 NVFP4 L3 evaluation."""
    arm_obj = GATE92_ARM_MAP[arm] if isinstance(arm, str) else arm
    orig_pf_stack = trunk_gpu.pairformer_stack
    orig_msa_stack = trunk_gpu.msa_stack
    orig_af3_dh = af3_diff.diffusion_head
    orig_b2_denoise = boltz2_dm.denoise
    orig_b2_atom_lin = boltz2_atom._linear
    orig_b2_dm_trans = boltz2_dm._transitions

    diff_gate = {"in_denoiser": False, "nvfp4_active": False}

    def _run_nvfp4_pair_updates(w_pair, act, pair_mask, policy: FastPolicy, conventions) -> None:
        nvfp4_triangle_multiplication_all_gemms(
            act,
            pair_mask,
            w_pair.triangle_multiplication_outgoing,
            outgoing=True,
            band_rows=policy.trimul_band_rows,
            fast_variance=conventions.triangle_multiplication_fast_variance,
            telemetry=telemetry,
        )
        nvfp4_triangle_multiplication_all_gemms(
            act,
            pair_mask,
            w_pair.triangle_multiplication_incoming,
            outgoing=False,
            band_rows=policy.trimul_band_rows,
            fast_variance=conventions.triangle_multiplication_fast_variance,
            telemetry=telemetry,
        )
        ta_conv = conventions.triangle_attention()
        nvfp4_fp8_triangle_attention(
            act,
            pair_mask,
            w_pair.triangle_attention_starting,
            transpose=False,
            band_rows=policy.band_rows,
            backend=policy.backend,
            telemetry=telemetry,
            **ta_conv,
        )
        nvfp4_fp8_triangle_attention(
            act,
            pair_mask,
            w_pair.triangle_attention_ending,
            transpose=True,
            band_rows=policy.band_rows,
            backend=policy.backend,
            telemetry=telemetry,
            **ta_conv,
        )
        nvfp4_transition_inplace(
            act,
            w_pair.pair_transition,
            fast_variance=conventions.transition_fast_variance,
            update_mask=None,
            band_rows=policy.transition_band_rows or policy.band_rows,
            telemetry=telemetry,
        )

    @torch.no_grad()
    def wrapped_pf_stack(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
        if len(blocks) < min_blocks:
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )
        if not arm_obj.trunk_nvfp4:
            telemetry["trunk_pf_blocks_bf16"] += len(blocks)
            telemetry["trunk_bf16_gemm_calls"] += len(blocks) * 28
            return orig_pf_stack(
                blocks,
                pair,
                single,
                pair_mask,
                seq_mask,
                policy=policy,
                conventions=conventions,
                inplace=inplace,
                extra_logit_bias=extra_logit_bias,
            )

        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        single_buf = (
            trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
        )
        num_blocks = len(blocks)
        for b_idx, w in enumerate(blocks):
            if is_trunk_block_nvfp4(b_idx, num_blocks, depth_frac=arm_obj.trunk_depth_frac):
                telemetry["trunk_pf_blocks_nvfp4"] += 1
                _run_nvfp4_pair_updates(w.pair, pair_buf, pair_mask, policy, conventions)
                if single_buf is not None:
                    pair_logits = trunk_gpu.add_extra_logit_bias(
                        nvfp4_single_pair_logits(w, pair_buf, policy, conventions, telemetry), extra_logit_bias
                    )
                    nvfp4_single_attention_inplace(
                        w.single_attention, single_buf, seq_mask, pair_logits, policy, conventions, telemetry
                    )
                    del pair_logits
                    nvfp4_transition_inplace(
                        single_buf,
                        w.single_transition,
                        fast_variance=conventions.transition_fast_variance,
                        update_mask=None,
                        band_rows=None,
                        telemetry=telemetry,
                    )
            else:
                telemetry["trunk_pf_blocks_bf16"] += 1
                telemetry["trunk_bf16_gemm_calls"] += 28
                if single_buf is None:
                    pair_buf = trunk_gpu._pairformer_iteration(
                        w, pair_buf, pair_mask, None, seq_mask, policy, conventions, extra_logit_bias
                    )
                else:
                    pair_buf, single_buf = trunk_gpu._pairformer_iteration(
                        w, pair_buf, pair_mask, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )
        return pair_buf, single_buf

    @torch.no_grad()
    def wrapped_msa_stack(blocks, msa, pair, msa_mask, pair_mask, *, policy, conventions, inplace=False):
        if not arm_obj.trunk_nvfp4:
            telemetry["trunk_bf16_gemm_calls"] += len(blocks) * 32
            return orig_msa_stack(
                blocks, msa, pair, msa_mask, pair_mask, policy=policy, conventions=conventions, inplace=inplace
            )
        pair_buf = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
        owned = isinstance(msa, list)
        held = trunk_gpu.msa_holder(msa)
        if not owned:
            held = [trunk_gpu.working_copy(held.pop(), policy.dtype, inplace=False)]
        for k_idx, w in enumerate(blocks):
            skip = bool(conventions.skip_last_msa_update) and k_idx == len(blocks) - 1
            trunk_gpu.check_msa_block_order(conventions, skip)
            opm_first = conventions.msa_block_order == "opm_first"
            msa_act = trunk_gpu.working_copy(held.pop(), policy.dtype, inplace=True)
            if opm_first:
                nvfp4_outer_product_mean_inplace(w.outer_product_mean, msa_act, msa_mask, pair_buf, policy, conventions, telemetry)
            if not skip:
                chunk = msa_ops.resolve_seq_chunk(msa_act.shape[0], msa_act.shape[1])
                if chunk < msa_act.shape[0]:
                    msa_act = nvfp4_msa_attention(
                        w.msa_attention, msa_act, msa_mask, pair_buf, pair_mask, policy, conventions, telemetry, inplace=True
                    )
                else:
                    upd = nvfp4_msa_attention(
                        w.msa_attention, msa_act, msa_mask, pair_buf, pair_mask, policy, conventions, telemetry, inplace=False
                    )
                    msa_act = (msa_act + upd).contiguous()
                    del upd
                nvfp4_transition_inplace(
                    msa_act,
                    w.msa_transition,
                    fast_variance=conventions.transition_fast_variance,
                    update_mask=msa_mask if conventions.msa_transition_masked else None,
                    band_rows=trunk_gpu._msa_transition_band_rows(msa_act, policy, conventions),
                    telemetry=telemetry,
                )
            if not opm_first:
                nvfp4_outer_product_mean_inplace(w.outer_product_mean, msa_act, msa_mask, pair_buf, policy, conventions, telemetry)
            _run_nvfp4_pair_updates(w.pair, pair_buf, pair_mask, policy, conventions)
            telemetry["trunk_msa_blocks_nvfp4"] += 1
            held.append(msa_act)
        return held.pop(), pair_buf

    # ---- Diffusion step gates (AF3 diffusion_head + Boltz-2 denoise) ----

    def _enter_diff_step(noise_val: Any) -> tuple[bool, bool]:
        prev_in = diff_gate["in_denoiser"]
        prev_act = diff_gate["nvfp4_active"]
        active = bool(arm_obj.diff_nvfp4) and is_diffusion_step_nvfp4(noise_val, cutoff=arm_obj.diff_noise_cutoff)
        diff_gate["in_denoiser"] = True
        diff_gate["nvfp4_active"] = active
        if active:
            telemetry["diff_steps_nvfp4"] += 1
        else:
            telemetry["diff_steps_bf16"] += 1
        return prev_in, prev_act

    def wrapped_af3_dh(p, positions_noisy, noise_level, *args, **kwargs):
        prev_in, prev_act = _enter_diff_step(noise_level)
        try:
            return orig_af3_dh(p, positions_noisy, noise_level, *args, **kwargs)
        finally:
            diff_gate["in_denoiser"] = prev_in
            diff_gate["nvfp4_active"] = prev_act

    def wrapped_b2_denoise(params, noised, sigma, *args, **kwargs):
        prev_in, prev_act = _enter_diff_step(sigma)
        try:
            return orig_b2_denoise(params, noised, sigma, *args, **kwargs)
        finally:
            diff_gate["in_denoiser"] = prev_in
            diff_gate["nvfp4_active"] = prev_act

    # ---- Diffusion linear / GLU hooks (AF3 + Boltz-2) ----

    def _af3_diff_linear_hook(x, weight, bias=None, *, num_input_dims: int = 1, transpose: bool = False, highest: bool = False):
        if not diff_gate["in_denoiser"]:
            return linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)
        if not diff_gate["nvfp4_active"]:
            telemetry["diff_bf16_gemm_calls"] += 1
            return linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)
        if num_input_dims == 0:
            telemetry["diff_bf16_gemm_calls"] += 1
            return linear(x, weight, bias, num_input_dims=0, transpose=transpose, highest=highest)
        in_shape = x.shape[x.ndim - num_input_dims :]
        k = math.prod(int(s) for s in in_shape)
        out_shape = weight.shape[: weight.ndim - num_input_dims] if transpose else weight.shape[num_input_dims:]
        n_out = math.prod(int(s) for s in out_shape)
        if should_nvfp4_linear(k, n_out, highest=highest):
            telemetry["diff_nvfp4_gemm_calls"] += 1
            return nvfp4_linear_fakequant(
                x, weight, bias, num_input_dims=num_input_dims, transpose_weight=transpose, highest=highest
            )
        telemetry["diff_bf16_gemm_calls"] += 1
        return linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)

    def _af3_diff_glu_hook(x, weight, activation: str):
        if not diff_gate["in_denoiser"]:
            return gated_linear_unit(x, weight, activation)
        if not diff_gate["nvfp4_active"]:
            telemetry["diff_bf16_gemm_calls"] += 2
            return gated_linear_unit(x, weight, activation)
        out, n_nv4, n_bf16 = nvfp4_gated_linear_unit_fakequant(x, weight, activation)
        telemetry["diff_nvfp4_gemm_calls"] += n_nv4
        telemetry["diff_bf16_gemm_calls"] += n_bf16
        return out

    def _b2_diff_linear_hook(p, sub: str, x, bias: bool = False):
        if not diff_gate["in_denoiser"]:
            return orig_b2_atom_lin(p, sub, x, bias=bias)
        w = p.get(f"{sub}.weight")
        b = p.get(f"{sub}.bias") if bias else None
        if not diff_gate["nvfp4_active"]:
            telemetry["diff_bf16_gemm_calls"] += 1
            return F.linear(x, w, b)
        n_out, k = int(w.shape[0]), int(w.shape[1])
        if should_nvfp4_linear(k, n_out, highest=False):
            telemetry["diff_nvfp4_gemm_calls"] += 1
            return nvfp4_linear_fakequant(x, w, b, transpose_weight=True, highest=False)
        telemetry["diff_bf16_gemm_calls"] += 1
        return F.linear(x, w, b)

    def _b2_diff_transitions_hook(p, x, count: int, backend: str):
        if not diff_gate["in_denoiser"]:
            return orig_b2_dm_trans(p, x, count, backend)
        if not diff_gate["nvfp4_active"]:
            telemetry["diff_bf16_gemm_calls"] += 3 * int(count)
            return orig_b2_dm_trans(p, x, count, backend)
        x_out = x.contiguous().clone()
        for i in range(int(count)):
            w_t = boltz2_bind.transition(p.child(f"transitions.{i}"))
            nvfp4_transition_inplace(
                x_out,
                w_t,
                fast_variance=False,
                update_mask=None,
                band_rows=None,
                telemetry=telemetry,
                tel_key="diff_nvfp4_gemm_calls",
            )
        return x_out

    patches = [
        (trunk_gpu, "pairformer_stack", wrapped_pf_stack),
        (trunk_gpu, "msa_stack", wrapped_msa_stack),
        (af3_diff, "diffusion_head", wrapped_af3_dh),
        (af3_diff, "linear", _af3_diff_linear_hook),
        (af3_blocks, "linear", _af3_diff_linear_hook),
        (af3_blocks, "gated_linear_unit", _af3_diff_glu_hook),
        (af3_atom, "linear", _af3_diff_linear_hook),
        (boltz2_dm, "denoise", wrapped_b2_denoise),
        (boltz2_atom, "_linear", _b2_diff_linear_hook),
        (boltz2_dm, "_linear", _b2_diff_linear_hook),
        (boltz2_dm, "_transitions", _b2_diff_transitions_hook),
    ]
    with _patched_attrs(patches):
        yield


# ------------------------------------------------------------------ Shared E2E Forward Runner


def _run_fold_forward(
    model_name: str,
    params: Any,
    config: Any,
    batch: Mapping[str, torch.Tensor],
    args: argparse.Namespace,
    *,
    recycles: int,
    steps: int,
    samples: int,
    tracker: e2e_driver._PhaseTracker | None = None,
    timer: ExclusiveOpTimer | None = None,
    phase_state: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Run one AF3 or Boltz-2 E2E fold with paired CPU RNG draws (matching Gate 79/88/90 ctrl_bf16)."""
    mark = (lambda nm: tracker.mark(nm)) if tracker is not None else (lambda _nm: None)
    pstate = phase_state if phase_state is not None else {"phase": "trunk"}

    def _maybe_measure(lbl: str):
        return timer.measure(lbl) if timer is not None else contextlib.nullcontext()

    if model_name == "af3":
        policy = FastPolicy(
            backend=args.backend,
            dtype=torch.bfloat16,
            band_rows=int(args.band_rows),
            trimul_band_rows=int(args.trimul_band),
        )
        af3_model = AF3Model(params, config, AF3PrecisionPolicy("official"), fast_policy=policy, offload_whole_trunk=False)
        gen = torch.Generator(device="cpu").manual_seed(int(args.seed))
        pstate["phase"] = "trunk"
        with _maybe_measure("trunk_other"):
            gathers = af3_model.atom_gathers(batch)
            embeddings = af3_model.run_trunk(batch, num_recycles=recycles, generator=gen, gathers=gathers)
        mark("trunk")
        sampling: dict[str, Any] = {
            "num_steps": steps,
            "num_samples": samples,
            "attention_backend": args.backend,
            "token_bias_projection": "triton",
            "band_rows": int(args.band_rows),
            "offload_whole": True,
            "cache_dtype": torch.bfloat16,
            "generator": gen,
        }
        if gathers is not None:
            sampling["gathers"] = gathers
        try:
            pstate["phase"] = "diffusion"
            with _maybe_measure("diff_other"):
                diff_out = af3_model.sample_diffusion(batch, embeddings, **sampling)
            mark("diffusion")
            pstate["phase"] = "heads"
            with _maybe_measure("heads_total"):
                restore_pair(embeddings, embeddings["single"].device)
                confidence = af3_model.confidence_heads(batch, embeddings, diff_out["atom_positions"])
                distogram = af3_model.distogram_head(batch, embeddings)
                out = {"diffusion_samples": diff_out, "distogram": distogram, **confidence}
                out.update(af3_model.confidence_scores(batch, confidence))
            mark("heads")
            return out
        finally:
            close_pair(embeddings)

    b2_prec = boltz2_model.Boltz2Precision(
        "native", backend=args.backend, band_rows=int(args.band_rows), trimul_band_rows=int(args.trimul_band)
    )
    offload = parse_offload("pair:diffusion+confidence", gate70.BOLTZ2_RULES, mode="recompute")
    draws = boltz2_dm.SamplerDraws(generator=torch.Generator(device="cpu").manual_seed(int(args.seed) + 1))
    pstate["phase"] = "trunk"
    with _maybe_measure("trunk_other"):
        return boltz2_model.fold(
            params,
            batch,
            recycling_steps=recycles,
            sampling_steps=steps,
            samples=samples,
            msa_indices=None,
            draws=draws,
            mode="recompute",
            precision=b2_prec,
            config=config,
            offload=offload,
            phase_hook=(lambda nm: mark("heads" if nm == "confidence" else nm)) if tracker is not None else None,
        )


# ------------------------------------------------------------------ Stage A Runner & Report


def render_stagea_report(doc: Mapping[str, Any]) -> str:
    """Render concise Stage A Markdown report with E2E timing map, TriAttn sparsity, and Amdahl projections."""
    lines = [
        "# Gate 92 Stage A: Unmodified BF16 E2E Sub-Op Map & TriAttn Sparsity",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}` | Bus: `{doc.get('sf_card_bus')}`",
        f"- Backend: `{doc.get('backend')}` | Seed: `{doc.get('seed')}` | Sample rows: `{doc.get('sample_rows')}`",
        "",
    ]
    cells = doc.get("cells") or {}
    for cell_key, cell in sorted(cells.items()):
        timing = cell.get("timing") or {}
        ops = timing.get("ops") or {}
        sp = cell.get("triattn_sparsity_summary") or {}
        diag = sp.get("diagnosis") or {}
        amdahl = cell.get("amdahl_projections") or {}
        lines.extend(
            [
                f"## Cell `{cell_key}` (tokens={cell.get('tokens')}, recycles={cell.get('recycles')}, "
                f"samples={cell.get('samples')}, steps={cell.get('steps')})",
                "",
                f"- Total E2E (exclusive sum): `{timing.get('total_e2e_s')}s` | Observer paused: `{timing.get('observer_paused_s')}s`",
                f"- Peak GPU memory: allocated `{cell.get('peak_allocated_gib')} GiB`, reserved `{cell.get('peak_reserved_gib')} GiB`",
                f"- TriAttn Sparsity Verdict: **{diag.get('verdict')}** (`go={diag.get('go')}`) — {diag.get('reason')}",
                "",
                "### Exclusive Sub-Op Timing Breakdown",
                "",
                "| Op | Calls | Exclusive (s) | E2E Share (%) |",
                "| --- | ---: | ---: | ---: |",
            ]
        )
        for lbl in ALL_OP_LABELS:
            if lbl in ops:
                o = ops[lbl]
                lines.append(f"| `{lbl}` | {o['calls']} | {o['exclusive_s']:.3f} | {o['pct_e2e']:.2f}% |")
        lines.extend(
            [
                "",
                "### TriAttn Softmax Concentration & Routing Recall (Medians Across Sampled Blocks)",
                "",
                f"- `k_frac_90`: `{sp.get('k_frac_90_median')}` | `k_frac_95`: `{sp.get('k_frac_95_median')}` | "
                f"`k_frac_99`: `{sp.get('k_frac_99_median')}` | `norm_entropy`: `{sp.get('norm_entropy_median')}`",
                "",
                "| Top-p% | Bias-Only Recall | 64x64 Block Oracle | 64x64 Block `max(B)` | 64x64 Coarse `QKB` | 64x64 Bound `QKB` |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        b_only = sp.get("bias_only_recall_median") or {}
        b_ora = sp.get("block_oracle_recall_median") or {}
        b_max = sp.get("block_bias_max_recall_median") or {}
        b_crs = sp.get("block_coarse_qkb_recall_median") or {}
        b_bnd = sp.get("block_coarse_qkb_bound_recall_median") or {}
        for fk in sorted(b_only.keys()):
            lines.append(
                f"| `{fk}` | {b_only.get(fk, 0.0):.4f} | {b_ora.get(fk, 0.0):.4f} | "
                f"{b_max.get(fk, 0.0):.4f} | {b_crs.get(fk, 0.0):.4f} | {b_bnd.get(fk, 0.0):.4f} |"
            )
        xrec = sp.get("cross_recycle_summary")
        if xrec:
            lines.extend(
                [
                    "",
                    f"- Cross-recycle (`pass 0 -> pass last`): "
                    f"`B_max` top-20% Jaccard=`{xrec.get('bmax_top20_jaccard_median')}`, "
                    f"recall-on-last=`{xrec.get('bmax_top20_recall_on_last_median')}`; "
                    f"Oracle top-20% Jaccard=`{xrec.get('oracle_top20_jaccard_median')}`, "
                    f"recall-on-last=`{xrec.get('oracle_top20_recall_on_last_median')}`.",
                ]
            )
        sc = amdahl.get("scenarios") or {}
        if sc:
            lines.extend(
                [
                    "",
                    "### Projected Amdahl E2E Speedups (Blackwell Op Rates)",
                    "",
                    "| Scenario | Projected E2E Speedup |",
                    "| --- | ---: |",
                ]
            )
            for name, val in sc.items():
                lines.append(f"| `{name}` | {val:.3f}x |")
        lines.append("")
    return "\n".join(lines) + "\n"


def run_stage_profile_triattn(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    device: torch.device,
) -> dict[str, Any]:
    """Run Stage A: unmodified BF16 E2E sub-op timing map + TriAttn sparsity & bias selectivity."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage profile_triattn")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    summary_path = args.out_dir / "gate92_stagea_summary.json"
    report_path = args.out_dir / "gate92_stagea_report.md"

    doc: dict[str, Any] = (
        json.loads(summary_path.read_text(encoding="utf-8"))
        if (args.resume and summary_path.is_file())
        else {
            "gate": "gate92",
            "stage": "profile_triattn",
            "commit": _git_head(),
            "hostname": socket.gethostname(),
            "slurm_job_id": os.environ.get("SLURM_JOB_ID", ""),
            "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
            "allocator": allocator_in_effect(),
            "seed": int(args.seed),
            "backend": args.backend,
            "sample_rows": int(args.sample_rows),
            "cells": {},
            "skipped_missing_batch": [],
        }
    )
    doc.update(_query_gpu_stats(device))

    for model_name in models:
        wl = bench_driver._effective_workload(args, model_name)
        recycles_req = int(wl["recycles"])
        steps_req = int(wl["steps"])
        samples_req = int(wl["samples"])
        load_ns = argparse.Namespace(
            model=model_name,
            release="preview2",
            seed=int(args.seed),
            weights=args.weights,
            band_rows=int(args.band_rows),
            trimul_band=int(args.trimul_band),
            backend=args.backend,
        )
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(load_ns, device, wpath)

        for case in cases:
            cell_key = f"{model_name}/{case.name}"
            sig = {
                "gate": "gate92_stagea",
                "model": model_name,
                "case": case.name,
                "seed": int(args.seed),
                "recycles": recycles_req,
                "steps": steps_req,
                "samples": samples_req,
                "backend": args.backend,
                "band_rows": int(args.band_rows),
                "trimul_band": int(args.trimul_band),
                "sample_rows": int(args.sample_rows),
            }
            if (
                args.resume
                and cell_key in doc["cells"]
                and doc["cells"][cell_key].get("config_signature") == sig
            ):
                print(f"[gate92-stagea] skipping completed {cell_key} (--resume)", flush=True)
                continue
            bpath = case.batch_for(model_name)
            if bpath is None or not bpath.is_file():
                print(f"[gate92-stagea] SKIP {cell_key}: missing batch ({bpath})", flush=True)
                if cell_key not in doc["skipped_missing_batch"]:
                    doc["skipped_missing_batch"].append(cell_key)
                continue

            batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
            if device.type == "cuda":
                torch.cuda.synchronize(device)
                torch.cuda.reset_peak_memory_stats(device)

            timer = ExclusiveOpTimer(device)
            observations: list[dict[str, Any]] = []
            phase_state: dict[str, Any] = {"phase": "trunk"}
            t0 = time.perf_counter()
            with patch_stagea_profile_and_triattn(
                model_name=model_name,
                timer=timer,
                total_passes_expected=recycles_req + 1,
                sample_rows=int(args.sample_rows),
                observations=observations,
                phase_state=phase_state,
            ):
                out = _run_fold_forward(
                    model_name,
                    params,
                    config,
                    batch,
                    load_ns,
                    recycles=recycles_req,
                    steps=steps_req,
                    samples=samples_req,
                    timer=timer,
                    phase_state=phase_state,
                )
            _sync(device)
            wall_s = time.perf_counter() - t0
            coords = e2e_driver._extract_coords(model_name, out)
            coords_finite = bool(coords.isfinite().all().item())
            del out, coords

            peak_alloc = (
                round(float(torch.cuda.max_memory_allocated(device)) / gate70.GIB, 4) if device.type == "cuda" else None
            )
            peak_resv = (
                round(float(torch.cuda.max_memory_reserved(device)) / gate70.GIB, 4) if device.type == "cuda" else None
            )
            timing_snap = timer.snapshot()
            sp_sum = summarize_stagea_observations(observations)
            amdahl = compute_amdahl_projections(timer.exclusive_s)

            doc["cells"][cell_key] = {
                "model": model_name,
                "case": case.name,
                "pdb_id": case.pdb_id,
                "tokens": int(tokens_actual),
                "recycles": recycles_req,
                "steps": steps_req,
                "samples": samples_req,
                "wall_with_observer_s": round(wall_s, 4),
                "peak_allocated_gib": peak_alloc,
                "peak_reserved_gib": peak_resv,
                "coords_finite": coords_finite,
                "config_signature": sig,
                "timing": timing_snap,
                "amdahl_projections": amdahl,
                "triattn_sparsity_summary": sp_sum,
                "triattn_observations": observations,
            }
            bench_driver._write_json_atomic(summary_path, doc)
            report_path.write_text(render_stagea_report(doc), encoding="utf-8")
            diag = sp_sum.get("diagnosis") or {}
            print(
                f"[gate92-stagea] {cell_key}: e2e={timing_snap['total_e2e_s']:.1f}s "
                f"(paused={timing_snap['observer_paused_s']:.1f}s) "
                f"k95={sp_sum.get('k_frac_95_median')} verdict={diag.get('verdict')}",
                flush=True,
            )
            del batch
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        del params, config
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

    if not doc["cells"]:
        raise FileNotFoundError(
            f"no valid (model, case) batches found for models={list(models)} cases={[c.name for c in cases]}"
        )
    bench_driver._write_json_atomic(summary_path, doc)
    report_path.write_text(render_stagea_report(doc), encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage B: Isolated Worker, Fold & Score


def run_worker_fold(args: argparse.Namespace) -> int:
    arm_obj = GATE92_ARM_MAP[args.worker_arm]
    model_name = args.worker_model
    gate80.validate_models((model_name,))
    dir_arm = _dir_arm_label(arm_obj.name)
    args.model = model_name
    args.release = getattr(args, "release", "preview2")
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    sig: dict[str, Any] = {
        "gate": "gate92_nvfp4_l3",
        "model": model_name,
        "arm": arm_obj.name,
        "trunk_nvfp4": arm_obj.trunk_nvfp4,
        "trunk_depth_frac": arm_obj.trunk_depth_frac,
        "diff_nvfp4": arm_obj.diff_nvfp4,
        "diff_noise_cutoff": arm_obj.diff_noise_cutoff,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
        "band_rows": int(args.band_rows),
        "trimul_band": int(args.trimul_band),
    }
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate92-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,
        "gate92_arm": arm_obj.name,
        "gate92_config": {
            "trunk_nvfp4": arm_obj.trunk_nvfp4,
            "trunk_depth_frac": arm_obj.trunk_depth_frac,
            "diff_nvfp4": arm_obj.diff_nvfp4,
            "diff_noise_cutoff": arm_obj.diff_noise_cutoff,
        },
        "emulated_precision_only": True,
        "backend": args.backend,
        "case": args.worker_case,
        "pdb_id": args.worker_pdb_id or None,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "device": str(device),
        "gpu_name": gpu_name,
        "allocator": allocator_in_effect(),
        "memory_counter": "torch.cuda.max_memory_allocated" if device.type == "cuda" else "cpu",
        "workload": {
            "recycles": int(args.recycles),
            "trunk_passes": int(args.recycles) + 1,
            "steps": int(args.steps),
            "samples": int(args.samples),
            "warmup": 0,
            "repeats": 1,
            "band_rows": int(args.band_rows),
            "trimul_band": int(args.trimul_band),
        },
        "config_signature": sig,
        "reference_cif": args.worker_ref_cif or None,
        "fold_input": args.worker_fold_input or None,
    }

    try:
        wpath = e2e_driver._resolve_weights_path(model_name, args.weights)
        if wpath is None:
            raise FileNotFoundError(f"missing weights env var for {model_name}")
        params, config = e2e_driver._load_model_params(args, device, wpath)
        batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, Path(args.worker_batch), device)
        base_record["tokens"] = int(tokens_actual)

        tracker = e2e_driver._PhaseTracker(device)
        telemetry = new_nvfp4_telemetry()
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate92_nvfp4(arm_obj, telemetry=telemetry):
            out = _run_fold_forward(
                model_name,
                params,
                config,
                batch,
                args,
                recycles=int(args.recycles),
                steps=int(args.steps),
                samples=int(args.samples),
                tracker=tracker,
            )

        _sync(device)
        verify_arm_telemetry(arm_obj, telemetry)

        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 92 NVFP4 L3 forward")

        struct_info = bench_driver.write_predicted_structures(
            model_name=model_name,
            case_name=args.worker_case,
            seed=int(args.seed),
            batch=batch,
            out=out,
            structures_dir=cell_dir / "structures",
            fold_input_path=Path(args.worker_fold_input) if args.worker_fold_input else None,
            top_coords_path=cell_dir / "top_coords.npz",
        )
        norm_phases = {bench_driver._normalize_phase_name(k): v for k, v in tracker.phases.items()}
        all_alloc = [float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None]
        all_resv = [float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None]
        record = {
            **base_record,
            "status": "fit",
            "failure_class": None,
            "first_error_line": None,
            "atoms": struct_info.get("real_atoms"),
            "timing": timing_summary([wall], warmup=False),
            "memory": {
                "peak_allocated_gib": round(max(all_alloc), 6) if all_alloc else None,
                "peak_reserved_gib": round(max(all_resv), 6) if all_resv else None,
            },
            "host_peak_rss_gib": bench_driver._host_peak_rss_gib(),
            "gate92_telemetry": telemetry,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "fit", "config_signature": sig, "record_path": str(record_path)},
        )
        return 0
    except BaseException as exc:
        fclass, fline = bench_driver.classify_failure(exc)
        status = fclass if fclass in ("oom", "host_oom", "timeout", "nonfinite", "setup") else "error"
        bench_driver._write_json_atomic(
            record_path,
            {**base_record, "status": status, "failure_class": fclass, "first_error_line": fline, "coords_finite": False},
        )
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": status,
                "failure_class": fclass,
                "first_error_line": fline,
                "config_signature": sig,
            },
        )
        print(f"GATE92_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_nvfp4_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage nvfp4_fold")
    folds_dir = args.out_dir / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    ctrl_dir = resolve_ctrl_dir(args.ctrl_dir)
    ran: list[dict[str, Any]] = []
    skipped: list[str] = []

    for seed in seeds:
        for model_name in models:
            wl = bench_driver._effective_workload(args, model_name)
            for case in cases:
                bpath = case.batch_for(model_name)
                if bpath is None or not bpath.is_file():
                    skipped.append(f"{model_name}/{case.name}")
                    continue

                # Auto-fold ctrl_bf16 when missing from both local folds_dir and cached ctrl_dir.
                cell_arms = list(arms)
                if "ctrl_bf16" not in cell_arms:
                    rel_ctrl = Path(model_name) / "control_bf16" / case.name / f"seed-{int(seed)}" / "record.json"
                    has_local_ctrl = (folds_dir / rel_ctrl).is_file()
                    has_cached_ctrl = ctrl_dir is not None and (ctrl_dir / rel_ctrl).is_file()
                    if not (has_local_ctrl or has_cached_ctrl):
                        cell_arms = ["ctrl_bf16", *cell_arms]

                for arm_name in cell_arms:
                    dir_arm = _dir_arm_label(arm_name)
                    cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(seed)}"
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--stage",
                        "nvfp4_worker",
                        "--worker-model",
                        model_name,
                        "--worker-arm",
                        arm_name,
                        "--seed",
                        str(int(seed)),
                        "--worker-case",
                        case.name,
                        "--worker-pdb-id",
                        case.pdb_id or "",
                        "--worker-tokens",
                        str(case.tokens),
                        "--worker-batch",
                        str(bpath),
                        "--worker-fold-input",
                        "" if case.fold_input is None else str(case.fold_input),
                        "--worker-ref-cif",
                        "" if case.reference_cif is None else str(case.reference_cif),
                        "--worker-cell-dir",
                        str(cell_dir),
                        "--recycles",
                        str(wl["recycles"]),
                        "--steps",
                        str(wl["steps"]),
                        "--samples",
                        str(wl["samples"]),
                        "--band-rows",
                        str(args.band_rows),
                        "--trimul-band",
                        str(args.trimul_band),
                        "--device",
                        str(args.device),
                        "--backend",
                        str(args.backend),
                        "--out-dir",
                        str(args.out_dir),
                    ]
                    if args.weights is not None:
                        cmd.extend(["--weights", str(args.weights)])
                    if args.resume:
                        cmd.append("--resume")
                    timeout_s = None if int(args.cell_timeout_s) <= 0 else float(args.cell_timeout_s)
                    try:
                        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=timeout_s)
                        rc = int(proc.returncode)
                        out_txt, err_txt = proc.stdout or "", proc.stderr or ""
                    except subprocess.TimeoutExpired as exc:
                        rc = 124
                        out_txt = exc.stdout.decode("utf-8", errors="replace") if isinstance(exc.stdout, bytes) else (exc.stdout or "")
                        err_txt = exc.stderr.decode("utf-8", errors="replace") if isinstance(exc.stderr, bytes) else (exc.stderr or "")
                        fclass, fline = bench_driver.classify_failure(exc, timed_out=True)
                        cell_dir.mkdir(parents=True, exist_ok=True)
                        bench_driver._write_json_atomic(
                            cell_dir / "status.json",
                            {"schema_version": bench_driver.SCHEMA_VERSION, "status": "timeout", "failure_class": fclass, "first_error_line": fline},
                        )
                    cell_dir.mkdir(parents=True, exist_ok=True)
                    (cell_dir / "stdout.log").write_text(out_txt, encoding="utf-8")
                    (cell_dir / "stderr.log").write_text(err_txt, encoding="utf-8")
                    print(f"[gate92-fold] {model_name}/{arm_name}/{case.name}/seed-{seed}: rc={rc}", flush=True)
                    ran.append(
                        {
                            "model": model_name,
                            "arm": arm_name,
                            "dir_arm": dir_arm,
                            "case": case.name,
                            "seed": int(seed),
                            "returncode": rc,
                            "cell_dir": str(cell_dir),
                        }
                    )

    manifest = {
        "gate": "gate92",
        "stage": "nvfp4_fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "ctrl_dir": None if ctrl_dir is None else str(ctrl_dir),
        "models": list(models),
        "arms": list(arms),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "ran": ran,
        "skipped_missing_batch": skipped,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate92_fold_manifest.json", manifest)
    return manifest


def diagnose_gate92_l3(agg: Mapping[str, Any]) -> dict[str, Any]:
    """Summarize Gate 92 Stage B NVFP4 compute pass/fail outcomes across trunk, diffusion, and E2E arms."""
    pmv = agg.get("paired_median_verdict") or {}
    summaries = pmv.get("arm_summaries") or {}

    def _status(arm_name: str) -> bool | None:
        entry = summaries.get(arm_name)
        if not isinstance(entry, Mapping):
            return None
        if int(entry.get("cells_total", 0)) == 0 or int(entry.get("cells_present", 0)) < int(entry.get("cells_total", 0)):
            return None
        return bool(entry.get("passes_all_cells", False))

    arm_pass = {a.name: _status(a.name) for a in GATE92_ARMS if not a.is_ctrl}
    trunk_ok = arm_pass["trunk_all_gemms_nvfp4"] is True or arm_pass["trunk_depth80_nvfp4"] is True
    diff_ok = arm_pass["diff_all_gemms_nvfp4"] is True or arm_pass["diff_noise16_nvfp4"] is True

    if arm_pass["e2e_traj_nvfp4"] is True:
        code, go, winner = "GO_E2E_TRAJ_NVFP4", True, "e2e_traj_nvfp4"
        reason = "Combined trajectory-gated NVFP4 (trunk depth80 + diffusion noise>16) passes all strict L3 cells"
    elif trunk_ok and diff_ok:
        best_t = "trunk_all_gemms_nvfp4" if arm_pass["trunk_all_gemms_nvfp4"] is True else "trunk_depth80_nvfp4"
        best_d = "diff_all_gemms_nvfp4" if arm_pass["diff_all_gemms_nvfp4"] is True else "diff_noise16_nvfp4"
        code, go, winner = "GO_WHOLE_PIPELINE_NVFP4", True, f"{best_t}+{best_d}"
        reason = f"Both trunk ({best_t}) and diffusion ({best_d}) NVFP4 GEMM arms pass all strict L3 cells"
    elif trunk_ok or diff_ok:
        winner = next((k for k, v in arm_pass.items() if v is True), None)
        code, go = ("GO_TRUNK_NVFP4_ONLY" if trunk_ok else "GO_DIFF_NVFP4_ONLY"), True
        reason = f"Partial pipeline win: {winner} passes all strict L3 cells"
    elif any(v is False for v in arm_pass.values()):
        code, go, winner = "KILL_OR_REFINE_NVFP4", False, None
        reason = f"Evaluated NVFP4 arms failed at least one strict L3 cell: { {k: v for k, v in arm_pass.items() if v is not None} }"
    else:
        code, go, winner = "INCOMPLETE", False, None
        reason = "No complete Gate 92 L3 arms evaluated yet"

    return {
        "gate": "gate92_nvfp4_compute_l3",
        "diagnosis": code,
        "go": go,
        "winner": winner,
        "arm_pass": arm_pass,
        "reason": reason,
    }


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    """Score Gate 92 L3 NVFP4 folds paired against cached ``ctrl_bf16`` via BioIR / USalign / MonLib / DockQ."""
    if args.out_dir is None:
        raise ValueError("--out-dir is required for --stage score")
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (args.out_dir / "l3_folds")
    ctrl_dir = resolve_ctrl_dir(args.ctrl_dir)
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"--folds-dir does not exist: {folds_dir}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(_dir_arm_label(a) for a in score_arms))
    stage_root = args.out_dir / "_score_stage"
    src_map = gate83._stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_dir,
        stage_root=stage_root,
        models=models,
        dir_arms=dir_arms,
        cases=cases,
        seeds=seeds,
    )

    payload = bench_driver._score_and_aggregate(
        out_dir=stage_root,
        models=list(models),
        arms=dir_arms,
        cases=cases,
        seeds=tuple(int(s) for s in seeds),
        usalign_bin=str(args.usalign),
        monlib_dir=args.monlib,
        ceilings=None,
        score_workers=int(args.score_workers),
        use_score_cache=True,
    )
    enriched = gate70.augment_rows_with_records_and_dockq(
        payload["rows"],
        dockq_bin=None if args.dockq_bin is None else str(args.dockq_bin),
        dockq_n_cpu=args.dockq_n_cpu,
    )
    kept_rows: list[dict[str, Any]] = []
    telemetry_rows: list[dict[str, Any]] = []
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            arm_label = rec.get("gate92_arm", rec.get("gate90_arm", rec.get("gate88_arm", rec.get("gate79_arm", row.get("arm")))))
            row["gate79_arm"] = arm_label
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            tel = rec.get("gate92_telemetry")
            if isinstance(tel, Mapping) and tel:
                row["gate92_telemetry"] = dict(tel)
                telemetry_rows.append(
                    {"model": row["model"], "case": row["case"], "seed": row["seed"], "arm": arm_label, **tel}
                )
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    diag = diagnose_gate92_l3(agg)
    doc = {
        **agg,
        "gate92_diagnosis": diag,
        "gate92_telemetry": telemetry_rows,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "ctrl_dir": None if ctrl_dir is None else str(ctrl_dir),
        "models": list(models),
        "arms": list(score_arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out_dir / "gate92_l3_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    if telemetry_rows:
        report += "\n## Gate 92 Stage B NVFP4 Hook Telemetry\n\n"
        report += "| Cell | Seed | Arm | Trunk NVFP4 | Trunk BF16 | Diff NVFP4 | Diff BF16 | Steps NVFP4 / BF16 |\n"
        report += "| --- | ---: | --- | ---: | ---: | ---: | ---: | --- |\n"
        for t in telemetry_rows:
            report += (
                f"| `{t['model']}/{t['case']}` | {t['seed']} | `{t['arm']}` | "
                f"{t.get('trunk_nvfp4_gemm_calls', 0)} | {t.get('trunk_bf16_gemm_calls', 0)} | "
                f"{t.get('diff_nvfp4_gemm_calls', 0)} | {t.get('diff_bf16_gemm_calls', 0)} | "
                f"{t.get('diff_steps_nvfp4', 0)} / {t.get('diff_steps_bf16', 0)} |\n"
            )
    report += (
        f"\n## Gate 92 Stage B Diagnosis\n\n"
        f"- Verdict: **{diag['diagnosis']}** (`go={diag['go']}`, winner=`{diag['winner']}`)\n"
        f"- Arm pass map: `{diag['arm_pass']}`\n"
        f"- Reason: {diag['reason']}\n"
    )
    (args.out_dir / "gate92_l3_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (CPU-Safe End-to-End Self-Check)


def run_stage_check(device_str: str = "cpu", out_dir: Path | None = None) -> dict[str, Any]:
    """Run all Gate 92 mathematical, timer, sparsity, depth/noise gate, and synthetic hook self-checks."""
    device = torch.device(device_str)
    backend = "torch" if device.type == "cpu" else "triton"
    gen = torch.Generator(device="cpu").manual_seed(9201)

    # 1. NVFP4 linear fake-quant: aligned K=32, tail K=21, tiny K=3 passthrough, highest=True passthrough, zeros.
    x_a = torch.randn((12, 32), generator=gen).to(device=device, dtype=torch.bfloat16)
    w_a = torch.randn((32, 24), generator=gen).to(device=device, dtype=torch.bfloat16) * 0.2
    ref_a = linear(x_a, w_a).float()
    got_a = nvfp4_linear_fakequant(x_a, w_a).float()
    rel_a = float((got_a - ref_a).norm().item() / max(float(ref_a.norm().item()), 1e-8))

    x_t = torch.randn((8, 21), generator=gen).to(device=device, dtype=torch.float32)
    w_t = torch.randn((21, 19), generator=gen).to(device=device, dtype=torch.float32) * 0.2
    got_t = nvfp4_linear_fakequant(x_t, w_t)
    tail_ok = got_t.shape == (8, 19) and bool(got_t.isfinite().all().item())

    x_small = torch.randn((6, 3), generator=gen).to(device=device, dtype=torch.float32)
    w_small = torch.randn((3, 32), generator=gen).to(device=device, dtype=torch.float32)
    small_exact = bool(torch.equal(nvfp4_linear_fakequant(x_small, w_small), linear(x_small, w_small)))
    high_exact = bool(torch.equal(nvfp4_linear_fakequant(x_a, w_a, highest=True), linear(x_a, w_a, highest=True)))
    zero_exact = bool(torch.all(nvfp4_linear_fakequant(torch.zeros_like(x_a), w_a) == 0.0).item())
    nvfp4_linear_ok = bool(rel_a < 0.20 and tail_ok and small_exact and high_exact and zero_exact)

    # 2. ExclusiveOpTimer nesting + pause exclusion.
    timer = ExclusiveOpTimer(device)
    with timer.measure("outer"):
        time.sleep(0.01)
        with timer.measure("inner"):
            time.sleep(0.01)
            with timer.pause():
                time.sleep(0.02)
    snap = timer.snapshot(("outer", "inner"))
    timer_ok = bool(
        snap["ops"]["outer"]["calls"] == 1
        and snap["ops"]["inner"]["calls"] == 1
        and snap["observer_paused_s"] >= 0.015
        and snap["ops"]["inner"]["exclusive_s"] < snap["observer_paused_s"]
    )

    # 3. TriAttn sparsity metrics & diagnosis on 2 synthetic regimes (dense vs sharp bias-aligned).
    n_s, r_s, h_s, d_s = 128, 2, 2, 16
    q_zero = torch.zeros((r_s, h_s, n_s, d_s), device=device)
    k_zero = torch.zeros((r_s, h_s, n_s, d_s), device=device)
    b_zero = torch.zeros((h_s, n_s, n_s), device=device)
    m_dense = compute_triattn_sparsity_metrics(q_zero, k_zero, b_zero, block_size=16)
    v_dense = diagnose_stagea_triattn(m_dense)

    b_sharp = torch.zeros((h_s, n_s, n_s), device=device)
    for jb in range(n_s // 16):
        b_sharp[:, jb * 16 : (jb + 1) * 16, jb * 16 : (jb + 1) * 16] = 18.0
    m_sharp = compute_triattn_sparsity_metrics(q_zero, k_zero, b_sharp, block_size=16)
    v_sharp = diagnose_stagea_triattn(m_sharp)
    triattn_ok = bool(
        v_dense["verdict"] == "STOP_SPARSE_TRIATTN_DENSE"
        and v_sharp["verdict"] == "GO_SPARSE_TRIATTN"
        and m_sharp["block_bias_max_recall"]["0.20"] >= 0.98
    )

    # 4. Depth cutoff & noise gate helpers.
    gates_ok = bool(
        trunk_nvfp4_depth_cutoff(48, 0.8) == 38
        and trunk_nvfp4_depth_cutoff(64, 0.8) == 51
        and is_diffusion_step_nvfp4(torch.tensor(16.1), cutoff=16.0)
        and (not is_diffusion_step_nvfp4(torch.tensor(16.0), cutoff=16.0))
        and (not is_diffusion_step_nvfp4(8.5, cutoff=16.0))
    )

    # 5. Stage A BF16 bit-identity & Stage B synthetic Pairformer hook firing (AF3 & Boltz-2).
    stagea_bit_id: dict[str, bool] = {}
    stageb_hook_ok: dict[str, bool] = {}
    n_pf, c_pair, c_single = 24, 32, 32
    pair0 = (torch.randn((n_pf, n_pf, c_pair), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    single0 = (torch.randn((n_pf, c_single), generator=gen) * 0.3).to(device=device, dtype=torch.bfloat16)
    m1d = torch.zeros(n_pf, dtype=torch.float32, device=device)
    m1d[:20] = 1.0
    pm = m1d[:, None] * m1d[None, :]
    pair0 = pair0 * pm.unsqueeze(-1).to(torch.bfloat16)
    blocks = [gate80._make_synthetic_pf_block(c_pair=c_pair, c_single=c_single, heads=4, seed=9210 + i) for i in range(5)]
    if device.type == "cuda":
        blocks = [gate90._move_tree_to_device(b, device) for b in blocks]  # pragma: no cover
    policy = FastPolicy(dtype=torch.bfloat16, backend=backend, band_rows=16, trimul_band_rows=16)

    for m_tag, conv in (("af3", AF3_TRUNK_CONVENTIONS), ("boltz2", BOLTZ2_TRUNK_CONVENTIONS)):
        ref_p, ref_s = trunk_gpu.pairformer_stack(
            blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
        )
        t_a = ExclusiveOpTimer(device)
        obs: list[dict[str, Any]] = []
        pstate = {"phase": "trunk"}
        with patch_stagea_profile_and_triattn(
            model_name=m_tag,
            timer=t_a,
            total_passes_expected=1,
            sample_rows=8,
            observations=obs,
            phase_state=pstate,
            min_blocks=5,
        ):
            got_p, got_s = trunk_gpu.pairformer_stack(
                blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
            )
        stagea_bit_id[m_tag] = bool(torch.equal(got_p, ref_p) and torch.equal(got_s, ref_s) and len(obs) == 10)

        tel = new_nvfp4_telemetry()
        with patch_gate92_nvfp4("trunk_depth80_nvfp4", telemetry=tel, min_blocks=5):
            nv_p, nv_s = trunk_gpu.pairformer_stack(
                blocks, pair0.clone(), single0.clone(), pm, m1d, policy=policy, conventions=conv, inplace=False
            )
        verify_arm_telemetry(GATE92_ARM_MAP["trunk_depth80_nvfp4"], tel)
        stageb_hook_ok[m_tag] = bool(
            nv_p.isfinite().all().item()
            and nv_s.isfinite().all().item()
            and tel["trunk_pf_blocks_nvfp4"] == 4
            and tel["trunk_pf_blocks_bf16"] == 1
            and tel["trunk_nvfp4_gemm_calls"] > 0
            and tel["trunk_bf16_gemm_calls"] > 0
        )

    passed = bool(
        nvfp4_linear_ok
        and timer_ok
        and triattn_ok
        and gates_ok
        and all(stagea_bit_id.values())
        and all(stageb_hook_ok.values())
    )
    res: dict[str, Any] = {
        "gate": "gate92_check",
        "device": str(device),
        "passed": passed,
        "nvfp4_linear": {"rel_err_aligned": round(rel_a, 6), "passed": nvfp4_linear_ok},
        "exclusive_timer": {"paused_s": snap["observer_paused_s"], "passed": timer_ok},
        "triattn_sparsity": {
            "dense_verdict": v_dense["verdict"],
            "sharp_verdict": v_sharp["verdict"],
            "passed": triattn_ok,
        },
        "depth_and_noise_gates": {"passed": gates_ok},
        "stagea_bf16_bit_identity": stagea_bit_id,
        "stageb_trunk_depth80_hooks": stageb_hook_ok,
    }
    if out_dir is not None:
        out_dir.mkdir(parents=True, exist_ok=True)
        bench_driver._write_json_atomic(out_dir / "gate92_check_summary.json", res)
    return res


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--backend", default="cute")
    p.add_argument("--seeds", default="1")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--arms", default=",".join(DEFAULT_SCREEN_ARMS))
    p.add_argument("--out-dir", "--out", dest="out_dir", type=Path, default=None)
    p.add_argument("--ctrl-dir", "--ctrl-folds-dir", dest="ctrl_dir", type=Path, default=None)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--sample-rows", type=int, default=64)
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/data/ccp4_monlib"))
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    # Internal worker arguments (used when --stage nvfp4_worker).
    p.add_argument("--worker-model", default="af3")
    p.add_argument("--worker-arm", default="trunk_all_gemms_nvfp4")
    p.add_argument("--worker-case", default="4k_10fd")
    p.add_argument("--worker-pdb-id", default="10FD")
    p.add_argument("--worker-tokens", type=int, default=3802)
    p.add_argument("--worker-batch", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-cell-dir", default="")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "nvfp4_worker":
        return run_worker_fold(args)
    if args.stage == "check":
        dev_str = args.device if (not str(args.device).startswith("cuda") or torch.cuda.is_available()) else "cpu"
        res = run_stage_check(device_str=dev_str, out_dir=args.out_dir)
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = gate80.validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = gate79.discover_cases_multi_root(args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs)

    if args.stage == "profile_triattn":
        device = torch.device(args.device)
        if device.type == "cuda" and not torch.cuda.is_available():
            raise RuntimeError("--device cuda requested without available CUDA GPU")
        doc = run_stage_profile_triattn(args, models, case_specs, device)
        print(
            f"[gate92-stagea] complete -> {args.out_dir / 'gate92_stagea_summary.json'} "
            f"(cells={len(doc['cells'])})",
            flush=True,
        )
        return 0

    arms = validate_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))
    seeds = [int(s) for s in bench_driver.parse_csv_strings(args.seeds, flag_name="--seeds")]

    if args.stage == "nvfp4_fold":
        manifest = run_stage_nvfp4_fold(args, models, case_specs, arms, seeds)
        n_fail = sum(1 for r in manifest["ran"] if r["returncode"] != 0)
        print(
            f"[gate92-fold] complete -> {args.out_dir / 'gate92_fold_manifest.json'} "
            f"(ran={len(manifest['ran'])}, failed={n_fail}, skipped={len(manifest['skipped_missing_batch'])})",
            flush=True,
        )
        return 0 if n_fail == 0 else 1

    doc = run_stage_score(args, models, case_specs, arms, seeds)
    diag = doc["gate92_diagnosis"]
    print(
        f"[gate92-score] complete -> {args.out_dir / 'gate92_l3_summary.json'} "
        f"(diagnosis={diag['diagnosis']}, go={diag['go']}, winner={diag['winner']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
