"""Gate 83 (Decision 24a): 8-Bit/12-Bit Read vs. NVFP4 TriMul / FP8 TriAttn Compute Isolation.

Standalone Level-3 causal isolation harness strictly outside ``src/`` diagnosing why Gate 82A
(``c1a_kahan_sublayer``: 4-bit GPU direct read + NVFP4 TriMul + FP8 TriAttn) passed 4/4 cells at
``2k`` yet failed ``4k_10fd`` (``KILL_4B_DIRECT_READ`` across seeds 1 to 3).

Compares four clean zero-patch arms (reusing existing ``ctrl_bf16`` folds when available):
  1. ``r12_int4_i8lo_nvfp4_fp8``: shipping ``src/kernels/residual_pair.py`` ``int4_i8lo``
     (4-bit GPU + 8-bit Host, zero ``mu`` peel / ``diag_1d`` / Kahan carry), full reconstructed
     12-bit forward read (``z_hi + z_lo``) + ``NVFP4 TriMul`` + ``FP8 E4M3 QKVP TriAttn``.
  2. ``r8_mxfp8_direct_nvfp4_fp8``: shipping ``mxfp8_i4lo`` (8-bit MXFP8 GPU + 4-bit Host,
     zero ``mu`` peel / ``diag_1d``), GPU-only 8-bit ``MXFP8`` direct forward read (zero ``z_lo``
     on forward pass) + full compensated epilogue + ``NVFP4 TriMul`` + ``FP8 E4M3 QKVP TriAttn``.
  3. ``bf16_nvfp4_fp8``: exact BF16 persistent pair state + ``NVFP4 TriMul`` + ``FP8 TriAttn``
     (isolates pure low-bit compute from all pair-storage quantization).
  4. ``bf16_bf16trimul_fp8triattn``: exact BF16 persistent pair state + BF16 ``TriMul`` +
     ``FP8 TriAttn`` (splits ``NVFP4 TriMul`` vs. ``FP8 TriAttn`` if arm 3 fails).

All arms emulate storage/compute precision numerically on a resident pair buffer to establish
Level-3 accuracy and covalent geometry only (no Level-4 VRAM or wall-time deployment claims).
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
import json  # noqa: E402
import socket  # noqa: E402
import subprocess  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402

from benchmarks.accuracy import gate70_diag_excised_l3_e2e_gate as gate70  # noqa: E402
from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate80_2d_outlier_anatomy as gate80  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.residual_pair import (  # noqa: E402
    RESIDUAL_PAIR_FORMATS,
    pack_residual_pair_add_band,
    pack_residual_pair_band,
    unpack_residual_pair_band,
    unpack_residual_pair_hi_band,
)
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402
from tools.official_baseline._common import timing_summary  # noqa: E402

SUPPORTED_MODELS: tuple[str, ...] = ("af3", "boltz2")
VALID_STAGES: tuple[str, ...] = ("check", "fold", "score")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS


@dataclass(frozen=True)
class Gate83Arm:
    name: str
    state_mode: str  # "bf16" | "int4_i8lo" | "mxfp8_i4lo"
    fwd_read_hi_only: bool  # True -> GPU z_hi only on fwd; False -> full z_hi + z_lo (or BF16)
    trimul_mode: str  # "bf16" | "nvfp4"
    triattn_mode: str  # "bf16" | "fp8"


GATE83_ARMS: tuple[Gate83Arm, ...] = (
    Gate83Arm("ctrl_bf16", state_mode="bf16", fwd_read_hi_only=False, trimul_mode="bf16", triattn_mode="bf16"),
    Gate83Arm(
        "r12_int4_i8lo_nvfp4_fp8",
        state_mode="int4_i8lo",
        fwd_read_hi_only=False,
        trimul_mode="nvfp4",
        triattn_mode="fp8",
    ),
    Gate83Arm(
        "r8_mxfp8_direct_nvfp4_fp8",
        state_mode="mxfp8_i4lo",
        fwd_read_hi_only=True,
        trimul_mode="nvfp4",
        triattn_mode="fp8",
    ),
    Gate83Arm(
        "bf16_nvfp4_fp8",
        state_mode="bf16",
        fwd_read_hi_only=False,
        trimul_mode="nvfp4",
        triattn_mode="fp8",
    ),
    Gate83Arm(
        "bf16_bf16trimul_fp8triattn",
        state_mode="bf16",
        fwd_read_hi_only=False,
        trimul_mode="bf16",
        triattn_mode="fp8",
    ),
)
GATE83_ARM_MAP: dict[str, Gate83Arm] = {a.name: a for a in GATE83_ARMS}


def _dir_arm_label(arm_name: str) -> str:
    return "control_bf16" if arm_name in ("ctrl_bf16", "control_bf16") else str(arm_name)


def validate_models(models: Sequence[str]) -> list[str]:
    out = [str(m) for m in models]
    if not out:
        raise ValueError(f"--models must specify at least one of {SUPPORTED_MODELS}")
    bad = [m for m in out if m not in SUPPORTED_MODELS]
    if bad:
        raise ValueError(f"unsupported model(s) {bad}; expected subset of {SUPPORTED_MODELS}")
    return out


def validate_arms(arms: Sequence[str]) -> list[str]:
    out = ["ctrl_bf16" if str(a) == "control_bf16" else str(a) for a in arms]
    if not out:
        raise ValueError(f"--arms must specify at least one of {tuple(GATE83_ARM_MAP)}")
    bad = [a for a in out if a not in GATE83_ARM_MAP]
    if bad:
        raise ValueError(f"unsupported arm(s) {bad}; expected subset of {tuple(GATE83_ARM_MAP)}")
    return list(dict.fromkeys(out))


# ------------------------------------------------------------------ Shipping Residual-Pair State Emulation


class _ResidualPairStateManager:
    """Exact shipping ``src.kernels.residual_pair`` state manager (``int4_i8lo`` or ``mxfp8_i4lo``).

    Packs and unpacks strictly through ``src.kernels.residual_pair`` with masked padding zeroed
    before every pack so invalid tokens never stretch 1x32 channel group scales.
    """

    def __init__(
        self,
        pair: torch.Tensor,
        pair_mask: torch.Tensor | None,
        *,
        fmt: str,
        fwd_read_hi_only: bool,
        backend: str,
        chunk_rows: int = 256,
    ) -> None:
        if fmt not in RESIDUAL_PAIR_FORMATS:
            raise ValueError(f"unsupported residual pair format {fmt!r}")
        self.n = int(pair.shape[0])
        self.c = int(pair.shape[2])
        self.fmt = fmt
        self.fwd_read_hi_only = bool(fwd_read_hi_only)
        self.backend = backend if pair.is_cuda else "torch"
        self.device = pair.device
        self.band_rows = max(16, int(chunk_rows))
        hi_bytes, lo_bytes = RESIDUAL_PAIR_FORMATS[fmt]
        self.z_hi = torch.empty((self.n, self.n, hi_bytes), device=self.device, dtype=torch.uint8)
        self.z_lo = torch.empty((self.n, self.n, lo_bytes), device=self.device, dtype=torch.uint8)
        self._pack_initial(pair, pair_mask)

    def close(self) -> None:
        self.z_hi = torch.empty((0,), device=self.device, dtype=torch.uint8)
        self.z_lo = torch.empty((0,), device=self.device, dtype=torch.uint8)

    def _pack_initial(self, src: torch.Tensor, pair_mask: torch.Tensor | None) -> None:
        pm = gate79._mask_to_bool(pair_mask, src.shape[:-1], self.device)
        for r0 in range(0, self.n, self.band_rows):
            r1 = min(r0 + self.band_rows, self.n)
            band = src[r0:r1].to(torch.bfloat16).contiguous()
            if pm is not None:
                band = torch.where(pm[r0:r1].unsqueeze(-1), band, torch.zeros_like(band))
            pack_residual_pair_band(
                band,
                self.z_hi[r0:r1],
                self.z_lo[r0:r1],
                fmt=self.fmt,
                backend=self.backend,
            )

    def _unpack_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None, *, hi_only: bool) -> torch.Tensor:
        pm = gate79._mask_to_bool(pair_mask, dst.shape[:-1], self.device)
        for r0 in range(0, self.n, self.band_rows):
            r1 = min(r0 + self.band_rows, self.n)
            buf = torch.empty((r1 - r0, self.n, self.c), device=self.device, dtype=torch.bfloat16)
            if hi_only:
                unpack_residual_pair_hi_band(self.z_hi[r0:r1], out=buf, fmt=self.fmt, backend=self.backend)
            else:
                unpack_residual_pair_band(
                    self.z_hi[r0:r1], self.z_lo[r0:r1], out=buf, fmt=self.fmt, backend=self.backend
                )
            if pm is not None:
                buf.masked_fill_(~pm[r0:r1].unsqueeze(-1), 0.0)
            dst[r0:r1].copy_(buf.to(dst.dtype))
        return dst

    def reconstruct_fwd_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        return self._unpack_into(dst, pair_mask, hi_only=self.fwd_read_hi_only)

    def reconstruct_comp_into(self, dst: torch.Tensor, pair_mask: torch.Tensor | None) -> torch.Tensor:
        return self._unpack_into(dst, pair_mask, hi_only=False)

    def integrate_delta(self, delta: torch.Tensor, pair_mask: torch.Tensor | None) -> None:
        """Exact epilogue update: unpack full ``z_hi + z_lo``, add ``delta``, repack ``z_hi, z_lo``."""
        pm = gate79._mask_to_bool(pair_mask, delta.shape[:-1], self.device)
        for r0 in range(0, self.n, self.band_rows):
            r1 = min(r0 + self.band_rows, self.n)
            base = torch.empty((r1 - r0, self.n, self.c), device=self.device, dtype=torch.bfloat16)
            unpack_residual_pair_band(
                self.z_hi[r0:r1], self.z_lo[r0:r1], out=base, fmt=self.fmt, backend=self.backend
            )
            d_band = delta[r0:r1].to(torch.bfloat16).contiguous()
            if pm is not None:
                m = pm[r0:r1].unsqueeze(-1)
                base.masked_fill_(~m, 0.0)
                d_band = torch.where(m, d_band, torch.zeros_like(d_band))
            pack_residual_pair_add_band(
                base,
                d_band,
                self.z_hi[r0:r1],
                self.z_lo[r0:r1],
                fmt=self.fmt,
                backend=self.backend,
            )


# ------------------------------------------------------------------ Patched Trunk Context Manager


def _bf16_trimul_delta(
    pair_buf: torch.Tensor,
    pair_mask: torch.Tensor,
    w: Any,
    *,
    outgoing: bool,
    policy: FastPolicy,
    conventions: Any,
) -> torch.Tensor:
    out = pair_buf.clone()
    trunk_gpu.triangle_multiplication(w, out, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)
    return out.sub_(pair_buf)


@contextlib.contextmanager
def patch_gate83_trunk(
    arm: Gate83Arm | str,
    *,
    counts: dict[str, int],
    chunk_rows: int = 256,
    min_blocks: int = MAIN_TRUNK_MIN_BLOCKS,
):
    """Monkeypatch ``src.stacks.gpu.pairformer_stack`` cleanly for any Gate 83 isolation arm."""
    arm_obj = GATE83_ARM_MAP[arm] if isinstance(arm, str) else arm
    orig_pf_stack = trunk_gpu.pairformer_stack

    @torch.no_grad()
    def wrapped_pf_stack(
        blocks,
        pair,
        single,
        pair_mask,
        seq_mask,
        *,
        policy: FastPolicy,
        conventions,
        inplace: bool = False,
        extra_logit_bias=None,
    ):
        if len(blocks) < min_blocks:
            counts["pf_bypassed_small"] = counts.get("pf_bypassed_small", 0) + 1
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

        if arm_obj.name == "ctrl_bf16":
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            counts["ctrl_blocks"] = counts.get("ctrl_blocks", 0) + len(blocks)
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
        eff_backend = policy.backend if pair_buf.is_cuda else "torch"
        ta_conv = conventions.triangle_attention()

        # Fast path: exact BF16 persistent state (pure compute isolation, zero extra state buffer).
        if arm_obj.state_mode == "bf16":
            for w in blocks:
                if arm_obj.trimul_mode == "nvfp4":
                    gate79.nvfp4_bulk_triangle_multiplication(
                        pair_buf,
                        pair_mask,
                        w.pair.triangle_multiplication_outgoing,
                        outgoing=True,
                        band_rows=policy.trimul_band_rows,
                        contraction=policy.trimul_contraction,
                        backend=eff_backend,
                        fast_variance=conventions.triangle_multiplication_fast_variance,
                        residual=True,
                    )
                    counts["trimul_nvfp4_calls"] = counts.get("trimul_nvfp4_calls", 0) + 1
                    gate79.nvfp4_bulk_triangle_multiplication(
                        pair_buf,
                        pair_mask,
                        w.pair.triangle_multiplication_incoming,
                        outgoing=False,
                        band_rows=policy.trimul_band_rows,
                        contraction=policy.trimul_contraction,
                        backend=eff_backend,
                        fast_variance=conventions.triangle_multiplication_fast_variance,
                        residual=True,
                    )
                    counts["trimul_nvfp4_calls"] = counts.get("trimul_nvfp4_calls", 0) + 1
                else:
                    trunk_gpu.triangle_multiplication(
                        w.pair.triangle_multiplication_outgoing,
                        pair_buf,
                        pair_mask,
                        outgoing=True,
                        policy=policy,
                        conventions=conventions,
                    )
                    trunk_gpu.triangle_multiplication(
                        w.pair.triangle_multiplication_incoming,
                        pair_buf,
                        pair_mask,
                        outgoing=False,
                        policy=policy,
                        conventions=conventions,
                    )
                    counts["trimul_bf16_calls"] = counts.get("trimul_bf16_calls", 0) + 2

                if arm_obj.triattn_mode == "fp8":
                    gate79.fp8_qkvp_triangle_attention(
                        pair_buf,
                        pair_mask,
                        w.pair.triangle_attention_starting,
                        transpose=False,
                        band_rows=policy.band_rows,
                        backend=eff_backend,
                        residual=True,
                        **ta_conv,
                    )
                    gate79.fp8_qkvp_triangle_attention(
                        pair_buf,
                        pair_mask,
                        w.pair.triangle_attention_ending,
                        transpose=True,
                        band_rows=policy.band_rows,
                        backend=eff_backend,
                        residual=True,
                        **ta_conv,
                    )
                    counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 2
                else:
                    trunk_gpu.triangle_attention(
                        w.pair.triangle_attention_starting,
                        pair_buf,
                        pair_mask,
                        transpose=False,
                        policy=policy,
                        conventions=conventions,
                    )
                    trunk_gpu.triangle_attention(
                        w.pair.triangle_attention_ending,
                        pair_buf,
                        pair_mask,
                        transpose=True,
                        policy=policy,
                        conventions=conventions,
                    )
                    counts["triattn_bf16_calls"] = counts.get("triattn_bf16_calls", 0) + 2

                trunk_gpu.transition(w.pair.pair_transition, pair_buf, policy, conventions)
                counts["pair_transition_calls"] = counts.get("pair_transition_calls", 0) + 1
                if single_buf is not None:
                    single_buf = gate79._run_single_track_block(
                        w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )
                    counts["single_track_calls"] = counts.get("single_track_calls", 0) + 1
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return pair_buf, single_buf

        # Split-state path: shipping int4_i8lo (full 12b read) or mxfp8_i4lo (GPU-only 8b hi read).
        mgr = _ResidualPairStateManager(
            pair_buf,
            pair_mask,
            fmt=arm_obj.state_mode,
            fwd_read_hi_only=arm_obj.fwd_read_hi_only,
            backend=eff_backend,
            chunk_rows=chunk_rows,
        )
        counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
        read_key = "fwd_hi_only_reads" if arm_obj.fwd_read_hi_only else "fwd_full_reads"

        try:
            for w in blocks:
                # 1. TriMulOut
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts[read_key] = counts.get(read_key, 0) + 1
                if arm_obj.trimul_mode == "nvfp4":
                    delta = gate79.nvfp4_bulk_triangle_multiplication(
                        pair_buf,
                        pair_mask,
                        w.pair.triangle_multiplication_outgoing,
                        outgoing=True,
                        band_rows=policy.trimul_band_rows,
                        contraction=policy.trimul_contraction,
                        backend=eff_backend,
                        fast_variance=conventions.triangle_multiplication_fast_variance,
                        residual=False,
                    )
                    counts["trimul_nvfp4_calls"] = counts.get("trimul_nvfp4_calls", 0) + 1
                else:
                    delta = _bf16_trimul_delta(
                        pair_buf, pair_mask, w.pair.triangle_multiplication_outgoing,
                        outgoing=True, policy=policy, conventions=conventions,
                    )
                    counts["trimul_bf16_calls"] = counts.get("trimul_bf16_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 2. TriMulIn
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts[read_key] = counts.get(read_key, 0) + 1
                if arm_obj.trimul_mode == "nvfp4":
                    delta = gate79.nvfp4_bulk_triangle_multiplication(
                        pair_buf,
                        pair_mask,
                        w.pair.triangle_multiplication_incoming,
                        outgoing=False,
                        band_rows=policy.trimul_band_rows,
                        contraction=policy.trimul_contraction,
                        backend=eff_backend,
                        fast_variance=conventions.triangle_multiplication_fast_variance,
                        residual=False,
                    )
                    counts["trimul_nvfp4_calls"] = counts.get("trimul_nvfp4_calls", 0) + 1
                else:
                    delta = _bf16_trimul_delta(
                        pair_buf, pair_mask, w.pair.triangle_multiplication_incoming,
                        outgoing=False, policy=policy, conventions=conventions,
                    )
                    counts["trimul_bf16_calls"] = counts.get("trimul_bf16_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 3. TriAttnStart
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts[read_key] = counts.get(read_key, 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_attention_starting,
                    transpose=False,
                    band_rows=policy.band_rows,
                    backend=eff_backend,
                    residual=False,
                    **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 4. TriAttnEnd
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts[read_key] = counts.get(read_key, 0) + 1
                delta = gate79.fp8_qkvp_triangle_attention(
                    pair_buf,
                    pair_mask,
                    w.pair.triangle_attention_ending,
                    transpose=True,
                    band_rows=policy.band_rows,
                    backend=eff_backend,
                    residual=False,
                    **ta_conv,
                )
                counts["triattn_fp8_calls"] = counts.get("triattn_fp8_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 5. PairTransition
                mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                counts[read_key] = counts.get(read_key, 0) + 1
                delta = gate79._pair_transition_delta(pair_buf, w.pair.pair_transition, policy, conventions)
                counts["pair_transition_calls"] = counts.get("pair_transition_calls", 0) + 1
                mgr.integrate_delta(delta, pair_mask)
                counts["state_pack_calls"] = counts.get("state_pack_calls", 0) + 1
                del delta

                # 6. Single track
                if single_buf is not None:
                    mgr.reconstruct_fwd_into(pair_buf, pair_mask)
                    counts["single_track_calls"] = counts.get("single_track_calls", 0) + 1
                    single_buf = gate79._run_single_track_block(
                        w, pair_buf, single_buf, seq_mask, policy, conventions, extra_logit_bias
                    )

            mgr.reconstruct_comp_into(pair_buf, pair_mask)
            counts["pf_calls"] = counts.get("pf_calls", 0) + 1
            return pair_buf, single_buf
        finally:
            mgr.close()

    with _patched_attrs([(trunk_gpu, "pairformer_stack", wrapped_pf_stack)]):
        yield


# ------------------------------------------------------------------ Causal Verdict Classifier


def diagnose_gate83_isolation(agg: Mapping[str, Any]) -> dict[str, Any]:
    """Classify the 2x2 storage-vs-compute causal outcome from ``gate80.aggregate_multiseed_l3``."""
    pmv = agg.get("paired_median_verdict") or {}
    summaries = pmv.get("arm_summaries") or {}

    def _status(arm_name: str) -> bool | None:
        entry = summaries.get(arm_name)
        if not isinstance(entry, Mapping):
            return None
        if int(entry.get("cells_total", 0)) == 0 or int(entry.get("cells_present", 0)) < int(entry.get("cells_total", 0)):
            return None
        return bool(entry.get("passes_all_cells", False))

    r12 = _status("r12_int4_i8lo_nvfp4_fp8")
    r8 = _status("r8_mxfp8_direct_nvfp4_fp8")
    bf16_both = _status("bf16_nvfp4_fp8")
    bf16_fp8_only = _status("bf16_bf16trimul_fp8triattn")

    arm_pass = {
        "r12_int4_i8lo_nvfp4_fp8": r12,
        "r8_mxfp8_direct_nvfp4_fp8": r8,
        "bf16_nvfp4_fp8": bf16_both,
        "bf16_bf16trimul_fp8triattn": bf16_fp8_only,
    }

    if r12 is True and r8 is True:
        diagnosis = "GO_ZERO_H2D_8B_AND_12B"
        go = True
        winner = "r12_int4_i8lo_nvfp4_fp8"
        reason = (
            "Both int4_i8lo (12b reconstructed, 3.56x GPU cut) and mxfp8_i4lo (zero-H2D 8b direct read) "
            "pass all cells with NVFP4 TriMul + FP8 TriAttn; 4-bit direct read was 100% the Gate 82A culprit"
        )
    elif r12 is True and r8 is not True:
        diagnosis = "GO_INT4_I8LO_RECONSTRUCTED"
        go = True
        winner = "r12_int4_i8lo_nvfp4_fp8"
        reason = (
            "int4_i8lo full reconstructed read + NVFP4 TriMul + FP8 TriAttn passes all cells"
            + (" while 8-bit MXFP8 direct read fails" if r8 is False else " (mxfp8 direct not run)")
        )
    elif r8 is True and r12 is not True:
        diagnosis = "GO_MXFP8_DIRECT"
        go = True
        winner = "r8_mxfp8_direct_nvfp4_fp8"
        reason = "Zero-H2D 8-bit MXFP8 direct read + NVFP4 TriMul + FP8 TriAttn passes all cells"
    elif bf16_both is True and (r12 is False or r8 is False):
        diagnosis = "BLAME_STORAGE_RESIDUAL_PAIR"
        go = False
        winner = None
        reason = "NVFP4 TriMul + FP8 TriAttn passes on exact BF16 state but fails on split residual storage"
    elif bf16_both is False and bf16_fp8_only is True:
        diagnosis = "BLAME_NVFP4_TRIMUL"
        go = False
        winner = None
        reason = "FP8 TriAttn passes on BF16 state while adding NVFP4 TriMul breaks accuracy/geometry"
    elif bf16_fp8_only is False:
        diagnosis = "BLAME_FP8_TRIATTN"
        go = False
        winner = None
        reason = "Even FP8 TriAttn alone on exact BF16 state fails at least one cell"
    else:
        diagnosis = "INCOMPLETE_OR_MIXED"
        go = False
        winner = None
        reason = f"Insufficient passing/diagnostic arms to isolate root cause: {arm_pass}"

    return {
        "gate": "gate83_8b_read_compute_isolation",
        "diagnosis": diagnosis,
        "go": go,
        "winner": winner,
        "arm_pass": arm_pass,
        "reason": reason,
    }


# ------------------------------------------------------------------ Stage: fold (Worker + Driver)


def run_worker_fold(args: argparse.Namespace) -> int:
    """Isolated single ``(model, arm, case, seed)`` L3 fold subprocess."""
    arm_obj = GATE83_ARM_MAP[args.worker_arm]
    model_name = args.worker_model
    validate_models((model_name,))
    dir_arm = _dir_arm_label(arm_obj.name)
    args.model = model_name
    cell_dir = Path(args.worker_cell_dir)
    cell_dir.mkdir(parents=True, exist_ok=True)
    record_path = cell_dir / "record.json"
    status_path = cell_dir / "status.json"
    device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("--device cuda requested without available CUDA GPU")

    sig = {
        "gate": "gate83_l3",
        "model": model_name,
        "arm": arm_obj.name,
        "state_mode": arm_obj.state_mode,
        "fwd_read_hi_only": arm_obj.fwd_read_hi_only,
        "trimul_mode": arm_obj.trimul_mode,
        "triattn_mode": arm_obj.triattn_mode,
        "case": args.worker_case,
        "tokens": int(args.worker_tokens),
        "seed": int(args.seed),
        "recycles": int(args.recycles),
        "steps": int(args.steps),
        "samples": int(args.samples),
        "backend": args.backend,
    }
    if args.resume and status_path.is_file() and record_path.is_file():
        st = json.loads(status_path.read_text(encoding="utf-8"))
        if st.get("status") == "fit" and st.get("config_signature") == sig:
            return 0

    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
    base_record: dict[str, Any] = {
        "schema_version": bench_driver.SCHEMA_VERSION,
        "program": f"resfold-gate83-{arm_obj.name}",
        "resfold_commit": e2e_driver._git_commit(),
        "model": model_name,
        "arm": dir_arm,
        "gate79_arm": arm_obj.name,  # reused by gate80.aggregate_multiseed_l3
        "gate83_arm": arm_obj.name,
        "gate83_state_mode": arm_obj.state_mode,
        "gate83_fwd_read_hi_only": arm_obj.fwd_read_hi_only,
        "gate83_trimul_mode": arm_obj.trimul_mode,
        "gate83_triattn_mode": arm_obj.triattn_mode,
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
        counts: dict[str, int] = {}
        t0 = time.perf_counter()
        tracker.start_run()

        with patch_gate83_trunk(arm_obj, counts=counts, chunk_rows=int(args.chunk_rows)):
            out = gate79._run_fold_forward(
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

        if device.type == "cuda":
            torch.cuda.synchronize(device)
        wall = tracker.wall_seconds() if device.type == "cuda" else round(time.perf_counter() - t0, 6)
        coords = e2e_driver._extract_coords(model_name, out)
        if not bool(coords.isfinite().all().item()):
            raise ValueError("nonfinite coordinates produced in Gate 83 L3 forward")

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
        all_alloc = [
            float(v["peak_allocated_gib"]) for v in norm_phases.values() if v.get("peak_allocated_gib") is not None
        ]
        all_resv = [
            float(v["peak_reserved_gib"]) for v in norm_phases.values() if v.get("peak_reserved_gib") is not None
        ]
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
            "gate83_call_counts": counts,
            "coords_finite": True,
            "structures": struct_info,
        }
        bench_driver._write_json_atomic(record_path, record)
        bench_driver._write_json_atomic(
            status_path,
            {
                "schema_version": bench_driver.SCHEMA_VERSION,
                "status": "fit",
                "config_signature": sig,
                "record_path": str(record_path),
            },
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
        print(f"GATE83_WORKER_FAILED [{status}] {model_name}/{arm_obj.name}: {fline}", file=sys.stderr)
        return 3 if fclass == "oom" else 1


def run_stage_fold(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out is None:
        raise ValueError("--out is required for --stage fold")
    folds_dir = args.out / "l3_folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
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
                for arm_name in arms:
                    dir_arm = _dir_arm_label(arm_name)
                    cell_dir = folds_dir / model_name / dir_arm / case.name / f"seed-{int(seed)}"
                    cmd = [
                        sys.executable,
                        str(Path(__file__).resolve()),
                        "--worker",
                        "--worker-model", model_name,
                        "--worker-arm", arm_name,
                        "--seed", str(int(seed)),
                        "--worker-case", case.name,
                        "--worker-pdb-id", case.pdb_id or "",
                        "--worker-tokens", str(case.tokens),
                        "--worker-batch", str(bpath),
                        "--worker-fold-input", "" if case.fold_input is None else str(case.fold_input),
                        "--worker-ref-cif", "" if case.reference_cif is None else str(case.reference_cif),
                        "--worker-cell-dir", str(cell_dir),
                        "--recycles", str(wl["recycles"]),
                        "--steps", str(wl["steps"]),
                        "--samples", str(wl["samples"]),
                        "--band-rows", str(args.band_rows),
                        "--trimul-band", str(args.trimul_band),
                        "--chunk-rows", str(args.chunk_rows),
                        "--device", str(args.device),
                        "--backend", str(args.backend),
                        "--out", str(args.out),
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
                    print(f"[gate83-fold] {model_name}/{arm_name}/{case.name}/seed-{seed}: rc={rc}", flush=True)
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
        "gate": "gate83",
        "stage": "fold",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "models": list(models),
        "arms": list(arms),
        "cases": [c.name for c in cases],
        "seeds": [int(s) for s in seeds],
        "ran": ran,
        "skipped_missing_batch": skipped,
    }
    bench_driver._write_json_atomic(args.out / "gate83_fold_manifest.json", manifest)
    return manifest


# ------------------------------------------------------------------ Stage: score (0-GPU BioIR/USalign/MonLib/DockQ)


def _stage_merged_folds_readonly(
    *,
    folds_dir: Path,
    ctrl_folds_dir: Path | None,
    stage_root: Path,
    models: Sequence[str],
    dir_arms: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    seeds: Sequence[int],
) -> dict[tuple[str, str, str, int], Path]:
    """Symlink folds read-only into ``stage_root``; ``control_bf16`` falls back to ``ctrl_folds_dir``."""
    resolved: dict[tuple[str, str, str, int], Path] = {}
    for m in models:
        for da in dir_arms:
            for c in cases:
                for s in seeds:
                    rel = Path(m) / da / c.name / f"seed-{int(s)}"
                    src = folds_dir / rel
                    if not src.is_dir() and da == "control_bf16" and ctrl_folds_dir is not None:
                        cand = ctrl_folds_dir / rel
                        if cand.is_dir():
                            src = cand
                    if not src.is_dir():
                        continue
                    resolved[(m, da, c.name, int(s))] = src
                    dst = stage_root / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    if dst.is_symlink() or dst.exists():
                        if dst.is_symlink() and dst.resolve() == src.resolve():
                            continue
                        if dst.is_symlink():
                            dst.unlink()
                        else:
                            continue
                    os.symlink(src.resolve(), dst, target_is_directory=True)
    return resolved


def run_stage_score(
    args: argparse.Namespace,
    models: Sequence[str],
    cases: Sequence[bench_driver.CaseSpec],
    arms: Sequence[str],
    seeds: Sequence[int],
) -> dict[str, Any]:
    if args.out is None:
        raise ValueError("--out is required for --stage score")
    folds_dir = Path(args.folds_dir) if args.folds_dir is not None else (args.out / "l3_folds")
    ctrl_folds_dir = Path(args.ctrl_folds_dir) if args.ctrl_folds_dir is not None else None
    if not folds_dir.is_dir():
        raise FileNotFoundError(f"--folds-dir does not exist: {folds_dir}")

    args.out.mkdir(parents=True, exist_ok=True)
    score_arms = list(dict.fromkeys(["ctrl_bf16", *arms]))
    dir_arms = list(dict.fromkeys(_dir_arm_label(a) for a in score_arms))
    stage_root = args.out / "_score_stage"
    src_map = _stage_merged_folds_readonly(
        folds_dir=folds_dir,
        ctrl_folds_dir=ctrl_folds_dir,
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
    for row in enriched:
        key = (str(row["model"]), str(row["arm"]), str(row["case"]), int(row["seed"]))
        orig_dir = src_map.get(key)
        orig_rec = (orig_dir / "record.json") if orig_dir is not None else None
        if orig_rec is not None and orig_rec.is_file():
            row["record_path"] = str(orig_rec)
            rec = json.loads(orig_rec.read_text(encoding="utf-8"))
            row["gate79_arm"] = rec.get("gate83_arm", rec.get("gate79_arm", row.get("arm")))
            row["top_sample"] = (rec.get("structures") or {}).get("top_sample")
            row["ranking_score"] = (rec.get("structures") or {}).get("ranking_score")
            kept_rows.append(row)
        elif row.get("status") not in (None, "missing"):
            kept_rows.append(row)

    agg = gate80.aggregate_multiseed_l3(kept_rows, seeds=seeds)
    diag = diagnose_gate83_isolation(agg)
    doc = {
        **agg,
        "gate83_diagnosis": diag,
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "folds_dir": str(folds_dir),
        "ctrl_folds_dir": None if ctrl_folds_dir is None else str(ctrl_folds_dir),
        "models": list(models),
        "arms": list(score_arms),
        "cases": [c.name for c in cases],
        "rows": kept_rows,
    }
    bench_driver._write_json_atomic(args.out / "gate83_isolation_summary.json", doc)
    report = gate80.render_multiseed_report(doc)
    report += (
        f"\n## Gate 83 Causal Isolation Diagnosis\n\n"
        f"- Verdict: **{diag['diagnosis']}** (`go={diag['go']}`, winner=`{diag['winner']}`)\n"
        f"- Arm pass map: `{diag['arm_pass']}`\n"
        f"- Reason: {diag['reason']}\n"
    )
    (args.out / "gate83_isolation_report.md").write_text(report, encoding="utf-8")
    return doc


# ------------------------------------------------------------------ Stage: check (CPU-Safe Self-Tests)


def run_stage_check() -> dict[str, Any]:
    """Pure-CPU verification of shipping residual-pair state parity, hook routing, and causal diagnosis."""
    gen = torch.Generator(device="cpu").manual_seed(8301)
    n, c = 17, 128  # non-16 / non-32 tail shape
    x = torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16)
    pm = torch.ones((n, n), dtype=torch.float32)
    pm[13:, :] = 0.0
    pm[:, 13:] = 0.0
    x_masked = x * pm.unsqueeze(-1).to(torch.bfloat16)

    # 1. Exact parity against src.kernels.residual_pair on int4_i8lo and mxfp8_i4lo.
    parity_ok: dict[str, bool] = {}
    for fmt, hi_only in (("int4_i8lo", False), ("mxfp8_i4lo", True)):
        mgr = _ResidualPairStateManager(x, pm, fmt=fmt, fwd_read_hi_only=hi_only, backend="torch", chunk_rows=8)
        rec_fwd = torch.empty_like(x)
        rec_comp = torch.empty_like(x)
        mgr.reconstruct_fwd_into(rec_fwd, pm)
        mgr.reconstruct_comp_into(rec_comp, pm)

        hi_b, lo_b = RESIDUAL_PAIR_FORMATS[fmt]
        ref_hi = torch.empty((n, n, hi_b), dtype=torch.uint8)
        ref_lo = torch.empty((n, n, lo_b), dtype=torch.uint8)
        pack_residual_pair_band(x_masked.contiguous(), ref_hi, ref_lo, fmt=fmt, backend="torch")
        ref_fwd = torch.empty_like(x)
        ref_comp = torch.empty_like(x)
        if hi_only:
            unpack_residual_pair_hi_band(ref_hi, out=ref_fwd, fmt=fmt, backend="torch")
        else:
            unpack_residual_pair_band(ref_hi, ref_lo, out=ref_fwd, fmt=fmt, backend="torch")
        unpack_residual_pair_band(ref_hi, ref_lo, out=ref_comp, fmt=fmt, backend="torch")
        ref_fwd.masked_fill_(~(pm > 0.5).unsqueeze(-1), 0.0)
        ref_comp.masked_fill_(~(pm > 0.5).unsqueeze(-1), 0.0)
        delta = (0.1 * torch.randn((n, n, c), generator=gen, dtype=torch.bfloat16)) * pm.unsqueeze(-1).to(torch.bfloat16)
        mgr.integrate_delta(delta, pm)
        pack_residual_pair_add_band(ref_comp.contiguous(), delta.contiguous(), ref_hi, ref_lo, fmt=fmt, backend="torch")
        parity_ok[fmt] = bool(
            torch.equal(rec_fwd, ref_fwd)
            and torch.equal(rec_comp, ref_comp)
            and torch.equal(mgr.z_hi, ref_hi)
            and torch.equal(mgr.z_lo, ref_lo)
        )
        mgr.close()

    # 2. Causal diagnosis branch checks.
    def _mock_agg(pass_map: dict[str, bool]) -> dict[str, Any]:
        return {
            "paired_median_verdict": {
                "arm_summaries": {
                    k: {"cells_present": 2, "cells_total": 2, "passes_all_cells": v}
                    for k, v in pass_map.items()
                }
            }
        }

    diag_checks = {
        "both_pass": diagnose_gate83_isolation(
            _mock_agg({"r12_int4_i8lo_nvfp4_fp8": True, "r8_mxfp8_direct_nvfp4_fp8": True})
        )["diagnosis"]
        == "GO_ZERO_H2D_8B_AND_12B",
        "r12_only": diagnose_gate83_isolation(
            _mock_agg({"r12_int4_i8lo_nvfp4_fp8": True, "r8_mxfp8_direct_nvfp4_fp8": False})
        )["diagnosis"]
        == "GO_INT4_I8LO_RECONSTRUCTED",
        "blame_storage": diagnose_gate83_isolation(
            _mock_agg(
                {"r12_int4_i8lo_nvfp4_fp8": False, "r8_mxfp8_direct_nvfp4_fp8": False, "bf16_nvfp4_fp8": True}
            )
        )["diagnosis"]
        == "BLAME_STORAGE_RESIDUAL_PAIR",
        "blame_nvfp4": diagnose_gate83_isolation(
            _mock_agg({"bf16_nvfp4_fp8": False, "bf16_bf16trimul_fp8triattn": True})
        )["diagnosis"]
        == "BLAME_NVFP4_TRIMUL",
        "blame_fp8": diagnose_gate83_isolation(
            _mock_agg({"bf16_nvfp4_fp8": False, "bf16_bf16trimul_fp8triattn": False})
        )["diagnosis"]
        == "BLAME_FP8_TRIATTN",
    }

    passed = all(parity_ok.values()) and all(diag_checks.values())
    return {
        "gate": "gate83_check",
        "passed": passed,
        "residual_pair_parity": parity_ok,
        "diagnosis_checks": diag_checks,
    }


# ------------------------------------------------------------------ CLI


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--stage", choices=VALID_STAGES, default="check")
    p.add_argument("--worker", action="store_true")
    p.add_argument("--worker-model", default="af3")
    p.add_argument("--worker-arm", default="r12_int4_i8lo_nvfp4_fp8")
    p.add_argument("--worker-case", default="4k_10fd")
    p.add_argument("--worker-pdb-id", default="10FD")
    p.add_argument("--worker-tokens", type=int, default=3802)
    p.add_argument("--worker-batch", default="")
    p.add_argument("--worker-fold-input", default="")
    p.add_argument("--worker-ref-cif", default="")
    p.add_argument("--worker-cell-dir", default="")
    p.add_argument("--prepared-dir", type=Path, default=Path("/home/tae/protein-sequence-input-data"))
    p.add_argument("--extra-prepared-dirs", default="")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--cases", default="4k_10fd")
    p.add_argument("--arms", default="r12_int4_i8lo_nvfp4_fp8,r8_mxfp8_direct_nvfp4_fp8,bf16_nvfp4_fp8,bf16_bf16trimul_fp8triattn")
    p.add_argument("--seeds", default="1,2,3")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--recycles", type=int, default=None)
    p.add_argument("--steps", type=int, default=None)
    p.add_argument("--samples", type=int, default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--chunk-rows", type=int, default=256)
    p.add_argument("--device", default="cuda")
    p.add_argument("--backend", default="cute")
    p.add_argument("--weights", type=Path, default=None)
    p.add_argument("--cell-timeout-s", type=int, default=7200)
    p.add_argument("--folds-dir", type=Path, default=None)
    p.add_argument("--ctrl-folds-dir", type=Path, default=None)
    p.add_argument("--usalign", type=Path, default=Path("/mnt/fuse4_data/tae/tools/USalign/USalign"))
    p.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/data/ccp4_monlib"))
    p.add_argument("--dockq-bin", type=Path, default=None)
    p.add_argument("--dockq-n-cpu", type=int, default=1)
    p.add_argument("--score-workers", type=int, default=1)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--out", type=Path, default=None)
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.worker:
        return run_worker_fold(args)
    if args.stage == "check":
        res = run_stage_check()
        print(json.dumps(res, indent=2, sort_keys=True), flush=True)
        return 0 if res["passed"] else 1

    models = validate_models(bench_driver.parse_csv_strings(args.models, flag_name="--models"))
    arms = validate_arms(bench_driver.parse_csv_strings(args.arms, flag_name="--arms"))
    seeds = [int(s) for s in bench_driver.parse_csv_strings(args.seeds, flag_name="--seeds")]
    extra_dirs = (
        [Path(x) for x in bench_driver.parse_csv_strings(args.extra_prepared_dirs, flag_name="--extra-prepared-dirs")]
        if args.extra_prepared_dirs
        else []
    )
    case_names = bench_driver.parse_csv_strings(args.cases, flag_name="--cases")
    case_specs = gate79.discover_cases_multi_root(
        args.prepared_dir, case_names, extra_prepared_dirs=extra_dirs
    )

    if args.stage == "fold":
        manifest = run_stage_fold(args, models, case_specs, arms, seeds)
        n_fail = sum(1 for r in manifest["ran"] if r["returncode"] != 0)
        print(
            f"[gate83-fold] complete -> {args.out / 'gate83_fold_manifest.json'} "
            f"(ran={len(manifest['ran'])}, failed={n_fail}, skipped={len(manifest['skipped_missing_batch'])})",
            flush=True,
        )
        return 0 if n_fail == 0 else 1

    doc = run_stage_score(args, models, case_specs, arms, seeds)
    diag = doc["gate83_diagnosis"]
    print(
        f"[gate83-score] complete -> {args.out / 'gate83_isolation_summary.json'} "
        f"(diagnosis={diag['diagnosis']}, go={diag['go']}, winner={diag['winner']})",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
