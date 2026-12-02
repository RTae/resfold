"""Gate 59-B: Hardware-Faithful Trunk 48-Block x 5-Sublayer Z_lo Sync Gating Probe.

Closes Gate 52-A's ``cadence="block"`` 16-bit BF16 loophole (``gate52_split_mantissa_probe.py:642-662``) by
enforcing strict ``MXFP8 (1x32, 8.25 bpe)`` re-quantization of live GPU ``Z_hi`` after **every single Pairformer
sublayer** (``trimul_out``, ``trimul_in``, ``triattn_start``, ``triattn_end``, ``pair_transition`` = 5/block x
48 blocks x 11 passes = 2,640 sublayer hooks per fold), while gating CPU ``Z_lo`` (``INT4 1x32``, 9.0 physical
bits/entry per H2D+D2H sync) across sublayers, block depth, and early recycles without zeroing persistent ``Z_lo``
mid-pass.

Core arms (7, D2a; Gate 57-A IEEE dense anchor cited with explicit caveat) + optional 8th TF32 dense anchor
(``--include-dense-ref``):
  1. ``control_bf16``               : Exact untouched BF16 Pairformer control (144.0 b/blk PairStream ref).
  2. ``neg_mxfp8_all11_no_ef``      : Positive-failure negative control (0x/blk Z_lo sync all 11 passes).
  3. ``subq_blk_ef_trans``          : 1x/blk Z_lo sync at ``pair_transition`` (9.0 b/blk physical, 16.0x cut).
  4. ``subq_2x_trimul_trans``       : 2x/blk Z_lo sync at ``trimul_in`` + ``pair_transition`` (18.0 b/blk, 8.0x).
  5. ``subq_depth_tiered_5_1``      : 5x/blk on hot blocks ``0..7, 40..47`` (16/48); 1x/blk on ``8..39`` (32/48)
                                      (21.0 b/blk unfused / 18.0 b/blk chained, 6.86x / 8.00x cut).
  6. ``subq_depth_tiered_5_0``      : 5x/blk on hot blocks ``0..7, 40..47``; 0x/blk on ``8..39``
                                      (15.0 b/blk unfused / 12.0 b/blk chained, 9.60x / 12.0x cut).
  7. ``subq_depth_tiered_5_1_ron2`` : 0x/blk on early passes ``0..1``; ``depth_tiered_5_1`` on passes ``2..10``
                                      (17.1818 b/blk unfused / 14.7273 b/blk chained, 8.38x / 9.78x cut).
  8. ``ref_mxfp8_i4lo_sub_ef_tf32`` : Optional (``--include-dense-ref``) dense 5x/blk TF32 anchor (45.0 / 36.0 b/blk).

Zero edits to ``src/``. Paired full-model folds on 7NU0 (N=918) and L1 (N=1,872), seed 1, 11 trunk passes,
5 diffusion samples x 200 steps, TF32 (``matmul_precision="high"``), US-align TM-score, OpenStructure CA lDDT,
and pinned CCP4 covalent geometry.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy import gate57_trunk_split_mantissa_probe as g57  # noqa: E402
from benchmarks.accuracy import gate58_common as g58  # noqa: E402
from benchmarks.accuracy import gate58_trunk_probe as g58t  # noqa: E402
from benchmarks.accuracy.gate45_level3_folds import Gate45Arm, _fold_and_score_arm  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

GIB = 1024**3
PAIRSTREAM_BITS_PER_BLOCK = 144.0  # 5 H2D + 4 D2H of 16-bit BF16 Z (src/stacks/host.py:20)
PHYSICAL_BITS_PER_SYNC_INT4 = 9.0  # 2 x 4.5-bit INT4 1x32 H2D+D2H round-trip per Z_lo sync
DENSE_SUB_EF_UNFUSED_BITS_PER_BLOCK = 45.0  # 5 x 9.0 b/sync unfused per Pairformer block
DENSE_SUB_EF_CHAINED_BITS_PER_BLOCK = 36.0  # 4 x 9.0 b/sync (triattn_end + pair_transition chained; Gate 57)
NUM_TRUNK_BLOCKS = 48
DEFAULT_TARGETS = "7NU0,L1"
DEFAULT_HI_FMT = "mxfp8_e4m3_1x32"
DEFAULT_LO_FMT = "int4_1x32"

PAIR_SUBOP_NAMES: tuple[str, ...] = g58t.PAIR_SUBOP_NAMES
ALL_SUBOPS: frozenset[str] = frozenset(PAIR_SUBOP_NAMES)
HOT_BLOCKS_DEFAULT: frozenset[int] = frozenset(range(0, 8)) | frozenset(range(40, 48))

DENSE_REF_ARM_NAME = "ref_mxfp8_i4lo_sub_ef_tf32"

# Audited Gate 57-A dense sub_ef anchor (job 28489, fuse3 PRO 6000 38:00.0, IEEE FP32 matmul precision).
# Cited per D2a with explicit IEEE-vs-TF32 caveat (control_bf16 shifted only d_conf=-0.0004).
GATE57A_DENSE_SUB_EF_ANCHOR: dict[str, object] = {
    "source_artifact": "gate57a_trunk_28489.json",
    "commit": "75f35274f",
    "matmul_precision": "highest",
    "caveat": "IEEE FP32 matmul precision vs Gate 59-B TF32 (control_bf16 L1 rank_conf shifted -0.0004: 0.7284 -> 0.7280)",
    "targets": {
        "7NU0": {"mean_tm_score": 0.8822, "top_ranking_score": 0.9572},
        "L1": {
            "mean_tm_score": 0.8401,
            "top_ranking_score": 0.7363,
            "mean_clashes": 10.8,
            "max_bond_outliers": 0,
            "max_angle_outliers": 0,
        },
    },
}


@dataclass(frozen=True)
class Gate59TrunkArm:
    name: str
    kind: str  # "control" | "gated_sub_ef"
    hi_fmt: str = DEFAULT_HI_FMT
    lo_fmt: str = DEFAULT_LO_FMT
    r_on: int = 0  # first pass index where Z_lo sync is permitted (11 = never / no_ef)
    hot_blocks: frozenset[int] = frozenset()
    hot_subops: frozenset[str] = frozenset()
    cold_subops: frozenset[str] = frozenset()


GATE59_TRUNK_ARMS: dict[str, Gate59TrunkArm] = {
    "control_bf16": Gate59TrunkArm(
        name="control_bf16",
        kind="control",
        hi_fmt="exact",
        lo_fmt="none",
        r_on=11,
    ),
    "neg_mxfp8_all11_no_ef": Gate59TrunkArm(
        name="neg_mxfp8_all11_no_ef",
        kind="gated_sub_ef",
        hi_fmt=DEFAULT_HI_FMT,
        lo_fmt="none",
        r_on=11,
    ),
    "subq_blk_ef_trans": Gate59TrunkArm(
        name="subq_blk_ef_trans",
        kind="gated_sub_ef",
        hi_fmt=DEFAULT_HI_FMT,
        lo_fmt=DEFAULT_LO_FMT,
        r_on=0,
        cold_subops=frozenset({"pair_transition"}),
    ),
    "subq_2x_trimul_trans": Gate59TrunkArm(
        name="subq_2x_trimul_trans",
        kind="gated_sub_ef",
        hi_fmt=DEFAULT_HI_FMT,
        lo_fmt=DEFAULT_LO_FMT,
        r_on=0,
        cold_subops=frozenset({"trimul_in", "pair_transition"}),
    ),
    "subq_depth_tiered_5_1": Gate59TrunkArm(
        name="subq_depth_tiered_5_1",
        kind="gated_sub_ef",
        hi_fmt=DEFAULT_HI_FMT,
        lo_fmt=DEFAULT_LO_FMT,
        r_on=0,
        hot_blocks=HOT_BLOCKS_DEFAULT,
        hot_subops=ALL_SUBOPS,
        cold_subops=frozenset({"pair_transition"}),
    ),
    "subq_depth_tiered_5_0": Gate59TrunkArm(
        name="subq_depth_tiered_5_0",
        kind="gated_sub_ef",
        hi_fmt=DEFAULT_HI_FMT,
        lo_fmt=DEFAULT_LO_FMT,
        r_on=0,
        hot_blocks=HOT_BLOCKS_DEFAULT,
        hot_subops=ALL_SUBOPS,
        cold_subops=frozenset(),
    ),
    "subq_depth_tiered_5_1_ron2": Gate59TrunkArm(
        name="subq_depth_tiered_5_1_ron2",
        kind="gated_sub_ef",
        hi_fmt=DEFAULT_HI_FMT,
        lo_fmt=DEFAULT_LO_FMT,
        r_on=2,
        hot_blocks=HOT_BLOCKS_DEFAULT,
        hot_subops=ALL_SUBOPS,
        cold_subops=frozenset({"pair_transition"}),
    ),
    DENSE_REF_ARM_NAME: Gate59TrunkArm(
        name=DENSE_REF_ARM_NAME,
        kind="gated_sub_ef",
        hi_fmt=DEFAULT_HI_FMT,
        lo_fmt=DEFAULT_LO_FMT,
        r_on=0,
        cold_subops=ALL_SUBOPS,
    ),
}

CORE_ARM_NAMES: tuple[str, ...] = tuple(k for k in GATE59_TRUNK_ARMS if k != DENSE_REF_ARM_NAME)


def should_sync_z_lo(arm: Gate59TrunkArm, pass_idx: int, blk_idx: int, subop_name: str) -> bool:
    """Return True iff ``(pass_idx, blk_idx, subop_name)`` triggers a CPU ``Z_lo`` H2D+D2H error-feedback sync."""
    if subop_name not in ALL_SUBOPS:
        raise ValueError(f"unknown Pairformer sublayer {subop_name!r}; expected one of {PAIR_SUBOP_NAMES}")
    if arm.kind == "control" or arm.lo_fmt == "none" or pass_idx < arm.r_on:
        return False
    if blk_idx in arm.hot_blocks:
        return subop_name in arm.hot_subops
    return subop_name in arm.cold_subops


def evaluate_arm_sync_schedule(
    arm: Gate59TrunkArm,
    *,
    num_passes: int = 11,
    num_blocks: int = NUM_TRUNK_BLOCKS,
) -> dict[str, int]:
    """Deterministically tally ``sync_calls``, ``mxfp8_only_calls``, and chained sync savings for ``arm``."""
    if arm.kind == "control":
        return {
            "num_passes": num_passes,
            "num_blocks": num_blocks,
            "sync_calls": 0,
            "mxfp8_only_calls": 0,
            "total_sublayer_calls": 0,
            "chained_sync_savings": 0,
        }
    sync_calls = 0
    mxfp8_only_calls = 0
    chained_savings = 0
    for pidx in range(num_passes):
        for blk_idx in range(num_blocks):
            synced_in_blk: set[str] = set()
            for sname in PAIR_SUBOP_NAMES:
                if should_sync_z_lo(arm, pidx, blk_idx, sname):
                    sync_calls += 1
                    synced_in_blk.add(sname)
                else:
                    mxfp8_only_calls += 1
            if "triattn_end" in synced_in_blk and "pair_transition" in synced_in_blk:
                chained_savings += 1
    return {
        "num_passes": num_passes,
        "num_blocks": num_blocks,
        "sync_calls": sync_calls,
        "mxfp8_only_calls": mxfp8_only_calls,
        "total_sublayer_calls": sync_calls + mxfp8_only_calls,
        "chained_sync_savings": chained_savings,
    }


@torch.no_grad()
def apply_sublayer_gating_step(
    z_in: torch.Tensor,
    z_lo: torch.Tensor | None,
    *,
    do_sync: bool,
    hi_fmt: str,
    lo_fmt: str,
    valid_2d: torch.Tensor,
    row_chunk: int = g58.Z_ROW_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor | None, float, float | None]:
    """Hardware-faithful single-sublayer step enforcing strict ``hi_fmt`` GPU ``Z_hi`` on every sublayer.

    - ``do_sync=True``: consumes conserved ``z_lo``, re-quantizes ``Z_hi`` to ``hi_fmt`` and updates ``Z_lo`` in
      ``lo_fmt`` via ``split_mantissa_sub_ef_fixed_mask_z``.
    - ``do_sync=False``: strictly re-quantizes ``Z_hi`` to ``hi_fmt`` via ``quant_sub_no_ef_z`` while leaving
      persistent CPU ``z_lo`` completely untouched (never zeroed mid-pass).
    """
    if do_sync:
        z_next, z_lo_next, h_rel, l_rel = g58t.split_mantissa_sub_ef_fixed_mask_z(
            z_in,
            z_lo,
            hi_fmt=hi_fmt,
            lo_fmt=lo_fmt,
            valid_2d=valid_2d,
            active_2d=None,
            row_chunk=row_chunk,
        )
        return z_next, z_lo_next, h_rel, l_rel
    z_next, h_rel = g58t.quant_sub_no_ef_z(
        z_in,
        hi_fmt=hi_fmt,
        valid_2d=valid_2d,
        row_chunk=row_chunk,
    )
    return z_next, z_lo, h_rel, None


def _build_gate59_trunk_ops(
    base_ops,
    fast_pol: FastPolicy,
    arm: Gate59TrunkArm,
    valid_2d: torch.Tensor,
    trunk_stats: dict,
):
    if arm.kind == "control":
        return base_ops

    v2 = valid_2d.to(dtype=torch.bool)
    state: dict[str, int] = {
        "pass_idx": 0,
        "sync_calls": 0,
        "mxfp8_only_calls": 0,
        "chained_sync_savings": 0,
    }
    pass_logs: list[dict[str, object]] = []
    trunk_stats["passes"] = pass_logs
    trunk_stats["sync_calls"] = 0
    trunk_stats["mxfp8_only_calls"] = 0
    trunk_stats["total_sublayer_calls"] = 0
    trunk_stats["chained_sync_savings"] = 0

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = state["pass_idx"]
        state["pass_idx"] = pidx + 1

        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        num_blocks = len(blocks)
        pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)

        pass_has_sync = any(
            should_sync_z_lo(arm, pidx, blk_idx, sname)
            for blk_idx in range(num_blocks)
            for sname in PAIR_SUBOP_NAMES
        )

        hi_rels: list[float] = []
        lo_rels: list[float] = []
        z_lo: torch.Tensor | None
        if pass_has_sync:
            z_cur, z_lo, entry_h_rel, entry_l_rel = g58t.split_mantissa_sub_ef_fixed_mask_z(
                pair_w,
                None,
                hi_fmt=arm.hi_fmt,
                lo_fmt=arm.lo_fmt,
                valid_2d=v2,
                active_2d=None,
            )
            del pair_w
            hi_rels.append(entry_h_rel)
            lo_rels.append(entry_l_rel)
        else:
            z_cur, entry_h_rel = g58t.quant_sub_no_ef_z(pair_w, hi_fmt=arm.hi_fmt, valid_2d=v2)
            del pair_w
            z_lo = None
            hi_rels.append(entry_h_rel)

        pass_sync_calls = 0
        pass_mxfp8_only_calls = 0
        pass_chained_savings = 0

        for blk_idx, w_blk in enumerate(blocks):
            synced_in_blk: set[str] = set()

            def _after_subop(
                z_in: torch.Tensor,
                sname: str,
                _blk_idx: int = blk_idx,
                _synced: set[str] = synced_in_blk,
            ) -> torch.Tensor:
                nonlocal z_lo, pass_sync_calls, pass_mxfp8_only_calls
                do_sync = should_sync_z_lo(arm, pidx, _blk_idx, sname)
                z_n, z_lo, hr, lr = apply_sublayer_gating_step(
                    z_in,
                    z_lo,
                    do_sync=do_sync,
                    hi_fmt=arm.hi_fmt,
                    lo_fmt=arm.lo_fmt,
                    valid_2d=v2,
                )
                hi_rels.append(hr)
                if do_sync:
                    pass_sync_calls += 1
                    _synced.add(sname)
                    if lr is not None:
                        lo_rels.append(lr)
                else:
                    pass_mxfp8_only_calls += 1
                return z_n

            z_cur = g58t._run_pairformer_subops(w_blk, z_cur, pair_mask, fast_pol, _after_subop)
            if "triattn_end" in synced_in_blk and "pair_transition" in synced_in_blk:
                pass_chained_savings += 1

            pair_logits = gpu._single_pair_logits(w_blk, z_cur, fast_pol, AF3_TRUNK_CONVENTIONS)
            single_w = gpu.single_attention(
                w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
            )
            del pair_logits
            single_w = gpu.transition(w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS)

        expected_pass_subops = num_blocks * len(PAIR_SUBOP_NAMES)
        if pass_sync_calls + pass_mxfp8_only_calls != expected_pass_subops:
            raise RuntimeError(
                f"HARDWARE-FAITHFUL INVARIANT VIOLATION on pass {pidx}: "
                f"sync_calls={pass_sync_calls} + mxfp8_only_calls={pass_mxfp8_only_calls} "
                f"!= {expected_pass_subops}"
            )

        if z_lo is not None:
            pair_out = (z_cur.float() + z_lo.float()).to(z_cur.dtype)
            del z_cur, z_lo
        else:
            pair_out = z_cur
            del z_lo

        state["sync_calls"] += pass_sync_calls
        state["mxfp8_only_calls"] += pass_mxfp8_only_calls
        state["chained_sync_savings"] += pass_chained_savings

        pass_logs.append(
            {
                "pass": pidx,
                "num_blocks": num_blocks,
                "pass_has_sync": pass_has_sync,
                "sync_calls": pass_sync_calls,
                "mxfp8_only_calls": pass_mxfp8_only_calls,
                "chained_sync_savings": pass_chained_savings,
                "entry_hi_rel_l2": round(entry_h_rel, 5),
                "mean_hi_rel_l2": round(statistics.mean(hi_rels), 5),
                "mean_lo_rel_l2": round(statistics.mean(lo_rels), 5) if lo_rels else None,
            }
        )
        trunk_stats["num_passes"] = len(pass_logs)
        trunk_stats["num_blocks"] = num_blocks
        trunk_stats["sync_calls"] = state["sync_calls"]
        trunk_stats["mxfp8_only_calls"] = state["mxfp8_only_calls"]
        trunk_stats["total_sublayer_calls"] = state["sync_calls"] + state["mxfp8_only_calls"]
        trunk_stats["chained_sync_savings"] = state["chained_sync_savings"]
        return pair_out, single_w

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


def summarize_gate59_trunk_pcie_budget(
    arm: Gate59TrunkArm,
    trunk_stats: dict | None = None,
    *,
    num_passes: int = 11,
    num_blocks: int = NUM_TRUNK_BLOCKS,
) -> dict[str, float | int | None]:
    """Compute D4a physical round-trip Trunk PCIe budget (9.0 b/sync unfused & chained) + Gate 57 footnote."""
    passes = (trunk_stats or {}).get("passes", [])
    if passes:
        n_passes = len(passes)
        n_blocks = int((trunk_stats or {}).get("num_blocks", num_blocks))
        total_syncs = sum(int(p["sync_calls"]) for p in passes)
        total_mxfp8_only = sum(int(p["mxfp8_only_calls"]) for p in passes)
        total_chained_savings = sum(int(p["chained_sync_savings"]) for p in passes)
    else:
        sched = evaluate_arm_sync_schedule(arm, num_passes=num_passes, num_blocks=num_blocks)
        n_passes = sched["num_passes"]
        n_blocks = sched["num_blocks"]
        total_syncs = sched["sync_calls"]
        total_mxfp8_only = sched["mxfp8_only_calls"]
        total_chained_savings = sched["chained_sync_savings"]

    if arm.kind == "control":
        return {
            "gpu_bits": 16.0,
            "gpu_vram_compression_x": 1.0,
            "lo_bits_per_entry": 0.0,
            "physical_bits_per_sync": 0.0,
            "num_passes": n_passes,
            "num_blocks": n_blocks,
            "sync_calls": 0,
            "mxfp8_only_calls": 0,
            "total_sublayer_calls": 0,
            "chained_sync_savings": 0,
            "physical_b_per_blk_unfused": PAIRSTREAM_BITS_PER_BLOCK,
            "physical_b_per_blk_chained": PAIRSTREAM_BITS_PER_BLOCK,
            "pcie_reduction_vs_pairstream_unfused_x": 1.0,
            "pcie_reduction_vs_pairstream_chained_x": 1.0,
            "pcie_reduction_vs_dense_sub_ef_unfused_x": round(
                DENSE_SUB_EF_UNFUSED_BITS_PER_BLOCK / PAIRSTREAM_BITS_PER_BLOCK, 4
            ),
            "pcie_reduction_vs_dense_sub_ef_chained_x": round(
                DENSE_SUB_EF_CHAINED_BITS_PER_BLOCK / PAIRSTREAM_BITS_PER_BLOCK, 4
            ),
            "gate57_naive_36_over_5_b_per_blk": PAIRSTREAM_BITS_PER_BLOCK,
        }

    hi_b = g57.HI_BITS_PER_ENTRY[arm.hi_fmt]
    lo_b = g57.LO_BITS_PER_ENTRY[arm.lo_fmt]
    bits_per_sync = 2.0 * lo_b  # 1 full H2D + D2H round-trip = 9.0 b/sync for int4_1x32
    denom_blocks = max(1, n_passes * n_blocks)
    chained_syncs = max(0, total_syncs - total_chained_savings)

    phys_unfused = (total_syncs / denom_blocks) * bits_per_sync
    phys_chained = (chained_syncs / denom_blocks) * bits_per_sync
    naive_36_over_5 = (
        (total_syncs / (denom_blocks * len(PAIR_SUBOP_NAMES))) * DENSE_SUB_EF_CHAINED_BITS_PER_BLOCK
        if lo_b > 0.0
        else 0.0
    )

    return {
        "gpu_bits": hi_b,
        "gpu_vram_compression_x": round(16.0 / hi_b, 2),
        "lo_bits_per_entry": lo_b,
        "physical_bits_per_sync": bits_per_sync,
        "num_passes": n_passes,
        "num_blocks": n_blocks,
        "sync_calls": total_syncs,
        "mxfp8_only_calls": total_mxfp8_only,
        "total_sublayer_calls": total_syncs + total_mxfp8_only,
        "chained_sync_savings": total_chained_savings,
        "physical_b_per_blk_unfused": round(phys_unfused, 4),
        "physical_b_per_blk_chained": round(phys_chained, 4),
        "pcie_reduction_vs_pairstream_unfused_x": (
            round(PAIRSTREAM_BITS_PER_BLOCK / phys_unfused, 2) if phys_unfused > 0.0 else None
        ),
        "pcie_reduction_vs_pairstream_chained_x": (
            round(PAIRSTREAM_BITS_PER_BLOCK / phys_chained, 2) if phys_chained > 0.0 else None
        ),
        "pcie_reduction_vs_dense_sub_ef_unfused_x": (
            round(DENSE_SUB_EF_UNFUSED_BITS_PER_BLOCK / phys_unfused, 2) if phys_unfused > 0.0 else None
        ),
        "pcie_reduction_vs_dense_sub_ef_chained_x": (
            round(DENSE_SUB_EF_CHAINED_BITS_PER_BLOCK / phys_chained, 2) if phys_chained > 0.0 else None
        ),
        "gate57_naive_36_over_5_b_per_blk": round(naive_36_over_5, 4),
    }


def _write_json_atomic(path: Path, payload: dict) -> None:
    """Atomically write strict JSON (``allow_nan=False``) so partial checkpoints survive faults."""
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    tmp_path = path.with_name(f".{path.name}.tmp.{os.getpid()}")
    tmp_path.write_text(text, encoding="utf-8")
    os.replace(tmp_path, path)


def _compute_arm_deltas(rec: dict, ref: dict) -> dict[str, float | None]:
    deltas: dict[str, float | None] = {
        "d_top_tm": round(float(rec["top_tm_score"]) - float(ref["top_tm_score"]), 5),
        "d_mean_tm": round(float(rec["mean_tm_score"]) - float(ref["mean_tm_score"]), 5),
        "d_top_lddt": round(float(rec["top_lddt"]) - float(ref["top_lddt"]), 5),
        "d_mean_lddt": round(float(rec["mean_lddt"]) - float(ref["mean_lddt"]), 5),
        "d_top_rank_conf": round(float(rec["top_ranking_score"]) - float(ref["top_ranking_score"]), 5),
    }
    gm_rec = rec.get("geometry") or {}
    gm_ref = ref.get("geometry") or {}
    if "mean_clashes" in gm_rec and "mean_clashes" in gm_ref:
        deltas["d_mean_clashes"] = round(float(gm_rec["mean_clashes"]) - float(gm_ref["mean_clashes"]), 2)
    else:
        deltas["d_mean_clashes"] = None
    return deltas


def _resolve_arm_list(args_arms: str | None, *, include_dense_ref: bool) -> list[str]:
    if args_arms:
        arm_list = [x.strip() for x in args_arms.replace(":", ",").split(",") if x.strip()]
    else:
        arm_list = list(CORE_ARM_NAMES)
    if include_dense_ref and DENSE_REF_ARM_NAME not in arm_list:
        arm_list.append(DENSE_REF_ARM_NAME)
    for aname in arm_list:
        if aname not in GATE59_TRUNK_ARMS:
            raise ValueError(f"unknown Gate 59-B arm {aname!r}; choices: {list(GATE59_TRUNK_ARMS)}")
    return arm_list


def run_dry(args, commit: str) -> int:
    arm_list = _resolve_arm_list(args.arms, include_dense_ref=args.include_dense_ref)
    num_passes = args.num_recycles + 1
    expected_total_calls = num_passes * NUM_TRUNK_BLOCKS * len(PAIR_SUBOP_NAMES)

    schedules: dict[str, dict[str, float | int | None]] = {}
    for aname in arm_list:
        arm = GATE59_TRUNK_ARMS[aname]
        budget = summarize_gate59_trunk_pcie_budget(arm, None, num_passes=num_passes, num_blocks=NUM_TRUNK_BLOCKS)
        if arm.kind != "control":
            got_total = int(budget["sync_calls"] or 0) + int(budget["mxfp8_only_calls"] or 0)
            if got_total != expected_total_calls:
                raise RuntimeError(
                    f"DRY-RUN INVARIANT FAILURE on {aname}: sync+mxfp8_only={got_total} != {expected_total_calls}"
                )
        schedules[aname] = budget

    # Toy-tensor hardware-faithful conservation check: skipped sublayers quantize Z_hi while keeping Z_lo intact.
    g = torch.Generator().manual_seed(5901)
    z = torch.randn((32, 32, 128), generator=g, dtype=torch.bfloat16) * 1.5
    v2 = (torch.arange(32) < 28)[:, None] & (torch.arange(32) < 28)[None, :]
    z_hi0, z_lo0, h0, l0 = apply_sublayer_gating_step(
        z, None, do_sync=True, hi_fmt=DEFAULT_HI_FMT, lo_fmt=DEFAULT_LO_FMT, valid_2d=v2
    )
    assert z_lo0 is not None
    z_perturbed = z_hi0 + torch.randn((32, 32, 128), generator=g, dtype=torch.bfloat16) * 0.25
    z_hi_skip, z_lo_skip, h_skip, l_skip = apply_sublayer_gating_step(
        z_perturbed, z_lo0, do_sync=False, hi_fmt=DEFAULT_HI_FMT, lo_fmt=DEFAULT_LO_FMT, valid_2d=v2
    )
    assert z_lo_skip is z_lo0 and l_skip is None
    _, requant_rel = g58t.quant_sub_no_ef_z(z_hi_skip, hi_fmt=DEFAULT_HI_FMT, valid_2d=v2)
    z_hi_sync, z_lo_sync, h_sync, l_sync = apply_sublayer_gating_step(
        z_hi_skip, z_lo_skip, do_sync=True, hi_fmt=DEFAULT_HI_FMT, lo_fmt=DEFAULT_LO_FMT, valid_2d=v2
    )
    assert z_lo_sync is not None and l_sync is not None

    payload = {
        "gate": "gate59_b_trunk_gating",
        "mode": "dry-run",
        "commit": commit,
        "thread_audit": g58.thread_audit(),
        "num_passes": num_passes,
        "num_blocks": NUM_TRUNK_BLOCKS,
        "expected_total_sublayer_calls": expected_total_calls,
        "arms_requested": arm_list,
        "include_dense_ref": bool(args.include_dense_ref),
        "schedules": schedules,
        "toy_conservation_check": {
            "init_hi_rel_l2": round(h0, 5),
            "init_lo_rel_l2": round(float(l0 or 0.0), 5),
            "skip_hi_rel_l2": round(h_skip, 5),
            "skip_z_hi_requant_rel_l2": round(requant_rel, 6),
            "skip_z_lo_preserved_identical": bool(torch.equal(z_lo_skip, z_lo0)),
            "resync_hi_rel_l2": round(h_sync, 5),
            "resync_lo_rel_l2": round(float(l_sync), 5),
            "resync_finite": bool(torch.isfinite(z_hi_sync).all() and torch.isfinite(z_lo_sync).all()),
        },
    }
    _write_json_atomic(args.out_json, payload)
    print(
        f"[Gate 59-B dry-run] ok arms={len(arm_list)} expected_sublayer_calls={expected_total_calls} -> {args.out_json}",
        flush=True,
    )
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--targets", type=str, default=DEFAULT_TARGETS)
    ap.add_argument("--arms", type=str, default=None)
    ap.add_argument("--include-dense-ref", action="store_true")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gate59_trunk"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        return run_dry(args, commit)
    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    for tid in target_list:
        if tid not in g58.GATE58_AF3_TARGETS:
            raise ValueError(f"unknown target {tid!r}; choices: {sorted(g58.GATE58_AF3_TARGETS)}")
    arm_list = _resolve_arm_list(args.arms, include_dense_ref=args.include_dense_ref)

    torch.set_float32_matmul_precision("high")
    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    monlib = args.monlib if args.monlib.is_dir() else None
    if "L1" in target_list and monlib is None:
        raise RuntimeError(
            f"STOP RULE #3: CCP4 monlib directory missing at {args.monlib}; cannot run L1 without geometry scoring"
        )

    expected_passes = args.num_recycles + 1
    expected_total_calls = expected_passes * NUM_TRUNK_BLOCKS * len(PAIR_SUBOP_NAMES)

    payload: dict[str, object] = {
        "gate": "gate59_b_trunk_gating",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "matmul_precision": torch.get_float32_matmul_precision(),
        "allocator": os.environ.get("PYTORCH_CUDA_ALLOC_CONF"),
        "memory_counters": {
            "primary": "torch.cuda.max_memory_allocated",
            "secondary": "torch.cuda.max_memory_reserved",
        },
        "thread_audit": g58.thread_audit(),
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "include_dense_ref": bool(args.include_dense_ref),
        "targets_requested": target_list,
        "arms_requested": arm_list,
        "gate57a_dense_sub_ef_anchor": GATE57A_DENSE_SUB_EF_ANCHOR,
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 59-B] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops

    for tid in target_list:
        spec = g58.GATE58_AF3_TARGETS[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_v = int(seq_mask.sum().item())

        t_rec: dict[str, object] = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_v,
            "bucket": int(seq_mask.shape[0]),
            "arms": {},
            "deltas_vs_control": {},
            "deltas_vs_dense_ref": {},
        }
        payload["targets"][tid] = t_rec  # type: ignore[index]

        for aname in arm_list:
            arm = GATE59_TRUNK_ARMS[aname]
            trunk_stats: dict[str, object] = {}
            custom_ops = _build_gate59_trunk_ops(base_ops, fast_pol, arm, valid_2d, trunk_stats)
            dummy_g45 = Gate45Arm(name=arm.name, kind="control", fmt="bf16")

            t_arm0 = time.perf_counter()
            try:
                rec = _fold_and_score_arm(
                    model=model,
                    base_ops=custom_ops,
                    fast_pol=fast_pol,
                    batch=batch,
                    valid_2d=valid_2d,
                    bucket=bucket,
                    run_bucket=run_b,
                    draws=draws,
                    features_sha256=raw_payload.get("features_sha256"),
                    arm=dummy_g45,
                    tid=tid,
                    spec=spec,
                    seed=args.seed,
                    num_recycles=args.num_recycles,
                    num_samples=args.num_samples,
                    num_steps=args.num_steps,
                    out_dir=args.out_dir,
                    repo=args.repo,
                    data=args.data,
                    monlib=monlib,
                    monlib_sha=args.monlib_sha256,
                )
            finally:
                model.trunk_ops = base_ops
            total_arm_wall_s = time.perf_counter() - t_arm0
            score_wall_s = round(max(0.0, total_arm_wall_s - float(rec["wall_s"])), 2)

            rec["kind"] = arm.kind
            rec["hi_fmt"] = arm.hi_fmt
            rec["lo_fmt"] = arm.lo_fmt
            rec["r_on"] = arm.r_on
            rec["score_wall_s"] = score_wall_s
            rec["top_sample_index"] = rec.get("top_sample")
            rec.pop("fmt", None)
            rec.pop("quant_passes", None)
            rec["trunk_stats"] = trunk_stats
            rec["analytic_budget"] = summarize_gate59_trunk_pcie_budget(
                arm, trunk_stats, num_passes=expected_passes, num_blocks=NUM_TRUNK_BLOCKS
            )

            # Hardware-faithful sublayer telemetry invariant: sync_calls + mxfp8_only_calls == 2640
            if arm.kind != "control":
                passes_ran = trunk_stats.get("passes", [])
                got_sync = int(trunk_stats.get("sync_calls", 0))
                got_mxfp8 = int(trunk_stats.get("mxfp8_only_calls", 0))
                if (
                    not isinstance(passes_ran, list)
                    or len(passes_ran) != expected_passes
                    or (got_sync + got_mxfp8) != expected_total_calls
                ):
                    raise RuntimeError(
                        f"HOOK FAILURE on {tid} {aname}: expected {expected_passes} passes and "
                        f"{expected_total_calls} sublayer calls (sync+mxfp8_only), got "
                        f"passes={len(passes_ran) if isinstance(passes_ran, list) else -1} "
                        f"sync={got_sync} mxfp8_only={got_mxfp8}"
                    )
                if any(float(p.get("mean_hi_rel_l2", 0.0)) <= 0.0 for p in passes_ran):
                    raise RuntimeError(
                        f"HOOK FAILURE on {tid} {aname}: non-positive mean_hi_rel_l2 on a quantized pass"
                    )

            # Stop Rule #3: CCP4 geometry scoring must stay active on L1
            gm_chk = rec.get("geometry") or {}
            if tid == "L1" and "max_bond_outliers" not in gm_chk:
                raise RuntimeError(
                    f"STOP RULE #3: CCP4 geometry scoring failed on L1 {aname}: {gm_chk.get('skipped_reason')}"
                )

            arms_map: dict[str, dict] = t_rec["arms"]  # type: ignore[assignment]
            arms_map[aname] = rec
            if "control_bf16" in arms_map and aname != "control_bf16":
                t_rec["deltas_vs_control"][aname] = _compute_arm_deltas(rec, arms_map["control_bf16"])  # type: ignore[index]
            if DENSE_REF_ARM_NAME in arms_map and aname != DENSE_REF_ARM_NAME:
                t_rec["deltas_vs_dense_ref"][aname] = _compute_arm_deltas(rec, arms_map[DENSE_REF_ARM_NAME])  # type: ignore[index]
            elif aname == DENSE_REF_ARM_NAME:
                for prev_name, prev_rec in arms_map.items():
                    if prev_name != DENSE_REF_ARM_NAME:
                        t_rec["deltas_vs_dense_ref"][prev_name] = _compute_arm_deltas(prev_rec, rec)  # type: ignore[index]

            g_str = ""
            if isinstance(gm_chk, dict) and "mean_clashes" in gm_chk:
                g_str = (
                    f" clashes={gm_chk['mean_clashes']:.1f} "
                    f"bond={gm_chk['max_bond_outliers']} ang={gm_chk['max_angle_outliers']}"
                )
            bud = rec["analytic_budget"]
            print(
                f"[Gate 59-B {tid} {aname:28s}] fold={rec['wall_s']}s score={score_wall_s}s "
                f"alloc={rec['peak_allocated_gib']:.2f}/{rec['peak_reserved_gib']:.2f}GiB "
                f"topTM={rec['top_tm_score']:.4f} mTM={rec['mean_tm_score']:.4f} "
                f"mLDDT={rec['mean_lddt']:.4f} conf={rec['top_ranking_score']:.4f} "
                f"topIdx={rec['top_sample_index']} sync={bud['sync_calls']}/{bud['total_sublayer_calls']} "
                f"pcie={bud['physical_b_per_blk_unfused']}/{bud['physical_b_per_blk_chained']}b{g_str}",
                flush=True,
            )

            # Stop Rule #4: atomic checkpoint after every completed arm
            _write_json_atomic(args.out_json, payload)

            # Stop Rule #2: positive-failure negative control must drop L1 top_ranking_score >= 0.05
            if tid == "L1" and aname == "neg_mxfp8_all11_no_ef" and "control_bf16" in arms_map:
                drop = float(arms_map["control_bf16"]["top_ranking_score"]) - float(rec["top_ranking_score"])
                if drop < 0.05:
                    raise RuntimeError(
                        f"STOP RULE #2: negative control neg_mxfp8_all11_no_ef on L1 dropped top_ranking_score by "
                        f"only {drop:.4f} (< 0.05) — hardware-faithful Trunk quantization hook did not fire!"
                    )

        del batch, padded_arrays, raw_payload
        torch.cuda.empty_cache()

    print(f"\n=== Gate 59-B DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
