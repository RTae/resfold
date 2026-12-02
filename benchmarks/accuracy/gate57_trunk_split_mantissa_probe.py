"""Gate 57-A: Principled GPU+CPU Split-Mantissa Trunk Probe (Zero Pass-9 Heuristic).

Tests whether a single unified GPU+CPU split-mantissa representation ``Z = Z_hi (GPU) + Z_lo (CPU)``
can run across **ALL 11/11 AlphaFold 3 Trunk passes with ZERO BF16 polish heuristic**, using compact
quantized host residuals (4-bit INT4 or 8-bit INT8, never FP32) and 100% hardware-faithful per-sublayer
re-packing (no hidden full-BF16 Z between sublayers):

  1. ``control_bf16``                 : Exact untouched FastPolicy(BF16) Trunk baseline.
  2. ``z_i4hi_i4lo_sub_restore``      : 4-bit INT4 GPU Z_hi + 4-bit INT4 CPU Z_lo (3.56x VRAM cut, 3.56x less PCIe
                                        than PairStream; band reconstructs Z_hi + Z_lo on every sublayer).
  3. ``z_i4hi_i8lo_sub_restore``      : 4-bit INT4 GPU Z_hi + 8-bit INT8 CPU Z_lo (3.56x VRAM cut, 1.9x less PCIe;
                                        band reconstructs Z_hi + Z_lo on every sublayer, >BF16 precision).
  4. ``z_mxfp8_i4lo_sub_restore``     : 8-bit MXFP8 GPU Z_hi + 4-bit INT4 CPU Z_lo (2x VRAM cut, 3.56x less PCIe;
                                        3 + 4 = 7 mantissa bits matching BF16).
  5. ``z_mxfp8_i4lo_sub_ef``          : 8-bit MXFP8 GPU Z_hi (ops read Z_hi alone, 0 PCIe on read-only passes)
                                        + 4-bit INT4 CPU error-feedback Z_lo on every sublayer write-back.
  6. ``z_mxfp8_i8lo_sub_ef``          : Same as #5 with 8-bit INT8 CPU error-feedback Z_lo.
  7. ``z_mxfp8_i4lo_sub_ef_sparse25`` : Same as #5, syncing 4-bit Z_lo only on top-25% high-residual 16x16 tiles
                                        (16x less PCIe than PairStream).

Zero edits to ``src/``. Paired full-model folds on 7NU0 (N=918) and L1 (N=1,872), seed 1, 11 trunk passes,
5 diffusion samples x 200 steps, US-align TM-score, OpenStructure lDDT, and pinned CCP4 covalent geometry.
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
import math  # noqa: E402
import statistics  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from dataclasses import dataclass  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

_BENCH_RUN_DIR = str(Path(__file__).resolve().parents[1] / "run")
if _BENCH_RUN_DIR not in sys.path:
    sys.path.insert(0, _BENCH_RUN_DIR)

from official_model import load_batch as load_af3_batch  # noqa: E402
from official_model import padded_batch  # noqa: E402

from benchmarks.accuracy import gate51_mx_decdec_diff_probe as g51  # noqa: E402
from benchmarks.accuracy import gate52_split_mantissa_probe as g52  # noqa: E402
from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    Gate45Arm,
    _fold_and_score_arm,
)
from benchmarks.accuracy.gate50_full_blackwell_mx_probe import TARGET_SPECS  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import (  # noqa: E402
    _repo_clean_state,
    quant_mxfp8,
)
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

Z_ROW_CHUNK = 512
SPARSE_TILE_SIZE = 16

HI_BITS_PER_ENTRY: dict[str, float] = {
    "exact": 16.0,
    "mxfp8_e4m3_1x32": 8.25,  # 8b FP8 E4M3 + 8b UE8M0 scale / 32
    "int4_1x32": 4.5,  # 4b INT4 + 16b FP16 scale / 32
}

LO_BITS_PER_ENTRY: dict[str, float] = {
    "none": 0.0,
    "int4_1x32": 4.5,  # 4b INT4 + 16b FP16 scale / 32
    "int8_1x32": 8.5,  # 8b INT8 + 16b FP16 scale / 32
}


@dataclass(frozen=True)
class Gate57Arm:
    name: str
    mode: str  # "control" | "sub_restore" | "sub_ef"
    hi_fmt: str = "exact"  # "exact" | "int4_1x32" | "mxfp8_e4m3_1x32"
    lo_fmt: str = "none"  # "none" | "int4_1x32" | "int8_1x32"
    sparse_frac: float = 1.0  # fraction of valid 16x16 tiles synced on Z_lo (1.0 = dense)
    tile_size: int = SPARSE_TILE_SIZE


GATE57_ARMS: dict[str, Gate57Arm] = {
    "control_bf16": Gate57Arm(name="control_bf16", mode="control"),
    "z_i4hi_i4lo_sub_restore": Gate57Arm(
        name="z_i4hi_i4lo_sub_restore",
        mode="sub_restore",
        hi_fmt="int4_1x32",
        lo_fmt="int4_1x32",
    ),
    "z_i4hi_i8lo_sub_restore": Gate57Arm(
        name="z_i4hi_i8lo_sub_restore",
        mode="sub_restore",
        hi_fmt="int4_1x32",
        lo_fmt="int8_1x32",
    ),
    "z_mxfp8_i4lo_sub_restore": Gate57Arm(
        name="z_mxfp8_i4lo_sub_restore",
        mode="sub_restore",
        hi_fmt="mxfp8_e4m3_1x32",
        lo_fmt="int4_1x32",
    ),
    "z_mxfp8_i4lo_sub_ef": Gate57Arm(
        name="z_mxfp8_i4lo_sub_ef",
        mode="sub_ef",
        hi_fmt="mxfp8_e4m3_1x32",
        lo_fmt="int4_1x32",
    ),
    "z_mxfp8_i8lo_sub_ef": Gate57Arm(
        name="z_mxfp8_i8lo_sub_ef",
        mode="sub_ef",
        hi_fmt="mxfp8_e4m3_1x32",
        lo_fmt="int8_1x32",
    ),
    "z_mxfp8_i4lo_sub_ef_sparse25": Gate57Arm(
        name="z_mxfp8_i4lo_sub_ef_sparse25",
        mode="sub_ef",
        hi_fmt="mxfp8_e4m3_1x32",
        lo_fmt="int4_1x32",
        sparse_frac=0.25,
    ),
}


def _quant_tensor(x: torch.Tensor, fmt: str, valid: torch.Tensor | None) -> torch.Tensor:
    if fmt == "mxfp8_e4m3_1x32":
        return quant_mxfp8(x, group_size=32, valid=valid)
    if fmt == "int4_1x32":
        return g52.quant_int_sym_any(x, 4, group_size=32, valid=valid)
    if fmt == "int8_1x32":
        return g52.quant_int_sym_any(x, 8, group_size=32, valid=valid)
    raise ValueError(f"unsupported quant format {fmt!r}")


def _topk_tile_mask_from_residual(
    z_err: torch.Tensor,
    valid_2d: torch.Tensor,
    *,
    frac: float,
    tile_size: int = SPARSE_TILE_SIZE,
) -> tuple[torch.Tensor, float]:
    """Select top-``frac`` valid ``tile_size x tile_size`` token-pair tiles by L2 residual energy."""
    n = z_err.shape[0]
    v2 = valid_2d.to(device=z_err.device, dtype=torch.bool)
    vt_grid = g51.valid_tile_grid(v2, tile_size)
    n_valid_tiles = int(vt_grid.sum().item())
    if n_valid_tiles == 0 or frac <= 0.0:
        return torch.zeros_like(v2), 0.0
    if frac >= 1.0:
        return v2, 1.0

    # Pairwise squared error per token pair [N, N], zeroed outside valid_2d
    pair_sq = torch.zeros((n, n), device=z_err.device, dtype=torch.float32)
    for r0 in range(0, n, Z_ROW_CHUNK):
        r1 = min(n, r0 + Z_ROW_CHUNK)
        ec = z_err[r0:r1].float()
        pair_sq[r0:r1] = (ec * ec).sum(dim=-1)
    pair_sq = torch.where(v2, pair_sq, torch.zeros_like(pair_sq))

    pad = (-n) % tile_size
    if pad:
        pair_sq = F.pad(pair_sq, (0, pad, 0, pad), value=0.0)
    nt = pair_sq.shape[0] // tile_size
    tile_energy = pair_sq.view(nt, tile_size, nt, tile_size).sum(dim=(1, 3))
    tile_energy = torch.where(vt_grid, tile_energy, torch.full_like(tile_energy, -1.0))

    k = max(1, min(n_valid_tiles, int(round(frac * n_valid_tiles))))
    flat = tile_energy.reshape(-1)
    top_idx = torch.topk(flat, k=k, largest=True, sorted=False).indices
    tmask = torch.zeros_like(flat, dtype=torch.bool)
    tmask[top_idx] = True
    tmask_2d = tmask.view(nt, nt) & vt_grid
    actual_frac = float(tmask_2d.sum().item()) / max(1, n_valid_tiles)
    m2d = g51.expand_tile_mask(tmask_2d, n, v2, tile_size)
    return m2d, actual_frac


def split_mantissa_sub_restore_z(
    z: torch.Tensor,
    *,
    hi_fmt: str,
    lo_fmt: str,
    valid_2d: torch.Tensor,
    row_chunk: int = Z_ROW_CHUNK,
) -> tuple[torch.Tensor, float, float]:
    """Hardware-faithful two-level split ``Z -> Q_hi(Z) [GPU] + Q_lo(Z - Q_hi(Z)) [CPU]`` reconstructed in place.

    Everything below ``Q_hi + Q_lo`` is discarded immediately (no hidden FP32 master copy).
    Returns ``(z_restored, hi_only_rel_l2, combined_rel_l2)``.
    """
    n = z.shape[0]
    v2 = valid_2d.to(device=z.device, dtype=torch.bool)
    z_out = torch.empty_like(z)

    ref_sq = torch.zeros((), device=z.device, dtype=torch.float64)
    hi_err_sq = torch.zeros((), device=z.device, dtype=torch.float64)
    comb_err_sq = torch.zeros((), device=z.device, dtype=torch.float64)

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        xf = z[r0:r1].float()
        q_hi = _quant_tensor(xf, hi_fmt, vc)
        rem = torch.where(vc, xf - q_hi, torch.zeros_like(xf))
        q_lo = _quant_tensor(rem, lo_fmt, vc)
        comb = torch.where(vc, q_hi + q_lo, xf)
        z_out[r0:r1] = comb.to(z.dtype)

        xv = torch.where(vc, xf, torch.zeros_like(xf))
        eh = torch.where(vc, xf - q_hi, torch.zeros_like(xf))
        ec = torch.where(vc, xf - comb, torch.zeros_like(xf))
        ref_sq += (xv * xv).sum(dtype=torch.float64)
        hi_err_sq += (eh * eh).sum(dtype=torch.float64)
        comb_err_sq += (ec * ec).sum(dtype=torch.float64)

    denom = math.sqrt(max(float(ref_sq.item()), 1e-30))
    return z_out, math.sqrt(float(hi_err_sq.item())) / denom, math.sqrt(float(comb_err_sq.item())) / denom


def split_mantissa_sub_ef_z(
    z_hi: torch.Tensor,
    z_lo: torch.Tensor | None,
    *,
    hi_fmt: str,
    lo_fmt: str,
    valid_2d: torch.Tensor,
    sparse_frac: float = 1.0,
    tile_size: int = SPARSE_TILE_SIZE,
    row_chunk: int = Z_ROW_CHUNK,
) -> tuple[torch.Tensor, torch.Tensor, float, float, float]:
    """Hardware-faithful GPU ``Z_hi`` + compact quantized CPU error-feedback ``Z_lo`` (dense or sparse tiles).

    ``z_lo`` is stored in quantized ``lo_fmt`` (BF16 container holding exact quantized ``INT4``/``INT8`` values,
    never unquantized FP32). When ``sparse_frac < 1.0``, only top-``sparse_frac`` valid ``tile_size x tile_size``
    tiles ranked by residual energy exchange ``z_lo`` with CPU; inactive tiles re-quantize ``z_hi`` directly and
    leave their CPU ``z_lo`` untouched (zero PCIe traffic).
    Returns ``(z_hi_new, z_lo_new, hi_rel_l2, lo_quant_rel_l2, active_tile_frac)``.
    """
    n = z_hi.shape[0]
    v2 = valid_2d.to(device=z_hi.device, dtype=torch.bool)
    z_next = torch.empty_like(z_hi)
    z_lo_next = torch.empty_like(z_hi)

    active_2d: torch.Tensor | None = None
    active_frac = 1.0
    if sparse_frac < 1.0 and z_lo is not None:
        # Score tiles by current stored CPU residual energy (known on CPU before any PCIe transfer!).
        active_2d, active_frac = _topk_tile_mask_from_residual(z_lo, v2, frac=sparse_frac, tile_size=tile_size)

    master_sq = torch.zeros((), device=z_hi.device, dtype=torch.float64)
    hi_err_sq = torch.zeros((), device=z_hi.device, dtype=torch.float64)
    lo_err_sq = torch.zeros((), device=z_hi.device, dtype=torch.float64)

    for r0 in range(0, n, row_chunk):
        r1 = min(n, r0 + row_chunk)
        vc = v2[r0:r1, :, None]
        hi_c = z_hi[r0:r1].float()
        if z_lo is None:
            master_c = hi_c
            sync_c = vc
        elif active_2d is None:
            master_c = hi_c + z_lo[r0:r1].float()
            sync_c = vc
        else:
            sync_c = (active_2d[r0:r1, :, None]) & vc
            master_c = torch.where(sync_c, hi_c + z_lo[r0:r1].float(), hi_c)

        q_hi = _quant_tensor(master_c, hi_fmt, vc)
        z_next[r0:r1] = q_hi.to(z_hi.dtype)

        rem_c = torch.where(vc, master_c - q_hi, torch.zeros_like(master_c))
        q_lo_c = _quant_tensor(rem_c, lo_fmt, vc)
        if z_lo is not None and active_2d is not None:
            z_lo_next[r0:r1] = torch.where(sync_c, q_lo_c.to(z_hi.dtype), z_lo[r0:r1])
        else:
            z_lo_next[r0:r1] = q_lo_c.to(z_hi.dtype)

        mv = torch.where(vc, master_c, torch.zeros_like(master_c))
        el = torch.where(vc, rem_c - q_lo_c, torch.zeros_like(rem_c))
        master_sq += (mv * mv).sum(dtype=torch.float64)
        hi_err_sq += (rem_c * rem_c).sum(dtype=torch.float64)
        lo_err_sq += (el * el).sum(dtype=torch.float64)

    denom = math.sqrt(max(float(master_sq.item()), 1e-30))
    return (
        z_next,
        z_lo_next,
        math.sqrt(float(hi_err_sq.item())) / denom,
        math.sqrt(float(lo_err_sq.item())) / denom,
        active_frac,
    )


def _build_gate57_trunk_ops(
    base_ops,
    fast_pol: FastPolicy,
    arm: Gate57Arm,
    valid_2d: torch.Tensor,
    trunk_stats: dict,
):
    if arm.mode == "control":
        return base_ops

    pass_counter = {"idx": 0}
    pass_logs: list[dict] = []
    trunk_stats["passes"] = pass_logs

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1

        blocks = [
            pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
            for layer_idx in _layers(p_params, scope, num_layers)
        ]
        pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
        single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)

        hi_rels: list[float] = []
        comb_rels: list[float] = []
        active_fracs: list[float] = []

        if arm.mode == "sub_restore":
            z_cur, h_rel, c_rel = split_mantissa_sub_restore_z(
                pair_w, hi_fmt=arm.hi_fmt, lo_fmt=arm.lo_fmt, valid_2d=valid_2d,
            )
            del pair_w
            hi_rels.append(h_rel)
            comb_rels.append(c_rel)
            active_fracs.append(1.0)
            z_lo: torch.Tensor | None = None
        else:
            z_cur, z_lo, h_rel, c_rel, a_frac = split_mantissa_sub_ef_z(
                pair_w,
                None,
                hi_fmt=arm.hi_fmt,
                lo_fmt=arm.lo_fmt,
                valid_2d=valid_2d,
                sparse_frac=1.0,
                tile_size=arm.tile_size,
            )
            del pair_w
            hi_rels.append(h_rel)
            comb_rels.append(c_rel)
            active_fracs.append(a_frac)

        for w_blk in blocks:
            pw = w_blk.pair
            sub_ops = (
                lambda z, _pw=pw: gpu.triangle_multiplication(
                    _pw.triangle_multiplication_outgoing,
                    z,
                    pair_mask,
                    outgoing=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.triangle_multiplication(
                    _pw.triangle_multiplication_incoming,
                    z,
                    pair_mask,
                    outgoing=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.triangle_attention(
                    _pw.triangle_attention_starting,
                    z,
                    pair_mask,
                    transpose=False,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.triangle_attention(
                    _pw.triangle_attention_ending,
                    z,
                    pair_mask,
                    transpose=True,
                    policy=fast_pol,
                    conventions=AF3_TRUNK_CONVENTIONS,
                ),
                lambda z, _pw=pw: gpu.transition(_pw.pair_transition, z, fast_pol, AF3_TRUNK_CONVENTIONS),
            )
            for fn in sub_ops:
                fn(z_cur)
                if arm.mode == "sub_restore":
                    z_cur, h_rel, c_rel = split_mantissa_sub_restore_z(
                        z_cur, hi_fmt=arm.hi_fmt, lo_fmt=arm.lo_fmt, valid_2d=valid_2d,
                    )
                    hi_rels.append(h_rel)
                    comb_rels.append(c_rel)
                    active_fracs.append(1.0)
                else:
                    z_cur, z_lo, h_rel, c_rel, a_frac = split_mantissa_sub_ef_z(
                        z_cur,
                        z_lo,
                        hi_fmt=arm.hi_fmt,
                        lo_fmt=arm.lo_fmt,
                        valid_2d=valid_2d,
                        sparse_frac=arm.sparse_frac,
                        tile_size=arm.tile_size,
                    )
                    hi_rels.append(h_rel)
                    comb_rels.append(c_rel)
                    active_fracs.append(a_frac)

            pair_logits = gpu._single_pair_logits(w_blk, z_cur, fast_pol, AF3_TRUNK_CONVENTIONS)
            single_w = gpu.single_attention(
                w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
            )
            del pair_logits
            single_w = gpu.transition(
                w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS, update_mask=s_mask
            )

        if arm.mode == "sub_ef" and z_lo is not None:
            pair_out = (z_cur.float() + z_lo.float()).to(z_cur.dtype)
            del z_cur, z_lo
        else:
            pair_out = z_cur
            del z_lo

        pass_logs.append(
            {
                "pass": pidx,
                "mode": arm.mode,
                "hi_fmt": arm.hi_fmt,
                "lo_fmt": arm.lo_fmt,
                "n_syncs": len(hi_rels),
                "mean_hi_rel_l2": round(statistics.mean(hi_rels), 5),
                "mean_comb_rel_l2": round(statistics.mean(comb_rels), 5),
                "mean_active_tile_frac": round(statistics.mean(active_fracs), 5),
            }
        )
        return pair_out, single_w

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


def estimate_pcie_bits_per_block(arm: Gate57Arm) -> dict[str, float]:
    """Analytic GPU VRAM bits/entry and per-block PCIe bits/entry vs StreamFold PairStream (chained=True = 144 b)."""
    pairstream_bits = 144.0  # 5 H2D + 4 D2H of 16-bit BF16 Z per Pairformer block (src/stacks/host.py:L20)
    hi_b = HI_BITS_PER_ENTRY[arm.hi_fmt]
    lo_b = LO_BITS_PER_ENTRY[arm.lo_fmt]
    if arm.mode == "control":
        return {"gpu_bits": 16.0, "pcie_bits_per_block": pairstream_bits, "pcie_reduction_vs_pairstream_x": 1.0}
    if arm.mode == "sub_restore":
        # Chained=True has 1 read-only pass (H2D) + 4 update passes (H2D + D2H) = 9 sweeps of compact Z_lo
        pcie_b = 9.0 * lo_b * arm.sparse_frac
    else:
        # sub_ef: read-only passes use GPU Z_hi directly (0 PCIe); 4 chained update passes do H2D + D2H of Z_lo
        pcie_b = 8.0 * lo_b * arm.sparse_frac
    return {
        "gpu_bits": hi_b,
        "gpu_vram_compression_x": round(16.0 / hi_b, 2),
        "pcie_bits_per_block": round(pcie_b, 2),
        "pcie_reduction_vs_pairstream_x": round(pairstream_bits / max(pcie_b, 1e-9), 2),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("run", "dry-run"), default="run")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument("--monlib", type=Path, default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"))
    ap.add_argument("--monlib-sha256", default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c")
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--targets", type=str, default="7NU0,L1")
    ap.add_argument("--arms", type=str, default=":".join(GATE57_ARMS.keys()))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, default=Path("/tmp/gate57"))
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.replace(":", ",").split(",") if x.strip()]
    for t in target_list:
        if t not in TARGET_SPECS:
            raise ValueError(f"unknown target {t!r}; choices: {sorted(TARGET_SPECS)}")
    for a in arm_list:
        if a not in GATE57_ARMS:
            raise ValueError(f"unknown arm {a!r}; choices: {sorted(GATE57_ARMS)}")

    if args.mode == "dry-run":
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        g = torch.Generator().manual_seed(5700)
        z = torch.randn((64, 64, 128), generator=g, dtype=torch.bfloat16) * 2.0
        v2 = (torch.arange(64) < 56)[:, None] & (torch.arange(64) < 56)[None, :]
        dry = {}
        for name in arm_list:
            arm = GATE57_ARMS[name]
            if arm.mode == "control":
                dry[name] = {"analytic": estimate_pcie_bits_per_block(arm)}
            elif arm.mode == "sub_restore":
                _, h_rel, c_rel = split_mantissa_sub_restore_z(z, hi_fmt=arm.hi_fmt, lo_fmt=arm.lo_fmt, valid_2d=v2)
                dry[name] = {
                    "hi_rel_l2": round(h_rel, 5),
                    "comb_rel_l2": round(c_rel, 5),
                    "analytic": estimate_pcie_bits_per_block(arm),
                }
            else:
                zh, zl, h_rel, l_rel, _ = split_mantissa_sub_ef_z(
                    z, None, hi_fmt=arm.hi_fmt, lo_fmt=arm.lo_fmt, valid_2d=v2, sparse_frac=1.0,
                )
                _, _, _, l2_rel, af = split_mantissa_sub_ef_z(
                    zh, zl, hi_fmt=arm.hi_fmt, lo_fmt=arm.lo_fmt, valid_2d=v2, sparse_frac=arm.sparse_frac,
                )
                dry[name] = {
                    "hi_rel_l2": round(h_rel, 5),
                    "lo_quant_rel_l2": round(l2_rel, 5),
                    "active_tile_frac": round(af, 5),
                    "analytic": estimate_pcie_bits_per_block(arm),
                }
        payload = {"gate": "gate57_trunk_split_mantissa", "mode": "dry-run", "commit": commit, "dry": dry}
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 57 dry-run] ok arms={len(arm_list)} dry={dry}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "gate": "gate57_trunk_split_mantissa",
        "level": "Level-3 (all 11/11 Trunk passes GPU+CPU split-mantissa, compact 4b/8b Z_lo, zero BF16 polish heuristic)",
        "mode": "run",
        "commit": commit,
        "unclean": dirty,
        "slurm_job_id": os.environ.get("SLURM_JOB_ID"),
        "sf_card_bus": os.environ.get("SF_CARD_BUS"),
        "gpu_name": torch.cuda.get_device_name(device),
        "torch": torch.__version__,
        "seed": args.seed,
        "num_recycles": args.num_recycles,
        "num_samples": args.num_samples,
        "num_steps": args.num_steps,
        "targets_requested": target_list,
        "arms_requested": arm_list,
        "targets": {},
    }

    t_load = time.perf_counter()
    params = load_official_params(args.weights).to(device=device)
    print(f"[Gate 57] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
    fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
    model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
    base_ops = model.trunk_ops
    monlib = args.monlib if args.monlib.is_dir() else None

    for tid in target_list:
        spec = TARGET_SPECS[tid]
        batch_path = args.data / spec["bundle"] / spec["batch_tpl"].format(seed=args.seed)
        raw_payload = load_af3_batch(batch_path)
        padded_arrays, bucket, run_b, draws = padded_batch(raw_payload["batch"])
        batch = batch_from_arrays(padded_arrays, device=device)
        seq_mask = batch["seq_mask"].to(torch.bool)
        valid_2d = seq_mask[:, None] & seq_mask[None, :]
        n_valid = int(seq_mask.sum().item())

        t_rec: dict = {
            "target": tid,
            "batch": str(batch_path),
            "valid_tokens": n_valid,
            "bucket": int(seq_mask.shape[0]),
            "arms": {},
            "deltas_vs_control": {},
        }
        payload["targets"][tid] = t_rec

        for aname in arm_list:
            arm = GATE57_ARMS[aname]
            trunk_stats: dict = {}
            custom_ops = _build_gate57_trunk_ops(base_ops, fast_pol, arm, valid_2d, trunk_stats)
            dummy_g45 = Gate45Arm(name=arm.name, kind="control", fmt="bf16")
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
            model.trunk_ops = base_ops
            rec["trunk_split_stats"] = trunk_stats
            rec["analytic_budget"] = estimate_pcie_bits_per_block(arm)
            t_rec["arms"][aname] = rec

            if "control_bf16" in t_rec["arms"] and aname != "control_bf16":
                ctrl = t_rec["arms"]["control_bf16"]
                t_rec["deltas_vs_control"][aname] = {
                    "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                    "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                    "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                    "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                    "d_top_rank_conf": round(rec["top_ranking_score"] - ctrl["top_ranking_score"], 5),
                }

            g_str = ""
            if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
                gm = rec["geometry"]
                g_str = f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
            print(
                f"[Gate 57 {tid} {aname:28s}] wall={rec['wall_s']}s topTM={rec['top_tm_score']:.4f} "
                f"mTM={rec['mean_tm_score']:.4f} mLDDT={rec['mean_lddt']:.4f} conf={rec['top_ranking_score']:.4f}{g_str}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del batch, padded_arrays, raw_payload
        torch.cuda.empty_cache()

    print(f"\n=== Gate 57 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
