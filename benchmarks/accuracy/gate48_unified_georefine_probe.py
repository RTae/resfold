"""Gate 48: GeoRefine Unified Whole-Pipeline Proof-of-Concept (Trunk + Diffusion Contraction over Shared SymTile Field).

Tests the two unifying links (plus real Blackwell SM120 GPU kernel timing) that fuse Trunk + Diffusion into ONE
whole-pipeline abstraction (zero src/ edits):

  Part 48-A (Real Blackwell SM120 GPU Kernels):
    1. Real Triton SymTile-guided block-sparse TriAttn (keep 50% and 35% of 64x64 key tiles via active_k_tiles
       built from SymTile tile-max + |q-k|<=1 local band) vs StreamFold production BF16 _flash_fwd_rows (N=2048/4096/6144).
    2. Real batched 5-sample fused NVFP4 (1-pass Triton E2M1 + SWIZZLE_32_4_4 + F.scaled_mm) on AF3 Diffusion
       TokenTransformer shapes (M = 5*N = 10,240 / 20,480, K = 768 / 1536).

  Part 48-B (Level-3 Full AF3 Folds on 7NU0 N=918 & L1 N=1,872, 11 passes, 5x200 steps, USalign + pinned CCP4 monlib):
    - control_bf16                : Exact untouched FastPolicy() control.
    - u1_diff_nvfp4_full          : Clean BF16 Trunk + W4A4 NVFP4 TokenTransformer on ALL 200/200 Diffusion steps + SymTile L.
    - u1_diff_nvfp4_pol40         : Clean BF16 Trunk + W4A4 NVFP4 on 160 stochastic steps (sigma > 1.0 A) + 40 BF16 polish + SymTile L.
    - u2_trunk_symtile_prune50    : Trunk p0 BF16 -> p1..p8 (NVFP4 TriMul + SymTile Z/B + 50% real-tile TriAttn skip) -> p9..p10 BF16 polish (BF16 Z) + SymTile L.
    - u2_trunk_symtile_prune65    : Same as prune50, skipping 65% of real non-padding TriAttn key tiles during p1..p8.
    - georefine_full_pipeline     : Unified Trunk (prune50 + NVFP4 TriMul + SymTile Z/B) + Diffusion (80% NVFP4 pol40 + SymTile L).
    - georefine_full_plus_diffprune50 : Unified Trunk + Diffusion (80% NVFP4 + 50% SymTile-pruned DiffAttn for sigma > 1.0 A + SymTile L).
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import dataclasses  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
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

from benchmarks.accuracy.gate45_level3_folds import (  # noqa: E402
    TARGET_SPECS,
    Gate45Arm,
    _fold_and_score_arm,
    quant_axis_f32,
    quant_last_dim_f32,
    quant_symmetry_split_2d,
    quantized_triangle_multiplication,
)
from benchmarks.accuracy.gate46_poc_probe import SymTileTensor, pack_symtile  # noqa: E402
from benchmarks.accuracy.pair_outlier_precision_probe import _repo_clean_state  # noqa: E402
from benchmarks.kernels.gate47_pairstate_real_gpu_poc import (  # noqa: E402
    _build_triton_kernels as _build_g47_kernels,
)
from benchmarks.kernels.gate47_pairstate_real_gpu_poc import (  # noqa: E402
    _paired_time_kernels,
)
from src.kernels.flash_attention import flash_attention  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.models.af3 import OfficialAF3Config, PrecisionPolicy, load_official_params  # noqa: E402
from src.models.af3 import blocks as af3_blocks  # noqa: E402
from src.models.af3 import diffusion as af3_diffusion  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, pairformer_block  # noqa: E402
from src.models.af3.features import batch_from_arrays  # noqa: E402
from src.models.af3.model import Model  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE, _layers  # noqa: E402
from src.models.af3.weights import ParamScope  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

MIB = 2**20
LOG2_E_VAL = 1.4426950408889634
PRUNE_MASK_LOGIT = -8192.0  # Exact BF16/FP16/FP32 power-of-2 drop value -> exp2(-11819) == 0.0 without NaN


# ------------------------------------------------------------------ SymTile 64x64 Coarse Tile Pruning (Zero Padding Cheating!)


def build_symtile_tile_mask(
    bias: torch.Tensor,
    n_valid: int,
    keep_frac: float,
    tile_size: int = 64,
    local_radius_tiles: int = 1,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Select exact top-K 64x64 key tiles per (head, q_tile) from SymTile bias max, strictly over valid tokens.

    Guarantees:
      1. Padding key tokens (k >= n_valid) are masked to -inf before tile-max, so padding tiles never win top-K.
      2. Local diagonal band |q_tile - k_tile| <= local_radius_tiles is ALWAYS retained (peptide backbone/local contacts).
      3. Every valid query tile keeps exact ``k_keep = min(nt_valid, max(2*r+1, round(nt_valid * keep_frac)))`` tiles.
    Returns ``(active_k_tiles [H, NT, k_keep] int32, keep_tile_mask [H, NT, NT] bool)``.
    """
    if bias.ndim != 3:
        raise ValueError(f"bias must be [H, N, N], got {tuple(bias.shape)}")
    h, n, n2 = bias.shape
    if n != n2 or n % tile_size != 0:
        raise ValueError(f"bias spatial dims {(n, n2)} must be square multiples of tile_size={tile_size}")
    nt = n // tile_size
    nt_valid = max(1, min(nt, math.ceil(n_valid / tile_size)))
    k_keep = min(nt_valid, max(2 * local_radius_tiles + 1, int(round(nt_valid * keep_frac))))

    # Mask out padded key columns so padding tiles never take slots from real tokens
    b_f = bias.float()
    if n_valid < n:
        k_valid = torch.arange(n, device=bias.device) < n_valid
        b_f = b_f.masked_fill(~k_valid[None, None, :], -1e9)
    tile_max = b_f.view(h, nt, tile_size, nt, tile_size).amax(dim=(2, 4))  # [H, NT, NT]
    if nt_valid < nt:
        tile_max[:, :, nt_valid:] = -1e9

    # Pin local diagonal band |ti - tj| <= local_radius_tiles (within valid key tiles)
    qi = torch.arange(nt, device=bias.device)[:, None]
    kj = torch.arange(nt, device=bias.device)[None, :]
    local_band = ((qi - kj).abs() <= local_radius_tiles) & (kj < nt_valid)
    scores = tile_max.masked_fill(local_band[None, :, :], 1e9)

    active_k = torch.topk(scores, k=k_keep, dim=-1, largest=True, sorted=False).indices
    active_k, _ = torch.sort(active_k, dim=-1)  # ascending tile order for clean cache streaming
    keep_mask = torch.zeros((h, nt, nt), device=bias.device, dtype=torch.bool)
    keep_mask.scatter_(-1, active_k, True)
    return active_k.to(torch.int32).contiguous(), keep_mask


def apply_tile_mask_to_bias(bias: torch.Tensor, keep_tile_mask: torch.Tensor, tile_size: int = 64) -> torch.Tensor:
    """Apply [H, NT, NT] boolean tile mask to [H, N, N] bias (exact mathematical mirror of loop-skipping kernel)."""
    h, n, _ = bias.shape
    nt = n // tile_size
    expanded = (
        keep_tile_mask[:, :, None, :, None]
        .expand(h, nt, tile_size, nt, tile_size)
        .reshape(h, n, n)
    )
    return torch.where(expanded, bias, torch.full_like(bias, PRUNE_MASK_LOGIT))


# ------------------------------------------------------------------ Part 48-A: Real Triton Pruned TriAttn & Batched Diff NVFP4


def _build_pruned_triattn_kernel():
    import triton
    import triton.language as tl

    LOG2_E = tl.constexpr(LOG2_E_VAL)

    @triton.jit
    def _program_rows_grouped(H, B, G, TQ, BLOCK_Q: tl.constexpr, R: tl.constexpr):
        pid = tl.program_id(0)
        nq = tl.cdiv(TQ, BLOCK_Q)
        n_rb = tl.cdiv(B, R)
        per_head = n_rb * nq
        h = pid // per_head
        rem = pid - h * per_head
        per_group = G * nq
        gi = rem // per_group
        g0 = gi * G
        gs = tl.minimum(n_rb - g0, G)
        rem = rem - gi * per_group
        pid_q = rem // gs
        block = (g0 + rem % gs).to(tl.int64)
        h = h.to(tl.int64)
        b0 = block * R
        count = tl.minimum(B - b0, R)
        return pid_q, b0, count, h

    @triton.jit
    def _bf16_rows_step(
        q, m_i, l_i, acc, bias_log2, K, V, b, h, offs_k, offs_d,
        skb, skh, skt, skd, svb, svh, svt, svd, qk_s,
    ):
        k = tl.load(K + b * skb + h * skh + offs_k[:, None] * skt + offs_d[None, :] * skd)
        s = tl.dot(q, tl.trans(k)) * qk_s + bias_log2
        m_new = tl.maximum(m_i, tl.max(s, 1))
        p = tl.exp2(s - m_new[:, None])
        alpha = tl.exp2(m_i - m_new)
        l_i = l_i * alpha + tl.sum(p, 1)
        v = tl.load(V + b * svb + h * svh + offs_k[:, None] * svt + offs_d[None, :] * svd)
        acc = acc * alpha[:, None] + tl.dot(p.to(v.dtype), v)
        return m_new, l_i, acc

    @triton.jit(do_not_specialize=["B", "G", "K_KEEP"])
    def _symtile_pruned_bf16_flash_rows3(
        Q, K, V, BIAS_L2, ACTIVE_K, OUT,
        sqb, sqh, sqt, sqd,
        skb, skh, skt, skd,
        svb, svh, svt, svd,
        sbh, sbq, sbk,
        akh, akq, aki,
        sob, soh, sot, sod,
        H, N, K_KEEP, scale, B, G,
        D: tl.constexpr,
    ):
        """Real Triton SymTile-guided block-sparse TriAttn (R=3, G=8): loops ONLY over K_KEEP active 64x64 tiles!"""
        pid_q, b0, count, h = _program_rows_grouped(H, B, G, N, 64, 3)
        offs_q = pid_q * 64 + tl.arange(0, 64)
        offs_d = tl.arange(0, D)
        b1 = b0 + tl.minimum(count - 1, 1)
        b2 = b0 + tl.minimum(count - 1, 2)

        q0 = tl.load(Q + b0 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        q1 = tl.load(Q + b1 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        q2 = tl.load(Q + b2 * sqb + h * sqh + offs_q[:, None] * sqt + offs_d[None, :] * sqd)
        m0 = tl.full([64], float("-inf"), tl.float32)
        l0 = tl.zeros([64], tl.float32)
        acc0 = tl.zeros([64, D], tl.float32)
        m1 = tl.full([64], float("-inf"), tl.float32)
        l1 = tl.zeros([64], tl.float32)
        acc1 = tl.zeros([64, D], tl.float32)
        m2 = tl.full([64], float("-inf"), tl.float32)
        l2 = tl.zeros([64], tl.float32)
        acc2 = tl.zeros([64, D], tl.float32)
        qk_s = scale * LOG2_E

        ak_base = ACTIVE_K + h * akh + pid_q * akq
        for idx in range(0, K_KEEP):
            pid_k = tl.load(ak_base + idx * aki).to(tl.int64)
            offs_k = pid_k * 64 + tl.arange(0, 64)
            bias_log2 = tl.load(BIAS_L2 + h * sbh + offs_q[:, None] * sbq + offs_k[None, :] * sbk).to(tl.float32)
            m0, l0, acc0 = _bf16_rows_step(q0, m0, l0, acc0, bias_log2, K, V, b0, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qk_s)
            m1, l1, acc1 = _bf16_rows_step(q1, m1, l1, acc1, bias_log2, K, V, b1, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qk_s)
            m2, l2, acc2 = _bf16_rows_step(q2, m2, l2, acc2, bias_log2, K, V, b2, h, offs_k, offs_d, skb, skh, skt, skd, svb, svh, svt, svd, qk_s)

        tl.store(OUT + b0 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc0 / l0[:, None]).to(tl.bfloat16))
        if count > 1:
            tl.store(OUT + b1 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc1 / l1[:, None]).to(tl.bfloat16))
        if count > 2:
            tl.store(OUT + b2 * sob + h * soh + offs_q[:, None] * sot + offs_d[None, :] * sod, (acc2 / l2[:, None]).to(tl.bfloat16))

    return _symtile_pruned_bf16_flash_rows3


def run_part48a_real_gpu_kernels(device: torch.device) -> dict:
    """Part 48-A: Real Triton SymTile-pruned TriAttn (keep 50%/35%) + Batched 5-sample NVFP4 Diffusion GEMMs."""
    g47_k = _build_g47_kernels()
    pruned_kern = _build_pruned_triattn_kernel()

    triattn_res = {}
    band, h, d = 128, 4, 32
    scale = d**-0.5
    for n in (2048, 4096, 6144):
        nt = n // 64
        g = torch.Generator(device=device).manual_seed(480 + n)
        q = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        k = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        v = (torch.randn((band, h, n, d), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        raw_b = torch.randn((h, n, n), generator=g, device=device, dtype=torch.float32)
        bias_bf16 = (0.5 * (raw_b + raw_b.transpose(-1, -2)) + 0.06 * 0.5 * (raw_b - raw_b.transpose(-1, -2))).to(torch.bfloat16).contiguous()
        del raw_b
        st_b: SymTileTensor = pack_symtile(bias_bf16, tile_size=64, group_size=32, channels_last=False)
        s_q, a_pk = st_b.s_q, st_b.a_packed
        s_sc_l2 = (st_b.s_scale.float() * LOG2_E_VAL).to(torch.float16).contiguous()
        a_sc_l2 = (st_b.a_scale.float() * LOG2_E_VAL).to(torch.float16).contiguous()
        bias_l2 = torch.empty_like(bias_bf16)

        def run_unpack_l2(s_q=s_q, s_sc_l2=s_sc_l2, a_pk=a_pk, a_sc_l2=a_sc_l2, bias_l2=bias_l2, nt=nt):
            g47_k["unpack_symtile_grid"][(nt * nt, h)](
                s_q, s_sc_l2, a_pk, a_sc_l2, bias_l2, nt,
                *s_q.stride(), *s_sc_l2.stride(), *a_pk.stride(), *a_sc_l2.stride(),
                *bias_l2.stride(), num_warps=4,
            )

        run_unpack_l2()
        torch.cuda.synchronize()
        ak50, km50 = build_symtile_tile_mask(bias_l2, n, keep_frac=0.50, tile_size=64)
        ak35, km35 = build_symtile_tile_mask(bias_l2, n, keep_frac=0.35, tile_size=64)

        out_base = torch.empty_like(q)
        out_p50 = torch.empty_like(q)
        out_p35 = torch.empty_like(q)
        out_ref50 = torch.empty_like(q)
        grid_r3 = (((band + 2) // 3) * h * nt,)

        def run_baseline(q=q, k=k, v=v, bias_bf16=bias_bf16, out_base=out_base, n=n):
            flash_attention(
                q, k, v, bias=bias_bf16[None].expand(band, h, n, n),
                key_mask=None, mask_mode="where", backend="triton", out=out_base,
                batch_group=8, rows=3,
            )

        def run_prune50(q=q, k=k, v=v, bias_l2=bias_l2, ak50=ak50, out_p50=out_p50, grid_r3=grid_r3, n=n):
            pruned_kern[grid_r3](
                q, k, v, bias_l2, ak50, out_p50,
                *q.stride(), *k.stride(), *v.stride(), *bias_l2.stride(), *ak50.stride(), *out_p50.stride(),
                h, n, int(ak50.shape[-1]), scale, band, 8, D=d, num_warps=4, num_stages=2,
            )

        def run_prune35(q=q, k=k, v=v, bias_l2=bias_l2, ak35=ak35, out_p35=out_p35, grid_r3=grid_r3, n=n):
            pruned_kern[grid_r3](
                q, k, v, bias_l2, ak35, out_p35,
                *q.stride(), *k.stride(), *v.stride(), *bias_l2.stride(), *ak35.stride(), *out_p35.stride(),
                h, n, int(ak35.shape[-1]), scale, band, 8, D=d, num_warps=4, num_stages=2,
            )

        def run_build_index50(bias_l2=bias_l2, n=n):
            build_symtile_tile_mask(bias_l2, n, keep_frac=0.50, tile_size=64)

        # Verify Level-1 transform equivalence: loop-skipping Triton kernel == masked-bias flash_attention!
        b_masked50 = apply_tile_mask_to_bias((bias_l2.float() / LOG2_E_VAL).to(torch.bfloat16), km50, tile_size=64)
        flash_attention(
            q, k, v, bias=b_masked50[None].expand(band, h, n, n),
            key_mask=None, mask_mode="where", backend="triton", out=out_ref50,
            batch_group=8, rows=3,
        )
        run_prune50()
        run_prune35()
        torch.cuda.synchronize()
        equiv_err = float((out_p50[:4].float() - out_ref50[:4].float()).norm().item() / out_ref50[:4].float().norm().clamp_min(1e-12).item())

        timings = _paired_time_kernels(
            {
                "baseline_bf16_rows3": run_baseline,
                "symtile_prune50_rows3": run_prune50,
                "symtile_prune35_rows3": run_prune35,
                "symtile_unpack_once": run_unpack_l2,
                "symtile_index_build": run_build_index50,
            },
            warm_iters=3,
            rounds=8,
        )
        n_bands = n // band
        base_full = timings["baseline_bf16_rows3"]["median_ms"] * n_bands
        prep_ms = timings["symtile_unpack_once"]["median_ms"] + timings["symtile_index_build"]["median_ms"]
        p50_full = timings["symtile_prune50_rows3"]["median_ms"] * n_bands + prep_ms
        p35_full = timings["symtile_prune35_rows3"]["median_ms"] * n_bands + prep_ms
        triattn_res[f"N{n}"] = {
            "nt": nt,
            "k_keep_50": int(ak50.shape[-1]),
            "k_keep_35": int(ak35.shape[-1]),
            "transform_equiv_rel_err_50": round(equiv_err, 6),
            "timings": timings,
            "full_op_amortized": {
                "baseline_full_ms": round(base_full, 2),
                "prep_unpack_plus_index_ms": round(prep_ms, 4),
                "prune50_full_ms": round(p50_full, 2),
                "prune50_full_speedup": round(base_full / max(p50_full, 1e-9), 3),
                "prune35_full_ms": round(p35_full, 2),
                "prune35_full_speedup": round(base_full / max(p35_full, 1e-9), 3),
            },
        }
        print(
            f"[48-A Pruned TriAttn N={n}] equiv_err={equiv_err:.6f} | "
            f"base={timings['baseline_bf16_rows3']['median_ms']:.2f}ms | "
            f"prune50({ak50.shape[-1]}/{nt})={timings['symtile_prune50_rows3']['median_ms']:.2f}ms "
            f"(full {triattn_res[f'N{n}']['full_op_amortized']['prune50_full_speedup']}x) | "
            f"prune35({ak35.shape[-1]}/{nt})={timings['symtile_prune35_rows3']['median_ms']:.2f}ms "
            f"(full {triattn_res[f'N{n}']['full_op_amortized']['prune35_full_speedup']}x) | prep={prep_ms:.3f}ms",
            flush=True,
        )
        del q, k, v, bias_bf16, st_b, bias_l2, b_masked50, out_base, out_p50, out_p35, out_ref50
        torch.cuda.empty_cache()

    # Batched 5-sample Diffusion TokenTransformer GEMMs (M = 5 * N, real Blackwell NVFP4!)
    recipe_nv4 = F.ScalingType.BlockWise1x16
    swz = F.SwizzleType.SWIZZLE_32_4_4
    diff_gemms = {}
    shapes = (
        ("diff_5s_qkv_n2048", 5 * 2048, 2304, 768),
        ("diff_5s_ffn_up_n2048", 5 * 2048, 1536, 768),
        ("diff_5s_ffn_dn_n2048", 5 * 2048, 768, 1536),
        ("diff_5s_qkv_n4096", 5 * 4096, 2304, 768),
        ("diff_5s_ffn_up_n4096", 5 * 4096, 1536, 768),
        ("diff_5s_ffn_dn_n4096", 5 * 4096, 768, 1536),
        ("diff_5s_out_n4096", 5 * 4096, 768, 768),
    )
    for sname, m, n_out, k_in in shapes:
        ks = k_in // 16
        g = torch.Generator(device=device).manual_seed(909 + m + n_out)
        a_bf = (torch.randn((m, k_in), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        gate_bf = torch.randn((m, k_in), generator=g, device=device, dtype=torch.bfloat16).contiguous()
        b_bf = (torch.randn((n_out, k_in), generator=g, device=device, dtype=torch.bfloat16) * 0.5).contiguous()
        b_bf_t = b_bf.t()

        bm_q, bg_q = (32, 8) if (m % 32 == 0 and n_out % 32 == 0 and ks % 8 == 0) else (16, 4)
        b_nv4_u8 = torch.empty((n_out, k_in // 2), device=device, dtype=torch.uint8)
        sb_nv4_swz = torch.empty((n_out, ks), device=device, dtype=torch.float8_e4m3fn)
        g47_k["quant_nvfp4_swz"][(n_out // bm_q, ks // bg_q)](
            b_bf, b_bf, b_nv4_u8, sb_nv4_swz, n_out, k_in, ks,
            BLOCK_M=bm_q, BLOCK_G=bg_q, FUSE_SIGMOID_GATE=False, num_warps=4,
        )
        b_nv4_t = b_nv4_u8.view(torch.float4_e2m1fn_x2).t()
        sb_nv4_use = sb_nv4_swz.view(ks, n_out)
        a_nv4_u8 = torch.empty((m, k_in // 2), device=device, dtype=torch.uint8)
        sa_nv4_swz = torch.empty((m, ks), device=device, dtype=torch.float8_e4m3fn)

        def run_bf16(a_bf=a_bf, b_bf_t=b_bf_t):
            return torch.mm(a_bf, b_bf_t)

        def run_bf16_gated(a_bf=a_bf, gate_bf=gate_bf, b_bf_t=b_bf_t):
            return torch.mm(a_bf * torch.sigmoid(gate_bf), b_bf_t)

        def run_nvfp4_e2e(
            a_bf=a_bf, gate_bf=gate_bf, a_nv4_u8=a_nv4_u8, sa_nv4_swz=sa_nv4_swz,
            b_nv4_t=b_nv4_t, sb_nv4_use=sb_nv4_use, m=m, k_in=k_in, ks=ks, bm_q=bm_q, bg_q=bg_q,
        ):
            g47_k["quant_nvfp4_swz"][(m // bm_q, ks // bg_q)](
                a_bf, gate_bf, a_nv4_u8, sa_nv4_swz, m, k_in, ks,
                BLOCK_M=bm_q, BLOCK_G=bg_q, FUSE_SIGMOID_GATE=False, num_warps=4,
            )
            return F.scaled_mm(
                a_nv4_u8.view(torch.float4_e2m1fn_x2), b_nv4_t,
                [sa_nv4_swz], [recipe_nv4], [sb_nv4_use], [recipe_nv4],
                swizzle_a=[swz], swizzle_b=[swz], output_dtype=torch.bfloat16,
            )

        def run_gate_nvfp4_e2e(
            a_bf=a_bf, gate_bf=gate_bf, a_nv4_u8=a_nv4_u8, sa_nv4_swz=sa_nv4_swz,
            b_nv4_t=b_nv4_t, sb_nv4_use=sb_nv4_use, m=m, k_in=k_in, ks=ks, bm_q=bm_q, bg_q=bg_q,
        ):
            g47_k["quant_nvfp4_swz"][(m // bm_q, ks // bg_q)](
                a_bf, gate_bf, a_nv4_u8, sa_nv4_swz, m, k_in, ks,
                BLOCK_M=bm_q, BLOCK_G=bg_q, FUSE_SIGMOID_GATE=True, num_warps=4,
            )
            return F.scaled_mm(
                a_nv4_u8.view(torch.float4_e2m1fn_x2), b_nv4_t,
                [sa_nv4_swz], [recipe_nv4], [sb_nv4_use], [recipe_nv4],
                swizzle_a=[swz], swizzle_b=[swz], output_dtype=torch.bfloat16,
            )

        ref = run_bf16().float()
        got = run_nvfp4_e2e().float()
        err = float((got[:64, :256] - ref[:64, :256]).norm().item() / ref[:64, :256].norm().clamp_min(1e-12).item())
        timings = _paired_time_kernels(
            {
                "baseline_bf16_mm": run_bf16,
                "baseline_bf16_gated_mm": run_bf16_gated,
                "fused_nvfp4_e2e": run_nvfp4_e2e,
                "fused_gate_nvfp4_e2e": run_gate_nvfp4_e2e,
            },
            warm_iters=4,
            rounds=10,
        )
        gated_sp = round(timings["baseline_bf16_gated_mm"]["median_ms"] / max(timings["fused_gate_nvfp4_e2e"]["median_ms"], 1e-9), 3)
        diff_gemms[sname] = {
            "m": m, "n": n_out, "k": k_in, "rel_err": round(err, 5),
            "gated_nvfp4_vs_gated_bf16": gated_sp, "timings": timings,
        }
        print(
            f"[48-A Diff 5-sample {sname} ({m}x{n_out}x{k_in})] bf16={timings['baseline_bf16_mm']['median_ms']:.4f}ms | "
            f"fused_nvfp4={timings['fused_nvfp4_e2e']['median_ms']:.4f}ms ({timings['fused_nvfp4_e2e']['speedup_vs_baseline']}x) | "
            f"gated_nvfp4/gated_bf16={gated_sp}x | err={err:.4f}",
            flush=True,
        )
        del a_bf, gate_bf, b_bf, b_nv4_u8, sb_nv4_swz, a_nv4_u8, sa_nv4_swz
        torch.cuda.empty_cache()

    return {"symtile_pruned_triattn": triattn_res, "batched_5sample_diffusion_nvfp4": diff_gemms}


# ------------------------------------------------------------------ Part 48-B: Unified Trunk + Diffusion Level-3 Folds


@dataclass(frozen=True)
class Gate48Arm:
    name: str
    kind: str  # "control" | "georefine"
    # Trunk settings
    trunk_nvfp4_passes: tuple[int, ...] = ()
    trunk_symtile_z_passes: tuple[int, ...] = ()  # e.g., (1..8) -> BF16 Z on p0, p9, p10!
    trunk_symtile_bias_all_passes: bool = False
    trunk_triattn_keep_frac: float = 1.0  # applied on trunk_nvfp4_passes only!
    # Diffusion settings
    diff_symtile_logits: bool = False
    diff_nvfp4_min_sigma: float | None = None  # None = off, -1.0 = ALL 200 steps, 1.0 = steps with sigma > 1.0 A (160/200)
    diff_attn_keep_frac: float = 1.0  # applied on steps with sigma > diff_nvfp4_min_sigma


GATE48_ARMS: dict[str, Gate48Arm] = {
    "control_bf16": Gate48Arm(name="control_bf16", kind="control"),
    "u1_diff_nvfp4_full": Gate48Arm(
        name="u1_diff_nvfp4_full",
        kind="georefine",
        diff_symtile_logits=True,
        diff_nvfp4_min_sigma=-1.0,  # ALL 200 steps in W4A4 NVFP4!
    ),
    "u1_diff_nvfp4_pol40": Gate48Arm(
        name="u1_diff_nvfp4_pol40",
        kind="georefine",
        diff_symtile_logits=True,
        diff_nvfp4_min_sigma=1.05,  # Exact 160/200 stochastic steps (gamma=0.8) in W4A4 NVFP4, 40 deterministic polish in BF16!
    ),
    "u2_trunk_symtile_prune50": Gate48Arm(
        name="u2_trunk_symtile_prune50",
        kind="georefine",
        trunk_nvfp4_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_z_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_bias_all_passes=True,
        trunk_triattn_keep_frac=0.50,
        diff_symtile_logits=True,
    ),
    "u2_trunk_symtile_prune65": Gate48Arm(
        name="u2_trunk_symtile_prune65",
        kind="georefine",
        trunk_nvfp4_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_z_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_bias_all_passes=True,
        trunk_triattn_keep_frac=0.35,
        diff_symtile_logits=True,
    ),
    "georefine_full_pipeline": Gate48Arm(
        name="georefine_full_pipeline",
        kind="georefine",
        trunk_nvfp4_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_z_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_bias_all_passes=True,
        trunk_triattn_keep_frac=0.50,
        diff_symtile_logits=True,
        diff_nvfp4_min_sigma=1.05,
    ),
    "georefine_full_plus_diffprune50": Gate48Arm(
        name="georefine_full_plus_diffprune50",
        kind="georefine",
        trunk_nvfp4_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_z_passes=(1, 2, 3, 4, 5, 6, 7, 8),
        trunk_symtile_bias_all_passes=True,
        trunk_triattn_keep_frac=0.50,
        diff_symtile_logits=True,
        diff_nvfp4_min_sigma=1.05,
        diff_attn_keep_frac=0.50,
    ),
}


def symtile_pruned_triangle_attention(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w,
    *,
    transpose: bool,
    policy: FastPolicy,
    conventions,
    symtile_bias: bool,
    keep_frac: float,
    valid_2d: torch.Tensor,
    n_valid: int,
) -> torch.Tensor:
    """Triangle attention with SymTile 6-bit bias + optional SymTile-guided 64x64 coarse key-tile skipping."""
    if not symtile_bias and keep_frac >= 1.0:
        return gpu.triangle_attention(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

    n = act.shape[0]
    attn = TriangleAttentionBands(
        pair_mask, w, dtype=act.dtype, backend=policy.backend, **conventions.triangle_attention(),
    )
    bias = attn.new_bias(n, act.device)
    attn.bias_rows(act, bias, 0)
    if symtile_bias:
        bias = quant_symmetry_split_2d(bias, valid_2d, sym_fmt="int8_1x32", anti_fmt="int4_1x32", channels_last=False)

    heads, dim, hd = attn.heads, attn.dim, attn.hd
    key_mask = attn.key_mask
    if transpose and not attn.key_mask_swapped:
        key_mask = key_mask.transpose(0, 1).contiguous()
    use_bias = bias.transpose(-1, -2) if (transpose and not attn.bias_from_untransposed) else bias
    if keep_frac < 1.0:
        _, keep_mask = build_symtile_tile_mask(use_bias, n_valid=n_valid, keep_frac=keep_frac, tile_size=64)
        use_bias = apply_tile_mask_to_bias(use_bias, keep_mask, tile_size=64)

    for r0 in range(0, n, policy.band_rows):
        band = min(policy.band_rows, n - r0)
        rows = act[:, r0 : r0 + band] if transpose else act[r0 : r0 + band]

        def by_head(t: torch.Tensor) -> torch.Tensor:
            t = t.unflatten(-1, (heads, dim))
            return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

        proj = layer_norm_linear(
            rows, attn.w.norm_scale, attn.w.norm_offset, attn.w_qkvg,
            fast_variance=attn.fast_variance, backend=attn.backend,
        )
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=rows.dtype)
        flash_attention(
            by_head(q), by_head(k), by_head(v),
            bias=use_bias[None].expand(band, heads, n, n),
            key_mask=key_mask[r0 : r0 + band],
            mask_mode=attn.mask_mode,
            backend=attn.backend,
            out=by_head(out),
            batch_group=attn.batch_group,
            **attn._tile_keywords,
        )
        gated_projection(out, gate, attn.w_out, residual=rows, out=rows, backend=attn.backend)
        del proj, q, k, v, gate, out
    del bias
    return act


def _nvfp4_w4a4_linear(orig_linear, x, weight, bias=None, *, num_input_dims: int = 1, transpose: bool = False, highest: bool = False, w_cache: dict | None = None):
    """Exact W4A4 NVFP4 1x16 linear emulation for TokenTransformer projections (K >= 256, non-highest)."""
    if highest or num_input_dims != 1 or x.shape[-1] < 256 or (x.shape[-1] % 16 != 0):
        return orig_linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)
    xq = quant_last_dim_f32(x, "nvfp4_1x16")
    key = (weight.data_ptr(), tuple(weight.shape), tuple(weight.stride()), transpose, x.dtype)
    if w_cache is not None and key in w_cache:
        wq = w_cache[key]
    else:
        w_t = weight.to(x.dtype)
        if transpose:
            wq = quant_last_dim_f32(w_t, "nvfp4_1x16")
        else:
            wq = quant_axis_f32(w_t, "nvfp4_1x16", dim=0)
        if w_cache is not None:
            w_cache[key] = wq
    return orig_linear(xq, wq, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)


def _nvfp4_w4a4_glu(orig_glu, x, weight, activation: str, w_cache: dict | None = None):
    """Exact W4A4 NVFP4 1x16 SwiGLU emulation for TokenTransformer FFN (K=768 -> 2x1536)."""
    if x.shape[-1] < 256 or (x.shape[-1] % 16 != 0):
        return orig_glu(x, weight, activation)
    xq = quant_last_dim_f32(x, "nvfp4_1x16")
    key = ("glu", weight.data_ptr(), tuple(weight.shape), tuple(weight.stride()), x.dtype)
    if w_cache is not None and key in w_cache:
        wq = w_cache[key]
    else:
        wq = quant_axis_f32(weight.to(x.dtype), "nvfp4_1x16", dim=0)
        if w_cache is not None:
            w_cache[key] = wq
    return orig_glu(xq, wq, activation)


@contextlib.contextmanager
def _patch_unified_diffusion(arm: Gate48Arm, valid_2d: torch.Tensor, n_valid: int, stats: dict):
    """Patch diffusion_static (SymTile 6-bit L + precomputed pruned L) & diffusion_head (step-level W4A4 NVFP4)."""
    if not arm.diff_symtile_logits and arm.diff_nvfp4_min_sigma is None and arm.diff_attn_keep_frac >= 1.0:
        yield
        return

    orig_static = af3_diffusion.diffusion_static
    orig_head = af3_diffusion.diffusion_head
    orig_dtrans = af3_diffusion.diffusion_transformer
    orig_blk_linear = af3_blocks.linear
    orig_blk_glu = af3_blocks.gated_linear_unit

    state = {"in_token_transformer": False, "use_nvfp4": False, "pruned_logits": None}
    w_cache: dict = {}

    def _wrapped_static(*args, **kwargs):
        static = orig_static(*args, **kwargs)
        if static.token_pair_logits is not None and arm.diff_symtile_logits:
            new_logits = []
            pruned_logits = [] if arm.diff_attn_keep_frac < 1.0 else None
            for sb in static.token_pair_logits:
                b_cnt, h_cnt, n1, n2 = sb.shape
                q = quant_symmetry_split_2d(
                    sb.reshape(b_cnt * h_cnt, n1, n2),
                    valid_2d,
                    sym_fmt="int8_1x32",
                    anti_fmt="int4_1x32",
                    channels_last=False,
                ).reshape(b_cnt, h_cnt, n1, n2)
                new_logits.append(q)
                if pruned_logits is not None:
                    sb_p = []
                    for bi in range(b_cnt):
                        _, km = build_symtile_tile_mask(q[bi], n_valid=n_valid, keep_frac=arm.diff_attn_keep_frac, tile_size=64)
                        sb_p.append(apply_tile_mask_to_bias(q[bi], km, tile_size=64))
                    pruned_logits.append(torch.stack(sb_p, dim=0))
            state["pruned_logits"] = pruned_logits
            static = dataclasses.replace(static, token_pair_logits=new_logits)
        return static

    def _wrapped_linear(x, weight, bias=None, *, num_input_dims: int = 1, transpose: bool = False, highest: bool = False):
        if state["in_token_transformer"] and state["use_nvfp4"]:
            return _nvfp4_w4a4_linear(
                orig_blk_linear, x, weight, bias,
                num_input_dims=num_input_dims, transpose=transpose, highest=highest, w_cache=w_cache,
            )
        return orig_blk_linear(x, weight, bias, num_input_dims=num_input_dims, transpose=transpose, highest=highest)

    def _wrapped_glu(x, weight, activation: str):
        if state["in_token_transformer"] and state["use_nvfp4"]:
            return _nvfp4_w4a4_glu(orig_blk_glu, x, weight, activation, w_cache=w_cache)
        return orig_blk_glu(x, weight, activation)

    def _wrapped_dtrans(*args, **kwargs):
        state["in_token_transformer"] = True
        try:
            if state["use_nvfp4"] and state["pruned_logits"] is not None and kwargs.get("pair_logits") is not None:
                kwargs = dict(kwargs, pair_logits=state["pruned_logits"])
            return orig_dtrans(*args, **kwargs)
        finally:
            state["in_token_transformer"] = False

    def _wrapped_head(p, positions_noisy, noise_level, *args, **kwargs):
        sigma = float(noise_level.item()) if isinstance(noise_level, torch.Tensor) else float(noise_level)
        # Note: denoiser receives t_hat = prev * (1 + gamma); when next_sigma <= 1.0, gamma=0 and t_hat <= ~1.05 A.
        use_coarse = (arm.diff_nvfp4_min_sigma is not None) and (sigma > arm.diff_nvfp4_min_sigma)
        state["use_nvfp4"] = use_coarse
        stats["total_denoiser_calls"] = stats.get("total_denoiser_calls", 0) + 1
        if use_coarse:
            stats["nvfp4_denoiser_calls"] = stats.get("nvfp4_denoiser_calls", 0) + 1
        try:
            return orig_head(p, positions_noisy, noise_level, *args, **kwargs)
        finally:
            state["use_nvfp4"] = False

    af3_diffusion.diffusion_static = _wrapped_static
    af3_diffusion.diffusion_head = _wrapped_head
    af3_diffusion.diffusion_transformer = _wrapped_dtrans
    af3_blocks.linear = _wrapped_linear
    af3_blocks.gated_linear_unit = _wrapped_glu
    try:
        yield
    finally:
        af3_diffusion.diffusion_static = orig_static
        af3_diffusion.diffusion_head = orig_head
        af3_diffusion.diffusion_transformer = orig_dtrans
        af3_blocks.linear = orig_blk_linear
        af3_blocks.gated_linear_unit = orig_blk_glu
        w_cache.clear()


def _build_gate48_trunk_ops(base_ops, fast_pol: FastPolicy, arm: Gate48Arm, valid_2d: torch.Tensor, n_valid: int, delta_log: list[dict]):
    pass_counter = {"idx": 0}
    prev_z_holder: dict[str, torch.Tensor | None] = {"z": None}

    def q_pairformer_stack(p_params, pair, single, pair_mask, s_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None):
        if scope != TRUNK_PAIRFORMER_SCOPE:
            return base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
        pidx = pass_counter["idx"]
        pass_counter["idx"] += 1
        is_trunk_custom = (
            arm.kind != "control"
            and (
                pidx in arm.trunk_nvfp4_passes
                or pidx in arm.trunk_symtile_z_passes
                or arm.trunk_symtile_bias_all_passes
            )
        )
        if not is_trunk_custom:
            pair_out, single_out = base_ops.pairformer_stack(
                p_params, pair, single, pair_mask, s_mask, scope=scope, num_layers=num_layers
            )
            mode_label = "bf16_exact"
        else:
            is_coarse = pidx in arm.trunk_nvfp4_passes
            use_sym_z = pidx in arm.trunk_symtile_z_passes
            keep_frac = arm.trunk_triattn_keep_frac if is_coarse else 1.0
            mode_label = (
                f"coarse_nvfp4_prune{int(round(keep_frac * 100))}"
                if is_coarse
                else ("bf16_polish_cleanZ" if pidx > 0 else "bf16_anchor")
            )
            blocks = [
                pairformer_block(ParamScope(p_params, scope, layer_idx), single=True)
                for layer_idx in _layers(p_params, scope, num_layers)
            ]
            pair_w = working_copy(pair, fast_pol.dtype, inplace=True)
            single_w = working_copy(single, fast_pol.single_track_dtype, inplace=False)
            for w_blk in blocks:
                pw = w_blk.pair
                if use_sym_z:
                    pair_w = quant_symmetry_split_2d(
                        pair_w, valid_2d, sym_fmt="int8_1x32", anti_fmt="int4_1x32", channels_last=True
                    )
                if is_coarse:
                    quantized_triangle_multiplication(
                        pair_w, pair_mask, pw.triangle_multiplication_outgoing,
                        outgoing=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS, fmt="nvfp4_1x16",
                    )
                    quantized_triangle_multiplication(
                        pair_w, pair_mask, pw.triangle_multiplication_incoming,
                        outgoing=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS, fmt="nvfp4_1x16",
                    )
                else:
                    gpu.triangle_multiplication(
                        pw.triangle_multiplication_outgoing, pair_w, pair_mask,
                        outgoing=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                    )
                    gpu.triangle_multiplication(
                        pw.triangle_multiplication_incoming, pair_w, pair_mask,
                        outgoing=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                    )
                symtile_pruned_triangle_attention(
                    pair_w, pair_mask, pw.triangle_attention_starting,
                    transpose=False, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                    symtile_bias=arm.trunk_symtile_bias_all_passes, keep_frac=keep_frac,
                    valid_2d=valid_2d, n_valid=n_valid,
                )
                symtile_pruned_triangle_attention(
                    pair_w, pair_mask, pw.triangle_attention_ending,
                    transpose=True, policy=fast_pol, conventions=AF3_TRUNK_CONVENTIONS,
                    symtile_bias=arm.trunk_symtile_bias_all_passes, keep_frac=keep_frac,
                    valid_2d=valid_2d, n_valid=n_valid,
                )
                gpu.transition(pw.pair_transition, pair_w, fast_pol, AF3_TRUNK_CONVENTIONS)
                pair_logits = gpu._single_pair_logits(w_blk, pair_w, fast_pol, AF3_TRUNK_CONVENTIONS)
                single_w = gpu.single_attention(
                    w_blk.single_attention, single_w, s_mask, pair_logits, fast_pol, AF3_TRUNK_CONVENTIONS
                )
                del pair_logits
                single_w = gpu.transition(
                    w_blk.single_transition, single_w, fast_pol, AF3_TRUNK_CONVENTIONS, update_mask=s_mask
                )
            pair_out, single_out = pair_w, single_w

        z_cur = pair_out.float() * valid_2d[:, :, None].float()
        prev = prev_z_holder["z"]
        delta_val = None if prev is None else round(float((z_cur - prev).norm().item() / z_cur.norm().clamp_min(1e-12).item()), 5)
        prev_z_holder["z"] = z_cur.detach().clone()
        delta_log.append({"pass": pidx, "mode": mode_label, "delta_p": delta_val})
        return pair_out, single_out

    return dataclasses.replace(base_ops, pairformer_stack=q_pairformer_stack)


def run_part48b_unified_level3(model: Model, base_ops, fast_pol: FastPolicy, args, payload: dict, device: torch.device) -> dict:
    out_targets: dict = {}
    payload["part48b_unified_level3"] = out_targets
    target_list = [x.strip() for x in args.targets.replace(":", ",").split(",") if x.strip()]
    arm_list = [x.strip() for x in args.arms.replace(":", ",").split(",") if x.strip()]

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
        out_targets[tid] = t_rec

        for aname in arm_list:
            arm = GATE48_ARMS[aname]
            delta_log: list[dict] = []
            diff_stats: dict = {}
            dummy_g45 = Gate45Arm(name=arm.name, kind="control", fmt=None, quant_passes=arm.trunk_nvfp4_passes)
            custom_ops = _build_gate48_trunk_ops(base_ops, fast_pol, arm, valid_2d, n_valid, delta_log)

            with _patch_unified_diffusion(arm, valid_2d, n_valid, diff_stats):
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
                    monlib=args.monlib if args.monlib.is_dir() else None,
                    monlib_sha=args.monlib_sha256,
                )
            rec["contraction_delta_trace"] = delta_log
            rec["diffusion_step_stats"] = diff_stats
            t_rec["arms"][aname] = rec

            if "control_bf16" in t_rec["arms"] and aname != "control_bf16":
                ctrl = t_rec["arms"]["control_bf16"]
                t_rec["deltas_vs_control"][aname] = {
                    "d_top_tm": round(rec["top_tm_score"] - ctrl["top_tm_score"], 5),
                    "d_mean_tm": round(rec["mean_tm_score"] - ctrl["mean_tm_score"], 5),
                    "d_top_lddt": round(rec["top_lddt"] - ctrl["top_lddt"], 5),
                    "d_mean_lddt": round(rec["mean_lddt"] - ctrl["mean_lddt"], 5),
                }
            g_str = ""
            if rec.get("geometry") and "mean_clashes" in rec["geometry"]:
                gm = rec["geometry"]
                g_str = f" clashes={gm['mean_clashes']:.1f} bond={gm['max_bond_outliers']} ang={gm['max_angle_outliers']}"
            d_str = ""
            if diff_stats:
                d_str = f" diff_nvfp4={diff_stats.get('nvfp4_denoiser_calls', 0)}/{diff_stats.get('total_denoiser_calls', 0)}"
            print(
                f"[48-B {tid} {aname}] wall={rec['wall_s']}s topTM={rec['top_tm_score']:.4f} "
                f"meanTM={rec['mean_tm_score']:.4f} meanLDDT={rec['mean_lddt']:.4f}{g_str}{d_str}",
                flush=True,
            )
            args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

        del batch, padded_arrays, raw_payload
        if device.type == "cuda":
            torch.cuda.empty_cache()

    return out_targets


# ------------------------------------------------------------------ CLI & Dry-Run


def run_dry_check() -> dict:
    g = torch.Generator().manual_seed(48)
    b = torch.randn((4, 256, 256), generator=g, dtype=torch.bfloat16)
    ak, km = build_symtile_tile_mask(b, n_valid=210, keep_frac=0.50, tile_size=64)
    masked = apply_tile_mask_to_bias(b, km, tile_size=64)
    return {
        "active_k_shape": list(ak.shape),
        "keep_mask_true_per_row": int(km[0, 0].sum().item()),
        "masked_min": float(masked.min().item()),
        "arms": list(GATE48_ARMS.keys()),
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mode", choices=("all", "a", "b", "dry-run"), default="all")
    ap.add_argument("--data", type=Path, default=Path("/mnt/fuse4_data/tae"))
    ap.add_argument("--weights", type=Path, default=Path("/mnt/fuse4_data/tae/alphafold3-weights/af3.bin.zst"))
    ap.add_argument(
        "--monlib",
        type=Path,
        default=Path("/mnt/fuse4_data/tae/runs/output/bf16_pair_016_geometry/monomers"),
    )
    ap.add_argument(
        "--monlib-sha256",
        default="5d8548eb9ad8d57650044c1a2b907ba918d87b06b0b75fb9de37cd24bd4c8e9c",
    )
    ap.add_argument("--repo", type=Path, default=Path(__file__).resolve().parents[2])
    ap.add_argument("--targets", type=str, default="7NU0,L1")
    ap.add_argument("--arms", type=str, default=",".join(GATE48_ARMS.keys()))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--num-recycles", type=int, default=10)
    ap.add_argument("--num-samples", type=int, default=5)
    ap.add_argument("--num-steps", type=int, default=200)
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--unclean", action="store_true")
    args = ap.parse_args(argv)

    commit, dirty = _repo_clean_state()
    if args.mode == "dry-run":
        dry = run_dry_check()
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        payload = {"gate": "gate48_georefine_unified", "mode": "dry-run", "commit": commit, "dry": dry}
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        print(f"[Gate 48 dry-run] ok active_k={dry['active_k_shape']} arms={len(dry['arms'])}")
        return 0

    if dirty and not args.unclean:
        raise SystemExit(f"refusing dirty repo at {commit}; commit cleanly or pass --unclean")

    device = torch.device("cuda")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)

    payload: dict = {
        "gate": "gate48_georefine_unified",
        "mode": args.mode,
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
    }

    if args.mode in ("all", "a"):
        print("\n=== Gate 48-A: Real Triton SymTile-Pruned TriAttn + Batched 5-Sample NVFP4 Diffusion ===", flush=True)
        payload["part48a_real_gpu_kernels"] = run_part48a_real_gpu_kernels(device)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.mode in ("all", "b"):
        print("\n=== Gate 48-B: Unified Whole-Pipeline Level-3 AF3 Folds ===", flush=True)
        t_load = time.perf_counter()
        params = load_official_params(args.weights).to(device=device)
        print(f"[Gate 48] loaded AF3 weights in {time.perf_counter() - t_load:.2f}s", flush=True)
        fast_pol = FastPolicy(dtype=torch.bfloat16, backend="triton")
        model = Model(params, config=OfficialAF3Config(), policy=PrecisionPolicy("official"), fast_policy=fast_pol)
        base_ops = model.trunk_ops
        run_part48b_unified_level3(model, base_ops, fast_pol, args, payload, device)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    print(f"\n=== Gate 48 DONE: wrote {args.out_json} ===", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
