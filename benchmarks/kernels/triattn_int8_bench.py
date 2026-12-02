"""H100 SM90 verification, real-AF3 accuracy, and paired timing harness for mixed-precision triangle attention.

Supports both INT8 IGMMA (Int8Attention) and FP8 E4M3 QGMMA (Fp8Attention) variants side-by-side against
the kept BF16 baseline sm90-fab1-n8-pv (plus A/A repeat) and external comparator claude-kit-copy.
"""

from __future__ import annotations

import os

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

if not any(name in os.environ for name in VARIABLES):
    os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse
import json
import re
import shutil
import statistics
import subprocess
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from benchmarks.accuracy.attention_input_error import RULE_7_BAR, bf16_noise, summary
from benchmarks.accuracy.operation_error import per_vector_errors
from benchmarks.kernels import triattn_bench as tb
from benchmarks.run.triattn_capture import capture_real
from src.kernels import triattn_sm90 as sm90
from src.kernels import triattn_sm90_fp8 as sm90_f8
from src.kernels import triattn_sm90_int8 as sm90_i8
from src.kernels import triattn_sm90_mp as sm90_mp
from src.kernels.flash_attention import reference_attention
from src.kernels.fused_linear import gated_projection, layer_norm_linear
from src.ops.weights import TriangleAttentionWeights

RULE_B_BAR = 1.25


@dataclass(frozen=True)
class Int8Variant:
    name: str
    family: str = "int8"
    q_group: int = 1
    key_chunk: int = 32
    bias_dtype: str = "fp32"
    balance: bool = True
    k_mean: bool = True
    q_in_registers: bool = True
    in_flight: bool = True
    overlap_bias: bool = True
    bias_per_step: bool = False
    exp2_mode: str = "mufu"
    reg_rowsum: bool = False


@dataclass(frozen=True)
class Fp8Variant:
    name: str
    family: str = "fp8"
    key_chunk: int = 64
    bias_dtype: str = "bf16"
    q_in_registers: bool = False
    in_flight: bool = True
    bias_per_step: bool = True
    exp2_mode: str = "mufu"
    reg_rowsum: bool = True


@dataclass(frozen=True)
class MpVariant:
    name: str
    family: str = "mp"
    key_chunk: int = 64
    bias_mode: str = "bf16"
    q_in_registers: bool = False
    b_stages: int | None = None
    q_stages: int = 2
    p_split: bool = False
    pv_mode: str = "bf16"
    row_group: int = 3
    use_sum_mma: bool = False
    fused_vote: bool = False
    dbl_p: bool = False
    raw_max: bool = False
    poly_div: int = 0
    fast_wait: bool = False
    spec_max: bool = False
    spec_pp: bool = False
    spec_df: bool = False
    inplace_acc: bool = False
    pre_ex2: int = -1
    vote_before_wait: bool = False
    order: tuple[int, int] = (14, 8)


@dataclass(frozen=True)
class Fp16Variant:
    name: str
    family: str = "fp16"
    key_chunk: int = 32
    quad_pairs: int = 0
    row_group: int = 3
    q_stages: int = 2
    kv_stages: int = 2
    b_stages: int = 2
    q_in_registers: bool = True
    preload_bias: bool = False
    early_b_load: bool = False
    no_dep0: bool = False
    dbl_s: bool = False
    split_pv: bool = False
    split_pv_v2: bool = False
    sched_fence: bool = False
    bias_step_64: bool = False
    diag_order: bool = True
    diag_keys: bool = False
    use_sum_mma: bool = True
    interleave_quad: bool = False
    half_pp: int = 0
    inplace_sp: bool = False
    split_q: bool = False
    pv_fp16_flush: int = 0
    pv_smem_o: bool = False
    fast_desc: bool = False
    pre_vmax: bool = False
    quad_iadd3: bool = False
    opt_loop: bool = False
    ping_pong: bool = False
    preload_c1_bias: bool = False
    preload_all_bias: bool = False
    early_trywait: bool = False
    preload_c0_mid: bool = False
    lo32_loop: bool = False
    quad_iadd3_imm: bool = False
    init_stagger: bool = False
    early_b_rel: bool = False
    preload_c0_ebr: bool = False
    interleave_vmax: bool = False
    k_stages: int | None = None
    pv_sum_intlv: bool = False
    htw_p0: bool = False
    spec_mufu: bool = False
    spec_mufu_lr: bool = False
    mid_b_rel: bool = False
    split_kv_tw: bool = False
    vec_epilogue: bool = False
    split_mufu: bool = False
    late_b_tw: bool = False
    sum_f16: bool = False
    uniform_reg_free: bool = False
    early_eb: bool = False
    pv_f16_lo: bool = False
    epilogue_recompute: bool = False
    sum_f16_single: bool = False
    mufu_sched_barrier: bool = False
    ping_pong_v2: bool = False
    split_mufu_v4: bool = False
    cluster_m: int = 1
    max_clusters: int = 0
    order: tuple[int, int] = (14, 8)


VARIANTS: dict[str, Int8Variant | Fp8Variant | MpVariant | Fp16Variant] = {
    # Round 008 controls
    "i8qk-bf16b-k32": Int8Variant("i8qk-bf16b-k32", q_group=1, key_chunk=32, bias_dtype="bf16", balance=True, k_mean=True, q_in_registers=True, in_flight=True, overlap_bias=True, bias_per_step=False, exp2_mode="mufu", reg_rowsum=False),
    # Round 009 INT8 v2 + Round 010 sub-by-sub k64
    "i8qk-b16step-k32": Int8Variant("i8qk-b16step-k32", q_group=1, key_chunk=32, bias_dtype="bf16", balance=True, k_mean=True, q_in_registers=True, in_flight=True, overlap_bias=False, bias_per_step=True, exp2_mode="mufu", reg_rowsum=True),
    "i8qk-b16step-k64-v3": Int8Variant("i8qk-b16step-k64-v3", q_group=1, key_chunk=64, bias_dtype="bf16", balance=True, k_mean=True, q_in_registers=False, in_flight=True, overlap_bias=False, bias_per_step=True, exp2_mode="mufu", reg_rowsum=True),
    # Round 009 FP8 controls
    "fp8qk-b16step-k32": Fp8Variant("fp8qk-b16step-k32", key_chunk=32, bias_dtype="bf16", q_in_registers=True, in_flight=True, bias_per_step=True, exp2_mode="mufu", reg_rowsum=True),
    "fp8qk-b16step-k64": Fp8Variant("fp8qk-b16step-k64", key_chunk=64, bias_dtype="bf16", q_in_registers=False, in_flight=True, bias_per_step=True, exp2_mode="mufu", reg_rowsum=True),
    # Round 010/011 mixed-precision variants
    "bf16qk-b16step-k32": MpVariant("bf16qk-b16step-k32", key_chunk=32, bias_mode="bf16", q_in_registers=True),
    "bf16qk-b16step-k64": MpVariant("bf16qk-b16step-k64", key_chunk=64, bias_mode="bf16", q_in_registers=False),
    "bf16qk-b16step-k64-p16": MpVariant("bf16qk-b16step-k64-p16", key_chunk=64, bias_mode="bf16", q_in_registers=False, p_split=True),
    "bf16qk-b16step-k64-p16-b3": MpVariant("bf16qk-b16step-k64-p16-b3", key_chunk=64, bias_mode="bf16", q_in_registers=False, b_stages=3, q_stages=1, p_split=True),
    "bf16qk-u8step-k32": MpVariant("bf16qk-u8step-k32", key_chunk=32, bias_mode="u8", q_in_registers=True),
    "bf16qk-u8step-k64": MpVariant("bf16qk-u8step-k64", key_chunk=64, bias_mode="u8", q_in_registers=False),
    "bf16qk-u8step-k64-p16": MpVariant("bf16qk-u8step-k64-p16", key_chunk=64, bias_mode="u8", q_in_registers=False, p_split=True),
    "bf16qk-i8pv-b16step-k32": MpVariant("bf16qk-i8pv-b16step-k32", family="mp_i8pv", key_chunk=32, bias_mode="bf16", q_in_registers=True, pv_mode="i8"),
    "bf16qk-i8pv-b16step-k64": MpVariant("bf16qk-i8pv-b16step-k64", family="mp_i8pv", key_chunk=64, bias_mode="bf16", q_in_registers=False, pv_mode="i8"),
    # Round 012 SASS-diagnosed instruction-cut + sum_mma + fp32_c64 + RG=2 (232 regs, RS Q, 100% full-64 PV overlap)
    "bf16qk-b16step-k64-p16-fast": MpVariant("bf16qk-b16step-k64-p16-fast", key_chunk=64, bias_mode="bf16", q_in_registers=False, p_split=True, row_group=3, use_sum_mma=False),
    "bf16qk-b16step-k64-p16-smma": MpVariant("bf16qk-b16step-k64-p16-smma", key_chunk=64, bias_mode="bf16", q_in_registers=False, p_split=True, row_group=3, use_sum_mma=True),
    "bf16qk-f32c64-k64-p16-smma": MpVariant("bf16qk-f32c64-k64-p16-smma", key_chunk=64, bias_mode="fp32_c64", q_in_registers=False, b_stages=3, q_stages=1, p_split=True, row_group=3, use_sum_mma=True),
    "bf16qk-b16step-k64-rg2-smma": MpVariant("bf16qk-b16step-k64-rg2-smma", key_chunk=64, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=2, p_split=False, row_group=2, use_sum_mma=True),
    "bf16qk-f32c64-k64-rg2-smma": MpVariant("bf16qk-f32c64-k64-rg2-smma", key_chunk=64, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=2, p_split=False, row_group=2, use_sum_mma=True),
    # Round 013 RG=3 zero-DEPBAR0 k32 (136<=160 regs, RS Q, 3-stage bias, 100% overlapped PV) + unsplit k64 probe
    "bf16qk-b16step-k32-smma": MpVariant("bf16qk-b16step-k32-smma", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True),
    "bf16qk-b16step-k32-smma-q2b2": MpVariant("bf16qk-b16step-k32-smma-q2b2", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True),
    "bf16qk-b16step-k32-fast": MpVariant("bf16qk-b16step-k32-fast", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=False),
    "bf16qk-f32c64-k32-smma": MpVariant("bf16qk-f32c64-k32-smma", key_chunk=32, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True),
    "bf16qk-f32c64-k32-fast": MpVariant("bf16qk-f32c64-k32-fast", key_chunk=32, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=False),
    "bf16qk-b16step-k64-nosplit-fast": MpVariant("bf16qk-b16step-k64-nosplit-fast", key_chunk=64, bias_mode="bf16", q_in_registers=False, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=False),
    # Round 014 super-kernel on 1.0789x winner: fused_vote (m_run+neg_run + 4-row vote) + dbl_p + q2b2 + L2 order=(21,8)
    "bf16qk-b16step-k32-smma-v2": MpVariant("bf16qk-b16step-k32-smma-v2", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, fused_vote=True, dbl_p=False),
    "bf16qk-b16step-k32-smma-v2-dblp": MpVariant("bf16qk-b16step-k32-smma-v2-dblp", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, fused_vote=True, dbl_p=True),
    "bf16qk-b16step-k32-smma-v2-q2b2": MpVariant("bf16qk-b16step-k32-smma-v2-q2b2", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, fused_vote=True, dbl_p=False),
    "bf16qk-b16step-k32-smma-v2-ord21": MpVariant("bf16qk-b16step-k32-smma-v2-ord21", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, fused_vote=True, dbl_p=False, order=(21, 8)),
    "bf16qk-f32c64-k32-smma-v2-dblp": MpVariant("bf16qk-f32c64-k32-smma-v2-dblp", key_chunk=32, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, fused_vote=True, dbl_p=True),
    # Round 017: interleaved raw_max, C0=1.0 FMA exp2_poly (phi=1/8, 1/4), and pure dbl_p on kept q2b2 champion
    "bf16qk-b16step-k32-smma-q2b2-rawmax": MpVariant("bf16qk-b16step-k32-smma-q2b2-rawmax", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, raw_max=True, poly_div=0),
    "bf16qk-b16step-k32-smma-q2b2-poly8": MpVariant("bf16qk-b16step-k32-smma-q2b2-poly8", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, raw_max=False, poly_div=8),
    "bf16qk-b16step-k32-smma-q2b2-poly4": MpVariant("bf16qk-b16step-k32-smma-q2b2-poly4", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, raw_max=False, poly_div=4),
    "bf16qk-b16step-k32-smma-q2b2-rawpoly8": MpVariant("bf16qk-b16step-k32-smma-q2b2-rawpoly8", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, raw_max=True, poly_div=8),
    "bf16qk-b16step-k32-smma-q2b2-dblp": MpVariant("bf16qk-b16step-k32-smma-q2b2-dblp", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True),
    # Round 019: hardware NANOSLEEP.SYNCS mbarrier_wait + speculative post-F2FP VIMNMX3.U16x2 softmax + bf16 vs fp32_c64 bias
    "bf16qk-b16step-k32-smma-q2b2-fw": MpVariant("bf16qk-b16step-k32-smma-q2b2-fw", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, fast_wait=True, spec_max=False),
    "bf16qk-b16step-k32-smma-q2b2-spec": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, fast_wait=True, spec_max=True),
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp": MpVariant("bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp", key_chunk=32, bias_mode="bf16", q_in_registers=False, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True),
    "bf16qk-f32c64-k32-smma-q1b3-spec": MpVariant("bf16qk-f32c64-k32-smma-q1b3-spec", key_chunk=32, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True),
    "bf16qk-f32c64-k32-smma-q2b2-ssq-spec-dblp": MpVariant("bf16qk-f32c64-k32-smma-q2b2-ssq-spec-dblp", key_chunk=32, bias_mode="fp32_c64", q_in_registers=False, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True),
    # Round 021: Overlapped spec_max + dbl_p (unconditional wait_group(0)) and half-by-half ping-pong (spec_pp)
    "bf16qk-b16step-k32-smma-q2b2-spec-dblp": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-dblp", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False),
    "bf16qk-b16step-k32-smma-q2b2-spec-pp": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-pp", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=True),
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-pp": MpVariant("bf16qk-b16step-k32-smma-q2b2-ssq-spec-pp", key_chunk=32, bias_mode="bf16", q_in_registers=False, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=True),
    "bf16qk-b16step-k32-smma-q1b3-spec-pp": MpVariant("bf16qk-b16step-k32-smma-q1b3-spec-pp", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=True),
    "bf16qk-f32c64-k32-smma-q1b3-spec-pp": MpVariant("bf16qk-f32c64-k32-smma-q1b3-spec-pp", key_chunk=32, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=True),
    # Round 022: vote_before_wait=True (block ptxas hoisting DEPBAR.LE 0 mid-softmax) + fp32_c64/bf16 q1b3 spec-dblp
    "bf16qk-b16step-k32-smma-q2b2-spec-dblp-vbw": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-dblp-vbw", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, vote_before_wait=True),
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp-vbw": MpVariant("bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp-vbw", key_chunk=32, bias_mode="bf16", q_in_registers=False, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, vote_before_wait=True),
    "bf16qk-f32c64-k32-smma-q1b3-spec-dblp": MpVariant("bf16qk-f32c64-k32-smma-q1b3-spec-dblp", key_chunk=32, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, vote_before_wait=False),
    "bf16qk-f32c64-k32-smma-q1b3-spec-dblp-vbw": MpVariant("bf16qk-f32c64-k32-smma-q1b3-spec-dblp-vbw", key_chunk=32, bias_mode="fp32_c64", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, vote_before_wait=True),
    "bf16qk-b16step-k32-smma-q1b3-spec-dblp": MpVariant("bf16qk-b16step-k32-smma-q1b3-spec-dblp", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=3, q_stages=1, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, vote_before_wait=False),
    # Round 027: 128-row deferred-rescale double-P (spec_df) + in-place acc_s + batched LDS.64 unpack
    "bf16qk-b16step-k32-smma-q2b2-spec-dblp-ip": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-dblp-ip", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, spec_df=False, inplace_acc=True),
    "bf16qk-b16step-k32-smma-q2b2-spec-df": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-df", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, spec_df=True, inplace_acc=True),
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-df": MpVariant("bf16qk-b16step-k32-smma-q2b2-ssq-spec-df", key_chunk=32, bias_mode="bf16", q_in_registers=False, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, spec_df=True, inplace_acc=True),
    "bf16qk-b16step-k32-smma-q2b2-spec-df-noip": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-df-noip", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=True, fast_wait=True, spec_max=True, spec_pp=False, spec_df=True, inplace_acc=False),
    # Round 028/029: single-tOrP split-EX2 overlap (finish_spec_e2p_chunk) + in-place acc_s + batched LDS.64 unpack
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p0": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-e2p0", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=False, spec_df=False, inplace_acc=True, pre_ex2=0),
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p8": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-e2p8", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=False, spec_df=False, inplace_acc=True, pre_ex2=8),
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p16": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-e2p16", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=False, spec_df=False, inplace_acc=True, pre_ex2=16),
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p24": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-e2p24", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=False, spec_df=False, inplace_acc=True, pre_ex2=24),
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p32": MpVariant("bf16qk-b16step-k32-smma-q2b2-spec-e2p32", key_chunk=32, bias_mode="bf16", q_in_registers=True, b_stages=2, q_stages=2, p_split=False, row_group=3, use_sum_mma=True, dbl_p=False, fast_wait=True, spec_max=True, spec_pp=False, spec_df=False, inplace_acc=True, pre_ex2=32),
    # Round 036/037: FP16-acc HGMMA + direct LDS.128 FP16 bias + hybrid HFMA2-quad softmax + RG=4 + diag_keys
    "fp16acc-k32-q2b2-mufu": Fp16Variant("fp16acc-k32-q2b2-mufu", quad_pairs=0, row_group=3, q_stages=2, b_stages=2, q_in_registers=True),
    "fp16acc-k32-q2b2-hyb3": Fp16Variant("fp16acc-k32-q2b2-hyb3", quad_pairs=3, row_group=3, q_stages=2, b_stages=2, q_in_registers=True),
    "fp16acc-k32-q2b2-hyb3-dk": Fp16Variant("fp16acc-k32-q2b2-hyb3-dk", quad_pairs=3, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, diag_keys=True),
    "fp16acc-k32-q2b2-hyb4": Fp16Variant("fp16acc-k32-q2b2-hyb4", quad_pairs=4, row_group=3, q_stages=2, b_stages=2, q_in_registers=True),
    "fp16acc-k32-q2b2-quad": Fp16Variant("fp16acc-k32-q2b2-quad", quad_pairs=8, row_group=3, q_stages=2, b_stages=2, q_in_registers=True),
    "fp16acc-k32-rg4-mufu": Fp16Variant("fp16acc-k32-rg4-mufu", quad_pairs=0, row_group=4, q_stages=1, b_stages=2, q_in_registers=False),
    "fp16acc-k32-rg4-hyb2": Fp16Variant("fp16acc-k32-rg4-hyb2", quad_pairs=2, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, diag_keys=True),
    "fp16acc-k32-rg4-hyb3": Fp16Variant("fp16acc-k32-rg4-hyb3", quad_pairs=3, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, diag_keys=True),
    "fp16acc-k32-rg4-hyb4": Fp16Variant("fp16acc-k32-rg4-hyb4", quad_pairs=4, row_group=4, q_stages=1, b_stages=2, q_in_registers=False),
    "fp16acc-k32-rg4-hyb4-dk": Fp16Variant("fp16acc-k32-rg4-hyb4-dk", quad_pairs=4, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, diag_keys=True),
    # Round 039: hoisted valid==0 + late release_read + shf.l quad + preload_bias + RS-Q RG=4 + BN=64 (k64 RG=3)
    "fp16acc-k32-rg4-hyb4-pl": Fp16Variant("fp16acc-k32-rg4-hyb4-pl", key_chunk=32, quad_pairs=4, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, preload_bias=True),
    "fp16acc-k32-rg4-rsq-hyb4": Fp16Variant("fp16acc-k32-rg4-rsq-hyb4", key_chunk=32, quad_pairs=4, row_group=4, q_stages=1, b_stages=2, q_in_registers=True, preload_bias=True),
    "fp16acc-k32-rg4-hyb3-v2": Fp16Variant("fp16acc-k32-rg4-hyb3-v2", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, preload_bias=True),
    "fp16acc-k64-q2b2-ssq-hyb4": Fp16Variant("fp16acc-k64-q2b2-ssq-hyb4", key_chunk=64, quad_pairs=4, row_group=3, q_stages=2, b_stages=2, q_in_registers=False, preload_bias=True),
    "fp16acc-k64-q2b2-ssq-hyb3": Fp16Variant("fp16acc-k64-q2b2-ssq-hyb3", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, b_stages=2, q_in_registers=False, preload_bias=True),
    "fp16acc-k64-q2b2-rsq-hyb4": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb4", key_chunk=64, quad_pairs=4, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, preload_bias=True),
    # Round 040: restore dep0=6/4 pipelining (single kt loop, epilogue valid==0 mask, release_read after wait_group(0))
    "fp16acc-k32-rg4-hyb3-clean": Fp16Variant("fp16acc-k32-rg4-hyb3-clean", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, preload_bias=False),
    "fp16acc-k32-rg4-hyb2-clean": Fp16Variant("fp16acc-k32-rg4-hyb2-clean", key_chunk=32, quad_pairs=2, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, preload_bias=False),
    "fp16acc-k32-rg4-rsq-hyb3": Fp16Variant("fp16acc-k32-rg4-rsq-hyb3", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, b_stages=2, q_in_registers=True, preload_bias=False),
    "fp16acc-k64-q2b2-ssq-hyb3-clean": Fp16Variant("fp16acc-k64-q2b2-ssq-hyb3-clean", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, b_stages=2, q_in_registers=False, preload_bias=False),
    "fp16acc-k64-q2b2-rsq-hyb3": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb3", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, preload_bias=False),
    "fp16acc-k64-q2b2-rsq-hyb2": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb2", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, preload_bias=False),
    # Round 042: zero fast-path DEPBAR0 (no_dep0), double-buffered bias/acc_s (dbl_s), and k64 half-split PV (split_pv)
    "fp16acc-k32-rg4-hyb3-nd0": Fp16Variant("fp16acc-k32-rg4-hyb3-nd0", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, no_dep0=True),
    "fp16acc-k32-rg4-hyb4-nd0": Fp16Variant("fp16acc-k32-rg4-hyb4-nd0", key_chunk=32, quad_pairs=4, row_group=4, q_stages=1, b_stages=2, q_in_registers=False, no_dep0=True),
    "fp16acc-k32-q2b2-rsq-hyb3-nd0": Fp16Variant("fp16acc-k32-q2b2-rsq-hyb3-nd0", key_chunk=32, quad_pairs=3, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, no_dep0=True),
    "fp16acc-k32-q2b2-rsq-hyb3-nd0-ds": Fp16Variant("fp16acc-k32-q2b2-rsq-hyb3-nd0-ds", key_chunk=32, quad_pairs=3, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, no_dep0=True, dbl_s=True),
    "fp16acc-k32-q2b2-rsq-hyb2-nd0-ds": Fp16Variant("fp16acc-k32-q2b2-rsq-hyb2-nd0-ds", key_chunk=32, quad_pairs=2, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, no_dep0=True, dbl_s=True),
    "fp16acc-k64-q2b2-rsq-hyb2-spv": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb2-spv", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, b_stages=2, q_in_registers=True, split_pv=True),
    # Round 044: kv_stages=3 (sQ-over-sK), k64 no_dep0 + early_b_load, early KV_EMPTY release, and decoupled dbl_s
    "fp16acc-k64-kv3-rsq-hyb2-eb": Fp16Variant("fp16acc-k64-kv3-rsq-hyb2-eb", key_chunk=64, quad_pairs=2, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, early_b_load=True),
    "fp16acc-k64-kv3-rsq-hyb2-nd0": Fp16Variant("fp16acc-k64-kv3-rsq-hyb2-nd0", key_chunk=64, quad_pairs=2, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True),
    "fp16acc-k64-kv3-rsq-hyb3-nd0": Fp16Variant("fp16acc-k64-kv3-rsq-hyb3-nd0", key_chunk=64, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True),
    "fp16acc-k32-kv3-rsq-hyb3-nd0-ds": Fp16Variant("fp16acc-k32-kv3-rsq-hyb3-nd0-ds", key_chunk=32, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True, dbl_s=True),
    "fp16acc-k32-kv3-rsq-hyb2-nd0-ds": Fp16Variant("fp16acc-k32-kv3-rsq-hyb2-nd0-ds", key_chunk=32, quad_pairs=2, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True, dbl_s=True),
    "fp16acc-k32-rg4-hyb3-ds": Fp16Variant("fp16acc-k32-rg4-hyb3-ds", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=False, dbl_s=True, early_b_load=True),
    # Round 046: HADD2 FP16 reg row-sum (no sum_mma), interleaved quad exp2, zero-%3 counters, and k64 SS-Q no_dep0
    "fp16acc-k32-kv3-rsq-hyb3-nd0-ds-iq": Fp16Variant("fp16acc-k32-kv3-rsq-hyb3-nd0-ds-iq", key_chunk=32, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True, dbl_s=True, use_sum_mma=True, interleave_quad=True),
    "fp16acc-k32-kv3-rsq-hyb3-nd0-ds-ns": Fp16Variant("fp16acc-k32-kv3-rsq-hyb3-nd0-ds-ns", key_chunk=32, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True, dbl_s=True, use_sum_mma=False, interleave_quad=True),
    "fp16acc-k64-q2b2-rsq-hyb3-spv-ns": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb3-spv-ns", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv=True, use_sum_mma=False, interleave_quad=True),
    "fp16acc-k64-q2b2-rsq-hyb4-spv-ns": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb4-spv-ns", key_chunk=64, quad_pairs=4, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv=True, use_sum_mma=False, interleave_quad=True),
    "fp16acc-k64-q2b2-ssq-hyb3-nd0-ns": Fp16Variant("fp16acc-k64-q2b2-ssq-hyb3-nd0-ns", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=False, no_dep0=True, use_sum_mma=False, interleave_quad=True),
    "fp16acc-k32-rg4-hyb3-nd0-ns": Fp16Variant("fp16acc-k32-rg4-hyb3-nd0-ns", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=False, no_dep0=True, use_sum_mma=False, interleave_quad=True),
    # Round 047: Half-0 / Half-1 ping-pong (H-PP2 / H-PP4) removing DEPBAR 0x0 and halving tOrP to unlock RG=4 + RS-Q
    "fp16acc-k64-hpp2-rsq-hyb2": Fp16Variant("fp16acc-k64-hpp2-rsq-hyb2", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, half_pp=2),
    "fp16acc-k64-hpp2-rsq-hyb3": Fp16Variant("fp16acc-k64-hpp2-rsq-hyb3", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, half_pp=2),
    "fp16acc-k32-rg4-hpp2-rsq-hyb3": Fp16Variant("fp16acc-k32-rg4-hpp2-rsq-hyb3", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, half_pp=2),
    "fp16acc-k32-rg4-hpp2-rsq-hyb4": Fp16Variant("fp16acc-k32-rg4-hpp2-rsq-hyb4", key_chunk=32, quad_pairs=4, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, half_pp=2),
    "fp16acc-k32-rg4-hpp4-ssq-hyb3": Fp16Variant("fp16acc-k32-rg4-hpp4-ssq-hyb3", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=False, half_pp=4),
    "fp16acc-k32-hpp4-rsq-hyb3": Fp16Variant("fp16acc-k32-hpp4-rsq-hyb3", key_chunk=32, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, half_pp=4),
    # Round 048: In-place SP0/SP1 consumer + warpgroup bar.red.or.pred overflow sync + full PV overlap
    "fp16acc-k64-ip-rsq-hyb2": Fp16Variant("fp16acc-k64-ip-rsq-hyb2", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, inplace_sp=True, interleave_quad=False),
    "fp16acc-k64-ip-rsq-hyb3": Fp16Variant("fp16acc-k64-ip-rsq-hyb3", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, inplace_sp=True, interleave_quad=False),
    "fp16acc-k32-rg4-ip-rsq-hyb3": Fp16Variant("fp16acc-k32-rg4-ip-rsq-hyb3", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, inplace_sp=True, interleave_quad=False),
    "fp16acc-k32-rg4-ip-rsq-hyb4": Fp16Variant("fp16acc-k32-rg4-ip-rsq-hyb4", key_chunk=32, quad_pairs=4, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, inplace_sp=True, interleave_quad=False),
    "fp16acc-k32-rg4-ip-ssq-hyb3": Fp16Variant("fp16acc-k32-rg4-ip-ssq-hyb3", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=False, inplace_sp=True, interleave_quad=False),
    "fp16acc-k32-q2b2-ip-rsq-hyb3": Fp16Variant("fp16acc-k32-q2b2-ip-rsq-hyb3", key_chunk=32, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, inplace_sp=True, interleave_quad=False),
    # Round 049: Warp anti-hoist fence (sched_fence), true full-overlap split_pv_v2, & dedicated-sQ kv3+b3_64
    "fp16acc-k64-q2b2-rsq-hyb2-spv-sf": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb2-spv-sf", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv=True, sched_fence=True),
    "fp16acc-k32-rg4-hyb3-sf": Fp16Variant("fp16acc-k32-rg4-hyb3-sf", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=False, sched_fence=True),
    "fp16acc-k64-q2b2-rsq-hyb2-spv2": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb2-spv2", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv_v2=True, sched_fence=True),
    "fp16acc-k64-q2b2-rsq-hyb3-spv2": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb3-spv2", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv_v2=True, sched_fence=True),
    "fp16acc-k64-q1kv3b3-rsq-hyb2-spv2": Fp16Variant("fp16acc-k64-q1kv3b3-rsq-hyb2-spv2", key_chunk=64, quad_pairs=2, row_group=3, q_stages=1, kv_stages=3, b_stages=3, bias_step_64=True, q_in_registers=True, split_pv_v2=True, sched_fence=True),
    "fp16acc-k64-q1kv3b3-rsq-hyb3-spv2": Fp16Variant("fp16acc-k64-q1kv3b3-rsq-hyb3-spv2", key_chunk=64, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=3, bias_step_64=True, q_in_registers=True, split_pv_v2=True, sched_fence=True),
    # Round 050: Split-Q (BM_wg=64, two consumer WGs sharing 128-row sQ/sK/sV): sq4 (k64 q2kv3b3 no_dep0) & sq6 (k32 RS-Q)
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0", key_chunk=64, quad_pairs=2, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0", key_chunk=64, quad_pairs=4, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-ds": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-ds", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, dbl_s=True, split_q=True),
    "fp16acc-sq6-k32-q2b2-rsq-hyb3": Fp16Variant("fp16acc-sq6-k32-q2b2-rsq-hyb3", key_chunk=32, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_q=True),
    "fp16acc-sq6-k32-kv3-rsq-hyb3-nd0": Fp16Variant("fp16acc-sq6-k32-kv3-rsq-hyb3-nd0", key_chunk=32, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True),
    # Round 051: Split-Q hyb0/hyb1 pure hardware EX2 on sq4, sq6 SS-Q (-16 regs), & RG=4 k64 SS-Q split_pv
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb0-nd0": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb0-nd0", key_chunk=64, quad_pairs=0, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb1-nd0": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb1-nd0", key_chunk=64, quad_pairs=1, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True),
    "fp16acc-sq6-k32-q2b2-ssq-hyb0": Fp16Variant("fp16acc-sq6-k32-q2b2-ssq-hyb0", key_chunk=32, quad_pairs=0, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=False, split_q=True),
    "fp16acc-sq6-k32-q2b2-ssq-hyb2": Fp16Variant("fp16acc-sq6-k32-q2b2-ssq-hyb2", key_chunk=32, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=False, split_q=True),
    "fp16acc-sq6-k32-q2b2-ssq-hyb3": Fp16Variant("fp16acc-sq6-k32-q2b2-ssq-hyb3", key_chunk=32, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=False, split_q=True),
    "fp16acc-k64-rg4-ssq-hyb2-spv": Fp16Variant("fp16acc-k64-rg4-ssq-hyb2-spv", key_chunk=64, quad_pairs=2, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=False, split_pv=True),
    # Round 053: Periodic FP32-flushed FP16-acc PV (HGMMA.64x32x16.F16 + HGMMA.64x8x16.F16), reg & SMEM sO_f32
    "fp16acc-k64-q2b2-rsq-hyb2-spv2-fp16pv2": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb2-spv2-fp16pv2", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv_v2=True, sched_fence=True, pv_fp16_flush=2, pv_smem_o=False),
    "fp16acc-k32-kv3-rsq-hyb3-nd0-ds-fp16pv2": Fp16Variant("fp16acc-k32-kv3-rsq-hyb3-nd0-ds-fp16pv2", key_chunk=32, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=2, q_in_registers=True, no_dep0=True, dbl_s=True, pv_fp16_flush=2, pv_smem_o=False),
    "fp16acc-k64-kv3b2-rsq-hyb3-nd0-fp16pv2": Fp16Variant("fp16acc-k64-kv3b2-rsq-hyb3-nd0-fp16pv2", key_chunk=64, quad_pairs=3, row_group=3, q_stages=1, kv_stages=3, b_stages=2, bias_step_64=True, q_in_registers=True, no_dep0=True, pv_fp16_flush=2, pv_smem_o=True),
    "fp16acc-k64-kv3b2-rsq-hyb2-nd0-fp16pv1": Fp16Variant("fp16acc-k64-kv3b2-rsq-hyb2-nd0-fp16pv1", key_chunk=64, quad_pairs=2, row_group=3, q_stages=1, kv_stages=3, b_stages=2, bias_step_64=True, q_in_registers=True, no_dep0=True, pv_fp16_flush=1, pv_smem_o=True),
    "fp16acc-rg4-k32-rsq-hyb3-nd0-fp16pv2": Fp16Variant("fp16acc-rg4-k32-rsq-hyb3-nd0-fp16pv2", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, bias_step_64=True, q_in_registers=True, no_dep0=True, pv_fp16_flush=2, pv_smem_o=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fp16pv2": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fp16pv2", key_chunk=64, quad_pairs=2, row_group=2, q_stages=2, kv_stages=3, b_stages=3, bias_step_64=True, q_in_registers=True, no_dep0=True, split_q=True, pv_fp16_flush=2, pv_smem_o=True),
    # Round 054: Hoisted WGMMA descriptors + inline-PTX WGMMA + parallel try_wait (fast_desc), pre-exp2 vmax + 9-op quad (pre_vmax), sq4 BN=128, & zero-DEPBAR0 spv2-nd0
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fd": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fd", key_chunk=64, quad_pairs=2, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True),
    "fp16acc-sq4-k128-q2kv3b3-rsq-hyb2-nd0-fd": Fp16Variant("fp16acc-sq4-k128-q2kv3b3-rsq-hyb2-nd0-fd", key_chunk=128, quad_pairs=2, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True),
    "fp16acc-sq4-k128-q2kv3b3-rsq-hyb3-nd0-fd": Fp16Variant("fp16acc-sq4-k128-q2kv3b3-rsq-hyb3-nd0-fd", key_chunk=128, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True),
    "fp16acc-k64-q2b2-rsq-hyb2-spv2-nd0-fd": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb2-spv2-nd0-fd", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv_v2=True, no_dep0=True, fast_desc=True, pre_vmax=True),
    "fp16acc-k64-q2b2-rsq-hyb3-spv2-nd0-fd": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb3-spv2-nd0-fd", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv_v2=True, no_dep0=True, fast_desc=True, pre_vmax=True),
    # Round 055: fast_desc + pre_vmax on clean dep0=4/6 RG=3 spv2 & RG=4 RS-Q, fixed-commit sq4-k128, and sq4 hyb4-fd
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0-fd": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0-fd", key_chunk=64, quad_pairs=4, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True),
    "fp16acc-sq4-k128-q2kv3b3-rsq-hyb2-fd": Fp16Variant("fp16acc-sq4-k128-q2kv3b3-rsq-hyb2-fd", key_chunk=128, quad_pairs=2, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=False, split_q=True, fast_desc=True, pre_vmax=True),
    "fp16acc-k64-q2b2-rsq-hyb2-spv2-fd": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb2-spv2-fd", key_chunk=64, quad_pairs=2, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv_v2=True, no_dep0=False, sched_fence=False, fast_desc=True, pre_vmax=True),
    "fp16acc-k64-q2b2-rsq-hyb3-spv2-fd": Fp16Variant("fp16acc-k64-q2b2-rsq-hyb3-spv2-fd", key_chunk=64, quad_pairs=3, row_group=3, q_stages=2, kv_stages=2, b_stages=2, q_in_registers=True, split_pv_v2=True, no_dep0=False, sched_fence=False, fast_desc=True, pre_vmax=True),
    "fp16acc-k32-rg4-rsq-hyb3-fd": Fp16Variant("fp16acc-k32-rg4-rsq-hyb3-fd", key_chunk=32, quad_pairs=3, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, fast_desc=True, pre_vmax=True),
    "fp16acc-k32-rg4-rsq-hyb2-fd": Fp16Variant("fp16acc-k32-rg4-rsq-hyb2-fd", key_chunk=32, quad_pairs=2, row_group=4, q_stages=1, kv_stages=2, b_stages=2, q_in_registers=True, fast_desc=True, pre_vmax=True),
    # Round 057: 8-op IADD3 quad exp2 (quad_iadd3), hoisted SB + unified KV/B phase + early release_read (opt_loop), ping-pong (ping_pong), & c=1 bias preload (preload_c1_bias)
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-i3": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-i3", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, quad_iadd3=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0-fd-i3": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0-fd-i3", key_chunk=64, quad_pairs=4, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, quad_iadd3=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-opt": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-opt", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, quad_iadd3=True, opt_loop=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0-fd-opt": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb4-nd0-fd-opt", key_chunk=64, quad_pairs=4, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, quad_iadd3=True, opt_loop=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-pp": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-pp", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, quad_iadd3=True, opt_loop=True, ping_pong=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-plc1": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-plc1", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, quad_iadd3=True, opt_loop=True, preload_c1_bias=True),
    # Round 058: pure opt_loop (quad_iadd3=False), lockstep exp2_inplace_half_64, & single-if in-place c=1 / c=0+1 preload overlap
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-iq": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-iq", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, interleave_quad=True, opt_loop=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-iq": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-iq", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, interleave_quad=True, opt_loop=True, preload_c1_bias=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p01": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p01", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_all_bias=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fd-ol-p01": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fd-ol-p01", key_chunk=64, quad_pairs=2, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_all_bias=True),
    # Round 059: hyb2 on ol-p1, early_trywait, preload_c0_mid, 32-bit loop counters/descs (lo32_loop), PTX-imm iadd3 (quad_iadd3_imm), & init_stagger
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fd-ol-p1": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb2-nd0-fd-ol-p1", key_chunk=64, quad_pairs=2, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-tw": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-tw", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, early_trywait=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-p0m": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-p0m", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, preload_c0_mid=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-i3": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-i3", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, quad_iadd3_imm=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-stg": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-stg", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, init_stagger=True),
    # Round 061: early_b_rel (+ hoisted advance_sq_stage), q2kv4b2 (4 KV / 2 Bias stages in 231,424 B), & CTA cluster multicast (c2/c4)
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c2": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=2),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c2": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=2),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=4),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=4),
    # Round 062: lo-c2 (ebr=False ablation) + runtime max_clusters cluster-occupancy sweep (c2 mc56; c4 mc26/24/21/14)
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-c2": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-c2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=False, cluster_m=2),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c2-mc56": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c2-mc56", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=2, max_clusters=56),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc26": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc26", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=4, max_clusters=26),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc24": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc24", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=4, max_clusters=24),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc21": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc21", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=4, max_clusters=21),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc14": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-c4-mc14", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=4, max_clusters=14),
    # Round 063: q1kv4b3 shared-sQ (kv=4, b=3 in 231,424 B), preload_c0_ebr (-pc0), & interleave_vmax (-ivm)
    "fp16acc-sq4-k64-q1kv4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr": Fp16Variant("fp16acc-sq4-k64-q1kv4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr", key_chunk=64, quad_pairs=3, row_group=2, q_stages=1, kv_stages=4, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-pc0": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-pc0", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, preload_c0_ebr=True),
    "fp16acc-sq4-k64-q1kv4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-pc0": Fp16Variant("fp16acc-sq4-k64-q1kv4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-pc0", key_chunk=64, quad_pairs=3, row_group=2, q_stages=1, kv_stages=4, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, preload_c0_ebr=True),
    "fp16acc-sq4-k64-q1kv4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-pc0-ivm": Fp16Variant("fp16acc-sq4-k64-q1kv4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-pc0-ivm", key_chunk=64, quad_pairs=3, row_group=2, q_stages=1, kv_stages=4, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, preload_c0_ebr=True, interleave_vmax=True),
    # Round 064: decoupled q1d-k3v4b3 (k=3, v=4, q=1 dedicated sQ, b=3 in 231,424 B), fused pv_sum_intlv (-psi), hidden htw_p0 (-htw), & spec_mufu (-smu)
    "fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr": Fp16Variant("fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr", key_chunk=64, quad_pairs=3, row_group=2, q_stages=1, k_stages=3, kv_stages=4, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True),
    "fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi": Fp16Variant("fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi", key_chunk=64, quad_pairs=3, row_group=2, q_stages=1, k_stages=3, kv_stages=4, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True),
    "fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw": Fp16Variant("fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw", key_chunk=64, quad_pairs=3, row_group=2, q_stages=1, k_stages=3, kv_stages=4, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True),
    "fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw-smu": Fp16Variant("fp16acc-sq4-k64-q1dk3v4b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw-smu", key_chunk=64, quad_pairs=3, row_group=2, q_stages=1, k_stages=3, kv_stages=4, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, spec_mufu=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw-smu": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw-smu", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, k_stages=None, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, spec_mufu=True),
    # Round 065: clean htw_p0 (-htw) and mid_b_rel + split_kv_tw (-htw2) on q2kv4b2 and q2kv3b3
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, htw_p0=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw2": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, htw_p0=True),
    "fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw2": Fp16Variant("fp16acc-sq4-k64-q2kv3b3-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True),
    # Round 066: low-register spec_mufu_lr (-smu2) composed with -htw, -htw2, and -psi-htw2
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw-smu2": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw-smu2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, htw_p0=True, spec_mufu_lr=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw2-smu2": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-htw2-smu2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu2": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True),
    # Round 067: vectorized 32-bit epilogue + deferred mBits (-vepi), split-lane fused MUFU+quad (-smu3),
    # split b_empty / late b_full try_wait (-lbt), FP16-acc sum_mma (-sf16), and hyb4 with smu3
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu2-vepi": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu2-vepi", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-vepi": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-vepi", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-sf16": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-sf16", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb4-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb4-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi", key_chunk=64, quad_pairs=4, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True),
    # Round 068: GPR-freeing uniform/elect/dead-g refactor (-urf), early MUFU %eb (-ep),
    # dep0=4 unlocked FP16-acc sum_mma (-urf-sf16), and 100% HGMMA.F16 PV+SUM (-urf-pv16)
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, uniform_reg_free=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-ep": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-ep", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, uniform_reg_free=True, early_eb=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-sf16": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-sf16", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=True, uniform_reg_free=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-sf16-ep": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-sf16-ep", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=True, uniform_reg_free=True, early_eb=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-pv16": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-urf-pv16", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=True, uniform_reg_free=True, early_eb=True, pv_f16_lo=True),
    # Round 069: isolated early_eb (-ep), zero-UR epilogue_recompute (-epir), dep0=4 unlocked double/single-buffer
    # FP16 sum_mma (-epir-sf16 / -epir-sf16s), and MUFU scheduling barrier (-epir-ms) with ptxas -v C751x diagnostics
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-ep": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-ep", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, early_eb=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, epilogue_recompute=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir-sf16": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir-sf16", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=True, early_eb=True, epilogue_recompute=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir-sf16s": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir-sf16s", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, sum_f16=True, early_eb=True, epilogue_recompute=True, sum_f16_single=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir-ms": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-epir-ms", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, early_eb=True, epilogue_recompute=True, mufu_sched_barrier=True),
    # Round 070: compile-time 2-group FA-3 Ping-Pong (-pp2), 4x16 KiB half-step bias ring (q2kv4b4s64),
    # and fused 2-pair MUFU+quad / early-m_acc (-smu4) attacking vepi's gmma+mio convoy and 35.5% b_full misses
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-pp2": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-pp2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, ping_pong_v2=True),
    "fp16acc-sq4-k64-q2kv4b4s64-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi": Fp16Variant("fp16acc-sq4-k64-q2kv4b4s64-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=4, bias_step_64=True, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True),
    "fp16acc-sq4-k64-q2kv4b4s64-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-pp2": Fp16Variant("fp16acc-sq4-k64-q2kv4b4s64-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi-pp2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=4, bias_step_64=True, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, ping_pong_v2=True),
    "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu4-lbt-vepi": Fp16Variant("fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu4-lbt-vepi", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=2, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, split_mufu_v4=True),
    "fp16acc-sq4-k64-q2kv4b4s64-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu4-lbt-vepi-pp2": Fp16Variant("fp16acc-sq4-k64-q2kv4b4s64-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu4-lbt-vepi-pp2", key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=4, b_stages=4, bias_step_64=True, q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, pv_sum_intlv=True, htw_p0=True, mid_b_rel=True, split_kv_tw=True, spec_mufu_lr=True, vec_epilogue=True, split_mufu=True, late_b_tw=True, ping_pong_v2=True, split_mufu_v4=True),
}


def _gpu_info() -> dict:
    dev = torch.cuda.current_device()
    props = torch.cuda.get_device_properties(dev)
    clk = None
    try:
        clk = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=pci.bus_id,name,uuid,clocks.current.sm,power.draw",
             "--format=csv,noheader,nounits"],
            text=True, timeout=10,
        ).strip()
    except Exception:
        pass
    return {
        "device": props.name,
        "cc": list(torch.cuda.get_device_capability(dev)),
        "torch": torch.__version__,
        "nvidia_smi": clk,
        "sf_card_bus": os.environ.get("SF_CARD_BUS", ""),
    }


def _sample_sm_clock_mhz() -> float | None:
    bus = os.environ.get("SF_CARD_BUS", "")
    cmd = ["nvidia-smi", "--query-gpu=clocks.current.sm", "--format=csv,noheader,nounits"]
    if bus:
        cmd.insert(1, f"--id={bus}")
    try:
        val = subprocess.check_output(cmd, text=True, timeout=5).strip().splitlines()[0]
        return float(val)
    except Exception:
        return None


class _StretchMonitor:
    """Background 250 ms nvidia-smi sampler for sustained thermal stretches (zero GPU idle gaps)."""

    def __init__(self) -> None:
        self.clocks_mhz: list[float] = []
        self.powers_w: list[float] = []
        self._proc: subprocess.Popen | None = None
        self._thread: threading.Thread | None = None

    def __enter__(self) -> _StretchMonitor:
        bus = os.environ.get("SF_CARD_BUS", "")
        cmd = ["nvidia-smi", "--query-gpu=clocks.current.sm,power.draw", "--format=csv,noheader,nounits", "-lms", "250"]
        if bus:
            cmd.insert(1, f"--id={bus}")
        try:
            self._proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
            self._thread = threading.Thread(target=self._read, daemon=True)
            self._thread.start()
        except Exception:
            self._proc = None
        return self

    def _read(self) -> None:
        assert self._proc is not None and self._proc.stdout is not None
        for line in self._proc.stdout:
            parts = [p.strip() for p in line.split(",")]
            if len(parts) >= 2:
                try:
                    self.clocks_mhz.append(float(parts[0]))
                    self.powers_w.append(float(parts[1]))
                except ValueError:
                    pass

    def __exit__(self, *_exc) -> None:
        if self._proc is not None:
            self._proc.terminate()
            try:
                self._proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                self._proc.kill()
        if self._thread is not None:
            self._thread.join(timeout=2)


_PTXAS_REGS_RE = re.compile(r"Used\s+(\d+)\s+registers\b")
_PTXAS_SPILLS_RE = re.compile(r"(\d+)\s+bytes\s+spill\s+stores,\s*(\d+)\s+bytes\s+spill\s+loads")
_PTXAS_WARN_RE = re.compile(r"(?:wgmma|serializ|\(C75\d\d\))", re.I)
_PTXAS_UNSUP_VER_RE = re.compile(r"Unsupported\s+\.version\s+(\d+\.\d+);\s*current\s+version\s+is\s+'(\d+\.\d+)'")


def _patch_ptx_version(ptx: str, log_text: str) -> tuple[str, str] | None:
    """Downgrade PTX ``.version`` header to the highest version accepted by ``ptxas`` when it rejects a newer header."""
    m = _PTXAS_UNSUP_VER_RE.search(log_text)
    if not m:
        return None
    src_ver, dst_ver = m.group(1), m.group(2)
    patched, count = re.subn(
        rf"(?m)^(\s*\.version\s+){re.escape(src_ver)}\b",
        rf"\g<1>{dst_ver}",
        ptx,
        count=1,
    )
    if count != 1:
        return None
    return patched, f"{src_ver}->{dst_ver}"


def _find_ptxas() -> str | None:
    """Resolve CUDA 13+ ptxas (supporting PTX 9.1 from CuTe DSL) with fallback to PATH."""
    cands: list[str] = []
    env_p = os.environ.get("SF_PTXAS")
    if env_p:
        cands.append(env_p)
    py_mm = f"python{sys.version_info.major}.{sys.version_info.minor}"
    cands.append(str(Path(sys.prefix) / "lib" / py_mm / "site-packages/nvidia/cu13/bin/ptxas"))
    cands.append("/mnt/fuse4_data/tae/venvs/nvcc13-20261027/lib/python3.12/site-packages/nvidia/cu13/bin/ptxas")
    for cand in cands:
        if cand and os.path.isfile(cand) and os.access(cand, os.X_OK):
            return cand
    return shutil.which("ptxas")


def _parse_ptxas_log(text: str) -> dict:
    """Extract per-entry register counts, spill bytes, and WGMMA/C75xx warnings from ``ptxas -v`` output."""
    regs = [int(m.group(1)) for m in _PTXAS_REGS_RE.finditer(text)]
    spills = [[int(m.group(1)), int(m.group(2))] for m in _PTXAS_SPILLS_RE.finditer(text)]
    warnings = [ln.strip() for ln in text.splitlines() if _PTXAS_WARN_RE.search(ln)]
    serial = any("serializ" in ln.lower() for ln in warnings)
    return {
        "ptxas_regs": regs,
        "ptxas_spills": spills,
        "ptxas_serial": serial,
        "ptxas_wgmma_warnings": warnings,
    }


def _inspect_compiled(compiled, out_dir: Path, name: str, family: str, *, keep_files: bool = True) -> dict:
    ptx = getattr(compiled, "__ptx__", None) or ""
    cubin = getattr(compiled, "__cubin__", None)
    if family == "fp8":
        ptx_pat = r"wgmma\.mma_async\.sync\.aligned\.m64n(32|64)k32\.f32\.e4m3\.e4m3"
        sass_pat = r"\bQGMMA\.64x(?:32|64)x32\.F32\.E4M3\.E4M3"
    elif family == "fp16":
        ptx_pat = r"wgmma\.mma_async\.sync\.aligned\.m64n(32|64|128)k16\.f16\.f16\.f16"
        sass_pat = r"\bHGMMA\.64x(?:32|64|128)x16\.F16\b"
    elif family in ("mp", "mp_i8pv"):
        ptx_pat = r"wgmma\.mma_async\.sync\.aligned\.m64n(32|64)k16\.f32\.bf16\.bf16"
        sass_pat = r"\bHGMMA\.64x(?:32|64)x16\.F32"
    else:
        ptx_pat = r"wgmma\.mma_async\.sync\.aligned\.m64n(32|64)k32(?:\.satfinite)?\.s32\.s8\.s8"
        sass_pat = r"\bIGMMA\.64x(?:32|64)x32\.S8\.S8"
    info = {
        "family": family,
        "has_ptx": bool(ptx),
        "has_cubin": bool(cubin),
        "ptx_mma_matches": len(re.findall(ptx_pat, ptx)),
        "ptx_i8pv_matches": len(re.findall(r"wgmma\.mma_async\.sync\.aligned\.m64n32k32(?:\.satfinite)?\.s32\.u8\.s8", ptx))
        if family == "mp_i8pv" else 0,
        "ptx_local_spill_lines": len(re.findall(r"\b(?:st|ld)\.local\b", ptx)),
        "sass_mma_matches": None,
        "sass_i8pv_matches": None,
        "sass_mufu_ex2": None,
        "sass_vimnmx3": None,
        "sass_fmnmx": None,
        "sass_hfma2": None,
        "sass_hadd2": None,
        "sass_imad_mov": None,
        "sass_lds128": None,
        "sass_cs2r": None,
        "sass_stl_ldl_spills": None,
        "sass_depbar0": None,
        "sass_tot_insts": None,
        "ptxas_rc": None,
        "ptxas_version_patched": None,
        "ptxas_regs": None,
        "ptxas_spills": None,
        "ptxas_serial": None,
        "ptxas_wgmma_warnings": None,
    }
    ptx_path = out_dir / (f"{name}.ptx" if keep_files else f".tmp_{name}.ptx")
    if ptx:
        ptx_path.write_text(ptx)
    ptxas = _find_ptxas()
    if ptx and ptxas:
        try:
            done = subprocess.run(
                [ptxas, "-arch=sm_90a", "-O3", "-v", "-o", os.devnull, str(ptx_path)],
                capture_output=True, text=True, timeout=60,
            )
            log_text = (done.stdout or "") + (done.stderr or "")
            patched_ver = None
            if done.returncode != 0:
                retry = _patch_ptx_version(ptx, log_text)
                if retry is not None:
                    patched_ptx, patched_ver = retry
                    tmp_ptx = out_dir / f".tmp_ptxas_{name}.ptx"
                    try:
                        tmp_ptx.write_text(patched_ptx)
                        done = subprocess.run(
                            [ptxas, "-arch=sm_90a", "-O3", "-v", "-o", os.devnull, str(tmp_ptx)],
                            capture_output=True, text=True, timeout=60,
                        )
                        log_text = (done.stdout or "") + (done.stderr or "")
                    finally:
                        if tmp_ptx.exists():
                            tmp_ptx.unlink()
            info["ptxas_rc"] = int(done.returncode)
            info["ptxas_version_patched"] = patched_ver
            info.update(_parse_ptxas_log(log_text))
            if keep_files:
                (out_dir / f"{name}.ptxas.log").write_text(log_text)
            else:
                info["_ptxas_log"] = log_text
        except Exception as exc:
            info["ptxas_error"] = str(exc)
        finally:
            if not keep_files and ptx_path.exists():
                ptx_path.unlink()
    elif not keep_files and ptx_path.exists():
        ptx_path.unlink()
    nvdisasm = shutil.which("nvdisasm")
    if cubin and nvdisasm:
        cubin_path = out_dir / (f"{name}.cubin" if keep_files else f".tmp_{name}.cubin")
        cubin_path.write_bytes(cubin)
        try:
            sass = subprocess.check_output([nvdisasm, str(cubin_path)], text=True, timeout=30)
            if keep_files:
                (out_dir / f"{name}.sass").write_text(sass)
            info["sass_mma_matches"] = len(re.findall(sass_pat, sass))
            if family == "mp_i8pv":
                info["sass_i8pv_matches"] = len(re.findall(r"\bIGMMA\.64x32x32\.U8\.S8", sass))
            info["sass_mufu_ex2"] = len(re.findall(r"\bMUFU\.EX2\b", sass))
            info["sass_vimnmx3"] = len(re.findall(r"\bVIMNMX3\b", sass))
            info["sass_fmnmx"] = len(re.findall(r"\bFMNMX\b", sass))
            info["sass_hfma2"] = len(re.findall(r"\bHFMA2\b", sass))
            info["sass_hadd2"] = len(re.findall(r"\bHADD2\b", sass))
            info["sass_imad_mov"] = len(re.findall(r"\bIMAD\.MOV\b", sass))
            info["sass_lds128"] = len(re.findall(r"\bLDS(?:\.U)?\.128\b", sass))
            info["sass_cs2r"] = len(re.findall(r"\bCS2R\b", sass))
            info["sass_stl_ldl_spills"] = len(re.findall(r"\b(?:STL|LDL)\b", sass))
            info["sass_depbar0"] = len(re.findall(r"WARPGROUP\.DEPBAR\.LE\s+gsb0,\s+0x0\b", sass))
            info["sass_tot_insts"] = len(re.findall(r"/\*[0-9a-f]+\*/\s+(?:@!?P\d+\s+)?[A-Z]", sass))
            info["_sass_text"] = sass if not keep_files else None
        except Exception as exc:
            info["nvdisasm_error"] = str(exc)
        finally:
            if not keep_files and cubin_path.exists():
                cubin_path.unlink()
    return info


def _check_fragment_probes() -> dict:
    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from src.kernels._triattn_sm90_fp8_cute import Fp8FragmentProbe
    from src.kernels._triattn_sm90_fp16_cute import (
        ClusterMcastProbe,
        Fp16AccFragmentProbe,
        Fp16Exp2Probe,
        Fp16PvFragmentProbe,
        Fp16Round067OpsProbe,
        Fp16Round068OpsProbe,
        Fp16Round070OpsProbe,
        WgmmaDescProbe,
    )
    from src.kernels._triattn_sm90_int8_cute import Int8FragmentProbe
    from src.kernels._triattn_sm90_mp_cute import Bf16FragmentProbe, Fp8PvProbe, Int8PvProbe

    out = {}
    stream = cuda_driver.CUstream(torch.cuda.current_stream().cuda_stream)
    probes = [
        ("int8", Int8FragmentProbe, (32, 64)),
        ("fp8", Fp8FragmentProbe, (32, 64)),
        ("bf16", Bf16FragmentProbe, (64,)),
        ("fp16acc", Fp16AccFragmentProbe, (32, 64, 128)),
    ]
    for fam, cls, chunks in probes:
        for kc in chunks:
            vals = 4 * (kc // 8)
            rows = torch.full((128, vals), -1, dtype=torch.int32, device="cuda")
            cols = torch.full((128, vals), -1, dtype=torch.int32, device="cuda")
            args = (from_dlpack(rows, assumed_align=16), from_dlpack(cols, assumed_align=16))
            fn = cute.compile(cls(kc), *args, stream)
            fn(*args, stream)
            torch.cuda.synchronize()
            r_cpu, c_cpu = rows.cpu(), cols.cpu()
            mismatches = 0
            for t in range(128):
                w, lr, lc = t // 32, (t % 32) // 4, t % 4
                for v in range(vals):
                    kk = v % 2
                    i = (v // 2) % 2
                    j = v // 4
                    er = 16 * w + 8 * i + lr
                    ec = 8 * j + 2 * lc + kk
                    if int(r_cpu[t, v]) != er or int(c_cpu[t, v]) != ec:
                        mismatches += 1
            out[f"{fam}_k{kc}"] = {"values_per_thread": vals, "layout_mismatches": mismatches, "passed": mismatches == 0}
            if mismatches != 0:
                raise RuntimeError(f"{fam} FragmentProbe(k={kc}) had {mismatches} layout mismatches!")

    # Bit-exact silicon probe for QGMMA.64x32x32 FP8 PV + quad-shuffle
    try:
        g = torch.Generator().manual_seed(42)
        p_ref = torch.randint(0, 5, (64, 32), generator=g, dtype=torch.int32).to(torch.float32).cuda()
        vt_f8 = torch.randint(-3, 4, (32, 32), generator=g, dtype=torch.int32).to(torch.float8_e4m3fn).cuda()
        o_gpu = torch.zeros((64, 32), dtype=torch.float32, device="cuda")
        vt_view = from_dlpack(vt_f8.view(torch.uint8), assumed_align=16)
        vt_view.element_type = cutlass.Float8E4M3FN
        p_args = (from_dlpack(p_ref, assumed_align=16), vt_view, from_dlpack(o_gpu, assumed_align=16))
        p_fn = cute.compile(Fp8PvProbe(), *p_args, stream)
        p_fn(*p_args, stream)
        torch.cuda.synchronize()
        want = torch.matmul(p_ref.float(), vt_f8.float().t())
        max_d = float((o_gpu - want).abs().max().item())
        out["fp8_pv_probe"] = {"max_abs_diff": round(max_d, 6), "passed": max_d == 0.0}
    except Exception as exc:
        out["fp8_pv_probe"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

    # Bit-exact silicon probe for IGMMA.64x32x32.S32.U8.S8 (M=128, K=64, N=32) + magic-FMA u8 + dp4a row-sum
    try:
        g = torch.Generator().manual_seed(73)
        p_u8 = torch.randint(0, 256, (128, 64), generator=g, dtype=torch.int32).cuda()
        p_f32 = (p_u8.float() / 255.0).contiguous()
        vt_s8 = torch.randint(-127, 128, (32, 64), generator=g, dtype=torch.int8).cuda()
        o_i32 = torch.zeros((128, 32), dtype=torch.int32, device="cuda")
        rs_i32 = torch.zeros((128,), dtype=torch.int32, device="cuda")
        i_args = (
            from_dlpack(p_f32, assumed_align=16),
            from_dlpack(vt_s8, assumed_align=16),
            from_dlpack(o_i32, assumed_align=16),
            from_dlpack(rs_i32, assumed_align=16),
        )
        i_fn = cute.compile(Int8PvProbe(), *i_args, stream)
        i_fn(*i_args, stream)
        torch.cuda.synchronize()
        want_o = torch.matmul(p_u8.double(), vt_s8.double().t()).to(torch.int32)
        want_rs = p_u8.sum(dim=-1).to(torch.int32)
        max_o = int((o_i32 - want_o).abs().max().item())
        max_rs = int((rs_i32 - want_rs).abs().max().item())
        out["int8_pv_probe"] = {"max_o_diff": max_o, "max_rowsum_diff": max_rs, "passed": max_o == 0 and max_rs == 0}
    except Exception as exc:
        out["int8_pv_probe"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}

    # Exhaustive 65,536-pattern silicon probe for exp2_quad_fp16x2
    try:
        u16_all = torch.arange(65536, dtype=torch.int32).to(torch.uint16).cuda()
        f16_in = u16_all.view(torch.float16)
        f16_out = torch.empty_like(f16_in)
        e_args = (
            from_dlpack(f16_in.view(torch.int32), assumed_align=16),
            from_dlpack(f16_out.view(torch.int32), assumed_align=16),
            u16_all.numel() // 2,
        )
        e_fn = cute.compile(Fp16Exp2Probe(), *e_args, stream)
        e_fn(*e_args, stream)
        torch.cuda.synchronize()
        in_f = f16_in.float().cpu()
        out_u16 = f16_out.view(torch.uint16).to(torch.int32).cpu()
        out_f = f16_out.float().cpu()
        non_nan = ~torch.isnan(in_f)
        in_nn = in_f[non_nan]
        out_u_nn = out_u16[non_nan]
        out_f_nn = out_f[non_nan]
        neg_sign_bits = int((out_u_nn >= 0x8000).sum().item())
        nans_out = int(torch.isnan(out_f_nn).sum().item())
        underflow_bad = int((out_u_nn[in_nn <= -15.0] != 0).sum().item())
        thresh_le15_bad = int((out_u_nn[in_nn <= 15.0] > 0x7800).sum().item())
        thresh_gt15_bad = int((out_u_nn[in_nn > 15.0] <= 0x7800).sum().item())
        mid = (in_nn >= -14.0) & (in_nn <= 15.0)
        want_e = torch.exp2(in_nn[mid])
        max_rel = float(((out_f_nn[mid] - want_e).abs() / want_e).max().item())
        passed = (
            neg_sign_bits == 0 and nans_out == 0 and underflow_bad == 0
            and thresh_le15_bad == 0 and thresh_gt15_bad == 0 and max_rel < 0.005
        )
        out["fp16_exp2_probe"] = {
            "neg_sign_bits": neg_sign_bits,
            "nans_out": nans_out,
            "underflow_bad": underflow_bad,
            "thresh_le15_bad": thresh_le15_bad,
            "thresh_gt15_bad": thresh_gt15_bad,
            "max_rel_err": round(max_rel, 6),
            "passed": passed,
        }
        if not passed:
            raise RuntimeError(f"Fp16Exp2Probe failed: {out['fp16_exp2_probe']}")

        f16_out9 = torch.empty_like(f16_in)
        e9_args = (
            from_dlpack(f16_in.view(torch.int32), assumed_align=16),
            from_dlpack(f16_out9.view(torch.int32), assumed_align=16),
            u16_all.numel() // 2,
        )
        e9_fn = cute.compile(Fp16Exp2Probe(clamp_hi=False), *e9_args, stream)
        e9_fn(*e9_args, stream)
        torch.cuda.synchronize()
        out9_u_nn = f16_out9.view(torch.uint16).to(torch.int32).cpu()[non_nan]
        diffs_le15 = int((out9_u_nn[in_nn <= 15.0] != out_u_nn[in_nn <= 15.0]).sum().item())
        vmax_false_pos = int((torch.maximum(f16_in[non_nan.cuda()], torch.tensor(15.0, dtype=torch.float16, device="cuda"))[in_nn <= 15.0].view(torch.uint16).to(torch.int32).cpu() != 0x4B80).sum().item())
        vmax_missed = int((torch.maximum(f16_in[non_nan.cuda()], torch.tensor(15.0, dtype=torch.float16, device="cuda"))[in_nn > 15.0].view(torch.uint16).to(torch.int32).cpu() == 0x4B80).sum().item())
        p9_ok = diffs_le15 == 0 and vmax_false_pos == 0 and vmax_missed == 0
        out["fp16_exp2_9op_probe"] = {
            "diffs_le15": diffs_le15,
            "vmax_false_pos": vmax_false_pos,
            "vmax_missed": vmax_missed,
            "passed": p9_ok,
        }
        if not p9_ok:
            raise RuntimeError(f"Fp16Exp2Probe(9op) failed: {out['fp16_exp2_9op_probe']}")

        f16_outi3 = torch.empty_like(f16_in)
        ei3_args = (
            from_dlpack(f16_in.view(torch.int32), assumed_align=16),
            from_dlpack(f16_outi3.view(torch.int32), assumed_align=16),
            u16_all.numel() // 2,
        )
        ei3_fn = cute.compile(Fp16Exp2Probe(clamp_hi=False, use_iadd3=True), *ei3_args, stream)
        ei3_fn(*ei3_args, stream)
        torch.cuda.synchronize()
        outi3_u_nn = f16_outi3.view(torch.uint16).to(torch.int32).cpu()[non_nan]
        norm_mask = (in_nn <= 15.0) & ((in_nn >= -14.0) | (in_nn <= -15.0))
        diffs_i3_norm = int((outi3_u_nn[norm_mask] != out9_u_nn[norm_mask]).sum().item())
        out_i3_f = f16_outi3.cpu().float()[non_nan]
        norm_range = (in_nn >= -14.0) & (in_nn <= 15.0)
        rel_i3 = ((out_i3_f[norm_range] - torch.exp2(in_nn[norm_range])) / torch.exp2(in_nn[norm_range])).abs()
        sub_mask = (in_nn > -15.0) & (in_nn < -14.0)
        sub_abs = (out_i3_f[sub_mask] - torch.exp2(in_nn[sub_mask])).abs()
        max_rel_i3 = float(rel_i3.max().item())
        max_sub_abs_i3 = float(sub_abs.max().item())
        pi3_ok = diffs_i3_norm == 0 and max_rel_i3 <= 0.003 and max_sub_abs_i3 <= 4e-5
        out["fp16_exp2_iadd3_probe"] = {
            "diffs_vs_9op_normal": diffs_i3_norm,
            "max_rel_norm": round(max_rel_i3, 6),
            "max_subnormal_abs": round(max_sub_abs_i3, 7),
            "passed": pi3_ok,
        }
        if not pi3_ok:
            raise RuntimeError(f"Fp16Exp2Probe(iadd3) failed: {out['fp16_exp2_iadd3_probe']}")

        f16_outi3_imm = torch.empty_like(f16_in)
        eimm_args = (
            from_dlpack(f16_in.view(torch.int32), assumed_align=16),
            from_dlpack(f16_outi3_imm.view(torch.int32), assumed_align=16),
            u16_all.numel() // 2,
        )
        eimm_fn = cute.compile(Fp16Exp2Probe(clamp_hi=False, use_iadd3_imm=True), *eimm_args, stream)
        eimm_fn(*eimm_args, stream)
        torch.cuda.synchronize()
        outi3_imm_u_nn = f16_outi3_imm.view(torch.uint16).to(torch.int32).cpu()[non_nan]
        diffs_vs_i3 = int((outi3_imm_u_nn != outi3_u_nn).sum().item())
        out_imm_f = f16_outi3_imm.cpu().float()[non_nan]
        rel_imm = ((out_imm_f[norm_range] - torch.exp2(in_nn[norm_range])) / torch.exp2(in_nn[norm_range])).abs()
        sub_imm_abs = (out_imm_f[sub_mask] - torch.exp2(in_nn[sub_mask])).abs()
        max_rel_imm = float(rel_imm.max().item())
        max_sub_abs_imm = float(sub_imm_abs.max().item())
        pimm_ok = diffs_vs_i3 == 0 and max_rel_imm <= 0.003 and max_sub_abs_imm <= 4e-5
        out["fp16_exp2_iadd3_imm_probe"] = {
            "diffs_vs_iadd3": diffs_vs_i3,
            "max_rel_norm": round(max_rel_imm, 6),
            "max_subnormal_abs": round(max_sub_abs_imm, 7),
            "passed": pimm_ok,
        }
        if not pimm_ok:
            raise RuntimeError(f"Fp16Exp2Probe(iadd3_imm) failed: {out['fp16_exp2_iadd3_imm_probe']}")

        # Round 067 bit-exact probe: split-lane MUFU, fused MUFU+quad, cvt_rn_f16x2_f32, and st_global_b32
        f16_in_q = u16_all.flip(0).view(torch.float16).contiguous()
        out_m_ref = torch.empty_like(f16_in)
        out_m_fus = torch.empty_like(f16_in)
        out_q_fus = torch.empty_like(f16_in)
        out_m_spl = torch.empty_like(f16_in)
        g67 = torch.Generator().manual_seed(6701)
        f32_pairs = torch.cat([
            torch.tensor([0.0, -0.0, 1.0, -2.5, 3.1415927, -0.00012207, 65504.0, -65504.0, 1e-7, -1e-7], dtype=torch.float32),
            torch.randn((502,), generator=g67, dtype=torch.float32) * 10.0,
        ]).cuda().contiguous()
        out_cvt = torch.empty((f32_pairs.numel(),), dtype=torch.float16, device="cuda")
        r67_args = (
            from_dlpack(f16_in.view(torch.int32), assumed_align=16),
            from_dlpack(f16_in_q.view(torch.int32), assumed_align=16),
            from_dlpack(out_m_ref.view(torch.int32), assumed_align=16),
            from_dlpack(out_m_fus.view(torch.int32), assumed_align=16),
            from_dlpack(out_q_fus.view(torch.int32), assumed_align=16),
            from_dlpack(out_m_spl.view(torch.int32), assumed_align=16),
            from_dlpack(f32_pairs, assumed_align=16),
            int(out_cvt.data_ptr()),
            u16_all.numel() // 2,
            f32_pairs.numel() // 2,
        )
        r67_fn = cute.compile(Fp16Round067OpsProbe(), *r67_args, stream)
        r67_fn(*r67_args, stream)
        torch.cuda.synchronize()
        m_ref_u = out_m_ref.view(torch.uint16).to(torch.int32).cpu()
        m_fus_u = out_m_fus.view(torch.uint16).to(torch.int32).cpu()
        m_spl_u = out_m_spl.view(torch.uint16).to(torch.int32).cpu()
        q_fus_u = out_q_fus.view(torch.uint16).to(torch.int32).cpu()
        q_ref9_u = f16_out9.flip(0).view(torch.uint16).to(torch.int32).cpu()
        q_in_f = f16_in_q.float().cpu()
        q_ok_mask = (~torch.isnan(q_in_f)) & (q_in_f <= 15.0)
        d_mfus = int((m_fus_u[non_nan] != m_ref_u[non_nan]).sum().item())
        d_mspl = int((m_spl_u[non_nan] != m_ref_u[non_nan]).sum().item())
        d_qfus = int((q_fus_u[q_ok_mask] != q_ref9_u[q_ok_mask]).sum().item())
        cvt_want = f32_pairs.to(torch.float16).view(torch.uint16).to(torch.int32).cpu()
        cvt_got = out_cvt.view(torch.uint16).to(torch.int32).cpu()
        d_cvt = int((cvt_got != cvt_want).sum().item())
        r67_ok = d_mfus == 0 and d_mspl == 0 and d_qfus == 0 and d_cvt == 0
        out["fp16_r067_ops_probe"] = {
            "mufu_fused_diffs": d_mfus,
            "mufu_split_diffs": d_mspl,
            "quad_fused_diffs": d_qfus,
            "cvt_st32_diffs": d_cvt,
            "passed": r67_ok,
        }
        if not r67_ok:
            raise RuntimeError(f"Fp16Round067OpsProbe failed: {out['fp16_r067_ops_probe']}")
        out_m_early = torch.empty_like(f16_in)
        out_q_early = torch.empty_like(f16_in)
        out_m_base = torch.empty_like(f16_in)
        out_q_base = torch.empty_like(f16_in)
        elect_status = torch.full((1,), -1, dtype=torch.int32, device="cuda")
        r68_args = (
            from_dlpack(f16_in.view(torch.int32), assumed_align=16),
            from_dlpack(f16_in_q.view(torch.int32), assumed_align=16),
            from_dlpack(out_m_early.view(torch.int32), assumed_align=16),
            from_dlpack(out_q_early.view(torch.int32), assumed_align=16),
            from_dlpack(out_m_base.view(torch.int32), assumed_align=16),
            from_dlpack(out_q_base.view(torch.int32), assumed_align=16),
            from_dlpack(elect_status, assumed_align=16),
            u16_all.numel() // 2,
        )
        r68_fn = cute.compile(Fp16Round068OpsProbe(), *r68_args, stream)
        r68_fn(*r68_args, stream)
        torch.cuda.synchronize()
        me_u = out_m_early.view(torch.uint16).to(torch.int32).cpu()
        mb_u = out_m_base.view(torch.uint16).to(torch.int32).cpu()
        qe_u = out_q_early.view(torch.uint16).to(torch.int32).cpu()
        qb_u = out_q_base.view(torch.uint16).to(torch.int32).cpu()
        d_eb_m = int((me_u[non_nan] != mb_u[non_nan]).sum().item())
        d_eb_q = int((qe_u[q_ok_mask] != qb_u[q_ok_mask]).sum().item())
        elect_rc = int(elect_status.item())
        r68_ok = d_eb_m == 0 and d_eb_q == 0 and elect_rc == 0
        out["fp16_r068_ops_probe"] = {
            "early_eb_mufu_diffs": d_eb_m,
            "early_eb_quad_diffs": d_eb_q,
            "elect_status": elect_rc,
            "passed": r68_ok,
        }
        if not r68_ok:
            raise RuntimeError(f"Fp16Round068OpsProbe failed: {out['fp16_r068_ops_probe']}")

        # Round 070 bit-exact probe: fused 2-pair MUFU+quad vs ex2_f16x2 + exp2_quad_9op_fp16x2 across all 65,536 FP16 patterns
        f16_in_m1 = u16_all.roll(137).view(torch.float16).contiguous()
        f16_in_q1 = f16_in_q.view(torch.uint16).roll(541).view(torch.float16).contiguous()
        out_m0_70 = torch.empty_like(f16_in)
        out_q0_70 = torch.empty_like(f16_in)
        out_m1_70 = torch.empty_like(f16_in)
        out_q1_70 = torch.empty_like(f16_in)
        ref_m0_70 = torch.empty_like(f16_in)
        ref_q0_70 = torch.empty_like(f16_in)
        ref_m1_70 = torch.empty_like(f16_in)
        ref_q1_70 = torch.empty_like(f16_in)
        r70_args = (
            from_dlpack(f16_in.view(torch.int32), assumed_align=16),
            from_dlpack(f16_in_q.view(torch.int32), assumed_align=16),
            from_dlpack(f16_in_m1.view(torch.int32), assumed_align=16),
            from_dlpack(f16_in_q1.view(torch.int32), assumed_align=16),
            from_dlpack(out_m0_70.view(torch.int32), assumed_align=16),
            from_dlpack(out_q0_70.view(torch.int32), assumed_align=16),
            from_dlpack(out_m1_70.view(torch.int32), assumed_align=16),
            from_dlpack(out_q1_70.view(torch.int32), assumed_align=16),
            from_dlpack(ref_m0_70.view(torch.int32), assumed_align=16),
            from_dlpack(ref_q0_70.view(torch.int32), assumed_align=16),
            from_dlpack(ref_m1_70.view(torch.int32), assumed_align=16),
            from_dlpack(ref_q1_70.view(torch.int32), assumed_align=16),
            u16_all.numel() // 2,
        )
        r70_fn = cute.compile(Fp16Round070OpsProbe(), *r70_args, stream)
        r70_fn(*r70_args, stream)
        torch.cuda.synchronize()
        m1_in_nn = ~torch.isnan(f16_in_m1.float().cpu())
        q1_in_f = f16_in_q1.float().cpu()
        q1_ok_mask = (~torch.isnan(q1_in_f)) & (q1_in_f <= 15.0)
        d70_m0 = int((out_m0_70.view(torch.uint16).cpu()[non_nan] != ref_m0_70.view(torch.uint16).cpu()[non_nan]).sum().item())
        d70_q0 = int((out_q0_70.view(torch.uint16).cpu()[q_ok_mask] != ref_q0_70.view(torch.uint16).cpu()[q_ok_mask]).sum().item())
        d70_m1 = int((out_m1_70.view(torch.uint16).cpu()[m1_in_nn] != ref_m1_70.view(torch.uint16).cpu()[m1_in_nn]).sum().item())
        d70_q1 = int((out_q1_70.view(torch.uint16).cpu()[q1_ok_mask] != ref_q1_70.view(torch.uint16).cpu()[q1_ok_mask]).sum().item())
        r70_ok = (d70_m0 == 0 and d70_q0 == 0 and d70_m1 == 0 and d70_q1 == 0)
        out["fp16_r070_ops_probe"] = {
            "m0_diffs": d70_m0,
            "q0_diffs": d70_q0,
            "m1_diffs": d70_m1,
            "q1_diffs": d70_q1,
            "passed": r70_ok,
        }
        if not r70_ok:
            raise RuntimeError(f"Fp16Round070OpsProbe failed: {out['fp16_r070_ops_probe']}")
    except Exception as exc:
        out["fp16_exp2_probe"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        raise

    # Bit-exact silicon probes for hoisted 64-bit / 32-bit descriptors & inline-PTX WGMMA (k32, k64 & k128)
    for kc, lo32, psi, sf16, pvf16, sf16s in (
        (32, False, False, False, False, False),
        (64, False, False, False, False, False),
        (128, False, False, False, False, False),
        (64, True, False, False, False, False),
        (64, True, True, False, False, False),
        (64, True, True, True, False, False),
        (64, True, True, True, False, True),
        (64, True, True, True, True, False),
    ):
        key = (
            f"wgmma_desc_probe_k{kc}"
            + ("_lo32" if lo32 else "")
            + ("_psi" if psi else "")
            + ("_sumf16" if sf16 else "")
            + ("_single" if sf16s else "")
            + ("_pvf16" if pvf16 else "")
        )
        try:
            gd = torch.Generator().manual_seed(
                190 + kc + (1000 if lo32 else 0) + (2000 if psi else 0)
                + (4000 if sf16 else 0) + (8000 if pvf16 else 0) + (16000 if sf16s else 0)
            )
            q16 = torch.randint(-2, 3, (64, 32), generator=gd, dtype=torch.int32).to(torch.float16).cuda()
            k16 = torch.randint(-2, 3, (128, 32), generator=gd, dtype=torch.int32).to(torch.float16).cuda()
            v16 = torch.randint(-2, 3, (128, 32), generator=gd, dtype=torch.int32).to(torch.float16).cuda()
            p16 = torch.randint(0, 4, (64, 128), generator=gd, dtype=torch.int32).to(torch.float16).cuda()
            s_gpu = torch.zeros((64, 128), dtype=torch.float16, device="cuda")
            o_gpu = torch.zeros((64, 32), dtype=torch.float32, device="cuda")
            l_gpu = torch.zeros((64,), dtype=torch.float32, device="cuda")
            d_args = (
                from_dlpack(q16, assumed_align=16),
                from_dlpack(k16, assumed_align=16),
                from_dlpack(v16, assumed_align=16),
                from_dlpack(p16, assumed_align=16),
                from_dlpack(s_gpu, assumed_align=16),
                from_dlpack(o_gpu, assumed_align=16),
                from_dlpack(l_gpu, assumed_align=16),
            )
            d_fn = cute.compile(
                WgmmaDescProbe(
                    kc, lo32=lo32, pv_sum_intlv=psi, sum_f16=sf16, pv_f16=pvf16, sum_f16_single=sf16s,
                ),
                *d_args,
                stream,
            )
            d_fn(*d_args, stream)
            torch.cuda.synchronize()
            want_s = torch.matmul(q16.float(), k16.float().t()).to(torch.float16)
            want_o = torch.matmul(p16.float(), v16.float())
            want_l = p16.float().sum(dim=-1)
            max_s = float((s_gpu.float() - want_s.float()).abs().max().item())
            max_o = float((o_gpu - want_o).abs().max().item())
            max_l = float((l_gpu - want_l).abs().max().item())
            d_ok = max_s == 0.0 and max_o == 0.0 and max_l == 0.0
            out[key] = {"max_s_diff": max_s, "max_o_diff": max_o, "max_l_diff": max_l, "passed": d_ok}
            if not d_ok:
                raise RuntimeError(
                    f"WgmmaDescProbe(k={kc}, lo32={lo32}, psi={psi}, sum_f16={sf16}, "
                    f"sum_f16_single={sf16s}, pv_f16={pvf16}) failed: {out[key]}"
                )
        except Exception as exc:
            out[key] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            raise

    # Bit-exact silicon probe for HGMMA.64x32x16.F16.F16.F16 (PV) and HGMMA.64x8x16.F16.F16.F16 (sum_mma)
    try:
        gp = torch.Generator().manual_seed(89)
        p16 = torch.randint(0, 4, (128, 64), generator=gp, dtype=torch.int32).to(torch.float16).cuda()
        v16 = torch.randint(-2, 3, (64, 32), generator=gp, dtype=torch.int32).to(torch.float16).cuda()
        o_f32 = torch.zeros((128, 32), dtype=torch.float32, device="cuda")
        rs_f32 = torch.zeros((128,), dtype=torch.float32, device="cuda")
        pv_args = (
            from_dlpack(p16, assumed_align=16),
            from_dlpack(v16, assumed_align=16),
            from_dlpack(o_f32, assumed_align=16),
            from_dlpack(rs_f32, assumed_align=16),
        )
        pv_fn = cute.compile(Fp16PvFragmentProbe(), *pv_args, stream)
        pv_fn(*pv_args, stream)
        torch.cuda.synchronize()
        want_o = torch.matmul(p16.float(), v16.float())
        want_l = p16.float().sum(dim=-1)
        max_o_diff = float((o_f32 - want_o).abs().max().item())
        max_l_diff = float((rs_f32 - want_l).abs().max().item())
        pv_ok = max_o_diff == 0.0 and max_l_diff == 0.0
        out["fp16_pv_probe"] = {
            "max_o_diff": round(max_o_diff, 6),
            "max_l_diff": round(max_l_diff, 6),
            "passed": pv_ok,
        }
        if not pv_ok:
            raise RuntimeError(f"Fp16PvFragmentProbe failed: {out['fp16_pv_probe']}")
    except Exception as exc:
        out["fp16_pv_probe"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        raise

    # Bit-exact SM90 CTA cluster TMA multicast + dual-phase mbarrier probe (cluster_m in {2, 4})
    for cm in (2, 4):
        pkey = f"cluster_mcast_probe_c{cm}"
        try:
            gc = torch.Generator().manual_seed(610 + cm)
            m_src = torch.randint(-(2**30), 2**30, (2 * 5, 8192), generator=gc, dtype=torch.int32).cuda()
            m_out = torch.zeros((cm * 2,), dtype=torch.int32, device="cuda")
            c_args = (
                from_dlpack(m_src, assumed_align=16),
                from_dlpack(m_out, assumed_align=16),
                int(m_src.data_ptr()),
            )
            c_fn = cute.compile(ClusterMcastProbe(cluster_m=cm, stages=2, steps=5), *c_args, stream)
            c_fn(*c_args, stream)
            torch.cuda.synchronize()
            mism = int(m_out.sum().item())
            c_ok = mism == 0
            out[pkey] = {"mismatches": mism, "passed": c_ok}
            if not c_ok:
                raise RuntimeError(f"ClusterMcastProbe(cluster_m={cm}) failed: {out[pkey]}")
        except Exception as exc:
            out[pkey] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
            raise

    # Measure exact hardware co-resident CTA cluster ceiling and wave-fence timeouts for c2/c4
    occ_out: dict[str, dict] = {}
    try:
        go = torch.Generator().manual_seed(6201)
        band_occ, heads_occ, n_occ, valid_occ = 128, 4, 512, 487
        q_o = torch.randn((band_occ, heads_occ, n_occ, 32), generator=go, dtype=torch.bfloat16).half().cuda()
        k_o = torch.randn((band_occ, heads_occ, n_occ, 32), generator=go, dtype=torch.bfloat16).half().cuda()
        v_o = torch.randn((band_occ, heads_occ, n_occ, 32), generator=go, dtype=torch.bfloat16).half().cuda()
        b_o = torch.randn((heads_occ, n_occ, n_occ), generator=go, dtype=torch.bfloat16).cuda()
        seq_o = torch.arange(n_occ, device="cuda") < valid_occ
        row_o = torch.arange(band_occ, device="cuda") < band_occ - 4
        km_o = row_o[:, None] & seq_o[None, :]
        fm_o = seq_o[:, None] & seq_o[None, :]
        sc_o = 32 ** -0.5
        call_o = sm90_mp.stage_call_fp16(b_o, sc_o, fm_o, backend="triton")
        bits_o = sm90.row_flags(km_o)
        common_occ = dict(
            scale=sc_o, key_chunk=64, quad_pairs=3, row_group=2, q_stages=2, kv_stages=3, b_stages=3,
            q_in_registers=True, no_dep0=True, split_q=True, fast_desc=True, pre_vmax=True,
            opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True,
        )
        out_ref = torch.empty_like(v_o)
        res_ref = sm90_mp.band_attention_fp16(
            q_o, k_o, v_o, call_o["staged"], bits_o, out_ref, **common_occ, cluster_m=1,
        )
        torch.cuda.synchronize()
        if int(res_ref["status"].item()) != 0:
            raise RuntimeError(f"cluster_occupancy_probe c1 ref failed: {int(res_ref['status'].item())}")
        occ_out["c1_ref_timeouts"] = int(res_ref["timeouts"].sum().item())

        out_tmp = torch.empty_like(v_o)
        sweeps = ((2, (57, 56, 54, 49)), (4, (28, 27, 26, 25, 24, 23, 22, 21, 14)))
        for cm, mcs in sweeps:
            n_rg_o = -(-band_occ // 2)
            n_cg_o = -(-n_rg_o // cm)
            c_tiles_o = heads_occ * n_cg_o * (-(-n_occ // 128))
            for mc in mcs:
                rw = sm90_mp.band_attention_fp16(
                    q_o, k_o, v_o, call_o["staged"], bits_o, out_tmp, **common_occ,
                    cluster_m=cm, max_clusters=mc,
                )
                torch.cuda.synchronize()
                if int(rw["status"].item()) != 0:
                    raise RuntimeError(f"cluster_occupancy_probe c{cm}_mc{mc} warmup status!=0")
                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                ev0.record()
                rt = sm90_mp.band_attention_fp16(
                    q_o, k_o, v_o, call_o["staged"], bits_o, out_tmp, **common_occ,
                    cluster_m=cm, max_clusters=mc,
                )
                ev1.record()
                torch.cuda.synchronize()
                st_o = int(rt["status"].item())
                to_o = int(rt["timeouts"].sum().item())
                max_d = float((out_tmp.float() - out_ref.float()).abs().max().item())
                bit_eq = bool(torch.equal(out_tmp, out_ref))
                if st_o != 0 or not bool(torch.isfinite(out_tmp).all()) or max_d >= 1e-3:
                    raise RuntimeError(
                        f"cluster_occupancy_probe c{cm}_mc{mc} failed: st={st_o}, max_d={max_d}"
                    )
                occ_out[f"c{cm}_mc{mc}"] = {
                    "blocks": min(mc, c_tiles_o) * cm,
                    "waves": -(-c_tiles_o // mc),
                    "timeouts": to_o,
                    "ms": round(ev0.elapsed_time(ev1), 3),
                    "bit_exact_vs_c1": bit_eq,
                    "max_diff_vs_c1": round(max_d, 6),
                }
        occ_out["passed"] = True
        out["cluster_occupancy_probe"] = occ_out
        del q_o, k_o, v_o, b_o, seq_o, row_o, km_o, fm_o, call_o, bits_o, out_ref, out_tmp
        torch.cuda.empty_cache()
    except Exception as exc:
        out["cluster_occupancy_probe"] = {"passed": False, "error": f"{type(exc).__name__}: {exc}"}
        raise
    return out


def _check_triton_parity() -> dict:
    res = {}
    g = torch.Generator().manual_seed(909)
    for n in (65, 193, 513):
        bias = torch.randn((4, n, n), generator=g, dtype=torch.bfloat16).cuda()
        kv = (torch.arange(n, device="cuda") < n - 9)
        kv[min(7, n - 1)] = False
        scale = 32 ** -0.5
        fp16_tri = sm90_mp.stage_bias_fp16(bias, scale, kv, backend="triton")
        fp16_ref = sm90_mp.stage_bias_fp16(bias, scale, kv, backend="torch")
        if not torch.equal(fp16_tri, fp16_ref):
            raise RuntimeError(f"stage_bias_fp16 Triton parity mismatch at n={n}")
        for kc in (32, 64):
            for bd in ("fp32", "bf16"):
                st_tri = sm90_i8.stage_bias_log2(bias, kv, bias_dtype=bd, key_chunk=kc, backend="triton")
                st_ref = sm90_i8.stage_bias_log2(bias, kv, bias_dtype=bd, key_chunk=kc, backend="torch")
                if not torch.equal(st_tri, st_ref):
                    finite = torch.isfinite(st_tri) & torch.isfinite(st_ref)
                    max_d = float((st_tri[finite].float() - st_ref[finite].float()).abs().max()) if finite.any() else 0.0
                    if not torch.equal(torch.isneginf(st_tri), torch.isneginf(st_ref)) or max_d > 1e-5:
                        raise RuntimeError(f"stage_bias_log2 mismatch n={n} kc={kc} bd={bd}: max_d={max_d}")
                sf_tri = sm90_f8.stage_bias_fp8(bias, scale, kv, bias_dtype=bd, key_chunk=kc, backend="triton")
                sf_ref = sm90_f8.stage_bias_fp8(bias, scale, kv, bias_dtype=bd, key_chunk=kc, backend="torch")
                if not torch.equal(sf_tri, sf_ref):
                    finite = torch.isfinite(sf_tri) & torch.isfinite(sf_ref)
                    max_d = float((sf_tri[finite].float() - sf_ref[finite].float()).abs().max()) if finite.any() else 0.0
                    if not torch.equal(torch.isneginf(sf_tri), torch.isneginf(sf_ref)) or max_d > 1e-3:
                        raise RuntimeError(f"stage_bias_fp8 mismatch n={n} kc={kc} bd={bd}: max_d={max_d}")
            u8_tri = sm90_mp.stage_bias_u8_mp(bias, scale, kv, key_chunk=kc, backend="triton")
            u8_ref = sm90_mp.stage_bias_u8_mp(bias, scale, kv, key_chunk=kc, backend="torch")
            # Check exact trailer params (base, neg_step256) and per-byte code diff <= 1 (half-way tie rounding).
            par_tri = u8_tri.view(torch.float32)[..., sm90_mp.U8_CODE_WORDS:]
            par_ref = u8_ref.view(torch.float32)[..., sm90_mp.U8_CODE_WORDS:]
            par_rel = float(((par_tri - par_ref).abs() / par_ref.abs().clamp_min(1e-6)).max().item())
            c_tri = u8_tri[..., :sm90_mp.U8_CODE_WORDS].view(torch.uint8).int()
            c_ref = u8_ref[..., :sm90_mp.U8_CODE_WORDS].view(torch.uint8).int()
            c_diff = int((c_tri - c_ref).abs().max().item())
            if par_rel > 1e-4 or c_diff > 1:
                raise RuntimeError(f"stage_bias_u8_mp mismatch n={n} kc={kc}: par_rel={par_rel} c_diff={c_diff}")

        q = torch.randn((7, 4, n, 32), generator=g, dtype=torch.bfloat16).cuda()
        k = torch.randn((7, 4, n, 32), generator=g, dtype=torch.bfloat16).cuda()
        # Verify 2D parallel INT8 pack parity (including Q_GROUP=1/64, K_GROUP=32/64)
        for qg in (1, 64):
            for kc in (32, 64):
                for bal, km in ((True, True), (False, False)):
                    p_tri = sm90_i8.pack_qk_int8(q, k, kv, scale=scale, q_group=qg, k_group=kc, balance=bal, k_mean=km, backend="triton")
                    p_ref = sm90_i8.pack_qk_int8(q, k, kv, scale=scale, q_group=qg, k_group=kc, balance=bal, k_mean=km, backend="torch")
                    q_diff = int((p_tri["q_i8"].int() - p_ref["q_i8"].int()).abs().max().item())
                    k_diff = int((p_tri["k_i8"].int() - p_ref["k_i8"].int()).abs().max().item())
                    qs_rel = float(((p_tri["q_scales_log2"] - p_ref["q_scales_log2"]).abs() / p_ref["q_scales_log2"].abs().clamp_min(1e-12)).max().item())
                    ks_rel = float(((p_tri["k_scales"] - p_ref["k_scales"]).abs() / p_ref["k_scales"].abs().clamp_min(1e-12)).max().item())
                    if q_diff > 1 or k_diff > 1 or qs_rel > 1e-4 or ks_rel > 1e-4:
                        raise RuntimeError(f"pack_qk_int8 2D parity failed n={n} qg={qg} kc={kc} bal={bal}: q={q_diff} k={k_diff} qs={qs_rel} ks={ks_rel}")
        # Verify FP8 pack parity
        pf_tri = sm90_f8.pack_qk_fp8(q, k, kv, backend="triton")
        pf_ref = sm90_f8.pack_qk_fp8(q, k, kv, backend="torch")
        if not (torch.equal(pf_tri["q_f8"].view(torch.uint8), pf_ref["q_f8"].view(torch.uint8))
                and torch.equal(pf_tri["k_f8"].view(torch.uint8), pf_ref["k_f8"].view(torch.uint8))):
            raise RuntimeError(f"pack_qk_fp8 parity failed at n={n}")
        # Verify INT8 per-channel transposed V pack parity
        v_t = torch.randn((7, 4, n, 32), generator=g, dtype=torch.bfloat16).cuda()
        pv_tri = sm90_mp.pack_v_int8(v_t, kv, backend="triton")
        pv_ref = sm90_mp.pack_v_int8(v_t, kv, backend="torch")
        vd = int((pv_tri["v_t_i8"].int() - pv_ref["v_t_i8"].int()).abs().max().item())
        vs_rel = float(((pv_tri["v_scale"] - pv_ref["v_scale"]).abs() / pv_ref["v_scale"].abs().clamp_min(1e-12)).max().item())
        if vd > 1 or vs_rel > 1e-5:
            raise RuntimeError(f"pack_v_int8 parity failed at n={n}: vd={vd} vs_rel={vs_rel}")
        res[f"n{n}"] = "ok"
    return res


def run_verify(out_dir: Path, variant_names: list[str]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {"stage": "verify", "gpu": _gpu_info()}
    report["fragment_probes"] = _check_fragment_probes()
    print("[verify] Fragment probes PASSED:", report["fragment_probes"])
    report["triton_parity"] = _check_triton_parity()
    print("[verify] Triton 2D stage/pack parity (INT8 + FP8) PASSED")

    test_shapes = [
        ("smallest_65_b7", 65, 53, 7, True),
        ("tail_193_b37", 193, 171, 37, True),
        ("real_like_444_b128", 444, 411, 128, True),
        ("medium_512_b128", 512, 487, 128, True),
    ]
    report["variants"] = {}
    for vname in variant_names:
        vcfg = VARIANTS[vname]
        if isinstance(vcfg, Fp8Variant):
            smem_b = sm90_f8.attention_fp8_smem_bytes(
                key_chunk=vcfg.key_chunk, bias_dtype=vcfg.bias_dtype, bias_per_step=vcfg.bias_per_step
            )
        elif isinstance(vcfg, Fp16Variant):
            smem_b = sm90_mp.attention_fp16_smem_bytes(
                row_group=vcfg.row_group, q_stages=vcfg.q_stages, k_stages=vcfg.k_stages, kv_stages=vcfg.kv_stages,
                b_stages=vcfg.b_stages, q_in_registers=vcfg.q_in_registers,
                use_sum_mma=vcfg.use_sum_mma, bias_step_64=vcfg.bias_step_64,
                split_q=vcfg.split_q, pv_smem_o=vcfg.pv_smem_o,
                cluster_m=vcfg.cluster_m,
            )
        elif isinstance(vcfg, MpVariant):
            smem_b = sm90_mp.attention_mp_smem_bytes(
                key_chunk=vcfg.key_chunk, bias_mode=vcfg.bias_mode, b_stages=vcfg.b_stages,
                q_stages=vcfg.q_stages, pv_mode=vcfg.pv_mode, row_group=vcfg.row_group,
                use_sum_mma=vcfg.use_sum_mma,
            )
        else:
            smem_b = sm90_i8.attention_int8_smem_bytes(
                key_chunk=vcfg.key_chunk, bias_dtype=vcfg.bias_dtype, bias_per_step=vcfg.bias_per_step
            )
        v_res = {"config": vcfg.__dict__, "smem_bytes": smem_b, "cases": {}}
        artifacts_done = False
        depbar0_by_case: dict[str, int | None] = {}
        for cname, n, valid_n, band, rank1 in test_shapes:
            g = torch.Generator().manual_seed(1000 + n + band)
            ch_q = torch.ones(32)
            ch_k = torch.ones(32)
            ch_q[:8] = 6.0
            ch_k[:8] = 1.0 / 6.0
            ch_q[8:16] = 1.0 / 6.0
            ch_k[8:16] = 6.0
            q = (torch.randn((band, 4, n, 32), generator=g) * ch_q).bfloat16().cuda()
            k = (torch.randn((band, 4, n, 32), generator=g) * ch_k).bfloat16().cuda()
            v = torch.randn((band, 4, n, 32), generator=g, dtype=torch.bfloat16).cuda()
            bias = torch.randn((4, n, n), generator=g, dtype=torch.bfloat16).cuda()
            seq_valid = torch.arange(n, device="cuda") < valid_n
            row_valid = torch.arange(band, device="cuda") < max(1, band - 2)
            key_mask = row_valid[:, None] & seq_valid[None, :]
            full_mask = seq_valid[:, None] & seq_valid[None, :]
            scale = 32 ** -0.5

            out1 = torch.empty_like(v)
            out2 = torch.empty_like(v)
            if isinstance(vcfg, Fp8Variant):
                call = sm90_f8.stage_call_fp8(
                    bias, scale, full_mask if rank1 else None, bias_dtype=vcfg.bias_dtype,
                    key_chunk=vcfg.key_chunk, fold_mask=rank1, backend="triton",
                )
                packed = sm90_f8.pack_qk_fp8(q, k, call["seq_valid"], backend="triton")
                bits = sm90.row_flags(key_mask) if call["fold"] else sm90.chunk_key_bits(key_mask)
                r1 = sm90_f8.band_attention_fp8(
                    packed["q_f8"], packed["k_f8"], v, call["staged"], bits, out1, scale=scale,
                    key_chunk=vcfg.key_chunk, bias_dtype=vcfg.bias_dtype, fold=call["fold"],
                    q_in_registers=vcfg.q_in_registers, in_flight=vcfg.in_flight,
                    bias_per_step=vcfg.bias_per_step, exp2_mode=vcfg.exp2_mode, reg_rowsum=vcfg.reg_rowsum,
                    return_compiled=True,
                )
                r2 = sm90_f8.band_attention_fp8(
                    packed["q_f8"], packed["k_f8"], v, call["staged"], bits, out2, scale=scale,
                    key_chunk=vcfg.key_chunk, bias_dtype=vcfg.bias_dtype, fold=call["fold"],
                    q_in_registers=vcfg.q_in_registers, in_flight=vcfg.in_flight,
                    bias_per_step=vcfg.bias_per_step, exp2_mode=vcfg.exp2_mode, reg_rowsum=vcfg.reg_rowsum,
                )
                torch.cuda.synchronize()
                unstaged = sm90_i8.unstage_bias_log2(call["staged"], n, key_chunk=vcfg.key_chunk)
                ref_lp = sm90_f8.reference_fp8_attention(
                    packed["q_f8"], packed["k_f8"], v, unstaged, key_mask, scale=scale, key_chunk=vcfg.key_chunk,
                )
            elif isinstance(vcfg, Fp16Variant):
                qf, kf, vf = q.to(torch.float16), k.to(torch.float16), v.to(torch.float16)
                out1 = torch.empty_like(vf)
                out2 = torch.empty_like(vf)
                call = sm90_mp.stage_call_fp16(bias, scale, full_mask, backend="triton")
                bits = sm90.row_flags(key_mask)
                r1 = sm90_mp.band_attention_fp16(
                    qf, kf, vf, call["staged"], bits, out1, scale=scale,
                    key_chunk=vcfg.key_chunk, quad_pairs=vcfg.quad_pairs, row_group=vcfg.row_group,
                    q_stages=vcfg.q_stages, k_stages=vcfg.k_stages, kv_stages=vcfg.kv_stages, b_stages=vcfg.b_stages,
                    q_in_registers=vcfg.q_in_registers, preload_bias=vcfg.preload_bias,
                    early_b_load=vcfg.early_b_load, no_dep0=vcfg.no_dep0, dbl_s=vcfg.dbl_s,
                    split_pv=vcfg.split_pv, split_pv_v2=vcfg.split_pv_v2,
                    sched_fence=vcfg.sched_fence, bias_step_64=vcfg.bias_step_64,
                    diag_order=vcfg.diag_order, diag_keys=vcfg.diag_keys,
                    use_sum_mma=vcfg.use_sum_mma, interleave_quad=vcfg.interleave_quad,
                    half_pp=vcfg.half_pp, inplace_sp=vcfg.inplace_sp, split_q=vcfg.split_q,
                    pv_fp16_flush=vcfg.pv_fp16_flush, pv_smem_o=vcfg.pv_smem_o,
                    fast_desc=vcfg.fast_desc, pre_vmax=vcfg.pre_vmax,
                    quad_iadd3=vcfg.quad_iadd3, opt_loop=vcfg.opt_loop,
                    ping_pong=vcfg.ping_pong, preload_c1_bias=vcfg.preload_c1_bias,
                    preload_all_bias=vcfg.preload_all_bias, early_trywait=vcfg.early_trywait,
                    preload_c0_mid=vcfg.preload_c0_mid, lo32_loop=vcfg.lo32_loop,
                    quad_iadd3_imm=vcfg.quad_iadd3_imm, init_stagger=vcfg.init_stagger,
                    early_b_rel=vcfg.early_b_rel, preload_c0_ebr=vcfg.preload_c0_ebr,
                    interleave_vmax=vcfg.interleave_vmax,
                    pv_sum_intlv=vcfg.pv_sum_intlv, htw_p0=vcfg.htw_p0, spec_mufu=vcfg.spec_mufu,
                    spec_mufu_lr=vcfg.spec_mufu_lr, mid_b_rel=vcfg.mid_b_rel, split_kv_tw=vcfg.split_kv_tw,
                    vec_epilogue=vcfg.vec_epilogue, split_mufu=vcfg.split_mufu,
                    late_b_tw=vcfg.late_b_tw, sum_f16=vcfg.sum_f16,
                    uniform_reg_free=vcfg.uniform_reg_free, early_eb=vcfg.early_eb, pv_f16_lo=vcfg.pv_f16_lo,
                    epilogue_recompute=vcfg.epilogue_recompute, sum_f16_single=vcfg.sum_f16_single,
                    mufu_sched_barrier=vcfg.mufu_sched_barrier,
                    ping_pong_v2=vcfg.ping_pong_v2, split_mufu_v4=vcfg.split_mufu_v4,
                    cluster_m=vcfg.cluster_m, max_clusters=vcfg.max_clusters,
                    order=vcfg.order,
                    return_compiled=True,
                )
                r2 = sm90_mp.band_attention_fp16(
                    qf, kf, vf, call["staged"], bits, out2, scale=scale,
                    key_chunk=vcfg.key_chunk, quad_pairs=vcfg.quad_pairs, row_group=vcfg.row_group,
                    q_stages=vcfg.q_stages, k_stages=vcfg.k_stages, kv_stages=vcfg.kv_stages, b_stages=vcfg.b_stages,
                    q_in_registers=vcfg.q_in_registers, preload_bias=vcfg.preload_bias,
                    early_b_load=vcfg.early_b_load, no_dep0=vcfg.no_dep0, dbl_s=vcfg.dbl_s,
                    split_pv=vcfg.split_pv, split_pv_v2=vcfg.split_pv_v2,
                    sched_fence=vcfg.sched_fence, bias_step_64=vcfg.bias_step_64,
                    diag_order=vcfg.diag_order, diag_keys=vcfg.diag_keys,
                    use_sum_mma=vcfg.use_sum_mma, interleave_quad=vcfg.interleave_quad,
                    half_pp=vcfg.half_pp, inplace_sp=vcfg.inplace_sp, split_q=vcfg.split_q,
                    pv_fp16_flush=vcfg.pv_fp16_flush, pv_smem_o=vcfg.pv_smem_o,
                    fast_desc=vcfg.fast_desc, pre_vmax=vcfg.pre_vmax,
                    quad_iadd3=vcfg.quad_iadd3, opt_loop=vcfg.opt_loop,
                    ping_pong=vcfg.ping_pong, preload_c1_bias=vcfg.preload_c1_bias,
                    preload_all_bias=vcfg.preload_all_bias, early_trywait=vcfg.early_trywait,
                    preload_c0_mid=vcfg.preload_c0_mid, lo32_loop=vcfg.lo32_loop,
                    quad_iadd3_imm=vcfg.quad_iadd3_imm, init_stagger=vcfg.init_stagger,
                    early_b_rel=vcfg.early_b_rel, preload_c0_ebr=vcfg.preload_c0_ebr,
                    interleave_vmax=vcfg.interleave_vmax,
                    pv_sum_intlv=vcfg.pv_sum_intlv, htw_p0=vcfg.htw_p0, spec_mufu=vcfg.spec_mufu,
                    spec_mufu_lr=vcfg.spec_mufu_lr, mid_b_rel=vcfg.mid_b_rel, split_kv_tw=vcfg.split_kv_tw,
                    vec_epilogue=vcfg.vec_epilogue, split_mufu=vcfg.split_mufu,
                    late_b_tw=vcfg.late_b_tw, sum_f16=vcfg.sum_f16,
                    uniform_reg_free=vcfg.uniform_reg_free, early_eb=vcfg.early_eb, pv_f16_lo=vcfg.pv_f16_lo,
                    epilogue_recompute=vcfg.epilogue_recompute, sum_f16_single=vcfg.sum_f16_single,
                    mufu_sched_barrier=vcfg.mufu_sched_barrier,
                    ping_pong_v2=vcfg.ping_pong_v2, split_mufu_v4=vcfg.split_mufu_v4,
                    cluster_m=vcfg.cluster_m, max_clusters=vcfg.max_clusters,
                    order=vcfg.order,
                )
                torch.cuda.synchronize()
                unstaged = sm90_mp.unstage_bias_fp16(call["staged"], n)
                ref_lp = sm90_mp.reference_fp16_attention(
                    qf, kf, vf, unstaged, key_mask, scale=scale, key_chunk=vcfg.key_chunk,
                )
            elif isinstance(vcfg, MpVariant):
                call = sm90_mp.stage_call_mp(
                    bias, scale, full_mask, bias_mode=vcfg.bias_mode, key_chunk=vcfg.key_chunk, backend="triton",
                )
                bits = sm90.row_flags(key_mask)
                if vcfg.pv_mode == "i8":
                    pv_p = sm90_mp.pack_v_int8(v, call["seq_valid"], backend="triton")
                    r1 = sm90_mp.band_attention_mp_i8pv(
                        q, k, pv_p["v_t_i8"], pv_p["v_scale"], call["staged"], bits,
                        call["key_in_bits"], call["key_val_bits"], out1, scale=scale,
                        key_chunk=vcfg.key_chunk, bias_mode=vcfg.bias_mode, q_in_registers=vcfg.q_in_registers,
                        b_stages=vcfg.b_stages, q_stages=vcfg.q_stages, order=vcfg.order,
                        return_compiled=True,
                    )
                    r2 = sm90_mp.band_attention_mp_i8pv(
                        q, k, pv_p["v_t_i8"], pv_p["v_scale"], call["staged"], bits,
                        call["key_in_bits"], call["key_val_bits"], out2, scale=scale,
                        key_chunk=vcfg.key_chunk, bias_mode=vcfg.bias_mode, q_in_registers=vcfg.q_in_registers,
                        b_stages=vcfg.b_stages, q_stages=vcfg.q_stages, order=vcfg.order,
                    )
                else:
                    r1 = sm90_mp.band_attention_mp(
                        q, k, v, call["staged"], bits, call["key_in_bits"], call["key_val_bits"], out1, scale=scale,
                        key_chunk=vcfg.key_chunk, bias_mode=vcfg.bias_mode, q_in_registers=vcfg.q_in_registers,
                        b_stages=vcfg.b_stages, q_stages=vcfg.q_stages, p_split=vcfg.p_split,
                        row_group=vcfg.row_group, use_sum_mma=vcfg.use_sum_mma,
                        fused_vote=vcfg.fused_vote, dbl_p=vcfg.dbl_p, raw_max=vcfg.raw_max,
                        poly_div=vcfg.poly_div, fast_wait=vcfg.fast_wait, spec_max=vcfg.spec_max,
                        spec_pp=vcfg.spec_pp, spec_df=vcfg.spec_df, inplace_acc=vcfg.inplace_acc,
                        pre_ex2=vcfg.pre_ex2, vote_before_wait=vcfg.vote_before_wait,
                        order=vcfg.order, return_compiled=True,
                    )
                    r2 = sm90_mp.band_attention_mp(
                        q, k, v, call["staged"], bits, call["key_in_bits"], call["key_val_bits"], out2, scale=scale,
                        key_chunk=vcfg.key_chunk, bias_mode=vcfg.bias_mode, q_in_registers=vcfg.q_in_registers,
                        b_stages=vcfg.b_stages, q_stages=vcfg.q_stages, p_split=vcfg.p_split,
                        row_group=vcfg.row_group, use_sum_mma=vcfg.use_sum_mma,
                        fused_vote=vcfg.fused_vote, dbl_p=vcfg.dbl_p, raw_max=vcfg.raw_max,
                        poly_div=vcfg.poly_div, fast_wait=vcfg.fast_wait, spec_max=vcfg.spec_max,
                        spec_pp=vcfg.spec_pp, spec_df=vcfg.spec_df, inplace_acc=vcfg.inplace_acc,
                        pre_ex2=vcfg.pre_ex2, vote_before_wait=vcfg.vote_before_wait, order=vcfg.order,
                    )
                torch.cuda.synchronize()
                if vcfg.bias_mode == "u8":
                    unstaged = sm90_mp.unstage_bias_u8_mp(call["staged"], n, call["seq_valid"], key_chunk=vcfg.key_chunk)
                else:
                    unstaged = sm90_i8.unstage_bias_log2(call["staged"], n, key_chunk=vcfg.key_chunk)
                if vcfg.pv_mode == "i8":
                    ref_lp = sm90_mp.reference_mp_i8pv_attention(
                        q, k, pv_p["v_t_i8"], pv_p["v_scale"], unstaged, key_mask, scale=scale, key_chunk=vcfg.key_chunk,
                    )
                else:
                    ref_lp = sm90_mp.reference_mp_attention(
                        q, k, v, unstaged, key_mask, scale=scale, key_chunk=vcfg.key_chunk,
                    )
            else:
                call = sm90_i8.stage_call_int8(
                    bias, full_mask if rank1 else None, bias_dtype=vcfg.bias_dtype,
                    key_chunk=vcfg.key_chunk, fold_mask=rank1, backend="triton",
                )
                packed = sm90_i8.pack_qk_int8(
                    q, k, call["seq_valid"], scale=scale, q_group=vcfg.q_group,
                    k_group=vcfg.key_chunk, balance=vcfg.balance, k_mean=vcfg.k_mean, backend="triton",
                )
                bits = sm90.row_flags(key_mask) if call["fold"] else sm90.chunk_key_bits(key_mask)
                r1 = sm90_i8.band_attention_int8(
                    packed["q_i8"], packed["k_i8"], v, packed["q_scales_log2"], packed["k_scales"],
                    call["staged"], bits, out1, q_group=vcfg.q_group, key_chunk=vcfg.key_chunk,
                    bias_dtype=vcfg.bias_dtype, fold=call["fold"], q_in_registers=vcfg.q_in_registers,
                    in_flight=vcfg.in_flight, overlap_bias=vcfg.overlap_bias,
                    bias_per_step=vcfg.bias_per_step, exp2_mode=vcfg.exp2_mode, reg_rowsum=vcfg.reg_rowsum,
                    return_compiled=True,
                )
                r2 = sm90_i8.band_attention_int8(
                    packed["q_i8"], packed["k_i8"], v, packed["q_scales_log2"], packed["k_scales"],
                    call["staged"], bits, out2, q_group=vcfg.q_group, key_chunk=vcfg.key_chunk,
                    bias_dtype=vcfg.bias_dtype, fold=call["fold"], q_in_registers=vcfg.q_in_registers,
                    in_flight=vcfg.in_flight, overlap_bias=vcfg.overlap_bias,
                    bias_per_step=vcfg.bias_per_step, exp2_mode=vcfg.exp2_mode, reg_rowsum=vcfg.reg_rowsum,
                )
                torch.cuda.synchronize()
                bias_log2 = sm90_i8.unstage_bias_log2(call["staged"], n, key_chunk=vcfg.key_chunk)
                # Sub-by-sub k64 runs 32-key online softmax with 64-key K scales.
                ref_kc = 32 if vcfg.key_chunk == 64 else vcfg.key_chunk
                ref_lp = sm90_i8.reference_int8_attention(
                    packed["q_i8"], packed["k_i8"], v, packed["q_scales_log2"], packed["k_scales"],
                    bias_log2, key_mask, q_group=vcfg.q_group, k_group=vcfg.key_chunk, key_chunk=ref_kc,
                )

            case_bin = _inspect_compiled(r1["compiled"], out_dir, vname, vcfg.family, keep_files=not artifacts_done)
            sass_text = case_bin.pop("_sass_text", None)
            ptxas_log = case_bin.pop("_ptxas_log", None)
            if not artifacts_done:
                v_res["binary"] = case_bin
                artifacts_done = True
            else:
                if sass_text is not None and case_bin.get("sass_depbar0") != v_res["binary"].get("sass_depbar0"):
                    (out_dir / f"{vname}_{cname}.sass").write_text(sass_text)
                if ptxas_log is not None and (
                    case_bin.get("sass_depbar0") != v_res["binary"].get("sass_depbar0")
                    or case_bin.get("ptxas_serial") != v_res["binary"].get("ptxas_serial")
                ):
                    (out_dir / f"{vname}_{cname}.ptxas.log").write_text(ptxas_log)
            depbar0_by_case[cname] = case_bin.get("sass_depbar0")

            wait_fail = int(r1["status"].item()) + int(r2["status"].item())
            to_cnt = (
                (int(r1["timeouts"].sum().item()) if "timeouts" in r1 else 0)
                + (int(r2["timeouts"].sum().item()) if "timeouts" in r2 else 0)
            )
            deterministic = bool(torch.equal(out1, out2))
            finite = bool(torch.isfinite(out1).all())

            diff_lp = (out1[row_valid, :, :valid_n].float() - ref_lp[row_valid, :, :valid_n].float()).abs()
            max_lp_diff = float(diff_lp.max().item())
            mean_lp_diff = float(diff_lp.mean().item())

            m_rows = min(4, int(row_valid.sum().item()))
            ref_f32 = reference_attention(
                q[:m_rows].float(), k[:m_rows].float(), v[:m_rows].float(),
                bias=bias[None].float(), key_mask=key_mask[:m_rows], mask_mode="where",
            )
            diff_f32 = (out1[:m_rows, :, :valid_n].float() - ref_f32[:, :, :valid_n]).abs()
            max_f32_diff = float(diff_f32.max().item())
            mean_f32_diff = float(diff_f32.mean().item())

            case_ok = (wait_fail == 0 and deterministic and finite and max_lp_diff < 0.05)
            v_res["cases"][cname] = {
                "wait_failures": wait_fail,
                "timeouts": to_cnt,
                "deterministic": deterministic,
                "finite": finite,
                "max_diff_vs_ref_lp": round(max_lp_diff, 6),
                "mean_diff_vs_ref_lp": round(mean_lp_diff, 6),
                "max_diff_vs_ref_f32": round(max_f32_diff, 6),
                "mean_diff_vs_ref_f32": round(mean_f32_diff, 6),
                "sass_depbar0": case_bin.get("sass_depbar0"),
                "ptxas_regs": case_bin.get("ptxas_regs"),
                "ptxas_serial": case_bin.get("ptxas_serial"),
                "ptxas_wgmma_warnings": case_bin.get("ptxas_wgmma_warnings"),
                "passed": case_ok,
            }
            w_str = f" warn={case_bin.get('ptxas_wgmma_warnings')}" if case_bin.get("ptxas_wgmma_warnings") else ""
            print(f"  [{vname}] {cname}: ok={case_ok} det={deterministic} waits={wait_fail} to={to_cnt} "
                  f"dep0={case_bin.get('sass_depbar0')} ptxas_regs={case_bin.get('ptxas_regs')} "
                  f"serial={case_bin.get('ptxas_serial')}{w_str} "
                  f"vs_ref={max_lp_diff:.5f} (mean {mean_lp_diff:.5f}) vs_f32={max_f32_diff:.4f}")
        v_res["binary"]["depbar0_by_case"] = depbar0_by_case
        dep_vals = [d for d in depbar0_by_case.values() if d is not None]
        v_res["binary"]["max_sass_depbar0"] = max(dep_vals) if dep_vals else None
        mma_ok = v_res["binary"]["ptx_mma_matches"] > 0 and (
            vcfg.family != "mp_i8pv" or v_res["binary"]["ptx_i8pv_matches"] > 0
        )
        v_res["passed"] = all(c["passed"] for c in v_res["cases"].values()) and mma_ok
        report["variants"][vname] = v_res
        print(f"[verify] {vname}: passed={v_res['passed']} binary={v_res['binary']}")

    (out_dir / "verify.json").write_text(json.dumps(report, indent=2) + "\n")
    if not all(v["passed"] for v in report["variants"].values()):
        raise RuntimeError("One or more variants failed verification!")
    return report


class LowPrecOpAdapter:
    """Adapter executing full triangle-attention operation for Int8Variant, Fp8Variant, MpVariant, or Fp16Variant."""

    def __init__(self, cfg: Int8Variant | Fp8Variant | MpVariant | Fp16Variant):
        self.cfg = cfg
        self.name = cfg.name
        self.breakdown_ms: dict[str, list[float]] = {"stage_bias": [], "pack_qk": [], "attn_kernel": []}
        self._statuses: list[torch.Tensor] = []
        self._timeouts: list[torch.Tensor] = []
        self.timeout_total: int = 0

    def check_status(self) -> int:
        bad = sum(int(s.item()) for s in self._statuses)
        self._statuses.clear()
        to = sum(int(t.sum().item()) for t in self._timeouts)
        self._timeouts.clear()
        self.timeout_total += to
        if bad != 0:
            raise RuntimeError(f"{self.name}: {bad} band wait failure(s)")
        return to

    def run_operation(
        self,
        act: torch.Tensor,
        pair_mask: torch.Tensor,
        w: TriangleAttentionWeights,
        *,
        transpose: bool,
        band_rows: int = 128,
        record_breakdown: bool = False,
    ) -> torch.Tensor:
        n = act.shape[0]
        heads = w.num_heads
        hd = w.q.shape[1]
        dim = hd // heads
        scale = dim ** -0.5
        dtype = act.dtype
        is_fp16 = isinstance(self.cfg, Fp16Variant)
        w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
        w_out = w.output.to(torch.float16).contiguous() if is_fp16 else w.output.to(dtype)
        key_mask = pair_mask.transpose(0, 1).to(torch.bool)

        bias = torch.empty((heads, n, n), device=act.device, dtype=dtype)
        layer_norm_linear(act, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
                          fast_variance=True, backend="triton")

        if record_breakdown:
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record()
        if isinstance(self.cfg, Fp8Variant):
            call = sm90_f8.stage_call_fp8(
                bias, scale, key_mask, bias_dtype=self.cfg.bias_dtype, key_chunk=self.cfg.key_chunk,
                fold_mask=True, backend="triton",
            )
        elif is_fp16:
            call = sm90_mp.stage_call_fp16(bias, scale, key_mask, backend="triton")
        elif isinstance(self.cfg, MpVariant):
            call = sm90_mp.stage_call_mp(
                bias, scale, key_mask, bias_mode=self.cfg.bias_mode, key_chunk=self.cfg.key_chunk, backend="triton",
            )
        else:
            call = sm90_i8.stage_call_int8(
                bias, key_mask, bias_dtype=self.cfg.bias_dtype, key_chunk=self.cfg.key_chunk,
                fold_mask=True, backend="triton",
            )
        if record_breakdown:
            e1.record()
            torch.cuda.synchronize()
            self.breakdown_ms["stage_bias"].append(e0.elapsed_time(e1))
        # Release un-staged bias immediately so peak memory stays below FP32-staged baseline.
        del bias
        all_bits = sm90.row_flags(key_mask) if call.get("fold", True) else None

        pack_total = 0.0
        kern_total = 0.0
        for r0 in range(0, n, band_rows):
            band = min(band_rows, n - r0)
            rows = act[:, r0:r0 + band] if transpose else act[r0:r0 + band]
            out_dtype = torch.float16 if is_fp16 else dtype
            proj = layer_norm_linear(
                rows, w.norm_scale, w.norm_offset, w_qkvg,
                out=(torch.empty((*rows.shape[:2], 4 * hd), device=rows.device, dtype=torch.float16) if is_fp16 else None),
                fast_variance=True, backend="triton",
            )
            q, k, v, gate = proj.split(hd, dim=-1)
            out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=out_dtype)

            def by_head(t):
                t = t.unflatten(-1, (heads, dim))
                return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

            qh, kh, vh, oh = by_head(q), by_head(k), by_head(v), by_head(out)
            bits = all_bits[r0:r0 + band] if all_bits is not None else sm90.chunk_key_bits(key_mask[r0:r0 + band])
            packed = None

            if record_breakdown:
                ep0, ep1, ek1 = (torch.cuda.Event(enable_timing=True) for _ in range(3))
                ep0.record()
            if isinstance(self.cfg, Fp8Variant):
                packed = sm90_f8.pack_qk_fp8(qh, kh, call["seq_valid"], backend="triton")
                if record_breakdown:
                    ep1.record()
                res = sm90_f8.band_attention_fp8(
                    packed["q_f8"], packed["k_f8"], vh, call["staged"], bits, oh, scale=scale,
                    key_chunk=self.cfg.key_chunk, bias_dtype=self.cfg.bias_dtype, fold=call["fold"],
                    q_in_registers=self.cfg.q_in_registers, in_flight=self.cfg.in_flight,
                    bias_per_step=self.cfg.bias_per_step, exp2_mode=self.cfg.exp2_mode,
                    reg_rowsum=self.cfg.reg_rowsum,
                )
            elif is_fp16:
                if record_breakdown:
                    ep1.record()
                res = sm90_mp.band_attention_fp16(
                    qh, kh, vh, call["staged"], bits, oh, scale=scale,
                    key_chunk=self.cfg.key_chunk, quad_pairs=self.cfg.quad_pairs, row_group=self.cfg.row_group,
                    q_stages=self.cfg.q_stages, k_stages=self.cfg.k_stages, kv_stages=self.cfg.kv_stages, b_stages=self.cfg.b_stages,
                    q_in_registers=self.cfg.q_in_registers, preload_bias=self.cfg.preload_bias,
                    early_b_load=self.cfg.early_b_load, no_dep0=self.cfg.no_dep0, dbl_s=self.cfg.dbl_s,
                    split_pv=self.cfg.split_pv, split_pv_v2=self.cfg.split_pv_v2,
                    sched_fence=self.cfg.sched_fence, bias_step_64=self.cfg.bias_step_64,
                    diag_order=self.cfg.diag_order, diag_keys=self.cfg.diag_keys,
                    use_sum_mma=self.cfg.use_sum_mma, interleave_quad=self.cfg.interleave_quad,
                    half_pp=self.cfg.half_pp, inplace_sp=self.cfg.inplace_sp, split_q=self.cfg.split_q,
                    pv_fp16_flush=self.cfg.pv_fp16_flush, pv_smem_o=self.cfg.pv_smem_o,
                    fast_desc=self.cfg.fast_desc, pre_vmax=self.cfg.pre_vmax,
                    quad_iadd3=self.cfg.quad_iadd3, opt_loop=self.cfg.opt_loop,
                    ping_pong=self.cfg.ping_pong, preload_c1_bias=self.cfg.preload_c1_bias,
                    preload_all_bias=self.cfg.preload_all_bias, early_trywait=self.cfg.early_trywait,
                    preload_c0_mid=self.cfg.preload_c0_mid, lo32_loop=self.cfg.lo32_loop,
                    quad_iadd3_imm=self.cfg.quad_iadd3_imm, init_stagger=self.cfg.init_stagger,
                    early_b_rel=self.cfg.early_b_rel, preload_c0_ebr=self.cfg.preload_c0_ebr,
                    interleave_vmax=self.cfg.interleave_vmax,
                    pv_sum_intlv=self.cfg.pv_sum_intlv, htw_p0=self.cfg.htw_p0, spec_mufu=self.cfg.spec_mufu,
                    spec_mufu_lr=self.cfg.spec_mufu_lr, mid_b_rel=self.cfg.mid_b_rel, split_kv_tw=self.cfg.split_kv_tw,
                    vec_epilogue=self.cfg.vec_epilogue, split_mufu=self.cfg.split_mufu,
                    late_b_tw=self.cfg.late_b_tw, sum_f16=self.cfg.sum_f16,
                    uniform_reg_free=self.cfg.uniform_reg_free, early_eb=self.cfg.early_eb, pv_f16_lo=self.cfg.pv_f16_lo,
                    epilogue_recompute=self.cfg.epilogue_recompute, sum_f16_single=self.cfg.sum_f16_single,
                    mufu_sched_barrier=self.cfg.mufu_sched_barrier,
                    ping_pong_v2=self.cfg.ping_pong_v2, split_mufu_v4=self.cfg.split_mufu_v4,
                    cluster_m=self.cfg.cluster_m, max_clusters=self.cfg.max_clusters,
                    order=self.cfg.order,
                )
            elif isinstance(self.cfg, MpVariant):
                if self.cfg.pv_mode == "i8":
                    packed = sm90_mp.pack_v_int8(vh, call["seq_valid"], backend="triton")
                    if record_breakdown:
                        ep1.record()
                    res = sm90_mp.band_attention_mp_i8pv(
                        qh, kh, packed["v_t_i8"], packed["v_scale"], call["staged"], bits,
                        call["key_in_bits"], call["key_val_bits"], oh, scale=scale,
                        key_chunk=self.cfg.key_chunk, bias_mode=self.cfg.bias_mode,
                        q_in_registers=self.cfg.q_in_registers, b_stages=self.cfg.b_stages,
                        q_stages=self.cfg.q_stages, order=self.cfg.order,
                    )
                else:
                    if record_breakdown:
                        ep1.record()
                    res = sm90_mp.band_attention_mp(
                        qh, kh, vh, call["staged"], bits, call["key_in_bits"], call["key_val_bits"], oh, scale=scale,
                        key_chunk=self.cfg.key_chunk, bias_mode=self.cfg.bias_mode,
                        q_in_registers=self.cfg.q_in_registers, b_stages=self.cfg.b_stages,
                        q_stages=self.cfg.q_stages, p_split=self.cfg.p_split,
                        row_group=self.cfg.row_group, use_sum_mma=self.cfg.use_sum_mma,
                        fused_vote=self.cfg.fused_vote, dbl_p=self.cfg.dbl_p,
                        raw_max=self.cfg.raw_max, poly_div=self.cfg.poly_div,
                        fast_wait=self.cfg.fast_wait, spec_max=self.cfg.spec_max,
                        spec_pp=self.cfg.spec_pp, spec_df=self.cfg.spec_df,
                        inplace_acc=self.cfg.inplace_acc, pre_ex2=self.cfg.pre_ex2,
                        vote_before_wait=self.cfg.vote_before_wait,
                        order=self.cfg.order,
                    )
            else:
                packed = sm90_i8.pack_qk_int8(
                    qh, kh, call["seq_valid"], scale=scale, q_group=self.cfg.q_group,
                    k_group=self.cfg.key_chunk, balance=self.cfg.balance, k_mean=self.cfg.k_mean, backend="triton",
                )
                if record_breakdown:
                    ep1.record()
                res = sm90_i8.band_attention_int8(
                    packed["q_i8"], packed["k_i8"], vh, packed["q_scales_log2"], packed["k_scales"],
                    call["staged"], bits, oh, q_group=self.cfg.q_group, key_chunk=self.cfg.key_chunk,
                    bias_dtype=self.cfg.bias_dtype, fold=call["fold"], q_in_registers=self.cfg.q_in_registers,
                    in_flight=self.cfg.in_flight, overlap_bias=self.cfg.overlap_bias,
                    bias_per_step=self.cfg.bias_per_step, exp2_mode=self.cfg.exp2_mode,
                    reg_rowsum=self.cfg.reg_rowsum,
                )
            if record_breakdown:
                ek1.record()
                torch.cuda.synchronize()
                pack_total += ep0.elapsed_time(ep1)
                kern_total += ep1.elapsed_time(ek1)
            self._statuses.append(res["status"])
            if "timeouts" in res:
                self._timeouts.append(res["timeouts"])
            gated_projection(out, gate, w_out, residual=rows, out=rows, backend="triton")
            # Drop ALL views of proj/out before next iteration so peak memory never holds two bands at once!
            del proj, q, k, v, gate, out, qh, kh, vh, oh, packed
        if record_breakdown:
            self.breakdown_ms["pack_qk"].append(pack_total)
            self.breakdown_ms["attn_kernel"].append(kern_total)
        return act


def _extract_weights(scope) -> TriangleAttentionWeights:
    from src.models.af3 import bind
    return bind.triangle_attention(scope)


def _run_adapter_operation(adapter, act: torch.Tensor, pair_mask: torch.Tensor, w: TriangleAttentionWeights,
                           *, transpose: bool, band_rows: int = 128) -> torch.Tensor:
    import src.ops.triangle as triangle_ops

    if hasattr(adapter, "calls"):
        adapter.calls.clear()
    adapter.begin_call()
    km = pair_mask.transpose(0, 1)
    adapter.call_key_mask(km)
    with adapter.operation_context(), tb.flash_step(adapter.operation_flash):
        triangle_ops.triangle_attention(
            act, pair_mask, w, transpose=transpose, band_rows=band_rows, backend="triton",
            fast_variance=True, key_mask_swapped=True, bias_from_untransposed=True, mask_mode="where",
        )
    return act


@torch.no_grad()
def _measure_sm90_base_breakdown(
    act: torch.Tensor, pair_mask: torch.Tensor, w: TriangleAttentionWeights,
    *, transpose: bool, band_rows: int = 128,
) -> dict[str, float]:
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads
    scale = dim ** -0.5
    dtype = act.dtype
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
    w_out = w.output.to(dtype)
    key_mask = pair_mask.transpose(0, 1).to(torch.bool)
    bias = torch.empty((heads, n, n), device=act.device, dtype=dtype)
    layer_norm_linear(act, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
                      fast_variance=True, backend="triton")
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    call = sm90.stage_call(bias, scale, key_mask, ("f", "a", "b1", "n8", "pv"))
    e1.record()
    torch.cuda.synchronize()
    stage_ms = e0.elapsed_time(e1)
    kern_ms = 0.0
    for r0 in range(0, n, band_rows):
        band = min(band_rows, n - r0)
        rows = act[:, r0:r0 + band] if transpose else act[r0:r0 + band]
        proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend="triton")
        q, k, v, gate = proj.split(hd, dim=-1)
        out = torch.empty((*rows.shape[:2], hd), device=rows.device, dtype=dtype)

        def by_head(t):
            t = t.unflatten(-1, (heads, dim))
            return t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)

        qh, kh, vh, oh = by_head(q), by_head(k), by_head(v), by_head(out)
        bits = sm90.band_mask(key_mask[r0:r0 + band], call["changes"])
        ek0, ek1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        ek0.record()
        sm90.band_attention(qh, kh, vh, call["staged"], bits, oh, scale=scale, mask_mode="where",
                            order=(14, 8), fence=True, changes=call["changes"])
        ek1.record()
        torch.cuda.synchronize()
        kern_ms += ek0.elapsed_time(ek1)
        gated_projection(out, gate, w_out, residual=rows, out=rows, backend="triton")
    return {"stage_bias": round(stage_ms, 3), "attn_kernel": round(kern_ms, 3)}


@torch.no_grad()
def _m2_p_gpu(
    q_f: torch.Tensor,
    k_f: torch.Tensor,
    v_f: torch.Tensor,
    bias_div_scale_f: torch.Tensor,
    key_mask_b: torch.Tensor,
    *,
    scale: float,
    chunk_r: int,
) -> torch.Tensor:
    """Fast GPU M2 online-softmax (FP32 inputs, BF16 P & BF16 output) matching attention_input_error.m2_p."""
    band, heads, n, dim = q_f.shape
    out = torch.empty((band, heads, n, dim), dtype=torch.bfloat16, device=q_f.device)
    for r0 in range(0, band, chunk_r):
        s = slice(r0, min(band, r0 + chunk_r))
        out[s] = sm90_mp.reference_mp_attention(
            q_f[s], k_f[s], v_f[s], bias_div_scale_f, key_mask_b[s], scale=scale, key_chunk=32,
        )
    return out


@torch.no_grad()
def _real_accuracy_gpu(
    act: torch.Tensor,
    pair_mask: torch.Tensor,
    w: TriangleAttentionWeights,
    *,
    transpose: bool,
    variants: list[Int8Variant | Fp8Variant | MpVariant | Fp16Variant],
    sample_rows: int = 32,
    acc_cache_path: Path | None = None,
    batch_sha: str | None = None,
) -> dict:
    n = act.shape[0]
    heads = w.num_heads
    hd = w.q.shape[1]
    dim = hd // heads
    scale = dim ** -0.5
    dtype = act.dtype
    w_qkvg = torch.cat([w.q, w.k, w.v, w.gate], dim=1).to(dtype).contiguous()
    key_mask = pair_mask.transpose(0, 1).to(torch.bool)
    seq_valid = key_mask.any(dim=0)
    row_valid = key_mask.any(dim=1)
    valid_row_idx = torch.nonzero(row_valid, as_tuple=False).squeeze(-1)
    step = max(1, len(valid_row_idx) // sample_rows)
    chosen = valid_row_idx[::step][:sample_rows]
    band = len(chosen)

    bias = torch.empty((heads, n, n), device=act.device, dtype=dtype)
    layer_norm_linear(act, w.norm_scale, w.norm_offset, w.pair_bias, out=bias.permute(1, 2, 0),
                      fast_variance=True, backend="triton")
    rows = act[:, chosen] if transpose else act[chosen]
    proj = layer_norm_linear(rows, w.norm_scale, w.norm_offset, w_qkvg, fast_variance=True, backend="triton")
    q, k, v, _ = proj.split(hd, dim=-1)

    def by_head(t):
        t = t.unflatten(-1, (heads, dim))
        return (t.permute(1, 2, 0, 3) if transpose else t.permute(0, 2, 1, 3)).contiguous()

    qh, kh, vh = by_head(q), by_head(k), by_head(v)
    has_fp16 = any(isinstance(vcfg, Fp16Variant) for vcfg in variants)
    qh_f16 = kh_f16 = vh_f16 = None
    qh16 = kh16 = vh16 = None
    ref_f32_e2e = None
    kept_e2e_stat = None
    km_b = key_mask[chosen]
    valid_q = seq_valid[None].expand(band, n)
    chunk_r = max(1, min(4, int(4 * 2**30 // max(1, 5 * heads * n * n * 4))))
    if has_fp16:
        qh_f16 = qh.to(torch.float16).contiguous()
        kh_f16 = kh.to(torch.float16).contiguous()
        vh_f16 = vh.to(torch.float16).contiguous()
        proj16 = layer_norm_linear(
            rows, w.norm_scale, w.norm_offset, w_qkvg,
            out=torch.empty((*rows.shape[:2], 4 * hd), device=act.device, dtype=torch.float16),
            fast_variance=True, backend="triton",
        )
        q16, k16, v16, _ = proj16.split(hd, dim=-1)
        qh16, kh16, vh16 = by_head(q16), by_head(k16), by_head(v16)
        del proj16, q16, k16, v16

        # Check 2 reference: true FP32 layer_norm_linear + reference_attention on the 32 sampled rows.
        proj_f32 = layer_norm_linear(
            rows.float(), w.norm_scale.float(), w.norm_offset.float(), w_qkvg.float(),
            fast_variance=True, backend="torch",
        )
        q_f32, k_f32, v_f32, _ = proj_f32.split(hd, dim=-1)
        qh_f32, kh_f32, vh_f32 = by_head(q_f32), by_head(k_f32), by_head(v_f32)
        ref_f32_e2e = torch.empty((band, heads, n, dim), dtype=torch.float32, device=act.device)
        bias_f_e2e = bias.float()[None]
        for r0 in range(0, band, chunk_r):
            s = slice(r0, min(band, r0 + chunk_r))
            ref_f32_e2e[s] = reference_attention(
                qh_f32[s], kh_f32[s], vh_f32[s], bias=bias_f_e2e, key_mask=km_b[s], mask_mode="where"
            )
        del bias_f_e2e, proj_f32, q_f32, k_f32, v_f32, qh_f32, kh_f32, vh_f32

    cached_ok = False
    if acc_cache_path is not None and acc_cache_path.exists():
        ab = torch.load(acc_cache_path, map_location="cpu", weights_only=False)
        if batch_sha is None or ab.get("batch_sha256") == batch_sha:
            ref_out = ab["ref_out"].to(device=act.device, dtype=torch.float32)
            kept_stat = ab["kept_stat"]
            null_qk = ab["null_qk"]
            null_bias = ab["null_bias"]
            null_v = ab["null_v"]
            cached_ok = True
            print(f"[acc cache HIT] {acc_cache_path.name}")

    def vec_err_against(got: torch.Tensor, ref: torch.Tensor) -> dict:
        errs = per_vector_errors(got.float().transpose(1, 2).flatten(-2), ref.transpose(1, 2).flatten(-2), valid_q)
        return summary(errs.cpu())

    def vec_err(got: torch.Tensor) -> dict:
        return vec_err_against(got, ref_out)

    if not cached_ok:
        ref_out = torch.empty((band, heads, n, dim), dtype=torch.float32, device=act.device)
        bias_f = bias.float()[None]
        for r0 in range(0, band, chunk_r):
            s = slice(r0, min(band, r0 + chunk_r))
            ref_out[s] = reference_attention(
                qh[s].float(), kh[s].float(), vh[s].float(), bias=bias_f, key_mask=km_b[s], mask_mode="where"
            )
        del bias_f

        bf16_call = sm90.stage_call(bias, scale, key_mask, ("f", "a", "b1", "n8", "pv"))
        bf16_bits = sm90.band_mask(km_b, bf16_call["changes"])
        kept_out = torch.empty_like(vh)
        sm90.band_attention(qh, kh, vh, bf16_call["staged"], bf16_bits, kept_out, scale=scale, mask_mode="where",
                            order=(14, 8), fence=True, changes=bf16_call["changes"])
        kept_stat = vec_err(kept_out)
        if ref_f32_e2e is not None:
            kept_e2e_stat = vec_err_against(kept_out, ref_f32_e2e)
        del bf16_call, bf16_bits, kept_out

        # Genuine FP32 +/-0.5 BF16-ULP nulls matching benchmarks/accuracy/attention_input_error.py:409,472-479
        qh_f, kh_f, vh_f = qh.float(), kh.float(), vh.float()
        bias_div_f = (bias.float() / scale).contiguous()
        qh_cpu, kh_cpu, vh_cpu, bias_cpu = qh_f.cpu(), kh_f.cpu(), vh_f.cpu(), bias.float().cpu()
        null_qk = []
        null_bias = []
        null_v = []
        for seed in (0, 1, 2):
            nq_f = bf16_noise(qh_cpu, (seed, 0)).to(device=act.device, dtype=torch.float32)
            nk_f = bf16_noise(kh_cpu, (seed, 1)).to(device=act.device, dtype=torch.float32)
            null_qk.append(vec_err(_m2_p_gpu(nq_f, nk_f, vh_f, bias_div_f, km_b, scale=scale, chunk_r=chunk_r)))
            del nq_f, nk_f

            nb_div_f = (bf16_noise(bias_cpu, (seed, 3)).to(device=act.device, dtype=torch.float32) / scale).contiguous()
            null_bias.append(vec_err(_m2_p_gpu(qh_f, kh_f, vh_f, nb_div_f, km_b, scale=scale, chunk_r=chunk_r)))
            del nb_div_f

            nv_f = bf16_noise(vh_cpu, (seed, 2)).to(device=act.device, dtype=torch.float32)
            null_v.append(vec_err(_m2_p_gpu(qh_f, kh_f, nv_f, bias_div_f, km_b, scale=scale, chunk_r=chunk_r)))
            del nv_f

        if acc_cache_path is not None:
            tmp = acc_cache_path.with_suffix(".pt.tmp")
            torch.save(
                {
                    "batch_sha256": batch_sha,
                    "ref_out": ref_out.detach().cpu(),
                    "kept_stat": kept_stat,
                    "null_qk": null_qk,
                    "null_bias": null_bias,
                    "null_v": null_v,
                },
                tmp,
            )
            tmp.replace(acc_cache_path)
            print(f"[acc cache SAVED] {acc_cache_path.name}")

    if has_fp16 and kept_e2e_stat is None:
        bf16_call = sm90.stage_call(bias, scale, key_mask, ("f", "a", "b1", "n8", "pv"))
        bf16_bits = sm90.band_mask(km_b, bf16_call["changes"])
        kept_out = torch.empty_like(vh)
        sm90.band_attention(qh, kh, vh, bf16_call["staged"], bf16_bits, kept_out, scale=scale, mask_mode="where",
                            order=(14, 8), fence=True, changes=bf16_call["changes"])
        torch.cuda.synchronize()
        kept_e2e_stat = vec_err_against(kept_out, ref_f32_e2e)
        del bf16_call, bf16_bits, kept_out

    out_acc = {
        "sample_rows": band,
        "valid_tokens": int(seq_valid.sum().item()),
        "kept_bf16": kept_stat,
        **({"kept_bf16_e2e_f32": kept_e2e_stat} if kept_e2e_stat is not None else {}),
        "null_qk_median_range": [min(x["median"] for x in null_qk), max(x["median"] for x in null_qk)],
        "null_qk_worst_range": [min(x["worst"] for x in null_qk), max(x["worst"] for x in null_qk)],
        "null_bias_median_range": [min(x["median"] for x in null_bias), max(x["median"] for x in null_bias)],
        "null_bias_p999_range": [min(x["p999"] for x in null_bias), max(x["p999"] for x in null_bias)],
        "null_v_median_range": [min(x["median"] for x in null_v), max(x["median"] for x in null_v)],
        "null_v_worst_range": [min(x["worst"] for x in null_v), max(x["worst"] for x in null_v)],
        "variants": {},
    }
    for vcfg in variants:
        v_out = torch.empty_like(vh)
        v_out16 = None
        if isinstance(vcfg, Fp8Variant):
            call = sm90_f8.stage_call_fp8(
                bias, scale, key_mask, bias_dtype=vcfg.bias_dtype, key_chunk=vcfg.key_chunk, fold_mask=True, backend="triton"
            )
            packed = sm90_f8.pack_qk_fp8(qh, kh, call["seq_valid"], backend="triton")
            bits = sm90.row_flags(km_b) if call["fold"] else sm90.chunk_key_bits(km_b)
            sm90_f8.band_attention_fp8(
                packed["q_f8"], packed["k_f8"], vh, call["staged"], bits, v_out, scale=scale,
                key_chunk=vcfg.key_chunk, bias_dtype=vcfg.bias_dtype, fold=call["fold"],
                q_in_registers=vcfg.q_in_registers, in_flight=vcfg.in_flight,
                bias_per_step=vcfg.bias_per_step, exp2_mode=vcfg.exp2_mode, reg_rowsum=vcfg.reg_rowsum,
            )
        elif isinstance(vcfg, Fp16Variant):
            v_out = torch.empty_like(vh_f16)
            v_out16 = torch.empty_like(vh16)
            call = sm90_mp.stage_call_fp16(bias, scale, key_mask, backend="triton")
            bits = sm90.row_flags(km_b)
            sm90_mp.band_attention_fp16(
                qh_f16, kh_f16, vh_f16, call["staged"], bits, v_out, scale=scale,
                key_chunk=vcfg.key_chunk, quad_pairs=vcfg.quad_pairs, row_group=vcfg.row_group,
                q_stages=vcfg.q_stages, k_stages=vcfg.k_stages, kv_stages=vcfg.kv_stages, b_stages=vcfg.b_stages,
                q_in_registers=vcfg.q_in_registers, preload_bias=vcfg.preload_bias,
                early_b_load=vcfg.early_b_load, no_dep0=vcfg.no_dep0, dbl_s=vcfg.dbl_s,
                split_pv=vcfg.split_pv, split_pv_v2=vcfg.split_pv_v2,
                sched_fence=vcfg.sched_fence, bias_step_64=vcfg.bias_step_64,
                diag_order=vcfg.diag_order, diag_keys=vcfg.diag_keys,
                use_sum_mma=vcfg.use_sum_mma, interleave_quad=vcfg.interleave_quad,
                half_pp=vcfg.half_pp, inplace_sp=vcfg.inplace_sp, split_q=vcfg.split_q,
                pv_fp16_flush=vcfg.pv_fp16_flush, pv_smem_o=vcfg.pv_smem_o,
                fast_desc=vcfg.fast_desc, pre_vmax=vcfg.pre_vmax,
                quad_iadd3=vcfg.quad_iadd3, opt_loop=vcfg.opt_loop,
                ping_pong=vcfg.ping_pong, preload_c1_bias=vcfg.preload_c1_bias,
                preload_all_bias=vcfg.preload_all_bias, early_trywait=vcfg.early_trywait,
                preload_c0_mid=vcfg.preload_c0_mid, preload_c0_ebr=vcfg.preload_c0_ebr,
                lo32_loop=vcfg.lo32_loop, quad_iadd3_imm=vcfg.quad_iadd3_imm,
                interleave_vmax=vcfg.interleave_vmax, init_stagger=vcfg.init_stagger,
                early_b_rel=vcfg.early_b_rel,
                pv_sum_intlv=vcfg.pv_sum_intlv, htw_p0=vcfg.htw_p0, spec_mufu=vcfg.spec_mufu,
                spec_mufu_lr=vcfg.spec_mufu_lr, mid_b_rel=vcfg.mid_b_rel, split_kv_tw=vcfg.split_kv_tw,
                vec_epilogue=vcfg.vec_epilogue, split_mufu=vcfg.split_mufu,
                late_b_tw=vcfg.late_b_tw, sum_f16=vcfg.sum_f16,
                uniform_reg_free=vcfg.uniform_reg_free, early_eb=vcfg.early_eb, pv_f16_lo=vcfg.pv_f16_lo,
                epilogue_recompute=vcfg.epilogue_recompute, sum_f16_single=vcfg.sum_f16_single,
                mufu_sched_barrier=vcfg.mufu_sched_barrier,
                ping_pong_v2=vcfg.ping_pong_v2, split_mufu_v4=vcfg.split_mufu_v4,
                cluster_m=vcfg.cluster_m, max_clusters=vcfg.max_clusters,
                order=vcfg.order,
            )
            sm90_mp.band_attention_fp16(
                qh16, kh16, vh16, call["staged"], bits, v_out16, scale=scale,
                key_chunk=vcfg.key_chunk, quad_pairs=vcfg.quad_pairs, row_group=vcfg.row_group,
                q_stages=vcfg.q_stages, k_stages=vcfg.k_stages, kv_stages=vcfg.kv_stages, b_stages=vcfg.b_stages,
                q_in_registers=vcfg.q_in_registers, preload_bias=vcfg.preload_bias,
                early_b_load=vcfg.early_b_load, no_dep0=vcfg.no_dep0, dbl_s=vcfg.dbl_s,
                split_pv=vcfg.split_pv, split_pv_v2=vcfg.split_pv_v2,
                sched_fence=vcfg.sched_fence, bias_step_64=vcfg.bias_step_64,
                diag_order=vcfg.diag_order, diag_keys=vcfg.diag_keys,
                use_sum_mma=vcfg.use_sum_mma, interleave_quad=vcfg.interleave_quad,
                half_pp=vcfg.half_pp, inplace_sp=vcfg.inplace_sp, split_q=vcfg.split_q,
                pv_fp16_flush=vcfg.pv_fp16_flush, pv_smem_o=vcfg.pv_smem_o,
                fast_desc=vcfg.fast_desc, pre_vmax=vcfg.pre_vmax,
                quad_iadd3=vcfg.quad_iadd3, opt_loop=vcfg.opt_loop,
                ping_pong=vcfg.ping_pong, preload_c1_bias=vcfg.preload_c1_bias,
                preload_all_bias=vcfg.preload_all_bias, early_trywait=vcfg.early_trywait,
                preload_c0_mid=vcfg.preload_c0_mid, preload_c0_ebr=vcfg.preload_c0_ebr,
                lo32_loop=vcfg.lo32_loop, quad_iadd3_imm=vcfg.quad_iadd3_imm,
                interleave_vmax=vcfg.interleave_vmax, init_stagger=vcfg.init_stagger,
                early_b_rel=vcfg.early_b_rel,
                pv_sum_intlv=vcfg.pv_sum_intlv, htw_p0=vcfg.htw_p0, spec_mufu=vcfg.spec_mufu,
                spec_mufu_lr=vcfg.spec_mufu_lr, mid_b_rel=vcfg.mid_b_rel, split_kv_tw=vcfg.split_kv_tw,
                vec_epilogue=vcfg.vec_epilogue, split_mufu=vcfg.split_mufu,
                late_b_tw=vcfg.late_b_tw, sum_f16=vcfg.sum_f16,
                uniform_reg_free=vcfg.uniform_reg_free, early_eb=vcfg.early_eb, pv_f16_lo=vcfg.pv_f16_lo,
                epilogue_recompute=vcfg.epilogue_recompute, sum_f16_single=vcfg.sum_f16_single,
                mufu_sched_barrier=vcfg.mufu_sched_barrier,
                ping_pong_v2=vcfg.ping_pong_v2, split_mufu_v4=vcfg.split_mufu_v4,
                cluster_m=vcfg.cluster_m, max_clusters=vcfg.max_clusters,
                order=vcfg.order,
            )
            del call
        elif isinstance(vcfg, MpVariant):
            call = sm90_mp.stage_call_mp(
                bias, scale, key_mask, bias_mode=vcfg.bias_mode, key_chunk=vcfg.key_chunk, backend="triton"
            )
            bits = sm90.row_flags(km_b)
            if vcfg.pv_mode == "i8":
                pv_p = sm90_mp.pack_v_int8(vh, call["seq_valid"], backend="triton")
                sm90_mp.band_attention_mp_i8pv(
                    qh, kh, pv_p["v_t_i8"], pv_p["v_scale"], call["staged"], bits,
                    call["key_in_bits"], call["key_val_bits"], v_out, scale=scale,
                    key_chunk=vcfg.key_chunk, bias_mode=vcfg.bias_mode, q_in_registers=vcfg.q_in_registers,
                    b_stages=vcfg.b_stages, q_stages=vcfg.q_stages, order=vcfg.order,
                )
            else:
                sm90_mp.band_attention_mp(
                    qh, kh, vh, call["staged"], bits, call["key_in_bits"], call["key_val_bits"], v_out, scale=scale,
                    key_chunk=vcfg.key_chunk, bias_mode=vcfg.bias_mode, q_in_registers=vcfg.q_in_registers,
                    b_stages=vcfg.b_stages, q_stages=vcfg.q_stages, p_split=vcfg.p_split,
                    row_group=vcfg.row_group, use_sum_mma=vcfg.use_sum_mma,
                    fused_vote=vcfg.fused_vote, dbl_p=vcfg.dbl_p,
                    raw_max=vcfg.raw_max, poly_div=vcfg.poly_div,
                    fast_wait=vcfg.fast_wait, spec_max=vcfg.spec_max, spec_pp=vcfg.spec_pp,
                    spec_df=vcfg.spec_df, inplace_acc=vcfg.inplace_acc, pre_ex2=vcfg.pre_ex2,
                    vote_before_wait=vcfg.vote_before_wait, order=vcfg.order,
                )
        else:
            call = sm90_i8.stage_call_int8(
                bias, key_mask, bias_dtype=vcfg.bias_dtype, key_chunk=vcfg.key_chunk, fold_mask=True, backend="triton"
            )
            packed = sm90_i8.pack_qk_int8(
                qh, kh, call["seq_valid"], scale=scale, q_group=vcfg.q_group,
                k_group=vcfg.key_chunk, balance=vcfg.balance, k_mean=vcfg.k_mean, backend="triton",
            )
            bits = sm90.row_flags(km_b) if call["fold"] else sm90.chunk_key_bits(km_b)
            sm90_i8.band_attention_int8(
                packed["q_i8"], packed["k_i8"], vh, packed["q_scales_log2"], packed["k_scales"],
                call["staged"], bits, v_out, q_group=vcfg.q_group, key_chunk=vcfg.key_chunk,
                bias_dtype=vcfg.bias_dtype, fold=call["fold"], q_in_registers=vcfg.q_in_registers,
                in_flight=vcfg.in_flight, overlap_bias=vcfg.overlap_bias,
                bias_per_step=vcfg.bias_per_step, exp2_mode=vcfg.exp2_mode, reg_rowsum=vcfg.reg_rowsum,
            )
        torch.cuda.synchronize()
        st = vec_err(v_out)
        # Compare against seed-mean null (per benchmarks/accuracy/attention_input_error.py:163) AND worst-seed.
        qk_med_mean = statistics.mean(nl["median"] for nl in null_qk)
        qk_wst_mean = statistics.mean(nl["worst"] for nl in null_qk)
        qk_p999_mean = statistics.mean(nl["p999"] for nl in null_qk)
        b_med_mean = statistics.mean(nl["median"] for nl in null_bias)
        b_p999_mean = statistics.mean(nl["p999"] for nl in null_bias)
        v_med_mean = statistics.mean(nl["median"] for nl in null_v)
        v_wst_mean = statistics.mean(nl["worst"] for nl in null_v)

        med_r = st["median"] / max(qk_med_mean, 1e-12)
        wst_r = st["worst"] / max(qk_wst_mean, 1e-12)
        p999_r = st["p999"] / max(qk_p999_mean, 1e-12)
        b_med_r = st["median"] / max(b_med_mean, 1e-12)
        b_p999_r = st["p999"] / max(b_p999_mean, 1e-12)
        v_med_r = st["median"] / max(v_med_mean, 1e-12)
        v_wst_r = st["worst"] / max(v_wst_mean, 1e-12)
        vs_kept_med = st["median"] / max(kept_stat["median"], 1e-12)
        vs_kept_p999 = st["p999"] / max(kept_stat["p999"], 1e-12)
        is_i8pv = isinstance(vcfg, MpVariant) and vcfg.pv_mode == "i8"
        pass7 = (v_med_r <= RULE_7_BAR and v_wst_r <= RULE_7_BAR) if is_i8pv else (med_r <= RULE_7_BAR and wst_r <= RULE_7_BAR)
        var_rec = {
            "median": st["median"],
            "p999": st["p999"],
            "worst": st["worst"],
            "vs_kept_med": round(vs_kept_med, 3),
            "vs_kept_p999": round(vs_kept_p999, 3),
            "ruleB_median_ratio": round(b_med_r, 3),
            "ruleB_p999_ratio": round(b_p999_r, 3),
            "pass_ruleB": b_med_r <= RULE_B_BAR and b_p999_r <= RULE_B_BAR,
            "rule7_median_ratio": round(med_r, 3),
            "rule7_p999_ratio": round(p999_r, 3),
            "rule7_worst_ratio": round(wst_r, 3),
            "rule7_v_median_ratio": round(v_med_r, 3),
            "rule7_v_worst_ratio": round(v_wst_r, 3),
            "pass_rule7": pass7,
        }
        if v_out16 is not None and ref_f32_e2e is not None and kept_e2e_stat is not None:
            st_e2e = vec_err_against(v_out16, ref_f32_e2e)
            var_rec.update({
                "e2e_f32_median": st_e2e["median"],
                "e2e_f32_p999": st_e2e["p999"],
                "e2e_kept_f32_median": kept_e2e_stat["median"],
                "e2e_kept_f32_p999": kept_e2e_stat["p999"],
                "e2e_vs_kept_f32_med": round(st_e2e["median"] / max(kept_e2e_stat["median"], 1e-12), 3),
                "e2e_vs_kept_f32_p999": round(st_e2e["p999"] / max(kept_e2e_stat["p999"], 1e-12), 3),
            })
        out_acc["variants"][vcfg.name] = var_rec
        del v_out, v_out16
    if ref_f32_e2e is not None:
        del ref_f32_e2e, qh_f16, kh_f16, vh_f16, qh16, kh16, vh16
    return out_acc


def _load_or_capture_real(
    target: str,
    node: str,
    *,
    weights: Path,
    natural: bool,
    sums_path: Path | None,
    pin_sha: str | None,
    cache_dir: Path | None,
):
    """Capture real AF3 inputs or reload verified pinned tensors from off-home cache_dir."""
    if sums_path is not None:
        os.environ["TRIATTN_REAL_SUMS"] = str(sums_path)
    else:
        os.environ.pop("TRIATTN_REAL_SUMS", None)
    if pin_sha is not None:
        os.environ["TRIATTN_REAL_SHA256"] = pin_sha
    else:
        os.environ.pop("TRIATTN_REAL_SHA256", None)

    cache_path = None
    if cache_dir is not None:
        cache_dir.mkdir(parents=True, exist_ok=True)
        cache_path = cache_dir / f"{target}_{node}_nat{int(natural)}.pt"
        if cache_path.exists():
            blob = torch.load(cache_path, map_location="cuda", weights_only=False)
            rec = blob["record"]
            if pin_sha is None or rec.get("batch_sha256") == pin_sha:
                wd = blob["weights"]
                w = TriangleAttentionWeights(
                    norm_scale=wd["norm_scale"],
                    norm_offset=wd["norm_offset"],
                    pair_bias=wd["pair_bias"],
                    q=wd["q"],
                    k=wd["k"],
                    v=wd["v"],
                    gate=wd["gate"],
                    output=wd["output"],
                    num_heads=int(wd["num_heads"]),
                )
                print(f"[cache HIT] {target}/{node} from {cache_path.name} (sha={rec.get('batch_sha256', '')[:12]})")
                return rec, blob["act_orig"], blob["pair_mask"], w

    cap = capture_real(target, "cuda", weights=weights, node=node, natural=natural)
    scope, act_orig, pair_mask = cap.operation_inputs()
    w = _extract_weights(scope)
    rec = cap.record()
    if cache_path is not None:
        tmp_path = cache_path.with_suffix(".pt.tmp")
        torch.save(
            {
                "record": rec,
                "act_orig": act_orig.detach().cpu(),
                "pair_mask": pair_mask.detach().cpu(),
                "weights": {
                    "norm_scale": w.norm_scale.detach().cpu(),
                    "norm_offset": w.norm_offset.detach().cpu(),
                    "pair_bias": w.pair_bias.detach().cpu(),
                    "q": w.q.detach().cpu(),
                    "k": w.k.detach().cpu(),
                    "v": w.v.detach().cpu(),
                    "gate": w.gate.detach().cpu(),
                    "output": w.output.detach().cpu(),
                    "num_heads": w.num_heads,
                },
            },
            tmp_path,
        )
        tmp_path.replace(cache_path)
        print(f"[cache SAVED] {target}/{node} -> {cache_path.name}")
    del cap, scope
    return rec, act_orig, pair_mask, w


# Independent SHA-256 pins from benchmarks/cluster manifests on fuse:
# - L1: hardcoded in triattn_capture.py from inputs_fuse.sha256
# - 9RVY: /mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/SHA256SUMS
# - 9GK2: /mnt/fuse4_data/tae/long_input/run_whole/SHA256SUMS.targets_whole (relative to /mnt/fuse4_data/tae)
_REAL_SUMS_MAP: dict[str, tuple[Path | None, str | None]] = {
    "L1": (None, None),
    "9RVY": (Path("/mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/SHA256SUMS"), None),
    "9GK2": (None, "cadd4b800317a4489374d522bef987299600b0081cf3a4065edf80fedd92fab5"),
}


def run_ncu_call(
    out_dir: Path,
    kernel: str,
    target: str,
    node: str,
    *,
    natural: bool = True,
    cache_dir: Path | None = None,
) -> dict:
    """Run one untimed warmup + one measured operation call inside NVTX range measured/attn_start for ncu."""
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(os.environ["STREAMFOLD_AF3_WEIGHTS"])
    sums_path, pin_sha = _REAL_SUMS_MAP.get(target, (None, None))
    cap_rec, act_orig, pair_mask, w = _load_or_capture_real(
        target, node, weights=weights, natural=natural, sums_path=sums_path, pin_sha=pin_sha,
        cache_dir=cache_dir,
    )
    transpose = (node == "ending")
    n = act_orig.shape[0]
    is_lp = kernel in VARIANTS
    if is_lp:
        adapter = LowPrecOpAdapter(VARIANTS[kernel])
    else:
        adapter = tb.make_adapter(kernel)
        adapter.setup()

    work = act_orig.clone()
    torch.cuda.synchronize()
    if is_lp:
        adapter.run_operation(work, pair_mask, w, transpose=transpose, record_breakdown=False)
        torch.cuda.synchronize()
        adapter.check_status()
    else:
        _run_adapter_operation(adapter, work, pair_mask, w, transpose=transpose)
        torch.cuda.synchronize()
        adapter.begin_call()
        if hasattr(adapter, "calls"):
            adapter.calls.clear()

    work.copy_(act_orig)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_push("measured")
    torch.cuda.nvtx.range_push("attn_start")
    if is_lp:
        adapter.run_operation(work, pair_mask, w, transpose=transpose, record_breakdown=False)
    else:
        _run_adapter_operation(adapter, work, pair_mask, w, transpose=transpose)
    torch.cuda.synchronize()
    torch.cuda.nvtx.range_pop()
    torch.cuda.nvtx.range_pop()
    if is_lp:
        adapter.check_status()

    meta = {
        "stage": "ncu-call",
        "gpu": _gpu_info(),
        "kernel": kernel,
        "target": target,
        "node": node,
        "n": n,
        "band_rows": 128,
        "nvtx_range": "measured/attn_start",
        "capture": cap_rec,
        "status": "ok",
    }
    (out_dir / "ncu_meta.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(f"[ncu-call] {kernel} {target}/{node} n={n} ok")
    return meta


def run_real(
    out_dir: Path,
    targets: list[str],
    nodes: list[str],
    variant_names: list[str],
    *,
    rounds: int = 5,
    natural: bool = True,
    sample_rows: int = 32,
    cache_dir: Path | None = None,
    sustained_s: float = 0.0,
) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = Path(os.environ["STREAMFOLD_AF3_WEIGHTS"])
    sums_map = _REAL_SUMS_MAP
    variants = [VARIANTS[name] for name in variant_names]
    report = {
        "stage": "real", "gpu": _gpu_info(), "rounds": rounds, "natural": natural,
        "sustained_s": sustained_s, "cells": [],
    }

    sm90_base = tb.make_adapter("sm90-fab1-n8-pv")
    sm90_aa = tb.make_adapter("sm90-fab1-n8-pv")
    ck_adapter = None
    try:
        ck_adapter = tb.make_adapter("claude-kit-copy")
        ck_adapter.setup()
    except Exception as exc:
        print(f"[real] WARN: claude-kit-copy unavailable: {exc}")
        ck_adapter = None

    for target in targets:
        for node in nodes:
            print(f"\n=== Capturing REAL AF3 {target} ({node}, natural={natural}) ===")
            sums_path, pin_sha = sums_map.get(target, (None, None))
            cap_rec, act_orig, pair_mask, w = _load_or_capture_real(
                target, node, weights=weights, natural=natural, sums_path=sums_path, pin_sha=pin_sha,
                cache_dir=cache_dir,
            )
            transpose = (node == "ending")
            n = act_orig.shape[0]
            print(f"Captured {target}/{node}: n={n} (real={cap_rec.get('tokens')}, bucket={cap_rec.get('run_bucket')})")

            # 1. Level-2 real-AF3 accuracy (Rule B bias null + Rule 7 q+k & v null; cached in cache_dir)
            acc_cache_path = (
                (cache_dir / f"{target}_{node}_nat{int(natural)}_acc{sample_rows}.pt")
                if cache_dir is not None else None
            )
            acc = _real_accuracy_gpu(
                act_orig, pair_mask, w, transpose=transpose, variants=variants, sample_rows=sample_rows,
                acc_cache_path=acc_cache_path, batch_sha=cap_rec.get("batch_sha256"),
            )
            print(f"[accuracy {target}/{node}] kept_bf16 med={acc['kept_bf16']['median']:.4e} p999={acc['kept_bf16']['p999']:.4e} "
                  f"nullB_med={acc['null_bias_median_range'][0]:.4e} nullV_med={acc['null_v_median_range'][0]:.4e}")
            for vn, vs in acc["variants"].items():
                e2e_s = (
                    f" | e2eF32={vs['e2e_vs_kept_f32_med']:.3f}/{vs['e2e_vs_kept_f32_p999']:.3f}x"
                    if "e2e_vs_kept_f32_med" in vs
                    else ""
                )
                print(f"  {vn:26s}: vsKept={vs['vs_kept_med']:.3f}/{vs['vs_kept_p999']:.3f}x | "
                      f"RuleB={vs['ruleB_median_ratio']:.3f}/{vs['ruleB_p999_ratio']:.3f}x({vs['pass_ruleB']}) | "
                      f"Rule7_qk={vs['rule7_median_ratio']:.3f}/{vs['rule7_worst_ratio']:.3f}x | "
                      f"Rule7_v={vs['rule7_v_median_ratio']:.3f}/{vs['rule7_v_worst_ratio']:.3f}x({vs['pass_rule7']}){e2e_s}")

            # 2. Level-4 paired complete-operation timing
            arms: list[tuple[str, object]] = [("sm90-fab1-n8-pv", sm90_base), ("sm90-fab1-n8-pv-aa", sm90_aa)]
            if ck_adapter is not None:
                arms.append(("claude-kit-copy", ck_adapter))
            lp_adapters = {v.name: LowPrecOpAdapter(v) for v in variants}
            for v in variants:
                arms.append((v.name, lp_adapters[v.name]))

            work = torch.empty_like(act_orig)
            times: dict[str, list[float]] = {name: [] for name, _ in arms}
            peaks_alloc: dict[str, float] = {}
            peaks_res: dict[str, float] = {}
            clocks: dict[str, list[float]] = {name: [] for name, _ in arms}
            powers: dict[str, list[float]] = {name: [] for name, _ in arms}
            stretch_counts: dict[str, list[int]] = {name: [] for name, _ in arms}
            warmup_timeouts: dict[str, int] = {}

            # Untimed warmup + clean per-arm peak memory (clear cached adapter._bias after each arm!).
            for name, obj in arms:
                for rec in (False, isinstance(obj, LowPrecOpAdapter)):
                    if rec or not isinstance(obj, LowPrecOpAdapter):
                        torch.cuda.empty_cache()
                        torch.cuda.reset_peak_memory_stats()
                    work.copy_(act_orig)
                    torch.cuda.synchronize()
                    if isinstance(obj, LowPrecOpAdapter):
                        obj.run_operation(work, pair_mask, w, transpose=transpose, record_breakdown=rec)
                        torch.cuda.synchronize()
                        obj.check_status()
                    else:
                        _run_adapter_operation(obj, work, pair_mask, w, transpose=transpose)
                        torch.cuda.synchronize()
                if isinstance(obj, LowPrecOpAdapter):
                    warmup_timeouts[name] = obj.timeout_total
                    obj.timeout_total = 0
                peaks_alloc[name] = round(torch.cuda.max_memory_allocated() / 2**30, 4)
                peaks_res[name] = round(torch.cuda.max_memory_reserved() / 2**30, 4)
                if not isinstance(obj, LowPrecOpAdapter):
                    obj.begin_call()
                    if hasattr(obj, "calls"):
                        obj.calls.clear()
                torch.cuda.empty_cache()

            work.copy_(act_orig)
            torch.cuda.synchronize()
            base_bd = _measure_sm90_base_breakdown(work, pair_mask, w, transpose=transpose)
            torch.cuda.empty_cache()

            # Brief thermal pre-warm (~3s) to settle SM boost clock before timed rounds.
            t_warm = time.perf_counter()
            while time.perf_counter() - t_warm < 3.0:
                work.copy_(act_orig)
                _run_adapter_operation(sm90_base, work, pair_mask, w, transpose=transpose)
                torch.cuda.synchronize()
            sm90_base.begin_call()
            if hasattr(sm90_base, "calls"):
                sm90_base.calls.clear()

            # Timed rounds in alternating order (single-call screening or sustained thermal stretches)
            for r_idx in range(rounds):
                order = list(arms) if r_idx % 2 == 0 else list(reversed(arms))
                for name, obj in order:
                    if sustained_s > 0.0:
                        settle_s = min(5.0, max(1.5, sustained_s * 0.35))
                        t_settle = time.perf_counter()
                        settled = 0
                        while settled < 1 or (time.perf_counter() - t_settle) < settle_s:
                            work.copy_(act_orig)
                            if isinstance(obj, LowPrecOpAdapter):
                                obj.run_operation(work, pair_mask, w, transpose=transpose, record_breakdown=False)
                            else:
                                _run_adapter_operation(obj, work, pair_mask, w, transpose=transpose)
                            torch.cuda.synchronize()
                            if isinstance(obj, LowPrecOpAdapter):
                                obj.check_status()
                            settled += 1
                        stretch_ms: list[float] = []
                        t_start = time.perf_counter()
                        with _StretchMonitor() as mon:
                            while len(stretch_ms) < 3 or (time.perf_counter() - t_start) < sustained_s:
                                work.copy_(act_orig)
                                torch.cuda.synchronize()
                                ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                                ev0.record()
                                if isinstance(obj, LowPrecOpAdapter):
                                    obj.run_operation(work, pair_mask, w, transpose=transpose, record_breakdown=False)
                                else:
                                    _run_adapter_operation(obj, work, pair_mask, w, transpose=transpose)
                                ev1.record()
                                torch.cuda.synchronize()
                                if isinstance(obj, LowPrecOpAdapter):
                                    obj.check_status()
                                stretch_ms.append(ev0.elapsed_time(ev1))
                        times[name].append(statistics.median(stretch_ms))
                        stretch_counts[name].append(len(stretch_ms))
                        if mon.clocks_mhz:
                            clocks[name].append(statistics.median(mon.clocks_mhz))
                        if mon.powers_w:
                            powers[name].append(statistics.median(mon.powers_w))
                    else:
                        work.copy_(act_orig)
                        torch.cuda.synchronize()
                        c0 = _sample_sm_clock_mhz()
                        ev0, ev1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                        ev0.record()
                        if isinstance(obj, LowPrecOpAdapter):
                            obj.run_operation(work, pair_mask, w, transpose=transpose, record_breakdown=False)
                        else:
                            _run_adapter_operation(obj, work, pair_mask, w, transpose=transpose)
                        ev1.record()
                        torch.cuda.synchronize()
                        c1 = _sample_sm_clock_mhz()
                        if isinstance(obj, LowPrecOpAdapter):
                            obj.check_status()
                        times[name].append(ev0.elapsed_time(ev1))
                        if c0 is not None:
                            clocks[name].append(c0)
                        if c1 is not None:
                            clocks[name].append(c1)

            base_med = statistics.median(times["sm90-fab1-n8-pv"])
            ck_med = statistics.median(times["claude-kit-copy"]) if "claude-kit-copy" in times else None
            aa_med = statistics.median(times["sm90-fab1-n8-pv-aa"])
            aa_floor = abs(base_med - aa_med) / base_med

            timing_summary = {}
            print(f"\n[timing {target}/{node} n={n}] base sm90-fab1-n8-pv = {base_med:.2f} ms (A/A floor={aa_floor*100:.2f}%, bd={base_bd})"
                  + (f", claude-kit-copy = {ck_med:.2f} ms" if ck_med else ""))
            for name, obj in arms:
                vals = times[name]
                med = statistics.median(vals)
                spd_vs_base = base_med / med
                spd_vs_ck = (ck_med / med) if ck_med else None
                clk_vals = clocks[name]
                clk_med = statistics.median(clk_vals) if clk_vals else None
                clk_range = ((max(clk_vals) - min(clk_vals)) / clk_med) if clk_med else None
                pwr_vals = powers[name]
                pwr_med = statistics.median(pwr_vals) if pwr_vals else None
                bd = base_bd if name == "sm90-fab1-n8-pv" else None
                if isinstance(obj, LowPrecOpAdapter):
                    bd = {k: round(statistics.median(v), 3) for k, v in obj.breakdown_ms.items() if v}
                timing_summary[name] = {
                    "median_ms": round(med, 3),
                    "min_ms": round(min(vals), 3),
                    "max_ms": round(max(vals), 3),
                    "spread_pct": round((max(vals) - min(vals)) / med * 100.0, 2),
                    "speedup_vs_sm90_base": round(spd_vs_base, 4),
                    "speedup_vs_claudekit": round(spd_vs_ck, 4) if spd_vs_ck else None,
                    "peak_alloc_gib": peaks_alloc[name],
                    "peak_res_gib": peaks_res[name],
                    "sm_clock_med_mhz": round(clk_med, 1) if clk_med is not None else None,
                    "sm_clock_range_pct": round(clk_range * 100.0, 2) if clk_range is not None else None,
                    "power_med_w": round(pwr_med, 1) if pwr_med is not None else None,
                    "stretch_calls": stretch_counts[name] if stretch_counts[name] else None,
                    "per_round_ms": [round(v, 3) for v in vals],
                    "per_round_clk_mhz": [round(c, 1) for c in clk_vals] if clk_vals else None,
                    "breakdown_ms": bd,
                    "timeout_count": obj.timeout_total if isinstance(obj, LowPrecOpAdapter) else None,
                    "warmup_timeout_count": warmup_timeouts.get(name) if isinstance(obj, LowPrecOpAdapter) else None,
                }
                ck_str = f" vsCK={spd_vs_ck:.3f}x" if spd_vs_ck else ""
                clk_str = f" clk={clk_med:.0f}MHz" if clk_med is not None else ""
                pwr_str = f" pwr={pwr_med:.0f}W" if pwr_med is not None else ""
                bd_str = f" bd={bd}" if bd else ""
                to_str = (
                    f" [WARN to={obj.timeout_total}]"
                    if isinstance(obj, LowPrecOpAdapter) and obj.timeout_total > 0
                    else ""
                )
                print(f"  {name:28s}: {med:7.2f} ms (spread {(max(vals)-min(vals))/med*100:4.2f}%) "
                      f"vsBase={spd_vs_base:.3f}x{ck_str}{clk_str}{pwr_str} alloc={peaks_alloc[name]:.3f}GiB{bd_str}{to_str}")

            report["cells"].append({
                "target": target,
                "node": node,
                "n": n,
                "capture": cap_rec,
                "aa_floor_pct": round(aa_floor * 100.0, 3),
                "accuracy": acc,
                "timing": timing_summary,
            })
            (out_dir / "real.json").write_text(json.dumps(report, indent=2) + "\n")
            for _, obj in arms:
                if not isinstance(obj, LowPrecOpAdapter):
                    obj.begin_call()
                    if hasattr(obj, "calls"):
                        obj.calls.clear()
            del act_orig, pair_mask, w, work
            torch.cuda.empty_cache()

    (out_dir / "real.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("stage", choices=("verify", "real", "all", "ncu-call"))
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--variants",
        default="bf16qk-b16step-k32-smma-v2,bf16qk-b16step-k32-smma-v2-dblp,bf16qk-b16step-k32-smma-v2-q2b2,bf16qk-b16step-k32-smma-v2-ord21,bf16qk-f32c64-k32-smma-v2-dblp",
    )
    p.add_argument("--targets", default="L1,9RVY,9GK2")
    p.add_argument("--nodes", default="starting,ending")
    p.add_argument("--rounds", type=int, default=5)
    p.add_argument("--sample-rows", type=int, default=32)
    p.add_argument("--cache-dir", type=Path, default=None)
    p.add_argument("--sustained-s", type=float, default=0.0)
    p.add_argument("--ncu-kernel", default="bf16qk-b16step-k32-smma-q2b2")
    p.add_argument("--ncu-target", default="9RVY")
    p.add_argument("--ncu-node", default="starting")
    args = p.parse_args()
    if args.stage == "ncu-call":
        run_ncu_call(args.out, args.ncu_kernel, args.ncu_target, args.ncu_node, cache_dir=args.cache_dir)
        return
    vnames = [x.strip() for x in args.variants.split(",") if x.strip()]
    targets = [x.strip() for x in args.targets.split(",") if x.strip()]
    nodes = [x.strip() for x in args.nodes.split(",") if x.strip()]
    if args.stage in ("verify", "all"):
        run_verify(args.out, vnames)
    if args.stage in ("real", "all"):
        run_real(args.out, targets, nodes, vnames, rounds=args.rounds, sample_rows=args.sample_rows,
                 cache_dir=args.cache_dir, sustained_s=args.sustained_s)


if __name__ == "__main__":
    main()
