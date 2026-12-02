"""Hopper SM90 mixed-precision triangle attention (BF16 Q/K + compact 128-key BF16/UINT8 bias + BF16 or INT8 PV).

Host staging (fused 1-launch 2D Triton kernels + exact PyTorch CPU reference), per-channel INT8 V packing,
SMEM budget check, exact online-softmax references, and CuTe DSL launchers. Leaves ``src/kernels/triattn_sm90.py``
and ``sm90-fab1-n8-pv`` completely untouched.
"""

from __future__ import annotations

from functools import cache

import torch

from src.kernels import triattn_sm90 as sm90
from src.kernels import triattn_sm90_fp8 as sm90_f8
from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_KEY_TILE,
    SM90_ORDER,
    SM90_QUERY_TILE,
    SM90_ROW_GROUP,
)

# Triton resolves language symbols from the JIT function's module globals.
tl = None

DIMS = 32
LOG2E = sm90.LOG2E
MASKED = sm90.MASKED
MP_KEY_CHUNKS = (32, 64)
MP_BIAS_MODES = ("bf16", "u8", "fp32_c64")
MP_PV_MODES = ("bf16", "i8")
SM90_MP_PRESETS: dict[str, dict] = {
    "bf16qk-b16step-k32-smma": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-v2": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": True, "dbl_p": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-v2-dblp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": True, "dbl_p": True, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-v2-q2b2": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": True, "dbl_p": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-v2-ord21": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": True, "dbl_p": False, "order": (21, 8),
    },
    "bf16qk-f32c64-k32-smma": {
        "key_chunk": 32, "bias_mode": "fp32_c64", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False, "order": (14, 8),
    },
    "bf16qk-f32c64-k32-smma-v2-dblp": {
        "key_chunk": 32, "bias_mode": "fp32_c64", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": True, "dbl_p": True, "order": (14, 8),
    },
    # Round 017: interleaved raw_max, C0=1.0 FMA exp2_poly (phi=1/8, 1/4), and pure dbl_p (no neg_run) on q2b2
    "bf16qk-b16step-k32-smma-q2b2-rawmax": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": True, "poly_div": 0, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-poly8": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 8, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-poly4": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 4, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-rawpoly8": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": True, "poly_div": 8, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-dblp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "order": (14, 8),
    },
    # Round 019: hardware NANOSLEEP.SYNCS mbarrier_wait + speculative post-F2FP VIMNMX3.U16x2 softmax + bf16 vs fp32_c64 bias
    "bf16qk-b16step-k32-smma-q2b2-fw": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": False, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "order": (14, 8),
    },
    "bf16qk-f32c64-k32-smma-q1b3-spec": {
        "key_chunk": 32, "bias_mode": "fp32_c64", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "order": (14, 8),
    },
    "bf16qk-f32c64-k32-smma-q2b2-ssq-spec-dblp": {
        "key_chunk": 32, "bias_mode": "fp32_c64", "q_in_registers": False, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "order": (14, 8),
    },
    # Round 021: Overlapped spec_max + dbl_p (unconditional wait_group(0)) and half-by-half ping-pong (spec_pp)
    "bf16qk-b16step-k32-smma-q2b2-spec-dblp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec-pp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": True, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-pp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": False, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": True, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q1b3-spec-pp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": True, "order": (14, 8),
    },
    "bf16qk-f32c64-k32-smma-q1b3-spec-pp": {
        "key_chunk": 32, "bias_mode": "fp32_c64", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": True, "order": (14, 8),
    },
    # Round 022: vote_before_wait=True (block ptxas hoisting DEPBAR.LE 0 mid-softmax) + fp32_c64/bf16 q1b3 spec-dblp
    "bf16qk-b16step-k32-smma-q2b2-spec-dblp-vbw": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "vote_before_wait": True, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-dblp-vbw": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": False, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "vote_before_wait": True, "order": (14, 8),
    },
    "bf16qk-f32c64-k32-smma-q1b3-spec-dblp": {
        "key_chunk": 32, "bias_mode": "fp32_c64", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-f32c64-k32-smma-q1b3-spec-dblp-vbw": {
        "key_chunk": 32, "bias_mode": "fp32_c64", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "vote_before_wait": True, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q1b3-spec-dblp": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 3, "q_stages": 1,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "vote_before_wait": False, "order": (14, 8),
    },
    # Round 027: 128-row deferred-rescale double-P (spec_df) + in-place acc_s + batched LDS.64 unpack
    "bf16qk-b16step-k32-smma-q2b2-spec-dblp-ip": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": False, "inplace_acc": True, "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec-df": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": True, "inplace_acc": True, "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-ssq-spec-df": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": False, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": True, "inplace_acc": True, "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec-df-noip": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": True,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": True, "inplace_acc": False, "vote_before_wait": False, "order": (14, 8),
    },
    # Round 028/029: single-tOrP split-EX2 overlap (finish_spec_e2p_chunk) + in-place acc_s + batched LDS.64 unpack
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p0": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": False, "inplace_acc": True, "pre_ex2": 0, "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p8": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": False, "inplace_acc": True, "pre_ex2": 8, "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p16": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": False, "inplace_acc": True, "pre_ex2": 16, "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p24": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": False, "inplace_acc": True, "pre_ex2": 24, "vote_before_wait": False, "order": (14, 8),
    },
    "bf16qk-b16step-k32-smma-q2b2-spec-e2p32": {
        "key_chunk": 32, "bias_mode": "bf16", "q_in_registers": True, "b_stages": 2, "q_stages": 2,
        "p_split": False, "row_group": 3, "use_sum_mma": True, "fused_vote": False, "dbl_p": False,
        "raw_max": False, "poly_div": 0, "fast_wait": True, "spec_max": True, "spec_pp": False,
        "spec_df": False, "inplace_acc": True, "pre_ex2": 32, "vote_before_wait": False, "order": (14, 8),
    },
}
U8_CODE_WORDS = (SM90_QUERY_TILE * SM90_KEY_TILE) // 4  # 4,096 Int32 = 16 KiB codes per 128-key step
_COMPILED_MP: dict = {}


def step_words_u8(key_chunk: int = 64) -> int:
    """Total Int32 words per 128-key step of UINT8 max-anchored bias (codes + FP32 base/neg_step256 params)."""
    if key_chunk not in MP_KEY_CHUNKS:
        raise ValueError(f"key_chunk must be one of {MP_KEY_CHUNKS}, got {key_chunk}")
    chunks = SM90_KEY_TILE // key_chunk
    return U8_CODE_WORDS + chunks * SM90_QUERY_TILE * 2


def key_subchunk_bits(n: int, key_valid: torch.Tensor | None, device) -> tuple[torch.Tensor, torch.Tensor]:
    """Build 1D int32 32-key bitmasks ``(key_in_bits, key_val_bits)`` of length ``4 * ceil(N / 128)``."""
    n_kt = -(-n // SM90_KEY_TILE)
    n_sub = n_kt * 4
    kp = n_sub * 32
    idx = torch.arange(kp, device=device)
    in_b = idx < n
    if key_valid is not None:
        val_b = torch.zeros((kp,), dtype=torch.bool, device=device)
        val_b[:n] = key_valid.to(torch.bool)
    else:
        val_b = in_b
    shifts = torch.arange(32, dtype=torch.int64, device=device)

    def _pack(mask_1d: torch.Tensor) -> torch.Tensor:
        packed = (mask_1d.to(torch.int64).view(n_sub, 32) << shifts).sum(-1)
        return torch.where(packed >= 2**31, packed - 2**32, packed).to(torch.int32).contiguous()

    return _pack(in_b), _pack(val_b)


@cache
def _get_mp_triton_kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _stage_bias_u8_kernel(
        Bias,
        KeyValid,
        Out,
        OutF32,
        n,
        n_qt,
        n_kt,
        stride_bh,
        stride_bq,
        stride_bk,
        HAS_KEY_VALID: tl.constexpr,
        KEY_CHUNK: tl.constexpr,
        INV_SCALE_C: tl.constexpr,
    ):
        pid_hq = tl.program_id(0)
        kc = tl.program_id(1)
        chunks: tl.constexpr = 128 // KEY_CHUNK
        nj: tl.constexpr = KEY_CHUNK // 8
        step_words: tl.constexpr = 4096 + chunks * 256
        slot_words: tl.constexpr = (128 * KEY_CHUNK) // 4

        h = pid_hq // n_qt
        qt = pid_hq - h * n_qt
        kt = kc // chunks
        c = kc - kt * chunks
        step_off = (pid_hq * n_kt + kt) * step_words

        k_off = tl.arange(0, KEY_CHUNK)
        k_idx = kc * KEY_CHUNK + k_off
        k_in = k_idx < n
        if HAS_KEY_VALID:
            k_val = (tl.load(KeyValid + k_idx, mask=k_in, other=0) != 0) & k_in
        else:
            k_val = k_in

        r8 = tl.arange(0, 8)
        b_head = Bias + h * stride_bh
        lane_off = tl.arange(0, 32)

        for h2 in tl.static_range(2):
            for w in tl.static_range(4):
                q_base = qt * 128 + 64 * h2 + 16 * w
                qloc_base = 64 * h2 + 16 * w

                q0_idx = q_base + r8
                q1_idx = q_base + 8 + r8
                in0 = (q0_idx < n)[:, None] & k_val[None, :]
                in1 = (q1_idx < n)[:, None] & k_val[None, :]
                raw0 = tl.load(
                    b_head + q0_idx[:, None] * stride_bq + k_idx[None, :] * stride_bk, mask=in0, other=0.0
                ).to(tl.float32) * INV_SCALE_C
                raw1 = tl.load(
                    b_head + q1_idx[:, None] * stride_bq + k_idx[None, :] * stride_bk, mask=in1, other=0.0
                ).to(tl.float32) * INV_SCALE_C

                hi0 = tl.max(tl.where(in0, raw0, float("-inf")), axis=1)
                lo0 = tl.min(tl.where(in0, raw0, float("inf")), axis=1)
                any0 = hi0 >= lo0
                hi0 = tl.where(any0, hi0, 0.0)
                lo0 = tl.where(any0, lo0, 0.0)
                step0 = tl.maximum(tl.where(hi0 > lo0, ((hi0 - lo0) / 255.0) * 1.00000024, 1.0), 1e-30)
                neg0 = tl.where(any0, -256.0 * step0, 0.0)
                base0 = tl.where(any0, hi0 + 256.0 * step0, 0.0)

                hi1 = tl.max(tl.where(in1, raw1, float("-inf")), axis=1)
                lo1 = tl.min(tl.where(in1, raw1, float("inf")), axis=1)
                any1 = hi1 >= lo1
                hi1 = tl.where(any1, hi1, 0.0)
                lo1 = tl.where(any1, lo1, 0.0)
                step1 = tl.maximum(tl.where(hi1 > lo1, ((hi1 - lo1) / 255.0) * 1.00000024, 1.0), 1e-30)
                neg1 = tl.where(any1, -256.0 * step1, 0.0)
                base1 = tl.where(any1, hi1 + 256.0 * step1, 0.0)

                p0 = step_off + 4096 + (c * 128 + qloc_base + r8) * 2
                p1 = step_off + 4096 + (c * 128 + qloc_base + 8 + r8) * 2
                tl.store(OutF32 + p0, base0)
                tl.store(OutF32 + p0 + 1, neg0)
                tl.store(OutF32 + p1, base1)
                tl.store(OutF32 + p1 + 1, neg1)

                q0_i = tl.inline_asm_elementwise(
                    "cvt.rni.s32.f32 $0, $1;", "=r,f", [(hi0[:, None] - raw0) / step0[:, None]],
                    dtype=tl.int32, is_pure=True, pack=1,
                )
                q1_i = tl.inline_asm_elementwise(
                    "cvt.rni.s32.f32 $0, $1;", "=r,f", [(hi1[:, None] - raw1) / step1[:, None]],
                    dtype=tl.int32, is_pure=True, pack=1,
                )
                c0 = tl.where(in0, tl.minimum(tl.maximum(q0_i, 0), 255), 0)
                c1 = tl.where(in1, tl.minimum(tl.maximum(q1_i, 0), 255), 0)

                c0_e, c0_o = tl.split(tl.reshape(c0, (8, KEY_CHUNK // 2, 2)))
                c1_e, c1_o = tl.split(tl.reshape(c1, (8, KEY_CHUNK // 2, 2)))
                packed = c0_e | (c0_o << 8) | (c1_e << 16) | (c1_o << 24)

                p3 = tl.reshape(packed, (8, nj, 4))
                p_t = tl.reshape(tl.permute(p3, (1, 0, 2)), (nj, 32))
                j_idx = tl.arange(0, nj)
                out_addr = step_off + c * slot_words + (h2 * nj + j_idx[:, None]) * 128 + 32 * w + lane_off[None, :]
                tl.store(Out + out_addr, p_t)

    @triton.jit
    def _pack_v_i8_t_kernel(
        V,
        SeqValid,
        VtOut,
        VScaleOut,
        n,
        n_pad,
        heads,
        stride_vr,
        stride_vh,
        stride_vn,
        stride_vd,
        HAS_SEQ_VALID: tl.constexpr,
        BLOCK_N: tl.constexpr,
    ):
        # One CTA per (row, head): pass 1 computes per-channel amax[32] across valid N;
        # pass 2 quantizes symmetric int8 [-127, 127] and writes coalesced transposed [32, n_pad]!
        pid = tl.program_id(0)
        row = pid // heads
        h = pid - row * heads
        d_off = tl.arange(0, 32)
        v_base = V + row * stride_vr + h * stride_vh
        vt_base = VtOut + pid * 32 * n_pad
        vs_base = VScaleOut + pid * 32

        amax = tl.zeros((32,), dtype=tl.float32)
        for k0 in range(0, n, BLOCK_N):
            k_idx = k0 + tl.arange(0, BLOCK_N)
            k_in = k_idx < n
            if HAS_SEQ_VALID:
                k_val = (tl.load(SeqValid + k_idx, mask=k_in, other=0) != 0) & k_in
            else:
                k_val = k_in
            vals = tl.load(
                v_base + k_idx[:, None] * stride_vn + d_off[None, :] * stride_vd,
                mask=k_val[:, None],
                other=0.0,
            ).to(tl.float32)
            amax = tl.maximum(amax, tl.max(tl.abs(vals), axis=0))

        amax = tl.maximum(amax, 1e-30)
        v_scale = amax / 127.0
        inv_scale = 127.0 / amax
        tl.store(vs_base + d_off, v_scale)

        for k0 in range(0, n_pad, BLOCK_N):
            k_idx = k0 + tl.arange(0, BLOCK_N)
            k_in = k_idx < n
            if HAS_SEQ_VALID:
                k_val = (tl.load(SeqValid + k_idx, mask=k_in, other=0) != 0) & k_in
            else:
                k_val = k_in
            vals = tl.load(
                v_base + k_idx[:, None] * stride_vn + d_off[None, :] * stride_vd,
                mask=k_val[:, None],
                other=0.0,
            ).to(tl.float32)
            q_i32 = tl.inline_asm_elementwise(
                "cvt.rni.s32.f32 $0, $1;", "=r,f", [vals * inv_scale[None, :]],
                dtype=tl.int32, is_pure=True, pack=1,
            )
            q_i8 = tl.where(k_val[:, None], tl.minimum(tl.maximum(q_i32, -127), 127), 0).to(tl.int8)
            tl.store(vt_base + d_off[:, None] * n_pad + k_idx[None, :], tl.trans(q_i8))

    return _stage_bias_u8_kernel, _pack_v_i8_t_kernel


@torch.no_grad()
def pack_v_int8(
    v: torch.Tensor,
    seq_valid: torch.Tensor | None = None,
    *,
    backend: str = "auto",
) -> dict[str, torch.Tensor]:
    """Pack ``v [band, H, N, 32]`` BF16 -> per-channel transposed ``v_t_i8 [band, H, 32, n_pad]`` int8 + ``v_scale``."""
    if v.dim() != 4 or v.shape[3] != DIMS:
        raise ValueError(f"v must be [band, H, N, 32], got {tuple(v.shape)}")
    band, heads, n, _ = v.shape
    if seq_valid is not None and (seq_valid.dtype != torch.bool or tuple(seq_valid.shape) != (n,)):
        raise ValueError(f"seq_valid must be bool [{n}], got {seq_valid.dtype} {tuple(seq_valid.shape)}")
    n_pad = -(-n // SM90_KEY_TILE) * SM90_KEY_TILE

    use_triton = (backend == "triton") or (backend == "auto" and v.is_cuda)
    if use_triton:
        if not v.is_cuda:
            raise RuntimeError("Triton pack_v_int8 requires CUDA tensors")
        _, kernel = _get_mp_triton_kernels()
        v_t_i8 = torch.empty((band, heads, DIMS, n_pad), dtype=torch.int8, device=v.device)
        v_scale = torch.empty((band, heads, DIMS), dtype=torch.float32, device=v.device)
        sv_u8 = (
            seq_valid.to(torch.uint8).contiguous()
            if seq_valid is not None
            else torch.empty(1, dtype=torch.uint8, device=v.device)
        )
        kernel[(band * heads,)](
            v, sv_u8, v_t_i8, v_scale, n, n_pad, heads,
            v.stride(0), v.stride(1), v.stride(2), v.stride(3),
            HAS_SEQ_VALID=seq_valid is not None, BLOCK_N=128, num_warps=4,
        )
        return {"v_t_i8": v_t_i8, "v_scale": v_scale}

    if backend not in ("auto", "torch"):
        raise ValueError(f"unsupported backend {backend!r}")
    vf = v.float()
    if seq_valid is not None:
        m = seq_valid[None, None, :, None]
        vf = torch.where(m, vf, torch.zeros_like(vf))
    amax = vf.abs().amax(dim=2).clamp_min(1e-30)  # [band, H, 32]
    v_scale = (amax / 127.0).contiguous()
    inv_scale = 127.0 / amax
    q_i8 = torch.round(vf * inv_scale[:, :, None, :]).clamp(-127.0, 127.0).to(torch.int8)
    v_t_i8 = torch.zeros((band, heads, DIMS, n_pad), dtype=torch.int8, device=v.device)
    v_t_i8[:, :, :, :n] = q_i8.transpose(-1, -2)
    return {"v_t_i8": v_t_i8.contiguous(), "v_scale": v_scale}


@torch.no_grad()
def stage_bias_u8_mp(
    bias: torch.Tensor,
    scale: float,
    key_valid: torch.Tensor | None = None,
    *,
    key_chunk: int = 64,
    backend: str = "auto",
) -> torch.Tensor:
    """Stage ``bias / scale`` into UINT8 max-anchored 128-key step tensor ``[H, n_qt, n_kt, step_words]`` Int32."""
    if bias.dim() != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"bias must be [H, N, N], got {tuple(bias.shape)}")
    if key_chunk not in MP_KEY_CHUNKS:
        raise ValueError(f"key_chunk must be one of {MP_KEY_CHUNKS}, got {key_chunk}")
    heads, n, _ = bias.shape
    if key_valid is not None and (key_valid.dtype != torch.bool or tuple(key_valid.shape) != (n,)):
        raise ValueError(f"key_valid must be bool [{n}], got {key_valid.dtype} {tuple(key_valid.shape)}")
    n_qt, n_kt = -(-n // SM90_QUERY_TILE), -(-n // SM90_KEY_TILE)
    chunks = SM90_KEY_TILE // key_chunk
    n_kc = n_kt * chunks
    sw = step_words_u8(key_chunk)
    inv_scale = float(1.0 / scale)

    use_triton = (backend == "triton") or (backend == "auto" and bias.is_cuda)
    if use_triton:
        if not bias.is_cuda:
            raise RuntimeError("Triton stage_bias_u8_mp requires CUDA tensors")
        kernel, _ = _get_mp_triton_kernels()
        staged = torch.empty((heads, n_qt, n_kt, sw), dtype=torch.int32, device=bias.device)
        staged_f32 = staged.view(torch.float32)
        kv_u8 = (
            key_valid.to(torch.uint8).contiguous()
            if key_valid is not None
            else torch.empty(1, dtype=torch.uint8, device=bias.device)
        )
        kernel[(heads * n_qt, n_kc)](
            bias, kv_u8, staged, staged_f32, n, n_qt, n_kt,
            bias.stride(0), bias.stride(1), bias.stride(2),
            HAS_KEY_VALID=key_valid is not None, KEY_CHUNK=key_chunk, INV_SCALE_C=inv_scale,
            num_warps=4,
        )
        return staged

    if backend not in ("auto", "torch"):
        raise ValueError(f"unsupported backend {backend!r}")
    nj = key_chunk // 8
    dev = bias.device
    staged = torch.zeros((heads, n_qt, n_kt, sw), dtype=torch.int32, device=dev)
    staged_f32 = staged.view(torch.float32)
    kp = n_kt * SM90_KEY_TILE
    k_val_full = torch.zeros((kp,), dtype=torch.bool, device=dev)
    if key_valid is not None:
        k_val_full[:n] = key_valid
    else:
        k_val_full[:n] = True

    for qt in range(n_qt):
        q0 = qt * SM90_QUERY_TILE
        rows = min(SM90_QUERY_TILE, n - q0)
        tile = torch.zeros((heads, SM90_QUERY_TILE, kp), dtype=torch.float32, device=dev)
        tile[:, :rows, :n] = bias[:, q0:q0 + rows].float() * inv_scale
        q_in_full = torch.arange(SM90_QUERY_TILE, device=dev) < rows
        valid_2d = q_in_full[None, :, None] & k_val_full[None, None, :]

        tv = tile.view(heads, SM90_QUERY_TILE, n_kt, chunks, key_chunk)
        vv = valid_2d.view(1, SM90_QUERY_TILE, n_kt, chunks, key_chunk)
        hi = torch.where(vv, tv, torch.full_like(tv, float("-inf"))).amax(dim=-1)
        lo = torch.where(vv, tv, torch.full_like(tv, float("inf"))).amin(dim=-1)
        has_any = hi >= lo
        hi = torch.where(has_any, hi, torch.zeros_like(hi))
        lo = torch.where(has_any, lo, torch.zeros_like(lo))
        span = (hi - lo).clamp_min(0.0)
        step = torch.where(span > 0.0, (span / 255.0) * 1.00000024, torch.ones_like(span)).clamp_min(1e-30)
        neg_s256 = torch.where(has_any, -256.0 * step, torch.zeros_like(step))
        base_val = torch.where(has_any, hi + 256.0 * step, torch.zeros_like(step))

        params = torch.stack((base_val, neg_s256), dim=-1).permute(0, 2, 3, 1, 4).reshape(heads, n_kt, chunks * 256)
        staged_f32[:, qt, :, U8_CODE_WORDS:] = params

        codes = torch.where(vv, torch.round((hi[..., None] - tv) / step[..., None]).clamp(0.0, 255.0).to(torch.int32), 0)
        c10 = codes.view(heads, 2, 4, 2, 8, n_kt, chunks, nj, 4, 2)
        b0 = c10[:, :, :, 0, :, :, :, :, :, 0]
        b1 = c10[:, :, :, 0, :, :, :, :, :, 1]
        b2 = c10[:, :, :, 1, :, :, :, :, :, 0]
        b3 = c10[:, :, :, 1, :, :, :, :, :, 1]
        packed = b0 | (b1 << 8) | (b2 << 16) | (b3 << 24)
        staged[:, qt, :, :U8_CODE_WORDS] = packed.permute(0, 4, 5, 1, 6, 2, 3, 7).reshape(heads, n_kt, U8_CODE_WORDS)
    return staged


@torch.no_grad()
def unstage_bias_u8_mp(
    staged: torch.Tensor,
    n: int,
    key_valid: torch.Tensor | None = None,
    *,
    key_chunk: int = 64,
) -> torch.Tensor:
    """Inverse of ``stage_bias_u8_mp``: reconstructs exact dequantized ``[H, N, N]`` FP32 bias/scale."""
    heads, n_qt, n_kt, _ = staged.shape
    chunks = SM90_KEY_TILE // key_chunk
    nj = key_chunk // 8
    dev = staged.device
    kp = n_kt * SM90_KEY_TILE
    out = torch.zeros((heads, n_qt * SM90_QUERY_TILE, kp), dtype=torch.float32, device=dev)
    staged_f32 = staged.view(torch.float32)

    def _u8_f(byte_i32: torch.Tensor) -> torch.Tensor:
        return (0x3F800000 | (byte_i32 << 15)).view(torch.float32)

    for qt in range(n_qt):
        p = staged[:, qt, :, :U8_CODE_WORDS].view(heads, n_kt, chunks, 2, nj, 4, 8, 4)
        b0 = _u8_f(p & 0xFF)
        b1 = _u8_f((p >> 8) & 0xFF)
        b2 = _u8_f((p >> 16) & 0xFF)
        b3 = _u8_f((p >> 24) & 0xFF)
        par = staged_f32[:, qt, :, U8_CODE_WORDS:].view(heads, n_kt, chunks, 2, 4, 2, 8, 2)
        base0 = par[:, :, :, :, :, 0, :, 0].permute(0, 1, 2, 3, 4, 5)[:, :, :, :, None, :, :, None]
        negs0 = par[:, :, :, :, :, 0, :, 1].permute(0, 1, 2, 3, 4, 5)[:, :, :, :, None, :, :, None]
        base1 = par[:, :, :, :, :, 1, :, 0].permute(0, 1, 2, 3, 4, 5)[:, :, :, :, None, :, :, None]
        negs1 = par[:, :, :, :, :, 1, :, 1].permute(0, 1, 2, 3, 4, 5)[:, :, :, :, None, :, :, None]
        v00 = b0 * negs0 + base0
        v01 = b1 * negs0 + base0
        v10 = b2 * negs1 + base1
        v11 = b3 * negs1 + base1
        i0 = torch.stack((v00, v01), dim=-1)
        i1 = torch.stack((v10, v11), dim=-1)
        full = torch.stack((i0, i1), dim=-2)
        tile = full.permute(0, 3, 5, 8, 6, 1, 2, 4, 7, 9).reshape(heads, SM90_QUERY_TILE, kp)
        out[:, qt * SM90_QUERY_TILE:(qt + 1) * SM90_QUERY_TILE] = tile

    res = out[:, :n, :n].contiguous()
    if key_valid is not None:
        res = torch.where(key_valid[None, None, :], res, torch.full_like(res, MASKED))
    return res


def stage_call_mp(
    bias: torch.Tensor,
    scale: float,
    key_mask: torch.Tensor | None,
    *,
    bias_mode: str = "bf16",
    key_chunk: int = 64,
    backend: str = "auto",
) -> dict:
    """Stage one triangle-attention call for ``MixedPrecAttention`` / ``MixedPrecInt8PvAttention``."""
    if bias_mode not in MP_BIAS_MODES:
        raise ValueError(f"bias_mode must be one of {MP_BIAS_MODES}, got {bias_mode!r}")
    fold = sm90.rank_one(key_mask) if key_mask is not None else None
    if key_mask is not None and fold is None:
        raise NotImplementedError("MixedPrecAttention requires a rank-1 key mask (AF3 pair mask)")
    seq_valid = None if fold is None else fold[1]
    n = bias.shape[1]
    if bias_mode == "u8":
        staged = stage_bias_u8_mp(bias, scale, seq_valid, key_chunk=key_chunk, backend=backend)
        key_in_bits, key_val_bits = key_subchunk_bits(n, seq_valid, bias.device)
    elif bias_mode == "fp32_c64":
        staged = sm90_f8.stage_bias_fp8(
            bias, scale, seq_valid, bias_dtype="fp32", key_chunk=key_chunk, backend=backend
        )
        key_in_bits = torch.empty((1,), dtype=torch.int32, device=bias.device)
        key_val_bits = torch.empty((1,), dtype=torch.int32, device=bias.device)
    else:
        staged = sm90_f8.stage_bias_fp8(
            bias, scale, seq_valid, bias_dtype="bf16", key_chunk=key_chunk, backend=backend
        )
        key_in_bits = torch.empty((1,), dtype=torch.int32, device=bias.device)
        key_val_bits = torch.empty((1,), dtype=torch.int32, device=bias.device)
    return {
        "staged": staged,
        "seq_valid": seq_valid,
        "key_in_bits": key_in_bits,
        "key_val_bits": key_val_bits,
        "bias_mode": bias_mode,
        "key_chunk": key_chunk,
    }


@torch.no_grad()
def reference_mp_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_div_scale: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 64,
) -> torch.Tensor:
    """Exact PyTorch FP32-accum reference of ``MixedPrecAttention`` (BF16 Q/K/V + staged bias/scale)."""
    band, heads, n, _ = q.shape
    n_kt = -(-n // SM90_KEY_TILE)
    kp = n_kt * SM90_KEY_TILE
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) + bias_div_scale.float()[None]
    keep = key_mask.to(torch.bool)
    s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
    if kp > n:
        s = torch.nn.functional.pad(s, (0, kp - n), value=float("-inf"))
        vf = torch.nn.functional.pad(v.float(), (0, 0, 0, kp - n))
    else:
        vf = v.float()

    scale_log2 = float(scale * LOG2E)
    m_log2 = torch.full((band, heads, n), float("-inf"), dtype=torch.float32, device=q.device)
    acc_o = torch.zeros((band, heads, n, DIMS), dtype=torch.float32, device=q.device)
    acc_l = torch.zeros((band, heads, n), dtype=torch.float32, device=q.device)
    ftz = 2.0**-126
    for c0 in range(0, kp, key_chunk):
        sc = s[..., c0:c0 + key_chunk]
        mx_l2 = sc.amax(dim=-1) * scale_log2
        old = m_log2
        new = torch.maximum(old, mx_l2)
        grow = (new - old) > 0.0
        alpha = torch.where(grow, torch.exp2((old - new).double()).float(), torch.ones_like(old))
        m_log2 = torch.where(grow, new, old)
        acc_o = acc_o * alpha[..., None]
        acc_l = acc_l * alpha
        neg = torch.where(m_log2 == float("-inf"), torch.zeros_like(m_log2), -m_log2)
        p = torch.exp2((sc * scale_log2 + neg[..., None]).double()).float()
        p = torch.where(p < ftz, torch.zeros_like(p), p)
        p_bf = p.to(torch.bfloat16).float()
        acc_o = acc_o + torch.matmul(p_bf, vf[:, :, c0:c0 + key_chunk])
        acc_l = acc_l + p_bf.sum(dim=-1)
    return (acc_o * (1.0 / acc_l)[..., None]).to(torch.bfloat16)


@torch.no_grad()
def reference_mp_i8pv_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v_t_i8: torch.Tensor,
    v_scale: torch.Tensor,
    bias_div_scale: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 32,
) -> torch.Tensor:
    """Exact PyTorch reference of ``MixedPrecInt8PvAttention`` (BF16 QK + chunk-local U8xS8 PV)."""
    band, heads, n, _ = q.shape
    n_kt = -(-n // SM90_KEY_TILE)
    kp = n_kt * SM90_KEY_TILE
    s = torch.matmul(q.float(), k.float().transpose(-1, -2)) + bias_div_scale.float()[None]
    keep = key_mask.to(torch.bool)
    s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
    if kp > n:
        s = torch.nn.functional.pad(s, (0, kp - n), value=float("-inf"))
    v_i8_f = v_t_i8.transpose(-1, -2).float()  # [band, H, kp, 32]

    scale_log2 = float(scale * LOG2E)
    m_log2 = torch.full((band, heads, n), float("-inf"), dtype=torch.float32, device=q.device)
    acc_o = torch.zeros((band, heads, n, DIMS), dtype=torch.float32, device=q.device)
    acc_l = torch.zeros((band, heads, n), dtype=torch.float32, device=q.device)
    for c0 in range(0, kp, key_chunk):
        sc = s[..., c0:c0 + key_chunk]
        mx_l2 = sc.amax(dim=-1) * scale_log2
        old = m_log2
        new = torch.maximum(old, mx_l2)
        grow = (new - old) > 0.0
        valid_mx = mx_l2 > float("-inf")
        alpha = torch.where(grow, torch.exp2((old - new).double()).float(), torch.ones_like(old))
        m_log2 = torch.where(grow, new, old)
        w_ch = torch.where(
            valid_mx,
            torch.where(grow, torch.ones_like(old), torch.exp2((mx_l2 - new).double()).float()),
            torch.zeros_like(old),
        )
        neg_local = torch.where(valid_mx, -mx_l2, torch.zeros_like(mx_l2))
        p_local = torch.exp2((sc * scale_log2 + neg_local[..., None]).double()).float()
        p_u8 = torch.round(p_local * 255.0).clamp(0.0, 255.0)
        o_chunk = torch.matmul(p_u8, v_i8_f[:, :, c0:c0 + key_chunk])
        acc_o = acc_o * alpha[..., None] + o_chunk * w_ch[..., None]
        acc_l = acc_l * alpha + p_u8.sum(dim=-1) * w_ch
    return (acc_o * (v_scale[:, :, None, :] / acc_l[..., None])).to(torch.bfloat16)


def attention_mp_smem_bytes(
    *,
    key_chunk: int = 64,
    bias_mode: str = "bf16",
    b_stages: int | None = None,
    q_stages: int = 2,
    pv_mode: str = "bf16",
    row_group: int = SM90_ROW_GROUP,
    use_sum_mma: bool = False,
) -> int:
    """Exact shared-memory byte budget of ``MixedPrecAttention`` / ``MixedPrecInt8PvAttention`` (limit 232,448 B)."""
    if key_chunk not in MP_KEY_CHUNKS or bias_mode not in MP_BIAS_MODES or pv_mode not in MP_PV_MODES:
        raise ValueError(f"unsupported config: key_chunk={key_chunk}, bias_mode={bias_mode}, pv_mode={pv_mode}")
    if row_group not in (2, 3):
        raise ValueError(f"row_group must be 2 or 3, got {row_group}")
    is_u8 = (bias_mode == "u8")
    is_f32c64 = (bias_mode == "fp32_c64")
    default_b = 3 if (is_u8 or pv_mode == "i8" or row_group == 2) else 2
    stages = default_b if b_stages is None else b_stages
    if is_u8:
        words = step_words_u8(key_chunk)
    elif is_f32c64:
        words = SM90_QUERY_TILE * 64
    else:
        words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2

    def align(x: int, a: int) -> int:
        return -(-x // a) * a

    sq_bytes = SM90_QUERY_TILE * DIMS * 2 * q_stages * row_group
    sk_bytes = SM90_QUERY_TILE * DIMS * 2 * 2 * row_group
    sv_bytes = (DIMS * SM90_KEY_TILE if pv_mode == "i8" else SM90_QUERY_TILE * DIMS * 2) * 2 * row_group
    bars = 8 + 2 * stages
    off = 8 * bars + 8 * sm90.REPLICA_WARPGROUPS * sm90.FAIL_FIELDS + 8
    blocks = (sq_bytes, sk_bytes, sv_bytes, 512) if pv_mode == "bf16" else (sq_bytes, sk_bytes, sv_bytes)
    for size in blocks:
        off = align(off, 1024) + size
    off = align(off, 128) + 4 * words * stages
    return align(off, 1024)


def band_attention_mp(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    staged: torch.Tensor,
    bits: torch.Tensor,
    key_in_bits: torch.Tensor,
    key_val_bits: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 64,
    bias_mode: str = "bf16",
    q_in_registers: bool = False,
    b_stages: int | None = None,
    q_stages: int = 2,
    p_split: bool = False,
    row_group: int = SM90_ROW_GROUP,
    use_sum_mma: bool = False,
    fused_vote: bool = False,
    dbl_p: bool = False,
    raw_max: bool = False,
    poly_div: int = 0,
    fast_wait: bool = False,
    spec_max: bool = False,
    spec_pp: bool = False,
    spec_df: bool = False,
    inplace_acc: bool = False,
    pre_ex2: int = -1,
    vote_before_wait: bool = False,
    order: tuple[int, int] = SM90_ORDER,
    fence: bool = True,
    budget_ns: int = sm90.WAIT_BUDGET_NS,
    return_compiled: bool = False,
) -> dict:
    """Launch Hopper SM90 ``MixedPrecAttention`` on one band. Fails clearly without SM90 CUDA / CuTe DSL."""
    if not torch.cuda.is_available() or q.device.type != "cuda":
        raise RuntimeError("MixedPrecAttention requires a CUDA device and CUDA tensors")
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError(f"MixedPrecAttention requires sm_90a, got {torch.cuda.get_device_capability(q.device)}")
    band, heads, n, dims = q.shape
    if dims != DIMS or any(t.dtype != torch.bfloat16 for t in (q, k, v, out)):
        raise NotImplementedError("MixedPrecAttention requires BF16 Q, K, V, and output of head size 32")
    if key_chunk not in MP_KEY_CHUNKS or bias_mode not in MP_BIAS_MODES or row_group not in (2, 3):
        raise ValueError(
            f"unsupported MixedPrecAttention config: key_chunk={key_chunk}, bias_mode={bias_mode}, row_group={row_group}"
        )
    if dbl_p and key_chunk != 32:
        raise ValueError("dbl_p=True requires key_chunk=32")
    if poly_div not in (0, 4, 8):
        raise ValueError(f"poly_div must be 0, 4, or 8, got {poly_div}")
    if spec_max and (key_chunk != 32 or not use_sum_mma):
        raise ValueError("spec_max=True requires key_chunk=32 and use_sum_mma=True")
    if spec_max and (fused_vote or raw_max or poly_div != 0):
        raise ValueError("spec_max=True cannot be combined with fused_vote, raw_max, or poly_div")
    if spec_pp and (not spec_max or key_chunk != 32 or not use_sum_mma or dbl_p or bias_mode not in ("bf16", "fp32_c64")):
        raise ValueError("spec_pp=True requires spec_max=True, key_chunk=32, use_sum_mma=True, dbl_p=False, bf16/fp32_c64")
    if spec_df and (not spec_max or key_chunk != 32 or not use_sum_mma or not dbl_p or spec_pp or bias_mode != "bf16"):
        raise ValueError(
            "spec_df=True requires spec_max=True, key_chunk=32, use_sum_mma=True, dbl_p=True, spec_pp=False, bf16"
        )
    if inplace_acc and (not spec_max or key_chunk != 32 or not use_sum_mma):
        raise ValueError("inplace_acc=True requires spec_max=True, key_chunk=32, and use_sum_mma=True")
    if pre_ex2 not in (-1, 0, 8, 16, 24, 32):
        raise ValueError(f"pre_ex2 must be one of (-1, 0, 8, 16, 24, 32), got {pre_ex2}")
    if pre_ex2 >= 0 and (
        not spec_max
        or not inplace_acc
        or key_chunk != 32
        or not use_sum_mma
        or dbl_p
        or spec_pp
        or spec_df
        or bias_mode != "bf16"
    ):
        raise ValueError(
            "pre_ex2>=0 requires spec_max=True, inplace_acc=True, key_chunk=32, use_sum_mma=True, "
            "dbl_p=False, spec_pp=False, spec_df=False, bias_mode='bf16'"
        )
    if vote_before_wait and not (spec_max and dbl_p):
        raise ValueError("vote_before_wait=True requires spec_max=True and dbl_p=True")
    sm90.check_order(*order)

    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from src.kernels import _triattn_sm90_mp_cute as cute_mp

    n_rg = -(-band // row_group)
    n_qt = -(-n // SM90_QUERY_TILE)
    tiles = heads * n_rg * n_qt
    waves = -(-tiles // SM90_BLOCKS)
    blocks = min(SM90_BLOCKS, tiles)
    dev = q.device
    counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
    timeouts = torch.zeros((1,), dtype=torch.int32, device=dev)
    fails = torch.zeros((SM90_BLOCKS * sm90.REPLICA_WARPGROUPS, sm90.FAIL_FIELDS), dtype=torch.int64, device=dev)

    if bias_mode == "u8":
        bias_view = staged.view(-1, step_words_u8(key_chunk))
    elif bias_mode == "fp32_c64":
        bias_view = staged.view(torch.int32).view(-1, SM90_QUERY_TILE * 64)
    else:
        bias_view = staged.view(torch.int32).view(-1, (SM90_QUERY_TILE * SM90_KEY_TILE) // 2)

    tensors = (
        sm90.kernel_view(q),
        sm90.kernel_view(k),
        sm90.kernel_view(v),
        sm90.kernel_view(out),
        bias_view,
        bits,
        key_in_bits,
        key_val_bits,
    )
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, fails)]
    fence_arg = 1 if fence else 0
    diag = sm90.replica_diag()
    scale_log2 = float(scale * LOG2E)
    args += [n, band, n_rg, n_qt, tiles, order[0], order[1], fence_arg, scale_log2, budget_ns, diag, blocks]
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    cfg_key = (
        (
            "mp_attn", key_chunk, bias_mode, q_in_registers, b_stages, q_stages, p_split,
            row_group, use_sum_mma, fused_vote, dbl_p, raw_max, poly_div, fast_wait, spec_max, spec_pp,
            spec_df, inplace_acc, pre_ex2, vote_before_wait,
        )
        + tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors)
    )
    compiled = _COMPILED_MP.get(cfg_key)
    if compiled is None:
        kern = cute_mp.MixedPrecAttention(
            key_chunk=key_chunk,
            bias_mode=bias_mode,
            q_in_registers=q_in_registers,
            b_stages=b_stages,
            q_stages=q_stages,
            p_split=p_split,
            row_group=row_group,
            use_sum_mma=use_sum_mma,
            fused_vote=fused_vote,
            dbl_p=dbl_p,
            raw_max=raw_max,
            poly_div=poly_div,
            fast_wait=fast_wait,
            spec_max=spec_max,
            spec_pp=spec_pp,
            spec_df=spec_df,
            inplace_acc=inplace_acc,
            pre_ex2=pre_ex2,
            vote_before_wait=vote_before_wait,
        )
        compiled = _COMPILED_MP[cfg_key] = cute.compile(kern, *args, stream)
    compiled(*args, stream)
    status = (fails[:, 0] != 0).any().to(torch.int32).view(1)
    eff_stages = (3 if (bias_mode == "u8" or row_group == 2) else 2) if b_stages is None else b_stages
    res = {
        "status": status,
        "fails": fails,
        "timeouts": timeouts,
        "counters": counters,
        "mask_path": "fold",
        "bias_slots": eff_stages,
    }
    if return_compiled:
        res["compiled"] = compiled
    return res


def band_attention_mp_i8pv(
    q: torch.Tensor,
    k: torch.Tensor,
    v_t_i8: torch.Tensor,
    v_scale: torch.Tensor,
    staged: torch.Tensor,
    bits: torch.Tensor,
    key_in_bits: torch.Tensor,
    key_val_bits: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 32,
    bias_mode: str = "bf16",
    q_in_registers: bool = False,
    b_stages: int | None = None,
    q_stages: int = 2,
    order: tuple[int, int] = SM90_ORDER,
    fence: bool = True,
    budget_ns: int = sm90.WAIT_BUDGET_NS,
    return_compiled: bool = False,
) -> dict:
    """Launch Hopper SM90 ``MixedPrecInt8PvAttention`` (BF16 QK + native INT8 U8xS8 PV) on one band."""
    if not torch.cuda.is_available() or q.device.type != "cuda":
        raise RuntimeError("MixedPrecInt8PvAttention requires a CUDA device and CUDA tensors")
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError(f"MixedPrecInt8PvAttention requires sm_90a, got {torch.cuda.get_device_capability(q.device)}")
    band, heads, n, dims = q.shape
    if dims != DIMS or q.dtype != torch.bfloat16 or k.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise NotImplementedError("MixedPrecInt8PvAttention requires BF16 Q, K, and output of head size 32")
    if v_t_i8.dtype != torch.int8 or v_scale.dtype != torch.float32:
        raise NotImplementedError("MixedPrecInt8PvAttention requires int8 v_t_i8 and float32 v_scale")
    if key_chunk not in MP_KEY_CHUNKS or bias_mode not in MP_BIAS_MODES:
        raise ValueError(f"unsupported config: key_chunk={key_chunk}, bias_mode={bias_mode}")
    sm90.check_order(*order)

    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from src.kernels import _triattn_sm90_mp_cute as cute_mp

    n_rg, n_qt = sm90.tile_counts(n, band)
    tiles = heads * n_rg * n_qt
    waves = -(-tiles // SM90_BLOCKS)
    blocks = min(SM90_BLOCKS, tiles)
    dev = q.device
    counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
    timeouts = torch.zeros((1,), dtype=torch.int32, device=dev)
    fails = torch.zeros((SM90_BLOCKS * sm90.REPLICA_WARPGROUPS, sm90.FAIL_FIELDS), dtype=torch.int64, device=dev)

    if bias_mode == "u8":
        bias_view = staged.view(-1, step_words_u8(key_chunk))
    else:
        bias_view = staged.view(torch.int32).view(-1, (SM90_QUERY_TILE * SM90_KEY_TILE) // 2)

    tensors = (
        sm90.kernel_view(q),
        sm90.kernel_view(k),
        v_t_i8.permute(2, 3, 0, 1),   # [DIMS=32, n_pad, band, H], K-major stride 1 along n_pad
        v_scale.permute(2, 0, 1),     # [DIMS=32, band, H]
        sm90.kernel_view(out),
        bias_view,
        bits,
        key_in_bits,
        key_val_bits,
    )
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, fails)]
    fence_arg = 1 if fence else 0
    diag = sm90.replica_diag()
    scale_log2 = float(scale * LOG2E)
    args += [n, band, n_rg, n_qt, tiles, order[0], order[1], fence_arg, scale_log2, budget_ns, diag, blocks]
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    cfg_key = (
        ("mp_i8pv", key_chunk, bias_mode, q_in_registers, b_stages, q_stages)
        + tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors)
    )
    compiled = _COMPILED_MP.get(cfg_key)
    if compiled is None:
        kern = cute_mp.MixedPrecInt8PvAttention(
            key_chunk=key_chunk,
            bias_mode=bias_mode,
            q_in_registers=q_in_registers,
            b_stages=b_stages,
            q_stages=q_stages,
        )
        compiled = _COMPILED_MP[cfg_key] = cute.compile(kern, *args, stream)
    compiled(*args, stream)
    status = (fails[:, 0] != 0).any().to(torch.int32).view(1)
    eff_stages = 3 if b_stages is None else b_stages
    res = {
        "status": status,
        "fails": fails,
        "timeouts": timeouts,
        "counters": counters,
        "mask_path": "fold",
        "bias_slots": eff_stages,
    }
    if return_compiled:
        res["compiled"] = compiled
    return res


@cache
def _get_fp16_triton_kernels():
    """Lazily build and cache Triton kernel for FP16-acc compact 128-key bias staging."""
    global tl
    import triton
    import triton.language as tl_mod

    tl = tl_mod

    @triton.jit
    def _stage_bias_fp16_kernel(
        Bias,
        KeyValid,
        Out,
        n,
        n_qt,
        n_kt,
        stride_bh,
        stride_bq,
        stride_bk,
        HAS_KEY_VALID: tl.constexpr,
        INV_SCALE_C: tl.constexpr,
    ):
        # Grid: (H * n_qt, n_kt * 4). One program stages one 128x32 query-key chunk directly into [4, 2, 2, 128, 4] Int32.
        pid_hq = tl.program_id(0)
        kc = tl.program_id(1)
        h = pid_hq // n_qt
        qt = pid_hq - h * n_qt
        kt = kc // 4
        c = kc - kt * 4

        k_off = tl.arange(0, 32)
        k_idx = kc * 32 + k_off
        k_in = k_idx < n
        if HAS_KEY_VALID:
            k_val = (tl.load(KeyValid + k_idx, mask=k_in, other=0) != 0) & k_in
        else:
            k_val = k_in

        r8 = tl.arange(0, 8)
        lane32 = tl.arange(0, 32)
        jg_idx = tl.arange(0, 2)
        w4_idx = tl.arange(0, 4)
        b_head = Bias + h * stride_bh
        step_off = (pid_hq * n_kt + kt) * 8192

        for h2 in tl.static_range(2):
            for w in tl.static_range(4):
                qloc = 64 * h2 + 16 * w
                q0_idx = qt * 128 + qloc + r8
                q1_idx = q0_idx + 8
                q0_in = q0_idx < n
                q1_in = q1_idx < n

                raw0 = (
                    tl.load(
                        b_head + q0_idx[:, None] * stride_bq + k_idx[None, :] * stride_bk,
                        mask=q0_in[:, None] & k_val[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    * INV_SCALE_C
                )
                raw1 = (
                    tl.load(
                        b_head + q1_idx[:, None] * stride_bq + k_idx[None, :] * stride_bk,
                        mask=q1_in[:, None] & k_val[None, :],
                        other=0.0,
                    ).to(tl.float32)
                    * INV_SCALE_C
                )

                # Clamp finite scaled values to FP16 normal/subnormal range while keeping -inf / +inf as -inf / 65504.
                fin0 = tl.abs(raw0) < float("inf")
                fin1 = tl.abs(raw1) < float("inf")
                cl0 = tl.where(fin0, tl.minimum(tl.maximum(raw0, -65504.0), 65504.0), raw0)
                cl1 = tl.where(fin1, tl.minimum(tl.maximum(raw1, -65504.0), 65504.0), raw1)

                f0 = tl.where(q0_in[:, None], tl.where(k_val[None, :], cl0, float("-inf")), 0.0).to(tl.float16)
                f1 = tl.where(q1_in[:, None], tl.where(k_val[None, :], cl1, float("-inf")), 0.0).to(tl.float16)

                u0 = f0.to(tl.uint16, bitcast=True).to(tl.int32)
                u1 = f1.to(tl.uint16, bitcast=True).to(tl.int32)
                u0_e, u0_o = tl.split(tl.reshape(u0, (8, 16, 2)))
                u1_e, u1_o = tl.split(tl.reshape(u1, (8, 16, 2)))
                w0 = u0_e | (u0_o << 16)
                w1 = u1_e | (u1_o << 16)

                # Pack (i=2, lr=8, jg=2, j2=2, lc=4) -> (jg=2, lane32=32, words4=4)
                both = tl.join(w0, w1)  # (8, 16, 2) = (lr, 16, i)
                both5 = tl.reshape(both, (8, 2, 2, 4, 2))  # (lr, jg, j2, lc, i)
                out_t = tl.reshape(tl.permute(both5, (1, 0, 3, 2, 4)), (2, 32, 4))
                out_addr = (
                    step_off
                    + (c * 2 + h2) * 1024
                    + jg_idx[:, None, None] * 512
                    + (32 * w + lane32[None, :, None]) * 4
                    + w4_idx[None, None, :]
                )
                tl.store(Out + out_addr, out_t)

    return _stage_bias_fp16_kernel


def _tile_view_fp16(staged: torch.Tensor, qt: int) -> torch.Tensor:
    """View query tile ``qt`` of ``[H, n_qt, n_kt, 4, 2, 2, 128, 4]`` Int32 as ``uint16`` ``(h, h2, w4, i, lr, kt, c, jg, j2, lc, kk)``."""
    heads, _, n_kt = staged.shape[:3]
    u16 = staged[:, qt].view(torch.uint16).view(heads, n_kt, 4, 2, 2, 4, 8, 4, 2, 2, 2)
    return u16.permute(0, 3, 5, 9, 6, 1, 2, 4, 8, 7, 10)


def stage_bias_fp16(
    bias: torch.Tensor,
    scale: float,
    key_valid: torch.Tensor | None = None,
    *,
    backend: str = "auto",
) -> torch.Tensor:
    """Stage ``bias / scale`` into FP16 raw-accumulator 128-key word layout ``[H, n_qt, n_kt, 4, 2, 2, 128, 4]`` Int32."""
    if bias.dim() != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"bias must be [H, N, N], got {tuple(bias.shape)}")
    heads, n, _ = bias.shape
    if key_valid is not None and (key_valid.dtype != torch.bool or tuple(key_valid.shape) != (n,)):
        raise ValueError(f"key_valid must be bool [{n}], got {key_valid.dtype} {tuple(key_valid.shape)}")
    n_qt, n_kt = -(-n // SM90_QUERY_TILE), -(-n // SM90_KEY_TILE)
    inv_scale = float(1.0 / scale)

    use_triton = (backend == "triton") or (backend == "auto" and bias.is_cuda)
    if use_triton:
        if not bias.is_cuda:
            raise RuntimeError("Triton stage_bias_fp16 requires CUDA tensors")
        kernel = _get_fp16_triton_kernels()
        staged = torch.empty((heads, n_qt, n_kt, 4, 2, 2, 128, 4), dtype=torch.int32, device=bias.device)
        kv_u8 = (
            key_valid.to(torch.uint8).contiguous()
            if key_valid is not None
            else torch.empty(1, dtype=torch.uint8, device=bias.device)
        )
        kernel[(heads * n_qt, n_kt * 4)](
            bias,
            kv_u8,
            staged,
            n,
            n_qt,
            n_kt,
            bias.stride(0),
            bias.stride(1),
            bias.stride(2),
            HAS_KEY_VALID=key_valid is not None,
            INV_SCALE_C=inv_scale,
            num_warps=4,
        )
        return staged

    if backend not in ("auto", "torch"):
        raise ValueError(f"unsupported backend {backend!r}")
    dev = bias.device
    staged = torch.empty((heads, n_qt, n_kt, 4, 2, 2, 128, 4), dtype=torch.int32, device=dev)
    kp = n_kt * SM90_KEY_TILE
    k_val_full = torch.zeros((kp,), dtype=torch.bool, device=dev)
    k_val_full[:n] = key_valid if key_valid is not None else True

    tile = torch.empty((heads, SM90_QUERY_TILE, kp), dtype=torch.float16, device=dev)
    for qt in range(n_qt):
        q0 = qt * SM90_QUERY_TILE
        rows = min(SM90_QUERY_TILE, n - q0)
        tile.zero_()
        scaled = bias[:, q0:q0 + rows].float() * inv_scale
        fin = torch.isfinite(scaled)
        clamped = torch.where(fin, scaled.clamp(-65504.0, 65504.0), scaled)
        tile[:, :rows, :n] = clamped.to(torch.float16)
        tile[:, :rows, :kp] = torch.where(k_val_full[None, None, :], tile[:, :rows, :kp], float("-inf"))
        u16 = tile.view(torch.uint16).view(heads, 2, 4, 2, 8, n_kt, 4, 2, 2, 4, 2)
        _tile_view_fp16(staged, qt).copy_(u16)
    return staged


def unstage_bias_fp16(staged: torch.Tensor, n: int) -> torch.Tensor:
    """Inverse of ``stage_bias_fp16``: reconstruct ``[H, N, N]`` float16 bias-over-scale tensor."""
    heads, n_qt, n_kt = staged.shape[:3]
    out = torch.empty((heads, n_qt * SM90_QUERY_TILE, n_kt * SM90_KEY_TILE), dtype=torch.float16, device=staged.device)
    out_u16 = out.view(torch.uint16)
    for qt in range(n_qt):
        q0 = qt * SM90_QUERY_TILE
        out_u16[:, q0:q0 + SM90_QUERY_TILE].view(heads, 2, 4, 2, 8, n_kt, 4, 2, 2, 4, 2).copy_(
            _tile_view_fp16(staged, qt)
        )
    return out[:, :n, :n].contiguous()


def stage_call_fp16(
    bias: torch.Tensor,
    scale: float,
    key_mask: torch.Tensor | None,
    *,
    backend: str = "auto",
) -> dict:
    """Validate rank-1 key mask and stage FP16 bias for ``band_attention_fp16``."""
    fold = sm90.rank_one(key_mask) if key_mask is not None else None
    if key_mask is not None and fold is None:
        raise NotImplementedError("Fp16AccAttention requires a rank-1 key mask (AF3 pair mask)")
    seq_valid = None if fold is None else fold[1]
    staged = stage_bias_fp16(bias, scale, seq_valid, backend=backend)
    return {
        "staged": staged,
        "seq_valid": seq_valid,
        "bias_mode": "fp16",
        "key_chunk": 32,
    }


@torch.no_grad()
def reference_fp16_attention(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    bias_div_scale: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 32,
) -> torch.Tensor:
    """Exact PyTorch oracle for ``Fp16AccAttention``: k=16+16 FP16 Q@K^T + FP16 bias -> FP16 softmax -> FP32 P@V -> FP16."""
    if key_chunk not in (32, 64, 128):
        raise ValueError(f"reference_fp16_attention expects key_chunk in (32, 64, 128), got {key_chunk}")
    qh = q.to(torch.float16)
    kh = k.to(torch.float16)
    vf = v.float()
    b16 = bias_div_scale.to(torch.float16)
    scale_log2 = torch.tensor(float(scale * LOG2E), dtype=torch.float16, device=q.device)
    band, heads, n, _ = qh.shape

    out = torch.empty((band, heads, n, DIMS), dtype=torch.float16, device=q.device)
    for bi in range(band):
        km = key_mask[bi]
        any_valid = bool(km.any().item())
        if not any_valid:
            out[bi].zero_()
            continue
        qb = qh[bi]
        kb = kh[bi]
        vb = vf[bi]
        dot0 = torch.matmul(qb[..., :16], kb[..., :16].transpose(-1, -2))
        dot1 = torch.matmul(qb[..., 16:], kb[..., 16:].transpose(-1, -2))
        s = (b16 + dot0 + dot1).to(torch.float16)
        s = torch.where(km[None, None, :], s, torch.full_like(s, float("-inf")))
        s_l2 = s * scale_log2
        m = s_l2.max(dim=-1, keepdim=True).values
        m = torch.where(torch.isfinite(m), m, torch.zeros_like(m))
        p = torch.exp2(s_l2 - m).to(torch.float16)
        p = torch.where(km[None, None, :], p, torch.zeros_like(p))
        row_sum = p.float().sum(dim=-1, keepdim=True)
        inv = torch.where(row_sum > 0.0, 1.0 / row_sum, torch.zeros_like(row_sum))
        pv = torch.matmul(p.float(), vb)
        out[bi] = (pv * inv).to(torch.float16)
    return out


def attention_fp16_smem_bytes(
    *,
    row_group: int = SM90_ROW_GROUP,
    q_stages: int = 2,
    k_stages: int | None = None,
    kv_stages: int = 2,
    b_stages: int = 2,
    q_in_registers: bool = True,
    use_sum_mma: bool = True,
    bias_step_64: bool = False,
    split_q: bool = False,
    pv_smem_o: bool = False,
    cluster_m: int = 1,
) -> int:
    """Exact shared-memory byte budget of ``Fp16AccAttention`` (must fit SM90 limit 232,448 B)."""
    if split_q:
        if row_group not in (2, 3):
            raise ValueError(f"split_q=True requires row_group in (2, 3), got {row_group}")
    elif row_group not in (3, 4):
        raise ValueError(f"row_group must be 3 or 4, got {row_group}")
    valid_b4_s64 = (
        b_stages == 4 and bias_step_64 and split_q and row_group == 2
        and kv_stages == 4 and q_stages == 2 and q_in_registers and cluster_m == 1
    )
    if q_stages not in (1, 2) or kv_stages not in (2, 3, 4) or (b_stages not in (2, 3) and not valid_b4_s64):
        raise ValueError(
            f"unsupported stage config: q_stages={q_stages}, kv_stages={kv_stages}, b_stages={b_stages}"
        )
    eff_k_stages = kv_stages if k_stages is None else k_stages
    sep_k_stages = eff_k_stages != kv_stages
    if sep_k_stages and not (
        eff_k_stages == 3 and kv_stages == 4 and split_q and row_group == 2
        and q_stages == 1 and b_stages == 3 and q_in_registers and (not bias_step_64) and cluster_m == 1
    ):
        raise ValueError(
            "decoupled k_stages!=kv_stages requires k_stages=3, kv_stages=4, split_q=True, "
            "row_group=2, q_stages=1, b_stages=3, q_in_registers=True, bias_step_64=False, cluster_m=1"
        )
    if kv_stages == 3 and not (
        (split_q and row_group == 2) or (row_group == 3 and q_stages == 1 and q_in_registers)
    ):
        raise ValueError(
            "kv_stages=3 requires row_group=3, q_stages=1, and q_in_registers=True (or split_q=True, row_group=2)"
        )
    if kv_stages == 4 and not (
        split_q and row_group == 2 and (
            b_stages == 2
            or (b_stages == 3 and q_stages == 1 and q_in_registers and not bias_step_64)
            or valid_b4_s64
        )
    ):
        raise ValueError(
            "kv_stages=4 requires split_q=True, row_group=2, and "
            "(b_stages=2, (b_stages=3, q_stages=1, q_in_registers=True, bias_step_64=False), "
            "or (b_stages=4, bias_step_64=True, q_stages=2, q_in_registers=True, cluster_m=1))"
        )
    if cluster_m not in (1, 2, 4):
        raise ValueError(f"cluster_m must be 1, 2, or 4, got {cluster_m}")

    def align(x: int, a: int) -> int:
        return -(-x // a) * a

    share_qk = (
        ((kv_stages == 3) and (row_group == 3) and (not bias_step_64))
        or (pv_smem_o and q_stages == 1 and q_in_registers and (not split_q))
        or (
            split_q and row_group == 2 and kv_stages == 4 and b_stages == 3
            and q_stages == 1 and q_in_registers and (not bias_step_64) and (not sep_k_stages)
        )
    )
    sq_bytes = 0 if share_qk else SM90_QUERY_TILE * DIMS * 2 * q_stages * row_group
    sk_bytes = SM90_QUERY_TILE * DIMS * 2 * eff_k_stages * row_group
    sv_bytes = SM90_QUERY_TILE * DIMS * 2 * kv_stages * row_group
    step_words = (SM90_QUERY_TILE * (64 if bias_step_64 else SM90_KEY_TILE)) // 2
    cons_wgs = row_group * 2 if split_q else row_group
    warpgroups = 1 + cons_wgs
    bars = 2 * q_stages + 2 * kv_stages + (3 if cluster_m > 1 else 2) * b_stages + (
        eff_k_stages if sep_k_stages else 0
    )
    off = align(8 * bars + 8 * warpgroups * sm90.FAIL_FIELDS, 8) + warpgroups * 2
    sizes = [sk_bytes, sv_bytes] if sq_bytes == 0 else [sq_bytes, sk_bytes, sv_bytes]
    if use_sum_mma:
        sizes.append(512)
    if pv_smem_o:
        sizes.append(cons_wgs * SM90_QUERY_TILE * (16 if split_q else DIMS) * 4)
    for size in sizes:
        off = align(off, 1024) + size
    off = align(off, 128) + 4 * step_words * b_stages
    total = align(off, 1024)
    if total > sm90.SM90_BLOCK_SMEM:
        raise ValueError(f"SMEM budget {total} B exceeds SM90 limit {sm90.SM90_BLOCK_SMEM} B")
    return total


def band_attention_fp16(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    staged: torch.Tensor,
    bits: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 32,
    quad_pairs: int = 0,
    row_group: int = SM90_ROW_GROUP,
    q_stages: int = 2,
    k_stages: int | None = None,
    kv_stages: int = 2,
    b_stages: int = 2,
    q_in_registers: bool = True,
    preload_bias: bool = False,
    early_b_load: bool = False,
    no_dep0: bool = False,
    dbl_s: bool = False,
    split_pv: bool = False,
    split_pv_v2: bool = False,
    sched_fence: bool = False,
    bias_step_64: bool = False,
    diag_order: bool = True,
    diag_keys: bool = False,
    use_sum_mma: bool = True,
    interleave_quad: bool = False,
    half_pp: int = 0,
    inplace_sp: bool = False,
    split_q: bool = False,
    pv_fp16_flush: int = 0,
    pv_smem_o: bool = False,
    fast_desc: bool = False,
    pre_vmax: bool = False,
    quad_iadd3: bool = False,
    opt_loop: bool = False,
    ping_pong: bool = False,
    preload_c1_bias: bool = False,
    preload_all_bias: bool = False,
    early_trywait: bool = False,
    preload_c0_mid: bool = False,
    lo32_loop: bool = False,
    quad_iadd3_imm: bool = False,
    init_stagger: bool = False,
    early_b_rel: bool = False,
    preload_c0_ebr: bool = False,
    interleave_vmax: bool = False,
    pv_sum_intlv: bool = False,
    htw_p0: bool = False,
    spec_mufu: bool = False,
    spec_mufu_lr: bool = False,
    mid_b_rel: bool = False,
    split_kv_tw: bool = False,
    vec_epilogue: bool = False,
    split_mufu: bool = False,
    late_b_tw: bool = False,
    sum_f16: bool = False,
    uniform_reg_free: bool = False,
    early_eb: bool = False,
    pv_f16_lo: bool = False,
    epilogue_recompute: bool = False,
    sum_f16_single: bool = False,
    mufu_sched_barrier: bool = False,
    ping_pong_v2: bool = False,
    split_mufu_v4: bool = False,
    cluster_m: int = 1,
    max_clusters: int = 0,
    order: tuple[int, int] = SM90_ORDER,
    fence: bool = True,
    budget_ns: int = sm90.WAIT_BUDGET_NS,
    return_compiled: bool = False,
) -> dict:
    """Launch Hopper SM90 ``Fp16AccAttention`` on one band. Fails clearly without SM90 CUDA / CuTe DSL."""
    if key_chunk not in (32, 64, 128):
        raise ValueError(f"key_chunk must be 32, 64, or 128, got {key_chunk}")
    if key_chunk == 128 and (not split_q or pv_fp16_flush != 0 or bias_step_64 or dbl_s):
        raise ValueError(
            "key_chunk=128 requires split_q=True, pv_fp16_flush=0, bias_step_64=False, dbl_s=False"
        )
    if quad_pairs not in (0, 1, 2, 3, 4, 8):
        raise ValueError(f"quad_pairs must be one of (0, 1, 2, 3, 4, 8), got {quad_pairs}")
    if dbl_s and not (key_chunk == 32 or (split_q and key_chunk == 64)):
        raise ValueError(
            f"dbl_s requires key_chunk=32 (or split_q=True, key_chunk=64), got {key_chunk}"
        )
    if split_pv and (key_chunk != 64 or no_dep0 or dbl_s):
        raise ValueError("split_pv requires key_chunk=64, no_dep0=False, dbl_s=False")
    if half_pp not in (0, 2, 4):
        raise ValueError(f"half_pp must be 0, 2, or 4, got {half_pp}")
    if half_pp == 4 and key_chunk != 32:
        raise ValueError(f"half_pp=4 requires key_chunk=32, got {key_chunk}")
    if half_pp != 0 and (split_pv or no_dep0 or dbl_s or not use_sum_mma):
        raise ValueError("half_pp requires split_pv=False, no_dep0=False, dbl_s=False, use_sum_mma=True")
    if inplace_sp and (split_pv or no_dep0 or dbl_s or preload_bias or not use_sum_mma or half_pp != 0):
        raise ValueError(
            "inplace_sp requires split_pv=False, no_dep0=False, dbl_s=False, preload_bias=False, "
            "use_sum_mma=True, half_pp=0"
        )
    if split_pv_v2 and (
        key_chunk != 64 or split_pv or dbl_s or preload_bias or not use_sum_mma or half_pp != 0 or inplace_sp
        or (no_dep0 and (sched_fence or pv_fp16_flush != 0))
    ):
        raise ValueError(
            "split_pv_v2 requires key_chunk=64, split_pv=False, dbl_s=False, preload_bias=False, "
            "use_sum_mma=True, half_pp=0, inplace_sp=False (no_dep0 disallows sched_fence and pv_fp16_flush)"
        )
    if bias_step_64 and (half_pp != 0 or inplace_sp or preload_bias or dbl_s):
        raise ValueError(
            "bias_step_64 requires half_pp=0, inplace_sp=False, preload_bias=False, dbl_s=False"
        )
    if sched_fence and (no_dep0 or preload_bias or half_pp != 0 or inplace_sp):
        raise ValueError("sched_fence requires no_dep0=False, preload_bias=False, half_pp=0, inplace_sp=False")
    if split_q and (
        split_pv or split_pv_v2 or half_pp != 0 or inplace_sp or sched_fence or early_b_load or preload_bias
        or not use_sum_mma
    ):
        raise ValueError(
            "split_q requires split_pv=False, split_pv_v2=False, half_pp=0, inplace_sp=False, "
            "sched_fence=False, early_b_load=False, preload_bias=False, use_sum_mma=True"
        )
    if pv_fp16_flush not in (0, 1, 2):
        raise ValueError(f"pv_fp16_flush must be 0, 1, or 2, got {pv_fp16_flush}")
    if pv_smem_o and pv_fp16_flush == 0:
        raise ValueError("pv_smem_o requires pv_fp16_flush in (1, 2)")
    if pv_fp16_flush != 0 and (not use_sum_mma or half_pp != 0 or inplace_sp or preload_bias or split_pv):
        raise ValueError(
            "pv_fp16_flush requires use_sum_mma=True, half_pp=0, inplace_sp=False, preload_bias=False, split_pv=False"
        )
    if fast_desc and (
        not q_in_registers or not use_sum_mma or half_pp != 0 or inplace_sp or pv_fp16_flush != 0
        or preload_bias or split_pv or early_b_load
    ):
        raise ValueError(
            "fast_desc requires q_in_registers=True, use_sum_mma=True, half_pp=0, inplace_sp=False, "
            "pv_fp16_flush=0, preload_bias=False, split_pv=False, early_b_load=False"
        )
    if pre_vmax and (not use_sum_mma or pv_fp16_flush != 0):
        raise ValueError("pre_vmax requires use_sum_mma=True and pv_fp16_flush=0")
    if quad_iadd3 and (not pre_vmax or not split_q):
        raise ValueError("quad_iadd3 requires split_q=True and pre_vmax=True")
    valid_opt_b4_s64 = (
        b_stages == 4 and bias_step_64 and split_q and row_group == 2
        and kv_stages == 4 and q_stages == 2 and q_in_registers and cluster_m == 1
        and htw_p0 and mid_b_rel and late_b_tw and lo32_loop
        and preload_c1_bias and early_b_rel and not uniform_reg_free
    )
    if opt_loop and (
        not split_q or key_chunk != 64 or not fast_desc or not pre_vmax or not no_dep0
        or dbl_s or (bias_step_64 and not valid_opt_b4_s64) or not (
            (b_stages == 3 and kv_stages == 3)
            or (b_stages == 2 and kv_stages == 4)
            or (b_stages == 3 and kv_stages == 4 and q_stages == 1)
            or valid_opt_b4_s64
        )
        or pv_fp16_flush != 0 or not q_in_registers
    ):
        raise ValueError(
            "opt_loop requires split_q=True, key_chunk=64, fast_desc=True, pre_vmax=True, no_dep0=True, "
            "dbl_s=False, (b_stages=3, kv_stages=3), (b_stages=2, kv_stages=4), "
            "(b_stages=3, kv_stages=4, q_stages=1) with bias_step_64=False, "
            "or (b_stages=4, kv_stages=4, q_stages=2, bias_step_64=True, htw_p0/mid_b_rel/late_b_tw/lo32_loop/preload_c1_bias/early_b_rel, cluster_m=1), "
            "pv_fp16_flush=0, q_in_registers=True"
        )
    if ping_pong and not opt_loop:
        raise ValueError("ping_pong requires opt_loop=True")
    if preload_c1_bias and (not opt_loop or ping_pong):
        raise ValueError("preload_c1_bias requires opt_loop=True and ping_pong=False")
    if preload_all_bias and (not opt_loop or ping_pong or preload_c1_bias):
        raise ValueError("preload_all_bias requires opt_loop=True, ping_pong=False, and preload_c1_bias=False")
    if early_trywait and (not opt_loop or not preload_c1_bias or preload_all_bias or ping_pong):
        raise ValueError(
            "early_trywait requires opt_loop=True, preload_c1_bias=True, preload_all_bias=False, and ping_pong=False"
        )
    if preload_c0_mid and (not opt_loop or not preload_c1_bias or preload_all_bias or early_trywait or ping_pong):
        raise ValueError(
            "preload_c0_mid requires opt_loop=True, preload_c1_bias=True, preload_all_bias=False, "
            "early_trywait=False, and ping_pong=False"
        )
    if lo32_loop and (not opt_loop or not preload_c1_bias or preload_all_bias or ping_pong):
        raise ValueError(
            "lo32_loop requires opt_loop=True, preload_c1_bias=True, preload_all_bias=False, and ping_pong=False"
        )
    if quad_iadd3_imm and (not opt_loop or not (preload_c1_bias or preload_all_bias) or quad_iadd3 or interleave_quad):
        raise ValueError(
            "quad_iadd3_imm requires opt_loop=True, preload_c1_bias or preload_all_bias, "
            "quad_iadd3=False, and interleave_quad=False"
        )
    if init_stagger and (not opt_loop or not preload_c1_bias or ping_pong):
        raise ValueError("init_stagger requires opt_loop=True, preload_c1_bias=True, and ping_pong=False")
    if early_b_rel and (
        not opt_loop or not preload_c1_bias or not lo32_loop or preload_all_bias
        or early_trywait or preload_c0_mid or ping_pong
    ):
        raise ValueError(
            "early_b_rel requires opt_loop=True, preload_c1_bias=True, lo32_loop=True, "
            "preload_all_bias=False, early_trywait=False, preload_c0_mid=False, and ping_pong=False"
        )
    if preload_c0_ebr and not early_b_rel:
        raise ValueError("preload_c0_ebr requires early_b_rel=True")
    if interleave_vmax and (not opt_loop or not (preload_c1_bias or preload_all_bias)):
        raise ValueError("interleave_vmax requires opt_loop=True and preload_c1_bias or preload_all_bias")
    eff_k_stages = kv_stages if k_stages is None else k_stages
    sep_k_stages = eff_k_stages != kv_stages
    if sep_k_stages and not (
        eff_k_stages == 3 and kv_stages == 4 and split_q and row_group == 2
        and q_stages == 1 and b_stages == 3 and q_in_registers and (not bias_step_64)
        and opt_loop and preload_c1_bias and lo32_loop and early_b_rel and cluster_m == 1
    ):
        raise ValueError(
            "decoupled k_stages!=kv_stages requires k_stages=3, kv_stages=4, split_q=True, "
            "row_group=2, q_stages=1, b_stages=3, q_in_registers=True, bias_step_64=False, "
            "opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, cluster_m=1"
        )
    if pv_sum_intlv and not (lo32_loop and split_q and key_chunk == 64):
        raise ValueError("pv_sum_intlv requires lo32_loop=True, split_q=True, and key_chunk=64")
    if htw_p0 and (not early_b_rel or not lo32_loop or preload_c0_ebr):
        raise ValueError("htw_p0 requires early_b_rel=True, lo32_loop=True, and preload_c0_ebr=False")
    if spec_mufu and (
        not opt_loop or not preload_c1_bias or not early_b_rel or not lo32_loop
        or interleave_quad or quad_iadd3 or quad_iadd3_imm or quad_pairs != 3
    ):
        raise ValueError(
            "spec_mufu requires opt_loop=True, preload_c1_bias=True, early_b_rel=True, lo32_loop=True, "
            "interleave_quad=False, quad_iadd3=False, quad_iadd3_imm=False, quad_pairs=3"
        )
    if spec_mufu_lr and (
        not opt_loop or not preload_c1_bias or not early_b_rel or not lo32_loop
        or interleave_quad or quad_iadd3 or quad_iadd3_imm
        or (quad_pairs not in ((3, 4) if split_mufu else (3,)))
        or spec_mufu
    ):
        raise ValueError(
            "spec_mufu_lr requires opt_loop=True, preload_c1_bias=True, early_b_rel=True, lo32_loop=True, "
            "interleave_quad=False, quad_iadd3=False, quad_iadd3_imm=False, "
            "quad_pairs=3 (or 4 with split_mufu=True), spec_mufu=False"
        )
    if mid_b_rel and (
        not early_b_rel or not opt_loop or not preload_c1_bias or not lo32_loop or key_chunk != 64 or spec_mufu
    ):
        raise ValueError(
            "mid_b_rel requires early_b_rel=True, opt_loop=True, preload_c1_bias=True, lo32_loop=True, "
            "key_chunk=64, and spec_mufu=False"
        )
    if split_kv_tw and (not htw_p0 or spec_mufu):
        raise ValueError("split_kv_tw requires htw_p0=True and spec_mufu=False")
    if vec_epilogue and (not split_q or pv_fp16_flush != 0):
        raise ValueError("vec_epilogue requires split_q=True and pv_fp16_flush=0")
    if vec_epilogue and (
        out.ndim != 4
        or out.stride(-1) != 1
        or out.stride(0) % 2 != 0
        or out.stride(1) % 2 != 0
        or out.stride(2) % 2 != 0
        or out.data_ptr() % 4 != 0
    ):
        raise ValueError(
            f"vec_epilogue requires 4D out with stride(-1)==1, even outer strides, and 4-byte alignment; "
            f"got shape={tuple(out.shape)}, strides={tuple(out.stride())}, ptr={out.data_ptr()}"
        )
    if split_mufu and not spec_mufu_lr:
        raise ValueError("split_mufu requires spec_mufu_lr=True")
    if late_b_tw and (not htw_p0 or not mid_b_rel or not split_kv_tw or not spec_mufu_lr or not split_mufu):
        raise ValueError(
            "late_b_tw requires htw_p0=True, mid_b_rel=True, split_kv_tw=True, "
            "spec_mufu_lr=True, and split_mufu=True"
        )
    if sum_f16 and (
        not pv_sum_intlv or not lo32_loop or not split_q or key_chunk != 64
        or not opt_loop or not preload_c1_bias or not pre_vmax or pv_fp16_flush != 0
    ):
        raise ValueError(
            "sum_f16 requires pv_sum_intlv=True, lo32_loop=True, split_q=True, key_chunk=64, "
            "opt_loop=True, preload_c1_bias=True, pre_vmax=True, and pv_fp16_flush=0"
        )
    if uniform_reg_free and (
        not lo32_loop or not opt_loop or not split_q or not fast_desc
        or not late_b_tw or not vec_epilogue or sep_k_stages or ping_pong or pv_fp16_flush != 0
    ):
        raise ValueError(
            "uniform_reg_free requires lo32_loop=True, opt_loop=True, split_q=True, fast_desc=True, "
            "late_b_tw=True, vec_epilogue=True, sep_k_stages=False, ping_pong=False, and pv_fp16_flush=0"
        )
    if early_eb and (not split_mufu or not late_b_tw):
        raise ValueError("early_eb requires split_mufu=True and late_b_tw=True")
    if pv_f16_lo and (not uniform_reg_free or not sum_f16 or not no_dep0 or init_stagger):
        raise ValueError(
            "pv_f16_lo requires uniform_reg_free=True, sum_f16=True, no_dep0=True, and init_stagger=False"
        )
    if epilogue_recompute and (
        not vec_epilogue or not opt_loop or not fast_desc or not split_q
        or not q_in_registers or pv_fp16_flush != 0
    ):
        raise ValueError(
            "epilogue_recompute requires vec_epilogue=True, opt_loop=True, fast_desc=True, "
            "split_q=True, q_in_registers=True, and pv_fp16_flush=0"
        )
    if sum_f16_single and (not sum_f16 or not no_dep0 or pv_f16_lo or init_stagger or sep_k_stages):
        raise ValueError(
            "sum_f16_single requires sum_f16=True, no_dep0=True, pv_f16_lo=False, "
            "init_stagger=False, and sep_k_stages=False"
        )
    if mufu_sched_barrier and (not split_mufu or not late_b_tw):
        raise ValueError("mufu_sched_barrier requires split_mufu=True and late_b_tw=True")
    if ping_pong_v2 and (
        not opt_loop or not preload_c1_bias or not lo32_loop or not early_b_rel
        or not htw_p0 or not mid_b_rel or not late_b_tw or not split_q or row_group != 2
        or key_chunk != 64 or not fast_desc or ping_pong or init_stagger
        or pv_fp16_flush != 0 or sum_f16 or pv_f16_lo or cluster_m != 1
    ):
        raise ValueError(
            "ping_pong_v2 requires opt_loop=True, preload_c1_bias=True, lo32_loop=True, early_b_rel=True, "
            "htw_p0=True, mid_b_rel=True, late_b_tw=True, split_q=True, row_group=2, key_chunk=64, "
            "fast_desc=True, ping_pong=False, init_stagger=False, pv_fp16_flush=0, sum_f16=False, "
            "pv_f16_lo=False, cluster_m=1"
        )
    if split_mufu_v4 and (
        not split_mufu or not late_b_tw or not spec_mufu_lr or quad_pairs != 3
        or early_eb or mufu_sched_barrier
    ):
        raise ValueError(
            "split_mufu_v4 requires split_mufu=True, late_b_tw=True, spec_mufu_lr=True, "
            "quad_pairs=3, early_eb=False, mufu_sched_barrier=False"
        )
    if cluster_m not in (1, 2, 4):
        raise ValueError(f"cluster_m must be 1, 2, or 4, got {cluster_m}")
    if cluster_m > 1 and (not split_q or bias_step_64 or not opt_loop):
        raise ValueError("cluster_m > 1 requires split_q=True, opt_loop=True, and bias_step_64=False")
    if max_clusters < 0:
        raise ValueError(f"max_clusters must be >= 0, got {max_clusters}")
    if max_clusters > 0:
        if cluster_m == 1:
            raise ValueError("max_clusters > 0 requires cluster_m > 1")
        if max_clusters > SM90_BLOCKS // cluster_m:
            raise ValueError(
                f"max_clusters={max_clusters} exceeds SM90_BLOCKS // cluster_m ({SM90_BLOCKS // cluster_m})"
            )
    attention_fp16_smem_bytes(
        row_group=row_group,
        q_stages=q_stages,
        k_stages=k_stages,
        kv_stages=kv_stages,
        b_stages=b_stages,
        q_in_registers=q_in_registers,
        use_sum_mma=use_sum_mma,
        bias_step_64=bias_step_64,
        split_q=split_q,
        pv_smem_o=pv_smem_o,
        cluster_m=cluster_m,
    )
    if not torch.cuda.is_available() or q.device.type != "cuda":
        raise RuntimeError("Fp16AccAttention requires a CUDA device and CUDA tensors")
    if torch.cuda.get_device_capability(q.device) != (9, 0):
        raise RuntimeError(f"Fp16AccAttention requires sm_90a, got {torch.cuda.get_device_capability(q.device)}")
    band, heads, n, dims = q.shape
    if dims != DIMS or any(t.dtype != torch.float16 for t in (q, k, v, out)):
        raise NotImplementedError("Fp16AccAttention requires FP16 Q, K, V, and output of head size 32")
    sm90.check_order(*order)

    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from src.kernels import _triattn_sm90_fp16_cute as cute_fp16

    n_rg = -(-band // row_group)
    n_qt = -(-n // SM90_QUERY_TILE)
    if cluster_m > 1:
        n_cg = -(-n_rg // cluster_m)
        c_tiles = heads * n_cg * n_qt
        stride_clusters = max_clusters if max_clusters > 0 else (SM90_BLOCKS // cluster_m)
        waves = -(-c_tiles // stride_clusters)
        num_clusters = min(stride_clusters, c_tiles)
        blocks = num_clusters * cluster_m
        kernel_n_rg, kernel_tiles = n_cg, c_tiles
        kernel_sr = max(1, order[0] // cluster_m)
    else:
        tiles = heads * n_rg * n_qt
        stride_clusters = SM90_BLOCKS
        waves = -(-tiles // SM90_BLOCKS)
        blocks = min(SM90_BLOCKS, tiles)
        kernel_n_rg, kernel_tiles = n_rg, tiles
        kernel_sr = order[0]
    warpgroups = 1 + (row_group * 2 if split_q else row_group)
    dev = q.device
    counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
    timeouts = torch.zeros((1,), dtype=torch.int32, device=dev)
    fails = torch.zeros((SM90_BLOCKS * warpgroups, sm90.FAIL_FIELDS), dtype=torch.int64, device=dev)

    step_words = (SM90_QUERY_TILE * (64 if bias_step_64 else SM90_KEY_TILE)) // 2
    bias_view = staged.view(torch.int32).view(-1, step_words)
    if cluster_m > 1 and not bias_view.is_contiguous():
        bias_view = bias_view.contiguous()
    bias_ptr = int(bias_view.data_ptr())
    tensors = (
        sm90.kernel_view(q),
        sm90.kernel_view(k),
        sm90.kernel_view(v),
        sm90.kernel_view(out),
        bias_view,
        bits,
    )
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, fails)]
    fence_arg = 1 if fence else 0
    diag = sm90.replica_diag()
    scale_log2 = float(scale * LOG2E)
    out_ptr = int(out.data_ptr())
    out_sb = int(out.stride(0)) * 2
    out_sh = int(out.stride(1)) * 2
    out_sq = int(out.stride(2)) * 2
    args += [
        n, band, kernel_n_rg, n_qt, kernel_tiles, kernel_sr, order[1],
        fence_arg, scale_log2, budget_ns, diag, blocks, bias_ptr, stride_clusters,
        out_ptr, out_sb, out_sh, out_sq,
    ]
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    cfg_key = (
        (
            "fp16_acc",
            key_chunk,
            quad_pairs,
            row_group,
            q_stages,
            kv_stages,
            b_stages,
            q_in_registers,
            preload_bias,
            early_b_load,
            no_dep0,
            dbl_s,
            split_pv,
            split_pv_v2,
            sched_fence,
            bias_step_64,
            diag_order,
            diag_keys,
            use_sum_mma,
            interleave_quad,
            half_pp,
            inplace_sp,
            split_q,
            pv_fp16_flush,
            pv_smem_o,
            fast_desc,
            pre_vmax,
            quad_iadd3,
            opt_loop,
            ping_pong,
            preload_c1_bias,
            preload_all_bias,
            early_trywait,
            preload_c0_mid,
            lo32_loop,
            quad_iadd3_imm,
            init_stagger,
            early_b_rel,
            preload_c0_ebr,
            interleave_vmax,
            k_stages,
            pv_sum_intlv,
            htw_p0,
            spec_mufu,
            spec_mufu_lr,
            mid_b_rel,
            split_kv_tw,
            vec_epilogue,
            split_mufu,
            late_b_tw,
            sum_f16,
            uniform_reg_free,
            early_eb,
            pv_f16_lo,
            epilogue_recompute,
            sum_f16_single,
            mufu_sched_barrier,
            ping_pong_v2,
            split_mufu_v4,
            cluster_m,
        )
        + tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors)
    )
    compiled = _COMPILED_MP.get(cfg_key)
    if compiled is None:
        kern = cute_fp16.Fp16AccAttention(
            key_chunk=key_chunk,
            quad_pairs=quad_pairs,
            row_group=row_group,
            q_stages=q_stages,
            k_stages=k_stages,
            kv_stages=kv_stages,
            b_stages=b_stages,
            q_in_registers=q_in_registers,
            preload_bias=preload_bias,
            early_b_load=early_b_load,
            no_dep0=no_dep0,
            dbl_s=dbl_s,
            split_pv=split_pv,
            split_pv_v2=split_pv_v2,
            sched_fence=sched_fence,
            bias_step_64=bias_step_64,
            diag_order=diag_order,
            diag_keys=diag_keys,
            use_sum_mma=use_sum_mma,
            interleave_quad=interleave_quad,
            half_pp=half_pp,
            inplace_sp=inplace_sp,
            split_q=split_q,
            pv_fp16_flush=pv_fp16_flush,
            pv_smem_o=pv_smem_o,
            fast_desc=fast_desc,
            pre_vmax=pre_vmax,
            quad_iadd3=quad_iadd3,
            opt_loop=opt_loop,
            ping_pong=ping_pong,
            preload_c1_bias=preload_c1_bias,
            preload_all_bias=preload_all_bias,
            early_trywait=early_trywait,
            preload_c0_mid=preload_c0_mid,
            lo32_loop=lo32_loop,
            quad_iadd3_imm=quad_iadd3_imm,
            init_stagger=init_stagger,
            early_b_rel=early_b_rel,
            preload_c0_ebr=preload_c0_ebr,
            interleave_vmax=interleave_vmax,
            pv_sum_intlv=pv_sum_intlv,
            htw_p0=htw_p0,
            spec_mufu=spec_mufu,
            spec_mufu_lr=spec_mufu_lr,
            mid_b_rel=mid_b_rel,
            split_kv_tw=split_kv_tw,
            vec_epilogue=vec_epilogue,
            split_mufu=split_mufu,
            late_b_tw=late_b_tw,
            sum_f16=sum_f16,
            uniform_reg_free=uniform_reg_free,
            early_eb=early_eb,
            pv_f16_lo=pv_f16_lo,
            epilogue_recompute=epilogue_recompute,
            sum_f16_single=sum_f16_single,
            mufu_sched_barrier=mufu_sched_barrier,
            ping_pong_v2=ping_pong_v2,
            split_mufu_v4=split_mufu_v4,
            cluster_m=cluster_m,
        )
        compiled = _COMPILED_MP[cfg_key] = cute.compile(kern, *args, stream)
    compiled(*args, stream)
    status = (fails[:, 0] != 0).any().to(torch.int32).view(1)
    res = {
        "status": status,
        "fails": fails,
        "timeouts": timeouts,
        "counters": counters,
        "mask_path": "fold",
        "bias_slots": b_stages,
    }
    if return_compiled:
        res["compiled"] = compiled
    return res
