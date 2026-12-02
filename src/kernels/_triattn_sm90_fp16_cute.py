"""Hopper SM90 CuTe DSL FP16-accumulator triangle attention (FP16 HGMMA QK + FP16 bias + hybrid HFMA2-quad softmax + FP32 PV).

Key design points over BF16-QK / FP32-acc ``_triattn_sm90_mp_cute.py``:
- ``HGMMA.64x32x16.F16.F16.F16`` cuts QK Tensor Core cycles vs F32 accumulation and halves ``acc_s`` to 16 Int32 regs;
- compact FP16 bias staged in raw accumulator word order loads directly via 4x ``LDS.128`` per chunk with 0 unpacks;
- packed ``f16x2`` math handles 2 keys per instruction (``fma.rn.f16x2`` + ``ex2.approx.f16x2`` / degree-2 minimax ``exp2_quad_fp16x2``)
  with +7.0 log2 exponent shift (21-bit normal range down to ``2^-21``, threshold ``0x7800`` = 32768.0 via ``VIMNMX3.U16x2``);
- unmodified ``acc_s`` across fast path keeps exact raw scores available if the rare slow path triggers, including
  safe all-masked chunk-0 initialization (``neg = 1031.0`` -> triggers slow path with exact ``alpha = 0`` on first finite chunk);
- safe barrier IDs ``8, 9, 10`` avoid colliding with ``wg == 4`` when ``row_group == 4`` (640 threads, 231,424 B SMEM).
"""

import cuda.bindings.driver as cuda
import cutlass
import cutlass.cute as cute
import cutlass.utils as utils
import cutlass.utils.hopper_helpers as sm90_utils
from cutlass._mlir.dialects import llvm
from cutlass.cute.nvgpu import cpasync, warpgroup
from cutlass.cutlass_dsl import T, dsl_user_op

from src.kernels._triattn_sm90_cute import (
    BIAS_WARP,
    CONSUMER_REGS,
    DIAG_DRAIN,
    DIAG_WARP_FENCE,
    DIMS,
    DRAIN_NS,
    FAIL_FIELDS,
    FENCE_SLEEP_NS,
    FENCE_THREADS,
    FENCE_WARP,
    KV_WARP,
    LOADER_THREADS,
    ONES_N8,
    PRODUCER_REGS,
    WG,
    counter_load,
    decode,
    fence_arrive,
    fence_wait,
    fence_wait_warp,
    global_timer,
    nanosleep,
    release_read,
    warp_release,
)
from src.kernels._triattn_sm90_int8_cute import _tma_tile, quad_sum_f32
from src.kernels._triattn_sm90_mp_cute import issue_pv_kblocks, issue_qk_chunk, wait_mbar
from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_FENCE_STEPS,
    SM90_FENCE_TIMEOUT_NS,
    SM90_KEY_TILE,
    SM90_QUERY_TILE,
    SM90_ROW_GROUP,
)
from src.kernels.triattn_sm90 import fail_field

TILE_BYTES_FP16 = SM90_QUERY_TILE * DIMS * 2  # 8 KiB per FP16 [128, 32] row tile
PRODUCER_REGS_RG4, CONSUMER_REGS_RG4 = 32, 112  # 32*128 + 112*512 = 61,440 == 640*96 CTA pool
PRODUCER_REGS_SQ6, CONSUMER_REGS_SQ6 = 32, 72  # 32*128 + 72*768 = 59,392 <= 896*72 CTA pool

# Use named barriers >= 8 so RG=4 consumer barriers 1..4 never collide with producer fence/exit barriers.
BAR_TILE_DONE_FP16 = 8
BAR_FENCE_PASSED_FP16 = 9
BAR_LOADERS_DONE_FP16 = 10
BAR_PP_0 = 11
BAR_PP_1 = 12
BAR_PP_2 = 13


def _u32(x: int) -> int:
    return x - 0x100000000 if x >= 0x80000000 else x


C_M15 = _u32(0xCB80CB80)     # -15.0, -15.0
C_P7 = _u32(0x47004700)      # +7.0, +7.0 (128 * 2^7 = 16,384 < 65,504 guarantees overflow-free 128k FP16 PV/L)
C_P8H = _u32(0x48404840)     # +8.5, +8.5 (128 * 2^8.5 = 46,341 < 65,504 guarantees overflow-free 128k FP16 row-sum)
C_P9H = _u32(0x48C048C0)     # +9.5, +9.5 (64 * 2^9.5 = 46,341 < 65,504 guarantees overflow-free FP16 row-sum)
C_P15 = _u32(0x4B804B80)     # +15.0, +15.0
C_P16 = _u32(0x4C004C00)     # +16.0, +16.0
C_1039 = _u32(0x640F640F)    # +1039.0, +1039.0
C_M1039 = _u32(0xE40FE40F)   # -1039.0, -1039.0
C_C1 = _u32(0x39A039A0)      # c1 = 0.703125
C_C2 = _u32(0x33AE33AE)      # c2 = 0.239990234375
C_ONE = _u32(0x3C003C00)     # +1.0, +1.0
C_EMASK = _u32(0x7C007C00)   # IEEE FP16 exponent bits mask
C_IADD3_BIAS = _u32(0xC3FFC400)  # lane-0 (-0x3C00) guaranteed carry +1 -> lane-1 (-0x3C01) for packed IADD3 exp stitch
C_THRESH = _u32(0x78007800)  # +32768.0, +32768.0 (exp=30, max non-overflow threshold)
C_THRESH_RSUM = _u32(0x6C006C00)  # +4096.0, +4096.0 (guarantees 8 * 4096 <= 32,768 < 65,504 for HADD2 row-sum)
C_THRESH_FP16PV = _u32(0x5C005C00)  # +256.0, +256.0 (128 * 256 = 32,768 < 65,504 guarantees overflow-free acc_l_f16)
C_NEGINF = _u32(0xFC00FC00)  # -inf, -inf

# Quad-balanced (i=0, i=1) interleaved HFMA2-poly vs MUFU.EX2 schedules per 8 words in one 64-row half.
QUAD_MASKS: dict[int, tuple[bool, ...]] = {
    0: (False, False, False, False, False, False, False, False),
    1: (True, False, False, False, False, False, False, False),
    2: (True, False, False, False, False, True, False, False),
    3: (True, False, False, True, False, False, True, False),
    4: (True, False, False, True, True, False, False, True),
    8: (True, True, True, True, True, True, True, True),
}


@dsl_user_op
def pack_f32_to_f16x2_splat(x, *, loc=None, ip=None):
    """Convert scalar Float32 -> two identical FP16 lanes packed in Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %h; cvt.rn.f16.f32 %h, $1; mov.b32 $0, {%h, %h}; }",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_f16_lo(w, *, loc=None, ip=None):
    """Low FP16 lane of packed f16x2 Int32 -> Float32."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %h0, %h1; mov.b32 {%h0, %h1}, $1; cvt.f32.f16 $0, %h0; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_f16_hi(w, *, loc=None, ip=None):
    """High FP16 lane of packed f16x2 Int32 -> Float32."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %h0, %h1; mov.b32 {%h0, %h1}, $1; cvt.f32.f16 $0, %h1; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hfma2(a, b, c, *, loc=None, ip=None):
    """Packed f16x2 FMA: a * b + c in round-to-nearest-even."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c)],
            "fma.rn.f16x2 $0, $1, $2, $3;",
            "=r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hmax2(a, b, *, loc=None, ip=None):
    """Packed f16x2 lane-wise maximum (no NaNs for non-NaN inputs)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
            "max.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hmin2(a, b, *, loc=None, ip=None):
    """Packed f16x2 lane-wise minimum (no NaNs for non-NaN inputs)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
            "min.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hadd2(a, b, *, loc=None, ip=None):
    """Packed f16x2 addition in round-to-nearest-even."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
            "add.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hsub2(a, b, *, loc=None, ip=None):
    """Packed f16x2 subtraction in round-to-nearest-even."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
            "sub.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def hmul2(a, b, *, loc=None, ip=None):
    """Packed f16x2 multiplication in round-to-nearest-even."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b)],
            "mul.f16x2 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shf_l10_emask(t, *, loc=None, ip=None):
    """Shift exponent integer field in f16x2 left by 10 bits and mask IEEE FP16 exponent bits."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(t).ir_value(loc=loc, ip=ip), cutlass.Int32(C_EMASK).ir_value(loc=loc, ip=ip)],
            "{ .reg .b32 %s; shf.l.clamp.b32 %s, 0, $1, 10; and.b32 $0, %s, $2; }",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ex2_f16x2(x, *, loc=None, ip=None):
    """Packed hardware MUFU 2^x on f16x2 without .ftz so normal/subnormal range is preserved."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.f16x2 $0, $1;",
            "=r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ex2_f16_lo_i32(x, *, sched_barrier: bool = False, loc=None, ip=None):
    """Hardware MUFU 2^x on the low FP16 lane of packed f16x2 Int32, returned in low 16 bits of Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %a, %b, %e; mov.b32 {%a, %b}, $1; ex2.approx.f16 %e, %a; mov.b32 $0, {%e, %e}; }",
            "=r,r",
            has_side_effects=sched_barrier,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ex2_f16_hi_i32(x, *, sched_barrier: bool = False, loc=None, ip=None):
    """Hardware MUFU 2^x on the high FP16 lane of packed f16x2 Int32, returned in low 16 bits of Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %a, %b, %e; mov.b32 {%a, %b}, $1; ex2.approx.f16 %e, %b; mov.b32 $0, {%e, %e}; }",
            "=r,r",
            has_side_effects=sched_barrier,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f16_lo_lo_i32(lo_w, hi_w, *, loc=None, ip=None):
    """Pack low FP16 lane of ``lo_w`` (bits 15:0) and low FP16 lane of ``hi_w`` (bits 31:16) into Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(lo_w).ir_value(loc=loc, ip=ip), cutlass.Int32(hi_w).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %a, %u0, %b, %u1; mov.b32 {%a, %u0}, $1; mov.b32 {%b, %u1}, $2; mov.b32 $0, {%a, %b}; }",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ex2_and_quad_fused_fp16x2(
    z_mufu, z_quad, *, early_eb: bool = False, sched_barrier: bool = False, loc=None, ip=None
):
    """Fused MUFU+9-op quad 2^z separating scalar MUFU.EX2.F16 lanes and final pack across quad ops."""
    if early_eb:
        ptx = (
            "{"
            ".reg .b16 %a, %b, %ea, %eb;"
            ".reg .b32 %z, %t, %fl, %f, %p, %s;"
            "mov.b32 {%a, %b}, $2;"
            "ex2.approx.f16 %ea, %a;"
            "max.f16x2 %z, $3, $4;"
            "add.f16x2 %t, %z, $5;"
            "ex2.approx.f16 %eb, %b;"
            "add.f16x2 %fl, %t, $6;"
            "sub.f16x2 %f, %z, %fl;"
            "fma.rn.f16x2 %p, $7, %f, $8;"
            "fma.rn.f16x2 %p, %p, %f, $9;"
            "shf.l.clamp.b32 %s, 0, %t, 10;"
            "and.b32 %s, %s, $10;"
            "mul.f16x2 $1, %p, %s;"
            "mov.b32 $0, {%ea, %eb};"
            "}"
        )
    else:
        ptx = (
            "{"
            ".reg .b16 %a, %b, %ea, %eb;"
            ".reg .b32 %z, %t, %fl, %f, %p, %s;"
            "mov.b32 {%a, %b}, $2;"
            "ex2.approx.f16 %ea, %a;"
            "max.f16x2 %z, $3, $4;"
            "add.f16x2 %t, %z, $5;"
            "add.f16x2 %fl, %t, $6;"
            "sub.f16x2 %f, %z, %fl;"
            "ex2.approx.f16 %eb, %b;"
            "fma.rn.f16x2 %p, $7, %f, $8;"
            "fma.rn.f16x2 %p, %p, %f, $9;"
            "shf.l.clamp.b32 %s, 0, %t, 10;"
            "and.b32 %s, %s, $10;"
            "mul.f16x2 $1, %p, %s;"
            "mov.b32 $0, {%ea, %eb};"
            "}"
        )
    args = [
        cutlass.Int32(v).ir_value(loc=loc, ip=ip)
        for v in (z_mufu, z_quad, C_M15, C_1039, C_M1039, C_C2, C_C1, C_ONE, C_EMASK)
    ]
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        "=r,=r,r,r,r,r,r,r,r,r,r",
        has_side_effects=sched_barrier,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def ex2_2pair_quad_fused_fp16x2(
    z_mufu0, z_quad0, z_mufu1, z_quad1, *, loc=None, ip=None
):
    """Fused 2-pair MUFU+9-op quad 2^z keeping all 4 scalar MUFU.EX2.F16 spaced across 18 quad ops inside one asm."""
    ptx = (
        "{"
        ".reg .b16 %a0, %b0, %ea0, %eb0, %a1, %b1, %ea1, %eb1;"
        ".reg .b32 %z, %t, %fl, %f, %p, %s, %q0;"
        "mov.b32 {%a0, %b0}, $4;"
        "ex2.approx.f16 %ea0, %a0;"
        "max.f16x2 %z, $5, $8;"
        "add.f16x2 %t, %z, $9;"
        "add.f16x2 %fl, %t, $10;"
        "sub.f16x2 %f, %z, %fl;"
        "ex2.approx.f16 %eb0, %b0;"
        "fma.rn.f16x2 %p, $11, %f, $12;"
        "fma.rn.f16x2 %p, %p, %f, $13;"
        "shf.l.clamp.b32 %s, 0, %t, 10;"
        "and.b32 %s, %s, $14;"
        "mul.f16x2 %q0, %p, %s;"
        "mov.b32 {%a1, %b1}, $6;"
        "ex2.approx.f16 %ea1, %a1;"
        "max.f16x2 %z, $7, $8;"
        "add.f16x2 %t, %z, $9;"
        "add.f16x2 %fl, %t, $10;"
        "sub.f16x2 %f, %z, %fl;"
        "ex2.approx.f16 %eb1, %b1;"
        "fma.rn.f16x2 %p, $11, %f, $12;"
        "fma.rn.f16x2 %p, %p, %f, $13;"
        "shf.l.clamp.b32 %s, 0, %t, 10;"
        "and.b32 %s, %s, $14;"
        "mul.f16x2 $3, %p, %s;"
        "mov.b32 $0, {%ea0, %eb0};"
        "mov.b32 $1, %q0;"
        "mov.b32 $2, {%ea1, %eb1};"
        "}"
    )
    args = [
        cutlass.Int32(v).ir_value(loc=loc, ip=ip)
        for v in (z_mufu0, z_quad0, z_mufu1, z_quad1, C_M15, C_1039, C_M1039, C_C2, C_C1, C_ONE, C_EMASK)
    ]
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        "=r,=r,=r,=r,r,r,r,r,r,r,r,r,r,r,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [2], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def cvt_rn_f16x2_f32(lo_f32, hi_f32, *, loc=None, ip=None):
    """Pack two Float32 scalars to f16x2 Int32 (``lo_f32`` in bits 15:0, ``hi_f32`` in bits 31:16)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(lo_f32).ir_value(loc=loc, ip=ip), cutlass.Float32(hi_f32).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def st_global_b32(ptr_i64, val_i32, byte_off: int = 0, *, loc=None, ip=None):
    """32-bit global store ``st.global.b32 [ptr_i64 + byte_off], val_i32``."""
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip), cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip)],
        f"st.global.b32 [{addr_expr}], $1;",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def exp2_quad_fp16x2(zs, *, loc=None, ip=None):
    """Zero-MUFU packed f16x2 degree-2 minimax 2^z: exact +0 for z<=-15, <=0x7800 for z<=15, >0x7800 for z>15."""
    ptx = (
        "{"
        ".reg .b32 %z, %t, %fl, %f, %p, %s;"
        "max.f16x2 %z, $1, $2;"
        "min.f16x2 %z, %z, $3;"
        "add.f16x2 %t, %z, $4;"
        "add.f16x2 %fl, %t, $5;"
        "sub.f16x2 %f, %z, %fl;"
        "fma.rn.f16x2 %p, $6, %f, $7;"
        "fma.rn.f16x2 %p, %p, %f, $8;"
        "shf.l.clamp.b32 %s, 0, %t, 10;"
        "and.b32 %s, %s, $9;"
        "mul.f16x2 $0, %p, %s;"
        "}"
    )
    args = [
        cutlass.Int32(v).ir_value(loc=loc, ip=ip)
        for v in (zs, C_M15, C_P16, C_1039, C_M1039, C_C2, C_C1, C_ONE, C_EMASK)
    ]
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            args,
            ptx,
            "=r,r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def vmax3_u16x2(a, b, c, *, loc=None, ip=None):
    """Packed u16x2 3-input unsigned max (fuses to 1 Hopper VIMNMX3.U16x2 on sm_90a)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c)],
            "{ .reg .b32 %t; max.u16x2 %t, $1, $2; max.u16x2 $0, %t, $3; }",
            "=r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warpgroup_any_ne(val, ref, bar_id, *, loc=None, ip=None):
    """128-thread warpgroup-uniform OR check: returns 1 iff any thread in warpgroup has val != ref."""
    ptx = (
        "{"
        ".reg .pred %pin, %pout;"
        "setp.ne.b32 %pin, $1, $2;"
        "bar.red.or.pred %pout, $3, 128, %pin;"
        "selp.u32 $0, 1, 0, %pout;"
        "}"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(val).ir_value(loc=loc, ip=ip),
                cutlass.Int32(ref).ir_value(loc=loc, ip=ip),
                cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip),
            ],
            ptx,
            "=r,r,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def warp_sched_fence(dep, *, loc=None, ip=None):
    """Warp-local scheduling barrier pinned on ``dep`` so ptxas cannot hoist DEPBAR 0x0 above eval_p."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(dep).ir_value(loc=loc, ip=ip)],
            "bar.warp.sync 0xffffffff; mov.b32 $0, $1;",
            "=r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def exp2_quad_9op_fp16x2(zs, *, loc=None, ip=None):
    """9-op packed f16x2 degree-2 minimax 2^z for pre-checked z<=15 (omits upper clamp)."""
    ptx = (
        "{"
        ".reg .b32 %z, %t, %fl, %f, %p, %s;"
        "max.f16x2 %z, $1, $2;"
        "add.f16x2 %t, %z, $3;"
        "add.f16x2 %fl, %t, $4;"
        "sub.f16x2 %f, %z, %fl;"
        "fma.rn.f16x2 %p, $5, %f, $6;"
        "fma.rn.f16x2 %p, %p, %f, $7;"
        "shf.l.clamp.b32 %s, 0, %t, 10;"
        "and.b32 %s, %s, $8;"
        "mul.f16x2 $0, %p, %s;"
        "}"
    )
    args = [
        cutlass.Int32(v).ir_value(loc=loc, ip=ip)
        for v in (zs, C_M15, C_1039, C_M1039, C_C2, C_C1, C_ONE, C_EMASK)
    ]
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            args,
            ptx,
            "=r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def exp2_quad_iadd3_fp16x2(zs, *, loc=None, ip=None):
    """8-op packed f16x2 degree-2 minimax 2^z fusing ``p + s - 0x3C00`` into 1 ALU IADD3 (pre-checked z<=15)."""
    ptx = (
        "{"
        ".reg .b32 %z, %t, %fl, %f, %p, %s, %u;"
        "max.f16x2 %z, $1, $2;"
        "add.f16x2 %t, %z, $3;"
        "add.f16x2 %fl, %t, $4;"
        "sub.f16x2 %f, %z, %fl;"
        "fma.rn.f16x2 %p, $5, %f, $6;"
        "fma.rn.f16x2 %p, %p, %f, $7;"
        "shf.l.clamp.b32 %s, 0, %t, 10;"
        "and.b32 %s, %s, $8;"
        "add.u32 %u, %p, %s;"
        "add.u32 $0, %u, $9;"
        "}"
    )
    args = [
        cutlass.Int32(v).ir_value(loc=loc, ip=ip)
        for v in (zs, C_M15, C_1039, C_M1039, C_C2, C_C1, C_ONE, C_EMASK, C_IADD3_BIAS)
    ]
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            args,
            ptx,
            "=r,r,r,r,r,r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def exp2_quad_iadd3_imm_fp16x2(zs, c_c2=C_C2, *, loc=None, ip=None):
    """8-op packed f16x2 degree-2 minimax 2^z with PTX immediate emask & IADD3 bias (zero extra GPRs)."""
    ptx = (
        "{"
        ".reg .b32 %z, %t, %fl, %f, %p, %s, %u;"
        "max.f16x2 %z, $1, $2;"
        "add.f16x2 %t, %z, $3;"
        "add.f16x2 %fl, %t, $4;"
        "sub.f16x2 %f, %z, %fl;"
        "fma.rn.f16x2 %p, $5, %f, $6;"
        "fma.rn.f16x2 %p, %p, %f, $7;"
        "shf.l.clamp.b32 %s, 0, %t, 10;"
        "and.b32 %s, %s, 0x7c007c00;"
        "add.u32 %u, %p, %s;"
        "add.u32 $0, %u, 0xc3ffc400;"
        "}"
    )
    args = [
        cutlass.Int32(v).ir_value(loc=loc, ip=ip)
        for v in (zs, C_M15, C_1039, C_M1039, c_c2, C_C1, C_ONE)
    ]
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            args,
            ptx,
            "=r,r,r,r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def named_bar_sync_reg(bar_id, n_threads: int, *, loc=None, ip=None):
    """Named CTA barrier sync taking a runtime uniform barrier id."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip)],
        f"bar.sync $0, {int(n_threads)};",
        "r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def named_bar_arrive_reg(bar_id, n_threads: int, *, loc=None, ip=None):
    """Non-blocking named CTA barrier arrival taking a runtime uniform barrier id."""
    llvm.inline_asm(
        None,
        [cutlass.Int32(bar_id).ir_value(loc=loc, ip=ip)],
        f"bar.arrive $0, {int(n_threads)};",
        "r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def named_bar_sync_imm(bar_id: int, n_threads: int, *, loc=None, ip=None):
    """Named CTA barrier sync with compile-time literal barrier id (zero GPR/UR overhead)."""
    llvm.inline_asm(
        None,
        [],
        f"bar.sync {int(bar_id)}, {int(n_threads)};",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def named_bar_arrive_imm(bar_id: int, n_threads: int, *, loc=None, ip=None):
    """Non-blocking named CTA barrier arrival with compile-time literal barrier id (zero GPR/UR overhead)."""
    llvm.inline_asm(
        None,
        [],
        f"bar.arrive {int(bar_id)}, {int(n_threads)};",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def lds_v4_b32(smem_byte_addr, byte_off: int = 0, *, loc=None, ip=None):
    """128-bit SMEM load ``ld.shared.v4.b32`` at ``smem_byte_addr + byte_off``."""
    addr_expr = "$4" if byte_off == 0 else f"$4 + {int(byte_off)}"
    struct_ty = llvm.StructType.get_literal([T.i32()] * 4)
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(smem_byte_addr).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v4.b32 {{$0, $1, $2, $3}}, [{addr_expr}];",
        "=r,=r,=r,=r,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip))
        for i in range(4)
    )


@dsl_user_op
def vhmax3_f16x2(a, b, c, *, loc=None, ip=None):
    """Packed f16x2 3-input max (fuses to 1 Hopper VHMNMX instruction on sm_90a)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a, b, c)],
            "{ .reg .b32 %t; max.f16x2 %t, $1, $2; max.f16x2 $0, %t, $3; }",
            "=r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_u64_lo_hi(lo, hi, *, loc=None, ip=None):
    """Pack two 32-bit integers (lo in bits 31:0, hi in bits 63:32) into a 64-bit WGMMA descriptor."""
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [cutlass.Int32(lo).ir_value(loc=loc, ip=ip), cutlass.Int32(hi).ir_value(loc=loc, ip=ip)],
            "mov.b64 $0, {$1, $2};",
            "=l,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def smem_ptr_u32(ptr):
    """Return 32-bit shared-memory byte address for hoisted WGMMA descriptor construction."""
    return cutlass.Int32(ptr.toint())


@cute.jit
def wait_two_mbars(bars, b_idx, b_phase, kv_idx, kv_phase):
    """Issue back-to-back non-blocking mbarrier try_wait probes on bias and KV producers."""
    done_b = cute.arch.mbarrier_try_wait(bars + b_idx, b_phase)
    done_kv = cute.arch.mbarrier_try_wait(bars + kv_idx, kv_phase)
    return done_b, done_kv


@dsl_user_op
def mbar_try_wait_two_u32(addr_u32, phase, *, off0: int, off1: int, loc=None, ip=None):
    """Back-to-back non-blocking 32-bit shared::cta mbarrier test_wait probes on ``addr_u32 + off{0,1}``."""
    e0 = "$2" if off0 == 0 else f"$2 + {int(off0)}"
    e1 = "$2" if off1 == 0 else f"$2 + {int(off1)}"
    ptx = (
        "{"
        ".reg .pred %mbp0, %mbp1;"
        f"mbarrier.test_wait.parity.shared::cta.b64 %mbp0, [{e0}], $3;"
        f"mbarrier.test_wait.parity.shared::cta.b64 %mbp1, [{e1}], $3;"
        "selp.u32 $0, 1, 0, %mbp0;"
        "selp.u32 $1, 1, 0, %mbp1;"
        "}"
    )
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(addr_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
        ptx,
        "=&r,=&r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def mbar_try_wait_u32(addr_u32, phase, *, byte_off: int = 0, loc=None, ip=None):
    """Non-blocking 32-bit shared::cta ``mbarrier.test_wait`` probe returning 0/1."""
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    ptx = (
        "{"
        ".reg .pred %mbp;"
        f"mbarrier.test_wait.parity.shared::cta.b64 %mbp, [{addr_expr}], $2;"
        "selp.u32 $0, 1, 0, %mbp;"
        "}"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(addr_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
            ptx,
            "=&r,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mbar_try_wait_suspend_u32(addr_u32, phase, *, byte_off: int = 0, loc=None, ip=None):
    """Hardware-suspending 32-bit shared::cta mbarrier try_wait returning 0/1."""
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    ptx = (
        "{"
        ".reg .pred %mbp;"
        f"mbarrier.try_wait.parity.shared::cta.b64 %mbp, [{addr_expr}], $2, 10000000;"
        "selp.u32 $0, 1, 0, %mbp;"
        "}"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(addr_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(phase).ir_value(loc=loc, ip=ip)],
            ptx,
            "=&r,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def mbar_wait_u32(addr_u32, phase, byte_off=0):
    """Spin via hardware NANOSLEEP.SYNCS on a 32-bit shared::cta mbarrier."""
    done = mbar_try_wait_suspend_u32(addr_u32, phase, byte_off=byte_off)
    while done == 0:
        done = mbar_try_wait_suspend_u32(addr_u32, phase, byte_off=byte_off)


@dsl_user_op
def mbar_arrive_u32(addr_u32, *, byte_off: int = 0, loc=None, ip=None):
    """32-bit shared::cta ``mbarrier.arrive.shared::cta.b64`` on ``addr_u32 + byte_off``."""
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    ptx = f"{{ .reg .b64 %mbst; mbarrier.arrive.shared::cta.b64 %mbst, [{addr_expr}]; }}"
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr_u32).ir_value(loc=loc, ip=ip)],
        ptx,
        "r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@cute.jit
def warp_release_u32(addr_u32, lane, byte_off=0):
    """Warp-synchronized 32-bit shared::cta mbarrier arrive by lane 0."""
    cute.arch.sync_warp()
    if lane == 0:
        mbar_arrive_u32(addr_u32, byte_off=byte_off)


@cute.jit
def release_read_u32(addr_u32, lane, byte_off=0):
    """Release slot read via generic ld.shared so async TMA/bulk-copy sees visibility."""
    cute.arch.fence_view_async_shared()
    warp_release_u32(addr_u32, lane, byte_off=byte_off)


@dsl_user_op
def mbar_arrive_elect_u32(addr_u32, *, byte_off: int = 0, loc=None, ip=None):
    """Hopper SM90 warp-elected single-thread ``mbarrier.arrive.shared::cta.b64`` (no live lane GPR)."""
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    ptx = (
        "{ .reg .pred %ep; .reg .b32 %el; .reg .b64 %mbst;"
        " elect.sync %el|%ep, -1;"
        f" @%ep mbarrier.arrive.shared::cta.b64 %mbst, [{addr_expr}]; }}"
    )
    llvm.inline_asm(
        None,
        [cutlass.Int32(addr_u32).ir_value(loc=loc, ip=ip)],
        ptx,
        "r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@cute.jit
def warp_release_elect_u32(addr_u32, byte_off=0):
    """Warp-synchronized 32-bit shared::cta mbarrier arrive via Hopper ``elect.sync`` (zero lane GPR)."""
    cute.arch.sync_warp()
    mbar_arrive_elect_u32(addr_u32, byte_off=byte_off)


@dsl_user_op
def mbar_try_wait_two_sep_u32(addr0_u32, phase0, addr1_u32, phase1, *, off0: int, off1: int, loc=None, ip=None):
    """Back-to-back non-blocking 32-bit shared::cta mbarrier test_wait probes on two independent (addr, phase) pairs."""
    e0 = "$2" if off0 == 0 else f"$2 + {int(off0)}"
    e1 = "$4" if off1 == 0 else f"$4 + {int(off1)}"
    ptx = (
        "{"
        ".reg .pred %mbp0, %mbp1;"
        f"mbarrier.test_wait.parity.shared::cta.b64 %mbp0, [{e0}], $3;"
        f"mbarrier.test_wait.parity.shared::cta.b64 %mbp1, [{e1}], $5;"
        "selp.u32 $0, 1, 0, %mbp0;"
        "selp.u32 $1, 1, 0, %mbp1;"
        "}"
    )
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [
            cutlass.Int32(addr0_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(addr1_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(phase1).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "=&r,=&r,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [0], loc=loc, ip=ip)),
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def cluster_ctarank(*, loc=None, ip=None):
    """Return this CTA's 0-based rank within the SM90 thread block cluster."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [],
            "mov.u32 $0, %cluster_ctarank;",
            "=r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def cluster_sync(*, loc=None, ip=None):
    """Hopper SM90 cluster-wide barrier synchronize (release/acquire)."""
    llvm.inline_asm(
        None,
        [],
        "barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;",
        "",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mapa_shared_cluster_u32(smem_u32, cta_rank, *, loc=None, ip=None):
    """Map local 32-bit shared::cta address to remote CTA ``cta_rank`` in ``shared::cluster``."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip),
                cutlass.Int32(cta_rank).ir_value(loc=loc, ip=ip),
            ],
            "mapa.shared::cluster.u32 $0, $1, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def mbar_arrive_cluster_u32(remote_smem_u32, *, byte_off: int = 0, loc=None, ip=None):
    """Arrive on a remote CTA's cluster-mapped 32-bit mbarrier."""
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    ptx = f"mbarrier.arrive.release.cluster.shared::cluster.b64 _, [{addr_expr}];"
    llvm.inline_asm(
        None,
        [cutlass.Int32(remote_smem_u32).ir_value(loc=loc, ip=ip)],
        ptx,
        "r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def mbar_try_wait_cluster_suspend_u32(addr_u32, phase, *, byte_off: int = 0, loc=None, ip=None):
    """Hardware-suspending ``mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64`` on ``addr_u32 + byte_off``."""
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    ptx = (
        "{"
        ".reg .pred %mbpc;"
        f"mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 %mbpc, [{addr_expr}], $2, 10000000;"
        "selp.u32 $0, 1, 0, %mbpc;"
        "}"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(addr_u32).ir_value(loc=loc, ip=ip),
                cutlass.Int32(phase).ir_value(loc=loc, ip=ip),
            ],
            ptx,
            "=&r,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def mbar_wait_cluster_u32(addr_u32, phase, byte_off=0):
    """Spin via cluster-scope hardware suspend until peer CTAs complete arrivals."""
    done = mbar_try_wait_cluster_suspend_u32(addr_u32, phase, byte_off=byte_off)
    while done == 0:
        done = mbar_try_wait_cluster_suspend_u32(addr_u32, phase, byte_off=byte_off)


@dsl_user_op
def cp_async_bulk_g2s_multicast(
    dst_smem_u32, src_gmem_u64, tx_bytes, mbar_smem_u32, cta_mask, *, loc=None, ip=None
):
    """Issue Hopper SM90 1D TMA bulk copy multicast across cluster CTAs selected by ``cta_mask``."""
    ptx = (
        "{"
        ".reg .u16 %cmask;"
        "cvt.u16.u32 %cmask, $4;"
        "cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.multicast::cluster "
        "[$0], [$1], $2, [$3], %cmask;"
        "}"
    )
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(dst_smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int64(src_gmem_u64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(tx_bytes).ir_value(loc=loc, ip=ip),
            cutlass.Int32(mbar_smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(cta_mask).ir_value(loc=loc, ip=ip),
        ],
        ptx,
        "r,l,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_qk_64xN_f16(
    d_vals, a0_vals, a1_vals, desc_k0, *, n_cols: int, commit: bool = True, loc=None, ip=None
):
    """Inline-PTX 2-kblock ``wgmma.mma_async.m64n{N}k16.f16.f16.f16`` taking hoisted 64-bit K descriptor."""
    n_d = n_cols // 4
    d_list = ", ".join(f"${i}" for i in range(n_d))
    a_base = 2 * n_d
    a0_list = ", ".join(f"${a_base + i}" for i in range(4))
    a1_list = ", ".join(f"${a_base + 4 + i}" for i in range(4))
    desc_idx = a_base + 8
    commit_line = "wgmma.commit_group.sync.aligned;" if commit else ""
    ptx = (
        "{"
        ".reg .pred %p; .reg .b32 %one; .reg .b64 %dk1;"
        "mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"
        f"add.u64 %dk1, ${desc_idx}, 2;"
        f"wgmma.mma_async.sync.aligned.m64n{n_cols}k16.f16.f16.f16 {{{d_list}}}, {{{a0_list}}}, ${desc_idx}, %p, 1, 1, 0;"
        f"wgmma.mma_async.sync.aligned.m64n{n_cols}k16.f16.f16.f16 {{{d_list}}}, {{{a1_list}}}, %dk1, %p, 1, 1, 0;"
        f"{commit_line}"
        "}"
    )
    cons = ",".join(["=r"] * n_d + [str(i) for i in range(n_d)] + ["r"] * 8 + ["l"])
    args = (
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in d_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a0_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a1_vals]
        + [cutlass.Int64(desc_k0).ir_value(loc=loc, ip=ip)]
    )
    struct_ty = llvm.StructType.get_literal([T.i32()] * n_d)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip))
        for i in range(n_d)
    )


@dsl_user_op
def wgmma_pv_64x32_f32(d_vals, a_vals, desc_v0, *, pv_kblocks: int, loc=None, ip=None):
    """Inline-PTX multi-kblock ``wgmma.mma_async.m64n32k16.f32.f16.f16`` taking hoisted 64-bit V descriptor."""
    n_d = 16
    d_list = ", ".join(f"${i}" for i in range(n_d))
    a_base = 2 * n_d
    desc_idx = a_base + 4 * pv_kblocks
    decls = [".reg .pred %p; .reg .b32 %one;"]
    body = ["mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"]
    for kb in range(pv_kblocks):
        a_list = ", ".join(f"${a_base + 4 * kb + w}" for w in range(4))
        if kb == 0:
            desc_ref = f"${desc_idx}"
        else:
            decls.append(f".reg .b64 %dv{kb};")
            body.append(f"add.u64 %dv{kb}, ${desc_idx}, {64 * kb};")
            desc_ref = f"%dv{kb}"
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{d_list}}}, {{{a_list}}}, {desc_ref}, %p, 1, 1, 1;"
        )
    ptx = "{" + " ".join(decls) + " " + " ".join(body) + "}"
    cons = ",".join(["=f"] * n_d + [str(i) for i in range(n_d)] + ["r"] * (4 * pv_kblocks) + ["l"])
    args = (
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in d_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a_vals]
        + [cutlass.Int64(desc_v0).ir_value(loc=loc, ip=ip)]
    )
    struct_ty = llvm.StructType.get_literal([T.f32()] * n_d)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n_d)
    )


@dsl_user_op
def wgmma_sum_64x8_f32(
    d_vals, a_vals, desc_ones0, desc_ones1, *, pv_kblocks: int, commit: bool = True, loc=None, ip=None
):
    """Inline-PTX multi-kblock ``wgmma.mma_async.m64n8k16.f32.f16.f16`` taking CTA-constant ones descriptors."""
    n_d = 4
    d_list = ", ".join(f"${i}" for i in range(n_d))
    a_base = 2 * n_d
    d0_idx = a_base + 4 * pv_kblocks
    d1_idx = d0_idx + 1
    body = ["mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"]
    for kb in range(pv_kblocks):
        a_list = ", ".join(f"${a_base + 4 * kb + w}" for w in range(4))
        desc_ref = f"${d0_idx}" if (kb % 2) == 0 else f"${d1_idx}"
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {{{d_list}}}, {{{a_list}}}, {desc_ref}, %p, 1, 1, 0;"
        )
    if commit:
        body.append("wgmma.commit_group.sync.aligned;")
    ptx = "{.reg .pred %p; .reg .b32 %one; " + " ".join(body) + "}"
    cons = ",".join(["=f"] * n_d + [str(i) for i in range(n_d)] + ["r"] * (4 * pv_kblocks) + ["l", "l"])
    args = (
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in d_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a_vals]
        + [
            cutlass.Int64(desc_ones0).ir_value(loc=loc, ip=ip),
            cutlass.Int64(desc_ones1).ir_value(loc=loc, ip=ip),
        ]
    )
    struct_ty = llvm.StructType.get_literal([T.f32()] * n_d)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n_d)
    )


@dsl_user_op
def wgmma_qk_64x32_f16_ops(
    d0, d1, d2, d3, d4, d5, d6, d7,
    a0, a1, a2, a3, a4, a5, a6, a7, desc_k0, *, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity 2-kblock ``m64n32k16.f16`` WGMMA wrapper for ``@cute.jit``."""
    return wgmma_qk_64xN_f16(
        (d0, d1, d2, d3, d4, d5, d6, d7),
        (a0, a1, a2, a3),
        (a4, a5, a6, a7),
        desc_k0,
        n_cols=32,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_qk_64x64_f16_ops(
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15,
    a0, a1, a2, a3, a4, a5, a6, a7, desc_k0, *, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity 2-kblock ``m64n64k16.f16`` WGMMA wrapper for ``@cute.jit``."""
    return wgmma_qk_64xN_f16(
        (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15),
        (a0, a1, a2, a3),
        (a4, a5, a6, a7),
        desc_k0,
        n_cols=64,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_qk_64x128_f16_ops(
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15,
    d16, d17, d18, d19, d20, d21, d22, d23, d24, d25, d26, d27, d28, d29, d30, d31,
    a0, a1, a2, a3, a4, a5, a6, a7, desc_k0, *, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity 2-kblock ``m64n128k16.f16`` WGMMA wrapper for ``@cute.jit``."""
    return wgmma_qk_64xN_f16(
        (
            d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15,
            d16, d17, d18, d19, d20, d21, d22, d23, d24, d25, d26, d27, d28, d29, d30, d31,
        ),
        (a0, a1, a2, a3),
        (a4, a5, a6, a7),
        desc_k0,
        n_cols=128,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_pv_64x32_k2_f32_ops(
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15,
    a0, a1, a2, a3, a4, a5, a6, a7, desc_v0, *, loc=None, ip=None,
):
    """Fixed-arity 2-kblock ``m64n32k16.f32.f16`` PV WGMMA wrapper for ``@cute.jit``."""
    return wgmma_pv_64x32_f32(
        (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15),
        (a0, a1, a2, a3, a4, a5, a6, a7),
        desc_v0,
        pv_kblocks=2,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_pv_64x32_k4_f32_ops(
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15,
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
    desc_v0, *, loc=None, ip=None,
):
    """Fixed-arity 4-kblock ``m64n32k16.f32.f16`` PV WGMMA wrapper for ``@cute.jit``."""
    return wgmma_pv_64x32_f32(
        (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15),
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15),
        desc_v0,
        pv_kblocks=4,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_sum_64x8_k2_f32_ops(
    d0, d1, d2, d3, a0, a1, a2, a3, a4, a5, a6, a7,
    desc_ones0, desc_ones1, *, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity 2-kblock ``m64n8k16.f32.f16`` row-sum WGMMA wrapper for ``@cute.jit``."""
    return wgmma_sum_64x8_f32(
        (d0, d1, d2, d3),
        (a0, a1, a2, a3, a4, a5, a6, a7),
        desc_ones0,
        desc_ones1,
        pv_kblocks=2,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_sum_64x8_k4_f32_ops(
    d0, d1, d2, d3, a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
    desc_ones0, desc_ones1, *, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity 4-kblock ``m64n8k16.f32.f16`` row-sum WGMMA wrapper for ``@cute.jit``."""
    return wgmma_sum_64x8_f32(
        (d0, d1, d2, d3),
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15),
        desc_ones0,
        desc_ones1,
        pv_kblocks=4,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_qk_64xN_f16_lo(
    d_vals, a0_vals, a1_vals, desc_k_lo, desc_hi, *, n_cols: int, lo_off: int = 0, commit: bool = True, loc=None, ip=None
):
    """Inline-PTX 2-kblock ``wgmma.mma_async.m64n{N}k16.f16.f16.f16`` packing 32-bit K descriptor word."""
    n_d = n_cols // 4
    d_list = ", ".join(f"${i}" for i in range(n_d))
    a_base = 2 * n_d
    a0_list = ", ".join(f"${a_base + i}" for i in range(4))
    a1_list = ", ".join(f"${a_base + 4 + i}" for i in range(4))
    lo_idx = a_base + 8
    hi_idx = a_base + 9
    commit_line = "wgmma.commit_group.sync.aligned;" if commit else ""
    if lo_off != 0:
        lo_setup = f".reg .b32 %lo_off; add.u32 %lo_off, ${lo_idx}, {int(lo_off)}; mov.b64 %dk0, {{%lo_off, ${hi_idx}}};"
    else:
        lo_setup = f"mov.b64 %dk0, {{${lo_idx}, ${hi_idx}}};"
    ptx = (
        "{"
        ".reg .pred %p; .reg .b32 %one; .reg .b64 %dk0, %dk1;"
        "mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"
        f"{lo_setup}"
        "add.u64 %dk1, %dk0, 2;"
        f"wgmma.mma_async.sync.aligned.m64n{n_cols}k16.f16.f16.f16 {{{d_list}}}, {{{a0_list}}}, %dk0, %p, 1, 1, 0;"
        f"wgmma.mma_async.sync.aligned.m64n{n_cols}k16.f16.f16.f16 {{{d_list}}}, {{{a1_list}}}, %dk1, %p, 1, 1, 0;"
        f"{commit_line}"
        "}"
    )
    cons = ",".join(["=r"] * n_d + [str(i) for i in range(n_d)] + ["r"] * 10)
    args = (
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in d_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a0_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a1_vals]
        + [cutlass.Int32(desc_k_lo).ir_value(loc=loc, ip=ip), cutlass.Int32(desc_hi).ir_value(loc=loc, ip=ip)]
    )
    struct_ty = llvm.StructType.get_literal([T.i32()] * n_d)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip))
        for i in range(n_d)
    )


@dsl_user_op
def wgmma_qk_64x64_f16_lo_ops(
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15,
    a0, a1, a2, a3, a4, a5, a6, a7, desc_k_lo, desc_hi, *, lo_off: int = 0, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity 2-kblock ``m64n64k16.f16`` WGMMA wrapper taking 32-bit K descriptor low word."""
    return wgmma_qk_64xN_f16_lo(
        (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15),
        (a0, a1, a2, a3),
        (a4, a5, a6, a7),
        desc_k_lo,
        desc_hi,
        n_cols=64,
        lo_off=lo_off,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_pv_64x32_f32_lo(
    d_vals, a_vals, desc_v_lo, desc_hi, *, pv_kblocks: int, lo_off: int = 0, loc=None, ip=None
):
    """Inline-PTX multi-kblock ``wgmma.mma_async.m64n32k16.f32.f16.f16`` packing 32-bit V descriptor word."""
    n_d = 16
    d_list = ", ".join(f"${i}" for i in range(n_d))
    a_base = 2 * n_d
    lo_idx = a_base + 4 * pv_kblocks
    hi_idx = lo_idx + 1
    decls = [".reg .pred %p; .reg .b32 %one; .reg .b64 %dv0;"]
    body = ["mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"]
    if lo_off != 0:
        decls.append(".reg .b32 %lo_off;")
        body.append(f"add.u32 %lo_off, ${lo_idx}, {int(lo_off)};")
        body.append(f"mov.b64 %dv0, {{%lo_off, ${hi_idx}}};")
    else:
        body.append(f"mov.b64 %dv0, {{${lo_idx}, ${hi_idx}}};")
    for kb in range(pv_kblocks):
        a_list = ", ".join(f"${a_base + 4 * kb + w}" for w in range(4))
        if kb == 0:
            desc_ref = "%dv0"
        else:
            decls.append(f".reg .b64 %dv{kb};")
            body.append(f"add.u64 %dv{kb}, %dv0, {64 * kb};")
            desc_ref = f"%dv{kb}"
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{d_list}}}, {{{a_list}}}, {desc_ref}, %p, 1, 1, 1;"
        )
    ptx = "{" + " ".join(decls) + " " + " ".join(body) + "}"
    cons = ",".join(["=f"] * n_d + [str(i) for i in range(n_d)] + ["r"] * (4 * pv_kblocks + 2))
    args = (
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in d_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a_vals]
        + [cutlass.Int32(desc_v_lo).ir_value(loc=loc, ip=ip), cutlass.Int32(desc_hi).ir_value(loc=loc, ip=ip)]
    )
    struct_ty = llvm.StructType.get_literal([T.f32()] * n_d)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n_d)
    )


@dsl_user_op
def wgmma_pv_64x32_k4_f32_lo_ops(
    d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15,
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
    desc_v_lo, desc_hi, *, lo_off: int = 0, loc=None, ip=None,
):
    """Fixed-arity 4-kblock ``m64n32k16.f32.f16`` PV WGMMA wrapper taking 32-bit V descriptor low word."""
    return wgmma_pv_64x32_f32_lo(
        (d0, d1, d2, d3, d4, d5, d6, d7, d8, d9, d10, d11, d12, d13, d14, d15),
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15),
        desc_v_lo,
        desc_hi,
        pv_kblocks=4,
        lo_off=lo_off,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_pv_sum_64x32_k4_f32_lo(
    o_vals, l_vals, a_vals, desc_v_lo, desc_hi, desc_ones0, desc_ones1,
    *, lo_off: int = 0, commit: bool = True, loc=None, ip=None,
):
    """Fused 4-kblock P@V + row-sum ``wgmma.mma_async`` interleaving PV[kb] and SUM[kb] with precomputed V descriptors."""
    n_o, n_l, n_d = 16, 4, 20
    o_list = ", ".join(f"${i}" for i in range(n_o))
    l_list = ", ".join(f"${n_o + i}" for i in range(n_l))
    a_base = 2 * n_d  # 40
    lo_idx = a_base + 16  # 56
    hi_idx = lo_idx + 1  # 57
    ones0_idx = lo_idx + 2  # 58
    ones1_idx = lo_idx + 3  # 59
    decls = [".reg .pred %p; .reg .b32 %one; .reg .b64 %dv0, %dv1, %dv2, %dv3;"]
    body = ["mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"]
    if lo_off != 0:
        decls.append(".reg .b32 %lo_off;")
        body.append(f"add.u32 %lo_off, ${lo_idx}, {int(lo_off)};")
        body.append(f"mov.b64 %dv0, {{%lo_off, ${hi_idx}}};")
    else:
        body.append(f"mov.b64 %dv0, {{${lo_idx}, ${hi_idx}}};")
    body.extend([
        "add.u64 %dv1, %dv0, 64;",
        "add.u64 %dv2, %dv0, 128;",
        "add.u64 %dv3, %dv0, 192;",
    ])
    for kb in range(4):
        a_list = ", ".join(f"${a_base + 4 * kb + w}" for w in range(4))
        ones_ref = f"${ones0_idx}" if (kb % 2) == 0 else f"${ones1_idx}"
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{o_list}}}, {{{a_list}}}, %dv{kb}, %p, 1, 1, 1;"
        )
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n8k16.f32.f16.f16 {{{l_list}}}, {{{a_list}}}, {ones_ref}, %p, 1, 1, 0;"
        )
    if commit:
        body.append("wgmma.commit_group.sync.aligned;")
    ptx = "{" + " ".join(decls) + " " + " ".join(body) + "}"
    cons = ",".join(["=f"] * n_d + [str(i) for i in range(n_d)] + ["r"] * 18 + ["l", "l"])
    args = (
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in o_vals]
        + [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in l_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a_vals]
        + [
            cutlass.Int32(desc_v_lo).ir_value(loc=loc, ip=ip),
            cutlass.Int32(desc_hi).ir_value(loc=loc, ip=ip),
            cutlass.Int64(desc_ones0).ir_value(loc=loc, ip=ip),
            cutlass.Int64(desc_ones1).ir_value(loc=loc, ip=ip),
        ]
    )
    struct_ty = llvm.StructType.get_literal([T.f32()] * n_d)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n_d)
    )


@dsl_user_op
def wgmma_pv_sum_64x32_k4_f32_lo_ops(
    o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
    l0, l1, l2, l3,
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
    desc_v_lo, desc_hi, desc_ones0, desc_ones1, *, lo_off: int = 0, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity fused 4-kblock P@V + row-sum WGMMA wrapper taking 32-bit V descriptor low word."""
    return wgmma_pv_sum_64x32_k4_f32_lo(
        (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15),
        (l0, l1, l2, l3),
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15),
        desc_v_lo,
        desc_hi,
        desc_ones0,
        desc_ones1,
        lo_off=lo_off,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_pv_sum_64x32_k4_f32_sumf16_lo(
    o_vals, l_f16_vals, a_vals, desc_v_lo, desc_hi, desc_ones0, desc_ones1,
    *, lo_off: int = 0, reset_l: bool = True, commit: bool = True, loc=None, ip=None,
):
    """Fused 4-kblock F32 P@V + FP16-acc ``m64n8k16.f16`` row-sum (optional scale_d=0 on kb=0 via ``reset_l``)."""
    n_o, n_l, n_d = 16, 2, 18
    o_list = ", ".join(f"${i}" for i in range(n_o))
    l_list = ", ".join(f"${n_o + i}" for i in range(n_l))
    a_base = 2 * n_d  # 36
    lo_idx = a_base + 16  # 52
    hi_idx = lo_idx + 1  # 53
    ones0_idx = lo_idx + 2  # 54
    ones1_idx = lo_idx + 3  # 55
    decls = [
        ".reg .pred %p, %p0; .reg .b32 %one; .reg .b64 %dv0, %dv1, %dv2, %dv3;"
        if reset_l
        else ".reg .pred %p; .reg .b32 %one; .reg .b64 %dv0, %dv1, %dv2, %dv3;"
    ]
    body = [
        "mov.b32 %one, 1; setp.ne.b32 %p, %one, 0; setp.eq.b32 %p0, %one, 0;"
        if reset_l
        else "mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"
    ]
    if lo_off != 0:
        decls.append(".reg .b32 %lo_off;")
        body.append(f"add.u32 %lo_off, ${lo_idx}, {int(lo_off)};")
        body.append(f"mov.b64 %dv0, {{%lo_off, ${hi_idx}}};")
    else:
        body.append(f"mov.b64 %dv0, {{${lo_idx}, ${hi_idx}}};")
    body.extend([
        "add.u64 %dv1, %dv0, 64;",
        "add.u64 %dv2, %dv0, 128;",
        "add.u64 %dv3, %dv0, 192;",
    ])
    for kb in range(4):
        a_list = ", ".join(f"${a_base + 4 * kb + w}" for w in range(4))
        ones_ref = f"${ones0_idx}" if (kb % 2) == 0 else f"${ones1_idx}"
        sum_scale_d = "%p0" if (kb == 0 and reset_l) else "%p"
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n32k16.f32.f16.f16 {{{o_list}}}, {{{a_list}}}, %dv{kb}, %p, 1, 1, 1;"
        )
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n8k16.f16.f16.f16 {{{l_list}}}, {{{a_list}}}, {ones_ref}, {sum_scale_d}, 1, 1, 0;"
        )
    if commit:
        body.append("wgmma.commit_group.sync.aligned;")
    ptx = "{" + " ".join(decls) + " " + " ".join(body) + "}"
    cons = ",".join(["=f"] * n_o + ["=r"] * n_l + [str(i) for i in range(n_d)] + ["r"] * 18 + ["l", "l"])
    args = (
        [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in o_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in l_f16_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a_vals]
        + [
            cutlass.Int32(desc_v_lo).ir_value(loc=loc, ip=ip),
            cutlass.Int32(desc_hi).ir_value(loc=loc, ip=ip),
            cutlass.Int64(desc_ones0).ir_value(loc=loc, ip=ip),
            cutlass.Int64(desc_ones1).ir_value(loc=loc, ip=ip),
        ]
    )
    struct_ty = llvm.StructType.get_literal([T.f32()] * n_o + [T.i32()] * n_l)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    o_out = tuple(
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [i], loc=loc, ip=ip))
        for i in range(n_o)
    )
    l_out = tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [n_o + i], loc=loc, ip=ip))
        for i in range(n_l)
    )
    return o_out + l_out


@dsl_user_op
def wgmma_pv_sum_64x32_k4_f32_sumf16_lo_ops(
    o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15,
    lh0, lh1,
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
    desc_v_lo, desc_hi, desc_ones0, desc_ones1,
    *, lo_off: int = 0, reset_l: bool = True, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity fused 4-kblock F32 P@V + FP16-acc row-sum WGMMA wrapper taking 32-bit V descriptor low word."""
    return wgmma_pv_sum_64x32_k4_f32_sumf16_lo(
        (o0, o1, o2, o3, o4, o5, o6, o7, o8, o9, o10, o11, o12, o13, o14, o15),
        (lh0, lh1),
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15),
        desc_v_lo,
        desc_hi,
        desc_ones0,
        desc_ones1,
        lo_off=lo_off,
        reset_l=reset_l,
        commit=commit,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def wgmma_pv_sum_64x32_k4_f16_lo(
    o_f16_vals, l_f16_vals, a_vals, desc_v_lo, desc_hi, desc_ones0, desc_ones1,
    *, lo_off: int = 0, reset_o: bool = False, commit: bool = True, loc=None, ip=None,
):
    """Fused 4-kblock FP16-acc ``m64n32k16.f16`` P@V + ``m64n8k16.f16`` row-sum (compile-time ``reset_o``)."""
    n_o, n_l, n_d = 8, 2, 10
    o_list = ", ".join(f"${i}" for i in range(n_o))
    l_list = ", ".join(f"${n_o + i}" for i in range(n_l))
    a_base = 2 * n_d  # 20
    lo_idx = a_base + 16  # 36
    hi_idx = lo_idx + 1  # 37
    ones0_idx = lo_idx + 2  # 38
    ones1_idx = lo_idx + 3  # 39
    if reset_o:
        decls = [".reg .pred %p, %p0; .reg .b32 %one; .reg .b64 %dv0, %dv1, %dv2, %dv3;"]
        body = ["mov.b32 %one, 1; setp.ne.b32 %p, %one, 0; setp.eq.b32 %p0, %one, 0;"]
    else:
        decls = [".reg .pred %p; .reg .b32 %one; .reg .b64 %dv0, %dv1, %dv2, %dv3;"]
        body = ["mov.b32 %one, 1; setp.ne.b32 %p, %one, 0;"]
    if lo_off != 0:
        decls.append(".reg .b32 %lo_off;")
        body.append(f"add.u32 %lo_off, ${lo_idx}, {int(lo_off)};")
        body.append(f"mov.b64 %dv0, {{%lo_off, ${hi_idx}}};")
    else:
        body.append(f"mov.b64 %dv0, {{${lo_idx}, ${hi_idx}}};")
    body.extend([
        "add.u64 %dv1, %dv0, 64;",
        "add.u64 %dv2, %dv0, 128;",
        "add.u64 %dv3, %dv0, 192;",
    ])
    for kb in range(4):
        a_list = ", ".join(f"${a_base + 4 * kb + w}" for w in range(4))
        ones_ref = f"${ones0_idx}" if (kb % 2) == 0 else f"${ones1_idx}"
        sd = "%p0" if (reset_o and kb == 0) else "%p"
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n32k16.f16.f16.f16 {{{o_list}}}, {{{a_list}}}, %dv{kb}, {sd}, 1, 1, 1;"
        )
        body.append(
            f"wgmma.mma_async.sync.aligned.m64n8k16.f16.f16.f16 {{{l_list}}}, {{{a_list}}}, {ones_ref}, {sd}, 1, 1, 0;"
        )
    if commit:
        body.append("wgmma.commit_group.sync.aligned;")
    ptx = "{" + " ".join(decls) + " " + " ".join(body) + "}"
    cons = ",".join(["=r"] * n_d + [str(i) for i in range(n_d)] + ["r"] * 18 + ["l", "l"])
    args = (
        [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in o_f16_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in l_f16_vals]
        + [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in a_vals]
        + [
            cutlass.Int32(desc_v_lo).ir_value(loc=loc, ip=ip),
            cutlass.Int32(desc_hi).ir_value(loc=loc, ip=ip),
            cutlass.Int64(desc_ones0).ir_value(loc=loc, ip=ip),
            cutlass.Int64(desc_ones1).ir_value(loc=loc, ip=ip),
        ]
    )
    struct_ty = llvm.StructType.get_literal([T.i32()] * n_d)
    res = llvm.inline_asm(
        struct_ty,
        args,
        ptx,
        cons,
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return tuple(
        cutlass.Int32(llvm.extractvalue(T.i32(), res, [i], loc=loc, ip=ip))
        for i in range(n_d)
    )


@dsl_user_op
def wgmma_pv_sum_64x32_k4_f16_lo_ops(
    oh0, oh1, oh2, oh3, oh4, oh5, oh6, oh7,
    lh0, lh1,
    a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15,
    desc_v_lo, desc_hi, desc_ones0, desc_ones1,
    *, lo_off: int = 0, reset_o: bool = False, commit: bool = True, loc=None, ip=None,
):
    """Fixed-arity fused 4-kblock FP16-acc P@V + row-sum WGMMA wrapper taking 32-bit V descriptor low word."""
    return wgmma_pv_sum_64x32_k4_f16_lo(
        (oh0, oh1, oh2, oh3, oh4, oh5, oh6, oh7),
        (lh0, lh1),
        (a0, a1, a2, a3, a4, a5, a6, a7, a8, a9, a10, a11, a12, a13, a14, a15),
        desc_v_lo,
        desc_hi,
        desc_ones0,
        desc_ones1,
        lo_off=lo_off,
        reset_o=reset_o,
        commit=commit,
        loc=loc,
        ip=ip,
    )


class Fp16AccFragmentProbe:
    """Dump (row, col) of every float16 accumulator register for HGMMA m64n32k16.f16.f16.f16."""

    def __init__(self, key_chunk: int = 32):
        self.key_chunk = key_chunk

    @cute.jit
    def __call__(self, mRows: cute.Tensor, mCols: cute.Tensor, stream: cuda.CUstream):
        fp16 = cutlass.Float16
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            fp16,
            fp16,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            fp16,
            (1, 1, 1),
            (64, self.key_chunk),
            warpgroup.OperandSource.RMEM,
        )
        self.kernel(tiled_mma, mRows, mCols).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, tiled_mma: cute.TiledMma, mRows: cute.Tensor, mCols: cute.Tensor):
        tidx, _, _ = cute.arch.thread_idx()
        identity = cute.make_identity_tensor((64, self.key_chunk))
        coords = tiled_mma.get_slice(tidx).partition_C(identity)
        for v in cutlass.range_constexpr(cute.size(coords)):
            row, col = coords[v]
            mRows[tidx, v] = row
            mCols[tidx, v] = col


class Fp16Exp2Probe:
    """Evaluate packed ``exp2_quad_fp16x2``, 9-op, 8-op ``iadd3``, or PTX-imm ``iadd3_imm``."""

    def __init__(self, clamp_hi: bool = True, use_iadd3: bool = False, use_iadd3_imm: bool = False):
        self.clamp_hi = clamp_hi
        self.use_iadd3 = use_iadd3
        self.use_iadd3_imm = use_iadd3_imm

    @cute.jit
    def __call__(self, mIn: cute.Tensor, mOut: cute.Tensor, n_words: cutlass.Int32, stream: cuda.CUstream):
        self.kernel(mIn, mOut, n_words).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(self, mIn: cute.Tensor, mOut: cute.Tensor, n_words: cutlass.Int32):
        tidx, _, _ = cute.arch.thread_idx()
        c_c2 = cute.arch.make_warp_uniform(cutlass.Int32(C_C2))
        idx = tidx
        while idx < n_words:
            if cutlass.const_expr(self.clamp_hi):
                mOut[idx] = exp2_quad_fp16x2(mIn[idx])
            elif cutlass.const_expr(self.use_iadd3_imm):
                mOut[idx] = exp2_quad_iadd3_imm_fp16x2(mIn[idx], c_c2=c_c2)
            elif cutlass.const_expr(self.use_iadd3):
                mOut[idx] = exp2_quad_iadd3_fp16x2(mIn[idx])
            else:
                mOut[idx] = exp2_quad_9op_fp16x2(mIn[idx])
            idx = idx + WG


class Fp16Round067OpsProbe:
    """Silicon bit-exactness probe for split-lane MUFU, fused MUFU+quad, cvt_rn_f16x2_f32, and st_global_b32."""

    @cute.jit
    def __call__(
        self,
        mInMufu: cute.Tensor,
        mInQuad: cute.Tensor,
        mOutMufuRef: cute.Tensor,
        mOutMufuFused: cute.Tensor,
        mOutQuadFused: cute.Tensor,
        mOutMufuSplit: cute.Tensor,
        mF32Pairs: cute.Tensor,
        out_cvt_ptr: cutlass.Int64,
        n_words: cutlass.Int32,
        n_cvt: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mInMufu, mInQuad, mOutMufuRef, mOutMufuFused, mOutQuadFused, mOutMufuSplit,
            mF32Pairs, out_cvt_ptr, n_words, n_cvt,
        ).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mInMufu: cute.Tensor,
        mInQuad: cute.Tensor,
        mOutMufuRef: cute.Tensor,
        mOutMufuFused: cute.Tensor,
        mOutQuadFused: cute.Tensor,
        mOutMufuSplit: cute.Tensor,
        mF32Pairs: cute.Tensor,
        out_cvt_ptr: cutlass.Int64,
        n_words: cutlass.Int32,
        n_cvt: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        idx = tidx
        while idx < n_words:
            zm = mInMufu[idx]
            zq = mInQuad[idx]
            mOutMufuRef[idx] = ex2_f16x2(zm)
            pm, pq = ex2_and_quad_fused_fp16x2(zm, zq)
            mOutMufuFused[idx] = pm
            mOutQuadFused[idx] = pq
            e_lo = ex2_f16_lo_i32(zm)
            e_hi = ex2_f16_hi_i32(zm)
            mOutMufuSplit[idx] = pack_f16_lo_lo_i32(e_lo, e_hi)
            idx = idx + WG
        cidx = tidx
        while cidx < n_cvt:
            packed = cvt_rn_f16x2_f32(mF32Pairs[2 * cidx], mF32Pairs[2 * cidx + 1])
            st_global_b32(out_cvt_ptr + cutlass.Int64(cidx) * cutlass.Int64(4), packed)
            cidx = cidx + WG


class Fp16Round068OpsProbe:
    """Silicon probe for ``early_eb`` fused MUFU+quad bit-exactness and ``warp_release_elect_u32`` mbarrier arrive."""

    @cute.jit
    def __call__(
        self,
        mInMufu: cute.Tensor,
        mInQuad: cute.Tensor,
        mOutMufuEarly: cute.Tensor,
        mOutQuadEarly: cute.Tensor,
        mOutMufuBase: cute.Tensor,
        mOutQuadBase: cute.Tensor,
        mElectStatus: cute.Tensor,
        n_words: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        @cute.struct
        class Storage:
            bars: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 1], 64]

        self.storage = Storage
        self.kernel(
            mInMufu, mInQuad, mOutMufuEarly, mOutQuadEarly, mOutMufuBase, mOutQuadBase, mElectStatus, n_words,
        ).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mInMufu: cute.Tensor,
        mInQuad: cute.Tensor,
        mOutMufuEarly: cute.Tensor,
        mOutQuadEarly: cute.Tensor,
        mOutMufuBase: cute.Tensor,
        mOutQuadBase: cute.Tensor,
        mElectStatus: cute.Tensor,
        n_words: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        bars_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(bars))
        if tidx == 0:
            cute.arch.mbarrier_init(bars, 4)  # 4 warps in WG; each warp must emit exactly 1 arrive via elect.sync
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        before = mbar_try_wait_u32(bars_u32, cutlass.Int32(0), byte_off=0)
        warp_release_elect_u32(bars_u32, byte_off=0)
        cute.arch.sync_threads()
        after = mbar_try_wait_u32(bars_u32, cutlass.Int32(0), byte_off=0)
        if tidx == 0:
            mElectStatus[0] = cutlass.select_(before == 0, cutlass.Int32(0), cutlass.Int32(1)) + cutlass.select_(
                after != 0, cutlass.Int32(0), cutlass.Int32(2)
            )
        idx = tidx
        while idx < n_words:
            zm = mInMufu[idx]
            zq = mInQuad[idx]
            pe_m, pe_q = ex2_and_quad_fused_fp16x2(zm, zq, early_eb=True)
            pb_m, pb_q = ex2_and_quad_fused_fp16x2(zm, zq, early_eb=False)
            mOutMufuEarly[idx] = pe_m
            mOutQuadEarly[idx] = pe_q
            mOutMufuBase[idx] = pb_m
            mOutQuadBase[idx] = pb_q
            idx = idx + WG


class Fp16Round070OpsProbe:
    """Silicon probe for ``ex2_2pair_quad_fused_fp16x2`` bit-exactness against ``ex2_f16x2`` + ``exp2_quad_9op_fp16x2``."""

    @cute.jit
    def __call__(
        self,
        mInM0: cute.Tensor,
        mInQ0: cute.Tensor,
        mInM1: cute.Tensor,
        mInQ1: cute.Tensor,
        mOutM0: cute.Tensor,
        mOutQ0: cute.Tensor,
        mOutM1: cute.Tensor,
        mOutQ1: cute.Tensor,
        mRefM0: cute.Tensor,
        mRefQ0: cute.Tensor,
        mRefM1: cute.Tensor,
        mRefQ1: cute.Tensor,
        n_words: cutlass.Int32,
        stream: cuda.CUstream,
    ):
        self.kernel(
            mInM0, mInQ0, mInM1, mInQ1,
            mOutM0, mOutQ0, mOutM1, mOutQ1,
            mRefM0, mRefQ0, mRefM1, mRefQ1,
            n_words,
        ).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        mInM0: cute.Tensor,
        mInQ0: cute.Tensor,
        mInM1: cute.Tensor,
        mInQ1: cute.Tensor,
        mOutM0: cute.Tensor,
        mOutQ0: cute.Tensor,
        mOutM1: cute.Tensor,
        mOutQ1: cute.Tensor,
        mRefM0: cute.Tensor,
        mRefQ0: cute.Tensor,
        mRefM1: cute.Tensor,
        mRefQ1: cute.Tensor,
        n_words: cutlass.Int32,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        idx = tidx
        while idx < n_words:
            zm0 = mInM0[idx]
            zq0 = mInQ0[idx]
            zm1 = mInM1[idx]
            zq1 = mInQ1[idx]
            om0, oq0, om1, oq1 = ex2_2pair_quad_fused_fp16x2(zm0, zq0, zm1, zq1)
            mOutM0[idx] = om0
            mOutQ0[idx] = oq0
            mOutM1[idx] = om1
            mOutQ1[idx] = oq1
            mRefM0[idx] = ex2_f16x2(zm0)
            mRefQ0[idx] = exp2_quad_9op_fp16x2(zq0)
            mRefM1[idx] = ex2_f16x2(zm1)
            mRefQ1[idx] = exp2_quad_9op_fp16x2(zq1)
            idx = idx + WG


class Fp16PvFragmentProbe:
    """Silicon probe for HGMMA m64n32k16.f16 (PV) and m64n8k16.f16 (row-sum) fragment layouts."""

    @cute.jit
    def __call__(
        self,
        mP: cute.Tensor,
        mV: cute.Tensor,
        mOut: cute.Tensor,
        mRowSum: cute.Tensor,
        stream: cuda.CUstream,
    ):
        fp16 = cutlass.Float16
        k_major, mn_major = utils.LayoutEnum.ROW_MAJOR, utils.LayoutEnum.COL_MAJOR
        k_mode, mn_mode, rmem = (
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            warpgroup.OperandSource.RMEM,
        )
        v_layout = sm90_utils.make_smem_layout_b(mn_major, (64, DIMS, 64), fp16, 1)
        ones_layout = sm90_utils.make_smem_layout_b(k_major, (64, ONES_N8, 32), fp16, 1)
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            fp16, fp16, k_mode, mn_mode, fp16, (1, 1, 1), (64, DIMS), rmem
        )
        sum_mma = sm90_utils.make_trivial_tiled_mma(
            fp16, fp16, k_mode, k_mode, fp16, (1, 1, 1), (64, ONES_N8), rmem
        )

        @cute.struct
        class Storage:
            sv: cute.struct.Align[cute.struct.MemRange[fp16, cute.cosize(v_layout)], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[fp16, cute.cosize(ones_layout)], 1024]

        self.storage = Storage
        self.kernel(
            pv_mma, sum_mma, mP, mV, mOut, mRowSum, v_layout, ones_layout
        ).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        pv_mma: cute.TiledMma,
        sum_mma: cute.TiledMma,
        mP: cute.Tensor,
        mV: cute.Tensor,
        mOut: cute.Tensor,
        mRowSum: cute.Tensor,
        v_layout: cute.ComposedLayout,
        ones_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        storage = utils.SmemAllocator().allocate(self.storage)
        sV = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sOnes = storage.sones.get_tensor(ones_layout.outer, swizzle=ones_layout.inner)
        for idx in cutlass.range_constexpr(16):
            e = idx * WG + tidx
            sV[e % DIMS, e // DIMS, 0] = mV[e // DIMS, e % DIMS]
        for idx in cutlass.range_constexpr(2):
            e = idx * WG + tidx
            sOnes[e // 32, e % 32, 0] = cutlass.Float16(1.0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        pv = pv_mma.get_slice(tidx)
        sm = sum_mma.get_slice(tidx)
        tOrV = pv_mma.make_fragment_B(pv.partition_B(sV))
        tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))
        tOrP = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, 64)), cutlass.Float16)
        acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
        acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float16)
        acc_o_i32 = cute.make_tensor(
            cute.recast_tensor(acc_o, cutlass.Int32).iterator, cute.make_layout((8, 2, 1))
        )
        acc_l_i32 = cute.make_tensor(
            cute.recast_tensor(acc_l, cutlass.Int32).iterator, cute.make_layout((2, 2, 1))
        )
        for h2 in cutlass.range_constexpr(2):
            for w in cutlass.range_constexpr(8):
                acc_o_i32[w, h2, 0] = cutlass.Int32(0)
            for i_row in cutlass.range_constexpr(2):
                acc_l_i32[i_row, h2, 0] = cutlass.Int32(0)

        w4, lr, lc = tidx // 32, (tidx % 32) // 4, tidx % 4
        for h2 in cutlass.range_constexpr(2):
            for kb in cutlass.range_constexpr(4):
                p_f16 = cute.make_tensor(tOrP[None, h2, kb].iterator, cute.make_layout(8))
                for w_kb in cutlass.range_constexpr(4):
                    i_row = w_kb % 2
                    j_blk = w_kb // 2
                    r = 64 * h2 + 16 * w4 + 8 * i_row + lr
                    c0 = 16 * kb + 8 * j_blk + 2 * lc
                    p_f16[2 * w_kb] = mP[r, c0]
                    p_f16[2 * w_kb + 1] = mP[r, c0 + 1]

        pv_mma.set(warpgroup.Field.ACCUMULATE, True)
        sum_mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.fence()
        issue_pv_kblocks(pv_mma, acc_o, tOrP, tOrV, 0, 0, 4, sum_mma, acc_l, tLrOnes, True)
        warpgroup.commit_group()
        warpgroup.wait_group(0)

        for h2 in cutlass.range_constexpr(2):
            for i_row in cutlass.range_constexpr(2):
                r = 64 * h2 + 16 * w4 + 8 * i_row + lr
                if lc == 0:
                    mRowSum[r] = unpack_f16_lo(acc_l_i32[i_row, h2, 0])
                for g_o in cutlass.range_constexpr(2):
                    w0 = acc_o_i32[4 * g_o + i_row, h2, 0]
                    w1 = acc_o_i32[4 * g_o + 2 + i_row, h2, 0]
                    mOut[r, 16 * g_o + 2 * lc + 0] = unpack_f16_lo(w0)
                    mOut[r, 16 * g_o + 2 * lc + 1] = unpack_f16_hi(w0)
                    mOut[r, 16 * g_o + 8 + 2 * lc + 0] = unpack_f16_lo(w1)
                    mOut[r, 16 * g_o + 8 + 2 * lc + 1] = unpack_f16_hi(w1)


class WgmmaDescProbe:
    """Silicon bit-exactness probe for hoisted 64-bit / 32-bit descriptors, 32-bit mbarriers & inline-PTX WGMMA."""

    def __init__(
        self,
        key_chunk: int = 64,
        lo32: bool = False,
        pv_sum_intlv: bool = False,
        sum_f16: bool = False,
        pv_f16: bool = False,
        sum_f16_single: bool = False,
    ):
        if key_chunk not in (32, 64, 128):
            raise ValueError(f"WgmmaDescProbe key_chunk must be 32, 64, or 128, got {key_chunk}")
        if lo32 and key_chunk != 64:
            raise ValueError(f"WgmmaDescProbe lo32=True requires key_chunk=64, got {key_chunk}")
        if pv_sum_intlv and not lo32:
            raise ValueError("WgmmaDescProbe pv_sum_intlv=True requires lo32=True")
        if sum_f16 and not (lo32 and pv_sum_intlv):
            raise ValueError("WgmmaDescProbe sum_f16=True requires lo32=True and pv_sum_intlv=True")
        if pv_f16 and not sum_f16:
            raise ValueError("WgmmaDescProbe pv_f16=True requires sum_f16=True")
        if sum_f16_single and (not sum_f16 or pv_f16):
            raise ValueError("WgmmaDescProbe sum_f16_single=True requires sum_f16=True and pv_f16=False")
        self.key_chunk = key_chunk
        self.lo32 = lo32
        self.pv_sum_intlv = pv_sum_intlv
        self.sum_f16 = sum_f16
        self.pv_f16 = pv_f16
        self.sum_f16_single = sum_f16_single

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mP: cute.Tensor,
        mS: cute.Tensor,
        mO: cute.Tensor,
        mL: cute.Tensor,
        stream: cuda.CUstream,
    ):
        fp16 = cutlass.Float16
        k_major, mn_major = utils.LayoutEnum.ROW_MAJOR, utils.LayoutEnum.COL_MAJOR
        k_mode, mn_mode, rmem = (
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            warpgroup.OperandSource.RMEM,
        )
        q_layout = sm90_utils.make_smem_layout_a(k_major, (64, self.key_chunk, DIMS), fp16, 1)
        k_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), fp16, 2)
        v_layout = sm90_utils.make_smem_layout_b(mn_major, (64, DIMS, SM90_KEY_TILE), fp16, 2)
        ones_layout = sm90_utils.make_smem_layout_b(k_major, (64, ONES_N8, 32), fp16, 1)
        qk_mma = sm90_utils.make_trivial_tiled_mma(fp16, fp16, k_mode, k_mode, fp16, (1, 1, 1), (64, self.key_chunk), rmem)
        pv_mma = sm90_utils.make_trivial_tiled_mma(fp16, fp16, k_mode, mn_mode, cutlass.Float32, (1, 1, 1), (64, DIMS), rmem)

        @cute.struct
        class Storage:
            bars: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, 4], 16]
            sq: cute.struct.Align[cute.struct.MemRange[fp16, cute.cosize(q_layout)], 1024]
            sk: cute.struct.Align[cute.struct.MemRange[fp16, cute.cosize(k_layout)], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[fp16, cute.cosize(v_layout)], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[fp16, cute.cosize(ones_layout)], 1024]

        self.storage = Storage
        self.kernel(
            qk_mma, pv_mma, mQ, mK, mV, mP, mS, mO, mL, q_layout, k_layout, v_layout, ones_layout,
        ).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        qk_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mP: cute.Tensor,
        mS: cute.Tensor,
        mO: cute.Tensor,
        mL: cute.Tensor,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        ones_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        storage = utils.SmemAllocator().allocate(self.storage)
        sQ = storage.sq.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sK = storage.sk.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = storage.sv.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sOnes = storage.sones.get_tensor(ones_layout.outer, swizzle=ones_layout.inner)
        bars = storage.bars.data_ptr()
        if cutlass.const_expr(self.lo32):
            if tidx == 0:
                cute.arch.mbarrier_init(bars + 0, 1)
                cute.arch.mbarrier_init(bars + 1, 1)
                cute.arch.mbarrier_init_fence()
        for idx in cutlass.range_constexpr(16):
            e = idx * WG + tidx
            sQ[e // DIMS, e % DIMS, 0] = mQ[e // DIMS, e % DIMS]
        for idx in cutlass.range_constexpr(32):
            e = idx * WG + tidx
            sK[e // DIMS, e % DIMS, 1] = mK[e // DIMS, e % DIMS]
            sV[e // DIMS, e % DIMS, 1] = mV[e // DIMS, e % DIMS]
        for idx in cutlass.range_constexpr(2):
            e = idx * WG + tidx
            sOnes[e // 32, e % 32, 0] = cutlass.Float16(1.0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        mbar_code = cutlass.Int32(0)
        if cutlass.const_expr(self.lo32):
            bars_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(bars))
            d0, d1 = mbar_try_wait_two_u32(bars_u32, cutlass.Int32(0), off0=0, off1=8)
            cute.arch.sync_threads()
            if tidx == 0:
                mbar_arrive_u32(bars_u32, byte_off=0)
                mbar_arrive_u32(bars_u32, byte_off=8)
            mbar_wait_u32(bars_u32, cutlass.Int32(0), byte_off=0)
            mbar_wait_u32(bars_u32, cutlass.Int32(0), byte_off=8)
            a0, a1 = mbar_try_wait_two_u32(bars_u32, cutlass.Int32(0), off0=0, off1=8)
            mbar_code = (
                cutlass.Int32(cutlass.select_(d0 != 0, 1, 0))
                + cutlass.Int32(cutlass.select_(d1 != 0, 2, 0))
                + cutlass.Int32(cutlass.select_(a0 == 0, 4, 0))
                + cutlass.Int32(cutlass.select_(a1 == 0, 8, 0))
            )

        qk = qk_mma.get_slice(tidx)
        pv = pv_mma.get_slice(tidx)
        tSrQ = qk_mma.make_fragment_A(qk.partition_A(sQ)[None, None, None, 0])
        cute.autovec_copy(qk.partition_A(sQ)[None, None, None, 0], tSrQ)
        warpgroup.fence()

        sk_u32 = smem_ptr_u32(storage.sk.data_ptr())
        sv_u32 = smem_ptr_u32(storage.sv.data_ptr())
        sones_u32 = smem_ptr_u32(storage.sones.data_ptr())
        desc_k_st1 = pack_u64_lo_hi((((sk_u32 >> 4) & 0x3FFF) + 512) | 0x10000, _u32(0x80000020))
        desc_v_st1 = pack_u64_lo_hi(((sv_u32 >> 4) & 0x3FFF) + 512, _u32(0x80000020))
        ones_lo = ((sones_u32 >> 4) & 0x3FFF) | 0x10000
        desc_ones0 = pack_u64_lo_hi(ones_lo, _u32(0x80000000))
        desc_ones1 = pack_u64_lo_hi(ones_lo | 2, _u32(0x80000000))
        if cutlass.const_expr(self.lo32):
            desc_hi = cute.arch.make_warp_uniform(cutlass.Int32(_u32(0x80000020)))
            dk_st1_lo = cute.arch.make_warp_uniform(cutlass.Int32((((sk_u32 >> 4) & 0x3FFF) + 512) | 0x10000))
            dv_st1_lo = cute.arch.make_warp_uniform(cutlass.Int32(((sv_u32 >> 4) & 0x3FFF) + 512))
        else:
            desc_hi = cutlass.Int32(0)
            dk_st1_lo = cutlass.Int32(0)
            dv_st1_lo = cutlass.Int32(0)

        words = self.key_chunk // 4
        acc_s = qk.make_fragment_C(qk.partition_shape_C((64, self.key_chunk)))
        acc_s_i32 = cute.make_tensor(cute.recast_tensor(acc_s, cutlass.Int32).iterator, cute.make_layout((words, 1, 1)))
        w4, lr, lc = tidx // 32, (tidx % 32) // 4, tidx % 4
        chunks = 128 // self.key_chunk
        for c in cutlass.range_constexpr(chunks):
            for w in cutlass.range_constexpr(words):
                acc_s_i32[w, 0, 0] = cutlass.Int32(0)
            warpgroup.fence()
            if cutlass.const_expr(self.lo32):
                issue_qk_half_lo(
                    acc_s_i32, tSrQ, dk_st1_lo, desc_hi, self.key_chunk, lo_off=c * (self.key_chunk * 4), h2=0, commit=True,
                )
            else:
                issue_qk_half_fast(acc_s_i32, tSrQ, desc_k_st1 + cutlass.Int64(c * (self.key_chunk * 4)), self.key_chunk, 0, True)
            warpgroup.wait_group(0)
            for w in cutlass.range_constexpr(words):
                i_row = w % 2
                j_blk = w // 2
                r = 16 * w4 + 8 * i_row + lr
                c0 = c * self.key_chunk + 8 * j_blk + 2 * lc
                val = acc_s_i32[w, 0, 0]
                mS[r, c0] = cutlass.Float16(unpack_f16_lo(val))
                mS[r, c0 + 1] = cutlass.Float16(unpack_f16_hi(val))

        tOrP_h = cute.make_rmem_tensor(pv.partition_shape_A((64, 32)), cutlass.Float16)
        tOrP_w = cute.make_rmem_tensor(pv.partition_shape_A((64, 64)), cutlass.Float16)
        acc_o = pv.make_fragment_C(pv.partition_shape_C((64, DIMS)))
        acc_o_f16 = cute.make_rmem_tensor((8,), cutlass.Int32)
        acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), 1, 1), cutlass.Float32)
        acc_l_f16 = cute.make_rmem_tensor((2,), cutlass.Int32)
        acc_l_f32 = cute.make_rmem_tensor((2,), cutlass.Float32)
        acc_o.fill(0.0)
        acc_l.fill(0.0)
        for w in cutlass.range_constexpr(8):
            # Deliberately seed with nonzero FP16 (+1.0, +1.0) so pv_f16 reset_o=True is proven on sub_half=0.
            acc_o_f16[w] = cutlass.Int32(C_ONE if cutlass.const_expr(self.pv_f16) else 0)
        acc_l_f16[0] = cutlass.Int32(C_ONE if cutlass.const_expr(self.pv_f16 or self.sum_f16_single) else 0)
        acc_l_f16[1] = cutlass.Int32(C_ONE if cutlass.const_expr(self.pv_f16 or self.sum_f16_single) else 0)
        acc_l_f32.fill(0.0)
        if cutlass.const_expr(self.key_chunk in (32, 64) and not self.lo32):
            for sub32 in cutlass.range_constexpr(4):
                for kb in cutlass.range_constexpr(2):
                    p_f16 = cute.make_tensor(tOrP_h[None, 0, kb].iterator, cute.make_layout(8))
                    for w_kb in cutlass.range_constexpr(4):
                        i_row = w_kb % 2
                        j_blk = w_kb // 2
                        r = 16 * w4 + 8 * i_row + lr
                        c0 = sub32 * 32 + 16 * kb + 8 * j_blk + 2 * lc
                        p_f16[2 * w_kb] = mP[r, c0]
                        p_f16[2 * w_kb + 1] = mP[r, c0 + 1]
                warpgroup.fence()
                issue_pv_half_fast(
                    acc_o, tOrP_h, desc_v_st1 + cutlass.Int64(sub32 * 2 * 64), 2, acc_l, desc_ones0, desc_ones1, 0, True,
                )
                warpgroup.wait_group(0)
        else:
            for sub_half in cutlass.range_constexpr(2):
                for kb in cutlass.range_constexpr(4):
                    p_f16 = cute.make_tensor(tOrP_w[None, 0, kb].iterator, cute.make_layout(8))
                    for w_kb in cutlass.range_constexpr(4):
                        i_row = w_kb % 2
                        j_blk = w_kb // 2
                        r = 16 * w4 + 8 * i_row + lr
                        c0 = sub_half * 64 + 16 * kb + 8 * j_blk + 2 * lc
                        p_f16[2 * w_kb] = mP[r, c0]
                        p_f16[2 * w_kb + 1] = mP[r, c0 + 1]
                warpgroup.fence()
                if cutlass.const_expr(self.lo32):
                    issue_pv_half_lo(
                        acc_o, tOrP_w, dv_st1_lo, desc_hi, 4, acc_l, desc_ones0, desc_ones1,
                        lo_off=sub_half * 4 * 64, h2=0, commit=True,
                        pv_sum_intlv=self.pv_sum_intlv, sum_f16=self.sum_f16, acc_l_f16=acc_l_f16,
                        pv_f16_lo=self.pv_f16, acc_o_f16=acc_o_f16, reset_o=(sub_half == 0),
                        reset_l=(sub_half == 0) if cutlass.const_expr(self.sum_f16_single) else True,
                    )
                else:
                    issue_pv_half_fast(
                        acc_o, tOrP_w, desc_v_st1 + cutlass.Int64(sub_half * 4 * 64), 4, acc_l, desc_ones0, desc_ones1, 0, True,
                    )
                warpgroup.wait_group(0)
                if cutlass.const_expr(self.sum_f16 and not self.pv_f16 and not self.sum_f16_single):
                    # Deliberately do NOT zero acc_l_f16 between sub_half=0 and 1 to verify scale_d=0 on kb=0.
                    acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16[0])
                    acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16[1])
            if cutlass.const_expr(self.pv_f16):
                flush_acc_o_f16_to_f32(acc_o_f16, acc_o, zero=False)
                acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16[0])
                acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16[1])
            elif cutlass.const_expr(self.sum_f16_single):
                acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16[0])
                acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16[1])

        for i_row in cutlass.range_constexpr(2):
            r = 16 * w4 + 8 * i_row + lr
            if lc == 0:
                l_out = acc_l_f32[i_row] if cutlass.const_expr(self.sum_f16) else acc_l[2 * i_row, 0, 0]
                mL[r] = cutlass.Float32(
                    cutlass.select_(mbar_code == 0, l_out, -1000.0 - cutlass.Float32(mbar_code))
                )
            for v in cutlass.range_constexpr(16):
                if cutlass.const_expr((v // 2) % 2 == i_row):
                    d = 8 * (v // 4) + 2 * lc + v % 2
                    mO[r, d] = acc_o[v, 0, 0]


def _make_cluster_probe_storage(bars_n: int, sb_words: int):
    """Construct SMEM storage struct for ``ClusterMcastProbe`` outside ``@cute.jit`` AST rewriting."""

    @cute.struct
    class ClusterProbeStorage:
        bars: cute.struct.Align[cute.struct.MemRange[cutlass.Int64, bars_n], 16]
        sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, sb_words], 128]

    return ClusterProbeStorage


class ClusterMcastProbe:
    """Self-contained H100 silicon probe verifying SM90 CTA cluster TMA bulk multicast + dual-phase mbarriers."""

    def __init__(self, cluster_m: int = 2, stages: int = 2, steps: int = 5):
        if cluster_m not in (2, 4):
            raise ValueError(f"cluster_m must be 2 or 4, got {cluster_m}")
        if stages < 2:
            raise ValueError(f"stages must be >= 2, got {stages}")
        self.cluster_m = cluster_m
        self.stages = stages
        self.steps = steps
        self.b_full = 0
        self.b_empty = stages
        self.b_ready = 2 * stages
        self.storage = None

    @cute.jit
    def __call__(self, mSrc: cute.Tensor, mOut: cute.Tensor, src_ptr: cutlass.Int64, stream: cuda.CUstream):
        sb_layout = cute.make_layout((8192, self.stages), stride=(1, 8192))
        self.storage = _make_cluster_probe_storage(3 * self.stages, cute.cosize(sb_layout))
        self.kernel(mSrc, mOut, src_ptr, sb_layout).launch(
            grid=[self.cluster_m * 2, 1, 1],
            block=[WG, 1, 1],
            cluster=[self.cluster_m, 1, 1],
            stream=stream,
        )

    @cute.kernel
    def kernel(self, mSrc: cute.Tensor, mOut: cute.Tensor, src_ptr: cutlass.Int64, sb_layout: cute.Layout):
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        c_rank = cluster_ctarank()
        c_id = block // self.cluster_m
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        sB = storage.sb.get_tensor(sb_layout)
        bars_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(bars))
        sb_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(storage.sb.data_ptr()))
        remote_b_ready_u32 = cute.arch.make_warp_uniform(
            mapa_shared_cluster_u32(bars_u32 + 8 * self.b_ready, cutlass.Int32(0))
        )

        if tidx == 0:
            for s in cutlass.range_constexpr(self.stages):
                cute.arch.mbarrier_init(bars + self.b_full + s, 1)
                cute.arch.mbarrier_init(bars + self.b_empty + s, 3)
                if c_rank == 0:
                    cute.arch.mbarrier_init(bars + self.b_ready + s, self.cluster_m - 1)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()
        cluster_sync()

        tx_bytes = 32768
        cta_mask = (1 << self.cluster_m) - 1
        err = cutlass.Int32(0)
        for g in cutlass.range(self.steps, unroll=1):
            bs = g % self.stages
            phase = (g // self.stages) % 2
            step_idx = c_id * self.steps + g
            if warp == 0:
                if lane == 0:
                    mbar_wait_u32(bars_u32 + 8 * (self.b_empty + bs), phase ^ 1)
                    if c_rank == 0:
                        mbar_wait_cluster_u32(bars_u32 + 8 * (self.b_ready + bs), phase)
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + self.b_full + bs, tx_bytes)
                        cp_async_bulk_g2s_multicast(
                            sb_u32 + bs * tx_bytes,
                            src_ptr + cutlass.Int64(step_idx) * cutlass.Int64(tx_bytes),
                            tx_bytes,
                            bars_u32 + 8 * (self.b_full + bs),
                            cta_mask,
                        )
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + self.b_full + bs, tx_bytes)
                        mbar_arrive_cluster_u32(remote_b_ready_u32 + 8 * bs)
            else:
                mbar_wait_u32(bars_u32 + 8 * (self.b_full + bs), phase)
                local_w = (warp - 1) * 32 + lane
                for k in cutlass.range_constexpr(86):
                    idx = k * 96 + local_w
                    if idx < 8192:
                        if sB[idx, bs] != mSrc[step_idx, idx]:
                            err = err + 1
                cute.arch.fence_view_async_shared()
                warp_release_u32(bars_u32 + 8 * (self.b_empty + bs), lane)
        if err != 0:
            cute.arch.atomic_add(mOut.iterator + block, err, sem="relaxed", scope="gpu")
        cute.arch.sync_threads()
        cluster_sync()


@cute.jit
def decode_fp16(t, n_rg, n_qt, sr, sq, diag_order):
    """Tile coordinate decoder: L2 diagonal swizzle when diag_order=True, else linear (head, qt, rg)."""
    if cutlass.const_expr(diag_order):
        return decode(t, n_rg, n_qt, sr, sq)
    per_head = n_rg * n_qt
    head = t // per_head
    u = t - head * per_head
    qt = u // n_rg
    rg = u - qt * n_rg
    return head, rg, qt


@cute.jit
def drain_fp16(sFails, warpgroups):
    """Safe drain helper parameterized by warpgroups (4 for RG=3, 5 for RG=4)."""
    failed = cutlass.Int64(0)
    for r in cutlass.range_constexpr(warpgroups):
        failed = failed | sFails[r, 0]
    if failed != 0:
        start = global_timer()
        while global_timer() - start < DRAIN_NS:
            nanosleep(FENCE_SLEEP_NS)


def meet_fence_fp16():
    """Loader warp side of inter-wave fence on non-colliding barrier IDs."""
    cute.arch.sync_warp()
    cute.arch.barrier(barrier_id=BAR_TILE_DONE_FP16, number_of_threads=FENCE_THREADS)
    cute.arch.barrier(barrier_id=BAR_FENCE_PASSED_FP16, number_of_threads=FENCE_THREADS)


@cute.jit
def fence_wait_fp16(mCounters, mTimeouts, i, total_units, wave_units, fence):
    """Wave-fence wait parameterized by cluster wave stride (114 for c1, 57 for c2, 28 for c4)."""
    size = total_units - (i - 1) * wave_units
    if size > wave_units:
        size = wave_units
    start = global_timer()
    seen = counter_load(mCounters.iterator + (i - 1), fence)
    late = cutlass.Int32(0)
    while seen < size and late == 0:
        nanosleep(FENCE_SLEEP_NS)
        seen = counter_load(mCounters.iterator + (i - 1), fence)
        if global_timer() - start > SM90_FENCE_TIMEOUT_NS:
            late = cutlass.Int32(1)
    if late != 0:
        cute.arch.atomic_add(mTimeouts.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def fence_wait_warp_fp16(mCounters, mTimeouts, i, total_units, wave_units, fence, lane):
    """Whole-warp wave-fence wait parameterized by cluster wave stride."""
    size = total_units - (i - 1) * wave_units
    if size > wave_units:
        size = wave_units
    start = global_timer()
    seen = cute.arch.shuffle_sync(counter_load(mCounters.iterator + (i - 1), fence), 0)
    late = cutlass.Int32(0)
    while seen < size and late == 0:
        nanosleep(FENCE_SLEEP_NS)
        seen = counter_load(mCounters.iterator + (i - 1), fence)
        if global_timer() - start > SM90_FENCE_TIMEOUT_NS:
            late = cutlass.Int32(1)
        seen = cute.arch.shuffle_sync(seen, 0)
        late = cute.arch.shuffle_sync(late, 0)
    if late != 0 and lane == 0:
        cute.arch.atomic_add(mTimeouts.iterator, cutlass.Int32(1), sem="relaxed", scope="gpu")


@cute.jit
def run_fence_fp16(mCounters, mTimeouts, mine, tiles, fence, diag, lane, wave_units=SM90_BLOCKS, cluster_m=1):
    """Producer FENCE_WARP using non-colliding BAR_TILE_DONE_FP16 / BAR_FENCE_PASSED_FP16."""
    for i in cutlass.range(mine, unroll=1):
        if i > 0:
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=BAR_TILE_DONE_FP16, number_of_threads=FENCE_THREADS)
            if (diag & DIAG_WARP_FENCE) != 0:
                if cutlass.const_expr(cluster_m == 1):
                    fence_wait_warp(mCounters, mTimeouts, i, tiles, fence, lane)
                else:
                    fence_wait_warp_fp16(mCounters, mTimeouts, i, tiles, wave_units, fence, lane)
            else:
                if lane == 0:
                    if cutlass.const_expr(cluster_m == 1):
                        fence_wait(mCounters, mTimeouts, i, tiles, fence, False, None, 0, False)
                    else:
                        fence_wait_fp16(mCounters, mTimeouts, i, tiles, wave_units, fence)
            cute.arch.sync_warp()
            cute.arch.barrier(barrier_id=BAR_FENCE_PASSED_FP16, number_of_threads=FENCE_THREADS)


@cute.jit
def load_qkv_fp16(
    tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, sFails, sProgAll,
    block, mine, n_rg, n_qt, n_kt, band, sr, sq, fence, budget, lane,
    q_stages, kv_stages, share_qk_smem, q_full_base, q_empty_base, kv_full_base, kv_empty_base,
    row_group, diag_order, field, diag_keys=False, fast_wait=True,
    c_id=0, c_rank=0, cluster_m=1, stride_clusters=SM90_BLOCKS,
    k_stages=None, k_empty_base=0,
):
    """Producer KV_WARP: TMA loads of FP16 Q, K, V (8 KiB/row each) for row_group in {2, 3, 4}, kv_stages in {2, 3, 4}."""
    sep_k_stages = k_stages is not None and k_stages != kv_stages
    g = cutlass.Int32(0)
    s_kv = cutlass.Int32(0)
    p_kv = cutlass.Int32(0)
    s_k = cutlass.Int32(0)
    p_k = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        if cutlass.const_expr(cluster_m > 1):
            head, cg, qt = decode_fp16(c_id + i * stride_clusters, n_rg, n_qt, sr, sq, diag_order)
            rg = cg * cluster_m + c_rank
        else:
            head, rg, qt = decode_fp16(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq, diag_order)
        qt_mod = qt % n_kt
        if fence != 0 and i > 0:
            meet_fence_fp16()
        if cutlass.const_expr(share_qk_smem):
            qs = s_kv if cutlass.const_expr(kv_stages in (3, 4)) else (g % kv_stages)
            q_empty_phase = (p_kv ^ 1) if cutlass.const_expr(kv_stages in (3, 4)) else (((g // kv_stages) % 2) ^ 1)
            q_bar = q_full_base
            if lane == 0:
                wait_mbar(
                    bars, kv_empty_base + qs, q_empty_phase, budget, sFails, sProgAll, 0, i, g,
                    fast_wait, field,
                )
                cute.arch.mbarrier_arrive_and_expect_tx(bars + q_full_base, row_group * TILE_BYTES_FP16)
        else:
            qs = i % q_stages
            q_bar = q_full_base + qs
            if lane == 0:
                wait_mbar(
                    bars, q_empty_base + qs, ((i // q_stages) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g,
                    fast_wait, field,
                )
                cute.arch.mbarrier_arrive_and_expect_tx(bars + q_full_base + qs, row_group * TILE_BYTES_FP16)
        for j in cutlass.range_constexpr(row_group):
            row = rg * row_group + j
            if row > band - 1:
                row = band - 1
            gQ = cute.local_tile(tQ, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
            tQs, tQg = cpasync.tma_partition(
                tma_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gQ, 0, 2)
            )
            cute.copy(tma_q, tQg[None, qt], tQs[None, qs * row_group + j], tma_bar_ptr=bars + q_bar)
        if cutlass.const_expr(share_qk_smem):
            if lane == 0:
                wait_mbar(bars, q_empty_base, i % 2, budget, sFails, sProgAll, 0, i, g, fast_wait, field)
        for kt in cutlass.range(n_kt, unroll=1):
            kt_eff = kt
            if cutlass.const_expr(diag_keys):
                kt_eff = qt_mod + kt
                if kt_eff >= n_kt:
                    kt_eff = kt_eff - n_kt
            s = s_kv if cutlass.const_expr(kv_stages in (3, 4)) else (g % kv_stages)
            kv_empty_phase = (p_kv ^ 1) if cutlass.const_expr(kv_stages in (3, 4)) else (((g // kv_stages) % 2) ^ 1)
            k_slot = s_k if cutlass.const_expr(sep_k_stages) else s
            if lane == 0:
                if cutlass.const_expr(not share_qk_smem):
                    wait_mbar(
                        bars, kv_empty_base + s, kv_empty_phase, budget, sFails, sProgAll, 0, i, g,
                        fast_wait, field,
                    )
                    if cutlass.const_expr(sep_k_stages):
                        wait_mbar(
                            bars, k_empty_base + s_k, p_k ^ 1, budget, sFails, sProgAll, 0, i, g,
                            fast_wait, field,
                        )
                else:
                    if kt > 0:
                        wait_mbar(
                            bars, kv_empty_base + s, kv_empty_phase, budget, sFails, sProgAll, 0, i, g,
                            fast_wait, field,
                        )
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bars + kv_full_base + s, 2 * row_group * TILE_BYTES_FP16
                )
            for j in cutlass.range_constexpr(row_group):
                row = rg * row_group + j
                if row > band - 1:
                    row = band - 1
                gK = cute.local_tile(tK, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                tKs, tKg = cpasync.tma_partition(
                    tma_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gK, 0, 2)
                )
                cute.copy(tma_k, tKg[None, kt_eff], tKs[None, k_slot * row_group + j], tma_bar_ptr=bars + kv_full_base + s)
                gV = cute.local_tile(tV, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                tVs, tVg = cpasync.tma_partition(
                    tma_v, 0, cute.make_layout(1), cute.group_modes(sV, 0, 2), cute.group_modes(gV, 0, 2)
                )
                cute.copy(tma_v, tVg[None, kt_eff], tVs[None, s * row_group + j], tma_bar_ptr=bars + kv_full_base + s)
            if cutlass.const_expr(kv_stages in (3, 4)):
                s_kv = s_kv + 1
                if s_kv == kv_stages:
                    s_kv = cutlass.Int32(0)
                    p_kv = p_kv ^ 1
            if cutlass.const_expr(sep_k_stages):
                s_k = s_k + 1
                if s_k == k_stages:
                    s_k = cutlass.Int32(0)
                    p_k = p_k ^ 1
            g = g + 1


@cute.jit
def load_bias_step_ring_fp16(
    mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
    block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
    step_words, b_stages, b_full_base, b_empty_base, diag_order, field, diag_keys=False, fast_wait=True,
    bias_step_64=False,
    bias_ptr=0, sb_u32=0, bars_u32=0, b_ready_base=0, c_id=0, c_rank=0, cluster_m=1,
    stride_clusters=SM90_BLOCKS,
):
    """Producer BIAS_WARP: 1 bulk copy (or SM90 cluster multicast when cluster_m > 1) of 32 KiB per step."""
    step_copy = cute.make_copy_atom(
        cpasync.CopyBulkG2SOp(), cutlass.Int32, num_bits_per_copy=step_words * 32
    )
    g = cutlass.Int32(0)
    s_b = cutlass.Int32(0)
    p_b = cutlass.Int32(0)
    if cutlass.const_expr(cluster_m > 1):
        remote_b_ready_u32 = cute.arch.make_warp_uniform(
            mapa_shared_cluster_u32(bars_u32 + 8 * b_ready_base, cutlass.Int32(0))
        )
        tx_bytes = step_words * 4
        cta_mask = (1 << cluster_m) - 1
    else:
        remote_b_ready_u32 = cutlass.Int32(0)
        tx_bytes = 0
        cta_mask = 0
    for i in cutlass.range(mine, unroll=1):
        if cutlass.const_expr(cluster_m > 1):
            head, _, qt = decode_fp16(c_id + i * stride_clusters, n_rg, n_qt, sr, sq, diag_order)
        else:
            head, rg, qt = decode_fp16(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq, diag_order)
        qt_mod = qt % n_kt
        if fence != 0 and i > 0:
            meet_fence_fp16()
        for kt in cutlass.range(n_kt, unroll=1):
            kt_eff = kt
            if cutlass.const_expr(diag_keys):
                kt_eff = qt_mod + kt
                if kt_eff >= n_kt:
                    kt_eff = kt_eff - n_kt
            if cutlass.const_expr(bias_step_64):
                for c in cutlass.range_constexpr(2):
                    if lane == 0:
                        wait_mbar(
                            bars, b_empty_base + s_b, p_b ^ 1, budget, sFails, sProgAll, 0, i, g, fast_wait, field,
                        )
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + b_full_base + s_b, step_words * 4)
                        step_idx = ((head * n_qt + qt) * n_kt + kt_eff) * 2 + c
                        src, dst = cpasync.group_bulk_copy_modes(mBias[step_idx, None], sB[None, s_b])
                        cute.copy(step_copy, src, dst, mbar_ptr=bars + b_full_base + s_b)
                    s_b = s_b + 1
                    if s_b == b_stages:
                        s_b = cutlass.Int32(0)
                        p_b = p_b ^ 1
            else:
                bs = s_b if cutlass.const_expr(b_stages in (2, 3)) else (g % b_stages)
                b_phase = p_b if cutlass.const_expr(b_stages in (2, 3)) else ((g // b_stages) % 2)
                if lane == 0:
                    wait_mbar(
                        bars, b_empty_base + bs, b_phase ^ 1, budget, sFails, sProgAll, 0, i, g,
                        fast_wait, field,
                    )
                    if cutlass.const_expr(cluster_m > 1):
                        if c_rank == 0:
                            mbar_wait_cluster_u32(bars_u32 + 8 * (b_ready_base + bs), b_phase)
                            cute.arch.mbarrier_arrive_and_expect_tx(bars + b_full_base + bs, tx_bytes)
                            step_idx = (head * n_qt + qt) * n_kt + kt_eff
                            cp_async_bulk_g2s_multicast(
                                sb_u32 + bs * tx_bytes,
                                bias_ptr + cutlass.Int64(step_idx) * cutlass.Int64(tx_bytes),
                                tx_bytes,
                                bars_u32 + 8 * (b_full_base + bs),
                                cta_mask,
                            )
                        else:
                            cute.arch.mbarrier_arrive_and_expect_tx(bars + b_full_base + bs, tx_bytes)
                            mbar_arrive_cluster_u32(remote_b_ready_u32 + 8 * bs)
                    else:
                        cute.arch.mbarrier_arrive_and_expect_tx(bars + b_full_base + bs, step_words * 4)
                        step_idx = (head * n_qt + qt) * n_kt + kt_eff
                        src, dst = cpasync.group_bulk_copy_modes(mBias[step_idx, None], sB[None, bs])
                        cute.copy(step_copy, src, dst, mbar_ptr=bars + b_full_base + bs)
                if cutlass.const_expr(b_stages in (2, 3)):
                    s_b = s_b + 1
                    if s_b == b_stages:
                        s_b = cutlass.Int32(0)
                        p_b = p_b ^ 1
            if fence != 0 and kt == arrive_step and lane == 0 and (cutlass.const_expr(cluster_m == 1) or c_rank == 0):
                fence_arrive(mCounters, i, fence)
            g = g + 1
        if lane == 0:
            sProg[0] = cutlass.Int16(g)


@cute.jit
def tree_max_row_fp16(acc_s_i32, h2, i, key_chunk=32):
    """Balanced hmax2 + scalar fmax across 8 (k32), 16 (k64), or 32 (k128) FP16 values in row (h2, i)."""
    m0 = hmax2(acc_s_i32[0 + i, h2, 0], acc_s_i32[2 + i, h2, 0])
    m1 = hmax2(acc_s_i32[4 + i, h2, 0], acc_s_i32[6 + i, h2, 0])
    m01 = hmax2(m0, m1)
    if cutlass.const_expr(key_chunk >= 64):
        m2 = hmax2(acc_s_i32[8 + i, h2, 0], acc_s_i32[10 + i, h2, 0])
        m3 = hmax2(acc_s_i32[12 + i, h2, 0], acc_s_i32[14 + i, h2, 0])
        m01 = hmax2(m01, hmax2(m2, m3))
    if cutlass.const_expr(key_chunk == 128):
        m4 = hmax2(acc_s_i32[16 + i, h2, 0], acc_s_i32[18 + i, h2, 0])
        m5 = hmax2(acc_s_i32[20 + i, h2, 0], acc_s_i32[22 + i, h2, 0])
        m6 = hmax2(acc_s_i32[24 + i, h2, 0], acc_s_i32[26 + i, h2, 0])
        m7 = hmax2(acc_s_i32[28 + i, h2, 0], acc_s_i32[30 + i, h2, 0])
        m01 = hmax2(m01, hmax2(hmax2(m4, m5), hmax2(m6, m7)))
    return cute.arch.fmax(unpack_f16_lo(m01), unpack_f16_hi(m01))


@cute.jit
def add_row_sum_to_acc_l(acc_l, row_sum_h2):
    """Unpack packed f16x2 chunk row-sums (sum <= 32,768 per lane) into Float32 row-sum accumulator."""
    for r in cutlass.range_constexpr(4):
        w = row_sum_h2[r]
        acc_l[r] = acc_l[r] + unpack_f16_lo(w) + unpack_f16_hi(w)


@cute.jit
def flush_acc_l_fp16(acc_l_i32, acc_l_f32, m_halves):
    """Flush FP16 sum_mma accumulators into FP32 row-sum registers and zero FP16 accumulators."""
    for h2 in cutlass.range_constexpr(m_halves):
        for i in cutlass.range_constexpr(2):
            acc_l_f32[i + 2 * h2] = acc_l_f32[i + 2 * h2] + unpack_f16_lo(acc_l_i32[i, h2, 0])
            acc_l_i32[i, h2, 0] = cutlass.Int32(0)


@cute.jit
def flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, wg_idx, m_halves, pv_smem_o):
    """Flush FP16 PV accumulators into SMEM ``sO_f32`` or FP32 ``acc_o_f32`` registers and zero FP16 accumulators."""
    if cutlass.const_expr(pv_smem_o):
        for h2 in cutlass.range_constexpr(m_halves):
            for i in cutlass.range_constexpr(2):
                for g_o in cutlass.range_constexpr(2):
                    tmp = cute.make_rmem_tensor((4,), cutlass.Float32)
                    cute.autovec_copy(sO_f32[(None, local), g_o, i, h2, wg_idx], tmp)
                    w0 = acc_o_i32[4 * g_o + i, h2, 0]
                    w1 = acc_o_i32[4 * g_o + 2 + i, h2, 0]
                    tmp[0] = tmp[0] + unpack_f16_lo(w0)
                    tmp[1] = tmp[1] + unpack_f16_hi(w0)
                    tmp[2] = tmp[2] + unpack_f16_lo(w1)
                    tmp[3] = tmp[3] + unpack_f16_hi(w1)
                    cute.autovec_copy(tmp, sO_f32[(None, local), g_o, i, h2, wg_idx])
                    acc_o_i32[4 * g_o + i, h2, 0] = cutlass.Int32(0)
                    acc_o_i32[4 * g_o + 2 + i, h2, 0] = cutlass.Int32(0)
    else:
        for h2 in cutlass.range_constexpr(m_halves):
            for w in cutlass.range_constexpr(8):
                val = acc_o_i32[w, h2, 0]
                acc_o_f32[2 * w, h2, 0] = acc_o_f32[2 * w, h2, 0] + unpack_f16_lo(val)
                acc_o_f32[2 * w + 1, h2, 0] = acc_o_f32[2 * w + 1, h2, 0] + unpack_f16_hi(val)
                acc_o_i32[w, h2, 0] = cutlass.Int32(0)


@cute.jit
def flush_acc_o_f16_to_f32(acc_o_f16, acc_o_f32, zero=False):
    """Flush 8 packed FP16x2 PV accumulators into 16 FP32 ``acc_o_f32[v, 0, 0]`` registers."""
    for w in cutlass.range_constexpr(8):
        val = acc_o_f16[w]
        acc_o_f32[2 * w, 0, 0] = acc_o_f32[2 * w, 0, 0] + unpack_f16_lo(val)
        acc_o_f32[2 * w + 1, 0, 0] = acc_o_f32[2 * w + 1, 0, 0] + unpack_f16_hi(val)
        if cutlass.const_expr(zero):
            acc_o_f16[w] = cutlass.Int32(0)


@cute.jit
def flush_rescale_row_fp16(
    acc_o_i32, acc_o_f32, sO_f32, acc_l_i32, acc_l_f32,
    local, wg_idx, h2, i, alpha, pv_smem_o, r_idx,
):
    """Flush partial FP16 row (h2, i) into FP32 before applying online-softmax rescale ``alpha``."""
    if cutlass.const_expr(pv_smem_o):
        for g_o in cutlass.range_constexpr(2):
            tmp = cute.make_rmem_tensor((4,), cutlass.Float32)
            cute.autovec_copy(sO_f32[(None, local), g_o, i, h2, wg_idx], tmp)
            w0 = acc_o_i32[4 * g_o + i, h2, 0]
            w1 = acc_o_i32[4 * g_o + 2 + i, h2, 0]
            tmp[0] = (tmp[0] + unpack_f16_lo(w0)) * alpha
            tmp[1] = (tmp[1] + unpack_f16_hi(w0)) * alpha
            tmp[2] = (tmp[2] + unpack_f16_lo(w1)) * alpha
            tmp[3] = (tmp[3] + unpack_f16_hi(w1)) * alpha
            cute.autovec_copy(tmp, sO_f32[(None, local), g_o, i, h2, wg_idx])
            acc_o_i32[4 * g_o + i, h2, 0] = cutlass.Int32(0)
            acc_o_i32[4 * g_o + 2 + i, h2, 0] = cutlass.Int32(0)
    else:
        for j_o in cutlass.range_constexpr(4):
            w = 2 * j_o + i
            val = acc_o_i32[w, h2, 0]
            acc_o_f32[2 * w, h2, 0] = (acc_o_f32[2 * w, h2, 0] + unpack_f16_lo(val)) * alpha
            acc_o_f32[2 * w + 1, h2, 0] = (acc_o_f32[2 * w + 1, h2, 0] + unpack_f16_hi(val)) * alpha
            acc_o_i32[w, h2, 0] = cutlass.Int32(0)
    acc_l_f32[r_idx] = (acc_l_f32[r_idx] + unpack_f16_lo(acc_l_i32[i, h2, 0])) * alpha
    acc_l_i32[i, h2, 0] = cutlass.Int32(0)


@cute.jit
def zero_so_f32(sO_f32, local, wg_idx, m_halves):
    """Zero per-consumer-warpgroup SMEM FP32 output accumulator slots at tile start."""
    z = cute.make_rmem_tensor((4,), cutlass.Float32)
    z.fill(0.0)
    for h2 in cutlass.range_constexpr(m_halves):
        for i in cutlass.range_constexpr(2):
            for g_o in cutlass.range_constexpr(2):
                cute.autovec_copy(z, sO_f32[(None, local), g_o, i, h2, wg_idx])


@cute.jit
def _eval_8words_fp16(
    acc_s_i32, ps0, ps1, neg0, neg1, scale_h2, quad_mask, sub, h2, interleave_quad,
    pre_vmax=False, compute_max=False, m_acc=C_THRESH, quad_iadd3=False,
):
    """Evaluate 8 packed f16x2 words for one 32-key sub-chunk half and store to ps0/ps1."""
    ws = cute.make_rmem_tensor((8,), cutlass.Int32)
    m_out = cutlass.Int32(m_acc)
    if cutlass.const_expr(interleave_quad):
        zs = cute.make_rmem_tensor((8,), cutlass.Int32)
        for w in cutlass.range_constexpr(8):
            neg_k = neg0 if cutlass.const_expr((w % 2) == 0) else neg1
            zs[w] = hfma2(acc_s_i32[8 * sub + w, h2, 0], scale_h2, neg_k)
        if cutlass.const_expr(pre_vmax and compute_max):
            t0 = vhmax3_f16x2(zs[0], zs[1], zs[2])
            t1 = vhmax3_f16x2(zs[3], zs[4], zs[5])
            t2 = vhmax3_f16x2(zs[6], zs[7], m_out)
            m_out = vhmax3_f16x2(t0, t1, t2)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(not quad_mask[w]):
                ws[w] = ex2_f16x2(zs[w])
        zc = cute.make_rmem_tensor((8,), cutlass.Int32)
        t_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        f_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        p_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                zc[w] = hmax2(zs[w], C_M15) if cutlass.const_expr(pre_vmax) else hmin2(hmax2(zs[w], C_M15), C_P16)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                t_exp[w] = hadd2(zc[w], C_1039)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                fl = hadd2(t_exp[w], C_M1039)
                f_exp[w] = hsub2(zc[w], fl)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                p_exp[w] = hfma2(C_C2, f_exp[w], C_C1)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                p_exp[w] = hfma2(p_exp[w], f_exp[w], C_ONE)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                ws[w] = hmul2(p_exp[w], shf_l10_emask(t_exp[w]))
        for w in cutlass.range_constexpr(4):
            ps0[w] = ws[w]
            ps1[w] = ws[w + 4]
    elif cutlass.const_expr(pre_vmax):
        zs = cute.make_rmem_tensor((8,), cutlass.Int32)
        for w in cutlass.range_constexpr(8):
            neg_k = neg0 if cutlass.const_expr((w % 2) == 0) else neg1
            zs[w] = hfma2(acc_s_i32[8 * sub + w, h2, 0], scale_h2, neg_k)
        if cutlass.const_expr(compute_max):
            t0 = vhmax3_f16x2(zs[0], zs[1], zs[2])
            t1 = vhmax3_f16x2(zs[3], zs[4], zs[5])
            t2 = vhmax3_f16x2(zs[6], zs[7], m_out)
            m_out = vhmax3_f16x2(t0, t1, t2)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                val = exp2_quad_iadd3_fp16x2(zs[w]) if cutlass.const_expr(quad_iadd3) else exp2_quad_9op_fp16x2(zs[w])
            else:
                val = ex2_f16x2(zs[w])
            ws[w] = val
            if cutlass.const_expr(w < 4):
                ps0[w] = val
            else:
                ps1[w - 4] = val
    else:
        for w in cutlass.range_constexpr(8):
            neg_k = neg0 if cutlass.const_expr((w % 2) == 0) else neg1
            zs = hfma2(acc_s_i32[8 * sub + w, h2, 0], scale_h2, neg_k)
            val = exp2_quad_fp16x2(zs) if cutlass.const_expr(quad_mask[w]) else ex2_f16x2(zs)
            ws[w] = val
            if cutlass.const_expr(w < 4):
                ps0[w] = val
            else:
                ps1[w - 4] = val
    return ws, m_out


@cute.jit
def eval_p_sub_fp16(
    acc_s_i32, p_dst, neg_m_h2, scale_h2, quad_pairs, sub, compute_max=True, m_acc_init=C_THRESH,
    row_sum_h2=None, interleave_quad=False, pre_vmax=False,
):
    """Evaluate one 32-key sub-chunk (`sub` in {0, 1}) of ``acc_s_i32`` into ``p_dst`` + optional HADD2 row-sum."""
    quad_mask = QUAD_MASKS[quad_pairs]
    m_acc = cutlass.Int32(m_acc_init)
    for h2 in cutlass.range_constexpr(2):
        neg0 = neg_m_h2[2 * h2]
        neg1 = neg_m_h2[1 + 2 * h2]
        ps0 = cute.make_tensor(
            cute.recast_tensor(p_dst[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ps1 = cute.make_tensor(
            cute.recast_tensor(p_dst[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ws, m_acc = _eval_8words_fp16(
            acc_s_i32, ps0, ps1, neg0, neg1, scale_h2, quad_mask, sub, h2, interleave_quad,
            pre_vmax=pre_vmax, compute_max=compute_max, m_acc=m_acc,
        )
        if cutlass.const_expr(row_sum_h2 is not None):
            s0 = hadd2(hadd2(ws[0], ws[2]), hadd2(ws[4], ws[6]))
            s1 = hadd2(hadd2(ws[1], ws[3]), hadd2(ws[5], ws[7]))
            if cutlass.const_expr(sub == 0):
                row_sum_h2[2 * h2] = s0
                row_sum_h2[1 + 2 * h2] = s1
            else:
                row_sum_h2[2 * h2] = hadd2(row_sum_h2[2 * h2], s0)
                row_sum_h2[1 + 2 * h2] = hadd2(row_sum_h2[1 + 2 * h2], s1)
        if cutlass.const_expr(compute_max and not pre_vmax):
            t0 = vmax3_u16x2(ws[0], ws[1], ws[2])
            t1 = vmax3_u16x2(ws[3], ws[4], ws[5])
            t2 = vmax3_u16x2(ws[6], ws[7], m_acc)
            m_acc = vmax3_u16x2(t0, t1, t2)
    return m_acc


@cute.jit
def eval_p_chunk_fp16(
    acc_s_i32, p_dst, neg_m_h2, scale_h2, quad_pairs, key_chunk=32, compute_max=True,
    m_acc_init=C_THRESH, row_sum_h2=None, interleave_quad=False, pre_vmax=False,
):
    """Evaluate packed f16x2 softmax weights into ``p_dst`` with optional HADD2 row-sum and bound check."""
    quad_mask = QUAD_MASKS[quad_pairs]
    sub_chunks = key_chunk // 32
    m_acc = cutlass.Int32(m_acc_init)
    for h2 in cutlass.range_constexpr(2):
        neg0 = neg_m_h2[2 * h2]
        neg1 = neg_m_h2[1 + 2 * h2]
        for sub in cutlass.range_constexpr(sub_chunks):
            ps0 = cute.make_tensor(
                cute.recast_tensor(p_dst[None, h2, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
            )
            ps1 = cute.make_tensor(
                cute.recast_tensor(p_dst[None, h2, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
            )
            ws, m_acc = _eval_8words_fp16(
                acc_s_i32, ps0, ps1, neg0, neg1, scale_h2, quad_mask, sub, h2, interleave_quad,
                pre_vmax=pre_vmax, compute_max=compute_max, m_acc=m_acc,
            )
            if cutlass.const_expr(row_sum_h2 is not None):
                s0 = hadd2(hadd2(ws[0], ws[2]), hadd2(ws[4], ws[6]))
                s1 = hadd2(hadd2(ws[1], ws[3]), hadd2(ws[5], ws[7]))
                if cutlass.const_expr(sub == 0):
                    row_sum_h2[2 * h2] = s0
                    row_sum_h2[1 + 2 * h2] = s1
                else:
                    row_sum_h2[2 * h2] = hadd2(row_sum_h2[2 * h2], s0)
                    row_sum_h2[1 + 2 * h2] = hadd2(row_sum_h2[1 + 2 * h2], s1)
            if cutlass.const_expr(compute_max and not pre_vmax):
                t0 = vmax3_u16x2(ws[0], ws[1], ws[2])
                t1 = vmax3_u16x2(ws[3], ws[4], ws[5])
                t2 = vmax3_u16x2(ws[6], ws[7], m_acc)
                m_acc = vmax3_u16x2(t0, t1, t2)
    return m_acc


@cute.jit
def softmax_init_fp16(
    acc_s_i32, p_dst, neg_m_h2, neg_m_f32, scale_h2, scale_log2, quad_pairs, key_chunk=32, p_dst_hi=None,
    row_sum_h2=None, interleave_quad=False, shift=7.0, pre_vmax=False,
):
    """Chunk 0 softmax init: all-masked rows initialize to neg=1031.0 (safe slow trigger if later unmasked)."""
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_i32, h2, i, key_chunk), threads_in_group=4)
            mx_l2 = mx * scale_log2
            finite = mx_l2 > -cutlass.Float32.inf
            neg_raw = cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, 1031.0))
            nh2 = pack_f32_to_f16x2_splat(neg_raw)
            neg_m_h2[r] = nh2
            if cutlass.const_expr(neg_m_f32 is not None):
                neg_m_f32[r] = unpack_f16_lo(nh2)
    if cutlass.const_expr(p_dst_hi is not None):
        eval_p_sub_fp16(
            acc_s_i32, p_dst, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=False,
            row_sum_h2=row_sum_h2, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
        )
        eval_p_sub_fp16(
            acc_s_i32, p_dst_hi, neg_m_h2, scale_h2, quad_pairs, 1, compute_max=False,
            row_sum_h2=row_sum_h2, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
        )
    else:
        eval_p_chunk_fp16(
            acc_s_i32, p_dst, neg_m_h2, scale_h2, quad_pairs, key_chunk, compute_max=False,
            row_sum_h2=row_sum_h2, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
        )


@cute.jit
def softmax_slow_fp16(
    acc_s_i32, p_dst, acc_o, acc_l, neg_m_h2, neg_m_f32, scale_h2, scale_log2, quad_pairs, key_chunk=32,
    p_dst_hi=None, row_sum_h2=None, use_sum_mma=True, shift=7.0,
    pv_fp16_flush=0, pv_smem_o=False, acc_o_i32=None, acc_o_f32=None, sO_f32=None,
    acc_l_i32=None, acc_l_f32=None, local=0, wg_idx=0, pre_vmax=False,
):
    """Exact slow path when any lane exceeds bound, reading untouched raw ``acc_s_i32``."""
    quad_mask = QUAD_MASKS[quad_pairs]
    sub_chunks = key_chunk // 32
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_i32, h2, i, key_chunk), threads_in_group=4)
            mx_l2 = mx * scale_log2
            old_neg = (
                neg_m_f32[r] if cutlass.const_expr(neg_m_f32 is not None) else unpack_f16_lo(neg_m_h2[r])
            )
            finite = mx_l2 > -cutlass.Float32.inf
            cand_h2 = pack_f32_to_f16x2_splat(
                cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, old_neg))
            )
            cand_neg = unpack_f16_lo(cand_h2)
            grow = finite & (cand_neg < old_neg)
            if cute.arch.vote_any_sync(grow):
                alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2(cand_neg - old_neg, fastmath=True), 1.0))
                nh2 = cutlass.Int32(cutlass.select_(grow, cand_h2, neg_m_h2[r]))
                nf32 = cutlass.Float32(cutlass.select_(grow, cand_neg, old_neg))
                neg_m_h2[r] = nh2
                if cutlass.const_expr(neg_m_f32 is not None):
                    neg_m_f32[r] = nf32
                if cutlass.const_expr(pv_fp16_flush != 0):
                    flush_rescale_row_fp16(
                        acc_o_i32, acc_o_f32, sO_f32, acc_l_i32, acc_l_f32,
                        local, wg_idx, h2, i, alpha, pv_smem_o, r,
                    )
                else:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i):
                            acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha
                    if cutlass.const_expr(use_sum_mma):
                        acc_l[2 * i, h2, 0] = acc_l[2 * i, h2, 0] * alpha
                        acc_l[2 * i + 1, h2, 0] = acc_l[2 * i + 1, h2, 0] * alpha
                    else:
                        acc_l[r] = acc_l[r] * alpha
                s_new = cutlass.Int32(0)
                for sub in cutlass.range_constexpr(sub_chunks):
                    target_p = p_dst_hi if cutlass.const_expr(p_dst_hi is not None and sub == 1) else p_dst
                    pslot = 0 if cutlass.const_expr(p_dst_hi is not None) else 2 * sub
                    ps0 = cute.make_tensor(
                        cute.recast_tensor(target_p[None, h2, pslot], cutlass.Int32).iterator, cute.make_layout(4)
                    )
                    ps1 = cute.make_tensor(
                        cute.recast_tensor(target_p[None, h2, pslot + 1], cutlass.Int32).iterator, cute.make_layout(4)
                    )
                    v_sub = cute.make_rmem_tensor((4,), cutlass.Int32)
                    for j in cutlass.range_constexpr(4):
                        w = 2 * j + i
                        zs = hfma2(acc_s_i32[8 * sub + w, h2, 0], scale_h2, nh2)
                        val = (
                            (exp2_quad_9op_fp16x2(zs) if cutlass.const_expr(pre_vmax) else exp2_quad_fp16x2(zs))
                            if cutlass.const_expr(quad_mask[w])
                            else ex2_f16x2(zs)
                        )
                        v_sub[j] = val
                        if cutlass.const_expr(w < 4):
                            ps0[w] = val
                        else:
                            ps1[w - 4] = val
                    if cutlass.const_expr(not use_sum_mma):
                        s_sub = hadd2(hadd2(v_sub[0], v_sub[1]), hadd2(v_sub[2], v_sub[3]))
                        if cutlass.const_expr(sub == 0):
                            s_new = s_sub
                        else:
                            s_new = hadd2(s_new, s_sub)
                if cutlass.const_expr(not use_sum_mma):
                    row_sum_h2[r] = cutlass.Int32(cutlass.select_(grow, s_new, row_sum_h2[r]))


@cute.jit
def softmax_init_neg_fp16(acc_s_i32, neg_m_h2, scale_log2, key_chunk=64, shift=7.0):
    """Initialize per-row neg_m_h2 from chunk-0 scores over full ``key_chunk``."""
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_i32, h2, i, key_chunk), threads_in_group=4)
            mx_l2 = mx * scale_log2
            finite = mx_l2 > -cutlass.Float32.inf
            neg_raw = cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, 1031.0))
            neg_m_h2[r] = pack_f32_to_f16x2_splat(neg_raw)


@cute.jit
def softmax_slow_sub_fp16(
    acc_s_i32, p_dst, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, sub, shift=7.0,
    pv_fp16_flush=0, pv_smem_o=False, acc_o_i32=None, acc_o_f32=None, sO_f32=None,
    acc_l_i32=None, acc_l_f32=None, local=0, wg_idx=0, pre_vmax=False,
):
    """Exact slow path for one 32-key sub-chunk (``sub`` in {0, 1}) of ``k64``, reading raw ``acc_s_i32``."""
    quad_mask = QUAD_MASKS[quad_pairs]
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            m0 = hmax2(acc_s_i32[8 * sub + 0 + i, h2, 0], acc_s_i32[8 * sub + 2 + i, h2, 0])
            m1 = hmax2(acc_s_i32[8 * sub + 4 + i, h2, 0], acc_s_i32[8 * sub + 6 + i, h2, 0])
            m01 = hmax2(m0, m1)
            mx_sub = cute.arch.fmax(unpack_f16_lo(m01), unpack_f16_hi(m01))
            mx = cute.arch.warp_reduction_max(mx_sub, threads_in_group=4)
            mx_l2 = mx * scale_log2
            old_neg = unpack_f16_lo(neg_m_h2[r])
            finite = mx_l2 > -cutlass.Float32.inf
            cand_h2 = pack_f32_to_f16x2_splat(
                cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, old_neg))
            )
            cand_neg = unpack_f16_lo(cand_h2)
            grow = finite & (cand_neg < old_neg)
            if cute.arch.vote_any_sync(grow):
                alpha = cutlass.Float32(
                    cutlass.select_(grow, cute.math.exp2(cand_neg - old_neg, fastmath=True), 1.0)
                )
                nh2 = cutlass.Int32(cutlass.select_(grow, cand_h2, neg_m_h2[r]))
                neg_m_h2[r] = nh2
                if cutlass.const_expr(pv_fp16_flush != 0):
                    flush_rescale_row_fp16(
                        acc_o_i32, acc_o_f32, sO_f32, acc_l_i32, acc_l_f32,
                        local, wg_idx, h2, i, alpha, pv_smem_o, r,
                    )
                else:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i):
                            acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha
                    acc_l[2 * i, h2, 0] = acc_l[2 * i, h2, 0] * alpha
                    acc_l[2 * i + 1, h2, 0] = acc_l[2 * i + 1, h2, 0] * alpha
                ps0 = cute.make_tensor(
                    cute.recast_tensor(p_dst[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4)
                )
                ps1 = cute.make_tensor(
                    cute.recast_tensor(p_dst[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4)
                )
                for j in cutlass.range_constexpr(4):
                    w = 2 * j + i
                    zs = hfma2(acc_s_i32[8 * sub + w, h2, 0], scale_h2, nh2)
                    if cutlass.const_expr(quad_mask[w]):
                        val = exp2_quad_9op_fp16x2(zs) if cutlass.const_expr(pre_vmax) else exp2_quad_fp16x2(zs)
                    else:
                        val = ex2_f16x2(zs)
                    if cutlass.const_expr(w < 4):
                        ps0[w] = val
                    else:
                        ps1[w - 4] = val


@cute.jit
def load_fp16_bias_into_acc(acc_s_i32, sBt_fp16, local, c, bs, key_chunk=32):
    """Load 32-key (4x LDS.128) or 64-key (8x LDS.128) FP16 bias chunk directly into ``acc_s_i32``."""
    if cutlass.const_expr(key_chunk == 64):
        acc_b = cute.make_tensor(acc_s_i32.iterator, cute.make_layout((4, 2, 2, 2), stride=(1, 4, 8, 16)))
        for h2 in cutlass.range_constexpr(2):
            for sub in cutlass.range_constexpr(2):
                for jg in cutlass.range_constexpr(2):
                    cute.autovec_copy(sBt_fp16[(None, local), jg, h2, 2 * c + sub, bs], acc_b[None, jg, sub, h2])
    else:
        acc_b = cute.make_tensor(acc_s_i32.iterator, cute.make_layout((4, 2, 2), stride=(1, 4, 8)))
        for h2 in cutlass.range_constexpr(2):
            for jg in cutlass.range_constexpr(2):
                cute.autovec_copy(sBt_fp16[(None, local), jg, h2, c, bs], acc_b[None, jg, h2])


@cute.jit
def issue_pv_only_fp16(pv_mma, acc_o, tOrP, tOrV, v_kb_base, stage, pv_kblocks):
    """Issue P@V wgmma k-blocks without sum_mma."""
    for kb in cutlass.range_constexpr(pv_kblocks):
        cute.gemm(pv_mma, acc_o, tOrP[None, None, kb], tOrV[None, None, v_kb_base + kb, stage], acc_o)


@cute.jit
def _issue_pv(pv_mma, acc_o, tOrP, tOrV, v_kb_base, stage, pv_kblocks, sum_mma, acc_l, tLrOnes, use_sum_mma):
    """Dispatch PV k-blocks with optional sum_mma or pure PV when use_sum_mma=False."""
    if cutlass.const_expr(use_sum_mma):
        issue_pv_kblocks(pv_mma, acc_o, tOrP, tOrV, v_kb_base, stage, pv_kblocks, sum_mma, acc_l, tLrOnes, True)
    else:
        issue_pv_only_fp16(pv_mma, acc_o, tOrP, tOrV, v_kb_base, stage, pv_kblocks)


@cute.jit
def load_fp16_bias_into_half(acc_s_h_i32, sBt_fp16, local, c, h2, bs, key_chunk=32):
    """Load one 64-row half (``h2`` in {0, 1}) of a 32-, 64-, or 128-key FP16 bias chunk."""
    if cutlass.const_expr(key_chunk == 128):
        acc_b = cute.make_tensor(acc_s_h_i32.iterator, cute.make_layout((4, 2, 4), stride=(1, 4, 8)))
        for sub in cutlass.range_constexpr(4):
            for jg in cutlass.range_constexpr(2):
                cute.autovec_copy(sBt_fp16[(None, local), jg, h2, sub, bs], acc_b[None, jg, sub])
    elif cutlass.const_expr(key_chunk == 64):
        acc_b = cute.make_tensor(acc_s_h_i32.iterator, cute.make_layout((4, 2, 2), stride=(1, 4, 8)))
        for sub in cutlass.range_constexpr(2):
            for jg in cutlass.range_constexpr(2):
                cute.autovec_copy(sBt_fp16[(None, local), jg, h2, 2 * c + sub, bs], acc_b[None, jg, sub])
    else:
        acc_b = cute.make_tensor(acc_s_h_i32.iterator, cute.make_layout((4, 2), stride=(1, 4)))
        for jg in cutlass.range_constexpr(2):
            cute.autovec_copy(sBt_fp16[(None, local), jg, h2, c, bs], acc_b[None, jg])


@cute.jit
def load_fp16_bias_half_fast(acc_s_h_i32, sb_cur, c):
    """Load one 64-row half of a 64-key FP16 bias chunk via precomputed SMEM pointer + compile-time offsets."""
    offs = (0, 2048, 8192, 10240) if cutlass.const_expr(c == 0) else (16384, 18432, 24576, 26624)
    for idx in cutlass.range_constexpr(4):
        w0, w1, w2, w3 = lds_v4_b32(sb_cur, offs[idx])
        acc_s_h_i32[4 * idx + 0, 0, 0] = w0
        acc_s_h_i32[4 * idx + 1, 0, 0] = w1
        acc_s_h_i32[4 * idx + 2, 0, 0] = w2
        acc_s_h_i32[4 * idx + 3, 0, 0] = w3


@cute.jit
def scale_and_vmax_half_64(acc_s_h_i32, zs, neg_m_h2, scale_h2, thresh):
    """Scale 64-key half scores into ``zs[0..15]`` and compute pre-exp2 max via VHMNMX."""
    neg0 = neg_m_h2[0]
    neg1 = neg_m_h2[1]
    m_acc = cutlass.Int32(thresh)
    for sub in cutlass.range_constexpr(2):
        for w in cutlass.range_constexpr(8):
            neg_k = neg0 if cutlass.const_expr((w % 2) == 0) else neg1
            zs[8 * sub + w] = hfma2(acc_s_h_i32[8 * sub + w, 0, 0], scale_h2, neg_k)
        t0 = vhmax3_f16x2(zs[8 * sub + 0], zs[8 * sub + 1], zs[8 * sub + 2])
        t1 = vhmax3_f16x2(zs[8 * sub + 3], zs[8 * sub + 4], zs[8 * sub + 5])
        t2 = vhmax3_f16x2(zs[8 * sub + 6], zs[8 * sub + 7], m_acc)
        m_acc = vhmax3_f16x2(t0, t1, t2)
    return m_acc


@cute.jit
def exp2_from_zs_half_64(zs, p_h_dst, quad_pairs, quad_iadd3=False):
    """Evaluate 16 packed f16x2 weights from ``zs[0..15]`` into ``p_h_dst`` (already pre-checked)."""
    quad_mask = QUAD_MASKS[quad_pairs]
    for sub in cutlass.range_constexpr(2):
        ps0 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ps1 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
        )
        for w in cutlass.range_constexpr(8):
            z = zs[8 * sub + w]
            if cutlass.const_expr(quad_mask[w]):
                val = exp2_quad_iadd3_fp16x2(z) if cutlass.const_expr(quad_iadd3) else exp2_quad_9op_fp16x2(z)
            else:
                val = ex2_f16x2(z)
            if cutlass.const_expr(w < 4):
                ps0[w] = val
            else:
                ps1[w - 4] = val


@cute.jit
def scale_and_vmax_into_p_half_64(
    acc_s_h_i32, p_h_dst, neg_m_h2, scale_h2, thresh=C_P15, compute_max=True, interleave_vmax=False,
    spec_mufu=False, spec_mufu_lr=False, split_mufu=False, split_mufu_v4=False, sched_barrier=False,
):
    """Scale 64-key half scores directly into ``p_h_dst`` (zero extra regs) and optionally compute VHMNMX max."""
    neg0 = neg_m_h2[0]
    neg1 = neg_m_h2[1]
    m_acc = cutlass.Int32(thresh)
    for sub in cutlass.range_constexpr(2):
        ps0 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ps1 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
        )
        if cutlass.const_expr(spec_mufu_lr and split_mufu and split_mufu_v4):
            z0 = hfma2(acc_s_h_i32[8 * sub + 0, 0, 0], scale_h2, neg0)
            ps0[0] = z0
            z1 = hfma2(acc_s_h_i32[8 * sub + 1, 0, 0], scale_h2, neg1)
            z2 = hfma2(acc_s_h_i32[8 * sub + 2, 0, 0], scale_h2, neg0)
            if cutlass.const_expr(compute_max):
                t0 = vhmax3_f16x2(z0, z1, z2)
            e1_lo = ex2_f16_lo_i32(z1, sched_barrier=sched_barrier)
            z3 = hfma2(acc_s_h_i32[8 * sub + 3, 0, 0], scale_h2, neg1)
            ps0[3] = z3
            z4 = hfma2(acc_s_h_i32[8 * sub + 4, 0, 0], scale_h2, neg0)
            ps1[0] = z4
            e1_hi = ex2_f16_hi_i32(z1, sched_barrier=sched_barrier)
            z5 = hfma2(acc_s_h_i32[8 * sub + 5, 0, 0], scale_h2, neg1)
            ps1[1] = z5
            if cutlass.const_expr(compute_max):
                t1 = vhmax3_f16x2(z3, z4, z5)
                t01 = vhmax3_f16x2(t0, t1, m_acc)
            ps0[1] = pack_f16_lo_lo_i32(e1_lo, e1_hi)
            e2_lo = ex2_f16_lo_i32(z2, sched_barrier=sched_barrier)
            z6 = hfma2(acc_s_h_i32[8 * sub + 6, 0, 0], scale_h2, neg0)
            ps1[2] = z6
            z7 = hfma2(acc_s_h_i32[8 * sub + 7, 0, 0], scale_h2, neg1)
            ps1[3] = z7
            if cutlass.const_expr(compute_max):
                m_acc = vhmax3_f16x2(z6, z7, t01)
            e2_hi = ex2_f16_hi_i32(z2, sched_barrier=sched_barrier)
            ps0[2] = pack_f16_lo_lo_i32(e2_lo, e2_hi)
        elif cutlass.const_expr(spec_mufu_lr and split_mufu):
            z0 = hfma2(acc_s_h_i32[8 * sub + 0, 0, 0], scale_h2, neg0)
            ps0[0] = z0
            z1 = hfma2(acc_s_h_i32[8 * sub + 1, 0, 0], scale_h2, neg1)
            z3 = hfma2(acc_s_h_i32[8 * sub + 3, 0, 0], scale_h2, neg1)
            ps0[3] = z3
            if cutlass.const_expr(compute_max):
                t0 = vhmax3_f16x2(z0, z1, z3)
            e1_lo = ex2_f16_lo_i32(z1, sched_barrier=sched_barrier)
            z4 = hfma2(acc_s_h_i32[8 * sub + 4, 0, 0], scale_h2, neg0)
            ps1[0] = z4
            z5 = hfma2(acc_s_h_i32[8 * sub + 5, 0, 0], scale_h2, neg1)
            ps1[1] = z5
            e1_hi = ex2_f16_hi_i32(z1, sched_barrier=sched_barrier)
            z2 = hfma2(acc_s_h_i32[8 * sub + 2, 0, 0], scale_h2, neg0)
            if cutlass.const_expr(compute_max):
                t1 = vhmax3_f16x2(z4, z5, z2)
                t01 = vhmax3_f16x2(t0, t1, m_acc)
            ps0[1] = pack_f16_lo_lo_i32(e1_lo, e1_hi)
            e2_lo = ex2_f16_lo_i32(z2, sched_barrier=sched_barrier)
            z6 = hfma2(acc_s_h_i32[8 * sub + 6, 0, 0], scale_h2, neg0)
            ps1[2] = z6
            z7 = hfma2(acc_s_h_i32[8 * sub + 7, 0, 0], scale_h2, neg1)
            ps1[3] = z7
            e2_hi = ex2_f16_hi_i32(z2, sched_barrier=sched_barrier)
            if cutlass.const_expr(compute_max):
                m_acc = vhmax3_f16x2(z6, z7, t01)
            ps0[2] = pack_f16_lo_lo_i32(e2_lo, e2_hi)
        elif cutlass.const_expr(spec_mufu_lr):
            z0 = hfma2(acc_s_h_i32[8 * sub + 0, 0, 0], scale_h2, neg0)
            ps0[0] = z0
            z1 = hfma2(acc_s_h_i32[8 * sub + 1, 0, 0], scale_h2, neg1)
            z3 = hfma2(acc_s_h_i32[8 * sub + 3, 0, 0], scale_h2, neg1)
            ps0[3] = z3
            if cutlass.const_expr(compute_max):
                t0 = vhmax3_f16x2(z0, z1, z3)
            ps0[1] = ex2_f16x2(z1)
            z4 = hfma2(acc_s_h_i32[8 * sub + 4, 0, 0], scale_h2, neg0)
            ps1[0] = z4
            z5 = hfma2(acc_s_h_i32[8 * sub + 5, 0, 0], scale_h2, neg1)
            ps1[1] = z5
            z2 = hfma2(acc_s_h_i32[8 * sub + 2, 0, 0], scale_h2, neg0)
            if cutlass.const_expr(compute_max):
                t1 = vhmax3_f16x2(z4, z5, z2)
                t01 = vhmax3_f16x2(t0, t1, m_acc)
            ps0[2] = ex2_f16x2(z2)
            z6 = hfma2(acc_s_h_i32[8 * sub + 6, 0, 0], scale_h2, neg0)
            ps1[2] = z6
            z7 = hfma2(acc_s_h_i32[8 * sub + 7, 0, 0], scale_h2, neg1)
            ps1[3] = z7
            if cutlass.const_expr(compute_max):
                m_acc = vhmax3_f16x2(z6, z7, t01)
        elif cutlass.const_expr(spec_mufu):
            z0 = hfma2(acc_s_h_i32[8 * sub + 0, 0, 0], scale_h2, neg0)
            ps0[0] = z0
            z1 = hfma2(acc_s_h_i32[8 * sub + 1, 0, 0], scale_h2, neg1)
            z2 = hfma2(acc_s_h_i32[8 * sub + 2, 0, 0], scale_h2, neg0)
            if cutlass.const_expr(compute_max):
                t0 = vhmax3_f16x2(z0, z1, z2)
            ps0[1] = ex2_f16x2(z1)
            ps0[2] = ex2_f16x2(z2)
            z3 = hfma2(acc_s_h_i32[8 * sub + 3, 0, 0], scale_h2, neg1)
            ps0[3] = z3
            z4 = hfma2(acc_s_h_i32[8 * sub + 4, 0, 0], scale_h2, neg0)
            ps1[0] = z4
            z5 = hfma2(acc_s_h_i32[8 * sub + 5, 0, 0], scale_h2, neg1)
            ps1[1] = z5
            if cutlass.const_expr(compute_max):
                t1 = vhmax3_f16x2(z3, z4, z5)
                t01 = vhmax3_f16x2(t0, t1, m_acc)
            z6 = hfma2(acc_s_h_i32[8 * sub + 6, 0, 0], scale_h2, neg0)
            ps1[2] = z6
            z7 = hfma2(acc_s_h_i32[8 * sub + 7, 0, 0], scale_h2, neg1)
            ps1[3] = z7
            if cutlass.const_expr(compute_max):
                m_acc = vhmax3_f16x2(z6, z7, t01)
        elif cutlass.const_expr(interleave_vmax):
            z0 = hfma2(acc_s_h_i32[8 * sub + 0, 0, 0], scale_h2, neg0)
            ps0[0] = z0
            z1 = hfma2(acc_s_h_i32[8 * sub + 1, 0, 0], scale_h2, neg1)
            ps0[1] = z1
            z2 = hfma2(acc_s_h_i32[8 * sub + 2, 0, 0], scale_h2, neg0)
            ps0[2] = z2
            if cutlass.const_expr(compute_max):
                t0 = vhmax3_f16x2(z0, z1, z2)
            z3 = hfma2(acc_s_h_i32[8 * sub + 3, 0, 0], scale_h2, neg1)
            ps0[3] = z3
            z4 = hfma2(acc_s_h_i32[8 * sub + 4, 0, 0], scale_h2, neg0)
            ps1[0] = z4
            z5 = hfma2(acc_s_h_i32[8 * sub + 5, 0, 0], scale_h2, neg1)
            ps1[1] = z5
            if cutlass.const_expr(compute_max):
                t1 = vhmax3_f16x2(z3, z4, z5)
                t01 = vhmax3_f16x2(t0, t1, m_acc)
            z6 = hfma2(acc_s_h_i32[8 * sub + 6, 0, 0], scale_h2, neg0)
            ps1[2] = z6
            z7 = hfma2(acc_s_h_i32[8 * sub + 7, 0, 0], scale_h2, neg1)
            ps1[3] = z7
            if cutlass.const_expr(compute_max):
                m_acc = vhmax3_f16x2(z6, z7, t01)
        else:
            for w in cutlass.range_constexpr(8):
                neg_k = neg0 if cutlass.const_expr((w % 2) == 0) else neg1
                z_w = hfma2(acc_s_h_i32[8 * sub + w, 0, 0], scale_h2, neg_k)
                if cutlass.const_expr(w < 4):
                    ps0[w] = z_w
                else:
                    ps1[w - 4] = z_w
            if cutlass.const_expr(compute_max):
                t0 = vhmax3_f16x2(ps0[0], ps0[1], ps0[2])
                t1 = vhmax3_f16x2(ps0[3], ps1[0], ps1[1])
                t2 = vhmax3_f16x2(ps1[2], ps1[3], m_acc)
                m_acc = vhmax3_f16x2(t0, t1, t2)
    return m_acc


@cute.jit
def softmax_slow_rescale_zs_half_64(
    acc_s_h_i32, p_h_dst, acc_o_h, acc_l_h, neg_m_h2, scale_h2, scale_log2, shift=7.0, spec_mufu=False,
    sum_f16=False, acc_l_f32=None,
):
    """Exact slow-path rescale for one 64-key half: rescales O/L and stores ONLY updated ``z`` in ``p_h_dst``."""
    for i in cutlass.range_constexpr(2):
        mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_h_i32, 0, i, 64), threads_in_group=4)
        mx_l2 = mx * scale_log2
        old_neg = unpack_f16_lo(neg_m_h2[i])
        finite = mx_l2 > -cutlass.Float32.inf
        cand_h2 = pack_f32_to_f16x2_splat(
            cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, old_neg))
        )
        cand_neg = unpack_f16_lo(cand_h2)
        grow = finite & (cand_neg < old_neg)
        if cute.arch.vote_any_sync(grow):
            alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2(cand_neg - old_neg, fastmath=True), 1.0))
            nh2 = cutlass.Int32(cutlass.select_(grow, cand_h2, neg_m_h2[i]))
            neg_m_h2[i] = nh2
            for v in cutlass.range_constexpr(16):
                if cutlass.const_expr((v // 2) % 2 == i):
                    acc_o_h[v, 0, 0] = acc_o_h[v, 0, 0] * alpha
            if cutlass.const_expr(sum_f16):
                acc_l_f32[i] = acc_l_f32[i] * alpha
            else:
                acc_l_h[2 * i, 0, 0] = acc_l_h[2 * i, 0, 0] * alpha
                acc_l_h[2 * i + 1, 0, 0] = acc_l_h[2 * i + 1, 0, 0] * alpha
            for sub in cutlass.range_constexpr(2):
                ps0 = cute.make_tensor(
                    cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
                )
                ps1 = cute.make_tensor(
                    cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
                )
                for j in cutlass.range_constexpr(4):
                    w = 2 * j + i
                    z_w = hfma2(acc_s_h_i32[8 * sub + w, 0, 0], scale_h2, nh2)
                    if cutlass.const_expr(spec_mufu and w in (1, 2)):
                        ps0[w] = ex2_f16x2(z_w)
                    elif cutlass.const_expr(w < 4):
                        ps0[w] = z_w
                    else:
                        ps1[w - 4] = z_w


@cute.jit
def exp2_inplace_sub_half_64(
    p_h_dst, quad_pairs, sub, interleave_quad=False, quad_iadd3=False, quad_iadd3_imm=False, c_c2=C_C2,
):
    """In-place 32-key sub-chunk ``exp2`` directly transforming ``z`` stored inside ``p_h_dst`` into ``P``."""
    quad_mask = QUAD_MASKS[quad_pairs]
    ps0 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
    )
    ps1 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
    )
    if cutlass.const_expr(interleave_quad):
        zs = cute.make_rmem_tensor((8,), cutlass.Int32)
        ws = cute.make_rmem_tensor((8,), cutlass.Int32)
        for w in cutlass.range_constexpr(4):
            zs[w] = ps0[w]
            zs[w + 4] = ps1[w]
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(not quad_mask[w]):
                ws[w] = ex2_f16x2(zs[w])
        zc = cute.make_rmem_tensor((8,), cutlass.Int32)
        t_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        f_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        p_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                zc[w] = hmax2(zs[w], C_M15)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                t_exp[w] = hadd2(zc[w], C_1039)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                fl = hadd2(t_exp[w], C_M1039)
                f_exp[w] = hsub2(zc[w], fl)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                p_exp[w] = hfma2(C_C2, f_exp[w], C_C1)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                p_exp[w] = hfma2(p_exp[w], f_exp[w], C_ONE)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                ws[w] = hmul2(p_exp[w], shf_l10_emask(t_exp[w]))
        for w in cutlass.range_constexpr(4):
            ps0[w] = ws[w]
            ps1[w] = ws[w + 4]
    else:
        for w in cutlass.range_constexpr(8):
            z_w = ps0[w] if cutlass.const_expr(w < 4) else ps1[w - 4]
            if cutlass.const_expr(quad_mask[w]):
                if cutlass.const_expr(quad_iadd3_imm):
                    val = exp2_quad_iadd3_imm_fp16x2(z_w, c_c2=c_c2)
                elif cutlass.const_expr(quad_iadd3):
                    val = exp2_quad_iadd3_fp16x2(z_w)
                else:
                    val = exp2_quad_9op_fp16x2(z_w)
            else:
                val = ex2_f16x2(z_w)
            if cutlass.const_expr(w < 4):
                ps0[w] = val
            else:
                ps1[w - 4] = val


@cute.jit
def exp2_inplace_sub_spec_mufu_half_64(p_h_dst, sub):
    """Specialized ``QUAD_MASKS[3]`` in-place 32-key exp2 with 3-way interleaved quad + spaced MUFU (w=1,2 pre-evaluated)."""
    ps0 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
    )
    ps1 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
    )
    z0 = hmax2(ps0[0], C_M15)
    z3 = hmax2(ps0[3], C_M15)
    z6 = hmax2(ps1[2], C_M15)
    ps1[0] = ex2_f16x2(ps1[0])
    t0 = hadd2(z0, C_1039)
    t3 = hadd2(z3, C_1039)
    t6 = hadd2(z6, C_1039)
    ps1[1] = ex2_f16x2(ps1[1])
    fl0 = hadd2(t0, C_M1039)
    fl3 = hadd2(t3, C_M1039)
    fl6 = hadd2(t6, C_M1039)
    ps1[3] = ex2_f16x2(ps1[3])
    f0 = hsub2(z0, fl0)
    f3 = hsub2(z3, fl3)
    f6 = hsub2(z6, fl6)
    s0 = shf_l10_emask(t0)
    s3 = shf_l10_emask(t3)
    s6 = shf_l10_emask(t6)
    p0 = hfma2(C_C2, f0, C_C1)
    p3 = hfma2(C_C2, f3, C_C1)
    p6 = hfma2(C_C2, f6, C_C1)
    p0 = hfma2(p0, f0, C_ONE)
    p3 = hfma2(p3, f3, C_ONE)
    p6 = hfma2(p6, f6, C_ONE)
    ps0[0] = hmul2(p0, s0)
    ps0[3] = hmul2(p3, s3)
    ps1[2] = hmul2(p6, s6)


@cute.jit
def exp2_inplace_sub_smu2_half_64(p_h_dst, sub):
    """Low-register ``QUAD_MASKS[3]`` in-place 32-key exp2 (w=1,2 pre-evaluated; w=4,5,7 spaced 1-per-quad)."""
    ps0 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
    )
    ps1 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
    )
    ps1[0] = ex2_f16x2(ps1[0])
    ps0[0] = exp2_quad_9op_fp16x2(ps0[0])
    ps1[1] = ex2_f16x2(ps1[1])
    ps0[3] = exp2_quad_9op_fp16x2(ps0[3])
    ps1[3] = ex2_f16x2(ps1[3])
    ps1[2] = exp2_quad_9op_fp16x2(ps1[2])


@cute.jit
def exp2_inplace_sub_smu3_half_64(
    p_h_dst, sub, quad_pairs=3,
    do_fence_rel=False, mb_b_rel=0, lane=0, b_empty_base=0,
    do_late_tw=False, mb_b_tw=0, b_ph_tw=0, b_full_base=0,
    early_eb=False, use_elect=False, sched_barrier=False,
    rel_b_pair=False, split_mufu_v4=False,
):
    """Split-lane fused MUFU+quad 32-key exp2 for ``quad_pairs in (3, 4)`` with optional split release / late try_wait."""
    ps0 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
    )
    ps1 = cute.make_tensor(
        cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
    )
    done_b = cutlass.Int32(0)
    if cutlass.const_expr(quad_pairs == 3):
        if cutlass.const_expr(split_mufu_v4 and not do_fence_rel):
            ps1[0], ps0[0], ps1[1], ps0[3] = ex2_2pair_quad_fused_fp16x2(
                ps1[0], ps0[0], ps1[1], ps0[3],
            )
            if cutlass.const_expr(do_late_tw):
                done_b = mbar_try_wait_u32(mb_b_tw, b_ph_tw, byte_off=8 * b_full_base)
            ps1[3], ps1[2] = ex2_and_quad_fused_fp16x2(
                ps1[3], ps1[2], early_eb=early_eb, sched_barrier=sched_barrier,
            )
        else:
            ps1[0], ps0[0] = ex2_and_quad_fused_fp16x2(
                ps1[0], ps0[0], early_eb=early_eb, sched_barrier=sched_barrier,
            )
            if cutlass.const_expr(do_fence_rel):
                cute.arch.fence_view_async_shared()
            ps1[1], ps0[3] = ex2_and_quad_fused_fp16x2(
                ps1[1], ps0[3], early_eb=early_eb, sched_barrier=sched_barrier,
            )
            if cutlass.const_expr(do_fence_rel):
                if cutlass.const_expr(rel_b_pair):
                    cute.arch.sync_warp()
                    if lane == 0:
                        mbar_arrive_u32(mb_b_rel, byte_off=8 * b_empty_base)
                        mbar_arrive_u32(mb_b_rel, byte_off=8 * (b_empty_base + 1))
                elif cutlass.const_expr(use_elect):
                    warp_release_elect_u32(mb_b_rel, byte_off=8 * b_empty_base)
                else:
                    warp_release_u32(mb_b_rel, lane, byte_off=8 * b_empty_base)
            if cutlass.const_expr(do_late_tw):
                done_b = mbar_try_wait_u32(mb_b_tw, b_ph_tw, byte_off=8 * b_full_base)
            ps1[3], ps1[2] = ex2_and_quad_fused_fp16x2(
                ps1[3], ps1[2], early_eb=early_eb, sched_barrier=sched_barrier,
            )
    elif cutlass.const_expr(quad_pairs == 4):
        ps1[1], ps0[0] = ex2_and_quad_fused_fp16x2(
            ps1[1], ps0[0], early_eb=early_eb, sched_barrier=sched_barrier,
        )
        if cutlass.const_expr(do_fence_rel):
            cute.arch.fence_view_async_shared()
        ps0[3] = exp2_quad_9op_fp16x2(ps0[3])
        if cutlass.const_expr(do_fence_rel):
            if cutlass.const_expr(use_elect):
                warp_release_elect_u32(mb_b_rel, byte_off=8 * b_empty_base)
            else:
                warp_release_u32(mb_b_rel, lane, byte_off=8 * b_empty_base)
        ps1[2], ps1[0] = ex2_and_quad_fused_fp16x2(
            ps1[2], ps1[0], early_eb=early_eb, sched_barrier=sched_barrier,
        )
        if cutlass.const_expr(do_late_tw):
            done_b = mbar_try_wait_u32(mb_b_tw, b_ph_tw, byte_off=8 * b_full_base)
        ps1[3] = exp2_quad_9op_fp16x2(ps1[3])
    else:
        raise ValueError(f"exp2_inplace_sub_smu3_half_64 requires quad_pairs in (3, 4), got {quad_pairs}")
    return done_b


@cute.jit
def exp2_inplace_half_64(
    p_h_dst, quad_pairs, interleave_quad=False, quad_iadd3=False, quad_iadd3_imm=False, c_c2=C_C2,
):
    """In-place 64-key half ``exp2`` directly transforming ``z`` stored inside ``p_h_dst`` into ``P``."""
    for sub in cutlass.range_constexpr(2):
        exp2_inplace_sub_half_64(
            p_h_dst,
            quad_pairs,
            sub,
            interleave_quad=interleave_quad,
            quad_iadd3=quad_iadd3,
            quad_iadd3_imm=quad_iadd3_imm,
            c_c2=c_c2,
        )


@cute.jit
def eval_p_half_fp16(
    acc_s_h_i32, p_h_dst, neg_m_h2, scale_h2, quad_pairs, h2, key_chunk=32,
    compute_max=True, m_acc_init=C_THRESH, interleave_quad=False, pre_vmax=False, quad_iadd3=False,
):
    """Evaluate packed f16x2 softmax weights for one 64-row half ``h2`` into ``p_h_dst``."""
    quad_mask = QUAD_MASKS[quad_pairs]
    sub_chunks = key_chunk // 32
    m_acc = cutlass.Int32(m_acc_init)
    neg0 = neg_m_h2[2 * h2]
    neg1 = neg_m_h2[1 + 2 * h2]
    for sub in cutlass.range_constexpr(sub_chunks):
        ps0 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ps1 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ws, m_acc = _eval_8words_fp16(
            acc_s_h_i32, ps0, ps1, neg0, neg1, scale_h2, quad_mask, sub, 0, interleave_quad,
            pre_vmax=pre_vmax, compute_max=compute_max, m_acc=m_acc, quad_iadd3=quad_iadd3,
        )
        if cutlass.const_expr(compute_max and not pre_vmax):
            t0 = vmax3_u16x2(ws[0], ws[1], ws[2])
            t1 = vmax3_u16x2(ws[3], ws[4], ws[5])
            t2 = vmax3_u16x2(ws[6], ws[7], m_acc)
            m_acc = vmax3_u16x2(t0, t1, t2)
    return m_acc


@cute.jit
def softmax_init_half_fp16(
    acc_s_h_i32, p_h_dst, neg_m_h2, neg_m_f32, scale_h2, scale_log2, quad_pairs, h2,
    key_chunk=32, interleave_quad=False, shift=7.0, pre_vmax=False, quad_iadd3=False,
):
    """Chunk-0 softmax init for one 64-row half ``h2``."""
    for i in cutlass.range_constexpr(2):
        r = i + 2 * h2
        mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_h_i32, 0, i, key_chunk), threads_in_group=4)
        mx_l2 = mx * scale_log2
        finite = mx_l2 > -cutlass.Float32.inf
        neg_raw = cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, 1031.0))
        nh2 = pack_f32_to_f16x2_splat(neg_raw)
        neg_m_h2[r] = nh2
        if cutlass.const_expr(neg_m_f32 is not None):
            neg_m_f32[r] = unpack_f16_lo(nh2)
    eval_p_half_fp16(
        acc_s_h_i32, p_h_dst, neg_m_h2, scale_h2, quad_pairs, h2, key_chunk,
        compute_max=False, interleave_quad=interleave_quad, pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
    )


@cute.jit
def softmax_slow_half_fp16(
    acc_s_h_i32, p_h_dst, acc_o_h, acc_l_h, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
    quad_pairs, h2, key_chunk=32, shift=7.0, pv_fp16_flush=0, pv_smem_o=False,
    acc_o_i32=None, acc_o_f32=None, sO_f32=None, acc_l_i32=None, acc_l_f32=None, local=0, wg_idx=0,
    pre_vmax=False, quad_iadd3=False,
):
    """Exact slow path for one 64-row half ``h2``, reading untouched raw ``acc_s_h_i32``."""
    quad_mask = QUAD_MASKS[quad_pairs]
    sub_chunks = key_chunk // 32
    for i in cutlass.range_constexpr(2):
        r = i + 2 * h2
        mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_h_i32, 0, i, key_chunk), threads_in_group=4)
        mx_l2 = mx * scale_log2
        old_neg = neg_m_f32[r] if cutlass.const_expr(neg_m_f32 is not None) else unpack_f16_lo(neg_m_h2[r])
        finite = mx_l2 > -cutlass.Float32.inf
        cand_h2 = pack_f32_to_f16x2_splat(
            cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, old_neg))
        )
        cand_neg = unpack_f16_lo(cand_h2)
        grow = finite & (cand_neg < old_neg)
        if cute.arch.vote_any_sync(grow):
            alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2(cand_neg - old_neg, fastmath=True), 1.0))
            nh2 = cutlass.Int32(cutlass.select_(grow, cand_h2, neg_m_h2[r]))
            nf32 = cutlass.Float32(cutlass.select_(grow, cand_neg, old_neg))
            neg_m_h2[r] = nh2
            if cutlass.const_expr(neg_m_f32 is not None):
                neg_m_f32[r] = nf32
            if cutlass.const_expr(pv_fp16_flush != 0):
                flush_rescale_row_fp16(
                    acc_o_i32, acc_o_f32, sO_f32, acc_l_i32, acc_l_f32,
                    local, wg_idx, 0, i, alpha, pv_smem_o, i,
                )
            else:
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        acc_o_h[v, 0, 0] = acc_o_h[v, 0, 0] * alpha
                acc_l_h[2 * i, 0, 0] = acc_l_h[2 * i, 0, 0] * alpha
                acc_l_h[2 * i + 1, 0, 0] = acc_l_h[2 * i + 1, 0, 0] * alpha
            for sub in cutlass.range_constexpr(sub_chunks):
                ps0 = cute.make_tensor(
                    cute.recast_tensor(p_h_dst[None, 0, 2 * sub], cutlass.Int32).iterator, cute.make_layout(4)
                )
                ps1 = cute.make_tensor(
                    cute.recast_tensor(p_h_dst[None, 0, 2 * sub + 1], cutlass.Int32).iterator, cute.make_layout(4)
                )
                for j in cutlass.range_constexpr(4):
                    w = 2 * j + i
                    zs = hfma2(acc_s_h_i32[8 * sub + w, 0, 0], scale_h2, nh2)
                    if cutlass.const_expr(quad_mask[w]):
                        if cutlass.const_expr(pre_vmax):
                            val = exp2_quad_iadd3_fp16x2(zs) if cutlass.const_expr(quad_iadd3) else exp2_quad_9op_fp16x2(zs)
                        else:
                            val = exp2_quad_fp16x2(zs)
                    else:
                        val = ex2_f16x2(zs)
                    if cutlass.const_expr(w < 4):
                        ps0[w] = val
                    else:
                        ps1[w - 4] = val


@cute.jit
def eval_p_half_sub_fp16(
    acc_s_h_i32, p_h_dst, neg_m_h2, scale_h2, quad_pairs, sub_half,
    compute_max=True, m_acc_init=C_THRESH, interleave_quad=False, pre_vmax=False, quad_iadd3=False,
):
    """Evaluate 64 keys (``sub_half`` in {0, 1}) from a 128-key ``acc_s_h_i32`` into 64-key ``p_h_dst``."""
    quad_mask = QUAD_MASKS[quad_pairs]
    m_acc = cutlass.Int32(m_acc_init)
    neg0 = neg_m_h2[0]
    neg1 = neg_m_h2[1]
    for s_loc in cutlass.range_constexpr(2):
        sub = 2 * sub_half + s_loc
        ps0 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * s_loc], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ps1 = cute.make_tensor(
            cute.recast_tensor(p_h_dst[None, 0, 2 * s_loc + 1], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ws, m_acc = _eval_8words_fp16(
            acc_s_h_i32, ps0, ps1, neg0, neg1, scale_h2, quad_mask, sub, 0, interleave_quad,
            pre_vmax=pre_vmax, compute_max=compute_max, m_acc=m_acc, quad_iadd3=quad_iadd3,
        )
        if cutlass.const_expr(compute_max and not pre_vmax):
            t0 = vmax3_u16x2(ws[0], ws[1], ws[2])
            t1 = vmax3_u16x2(ws[3], ws[4], ws[5])
            t2 = vmax3_u16x2(ws[6], ws[7], m_acc)
            m_acc = vmax3_u16x2(t0, t1, t2)
    return m_acc


@cute.jit
def softmax_init_neg_half_fp16(acc_s_h_i32, neg_m_h2, scale_log2, key_chunk=128, shift=7.0):
    """Initialize 64-row neg_m_h2 from chunk-0 scores over full ``key_chunk``."""
    for i in cutlass.range_constexpr(2):
        mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_h_i32, 0, i, key_chunk), threads_in_group=4)
        mx_l2 = mx * scale_log2
        finite = mx_l2 > -cutlass.Float32.inf
        neg_raw = cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, 1031.0))
        neg_m_h2[i] = pack_f32_to_f16x2_splat(neg_raw)


@cute.jit
def softmax_slow_half_sub_fp16(
    acc_s_h_i32, p_h_dst, acc_o_h, acc_l_h, neg_m_h2, scale_h2, scale_log2,
    quad_pairs, sub_half, shift=7.0, pre_vmax=False, quad_iadd3=False,
):
    """Exact slow path for one 64-key half (``sub_half`` in {0, 1}) of a 128-key step in ``split_q``."""
    quad_mask = QUAD_MASKS[quad_pairs]
    for i in cutlass.range_constexpr(2):
        mx = cute.arch.warp_reduction_max(tree_max_row_fp16(acc_s_h_i32, 0, i, 128), threads_in_group=4)
        mx_l2 = mx * scale_log2
        old_neg = unpack_f16_lo(neg_m_h2[i])
        finite = mx_l2 > -cutlass.Float32.inf
        cand_h2 = pack_f32_to_f16x2_splat(
            cutlass.Float32(cutlass.select_(finite, cutlass.Float32(shift) - mx_l2, old_neg))
        )
        cand_neg = unpack_f16_lo(cand_h2)
        grow = finite & (cand_neg < old_neg)
        if cute.arch.vote_any_sync(grow):
            alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2(cand_neg - old_neg, fastmath=True), 1.0))
            nh2 = cutlass.Int32(cutlass.select_(grow, cand_h2, neg_m_h2[i]))
            neg_m_h2[i] = nh2
            for v in cutlass.range_constexpr(16):
                if cutlass.const_expr((v // 2) % 2 == i):
                    acc_o_h[v, 0, 0] = acc_o_h[v, 0, 0] * alpha
            acc_l_h[2 * i, 0, 0] = acc_l_h[2 * i, 0, 0] * alpha
            acc_l_h[2 * i + 1, 0, 0] = acc_l_h[2 * i + 1, 0, 0] * alpha
            for s_loc in cutlass.range_constexpr(2):
                sub = 2 * sub_half + s_loc
                ps0 = cute.make_tensor(
                    cute.recast_tensor(p_h_dst[None, 0, 2 * s_loc], cutlass.Int32).iterator, cute.make_layout(4)
                )
                ps1 = cute.make_tensor(
                    cute.recast_tensor(p_h_dst[None, 0, 2 * s_loc + 1], cutlass.Int32).iterator, cute.make_layout(4)
                )
                for j in cutlass.range_constexpr(4):
                    w = 2 * j + i
                    zs = hfma2(acc_s_h_i32[8 * sub + w, 0, 0], scale_h2, nh2)
                    if cutlass.const_expr(quad_mask[w]):
                        if cutlass.const_expr(pre_vmax):
                            val = exp2_quad_iadd3_fp16x2(zs) if cutlass.const_expr(quad_iadd3) else exp2_quad_9op_fp16x2(zs)
                        else:
                            val = exp2_quad_fp16x2(zs)
                    else:
                        val = ex2_f16x2(zs)
                    if cutlass.const_expr(w < 4):
                        ps0[w] = val
                    else:
                        ps1[w - 4] = val


@cute.jit
def issue_qk_half(qk_mma, acc_s_h, q_src, tSrK, c, st, h2, q_row, q_smem):
    """Issue 2 k-blocks of 64-row Q@K^T into ``acc_s_h`` and commit group unconditionally."""
    for kb in cutlass.range_constexpr(2):
        if cutlass.const_expr(q_smem):
            cute.gemm(qk_mma, acc_s_h, q_src[None, None, kb, h2, q_row], tSrK[None, None, kb, c, st], acc_s_h)
        else:
            cute.gemm(qk_mma, acc_s_h, q_src[None, None, kb], tSrK[None, None, kb, c, st], acc_s_h)
    warpgroup.commit_group()


@cute.jit
def issue_pv_half(pv_mma, acc_o_h, tOrP_h, tOrV, v_kb_base, stage, pv_kblocks, sum_mma, acc_l_h, tLrOnes):
    """Issue 64-row P@V + sum_mma k-blocks into ``acc_o_h``/``acc_l_h`` and commit group."""
    issue_pv_kblocks(pv_mma, acc_o_h, tOrP_h, tOrV, v_kb_base, stage, pv_kblocks, sum_mma, acc_l_h, tLrOnes, True)
    warpgroup.commit_group()


@cute.jit
def issue_qk_half_fast(acc_s_h_i32, q_src, desc_k0, key_chunk, h2=0, commit=True):
    """Issue 2 k-blocks of 64-row Q@K^T via hoisted 64-bit K descriptor and inline-PTX WGMMA."""
    q0 = cute.make_tensor(cute.recast_tensor(q_src[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4))
    q1 = cute.make_tensor(cute.recast_tensor(q_src[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4))
    if cutlass.const_expr(key_chunk == 32):
        (
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
        ) = wgmma_qk_64x32_f16_ops(
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
            q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3], desc_k0, commit=commit,
        )
    elif cutlass.const_expr(key_chunk == 64):
        (
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
            acc_s_h_i32[8, h2, 0], acc_s_h_i32[9, h2, 0], acc_s_h_i32[10, h2, 0], acc_s_h_i32[11, h2, 0],
            acc_s_h_i32[12, h2, 0], acc_s_h_i32[13, h2, 0], acc_s_h_i32[14, h2, 0], acc_s_h_i32[15, h2, 0],
        ) = wgmma_qk_64x64_f16_ops(
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
            acc_s_h_i32[8, h2, 0], acc_s_h_i32[9, h2, 0], acc_s_h_i32[10, h2, 0], acc_s_h_i32[11, h2, 0],
            acc_s_h_i32[12, h2, 0], acc_s_h_i32[13, h2, 0], acc_s_h_i32[14, h2, 0], acc_s_h_i32[15, h2, 0],
            q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3], desc_k0, commit=commit,
        )
    elif cutlass.const_expr(key_chunk == 128):
        (
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
            acc_s_h_i32[8, h2, 0], acc_s_h_i32[9, h2, 0], acc_s_h_i32[10, h2, 0], acc_s_h_i32[11, h2, 0],
            acc_s_h_i32[12, h2, 0], acc_s_h_i32[13, h2, 0], acc_s_h_i32[14, h2, 0], acc_s_h_i32[15, h2, 0],
            acc_s_h_i32[16, h2, 0], acc_s_h_i32[17, h2, 0], acc_s_h_i32[18, h2, 0], acc_s_h_i32[19, h2, 0],
            acc_s_h_i32[20, h2, 0], acc_s_h_i32[21, h2, 0], acc_s_h_i32[22, h2, 0], acc_s_h_i32[23, h2, 0],
            acc_s_h_i32[24, h2, 0], acc_s_h_i32[25, h2, 0], acc_s_h_i32[26, h2, 0], acc_s_h_i32[27, h2, 0],
            acc_s_h_i32[28, h2, 0], acc_s_h_i32[29, h2, 0], acc_s_h_i32[30, h2, 0], acc_s_h_i32[31, h2, 0],
        ) = wgmma_qk_64x128_f16_ops(
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
            acc_s_h_i32[8, h2, 0], acc_s_h_i32[9, h2, 0], acc_s_h_i32[10, h2, 0], acc_s_h_i32[11, h2, 0],
            acc_s_h_i32[12, h2, 0], acc_s_h_i32[13, h2, 0], acc_s_h_i32[14, h2, 0], acc_s_h_i32[15, h2, 0],
            acc_s_h_i32[16, h2, 0], acc_s_h_i32[17, h2, 0], acc_s_h_i32[18, h2, 0], acc_s_h_i32[19, h2, 0],
            acc_s_h_i32[20, h2, 0], acc_s_h_i32[21, h2, 0], acc_s_h_i32[22, h2, 0], acc_s_h_i32[23, h2, 0],
            acc_s_h_i32[24, h2, 0], acc_s_h_i32[25, h2, 0], acc_s_h_i32[26, h2, 0], acc_s_h_i32[27, h2, 0],
            acc_s_h_i32[28, h2, 0], acc_s_h_i32[29, h2, 0], acc_s_h_i32[30, h2, 0], acc_s_h_i32[31, h2, 0],
            q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3], desc_k0, commit=commit,
        )
    else:
        raise ValueError(f"issue_qk_half_fast requires key_chunk in (32, 64, 128), got {key_chunk}")


@cute.jit
def issue_qk_chunk_fast(acc_s_i32, tSrQ, desc_k0, key_chunk):
    """Issue both 64-row halves of 128-row Q@K^T via hoisted 64-bit K descriptor and commit group."""
    issue_qk_half_fast(acc_s_i32, tSrQ, desc_k0, key_chunk, h2=0, commit=False)
    issue_qk_half_fast(acc_s_i32, tSrQ, desc_k0, key_chunk, h2=1, commit=True)


@cute.jit
def issue_pv_half_fast(acc_o_h, tOrP_h, desc_v0, pv_kblocks, acc_l_h, desc_ones0, desc_ones1, h2=0, commit=True):
    """Issue 64-row P@V + sum_mma via hoisted 64-bit V/Ones descriptors and inline-PTX WGMMA."""
    p0 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4))
    p1 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4))
    if cutlass.const_expr(pv_kblocks == 2):
        (
            acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
            acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
            acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
            acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
        ) = wgmma_pv_64x32_k2_f32_ops(
            acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
            acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
            acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
            acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
            p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3], desc_v0,
        )
        (
            acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
        ) = wgmma_sum_64x8_k2_f32_ops(
            acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
            p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3], desc_ones0, desc_ones1, commit=commit,
        )
    elif cutlass.const_expr(pv_kblocks == 4):
        p2 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 2], cutlass.Int32).iterator, cute.make_layout(4))
        p3 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 3], cutlass.Int32).iterator, cute.make_layout(4))
        (
            acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
            acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
            acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
            acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
        ) = wgmma_pv_64x32_k4_f32_ops(
            acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
            acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
            acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
            acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
            p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3],
            p2[0], p2[1], p2[2], p2[3], p3[0], p3[1], p3[2], p3[3], desc_v0,
        )
        (
            acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
        ) = wgmma_sum_64x8_k4_f32_ops(
            acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
            p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3],
            p2[0], p2[1], p2[2], p2[3], p3[0], p3[1], p3[2], p3[3],
            desc_ones0, desc_ones1, commit=commit,
        )
    else:
        raise ValueError(f"issue_pv_half_fast requires pv_kblocks in (2, 4), got {pv_kblocks}")


@cute.jit
def issue_qk_half_lo(acc_s_h_i32, q_src, desc_k_lo, desc_hi, key_chunk, lo_off=0, h2=0, commit=True):
    """Issue 2 k-blocks of 64-row Q@K^T via 32-bit K descriptor low word + constant hi word."""
    q0 = cute.make_tensor(cute.recast_tensor(q_src[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4))
    q1 = cute.make_tensor(cute.recast_tensor(q_src[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4))
    if cutlass.const_expr(key_chunk == 64):
        (
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
            acc_s_h_i32[8, h2, 0], acc_s_h_i32[9, h2, 0], acc_s_h_i32[10, h2, 0], acc_s_h_i32[11, h2, 0],
            acc_s_h_i32[12, h2, 0], acc_s_h_i32[13, h2, 0], acc_s_h_i32[14, h2, 0], acc_s_h_i32[15, h2, 0],
        ) = wgmma_qk_64x64_f16_lo_ops(
            acc_s_h_i32[0, h2, 0], acc_s_h_i32[1, h2, 0], acc_s_h_i32[2, h2, 0], acc_s_h_i32[3, h2, 0],
            acc_s_h_i32[4, h2, 0], acc_s_h_i32[5, h2, 0], acc_s_h_i32[6, h2, 0], acc_s_h_i32[7, h2, 0],
            acc_s_h_i32[8, h2, 0], acc_s_h_i32[9, h2, 0], acc_s_h_i32[10, h2, 0], acc_s_h_i32[11, h2, 0],
            acc_s_h_i32[12, h2, 0], acc_s_h_i32[13, h2, 0], acc_s_h_i32[14, h2, 0], acc_s_h_i32[15, h2, 0],
            q0[0], q0[1], q0[2], q0[3], q1[0], q1[1], q1[2], q1[3],
            desc_k_lo, desc_hi, lo_off=lo_off, commit=commit,
        )
    else:
        raise ValueError(f"issue_qk_half_lo requires key_chunk=64, got {key_chunk}")


@cute.jit
def issue_pv_half_lo(
    acc_o_h, tOrP_h, desc_v_lo, desc_hi, pv_kblocks, acc_l_h, desc_ones0, desc_ones1,
    lo_off=0, h2=0, commit=True, pv_sum_intlv=False, sum_f16=False, acc_l_f16=None,
    pv_f16_lo=False, acc_o_f16=None, reset_o=False, reset_l=True,
):
    """Issue 64-row P@V + sum_mma via 32-bit V descriptor low word + constant hi word."""
    p0 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4))
    p1 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4))
    if cutlass.const_expr(pv_kblocks == 4):
        p2 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 2], cutlass.Int32).iterator, cute.make_layout(4))
        p3 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, h2, 3], cutlass.Int32).iterator, cute.make_layout(4))
        if cutlass.const_expr(pv_sum_intlv and pv_f16_lo):
            (
                acc_o_f16[0], acc_o_f16[1], acc_o_f16[2], acc_o_f16[3],
                acc_o_f16[4], acc_o_f16[5], acc_o_f16[6], acc_o_f16[7],
                acc_l_f16[0], acc_l_f16[1],
            ) = wgmma_pv_sum_64x32_k4_f16_lo_ops(
                acc_o_f16[0], acc_o_f16[1], acc_o_f16[2], acc_o_f16[3],
                acc_o_f16[4], acc_o_f16[5], acc_o_f16[6], acc_o_f16[7],
                acc_l_f16[0], acc_l_f16[1],
                p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3],
                p2[0], p2[1], p2[2], p2[3], p3[0], p3[1], p3[2], p3[3],
                desc_v_lo, desc_hi, desc_ones0, desc_ones1,
                lo_off=lo_off, reset_o=reset_o, commit=commit,
            )
        elif cutlass.const_expr(pv_sum_intlv and sum_f16):
            (
                acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
                acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
                acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
                acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
                acc_l_f16[0], acc_l_f16[1],
            ) = wgmma_pv_sum_64x32_k4_f32_sumf16_lo_ops(
                acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
                acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
                acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
                acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
                acc_l_f16[0], acc_l_f16[1],
                p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3],
                p2[0], p2[1], p2[2], p2[3], p3[0], p3[1], p3[2], p3[3],
                desc_v_lo, desc_hi, desc_ones0, desc_ones1, lo_off=lo_off, reset_l=reset_l, commit=commit,
            )
        elif cutlass.const_expr(pv_sum_intlv):
            (
                acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
                acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
                acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
                acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
                acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
            ) = wgmma_pv_sum_64x32_k4_f32_lo_ops(
                acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
                acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
                acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
                acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
                acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
                p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3],
                p2[0], p2[1], p2[2], p2[3], p3[0], p3[1], p3[2], p3[3],
                desc_v_lo, desc_hi, desc_ones0, desc_ones1, lo_off=lo_off, commit=commit,
            )
        else:
            (
                acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
                acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
                acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
                acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
            ) = wgmma_pv_64x32_k4_f32_lo_ops(
                acc_o_h[0, h2, 0], acc_o_h[1, h2, 0], acc_o_h[2, h2, 0], acc_o_h[3, h2, 0],
                acc_o_h[4, h2, 0], acc_o_h[5, h2, 0], acc_o_h[6, h2, 0], acc_o_h[7, h2, 0],
                acc_o_h[8, h2, 0], acc_o_h[9, h2, 0], acc_o_h[10, h2, 0], acc_o_h[11, h2, 0],
                acc_o_h[12, h2, 0], acc_o_h[13, h2, 0], acc_o_h[14, h2, 0], acc_o_h[15, h2, 0],
                p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3],
                p2[0], p2[1], p2[2], p2[3], p3[0], p3[1], p3[2], p3[3],
                desc_v_lo, desc_hi, lo_off=lo_off,
            )
            (
                acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
            ) = wgmma_sum_64x8_k4_f32_ops(
                acc_l_h[0, h2, 0], acc_l_h[1, h2, 0], acc_l_h[2, h2, 0], acc_l_h[3, h2, 0],
                p0[0], p0[1], p0[2], p0[3], p1[0], p1[1], p1[2], p1[3],
                p2[0], p2[1], p2[2], p2[3], p3[0], p3[1], p3[2], p3[3],
                desc_ones0, desc_ones1, commit=commit,
            )
    else:
        raise ValueError(f"issue_pv_half_lo requires pv_kblocks=4, got {pv_kblocks}")


@cute.jit
def issue_pv_128_fast(acc_o, tOrP, desc_v0, pv_kblocks, acc_l, desc_ones0, desc_ones1):
    """Issue both 64-row halves of 128-row P@V + sum_mma via hoisted descriptors and commit group."""
    p00 = cute.make_tensor(cute.recast_tensor(tOrP[None, 0, 0], cutlass.Int32).iterator, cute.make_layout(4))
    p01 = cute.make_tensor(cute.recast_tensor(tOrP[None, 0, 1], cutlass.Int32).iterator, cute.make_layout(4))
    p10 = cute.make_tensor(cute.recast_tensor(tOrP[None, 1, 0], cutlass.Int32).iterator, cute.make_layout(4))
    p11 = cute.make_tensor(cute.recast_tensor(tOrP[None, 1, 1], cutlass.Int32).iterator, cute.make_layout(4))
    if cutlass.const_expr(pv_kblocks == 2):
        (
            acc_o[0, 0, 0], acc_o[1, 0, 0], acc_o[2, 0, 0], acc_o[3, 0, 0],
            acc_o[4, 0, 0], acc_o[5, 0, 0], acc_o[6, 0, 0], acc_o[7, 0, 0],
            acc_o[8, 0, 0], acc_o[9, 0, 0], acc_o[10, 0, 0], acc_o[11, 0, 0],
            acc_o[12, 0, 0], acc_o[13, 0, 0], acc_o[14, 0, 0], acc_o[15, 0, 0],
        ) = wgmma_pv_64x32_k2_f32_ops(
            acc_o[0, 0, 0], acc_o[1, 0, 0], acc_o[2, 0, 0], acc_o[3, 0, 0],
            acc_o[4, 0, 0], acc_o[5, 0, 0], acc_o[6, 0, 0], acc_o[7, 0, 0],
            acc_o[8, 0, 0], acc_o[9, 0, 0], acc_o[10, 0, 0], acc_o[11, 0, 0],
            acc_o[12, 0, 0], acc_o[13, 0, 0], acc_o[14, 0, 0], acc_o[15, 0, 0],
            p00[0], p00[1], p00[2], p00[3], p01[0], p01[1], p01[2], p01[3], desc_v0,
        )
        (
            acc_o[0, 1, 0], acc_o[1, 1, 0], acc_o[2, 1, 0], acc_o[3, 1, 0],
            acc_o[4, 1, 0], acc_o[5, 1, 0], acc_o[6, 1, 0], acc_o[7, 1, 0],
            acc_o[8, 1, 0], acc_o[9, 1, 0], acc_o[10, 1, 0], acc_o[11, 1, 0],
            acc_o[12, 1, 0], acc_o[13, 1, 0], acc_o[14, 1, 0], acc_o[15, 1, 0],
        ) = wgmma_pv_64x32_k2_f32_ops(
            acc_o[0, 1, 0], acc_o[1, 1, 0], acc_o[2, 1, 0], acc_o[3, 1, 0],
            acc_o[4, 1, 0], acc_o[5, 1, 0], acc_o[6, 1, 0], acc_o[7, 1, 0],
            acc_o[8, 1, 0], acc_o[9, 1, 0], acc_o[10, 1, 0], acc_o[11, 1, 0],
            acc_o[12, 1, 0], acc_o[13, 1, 0], acc_o[14, 1, 0], acc_o[15, 1, 0],
            p10[0], p10[1], p10[2], p10[3], p11[0], p11[1], p11[2], p11[3], desc_v0,
        )
        (
            acc_l[0, 0, 0], acc_l[1, 0, 0], acc_l[2, 0, 0], acc_l[3, 0, 0],
        ) = wgmma_sum_64x8_k2_f32_ops(
            acc_l[0, 0, 0], acc_l[1, 0, 0], acc_l[2, 0, 0], acc_l[3, 0, 0],
            p00[0], p00[1], p00[2], p00[3], p01[0], p01[1], p01[2], p01[3], desc_ones0, desc_ones1, commit=False,
        )
        (
            acc_l[0, 1, 0], acc_l[1, 1, 0], acc_l[2, 1, 0], acc_l[3, 1, 0],
        ) = wgmma_sum_64x8_k2_f32_ops(
            acc_l[0, 1, 0], acc_l[1, 1, 0], acc_l[2, 1, 0], acc_l[3, 1, 0],
            p10[0], p10[1], p10[2], p10[3], p11[0], p11[1], p11[2], p11[3], desc_ones0, desc_ones1, commit=True,
        )
    elif cutlass.const_expr(pv_kblocks == 4):
        p02 = cute.make_tensor(cute.recast_tensor(tOrP[None, 0, 2], cutlass.Int32).iterator, cute.make_layout(4))
        p03 = cute.make_tensor(cute.recast_tensor(tOrP[None, 0, 3], cutlass.Int32).iterator, cute.make_layout(4))
        p12 = cute.make_tensor(cute.recast_tensor(tOrP[None, 1, 2], cutlass.Int32).iterator, cute.make_layout(4))
        p13 = cute.make_tensor(cute.recast_tensor(tOrP[None, 1, 3], cutlass.Int32).iterator, cute.make_layout(4))
        (
            acc_o[0, 0, 0], acc_o[1, 0, 0], acc_o[2, 0, 0], acc_o[3, 0, 0],
            acc_o[4, 0, 0], acc_o[5, 0, 0], acc_o[6, 0, 0], acc_o[7, 0, 0],
            acc_o[8, 0, 0], acc_o[9, 0, 0], acc_o[10, 0, 0], acc_o[11, 0, 0],
            acc_o[12, 0, 0], acc_o[13, 0, 0], acc_o[14, 0, 0], acc_o[15, 0, 0],
        ) = wgmma_pv_64x32_k4_f32_ops(
            acc_o[0, 0, 0], acc_o[1, 0, 0], acc_o[2, 0, 0], acc_o[3, 0, 0],
            acc_o[4, 0, 0], acc_o[5, 0, 0], acc_o[6, 0, 0], acc_o[7, 0, 0],
            acc_o[8, 0, 0], acc_o[9, 0, 0], acc_o[10, 0, 0], acc_o[11, 0, 0],
            acc_o[12, 0, 0], acc_o[13, 0, 0], acc_o[14, 0, 0], acc_o[15, 0, 0],
            p00[0], p00[1], p00[2], p00[3], p01[0], p01[1], p01[2], p01[3],
            p02[0], p02[1], p02[2], p02[3], p03[0], p03[1], p03[2], p03[3], desc_v0,
        )
        (
            acc_o[0, 1, 0], acc_o[1, 1, 0], acc_o[2, 1, 0], acc_o[3, 1, 0],
            acc_o[4, 1, 0], acc_o[5, 1, 0], acc_o[6, 1, 0], acc_o[7, 1, 0],
            acc_o[8, 1, 0], acc_o[9, 1, 0], acc_o[10, 1, 0], acc_o[11, 1, 0],
            acc_o[12, 1, 0], acc_o[13, 1, 0], acc_o[14, 1, 0], acc_o[15, 1, 0],
        ) = wgmma_pv_64x32_k4_f32_ops(
            acc_o[0, 1, 0], acc_o[1, 1, 0], acc_o[2, 1, 0], acc_o[3, 1, 0],
            acc_o[4, 1, 0], acc_o[5, 1, 0], acc_o[6, 1, 0], acc_o[7, 1, 0],
            acc_o[8, 1, 0], acc_o[9, 1, 0], acc_o[10, 1, 0], acc_o[11, 1, 0],
            acc_o[12, 1, 0], acc_o[13, 1, 0], acc_o[14, 1, 0], acc_o[15, 1, 0],
            p10[0], p10[1], p10[2], p10[3], p11[0], p11[1], p11[2], p11[3],
            p12[0], p12[1], p12[2], p12[3], p13[0], p13[1], p13[2], p13[3], desc_v0,
        )
        (
            acc_l[0, 0, 0], acc_l[1, 0, 0], acc_l[2, 0, 0], acc_l[3, 0, 0],
        ) = wgmma_sum_64x8_k4_f32_ops(
            acc_l[0, 0, 0], acc_l[1, 0, 0], acc_l[2, 0, 0], acc_l[3, 0, 0],
            p00[0], p00[1], p00[2], p00[3], p01[0], p01[1], p01[2], p01[3],
            p02[0], p02[1], p02[2], p02[3], p03[0], p03[1], p03[2], p03[3],
            desc_ones0, desc_ones1, commit=False,
        )
        (
            acc_l[0, 1, 0], acc_l[1, 1, 0], acc_l[2, 1, 0], acc_l[3, 1, 0],
        ) = wgmma_sum_64x8_k4_f32_ops(
            acc_l[0, 1, 0], acc_l[1, 1, 0], acc_l[2, 1, 0], acc_l[3, 1, 0],
            p10[0], p10[1], p10[2], p10[3], p11[0], p11[1], p11[2], p11[3],
            p12[0], p12[1], p12[2], p12[3], p13[0], p13[1], p13[2], p13[3],
            desc_ones0, desc_ones1, commit=True,
        )
    else:
        raise ValueError(f"issue_pv_128_fast requires pv_kblocks in (2, 4), got {pv_kblocks}")


@cute.jit
def _hpp4_steady_u(
    u, qk_mma, pv_mma, sum_mma,
    acc_s0, acc_s1, acc_s2, acc_s3,
    acc_s0_i32, acc_s1_i32, acc_s2_i32, acc_s3_i32,
    tOrP0, tOrP1, acc_o0, acc_o1, acc_l0, acc_l1,
    tSrQ_h, tSrQ0, tSrQ1, tSrK, tOrV, tLrOnes, sBt_fp16, bars, sProg,
    neg_m_h2, neg_m_f32, scale_h2, scale_log2,
    ci, local, lane, wg, row_group, quad_pairs, q_row, q_smem, interleave_quad,
    st, prev_s, bs_step, g, b_empty_base, kv_empty_base,
):
    """One steady-state half-step in H-PP4: overlap QK(u) + PV(u-2) behind eval_p(u-1) + LDS(u+1)."""
    s_bufs = (acc_s0, acc_s1, acc_s2, acc_s3)
    s_i32s = (acc_s0_i32, acc_s1_i32, acc_s2_i32, acc_s3_i32)
    c = u // 2
    h = u % 2
    oh = 1 - h
    s_cur = s_bufs[u % 4]
    s_ev_i32 = s_i32s[(u - 1) % 4]
    s_ld_i32 = s_i32s[(u + 1) % 4]
    p_pv = tOrP0 if cutlass.const_expr(h == 0) else tOrP1
    p_ev = tOrP1 if cutlass.const_expr(h == 0) else tOrP0
    acc_o_pv = acc_o0 if cutlass.const_expr(h == 0) else acc_o1
    acc_o_ev = acc_o1 if cutlass.const_expr(h == 0) else acc_o0
    acc_l_pv = acc_l0 if cutlass.const_expr(h == 0) else acc_l1
    acc_l_ev = acc_l1 if cutlass.const_expr(h == 0) else acc_l0
    q_cur = tSrQ_h if cutlass.const_expr(q_smem) else (tSrQ0 if cutlass.const_expr(h == 0) else tSrQ1)
    pv_st = prev_s * row_group + ci if cutlass.const_expr(u < 2) else st
    pv_c = 3 if cutlass.const_expr(u < 2) else ((u - 2) // 2)

    warpgroup.fence()
    issue_pv_half(pv_mma, acc_o_pv, p_pv, tOrV, 2 * pv_c, pv_st, 2, sum_mma, acc_l_pv, tLrOnes)
    issue_qk_half(qk_mma, s_cur, q_cur, tSrK, c, st, h, q_row, q_smem)
    warpgroup.wait_group(2)
    if cutlass.const_expr(u == 7):
        release_read(bars, b_empty_base + bs_step, lane)
    if cutlass.const_expr(u < 7):
        load_fp16_bias_into_half(s_ld_i32, sBt_fp16, local, (u + 1) // 2, (u + 1) % 2, bs_step, 32)
    m_acc = eval_p_half_fp16(
        s_ev_i32, p_ev, neg_m_h2, scale_h2, quad_pairs, oh, 32,
        compute_max=True, m_acc_init=C_THRESH, interleave_quad=interleave_quad,
    )
    if cute.arch.vote_any_sync(m_acc != cutlass.Int32(C_THRESH)):
        warpgroup.wait_group(0)
        softmax_slow_half_fp16(
            s_ev_i32, p_ev, acc_o_ev, acc_l_ev, neg_m_h2, neg_m_f32, scale_h2, scale_log2, quad_pairs, oh, 32,
        )
    warpgroup.wait_group(1)
    if cutlass.const_expr(u == 1):
        warp_release(bars, kv_empty_base + prev_s, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)


@cute.jit
def _eval_8words_inplace_fp16(
    sp_i32, neg0, neg1, scale_h2, quad_mask, sub, h2, interleave_quad, compute_max, m_acc,
):
    """Evaluate 8 packed f16x2 words in place with optional interleaved quad-exp2 and post-exp2 VIMNMX3 check."""
    if cutlass.const_expr(interleave_quad):
        zs = cute.make_rmem_tensor((8,), cutlass.Int32)
        for w in cutlass.range_constexpr(8):
            neg_k = neg0 if cutlass.const_expr((w % 2) == 0) else neg1
            zs[w] = hfma2(sp_i32[8 * sub + w, h2, 0], scale_h2, neg_k)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(not quad_mask[w]):
                sp_i32[8 * sub + w, h2, 0] = ex2_f16x2(zs[w])
        zc = cute.make_rmem_tensor((8,), cutlass.Int32)
        t_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        f_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        p_exp = cute.make_rmem_tensor((8,), cutlass.Int32)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                zc[w] = hmin2(hmax2(zs[w], C_M15), C_P16)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                t_exp[w] = hadd2(zc[w], C_1039)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                fl = hadd2(t_exp[w], C_M1039)
                f_exp[w] = hsub2(zc[w], fl)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                p_exp[w] = hfma2(C_C2, f_exp[w], C_C1)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                p_exp[w] = hfma2(p_exp[w], f_exp[w], C_ONE)
        for w in cutlass.range_constexpr(8):
            if cutlass.const_expr(quad_mask[w]):
                sp_i32[8 * sub + w, h2, 0] = hmul2(p_exp[w], shf_l10_emask(t_exp[w]))
        if cutlass.const_expr(compute_max):
            t0 = vmax3_u16x2(sp_i32[8 * sub + 0, h2, 0], sp_i32[8 * sub + 1, h2, 0], sp_i32[8 * sub + 2, h2, 0])
            t1 = vmax3_u16x2(sp_i32[8 * sub + 3, h2, 0], sp_i32[8 * sub + 4, h2, 0], sp_i32[8 * sub + 5, h2, 0])
            t2 = vmax3_u16x2(sp_i32[8 * sub + 6, h2, 0], sp_i32[8 * sub + 7, h2, 0], m_acc)
            m_acc = vmax3_u16x2(t0, t1, t2)
        return m_acc

    ws = cute.make_rmem_tensor((8,), cutlass.Int32)
    for w in cutlass.range_constexpr(8):
        neg_k = neg0 if cutlass.const_expr((w % 2) == 0) else neg1
        zs = hfma2(sp_i32[8 * sub + w, h2, 0], scale_h2, neg_k)
        val = exp2_quad_fp16x2(zs) if cutlass.const_expr(quad_mask[w]) else ex2_f16x2(zs)
        ws[w] = val
        sp_i32[8 * sub + w, h2, 0] = val
    if cutlass.const_expr(compute_max):
        t0 = vmax3_u16x2(ws[0], ws[1], ws[2])
        t1 = vmax3_u16x2(ws[3], ws[4], ws[5])
        t2 = vmax3_u16x2(ws[6], ws[7], m_acc)
        m_acc = vmax3_u16x2(t0, t1, t2)
    return m_acc


@cute.jit
def eval_p_inplace_fp16(
    sp_i32, neg_m_h2, scale_h2, quad_pairs, key_chunk=32, compute_max=True,
    m_acc_init=C_THRESH, interleave_quad=False,
):
    """Evaluate packed f16x2 softmax weights directly in ``sp_i32`` with optional VIMNMX3 bound check."""
    quad_mask = QUAD_MASKS[quad_pairs]
    sub_chunks = key_chunk // 32
    m_acc = cutlass.Int32(m_acc_init)
    for h2 in cutlass.range_constexpr(2):
        neg0 = neg_m_h2[2 * h2]
        neg1 = neg_m_h2[1 + 2 * h2]
        for sub in cutlass.range_constexpr(sub_chunks):
            m_acc = _eval_8words_inplace_fp16(
                sp_i32, neg0, neg1, scale_h2, quad_mask, sub, h2, interleave_quad, compute_max, m_acc,
            )
    return m_acc


@cute.jit
def softmax_init_inplace_fp16(
    sp_i32, neg_m_h2, scale_h2, scale_log2, quad_pairs, key_chunk=32, interleave_quad=False,
):
    """Chunk-0 in-place softmax init storing only neg_m_h2 (4 fewer persistent regs)."""
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = cute.arch.warp_reduction_max(tree_max_row_fp16(sp_i32, h2, i, key_chunk), threads_in_group=4)
            mx_l2 = mx * scale_log2
            finite = mx_l2 > -cutlass.Float32.inf
            neg_raw = cutlass.Float32(cutlass.select_(finite, 7.0 - mx_l2, 1031.0))
            neg_m_h2[r] = pack_f32_to_f16x2_splat(neg_raw)
    eval_p_inplace_fp16(
        sp_i32, neg_m_h2, scale_h2, quad_pairs, key_chunk,
        compute_max=False, interleave_quad=interleave_quad,
    )


@cute.jit
def softmax_slow_inplace_fp16(
    sp_i32, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, key_chunk=32,
):
    """Exact slow path after refreshing raw scores into ``sp_i32``, updating all 4 rows cleanly."""
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = cute.arch.warp_reduction_max(tree_max_row_fp16(sp_i32, h2, i, key_chunk), threads_in_group=4)
            mx_l2 = mx * scale_log2
            old_neg = unpack_f16_lo(neg_m_h2[r])
            finite = mx_l2 > -cutlass.Float32.inf
            cand_h2 = pack_f32_to_f16x2_splat(cutlass.Float32(cutlass.select_(finite, 7.0 - mx_l2, old_neg)))
            cand_neg = unpack_f16_lo(cand_h2)
            grow = finite & (cand_neg < old_neg)
            if cute.arch.vote_any_sync(grow):
                alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2(cand_neg - old_neg, fastmath=True), 1.0))
                neg_m_h2[r] = cutlass.Int32(cutlass.select_(grow, cand_h2, neg_m_h2[r]))
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i):
                        acc_o[v, h2, 0] = acc_o[v, h2, 0] * alpha
                acc_l[2 * i, h2, 0] = acc_l[2 * i, h2, 0] * alpha
                acc_l[2 * i + 1, h2, 0] = acc_l[2 * i + 1, h2, 0] * alpha
    # Unconditional across growing & non-growing rows because caller just recomputed raw scores into sp_i32.
    eval_p_inplace_fp16(sp_i32, neg_m_h2, scale_h2, quad_pairs, key_chunk, compute_max=False)


@cute.jit
def consume_fp16_inplace(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, b_stages, q_stages, kv_stages, share_qk_smem,
    q_full_base, q_empty_base, kv_full_base, kv_empty_base, b_full_base, b_empty_base,
    q_smem, row_group, quad_pairs, diag_order, field, key_chunk=32, diag_keys=False,
    fast_wait=True, interleave_quad=False,
):
    """In-place SP0/SP1 consumer: zero tOrP copy buffers, warpgroup bar.red.or sync, QK recompute slow path."""
    ci = wg - 1
    chunks = SM90_KEY_TILE // key_chunk
    pv_kblocks = key_chunk // 16
    words_per_half = key_chunk // 4

    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    sm = sum_mma.get_slice(local)
    tSsQ = qk.partition_A(sQ)
    if cutlass.const_expr(q_smem):
        tSrQ = qk_mma.make_fragment_A(tSsQ)
    else:
        tSrQ = qk_mma.make_fragment_A(tSsQ[None, None, None, 0])
    sKc = cute.local_tile(sK, (key_chunk, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))
    tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))

    sp0 = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, key_chunk)))
    sp1 = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, key_chunk)))
    sp0_i32 = cute.make_tensor(
        cute.recast_tensor(sp0, cutlass.Int32).iterator, cute.make_layout((words_per_half, 2, 1))
    )
    sp1_i32 = cute.make_tensor(
        cute.recast_tensor(sp1, cutlass.Int32).iterator, cute.make_layout((words_per_half, 2, 1))
    )
    p_layout = cute.make_layout(((2, 2, 2), 2, pv_kblocks), stride=((1, 2, 4), 8 * pv_kblocks, 8))
    sp0_p = cute.make_tensor(sp0.iterator, p_layout)
    sp1_p = cute.make_tensor(sp1.iterator, p_layout)

    acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
    acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float32)

    step_words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2
    slot_words = (SM90_QUERY_TILE * 32) // 2
    half_words = slot_words // 2
    jg_words = half_words // 2
    sBt_fp16 = cute.make_tensor(
        sB.iterator,
        cute.make_layout(
            ((4, WG), 2, 2, 4, b_stages),
            stride=((1, 4), jg_words, half_words, slot_words, step_words),
        ),
    )

    neg_m_h2 = cute.make_rmem_tensor((4,), cutlass.Int32)
    scale_h2 = pack_f32_to_f16x2_splat(scale_log2)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    s_kv = cutlass.Int32(0)
    p_kv = cutlass.Int32(0)
    prev_s_kv = cutlass.Int32(2)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode_fp16(tile, n_rg, n_qt, sr, sq, diag_order)
        row = rg * row_group + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = (
            (s_kv if cutlass.const_expr(kv_stages == 3) else (g % kv_stages))
            if cutlass.const_expr(share_qk_smem)
            else (i % q_stages)
        )
        q_bar_idx = 0 if cutlass.const_expr(share_qk_smem) else qs
        q_phase = (i % 2) if cutlass.const_expr(share_qk_smem) else ((i // q_stages) % 2)
        wait_mbar(bars, q_full_base + q_bar_idx, q_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
        q_row = qs * row_group + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ[None, None, None, q_row], tSrQ)
            warpgroup.fence()
            release_read(bars, q_empty_base + q_bar_idx, lane)

        acc_o.fill(0.0)
        acc_l.fill(0.0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = s_kv if cutlass.const_expr(kv_stages == 3) else (g % kv_stages)
            kv_phase = p_kv if cutlass.const_expr(kv_stages == 3) else ((g // kv_stages) % 2)
            prev_s = prev_s_kv if cutlass.const_expr(kv_stages == 3) else ((g - 1) % kv_stages)
            st = s * row_group + ci
            bs_step = g % b_stages

            for c in cutlass.range_constexpr(chunks):
                sp_cur, sp_cur_i32, sp_prev_p = (
                    (sp0, sp0_i32, sp1_p)
                    if cutlass.const_expr(c % 2 == 0)
                    else (sp1, sp1_i32, sp0_p)
                )
                if cutlass.const_expr(c == 0):
                    wait_mbar(
                        bars, b_full_base + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                        fast_wait, field,
                    )
                    load_fp16_bias_into_acc(sp0_i32, sBt_fp16, local, 0, bs_step, key_chunk)
                    wait_mbar(
                        bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field
                    )
                else:
                    load_fp16_bias_into_acc(sp_cur_i32, sBt_fp16, local, c, bs_step, key_chunk)
                warpgroup.fence()
                issue_qk_chunk(qk_mma, sp_cur, tSrQ, tSrK, c, st, q_row, q_smem)

                if cutlass.const_expr(c == 0):
                    if kt == 0:
                        warpgroup.wait_group(0)
                        softmax_init_inplace_fp16(
                            sp0_i32, neg_m_h2, scale_h2, scale_log2, quad_pairs, key_chunk, interleave_quad,
                        )
                    else:
                        prev_st = prev_s * row_group + ci
                        issue_pv_kblocks(
                            pv_mma, acc_o, sp1_p, tOrV, pv_kblocks * (chunks - 1), prev_st, pv_kblocks,
                            sum_mma, acc_l, tLrOnes, True,
                        )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        m_acc = eval_p_inplace_fp16(
                            sp0_i32, neg_m_h2, scale_h2, quad_pairs, key_chunk,
                            compute_max=True, m_acc_init=C_THRESH, interleave_quad=interleave_quad,
                        )
                        ovf = warpgroup_any_ne(m_acc, C_THRESH, wg)
                        warpgroup.wait_group(0)
                        warp_release(bars, kv_empty_base + prev_s, lane)
                        if local == 0:
                            sProg[wg] = cutlass.Int16(g)
                        if ovf != 0:
                            load_fp16_bias_into_acc(sp0_i32, sBt_fp16, local, 0, bs_step, key_chunk)
                            warpgroup.fence()
                            issue_qk_chunk(qk_mma, sp0, tSrQ, tSrK, 0, st, q_row, q_smem)
                            warpgroup.wait_group(0)
                            softmax_slow_inplace_fp16(
                                sp0_i32, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, key_chunk,
                            )
                else:
                    issue_pv_kblocks(
                        pv_mma, acc_o, sp_prev_p, tOrV, pv_kblocks * (c - 1), st, pv_kblocks,
                        sum_mma, acc_l, tLrOnes, True,
                    )
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    m_acc = eval_p_inplace_fp16(
                        sp_cur_i32, neg_m_h2, scale_h2, quad_pairs, key_chunk,
                        compute_max=True, m_acc_init=C_THRESH, interleave_quad=interleave_quad,
                    )
                    ovf = warpgroup_any_ne(m_acc, C_THRESH, wg)
                    warpgroup.wait_group(0)
                    if ovf != 0:
                        load_fp16_bias_into_acc(sp_cur_i32, sBt_fp16, local, c, bs_step, key_chunk)
                        warpgroup.fence()
                        issue_qk_chunk(qk_mma, sp_cur, tSrQ, tSrK, c, st, q_row, q_smem)
                        warpgroup.wait_group(0)
                        softmax_slow_inplace_fp16(
                            sp_cur_i32, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, key_chunk,
                        )
                    if cutlass.const_expr(c == chunks - 1):
                        release_read(bars, b_empty_base + bs_step, lane)

            if cutlass.const_expr(kv_stages == 3):
                prev_s_kv = s_kv
                s_kv = s_kv + 1
                if s_kv == 3:
                    s_kv = cutlass.Int32(0)
                    p_kv = p_kv ^ 1
            g = g + 1

        warpgroup.fence()
        last_prev = prev_s_kv if cutlass.const_expr(kv_stages == 3) else ((g - 1) % kv_stages)
        last_st = last_prev * row_group + ci
        issue_pv_kblocks(
            pv_mma, acc_o, sp1_p, tOrV, pv_kblocks * (chunks - 1), last_st, pv_kblocks,
            sum_mma, acc_l, tLrOnes, True,
        )
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        warp_release(bars, kv_empty_base + last_prev, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)

        if cutlass.const_expr(q_smem):
            warp_release(bars, q_empty_base + q_bar_idx, lane)

        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                l_val = acc_l[2 * i2, h2, 0]
                row_ok = (valid != 0) & (l_val > 0.0)
                inv = cutlass.Float32(cutlass.select_(row_ok, 1.0 / l_val, 0.0))
                q_idx = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i2):
                            d = 8 * (v // 4) + 2 * lc + v % 2
                            out_f = cutlass.Float32(cutlass.select_(row_ok, acc_o[v, h2, 0] * inv, 0.0))
                            mO[q_idx, d, row, head] = cutlass.Float16(out_f)


@cute.jit
def consume_fp16_hpp(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, b_stages, q_stages, kv_stages, share_qk_smem,
    q_full_base, q_empty_base, kv_full_base, kv_empty_base, b_full_base, b_empty_base,
    q_smem, row_group, quad_pairs, diag_order, field, key_chunk=32, half_pp=2,
    diag_keys=False, fast_wait=True, interleave_quad=False,
):
    """Half-by-half ping-pong consumer (H-PP2 / H-PP4): disjoint 64-row halves eliminate DEPBAR 0x0."""
    ci = wg - 1
    chunks = SM90_KEY_TILE // key_chunk
    half_steps = 2 * chunks
    pv_kblocks = key_chunk // 16
    words_per_half = key_chunk // 4

    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    sm = sum_mma.get_slice(local)
    sQh = cute.local_tile(sQ, (64, DIMS), (None, 0, None))
    tSsQ_h = qk.partition_A(sQh)
    if cutlass.const_expr(q_smem):
        tSrQ_h = qk_mma.make_fragment_A(tSsQ_h)
        tSrQ0 = None
        tSrQ1 = None
    else:
        tSrQ_h = None
        tSrQ0 = qk_mma.make_fragment_A(tSsQ_h[None, None, None, 0, 0])
        tSrQ1 = qk_mma.make_fragment_A(tSsQ_h[None, None, None, 1, 0])
    sKc = cute.local_tile(sK, (key_chunk, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))
    tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))

    acc_s0 = qk.make_fragment_C(qk.partition_shape_C((64, key_chunk)))
    acc_s1 = qk.make_fragment_C(qk.partition_shape_C((64, key_chunk)))
    acc_s0_i32 = cute.make_tensor(
        cute.recast_tensor(acc_s0, cutlass.Int32).iterator, cute.make_layout((words_per_half, 1, 1))
    )
    acc_s1_i32 = cute.make_tensor(
        cute.recast_tensor(acc_s1, cutlass.Int32).iterator, cute.make_layout((words_per_half, 1, 1))
    )
    if cutlass.const_expr(half_pp == 4):
        acc_s2 = qk.make_fragment_C(qk.partition_shape_C((64, key_chunk)))
        acc_s3 = qk.make_fragment_C(qk.partition_shape_C((64, key_chunk)))
        acc_s2_i32 = cute.make_tensor(
            cute.recast_tensor(acc_s2, cutlass.Int32).iterator, cute.make_layout((words_per_half, 1, 1))
        )
        acc_s3_i32 = cute.make_tensor(
            cute.recast_tensor(acc_s3, cutlass.Int32).iterator, cute.make_layout((words_per_half, 1, 1))
        )
    else:
        acc_s2 = acc_s0
        acc_s3 = acc_s1
        acc_s2_i32 = acc_s0_i32
        acc_s3_i32 = acc_s1_i32

    acc_o0 = pv.make_fragment_C(pv.partition_shape_C((64, DIMS)))
    acc_o1 = pv.make_fragment_C(pv.partition_shape_C((64, DIMS)))
    acc_l0 = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), 1, 1), cutlass.Float32)
    acc_l1 = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), 1, 1), cutlass.Float32)
    tOrP0 = cute.make_rmem_tensor(pv.partition_shape_A((64, key_chunk)), cutlass.Float16)
    tOrP1 = cute.make_rmem_tensor(pv.partition_shape_A((64, key_chunk)), cutlass.Float16)

    step_words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2
    slot_words = (SM90_QUERY_TILE * 32) // 2
    half_words = slot_words // 2
    jg_words = half_words // 2
    sBt_fp16 = cute.make_tensor(
        sB.iterator,
        cute.make_layout(
            ((4, WG), 2, 2, 4, b_stages),
            stride=((1, 4), jg_words, half_words, slot_words, step_words),
        ),
    )

    neg_m_h2 = cute.make_rmem_tensor((4,), cutlass.Int32)
    neg_m_f32 = cute.make_rmem_tensor((4,), cutlass.Float32)
    scale_h2 = pack_f32_to_f16x2_splat(scale_log2)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    s_kv = cutlass.Int32(0)
    p_kv = cutlass.Int32(0)
    prev_s_kv = cutlass.Int32(2)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode_fp16(tile, n_rg, n_qt, sr, sq, diag_order)
        row = rg * row_group + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = (
            (s_kv if cutlass.const_expr(kv_stages == 3) else (g % kv_stages))
            if cutlass.const_expr(share_qk_smem)
            else (i % q_stages)
        )
        q_bar_idx = 0 if cutlass.const_expr(share_qk_smem) else qs
        q_phase = (i % 2) if cutlass.const_expr(share_qk_smem) else ((i // q_stages) % 2)
        wait_mbar(bars, q_full_base + q_bar_idx, q_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
        q_row = qs * row_group + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ_h[None, None, None, 0, q_row], tSrQ0)
            cute.autovec_copy(tSsQ_h[None, None, None, 1, q_row], tSrQ1)
            warpgroup.fence()
            release_read(bars, q_empty_base + q_bar_idx, lane)

        acc_o0.fill(0.0)
        acc_o1.fill(0.0)
        acc_l0.fill(0.0)
        acc_l1.fill(0.0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = s_kv if cutlass.const_expr(kv_stages == 3) else (g % kv_stages)
            kv_phase = p_kv if cutlass.const_expr(kv_stages == 3) else ((g // kv_stages) % 2)
            prev_s = prev_s_kv if cutlass.const_expr(kv_stages == 3) else ((g - 1) % kv_stages)
            st = s * row_group + ci
            bs_step = g % b_stages

            if cutlass.const_expr(half_pp == 4):
                wait_mbar(
                    bars, b_full_base + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                    fast_wait, field,
                )
                load_fp16_bias_into_half(acc_s0_i32, sBt_fp16, local, 0, 0, bs_step, 32)
                wait_mbar(bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
                q0_cur = tSrQ_h if cutlass.const_expr(q_smem) else tSrQ0
                q1_cur = tSrQ_h if cutlass.const_expr(q_smem) else tSrQ1
                if kt == 0:
                    load_fp16_bias_into_half(acc_s1_i32, sBt_fp16, local, 0, 1, bs_step, 32)
                    warpgroup.fence()
                    issue_qk_half(qk_mma, acc_s0, q0_cur, tSrK, 0, st, 0, q_row, q_smem)
                    warpgroup.wait_group(0)
                    softmax_init_half_fp16(
                        acc_s0_i32, tOrP0, neg_m_h2, neg_m_f32, scale_h2, scale_log2, quad_pairs, 0, 32,
                        interleave_quad,
                    )
                    warpgroup.fence()
                    issue_pv_half(pv_mma, acc_o0, tOrP0, tOrV, 0, st, 2, sum_mma, acc_l0, tLrOnes)
                    issue_qk_half(qk_mma, acc_s1, q1_cur, tSrK, 0, st, 1, q_row, q_smem)
                    warpgroup.wait_group(0)
                    softmax_init_half_fp16(
                        acc_s1_i32, tOrP1, neg_m_h2, neg_m_f32, scale_h2, scale_log2, quad_pairs, 1, 32,
                        interleave_quad,
                    )
                    load_fp16_bias_into_half(acc_s2_i32, sBt_fp16, local, 1, 0, bs_step, 32)
                    load_fp16_bias_into_half(acc_s3_i32, sBt_fp16, local, 1, 1, bs_step, 32)
                    warpgroup.fence()
                    issue_qk_half(qk_mma, acc_s2, q0_cur, tSrK, 1, st, 0, q_row, q_smem)
                else:
                    for u in cutlass.range_constexpr(3):
                        _hpp4_steady_u(
                            u, qk_mma, pv_mma, sum_mma,
                            acc_s0, acc_s1, acc_s2, acc_s3,
                            acc_s0_i32, acc_s1_i32, acc_s2_i32, acc_s3_i32,
                            tOrP0, tOrP1, acc_o0, acc_o1, acc_l0, acc_l1,
                            tSrQ_h, tSrQ0, tSrQ1, tSrK, tOrV, tLrOnes, sBt_fp16, bars, sProg,
                            neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                            ci, local, lane, wg, row_group, quad_pairs, q_row, q_smem, interleave_quad,
                            st, prev_s, bs_step, g, b_empty_base, kv_empty_base,
                        )
                for u in cutlass.range_constexpr(3, 8):
                    _hpp4_steady_u(
                        u, qk_mma, pv_mma, sum_mma,
                        acc_s0, acc_s1, acc_s2, acc_s3,
                        acc_s0_i32, acc_s1_i32, acc_s2_i32, acc_s3_i32,
                        tOrP0, tOrP1, acc_o0, acc_o1, acc_l0, acc_l1,
                        tSrQ_h, tSrQ0, tSrQ1, tSrK, tOrV, tLrOnes, sBt_fp16, bars, sProg,
                        neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                        ci, local, lane, wg, row_group, quad_pairs, q_row, q_smem, interleave_quad,
                        st, prev_s, bs_step, g, b_empty_base, kv_empty_base,
                    )
            else:
                for u in cutlass.range_constexpr(half_steps):
                    c = u // 2
                    h = u % 2
                    s_cur = acc_s0 if cutlass.const_expr(h == 0) else acc_s1
                    s_cur_i32 = acc_s0_i32 if cutlass.const_expr(h == 0) else acc_s1_i32
                    p_cur = tOrP0 if cutlass.const_expr(h == 0) else tOrP1
                    p_oth = tOrP1 if cutlass.const_expr(h == 0) else tOrP0
                    acc_o_cur = acc_o0 if cutlass.const_expr(h == 0) else acc_o1
                    acc_o_oth = acc_o1 if cutlass.const_expr(h == 0) else acc_o0
                    acc_l_cur = acc_l0 if cutlass.const_expr(h == 0) else acc_l1
                    acc_l_oth = acc_l1 if cutlass.const_expr(h == 0) else acc_l0
                    q_cur = tSrQ_h if cutlass.const_expr(q_smem) else (tSrQ0 if cutlass.const_expr(h == 0) else tSrQ1)

                    if cutlass.const_expr(u == 0):
                        wait_mbar(
                            bars, b_full_base + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                            fast_wait, field,
                        )
                        load_fp16_bias_into_half(s_cur_i32, sBt_fp16, local, 0, 0, bs_step, key_chunk)
                        wait_mbar(
                            bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll, wg, i, g,
                            fast_wait, field,
                        )
                    else:
                        load_fp16_bias_into_half(s_cur_i32, sBt_fp16, local, c, h, bs_step, key_chunk)

                    warpgroup.fence()
                    issue_qk_half(qk_mma, s_cur, q_cur, tSrK, c, st, h, q_row, q_smem)

                    if cutlass.const_expr(u == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                            softmax_init_half_fp16(
                                s_cur_i32, p_cur, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                quad_pairs, 0, key_chunk, interleave_quad,
                            )
                        else:
                            issue_pv_half(
                                pv_mma, acc_o_oth, p_oth, tOrV, pv_kblocks * (chunks - 1),
                                prev_s * row_group + ci, pv_kblocks, sum_mma, acc_l_oth, tLrOnes,
                            )
                            warpgroup.wait_group(1)
                            m_acc = eval_p_half_fp16(
                                s_cur_i32, p_cur, neg_m_h2, scale_h2, quad_pairs, 0, key_chunk,
                                compute_max=True, m_acc_init=C_THRESH, interleave_quad=interleave_quad,
                            )
                            if cute.arch.vote_any_sync(m_acc != cutlass.Int32(C_THRESH)):
                                warpgroup.wait_group(0)
                                softmax_slow_half_fp16(
                                    s_cur_i32, p_cur, acc_o_cur, acc_l_cur, neg_m_h2, neg_m_f32,
                                    scale_h2, scale_log2, quad_pairs, 0, key_chunk,
                                )
                    else:
                        prev_c = (u - 1) // 2
                        issue_pv_half(
                            pv_mma, acc_o_oth, p_oth, tOrV, pv_kblocks * prev_c, st, pv_kblocks,
                            sum_mma, acc_l_oth, tLrOnes,
                        )
                        warpgroup.wait_group(1)
                        if cutlass.const_expr(u == 1):
                            if kt > 0:
                                warp_release(bars, kv_empty_base + prev_s, lane)
                                if local == 0:
                                    sProg[wg] = cutlass.Int16(g)
                        if cutlass.const_expr(u == half_steps - 1):
                            release_read(bars, b_empty_base + bs_step, lane)
                        if cutlass.const_expr(u == 1):
                            if kt == 0:
                                softmax_init_half_fp16(
                                    s_cur_i32, p_cur, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                    quad_pairs, 1, key_chunk, interleave_quad,
                                )
                            else:
                                m_acc1 = eval_p_half_fp16(
                                    s_cur_i32, p_cur, neg_m_h2, scale_h2, quad_pairs, 1, key_chunk,
                                    compute_max=True, m_acc_init=C_THRESH, interleave_quad=interleave_quad,
                                )
                                if cute.arch.vote_any_sync(m_acc1 != cutlass.Int32(C_THRESH)):
                                    warpgroup.wait_group(0)
                                    softmax_slow_half_fp16(
                                        s_cur_i32, p_cur, acc_o_cur, acc_l_cur, neg_m_h2, neg_m_f32,
                                        scale_h2, scale_log2, quad_pairs, 1, key_chunk,
                                    )
                        else:
                            m_acc_u = eval_p_half_fp16(
                                s_cur_i32, p_cur, neg_m_h2, scale_h2, quad_pairs, h, key_chunk,
                                compute_max=True, m_acc_init=C_THRESH, interleave_quad=interleave_quad,
                            )
                            if cute.arch.vote_any_sync(m_acc_u != cutlass.Int32(C_THRESH)):
                                warpgroup.wait_group(0)
                                softmax_slow_half_fp16(
                                    s_cur_i32, p_cur, acc_o_cur, acc_l_cur, neg_m_h2, neg_m_f32,
                                    scale_h2, scale_log2, quad_pairs, h, key_chunk,
                                )

            if cutlass.const_expr(kv_stages == 3):
                prev_s_kv = s_kv
                s_kv = s_kv + 1
                if s_kv == 3:
                    s_kv = cutlass.Int32(0)
                    p_kv = p_kv ^ 1
            g = g + 1

        warpgroup.fence()
        last_prev = prev_s_kv if cutlass.const_expr(kv_stages == 3) else ((g - 1) % kv_stages)
        last_st = last_prev * row_group + ci
        if cutlass.const_expr(half_pp == 4):
            issue_pv_half(pv_mma, acc_o0, tOrP0, tOrV, 6, last_st, 2, sum_mma, acc_l0, tLrOnes)
            warpgroup.wait_group(1)
            m_last = eval_p_half_fp16(
                acc_s3_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1, 32,
                compute_max=True, m_acc_init=C_THRESH, interleave_quad=interleave_quad,
            )
            if cute.arch.vote_any_sync(m_last != cutlass.Int32(C_THRESH)):
                warpgroup.wait_group(0)
                softmax_slow_half_fp16(
                    acc_s3_i32, tOrP1, acc_o1, acc_l1, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                    quad_pairs, 1, 32,
                )
            warpgroup.fence()
            issue_pv_half(pv_mma, acc_o1, tOrP1, tOrV, 6, last_st, 2, sum_mma, acc_l1, tLrOnes)
            warpgroup.wait_group(0)
        else:
            issue_pv_half(
                pv_mma, acc_o1, tOrP1, tOrV, pv_kblocks * (chunks - 1), last_st, pv_kblocks,
                sum_mma, acc_l1, tLrOnes,
            )
            warpgroup.wait_group(0)
        warp_release(bars, kv_empty_base + last_prev, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)

        if cutlass.const_expr(q_smem):
            warp_release(bars, q_empty_base + q_bar_idx, lane)

        for h2 in cutlass.range_constexpr(2):
            acc_o_h = acc_o0 if cutlass.const_expr(h2 == 0) else acc_o1
            acc_l_h = acc_l0 if cutlass.const_expr(h2 == 0) else acc_l1
            for i2 in cutlass.range_constexpr(2):
                l_val = acc_l_h[2 * i2, 0, 0]
                row_ok = (valid != 0) & (l_val > 0.0)
                inv = cutlass.Float32(cutlass.select_(row_ok, 1.0 / l_val, 0.0))
                q_idx = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i2):
                            d = 8 * (v // 4) + 2 * lc + v % 2
                            out_f = cutlass.Float32(cutlass.select_(row_ok, acc_o_h[v, 0, 0] * inv, 0.0))
                            mO[q_idx, d, row, head] = cutlass.Float16(out_f)


@cute.jit
def advance_sq_stage(
    prev_s_kv, s_kv, p_kv,
    dk_base, dk_cur, dv_base, dv_cur, dv_prev,
    dk_base_lo, dk_cur_lo, dv_base_lo, dv_cur_lo, dv_prev_lo,
    mb_base, mb_cur, mb_prev,
    sb_base, sb_cur,
    kv_stages, stage_stride_16b, fast_desc, opt_loop, lo32_loop,
    s_b=0, p_b=0, mb_b_cur=0, mb_b_xor=0, sb_xor=0, b_stages=3,
    sep_k_stages=False, uniform_reg_free=False, bias_step_64=False,
):
    """Advance circular KV / bias stage indices, SMEM descriptors, and mbarrier pointers by one step."""
    same_kv_b = (kv_stages == b_stages) and (not bias_step_64)
    prev_s_kv = s_kv
    s_kv = s_kv + 1
    if cutlass.const_expr(fast_desc):
        if cutlass.const_expr(lo32_loop):
            dv_prev_lo = dv_cur_lo
            if cutlass.const_expr(not sep_k_stages):
                dk_cur_lo = dk_cur_lo + stage_stride_16b
            dv_cur_lo = dv_cur_lo + stage_stride_16b
            mb_prev = mb_cur
            mb_cur = mb_cur + 8
        else:
            dv_prev = dv_cur
            dk_cur = dk_cur + cutlass.Int64(stage_stride_16b)
            dv_cur = dv_cur + cutlass.Int64(stage_stride_16b)
    if cutlass.const_expr(opt_loop and same_kv_b):
        sb_cur = sb_cur + 32768
    if s_kv == kv_stages:
        s_kv = cutlass.Int32(0)
        p_kv = p_kv ^ 1
        if cutlass.const_expr(fast_desc):
            if cutlass.const_expr(lo32_loop):
                if cutlass.const_expr(not sep_k_stages):
                    dk_cur_lo = dk_base_lo
                dv_cur_lo = dv_base_lo
                mb_cur = mb_base
            else:
                dk_cur = dk_base
                dv_cur = dv_base
        if cutlass.const_expr(opt_loop and same_kv_b):
            sb_cur = sb_base
    if cutlass.const_expr(opt_loop and not same_kv_b):
        if cutlass.const_expr(b_stages == 2 or (b_stages == 4 and bias_step_64)):
            if cutlass.const_expr(uniform_reg_free):
                sb_delta = cute.arch.make_warp_uniform(
                    cutlass.Int32(cutlass.select_(s_b == 0, 32768, -32768))
                )
                sb_cur = sb_cur + sb_delta
                s_b = cute.arch.make_warp_uniform(s_b ^ 1)
                if s_b == 0:
                    p_b = cute.arch.make_warp_uniform(p_b ^ 1)
                mb_b_cur = cute.arch.make_warp_uniform(cutlass.Int32(mb_base + (s_b << 3)))
            else:
                s_b = s_b ^ 1
                if s_b == 0:
                    p_b = p_b ^ 1
                mb_b_cur = mb_b_cur ^ mb_b_xor
                sb_cur = sb_cur ^ sb_xor
        else:
            s_b = s_b + 1
            sb_cur = sb_cur + 32768
            if cutlass.const_expr(lo32_loop):
                mb_b_cur = mb_b_cur + 8
                if cutlass.const_expr(sep_k_stages and fast_desc):
                    dk_cur_lo = dk_cur_lo + stage_stride_16b
            if s_b == b_stages:
                s_b = cutlass.Int32(0)
                p_b = p_b ^ 1
                sb_cur = sb_base
                if cutlass.const_expr(lo32_loop):
                    mb_b_cur = mb_base
                    if cutlass.const_expr(sep_k_stages and fast_desc):
                        dk_cur_lo = dk_base_lo
    return (
        prev_s_kv, s_kv, p_kv,
        dk_cur, dv_cur, dv_prev,
        dk_cur_lo, dv_cur_lo, dv_prev_lo,
        mb_cur, mb_prev, sb_cur,
        s_b, p_b, mb_b_cur,
    )


@cute.jit
def consume_fp16_sq(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, b_stages, q_stages, kv_stages, share_qk_smem,
    q_full_base, q_empty_base, kv_full_base, kv_empty_base, b_full_base, b_empty_base,
    q_smem, row_group, quad_pairs, diag_order, field, key_chunk=32, fast_wait=True,
    no_dep0=False, dbl_s=False, bias_step_64=False, diag_keys=False, interleave_quad=False,
    pv_fp16_flush=0, pv_smem_o=False, sO_f32=None,
    fast_desc=False, pre_vmax=False, sk_u32=0, sv_u32=0, sones_u32=0,
    quad_iadd3=False, opt_loop=False, ping_pong=False, preload_c1_bias=False, preload_all_bias=False,
    sb_u32=0, cons_wgs=4,
    early_trywait=False, preload_c0_mid=False, preload_c0_ebr=False, lo32_loop=False, quad_iadd3_imm=False,
    interleave_vmax=False, init_stagger=False, bars_u32=0, early_b_rel=False,
    c_id=0, c_rank=0, cluster_m=1, stride_clusters=SM90_BLOCKS,
    k_stages=None, k_empty_base=0, pv_sum_intlv=False, htw_p0=False, spec_mufu=False, spec_mufu_lr=False,
    mid_b_rel=False, split_kv_tw=False,
    vec_epilogue=False, split_mufu=False, late_b_tw=False, sum_f16=False,
    uniform_reg_free=False, early_eb=False, pv_f16_lo=False,
    epilogue_recompute=False, sum_f16_single=False, mufu_sched_barrier=False,
    ping_pong_v2=False, split_mufu_v4=False,
    out_ptr=0, out_sb=0, out_sh=0, out_sq=0,
):
    """Split-Q consumer warpgroup (BM_wg=64): two consumer WGs share one 128-row Q/K/V tile."""
    do_epir = uniform_reg_free or epilogue_recompute
    same_kv_b = (kv_stages == b_stages) and (not bias_step_64)
    sep_k_stages = k_stages is not None and k_stages != kv_stages
    preload_any = preload_c1_bias or preload_all_bias
    step_mid = preload_all_bias or early_trywait or preload_c0_mid or early_b_rel
    slot = wg - 1
    ci = cute.arch.make_warp_uniform(slot // 2)
    q_half = cute.arch.make_warp_uniform(slot % 2)
    pp_threads = cons_wgs * WG
    if cutlass.const_expr(ping_pong):
        bar_wait = cute.arch.make_warp_uniform(cutlass.Int32(cutlass.select_(q_half == 0, BAR_PP_0, BAR_PP_1)))
        bar_arv = cute.arch.make_warp_uniform(cutlass.Int32(cutlass.select_(q_half == 0, BAR_PP_1, BAR_PP_0)))
    else:
        bar_wait = cutlass.Int32(0)
        bar_arv = cutlass.Int32(0)
    if cutlass.const_expr(init_stagger):
        bar_stg = cute.arch.make_warp_uniform(cutlass.Int32(BAR_PP_0))
    else:
        bar_stg = cutlass.Int32(0)
    if cutlass.const_expr(quad_iadd3_imm):
        c_c2 = cute.arch.make_warp_uniform(cutlass.Int32(C_C2))
    else:
        c_c2 = C_C2
    chunks = SM90_KEY_TILE // key_chunk
    b_chunks_per_step = max(1, 64 // key_chunk)
    pv_kblocks = key_chunk // 16
    words_per_half = key_chunk // 4
    p_cols = 64 if cutlass.const_expr(key_chunk == 128) else key_chunk

    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    sm = sum_mma.get_slice(local)
    sQh = cute.local_tile(sQ, (64, DIMS), (None, 0, None))
    tSsQ_h = qk.partition_A(sQh)
    if cutlass.const_expr(q_smem):
        tSrQ = qk_mma.make_fragment_A(tSsQ_h)
    else:
        tSrQ = qk_mma.make_fragment_A(tSsQ_h[None, None, None, 0, 0])
    sKc = cute.local_tile(sK, (key_chunk, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))
    tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))

    acc_s = qk.make_fragment_C(qk.partition_shape_C((64, key_chunk)))
    acc_s_i32 = cute.make_tensor(
        cute.recast_tensor(acc_s, cutlass.Int32).iterator, cute.make_layout((words_per_half, 1, 1))
    )
    if cutlass.const_expr(dbl_s):
        acc_s1 = qk.make_fragment_C(qk.partition_shape_C((64, key_chunk)))
        acc_s1_i32 = cute.make_tensor(
            cute.recast_tensor(acc_s1, cutlass.Int32).iterator, cute.make_layout((words_per_half, 1, 1))
        )
    else:
        acc_s1 = acc_s
        acc_s1_i32 = acc_s_i32

    acc_o = pv.make_fragment_C(pv.partition_shape_C((64, DIMS)))
    if cutlass.const_expr(pv_fp16_flush != 0):
        acc_o_i32 = cute.make_tensor(
            cute.recast_tensor(acc_o, cutlass.Int32).iterator, cute.make_layout((8, 1, 1))
        )
        acc_o_f16 = None
        acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), 1, 1), cutlass.Float16)
        acc_l_i32 = cute.make_tensor(
            cute.recast_tensor(acc_l, cutlass.Int32).iterator, cute.make_layout((2, 1, 1))
        )
        acc_l_f32 = cute.make_rmem_tensor((2,), cutlass.Float32)
        acc_l_f16_0 = None
        acc_l_f16_1 = None
        acc_o_f32 = (
            None if cutlass.const_expr(pv_smem_o) else cute.make_rmem_tensor((16, 1, 1), cutlass.Float32)
        )
        shift = 4.0 if cutlass.const_expr(pv_fp16_flush == 1) else 3.0
    elif cutlass.const_expr(pv_f16_lo):
        acc_o_i32 = None
        acc_o_f16 = cute.make_rmem_tensor((8,), cutlass.Int32)
        acc_l = None
        acc_l_i32 = None
        acc_l_f32 = cute.make_rmem_tensor((2,), cutlass.Float32)
        acc_l_f16_0 = cute.make_rmem_tensor((2,), cutlass.Int32)
        acc_l_f16_1 = None
        acc_o_f32 = None
        shift = 4.0
    elif cutlass.const_expr(sum_f16):
        acc_o_i32 = None
        acc_o_f16 = None
        acc_l = None
        acc_l_i32 = None
        acc_l_f32 = cute.make_rmem_tensor((2,), cutlass.Float32)
        acc_l_f16_0 = cute.make_rmem_tensor((2,), cutlass.Int32)
        acc_l_f16_1 = None if cutlass.const_expr(sum_f16_single) else cute.make_rmem_tensor((2,), cutlass.Int32)
        acc_o_f32 = None
        shift = 5.0
    else:
        acc_o_i32 = None
        acc_o_f16 = None
        acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), 1, 1), cutlass.Float32)
        acc_l_i32 = None
        acc_l_f32 = None
        acc_l_f16_0 = None
        acc_l_f16_1 = None
        acc_o_f32 = None
        shift = 7.0
    thresh = (
        C_THRESH_FP16PV
        if cutlass.const_expr(pv_fp16_flush != 0)
        else (
            C_P7
            if cutlass.const_expr(pv_f16_lo)
            else (
                C_P8H
                if cutlass.const_expr(sum_f16_single)
                else (C_P9H if cutlass.const_expr(sum_f16) else (C_P15 if cutlass.const_expr(pre_vmax) else C_THRESH))
            )
        )
    )
    tOrP = cute.make_rmem_tensor(pv.partition_shape_A((64, p_cols)), cutlass.Float16)
    tOrP1 = cute.make_rmem_tensor(pv.partition_shape_A((64, p_cols)), cutlass.Float16)

    step_words = (SM90_QUERY_TILE * (64 if cutlass.const_expr(bias_step_64) else SM90_KEY_TILE)) // 2
    slot_words = (SM90_QUERY_TILE * 32) // 2
    half_words = slot_words // 2
    jg_words = half_words // 2
    b_slots_per_step = 2 if cutlass.const_expr(bias_step_64) else 4
    sBt_fp16 = cute.make_tensor(
        sB.iterator,
        cute.make_layout(
            ((4, WG), 2, 2, b_slots_per_step, b_stages),
            stride=((1, 4), jg_words, half_words, slot_words, step_words),
        ),
    )

    neg_m_h2 = cute.make_rmem_tensor((2,), cutlass.Int32)
    scale_h2 = pack_f32_to_f16x2_splat(scale_log2)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)

    if cutlass.const_expr(not (do_epir and vec_epilogue and not q_smem)):
        w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    else:
        w4, lr, lc = cutlass.Int32(0), cutlass.Int32(0), cutlass.Int32(0)
    g = cutlass.Int32(0)
    if cutlass.const_expr(lo32_loop):
        s_kv = cute.arch.make_warp_uniform(cutlass.Int32(0))
        p_kv = cute.arch.make_warp_uniform(cutlass.Int32(0))
        prev_s_kv = cute.arch.make_warp_uniform(cutlass.Int32(kv_stages - 1))
    else:
        s_kv = cutlass.Int32(0)
        p_kv = cutlass.Int32(0)
        prev_s_kv = cutlass.Int32(kv_stages - 1)
    s_b = (
        cute.arch.make_warp_uniform(cutlass.Int32(0))
        if cutlass.const_expr(opt_loop and lo32_loop and not same_kv_b)
        else cutlass.Int32(0)
    )
    p_b = (
        cute.arch.make_warp_uniform(cutlass.Int32(0))
        if cutlass.const_expr(opt_loop and lo32_loop and not same_kv_b)
        else cutlass.Int32(0)
    )
    if cutlass.const_expr(fast_desc):
        sk_ci_lo = (((sk_u32 >> 4) & 0x3FFF) | 0x10000) + ci * 512
        sv_ci_lo = ((sv_u32 >> 4) & 0x3FFF) + ci * 512
        ones_lo0 = ((sones_u32 >> 4) & 0x3FFF) | 0x10000
        desc_ones0 = pack_u64_lo_hi(ones_lo0, _u32(0x80000000))
        desc_ones1 = pack_u64_lo_hi(ones_lo0 | 2, _u32(0x80000000))
        stage_stride_16b = row_group * 512
        if cutlass.const_expr(lo32_loop):
            desc_hi = cute.arch.make_warp_uniform(cutlass.Int32(_u32(0x80000020)))
            dk_base_lo = cute.arch.make_warp_uniform(cutlass.Int32(sk_ci_lo))
            dv_base_lo = cute.arch.make_warp_uniform(cutlass.Int32(sv_ci_lo))
            dk_cur_lo = dk_base_lo
            dv_cur_lo = dv_base_lo
            dv_prev_lo = cute.arch.make_warp_uniform(cutlass.Int32(dv_base_lo + (kv_stages - 1) * stage_stride_16b))
            mb_base = bars_u32
            mb_cur = mb_base
            mb_prev = cute.arch.make_warp_uniform(cutlass.Int32(mb_base + (kv_stages - 1) * 8))
            dk_base = cutlass.Int64(0)
            dv_base = cutlass.Int64(0)
            dk_cur = cutlass.Int64(0)
            dv_cur = cutlass.Int64(0)
            dv_prev = cutlass.Int64(0)
        else:
            desc_hi = cutlass.Int32(0)
            dk_base_lo = cutlass.Int32(0)
            dv_base_lo = cutlass.Int32(0)
            dk_cur_lo = cutlass.Int32(0)
            dv_cur_lo = cutlass.Int32(0)
            dv_prev_lo = cutlass.Int32(0)
            mb_base = cutlass.Int32(0)
            mb_cur = cutlass.Int32(0)
            mb_prev = cutlass.Int32(0)
            dk_base = pack_u64_lo_hi(sk_ci_lo, _u32(0x80000020))
            dv_base = pack_u64_lo_hi(sv_ci_lo, _u32(0x80000020))
            dk_cur = dk_base
            dv_cur = dv_base
            dv_prev = dv_base + cutlass.Int64((kv_stages - 1) * stage_stride_16b)
        if cutlass.const_expr(opt_loop):
            sb_base = sb_u32 + local * 16 + q_half * 4096
            sb_cur = sb_base
            if cutlass.const_expr(not same_kv_b):
                if cutlass.const_expr((b_stages == 2 or (b_stages == 4 and bias_step_64)) and not uniform_reg_free):
                    sb_xor = cutlass.Int32(sb_base ^ (sb_base + 32768))
                else:
                    sb_xor = cutlass.Int32(0)
                if cutlass.const_expr(lo32_loop):
                    mb_b_cur = (
                        cute.arch.make_warp_uniform(mb_base) if cutlass.const_expr(uniform_reg_free) else mb_base
                    )
                    if cutlass.const_expr((b_stages == 2 or (b_stages == 4 and bias_step_64)) and not uniform_reg_free):
                        b_mb_step = 16 if cutlass.const_expr(bias_step_64) else 8
                        mb_b_xor = cute.arch.make_warp_uniform(cutlass.Int32(mb_base ^ (mb_base + b_mb_step)))
                    else:
                        mb_b_xor = cutlass.Int32(0)
                else:
                    mb_b_cur = cutlass.Int32(0)
                    mb_b_xor = cutlass.Int32(0)
            else:
                sb_xor = cutlass.Int32(0)
                mb_b_cur = cutlass.Int32(0)
                mb_b_xor = cutlass.Int32(0)
        else:
            sb_base = cutlass.Int32(0)
            sb_cur = cutlass.Int32(0)
            sb_xor = cutlass.Int32(0)
            mb_b_cur = cutlass.Int32(0)
            mb_b_xor = cutlass.Int32(0)
    else:
        desc_ones0 = cutlass.Int64(0)
        desc_ones1 = cutlass.Int64(0)
        desc_hi = cutlass.Int32(0)
        dk_base_lo = cutlass.Int32(0)
        dv_base_lo = cutlass.Int32(0)
        dk_cur_lo = cutlass.Int32(0)
        dv_cur_lo = cutlass.Int32(0)
        dv_prev_lo = cutlass.Int32(0)
        mb_base = cutlass.Int32(0)
        mb_cur = cutlass.Int32(0)
        mb_prev = cutlass.Int32(0)
        dk_base = cutlass.Int64(0)
        dv_base = cutlass.Int64(0)
        stage_stride_16b = 0
        dk_cur = cutlass.Int64(0)
        dv_cur = cutlass.Int64(0)
        dv_prev = cutlass.Int64(0)
        sb_base = cutlass.Int32(0)
        sb_cur = cutlass.Int32(0)
        sb_xor = cutlass.Int32(0)
        mb_b_cur = cutlass.Int32(0)
        mb_b_xor = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        if cutlass.const_expr(cluster_m > 1):
            head, cg, qt = decode_fp16(c_id + i * stride_clusters, n_rg, n_qt, sr, sq, diag_order)
            rg = cg * cluster_m + c_rank
        else:
            head, rg, qt = decode_fp16(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq, diag_order)
        if cutlass.const_expr(uniform_reg_free):
            head = cute.arch.make_warp_uniform(head)
            rg = cute.arch.make_warp_uniform(rg)
            qt = cute.arch.make_warp_uniform(qt)
            row = cute.arch.make_warp_uniform(rg * row_group + ci)
        else:
            row = rg * row_group + ci
        if cutlass.const_expr(not vec_epilogue):
            brow = row
            if brow > band - 1:
                brow = band - 1
            valid = cute.arch.make_warp_uniform(mBits[brow, 0])
        else:
            valid = cutlass.Int32(0)

        qs = (
            (s_kv if cutlass.const_expr(kv_stages in (3, 4) or fast_desc) else (g % kv_stages))
            if cutlass.const_expr(share_qk_smem)
            else (i % q_stages)
        )
        q_bar_idx = 0 if cutlass.const_expr(share_qk_smem) else qs
        q_phase = (i % 2) if cutlass.const_expr(share_qk_smem) else ((i // q_stages) % 2)
        g_qwait = (
            (cute.arch.make_warp_uniform(i * n_kt) if cutlass.const_expr(uniform_reg_free) else (i * n_kt))
            if cutlass.const_expr(do_epir and opt_loop and fast_desc)
            else g
        )
        wait_mbar(bars, q_full_base + q_bar_idx, q_phase, budget, sFails, sProgAll, wg, i, g_qwait, fast_wait, field)
        q_row = qs * row_group + ci
        if cutlass.const_expr(not q_smem):
            if q_half == 0:
                cute.autovec_copy(tSsQ_h[None, None, None, 0, q_row], tSrQ)
            else:
                cute.autovec_copy(tSsQ_h[None, None, None, 1, q_row], tSrQ)
            warpgroup.fence()
            if cutlass.const_expr(uniform_reg_free and lo32_loop):
                cute.arch.fence_view_async_shared()
                mb_qe = cute.arch.make_warp_uniform(cutlass.Int32(mb_base + 8 * (q_empty_base + q_bar_idx)))
                warp_release_elect_u32(mb_qe, byte_off=0)
            else:
                release_read(bars, q_empty_base + q_bar_idx, lane)

        if cutlass.const_expr(pv_fp16_flush != 0):
            for w in cutlass.range_constexpr(8):
                acc_o_i32[w, 0, 0] = cutlass.Int32(0)
            for i2 in cutlass.range_constexpr(2):
                acc_l_i32[i2, 0, 0] = cutlass.Int32(0)
            acc_l_f32.fill(0.0)
            if cutlass.const_expr(pv_smem_o):
                zero_so_f32(sO_f32, local, slot, 1)
            else:
                acc_o_f32.fill(0.0)
        else:
            acc_o.fill(0.0)
            if cutlass.const_expr(pv_f16_lo):
                for w in cutlass.range_constexpr(8):
                    acc_o_f16[w] = cutlass.Int32(0)
                acc_l_f32.fill(0.0)
                acc_l_f16_0[0] = cutlass.Int32(0)
                acc_l_f16_0[1] = cutlass.Int32(0)
            elif cutlass.const_expr(sum_f16):
                acc_l_f32.fill(0.0)
                acc_l_f16_0[0] = cutlass.Int32(0)
                acc_l_f16_0[1] = cutlass.Int32(0)
                if cutlass.const_expr(not sum_f16_single):
                    acc_l_f16_1[0] = cutlass.Int32(0)
                    acc_l_f16_1[1] = cutlass.Int32(0)
            else:
                acc_l.fill(0.0)

        done_b_i32 = cutlass.Int32(0)
        done_kv_i32 = cutlass.Int32(0)
        if cutlass.const_expr(preload_all_bias):
            done_b0, done_kv0 = wait_two_mbars(bars, b_full_base + s_kv, p_kv, kv_full_base + s_kv, p_kv)
            if not done_b0:
                cute.arch.mbarrier_wait(bars + b_full_base + s_kv, p_kv)
            load_fp16_bias_half_fast(acc_s_i32, sb_cur, 0)
            if not done_kv0:
                cute.arch.mbarrier_wait(bars + kv_full_base + s_kv, p_kv)
        elif cutlass.const_expr(early_trywait):
            if cutlass.const_expr(lo32_loop):
                done_b_i32, done_kv_i32 = mbar_try_wait_two_u32(
                    mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                )
            else:
                done_b0, done_kv0 = wait_two_mbars(bars, b_full_base + s_kv, p_kv, kv_full_base + s_kv, p_kv)
                done_b_i32 = cutlass.Int32(cutlass.select_(done_b0, 1, 0))
                done_kv_i32 = cutlass.Int32(cutlass.select_(done_kv0, 1, 0))
        elif cutlass.const_expr(preload_c0_mid):
            if cutlass.const_expr(lo32_loop):
                done_b0_i32, done_kv_i32 = mbar_try_wait_two_u32(
                    mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                )
                if done_b0_i32 == 0:
                    mbar_wait_u32(mb_cur, p_kv, byte_off=8 * b_full_base)
            else:
                done_b0, done_kv0 = wait_two_mbars(bars, b_full_base + s_kv, p_kv, kv_full_base + s_kv, p_kv)
                if not done_b0:
                    cute.arch.mbarrier_wait(bars + b_full_base + s_kv, p_kv)
                done_kv_i32 = cutlass.Int32(cutlass.select_(done_kv0, 1, 0))
            load_fp16_bias_half_fast(acc_s_i32, sb_cur, 0)
            done_b_i32 = cutlass.Int32(1)
        elif cutlass.const_expr(preload_c0_ebr):
            if cutlass.const_expr(lo32_loop):
                mb_b0 = mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur
                b_ph0 = p_kv if cutlass.const_expr(same_kv_b) else p_b
                if mbar_try_wait_u32(mb_b0, b_ph0, byte_off=8 * b_full_base) == 0:
                    mbar_wait_u32(mb_b0, b_ph0, byte_off=8 * b_full_base)
            else:
                bs_0 = s_kv if cutlass.const_expr(same_kv_b) else s_b
                b_ph0 = p_kv if cutlass.const_expr(same_kv_b) else p_b
                cute.arch.mbarrier_wait(bars + b_full_base + bs_0, b_ph0)
            load_fp16_bias_half_fast(acc_s_i32, sb_cur, 0)
            done_b_i32 = cutlass.Int32(1)
        elif cutlass.const_expr(htw_p0):
            if cutlass.const_expr(same_kv_b):
                done_b_i32, done_kv_i32 = mbar_try_wait_two_u32(
                    mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                )
                if done_b_i32 == 0:
                    mbar_wait_u32(mb_cur, p_kv, byte_off=8 * b_full_base)
            else:
                done_b_i32, done_kv_i32 = mbar_try_wait_two_sep_u32(
                    mb_b_cur, p_b, mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                )
                if done_b_i32 == 0:
                    mbar_wait_u32(mb_b_cur, p_b, byte_off=8 * b_full_base)
            load_fp16_bias_half_fast(acc_s_i32, sb_cur, 0)
            done_b_i32 = cutlass.Int32(1)

        for kt in cutlass.range(n_kt, unroll=1):
            s = s_kv if cutlass.const_expr(kv_stages in (3, 4) or fast_desc) else (g % kv_stages)
            kv_phase = p_kv if cutlass.const_expr(kv_stages in (3, 4) or fast_desc) else ((g // kv_stages) % 2)
            prev_s = prev_s_kv if cutlass.const_expr(kv_stages in (3, 4) or fast_desc) else ((g - 1) % kv_stages)
            st = s * row_group + ci

            if cutlass.const_expr(key_chunk == 128):
                bs_step = s_b if cutlass.const_expr(b_stages == 3) else (g % b_stages)
                b_phase = p_b if cutlass.const_expr(b_stages == 3) else ((g // b_stages) % 2)
                if cutlass.const_expr(fast_desc and fast_wait):
                    done_b, done_kv = wait_two_mbars(bars, b_full_base + bs_step, b_phase, kv_full_base + s, kv_phase)
                    if not done_b:
                        cute.arch.mbarrier_wait(bars + b_full_base + bs_step, b_phase)
                    load_fp16_bias_into_half(acc_s_i32, sBt_fp16, local, 0, q_half, bs_step, 128)
                    if not done_kv:
                        cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                else:
                    wait_mbar(bars, b_full_base + bs_step, b_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
                    load_fp16_bias_into_half(acc_s_i32, sBt_fp16, local, 0, q_half, bs_step, 128)
                    wait_mbar(bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
                warpgroup.fence()
                if cutlass.const_expr(fast_desc):
                    issue_qk_half_fast(acc_s_i32, tSrQ, dk_cur, 128)
                else:
                    issue_qk_half(qk_mma, acc_s, tSrQ, tSrK, 0, st, q_half, q_row, q_smem)
                if kt == 0:
                    warpgroup.wait_group(0)
                    release_read(bars, b_empty_base + bs_step, lane)
                    softmax_init_neg_half_fp16(acc_s_i32, neg_m_h2, scale_log2, 128, shift=shift)
                    eval_p_half_sub_fp16(
                        acc_s_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0,
                        compute_max=False, interleave_quad=interleave_quad, pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                    )
                    warpgroup.fence()
                    if cutlass.const_expr(fast_desc):
                        issue_pv_half_fast(acc_o, tOrP, dv_cur, 4, acc_l, desc_ones0, desc_ones1)
                    else:
                        issue_pv_half(pv_mma, acc_o, tOrP, tOrV, 0, st, 4, sum_mma, acc_l, tLrOnes)
                    eval_p_half_sub_fp16(
                        acc_s_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1,
                        compute_max=False, interleave_quad=interleave_quad, pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                    )
                    warpgroup.wait_group(0)
                else:
                    if cutlass.const_expr(fast_desc):
                        issue_pv_half_fast(
                            acc_o, tOrP1, dv_prev + cutlass.Int64(4 * 64), 4, acc_l, desc_ones0, desc_ones1,
                        )
                    else:
                        issue_pv_half(
                            pv_mma, acc_o, tOrP1, tOrV, 4, prev_s * row_group + ci, 4, sum_mma, acc_l, tLrOnes,
                        )
                    warpgroup.wait_group(1)
                    release_read(bars, b_empty_base + bs_step, lane)
                    m_acc0 = eval_p_half_sub_fp16(
                        acc_s_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0,
                        compute_max=True, m_acc_init=thresh, interleave_quad=interleave_quad,
                        pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                    )
                    warpgroup.wait_group(0)
                    warp_release(bars, kv_empty_base + prev_s, lane)
                    if cute.arch.vote_any_sync(m_acc0 != cutlass.Int32(thresh)):
                        softmax_slow_half_sub_fp16(
                            acc_s_i32, tOrP, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2,
                            quad_pairs, 0, shift=shift, pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                        )
                    warpgroup.fence()
                    if cutlass.const_expr(fast_desc):
                        issue_pv_half_fast(acc_o, tOrP, dv_cur, 4, acc_l, desc_ones0, desc_ones1)
                    else:
                        issue_pv_half(pv_mma, acc_o, tOrP, tOrV, 0, st, 4, sum_mma, acc_l, tLrOnes)
                    m_acc1 = eval_p_half_sub_fp16(
                        acc_s_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1,
                        compute_max=True, m_acc_init=thresh, interleave_quad=interleave_quad,
                        pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                    )
                    warpgroup.wait_group(0)
                    if cute.arch.vote_any_sync(m_acc1 != cutlass.Int32(thresh)):
                        softmax_slow_half_sub_fp16(
                            acc_s_i32, tOrP1, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2,
                            quad_pairs, 1, shift=shift, pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                        )
            else:
                for c in cutlass.range_constexpr(chunks):
                    s_cur = acc_s if cutlass.const_expr(not dbl_s or c % 2 == 0) else acc_s1
                    s_cur_i32 = acc_s_i32 if cutlass.const_expr(not dbl_s or c % 2 == 0) else acc_s1_i32
                    s_nxt_i32 = acc_s1_i32 if cutlass.const_expr(not dbl_s or c % 2 == 0) else acc_s_i32
                    p_prev = tOrP1 if cutlass.const_expr(c % 2 == 0) else tOrP
                    p_cur = tOrP if cutlass.const_expr(c % 2 == 0) else tOrP1
                    bs_step = (s if cutlass.const_expr(same_kv_b) else s_b) if cutlass.const_expr(opt_loop) else (
                        s_b if cutlass.const_expr(bias_step_64 or b_stages == 3) else (g % b_stages)
                    )
                    b_phase = (kv_phase if cutlass.const_expr(same_kv_b) else p_b) if cutlass.const_expr(opt_loop) else (
                        p_b if cutlass.const_expr(bias_step_64 or b_stages == 3) else ((g // b_stages) % 2)
                    )
                    is_b_first = (c % b_chunks_per_step) == 0
                    is_b_last = (c % b_chunks_per_step) == (b_chunks_per_step - 1)
                    c_bias = (c % b_chunks_per_step) if cutlass.const_expr(bias_step_64) else c

                    if cutlass.const_expr(opt_loop):
                        if cutlass.const_expr(c == 0):
                            if cutlass.const_expr(early_trywait):
                                if done_b_i32 == 0:
                                    if cutlass.const_expr(lo32_loop):
                                        mbar_wait_u32(mb_cur, p_kv, byte_off=8 * b_full_base)
                                    else:
                                        cute.arch.mbarrier_wait(bars + b_full_base + bs_step, b_phase)
                                load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                if done_kv_i32 == 0:
                                    if cutlass.const_expr(lo32_loop):
                                        mbar_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                                    else:
                                        cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                            elif cutlass.const_expr(preload_c0_mid):
                                if done_b_i32 == 0:
                                    if cutlass.const_expr(lo32_loop):
                                        mbar_wait_u32(mb_cur, p_kv, byte_off=8 * b_full_base)
                                    else:
                                        cute.arch.mbarrier_wait(bars + b_full_base + bs_step, b_phase)
                                    load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                if done_kv_i32 == 0:
                                    if cutlass.const_expr(lo32_loop):
                                        mbar_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                                    else:
                                        cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                            elif cutlass.const_expr(preload_c0_ebr):
                                if cutlass.const_expr(lo32_loop):
                                    if mbar_try_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base) == 0:
                                        mbar_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                                else:
                                    cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                            elif cutlass.const_expr(htw_p0):
                                if done_b_i32 == 0:
                                    mbar_wait_u32(
                                        mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                        p_kv if cutlass.const_expr(same_kv_b) else p_b,
                                        byte_off=8 * b_full_base,
                                    )
                                    load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                if done_kv_i32 == 0:
                                    mbar_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                            elif cutlass.const_expr(not preload_all_bias):
                                if cutlass.const_expr(lo32_loop):
                                    if cutlass.const_expr(same_kv_b):
                                        done_b, done_kv = mbar_try_wait_two_u32(
                                            mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                                        )
                                        if done_b == 0:
                                            mbar_wait_u32(mb_cur, p_kv, byte_off=8 * b_full_base)
                                        load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                        if done_kv == 0:
                                            mbar_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                                    else:
                                        done_b, done_kv = mbar_try_wait_two_sep_u32(
                                            mb_b_cur, p_b, mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                                        )
                                        if done_b == 0:
                                            mbar_wait_u32(mb_b_cur, p_b, byte_off=8 * b_full_base)
                                        load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                        if done_kv == 0:
                                            mbar_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                                else:
                                    done_b, done_kv = wait_two_mbars(
                                        bars, b_full_base + bs_step, b_phase, kv_full_base + s, kv_phase,
                                    )
                                    if not done_b:
                                        cute.arch.mbarrier_wait(bars + b_full_base + bs_step, b_phase)
                                    load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                    if not done_kv:
                                        cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                        elif cutlass.const_expr(not preload_c1_bias):
                            load_fp16_bias_half_fast(s_cur_i32, sb_cur, c)
                    elif cutlass.const_expr(c == 0 or (bias_step_64 and is_b_first)):
                        if cutlass.const_expr(c == 0):
                            if cutlass.const_expr(fast_desc and fast_wait):
                                done_b, done_kv = wait_two_mbars(
                                    bars, b_full_base + bs_step, b_phase, kv_full_base + s, kv_phase,
                                )
                                if not done_b:
                                    cute.arch.mbarrier_wait(bars + b_full_base + bs_step, b_phase)
                                load_fp16_bias_into_half(s_cur_i32, sBt_fp16, local, c_bias, q_half, bs_step, key_chunk)
                                if not done_kv:
                                    cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                            else:
                                wait_mbar(
                                    bars, b_full_base + bs_step, b_phase, budget, sFails, sProgAll,
                                    wg, i, g, fast_wait, field,
                                )
                                load_fp16_bias_into_half(s_cur_i32, sBt_fp16, local, c_bias, q_half, bs_step, key_chunk)
                                wait_mbar(
                                    bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll,
                                    wg, i, g, fast_wait, field,
                                )
                        else:
                            wait_mbar(bars, b_full_base + bs_step, b_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
                            load_fp16_bias_into_half(s_cur_i32, sBt_fp16, local, c_bias, q_half, bs_step, key_chunk)
                    elif cutlass.const_expr(not dbl_s):
                        load_fp16_bias_into_half(s_cur_i32, sBt_fp16, local, c_bias, q_half, bs_step, key_chunk)

                    if cutlass.const_expr(ping_pong):
                        if cutlass.const_expr(c == 0):
                            if not (kt == 0 and q_half == 0):
                                named_bar_sync_reg(bar_wait, pp_threads)
                        else:
                            named_bar_sync_reg(bar_wait, pp_threads)
                    elif cutlass.const_expr(ping_pong_v2):
                        if cutlass.const_expr(c == 0):
                            if q_half == 0:
                                if i > 0 or kt > 0:
                                    named_bar_sync_imm(BAR_PP_1, pp_threads)
                            else:
                                named_bar_sync_imm(BAR_PP_0, pp_threads)
                        else:
                            if q_half == 0:
                                named_bar_sync_imm(BAR_PP_1, pp_threads)
                            else:
                                named_bar_sync_imm(BAR_PP_0, pp_threads)
                    elif cutlass.const_expr(init_stagger and c == 0):
                        if kt == 0 and q_half != 0:
                            named_bar_sync_reg(bar_stg, pp_threads)

                    warpgroup.fence()
                    if cutlass.const_expr(fast_desc and key_chunk == 64):
                        if cutlass.const_expr(lo32_loop):
                            issue_qk_half_lo(
                                s_cur_i32, tSrQ, dk_cur_lo, desc_hi, key_chunk, lo_off=c * 0x100,
                            )
                        else:
                            issue_qk_half_fast(s_cur_i32, tSrQ, dk_cur + cutlass.Int64(c * 0x100), key_chunk)
                    else:
                        issue_qk_half(qk_mma, s_cur, tSrQ, tSrK, c, st, q_half, q_row, q_smem)

                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            if cutlass.const_expr(ping_pong):
                                named_bar_arrive_reg(bar_arv, pp_threads)
                            warpgroup.wait_group(0)
                            if cutlass.const_expr(ping_pong_v2):
                                if q_half == 0:
                                    named_bar_arrive_imm(BAR_PP_0, pp_threads)
                                else:
                                    named_bar_arrive_imm(BAR_PP_1, pp_threads)
                            if cutlass.const_expr((not opt_loop) and bias_step_64 and is_b_last):
                                release_read(bars, b_empty_base + bs_step, lane)
                            if cutlass.const_expr(dbl_s):
                                load_fp16_bias_into_half(s_nxt_i32, sBt_fp16, local, 1, q_half, bs_step, key_chunk)
                            if cutlass.const_expr(opt_loop and preload_any):
                                if cutlass.const_expr(bias_step_64):
                                    done_b_i32 = mbar_try_wait_u32(mb_b_cur, p_b, byte_off=8 * (b_full_base + 1))
                                softmax_init_neg_half_fp16(s_cur_i32, neg_m_h2, scale_log2, 64, shift=shift)
                                scale_and_vmax_into_p_half_64(
                                    s_cur_i32, p_cur, neg_m_h2, scale_h2, thresh, compute_max=False,
                                    spec_mufu=spec_mufu, spec_mufu_lr=spec_mufu_lr, split_mufu=split_mufu,
                                    split_mufu_v4=split_mufu_v4, sched_barrier=mufu_sched_barrier,
                                )
                                if cutlass.const_expr(bias_step_64):
                                    if done_b_i32 == 0:
                                        mbar_wait_u32(mb_b_cur, p_b, byte_off=8 * (b_full_base + 1))
                                load_fp16_bias_half_fast(s_cur_i32, sb_cur, 1)
                                if cutlass.const_expr(mid_b_rel):
                                    if cutlass.const_expr(late_b_tw):
                                        exp2_inplace_sub_smu3_half_64(
                                            p_cur, 0, quad_pairs=quad_pairs,
                                            do_fence_rel=True,
                                            mb_b_rel=mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                            lane=lane,
                                            b_empty_base=b_empty_base,
                                            early_eb=early_eb,
                                            use_elect=uniform_reg_free,
                                            sched_barrier=mufu_sched_barrier,
                                            rel_b_pair=bias_step_64,
                                            split_mufu_v4=split_mufu_v4,
                                        )
                                        if cutlass.const_expr(init_stagger):
                                            if q_half == 0:
                                                named_bar_arrive_reg(bar_stg, pp_threads)
                                        exp2_inplace_sub_smu3_half_64(
                                            p_cur, 1, quad_pairs=quad_pairs, early_eb=early_eb,
                                            sched_barrier=mufu_sched_barrier,
                                            split_mufu_v4=split_mufu_v4,
                                        )
                                    else:
                                        if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                            exp2_inplace_sub_smu3_half_64(p_cur, 0, quad_pairs=quad_pairs)
                                        elif cutlass.const_expr(spec_mufu_lr):
                                            exp2_inplace_sub_smu2_half_64(p_cur, 0)
                                        else:
                                            exp2_inplace_sub_half_64(
                                                p_cur, quad_pairs, 0, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                                quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                            )
                                        release_read_u32(
                                            mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                            lane,
                                            byte_off=8 * b_empty_base,
                                        )
                                        if cutlass.const_expr(init_stagger):
                                            if q_half == 0:
                                                named_bar_arrive_reg(bar_stg, pp_threads)
                                        if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                            exp2_inplace_sub_smu3_half_64(p_cur, 1, quad_pairs=quad_pairs)
                                        elif cutlass.const_expr(spec_mufu_lr):
                                            exp2_inplace_sub_smu2_half_64(p_cur, 1)
                                        else:
                                            exp2_inplace_sub_half_64(
                                                p_cur, quad_pairs, 1, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                                quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                            )
                                elif cutlass.const_expr(spec_mufu or spec_mufu_lr):
                                    if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                        exp2_inplace_sub_smu3_half_64(p_cur, 0, quad_pairs=quad_pairs)
                                    elif cutlass.const_expr(spec_mufu_lr):
                                        exp2_inplace_sub_smu2_half_64(p_cur, 0)
                                    else:
                                        exp2_inplace_sub_spec_mufu_half_64(p_cur, 0)
                                    if cutlass.const_expr(early_b_rel):
                                        cute.arch.fence_view_async_shared()
                                    if cutlass.const_expr(init_stagger):
                                        if q_half == 0:
                                            named_bar_arrive_reg(bar_stg, pp_threads)
                                    if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                        exp2_inplace_sub_smu3_half_64(p_cur, 1, quad_pairs=quad_pairs)
                                    elif cutlass.const_expr(spec_mufu_lr):
                                        exp2_inplace_sub_smu2_half_64(p_cur, 1)
                                    else:
                                        exp2_inplace_sub_spec_mufu_half_64(p_cur, 1)
                                else:
                                    if cutlass.const_expr(early_b_rel):
                                        cute.arch.fence_view_async_shared()
                                    if cutlass.const_expr(init_stagger):
                                        if q_half == 0:
                                            named_bar_arrive_reg(bar_stg, pp_threads)
                                    exp2_inplace_half_64(
                                        p_cur, quad_pairs, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                        quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                    )
                                if cutlass.const_expr(early_b_rel and not mid_b_rel):
                                    warp_release_u32(
                                        mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                        lane,
                                        byte_off=8 * b_empty_base,
                                    )
                            else:
                                softmax_init_half_fp16(
                                    s_cur_i32, p_cur, neg_m_h2, None, scale_h2, scale_log2,
                                    quad_pairs, 0, key_chunk, interleave_quad, shift=shift,
                                    pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                                )
                        else:
                            if cutlass.const_expr(fast_desc):
                                if cutlass.const_expr(lo32_loop):
                                    issue_pv_half_lo(
                                        acc_o, p_prev, dv_prev_lo, desc_hi, pv_kblocks, acc_l, desc_ones0, desc_ones1,
                                        lo_off=pv_kblocks * (chunks - 1) * 64, pv_sum_intlv=pv_sum_intlv,
                                        sum_f16=sum_f16,
                                        acc_l_f16=acc_l_f16_0 if cutlass.const_expr(pv_f16_lo or sum_f16_single) else acc_l_f16_1,
                                        pv_f16_lo=pv_f16_lo, acc_o_f16=acc_o_f16, reset_o=False,
                                        reset_l=not sum_f16_single,
                                    )
                                else:
                                    issue_pv_half_fast(
                                        acc_o, p_prev, dv_prev + cutlass.Int64(pv_kblocks * (chunks - 1) * 64),
                                        pv_kblocks, acc_l, desc_ones0, desc_ones1,
                                    )
                            else:
                                issue_pv_half(
                                    pv_mma, acc_o, p_prev, tOrV, pv_kblocks * (chunks - 1),
                                    prev_s * row_group + ci, pv_kblocks, sum_mma, acc_l, tLrOnes,
                                )
                            if cutlass.const_expr(ping_pong):
                                named_bar_arrive_reg(bar_arv, pp_threads)
                            warpgroup.wait_group(1)
                            if cutlass.const_expr(ping_pong_v2):
                                if q_half == 0:
                                    named_bar_arrive_imm(BAR_PP_0, pp_threads)
                                else:
                                    named_bar_arrive_imm(BAR_PP_1, pp_threads)
                            if cutlass.const_expr(sum_f16 and not pv_f16_lo and not sum_f16_single):
                                acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
                                acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
                            if cutlass.const_expr(dbl_s):
                                load_fp16_bias_into_half(s_nxt_i32, sBt_fp16, local, 1, q_half, bs_step, key_chunk)
                            if cutlass.const_expr(opt_loop and preload_any):
                                if cutlass.const_expr(bias_step_64):
                                    done_b_i32 = mbar_try_wait_u32(mb_b_cur, p_b, byte_off=8 * (b_full_base + 1))
                                m_acc0 = scale_and_vmax_into_p_half_64(
                                    s_cur_i32, p_cur, neg_m_h2, scale_h2, thresh, compute_max=True,
                                    interleave_vmax=interleave_vmax, spec_mufu=spec_mufu,
                                    spec_mufu_lr=spec_mufu_lr, split_mufu=split_mufu,
                                    split_mufu_v4=split_mufu_v4, sched_barrier=mufu_sched_barrier,
                                )
                                if cute.arch.vote_any_sync(m_acc0 != cutlass.Int32(thresh)):
                                    warpgroup.wait_group(0)
                                    if cutlass.const_expr(pv_f16_lo):
                                        flush_acc_o_f16_to_f32(acc_o_f16, acc_o, zero=True)
                                        acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
                                        acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
                                        acc_l_f16_0[0] = cutlass.Int32(0)
                                        acc_l_f16_0[1] = cutlass.Int32(0)
                                    elif cutlass.const_expr(sum_f16_single):
                                        acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
                                        acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
                                        acc_l_f16_0[0] = cutlass.Int32(0)
                                        acc_l_f16_0[1] = cutlass.Int32(0)
                                    elif cutlass.const_expr(sum_f16):
                                        acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_1[0])
                                        acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_1[1])
                                        acc_l_f16_1[0] = cutlass.Int32(0)
                                        acc_l_f16_1[1] = cutlass.Int32(0)
                                    softmax_slow_rescale_zs_half_64(
                                        s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2,
                                        shift=shift, spec_mufu=spec_mufu or spec_mufu_lr,
                                        sum_f16=sum_f16, acc_l_f32=acc_l_f32,
                                    )
                                if cutlass.const_expr(bias_step_64):
                                    if done_b_i32 == 0:
                                        mbar_wait_u32(mb_b_cur, p_b, byte_off=8 * (b_full_base + 1))
                                load_fp16_bias_half_fast(s_cur_i32, sb_cur, 1)
                                if cutlass.const_expr(mid_b_rel):
                                    if cutlass.const_expr(late_b_tw):
                                        exp2_inplace_sub_smu3_half_64(
                                            p_cur, 0, quad_pairs=quad_pairs,
                                            do_fence_rel=True,
                                            mb_b_rel=mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                            lane=lane,
                                            b_empty_base=b_empty_base,
                                            early_eb=early_eb,
                                            use_elect=uniform_reg_free,
                                            sched_barrier=mufu_sched_barrier,
                                            rel_b_pair=bias_step_64,
                                            split_mufu_v4=split_mufu_v4,
                                        )
                                        exp2_inplace_sub_smu3_half_64(
                                            p_cur, 1, quad_pairs=quad_pairs, early_eb=early_eb,
                                            sched_barrier=mufu_sched_barrier,
                                            split_mufu_v4=split_mufu_v4,
                                        )
                                    else:
                                        if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                            exp2_inplace_sub_smu3_half_64(p_cur, 0, quad_pairs=quad_pairs)
                                        elif cutlass.const_expr(spec_mufu_lr):
                                            exp2_inplace_sub_smu2_half_64(p_cur, 0)
                                        else:
                                            exp2_inplace_sub_half_64(
                                                p_cur, quad_pairs, 0, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                                quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                            )
                                        release_read_u32(
                                            mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                            lane,
                                            byte_off=8 * b_empty_base,
                                        )
                                        if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                            exp2_inplace_sub_smu3_half_64(p_cur, 1, quad_pairs=quad_pairs)
                                        elif cutlass.const_expr(spec_mufu_lr):
                                            exp2_inplace_sub_smu2_half_64(p_cur, 1)
                                        else:
                                            exp2_inplace_sub_half_64(
                                                p_cur, quad_pairs, 1, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                                quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                            )
                                elif cutlass.const_expr(spec_mufu or spec_mufu_lr):
                                    if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                        exp2_inplace_sub_smu3_half_64(p_cur, 0, quad_pairs=quad_pairs)
                                    elif cutlass.const_expr(spec_mufu_lr):
                                        exp2_inplace_sub_smu2_half_64(p_cur, 0)
                                    else:
                                        exp2_inplace_sub_spec_mufu_half_64(p_cur, 0)
                                    if cutlass.const_expr(early_b_rel):
                                        cute.arch.fence_view_async_shared()
                                    if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                        exp2_inplace_sub_smu3_half_64(p_cur, 1, quad_pairs=quad_pairs)
                                    elif cutlass.const_expr(spec_mufu_lr):
                                        exp2_inplace_sub_smu2_half_64(p_cur, 1)
                                    else:
                                        exp2_inplace_sub_spec_mufu_half_64(p_cur, 1)
                                else:
                                    if cutlass.const_expr(early_b_rel):
                                        cute.arch.fence_view_async_shared()
                                    exp2_inplace_half_64(
                                        p_cur, quad_pairs, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                        quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                    )
                                if cutlass.const_expr(early_b_rel and not mid_b_rel):
                                    warp_release_u32(
                                        mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                        lane,
                                        byte_off=8 * b_empty_base,
                                    )
                            else:
                                m_acc0 = eval_p_half_fp16(
                                    s_cur_i32, p_cur, neg_m_h2, scale_h2, quad_pairs, 0, key_chunk,
                                    compute_max=True, m_acc_init=thresh, interleave_quad=interleave_quad,
                                    pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                                )
                                if cutlass.const_expr(no_dep0):
                                    if cutlass.const_expr(bias_step_64 and is_b_last):
                                        release_read(bars, b_empty_base + bs_step, lane)
                                    if cute.arch.vote_any_sync(m_acc0 != cutlass.Int32(thresh)):
                                        warpgroup.wait_group(0)
                                        softmax_slow_half_fp16(
                                            s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, None,
                                            scale_h2, scale_log2, quad_pairs, 0, key_chunk,
                                            shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                            acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                            acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=slot,
                                            pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                                        )
                                else:
                                    warpgroup.wait_group(0)
                                    warp_release(bars, kv_empty_base + prev_s, lane)
                                    if cutlass.const_expr(pv_fp16_flush != 0):
                                        flush_acc_l_fp16(acc_l_i32, acc_l_f32, 1)
                                        if cutlass.const_expr(pv_fp16_flush == 1):
                                            flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, slot, 1, pv_smem_o)
                                        else:
                                            if (kt & 1) == 0:
                                                flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, slot, 1, pv_smem_o)
                                    if cutlass.const_expr(bias_step_64 and is_b_last):
                                        release_read(bars, b_empty_base + bs_step, lane)
                                    if cute.arch.vote_any_sync(m_acc0 != cutlass.Int32(thresh)):
                                        softmax_slow_half_fp16(
                                            s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, None,
                                            scale_h2, scale_log2, quad_pairs, 0, key_chunk,
                                            shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                            acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                            acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=slot,
                                            pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                                        )
                    else:
                        if cutlass.const_expr(no_dep0 and pv_fp16_flush != 0 and c == 1):
                            if kt > 0:
                                warpgroup.wait_group(1)
                                warp_release(bars, kv_empty_base + prev_s, lane)
                                flush_acc_l_fp16(acc_l_i32, acc_l_f32, 1)
                                if cutlass.const_expr(pv_fp16_flush == 1):
                                    flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, slot, 1, pv_smem_o)
                                else:
                                    if (kt & 1) == 0:
                                        flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, slot, 1, pv_smem_o)
                                warpgroup.fence()
                        elif cutlass.const_expr(pv_f16_lo and c == 1):
                            if kt > 0:
                                warpgroup.wait_group(1)
                                warp_release_elect_u32(mb_prev, byte_off=8 * kv_empty_base)
                                flush_acc_o_f16_to_f32(acc_o_f16, acc_o, zero=False)
                                acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
                                acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
                                warpgroup.fence()
                        elif cutlass.const_expr(sum_f16_single and c == 1):
                            if kt > 0:
                                warpgroup.wait_group(1)
                                if cutlass.const_expr(lo32_loop and uniform_reg_free):
                                    warp_release_elect_u32(mb_prev, byte_off=8 * kv_empty_base)
                                elif cutlass.const_expr(lo32_loop):
                                    warp_release_u32(mb_prev, lane, byte_off=8 * kv_empty_base)
                                else:
                                    warp_release(bars, kv_empty_base + prev_s, lane)
                                acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
                                acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
                                warpgroup.fence()
                        if cutlass.const_expr(fast_desc):
                            if cutlass.const_expr(lo32_loop):
                                issue_pv_half_lo(
                                    acc_o, p_prev, dv_cur_lo, desc_hi, pv_kblocks, acc_l, desc_ones0, desc_ones1,
                                    lo_off=pv_kblocks * (c - 1) * 64, pv_sum_intlv=pv_sum_intlv,
                                    sum_f16=sum_f16, acc_l_f16=acc_l_f16_0,
                                    pv_f16_lo=pv_f16_lo, acc_o_f16=acc_o_f16, reset_o=True, reset_l=True,
                                )
                            else:
                                issue_pv_half_fast(
                                    acc_o, p_prev, dv_cur + cutlass.Int64(pv_kblocks * (c - 1) * 64),
                                    pv_kblocks, acc_l, desc_ones0, desc_ones1,
                                )
                        else:
                            issue_pv_half(
                                pv_mma, acc_o, p_prev, tOrV, pv_kblocks * (c - 1), st, pv_kblocks,
                                sum_mma, acc_l, tLrOnes,
                            )
                        if cutlass.const_expr(ping_pong):
                            named_bar_arrive_reg(bar_arv, pp_threads)
                        if cutlass.const_expr(opt_loop and not early_b_rel):
                            if cutlass.const_expr(lo32_loop):
                                release_read_u32(
                                    mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                    lane,
                                    byte_off=8 * b_empty_base,
                                )
                            else:
                                release_read(bars, b_empty_base + bs_step, lane)
                        warpgroup.wait_group(1)
                        if cutlass.const_expr(ping_pong_v2):
                            if q_half == 0:
                                named_bar_arrive_imm(BAR_PP_0, pp_threads)
                            else:
                                named_bar_arrive_imm(BAR_PP_1, pp_threads)
                        if cutlass.const_expr(
                            no_dep0 and pv_fp16_flush == 0 and not pv_f16_lo and not sum_f16_single and c == 1
                        ):
                            if cutlass.const_expr(sep_k_stages):
                                cute.arch.sync_warp()
                                if lane == 0:
                                    mbar_arrive_u32(mb_b_cur, byte_off=8 * k_empty_base)
                                    if kt > 0:
                                        mbar_arrive_u32(mb_prev, byte_off=8 * kv_empty_base)
                            else:
                                if kt > 0:
                                    if cutlass.const_expr(lo32_loop and uniform_reg_free):
                                        warp_release_elect_u32(mb_prev, byte_off=8 * kv_empty_base)
                                    elif cutlass.const_expr(lo32_loop):
                                        warp_release_u32(mb_prev, lane, byte_off=8 * kv_empty_base)
                                    else:
                                        warp_release(bars, kv_empty_base + prev_s, lane)
                        if cutlass.const_expr(sum_f16 and not pv_f16_lo and not sum_f16_single):
                            acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_1[0])
                            acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_1[1])
                        if cutlass.const_expr(dbl_s and c < chunks - 1):
                            load_fp16_bias_into_half(s_nxt_i32, sBt_fp16, local, c + 1, q_half, bs_step, key_chunk)
                        if cutlass.const_expr(opt_loop and preload_any):
                            m_acc_c = scale_and_vmax_into_p_half_64(
                                s_cur_i32, p_cur, neg_m_h2, scale_h2, thresh, compute_max=True,
                                interleave_vmax=interleave_vmax, spec_mufu=spec_mufu,
                                spec_mufu_lr=spec_mufu_lr, split_mufu=split_mufu,
                                split_mufu_v4=split_mufu_v4, sched_barrier=mufu_sched_barrier,
                            )
                            if cutlass.const_expr(early_b_rel):
                                (
                                    prev_s_kv, s_kv, p_kv,
                                    dk_cur, dv_cur, dv_prev,
                                    dk_cur_lo, dv_cur_lo, dv_prev_lo,
                                    mb_cur, mb_prev, sb_cur,
                                    s_b, p_b, mb_b_cur,
                                ) = advance_sq_stage(
                                    prev_s_kv, s_kv, p_kv,
                                    dk_base, dk_cur, dv_base, dv_cur, dv_prev,
                                    dk_base_lo, dk_cur_lo, dv_base_lo, dv_cur_lo, dv_prev_lo,
                                    mb_base, mb_cur, mb_prev, sb_base, sb_cur,
                                    kv_stages, stage_stride_16b, fast_desc, opt_loop, lo32_loop,
                                    s_b=s_b, p_b=p_b, mb_b_cur=mb_b_cur, mb_b_xor=mb_b_xor,
                                    sb_xor=sb_xor, b_stages=b_stages, sep_k_stages=sep_k_stages,
                                    uniform_reg_free=uniform_reg_free, bias_step_64=bias_step_64,
                                )
                            if cute.arch.vote_any_sync(m_acc_c != cutlass.Int32(thresh)):
                                warpgroup.wait_group(0)
                                if cutlass.const_expr(pv_f16_lo):
                                    flush_acc_o_f16_to_f32(acc_o_f16, acc_o, zero=True)
                                    acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
                                    acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
                                    acc_l_f16_0[0] = cutlass.Int32(0)
                                    acc_l_f16_0[1] = cutlass.Int32(0)
                                elif cutlass.const_expr(sum_f16):
                                    acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
                                    acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
                                    acc_l_f16_0[0] = cutlass.Int32(0)
                                    acc_l_f16_0[1] = cutlass.Int32(0)
                                softmax_slow_rescale_zs_half_64(
                                    s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2,
                                    shift=shift, spec_mufu=spec_mufu or spec_mufu_lr,
                                    sum_f16=sum_f16, acc_l_f32=acc_l_f32,
                                )
                            if cutlass.const_expr(preload_all_bias):
                                (
                                    prev_s_kv, s_kv, p_kv,
                                    dk_cur, dv_cur, dv_prev,
                                    dk_cur_lo, dv_cur_lo, dv_prev_lo,
                                    mb_cur, mb_prev, sb_cur,
                                    s_b, p_b, mb_b_cur,
                                ) = advance_sq_stage(
                                    prev_s_kv, s_kv, p_kv,
                                    dk_base, dk_cur, dv_base, dv_cur, dv_prev,
                                    dk_base_lo, dk_cur_lo, dv_base_lo, dv_cur_lo, dv_prev_lo,
                                    mb_base, mb_cur, mb_prev, sb_base, sb_cur,
                                    kv_stages, stage_stride_16b, fast_desc, opt_loop, lo32_loop,
                                    s_b=s_b, p_b=p_b, mb_b_cur=mb_b_cur, mb_b_xor=mb_b_xor,
                                    sb_xor=sb_xor, b_stages=b_stages, sep_k_stages=sep_k_stages,
                                )
                                need_wait_kv = cutlass.Int32(0)
                                if kt + 1 < n_kt:
                                    done_b_n, done_kv_n = wait_two_mbars(
                                        bars, b_full_base + s_kv, p_kv, kv_full_base + s_kv, p_kv,
                                    )
                                    if not done_b_n:
                                        cute.arch.mbarrier_wait(bars + b_full_base + s_kv, p_kv)
                                    load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                    if not done_kv_n:
                                        need_wait_kv = cutlass.Int32(1)
                                exp2_inplace_half_64(
                                    p_cur, quad_pairs, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                    quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                )
                                if need_wait_kv != 0:
                                    cute.arch.mbarrier_wait(bars + kv_full_base + s_kv, p_kv)
                            elif cutlass.const_expr(early_trywait):
                                (
                                    prev_s_kv, s_kv, p_kv,
                                    dk_cur, dv_cur, dv_prev,
                                    dk_cur_lo, dv_cur_lo, dv_prev_lo,
                                    mb_cur, mb_prev, sb_cur,
                                    s_b, p_b, mb_b_cur,
                                ) = advance_sq_stage(
                                    prev_s_kv, s_kv, p_kv,
                                    dk_base, dk_cur, dv_base, dv_cur, dv_prev,
                                    dk_base_lo, dk_cur_lo, dv_base_lo, dv_cur_lo, dv_prev_lo,
                                    mb_base, mb_cur, mb_prev, sb_base, sb_cur,
                                    kv_stages, stage_stride_16b, fast_desc, opt_loop, lo32_loop,
                                    s_b=s_b, p_b=p_b, mb_b_cur=mb_b_cur, mb_b_xor=mb_b_xor,
                                    sb_xor=sb_xor, b_stages=b_stages, sep_k_stages=sep_k_stages,
                                )
                                exp2_inplace_sub_half_64(
                                    p_cur, quad_pairs, 0, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                    quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                )
                                if cutlass.const_expr(lo32_loop):
                                    done_b_i32, done_kv_i32 = mbar_try_wait_two_u32(
                                        mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                                    )
                                else:
                                    done_b_n, done_kv_n = wait_two_mbars(
                                        bars, b_full_base + s_kv, p_kv, kv_full_base + s_kv, p_kv,
                                    )
                                    done_b_i32 = cutlass.Int32(cutlass.select_(done_b_n, 1, 0))
                                    done_kv_i32 = cutlass.Int32(cutlass.select_(done_kv_n, 1, 0))
                                exp2_inplace_sub_half_64(
                                    p_cur, quad_pairs, 1, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                    quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                )
                            elif cutlass.const_expr(preload_c0_mid):
                                (
                                    prev_s_kv, s_kv, p_kv,
                                    dk_cur, dv_cur, dv_prev,
                                    dk_cur_lo, dv_cur_lo, dv_prev_lo,
                                    mb_cur, mb_prev, sb_cur,
                                    s_b, p_b, mb_b_cur,
                                ) = advance_sq_stage(
                                    prev_s_kv, s_kv, p_kv,
                                    dk_base, dk_cur, dv_base, dv_cur, dv_prev,
                                    dk_base_lo, dk_cur_lo, dv_base_lo, dv_cur_lo, dv_prev_lo,
                                    mb_base, mb_cur, mb_prev, sb_base, sb_cur,
                                    kv_stages, stage_stride_16b, fast_desc, opt_loop, lo32_loop,
                                    s_b=s_b, p_b=p_b, mb_b_cur=mb_b_cur, mb_b_xor=mb_b_xor,
                                    sb_xor=sb_xor, b_stages=b_stages, sep_k_stages=sep_k_stages,
                                )
                                if cutlass.const_expr(lo32_loop):
                                    done_b_i32, done_kv_i32 = mbar_try_wait_two_u32(
                                        mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                                    )
                                else:
                                    done_b_n, done_kv_n = wait_two_mbars(
                                        bars, b_full_base + s_kv, p_kv, kv_full_base + s_kv, p_kv,
                                    )
                                    done_b_i32 = cutlass.Int32(cutlass.select_(done_b_n, 1, 0))
                                    done_kv_i32 = cutlass.Int32(cutlass.select_(done_kv_n, 1, 0))
                                exp2_inplace_sub_half_64(
                                    p_cur, quad_pairs, 0, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                    quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                )
                                if done_b_i32 != 0:
                                    load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                exp2_inplace_sub_half_64(
                                    p_cur, quad_pairs, 1, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                    quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                )
                            elif cutlass.const_expr(preload_c0_ebr):
                                mb_b_n = mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur
                                b_ph_n = p_kv if cutlass.const_expr(same_kv_b) else p_b
                                bs_n = s_kv if cutlass.const_expr(same_kv_b) else s_b
                                if kt + 1 < n_kt:
                                    if cutlass.const_expr(lo32_loop):
                                        if mbar_try_wait_u32(mb_b_n, b_ph_n, byte_off=8 * b_full_base) == 0:
                                            mbar_wait_u32(mb_b_n, b_ph_n, byte_off=8 * b_full_base)
                                    else:
                                        cute.arch.mbarrier_wait(bars + b_full_base + bs_n, b_ph_n)
                                    load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                exp2_inplace_half_64(
                                    p_cur, quad_pairs, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                    quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                )
                            elif cutlass.const_expr(htw_p0):
                                if cutlass.const_expr(late_b_tw):
                                    done_b_i32 = exp2_inplace_sub_smu3_half_64(
                                        p_cur, 0, quad_pairs=quad_pairs,
                                        do_late_tw=True,
                                        mb_b_tw=mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                        b_ph_tw=p_kv if cutlass.const_expr(same_kv_b) else p_b,
                                        b_full_base=b_full_base,
                                        early_eb=early_eb,
                                        sched_barrier=mufu_sched_barrier,
                                        split_mufu_v4=split_mufu_v4,
                                    )
                                    if done_b_i32 != 0:
                                        load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                    done_kv_i32 = mbar_try_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                                    exp2_inplace_sub_smu3_half_64(
                                        p_cur, 1, quad_pairs=quad_pairs, early_eb=early_eb,
                                        sched_barrier=mufu_sched_barrier,
                                        split_mufu_v4=split_mufu_v4,
                                    )
                                else:
                                    if cutlass.const_expr(split_kv_tw):
                                        done_b_i32 = mbar_try_wait_u32(
                                            mb_cur if cutlass.const_expr(same_kv_b) else mb_b_cur,
                                            p_kv if cutlass.const_expr(same_kv_b) else p_b,
                                            byte_off=8 * b_full_base,
                                        )
                                    elif cutlass.const_expr(same_kv_b):
                                        done_b_i32, done_kv_i32 = mbar_try_wait_two_u32(
                                            mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                                        )
                                    else:
                                        done_b_i32, done_kv_i32 = mbar_try_wait_two_sep_u32(
                                            mb_b_cur, p_b, mb_cur, p_kv, off0=8 * b_full_base, off1=8 * kv_full_base,
                                        )
                                    if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                        exp2_inplace_sub_smu3_half_64(p_cur, 0, quad_pairs=quad_pairs)
                                    elif cutlass.const_expr(spec_mufu_lr):
                                        exp2_inplace_sub_smu2_half_64(p_cur, 0)
                                    elif cutlass.const_expr(spec_mufu):
                                        exp2_inplace_sub_spec_mufu_half_64(p_cur, 0)
                                    else:
                                        exp2_inplace_sub_half_64(
                                            p_cur, quad_pairs, 0, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                            quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                        )
                                    if done_b_i32 != 0:
                                        load_fp16_bias_half_fast(s_cur_i32, sb_cur, 0)
                                    if cutlass.const_expr(split_kv_tw):
                                        done_kv_i32 = mbar_try_wait_u32(mb_cur, p_kv, byte_off=8 * kv_full_base)
                                    if cutlass.const_expr(spec_mufu_lr and split_mufu):
                                        exp2_inplace_sub_smu3_half_64(p_cur, 1, quad_pairs=quad_pairs)
                                    elif cutlass.const_expr(spec_mufu_lr):
                                        exp2_inplace_sub_smu2_half_64(p_cur, 1)
                                    elif cutlass.const_expr(spec_mufu):
                                        exp2_inplace_sub_spec_mufu_half_64(p_cur, 1)
                                    else:
                                        exp2_inplace_sub_half_64(
                                            p_cur, quad_pairs, 1, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                            quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                        )
                            elif cutlass.const_expr(spec_mufu_lr and split_mufu):
                                exp2_inplace_sub_smu3_half_64(p_cur, 0, quad_pairs=quad_pairs)
                                exp2_inplace_sub_smu3_half_64(p_cur, 1, quad_pairs=quad_pairs)
                            elif cutlass.const_expr(spec_mufu_lr):
                                exp2_inplace_sub_smu2_half_64(p_cur, 0)
                                exp2_inplace_sub_smu2_half_64(p_cur, 1)
                            elif cutlass.const_expr(spec_mufu):
                                exp2_inplace_sub_spec_mufu_half_64(p_cur, 0)
                                exp2_inplace_sub_spec_mufu_half_64(p_cur, 1)
                            else:
                                exp2_inplace_half_64(
                                    p_cur, quad_pairs, interleave_quad=interleave_quad, quad_iadd3=quad_iadd3,
                                    quad_iadd3_imm=quad_iadd3_imm, c_c2=c_c2,
                                )
                        else:
                            m_acc_c = eval_p_half_fp16(
                                s_cur_i32, p_cur, neg_m_h2, scale_h2, quad_pairs, 0, key_chunk,
                                compute_max=True, m_acc_init=thresh, interleave_quad=interleave_quad,
                                pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                            )
                            if cutlass.const_expr(no_dep0):
                                if cute.arch.vote_any_sync(m_acc_c != cutlass.Int32(thresh)):
                                    warpgroup.wait_group(0)
                                    softmax_slow_half_fp16(
                                        s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, None,
                                        scale_h2, scale_log2, quad_pairs, 0, key_chunk,
                                        shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                        acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                        acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=slot,
                                        pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                                    )
                                if cutlass.const_expr((not opt_loop) and (c == chunks - 1 or (bias_step_64 and is_b_last))):
                                    release_read(bars, b_empty_base + bs_step, lane)
                            else:
                                warpgroup.wait_group(0)
                                if cutlass.const_expr(c == chunks - 1 or (bias_step_64 and is_b_last)):
                                    release_read(bars, b_empty_base + bs_step, lane)
                                if cute.arch.vote_any_sync(m_acc_c != cutlass.Int32(thresh)):
                                    softmax_slow_half_fp16(
                                        s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, None,
                                        scale_h2, scale_log2, quad_pairs, 0, key_chunk,
                                        shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                        acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                        acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=slot,
                                        pre_vmax=pre_vmax, quad_iadd3=quad_iadd3,
                                    )

                    if cutlass.const_expr((not opt_loop) and bias_step_64 and is_b_last):
                        s_b = s_b + 1
                        if s_b == b_stages:
                            s_b = cutlass.Int32(0)
                            p_b = p_b ^ 1

            if cutlass.const_expr((not opt_loop) and (not bias_step_64 and b_stages == 3)):
                s_b = s_b + 1
                if s_b == 3:
                    s_b = cutlass.Int32(0)
                    p_b = p_b ^ 1

            if cutlass.const_expr((not step_mid) and (kv_stages in (3, 4) or fast_desc)):
                (
                    prev_s_kv, s_kv, p_kv,
                    dk_cur, dv_cur, dv_prev,
                    dk_cur_lo, dv_cur_lo, dv_prev_lo,
                    mb_cur, mb_prev, sb_cur,
                    s_b, p_b, mb_b_cur,
                ) = advance_sq_stage(
                    prev_s_kv, s_kv, p_kv,
                    dk_base, dk_cur, dv_base, dv_cur, dv_prev,
                    dk_base_lo, dk_cur_lo, dv_base_lo, dv_cur_lo, dv_prev_lo,
                    mb_base, mb_cur, mb_prev, sb_base, sb_cur,
                    kv_stages, stage_stride_16b, fast_desc, opt_loop, lo32_loop,
                    s_b=s_b, p_b=p_b, mb_b_cur=mb_b_cur, mb_b_xor=mb_b_xor,
                    sb_xor=sb_xor, b_stages=b_stages, sep_k_stages=sep_k_stages,
                    bias_step_64=bias_step_64,
                )
            if cutlass.const_expr(not (do_epir and opt_loop and fast_desc)):
                g = g + 1

        if cutlass.const_expr(ping_pong):
            if n_kt > 0 and q_half == 0:
                named_bar_sync_reg(BAR_PP_0, pp_threads)
        if cutlass.const_expr(vec_epilogue):
            brow = row
            if brow > band - 1:
                brow = band - 1
            valid = cute.arch.make_warp_uniform(mBits[brow, 0])
        if cutlass.const_expr(ping_pong_v2):
            if q_half == 0:
                named_bar_sync_imm(BAR_PP_1, pp_threads)
            else:
                named_bar_sync_imm(BAR_PP_0, pp_threads)
        warpgroup.fence()
        last_prev = prev_s_kv if cutlass.const_expr(kv_stages in (3, 4) or fast_desc) else ((g - 1) % kv_stages)
        last_st = last_prev * row_group + ci
        if cutlass.const_expr(key_chunk == 128):
            if cutlass.const_expr(fast_desc):
                issue_pv_half_fast(
                    acc_o, tOrP1, dv_prev + cutlass.Int64(4 * 64), 4, acc_l, desc_ones0, desc_ones1,
                )
            else:
                issue_pv_half(
                    pv_mma, acc_o, tOrP1, tOrV, 4, last_st, 4, sum_mma, acc_l, tLrOnes,
                )
        else:
            if cutlass.const_expr(fast_desc):
                if cutlass.const_expr(lo32_loop):
                    issue_pv_half_lo(
                        acc_o, tOrP1, dv_prev_lo, desc_hi, pv_kblocks, acc_l, desc_ones0, desc_ones1,
                        lo_off=pv_kblocks * (chunks - 1) * 64, pv_sum_intlv=pv_sum_intlv,
                        sum_f16=sum_f16,
                        acc_l_f16=acc_l_f16_0 if cutlass.const_expr(pv_f16_lo or sum_f16_single) else acc_l_f16_1,
                        pv_f16_lo=pv_f16_lo, acc_o_f16=acc_o_f16, reset_o=False,
                        reset_l=not sum_f16_single,
                    )
                else:
                    issue_pv_half_fast(
                        acc_o, tOrP1, dv_prev + cutlass.Int64(pv_kblocks * (chunks - 1) * 64), pv_kblocks,
                        acc_l, desc_ones0, desc_ones1,
                    )
            else:
                issue_pv_half(
                    pv_mma, acc_o, tOrP1, tOrV, pv_kblocks * (chunks - 1), last_st, pv_kblocks,
                    sum_mma, acc_l, tLrOnes,
                )
        if cutlass.const_expr(ping_pong_v2):
            if q_half == 0:
                named_bar_arrive_imm(BAR_PP_0, pp_threads)
            else:
                if i + 1 < mine:
                    named_bar_arrive_imm(BAR_PP_1, pp_threads)
        warpgroup.wait_group(0)
        if cutlass.const_expr(lo32_loop and uniform_reg_free):
            warp_release_elect_u32(mb_prev, byte_off=8 * kv_empty_base)
        elif cutlass.const_expr(lo32_loop):
            warp_release_u32(mb_prev, lane, byte_off=8 * kv_empty_base)
        else:
            warp_release(bars, kv_empty_base + last_prev, lane)
        if cutlass.const_expr(do_epir and vec_epilogue and not q_smem):
            tidx_e, _, _ = cute.arch.thread_idx()
            local_e = tidx_e % WG
            w4, lr, lc = local_e // 32, (local_e % 32) // 4, local_e % 4
            if local_e == 0:
                sProg[wg] = cutlass.Int16((i + 1) * n_kt if cutlass.const_expr(opt_loop and fast_desc) else g)
        else:
            if local == 0:
                sProg[wg] = cutlass.Int16(g)

        if cutlass.const_expr(q_smem):
            warp_release(bars, q_empty_base + q_bar_idx, lane)

        if cutlass.const_expr(pv_fp16_flush != 0):
            flush_acc_l_fp16(acc_l_i32, acc_l_f32, 1)
            flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, slot, 1, pv_smem_o)
        elif cutlass.const_expr(pv_f16_lo):
            flush_acc_o_f16_to_f32(acc_o_f16, acc_o, zero=False)
            acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
            acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
        elif cutlass.const_expr(sum_f16_single):
            acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0])
            acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1])
        elif cutlass.const_expr(sum_f16):
            acc_l_f32[0] = acc_l_f32[0] + unpack_f16_lo(acc_l_f16_0[0]) + unpack_f16_lo(acc_l_f16_1[0])
            acc_l_f32[1] = acc_l_f32[1] + unpack_f16_lo(acc_l_f16_0[1]) + unpack_f16_lo(acc_l_f16_1[1])

        if cutlass.const_expr(vec_epilogue):
            l0 = acc_l_f32[0] if cutlass.const_expr(sum_f16) else acc_l[0, 0, 0]
            l1 = acc_l_f32[1] if cutlass.const_expr(sum_f16) else acc_l[2, 0, 0]
            row_ok0 = (valid != 0) & (l0 > 0.0)
            row_ok1 = (valid != 0) & (l1 > 0.0)
            inv0 = cutlass.Float32(cutlass.select_(row_ok0, 1.0 / l0, 0.0))
            inv1 = cutlass.Float32(cutlass.select_(row_ok1, 1.0 / l1, 0.0))
            q0 = qt * SM90_QUERY_TILE + 64 * q_half + 16 * w4 + lr
            q1 = q0 + 8
            if row < band:
                row_base = (
                    out_ptr
                    + cutlass.Int64(row) * out_sb
                    + cutlass.Int64(head) * out_sh
                    + cutlass.Int64(4 * lc)
                )
                addr0 = row_base + cutlass.Int64(q0) * out_sq
                if q0 < n:
                    for g_o in cutlass.range_constexpr(4):
                        p_raw = cvt_rn_f16x2_f32(
                            acc_o[4 * g_o, 0, 0] * inv0, acc_o[4 * g_o + 1, 0, 0] * inv0,
                        )
                        st_global_b32(addr0, cutlass.Int32(cutlass.select_(row_ok0, p_raw, 0)), byte_off=16 * g_o)
                if q1 < n:
                    addr1 = addr0 + cutlass.Int64(8) * out_sq
                    for g_o in cutlass.range_constexpr(4):
                        p_raw = cvt_rn_f16x2_f32(
                            acc_o[4 * g_o + 2, 0, 0] * inv1, acc_o[4 * g_o + 3, 0, 0] * inv1,
                        )
                        st_global_b32(addr1, cutlass.Int32(cutlass.select_(row_ok1, p_raw, 0)), byte_off=16 * g_o)
        else:
            for i2 in cutlass.range_constexpr(2):
                l_val = acc_l_f32[i2] if cutlass.const_expr(pv_fp16_flush != 0 or sum_f16) else acc_l[2 * i2, 0, 0]
                row_ok = (valid != 0) & (l_val > 0.0)
                inv = cutlass.Float32(cutlass.select_(row_ok, 1.0 / l_val, 0.0))
                q_idx = qt * SM90_QUERY_TILE + 64 * q_half + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    if cutlass.const_expr(pv_fp16_flush != 0 and pv_smem_o):
                        tmp_o = cute.make_rmem_tensor((4,), cutlass.Float32)
                        for g_o in cutlass.range_constexpr(2):
                            cute.autovec_copy(sO_f32[(None, local), g_o, i2, 0, slot], tmp_o)
                            for k in cutlass.range_constexpr(4):
                                d = 8 * (2 * g_o + k // 2) + 2 * lc + k % 2
                                out_f = cutlass.Float32(cutlass.select_(row_ok, tmp_o[k] * inv, 0.0))
                                mO[q_idx, d, row, head] = cutlass.Float16(out_f)
                    else:
                        out_src = acc_o_f32 if cutlass.const_expr(pv_fp16_flush != 0) else acc_o
                        for v in cutlass.range_constexpr(16):
                            if cutlass.const_expr((v // 2) % 2 == i2):
                                d = 8 * (v // 4) + 2 * lc + v % 2
                                out_f = cutlass.Float32(cutlass.select_(row_ok, out_src[v, 0, 0] * inv, 0.0))
                                mO[q_idx, d, row, head] = cutlass.Float16(out_f)

        if cutlass.const_expr(init_stagger):
            bar_stg = bar_stg + 1
            if bar_stg > BAR_PP_2:
                bar_stg = cute.arch.make_warp_uniform(cutlass.Int32(BAR_PP_0))


@cute.jit
def consume_fp16(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, b_stages, q_stages, kv_stages, share_qk_smem,
    q_full_base, q_empty_base, kv_full_base, kv_empty_base, b_full_base, b_empty_base,
    q_smem, row_group, quad_pairs, diag_order, field, key_chunk=32, preload_bias=False,
    early_b_load=False, fast_wait=True, no_dep0=False, dbl_s=False, split_pv=False,
    split_pv_v2=False, sched_fence=False, bias_step_64=False,
    use_sum_mma=True, interleave_quad=False,
    pv_fp16_flush=0, pv_smem_o=False, sO_f32=None,
    fast_desc=False, pre_vmax=False, sk_u32=0, sv_u32=0, sones_u32=0,
):
    """Consumer warpgroup: FP16-acc HGMMA QK + direct LDS.128 bias + overlapped double-P + FP32/FP16 PV."""
    ci = wg - 1
    chunks = SM90_KEY_TILE // key_chunk
    b_chunks_per_step = 64 // key_chunk
    pv_kblocks = key_chunk // 16
    words_per_half = key_chunk // 4

    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    tSsQ = qk.partition_A(sQ)
    if cutlass.const_expr(q_smem):
        tSrQ = qk_mma.make_fragment_A(tSsQ)
    else:
        tSrQ = qk_mma.make_fragment_A(tSsQ[None, None, None, 0])
    sKc = cute.local_tile(sK, (key_chunk, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))

    acc_s = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, key_chunk)))
    acc_s_i32 = cute.make_tensor(
        cute.recast_tensor(acc_s, cutlass.Int32).iterator, cute.make_layout((words_per_half, 2, 1))
    )
    if cutlass.const_expr(dbl_s):
        acc_s1 = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, key_chunk)))
        acc_s1_i32 = cute.make_tensor(
            cute.recast_tensor(acc_s1, cutlass.Int32).iterator, cute.make_layout((words_per_half, 2, 1))
        )
    else:
        acc_s1 = acc_s
        acc_s1_i32 = acc_s_i32

    acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
    p_cols = 32 if cutlass.const_expr(split_pv or split_pv_v2) else key_chunk
    tOrP = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, p_cols)), cutlass.Float16)
    tOrP1 = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, p_cols)), cutlass.Float16)

    if cutlass.const_expr(use_sum_mma):
        sm = sum_mma.get_slice(local)
        tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))
        sum_mma.set(warpgroup.Field.ACCUMULATE, True)
        if cutlass.const_expr(pv_fp16_flush != 0):
            acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float16)
            acc_l_i32 = cute.make_tensor(
                cute.recast_tensor(acc_l, cutlass.Int32).iterator, cute.make_layout((2, 2, 1))
            )
            acc_l_f32 = cute.make_rmem_tensor((4,), cutlass.Float32)
        else:
            acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float32)
            acc_l_i32 = None
            acc_l_f32 = None
        row_sum_h2 = None
    else:
        tLrOnes = None
        acc_l = cute.make_rmem_tensor((4,), cutlass.Float32)
        acc_l_i32 = None
        acc_l_f32 = None
        row_sum_h2 = cute.make_rmem_tensor((4,), cutlass.Int32)

    if cutlass.const_expr(pv_fp16_flush != 0):
        acc_o_i32 = cute.make_tensor(
            cute.recast_tensor(acc_o, cutlass.Int32).iterator, cute.make_layout((8, 2, 1))
        )
        acc_o_f32 = (
            None if cutlass.const_expr(pv_smem_o) else cute.make_rmem_tensor((16, 2, 1), cutlass.Float32)
        )
        shift = 4.0 if cutlass.const_expr(pv_fp16_flush == 1) else 3.0
    else:
        acc_o_i32 = None
        acc_o_f32 = None
        shift = 7.0
    thresh = (
        C_THRESH_FP16PV
        if cutlass.const_expr(pv_fp16_flush != 0)
        else ((C_P15 if cutlass.const_expr(pre_vmax) else C_THRESH) if cutlass.const_expr(use_sum_mma) else C_THRESH_RSUM)
    )

    step_words = (SM90_QUERY_TILE * (64 if cutlass.const_expr(bias_step_64) else SM90_KEY_TILE)) // 2
    slot_words = (SM90_QUERY_TILE * 32) // 2             # 2,048 Int32
    half_words = slot_words // 2                         # 1,024 Int32
    jg_words = half_words // 2                           # 512 Int32
    b_slots_per_step = 2 if cutlass.const_expr(bias_step_64) else 4
    sBt_fp16 = cute.make_tensor(
        sB.iterator,
        cute.make_layout(
            ((4, WG), 2, 2, b_slots_per_step, b_stages),
            stride=((1, 4), jg_words, half_words, slot_words, step_words),
        ),
    )

    neg_m_h2 = cute.make_rmem_tensor((4,), cutlass.Int32)
    neg_m_f32 = (
        None
        if cutlass.const_expr(sched_fence or split_pv_v2 or pv_fp16_flush != 0)
        else cute.make_rmem_tensor((4,), cutlass.Float32)
    )
    scale_h2 = pack_f32_to_f16x2_splat(scale_log2)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    s_kv = cutlass.Int32(0)
    p_kv = cutlass.Int32(0)
    prev_s_kv = cutlass.Int32(kv_stages - 1)
    s_b = cutlass.Int32(0)
    p_b = cutlass.Int32(0)
    if cutlass.const_expr(fast_desc):
        sk_ci_lo = (((sk_u32 >> 4) & 0x3FFF) | 0x10000) + ci * 512
        sv_ci_lo = ((sv_u32 >> 4) & 0x3FFF) + ci * 512
        ones_lo0 = ((sones_u32 >> 4) & 0x3FFF) | 0x10000
        desc_ones0 = pack_u64_lo_hi(ones_lo0, _u32(0x80000000))
        desc_ones1 = pack_u64_lo_hi(ones_lo0 | 2, _u32(0x80000000))
        dk_base = pack_u64_lo_hi(sk_ci_lo, _u32(0x80000020))
        dv_base = pack_u64_lo_hi(sv_ci_lo, _u32(0x80000020))
        stage_stride_16b = row_group * 512
        dk_cur = dk_base
        dv_cur = dv_base
        dv_prev = dv_base + cutlass.Int64((kv_stages - 1) * stage_stride_16b)
    else:
        desc_ones0 = cutlass.Int64(0)
        desc_ones1 = cutlass.Int64(0)
        dk_base = cutlass.Int64(0)
        dv_base = cutlass.Int64(0)
        stage_stride_16b = 0
        dk_cur = cutlass.Int64(0)
        dv_cur = cutlass.Int64(0)
        dv_prev = cutlass.Int64(0)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode_fp16(tile, n_rg, n_qt, sr, sq, diag_order)
        row = rg * row_group + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = (
            (s_kv if cutlass.const_expr(kv_stages == 3 or fast_desc) else (g % kv_stages))
            if cutlass.const_expr(share_qk_smem)
            else (i % q_stages)
        )
        q_bar_idx = 0 if cutlass.const_expr(share_qk_smem) else qs
        q_phase = (i % 2) if cutlass.const_expr(share_qk_smem) else ((i // q_stages) % 2)
        wait_mbar(bars, q_full_base + q_bar_idx, q_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
        q_row = qs * row_group + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ[None, None, None, q_row], tSrQ)
            warpgroup.fence()
            release_read(bars, q_empty_base + q_bar_idx, lane)

        if cutlass.const_expr(pv_fp16_flush != 0):
            for h2 in cutlass.range_constexpr(2):
                for w in cutlass.range_constexpr(8):
                    acc_o_i32[w, h2, 0] = cutlass.Int32(0)
                for i2 in cutlass.range_constexpr(2):
                    acc_l_i32[i2, h2, 0] = cutlass.Int32(0)
            acc_l_f32.fill(0.0)
            if cutlass.const_expr(pv_smem_o):
                zero_so_f32(sO_f32, local, ci, 2)
            else:
                acc_o_f32.fill(0.0)
        else:
            acc_o.fill(0.0)
            acc_l.fill(0.0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = s_kv if cutlass.const_expr(kv_stages == 3 or fast_desc) else (g % kv_stages)
            kv_phase = p_kv if cutlass.const_expr(kv_stages == 3 or fast_desc) else ((g // kv_stages) % 2)
            prev_s = prev_s_kv if cutlass.const_expr(kv_stages == 3 or fast_desc) else ((g - 1) % kv_stages)
            st = s * row_group + ci
            bs_step = g % b_stages

            for c in cutlass.range_constexpr(chunks):
                s_cur = acc_s if cutlass.const_expr(not dbl_s or c % 2 == 0) else acc_s1
                s_cur_i32 = acc_s_i32 if cutlass.const_expr(not dbl_s or c % 2 == 0) else acc_s1_i32
                s_nxt_i32 = acc_s1_i32 if cutlass.const_expr(not dbl_s or c % 2 == 0) else acc_s_i32
                is_b_first = (c % b_chunks_per_step) == 0
                is_b_last = (c % b_chunks_per_step) == (b_chunks_per_step - 1)
                c_bias = (c % b_chunks_per_step) if cutlass.const_expr(bias_step_64) else c

                b_slot = s_b if cutlass.const_expr(bias_step_64) else bs_step
                b_ph = p_b if cutlass.const_expr(bias_step_64) else ((g // b_stages) % 2)
                if cutlass.const_expr(bias_step_64):
                    if cutlass.const_expr(c == 0 and fast_desc and fast_wait):
                        done_b, done_kv = wait_two_mbars(bars, b_full_base + b_slot, b_ph, kv_full_base + s, kv_phase)
                        if not done_b:
                            cute.arch.mbarrier_wait(bars + b_full_base + b_slot, b_ph)
                        load_fp16_bias_into_acc(s_cur_i32, sBt_fp16, local, c_bias, b_slot, key_chunk)
                        if not done_kv:
                            cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                    else:
                        if cutlass.const_expr(is_b_first):
                            wait_mbar(
                                bars, b_full_base + s_b, p_b, budget, sFails, sProgAll, wg, i, g, fast_wait, field,
                            )
                        load_fp16_bias_into_acc(s_cur_i32, sBt_fp16, local, c_bias, s_b, key_chunk)
                        if cutlass.const_expr(c == 0):
                            wait_mbar(
                                bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll, wg, i, g, fast_wait, field,
                            )
                elif cutlass.const_expr(c == 0):
                    if cutlass.const_expr(fast_desc and fast_wait):
                        done_b, done_kv = wait_two_mbars(bars, b_full_base + bs_step, b_ph, kv_full_base + s, kv_phase)
                        if not done_b:
                            cute.arch.mbarrier_wait(bars + b_full_base + bs_step, b_ph)
                        load_fp16_bias_into_acc(s_cur_i32, sBt_fp16, local, 0, bs_step, key_chunk)
                        if not done_kv:
                            cute.arch.mbarrier_wait(bars + kv_full_base + s, kv_phase)
                    elif cutlass.const_expr(early_b_load or preload_bias or no_dep0 or split_pv or split_pv_v2):
                        wait_mbar(
                            bars, b_full_base + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                            fast_wait, field,
                        )
                        load_fp16_bias_into_acc(s_cur_i32, sBt_fp16, local, 0, bs_step, key_chunk)
                        wait_mbar(
                            bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll, wg, i, g,
                            fast_wait, field,
                        )
                    else:
                        wait_mbar(
                            bars, kv_full_base + s, kv_phase, budget, sFails, sProgAll, wg, i, g,
                            fast_wait, field,
                        )
                        wait_mbar(
                            bars, b_full_base + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                            fast_wait, field,
                        )
                        load_fp16_bias_into_acc(s_cur_i32, sBt_fp16, local, 0, bs_step, key_chunk)
                elif cutlass.const_expr(not preload_bias and not dbl_s):
                    load_fp16_bias_into_acc(s_cur_i32, sBt_fp16, local, c, bs_step, key_chunk)

                warpgroup.fence()
                if cutlass.const_expr(fast_desc):
                    issue_qk_chunk_fast(s_cur_i32, tSrQ, dk_cur + cutlass.Int64(c * (key_chunk * 4)), key_chunk)
                else:
                    issue_qk_chunk(qk_mma, s_cur, tSrQ, tSrK, c, st, q_row, q_smem)

                if cutlass.const_expr(split_pv_v2 and no_dep0):
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                            softmax_init_neg_fp16(s_cur_i32, neg_m_h2, scale_log2, key_chunk=64, shift=shift)
                            eval_p_sub_fp16(
                                s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=False,
                                interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            warpgroup.fence()
                            if cutlass.const_expr(fast_desc):
                                issue_pv_128_fast(acc_o, tOrP, dv_cur, 2, acc_l, desc_ones0, desc_ones1)
                            else:
                                _issue_pv(pv_mma, acc_o, tOrP, tOrV, 0, st, 2, sum_mma, acc_l, tLrOnes, True)
                                warpgroup.commit_group()
                            eval_p_sub_fp16(
                                s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1, compute_max=False,
                                interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            if cutlass.const_expr(bias_step_64 and is_b_last):
                                release_read(bars, b_empty_base + s_b, lane)
                        else:
                            if cutlass.const_expr(fast_desc):
                                issue_pv_128_fast(
                                    acc_o, tOrP1, dv_prev + cutlass.Int64(6 * 64), 2, acc_l, desc_ones0, desc_ones1,
                                )
                            else:
                                prev_st = prev_s * row_group + ci
                                _issue_pv(pv_mma, acc_o, tOrP1, tOrV, 6, prev_st, 2, sum_mma, acc_l, tLrOnes, True)
                                warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            if cutlass.const_expr(bias_step_64 and is_b_last):
                                if cutlass.const_expr(no_dep0):
                                    release_read(bars, b_empty_base + s_b, lane)
                            m_v2_0 = eval_p_sub_fp16(
                                s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=True,
                                m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            if cute.arch.vote_any_sync(m_v2_0 != cutlass.Int32(thresh)):
                                warpgroup.wait_group(0)
                                softmax_slow_sub_fp16(
                                    s_cur_i32, tOrP, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 0,
                                    shift=shift, pre_vmax=pre_vmax,
                                )
                            warpgroup.fence()
                            if cutlass.const_expr(fast_desc):
                                issue_pv_128_fast(acc_o, tOrP, dv_cur, 2, acc_l, desc_ones0, desc_ones1)
                            else:
                                _issue_pv(pv_mma, acc_o, tOrP, tOrV, 0, st, 2, sum_mma, acc_l, tLrOnes, True)
                                warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            warp_release(bars, kv_empty_base + prev_s, lane)
                            m_v2_1 = eval_p_sub_fp16(
                                s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1, compute_max=True,
                                m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            if cute.arch.vote_any_sync(m_v2_1 != cutlass.Int32(thresh)):
                                warpgroup.wait_group(0)
                                softmax_slow_sub_fp16(
                                    s_cur_i32, tOrP1, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 1,
                                    shift=shift, pre_vmax=pre_vmax,
                                )
                    else:
                        if cutlass.const_expr(fast_desc):
                            issue_pv_128_fast(
                                acc_o, tOrP1, dv_cur + cutlass.Int64(2 * 64), 2, acc_l, desc_ones0, desc_ones1,
                            )
                        else:
                            _issue_pv(pv_mma, acc_o, tOrP1, tOrV, 2, st, 2, sum_mma, acc_l, tLrOnes, True)
                            warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        if cutlass.const_expr(no_dep0):
                            release_read(bars, b_empty_base + b_slot, lane)
                        m_v2_c0 = eval_p_sub_fp16(
                            s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=True,
                            m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                        )
                        if cute.arch.vote_any_sync(m_v2_c0 != cutlass.Int32(thresh)):
                            warpgroup.wait_group(0)
                            softmax_slow_sub_fp16(
                                s_cur_i32, tOrP, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 0,
                                shift=shift, pre_vmax=pre_vmax,
                            )
                        warpgroup.fence()
                        if cutlass.const_expr(fast_desc):
                            issue_pv_128_fast(
                                acc_o, tOrP, dv_cur + cutlass.Int64(4 * 64), 2, acc_l, desc_ones0, desc_ones1,
                            )
                        else:
                            _issue_pv(pv_mma, acc_o, tOrP, tOrV, 4, st, 2, sum_mma, acc_l, tLrOnes, True)
                            warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        m_v2_c1 = eval_p_sub_fp16(
                            s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1, compute_max=True,
                            m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                        )
                        if cute.arch.vote_any_sync(m_v2_c1 != cutlass.Int32(thresh)):
                            warpgroup.wait_group(0)
                            softmax_slow_sub_fp16(
                                s_cur_i32, tOrP1, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 1,
                                shift=shift, pre_vmax=pre_vmax,
                            )
                elif cutlass.const_expr(split_pv_v2):
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                            softmax_init_neg_fp16(s_cur_i32, neg_m_h2, scale_log2, key_chunk=64, shift=shift)
                            eval_p_sub_fp16(
                                s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=False,
                                interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            warpgroup.fence()
                            if cutlass.const_expr(fast_desc):
                                issue_pv_128_fast(acc_o, tOrP, dv_cur, 2, acc_l, desc_ones0, desc_ones1)
                            else:
                                _issue_pv(
                                    pv_mma, acc_o, tOrP, tOrV, 0, st, 2, sum_mma, acc_l, tLrOnes, True,
                                )
                                warpgroup.commit_group()
                            eval_p_sub_fp16(
                                s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1, compute_max=False,
                                interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            warpgroup.wait_group(0)
                            if cutlass.const_expr(bias_step_64 and is_b_last):
                                release_read(bars, b_empty_base + s_b, lane)
                        else:
                            if cutlass.const_expr(fast_desc):
                                issue_pv_128_fast(
                                    acc_o, tOrP1, dv_prev + cutlass.Int64(6 * 64), 2, acc_l, desc_ones0, desc_ones1,
                                )
                            else:
                                prev_st = prev_s * row_group + ci
                                _issue_pv(
                                    pv_mma, acc_o, tOrP1, tOrV, 6, prev_st, 2, sum_mma, acc_l, tLrOnes, True,
                                )
                                warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            m_v2_0 = eval_p_sub_fp16(
                                s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=True,
                                m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            if cutlass.const_expr(sched_fence):
                                m_v2_0 = warp_sched_fence(m_v2_0)
                            warpgroup.wait_group(0)
                            warp_release(bars, kv_empty_base + prev_s, lane)
                            if cutlass.const_expr(pv_fp16_flush != 0):
                                flush_acc_l_fp16(acc_l_i32, acc_l_f32, 2)
                                if cutlass.const_expr(pv_fp16_flush == 1):
                                    flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, ci, 2, pv_smem_o)
                                else:
                                    if (kt & 1) == 0:
                                        flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, ci, 2, pv_smem_o)
                            if cutlass.const_expr(bias_step_64 and is_b_last):
                                release_read(bars, b_empty_base + s_b, lane)
                            if cute.arch.vote_any_sync(m_v2_0 != cutlass.Int32(thresh)):
                                softmax_slow_sub_fp16(
                                    s_cur_i32, tOrP, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 0,
                                    shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                    acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                    acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                    pre_vmax=pre_vmax,
                                )
                            warpgroup.fence()
                            if cutlass.const_expr(fast_desc):
                                issue_pv_128_fast(acc_o, tOrP, dv_cur, 2, acc_l, desc_ones0, desc_ones1)
                            else:
                                _issue_pv(
                                    pv_mma, acc_o, tOrP, tOrV, 0, st, 2, sum_mma, acc_l, tLrOnes, True,
                                )
                                warpgroup.commit_group()
                            m_v2_1 = eval_p_sub_fp16(
                                s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1, compute_max=True,
                                m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                            )
                            if cutlass.const_expr(sched_fence):
                                m_v2_1 = warp_sched_fence(m_v2_1)
                            warpgroup.wait_group(0)
                            if cute.arch.vote_any_sync(m_v2_1 != cutlass.Int32(thresh)):
                                softmax_slow_sub_fp16(
                                    s_cur_i32, tOrP1, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 1,
                                    shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                    acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                    acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                    pre_vmax=pre_vmax,
                                )
                    else:
                        if cutlass.const_expr(fast_desc):
                            issue_pv_128_fast(
                                acc_o, tOrP1, dv_cur + cutlass.Int64(2 * 64), 2, acc_l, desc_ones0, desc_ones1,
                            )
                        else:
                            _issue_pv(
                                pv_mma, acc_o, tOrP1, tOrV, 2, st, 2, sum_mma, acc_l, tLrOnes, True,
                            )
                            warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        m_v2_c0 = eval_p_sub_fp16(
                            s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=True,
                            m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                        )
                        if cutlass.const_expr(sched_fence):
                            m_v2_c0 = warp_sched_fence(m_v2_c0)
                        warpgroup.wait_group(0)
                        release_read(bars, b_empty_base + (s_b if cutlass.const_expr(bias_step_64) else bs_step), lane)
                        if cute.arch.vote_any_sync(m_v2_c0 != cutlass.Int32(thresh)):
                            softmax_slow_sub_fp16(
                                s_cur_i32, tOrP, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 0,
                                shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                pre_vmax=pre_vmax,
                            )
                        warpgroup.fence()
                        if cutlass.const_expr(fast_desc):
                            issue_pv_128_fast(
                                acc_o, tOrP, dv_cur + cutlass.Int64(4 * 64), 2, acc_l, desc_ones0, desc_ones1,
                            )
                        else:
                            _issue_pv(
                                pv_mma, acc_o, tOrP, tOrV, 4, st, 2, sum_mma, acc_l, tLrOnes, True,
                            )
                            warpgroup.commit_group()
                        m_v2_c1 = eval_p_sub_fp16(
                            s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1, compute_max=True,
                            m_acc_init=thresh, interleave_quad=interleave_quad, pre_vmax=pre_vmax,
                        )
                        if cutlass.const_expr(sched_fence):
                            m_v2_c1 = warp_sched_fence(m_v2_c1)
                        warpgroup.wait_group(0)
                        if cute.arch.vote_any_sync(m_v2_c1 != cutlass.Int32(thresh)):
                            softmax_slow_sub_fp16(
                                s_cur_i32, tOrP1, acc_o, acc_l, neg_m_h2, scale_h2, scale_log2, quad_pairs, 1,
                                shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                pre_vmax=pre_vmax,
                            )
                elif cutlass.const_expr(split_pv):
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                            softmax_init_fp16(
                                s_cur_i32, tOrP, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                quad_pairs, key_chunk, p_dst_hi=tOrP1,
                                row_sum_h2=row_sum_h2, interleave_quad=interleave_quad,
                            )
                            if cutlass.const_expr(bias_step_64):
                                release_read(bars, b_empty_base + s_b, lane)
                            if cutlass.const_expr(not use_sum_mma):
                                add_row_sum_to_acc_l(acc_l, row_sum_h2)
                        else:
                            prev_st = prev_s * row_group + ci
                            _issue_pv(
                                pv_mma, acc_o, tOrP, tOrV, 4, prev_st, 2, sum_mma, acc_l, tLrOnes, use_sum_mma,
                            )
                            warpgroup.commit_group()
                            _issue_pv(
                                pv_mma, acc_o, tOrP1, tOrV, 6, prev_st, 2, sum_mma, acc_l, tLrOnes, use_sum_mma,
                            )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            m_s0 = eval_p_sub_fp16(
                                s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=True,
                                m_acc_init=thresh, row_sum_h2=row_sum_h2, interleave_quad=interleave_quad,
                            )
                            if cutlass.const_expr(sched_fence):
                                m_s0 = warp_sched_fence(m_s0)
                            warpgroup.wait_group(0)
                            warp_release(bars, kv_empty_base + prev_s, lane)
                            if cutlass.const_expr(bias_step_64):
                                release_read(bars, b_empty_base + s_b, lane)
                            m_s1 = eval_p_sub_fp16(
                                s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1,
                                compute_max=True, m_acc_init=m_s0,
                                row_sum_h2=row_sum_h2, interleave_quad=interleave_quad,
                            )
                            if cute.arch.vote_any_sync(m_s1 != cutlass.Int32(thresh)):
                                softmax_slow_fp16(
                                    s_cur_i32, tOrP, acc_o, acc_l, neg_m_h2, neg_m_f32,
                                    scale_h2, scale_log2, quad_pairs, key_chunk, p_dst_hi=tOrP1,
                                    row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                                )
                            if cutlass.const_expr(not use_sum_mma):
                                add_row_sum_to_acc_l(acc_l, row_sum_h2)
                    else:
                        _issue_pv(
                            pv_mma, acc_o, tOrP, tOrV, 0, st, 2, sum_mma, acc_l, tLrOnes, use_sum_mma,
                        )
                        warpgroup.commit_group()
                        _issue_pv(
                            pv_mma, acc_o, tOrP1, tOrV, 2, st, 2, sum_mma, acc_l, tLrOnes, use_sum_mma,
                        )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        m_c0 = eval_p_sub_fp16(
                            s_cur_i32, tOrP, neg_m_h2, scale_h2, quad_pairs, 0, compute_max=True,
                            m_acc_init=thresh, row_sum_h2=row_sum_h2, interleave_quad=interleave_quad,
                        )
                        if cutlass.const_expr(sched_fence):
                            m_c0 = warp_sched_fence(m_c0)
                        warpgroup.wait_group(0)
                        release_read(bars, b_empty_base + (s_b if cutlass.const_expr(bias_step_64) else bs_step), lane)
                        m_c1 = eval_p_sub_fp16(
                            s_cur_i32, tOrP1, neg_m_h2, scale_h2, quad_pairs, 1,
                            compute_max=True, m_acc_init=m_c0,
                            row_sum_h2=row_sum_h2, interleave_quad=interleave_quad,
                        )
                        if cute.arch.vote_any_sync(m_c1 != cutlass.Int32(thresh)):
                            softmax_slow_fp16(
                                s_cur_i32, tOrP, acc_o, acc_l, neg_m_h2, neg_m_f32,
                                scale_h2, scale_log2, quad_pairs, key_chunk, p_dst_hi=tOrP1,
                                row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                            )
                        if cutlass.const_expr(not use_sum_mma):
                            add_row_sum_to_acc_l(acc_l, row_sum_h2)
                else:
                    p_prev = tOrP1 if (c % 2 == 0) else tOrP
                    p_cur = tOrP if (c % 2 == 0) else tOrP1
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                            if cutlass.const_expr(bias_step_64 and is_b_last):
                                release_read(bars, b_empty_base + s_b, lane)
                            if cutlass.const_expr(dbl_s):
                                load_fp16_bias_into_acc(s_nxt_i32, sBt_fp16, local, 1, bs_step, key_chunk)
                            softmax_init_fp16(
                                s_cur_i32, p_cur, neg_m_h2, neg_m_f32, scale_h2, scale_log2, quad_pairs, key_chunk,
                                row_sum_h2=row_sum_h2, interleave_quad=interleave_quad, shift=shift, pre_vmax=pre_vmax,
                            )
                            if cutlass.const_expr(not use_sum_mma):
                                add_row_sum_to_acc_l(acc_l, row_sum_h2)
                            if cutlass.const_expr(preload_bias and not dbl_s):
                                load_fp16_bias_into_acc(s_nxt_i32, sBt_fp16, local, 1, bs_step, key_chunk)
                        else:
                            if cutlass.const_expr(fast_desc):
                                issue_pv_128_fast(
                                    acc_o, p_prev, dv_prev + cutlass.Int64(pv_kblocks * (chunks - 1) * 64),
                                    pv_kblocks, acc_l, desc_ones0, desc_ones1,
                                )
                            else:
                                _issue_pv(
                                    pv_mma, acc_o, p_prev, tOrV, pv_kblocks * (chunks - 1),
                                    prev_s * row_group + ci, pv_kblocks,
                                    sum_mma, acc_l, tLrOnes, use_sum_mma,
                                )
                                warpgroup.commit_group()
                            warpgroup.wait_group(1)
                            if cutlass.const_expr(dbl_s):
                                load_fp16_bias_into_acc(s_nxt_i32, sBt_fp16, local, 1, bs_step, key_chunk)
                            m_acc0 = eval_p_chunk_fp16(
                                s_cur_i32, p_cur, neg_m_h2, scale_h2, quad_pairs, key_chunk, compute_max=True,
                                m_acc_init=thresh, row_sum_h2=row_sum_h2, interleave_quad=interleave_quad,
                                pre_vmax=pre_vmax,
                            )
                            if cutlass.const_expr(no_dep0):
                                if cutlass.const_expr(bias_step_64 and is_b_last):
                                    release_read(bars, b_empty_base + s_b, lane)
                                if cute.arch.vote_any_sync(m_acc0 != cutlass.Int32(thresh)):
                                    warpgroup.wait_group(0)
                                    softmax_slow_fp16(
                                        s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                        quad_pairs, key_chunk, row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                                        shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                        acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                        acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                        pre_vmax=pre_vmax,
                                    )
                                if cutlass.const_expr(not use_sum_mma):
                                    add_row_sum_to_acc_l(acc_l, row_sum_h2)
                            elif cutlass.const_expr(preload_bias):
                                ovf0 = cute.arch.vote_any_sync(m_acc0 != cutlass.Int32(thresh))
                                if not ovf0:
                                    load_fp16_bias_into_acc(
                                        s_nxt_i32, sBt_fp16, local, 1, bs_step, key_chunk
                                    )
                                warpgroup.wait_group(0)
                                warp_release(bars, kv_empty_base + prev_s, lane)
                                if ovf0:
                                    softmax_slow_fp16(
                                        s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                        quad_pairs, key_chunk, row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                                        pre_vmax=pre_vmax,
                                    )
                                    load_fp16_bias_into_acc(
                                        s_nxt_i32, sBt_fp16, local, 1, bs_step, key_chunk
                                    )
                                if cutlass.const_expr(not use_sum_mma):
                                    add_row_sum_to_acc_l(acc_l, row_sum_h2)
                            else:
                                if cutlass.const_expr(sched_fence):
                                    m_acc0 = warp_sched_fence(m_acc0)
                                warpgroup.wait_group(0)
                                warp_release(bars, kv_empty_base + prev_s, lane)
                                if cutlass.const_expr(pv_fp16_flush != 0):
                                    flush_acc_l_fp16(acc_l_i32, acc_l_f32, 2)
                                    if cutlass.const_expr(pv_fp16_flush == 1):
                                        flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, ci, 2, pv_smem_o)
                                    else:
                                        if (kt & 1) == 0:
                                            flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, ci, 2, pv_smem_o)
                                if cutlass.const_expr(bias_step_64 and is_b_last):
                                    release_read(bars, b_empty_base + s_b, lane)
                                if cute.arch.vote_any_sync(m_acc0 != cutlass.Int32(thresh)):
                                    softmax_slow_fp16(
                                        s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                        quad_pairs, key_chunk, row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                                        shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                        acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                        acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                        pre_vmax=pre_vmax,
                                    )
                                if cutlass.const_expr(not use_sum_mma):
                                    add_row_sum_to_acc_l(acc_l, row_sum_h2)
                    else:
                        if cutlass.const_expr(no_dep0 and pv_fp16_flush != 0 and c == 1):
                            if kt > 0:
                                warpgroup.wait_group(1)
                                warp_release(bars, kv_empty_base + prev_s, lane)
                                flush_acc_l_fp16(acc_l_i32, acc_l_f32, 2)
                                if cutlass.const_expr(pv_fp16_flush == 1):
                                    flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, ci, 2, pv_smem_o)
                                else:
                                    if (kt & 1) == 0:
                                        flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, ci, 2, pv_smem_o)
                                warpgroup.fence()
                        if cutlass.const_expr(fast_desc):
                            issue_pv_128_fast(
                                acc_o, p_prev, dv_cur + cutlass.Int64(pv_kblocks * (c - 1) * 64),
                                pv_kblocks, acc_l, desc_ones0, desc_ones1,
                            )
                        else:
                            _issue_pv(
                                pv_mma, acc_o, p_prev, tOrV, pv_kblocks * (c - 1), st, pv_kblocks,
                                sum_mma, acc_l, tLrOnes, use_sum_mma,
                            )
                            warpgroup.commit_group()
                        warpgroup.wait_group(1)
                        if cutlass.const_expr(no_dep0 and pv_fp16_flush == 0 and c == 1):
                            if kt > 0:
                                warp_release(bars, kv_empty_base + prev_s, lane)
                        if cutlass.const_expr(dbl_s and c < chunks - 1):
                            load_fp16_bias_into_acc(s_nxt_i32, sBt_fp16, local, c + 1, bs_step, key_chunk)
                        m_acc_c = eval_p_chunk_fp16(
                            s_cur_i32, p_cur, neg_m_h2, scale_h2, quad_pairs, key_chunk, compute_max=True,
                            m_acc_init=thresh, row_sum_h2=row_sum_h2, interleave_quad=interleave_quad,
                            pre_vmax=pre_vmax,
                        )
                        if cutlass.const_expr(no_dep0):
                            if cute.arch.vote_any_sync(m_acc_c != cutlass.Int32(thresh)):
                                warpgroup.wait_group(0)
                                softmax_slow_fp16(
                                    s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                    quad_pairs, key_chunk, row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                                    shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                    acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                    acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                    pre_vmax=pre_vmax,
                                )
                            if cutlass.const_expr(not use_sum_mma):
                                add_row_sum_to_acc_l(acc_l, row_sum_h2)
                            if cutlass.const_expr(c == chunks - 1 or (bias_step_64 and is_b_last)):
                                release_read(
                                    bars, b_empty_base + (s_b if cutlass.const_expr(bias_step_64) else bs_step), lane
                                )
                        elif cutlass.const_expr(preload_bias):
                            ovf_c = cute.arch.vote_any_sync(m_acc_c != cutlass.Int32(thresh))
                            if cutlass.const_expr(c < chunks - 1):
                                if not ovf_c:
                                    load_fp16_bias_into_acc(
                                        s_nxt_i32, sBt_fp16, local, c + 1, bs_step, key_chunk
                                    )
                            warpgroup.wait_group(0)
                            if cutlass.const_expr(c == chunks - 1):
                                release_read(bars, b_empty_base + bs_step, lane)
                            if ovf_c:
                                softmax_slow_fp16(
                                    s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                    quad_pairs, key_chunk, row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                                    pre_vmax=pre_vmax,
                                )
                                if cutlass.const_expr(c < chunks - 1):
                                    load_fp16_bias_into_acc(
                                        s_nxt_i32, sBt_fp16, local, c + 1, bs_step, key_chunk
                                    )
                            if cutlass.const_expr(not use_sum_mma):
                                add_row_sum_to_acc_l(acc_l, row_sum_h2)
                        else:
                            if cutlass.const_expr(sched_fence):
                                m_acc_c = warp_sched_fence(m_acc_c)
                            warpgroup.wait_group(0)
                            if cutlass.const_expr(c == chunks - 1 or (bias_step_64 and is_b_last)):
                                release_read(
                                    bars, b_empty_base + (s_b if cutlass.const_expr(bias_step_64) else bs_step), lane
                                )
                            if cute.arch.vote_any_sync(m_acc_c != cutlass.Int32(thresh)):
                                softmax_slow_fp16(
                                    s_cur_i32, p_cur, acc_o, acc_l, neg_m_h2, neg_m_f32, scale_h2, scale_log2,
                                    quad_pairs, key_chunk, row_sum_h2=row_sum_h2, use_sum_mma=use_sum_mma,
                                    shift=shift, pv_fp16_flush=pv_fp16_flush, pv_smem_o=pv_smem_o,
                                    acc_o_i32=acc_o_i32, acc_o_f32=acc_o_f32, sO_f32=sO_f32,
                                    acc_l_i32=acc_l_i32, acc_l_f32=acc_l_f32, local=local, wg_idx=ci,
                                    pre_vmax=pre_vmax,
                                )
                            if cutlass.const_expr(not use_sum_mma):
                                add_row_sum_to_acc_l(acc_l, row_sum_h2)

                if cutlass.const_expr(bias_step_64 and is_b_last):
                    s_b = s_b + 1
                    if s_b == b_stages:
                        s_b = cutlass.Int32(0)
                        p_b = p_b ^ 1

            if cutlass.const_expr(kv_stages == 3 or fast_desc):
                prev_s_kv = s_kv
                s_kv = s_kv + 1
                if cutlass.const_expr(fast_desc):
                    dv_prev = dv_cur
                    dk_cur = dk_cur + cutlass.Int64(stage_stride_16b)
                    dv_cur = dv_cur + cutlass.Int64(stage_stride_16b)
                if s_kv == kv_stages:
                    s_kv = cutlass.Int32(0)
                    p_kv = p_kv ^ 1
                    if cutlass.const_expr(fast_desc):
                        dk_cur = dk_base
                        dv_cur = dv_base
            g = g + 1

        warpgroup.fence()
        last_prev = prev_s_kv if cutlass.const_expr(kv_stages == 3 or fast_desc) else ((g - 1) % kv_stages)
        last_st = last_prev * row_group + ci
        if cutlass.const_expr(split_pv_v2):
            if cutlass.const_expr(fast_desc):
                issue_pv_128_fast(acc_o, tOrP1, dv_prev + cutlass.Int64(6 * 64), 2, acc_l, desc_ones0, desc_ones1)
            else:
                _issue_pv(pv_mma, acc_o, tOrP1, tOrV, 6, last_st, 2, sum_mma, acc_l, tLrOnes, True)
                warpgroup.commit_group()
        elif cutlass.const_expr(split_pv):
            _issue_pv(pv_mma, acc_o, tOrP, tOrV, 4, last_st, 2, sum_mma, acc_l, tLrOnes, use_sum_mma)
            _issue_pv(pv_mma, acc_o, tOrP1, tOrV, 6, last_st, 2, sum_mma, acc_l, tLrOnes, use_sum_mma)
            warpgroup.commit_group()
        else:
            if cutlass.const_expr(fast_desc):
                issue_pv_128_fast(
                    acc_o, tOrP1, dv_prev + cutlass.Int64(pv_kblocks * (chunks - 1) * 64), pv_kblocks,
                    acc_l, desc_ones0, desc_ones1,
                )
            else:
                _issue_pv(
                    pv_mma, acc_o, tOrP1, tOrV, pv_kblocks * (chunks - 1), last_st, pv_kblocks,
                    sum_mma, acc_l, tLrOnes, use_sum_mma,
                )
                warpgroup.commit_group()
        warpgroup.wait_group(0)
        warp_release(bars, kv_empty_base + last_prev, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)

        if cutlass.const_expr(q_smem):
            warp_release(bars, q_empty_base + q_bar_idx, lane)

        if cutlass.const_expr(pv_fp16_flush != 0):
            flush_acc_l_fp16(acc_l_i32, acc_l_f32, 2)
            flush_acc_o_fp16(acc_o_i32, acc_o_f32, sO_f32, local, ci, 2, pv_smem_o)

        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                if cutlass.const_expr(pv_fp16_flush != 0):
                    l_val = acc_l_f32[i2 + 2 * h2]
                else:
                    l_val = (
                        acc_l[2 * i2, h2, 0] if cutlass.const_expr(use_sum_mma) else quad_sum_f32(acc_l[i2 + 2 * h2])
                    )
                row_ok = (valid != 0) & (l_val > 0.0)
                inv = cutlass.Float32(cutlass.select_(row_ok, 1.0 / l_val, 0.0))
                q_idx = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    if cutlass.const_expr(pv_fp16_flush != 0 and pv_smem_o):
                        tmp_o = cute.make_rmem_tensor((4,), cutlass.Float32)
                        for g_o in cutlass.range_constexpr(2):
                            cute.autovec_copy(sO_f32[(None, local), g_o, i2, h2, ci], tmp_o)
                            for k in cutlass.range_constexpr(4):
                                d = 8 * (2 * g_o + k // 2) + 2 * lc + k % 2
                                out_f = cutlass.Float32(cutlass.select_(row_ok, tmp_o[k] * inv, 0.0))
                                mO[q_idx, d, row, head] = cutlass.Float16(out_f)
                    else:
                        out_src = acc_o_f32 if cutlass.const_expr(pv_fp16_flush != 0) else acc_o
                        for v in cutlass.range_constexpr(16):
                            if cutlass.const_expr((v // 2) % 2 == i2):
                                d = 8 * (v // 4) + 2 * lc + v % 2
                                out_f = cutlass.Float32(cutlass.select_(row_ok, out_src[v, h2, 0] * inv, 0.0))
                                mO[q_idx, d, row, head] = cutlass.Float16(out_f)


def _make_fp16_storage(
    barriers: int,
    warpgroups: int,
    q_elems: int,
    kv_elems: int,
    ones_elems: int,
    bias_elems: int,
    share_qk_smem: bool,
    use_sum_mma: bool = True,
    o_elems: int = 0,
    v_elems: int | None = None,
):
    """Construct the Hopper SMEM layout struct outside @cute.jit AST control-flow rewriting."""
    fp16 = cutlass.Float16
    sv_elems = kv_elems if v_elems is None else v_elems
    if share_qk_smem and use_sum_mma and o_elems > 0:
        @cute.struct
        class StorageSharedSumO:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, warpgroups * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, warpgroups], 8]
            sk: cute.struct.Align[cute.struct.MemRange[fp16, kv_elems], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[fp16, sv_elems], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[fp16, ones_elems], 1024]
            so_f32: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, o_elems], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, bias_elems], 128]
        return StorageSharedSumO

    if o_elems > 0:
        @cute.struct
        class StorageSeparateSumO:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, warpgroups * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, warpgroups], 8]
            sq: cute.struct.Align[cute.struct.MemRange[fp16, q_elems], 1024]
            sk: cute.struct.Align[cute.struct.MemRange[fp16, kv_elems], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[fp16, sv_elems], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[fp16, ones_elems], 1024]
            so_f32: cute.struct.Align[cute.struct.MemRange[cutlass.Float32, o_elems], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, bias_elems], 128]
        return StorageSeparateSumO

    if share_qk_smem and use_sum_mma:
        @cute.struct
        class StorageSharedSum:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, warpgroups * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, warpgroups], 8]
            sk: cute.struct.Align[cute.struct.MemRange[fp16, kv_elems], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[fp16, sv_elems], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[fp16, ones_elems], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, bias_elems], 128]
        return StorageSharedSum

    if share_qk_smem:
        @cute.struct
        class StorageSharedNoSum:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, warpgroups * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, warpgroups], 8]
            sk: cute.struct.Align[cute.struct.MemRange[fp16, kv_elems], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[fp16, sv_elems], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, bias_elems], 128]
        return StorageSharedNoSum

    if use_sum_mma:
        @cute.struct
        class StorageSeparateSum:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, warpgroups * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, warpgroups], 8]
            sq: cute.struct.Align[cute.struct.MemRange[fp16, q_elems], 1024]
            sk: cute.struct.Align[cute.struct.MemRange[fp16, kv_elems], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[fp16, sv_elems], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[fp16, ones_elems], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, bias_elems], 128]
        return StorageSeparateSum

    @cute.struct
    class StorageSeparateNoSum:
        bars: cute.struct.MemRange[cutlass.Int64, barriers]
        fails: cute.struct.MemRange[cutlass.Int64, warpgroups * FAIL_FIELDS]
        prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, warpgroups], 8]
        sq: cute.struct.Align[cute.struct.MemRange[fp16, q_elems], 1024]
        sk: cute.struct.Align[cute.struct.MemRange[fp16, kv_elems], 1024]
        sv: cute.struct.Align[cute.struct.MemRange[fp16, sv_elems], 1024]
        sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, bias_elems], 128]
    return StorageSeparateNoSum


class Fp16AccAttention:
    """Hopper SM90 FP16-acc HGMMA QK + direct LDS.128 FP16 bias + hybrid HFMA2-quad softmax + FP32/FP16 PV."""

    def __init__(
        self,
        *,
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
    ):
        if key_chunk not in (32, 64, 128):
            raise ValueError(f"key_chunk must be 32, 64, or 128, got {key_chunk}")
        if key_chunk == 128 and (not split_q or pv_fp16_flush != 0 or bias_step_64 or dbl_s):
            raise ValueError(
                "key_chunk=128 requires split_q=True, pv_fp16_flush=0, bias_step_64=False, dbl_s=False"
            )
        if quad_pairs not in QUAD_MASKS:
            raise ValueError(f"quad_pairs must be one of {tuple(QUAD_MASKS)}, got {quad_pairs}")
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
            valid_b4_s64 and htw_p0 and mid_b_rel and late_b_tw and lo32_loop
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
        self.key_chunk = key_chunk
        self.quad_pairs = quad_pairs
        self.row_group = row_group
        self.q_stages = q_stages
        self.k_stages = eff_k_stages
        self.sep_k_stages = sep_k_stages
        self.kv_stages = kv_stages
        self.b_stages = b_stages
        self.q_in_registers = q_in_registers
        self.share_qk_smem = (
            ((kv_stages == 3) and (row_group == 3) and (not bias_step_64))
            or (pv_smem_o and q_stages == 1 and q_in_registers and (not split_q))
            or (
                split_q and row_group == 2 and kv_stages == 4 and b_stages == 3
                and q_stages == 1 and q_in_registers and (not bias_step_64) and (not sep_k_stages)
            )
        )
        self.preload_bias = preload_bias
        self.early_b_load = early_b_load
        self.no_dep0 = no_dep0
        self.dbl_s = dbl_s
        self.split_pv = split_pv
        self.split_pv_v2 = split_pv_v2
        self.sched_fence = sched_fence
        self.bias_step_64 = bias_step_64
        self.diag_order = diag_order
        self.diag_keys = diag_keys
        self.use_sum_mma = use_sum_mma
        self.interleave_quad = interleave_quad
        self.half_pp = half_pp
        self.inplace_sp = inplace_sp
        self.split_q = split_q
        self.pv_fp16_flush = pv_fp16_flush
        self.pv_smem_o = pv_smem_o
        self.fast_desc = fast_desc
        self.pre_vmax = pre_vmax
        self.quad_iadd3 = quad_iadd3
        self.opt_loop = opt_loop
        self.ping_pong = ping_pong
        self.preload_c1_bias = preload_c1_bias
        self.preload_all_bias = preload_all_bias
        self.early_trywait = early_trywait
        self.preload_c0_mid = preload_c0_mid
        self.lo32_loop = lo32_loop
        self.quad_iadd3_imm = quad_iadd3_imm
        self.init_stagger = init_stagger
        self.early_b_rel = early_b_rel
        self.preload_c0_ebr = preload_c0_ebr
        self.interleave_vmax = interleave_vmax
        self.pv_sum_intlv = pv_sum_intlv
        self.htw_p0 = htw_p0
        self.spec_mufu = spec_mufu
        self.spec_mufu_lr = spec_mufu_lr
        self.mid_b_rel = mid_b_rel
        self.split_kv_tw = split_kv_tw
        self.vec_epilogue = vec_epilogue
        self.split_mufu = split_mufu
        self.late_b_tw = late_b_tw
        self.sum_f16 = sum_f16
        self.uniform_reg_free = uniform_reg_free
        self.early_eb = early_eb
        self.pv_f16_lo = pv_f16_lo
        self.epilogue_recompute = epilogue_recompute
        self.sum_f16_single = sum_f16_single
        self.mufu_sched_barrier = mufu_sched_barrier
        self.ping_pong_v2 = ping_pong_v2
        self.split_mufu_v4 = split_mufu_v4
        self.cluster_m = cluster_m
        self.q_full_base = 0
        self.q_empty_base = q_stages
        self.kv_full_base = 2 * q_stages
        self.kv_empty_base = 2 * q_stages + kv_stages
        self.b_full_base = 2 * q_stages + 2 * kv_stages
        self.b_empty_base = self.b_full_base + b_stages
        self.b_ready_base = self.b_empty_base + b_stages
        self.k_empty_base = (self.b_ready_base + b_stages) if cluster_m > 1 else (self.b_empty_base + b_stages)
        self.barriers = self.k_empty_base + (eff_k_stages if sep_k_stages else 0)
        cons_wgs = row_group * 2 if split_q else row_group
        self.cons_wgs = cons_wgs
        self.warpgroups = 1 + cons_wgs
        self.consumer_warps = cons_wgs * 4
        if cons_wgs == 6:
            self.prod_regs = PRODUCER_REGS_SQ6
            self.cons_regs = CONSUMER_REGS_SQ6
        elif cons_wgs == 4:
            self.prod_regs = PRODUCER_REGS_RG4
            self.cons_regs = CONSUMER_REGS_RG4
        else:
            self.prod_regs = PRODUCER_REGS
            self.cons_regs = CONSUMER_REGS
        self.step_words = (SM90_QUERY_TILE * (64 if bias_step_64 else SM90_KEY_TILE)) // 2
        self.field = 32 if self.barriers > 16 else fail_field(b_stages)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mBits: cute.Tensor,
        mCounters: cute.Tensor,
        mTimeouts: cute.Tensor,
        mFails: cute.Tensor,
        n: cutlass.Int32,
        band: cutlass.Int32,
        n_rg: cutlass.Int32,
        n_qt: cutlass.Int32,
        tiles: cutlass.Int32,
        sr: cutlass.Int32,
        sq: cutlass.Int32,
        fence: cutlass.Int32,
        scale_log2: cutlass.Float32,
        budget: cutlass.Int64,
        diag: cutlass.Int32,
        blocks: cutlass.Int32,
        bias_ptr: cutlass.Int64,
        stride_clusters: cutlass.Int32,
        out_ptr: cutlass.Int64,
        out_sb: cutlass.Int64,
        out_sh: cutlass.Int64,
        out_sq: cutlass.Int64,
        stream: cuda.CUstream,
    ):
        fp16 = cutlass.Float16
        k_major, mn_major = utils.LayoutEnum.ROW_MAJOR, utils.LayoutEnum.COL_MAJOR
        q_stages_rows = (self.kv_stages if self.share_qk_smem else self.q_stages) * self.row_group
        k_stages_rows = self.k_stages * self.row_group
        kv_stages_rows = self.kv_stages * self.row_group

        q_layout = sm90_utils.make_smem_layout_a(k_major, (SM90_QUERY_TILE, self.key_chunk, DIMS), fp16, q_stages_rows)
        k_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), fp16, k_stages_rows)
        vk_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), fp16, kv_stages_rows)
        v_layout = sm90_utils.make_smem_layout_b(mn_major, (64, DIMS, SM90_KEY_TILE), fp16, kv_stages_rows)
        ones_layout = sm90_utils.make_smem_layout_b(k_major, (64, ONES_N8, 32), fp16, 1)

        tma_q, tQ = _tma_tile(mQ, q_layout)
        tma_k, tK = _tma_tile(mK, k_layout)
        tma_v, tV = _tma_tile(mV, vk_layout)

        k_mode, mn_mode, rmem = (
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            warpgroup.OperandSource.RMEM,
        )
        q_source = rmem if self.q_in_registers else warpgroup.OperandSource.SMEM
        qk_mma = sm90_utils.make_trivial_tiled_mma(
            fp16, fp16, k_mode, k_mode, fp16, (1, 1, 1), (64, self.key_chunk), q_source
        )
        pv_acc_dtype = fp16 if self.pv_fp16_flush != 0 else cutlass.Float32
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            fp16, fp16, k_mode, mn_mode, pv_acc_dtype, (1, 1, 1), (64, DIMS), rmem
        )
        sum_mma = sm90_utils.make_trivial_tiled_mma(
            fp16, fp16, k_mode, k_mode, pv_acc_dtype, (1, 1, 1), (64, ONES_N8), rmem
        )

        bias_layout = cute.make_layout((self.step_words, self.b_stages), stride=(1, self.step_words))
        m_halves = 1 if self.split_q else 2
        o_elems = (self.cons_wgs * WG * (16 if self.split_q else DIMS)) if self.pv_smem_o else 0
        o_layout = cute.make_layout(
            ((4, WG), 2, 2, m_halves, self.cons_wgs),
            stride=((1, 4), 512, 1024, 2048, 2048 * m_halves),
        )
        fails_layout = cute.make_layout((self.warpgroups, FAIL_FIELDS), stride=(FAIL_FIELDS, 1))
        barriers = self.barriers
        warpgroups = self.warpgroups

        self.storage = _make_fp16_storage(
            barriers,
            warpgroups,
            cute.cosize(q_layout),
            cute.cosize(k_layout),
            cute.cosize(ones_layout),
            cute.cosize(bias_layout),
            self.share_qk_smem,
            self.use_sum_mma,
            o_elems,
            v_elems=cute.cosize(vk_layout),
        )
        if self.cluster_m > 1:
            self.kernel(
                qk_mma, pv_mma, sum_mma, tma_q, tQ, tma_k, tK, tma_v, tV,
                mO, mBias, mBits, mCounters, mTimeouts, mFails,
                q_layout, k_layout, v_layout, vk_layout, ones_layout, bias_layout, o_layout, fails_layout,
                n, band, n_rg, n_qt, tiles, sr, sq, fence, scale_log2, budget, diag, bias_ptr, stride_clusters,
                out_ptr, out_sb, out_sh, out_sq,
            ).launch(
                grid=[blocks, 1, 1],
                block=[self.warpgroups * WG, 1, 1],
                cluster=[self.cluster_m, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
            )
        else:
            self.kernel(
                qk_mma, pv_mma, sum_mma, tma_q, tQ, tma_k, tK, tma_v, tV,
                mO, mBias, mBits, mCounters, mTimeouts, mFails,
                q_layout, k_layout, v_layout, vk_layout, ones_layout, bias_layout, o_layout, fails_layout,
                n, band, n_rg, n_qt, tiles, sr, sq, fence, scale_log2, budget, diag, bias_ptr, stride_clusters,
                out_ptr, out_sb, out_sh, out_sq,
            ).launch(
                grid=[blocks, 1, 1],
                block=[self.warpgroups * WG, 1, 1],
                stream=stream,
                min_blocks_per_mp=1,
            )

    @cute.kernel
    def kernel(
        self,
        qk_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        sum_mma: cute.TiledMma,
        tma_q: cute.CopyAtom,
        tQ: cute.Tensor,
        tma_k: cute.CopyAtom,
        tK: cute.Tensor,
        tma_v: cute.CopyAtom,
        tV: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mBits: cute.Tensor,
        mCounters: cute.Tensor,
        mTimeouts: cute.Tensor,
        mFails: cute.Tensor,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        vk_layout: cute.ComposedLayout,
        ones_layout: cute.ComposedLayout,
        bias_layout: cute.Layout,
        o_layout: cute.Layout,
        fails_layout: cute.Layout,
        n: cutlass.Int32,
        band: cutlass.Int32,
        n_rg: cutlass.Int32,
        n_qt: cutlass.Int32,
        tiles: cutlass.Int32,
        sr: cutlass.Int32,
        sq: cutlass.Int32,
        fence: cutlass.Int32,
        scale_log2: cutlass.Float32,
        budget: cutlass.Int64,
        diag: cutlass.Int32,
        bias_ptr: cutlass.Int64,
        stride_clusters: cutlass.Int32,
        out_ptr: cutlass.Int64,
        out_sb: cutlass.Int64,
        out_sh: cutlass.Int64,
        out_sq: cutlass.Int64,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        if cutlass.const_expr(self.cluster_m > 1):
            c_id = block // self.cluster_m
            c_rank = cluster_ctarank()
        else:
            c_id = block
            c_rank = cutlass.Int32(0)
        wg = cute.arch.make_warp_uniform(tidx // WG)
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        if cutlass.const_expr(self.share_qk_smem):
            sQ = storage.sk.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        else:
            sQ = storage.sq.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sK = storage.sk.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = storage.sv.get_tensor(vk_layout.outer, swizzle=vk_layout.inner)
        sVt = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        if cutlass.const_expr(self.use_sum_mma):
            sOnes = storage.sones.get_tensor(ones_layout.outer, swizzle=ones_layout.inner)
        else:
            sOnes = sK
        if cutlass.const_expr(self.pv_smem_o):
            sO_f32 = storage.so_f32.get_tensor(o_layout)
        else:
            sO_f32 = None
        sB = storage.sb.get_tensor(bias_layout)
        sFails = storage.fails.get_tensor(fails_layout)
        sProg = storage.prog.get_tensor(cute.make_layout(self.warpgroups))
        sProgAll = storage.prog.get_tensor(cute.make_layout(1), dtype=cutlass.Int64)
        if cutlass.const_expr(self.fast_desc):
            sk_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(storage.sk.data_ptr()))
            sv_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(storage.sv.data_ptr()))
            if cutlass.const_expr(self.use_sum_mma):
                sones_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(storage.sones.data_ptr()))
            else:
                sones_u32 = cutlass.Int32(0)
            if cutlass.const_expr(self.opt_loop):
                sb_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(storage.sb.data_ptr()))
            else:
                sb_u32 = cutlass.Int32(0)
            if cutlass.const_expr(self.lo32_loop or self.cluster_m > 1):
                bars_u32 = cute.arch.make_warp_uniform(smem_ptr_u32(storage.bars.data_ptr()))
            else:
                bars_u32 = cutlass.Int32(0)
        else:
            sk_u32 = cutlass.Int32(0)
            sv_u32 = cutlass.Int32(0)
            sones_u32 = cutlass.Int32(0)
            sb_u32 = cutlass.Int32(0)
            bars_u32 = cutlass.Int32(0)

        if tidx == 0:
            for r in cutlass.range_constexpr(self.warpgroups):
                sProg[r] = cutlass.Int16(0)
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    sFails[r, f] = cutlass.Int64(0)
            for s in cutlass.range_constexpr(self.q_stages):
                cute.arch.mbarrier_init(bars + self.q_full_base + s, 1)
                cute.arch.mbarrier_init(bars + self.q_empty_base + s, self.consumer_warps)
            for s in cutlass.range_constexpr(self.kv_stages):
                cute.arch.mbarrier_init(bars + self.kv_full_base + s, 1)
                cute.arch.mbarrier_init(bars + self.kv_empty_base + s, self.consumer_warps)
            for c in cutlass.range_constexpr(self.b_stages):
                cute.arch.mbarrier_init(bars + self.b_full_base + c, 1)
                cute.arch.mbarrier_init(bars + self.b_empty_base + c, self.consumer_warps)
            if cutlass.const_expr(self.cluster_m > 1):
                if c_rank == 0:
                    for c in cutlass.range_constexpr(self.b_stages):
                        cute.arch.mbarrier_init(bars + self.b_ready_base + c, self.cluster_m - 1)
            if cutlass.const_expr(self.sep_k_stages):
                for s in cutlass.range_constexpr(self.k_stages):
                    cute.arch.mbarrier_init(bars + self.k_empty_base + s, self.consumer_warps)
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_sum_mma):
            if tidx < ONES_N8 * 32:
                sOnes[tidx // 32, tidx % 32, 0] = cutlass.Float16(1.0)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()
        if cutlass.const_expr(self.cluster_m > 1):
            cluster_sync()

        n_kt = (n + SM90_KEY_TILE - 1) // SM90_KEY_TILE
        if cutlass.const_expr(self.cluster_m > 1):
            mine = (tiles - c_id + stride_clusters - 1) // stride_clusters
        else:
            mine = (tiles - block + SM90_BLOCKS - 1) // SM90_BLOCKS
        arrive_step = n_kt - SM90_FENCE_STEPS
        if arrive_step < 0:
            arrive_step = 0

        if wg == 0:
            cute.arch.setmaxregister_decrease(self.prod_regs)
            if warp == KV_WARP:
                load_qkv_fp16(
                    tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, sFails, sProgAll,
                    block, mine, n_rg, n_qt, n_kt, band, sr, sq, fence, budget, lane,
                    self.q_stages, self.kv_stages, self.share_qk_smem,
                    self.q_full_base, self.q_empty_base, self.kv_full_base, self.kv_empty_base,
                    self.row_group, self.diag_order, self.field, self.diag_keys, fast_wait=True,
                    c_id=c_id, c_rank=c_rank, cluster_m=self.cluster_m, stride_clusters=stride_clusters,
                    k_stages=self.k_stages, k_empty_base=self.k_empty_base,
                )
            if warp == BIAS_WARP:
                load_bias_step_ring_fp16(
                    mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
                    block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
                    self.step_words, self.b_stages, self.b_full_base, self.b_empty_base,
                    self.diag_order, self.field, self.diag_keys, fast_wait=True,
                    bias_step_64=self.bias_step_64,
                    bias_ptr=bias_ptr, sb_u32=sb_u32, bars_u32=bars_u32, b_ready_base=self.b_ready_base,
                    c_id=c_id, c_rank=c_rank, cluster_m=self.cluster_m, stride_clusters=stride_clusters,
                )
            if warp == FENCE_WARP and fence != 0:
                run_fence_fp16(
                    mCounters, mTimeouts, mine, tiles, fence, diag, lane,
                    wave_units=stride_clusters, cluster_m=self.cluster_m,
                )
            if warp <= BIAS_WARP:
                if (diag & DIAG_DRAIN) != 0:
                    drain_fp16(sFails, self.warpgroups)
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=BAR_LOADERS_DONE_FP16, number_of_threads=LOADER_THREADS)
                if warp == KV_WARP and lane == 0:
                    for f in cutlass.range_constexpr(FAIL_FIELDS):
                        mFails[block * self.warpgroups, f] = sFails[0, f]
        else:
            cute.arch.setmaxregister_increase(self.cons_regs)
            local = tidx % WG
            if cutlass.const_expr(self.inplace_sp):
                consume_fp16_inplace(
                    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
                    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
                    sr, sq, scale_log2, budget, self.b_stages, self.q_stages, self.kv_stages, self.share_qk_smem,
                    self.q_full_base, self.q_empty_base, self.kv_full_base, self.kv_empty_base,
                    self.b_full_base, self.b_empty_base, not self.q_in_registers,
                    self.row_group, self.quad_pairs, self.diag_order, self.field,
                    key_chunk=self.key_chunk, diag_keys=self.diag_keys,
                    fast_wait=True, interleave_quad=self.interleave_quad,
                )
            elif cutlass.const_expr(self.half_pp != 0):
                consume_fp16_hpp(
                    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
                    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
                    sr, sq, scale_log2, budget, self.b_stages, self.q_stages, self.kv_stages, self.share_qk_smem,
                    self.q_full_base, self.q_empty_base, self.kv_full_base, self.kv_empty_base,
                    self.b_full_base, self.b_empty_base, not self.q_in_registers,
                    self.row_group, self.quad_pairs, self.diag_order, self.field,
                    key_chunk=self.key_chunk, half_pp=self.half_pp, diag_keys=self.diag_keys,
                    fast_wait=True, interleave_quad=self.interleave_quad,
                )
            elif cutlass.const_expr(self.split_q):
                consume_fp16_sq(
                    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
                    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
                    sr, sq, scale_log2, budget, self.b_stages, self.q_stages, self.kv_stages, self.share_qk_smem,
                    self.q_full_base, self.q_empty_base, self.kv_full_base, self.kv_empty_base,
                    self.b_full_base, self.b_empty_base, not self.q_in_registers,
                    self.row_group, self.quad_pairs, self.diag_order, self.field,
                    key_chunk=self.key_chunk, fast_wait=True, no_dep0=self.no_dep0, dbl_s=self.dbl_s,
                    bias_step_64=self.bias_step_64, diag_keys=self.diag_keys,
                    interleave_quad=self.interleave_quad,
                    pv_fp16_flush=self.pv_fp16_flush, pv_smem_o=self.pv_smem_o, sO_f32=sO_f32,
                    fast_desc=self.fast_desc, pre_vmax=self.pre_vmax,
                    sk_u32=sk_u32, sv_u32=sv_u32, sones_u32=sones_u32,
                    quad_iadd3=self.quad_iadd3, opt_loop=self.opt_loop,
                    ping_pong=self.ping_pong, preload_c1_bias=self.preload_c1_bias,
                    preload_all_bias=self.preload_all_bias, sb_u32=sb_u32, cons_wgs=self.cons_wgs,
                    early_trywait=self.early_trywait, preload_c0_mid=self.preload_c0_mid,
                    preload_c0_ebr=self.preload_c0_ebr, lo32_loop=self.lo32_loop,
                    quad_iadd3_imm=self.quad_iadd3_imm, interleave_vmax=self.interleave_vmax,
                    init_stagger=self.init_stagger, bars_u32=bars_u32,
                    early_b_rel=self.early_b_rel, c_id=c_id, c_rank=c_rank,
                    cluster_m=self.cluster_m, stride_clusters=stride_clusters,
                    k_stages=self.k_stages, k_empty_base=self.k_empty_base,
                    pv_sum_intlv=self.pv_sum_intlv, htw_p0=self.htw_p0, spec_mufu=self.spec_mufu,
                    spec_mufu_lr=self.spec_mufu_lr, mid_b_rel=self.mid_b_rel, split_kv_tw=self.split_kv_tw,
                    vec_epilogue=self.vec_epilogue, split_mufu=self.split_mufu,
                    late_b_tw=self.late_b_tw, sum_f16=self.sum_f16,
                    uniform_reg_free=self.uniform_reg_free, early_eb=self.early_eb, pv_f16_lo=self.pv_f16_lo,
                    epilogue_recompute=self.epilogue_recompute, sum_f16_single=self.sum_f16_single,
                    mufu_sched_barrier=self.mufu_sched_barrier,
                    ping_pong_v2=self.ping_pong_v2, split_mufu_v4=self.split_mufu_v4,
                    out_ptr=out_ptr, out_sb=out_sb, out_sh=out_sh, out_sq=out_sq,
                )
            else:
                consume_fp16(
                    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
                    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
                    sr, sq, scale_log2, budget, self.b_stages, self.q_stages, self.kv_stages, self.share_qk_smem,
                    self.q_full_base, self.q_empty_base, self.kv_full_base, self.kv_empty_base,
                    self.b_full_base, self.b_empty_base, not self.q_in_registers,
                    self.row_group, self.quad_pairs, self.diag_order, self.field,
                    key_chunk=self.key_chunk, preload_bias=self.preload_bias, early_b_load=self.early_b_load,
                    fast_wait=True, no_dep0=self.no_dep0, dbl_s=self.dbl_s, split_pv=self.split_pv,
                    split_pv_v2=self.split_pv_v2, sched_fence=self.sched_fence, bias_step_64=self.bias_step_64,
                    use_sum_mma=self.use_sum_mma, interleave_quad=self.interleave_quad,
                    pv_fp16_flush=self.pv_fp16_flush, pv_smem_o=self.pv_smem_o, sO_f32=sO_f32,
                    fast_desc=self.fast_desc, pre_vmax=self.pre_vmax,
                    sk_u32=sk_u32, sv_u32=sv_u32, sones_u32=sones_u32,
                )
            if (diag & DIAG_DRAIN) != 0:
                drain_fp16(sFails, self.warpgroups)
            cute.arch.barrier(barrier_id=wg, number_of_threads=WG)
            if local == 0:
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    mFails[block * self.warpgroups + wg, f] = sFails[wg, f]
        if cutlass.const_expr(self.cluster_m > 1):
            cluster_sync()
