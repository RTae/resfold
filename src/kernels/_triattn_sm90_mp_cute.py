"""Hopper SM90 CuTe DSL mixed-precision triangle attention (BF16 Q/K + compact BF16/UINT8 bias + BF16 or INT8 U8xS8 PV).

Architectural upgrades over kept BF16 sm90-fab1-n8-pv (which stays untouched in ``_triattn_sm90_cute.py``):
- 128-key single-release compact pair bias (``bias_mode="bf16"`` 32 KiB/step 2- or 3-stage, or
  ``bias_mode="u8"`` max-anchored 1x{32,64} 18-20 KiB/step 3-stage with zero-I2F shift+LOP3+FFMA unpack
  and warp-uniform fast path for unmasked key chunks), cutting bias global/L2 traffic by 2x-3.6x and
  bias mbarrier waits/proxy fences by 4x;
- zero-spill ``key_chunk=64`` with 16-reg ``tOrP`` (``p_split=True``), ``m_log2`` (dropping ``neg_run``),
  and packed ``cvt.rn.bf16x2.f32`` for exact BF16-P register row-sum (zero ``sum_mma``, zero BF16-vs-FP32
  row-sum mismatch, zero conversion in ``softmax_finish``);
- optional true mixed-precision native Hopper ``IGMMA.64x32x32.S32.U8.S8`` PV (``MixedPrecInt8PvAttention``):
  chunk-local ``u8`` P (``[0..255]`` via IEEE-754 magic ``fma.rn.f32 * 255 + 1.5*2^23`` + ``dp4a`` row-sum +
  quad-shuffle) times per-channel ``s8`` V (``24 KiB`` ``sV_i8``, 2x PV Tensor Core throughput, 100% full-chunk
  overlapped ``in_flight`` PV at BOTH ``k32`` and ``k64``, zero inner-loop V dequant).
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
    BAR_LOADERS_DONE,
    BIAS_WARP,
    CONSUMER_REGS,
    CONSUMER_WARPS,
    DIAG_DRAIN,
    DIMS,
    FAIL_FIELDS,
    FENCE_WARP,
    KV_EMPTY,
    KV_FULL,
    KV_STAGES,
    KV_WARP,
    LOADER_THREADS,
    ONES_N8,
    PRODUCER_REGS,
    Q_EMPTY,
    Q_FULL,
    WARPGROUPS,
    WG,
    bounded_wait,
    decode,
    drain,
    fence_arrive,
    meet_fence,
    release_read,
    run_fence,
    warp_release,
)
from src.kernels._triattn_sm90_int8_cute import (
    B_FULL_BASE,
    _tma_tile,
    quad_sum_f32,
    unpack_bf16_hi,
    unpack_bf16_lo,
)
from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_FENCE_STEPS,
    SM90_KEY_TILE,
    SM90_QUERY_TILE,
    SM90_ROW_GROUP,
)
from src.kernels.triattn_sm90 import MASKED, fail_field

TILE_BYTES_BF16 = SM90_QUERY_TILE * DIMS * 2  # 8 KiB per BF16 row tile
TILE_BYTES_VI8 = DIMS * SM90_KEY_TILE  # 4 KiB per INT8 V^T [32, 128] row tile
U8_CODE_WORDS = (SM90_QUERY_TILE * SM90_KEY_TILE) // 4  # 4,096 Int32 = 16 KiB codes per 128-key step
PRODUCER_REGS_RG2, CONSUMER_REGS_RG2 = 40, 232  # 40*128 + 232*256 = 64,512 <= 65,536 regs/SM


@dsl_user_op
def pack_bf16x2(lo_f32, hi_f32, *, loc=None, ip=None):
    """Convert two FP32 values -> packed bf16x2 Int32 (lo in bits 15:0, hi in bits 31:16)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(lo_f32).ir_value(loc=loc, ip=ip), cutlass.Float32(hi_f32).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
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
            [
                cutlass.Int32(a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(b).ir_value(loc=loc, ip=ip),
                cutlass.Int32(c).ir_value(loc=loc, ip=ip),
            ],
            "{ .reg .b32 %t; max.u16x2 %t, $1, $2; max.u16x2 $0, %t, $3; }",
            "=r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def exp2_poly_c0_1(x, *, loc=None, ip=None):
    """Degree-3 FMA 2^x on [-127, 0] with C0=1.0: exact 1.0 at 0, exact 0.0 for x<=-127/-inf, <1.65e-4 rel err."""
    ptx = (
        "{"
        ".reg .f32 %xc, %t, %fl, %f, %p;"
        ".reg .u32 %tu, %pu, %ou;"
        "max.f32 %xc, $1, 0fC2FE0000;"
        "add.rm.f32 %t, %xc, 0f4B400000;"
        "sub.rn.f32 %fl, %t, 0f4B400000;"
        "sub.rn.f32 %f, %xc, %fl;"
        "fma.rn.f32 %p, 0f3D9C5047, %f, 0f3E69C9C5;"
        "fma.rn.f32 %p, %p, %f, 0f3F31EDE2;"
        "fma.rn.f32 %p, %p, %f, 0f3F800000;"
        "mov.b32 %tu, %t;"
        "mov.b32 %pu, %p;"
        "shl.b32 %tu, %tu, 23;"
        "add.u32 %ou, %pu, %tu;"
        "mov.b32 $0, %ou;"
        "}"
    )
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            ptx,
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def xor_u8_to_s8_x4(w, *, loc=None, ip=None):
    """Map packed u8x4 (0..255) -> packed s8x4 (-128..127) via MSB flip (u - 128)."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "xor.b32 $0, $1, 0x80808080;",
            "=r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_u8_b0(w, *, loc=None, ip=None):
    """Unpack byte 0 (bits 7:0) of packed u32 -> exact IEEE-754 float (1.0 + b0 / 256.0), zero I2F."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 %t; shl.b32 %t, $1, 15; and.b32 %t, %t, 0x007f8000; or.b32 %t, %t, 0x3f800000; mov.b32 $0, %t; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_u8_b1(w, *, loc=None, ip=None):
    """Unpack byte 1 (bits 15:8) of packed u32 -> exact IEEE-754 float (1.0 + b1 / 256.0), zero I2F."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 %t; shl.b32 %t, $1, 7; and.b32 %t, %t, 0x007f8000; or.b32 %t, %t, 0x3f800000; mov.b32 $0, %t; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_u8_b2(w, *, loc=None, ip=None):
    """Unpack byte 2 (bits 23:16) of packed u32 -> exact IEEE-754 float (1.0 + b2 / 256.0), zero I2F."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 %t; shr.b32 %t, $1, 1; and.b32 %t, %t, 0x007f8000; or.b32 %t, %t, 0x3f800000; mov.b32 $0, %t; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_u8_b3(w, *, loc=None, ip=None):
    """Unpack byte 3 (bits 31:24) of packed u32 -> exact IEEE-754 float (1.0 + b3 / 256.0), zero I2F."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(w).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 %t; shr.b32 %t, $1, 9; and.b32 %t, %t, 0x007f8000; or.b32 %t, %t, 0x3f800000; mov.b32 $0, %t; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f32x4_e4m3_quad(a0, a1, b0, b1, src_a, src_b, prmt_sel, *, loc=None, ip=None):
    """Convert 4 FP32 P values (j, j+1) to E4M3 and quad-shuffle into QGMMA RS A-fragment u32 word."""
    ptx = (
        "{"
        ".reg .b16 %h0, %h1;"
        ".reg .u32 %p01, %va, %vb;"
        "cvt.rn.satfinite.e4m3x2.f32 %h0, $2, $1;"
        "cvt.rn.satfinite.e4m3x2.f32 %h1, $4, $3;"
        "mov.b32 %p01, {%h0, %h1};"
        "shfl.sync.idx.b32 %va, %p01, $5, 31, 0xffffffff;"
        "shfl.sync.idx.b32 %vb, %p01, $6, 31, 0xffffffff;"
        "prmt.b32 $0, %va, %vb, $7;"
        "}"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(a0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(a1).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(b1).ir_value(loc=loc, ip=ip),
                cutlass.Int32(src_a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(src_b).ir_value(loc=loc, ip=ip),
                cutlass.Int32(prmt_sel).ir_value(loc=loc, ip=ip),
            ],
            ptx,
            "=r,f,f,f,f,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f32x4_u8_local(p0, p1, p2, p3, *, loc=None, ip=None):
    """Round 4 FP32 values in [0, 1] -> packed u8x4 Int32 via IEEE-754 magic FMA (zero F2I!)."""
    # For x in [0, 1], fma.rn.f32(x, 255.0f, 1.5*2^23 = 0x4b400000) puts round_nearest_even(255*x) in bits 7:0.
    ptx = (
        "{"
        ".reg .f32 %f0, %f1, %f2, %f3;"
        ".reg .u32 %i0, %i1, %i2, %i3, %p0, %p1;"
        "fma.rn.f32 %f0, $1, 0f437f0000, 0f4b400000;"
        "fma.rn.f32 %f1, $2, 0f437f0000, 0f4b400000;"
        "fma.rn.f32 %f2, $3, 0f437f0000, 0f4b400000;"
        "fma.rn.f32 %f3, $4, 0f437f0000, 0f4b400000;"
        "min.f32 %f0, %f0, 0f4b4000ff;"
        "min.f32 %f1, %f1, 0f4b4000ff;"
        "min.f32 %f2, %f2, 0f4b4000ff;"
        "min.f32 %f3, %f3, 0f4b4000ff;"
        "mov.b32 %i0, %f0;"
        "mov.b32 %i1, %f1;"
        "mov.b32 %i2, %f2;"
        "mov.b32 %i3, %f3;"
        "prmt.b32 %p0, %i0, %i1, 0x0040;"
        "prmt.b32 %p1, %i2, %i3, 0x0040;"
        "prmt.b32 $0, %p0, %p1, 0x5410;"
        "}"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Float32(p0).ir_value(loc=loc, ip=ip),
                cutlass.Float32(p1).ir_value(loc=loc, ip=ip),
                cutlass.Float32(p2).ir_value(loc=loc, ip=ip),
                cutlass.Float32(p3).ir_value(loc=loc, ip=ip),
            ],
            ptx,
            "=r,f,f,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def dp4a_u8_sum(p01, acc_i32, *, loc=None, ip=None):
    """Exact 1-instruction sum of 4 unsigned bytes in ``p01`` added into ``acc_i32``."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(p01).ir_value(loc=loc, ip=ip), cutlass.Int32(acc_i32).ir_value(loc=loc, ip=ip)],
            "dp4a.u32.u32 $0, $1, 0x01010101, $2;",
            "=r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def quad_shuffle_u8x4(p01, src_a, src_b, prmt_sel, *, loc=None, ip=None):
    """Quad-shuffle packed u8x4 into Hopper WGMMA RS 8-bit A-fragment layout (verified 0.0 diff on H100)."""
    ptx = (
        "{"
        ".reg .u32 %va, %vb;"
        "shfl.sync.idx.b32 %va, $1, $2, 31, 0xffffffff;"
        "shfl.sync.idx.b32 %vb, $1, $3, 31, 0xffffffff;"
        "prmt.b32 $0, %va, %vb, $4;"
        "}"
    )
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [
                cutlass.Int32(p01).ir_value(loc=loc, ip=ip),
                cutlass.Int32(src_a).ir_value(loc=loc, ip=ip),
                cutlass.Int32(src_b).ir_value(loc=loc, ip=ip),
                cutlass.Int32(prmt_sel).ir_value(loc=loc, ip=ip),
            ],
            ptx,
            "=r,r,r,r,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


class Bf16FragmentProbe:
    """Dump (row, col) of every float32 accumulator register for HGMMA m64n{key_chunk}k16.f32.bf16.bf16."""

    def __init__(self, key_chunk: int = 64):
        self.key_chunk = key_chunk

    @cute.jit
    def __call__(self, mRows: cute.Tensor, mCols: cute.Tensor, stream: cuda.CUstream):
        bf16 = cutlass.BFloat16
        tiled_mma = sm90_utils.make_trivial_tiled_mma(
            bf16,
            bf16,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32,
            (1, 1, 1),
            (64, self.key_chunk),
            warpgroup.OperandSource.SMEM,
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


class Fp8PvProbe:
    """Silicon probe for QGMMA.64x32x32.F32.E4M3.E4M3 with RMEM P quad-shuffle against K-major FP8 V."""

    @cute.jit
    def __call__(self, mP: cute.Tensor, mVt: cute.Tensor, mOut: cute.Tensor, stream: cuda.CUstream):
        f8 = cutlass.Float8E4M3FN
        k_major = utils.LayoutEnum.ROW_MAJOR
        v_layout = sm90_utils.make_smem_layout_b(k_major, (64, DIMS, 32), f8, 1)
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            f8,
            f8,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            cutlass.Float32,
            (1, 1, 1),
            (64, DIMS),
            warpgroup.OperandSource.RMEM,
        )

        @cute.struct
        class Storage:
            sv: cute.struct.Align[cute.struct.MemRange[f8, cute.cosize(v_layout)], 1024]

        self.storage = Storage
        self.kernel(pv_mma, mP, mVt, mOut, v_layout).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        pv_mma: cute.TiledMma,
        mP: cute.Tensor,
        mVt: cute.Tensor,
        mOut: cute.Tensor,
        v_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        storage = utils.SmemAllocator().allocate(self.storage)
        sV = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        for idx in cutlass.range_constexpr(8):
            e = idx * WG + tidx
            sV[e // 32, e % 32, 0] = mVt[e // 32, e % 32]
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        pv = pv_mma.get_slice(tidx)
        tOrV = pv_mma.make_fragment_B(pv.partition_B(sV))
        tOrP = cute.make_rmem_tensor(pv.partition_shape_A((64, 32)), cutlass.Float8E4M3FN)
        tOrP_i32 = cute.make_tensor(cute.recast_tensor(tOrP, cutlass.Int32).iterator, cute.make_layout(4))
        acc_o = pv.make_fragment_C(pv.partition_shape_C((64, DIMS)))
        acc_o.fill(0.0)

        w4, lr, lc = tidx // 32, (tidx % 32) // 4, tidx % 4
        lane = tidx % 32
        quad_base = (lane // 4) * 4
        src_a = quad_base + (lc % 2) * 2
        src_b = src_a + 1
        prmt_sel = cutlass.Int32(0x7632) if lc >= 2 else cutlass.Int32(0x5410)

        p_vals = cute.make_rmem_tensor((16,), cutlass.Float32)
        for j in cutlass.range_constexpr(4):
            for i in cutlass.range_constexpr(2):
                for kk in cutlass.range_constexpr(2):
                    p_vals[4 * j + 2 * i + kk] = mP[16 * w4 + 8 * i + lr, 8 * j + 2 * lc + kk]

        tOrP_i32[0] = pack_f32x4_e4m3_quad(p_vals[0], p_vals[1], p_vals[4], p_vals[5], src_a, src_b, prmt_sel)
        tOrP_i32[1] = pack_f32x4_e4m3_quad(p_vals[2], p_vals[3], p_vals[6], p_vals[7], src_a, src_b, prmt_sel)
        tOrP_i32[2] = pack_f32x4_e4m3_quad(p_vals[8], p_vals[9], p_vals[12], p_vals[13], src_a, src_b, prmt_sel)
        tOrP_i32[3] = pack_f32x4_e4m3_quad(p_vals[10], p_vals[11], p_vals[14], p_vals[15], src_a, src_b, prmt_sel)

        pv_mma.set(warpgroup.Field.ACCUMULATE, True)
        warpgroup.fence()
        cute.gemm(pv_mma, acc_o, tOrP[None, None, 0], tOrV[None, None, 0, 0], acc_o)
        warpgroup.commit_group()
        warpgroup.wait_group(0)

        for v in cutlass.range_constexpr(16):
            r = 16 * w4 + 8 * ((v // 2) % 2) + lr
            d = 8 * (v // 4) + 2 * lc + v % 2
            mOut[r, d] = acc_o[v, 0, 0]


class Int8PvProbe:
    """Silicon probe for exact u8 P x s8 V via IGMMA.64x32x32.S32.S8.S8 (u8-128 XOR + 128*sum(V)) + dp4a row-sum."""

    @cute.jit
    def __call__(
        self, mP: cute.Tensor, mVt: cute.Tensor, mOut: cute.Tensor, mRowSum: cute.Tensor, stream: cuda.CUstream
    ):
        s8 = cutlass.Int8
        k_major = utils.LayoutEnum.ROW_MAJOR
        v_layout = sm90_utils.make_smem_layout_b(k_major, (64, DIMS, 64), s8, 1)
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            s8,
            s8,
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.K,
            cutlass.Int32,
            (1, 1, 1),
            (64, DIMS),
            warpgroup.OperandSource.RMEM,
        )

        @cute.struct
        class Storage:
            sv: cute.struct.Align[cute.struct.MemRange[s8, cute.cosize(v_layout)], 1024]
            svsum: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, DIMS], 128]

        self.storage = Storage
        self.kernel(pv_mma, mP, mVt, mOut, mRowSum, v_layout).launch(grid=[1, 1, 1], block=[WG, 1, 1], stream=stream)

    @cute.kernel
    def kernel(
        self,
        pv_mma: cute.TiledMma,
        mP: cute.Tensor,
        mVt: cute.Tensor,
        mOut: cute.Tensor,
        mRowSum: cute.Tensor,
        v_layout: cute.ComposedLayout,
    ):
        tidx, _, _ = cute.arch.thread_idx()
        storage = utils.SmemAllocator().allocate(self.storage)
        sV = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sVSum = storage.svsum.get_tensor(cute.make_layout(DIMS))
        for idx in cutlass.range_constexpr(16):
            e = idx * WG + tidx
            sV[e // 64, e % 64, 0] = mVt[e // 64, e % 64]
        if tidx < DIMS:
            col_s = cutlass.Int32(0)
            for k in cutlass.range_constexpr(64):
                col_s = col_s + cutlass.Int32(mVt[tidx, k])
            sVSum[tidx] = col_s * cutlass.Int32(128)
        cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        pv = pv_mma.get_slice(tidx)
        tOrV = pv_mma.make_fragment_B(pv.partition_B(sV))
        tOrP = pv.make_fragment_A(pv.partition_shape_A((SM90_QUERY_TILE, 64)))
        acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))

        w4, lr, lc = tidx // 32, (tidx % 32) // 4, tidx % 4
        lane = tidx % 32
        quad_base = (lane // 4) * 4
        src_a = quad_base + (lc % 2) * 2
        src_b = src_a + 1
        prmt_sel = cutlass.Int32(0x7632) if lc >= 2 else cutlass.Int32(0x5410)

        p_vals = cute.make_rmem_tensor((32, 2), cutlass.Float32)
        for h2 in cutlass.range_constexpr(2):
            for j in cutlass.range_constexpr(8):
                for i in cutlass.range_constexpr(2):
                    for kk in cutlass.range_constexpr(2):
                        r = 64 * h2 + 16 * w4 + 8 * i + lr
                        c = 8 * j + 2 * lc + kk
                        p_vals[4 * j + 2 * i + kk, h2] = mP[r, c]

        row_sum = cute.make_rmem_tensor((4,), cutlass.Int32)
        row_sum.fill(0)
        for h2 in cutlass.range_constexpr(2):
            for kb in cutlass.range_constexpr(2):
                b = 16 * kb
                p_slice = cute.make_tensor(
                    cute.recast_tensor(tOrP[None, h2, kb], cutlass.Int32).iterator, cute.make_layout(4)
                )
                w0 = pack_f32x4_u8_local(p_vals[b + 0, h2], p_vals[b + 1, h2], p_vals[b + 4, h2], p_vals[b + 5, h2])
                w1 = pack_f32x4_u8_local(p_vals[b + 2, h2], p_vals[b + 3, h2], p_vals[b + 6, h2], p_vals[b + 7, h2])
                w2 = pack_f32x4_u8_local(p_vals[b + 8, h2], p_vals[b + 9, h2], p_vals[b + 12, h2], p_vals[b + 13, h2])
                w3 = pack_f32x4_u8_local(p_vals[b + 10, h2], p_vals[b + 11, h2], p_vals[b + 14, h2], p_vals[b + 15, h2])
                row_sum[2 * h2] = dp4a_u8_sum(w0, dp4a_u8_sum(w2, row_sum[2 * h2]))
                row_sum[1 + 2 * h2] = dp4a_u8_sum(w1, dp4a_u8_sum(w3, row_sum[1 + 2 * h2]))
                p_slice[0] = xor_u8_to_s8_x4(quad_shuffle_u8x4(w0, src_a, src_b, prmt_sel))
                p_slice[1] = xor_u8_to_s8_x4(quad_shuffle_u8x4(w1, src_a, src_b, prmt_sel))
                p_slice[2] = xor_u8_to_s8_x4(quad_shuffle_u8x4(w2, src_a, src_b, prmt_sel))
                p_slice[3] = xor_u8_to_s8_x4(quad_shuffle_u8x4(w3, src_a, src_b, prmt_sel))

        warpgroup.fence()
        pv_mma.set(warpgroup.Field.ACCUMULATE, False)
        cute.gemm(pv_mma, acc_o, tOrP[None, None, 0], tOrV[None, None, 0, 0], acc_o)
        pv_mma.set(warpgroup.Field.ACCUMULATE, True)
        cute.gemm(pv_mma, acc_o, tOrP[None, None, 1], tOrV[None, None, 1, 0], acc_o)
        warpgroup.commit_group()
        warpgroup.wait_group(0)

        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                s_tot = quad_sum_f32(cutlass.Float32(row_sum[i2 + 2 * h2]))
                r = 64 * h2 + 16 * w4 + 8 * i2 + lr
                if lc == 0:
                    mRowSum[r] = cutlass.Int32(s_tot)
            for v in cutlass.range_constexpr(16):
                r = 64 * h2 + 16 * w4 + 8 * ((v // 2) % 2) + lr
                d = 8 * (v // 4) + 2 * lc + v % 2
                mOut[r, d] = acc_o[v, h2, 0] + sVSum[d]


@cute.jit
def wait_mbar(bars, index, phase, budget, sFails, sProgAll, wg, i, g, fast_wait=False, field=16):
    """Wait for mbarrier phase: hardware NANOSLEEP.SYNCS when fast_wait=True, else bounded_wait."""
    if cutlass.const_expr(fast_wait):
        done = cute.arch.mbarrier_try_wait(bars + index, phase)
        if not done:
            cute.arch.mbarrier_wait(bars + index, phase)
    else:
        bounded_wait(bars, index, phase, budget, sFails, sProgAll, wg, i, g, field)


@cute.jit
def load_qkv_bf16(
    tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, sFails, sProgAll,
    block, mine, n_rg, n_qt, n_kt, band, sr, sq, fence, budget, lane, q_stages,
    row_group=SM90_ROW_GROUP, field=16, fast_wait=False,
):
    """Producer KV_WARP: TMA loads of BF16 Q, K, and V (8 KiB/row each) for ``row_group`` in {2, 3}."""
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
        if fence != 0 and i > 0:
            meet_fence()
        qs = i % q_stages
        if lane == 0:
            wait_mbar(
                bars, Q_EMPTY + qs, ((i // q_stages) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g, fast_wait, field
            )
            cute.arch.mbarrier_arrive_and_expect_tx(bars + Q_FULL + qs, row_group * TILE_BYTES_BF16)
        for j in cutlass.range_constexpr(row_group):
            row = rg * row_group + j
            if row > band - 1:
                row = band - 1
            gQ = cute.local_tile(tQ, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
            tQs, tQg = cpasync.tma_partition(
                tma_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gQ, 0, 2)
            )
            cute.copy(tma_q, tQg[None, qt], tQs[None, qs * row_group + j], tma_bar_ptr=bars + Q_FULL + qs)
        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            if lane == 0:
                wait_mbar(
                    bars, KV_EMPTY + s, ((g // KV_STAGES) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g, fast_wait, field
                )
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bars + KV_FULL + s, 2 * row_group * TILE_BYTES_BF16
                )
            for j in cutlass.range_constexpr(row_group):
                row = rg * row_group + j
                if row > band - 1:
                    row = band - 1
                gK = cute.local_tile(tK, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                tKs, tKg = cpasync.tma_partition(
                    tma_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gK, 0, 2)
                )
                cute.copy(tma_k, tKg[None, kt], tKs[None, s * row_group + j], tma_bar_ptr=bars + KV_FULL + s)
                gV = cute.local_tile(tV, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                tVs, tVg = cpasync.tma_partition(
                    tma_v, 0, cute.make_layout(1), cute.group_modes(sV, 0, 2), cute.group_modes(gV, 0, 2)
                )
                cute.copy(tma_v, tVg[None, kt], tVs[None, s * row_group + j], tma_bar_ptr=bars + KV_FULL + s)
            g = g + 1


@cute.jit
def load_qkv_bf16_vi8(
    tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, sFails, sProgAll,
    block, mine, n_rg, n_qt, n_kt, band, sr, sq, fence, budget, lane, q_stages, field=16,
):
    """Producer KV_WARP: TMA loads of BF16 Q/K (8 KiB/row) + INT8 K-major V^T (4 KiB/row)."""
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
        if fence != 0 and i > 0:
            meet_fence()
        qs = i % q_stages
        if lane == 0:
            bounded_wait(bars, Q_EMPTY + qs, ((i // q_stages) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g, field)
            cute.arch.mbarrier_arrive_and_expect_tx(bars + Q_FULL + qs, SM90_ROW_GROUP * TILE_BYTES_BF16)
        for j in cutlass.range_constexpr(SM90_ROW_GROUP):
            row = rg * SM90_ROW_GROUP + j
            if row > band - 1:
                row = band - 1
            gQ = cute.local_tile(tQ, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
            tQs, tQg = cpasync.tma_partition(
                tma_q, 0, cute.make_layout(1), cute.group_modes(sQ, 0, 2), cute.group_modes(gQ, 0, 2)
            )
            cute.copy(tma_q, tQg[None, qt], tQs[None, qs * SM90_ROW_GROUP + j], tma_bar_ptr=bars + Q_FULL + qs)
        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            if lane == 0:
                bounded_wait(bars, KV_EMPTY + s, ((g // KV_STAGES) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g, field)
                cute.arch.mbarrier_arrive_and_expect_tx(
                    bars + KV_FULL + s, SM90_ROW_GROUP * (TILE_BYTES_BF16 + TILE_BYTES_VI8)
                )
            for j in cutlass.range_constexpr(SM90_ROW_GROUP):
                row = rg * SM90_ROW_GROUP + j
                if row > band - 1:
                    row = band - 1
                gK = cute.local_tile(tK, (SM90_QUERY_TILE, DIMS), (None, 0, row, head))
                tKs, tKg = cpasync.tma_partition(
                    tma_k, 0, cute.make_layout(1), cute.group_modes(sK, 0, 2), cute.group_modes(gK, 0, 2)
                )
                cute.copy(tma_k, tKg[None, kt], tKs[None, s * SM90_ROW_GROUP + j], tma_bar_ptr=bars + KV_FULL + s)
                gV = cute.local_tile(tV, (DIMS, SM90_KEY_TILE), (0, None, row, head))
                tVs, tVg = cpasync.tma_partition(
                    tma_v, 0, cute.make_layout(1), cute.group_modes(sV, 0, 2), cute.group_modes(gV, 0, 2)
                )
                cute.copy(tma_v, tVg[None, kt], tVs[None, s * SM90_ROW_GROUP + j], tma_bar_ptr=bars + KV_FULL + s)
            g = g + 1


@cute.jit
def load_bias_step_ring(
    mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
    block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
    step_words, b_stages, field=16, fast_wait=False,
):
    """Producer BIAS_WARP: 1 bulk copy per 128-key step of ``step_words`` Int32 words into ``b_stages`` ring."""
    step_copy = cute.make_copy_atom(
        cpasync.CopyBulkG2SOp(), cutlass.Int32, num_bits_per_copy=step_words * 32
    )
    b_empty_base = B_FULL_BASE + b_stages
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
        if fence != 0 and i > 0:
            meet_fence()
        for kt in cutlass.range(n_kt, unroll=1):
            bs = g % b_stages
            if lane == 0:
                wait_mbar(
                    bars, b_empty_base + bs, ((g // b_stages) % 2) ^ 1, budget, sFails, sProgAll, 0, i, g, fast_wait,
                    field,
                )
                cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL_BASE + bs, step_words * 4)
                step_idx = (head * n_qt + qt) * n_kt + kt
                src, dst = cpasync.group_bulk_copy_modes(mBias[step_idx, None], sB[None, bs])
                cute.copy(step_copy, src, dst, mbar_ptr=bars + B_FULL_BASE + bs)
                sProg[0] = cutlass.Int16(g + 1)
            if fence != 0 and kt == arrive_step and lane == 0:
                fence_arrive(mCounters, i, fence)
            g = g + 1


@cute.jit
def load_bias_c64_ring(
    mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
    block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
    step_words, b_stages, field=16, fast_wait=False,
):
    """Producer BIAS_WARP: 1 bulk copy per 64-key FP32 chunk (32 KiB) into ``b_stages`` ring."""
    step_copy = cute.make_copy_atom(
        cpasync.CopyBulkG2SOp(), cutlass.Int32, num_bits_per_copy=step_words * 32
    )
    b_empty_base = B_FULL_BASE + b_stages
    j = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        head, rg, qt = decode(block + i * SM90_BLOCKS, n_rg, n_qt, sr, sq)
        if fence != 0 and i > 0:
            meet_fence()
        for kt in cutlass.range(n_kt, unroll=1):
            for c in cutlass.range_constexpr(2):
                bs = j % b_stages
                if lane == 0:
                    wait_mbar(
                        bars, b_empty_base + bs, ((j // b_stages) % 2) ^ 1, budget, sFails, sProgAll, 0, i, j,
                        fast_wait, field,
                    )
                    cute.arch.mbarrier_arrive_and_expect_tx(bars + B_FULL_BASE + bs, step_words * 4)
                    chunk_idx = (head * n_qt + qt) * (n_kt * 2) + kt * 2 + c
                    src, dst = cpasync.group_bulk_copy_modes(mBias[chunk_idx, None], sB[None, bs])
                    cute.copy(step_copy, src, dst, mbar_ptr=bars + B_FULL_BASE + bs)
                    sProg[0] = cutlass.Int16(kt + 1)
                j = j + 1
            if fence != 0 and kt == arrive_step and lane == 0:
                fence_arrive(mCounters, i, fence)


@cute.jit
def lazy_max_update_mp(l_local, m_log2, mx, r, scale_log2, alpha_run, grew, use_sum_mma=False):
    """Exact lazy running max in log2 domain (drops neg_run[4], saves 4 live FP32 registers)."""
    mx_l2 = mx * scale_log2
    if cute.arch.vote_any_sync(mx_l2 > m_log2[r]):
        mx_l2 = cute.arch.warp_reduction_max(mx_l2, threads_in_group=4)
        old = m_log2[r]
        new = cute.arch.fmax(old, mx_l2)
        grow = (new - old) > 0.0
        if cute.arch.vote_any_sync(grow):
            alpha = cutlass.Float32(
                cutlass.select_(grow, cute.math.exp2(old - new, fastmath=True), 1.0)
            )
            m_log2[r] = cutlass.select_(grow, new, old)
            if cutlass.const_expr(not use_sum_mma):
                l_local[r] = l_local[r] * alpha
            alpha_run[r] = alpha
            grew[0] = cutlass.Int32(1)
    m = m_log2[r]
    return cutlass.Float32(cutlass.select_(m == -cutlass.Float32.inf, 0.0, -m))


@cute.jit
def tree_max_row(acc_s, h2, i, nj):
    """Balanced tree max over 2*nj values (depth 3 for nj=4, depth 4 for nj=8 — breaks serial FMNMX chain)."""
    if cutlass.const_expr(nj == 8):
        m0 = cute.arch.fmax(acc_s[2 * i + 0, h2, 0], acc_s[2 * i + 1, h2, 0])
        m1 = cute.arch.fmax(acc_s[2 * i + 4, h2, 0], acc_s[2 * i + 5, h2, 0])
        m2 = cute.arch.fmax(acc_s[2 * i + 8, h2, 0], acc_s[2 * i + 9, h2, 0])
        m3 = cute.arch.fmax(acc_s[2 * i + 12, h2, 0], acc_s[2 * i + 13, h2, 0])
        m4 = cute.arch.fmax(acc_s[2 * i + 16, h2, 0], acc_s[2 * i + 17, h2, 0])
        m5 = cute.arch.fmax(acc_s[2 * i + 20, h2, 0], acc_s[2 * i + 21, h2, 0])
        m6 = cute.arch.fmax(acc_s[2 * i + 24, h2, 0], acc_s[2 * i + 25, h2, 0])
        m7 = cute.arch.fmax(acc_s[2 * i + 28, h2, 0], acc_s[2 * i + 29, h2, 0])
        q0 = cute.arch.fmax(m0, m1)
        q1 = cute.arch.fmax(m2, m3)
        q2 = cute.arch.fmax(m4, m5)
        q3 = cute.arch.fmax(m6, m7)
        return cute.arch.fmax(cute.arch.fmax(q0, q1), cute.arch.fmax(q2, q3))
    else:
        m0 = cute.arch.fmax(acc_s[2 * i + 0, h2, 0], acc_s[2 * i + 1, h2, 0])
        m1 = cute.arch.fmax(acc_s[2 * i + 4, h2, 0], acc_s[2 * i + 5, h2, 0])
        m2 = cute.arch.fmax(acc_s[2 * i + 8, h2, 0], acc_s[2 * i + 9, h2, 0])
        m3 = cute.arch.fmax(acc_s[2 * i + 12, h2, 0], acc_s[2 * i + 13, h2, 0])
        return cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))


@cute.jit
def softmax_chunk_mp(
    acc_s, acc_s_i32, l_local, m_log2, scale_log2, nj, alpha_run, grew,
    use_sum_mma=False, raw_max=False, neg_run=None, poly_div=0,
):
    """Online softmax with balanced tree max + packed cvt.rn.bf16x2.f32 (+ optional raw_max / FMA poly share)."""
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = tree_max_row(acc_s, h2, i, nj)
            if cutlass.const_expr(raw_max):
                _update_row_max_raw(m_log2, neg_run, l_local, mx, r, scale_log2, alpha_run, grew, use_sum_mma)
                neg = neg_run[r]
            else:
                neg = lazy_max_update_mp(l_local, m_log2, mx, r, scale_log2, alpha_run, grew, use_sum_mma)
            if cutlass.const_expr(use_sum_mma):
                for j in cutlass.range_constexpr(nj):
                    v0 = 4 * j + 2 * i
                    x0 = acc_s[v0, h2, 0] * scale_log2 + neg
                    x1 = acc_s[v0 + 1, h2, 0] * scale_log2 + neg
                    use_poly0 = (poly_div == 8 and j == 0) or (poly_div == 4 and (j == 0 or j == 2))
                    if cutlass.const_expr(use_poly0):
                        p0 = exp2_poly_c0_1(x0)
                    else:
                        p0 = cute.math.exp2(x0, fastmath=True)
                    p1 = cute.math.exp2(x1, fastmath=True)
                    acc_s_i32[v0, h2, 0] = pack_bf16x2(p0, p1)
            else:
                psum = cutlass.Float32(0.0)
                for j in cutlass.range_constexpr(nj):
                    v0 = 4 * j + 2 * i
                    x0 = acc_s[v0, h2, 0] * scale_log2 + neg
                    x1 = acc_s[v0 + 1, h2, 0] * scale_log2 + neg
                    use_poly0 = (poly_div == 8 and j == 0) or (poly_div == 4 and (j == 0 or j == 2))
                    if cutlass.const_expr(use_poly0):
                        p0 = exp2_poly_c0_1(x0)
                    else:
                        p0 = cute.math.exp2(x0, fastmath=True)
                    p1 = cute.math.exp2(x1, fastmath=True)
                    acc_s_i32[v0, h2, 0] = pack_bf16x2(p0, p1)
                    psum = psum + p0 + p1
                l_local[r] = l_local[r] + psum


@cute.jit
def softmax_chunk_mp_direct(
    acc_s, tOrP_dst, l_local, m_log2, scale_log2, nj, alpha_run, grew,
    use_sum_mma=False, poly_div=0,
):
    """Interleaved online softmax writing directly to tOrP_dst (for pure dbl_p without neg_run[4])."""
    for h2 in cutlass.range_constexpr(2):
        mx0 = tree_max_row(acc_s, h2, 0, nj)
        neg0 = lazy_max_update_mp(l_local, m_log2, mx0, 2 * h2, scale_log2, alpha_run, grew, use_sum_mma)
        mx1 = tree_max_row(acc_s, h2, 1, nj)
        neg1 = lazy_max_update_mp(l_local, m_log2, mx1, 1 + 2 * h2, scale_log2, alpha_run, grew, use_sum_mma)
        for kb in cutlass.range_constexpr(2):
            b = 8 * kb
            p_slice = cute.make_tensor(
                cute.recast_tensor(tOrP_dst[None, h2, kb], cutlass.Int32).iterator, cute.make_layout(4)
            )
            x00 = acc_s[b + 0, h2, 0] * scale_log2 + neg0
            x01 = acc_s[b + 1, h2, 0] * scale_log2 + neg0
            x10 = acc_s[b + 2, h2, 0] * scale_log2 + neg1
            x11 = acc_s[b + 3, h2, 0] * scale_log2 + neg1
            x20 = acc_s[b + 4, h2, 0] * scale_log2 + neg0
            x21 = acc_s[b + 5, h2, 0] * scale_log2 + neg0
            x30 = acc_s[b + 6, h2, 0] * scale_log2 + neg1
            x31 = acc_s[b + 7, h2, 0] * scale_log2 + neg1
            use_poly0 = (poly_div == 8 and kb == 0) or (poly_div == 4)
            if cutlass.const_expr(use_poly0):
                p00 = exp2_poly_c0_1(x00)
                p10 = exp2_poly_c0_1(x10)
            else:
                p00 = cute.math.exp2(x00, fastmath=True)
                p10 = cute.math.exp2(x10, fastmath=True)
            p01 = cute.math.exp2(x01, fastmath=True)
            p11 = cute.math.exp2(x11, fastmath=True)
            p20 = cute.math.exp2(x20, fastmath=True)
            p21 = cute.math.exp2(x21, fastmath=True)
            p30 = cute.math.exp2(x30, fastmath=True)
            p31 = cute.math.exp2(x31, fastmath=True)
            p_slice[0] = pack_bf16x2(p00, p01)
            p_slice[1] = pack_bf16x2(p10, p11)
            p_slice[2] = pack_bf16x2(p20, p21)
            p_slice[3] = pack_bf16x2(p30, p31)
            if cutlass.const_expr(not use_sum_mma):
                l_local[2 * h2] = l_local[2 * h2] + (p00 + p01) + (p20 + p21)
                l_local[1 + 2 * h2] = l_local[1 + 2 * h2] + (p10 + p11) + (p30 + p31)


@cute.jit
def _update_row_max_raw(m_run, neg_run, l_local, mx, r, scale_log2, alpha_run, grew, use_sum_mma=False):
    """Exact lazy row-max update in raw score domain (zero hot-path FMUL/FSETP/FSEL)."""
    if cute.arch.vote_any_sync(mx > m_run[r]):
        mx = cute.arch.warp_reduction_max(mx, threads_in_group=4)
        old = m_run[r]
        new = cute.arch.fmax(old, mx)
        grow = (new - old) > 0.0
        if cute.arch.vote_any_sync(grow):
            alpha = cutlass.Float32(
                cutlass.select_(grow, cute.math.exp2((old - new) * scale_log2, fastmath=True), 1.0)
            )
            m_run[r] = cutlass.select_(grow, new, old)
            if cutlass.const_expr(not use_sum_mma):
                l_local[r] = l_local[r] * alpha
            alpha_run[r] = alpha
            grew[0] = cutlass.Int32(1)
        m = m_run[r]
        neg_run[r] = cutlass.Float32(cutlass.select_(m == -cutlass.Float32.inf, 0.0, -m * scale_log2))


@cute.jit
def softmax_chunk_mp_fused(
    acc_s, acc_s_i32, tOrP_dst, l_local, m_run, neg_run, scale_log2, nj, alpha_run, grew,
    use_sum_mma=False, direct_torp=False,
):
    """Combined 4-row warp vote + raw m_run/neg_run + flat branchless exp2/pack_bf16x2 superblock."""
    mx0 = tree_max_row(acc_s, 0, 0, nj)
    mx1 = tree_max_row(acc_s, 0, 1, nj)
    mx2 = tree_max_row(acc_s, 1, 0, nj)
    mx3 = tree_max_row(acc_s, 1, 1, nj)
    any_gt = (mx0 > m_run[0]) | (mx1 > m_run[1]) | (mx2 > m_run[2]) | (mx3 > m_run[3])
    if cute.arch.vote_any_sync(any_gt):
        _update_row_max_raw(m_run, neg_run, l_local, mx0, 0, scale_log2, alpha_run, grew, use_sum_mma)
        _update_row_max_raw(m_run, neg_run, l_local, mx1, 1, scale_log2, alpha_run, grew, use_sum_mma)
        _update_row_max_raw(m_run, neg_run, l_local, mx2, 2, scale_log2, alpha_run, grew, use_sum_mma)
        _update_row_max_raw(m_run, neg_run, l_local, mx3, 3, scale_log2, alpha_run, grew, use_sum_mma)

    if cutlass.const_expr(direct_torp):
        for h2 in cutlass.range_constexpr(2):
            neg0 = neg_run[2 * h2]
            neg1 = neg_run[1 + 2 * h2]
            for kb in cutlass.range_constexpr(2):
                b = 8 * kb
                p_slice = cute.make_tensor(
                    cute.recast_tensor(tOrP_dst[None, h2, kb], cutlass.Int32).iterator, cute.make_layout(4)
                )
                p00 = cute.math.exp2(acc_s[b + 0, h2, 0] * scale_log2 + neg0, fastmath=True)
                p01 = cute.math.exp2(acc_s[b + 1, h2, 0] * scale_log2 + neg0, fastmath=True)
                p10 = cute.math.exp2(acc_s[b + 2, h2, 0] * scale_log2 + neg1, fastmath=True)
                p11 = cute.math.exp2(acc_s[b + 3, h2, 0] * scale_log2 + neg1, fastmath=True)
                p20 = cute.math.exp2(acc_s[b + 4, h2, 0] * scale_log2 + neg0, fastmath=True)
                p21 = cute.math.exp2(acc_s[b + 5, h2, 0] * scale_log2 + neg0, fastmath=True)
                p30 = cute.math.exp2(acc_s[b + 6, h2, 0] * scale_log2 + neg1, fastmath=True)
                p31 = cute.math.exp2(acc_s[b + 7, h2, 0] * scale_log2 + neg1, fastmath=True)
                p_slice[0] = pack_bf16x2(p00, p01)
                p_slice[1] = pack_bf16x2(p10, p11)
                p_slice[2] = pack_bf16x2(p20, p21)
                p_slice[3] = pack_bf16x2(p30, p31)
                if cutlass.const_expr(not use_sum_mma):
                    l_local[2 * h2] = l_local[2 * h2] + (p00 + p01) + (p20 + p21)
                    l_local[1 + 2 * h2] = l_local[1 + 2 * h2] + (p10 + p11) + (p30 + p31)
    else:
        for h2 in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(2):
                r = i + 2 * h2
                neg = neg_run[r]
                if cutlass.const_expr(use_sum_mma):
                    for j in cutlass.range_constexpr(nj):
                        v0 = 4 * j + 2 * i
                        p0 = cute.math.exp2(acc_s[v0, h2, 0] * scale_log2 + neg, fastmath=True)
                        p1 = cute.math.exp2(acc_s[v0 + 1, h2, 0] * scale_log2 + neg, fastmath=True)
                        acc_s_i32[v0, h2, 0] = pack_bf16x2(p0, p1)
                else:
                    psum = cutlass.Float32(0.0)
                    for j in cutlass.range_constexpr(nj):
                        v0 = 4 * j + 2 * i
                        p0 = cute.math.exp2(acc_s[v0, h2, 0] * scale_log2 + neg, fastmath=True)
                        p1 = cute.math.exp2(acc_s[v0 + 1, h2, 0] * scale_log2 + neg, fastmath=True)
                        acc_s_i32[v0, h2, 0] = pack_bf16x2(p0, p1)
                        psum = psum + p0 + p1
                    l_local[r] = l_local[r] + psum


@cute.jit
def softmax_chunk_mp_spec_init(
    acc_s, tOrP_dst, m_log2, neg_m, scale_log2, clamp_floor=False, valid=None,
):
    """Initialize running max on chunk 0 (kt=0, c=0) and write packed BF16 P directly into tOrP_dst."""
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = cute.arch.warp_reduction_max(tree_max_row(acc_s, h2, i, 4), threads_in_group=4)
            mx_l2 = mx * scale_log2
            if cutlass.const_expr(clamp_floor):
                use_raw = (mx_l2 > -cutlass.Float32.inf) & ((valid == 0) | (mx_l2 > cutlass.Float32(-1.0e5)))
                m_safe = cutlass.Float32(cutlass.select_(use_raw, mx_l2, -64.0))
            else:
                finite = mx_l2 > -cutlass.Float32.inf
                m_safe = cutlass.Float32(cutlass.select_(finite, mx_l2, -100.0))
            m_log2[r] = m_safe
            neg_m[r] = -m_safe
    for h2 in cutlass.range_constexpr(2):
        neg0 = neg_m[2 * h2]
        neg1 = neg_m[1 + 2 * h2]
        for kb in cutlass.range_constexpr(2):
            b = 8 * kb
            p_slice = cute.make_tensor(
                cute.recast_tensor(tOrP_dst[None, h2, kb], cutlass.Int32).iterator, cute.make_layout(4)
            )
            p00 = cute.math.exp2(acc_s[b + 0, h2, 0] * scale_log2 + neg0, fastmath=True)
            p01 = cute.math.exp2(acc_s[b + 1, h2, 0] * scale_log2 + neg0, fastmath=True)
            p_slice[0] = pack_bf16x2(p00, p01)
            p10 = cute.math.exp2(acc_s[b + 2, h2, 0] * scale_log2 + neg1, fastmath=True)
            p11 = cute.math.exp2(acc_s[b + 3, h2, 0] * scale_log2 + neg1, fastmath=True)
            p_slice[1] = pack_bf16x2(p10, p11)
            p20 = cute.math.exp2(acc_s[b + 4, h2, 0] * scale_log2 + neg0, fastmath=True)
            p21 = cute.math.exp2(acc_s[b + 5, h2, 0] * scale_log2 + neg0, fastmath=True)
            p_slice[2] = pack_bf16x2(p20, p21)
            p30 = cute.math.exp2(acc_s[b + 6, h2, 0] * scale_log2 + neg1, fastmath=True)
            p31 = cute.math.exp2(acc_s[b + 7, h2, 0] * scale_log2 + neg1, fastmath=True)
            p_slice[3] = pack_bf16x2(p30, p31)


@cute.jit
def softmax_chunk_mp_spec_fast(acc_s, tOrP_dst, neg_m, scale_log2, inplace_acc=False):
    """Speculative post-F2FP softmax fast-path -> tOrP_dst + VIMNMX3.U16x2 bound check."""
    thresh = cutlass.Int32(0x43804380)  # BF16 [256.0, 256.0]; exp2 outputs >= 0 so u16 order matches BF16.
    m_acc = thresh
    for h2 in cutlass.range_constexpr(2):
        neg0 = neg_m[2 * h2]
        neg1 = neg_m[1 + 2 * h2]
        ps0 = cute.make_tensor(cute.recast_tensor(tOrP_dst[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4))
        ps1 = cute.make_tensor(cute.recast_tensor(tOrP_dst[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4))
        if cutlass.const_expr(inplace_acc):
            for k in cutlass.range_constexpr(16):
                neg_k = neg0 if cutlass.const_expr((k // 2) % 2 == 0) else neg1
                acc_s[k, h2, 0] = acc_s[k, h2, 0] * scale_log2 + neg_k
            w0 = pack_bf16x2(
                cute.math.exp2(acc_s[0, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[1, h2, 0], fastmath=True),
            )
            ps0[0] = w0
            w1 = pack_bf16x2(
                cute.math.exp2(acc_s[2, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[3, h2, 0], fastmath=True),
            )
            ps0[1] = w1
            w2 = pack_bf16x2(
                cute.math.exp2(acc_s[4, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[5, h2, 0], fastmath=True),
            )
            ps0[2] = w2
            w3 = pack_bf16x2(
                cute.math.exp2(acc_s[6, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[7, h2, 0], fastmath=True),
            )
            ps0[3] = w3
            t0 = vmax3_u16x2(w0, w1, w2)
            w4 = pack_bf16x2(
                cute.math.exp2(acc_s[8, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[9, h2, 0], fastmath=True),
            )
            ps1[0] = w4
            w5 = pack_bf16x2(
                cute.math.exp2(acc_s[10, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[11, h2, 0], fastmath=True),
            )
            ps1[1] = w5
            w6 = pack_bf16x2(
                cute.math.exp2(acc_s[12, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[13, h2, 0], fastmath=True),
            )
            ps1[2] = w6
            w7 = pack_bf16x2(
                cute.math.exp2(acc_s[14, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[15, h2, 0], fastmath=True),
            )
            ps1[3] = w7
        else:
            w0 = pack_bf16x2(
                cute.math.exp2(acc_s[0, h2, 0] * scale_log2 + neg0, fastmath=True),
                cute.math.exp2(acc_s[1, h2, 0] * scale_log2 + neg0, fastmath=True),
            )
            ps0[0] = w0
            w1 = pack_bf16x2(
                cute.math.exp2(acc_s[2, h2, 0] * scale_log2 + neg1, fastmath=True),
                cute.math.exp2(acc_s[3, h2, 0] * scale_log2 + neg1, fastmath=True),
            )
            ps0[1] = w1
            w2 = pack_bf16x2(
                cute.math.exp2(acc_s[4, h2, 0] * scale_log2 + neg0, fastmath=True),
                cute.math.exp2(acc_s[5, h2, 0] * scale_log2 + neg0, fastmath=True),
            )
            ps0[2] = w2
            w3 = pack_bf16x2(
                cute.math.exp2(acc_s[6, h2, 0] * scale_log2 + neg1, fastmath=True),
                cute.math.exp2(acc_s[7, h2, 0] * scale_log2 + neg1, fastmath=True),
            )
            ps0[3] = w3
            t0 = vmax3_u16x2(w0, w1, w2)
            w4 = pack_bf16x2(
                cute.math.exp2(acc_s[8, h2, 0] * scale_log2 + neg0, fastmath=True),
                cute.math.exp2(acc_s[9, h2, 0] * scale_log2 + neg0, fastmath=True),
            )
            ps1[0] = w4
            w5 = pack_bf16x2(
                cute.math.exp2(acc_s[10, h2, 0] * scale_log2 + neg1, fastmath=True),
                cute.math.exp2(acc_s[11, h2, 0] * scale_log2 + neg1, fastmath=True),
            )
            ps1[1] = w5
            w6 = pack_bf16x2(
                cute.math.exp2(acc_s[12, h2, 0] * scale_log2 + neg0, fastmath=True),
                cute.math.exp2(acc_s[13, h2, 0] * scale_log2 + neg0, fastmath=True),
            )
            ps1[2] = w6
            w7 = pack_bf16x2(
                cute.math.exp2(acc_s[14, h2, 0] * scale_log2 + neg1, fastmath=True),
                cute.math.exp2(acc_s[15, h2, 0] * scale_log2 + neg1, fastmath=True),
            )
            ps1[3] = w7
        t1 = vmax3_u16x2(w3, w4, w5)
        t2 = vmax3_u16x2(w6, w7, m_acc)
        m_acc = vmax3_u16x2(t0, t1, t2)
    return m_acc


@cute.jit
def softmax_chunk_mp_spec_fast_inplace(acc_s, tOrP_dst, neg_m, scale_log2):
    """In-place variant of speculative softmax fast-path updating acc_s = acc_s * scale_log2 + neg_m."""
    return softmax_chunk_mp_spec_fast(acc_s, tOrP_dst, neg_m, scale_log2, inplace_acc=True)


@cute.jit
def _softmax_slow_apply(
    acc_s, tOrP_dst, acc_o, acc_l, m_log2, neg_m, scale_log2, alpha_run, grew,
    deferred=False, inplace_acc=False,
):
    for h2_s in cutlass.range_constexpr(2):
        for i_s in cutlass.range_constexpr(2):
            r_s = i_s + 2 * h2_s
            mx = cute.arch.warp_reduction_max(tree_max_row(acc_s, h2_s, i_s, 4), threads_in_group=4)
            if cutlass.const_expr(inplace_acc):
                delta = cute.arch.fmax(cutlass.Float32(0.0), mx)
                grow = delta > 0.0
                if cute.arch.vote_any_sync(grow):
                    alpha = cutlass.Float32(cutlass.select_(grow, cute.math.exp2(-delta, fastmath=True), 1.0))
                    m_new = m_log2[r_s] + delta
                    m_log2[r_s] = m_new
                    neg_m[r_s] = -m_new
                    if cutlass.const_expr(deferred):
                        alpha_run[r_s] = alpha
                        grew[0] = cutlass.Int32(1)
                    else:
                        for v_s in cutlass.range_constexpr(16):
                            if cutlass.const_expr((v_s // 2) % 2 == i_s):
                                acc_o[v_s, h2_s, 0] = acc_o[v_s, h2_s, 0] * alpha
                        acc_l[2 * i_s, h2_s, 0] = acc_l[2 * i_s, h2_s, 0] * alpha
                        acc_l[2 * i_s + 1, h2_s, 0] = acc_l[2 * i_s + 1, h2_s, 0] * alpha
                    for kb_s in cutlass.range_constexpr(2):
                        b_s = 8 * kb_s + 2 * i_s
                        ps = cute.make_tensor(
                            cute.recast_tensor(tOrP_dst[None, h2_s, kb_s], cutlass.Int32).iterator, cute.make_layout(4)
                        )
                        ps[i_s] = pack_bf16x2(
                            cute.math.exp2(acc_s[b_s + 0, h2_s, 0] - delta, fastmath=True),
                            cute.math.exp2(acc_s[b_s + 1, h2_s, 0] - delta, fastmath=True),
                        )
                        ps[i_s + 2] = pack_bf16x2(
                            cute.math.exp2(acc_s[b_s + 4, h2_s, 0] - delta, fastmath=True),
                            cute.math.exp2(acc_s[b_s + 5, h2_s, 0] - delta, fastmath=True),
                        )
            else:
                mx_l2 = mx * scale_log2
                old = m_log2[r_s]
                new = cute.arch.fmax(old, mx_l2)
                grow = (new - old) > 0.0
                if cute.arch.vote_any_sync(grow):
                    alpha = cutlass.Float32(
                        cutlass.select_(grow, cute.math.exp2(old - new, fastmath=True), 1.0)
                    )
                    m_cur = cutlass.Float32(cutlass.select_(grow, new, old))
                    m_log2[r_s] = m_cur
                    neg_cur = cutlass.Float32(cutlass.select_(m_cur > -cutlass.Float32.inf, -m_cur, 100.0))
                    neg_m[r_s] = neg_cur
                    if cutlass.const_expr(deferred):
                        alpha_run[r_s] = alpha
                        grew[0] = cutlass.Int32(1)
                    else:
                        for v_s in cutlass.range_constexpr(16):
                            if cutlass.const_expr((v_s // 2) % 2 == i_s):
                                acc_o[v_s, h2_s, 0] = acc_o[v_s, h2_s, 0] * alpha
                        acc_l[2 * i_s, h2_s, 0] = acc_l[2 * i_s, h2_s, 0] * alpha
                        acc_l[2 * i_s + 1, h2_s, 0] = acc_l[2 * i_s + 1, h2_s, 0] * alpha
                    for kb_s in cutlass.range_constexpr(2):
                        b_s = 8 * kb_s + 2 * i_s
                        ps = cute.make_tensor(
                            cute.recast_tensor(tOrP_dst[None, h2_s, kb_s], cutlass.Int32).iterator, cute.make_layout(4)
                        )
                        ps[i_s] = pack_bf16x2(
                            cute.math.exp2(acc_s[b_s + 0, h2_s, 0] * scale_log2 + neg_cur, fastmath=True),
                            cute.math.exp2(acc_s[b_s + 1, h2_s, 0] * scale_log2 + neg_cur, fastmath=True),
                        )
                        ps[i_s + 2] = pack_bf16x2(
                            cute.math.exp2(acc_s[b_s + 4, h2_s, 0] * scale_log2 + neg_cur, fastmath=True),
                            cute.math.exp2(acc_s[b_s + 5, h2_s, 0] * scale_log2 + neg_cur, fastmath=True),
                        )


@cute.jit
def softmax_chunk_mp_spec_slow(acc_s, tOrP_dst, acc_o, acc_l, m_log2, neg_m, scale_log2):
    """Slow-path exact max/rescale/recompute when any thread in warp overflows VIMNMX3 bound."""
    _softmax_slow_apply(acc_s, tOrP_dst, acc_o, acc_l, m_log2, neg_m, scale_log2, None, None, deferred=False, inplace_acc=False)


@cute.jit
def softmax_chunk_mp_spec_slow_inplace(acc_s, tOrP_dst, acc_o, acc_l, m_log2, neg_m):
    """In-place slow-path exact max/rescale/recompute after softmax_chunk_mp_spec_fast_inplace."""
    _softmax_slow_apply(acc_s, tOrP_dst, acc_o, acc_l, m_log2, neg_m, None, None, None, deferred=False, inplace_acc=True)


@cute.jit
def softmax_chunk_mp_spec_slow_deferred(acc_s, tOrP_dst, m_log2, neg_m, scale_log2, alpha_run, grew, inplace_acc=True):
    """Deferred slow-path softmax: records alpha_run & grew without reading/modifying acc_o or acc_l."""
    _softmax_slow_apply(
        acc_s, tOrP_dst, None, None, m_log2, neg_m, scale_log2, alpha_run, grew,
        deferred=True, inplace_acc=inplace_acc,
    )


@cute.jit
def softmax_chunk_mp_spec(acc_s, tOrP_dst, acc_o, acc_l, m_log2, neg_m, scale_log2, wait_before_rescale=False):
    """Speculative post-F2FP VIMNMX3.U16x2 softmax fast-path (<= 256.0 = +8.0 log2 skips max/SHFL/rescale)."""
    m_acc = softmax_chunk_mp_spec_fast(acc_s, tOrP_dst, neg_m, scale_log2)
    if cute.arch.vote_any_sync(m_acc != cutlass.Int32(0x43804380)):
        if cutlass.const_expr(wait_before_rescale):
            warpgroup.wait_group(0)
        softmax_chunk_mp_spec_slow(acc_s, tOrP_dst, acc_o, acc_l, m_log2, neg_m, scale_log2)


@cute.jit
def finish_spec_dblp_chunk(
    acc_s, p_cur, acc_o, acc_l, m_log2, neg_run, scale_log2, valid, vals_per_half,
    bars, sProg, g, wg, local, lane, release_prev=False, vote_before_wait=False, inplace_acc=False,
):
    """Overlap fast speculative softmax behind PV, drain group 0, then run slow path if needed."""
    warpgroup.wait_group(1)
    if valid == 0:
        for h2 in cutlass.range_constexpr(2):
            for v in cutlass.range_constexpr(vals_per_half):
                acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
    m_acc = softmax_chunk_mp_spec_fast(acc_s, p_cur, neg_run, scale_log2, inplace_acc=inplace_acc)
    if cutlass.const_expr(vote_before_wait):
        ovf = cute.arch.vote_any_sync(m_acc != cutlass.Int32(0x43804380))
        warpgroup.wait_group(0)
        if cutlass.const_expr(release_prev):
            warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
            if local == 0:
                sProg[wg] = cutlass.Int16(g)
        if ovf:
            if cutlass.const_expr(inplace_acc):
                softmax_chunk_mp_spec_slow_inplace(acc_s, p_cur, acc_o, acc_l, m_log2, neg_run)
            else:
                softmax_chunk_mp_spec_slow(acc_s, p_cur, acc_o, acc_l, m_log2, neg_run, scale_log2)
    else:
        warpgroup.wait_group(0)
        if cutlass.const_expr(release_prev):
            warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
            if local == 0:
                sProg[wg] = cutlass.Int16(g)
        if cute.arch.vote_any_sync(m_acc != cutlass.Int32(0x43804380)):
            if cutlass.const_expr(inplace_acc):
                softmax_chunk_mp_spec_slow_inplace(acc_s, p_cur, acc_o, acc_l, m_log2, neg_run)
            else:
                softmax_chunk_mp_spec_slow(acc_s, p_cur, acc_o, acc_l, m_log2, neg_run, scale_log2)


@cute.jit
def finish_spec_e2p_chunk(
    acc_s, tOrP, acc_o, acc_l, m_log2, neg_run, scale_log2, valid, vals_per_half,
    bars, sProg, g, wg, local, lane, release_prev=False, pre_ex2=16,
):
    """Single-tOrP split-EX2 softmax: run pre_ex2 EX2s before wait_group(0), fence with valid==0, pack into tOrP."""
    warpgroup.wait_group(1)
    for h2 in cutlass.range_constexpr(2):
        neg0 = neg_run[2 * h2]
        neg1 = neg_run[1 + 2 * h2]
        for k in cutlass.range_constexpr(16):
            neg_k = neg0 if cutlass.const_expr((k // 2) % 2 == 0) else neg1
            acc_s[k, h2, 0] = acc_s[k, h2, 0] * scale_log2 + neg_k
    pre_e = None
    if cutlass.const_expr(pre_ex2 > 0):
        pre_e = cute.make_rmem_tensor((pre_ex2,), cutlass.Float32)
        for h2 in cutlass.range_constexpr(2):
            for k in cutlass.range_constexpr(16):
                if cutlass.const_expr(16 * h2 + k < pre_ex2):
                    pre_e[16 * h2 + k] = cute.math.exp2(acc_s[k, h2, 0], fastmath=True)
    warpgroup.wait_group(0)
    if cutlass.const_expr(release_prev):
        warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)
    if valid == 0:
        masked_l2 = cutlass.Float32(MASKED) * scale_log2
        for h2 in cutlass.range_constexpr(2):
            neg0 = neg_run[2 * h2]
            neg1 = neg_run[1 + 2 * h2]
            for k in cutlass.range_constexpr(16):
                neg_k = neg0 if cutlass.const_expr((k // 2) % 2 == 0) else neg1
                acc_s[k, h2, 0] = cutlass.min(acc_s[k, h2, 0], masked_l2 + neg_k)
                if cutlass.const_expr(16 * h2 + k < pre_ex2):
                    pre_e[16 * h2 + k] = cute.math.exp2(acc_s[k, h2, 0], fastmath=True)
    thresh = cutlass.Int32(0x43804380)
    m_acc = thresh
    for h2 in cutlass.range_constexpr(2):
        ps0 = cute.make_tensor(
            cute.recast_tensor(tOrP[None, h2, 0], cutlass.Int32).iterator, cute.make_layout(4)
        )
        ps1 = cute.make_tensor(
            cute.recast_tensor(tOrP[None, h2, 1], cutlass.Int32).iterator, cute.make_layout(4)
        )
        base0 = 16 * h2
        if cutlass.const_expr(base0 + 7 < pre_ex2):
            w0 = pack_bf16x2(pre_e[base0 + 0], pre_e[base0 + 1])
            w1 = pack_bf16x2(pre_e[base0 + 2], pre_e[base0 + 3])
            w2 = pack_bf16x2(pre_e[base0 + 4], pre_e[base0 + 5])
            w3 = pack_bf16x2(pre_e[base0 + 6], pre_e[base0 + 7])
        else:
            w0 = pack_bf16x2(
                cute.math.exp2(acc_s[0, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[1, h2, 0], fastmath=True),
            )
            w1 = pack_bf16x2(
                cute.math.exp2(acc_s[2, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[3, h2, 0], fastmath=True),
            )
            w2 = pack_bf16x2(
                cute.math.exp2(acc_s[4, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[5, h2, 0], fastmath=True),
            )
            w3 = pack_bf16x2(
                cute.math.exp2(acc_s[6, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[7, h2, 0], fastmath=True),
            )
        ps0[0] = w0
        ps0[1] = w1
        ps0[2] = w2
        ps0[3] = w3
        t0 = vmax3_u16x2(w0, w1, w2)
        base1 = 16 * h2 + 8
        if cutlass.const_expr(base1 + 7 < pre_ex2):
            w4 = pack_bf16x2(pre_e[base1 + 0], pre_e[base1 + 1])
            w5 = pack_bf16x2(pre_e[base1 + 2], pre_e[base1 + 3])
            w6 = pack_bf16x2(pre_e[base1 + 4], pre_e[base1 + 5])
            w7 = pack_bf16x2(pre_e[base1 + 6], pre_e[base1 + 7])
        else:
            w4 = pack_bf16x2(
                cute.math.exp2(acc_s[8, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[9, h2, 0], fastmath=True),
            )
            w5 = pack_bf16x2(
                cute.math.exp2(acc_s[10, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[11, h2, 0], fastmath=True),
            )
            w6 = pack_bf16x2(
                cute.math.exp2(acc_s[12, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[13, h2, 0], fastmath=True),
            )
            w7 = pack_bf16x2(
                cute.math.exp2(acc_s[14, h2, 0], fastmath=True),
                cute.math.exp2(acc_s[15, h2, 0], fastmath=True),
            )
        ps1[0] = w4
        ps1[1] = w5
        ps1[2] = w6
        ps1[3] = w7
        t1 = vmax3_u16x2(w3, w4, w5)
        t2 = vmax3_u16x2(w6, w7, m_acc)
        m_acc = vmax3_u16x2(t0, t1, t2)
    if cute.arch.vote_any_sync(m_acc != thresh):
        softmax_chunk_mp_spec_slow_inplace(acc_s, tOrP, acc_o, acc_l, m_log2, neg_run)


@cute.jit
def tree_max_half(acc_s_h, i):
    """Balanced depth-3 tree max over 8 values of row i inside a single 64-row accumulator fragment."""
    m0 = cute.arch.fmax(acc_s_h[2 * i + 0, 0, 0], acc_s_h[2 * i + 1, 0, 0])
    m1 = cute.arch.fmax(acc_s_h[2 * i + 4, 0, 0], acc_s_h[2 * i + 5, 0, 0])
    m2 = cute.arch.fmax(acc_s_h[2 * i + 8, 0, 0], acc_s_h[2 * i + 9, 0, 0])
    m3 = cute.arch.fmax(acc_s_h[2 * i + 12, 0, 0], acc_s_h[2 * i + 13, 0, 0])
    return cute.arch.fmax(cute.arch.fmax(m0, m1), cute.arch.fmax(m2, m3))


@cute.jit
def softmax_half_spec_init(acc_s_h, tOrP_h, m_log2, neg_m, scale_log2, h2):
    """Initialize running max on chunk 0 (kt=0, c=0) for 64-row half ``h2`` and write tOrP_h."""
    for i in cutlass.range_constexpr(2):
        r = i + 2 * h2
        mx = cute.arch.warp_reduction_max(tree_max_half(acc_s_h, i), threads_in_group=4)
        mx_l2 = mx * scale_log2
        finite = mx_l2 > -cutlass.Float32.inf
        m_safe = cutlass.Float32(cutlass.select_(finite, mx_l2, -100.0))
        m_log2[r] = m_safe
        neg_m[r] = -m_safe
    neg0 = neg_m[2 * h2]
    neg1 = neg_m[1 + 2 * h2]
    for kb in cutlass.range_constexpr(2):
        b = 8 * kb
        p_slice = cute.make_tensor(
            cute.recast_tensor(tOrP_h[None, 0, kb], cutlass.Int32).iterator, cute.make_layout(4)
        )
        p_slice[0] = pack_bf16x2(
            cute.math.exp2(acc_s_h[b + 0, 0, 0] * scale_log2 + neg0, fastmath=True),
            cute.math.exp2(acc_s_h[b + 1, 0, 0] * scale_log2 + neg0, fastmath=True),
        )
        p_slice[1] = pack_bf16x2(
            cute.math.exp2(acc_s_h[b + 2, 0, 0] * scale_log2 + neg1, fastmath=True),
            cute.math.exp2(acc_s_h[b + 3, 0, 0] * scale_log2 + neg1, fastmath=True),
        )
        p_slice[2] = pack_bf16x2(
            cute.math.exp2(acc_s_h[b + 4, 0, 0] * scale_log2 + neg0, fastmath=True),
            cute.math.exp2(acc_s_h[b + 5, 0, 0] * scale_log2 + neg0, fastmath=True),
        )
        p_slice[3] = pack_bf16x2(
            cute.math.exp2(acc_s_h[b + 6, 0, 0] * scale_log2 + neg1, fastmath=True),
            cute.math.exp2(acc_s_h[b + 7, 0, 0] * scale_log2 + neg1, fastmath=True),
        )


@cute.jit
def softmax_half_spec(acc_s_h, tOrP_h, acc_o_h, acc_l_h, m_log2, neg_m, scale_log2, h2):
    """Speculative post-F2FP VIMNMX3.U16x2 softmax on 64-row half ``h2`` (zero wait_group needed on slow path)."""
    thresh = cutlass.Int32(0x43804380)
    neg0 = neg_m[2 * h2]
    neg1 = neg_m[1 + 2 * h2]
    ps0 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, 0, 0], cutlass.Int32).iterator, cute.make_layout(4))
    ps1 = cute.make_tensor(cute.recast_tensor(tOrP_h[None, 0, 1], cutlass.Int32).iterator, cute.make_layout(4))
    e0 = cute.math.exp2(acc_s_h[0, 0, 0] * scale_log2 + neg0, fastmath=True)
    e1 = cute.math.exp2(acc_s_h[1, 0, 0] * scale_log2 + neg0, fastmath=True)
    e2 = cute.math.exp2(acc_s_h[2, 0, 0] * scale_log2 + neg1, fastmath=True)
    e3 = cute.math.exp2(acc_s_h[3, 0, 0] * scale_log2 + neg1, fastmath=True)
    e4 = cute.math.exp2(acc_s_h[4, 0, 0] * scale_log2 + neg0, fastmath=True)
    e5 = cute.math.exp2(acc_s_h[5, 0, 0] * scale_log2 + neg0, fastmath=True)
    e6 = cute.math.exp2(acc_s_h[6, 0, 0] * scale_log2 + neg1, fastmath=True)
    e7 = cute.math.exp2(acc_s_h[7, 0, 0] * scale_log2 + neg1, fastmath=True)
    w0 = pack_bf16x2(e0, e1)
    w1 = pack_bf16x2(e2, e3)
    w2 = pack_bf16x2(e4, e5)
    w3 = pack_bf16x2(e6, e7)
    ps0[0] = w0
    ps0[1] = w1
    ps0[2] = w2
    ps0[3] = w3
    t0 = vmax3_u16x2(w0, w1, w2)
    e8 = cute.math.exp2(acc_s_h[8, 0, 0] * scale_log2 + neg0, fastmath=True)
    e9 = cute.math.exp2(acc_s_h[9, 0, 0] * scale_log2 + neg0, fastmath=True)
    e10 = cute.math.exp2(acc_s_h[10, 0, 0] * scale_log2 + neg1, fastmath=True)
    e11 = cute.math.exp2(acc_s_h[11, 0, 0] * scale_log2 + neg1, fastmath=True)
    e12 = cute.math.exp2(acc_s_h[12, 0, 0] * scale_log2 + neg0, fastmath=True)
    e13 = cute.math.exp2(acc_s_h[13, 0, 0] * scale_log2 + neg0, fastmath=True)
    e14 = cute.math.exp2(acc_s_h[14, 0, 0] * scale_log2 + neg1, fastmath=True)
    e15 = cute.math.exp2(acc_s_h[15, 0, 0] * scale_log2 + neg1, fastmath=True)
    w4 = pack_bf16x2(e8, e9)
    w5 = pack_bf16x2(e10, e11)
    w6 = pack_bf16x2(e12, e13)
    w7 = pack_bf16x2(e14, e15)
    ps1[0] = w4
    ps1[1] = w5
    ps1[2] = w6
    ps1[3] = w7
    t1 = vmax3_u16x2(w3, w4, w5)
    t2 = vmax3_u16x2(w6, w7, thresh)
    m_acc = vmax3_u16x2(t0, t1, t2)

    if cute.arch.vote_any_sync(m_acc != thresh):
        for i_s in cutlass.range_constexpr(2):
            r_s = i_s + 2 * h2
            mx = cute.arch.warp_reduction_max(tree_max_half(acc_s_h, i_s), threads_in_group=4)
            mx_l2 = mx * scale_log2
            old = m_log2[r_s]
            new = cute.arch.fmax(old, mx_l2)
            grow = (new - old) > 0.0
            if cute.arch.vote_any_sync(grow):
                alpha = cutlass.Float32(
                    cutlass.select_(grow, cute.math.exp2(old - new, fastmath=True), 1.0)
                )
                m_cur = cutlass.Float32(cutlass.select_(grow, new, old))
                m_log2[r_s] = m_cur
                neg_cur = cutlass.Float32(cutlass.select_(m_cur > -cutlass.Float32.inf, -m_cur, 100.0))
                neg_m[r_s] = neg_cur
                for v_s in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v_s // 2) % 2 == i_s):
                        acc_o_h[v_s, 0, 0] = acc_o_h[v_s, 0, 0] * alpha
                acc_l_h[2 * i_s, 0, 0] = acc_l_h[2 * i_s, 0, 0] * alpha
                acc_l_h[2 * i_s + 1, 0, 0] = acc_l_h[2 * i_s + 1, 0, 0] * alpha
                for kb_s in cutlass.range_constexpr(2):
                    b_s = 8 * kb_s + 2 * i_s
                    ps = cute.make_tensor(
                        cute.recast_tensor(tOrP_h[None, 0, kb_s], cutlass.Int32).iterator, cute.make_layout(4)
                    )
                    ps[i_s] = pack_bf16x2(
                        cute.math.exp2(acc_s_h[b_s + 0, 0, 0] * scale_log2 + neg_cur, fastmath=True),
                        cute.math.exp2(acc_s_h[b_s + 1, 0, 0] * scale_log2 + neg_cur, fastmath=True),
                    )
                    ps[i_s + 2] = pack_bf16x2(
                        cute.math.exp2(acc_s_h[b_s + 4, 0, 0] * scale_log2 + neg_cur, fastmath=True),
                        cute.math.exp2(acc_s_h[b_s + 5, 0, 0] * scale_log2 + neg_cur, fastmath=True),
                    )


@cute.jit
def unpack_bias_half(acc_s_h, acc_b_h, sBt_bf16, b2, sBt_f32, local, c, bs_step, bs_c, sub_c, h2, bias_is_f32c64):
    """Unpack 64-row half ``h2`` of BF16 or FP32 bias into ``acc_s_h``."""
    if cutlass.const_expr(bias_is_f32c64):
        cute.autovec_copy(sBt_f32[(None, local), (None, h2), sub_c, bs_c], acc_b_h)
    else:
        for j in cutlass.range_constexpr(4):
            cute.autovec_copy(sBt_bf16[(None, local), (j, h2), c, bs_step], b2)
            acc_s_h[4 * j + 0, 0, 0] = unpack_bf16_lo(b2[0])
            acc_s_h[4 * j + 1, 0, 0] = unpack_bf16_hi(b2[0])
            acc_s_h[4 * j + 2, 0, 0] = unpack_bf16_lo(b2[1])
            acc_s_h[4 * j + 3, 0, 0] = unpack_bf16_hi(b2[1])


@cute.jit
def issue_qk_half(qk_mma, acc_s_h, tSrQ_h, tSrQ_reg, tSrK, c, st, h2, q_row, q_smem):
    """Issue 2 k-blocks of Q@K^T for 64-row half ``h2`` and commit group unconditionally."""
    for kb in cutlass.range_constexpr(2):
        if cutlass.const_expr(q_smem):
            cute.gemm(qk_mma, acc_s_h, tSrQ_h[None, None, kb, h2, q_row], tSrK[None, None, kb, c, st], acc_s_h)
        else:
            cute.gemm(qk_mma, acc_s_h, tSrQ_reg[None, None, kb], tSrK[None, None, kb, c, st], acc_s_h)
    warpgroup.commit_group()


@cute.jit
def issue_pv_half(pv_mma, sum_mma, acc_o_h, acc_l_h, tOrP_h, tOrV, tLrOnes, v_kb_base, stage):
    """Issue 2 k-blocks of BF16 P@V + grouped HGMMA.64x8x16 row-sum for one 64-row half."""
    for kb in cutlass.range_constexpr(2):
        cute.gemm(pv_mma, acc_o_h, tOrP_h[None, None, kb], tOrV[None, None, v_kb_base + kb, stage], acc_o_h)
    for kb in cutlass.range_constexpr(2):
        cute.gemm(sum_mma, acc_l_h, tOrP_h[None, None, kb], tLrOnes[None, None, kb, 0], acc_l_h)


@cute.jit
def rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma=False, wait_before=False):
    """Apply pf single-flag alpha_run to acc_o (and acc_l when use_sum_mma=True)."""
    if cute.arch.vote_any_sync(grew[0] != 0):
        if cutlass.const_expr(wait_before):
            warpgroup.wait_group(0)
        for h2 in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(2):
                r = i + 2 * h2
                if cute.arch.vote_any_sync(alpha_run[r] != 1.0):
                    a = alpha_run[r]
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i):
                            acc_o[v, h2, 0] = acc_o[v, h2, 0] * a
                    if cutlass.const_expr(use_sum_mma):
                        acc_l[2 * i, h2, 0] = acc_l[2 * i, h2, 0] * a
                        acc_l[2 * i + 1, h2, 0] = acc_l[2 * i + 1, h2, 0] * a
        alpha_run.fill(1.0)
        grew[0] = cutlass.Int32(0)


@cute.jit
def copy_bf16x2_to_torp(acc_s_i32, tOrP, kb_base, pv_kblocks):
    """Copy pre-packed bf16x2 words from acc_s_i32 into tOrP (zero CVT instructions!)."""
    for h2 in cutlass.range_constexpr(2):
        for kb in cutlass.range_constexpr(pv_kblocks):
            b = 8 * (kb_base + kb)
            p_slice = cute.make_tensor(
                cute.recast_tensor(tOrP[None, h2, kb], cutlass.Int32).iterator, cute.make_layout(4)
            )
            p_slice[0] = acc_s_i32[b + 0, h2, 0]
            p_slice[1] = acc_s_i32[b + 2, h2, 0]
            p_slice[2] = acc_s_i32[b + 4, h2, 0]
            p_slice[3] = acc_s_i32[b + 6, h2, 0]


@cute.jit
def issue_pv_kblocks(pv_mma, acc_o, tOrP, tOrV, v_kb_base, stage, pv_kblocks, sum_mma=None, acc_l=None, tLrOnes=None, use_sum_mma=False):
    """Issue pv_kblocks of BF16 P@V HGMMA (plus optional grouped HGMMA.64x8x16 row-sum on idle Tensor Cores)."""
    for kb in cutlass.range_constexpr(pv_kblocks):
        cute.gemm(pv_mma, acc_o, tOrP[None, None, kb], tOrV[None, None, v_kb_base + kb, stage], acc_o)
    if cutlass.const_expr(use_sum_mma):
        for kb in cutlass.range_constexpr(pv_kblocks):
            cute.gemm(sum_mma, acc_l, tOrP[None, None, kb], tLrOnes[None, None, kb % 2, 0], acc_l)


@cute.jit
def unpack_bias_into_acc(
    acc_s, sBt_bf16, b2, sBt_u8, sBf32, row_base, row_negs, mKeyIn, mKeyVal,
    local, w4, lr, lc, kt, c, bs, nj, key_chunk, bias_is_u8, batched_lds=False,
):
    """Unpack compact 128-key BF16 or UINT8 max-anchored bias directly into acc_s."""
    if cutlass.const_expr(bias_is_u8):
        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                r = i2 + 2 * h2
                qloc = 64 * h2 + 16 * w4 + 8 * i2 + lr
                poff = U8_CODE_WORDS + (c * SM90_QUERY_TILE + qloc) * 2
                row_base[r] = sBf32[poff, bs]
                row_negs[r] = sBf32[poff + 1, bs]
        for h2 in cutlass.range_constexpr(2):
            b_r0 = row_base[2 * h2]
            s_r0 = row_negs[2 * h2]
            b_r1 = row_base[1 + 2 * h2]
            s_r1 = row_negs[1 + 2 * h2]
            for j in cutlass.range_constexpr(nj):
                w = sBt_u8[local, (j, h2), c, bs]
                acc_s[4 * j + 0, h2, 0] = unpack_u8_b0(w) * s_r0 + b_r0
                acc_s[4 * j + 1, h2, 0] = unpack_u8_b1(w) * s_r0 + b_r0
                acc_s[4 * j + 2, h2, 0] = unpack_u8_b2(w) * s_r1 + b_r1
                acc_s[4 * j + 3, h2, 0] = unpack_u8_b3(w) * s_r1 + b_r1
        if cutlass.const_expr(key_chunk == 32):
            w_in = cute.arch.make_warp_uniform(mKeyIn[kt * 4 + c])
            w_val = cute.arch.make_warp_uniform(mKeyVal[kt * 4 + c])
            if (w_in & w_val) != cutlass.Int32(-1):
                wi = w_in >> (2 * lc)
                wv = w_val >> (2 * lc)
                for h2 in cutlass.range_constexpr(2):
                    for v in cutlass.range_constexpr(16):
                        bit = 8 * (v // 4) + (v % 2)
                        in_b = ((wi >> bit) & 1) != 0
                        val_b = ((wv >> bit) & 1) != 0
                        val = cutlass.select_(val_b, acc_s[v, h2, 0], cutlass.Float32(MASKED))
                        acc_s[v, h2, 0] = cutlass.select_(in_b, val, -cutlass.Float32.inf)
        else:
            w_in0 = cute.arch.make_warp_uniform(mKeyIn[kt * 4 + 2 * c])
            w_val0 = cute.arch.make_warp_uniform(mKeyVal[kt * 4 + 2 * c])
            w_in1 = cute.arch.make_warp_uniform(mKeyIn[kt * 4 + 2 * c + 1])
            w_val1 = cute.arch.make_warp_uniform(mKeyVal[kt * 4 + 2 * c + 1])
            if (w_in0 & w_val0 & w_in1 & w_val1) != cutlass.Int32(-1):
                wi0, wv0 = w_in0 >> (2 * lc), w_val0 >> (2 * lc)
                wi1, wv1 = w_in1 >> (2 * lc), w_val1 >> (2 * lc)
                for h2 in cutlass.range_constexpr(2):
                    for v in cutlass.range_constexpr(16):
                        bit = 8 * (v // 4) + (v % 2)
                        in_b = ((wi0 >> bit) & 1) != 0
                        val_b = ((wv0 >> bit) & 1) != 0
                        val = cutlass.select_(val_b, acc_s[v, h2, 0], cutlass.Float32(MASKED))
                        acc_s[v, h2, 0] = cutlass.select_(in_b, val, -cutlass.Float32.inf)
                    for v in cutlass.range_constexpr(16):
                        bit = 8 * (v // 4) + (v % 2)
                        in_b = ((wi1 >> bit) & 1) != 0
                        val_b = ((wv1 >> bit) & 1) != 0
                        val = cutlass.select_(val_b, acc_s[16 + v, h2, 0], cutlass.Float32(MASKED))
                        acc_s[16 + v, h2, 0] = cutlass.select_(in_b, val, -cutlass.Float32.inf)
    else:
        if cutlass.const_expr(batched_lds):
            b_buf = cute.make_rmem_tensor((2, nj, 2), cutlass.Int32)
            for h2 in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(nj):
                    cute.autovec_copy(sBt_bf16[(None, local), (j, h2), c, bs], b_buf[None, j, h2])
            for h2 in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(nj):
                    w0 = b_buf[0, j, h2]
                    w1 = b_buf[1, j, h2]
                    acc_s[4 * j + 0, h2, 0] = unpack_bf16_lo(w0)
                    acc_s[4 * j + 1, h2, 0] = unpack_bf16_hi(w0)
                    acc_s[4 * j + 2, h2, 0] = unpack_bf16_lo(w1)
                    acc_s[4 * j + 3, h2, 0] = unpack_bf16_hi(w1)
        else:
            for h2 in cutlass.range_constexpr(2):
                for j in cutlass.range_constexpr(nj):
                    cute.autovec_copy(sBt_bf16[(None, local), (j, h2), c, bs], b2)
                    acc_s[4 * j + 0, h2, 0] = unpack_bf16_lo(b2[0])
                    acc_s[4 * j + 1, h2, 0] = unpack_bf16_hi(b2[0])
                    acc_s[4 * j + 2, h2, 0] = unpack_bf16_lo(b2[1])
                    acc_s[4 * j + 3, h2, 0] = unpack_bf16_hi(b2[1])


@cute.jit
def issue_qk_chunk(qk_mma, acc_s, tSrQ, tSrK, c, st, q_row, q_smem):
    """Issue 2 k-blocks of 128-row Q@K^T into acc_s and commit group unconditionally."""
    for kb in cutlass.range_constexpr(2):
        if cutlass.const_expr(q_smem):
            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb, q_row], tSrK[None, None, kb, c, st], acc_s)
        else:
            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb], tSrK[None, None, kb, c, st], acc_s)
    warpgroup.commit_group()


@cute.jit
def consume_mp(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, sBf32, bars, mO, mBits, mKeyIn, mKeyVal,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, key_chunk, bias_is_u8, bias_is_f32c64, b_stages, q_stages,
    q_smem, p_split, row_group, use_sum_mma, fused_vote=False, dbl_p=False,
    raw_max=False, poly_div=0, fast_wait=False, spec_max=False, vote_before_wait=False,
    inplace_acc=False, pre_ex2=-1, field=16,
):
    """Consumer warpgroup: BF16 HGMMA QK (ACC=True onto BF16/UINT8/FP32 bias) + overlapped BF16 PV (+ optional sum_mma)."""
    ci = wg - 1
    chunks = SM90_KEY_TILE // key_chunk
    nj = key_chunk // 8
    vals_per_half = 4 * nj
    split_k64 = (key_chunk == 64) and p_split
    use_dbl_p = dbl_p and (key_chunk == 32) and (not split_k64)
    torp_keys = 32 if split_k64 else key_chunk
    pv_kblocks = torp_keys // 16  # 2 for k32 or k64-p16, 4 for unsplit k64
    b_empty_base = B_FULL_BASE + b_stages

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

    acc_s = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, key_chunk)))
    acc_s_i32 = cute.recast_tensor(acc_s, cutlass.Int32)
    acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
    tOrP = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, torp_keys)), cutlass.BFloat16)
    tOrP1 = None
    if cutlass.const_expr(use_dbl_p):
        tOrP1 = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, torp_keys)), cutlass.BFloat16)

    acc_l = None
    l_local = None
    if cutlass.const_expr(use_sum_mma):
        acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float32)
    else:
        l_local = cute.make_rmem_tensor((4,), cutlass.Float32)

    sBt_bf16 = None
    b2 = None
    sBt_u8 = None
    row_base = None
    row_negs = None
    sBt_f32 = None
    acc_b = None
    if cutlass.const_expr(bias_is_f32c64):
        if cutlass.const_expr(key_chunk == 64):
            sBt_f32 = cute.make_tensor(
                sBf32.iterator,
                cute.make_layout(((4, WG), (nj, 2), b_stages), stride=((1, 4), (4 * WG, 4 * WG * nj), SM90_QUERY_TILE * 64)),
            )
        else:
            sBt_f32 = cute.make_tensor(
                sBf32.iterator,
                cute.make_layout(
                    ((4, WG), (nj, 2), 2, b_stages),
                    stride=((1, 4), (4 * WG, 4 * WG * nj), SM90_QUERY_TILE * 32, SM90_QUERY_TILE * 64),
                ),
            )
        acc_b = cute.make_tensor(acc_s.iterator, cute.make_layout((4, (nj, 2)), stride=(1, (4, vals_per_half))))
    elif cutlass.const_expr(bias_is_u8):
        step_words = U8_CODE_WORDS + chunks * SM90_QUERY_TILE * 2
        slot_u8_words = (SM90_QUERY_TILE * key_chunk) // 4
        sBt_u8 = cute.make_tensor(
            sB.iterator,
            cute.make_layout(
                (WG, (nj, 2), chunks, b_stages),
                stride=(1, (WG, WG * nj), slot_u8_words, step_words),
            ),
        )
        row_base = cute.make_rmem_tensor((4,), cutlass.Float32)
        row_negs = cute.make_rmem_tensor((4,), cutlass.Float32)
    else:
        step_words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2
        slot_words = (SM90_QUERY_TILE * key_chunk) // 2
        sBt_bf16 = cute.make_tensor(
            sB.iterator,
            cute.make_layout(
                ((2, WG), (nj, 2), chunks, b_stages),
                stride=((1, 2), (2 * WG, 2 * WG * nj), slot_words, step_words),
            ),
        )
        b2 = cute.make_rmem_tensor((2,), cutlass.Int32)

    m_log2 = cute.make_rmem_tensor((4,), cutlass.Float32)
    neg_run = None
    if cutlass.const_expr(fused_vote or raw_max or spec_max):
        neg_run = cute.make_rmem_tensor((4,), cutlass.Float32)
    alpha_run = None
    grew = None
    if cutlass.const_expr(not spec_max):
        alpha_run = cute.make_rmem_tensor((4,), cutlass.Float32)
        grew = cute.make_rmem_tensor((1,), cutlass.Int32)
        alpha_run.fill(1.0)
        grew[0] = cutlass.Int32(0)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode(tile, n_rg, n_qt, sr, sq)
        row = rg * row_group + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = i % q_stages
        wait_mbar(bars, Q_FULL + qs, (i // q_stages) % 2, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
        q_row = qs * row_group + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ[None, None, None, q_row], tSrQ)
            warpgroup.fence()
            release_read(bars, Q_EMPTY + qs, lane)

        acc_o.fill(0.0)
        if cutlass.const_expr(use_sum_mma):
            acc_l.fill(0.0)
        else:
            l_local.fill(0.0)
        m_log2.fill(-cutlass.Float32.inf)
        if cutlass.const_expr(fused_vote or raw_max or spec_max):
            neg_run.fill(0.0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            st = s * row_group + ci
            bs_step = g % b_stages

            for c in cutlass.range_constexpr(chunks):
                if cutlass.const_expr(c == 0):
                    wait_mbar(
                        bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, fast_wait, field
                    )
                    if cutlass.const_expr(not bias_is_f32c64):
                        wait_mbar(
                            bars, B_FULL_BASE + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                            fast_wait, field,
                        )

                if cutlass.const_expr(bias_is_f32c64):
                    if cutlass.const_expr(key_chunk == 64):
                        jb = g * 2 + c
                        bs_c = jb % b_stages
                        wait_mbar(
                            bars, B_FULL_BASE + bs_c, (jb // b_stages) % 2, budget, sFails, sProgAll, wg, i, jb,
                            fast_wait, field,
                        )
                        cute.autovec_copy(sBt_f32[(None, local), None, bs_c], acc_b)
                        warpgroup.fence()
                        release_read(bars, b_empty_base + bs_c, lane)
                    else:
                        jb = g * 2 + (c // 2)
                        bs_c = jb % b_stages
                        sub_c = c % 2
                        if cutlass.const_expr(sub_c == 0):
                            wait_mbar(
                                bars, B_FULL_BASE + bs_c, (jb // b_stages) % 2, budget, sFails, sProgAll, wg, i, jb,
                                fast_wait, field,
                            )
                        cute.autovec_copy(sBt_f32[(None, local), None, sub_c, bs_c], acc_b)
                        warpgroup.fence()
                        if cutlass.const_expr(sub_c == 1):
                            release_read(bars, b_empty_base + bs_c, lane)
                else:
                    unpack_bias_into_acc(
                        acc_s, sBt_bf16, b2, sBt_u8, sBf32, row_base, row_negs, mKeyIn, mKeyVal,
                        local, w4, lr, lc, kt, c, bs_step, nj, key_chunk, bias_is_u8,
                        batched_lds=inplace_acc,
                    )
                    warpgroup.fence()
                    if cutlass.const_expr(c == chunks - 1):
                        release_read(bars, b_empty_base + bs_step, lane)

                if cutlass.const_expr(inplace_acc):
                    issue_qk_chunk(qk_mma, acc_s, tSrQ, tSrK, c, st, q_row, q_smem)
                elif valid != 0:
                    for kb in cutlass.range_constexpr(2):
                        if cutlass.const_expr(q_smem):
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb, q_row], tSrK[None, None, kb, c, st], acc_s)
                        else:
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb], tSrK[None, None, kb, c, st], acc_s)
                    warpgroup.commit_group()

                if cutlass.const_expr(spec_max):
                    p_prev = (tOrP1 if (c % 2 == 0) else tOrP) if use_dbl_p else tOrP
                    p_cur = (tOrP if (c % 2 == 0) else tOrP1) if use_dbl_p else tOrP
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                            if valid == 0:
                                for h2 in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(vals_per_half):
                                        acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
                            softmax_chunk_mp_spec_init(
                                acc_s, p_cur, m_log2, neg_run, scale_log2,
                                clamp_floor=inplace_acc, valid=valid,
                            )
                        else:
                            issue_pv_kblocks(
                                pv_mma, acc_o, p_prev, tOrV, pv_kblocks * (chunks - 1),
                                ((g - 1) % KV_STAGES) * row_group + ci, pv_kblocks,
                                sum_mma, acc_l, tLrOnes, use_sum_mma,
                            )
                            warpgroup.commit_group()
                            if cutlass.const_expr(use_dbl_p):
                                finish_spec_dblp_chunk(
                                    acc_s, p_cur, acc_o, acc_l, m_log2, neg_run, scale_log2, valid, vals_per_half,
                                    bars, sProg, g, wg, local, lane, release_prev=True,
                                    vote_before_wait=vote_before_wait, inplace_acc=inplace_acc,
                                )
                            elif cutlass.const_expr(pre_ex2 >= 0):
                                finish_spec_e2p_chunk(
                                    acc_s, tOrP, acc_o, acc_l, m_log2, neg_run, scale_log2, valid, vals_per_half,
                                    bars, sProg, g, wg, local, lane, release_prev=True, pre_ex2=pre_ex2,
                                )
                            else:
                                warpgroup.wait_group(0)
                                warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                                if local == 0:
                                    sProg[wg] = cutlass.Int16(g)
                                if valid == 0:
                                    for h2 in cutlass.range_constexpr(2):
                                        for v in cutlass.range_constexpr(vals_per_half):
                                            acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
                                softmax_chunk_mp_spec(
                                    acc_s, p_cur, acc_o, acc_l, m_log2, neg_run, scale_log2,
                                    wait_before_rescale=False,
                                )
                    else:
                        issue_pv_kblocks(
                            pv_mma, acc_o, p_prev, tOrV, pv_kblocks * (c - 1), st, pv_kblocks,
                            sum_mma, acc_l, tLrOnes, use_sum_mma,
                        )
                        warpgroup.commit_group()
                        if cutlass.const_expr(use_dbl_p):
                            finish_spec_dblp_chunk(
                                acc_s, p_cur, acc_o, acc_l, m_log2, neg_run, scale_log2, valid, vals_per_half,
                                bars, sProg, g, wg, local, lane, release_prev=False,
                                vote_before_wait=vote_before_wait, inplace_acc=inplace_acc,
                            )
                        elif cutlass.const_expr(pre_ex2 >= 0):
                            finish_spec_e2p_chunk(
                                acc_s, tOrP, acc_o, acc_l, m_log2, neg_run, scale_log2, valid, vals_per_half,
                                bars, sProg, g, wg, local, lane, release_prev=False, pre_ex2=pre_ex2,
                            )
                        else:
                            warpgroup.wait_group(0)
                            if valid == 0:
                                for h2 in cutlass.range_constexpr(2):
                                    for v in cutlass.range_constexpr(vals_per_half):
                                        acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
                            softmax_chunk_mp_spec(
                                acc_s, p_cur, acc_o, acc_l, m_log2, neg_run, scale_log2,
                                wait_before_rescale=False,
                            )
                else:
                    # Overlap previous chunk's in-flight PV (+ sum_mma) with QK + softmax!
                    p_prev = (tOrP1 if (c % 2 == 0) else tOrP) if use_dbl_p else tOrP
                    p_cur = (tOrP if (c % 2 == 0) else tOrP1) if use_dbl_p else tOrP
                    if cutlass.const_expr(c == 0):
                        if kt == 0:
                            warpgroup.wait_group(0)
                        else:
                            issue_pv_kblocks(
                                pv_mma, acc_o, p_prev, tOrV,
                                6 if split_k64 else pv_kblocks * (chunks - 1),
                                ((g - 1) % KV_STAGES) * row_group + ci, pv_kblocks,
                                sum_mma, acc_l, tLrOnes, use_sum_mma,
                            )
                            warpgroup.commit_group()
                            warpgroup.wait_group(1)
                    else:
                        issue_pv_kblocks(
                            pv_mma, acc_o, p_prev, tOrV,
                            (4 * (c - 1) + 2) if split_k64 else pv_kblocks * (c - 1), st, pv_kblocks,
                            sum_mma, acc_l, tLrOnes, use_sum_mma,
                        )
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)

                    if valid == 0:
                        for h2 in cutlass.range_constexpr(2):
                            for v in cutlass.range_constexpr(vals_per_half):
                                acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))

                    if cutlass.const_expr(fused_vote):
                        softmax_chunk_mp_fused(
                            acc_s, acc_s_i32, p_cur, l_local, m_log2, neg_run, scale_log2, nj,
                            alpha_run, grew, use_sum_mma, direct_torp=use_dbl_p,
                        )
                    elif cutlass.const_expr(use_dbl_p):
                        softmax_chunk_mp_direct(
                            acc_s, p_cur, l_local, m_log2, scale_log2, nj,
                            alpha_run, grew, use_sum_mma, poly_div=poly_div,
                        )
                    else:
                        softmax_chunk_mp(
                            acc_s, acc_s_i32, l_local, m_log2, scale_log2, nj, alpha_run, grew,
                            use_sum_mma, raw_max=raw_max, neg_run=neg_run, poly_div=poly_div,
                        )

                    if cutlass.const_expr(use_dbl_p):
                        if cutlass.const_expr(c == 0):
                            if kt > 0:
                                warpgroup.wait_group(0)
                                warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                                if local == 0:
                                    sProg[wg] = cutlass.Int16(g)
                            rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma, wait_before=False)
                        else:
                            rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma, wait_before=True)
                    else:
                        warpgroup.wait_group(0)
                        if cutlass.const_expr(c == 0):
                            if kt > 0:
                                warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                                if local == 0:
                                    sProg[wg] = cutlass.Int16(g)

                        rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma, wait_before=False)
                        if cutlass.const_expr(split_k64):
                            copy_bf16x2_to_torp(acc_s_i32, tOrP, 0, 2)
                            warpgroup.fence()
                            issue_pv_kblocks(
                                pv_mma, acc_o, tOrP, tOrV, 4 * c, st, 2,
                                sum_mma, acc_l, tLrOnes, use_sum_mma,
                            )
                            warpgroup.commit_group()
                            warpgroup.wait_group(0)
                            copy_bf16x2_to_torp(acc_s_i32, tOrP, 2, 2)
                        else:
                            copy_bf16x2_to_torp(acc_s_i32, tOrP, 0, pv_kblocks)

            g = g + 1

        # Final chunk's (or final sub1's) PV (+ sum_mma)
        warpgroup.fence()
        last_st = ((g - 1) % KV_STAGES) * row_group + ci
        last_kb = 6 if split_k64 else pv_kblocks * (chunks - 1)
        p_last = tOrP1 if use_dbl_p else tOrP
        issue_pv_kblocks(
            pv_mma, acc_o, p_last, tOrV, last_kb, last_st, pv_kblocks,
            sum_mma, acc_l, tLrOnes, use_sum_mma,
        )
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)
        if cutlass.const_expr(q_smem):
            warp_release(bars, Q_EMPTY + qs, lane)

        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                if cutlass.const_expr(use_sum_mma):
                    if cutlass.const_expr(inplace_acc):
                        l_val = acc_l[2 * i2, h2, 0]
                        inv = cutlass.Float32(cutlass.select_(l_val > 0.0, 1.0 / l_val, 0.0))
                    else:
                        inv = 1.0 / acc_l[2 * i2, h2, 0]
                else:
                    inv = 1.0 / quad_sum_f32(l_local[i2 + 2 * h2])
                q_idx = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i2):
                            d = 8 * (v // 4) + 2 * lc + v % 2
                            mO[q_idx, d, row, head] = cutlass.BFloat16(acc_o[v, h2, 0] * inv)


@cute.jit
def run_spec_df_softmax(acc_s, p_dst, m_log2, neg_run, scale_log2, alpha_run, grew, valid, inplace_acc=True):
    """Clamp masked rows, run fast speculative softmax, and record deferred rescale on overflow."""
    if valid == 0:
        for h2 in cutlass.range_constexpr(2):
            for v in cutlass.range_constexpr(16):
                acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
    m_acc = softmax_chunk_mp_spec_fast(acc_s, p_dst, neg_run, scale_log2, inplace_acc=inplace_acc)
    if cute.arch.vote_any_sync(m_acc != cutlass.Int32(0x43804380)):
        softmax_chunk_mp_spec_slow_deferred(
            acc_s, p_dst, m_log2, neg_run, scale_log2, alpha_run, grew, inplace_acc=inplace_acc,
        )


@cute.jit
def consume_mp_spec_df(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars, mO, mBits,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, b_stages, q_stages, q_smem, row_group,
    fast_wait=True, inplace_acc=True, field=16,
):
    """128-row deferred-rescale double-P consumer (depbar0=3, disjoint tOrP/tOrP1, FIFO batched LDS.64)."""
    ci = wg - 1
    nj = 4
    b_empty_base = B_FULL_BASE + b_stages

    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    sm = sum_mma.get_slice(local)
    tSsQ = qk.partition_A(sQ)
    if cutlass.const_expr(q_smem):
        tSrQ = qk_mma.make_fragment_A(tSsQ)
    else:
        tSrQ = qk_mma.make_fragment_A(tSsQ[None, None, None, 0])
    sKc = cute.local_tile(sK, (32, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))
    tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))

    acc_s = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, 32)))
    acc_o = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
    acc_l = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), SM90_QUERY_TILE // 64, 1), cutlass.Float32)
    tOrP = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, 32)), cutlass.BFloat16)
    tOrP1 = cute.make_rmem_tensor(pv.partition_shape_A((SM90_QUERY_TILE, 32)), cutlass.BFloat16)

    step_words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2
    slot_words = (SM90_QUERY_TILE * 32) // 2
    sBt_bf16 = cute.make_tensor(
        sB.iterator,
        cute.make_layout(
            ((2, WG), (nj, 2), 4, b_stages),
            stride=((1, 2), (2 * WG, 2 * WG * nj), slot_words, step_words),
        ),
    )
    b2 = cute.make_rmem_tensor((2,), cutlass.Int32)

    m_log2 = cute.make_rmem_tensor((4,), cutlass.Float32)
    neg_run = cute.make_rmem_tensor((4,), cutlass.Float32)
    alpha_run = cute.make_rmem_tensor((4,), cutlass.Float32)
    grew = cute.make_rmem_tensor((1,), cutlass.Int32)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode(tile, n_rg, n_qt, sr, sq)
        row = rg * row_group + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = i % q_stages
        wait_mbar(bars, Q_FULL + qs, (i // q_stages) % 2, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
        q_row = qs * row_group + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ[None, None, None, q_row], tSrQ)
            warpgroup.fence()
            release_read(bars, Q_EMPTY + qs, lane)

        acc_o.fill(0.0)
        acc_l.fill(0.0)
        m_log2.fill(-cutlass.Float32.inf)
        neg_run.fill(0.0)
        alpha_run.fill(1.0)
        grew[0] = cutlass.Int32(0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            st = s * row_group + ci
            bs_step = g % b_stages

            wait_mbar(
                bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, fast_wait, field
            )
            wait_mbar(
                bars, B_FULL_BASE + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                fast_wait, field,
            )

            # c == 0: unpack c=0, issue QK(0), overlap PV(prev, 3) + softmax(0) + QK(1), exit at depth 1: [PV(0)]
            unpack_bias_into_acc(
                acc_s, sBt_bf16, b2, None, None, None, None, None, None,
                local, w4, lr, lc, kt, 0, bs_step, nj, 32, False, batched_lds=True,
            )
            warpgroup.fence()
            issue_qk_chunk(qk_mma, acc_s, tSrQ, tSrK, 0, st, q_row, q_smem)
            if kt == 0:
                warpgroup.wait_group(0)
                if valid == 0:
                    for h2 in cutlass.range_constexpr(2):
                        for v in cutlass.range_constexpr(16):
                            acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))
                softmax_chunk_mp_spec_init(
                    acc_s, tOrP, m_log2, neg_run, scale_log2, clamp_floor=inplace_acc, valid=valid,
                )
                unpack_bias_into_acc(
                    acc_s, sBt_bf16, b2, None, None, None, None, None, None,
                    local, w4, lr, lc, kt, 1, bs_step, nj, 32, False, batched_lds=True,
                )
                warpgroup.fence()
                issue_qk_chunk(qk_mma, acc_s, tSrQ, tSrK, 1, st, q_row, q_smem)
                issue_pv_kblocks(pv_mma, acc_o, tOrP, tOrV, 0, st, 2, sum_mma, acc_l, tLrOnes, True)
                warpgroup.commit_group()
                warpgroup.wait_group(1)
            else:
                rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma=True, wait_before=False)
                warpgroup.fence()
                issue_pv_kblocks(
                    pv_mma, acc_o, tOrP1, tOrV, 6, ((g - 1) % KV_STAGES) * row_group + ci, 2,
                    sum_mma, acc_l, tLrOnes, True,
                )
                warpgroup.commit_group()
                warpgroup.wait_group(1)
                run_spec_df_softmax(
                    acc_s, tOrP, m_log2, neg_run, scale_log2, alpha_run, grew, valid, inplace_acc=inplace_acc,
                )
                unpack_bias_into_acc(
                    acc_s, sBt_bf16, b2, None, None, None, None, None, None,
                    local, w4, lr, lc, kt, 1, bs_step, nj, 32, False, batched_lds=True,
                )
                warpgroup.fence()
                issue_qk_chunk(qk_mma, acc_s, tSrQ, tSrK, 1, st, q_row, q_smem)
                warpgroup.wait_group(1)
                warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                if local == 0:
                    sProg[wg] = cutlass.Int16(g)
                rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma=True, wait_before=False)
                warpgroup.fence()
                issue_pv_kblocks(pv_mma, acc_o, tOrP, tOrV, 0, st, 2, sum_mma, acc_l, tLrOnes, True)
                warpgroup.commit_group()
                warpgroup.wait_group(1)

            # c = 1..2: overlap softmax(c) + unpack/QK(c+1) behind PV(c-1), then PV(c) behind QK(c+1)
            for c in cutlass.range_constexpr(1, 3):
                p_cur = tOrP1 if cutlass.const_expr(c == 1) else tOrP
                run_spec_df_softmax(
                    acc_s, p_cur, m_log2, neg_run, scale_log2, alpha_run, grew, valid, inplace_acc=inplace_acc,
                )
                unpack_bias_into_acc(
                    acc_s, sBt_bf16, b2, None, None, None, None, None, None,
                    local, w4, lr, lc, kt, c + 1, bs_step, nj, 32, False, batched_lds=True,
                )
                warpgroup.fence()
                if cutlass.const_expr(c == 2):
                    release_read(bars, b_empty_base + bs_step, lane)
                issue_qk_chunk(qk_mma, acc_s, tSrQ, tSrK, c + 1, st, q_row, q_smem)
                warpgroup.wait_group(1)
                rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma=True, wait_before=False)
                warpgroup.fence()
                issue_pv_kblocks(pv_mma, acc_o, p_cur, tOrV, 2 * c, st, 2, sum_mma, acc_l, tLrOnes, True)
                warpgroup.commit_group()
                warpgroup.wait_group(1)

            # c == 3: overlap softmax(3) behind PV(2), then drain PV(2) cleanly to static depth 0
            run_spec_df_softmax(
                acc_s, tOrP1, m_log2, neg_run, scale_log2, alpha_run, grew, valid, inplace_acc=inplace_acc,
            )
            warpgroup.wait_group(0)

            g = g + 1

        # Post-loop: apply deferred rescale from c==3, run final PV(prev, 3), and store epilogue
        rescale_acc_o(acc_o, acc_l, alpha_run, grew, use_sum_mma=True, wait_before=False)
        warpgroup.fence()
        last_st = ((g - 1) % KV_STAGES) * row_group + ci
        issue_pv_kblocks(pv_mma, acc_o, tOrP1, tOrV, 6, last_st, 2, sum_mma, acc_l, tLrOnes, True)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)
        if cutlass.const_expr(q_smem):
            warp_release(bars, Q_EMPTY + qs, lane)

        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                l_val = acc_l[2 * i2, h2, 0]
                inv = cutlass.Float32(cutlass.select_(l_val > 0.0, 1.0 / l_val, 0.0))
                q_idx = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i2):
                            d = 8 * (v // 4) + 2 * lc + v % 2
                            mO[q_idx, d, row, head] = cutlass.BFloat16(acc_o[v, h2, 0] * inv)


@cute.jit
def consume_mp_spec_pp(
    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, sBf32, bars, mO, mBits,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, bias_is_f32c64, b_stages, q_stages,
    q_smem, row_group, fast_wait=True, field=16,
):
    """Half-by-half ping-pong consumer (64-row disjoint halves, zero wait_group(0) in hot loop)."""
    ci = wg - 1
    b_empty_base = B_FULL_BASE + b_stages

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
    sKc = cute.local_tile(sK, (32, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sVt))
    tLrOnes = sum_mma.make_fragment_B(sm.partition_B(sOnes))

    acc_s0 = qk.make_fragment_C(qk.partition_shape_C((64, 32)))
    acc_s1 = qk.make_fragment_C(qk.partition_shape_C((64, 32)))
    acc_o0 = pv.make_fragment_C(pv.partition_shape_C((64, DIMS)))
    acc_o1 = pv.make_fragment_C(pv.partition_shape_C((64, DIMS)))
    acc_l0 = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), 1, 1), cutlass.Float32)
    acc_l1 = cute.make_rmem_tensor(((2, 2, ONES_N8 // 8), 1, 1), cutlass.Float32)
    tOrP0 = cute.make_rmem_tensor(pv.partition_shape_A((64, 32)), cutlass.BFloat16)
    tOrP1 = cute.make_rmem_tensor(pv.partition_shape_A((64, 32)), cutlass.BFloat16)

    sBt_bf16 = None
    b2 = None
    sBt_f32 = None
    acc_b0 = None
    acc_b1 = None
    if cutlass.const_expr(bias_is_f32c64):
        sBt_f32 = cute.make_tensor(
            sBf32.iterator,
            cute.make_layout(
                ((4, WG), (4, 2), 2, b_stages),
                stride=((1, 4), (4 * WG, 4 * WG * 4), SM90_QUERY_TILE * 32, SM90_QUERY_TILE * 64),
            ),
        )
        acc_b0 = cute.make_tensor(acc_s0.iterator, cute.make_layout((4, 4), stride=(1, 4)))
        acc_b1 = cute.make_tensor(acc_s1.iterator, cute.make_layout((4, 4), stride=(1, 4)))
    else:
        step_words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2
        slot_words = (SM90_QUERY_TILE * 32) // 2
        sBt_bf16 = cute.make_tensor(
            sB.iterator,
            cute.make_layout(
                ((2, WG), (4, 2), 4, b_stages),
                stride=((1, 2), (2 * WG, 2 * WG * 4), slot_words, step_words),
            ),
        )
        b2 = cute.make_rmem_tensor((2,), cutlass.Int32)

    m_log2 = cute.make_rmem_tensor((4,), cutlass.Float32)
    neg_run = cute.make_rmem_tensor((4,), cutlass.Float32)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)
    pv_mma.set(warpgroup.Field.ACCUMULATE, True)
    sum_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode(tile, n_rg, n_qt, sr, sq)
        row = rg * row_group + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = i % q_stages
        wait_mbar(bars, Q_FULL + qs, (i // q_stages) % 2, budget, sFails, sProgAll, wg, i, g, fast_wait, field)
        q_row = qs * row_group + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ_h[None, None, None, 0, q_row], tSrQ0)
            cute.autovec_copy(tSsQ_h[None, None, None, 1, q_row], tSrQ1)
            warpgroup.fence()
            release_read(bars, Q_EMPTY + qs, lane)

        acc_o0.fill(0.0)
        acc_o1.fill(0.0)
        acc_l0.fill(0.0)
        acc_l1.fill(0.0)
        m_log2.fill(-cutlass.Float32.inf)
        neg_run.fill(0.0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            st = s * row_group + ci
            bs_step = g % b_stages
            jb0 = g * 2
            bs0 = jb0 % b_stages
            jb1 = g * 2 + 1
            bs1 = jb1 % b_stages

            wait_mbar(
                bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, fast_wait, field
            )
            if cutlass.const_expr(not bias_is_f32c64):
                wait_mbar(
                    bars, B_FULL_BASE + bs_step, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g,
                    fast_wait, field,
                )
            else:
                wait_mbar(
                    bars, B_FULL_BASE + bs0, (jb0 // b_stages) % 2, budget, sFails, sProgAll, wg, i, jb0,
                    fast_wait, field,
                )

            # Prologue (c == 0): issue QK(0,h0) & QK(0,h1) staggered 1 half ahead while draining PV(prev,h1)
            unpack_bias_half(acc_s0, acc_b0, sBt_bf16, b2, sBt_f32, local, 0, bs_step, bs0, 0, 0, bias_is_f32c64)
            unpack_bias_half(acc_s1, acc_b1, sBt_bf16, b2, sBt_f32, local, 0, bs_step, bs0, 0, 1, bias_is_f32c64)
            warpgroup.fence()
            issue_qk_half(qk_mma, acc_s0, tSrQ_h, tSrQ0, tSrK, 0, st, 0, q_row, q_smem)
            if kt == 0:
                issue_qk_half(qk_mma, acc_s1, tSrQ_h, tSrQ1, tSrK, 0, st, 1, q_row, q_smem)
                warpgroup.wait_group(1)
                if valid == 0:
                    for v in cutlass.range_constexpr(16):
                        acc_s0[v, 0, 0] = cutlass.min(acc_s0[v, 0, 0], cutlass.Float32(MASKED))
                softmax_half_spec_init(acc_s0, tOrP0, m_log2, neg_run, scale_log2, 0)
            else:
                issue_pv_half(
                    pv_mma, sum_mma, acc_o1, acc_l1, tOrP1, tOrV, tLrOnes, 6,
                    ((g - 1) % KV_STAGES) * row_group + ci,
                )
                warpgroup.commit_group()
                issue_qk_half(qk_mma, acc_s1, tSrQ_h, tSrQ1, tSrK, 0, st, 1, q_row, q_smem)
                warpgroup.wait_group(1)
                warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                if local == 0:
                    sProg[wg] = cutlass.Int16(g)
                if valid == 0:
                    for v in cutlass.range_constexpr(16):
                        acc_s0[v, 0, 0] = cutlass.min(acc_s0[v, 0, 0], cutlass.Float32(MASKED))
                softmax_half_spec(acc_s0, tOrP0, acc_o0, acc_l0, m_log2, neg_run, scale_log2, 0)

            # Transition c == 0, h0 -> h1 -> c == 1 (depth enters at 1: [QK(0,h1)], exits at 2: [PV(0,h1), QK(1,h1)])
            unpack_bias_half(acc_s0, acc_b0, sBt_bf16, b2, sBt_f32, local, 1, bs_step, bs0, 1, 0, bias_is_f32c64)
            warpgroup.fence()
            issue_pv_half(pv_mma, sum_mma, acc_o0, acc_l0, tOrP0, tOrV, tLrOnes, 0, st)
            warpgroup.commit_group()
            issue_qk_half(qk_mma, acc_s0, tSrQ_h, tSrQ0, tSrK, 1, st, 0, q_row, q_smem)
            warpgroup.wait_group(2)
            if valid == 0:
                for v in cutlass.range_constexpr(16):
                    acc_s1[v, 0, 0] = cutlass.min(acc_s1[v, 0, 0], cutlass.Float32(MASKED))
            if kt == 0:
                softmax_half_spec_init(acc_s1, tOrP1, m_log2, neg_run, scale_log2, 1)
            else:
                softmax_half_spec(acc_s1, tOrP1, acc_o1, acc_l1, m_log2, neg_run, scale_log2, 1)
            unpack_bias_half(acc_s1, acc_b1, sBt_bf16, b2, sBt_f32, local, 1, bs_step, bs0, 1, 1, bias_is_f32c64)
            warpgroup.fence()
            if cutlass.const_expr(bias_is_f32c64):
                release_read(bars, b_empty_base + bs0, lane)
            issue_pv_half(pv_mma, sum_mma, acc_o1, acc_l1, tOrP1, tOrV, tLrOnes, 0, st)
            warpgroup.commit_group()
            issue_qk_half(qk_mma, acc_s1, tSrQ_h, tSrQ1, tSrK, 1, st, 1, q_row, q_smem)
            warpgroup.wait_group(2)

            # Steady state (c = 1..3): enters at depth 2 ([PV(c-1,h1), QK(c,h1)]), softmax(h0/h1) overlaps QK+PV
            for c in cutlass.range_constexpr(1, 4):
                if valid == 0:
                    for v in cutlass.range_constexpr(16):
                        acc_s0[v, 0, 0] = cutlass.min(acc_s0[v, 0, 0], cutlass.Float32(MASKED))
                softmax_half_spec(acc_s0, tOrP0, acc_o0, acc_l0, m_log2, neg_run, scale_log2, 0)
                if cutlass.const_expr(c < 3):
                    if cutlass.const_expr(bias_is_f32c64 and c == 1):
                        wait_mbar(
                            bars, B_FULL_BASE + bs1, (jb1 // b_stages) % 2, budget, sFails, sProgAll, wg, i, jb1,
                            fast_wait, field,
                        )
                    unpack_bias_half(
                        acc_s0, acc_b0, sBt_bf16, b2, sBt_f32, local, c + 1, bs_step, bs1, (c + 1) % 2, 0,
                        bias_is_f32c64,
                    )
                    warpgroup.fence()
                    issue_pv_half(pv_mma, sum_mma, acc_o0, acc_l0, tOrP0, tOrV, tLrOnes, 2 * c, st)
                    warpgroup.commit_group()
                    issue_qk_half(qk_mma, acc_s0, tSrQ_h, tSrQ0, tSrK, c + 1, st, 0, q_row, q_smem)
                    warpgroup.wait_group(2)
                    if valid == 0:
                        for v in cutlass.range_constexpr(16):
                            acc_s1[v, 0, 0] = cutlass.min(acc_s1[v, 0, 0], cutlass.Float32(MASKED))
                    softmax_half_spec(acc_s1, tOrP1, acc_o1, acc_l1, m_log2, neg_run, scale_log2, 1)
                    unpack_bias_half(
                        acc_s1, acc_b1, sBt_bf16, b2, sBt_f32, local, c + 1, bs_step, bs1, (c + 1) % 2, 1,
                        bias_is_f32c64,
                    )
                    warpgroup.fence()
                    if cutlass.const_expr(c == 2):
                        if cutlass.const_expr(bias_is_f32c64):
                            release_read(bars, b_empty_base + bs1, lane)
                        else:
                            release_read(bars, b_empty_base + bs_step, lane)
                    issue_pv_half(pv_mma, sum_mma, acc_o1, acc_l1, tOrP1, tOrV, tLrOnes, 2 * c, st)
                    warpgroup.commit_group()
                    issue_qk_half(qk_mma, acc_s1, tSrQ_h, tSrQ1, tSrK, c + 1, st, 1, q_row, q_smem)
                    warpgroup.wait_group(2)
                else:
                    warpgroup.fence()
                    issue_pv_half(pv_mma, sum_mma, acc_o0, acc_l0, tOrP0, tOrV, tLrOnes, 6, st)
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)
                    if valid == 0:
                        for v in cutlass.range_constexpr(16):
                            acc_s1[v, 0, 0] = cutlass.min(acc_s1[v, 0, 0], cutlass.Float32(MASKED))
                    softmax_half_spec(acc_s1, tOrP1, acc_o1, acc_l1, m_log2, neg_run, scale_log2, 1)
                    warpgroup.wait_group(0)

            g = g + 1

        # Final half-1 PV (+ sum_mma) and wait_group(0) before epilogue
        warpgroup.fence()
        last_st = ((g - 1) % KV_STAGES) * row_group + ci
        issue_pv_half(pv_mma, sum_mma, acc_o1, acc_l1, tOrP1, tOrV, tLrOnes, 6, last_st)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)
        if cutlass.const_expr(q_smem):
            warp_release(bars, Q_EMPTY + qs, lane)

        for i2 in cutlass.range_constexpr(2):
            inv0 = 1.0 / acc_l0[2 * i2, 0, 0]
            q_idx0 = qt * SM90_QUERY_TILE + 16 * w4 + 8 * i2 + lr
            if row < band and q_idx0 < n:
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i2):
                        d = 8 * (v // 4) + 2 * lc + v % 2
                        mO[q_idx0, d, row, head] = cutlass.BFloat16(acc_o0[v, 0, 0] * inv0)
            inv1 = 1.0 / acc_l1[2 * i2, 0, 0]
            q_idx1 = qt * SM90_QUERY_TILE + 64 + 16 * w4 + 8 * i2 + lr
            if row < band and q_idx1 < n:
                for v in cutlass.range_constexpr(16):
                    if cutlass.const_expr((v // 2) % 2 == i2):
                        d = 8 * (v // 4) + 2 * lc + v % 2
                        mO[q_idx1, d, row, head] = cutlass.BFloat16(acc_o1[v, 0, 0] * inv1)


@cute.jit
def softmax_chunk_i8pv(acc_s, m_log2, scale_log2, nj, curr_alpha, curr_w, curr_grew):
    """Chunk-local online softmax: p_local = exp2((S - chunk_max)*scale_log2) in [0, 1] for u8 P."""
    curr_alpha.fill(1.0)
    curr_grew[0] = cutlass.Int32(0)
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            r = i + 2 * h2
            mx = acc_s[2 * i, h2, 0]
            for j in cutlass.range_constexpr(nj):
                v0 = 4 * j + 2 * i
                if cutlass.const_expr(j > 0):
                    mx = cute.arch.fmax(mx, acc_s[v0, h2, 0])
                mx = cute.arch.fmax(mx, acc_s[v0 + 1, h2, 0])
            mx = cute.arch.warp_reduction_max(mx, threads_in_group=4)
            mx_l2 = mx * scale_log2
            old = m_log2[r]
            new = cute.arch.fmax(old, mx_l2)
            grow = (new - old) > 0.0
            valid_mx = mx_l2 > -cutlass.Float32.inf
            if cute.arch.vote_any_sync(grow):
                alpha = cutlass.Float32(
                    cutlass.select_(grow, cute.math.exp2(old - new, fastmath=True), 1.0)
                )
                m_log2[r] = cutlass.select_(grow, new, old)
                curr_alpha[r] = alpha
                curr_grew[0] = cutlass.Int32(1)
            w_ch = cutlass.Float32(
                cutlass.select_(
                    valid_mx,
                    cutlass.select_(grow, 1.0, cute.math.exp2(mx_l2 - new, fastmath=True)),
                    0.0,
                )
            )
            curr_w[r] = w_ch
            mx_safe = cutlass.Float32(cutlass.select_(valid_mx, mx, 0.0))
            for j in cutlass.range_constexpr(nj):
                v0 = 4 * j + 2 * i
                acc_s[v0, h2, 0] = cute.math.exp2((acc_s[v0, h2, 0] - mx_safe) * scale_log2, fastmath=True)
                acc_s[v0 + 1, h2, 0] = cute.math.exp2((acc_s[v0 + 1, h2, 0] - mx_safe) * scale_log2, fastmath=True)


@cute.jit
def fold_i8pv_acc(acc_o, acc_o_chunk, prev_alpha, prev_w, prev_grew):
    """Fold INT32 IGMMA chunk output into FP32 acc_o with prev_alpha and prev_w."""
    if cute.arch.vote_any_sync(prev_grew[0] != 0):
        for h2 in cutlass.range_constexpr(2):
            for i in cutlass.range_constexpr(2):
                r = i + 2 * h2
                if cute.arch.vote_any_sync(prev_alpha[r] != 1.0):
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i):
                            acc_o[v, h2, 0] = acc_o[v, h2, 0] * prev_alpha[r]
    for h2 in cutlass.range_constexpr(2):
        for i in cutlass.range_constexpr(2):
            w = prev_w[i + 2 * h2]
            for v in cutlass.range_constexpr(16):
                if cutlass.const_expr((v // 2) % 2 == i):
                    acc_o[v, h2, 0] = acc_o[v, h2, 0] + cutlass.Float32(acc_o_chunk[v, h2, 0]) * w


@cute.jit
def pack_u8_p_and_rowsum(acc_s, tOrP, l_local, curr_alpha, curr_w, src_a, src_b, prmt_sel, pv_kblocks):
    """Convert acc_s p_local -> u8 tOrP (quad-shuffled) + exact dp4a integer row-sum into l_local."""
    for h2 in cutlass.range_constexpr(2):
        s0 = cutlass.Int32(0)
        s1 = cutlass.Int32(0)
        for kb in cutlass.range_constexpr(pv_kblocks):
            b = 16 * kb
            p_slice = cute.make_tensor(
                cute.recast_tensor(tOrP[None, h2, kb], cutlass.Int32).iterator, cute.make_layout(4)
            )
            w0 = pack_f32x4_u8_local(acc_s[b + 0, h2, 0], acc_s[b + 1, h2, 0], acc_s[b + 4, h2, 0], acc_s[b + 5, h2, 0])
            w1 = pack_f32x4_u8_local(acc_s[b + 2, h2, 0], acc_s[b + 3, h2, 0], acc_s[b + 6, h2, 0], acc_s[b + 7, h2, 0])
            w2 = pack_f32x4_u8_local(acc_s[b + 8, h2, 0], acc_s[b + 9, h2, 0], acc_s[b + 12, h2, 0], acc_s[b + 13, h2, 0])
            w3 = pack_f32x4_u8_local(acc_s[b + 10, h2, 0], acc_s[b + 11, h2, 0], acc_s[b + 14, h2, 0], acc_s[b + 15, h2, 0])
            s0 = dp4a_u8_sum(w0, dp4a_u8_sum(w2, s0))
            s1 = dp4a_u8_sum(w1, dp4a_u8_sum(w3, s1))
            p_slice[0] = quad_shuffle_u8x4(w0, src_a, src_b, prmt_sel)
            p_slice[1] = quad_shuffle_u8x4(w1, src_a, src_b, prmt_sel)
            p_slice[2] = quad_shuffle_u8x4(w2, src_a, src_b, prmt_sel)
            p_slice[3] = quad_shuffle_u8x4(w3, src_a, src_b, prmt_sel)
        r0 = 2 * h2
        r1 = 1 + 2 * h2
        l_local[r0] = l_local[r0] * curr_alpha[r0] + cutlass.Float32(s0) * curr_w[r0]
        l_local[r1] = l_local[r1] * curr_alpha[r1] + cutlass.Float32(s1) * curr_w[r1]


@cute.jit
def issue_i8pv_chunk(pv_mma, acc_o_chunk, tOrP, tOrV, chunk, stage, pv_kblocks):
    """Issue pv_kblocks (1 for k32, 2 for k64) of IGMMA.64x32x32.S32.U8.S8 into acc_o_chunk."""
    pv_mma.set(warpgroup.Field.ACCUMULATE, False)
    cute.gemm(pv_mma, acc_o_chunk, tOrP[None, None, 0], tOrV[None, None, pv_kblocks * chunk, stage], acc_o_chunk)
    if cutlass.const_expr(pv_kblocks > 1):
        pv_mma.set(warpgroup.Field.ACCUMULATE, True)
        for kb in cutlass.range_constexpr(1, pv_kblocks):
            cute.gemm(
                pv_mma, acc_o_chunk, tOrP[None, None, kb], tOrV[None, None, pv_kblocks * chunk + kb, stage], acc_o_chunk
            )


@cute.jit
def consume_mp_i8pv(
    qk_mma, pv_mma, sQ, sK, sV, sB, sBf32, bars, mO, mVScale, mBits, mKeyIn, mKeyVal,
    sFails, sProg, sProgAll, block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt,
    sr, sq, scale_log2, budget, key_chunk, bias_is_u8, b_stages, q_stages, q_smem, field=16,
):
    """Consumer warpgroup: BF16 HGMMA QK + 128-key bias + native Hopper IGMMA.64x32x32.S32.U8.S8 PV."""
    ci = wg - 1
    chunks = SM90_KEY_TILE // key_chunk
    nj = key_chunk // 8
    vals_per_half = 4 * nj
    pv_kblocks = key_chunk // 32  # 1 for k32, 2 for k64
    b_empty_base = B_FULL_BASE + b_stages

    qk = qk_mma.get_slice(local)
    pv = pv_mma.get_slice(local)
    tSsQ = qk.partition_A(sQ)
    if cutlass.const_expr(q_smem):
        tSrQ = qk_mma.make_fragment_A(tSsQ)
    else:
        tSrQ = qk_mma.make_fragment_A(tSsQ[None, None, None, 0])
    sKc = cute.local_tile(sK, (key_chunk, DIMS), (None, 0, None))
    tSrK = qk_mma.make_fragment_B(qk.partition_B(sKc))
    tOrV = pv_mma.make_fragment_B(pv.partition_B(sV))

    acc_s = qk.make_fragment_C(qk.partition_shape_C((SM90_QUERY_TILE, key_chunk)))
    acc_o_chunk = pv.make_fragment_C(pv.partition_shape_C((SM90_QUERY_TILE, DIMS)))
    acc_o = cute.make_rmem_tensor((16, 2, 1), cutlass.Float32)
    tOrP = pv.make_fragment_A(pv.partition_shape_A((SM90_QUERY_TILE, key_chunk)))

    sBt_bf16 = None
    b2 = None
    sBt_u8 = None
    row_base = None
    row_negs = None
    if cutlass.const_expr(bias_is_u8):
        step_words = U8_CODE_WORDS + chunks * SM90_QUERY_TILE * 2
        slot_u8_words = (SM90_QUERY_TILE * key_chunk) // 4
        sBt_u8 = cute.make_tensor(
            sB.iterator,
            cute.make_layout(
                (WG, (nj, 2), chunks, b_stages),
                stride=(1, (WG, WG * nj), slot_u8_words, step_words),
            ),
        )
        row_base = cute.make_rmem_tensor((4,), cutlass.Float32)
        row_negs = cute.make_rmem_tensor((4,), cutlass.Float32)
    else:
        step_words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2
        slot_words = (SM90_QUERY_TILE * key_chunk) // 2
        sBt_bf16 = cute.make_tensor(
            sB.iterator,
            cute.make_layout(
                ((2, WG), (nj, 2), chunks, b_stages),
                stride=((1, 2), (2 * WG, 2 * WG * nj), slot_words, step_words),
            ),
        )
        b2 = cute.make_rmem_tensor((2,), cutlass.Int32)

    m_log2 = cute.make_rmem_tensor((4,), cutlass.Float32)
    l_local = cute.make_rmem_tensor((4,), cutlass.Float32)
    curr_alpha = cute.make_rmem_tensor((4,), cutlass.Float32)
    curr_w = cute.make_rmem_tensor((4,), cutlass.Float32)
    curr_grew = cute.make_rmem_tensor((1,), cutlass.Int32)
    prev_alpha = cute.make_rmem_tensor((4,), cutlass.Float32)
    prev_w = cute.make_rmem_tensor((4,), cutlass.Float32)
    prev_grew = cute.make_rmem_tensor((1,), cutlass.Int32)

    qk_mma.set(warpgroup.Field.ACCUMULATE, True)

    w4, lr, lc = local // 32, (local % 32) // 4, local % 4
    quad_base = (lane // 4) * 4
    src_a = quad_base + (lc % 2) * 2
    src_b = src_a + 1
    prmt_sel = cutlass.Int32(0x7632) if lc >= 2 else cutlass.Int32(0x5410)

    g = cutlass.Int32(0)
    for i in cutlass.range(mine, unroll=1):
        tile = block + i * SM90_BLOCKS
        head, rg, qt = decode(tile, n_rg, n_qt, sr, sq)
        row = rg * SM90_ROW_GROUP + ci
        brow = row
        if brow > band - 1:
            brow = band - 1
        valid = cute.arch.make_warp_uniform(mBits[brow, 0])

        qs = i % q_stages
        bounded_wait(bars, Q_FULL + qs, (i // q_stages) % 2, budget, sFails, sProgAll, wg, i, g, field)
        q_row = qs * SM90_ROW_GROUP + ci
        if cutlass.const_expr(not q_smem):
            cute.autovec_copy(tSsQ[None, None, None, q_row], tSrQ)
            warpgroup.fence()
            release_read(bars, Q_EMPTY + qs, lane)

        acc_o.fill(0.0)
        l_local.fill(0.0)
        m_log2.fill(-cutlass.Float32.inf)
        prev_alpha.fill(1.0)
        prev_w.fill(0.0)
        prev_grew[0] = cutlass.Int32(0)

        for kt in cutlass.range(n_kt, unroll=1):
            s = g % KV_STAGES
            st = s * SM90_ROW_GROUP + ci
            bs = g % b_stages

            for c in cutlass.range_constexpr(chunks):
                if cutlass.const_expr(c == 0):
                    bounded_wait(bars, KV_FULL + s, (g // KV_STAGES) % 2, budget, sFails, sProgAll, wg, i, g, field)
                    bounded_wait(bars, B_FULL_BASE + bs, (g // b_stages) % 2, budget, sFails, sProgAll, wg, i, g, field)

                unpack_bias_into_acc(
                    acc_s, sBt_bf16, b2, sBt_u8, sBf32, row_base, row_negs, mKeyIn, mKeyVal,
                    local, w4, lr, lc, kt, c, bs, nj, key_chunk, bias_is_u8,
                )
                warpgroup.fence()
                if cutlass.const_expr(c == chunks - 1):
                    release_read(bars, b_empty_base + bs, lane)

                if valid != 0:
                    for kb in cutlass.range_constexpr(2):
                        if cutlass.const_expr(q_smem):
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb, q_row], tSrK[None, None, kb, c, st], acc_s)
                        else:
                            cute.gemm(qk_mma, acc_s, tSrQ[None, None, kb], tSrK[None, None, kb, c, st], acc_s)
                    warpgroup.commit_group()

                # Overlap previous chunk's FULL INT8 U8xS8 PV with this chunk's QK + softmax!
                if cutlass.const_expr(c == 0):
                    if kt == 0:
                        warpgroup.wait_group(0)
                    else:
                        prev_st = ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci
                        issue_i8pv_chunk(pv_mma, acc_o_chunk, tOrP, tOrV, chunks - 1, prev_st, pv_kblocks)
                        warpgroup.commit_group()
                        warpgroup.wait_group(1)
                else:
                    issue_i8pv_chunk(pv_mma, acc_o_chunk, tOrP, tOrV, c - 1, st, pv_kblocks)
                    warpgroup.commit_group()
                    warpgroup.wait_group(1)

                if valid == 0:
                    for h2 in cutlass.range_constexpr(2):
                        for v in cutlass.range_constexpr(vals_per_half):
                            acc_s[v, h2, 0] = cutlass.min(acc_s[v, h2, 0], cutlass.Float32(MASKED))

                softmax_chunk_i8pv(acc_s, m_log2, scale_log2, nj, curr_alpha, curr_w, curr_grew)
                warpgroup.wait_group(0)
                if cutlass.const_expr(c == 0):
                    if kt > 0:
                        warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
                        if local == 0:
                            sProg[wg] = cutlass.Int16(g)
                        fold_i8pv_acc(acc_o, acc_o_chunk, prev_alpha, prev_w, prev_grew)
                else:
                    fold_i8pv_acc(acc_o, acc_o_chunk, prev_alpha, prev_w, prev_grew)

                pack_u8_p_and_rowsum(acc_s, tOrP, l_local, curr_alpha, curr_w, src_a, src_b, prmt_sel, pv_kblocks)
                for r in cutlass.range_constexpr(4):
                    prev_alpha[r] = curr_alpha[r]
                    prev_w[r] = curr_w[r]
                prev_grew[0] = curr_grew[0]

            g = g + 1

        # Final chunk's INT8 U8xS8 PV + fold
        warpgroup.fence()
        last_st = ((g - 1) % KV_STAGES) * SM90_ROW_GROUP + ci
        issue_i8pv_chunk(pv_mma, acc_o_chunk, tOrP, tOrV, chunks - 1, last_st, pv_kblocks)
        warpgroup.commit_group()
        warpgroup.wait_group(0)
        warp_release(bars, KV_EMPTY + (g - 1) % KV_STAGES, lane)
        if local == 0:
            sProg[wg] = cutlass.Int16(g)
        if cutlass.const_expr(q_smem):
            warp_release(bars, Q_EMPTY + qs, lane)
        fold_i8pv_acc(acc_o, acc_o_chunk, prev_alpha, prev_w, prev_grew)

        # Epilogue: single per-channel V dequant * (1 / l_total) outside the N-loop!
        for h2 in cutlass.range_constexpr(2):
            for i2 in cutlass.range_constexpr(2):
                inv = 1.0 / quad_sum_f32(l_local[i2 + 2 * h2])
                q_idx = qt * SM90_QUERY_TILE + 64 * h2 + 16 * w4 + 8 * i2 + lr
                if row < band and q_idx < n:
                    for v in cutlass.range_constexpr(16):
                        if cutlass.const_expr((v // 2) % 2 == i2):
                            d = 8 * (v // 4) + 2 * lc + v % 2
                            mO[q_idx, d, row, head] = cutlass.BFloat16(
                                acc_o[v, h2, 0] * (mVScale[d, brow, head] * inv)
                            )


class MixedPrecAttention:
    """Hopper SM90 mixed-precision triangle attention (BF16 Q/K/V + BF16/UINT8/FP32 bias + RG=2/3 + sum_mma)."""

    def __init__(
        self,
        *,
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
    ):
        if key_chunk not in (32, 64) or bias_mode not in ("bf16", "u8", "fp32_c64") or q_stages not in (1, 2):
            raise ValueError(
                f"unsupported MixedPrecAttention config: key_chunk={key_chunk}, bias_mode={bias_mode}, q_stages={q_stages}"
            )
        if row_group not in (2, 3):
            raise ValueError(f"row_group must be 2 or 3, got {row_group}")
        if dbl_p and key_chunk != 32:
            raise ValueError("dbl_p=True requires key_chunk=32")
        if poly_div not in (0, 4, 8):
            raise ValueError(f"poly_div must be 0, 4, or 8, got {poly_div}")
        if spec_max and (key_chunk != 32 or not use_sum_mma):
            raise ValueError("spec_max=True requires key_chunk=32 and use_sum_mma=True")
        if spec_max and (fused_vote or raw_max or poly_div != 0):
            raise ValueError("spec_max=True cannot be combined with fused_vote, raw_max, or poly_div")
        if spec_pp and (
            not spec_max or key_chunk != 32 or not use_sum_mma or dbl_p or bias_mode not in ("bf16", "fp32_c64")
        ):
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
        self.key_chunk = key_chunk
        self.chunks = SM90_KEY_TILE // key_chunk
        self.bias_mode = bias_mode
        self.bias_is_u8 = (bias_mode == "u8")
        self.bias_is_f32c64 = (bias_mode == "fp32_c64")
        self.q_in_registers = q_in_registers
        self.q_stages = q_stages
        self.p_split = p_split and (key_chunk == 64)
        self.row_group = row_group
        self.warpgroups = 1 + row_group
        self.consumer_warps = row_group * 4
        self.prod_regs = PRODUCER_REGS_RG2 if row_group == 2 else PRODUCER_REGS
        self.cons_regs = CONSUMER_REGS_RG2 if row_group == 2 else CONSUMER_REGS
        self.use_sum_mma = use_sum_mma
        self.fused_vote = fused_vote
        self.dbl_p = dbl_p
        self.raw_max = raw_max
        self.poly_div = poly_div
        self.fast_wait = fast_wait
        self.spec_max = spec_max
        self.spec_pp = spec_pp
        self.spec_df = spec_df
        self.inplace_acc = inplace_acc
        self.pre_ex2 = pre_ex2
        self.vote_before_wait = vote_before_wait
        self.b_stages = (3 if (self.bias_is_u8 or row_group == 2) else 2) if b_stages is None else b_stages
        if self.bias_is_u8:
            self.step_words = U8_CODE_WORDS + self.chunks * SM90_QUERY_TILE * 2
        elif self.bias_is_f32c64:
            self.step_words = SM90_QUERY_TILE * 64  # 8,192 FP32 words = 32 KiB per 64-key chunk
        else:
            self.step_words = (SM90_QUERY_TILE * SM90_KEY_TILE) // 2  # 8,192 Int32 = 32 KiB per 128-key step
        self.field = fail_field(self.b_stages)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mV: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mBits: cute.Tensor,
        mKeyIn: cute.Tensor,
        mKeyVal: cute.Tensor,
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
        stream: cuda.CUstream,
    ):
        bf16 = cutlass.BFloat16
        k_major, mn_major = utils.LayoutEnum.ROW_MAJOR, utils.LayoutEnum.COL_MAJOR
        q_stages_rows = self.q_stages * self.row_group
        kv_stages_rows = KV_STAGES * self.row_group

        q_layout = sm90_utils.make_smem_layout_a(k_major, (SM90_QUERY_TILE, self.key_chunk, DIMS), bf16, q_stages_rows)
        k_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), bf16, kv_stages_rows)
        v_layout = sm90_utils.make_smem_layout_b(mn_major, (64, DIMS, SM90_KEY_TILE), bf16, kv_stages_rows)
        ones_layout = sm90_utils.make_smem_layout_b(k_major, (64, ONES_N8, 32), bf16, 1)

        tma_q, tQ = _tma_tile(mQ, q_layout)
        tma_k, tK = _tma_tile(mK, k_layout)
        tma_v, tV = _tma_tile(mV, k_layout)

        k_mode, mn_mode, rmem = (
            cute.nvgpu.OperandMajorMode.K,
            cute.nvgpu.OperandMajorMode.MN,
            warpgroup.OperandSource.RMEM,
        )
        q_source = rmem if self.q_in_registers else warpgroup.OperandSource.SMEM
        qk_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_mode, k_mode, cutlass.Float32, (1, 1, 1), (64, self.key_chunk), q_source
        )
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_mode, mn_mode, cutlass.Float32, (1, 1, 1), (64, DIMS), rmem
        )
        sum_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_mode, k_mode, cutlass.Float32, (1, 1, 1), (64, ONES_N8), rmem
        )

        bias_layout = cute.make_layout((self.step_words, self.b_stages), stride=(1, self.step_words))
        fails_layout = cute.make_layout((WARPGROUPS, FAIL_FIELDS), stride=(FAIL_FIELDS, 1))
        barriers = B_FULL_BASE + 2 * self.b_stages

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, WARPGROUPS * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, WARPGROUPS], 8]
            sq: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_layout)], 1024]
            sk: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_layout)], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_layout)], 1024]
            sones: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(ones_layout)], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, cute.cosize(bias_layout)], 128]

        self.storage = Storage
        self.kernel(
            qk_mma, pv_mma, sum_mma, tma_q, tQ, tma_k, tK, tma_v, tV,
            mO, mBias, mBits, mKeyIn, mKeyVal, mCounters, mTimeouts, mFails,
            q_layout, k_layout, v_layout, ones_layout, bias_layout, fails_layout,
            n, band, n_rg, n_qt, tiles, sr, sq, fence, scale_log2, budget, diag,
        ).launch(grid=[blocks, 1, 1], block=[self.warpgroups * WG, 1, 1], stream=stream, min_blocks_per_mp=1)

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
        mKeyIn: cute.Tensor,
        mKeyVal: cute.Tensor,
        mCounters: cute.Tensor,
        mTimeouts: cute.Tensor,
        mFails: cute.Tensor,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        ones_layout: cute.ComposedLayout,
        bias_layout: cute.Layout,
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
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(tidx // WG)
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        sQ = storage.sq.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sK = storage.sk.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = storage.sv.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sVt = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sOnes = storage.sones.get_tensor(ones_layout.outer, swizzle=ones_layout.inner)
        sB = storage.sb.get_tensor(bias_layout)
        sBf32 = storage.sb.get_tensor(bias_layout, dtype=cutlass.Float32)
        sFails = storage.fails.get_tensor(fails_layout)
        sProg = storage.prog.get_tensor(cute.make_layout(WARPGROUPS))
        sProgAll = storage.prog.get_tensor(cute.make_layout(1), dtype=cutlass.Int64)

        if tidx == 0:
            for r in cutlass.range_constexpr(WARPGROUPS):
                sProg[r] = cutlass.Int16(0)
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    sFails[r, f] = cutlass.Int64(0)
            for s in cutlass.range_constexpr(self.q_stages):
                cute.arch.mbarrier_init(bars + Q_FULL + s, 1)
                cute.arch.mbarrier_init(bars + Q_EMPTY + s, self.consumer_warps)
            for s in cutlass.range_constexpr(KV_STAGES):
                cute.arch.mbarrier_init(bars + KV_FULL + s, 1)
                cute.arch.mbarrier_init(bars + KV_EMPTY + s, self.consumer_warps)
            for c in cutlass.range_constexpr(self.b_stages):
                cute.arch.mbarrier_init(bars + B_FULL_BASE + c, 1)
                cute.arch.mbarrier_init(bars + B_FULL_BASE + self.b_stages + c, self.consumer_warps)
            cute.arch.mbarrier_init_fence()
        if cutlass.const_expr(self.use_sum_mma):
            if tidx < ONES_N8 * 32:
                sOnes[tidx // 32, tidx % 32, 0] = cutlass.BFloat16(1.0)
            cute.arch.fence_proxy("async.shared", space="cta")
        cute.arch.sync_threads()

        n_kt = (n + SM90_KEY_TILE - 1) // SM90_KEY_TILE
        mine = (tiles - block + SM90_BLOCKS - 1) // SM90_BLOCKS
        arrive_step = n_kt - SM90_FENCE_STEPS
        if arrive_step < 0:
            arrive_step = 0

        if wg == 0:
            cute.arch.setmaxregister_decrease(self.prod_regs)
            if warp == KV_WARP:
                load_qkv_bf16(
                    tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, sFails, sProgAll,
                    block, mine, n_rg, n_qt, n_kt, band, sr, sq, fence, budget, lane, self.q_stages,
                    row_group=self.row_group, field=self.field, fast_wait=self.fast_wait,
                )
            if warp == BIAS_WARP:
                if cutlass.const_expr(self.bias_is_f32c64):
                    load_bias_c64_ring(
                        mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
                        block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
                        self.step_words, self.b_stages, field=self.field, fast_wait=self.fast_wait,
                    )
                else:
                    load_bias_step_ring(
                        mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
                        block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
                        self.step_words, self.b_stages, field=self.field, fast_wait=self.fast_wait,
                    )
            if warp == FENCE_WARP and fence != 0:
                run_fence(mCounters, mTimeouts, mine, tiles, fence, diag, lane)
            if warp <= BIAS_WARP:
                if (diag & DIAG_DRAIN) != 0:
                    drain(sFails)
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=BAR_LOADERS_DONE, number_of_threads=LOADER_THREADS)
                if warp == KV_WARP and lane == 0:
                    for f in cutlass.range_constexpr(FAIL_FIELDS):
                        mFails[block * WARPGROUPS, f] = sFails[0, f]
        else:
            cute.arch.setmaxregister_increase(self.cons_regs)
            local = tidx % WG
            if cutlass.const_expr(self.spec_pp):
                consume_mp_spec_pp(
                    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, sBf32, bars,
                    mO, mBits, sFails, sProg, sProgAll,
                    block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq, scale_log2, budget,
                    self.bias_is_f32c64, self.b_stages, self.q_stages,
                    not self.q_in_registers, self.row_group, fast_wait=self.fast_wait, field=self.field,
                )
            elif cutlass.const_expr(self.spec_df):
                consume_mp_spec_df(
                    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, bars,
                    mO, mBits, sFails, sProg, sProgAll,
                    block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq, scale_log2, budget,
                    self.b_stages, self.q_stages, not self.q_in_registers, self.row_group,
                    fast_wait=self.fast_wait, inplace_acc=self.inplace_acc, field=self.field,
                )
            else:
                consume_mp(
                    qk_mma, pv_mma, sum_mma, sQ, sK, sVt, sOnes, sB, sBf32, bars,
                    mO, mBits, mKeyIn, mKeyVal, sFails, sProg, sProgAll,
                    block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq, scale_log2, budget,
                    self.key_chunk, self.bias_is_u8, self.bias_is_f32c64, self.b_stages, self.q_stages,
                    not self.q_in_registers, self.p_split, self.row_group, self.use_sum_mma,
                    fused_vote=self.fused_vote, dbl_p=self.dbl_p, raw_max=self.raw_max,
                    poly_div=self.poly_div, fast_wait=self.fast_wait, spec_max=self.spec_max,
                    vote_before_wait=self.vote_before_wait, inplace_acc=self.inplace_acc,
                    pre_ex2=self.pre_ex2, field=self.field,
                )
            if (diag & DIAG_DRAIN) != 0:
                drain(sFails)
            cute.arch.barrier(barrier_id=wg, number_of_threads=WG)
            if local == 0:
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    mFails[block * WARPGROUPS + wg, f] = sFails[wg, f]


class MixedPrecInt8PvAttention:
    """Hopper SM90 mixed-precision triangle attention: BF16 QK + 128-key bias + native INT8 U8xS8 PV."""

    def __init__(
        self,
        *,
        key_chunk: int = 32,
        bias_mode: str = "bf16",
        q_in_registers: bool = False,
        b_stages: int | None = None,
        q_stages: int = 2,
    ):
        if key_chunk not in (32, 64) or bias_mode not in ("bf16", "u8") or q_stages not in (1, 2):
            raise ValueError(
                f"unsupported MixedPrecInt8PvAttention config: key_chunk={key_chunk}, bias_mode={bias_mode}"
            )
        self.key_chunk = key_chunk
        self.chunks = SM90_KEY_TILE // key_chunk
        self.bias_mode = bias_mode
        self.bias_is_u8 = (bias_mode == "u8")
        self.q_in_registers = q_in_registers
        self.q_stages = q_stages
        self.b_stages = 3 if b_stages is None else b_stages
        self.step_words = (
            (U8_CODE_WORDS + self.chunks * SM90_QUERY_TILE * 2)
            if self.bias_is_u8
            else (SM90_QUERY_TILE * SM90_KEY_TILE) // 2
        )
        self.field = fail_field(self.b_stages)

    @cute.jit
    def __call__(
        self,
        mQ: cute.Tensor,
        mK: cute.Tensor,
        mVt: cute.Tensor,
        mVScale: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mBits: cute.Tensor,
        mKeyIn: cute.Tensor,
        mKeyVal: cute.Tensor,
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
        stream: cuda.CUstream,
    ):
        bf16, u8, s8 = cutlass.BFloat16, cutlass.Uint8, cutlass.Int8
        k_major = utils.LayoutEnum.ROW_MAJOR
        q_stages_rows = self.q_stages * SM90_ROW_GROUP
        kv_stages_rows = KV_STAGES * SM90_ROW_GROUP

        q_layout = sm90_utils.make_smem_layout_a(k_major, (SM90_QUERY_TILE, self.key_chunk, DIMS), bf16, q_stages_rows)
        k_layout = sm90_utils.make_smem_layout_b(k_major, (64, SM90_KEY_TILE, DIMS), bf16, kv_stages_rows)
        v_layout = sm90_utils.make_smem_layout_b(k_major, (64, DIMS, SM90_KEY_TILE), s8, kv_stages_rows)

        tma_q, tQ = _tma_tile(mQ, q_layout)
        tma_k, tK = _tma_tile(mK, k_layout)
        tma_v, tV = cpasync.make_tiled_tma_atom(
            cpasync.CopyBulkTensorTileG2SOp(), mVt, v_layout, (DIMS, SM90_KEY_TILE)
        )

        k_mode, rmem = cute.nvgpu.OperandMajorMode.K, warpgroup.OperandSource.RMEM
        q_source = rmem if self.q_in_registers else warpgroup.OperandSource.SMEM
        qk_mma = sm90_utils.make_trivial_tiled_mma(
            bf16, bf16, k_mode, k_mode, cutlass.Float32, (1, 1, 1), (64, self.key_chunk), q_source
        )
        pv_mma = sm90_utils.make_trivial_tiled_mma(
            u8, s8, k_mode, k_mode, cutlass.Int32, (1, 1, 1), (64, DIMS), rmem
        )

        bias_layout = cute.make_layout((self.step_words, self.b_stages), stride=(1, self.step_words))
        fails_layout = cute.make_layout((WARPGROUPS, FAIL_FIELDS), stride=(FAIL_FIELDS, 1))
        barriers = B_FULL_BASE + 2 * self.b_stages

        @cute.struct
        class Storage:
            bars: cute.struct.MemRange[cutlass.Int64, barriers]
            fails: cute.struct.MemRange[cutlass.Int64, WARPGROUPS * FAIL_FIELDS]
            prog: cute.struct.Align[cute.struct.MemRange[cutlass.Int16, WARPGROUPS], 8]
            sq: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(q_layout)], 1024]
            sk: cute.struct.Align[cute.struct.MemRange[bf16, cute.cosize(k_layout)], 1024]
            sv: cute.struct.Align[cute.struct.MemRange[s8, cute.cosize(v_layout)], 1024]
            sb: cute.struct.Align[cute.struct.MemRange[cutlass.Int32, cute.cosize(bias_layout)], 128]

        self.storage = Storage
        self.kernel(
            qk_mma, pv_mma, tma_q, tQ, tma_k, tK, tma_v, tV,
            mVScale, mO, mBias, mBits, mKeyIn, mKeyVal, mCounters, mTimeouts, mFails,
            q_layout, k_layout, v_layout, bias_layout, fails_layout,
            n, band, n_rg, n_qt, tiles, sr, sq, fence, scale_log2, budget, diag,
        ).launch(grid=[blocks, 1, 1], block=[WARPGROUPS * WG, 1, 1], stream=stream, min_blocks_per_mp=1)

    @cute.kernel
    def kernel(
        self,
        qk_mma: cute.TiledMma,
        pv_mma: cute.TiledMma,
        tma_q: cute.CopyAtom,
        tQ: cute.Tensor,
        tma_k: cute.CopyAtom,
        tK: cute.Tensor,
        tma_v: cute.CopyAtom,
        tV: cute.Tensor,
        mVScale: cute.Tensor,
        mO: cute.Tensor,
        mBias: cute.Tensor,
        mBits: cute.Tensor,
        mKeyIn: cute.Tensor,
        mKeyVal: cute.Tensor,
        mCounters: cute.Tensor,
        mTimeouts: cute.Tensor,
        mFails: cute.Tensor,
        q_layout: cute.ComposedLayout,
        k_layout: cute.ComposedLayout,
        v_layout: cute.ComposedLayout,
        bias_layout: cute.Layout,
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
    ):
        tidx, _, _ = cute.arch.thread_idx()
        block, _, _ = cute.arch.block_idx()
        wg = cute.arch.make_warp_uniform(tidx // WG)
        warp = cute.arch.make_warp_uniform(tidx // 32)
        lane = tidx % 32
        storage = utils.SmemAllocator().allocate(self.storage)
        bars = storage.bars.data_ptr()
        sQ = storage.sq.get_tensor(q_layout.outer, swizzle=q_layout.inner)
        sK = storage.sk.get_tensor(k_layout.outer, swizzle=k_layout.inner)
        sV = storage.sv.get_tensor(v_layout.outer, swizzle=v_layout.inner)
        sB = storage.sb.get_tensor(bias_layout)
        sBf32 = storage.sb.get_tensor(bias_layout, dtype=cutlass.Float32)
        sFails = storage.fails.get_tensor(fails_layout)
        sProg = storage.prog.get_tensor(cute.make_layout(WARPGROUPS))
        sProgAll = storage.prog.get_tensor(cute.make_layout(1), dtype=cutlass.Int64)

        if tidx == 0:
            for r in cutlass.range_constexpr(WARPGROUPS):
                sProg[r] = cutlass.Int16(0)
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    sFails[r, f] = cutlass.Int64(0)
            for s in cutlass.range_constexpr(self.q_stages):
                cute.arch.mbarrier_init(bars + Q_FULL + s, 1)
                cute.arch.mbarrier_init(bars + Q_EMPTY + s, CONSUMER_WARPS)
            for s in cutlass.range_constexpr(KV_STAGES):
                cute.arch.mbarrier_init(bars + KV_FULL + s, 1)
                cute.arch.mbarrier_init(bars + KV_EMPTY + s, CONSUMER_WARPS)
            for c in cutlass.range_constexpr(self.b_stages):
                cute.arch.mbarrier_init(bars + B_FULL_BASE + c, 1)
                cute.arch.mbarrier_init(bars + B_FULL_BASE + self.b_stages + c, CONSUMER_WARPS)
            cute.arch.mbarrier_init_fence()
        cute.arch.sync_threads()

        n_kt = (n + SM90_KEY_TILE - 1) // SM90_KEY_TILE
        mine = (tiles - block + SM90_BLOCKS - 1) // SM90_BLOCKS
        arrive_step = n_kt - SM90_FENCE_STEPS
        if arrive_step < 0:
            arrive_step = 0

        if wg == 0:
            cute.arch.setmaxregister_decrease(PRODUCER_REGS)
            if warp == KV_WARP:
                load_qkv_bf16_vi8(
                    tma_q, tQ, tma_k, tK, tma_v, tV, sQ, sK, sV, bars, sFails, sProgAll,
                    block, mine, n_rg, n_qt, n_kt, band, sr, sq, fence, budget, lane, self.q_stages, field=self.field,
                )
            if warp == BIAS_WARP:
                load_bias_step_ring(
                    mBias, sB, bars, mCounters, sFails, sProg, sProgAll,
                    block, mine, n_rg, n_qt, n_kt, sr, sq, arrive_step, fence, budget, lane,
                    self.step_words, self.b_stages, field=self.field,
                )
            if warp == FENCE_WARP and fence != 0:
                run_fence(mCounters, mTimeouts, mine, tiles, fence, diag, lane)
            if warp <= BIAS_WARP:
                if (diag & DIAG_DRAIN) != 0:
                    drain(sFails)
                cute.arch.sync_warp()
                cute.arch.barrier(barrier_id=BAR_LOADERS_DONE, number_of_threads=LOADER_THREADS)
                if warp == KV_WARP and lane == 0:
                    for f in cutlass.range_constexpr(FAIL_FIELDS):
                        mFails[block * WARPGROUPS, f] = sFails[0, f]
        else:
            cute.arch.setmaxregister_increase(CONSUMER_REGS)
            local = tidx % WG
            consume_mp_i8pv(
                qk_mma, pv_mma, sQ, sK, sV, sB, sBf32, bars,
                mO, mVScale, mBits, mKeyIn, mKeyVal, sFails, sProg, sProgAll,
                block, mine, wg, local, lane, n, band, n_rg, n_qt, n_kt, sr, sq, scale_log2, budget,
                self.key_chunk, self.bias_is_u8, self.b_stages, self.q_stages, not self.q_in_registers,
                field=self.field,
            )
            if (diag & DIAG_DRAIN) != 0:
                drain(sFails)
            cute.arch.barrier(barrier_id=wg, number_of_threads=WG)
            if local == 0:
                for f in cutlass.range_constexpr(FAIL_FIELDS):
                    mFails[block * WARPGROUPS + wg, f] = sFails[wg, f]
