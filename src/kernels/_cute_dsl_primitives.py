"""Shared CUTLASS CuTe DSL inline-PTX and @cute.jit primitives for Blackwell (SM120) and Hopper (SM90).

Imported strictly by ``src/kernels/_*_cute.py`` kernel modules (never by public CPU-importable
modules or Triton launchers). Target: ``nvidia-cutlass-dsl==4.5.2`` / CUDA 13.x.
"""

import cutlass
import cutlass.cute as cute
from cutlass._mlir.dialects import llvm
from cutlass.cutlass_dsl import T, dsl_user_op

LOG2_E_F32 = 1.4426950408889634


@cute.jit
def smem_ptr_u32(ptr):
    """Return 32-bit shared-memory byte address from a CuTe SMEM pointer."""
    return cutlass.Int32(ptr.toint())


# ------------------------------------------------------------------ Global memory loads & stores (64-bit addr)


@dsl_user_op
def ld_global_u8(ptr_i64, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .u8 %v; ld.global.u8 %v, [{addr_expr}]; cvt.u32.u8 $0, %v; }}",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_u16(ptr_i64, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .u16 %v; ld.global.u16 %v, [{addr_expr}]; cvt.u32.u16 $0, %v; }}",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_b32(ptr_i64, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
            f"ld.global.b32 $0, [{addr_expr}];",
            "=r,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_f32(ptr_i64, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
            f"ld.global.f32 $0, [{addr_expr}];",
            "=f,l",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_global_v2_b32(ptr_i64, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$2" if byte_off == 0 else f"$2 + {int(byte_off)}"
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        f"ld.global.v2.b32 {{$0, $1}}, [{addr_expr}];",
        "=r,=r,l",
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
def ld_global_v4_b32(ptr_i64, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$4" if byte_off == 0 else f"$4 + {int(byte_off)}"
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip)],
        f"ld.global.v4.b32 {{$0, $1, $2, $3}}, [{addr_expr}];",
        "=r,=r,=r,=r,l",
        has_side_effects=True,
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
def st_global_u8(ptr_i64, val_i32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip), cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip)],
        f"{{ .reg .u8 %v; cvt.u8.u32 %v, $1; st.global.u8 [{addr_expr}], %v; }}",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_u16(ptr_i64, val_i32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip), cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip)],
        f"{{ .reg .u16 %v; cvt.u16.u32 %v, $1; st.global.u16 [{addr_expr}], %v; }}",
        "l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_b32(ptr_i64, val_i32, byte_off: int = 0, *, loc=None, ip=None):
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
def st_global_f32(ptr_i64, val_f32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip), cutlass.Float32(val_f32).ir_value(loc=loc, ip=ip)],
        f"st.global.f32 [{addr_expr}], $1;",
        "l,f",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v2_b32(ptr_i64, v0, v1, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
        ],
        f"st.global.v2.b32 [{addr_expr}], {{$1, $2}};",
        "l,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_global_v4_b32(ptr_i64, v0, v1, v2, v3, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [
            cutlass.Int64(ptr_i64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        f"st.global.v4.b32 [{addr_expr}], {{$1, $2, $3, $4}};",
        "l,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


# ------------------------------------------------------------------ Shared memory loads, stores & cp.async (32-bit addr)


@dsl_user_op
def ld_shared_u16(smem_u32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
            f"{{ .reg .u16 %v; ld.shared.u16 %v, [{addr_expr}]; cvt.u32.u16 $0, %v; }}",
            "=r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_b32(smem_u32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
            f"ld.shared.b32 $0, [{addr_expr}];",
            "=r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_f32(smem_u32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
            f"ld.shared.f32 $0, [{addr_expr}];",
            "=f,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_i64(smem_u32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$1" if byte_off == 0 else f"$1 + {int(byte_off)}"
    return cutlass.Int64(
        llvm.inline_asm(
            T.i64(),
            [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
            f"ld.shared.u64 $0, [{addr_expr}];",
            "=l,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def ld_shared_v2_b32(smem_u32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$2" if byte_off == 0 else f"$2 + {int(byte_off)}"
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v2.b32 {{$0, $1}}, [{addr_expr}];",
        "=r,=r,r",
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
def ld_shared_v4_b32(smem_u32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$4" if byte_off == 0 else f"$4 + {int(byte_off)}"
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        f"ld.shared.v4.b32 {{$0, $1, $2, $3}}, [{addr_expr}];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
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
def st_shared_u16(smem_u32, val_i32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip)],
        f"{{ .reg .u16 %v; cvt.u16.u32 %v, $1; st.shared.u16 [{addr_expr}], %v; }}",
        "r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_b32(smem_u32, val_i32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip), cutlass.Int32(val_i32).ir_value(loc=loc, ip=ip)],
        f"st.shared.b32 [{addr_expr}], $1;",
        "r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_f32(smem_u32, val_f32, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip), cutlass.Float32(val_f32).ir_value(loc=loc, ip=ip)],
        f"st.shared.f32 [{addr_expr}], $1;",
        "r,f",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_i64(smem_u32, val_i64, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip), cutlass.Int64(val_i64).ir_value(loc=loc, ip=ip)],
        f"st.shared.u64 [{addr_expr}], $1;",
        "r,l",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v2_b32(smem_u32, v0, v1, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
        ],
        f"st.shared.v2.b32 [{addr_expr}], {{$1, $2}};",
        "r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def st_shared_v4_b32(smem_u32, v0, v1, v2, v3, byte_off: int = 0, *, loc=None, ip=None):
    addr_expr = "$0" if byte_off == 0 else f"$0 + {int(byte_off)}"
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v0).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v1).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v2).ir_value(loc=loc, ip=ip),
            cutlass.Int32(v3).ir_value(loc=loc, ip=ip),
        ],
        f"st.shared.v4.b32 [{addr_expr}], {{$1, $2, $3, $4}};",
        "r,r,r,r,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_ca_16(smem_u32, gmem_u64, src_bytes_i32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_u64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_bytes_i32).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.ca.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_cg_16(smem_u32, gmem_u64, src_bytes_i32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_u64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(src_bytes_i32).ir_value(loc=loc, ip=ip),
        ],
        "cp.async.cg.shared.global [$0], [$1], 16, $2;",
        "r,l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def cp_async_cg_16_pred(smem_u32, gmem_u64, valid_i32, *, loc=None, ip=None):
    llvm.inline_asm(
        None,
        [
            cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip),
            cutlass.Int64(gmem_u64).ir_value(loc=loc, ip=ip),
            cutlass.Int32(valid_i32).ir_value(loc=loc, ip=ip),
        ],
        "{ .reg .pred %p; .reg .u32 %sz; setp.ne.s32 %p, $2, 0; selp.u32 %sz, 16, 0, %p; "
        "cp.async.cg.shared.global [$0], [$1], 16, %sz; }",
        "r,l,r",
        has_side_effects=True,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )


@dsl_user_op
def ldmatrix_m8n8_x4_b16(smem_u32, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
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
def ldmatrix_m8n8_x4_trans_b16(smem_u32, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32(), T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {$0, $1, $2, $3}, [$4];",
        "=r,=r,=r,=r,r",
        has_side_effects=True,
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
def ldmatrix_m8n8_x2_b16(smem_u32, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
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
def ldmatrix_m8n8_x2_trans_b16(smem_u32, *, loc=None, ip=None):
    struct_ty = llvm.StructType.get_literal([T.i32(), T.i32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(smem_u32).ir_value(loc=loc, ip=ip)],
        "ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {$0, $1}, [$2];",
        "=r,=r,r",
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
def cp_async_commit(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.commit_group;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@dsl_user_op
def cp_async_wait_all(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.wait_all;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@dsl_user_op
def cp_async_wait_group_0(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.wait_group 0;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


@dsl_user_op
def cp_async_wait_group_1(*, loc=None, ip=None):
    llvm.inline_asm(None, [], "cp.async.wait_group 1;", "", has_side_effects=True, asm_dialect=0, loc=loc, ip=ip)


# ------------------------------------------------------------------ Warp-level Tensor Core MMA (SM80 / SM90 / SM120)


@dsl_user_op
def mma_m16n8k16_bf16_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """Warp mma.sync m16n8k16 (BF16 x BF16 -> FP32 accumulate)."""
    struct_ty = llvm.StructType.get_literal([T.f32()] * 4)
    args = [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
    args += [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)]
    res = llvm.inline_asm(
        struct_ty,
        args,
        "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def mma_m16n8k16_f16_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """Warp mma.sync m16n8k16 (FP16 x FP16 -> FP32 accumulate)."""
    struct_ty = llvm.StructType.get_literal([T.f32()] * 4)
    args = [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
    args += [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)]
    res = llvm.inline_asm(
        struct_ty,
        args,
        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def mma_m16n8k8_tf32_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3, *, loc=None, ip=None):
    """Warp mma.sync m16n8k8 (TF32 x TF32 -> FP32 accumulate)."""
    struct_ty = llvm.StructType.get_literal([T.f32()] * 4)
    args = [cutlass.Int32(x).ir_value(loc=loc, ip=ip) for x in (a0, a1, a2, a3, b0, b1)]
    args += [cutlass.Float32(x).ir_value(loc=loc, ip=ip) for x in (c0, c1, c2, c3)]
    res = llvm.inline_asm(
        struct_ty,
        args,
        "mma.sync.aligned.m16n8k8.row.col.f32.tf32.tf32.f32 "
        "{$0, $1, $2, $3}, {$4, $5, $6, $7}, {$8, $9}, {$10, $11, $12, $13};",
        "=f,=f,=f,=f,r,r,r,r,r,r,f,f,f,f",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [2], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [3], loc=loc, ip=ip)),
    )


@dsl_user_op
def f32_to_tf32_bits(x, *, loc=None, ip=None):
    """Round FP32 scalar to TF32 and return raw 32-bit pattern in Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rna.tf32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


# ------------------------------------------------------------------ Numeric conversions & bitcasts


@dsl_user_op
def f32_as_i32(x, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def i32_as_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "mov.b32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def bf16_u16_to_f32(u16_i32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(u16_i32).ir_value(loc=loc, ip=ip)],
            "{ .reg .u32 %s; shl.b32 %s, $1, 16; mov.b32 $0, %s; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_bf16_u16(x, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %h; cvt.rn.bf16.f32 %h, $1; cvt.u32.u16 $0, %h; }",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_bf16x2_f32(lo, hi, *, loc=None, ip=None):
    """Pack ``lo`` into bits [15:0] and ``hi`` into bits [31:16] as bf16x2 Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(lo).ir_value(loc=loc, ip=ip), cutlass.Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.bf16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_bf16x2_f32(b32, *, loc=None, ip=None):
    """Unpack bf16x2 Int32 -> ``(lo_f32, hi_f32)``."""
    struct_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(b32).ir_value(loc=loc, ip=ip)],
        "{ .reg .u32 %lo, %hi; shl.b32 %lo, $2, 16; and.b32 %hi, $2, 0xffff0000; mov.b32 $0, %lo; mov.b32 $1, %hi; }",
        "=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def f16_u16_to_f32(u16_i32, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(u16_i32).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %h; cvt.u16.u32 %h, $1; cvt.f32.f16 $0, %h; }",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_f16_u16(x, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %h; cvt.rn.f16.f32 %h, $1; cvt.u32.u16 $0, %h; }",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def pack_f16x2_f32(lo, hi, *, loc=None, ip=None):
    """Pack ``lo`` into bits [15:0] and ``hi`` into bits [31:16] as f16x2 Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(lo).ir_value(loc=loc, ip=ip), cutlass.Float32(hi).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f16x2.f32 $0, $2, $1;",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_f16x2_f32(b32, *, loc=None, ip=None):
    """Unpack f16x2 Int32 -> ``(lo_f32, hi_f32)``."""
    struct_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(b32).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 %h0, %h1; mov.b32 {%h0, %h1}, $2; cvt.f32.f16 $0, %h0; cvt.f32.f16 $1, %h1; }",
        "=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


@dsl_user_op
def cvt_rn_satfinite_e4m3x2_f32(lo, hi, *, loc=None, ip=None):
    """Quantize two FP32 values to E4M3FN packed in low 16 bits (``lo`` in [7:0], ``hi`` in [15:8])."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(lo).ir_value(loc=loc, ip=ip), cutlass.Float32(hi).ir_value(loc=loc, ip=ip)],
            "{ .reg .b16 %q; cvt.rn.satfinite.e4m3x2.f32 %q, $2, $1; cvt.u32.u16 $0, %q; }",
            "=r,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def unpack_e4m3x2_f32(u16_in_i32, *, loc=None, ip=None):
    """Decode two E4M3FN bytes packed in low 16 bits -> ``(lo_f32, hi_f32)``."""
    struct_ty = llvm.StructType.get_literal([T.f32(), T.f32()])
    res = llvm.inline_asm(
        struct_ty,
        [cutlass.Int32(u16_in_i32).ir_value(loc=loc, ip=ip)],
        "{ .reg .b16 %q, %h0, %h1; .reg .b32 %p; "
        "cvt.u16.u32 %q, $2; cvt.rn.f16x2.e4m3x2 %p, %q; "
        "mov.b32 {%h0, %h1}, %p; cvt.f32.f16 $0, %h0; cvt.f32.f16 $1, %h1; }",
        "=f,=f,r",
        has_side_effects=False,
        asm_dialect=0,
        loc=loc,
        ip=ip,
    )
    return (
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [0], loc=loc, ip=ip)),
        cutlass.Float32(llvm.extractvalue(T.f32(), res, [1], loc=loc, ip=ip)),
    )


# ------------------------------------------------------------------ Warp shuffles & math


@dsl_user_op
def shfl_bfly_f32(val, delta: int, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(delta)}, 31, 0xffffffff;",
            "=f,f",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_bfly_i32(val, delta: int, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(val).ir_value(loc=loc, ip=ip)],
            f"shfl.sync.bfly.b32 $0, $1, {int(delta)}, 31, 0xffffffff;",
            "=r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx_f32(val, src_lane, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(val).ir_value(loc=loc, ip=ip), cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=f,f,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def shfl_idx_i32(val, src_lane, *, loc=None, ip=None):
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Int32(val).ir_value(loc=loc, ip=ip), cutlass.Int32(src_lane).ir_value(loc=loc, ip=ip)],
            "shfl.sync.idx.b32 $0, $1, $2, 31, 0xffffffff;",
            "=r,r,r",
            has_side_effects=True,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def exp2_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "ex2.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rcp_approx_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "rcp.approx.ftz.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def sqrt_rn_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "sqrt.rn.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def div_rn_f32(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "div.rn.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def rint_f32(x, *, loc=None, ip=None):
    """IEEE round-to-nearest-even integer in FP32."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rni.f32.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def f32_to_s32_rni(x, *, loc=None, ip=None):
    """IEEE round-to-nearest-even float32 -> signed Int32."""
    return cutlass.Int32(
        llvm.inline_asm(
            T.i32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rni.s32.f32 $0, $1;",
            "=r,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def s32_to_f32(x, *, loc=None, ip=None):
    """Convert signed Int32 -> Float32."""
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Int32(x).ir_value(loc=loc, ip=ip)],
            "cvt.rn.f32.s32 $0, $1;",
            "=f,r",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def abs_f32(x, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(x).ir_value(loc=loc, ip=ip)],
            "abs.f32 $0, $1;",
            "=f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def max_f32(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "max.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@dsl_user_op
def min_f32(a, b, *, loc=None, ip=None):
    return cutlass.Float32(
        llvm.inline_asm(
            T.f32(),
            [cutlass.Float32(a).ir_value(loc=loc, ip=ip), cutlass.Float32(b).ir_value(loc=loc, ip=ip)],
            "min.f32 $0, $1, $2;",
            "=f,f,f",
            has_side_effects=False,
            asm_dialect=0,
            loc=loc,
            ip=ip,
        )
    )


@cute.jit
def clamp_f32(x, lo, hi):
    return min_f32(max_f32(x, cutlass.Float32(lo)), cutlass.Float32(hi))


@cute.jit
def quad_sum_f32(x):
    v = cutlass.Float32(x)
    v = v + shfl_bfly_f32(v, 1)
    v = v + shfl_bfly_f32(v, 2)
    return v


@cute.jit
def quad_max_f32(x):
    v = cutlass.Float32(x)
    v = max_f32(v, shfl_bfly_f32(v, 1))
    v = max_f32(v, shfl_bfly_f32(v, 2))
    return v


@cute.jit
def group8_max_f32(x):
    v = cutlass.Float32(x)
    v = max_f32(v, shfl_bfly_f32(v, 1))
    v = max_f32(v, shfl_bfly_f32(v, 2))
    v = max_f32(v, shfl_bfly_f32(v, 4))
    return v


@cute.jit
def group16_max_f32(x):
    v = group8_max_f32(x)
    v = max_f32(v, shfl_bfly_f32(v, 8))
    return v


@cute.jit
def group16_sum_f32(x):
    v = quad_sum_f32(x)
    v = v + shfl_bfly_f32(v, 4)
    v = v + shfl_bfly_f32(v, 8)
    return v


@cute.jit
def warp_sum_f32(x):
    v = quad_sum_f32(x)
    v = v + shfl_bfly_f32(v, 4)
    v = v + shfl_bfly_f32(v, 8)
    v = v + shfl_bfly_f32(v, 16)
    return v


@cute.jit
def warp_max_f32(x):
    v = group16_max_f32(x)
    v = max_f32(v, shfl_bfly_f32(v, 16))
    return v


@cute.jit
def warp_min_f32(x):
    v = cutlass.Float32(x)
    v = min_f32(v, shfl_bfly_f32(v, 1))
    v = min_f32(v, shfl_bfly_f32(v, 2))
    v = min_f32(v, shfl_bfly_f32(v, 4))
    v = min_f32(v, shfl_bfly_f32(v, 8))
    v = min_f32(v, shfl_bfly_f32(v, 16))
    return v


@cute.jit
def sigmoid_f32(x):
    return div_rn_f32(
        cutlass.Float32(1.0),
        cutlass.Float32(1.0) + exp2_f32(cutlass.Float32(x) * cutlass.Float32(-LOG2_E_F32)),
    )


@cute.jit
def sigmoid_approx_f32(x):
    return rcp_approx_f32(
        cutlass.Float32(1.0) + exp2_f32(cutlass.Float32(x) * cutlass.Float32(-LOG2_E_F32))
    )


@cute.jit
def silu_f32(x):
    xf = cutlass.Float32(x)
    return xf * sigmoid_f32(xf)


@cute.jit
def round_to_dtype_f32(val, dt_code):
    """Round FP32 scalar to target dtype (0=bf16, 1=fp16, 2=fp32) and return FP32."""
    if cutlass.const_expr(dt_code == 0):
        return bf16_u16_to_f32(f32_to_bf16_u16(val))
    elif cutlass.const_expr(dt_code == 1):
        return f16_u16_to_f32(f32_to_f16_u16(val))
    else:
        return cutlass.Float32(val)


@cute.jit
def ld_elem_f32(ptr_i64, dt_code):
    """Load element at ``ptr_i64`` in dtype ``dt_code`` (0=bf16, 1=fp16, 2=fp32) as FP32."""
    if cutlass.const_expr(dt_code == 0):
        return bf16_u16_to_f32(ld_global_u16(ptr_i64))
    elif cutlass.const_expr(dt_code == 1):
        return f16_u16_to_f32(ld_global_u16(ptr_i64))
    else:
        return ld_global_f32(ptr_i64)


@cute.jit
def st_elem_f32(ptr_i64, val, dt_code):
    """Store FP32 ``val`` converted to dtype ``dt_code`` (0=bf16, 1=fp16, 2=fp32) at ``ptr_i64``."""
    if cutlass.const_expr(dt_code == 0):
        st_global_u16(ptr_i64, f32_to_bf16_u16(val))
    elif cutlass.const_expr(dt_code == 1):
        st_global_u16(ptr_i64, f32_to_f16_u16(val))
    else:
        st_global_f32(ptr_i64, cutlass.Float32(val))


@cute.jit
def ld_shared_half_as_f32(smem_u32, dt_code):
    """Load 16-bit BF16/FP16 element from SMEM as FP32."""
    if cutlass.const_expr(dt_code == 0):
        return bf16_u16_to_f32(ld_shared_u16(smem_u32))
    else:
        return f16_u16_to_f32(ld_shared_u16(smem_u32))


@cute.jit
def st_shared_half_from_f32(smem_u32, val, dt_code):
    """Round FP32 scalar to 16-bit BF16/FP16 and store in SMEM."""
    if cutlass.const_expr(dt_code == 0):
        st_shared_u16(smem_u32, f32_to_bf16_u16(val))
    else:
        st_shared_u16(smem_u32, f32_to_f16_u16(val))


@cute.jit
def pack_halfx2_f32(lo, hi, dt_code):
    """Pack two FP32 scalars into bf16x2 (dt_code==0) or f16x2 (dt_code==1)."""
    if cutlass.const_expr(dt_code == 0):
        return pack_bf16x2_f32(lo, hi)
    else:
        return pack_f16x2_f32(lo, hi)


@cute.jit
def unpack_halfx2_f32(b32, dt_code):
    """Unpack bf16x2 (dt_code==0) or f16x2 (dt_code==1) Int32 -> ``(lo_f32, hi_f32)``."""
    if cutlass.const_expr(dt_code == 0):
        return unpack_bf16x2_f32(b32)
    else:
        return unpack_f16x2_f32(b32)


@cute.jit
def mma_m16n8k16_f32(dt_code, a0, a1, a2, a3, b0, b1, c0, c1, c2, c3):
    """Dispatch warp m16n8k16 MMA for BF16 (0) or FP16 (1)."""
    if cutlass.const_expr(dt_code == 0):
        return mma_m16n8k16_bf16_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
    else:
        return mma_m16n8k16_f16_f32(a0, a1, a2, a3, b0, b1, c0, c1, c2, c3)
