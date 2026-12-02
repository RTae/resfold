"""Hopper SM90 FP8 E4M3 mixed-precision triangle attention (QGMMA.64x{32,64}x32.F32.E4M3.E4M3).

Zero-dequant FP8 QK (ACCUMULATE=True directly onto FP32 bias in acc_s), 128-key single-release
BF16 bias staging, zero-spill 64-key chunks, register row-sum (no sum_mma), and hybrid MUFU/FMA exp2.
Leaves ``src/kernels/triattn_sm90.py`` and ``sm90-fab1-n8-pv`` completely untouched.
"""

from __future__ import annotations

from functools import cache

import torch

from src.kernels import triattn_sm90 as sm90
from src.kernels import triattn_sm90_int8 as sm90_i8
from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_KEY_TILE,
    SM90_ORDER,
    SM90_QUERY_TILE,
)

# Triton resolves language symbols from the JIT function's module globals.
tl = None

DIMS = 32
LOG2E = sm90.LOG2E
MASKED = sm90.MASKED
FP8_MAX = 448.0
FP8_KEY_CHUNKS = (32, 64)
BIAS_DTYPES = ("fp32", "bf16")
_COMPILED_FP8: dict = {}


@cache
def _get_fp8_triton_kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _stage_bias_fp8_kernel(
        Bias,
        KeyValid,
        Out,
        n,
        n_qt,
        n_kc,
        stride_bh,
        stride_bq,
        stride_bk,
        HAS_KEY_VALID: tl.constexpr,
        KEY_CHUNK: tl.constexpr,
        OUT_BF16: tl.constexpr,
        INV_SCALE_C: tl.constexpr,
        MASKED_C: tl.constexpr,
    ):
        # Stage bias / scale into accumulator-order [H, n_qt, n_kc, 2*nj, 128, 4] for QGMMA ACCUMULATE=True.
        pid_hq = tl.program_id(0)
        kc = tl.program_id(1)
        h = pid_hq // n_qt
        qt = pid_hq - h * n_qt
        slot = pid_hq * n_kc + kc
        n_j: tl.constexpr = KEY_CHUNK // 8
        slot_n: tl.constexpr = 128 * KEY_CHUNK
        SUB: tl.constexpr = 512
        for base in tl.static_range(0, slot_n, SUB):
            idx = base + tl.arange(0, SUB)
            e = idx & 3
            t = (idx >> 2) & 127
            c = idx >> 9
            h2 = c // n_j
            j = c - h2 * n_j
            w = t >> 5
            lr = (t >> 2) & 7
            lc = t & 3
            i = e >> 1
            kk = e & 1
            q_idx = qt * 128 + 64 * h2 + 16 * w + 8 * i + lr
            k_idx = kc * KEY_CHUNK + 8 * j + 2 * lc + kk
            q_in = q_idx < n
            k_in = k_idx < n
            in_bounds = q_in & k_in
            val = tl.load(Bias + h * stride_bh + q_idx * stride_bq + k_idx * stride_bk, mask=in_bounds, other=0.0)
            val = val.to(tl.float32) * INV_SCALE_C
            if HAS_KEY_VALID:
                kv = tl.load(KeyValid + k_idx, mask=k_in, other=0) != 0
                val = tl.where(q_in & k_in & (~kv), MASKED_C, val)
            val = tl.where(q_in & (~k_in), float("-inf"), val)
            val = tl.where(~q_in, 0.0, val)
            if OUT_BF16:
                tl.store(Out + slot * slot_n + idx, val.to(tl.bfloat16))
            else:
                tl.store(Out + slot * slot_n + idx, val)

    @triton.jit
    def _pack_qk_fp8_direct_kernel(
        Q,
        K,
        SeqValid,
        QOut,
        KOut,
        n,
        heads,
        stride_qb,
        stride_qh,
        stride_qn,
        stride_qd,
        stride_kb,
        stride_kh,
        stride_kn,
        stride_kd,
        HAS_SEQ_VALID: tl.constexpr,
        Q_SCALE_C: tl.constexpr,
        K_SCALE_C: tl.constexpr,
    ):
        # Single-pass 2D parallel FP8 E4M3 cast: (band * heads, cdiv(n, 64)). Zero reductions!
        pid = tl.program_id(0)
        tile = tl.program_id(1)
        b = pid // heads
        h = pid - b * heads
        q_base = Q + b * stride_qb + h * stride_qh
        k_base = K + b * stride_kb + h * stride_kh
        qo_base = QOut + pid * n * 32
        ko_base = KOut + pid * n * 32
        d = tl.arange(0, 32)
        t = tile * 64 + tl.arange(0, 64)
        in_n = t < n
        if HAS_SEQ_VALID:
            v = (tl.load(SeqValid + t, mask=in_n, other=0) != 0) & in_n
        else:
            v = in_n
        qv = tl.load(q_base + t[:, None] * stride_qn + d[None, :] * stride_qd, mask=v[:, None], other=0.0).to(
            tl.float32
        )
        kv = tl.load(k_base + t[:, None] * stride_kn + d[None, :] * stride_kd, mask=v[:, None], other=0.0).to(
            tl.float32
        )
        qv = tl.where(v[:, None], tl.minimum(tl.maximum(qv * Q_SCALE_C, -448.0), 448.0), 0.0).to(tl.float8e4nv)
        kv = tl.where(v[:, None], tl.minimum(tl.maximum(kv * K_SCALE_C, -448.0), 448.0), 0.0).to(tl.float8e4nv)
        tl.store(qo_base + t[:, None] * 32 + d[None, :], qv, mask=in_n[:, None])
        tl.store(ko_base + t[:, None] * 32 + d[None, :], kv, mask=in_n[:, None])

    return _stage_bias_fp8_kernel, _pack_qk_fp8_direct_kernel


@torch.no_grad()
def stage_bias_fp8(
    bias: torch.Tensor,
    scale: float,
    key_valid: torch.Tensor | None = None,
    *,
    bias_dtype: str = "bf16",
    key_chunk: int = 64,
    backend: str = "auto",
) -> torch.Tensor:
    """Stage ``bias / scale`` into ``[H, n_qt, n_kc, 2*(key_chunk//8), 128, 4]`` for ``Fp8Attention``."""
    if bias.dim() != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"bias must be [H, N, N], got {tuple(bias.shape)}")
    out_dtype = sm90_i8._bias_torch_dtype(bias_dtype)
    if key_chunk not in FP8_KEY_CHUNKS:
        raise ValueError(f"key_chunk must be one of {FP8_KEY_CHUNKS}, got {key_chunk}")
    heads, n, _ = bias.shape
    if key_valid is not None and (key_valid.dtype != torch.bool or tuple(key_valid.shape) != (n,)):
        raise ValueError(f"key_valid must be bool [{n}], got {key_valid.dtype} {tuple(key_valid.shape)}")
    n_qt, n_kt = -(-n // SM90_QUERY_TILE), -(-n // SM90_KEY_TILE)
    n_kc = n_kt * (SM90_KEY_TILE // key_chunk)
    s_shape = sm90_i8.slot_shape(key_chunk)
    inv_scale = float(1.0 / scale)

    use_triton = (backend == "triton") or (backend == "auto" and bias.is_cuda)
    if use_triton:
        if not bias.is_cuda:
            raise RuntimeError("Triton stage_bias_fp8 requires CUDA tensors")
        kernel, _ = _get_fp8_triton_kernels()
        staged = torch.empty((heads, n_qt, n_kc, *s_shape), dtype=out_dtype, device=bias.device)
        kv_u8 = (key_valid.to(torch.uint8).contiguous() if key_valid is not None
                 else torch.empty(1, dtype=torch.uint8, device=bias.device))
        kernel[(heads * n_qt, n_kc)](
            bias, kv_u8, staged, n, n_qt, n_kc,
            bias.stride(0), bias.stride(1), bias.stride(2),
            HAS_KEY_VALID=key_valid is not None, KEY_CHUNK=key_chunk,
            OUT_BF16=(bias_dtype == "bf16"), INV_SCALE_C=inv_scale, MASKED_C=MASKED,
            num_warps=4,
        )
        return staged

    if backend not in ("auto", "torch"):
        raise ValueError(f"unsupported backend {backend!r}")
    nj = key_chunk // 8
    staged = torch.empty((heads, n_qt, n_kc, *s_shape), dtype=out_dtype, device=bias.device)
    tile = torch.empty((heads, SM90_QUERY_TILE, n_kc * key_chunk), dtype=torch.float32, device=bias.device)
    for qt in range(n_qt):
        q0 = qt * SM90_QUERY_TILE
        rows = min(SM90_QUERY_TILE, n - q0)
        tile[:, :rows, :n].copy_(bias[:, q0:q0 + rows]).mul_(inv_scale)
        if key_valid is not None:
            tile[:, :rows, :n].masked_fill_(~key_valid, MASKED)
        tile[:, :rows, n:] = float("-inf")
        tile[:, rows:] = 0.0
        sm90_i8._tile_view_chunk(staged, qt, key_chunk).copy_(
            tile.to(out_dtype).view(heads, 2, 4, 2, 8, n_kc, nj, 4, 2)
        )
    return staged


def stage_call_fp8(
    bias: torch.Tensor,
    scale: float,
    key_mask: torch.Tensor | None,
    *,
    bias_dtype: str = "bf16",
    key_chunk: int = 64,
    fold_mask: bool = True,
    backend: str = "auto",
) -> dict:
    """Stage one triangle-attention call for ``Fp8Attention``."""
    fold = sm90.rank_one(key_mask) if (fold_mask and key_mask is not None) else None
    staged = stage_bias_fp8(
        bias, scale, None if fold is None else fold[1],
        bias_dtype=bias_dtype, key_chunk=key_chunk, backend=backend,
    )
    return {
        "staged": staged,
        "fold": fold is not None,
        "seq_valid": None if fold is None else fold[1],
        "path": "fold" if fold is not None else "bits",
        "bias_dtype": bias_dtype,
        "key_chunk": key_chunk,
    }


@torch.no_grad()
def pack_qk_fp8(
    q: torch.Tensor,
    k: torch.Tensor,
    seq_valid: torch.Tensor | None = None,
    *,
    q_scale: float = 1.0,
    k_scale: float = 1.0,
    backend: str = "auto",
) -> dict[str, torch.Tensor]:
    """Single-pass cast of BF16 ``q, k [band, H, N, 32]`` to ``torch.float8_e4m3fn`` (zero reductions!)."""
    if q.ndim != 4 or k.shape != q.shape or q.shape[-1] != DIMS:
        raise ValueError(f"expected matching [band, H, N, 32] tensors, got {tuple(q.shape)} and {tuple(k.shape)}")
    band, heads, n, _ = q.shape
    use_triton = (backend == "triton") or (backend == "auto" and q.is_cuda)
    if use_triton:
        if not (q.is_cuda and k.is_cuda):
            raise RuntimeError("Triton pack_qk_fp8 requires CUDA tensors")
        _, pack_kernel = _get_fp8_triton_kernels()
        dev = q.device
        q_f8 = torch.empty((band, heads, n, DIMS), dtype=torch.float8_e4m3fn, device=dev)
        k_f8 = torch.empty((band, heads, n, DIMS), dtype=torch.float8_e4m3fn, device=dev)
        sv_u8 = (seq_valid.to(torch.uint8).contiguous() if seq_valid is not None
                 else torch.empty(1, dtype=torch.uint8, device=dev))
        pack_kernel[(band * heads, -(-n // 64))](
            q, k, sv_u8, q_f8, k_f8, n, heads,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            HAS_SEQ_VALID=seq_valid is not None, Q_SCALE_C=float(q_scale), K_SCALE_C=float(k_scale),
            num_warps=4,
        )
        return {"q_f8": q_f8, "k_f8": k_f8}

    if backend not in ("auto", "torch"):
        raise ValueError(f"unsupported backend {backend!r}")
    qf = (q.float() * float(q_scale)).clamp(-FP8_MAX, FP8_MAX)
    kf = (k.float() * float(k_scale)).clamp(-FP8_MAX, FP8_MAX)
    if seq_valid is not None:
        m = seq_valid[None, None, :, None]
        qf = torch.where(m, qf, 0.0)
        kf = torch.where(m, kf, 0.0)
    return {"q_f8": qf.to(torch.float8_e4m3fn).contiguous(), "k_f8": kf.to(torch.float8_e4m3fn).contiguous()}


@torch.no_grad()
def reference_fp8_attention(
    q_f8: torch.Tensor,
    k_f8: torch.Tensor,
    v: torch.Tensor,
    bias_div_scale: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 64,
) -> torch.Tensor:
    """Exact PyTorch FP32-accum reference of ``Fp8Attention`` (FP8 QK -> FP32 + bias/scale -> online exp2 -> BF16 PV)."""
    band, heads, n, _ = q_f8.shape
    n_kt = -(-n // SM90_KEY_TILE)
    kp = n_kt * SM90_KEY_TILE
    s = torch.matmul(q_f8.float(), k_f8.float().transpose(-1, -2)) + bias_div_scale.float()[None]
    keep = key_mask.to(torch.bool)
    s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
    if kp > n:
        s = torch.nn.functional.pad(s, (0, kp - n), value=float("-inf"))
        vf = torch.nn.functional.pad(v.float(), (0, 0, 0, kp - n))
    else:
        vf = v.float()

    scale_log2 = float(scale * LOG2E)
    m_run = torch.full((band, heads, n), float("-inf"), dtype=torch.float32, device=q_f8.device)
    acc_o = torch.zeros((band, heads, n, DIMS), dtype=torch.float32, device=q_f8.device)
    acc_l = torch.zeros((band, heads, n), dtype=torch.float32, device=q_f8.device)
    ftz = 2.0 ** -126
    for c0 in range(0, kp, key_chunk):
        sc = s[..., c0:c0 + key_chunk]
        old = m_run
        new = torch.maximum(old, sc.amax(dim=-1))
        grow = (new - old) * scale_log2 > 0.0
        alpha = torch.where(grow, torch.exp2(((old - new) * scale_log2).double()).float(), torch.ones_like(old))
        m_run = torch.where(grow, new, old)
        acc_o = acc_o * alpha[..., None]
        acc_l = acc_l * alpha
        neg = torch.where(m_run == float("-inf"), torch.zeros_like(m_run), -m_run * scale_log2)
        p = torch.exp2((sc * scale_log2 + neg[..., None]).double()).float()
        p = torch.where(p < ftz, torch.zeros_like(p), p)
        p_bf = p.to(torch.bfloat16).float()
        acc_o = acc_o + torch.matmul(p_bf, vf[:, :, c0:c0 + key_chunk])
        acc_l = acc_l + p_bf.sum(dim=-1)
    return (acc_o * (1.0 / acc_l)[..., None]).to(torch.bfloat16)


def attention_fp8_smem_bytes(
    *,
    key_chunk: int = 64,
    bias_dtype: str = "bf16",
    bias_per_step: bool = True,
) -> int:
    """Exact shared-memory byte budget of ``Fp8Attention.Storage`` on H100 (limit 232,448 B)."""
    return sm90_i8.attention_int8_smem_bytes(
        key_chunk=key_chunk, bias_dtype=bias_dtype, bias_per_step=bias_per_step,
    )


def band_attention_fp8(
    q_f8: torch.Tensor,
    k_f8: torch.Tensor,
    v: torch.Tensor,
    staged: torch.Tensor,
    bits: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    key_chunk: int = 64,
    bias_dtype: str = "bf16",
    fold: bool = True,
    q_in_registers: bool = False,
    in_flight: bool = True,
    bias_per_step: bool = True,
    exp2_mode: str = "mufu",
    reg_rowsum: bool = True,
    order: tuple[int, int] = SM90_ORDER,
    fence: bool = True,
    budget_ns: int = sm90.WAIT_BUDGET_NS,
    return_compiled: bool = False,
) -> dict:
    """Launch Hopper SM90 ``Fp8Attention`` on one band. Fails clearly without SM90 CUDA / CuTe DSL."""
    if not torch.cuda.is_available() or q_f8.device.type != "cuda":
        raise RuntimeError("Fp8Attention requires a CUDA device and CUDA tensors")
    if torch.cuda.get_device_capability(q_f8.device) != (9, 0):
        raise RuntimeError(f"Fp8Attention requires sm_90a, got {torch.cuda.get_device_capability(q_f8.device)}")
    band, heads, n, dims = q_f8.shape
    if dims != DIMS or q_f8.dtype != torch.float8_e4m3fn or k_f8.dtype != torch.float8_e4m3fn:
        raise NotImplementedError("Fp8Attention requires float8_e4m3fn Q/K of head size 32")
    if v.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise NotImplementedError("Fp8Attention requires BF16 V and output")
    if key_chunk not in FP8_KEY_CHUNKS or bias_dtype not in BIAS_DTYPES:
        raise ValueError(f"unsupported Fp8Attention config: key_chunk={key_chunk}, bias_dtype={bias_dtype}")
    if exp2_mode not in ("mufu", "hybrid", "fma"):
        raise ValueError(f"unsupported exp2_mode={exp2_mode!r}")
    if bias_per_step and bias_dtype != "bf16":
        raise ValueError("bias_per_step=True requires bias_dtype='bf16'")
    sm90.check_order(*order)

    import cuda.bindings.driver as cuda_driver
    import cutlass
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from src.kernels import _triattn_sm90_fp8_cute as cute_fp8

    n_rg, n_qt = sm90.tile_counts(n, band)
    tiles = heads * n_rg * n_qt
    waves = -(-tiles // SM90_BLOCKS)
    blocks = min(SM90_BLOCKS, tiles)
    dev = q_f8.device
    counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
    timeouts = torch.zeros((1,), dtype=torch.int32, device=dev)
    fails = torch.zeros((SM90_BLOCKS * sm90.REPLICA_WARPGROUPS, sm90.FAIL_FIELDS), dtype=torch.int64, device=dev)
    bias_view = (
        staged.view(-1, SM90_QUERY_TILE * SM90_KEY_TILE)
        if bias_per_step
        else staged.view(-1, sm90_i8.slot_elems(key_chunk))
    )

    def _wrap_fp8(t: torch.Tensor):
        # The pinned CuTe DLPack bridge accepts uint8 bytes tagged with Float8E4M3FN.
        view = from_dlpack(sm90.kernel_view(t.view(torch.uint8)), assumed_align=16)
        view.element_type = cutlass.Float8E4M3FN
        return view

    q_arg = _wrap_fp8(q_f8)
    k_arg = _wrap_fp8(k_f8)
    other_tensors = (
        sm90.kernel_view(v),
        sm90.kernel_view(out),
        bias_view,
        bits,
    )
    args = [q_arg, k_arg] + [from_dlpack(t, assumed_align=16) for t in other_tensors]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, fails)]
    fence_arg = 1 if fence else 0
    diag = sm90.replica_diag()
    scale_log2 = float(scale * LOG2E)
    args += [n, band, n_rg, n_qt, tiles, order[0], order[1], fence_arg, scale_log2, budget_ns, diag, blocks]
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    cfg_key = (
        ("fp8_attn", key_chunk, bias_dtype, fold, q_in_registers, in_flight, bias_per_step, exp2_mode, reg_rowsum)
        + tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in (sm90.kernel_view(q_f8), sm90.kernel_view(k_f8), *other_tensors))
    )
    compiled = _COMPILED_FP8.get(cfg_key)
    if compiled is None:
        kern = cute_fp8.Fp8Attention(
            key_chunk=key_chunk,
            bias_dtype=bias_dtype,
            fold=fold,
            q_in_registers=q_in_registers,
            in_flight=in_flight,
            bias_per_step=bias_per_step,
            exp2_mode=exp2_mode,
            reg_rowsum=reg_rowsum,
        )
        compiled = _COMPILED_FP8[cfg_key] = cute.compile(kern, *args, stream)
    compiled(*args, stream)
    status = (fails[:, 0] != 0).any().to(torch.int32).view(1)
    res = {
        "status": status,
        "fails": fails,
        "timeouts": timeouts,
        "counters": counters,
        "mask_path": "fold" if fold else "bits",
        "bias_slots": 2 if bias_per_step else (SM90_KEY_TILE // key_chunk),
    }
    if return_compiled:
        res["compiled"] = compiled
    return res
