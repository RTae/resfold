"""Hopper SM90 mixed-precision (INT8 QK + compact log2 bias + BF16 PV) triangle attention.

Host staging, fused Triton Q/K packing, PyTorch integer-dot reference, and CuTe DSL launcher.
Leaves ``src/kernels/triattn_sm90.py`` and ``sm90-fab1-n8-pv`` completely untouched.
"""

from __future__ import annotations

from functools import cache

import torch

from src.kernels import triattn_sm90 as sm90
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
INT8_KEY_CHUNKS = (32, 64)
BIAS_DTYPES = ("fp32", "bf16")
_COMPILED_INT8: dict = {}


def slot_shape(key_chunk: int = 32) -> tuple[int, int, int]:
    """Accumulator-order slot shape for one 128 x key_chunk bias slot: (8 or 16, 128, 4)."""
    if key_chunk not in INT8_KEY_CHUNKS:
        raise ValueError(f"key_chunk must be one of {INT8_KEY_CHUNKS}, got {key_chunk}")
    return (2 * (key_chunk // 8), 128, 4)


def slot_elems(key_chunk: int = 32) -> int:
    s = slot_shape(key_chunk)
    return s[0] * s[1] * s[2]


def _bias_torch_dtype(bias_dtype: str) -> torch.dtype:
    if bias_dtype == "fp32":
        return torch.float32
    if bias_dtype == "bf16":
        return torch.bfloat16
    raise ValueError(f"bias_dtype must be one of {BIAS_DTYPES}, got {bias_dtype!r}")


def _tile_view_chunk(staged: torch.Tensor, qt: int, key_chunk: int) -> torch.Tensor:
    """View query tile ``qt`` of staged bias [H, n_qt, n_kc, 2*nj, 128, 4] as [H, 2, 4, 2, 8, n_kc, nj, 4, 2]."""
    heads, _, n_kc = staged.shape[:3]
    nj = key_chunk // 8
    t9 = staged[:, qt].view(heads, n_kc, 2, nj, 4, 8, 4, 2, 2)  # h, kc, h2, j, w, lr, lc, i, kk
    return t9.permute(0, 2, 4, 7, 5, 1, 3, 6, 8)  # h, h2, w, i, lr, kc, j, lc, kk


@cache
def _get_triton_kernels():
    global tl
    import triton
    import triton.language as tl

    @triton.jit
    def _stage_bias_log2_kernel(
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
        LOG2E_C: tl.constexpr,
        MASKED_C: tl.constexpr,
    ):
        # Program (h * n_qt + qt, kc) writes one contiguous slot of 128 * KEY_CHUNK elements.
        pid_hq = tl.program_id(0)
        kc = tl.program_id(1)
        h = pid_hq // n_qt
        qt = pid_hq - h * n_qt
        slot = pid_hq * n_kc + kc
        n_j: tl.constexpr = KEY_CHUNK // 8
        slot_n: tl.constexpr = 128 * KEY_CHUNK
        # Process 512 elements per sub-block to keep register usage light and stores 100% coalesced.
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
            val = val.to(tl.float32) * LOG2E_C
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
    def _qk_stats_split_kernel(
        Q,
        K,
        SeqValid,
        PartQPeak,
        PartKMin,
        PartKMax,
        PartKSum,
        PartCnt,
        n,
        n_splits,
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
        DO_KMEAN: tl.constexpr,
        SPLIT_N: tl.constexpr,
    ):
        # 2D parallel stats pass: (band * heads, n_splits), saturating all SMs across N.
        pid = tl.program_id(0)
        sp = tl.program_id(1)
        b = pid // heads
        h = pid - b * heads
        q_base = Q + b * stride_qb + h * stride_qh
        k_base = K + b * stride_kb + h * stride_kh
        d = tl.arange(0, 32)
        t_start = sp * SPLIT_N
        t_end = tl.minimum(t_start + SPLIT_N, n)

        q_peak = tl.zeros((32,), dtype=tl.float32)
        k_sum = tl.zeros((32,), dtype=tl.float32)
        k_min = tl.full((32,), float("inf"), dtype=tl.float32)
        k_max = tl.full((32,), float("-inf"), dtype=tl.float32)
        valid_cnt = tl.zeros((), dtype=tl.float32)

        SUB: tl.constexpr = 64
        tl_idx = tl.arange(0, SUB)
        for off in tl.static_range(0, SPLIT_N, SUB):
            t = t_start + off + tl_idx
            in_n = t < t_end
            if HAS_SEQ_VALID:
                v = (tl.load(SeqValid + t, mask=in_n, other=0) != 0) & in_n
            else:
                v = in_n
            valid_cnt += tl.sum(v.to(tl.float32), axis=0)
            qv = tl.load(q_base + t[:, None] * stride_qn + d[None, :] * stride_qd, mask=v[:, None], other=0.0).to(
                tl.float32
            )
            kv = tl.load(k_base + t[:, None] * stride_kn + d[None, :] * stride_kd, mask=v[:, None], other=0.0).to(
                tl.float32
            )
            q_peak = tl.maximum(q_peak, tl.max(tl.abs(qv), axis=0))
            if DO_KMEAN:
                k_sum += tl.sum(tl.where(v[:, None], kv, 0.0), axis=0)
                k_min = tl.minimum(k_min, tl.min(tl.where(v[:, None], kv, float("inf")), axis=0))
                k_max = tl.maximum(k_max, tl.max(tl.where(v[:, None], kv, float("-inf")), axis=0))
            else:
                k_max = tl.maximum(k_max, tl.max(tl.abs(kv), axis=0))

        out_off = (pid * n_splits + sp) * 32 + d
        tl.store(PartQPeak + out_off, q_peak)
        tl.store(PartKMax + out_off, k_max)
        if DO_KMEAN:
            tl.store(PartKMin + out_off, k_min)
            tl.store(PartKSum + out_off, k_sum)
            tl.store(PartCnt + pid * n_splits + sp, valid_cnt)

    @triton.jit
    def _qk_reduce_stats_kernel(
        PartQPeak,
        PartKMin,
        PartKMax,
        PartKSum,
        PartCnt,
        KMeanOut,
        QMultOut,
        KMultOut,
        n_splits,
        DO_BALANCE: tl.constexpr,
        DO_KMEAN: tl.constexpr,
    ):
        pid = tl.program_id(0)
        d = tl.arange(0, 32)
        q_peak = tl.zeros((32,), dtype=tl.float32)
        k_sum = tl.zeros((32,), dtype=tl.float32)
        k_min = tl.full((32,), float("inf"), dtype=tl.float32)
        k_max = tl.full((32,), float("-inf"), dtype=tl.float32)
        valid_cnt = tl.zeros((), dtype=tl.float32)
        for sp in range(0, n_splits):
            off = (pid * n_splits + sp) * 32 + d
            q_peak = tl.maximum(q_peak, tl.load(PartQPeak + off))
            k_max = tl.maximum(k_max, tl.load(PartKMax + off))
            if DO_KMEAN:
                k_min = tl.minimum(k_min, tl.load(PartKMin + off))
                k_sum += tl.load(PartKSum + off)
                valid_cnt += tl.load(PartCnt + pid * n_splits + sp)

        k_mean = tl.zeros((32,), dtype=tl.float32)
        if DO_KMEAN:
            k_mean = tl.where(valid_cnt > 0.0, k_sum / tl.maximum(valid_cnt, 1.0), 0.0)
            k_peak = tl.where(valid_cnt > 0.0, tl.maximum(k_max - k_mean, k_mean - k_min), 0.0)
        else:
            k_peak = tl.where(k_max > 0.0, k_max, 0.0)

        q_mult = tl.full((32,), 1.0, dtype=tl.float32)
        k_mult = tl.full((32,), 1.0, dtype=tl.float32)
        if DO_BALANCE:
            exps = tl.full((32,), -4, dtype=tl.int32)
            for e in tl.static_range(-4, 4):
                bound = q_peak * (2.0 ** (2 * e + 1))
                higher = (k_peak > bound) | ((k_peak == bound) & ((e & 1) != 0))
                exps += higher.to(tl.int32)
            exps = tl.where((q_peak == 0.0) | (k_peak == 0.0), 0, exps)
            q_mult = tl.exp2(exps.to(tl.float32))
            k_mult = tl.exp2((-exps).to(tl.float32))

        tl.store(KMeanOut + pid * 32 + d, k_mean)
        tl.store(QMultOut + pid * 32 + d, q_mult)
        tl.store(KMultOut + pid * 32 + d, k_mult)

    @triton.jit
    def _qk_quant_2d_kernel(
        Q,
        K,
        SeqValid,
        KMean,
        QMult,
        KMult,
        QOut,
        KOut,
        QScaleLog2,
        KScale,
        n,
        n_q_pad,
        n_k_pad,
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
        Q_GROUP: tl.constexpr,
        K_GROUP: tl.constexpr,
        DO_BALANCE: tl.constexpr,
        DO_KMEAN: tl.constexpr,
        SCALE_LOG2_C: tl.constexpr,
    ):
        # 2D parallel quantize pass: (band * heads, cdiv(n, 64)), zero serial loops over N!
        pid = tl.program_id(0)
        tile = tl.program_id(1)
        b = pid // heads
        h = pid - b * heads
        q_base = Q + b * stride_qb + h * stride_qh
        k_base = K + b * stride_kb + h * stride_kh
        qo_base = QOut + pid * n * 32
        ko_base = KOut + pid * n * 32
        qs_base = QScaleLog2 + pid * n_q_pad
        ks_base = KScale + pid * n_k_pad
        d = tl.arange(0, 32)

        q_mult = tl.load(QMult + pid * 32 + d) if DO_BALANCE else tl.full((32,), 1.0, dtype=tl.float32)
        k_mult = tl.load(KMult + pid * 32 + d) if DO_BALANCE else tl.full((32,), 1.0, dtype=tl.float32)
        k_mean = tl.load(KMean + pid * 32 + d) if DO_KMEAN else tl.zeros((32,), dtype=tl.float32)

        # Quantize 64 query tokens (Q_GROUP = 1 or 64)
        t64 = tile * 64 + tl.arange(0, 64)
        in_64 = t64 < n
        if HAS_SEQ_VALID:
            v64 = (tl.load(SeqValid + t64, mask=in_64, other=0) != 0) & in_64
        else:
            v64 = in_64
        qv = tl.load(q_base + t64[:, None] * stride_qn + d[None, :] * stride_qd, mask=v64[:, None], other=0.0).to(
            tl.float32
        )
        if DO_BALANCE:
            qv = qv * q_mult[None, :]
        qv = tl.where(v64[:, None], qv, 0.0)
        if Q_GROUP == 1:
            peak = tl.max(tl.abs(qv), axis=1)
            scale = tl.where(peak == 0.0, 1.0, tl.maximum(peak / 127.0, 1e-30))
            rounded = tl.inline_asm_elementwise(
                "cvt.rni.s32.f32 $0, $1;", "=r,f", [qv / scale[:, None]],
                dtype=tl.int32, is_pure=True, pack=1,
            )
            codes = tl.where(v64[:, None], tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8), 0)
            tl.store(qo_base + t64[:, None] * 32 + d[None, :], codes, mask=in_64[:, None])
            tl.store(qs_base + t64, scale * SCALE_LOG2_C, mask=in_64)
        else:
            peak = tl.max(tl.abs(qv))
            scale = tl.where(peak == 0.0, 1.0, tl.maximum(peak / 127.0, 1e-30))
            rounded = tl.inline_asm_elementwise(
                "cvt.rni.s32.f32 $0, $1;", "=r,f", [qv / scale],
                dtype=tl.int32, is_pure=True, pack=1,
            )
            codes = tl.where(v64[:, None], tl.minimum(tl.maximum(rounded, -127), 127).to(tl.int8), 0)
            tl.store(qo_base + t64[:, None] * 32 + d[None, :], codes, mask=in_64[:, None])
            tl.store(qs_base + tile, scale * SCALE_LOG2_C)

        # Quantize 64 key tokens (K_GROUP = 64 or two 32-key sub-chunks)
        if K_GROUP == 64:
            kv = tl.load(k_base + t64[:, None] * stride_kn + d[None, :] * stride_kd, mask=v64[:, None], other=0.0).to(
                tl.float32
            )
            if DO_KMEAN:
                kv = kv - k_mean[None, :]
            if DO_BALANCE:
                kv = kv * k_mult[None, :]
            kv = tl.where(v64[:, None], kv, 0.0)
            kpeak = tl.max(tl.abs(kv))
            kscale = tl.where(kpeak == 0.0, 1.0, tl.maximum(kpeak / 127.0, 1e-30))
            kround = tl.inline_asm_elementwise(
                "cvt.rni.s32.f32 $0, $1;", "=r,f", [kv / kscale],
                dtype=tl.int32, is_pure=True, pack=1,
            )
            kcodes = tl.where(v64[:, None], tl.minimum(tl.maximum(kround, -127), 127).to(tl.int8), 0)
            tl.store(ko_base + t64[:, None] * 32 + d[None, :], kcodes, mask=in_64[:, None])
            tl.store(ks_base + tile, kscale)
        else:
            t32_idx = tl.arange(0, 32)
            for sub in tl.static_range(2):
                g_idx = tile * 2 + sub
                t32 = g_idx * 32 + t32_idx
                in_32 = t32 < n
                if HAS_SEQ_VALID:
                    v32 = (tl.load(SeqValid + t32, mask=in_32, other=0) != 0) & in_32
                else:
                    v32 = in_32
                kv = tl.load(
                    k_base + t32[:, None] * stride_kn + d[None, :] * stride_kd, mask=v32[:, None], other=0.0
                ).to(tl.float32)
                if DO_KMEAN:
                    kv = kv - k_mean[None, :]
                if DO_BALANCE:
                    kv = kv * k_mult[None, :]
                kv = tl.where(v32[:, None], kv, 0.0)
                kpeak = tl.max(tl.abs(kv))
                kscale = tl.where(kpeak == 0.0, 1.0, tl.maximum(kpeak / 127.0, 1e-30))
                kround = tl.inline_asm_elementwise(
                    "cvt.rni.s32.f32 $0, $1;", "=r,f", [kv / kscale],
                    dtype=tl.int32, is_pure=True, pack=1,
                )
                kcodes = tl.where(v32[:, None], tl.minimum(tl.maximum(kround, -127), 127).to(tl.int8), 0)
                tl.store(ko_base + t32[:, None] * 32 + d[None, :], kcodes, mask=in_32[:, None])
                if g_idx < n_k_pad:
                    tl.store(ks_base + g_idx, kscale)

    return _stage_bias_log2_kernel, _qk_stats_split_kernel, _qk_reduce_stats_kernel, _qk_quant_2d_kernel


@torch.no_grad()
def stage_bias_log2(
    bias: torch.Tensor,
    key_valid: torch.Tensor | None = None,
    *,
    bias_dtype: str = "fp32",
    key_chunk: int = 32,
    backend: str = "auto",
) -> torch.Tensor:
    """Stage ``bias [H, N, N]`` multiplied by ``LOG2E`` into ``[H, n_qt, n_kc, 2*(key_chunk//8), 128, 4]``.

    Supports ``bias_dtype`` in ``("fp32", "bf16")`` and ``key_chunk`` in ``(32, 64)``.
    Masked keys (``~key_valid``) take ``MASKED``, keys past ``N`` take ``-inf``, and queries past ``N`` take ``0``.
    """
    if bias.dim() != 3 or bias.shape[1] != bias.shape[2]:
        raise ValueError(f"bias must be [H, N, N], got {tuple(bias.shape)}")
    out_dtype = _bias_torch_dtype(bias_dtype)
    if key_chunk not in INT8_KEY_CHUNKS:
        raise ValueError(f"key_chunk must be one of {INT8_KEY_CHUNKS}, got {key_chunk}")
    heads, n, _ = bias.shape
    if key_valid is not None and (key_valid.dtype != torch.bool or tuple(key_valid.shape) != (n,)):
        raise ValueError(f"key_valid must be bool [{n}], got {key_valid.dtype} {tuple(key_valid.shape)}")
    n_qt, n_kt = -(-n // SM90_QUERY_TILE), -(-n // SM90_KEY_TILE)
    n_kc = n_kt * (SM90_KEY_TILE // key_chunk)
    s_shape = slot_shape(key_chunk)

    use_triton = (backend == "triton") or (backend == "auto" and bias.is_cuda)
    if use_triton:
        if not bias.is_cuda:
            raise RuntimeError("Triton stage_bias_log2 requires CUDA tensors")
        kernel, _, _, _ = _get_triton_kernels()
        staged = torch.empty((heads, n_qt, n_kc, *s_shape), dtype=out_dtype, device=bias.device)
        kv_u8 = key_valid.to(torch.uint8).contiguous() if key_valid is not None else torch.empty(1, dtype=torch.uint8, device=bias.device)
        kernel[(heads * n_qt, n_kc)](
            bias,
            kv_u8,
            staged,
            n,
            n_qt,
            n_kc,
            bias.stride(0),
            bias.stride(1),
            bias.stride(2),
            HAS_KEY_VALID=key_valid is not None,
            KEY_CHUNK=key_chunk,
            OUT_BF16=(bias_dtype == "bf16"),
            LOG2E_C=LOG2E,
            MASKED_C=MASKED,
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
        tile[:, :rows, :n].copy_(bias[:, q0:q0 + rows]).mul_(LOG2E)
        if key_valid is not None:
            tile[:, :rows, :n].masked_fill_(~key_valid, MASKED)
        tile[:, :rows, n:] = float("-inf")
        tile[:, rows:] = 0.0
        _tile_view_chunk(staged, qt, key_chunk).copy_(tile.to(out_dtype).view(heads, 2, 4, 2, 8, n_kc, nj, 4, 2))
    return staged


def unstage_bias_log2(staged: torch.Tensor, n: int, *, key_chunk: int = 32) -> torch.Tensor:
    """Inverse of ``stage_bias_log2``: returns ``[H, N, N]`` in ``staged.dtype``."""
    heads, n_qt, n_kc = staged.shape[:3]
    nj = key_chunk // 8
    out = torch.empty((heads, n_qt * SM90_QUERY_TILE, n_kc * key_chunk), dtype=staged.dtype, device=staged.device)
    for qt in range(n_qt):
        q0 = qt * SM90_QUERY_TILE
        out[:, q0:q0 + SM90_QUERY_TILE].view(heads, 2, 4, 2, 8, n_kc, nj, 4, 2).copy_(
            _tile_view_chunk(staged, qt, key_chunk)
        )
    return out[:, :n, :n].contiguous()


def stage_call_int8(
    bias: torch.Tensor,
    key_mask: torch.Tensor | None,
    *,
    bias_dtype: str = "fp32",
    key_chunk: int = 32,
    fold_mask: bool = True,
    backend: str = "auto",
) -> dict:
    """Stage one triangle-attention call for the Hopper INT8 kernel."""
    fold = sm90.rank_one(key_mask) if (fold_mask and key_mask is not None) else None
    staged = stage_bias_log2(
        bias,
        None if fold is None else fold[1],
        bias_dtype=bias_dtype,
        key_chunk=key_chunk,
        backend=backend,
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
def pack_qk_int8(
    q: torch.Tensor,
    k: torch.Tensor,
    seq_valid: torch.Tensor | None = None,
    *,
    scale: float,
    q_group: int = 1,
    k_group: int = 32,
    balance: bool = True,
    k_mean: bool = True,
    backend: str = "auto",
) -> dict[str, torch.Tensor]:
    """Pack BF16 ``q, k [band, H, N, 32]`` into signed INT8 codes plus ``q_scales_log2`` and ``k_scales``.

    ``q_group`` is ``1`` (per-query) or ``64`` (per-half-tile); ``k_group`` is ``32`` or ``64``
    (matching the Hopper key chunk so K scale is 1 uniform scalar per chunk).
    """
    if q.ndim != 4 or k.shape != q.shape or q.shape[-1] != DIMS:
        raise ValueError(f"expected matching [band, H, N, 32] tensors, got {tuple(q.shape)} and {tuple(k.shape)}")
    if q_group not in (1, 64) or k_group not in (32, 64):
        raise ValueError(f"unsupported q_group={q_group}, k_group={k_group}")
    band, heads, n, _ = q.shape
    if seq_valid is not None and (seq_valid.dtype != torch.bool or tuple(seq_valid.shape) != (n,)):
        raise ValueError(f"seq_valid must be bool [{n}], got {seq_valid.dtype} {tuple(seq_valid.shape)}")
    n_q_groups = n if q_group == 1 else -(-n // q_group)
    n_k_groups = -(-n // k_group)
    # Pad Q/K group buffers to whole Hopper query/key tiles so consumer loads stay in-bounds cleanly.
    n_q_pad = max(n_q_groups, -(-n // SM90_QUERY_TILE) * (SM90_QUERY_TILE // q_group))
    n_k_pad = max(n_k_groups, -(-n // SM90_KEY_TILE) * (SM90_KEY_TILE // k_group))
    scale_log2 = float(scale * LOG2E)

    use_triton = (backend == "triton") or (backend == "auto" and q.is_cuda)
    if use_triton:
        if not (q.is_cuda and k.is_cuda):
            raise RuntimeError("Triton pack_qk_int8 requires CUDA tensors")
        _, stats_kernel, reduce_kernel, quant_kernel = _get_triton_kernels()
        dev = q.device
        bh = band * heads
        q_i8 = torch.empty((band, heads, n, DIMS), dtype=torch.int8, device=dev)
        k_i8 = torch.empty((band, heads, n, DIMS), dtype=torch.int8, device=dev)
        q_scales_log2 = torch.ones((band, heads, n_q_pad), dtype=torch.float32, device=dev)
        k_scales = torch.ones((band, heads, n_k_pad), dtype=torch.float32, device=dev)
        sv_u8 = (seq_valid.to(torch.uint8).contiguous() if seq_valid is not None
                 else torch.empty(1, dtype=torch.uint8, device=dev))
        if balance or k_mean:
            split_n = 256
            n_splits = -(-n // split_n)
            part_qpeak = torch.empty((bh, n_splits, DIMS), dtype=torch.float32, device=dev)
            part_kmax = torch.empty((bh, n_splits, DIMS), dtype=torch.float32, device=dev)
            part_kmin = torch.empty((bh, n_splits, DIMS), dtype=torch.float32, device=dev) if k_mean else part_kmax
            part_ksum = torch.empty((bh, n_splits, DIMS), dtype=torch.float32, device=dev) if k_mean else part_kmax
            part_cnt = torch.empty((bh, n_splits), dtype=torch.float32, device=dev) if k_mean else part_kmax
            stats_kernel[(bh, n_splits)](
                q, k, sv_u8, part_qpeak, part_kmin, part_kmax, part_ksum, part_cnt,
                n, n_splits, heads,
                q.stride(0), q.stride(1), q.stride(2), q.stride(3),
                k.stride(0), k.stride(1), k.stride(2), k.stride(3),
                HAS_SEQ_VALID=seq_valid is not None, DO_KMEAN=k_mean, SPLIT_N=split_n, num_warps=4,
            )
            k_mean_buf = torch.empty((bh, DIMS), dtype=torch.float32, device=dev)
            q_mult_buf = torch.empty((bh, DIMS), dtype=torch.float32, device=dev)
            k_mult_buf = torch.empty((bh, DIMS), dtype=torch.float32, device=dev)
            reduce_kernel[(bh,)](
                part_qpeak, part_kmin, part_kmax, part_ksum, part_cnt,
                k_mean_buf, q_mult_buf, k_mult_buf, n_splits,
                DO_BALANCE=balance, DO_KMEAN=k_mean, num_warps=2,
            )
        else:
            k_mean_buf = q_mult_buf = k_mult_buf = torch.empty(1, dtype=torch.float32, device=dev)

        n_tiles64 = -(-n // 64)
        quant_kernel[(bh, n_tiles64)](
            q, k, sv_u8, k_mean_buf, q_mult_buf, k_mult_buf,
            q_i8, k_i8, q_scales_log2, k_scales,
            n, n_q_pad, n_k_pad, heads,
            q.stride(0), q.stride(1), q.stride(2), q.stride(3),
            k.stride(0), k.stride(1), k.stride(2), k.stride(3),
            HAS_SEQ_VALID=seq_valid is not None, Q_GROUP=q_group, K_GROUP=k_group,
            DO_BALANCE=balance, DO_KMEAN=k_mean, SCALE_LOG2_C=scale_log2, num_warps=4,
        )
        return {"q_i8": q_i8, "k_i8": k_i8, "q_scales_log2": q_scales_log2, "k_scales": k_scales}

    if backend not in ("auto", "torch"):
        raise ValueError(f"unsupported backend {backend!r}")
    qf = q.float()
    kf = k.float()
    if seq_valid is not None:
        mask = seq_valid[None, None, :, None]
        qf = torch.where(mask, qf, 0.0)
        kf = torch.where(mask, kf, 0.0)
        valid_cnt = int(seq_valid.sum().item())
    else:
        mask = None
        valid_cnt = n

    if k_mean and valid_cnt > 0:
        km = kf.sum(dim=2, keepdim=True) / float(valid_cnt)
        kf = torch.where(mask, kf - km, 0.0) if mask is not None else (kf - km)

    if balance:
        q_peak = qf.abs().amax(dim=2, keepdim=True)
        k_peak = kf.abs().amax(dim=2, keepdim=True)
        exps = torch.full_like(q_peak, -4, dtype=torch.int32)
        for e in range(-4, 4):
            bound = q_peak * (2.0 ** (2 * e + 1))
            higher = (k_peak > bound) | ((k_peak == bound) & (e % 2 != 0))
            exps = exps + higher.to(torch.int32)
        exps = torch.where((q_peak == 0.0) | (k_peak == 0.0), torch.zeros_like(exps), exps)
        qf = qf * torch.pow(2.0, exps.float())
        kf = kf * torch.pow(2.0, (-exps).float())

    def _quant(x: torch.Tensor, group: int, n_pad: int, mult: float) -> tuple[torch.Tensor, torch.Tensor]:
        pad = (-n) % group
        xp = torch.nn.functional.pad(x, (0, 0, 0, pad)) if pad else x
        gview = xp.view(band, heads, -1, group * DIMS)
        peak = gview.abs().amax(dim=-1)
        sc = torch.where(peak == 0.0, torch.ones_like(peak), (peak / 127.0).clamp_min(1e-30))
        codes = torch.round(gview / sc[..., None]).clamp(-127.0, 127.0).to(torch.int8).view(band, heads, -1, DIMS)[:, :, :n]
        if mask is not None:
            codes = torch.where(mask, codes, torch.zeros_like(codes))
        out_sc = torch.ones((band, heads, n_pad), dtype=torch.float32, device=x.device)
        out_sc[:, :, :sc.shape[2]] = sc * mult
        return codes.contiguous(), out_sc

    q_i8, q_scales_log2 = _quant(qf, q_group, n_q_pad, scale_log2)
    k_i8, k_scales = _quant(kf, k_group, n_k_pad, 1.0)
    return {"q_i8": q_i8, "k_i8": k_i8, "q_scales_log2": q_scales_log2, "k_scales": k_scales}


@torch.no_grad()
def reference_int8_attention(
    q_i8: torch.Tensor,
    k_i8: torch.Tensor,
    v: torch.Tensor,
    q_scales_log2: torch.Tensor,
    k_scales: torch.Tensor,
    bias_log2: torch.Tensor,
    key_mask: torch.Tensor,
    *,
    q_group: int = 1,
    k_group: int = 32,
    key_chunk: int = 32,
) -> torch.Tensor:
    """Exact PyTorch reference of the Hopper INT8 kernel's log2-domain arithmetic.

    Computes exact INT32 QK^T -> FP32 * (q_scale_log2 * k_scale) + bias_log2, then chunked
    online log2 softmax (exact rescale threshold 0, BF16 P and BF16 output).
    """
    band, heads, n, _ = q_i8.shape
    n_kt = -(-n // SM90_KEY_TILE)
    kp = n_kt * SM90_KEY_TILE
    # Max |dot| = 32 * 127 * 127 = 516,128 << 2^53 (and << 2^24), so FP64 matmul is bit-exact on CPU and CUDA.
    dot = torch.matmul(q_i8.double(), k_i8.double().transpose(-1, -2)).float()
    qs = q_scales_log2.repeat_interleave(q_group, dim=-1)[:, :, :n, None]
    ks = k_scales.repeat_interleave(k_group, dim=-1)[:, :, None, :n]
    s = dot * (qs * ks) + bias_log2.float()[None]
    keep = key_mask.to(torch.bool)
    s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
    if kp > n:
        s = torch.nn.functional.pad(s, (0, kp - n), value=float("-inf"))
        vf = torch.nn.functional.pad(v.float(), (0, 0, 0, kp - n))
    else:
        vf = v.float()

    m_run = torch.full((band, heads, n), float("-inf"), dtype=torch.float32, device=q_i8.device)
    acc_o = torch.zeros((band, heads, n, DIMS), dtype=torch.float32, device=q_i8.device)
    acc_l = torch.zeros((band, heads, n), dtype=torch.float32, device=q_i8.device)
    ftz = 2.0 ** -126
    for c0 in range(0, kp, key_chunk):
        sc = s[..., c0:c0 + key_chunk]
        old = m_run
        new = torch.maximum(old, sc.amax(dim=-1))
        grow = (new - old) > 0.0
        alpha = torch.where(grow, torch.exp2((old - new).double()).float(), torch.ones_like(old))
        m_run = torch.where(grow, new, old)
        acc_o = acc_o * alpha[..., None]
        acc_l = acc_l * alpha
        neg = torch.where(m_run == float("-inf"), torch.zeros_like(m_run), -m_run)
        p = torch.exp2((sc + neg[..., None]).double()).float()
        p = torch.where(p < ftz, torch.zeros_like(p), p).to(torch.bfloat16).float()
        acc_o = acc_o + torch.matmul(p, vf[:, :, c0:c0 + key_chunk])
        acc_l = acc_l + p.sum(dim=-1)
    return (acc_o * (1.0 / acc_l)[..., None]).to(torch.bfloat16)


def attention_int8_smem_bytes(
    *,
    key_chunk: int = 32,
    bias_dtype: str = "fp32",
    bias_slots: int | None = None,
    bias_per_step: bool = False,
) -> int:
    """Exact shared-memory byte budget of ``Int8Attention.Storage`` on H100 (limit 232,448 B)."""
    if key_chunk not in INT8_KEY_CHUNKS:
        raise ValueError(f"unsupported key_chunk {key_chunk}")
    b_bytes = 4 if bias_dtype == "fp32" else (2 if bias_dtype == "bf16" else 0)
    if b_bytes == 0:
        raise ValueError(f"unsupported bias_dtype {bias_dtype!r}")
    if bias_per_step and bias_dtype != "bf16":
        raise ValueError("bias_per_step=True requires bias_dtype='bf16' to fit H100 SMEM")
    chunks = SM90_KEY_TILE // key_chunk
    slots = 2 if bias_per_step else (chunks if bias_slots is None else bias_slots)
    elems_per_slot = SM90_QUERY_TILE * SM90_KEY_TILE if bias_per_step else slot_elems(key_chunk)

    def align(x: int, a: int) -> int:
        return -(-x // a) * a

    q_stage = SM90_QUERY_TILE * DIMS * 1 * 2 * SM90_ROW_GROUP  # 24 KiB (Int8)
    k_stage = SM90_KEY_TILE * DIMS * 1 * 2 * SM90_ROW_GROUP  # 24 KiB (Int8)
    v_stage = SM90_KEY_TILE * DIMS * 2 * 2 * SM90_ROW_GROUP  # 48 KiB (BF16)
    ones = 8 * 32 * 2  # 512 B (n8 BF16 ones; reused for both 32-key halves when key_chunk=64)
    bars = 8 + 2 * slots  # Q(4) + KV(4) + B(2*slots)
    off = 8 * bars + 8 * sm90.REPLICA_WARPGROUPS * sm90.FAIL_FIELDS + 8
    for size in (q_stage, k_stage, v_stage, ones):
        off = align(off, 1024) + size
    off = align(off, 128) + b_bytes * elems_per_slot * slots
    return align(off, 1024)


def band_attention_int8(
    q_i8: torch.Tensor,
    k_i8: torch.Tensor,
    v: torch.Tensor,
    q_scales_log2: torch.Tensor,
    k_scales: torch.Tensor,
    staged: torch.Tensor,
    bits: torch.Tensor,
    out: torch.Tensor,
    *,
    q_group: int = 1,
    key_chunk: int = 32,
    bias_dtype: str = "fp32",
    fold: bool = True,
    q_in_registers: bool = True,
    in_flight: bool = True,
    overlap_bias: bool = True,
    bias_per_step: bool = False,
    exp2_mode: str = "mufu",
    reg_rowsum: bool = False,
    order: tuple[int, int] = SM90_ORDER,
    fence: bool = True,
    budget_ns: int = sm90.WAIT_BUDGET_NS,
    return_compiled: bool = False,
) -> dict:
    """Launch Hopper SM90 ``Int8Attention`` on one band. Fails clearly without SM90 CUDA / CuTe DSL."""
    if not torch.cuda.is_available() or q_i8.device.type != "cuda":
        raise RuntimeError("Int8Attention requires a CUDA device and CUDA tensors")
    if torch.cuda.get_device_capability(q_i8.device) != (9, 0):
        raise RuntimeError(f"Int8Attention requires sm_90a, got {torch.cuda.get_device_capability(q_i8.device)}")
    band, heads, n, dims = q_i8.shape
    if dims != DIMS or q_i8.dtype != torch.int8 or k_i8.dtype != torch.int8:
        raise NotImplementedError("Int8Attention requires int8 Q/K of head size 32")
    if v.dtype != torch.bfloat16 or out.dtype != torch.bfloat16:
        raise NotImplementedError("Int8Attention requires BF16 V and output")
    if key_chunk not in INT8_KEY_CHUNKS or bias_dtype not in BIAS_DTYPES or q_group not in (1, 64):
        raise ValueError(f"unsupported Int8Attention config: key_chunk={key_chunk}, bias_dtype={bias_dtype}, q_group={q_group}")
    if exp2_mode not in ("mufu", "hybrid", "fma"):
        raise ValueError(f"unsupported exp2_mode={exp2_mode!r}")
    if bias_per_step and bias_dtype != "bf16":
        raise ValueError("bias_per_step=True requires bias_dtype='bf16'")
    sm90.check_order(*order)

    import cuda.bindings.driver as cuda_driver
    import cutlass.cute as cute
    from cutlass.cute.runtime import from_dlpack

    from src.kernels import _triattn_sm90_int8_cute as cute_int8

    n_rg, n_qt = sm90.tile_counts(n, band)
    tiles = heads * n_rg * n_qt
    waves = -(-tiles // SM90_BLOCKS)
    blocks = min(SM90_BLOCKS, tiles)
    dev = q_i8.device
    counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
    timeouts = torch.zeros((1,), dtype=torch.int32, device=dev)
    fails = torch.zeros((SM90_BLOCKS * sm90.REPLICA_WARPGROUPS, sm90.FAIL_FIELDS), dtype=torch.int64, device=dev)
    # Permute [band, H, G] -> [G, band, H] for clean indexing by (group, row, head)
    qs_v = q_scales_log2.permute(2, 0, 1)
    ks_v = k_scales.permute(2, 0, 1)
    bias_view = (
        staged.view(-1, SM90_QUERY_TILE * SM90_KEY_TILE)
        if bias_per_step
        else staged.view(-1, slot_elems(key_chunk))
    )
    tensors = (
        sm90.kernel_view(q_i8),
        sm90.kernel_view(k_i8),
        sm90.kernel_view(v),
        sm90.kernel_view(out),
        qs_v,
        ks_v,
        bias_view,
        bits,
    )
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, fails)]
    fence_arg = 1 if fence else 0
    diag = sm90.replica_diag()
    args += [n, band, n_rg, n_qt, tiles, order[0], order[1], fence_arg, budget_ns, diag, blocks]
    stream = cuda_driver.CUstream(torch.cuda.current_stream(dev).cuda_stream)
    cfg_key = (
        ("int8_attn", q_group, key_chunk, bias_dtype, fold, q_in_registers, in_flight, overlap_bias,
         bias_per_step, exp2_mode, reg_rowsum)
        + tuple((tuple(t.shape), tuple(t.stride()), t.dtype) for t in tensors)
    )
    compiled = _COMPILED_INT8.get(cfg_key)
    if compiled is None:
        kern = cute_int8.Int8Attention(
            q_group=q_group,
            key_chunk=key_chunk,
            bias_dtype=bias_dtype,
            fold=fold,
            q_in_registers=q_in_registers,
            in_flight=in_flight,
            overlap_bias=overlap_bias,
            bias_per_step=bias_per_step,
            exp2_mode=exp2_mode,
            reg_rowsum=reg_rowsum,
        )
        compiled = _COMPILED_INT8[cfg_key] = cute.compile(kern, *args, stream)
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
