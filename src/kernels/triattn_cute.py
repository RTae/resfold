"""Hopper SM90 CUTLASS CuTe FP16-accumulator triangle attention host staging, reference, and launcher.

Retains Note 17's finalized Hopper SM90 champion (``CHAMPION_PRESET``) from the SM90 kernel
campaign alongside the exact Triton bias-staging kernel, PyTorch FP16-accumulator oracle,
SMEM budget validator, and lazy CuTe DSL compiler/launcher.
"""

from __future__ import annotations

from functools import cache

import torch

from src.kernels._cute_common import check_same_device, cute_launcher
from src.kernels.constants import (
    SM90_BLOCKS,
    SM90_KEY_TILE,
    SM90_ORDER,
    SM90_QUERY_TILE,
    SM90_ROW_GROUP,
)

__all__ = [
    "BIAS_SLOTS",
    "CHAMPION_CONFIG",
    "CHAMPION_PRESET",
    "DIAG_DRAIN",
    "DIAG_LANE0_WAITS",
    "DIAG_WARP_FENCE",
    "DIMS",
    "FAIL_FIELDS",
    "FENCE_DEADLINE_TRIAL_NS",
    "FENCE_LOOPS",
    "FENCE_TIMELINE",
    "LOG2E",
    "MASKED",
    "PRODUCER_WAITS",
    "SM90_BLOCK_SMEM",
    "SM90_CUTE_PRESETS",
    "WAIT_BUDGET_NS",
    "attention_fp16_smem_bytes",
    "band_attention_champion",
    "band_attention_fp16",
    "check_order",
    "fail_field",
    "kernel_view",
    "rank_one",
    "reference_fp16_attention",
    "replica_diag",
    "row_flags",
    "stage_bias_fp16",
    "stage_call_fp16",
    "unstage_bias_fp16",
]

# Triton resolves language symbols from the JIT function's module globals.
tl = None

DIMS = 32
LOG2E = 1.4426950408889634  # log2(e): softmax runs in base 2 with scale * LOG2E
MASKED = -float(2**30)
SM90_BLOCK_SMEM = 232_448  # 227 KiB dynamic shared memory limit per SM90 CTA
WAIT_BUDGET_NS = 10_000_000  # 10 ms %globaltimer mbarrier wait budget

BIAS_SLOTS = 4
FAIL_FIELDS = 6
FENCE_DEADLINE_TRIAL_NS = 35_000
FENCE_TIMELINE = ("signal_ns", "wait_start_ns", "wait_code")

DIAG_LANE0_WAITS, DIAG_WARP_FENCE, DIAG_DRAIN = 1, 2, 4
PRODUCER_WAITS = ("lane0", "warp")
FENCE_LOOPS = ("lane0", "warp")

# Note 17 finalized Hopper SM90 FP16-accumulator champion (9.16-9.19 base-clock SM cyc on H100 PCIe).
CHAMPION_PRESET = "fp16acc-sq4-k64-q2kv4b2-rsq-hyb3-nd0-fd-ol-p1-lo-ebr-psi-htw2-smu3-lbt-vepi"
CHAMPION_CONFIG: dict[str, object] = {
    "key_chunk": 64,
    "quad_pairs": 3,
    "row_group": 2,
    "q_stages": 2,
    "kv_stages": 4,
    "b_stages": 2,
    "q_in_registers": True,
    "no_dep0": True,
    "split_q": True,
    "fast_desc": True,
    "pre_vmax": True,
    "opt_loop": True,
    "preload_c1_bias": True,
    "lo32_loop": True,
    "early_b_rel": True,
    "pv_sum_intlv": True,
    "htw_p0": True,
    "mid_b_rel": True,
    "split_kv_tw": True,
    "spec_mufu_lr": True,
    "vec_epilogue": True,
    "split_mufu": True,
    "late_b_tw": True,
}
SM90_CUTE_PRESETS: dict[str, dict[str, object]] = {CHAMPION_PRESET: dict(CHAMPION_CONFIG)}

_COMPILED_FP16: dict = {}


def check_order(sr: int, sq: int) -> None:
    """Validate that a super-tile has at least one row group and one query tile."""
    if sr < 1 or sq < 1:
        raise ValueError(f"the order (sr, sq) takes positive integers, got ({sr}, {sq})")


def fail_field(slots: int = BIAS_SLOTS) -> int:
    """Bitfield width for mbarrier indices in ``sFails`` wait failure codes."""
    n_bars = 8 + 2 * slots  # Q_FULL/EMPTY(2 each) + KV_FULL/EMPTY(2 each) + B_FULL/EMPTY(slots each)
    return 16 if n_bars <= 16 else 32


def replica_diag(producer_waits: str = "lane0", fence_loop: str = "lane0", drain: bool = True) -> int:
    """Encode producer diagnostic mode flags."""
    if producer_waits not in PRODUCER_WAITS:
        raise ValueError(f"the producer's waits run on one of {PRODUCER_WAITS}, got {producer_waits!r}")
    if fence_loop not in FENCE_LOOPS:
        raise ValueError(f"the fence's wait runs on one of {FENCE_LOOPS}, got {fence_loop!r}")
    return (
        (DIAG_LANE0_WAITS if producer_waits == "lane0" else 0)
        | (DIAG_WARP_FENCE if fence_loop == "warp" else 0)
        | (DIAG_DRAIN if drain else 0)
    )


def kernel_view(t: torch.Tensor) -> torch.Tensor:
    """Permute by-head ``[band, H, N, D]`` view into SM90 TMA layout ``[N, D, band, H]``."""
    return t.permute(2, 3, 0, 1)


def rank_one(key_mask: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Return ``(row_valid [R], key_valid [N])`` if ``key_mask`` equals their outer product, else ``None``."""
    if key_mask.dtype != torch.bool or key_mask.dim() != 2:
        raise ValueError(f"key_mask is a bool [R, N] tensor, got {key_mask.dtype} {tuple(key_mask.shape)}")
    row_valid, key_valid = key_mask.any(dim=1), key_mask.any(dim=0)
    if torch.equal(key_mask, row_valid[:, None] & key_valid[None, :]):
        return row_valid, key_valid
    return None


def row_flags(key_mask: torch.Tensor) -> torch.Tensor:
    """Return ``[R, 1]`` int32 row-valid flags (1 if any key is valid, else 0)."""
    if key_mask.dtype != torch.bool or key_mask.dim() != 2:
        raise ValueError(f"key_mask is a bool [R, N] tensor, got {key_mask.dtype} {tuple(key_mask.shape)}")
    return key_mask.any(dim=1).to(torch.int32)[:, None].contiguous()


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

    if backend == "cute":
        kernels = cute_launcher("_flash_cute", bias)
        staged = torch.empty((heads, n_qt, n_kt, 4, 2, 2, 128, 4), dtype=torch.int32, device=bias.device)
        kernels.stage_bias_fp16(bias, inv_scale, key_valid, staged)
        return staged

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
        with torch.cuda.device(bias.device):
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

    if backend not in ("auto", "torch", "cute"):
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
    fold = rank_one(key_mask) if key_mask is not None else None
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
    off = align(8 * bars + 8 * warpgroups * FAIL_FIELDS, 8) + warpgroups * 2
    sizes = [sk_bytes, sv_bytes] if sq_bytes == 0 else [sq_bytes, sk_bytes, sv_bytes]
    if use_sum_mma:
        sizes.append(512)
    if pv_smem_o:
        sizes.append(cons_wgs * SM90_QUERY_TILE * (16 if split_q else DIMS) * 4)
    for size in sizes:
        off = align(off, 1024) + size
    off = align(off, 128) + 4 * step_words * b_stages
    total = align(off, 1024)
    if total > SM90_BLOCK_SMEM:
        raise ValueError(f"SMEM budget {total} B exceeds SM90 limit {SM90_BLOCK_SMEM} B")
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
    budget_ns: int = WAIT_BUDGET_NS,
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
    check_order(*order)
    check_same_device(q, k=k, v=v, staged=staged, bits=bits, out=out)
    bits = bits.contiguous()
    if bits.data_ptr() % 16 != 0:
        raise ValueError("bits must be 16-byte aligned")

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
    with torch.cuda.device(dev):
        counters = torch.zeros((waves,), dtype=torch.int32, device=dev)
        timeouts = torch.zeros((1,), dtype=torch.int32, device=dev)
        fails = torch.zeros((SM90_BLOCKS * warpgroups, FAIL_FIELDS), dtype=torch.int64, device=dev)
    if counters.data_ptr() % 16 != 0:
        raise ValueError("counters must be 16-byte aligned")

    step_words = (SM90_QUERY_TILE * (64 if bias_step_64 else SM90_KEY_TILE)) // 2
    bias_view = staged.view(torch.int32).view(-1, step_words)
    if cluster_m > 1 and not bias_view.is_contiguous():
        bias_view = bias_view.contiguous()
    bias_ptr = int(bias_view.data_ptr())
    tensors = (
        kernel_view(q),
        kernel_view(k),
        kernel_view(v),
        kernel_view(out),
        bias_view,
        bits,
    )
    args = [from_dlpack(t, assumed_align=16) for t in tensors]
    args += [from_dlpack(t, assumed_align=16) for t in (counters, timeouts, fails)]
    fence_arg = 1 if fence else 0
    diag = replica_diag()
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
            dev.index,
            torch.cuda.get_device_capability(dev),
            max_clusters,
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
    with torch.cuda.device(dev):
        compiled = _COMPILED_FP16.get(cfg_key)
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
            compiled = _COMPILED_FP16[cfg_key] = cute.compile(kern, *args, stream)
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


def band_attention_champion(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    staged: torch.Tensor,
    bits: torch.Tensor,
    out: torch.Tensor,
    *,
    scale: float,
    **overrides,
) -> dict:
    """Launch Note 17's finalized SM90 FP16-accumulator champion preset."""
    cfg = {**CHAMPION_CONFIG, **overrides}
    return band_attention_fp16(q, k, v, staged, bits, out, scale=scale, **cfg)
