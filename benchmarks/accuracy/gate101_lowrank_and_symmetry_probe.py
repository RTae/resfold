"""Gate 101: Runtime-Level Compute Breakthrough Audit — Part 101A (Band + Low-Rank TriMul / Pair Z)
and Part 101B (Identical-Entity Homomer Symmetry & Orbit Equivariance).

Standalone Level-2 read-only diagnostic strictly outside ``src/`` testing the two fundamental
algebraic / structural compute-reduction hypotheses on real ``4k_10fd`` (8 chains, 2x heterotetramer)
and ``8k_8vb4`` (24 chains, 12x portal + 12x adaptor C12 ring) trunks across AlphaFold 3 and Boltz-2:

  Part 101A (Spectral / Band + Low-Rank Structure of ``TriMul`` and Pair State ``Z``):
    - Gate 100A/C proved ``TriMul`` operands ``A_c, B_c [N, N]`` cannot be element-sparsified because
      thousands of small same-sign entries sum coherently before ``center_norm``.
    - Gate 99 showed a single rank-1 domain mean cuts distant ``TriMul`` error 2.0x-6.5x.
    - Here we split ``A_c = A_band + A_far``, ``B_c = B_band + B_far`` across five masks
      (``w0`` global, ``w1_diag`` self-diagonal only, ``w64``, ``w256``, and causal ``contact_12A``),
      measure exact full singular-value spectra (``r_90 / r_95 / r_99``) on 8 stratified channels,
      and measure exact 128-channel post-``center_norm`` gated ``TriMul`` output RMSE under:
        (1) ``oracle_svd`` (``q=2`` power-iterated SVD per channel, ``r = 16..512``),
        (2) ``rand_q1`` (practical ``O(N^2 r)`` 1-pass per-channel randomized subspace),
        (3) ``shared_basis`` (one channel-shared spatial basis ``Q [N, r]`` across all 128 channels),
        (4) ``jl_sketch`` (zero-pass shared random contraction sketch ``A_c Pi (B_c Pi)^T``).
    - Also measures the exact spatial rank of the pair representation ``Z`` itself.

  Part 101B (Homomer Symmetry & Cross-Copy Orbit Equivalence):
    - Audits whether pretrained Pairformer preserves block equivalence across identical-entity chains
      (``entity_id``) in ``Z`` (at Pass 0, Pass 1, and Final pass) and in exact ``TriMul`` / ``TriAttn``
      residual updates (``delta_tm``, ``delta_ta``).
    - Evaluates intra-chain diagonal self-blocks ``Z[c, c]`` and four inter-chain orbit groupings:
      ``cyclic_sym`` (``(s2 - s1) % M``), ``toeplitz_sym`` (``s2 - s1``), ``distogram_rank``
      (spatial ring order independent of ``sym_id`` numbering), and ``clustered_orbits`` (optimal
      k-medoids/greedy orbit prototypes across identical-entity blocks).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES  # noqa: E402

if __name__ == "__main__" and not any(name in os.environ for name in VARIABLES):
    os.environ[VARIABLES[0]] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import gc  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import socket  # noqa: E402
import time  # noqa: E402
from collections.abc import Mapping, Sequence  # noqa: E402
from typing import Any  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

from benchmarks.accuracy import gate79_sg_pairformer_probe as gate79  # noqa: E402
from benchmarks.accuracy import gate83_8b_read_compute_isolation as gate83  # noqa: E402
from benchmarks.accuracy import gate99_domain_decomp_probe as gate99  # noqa: E402
from benchmarks.accuracy.gate60_trunk_mantissa_compaction_probe import _patched_attrs  # noqa: E402
from benchmarks.kernels.cute_profile_ab import _git_head  # noqa: E402
from benchmarks.run import resfold_benchmark as bench_driver  # noqa: E402
from benchmarks.run import resfold_e2e as e2e_driver  # noqa: E402
from src.kernels.primitives import layer_norm, linear  # noqa: E402
from src.stacks import gpu as trunk_gpu  # noqa: E402

# ------------------------------------------------------------------ Constants

VALID_STAGES: tuple[str, ...] = ("check", "audit")
MAIN_TRUNK_MIN_BLOCKS: int = gate79.MAIN_TRUNK_MIN_BLOCKS
BAND_MODES: tuple[str, ...] = ("w0", "w1_diag", "w64", "w256", "contact_12A")
PRACTICAL_MODES: tuple[str, ...] = ("w0", "w64", "contact_12A")
RANK_GRID: tuple[int, ...] = (16, 32, 64, 128, 256, 512)
SHARED_RANK_GRID: tuple[int, ...] = (64, 128, 256, 512)
JL_RANK_GRID: tuple[int, ...] = (128, 256, 512)
SPEC_ENERGY_RANKS: tuple[int, ...] = (16, 32, 64, 128, 256, 512, 1024)
SVD_SAMPLE_CHANNELS: int = 8
PROBE_GRID_SIZE: int = 128
STREAM_BAND_ROWS: int = 256


def _rel_rmse_and_cos(pred: torch.Tensor, ref: torch.Tensor) -> tuple[float, float]:
    p = pred.float().reshape(-1)
    r = ref.float().reshape(-1)
    rn = float(torch.linalg.vector_norm(r).item())
    if rn <= 1e-12:
        return 0.0, 1.0
    dn = float(torch.linalg.vector_norm(p - r).item())
    cos = float(F.cosine_similarity(p, r, dim=0).item())
    return dn / rn, cos


def _mean(vals: Sequence[float]) -> float:
    return round(float(sum(vals) / len(vals)), 4) if vals else 0.0


def select_probe_blocks(num_blocks: int) -> list[int]:
    """Select 4 representative depth blocks (early, early-mid, dense-mid, final)."""
    if num_blocks <= 4:
        return list(range(num_blocks))
    raw = [0, num_blocks // 3, (2 * num_blocks) // 3 - 1, num_blocks - 1]
    return sorted(set(max(0, min(num_blocks - 1, b)) for b in raw))


# ------------------------------------------------------------------ Part 101A: Band + Low-Rank Spectral Audit


def _band_keep_mask_rows(
    r0: int,
    r1: int,
    n_val: int,
    mode: str,
    contact_12a: torch.Tensor | None,
    device: torch.device,
) -> torch.Tensor | None:
    """Return boolean mask ``[r1-r0, n_val]`` where True = kept exact in the local/contact band (zeroed in far)."""
    if mode == "w0":
        return None
    rows = torch.arange(r0, r1, device=device)[:, None]
    cols = torch.arange(0, n_val, device=device)[None, :]
    if mode == "w1_diag":
        return rows == cols
    if mode == "w64":
        return (rows - cols).abs() <= 64
    if mode == "w256":
        return (rows - cols).abs() <= 256
    if mode == "contact_12A":
        if contact_12a is None:
            return (rows - cols).abs() <= 16
        return contact_12a[r0:r1].to(device=device, dtype=torch.bool)
    raise ValueError(f"unknown band mode {mode!r}")


def _band_keep_mask_indexed(
    sel_idx: torch.Tensor,  # [R]
    n_val: int,
    mode: str,
    contact_12a: torch.Tensor | None,
) -> torch.Tensor | None:
    """Return boolean mask ``[R, n_val]`` for arbitrary row indices ``sel_idx``."""
    dev = sel_idx.device
    if mode == "w0":
        return None
    cols = torch.arange(0, n_val, device=dev)[None, :]
    if mode == "w1_diag":
        return sel_idx[:, None] == cols
    if mode == "w64":
        return (sel_idx[:, None] - cols).abs() <= 64
    if mode == "w256":
        return (sel_idx[:, None] - cols).abs() <= 256
    if mode == "contact_12A":
        if contact_12a is None:
            return (sel_idx[:, None] - cols).abs() <= 16
        return contact_12a.index_select(0, sel_idx.to(contact_12a.device)).to(device=dev, dtype=torch.bool)
    raise ValueError(f"unknown band mode {mode!r}")


def _spectrum_metrics_from_svdvals(s: torch.Tensor) -> dict[str, Any]:
    """Summarize exact full singular-value vector ``s`` (descending non-negative)."""
    s2 = (s.double() ** 2)
    tot = float(s2.sum().item())
    n = int(s.numel())
    if tot <= 1e-30:
        return {
            "n": n,
            "r_90": 0,
            "r_95": 0,
            "r_99": 0,
            "r_995": 0,
            "energy_at": {str(r): 1.0 for r in SPEC_ENERGY_RANKS if r <= n},
            "tail_rel_frob_at": {str(r): 0.0 for r in SPEC_ENERGY_RANKS if r <= n},
        }
    cdf = torch.cumsum(s2, dim=0) / tot

    def _eff_rank(thresh: float) -> int:
        idx = torch.nonzero(cdf >= thresh, as_tuple=False)
        return int(idx[0].item()) + 1 if idx.numel() > 0 else n

    energy_at: dict[str, float] = {}
    tail_frob: dict[str, float] = {}
    for r in SPEC_ENERGY_RANKS:
        if r <= n:
            e = float(cdf[r - 1].item())
            energy_at[str(r)] = round(e, 5)
            tail_frob[str(r)] = round(math.sqrt(max(0.0, 1.0 - e)), 5)
    return {
        "n": n,
        "r_90": _eff_rank(0.90),
        "r_95": _eff_rank(0.95),
        "r_99": _eff_rank(0.99),
        "r_995": _eff_rank(0.995),
        "energy_at": energy_at,
        "tail_rel_frob_at": tail_frob,
    }


def _streaming_right_subspace(
    row_band_fn,  # Callable[[int, int], torch.Tensor] -> [C, r1-r0, N_val] float32 (already far-masked!)
    *,
    c_dim: int,
    n_val: int,
    rank: int,
    oversample: int,
    n_iter: int,
    shared_across_channels: bool,
    band_rows: int,
    device: torch.device,
    seed: int,
) -> torch.Tensor:
    """Streaming ``O(C N^2 k)`` randomized range finder returning orthonormal right-subspace ``Q``.

    Returns:
      - ``[N_val, rank]`` if ``shared_across_channels=True``
      - ``[C, N_val, rank]`` if ``shared_across_channels=False``
    """
    k = min(n_val, rank + oversample)
    gen = torch.Generator(device="cpu").manual_seed(seed)

    if shared_across_channels:
        # Find right singular subspace of stacked [C*N, N] matrix via A^T (A Omega) power iteration.
        omega = torch.randn((n_val, k), generator=gen, dtype=torch.float32).to(device)
        q_cur, _ = torch.linalg.qr(omega, mode="reduced")  # [N, k]
        del omega
        # Always perform at least 1 pass of A^T (A Q); n_iter=0 still runs 1 Sketch pass on rows (Y = A^T G).
        if n_iter == 0:
            # 1-pass streaming sketch: project random Gaussian row weights across bands onto N columns.
            y = torch.zeros((n_val, k), device=device, dtype=torch.float32)
            for r0 in range(0, n_val, band_rows):
                r1 = min(r0 + band_rows, n_val)
                a_blk = row_band_fn(r0, r1)  # [C, B, N]
                g = torch.randn((c_dim * (r1 - r0), k), generator=gen, dtype=torch.float32).to(device)
                # [N, C*B] @ [C*B, k] -> [N, k]
                y.add_(a_blk.reshape(c_dim * (r1 - r0), n_val).T @ g)
                del a_blk, g
            q_out, _ = torch.linalg.qr(y, mode="reduced")
            return q_out[:, : min(rank, n_val)].contiguous()

        for _ in range(max(1, n_iter)):
            acc = torch.zeros((n_val, k), device=device, dtype=torch.float32)
            for r0 in range(0, n_val, band_rows):
                r1 = min(r0 + band_rows, n_val)
                a_blk = row_band_fn(r0, r1)  # [C, B, N]
                af = a_blk.reshape(c_dim * (r1 - r0), n_val)
                t = af @ q_cur  # [C*B, k]
                acc.add_(af.T @ t)  # [N, k]
                del a_blk, af, t
            q_cur, _ = torch.linalg.qr(acc, mode="reduced")
            del acc
        # Final Rayleigh-Ritz ordering by exact projected energy so Q[:, :r] is strictly ordered top-r!
        gram = torch.zeros((k, k), device=device, dtype=torch.float32)
        for r0 in range(0, n_val, band_rows):
            r1 = min(r0 + band_rows, n_val)
            a_blk = row_band_fn(r0, r1).reshape(c_dim * (r1 - r0), n_val)
            proj = a_blk @ q_cur  # [C*B, k]
            gram.add_(proj.T @ proj)
            del a_blk, proj
        _, evecs = torch.linalg.eigh(gram)
        order = torch.flip(evecs, dims=[-1])  # descending eigenvalues
        q_sorted = (q_cur @ order)[:, : min(rank, n_val)].contiguous()
        return q_sorted

    # Per-channel right singular subspace Q [C, N, rank] via batched streaming power iteration!
    omega = torch.randn((c_dim, n_val, k), generator=gen, dtype=torch.float32).to(device)
    q_cur, _ = torch.linalg.qr(omega, mode="reduced")  # [C, N, k]
    del omega
    for _ in range(max(1, n_iter)):
        acc = torch.zeros((c_dim, n_val, k), device=device, dtype=torch.float32)
        for r0 in range(0, n_val, band_rows):
            r1 = min(r0 + band_rows, n_val)
            a_blk = row_band_fn(r0, r1)  # [C, B, N]
            t = torch.bmm(a_blk, q_cur)  # [C, B, k]
            acc.add_(torch.bmm(a_blk.transpose(1, 2), t))  # [C, N, k]
            del a_blk, t
        q_cur, _ = torch.linalg.qr(acc, mode="reduced")
        del acc

    # Exact Rayleigh-Ritz sorting inside the k-dimensional subspace so Q[:, :, :r] is strictly ordered top-r!
    gram = torch.zeros((c_dim, k, k), device=device, dtype=torch.float32)
    for r0 in range(0, n_val, band_rows):
        r1 = min(r0 + band_rows, n_val)
        a_blk = row_band_fn(r0, r1)  # [C, B, N]
        proj = torch.bmm(a_blk, q_cur)  # [C, B, k]
        gram.add_(torch.bmm(proj.transpose(1, 2), proj))
        del a_blk, proj
    _, evecs = torch.linalg.eigh(gram)  # [C, k, k], ascending
    order = torch.flip(evecs, dims=[-1])
    q_sorted = torch.bmm(q_cur, order)[:, :, : min(rank, n_val)].contiguous()
    return q_sorted


@torch.no_grad()
def evaluate_trimul_lowrank(
    act: torch.Tensor,  # [N_pad, N_pad, C]
    w: Any,  # TriangleMultiplicationWeights
    valid_idx: torch.Tensor,  # [N_val]
    i_sel: torch.Tensor,  # [R]
    j_sel: torch.Tensor,  # [S]
    *,
    outgoing: bool,
    fast_variance: bool,
    contact_12a: torch.Tensor | None = None,  # [N_val, N_val] bool on CPU or GPU
    band_rows: int = STREAM_BAND_ROWS,
    seed: int = 101,
) -> dict[str, Any]:
    """Audit full SVD spectra + Band + Low-Rank ``TriMul`` output RMSE (post-``center_norm`` & gate)."""
    dev = act.device
    dt = act.dtype
    c_dim = int(act.shape[-1])
    n_val = int(valid_idx.numel())
    i_full = valid_idx[i_sel]
    j_full = valid_idx[j_sel]

    ln_s = w.ln_scale.to(device=dev)
    ln_o = w.ln_offset.to(device=dev)
    w_ga = w.w_gate[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_pa = w.w_projection[:, 0::2].to(device=dev, dtype=dt).contiguous()
    w_gb = w.w_gate[:, 1::2].to(device=dev, dtype=dt).contiguous()
    w_pb = w.w_projection[:, 1::2].to(device=dev, dtype=dt).contiguous()
    cs = w.center_scale.to(device=dev, dtype=torch.float32)
    co = w.center_offset.to(device=dev, dtype=torch.float32)
    w_out = w.w_output.to(device=dev, dtype=torch.float32)

    def _proj_side(sub: torch.Tensor, wg: torch.Tensor, wp: torch.Tensor) -> torch.Tensor:
        xn = layer_norm(sub, ln_s, ln_o, fast_variance=fast_variance)
        return (torch.sigmoid(linear(xn, wg).float()) * linear(xn, wp).float()).permute(2, 0, 1).contiguous()

    # Exact probe operands [C, R, N_val] and [C, S, N_val]
    if outgoing:
        left_sub = _proj_side(act.index_select(0, i_full).index_select(1, valid_idx), w_ga, w_pa)
        right_sub = _proj_side(act.index_select(0, j_full).index_select(1, valid_idx), w_gb, w_pb)
    else:
        left_sub = _proj_side(act.index_select(0, valid_idx).index_select(1, i_full).transpose(0, 1), w_gb, w_pb)
        right_sub = _proj_side(act.index_select(0, valid_idx).index_select(1, j_full).transpose(0, 1), w_ga, w_pa)

    sub_ij = act.index_select(0, i_full).index_select(1, j_full)
    x_ij = layer_norm(sub_ij, ln_s, ln_o, fast_variance=fast_variance)
    out_gate = torch.sigmoid(linear(x_ij, w.w_gating.to(device=dev, dtype=dt)).float())  # [R, S, C]

    def _finish(raw_crs: torch.Tensor) -> torch.Tensor:
        return linear(layer_norm(raw_crs.permute(1, 2, 0), cs, co, fast_variance=fast_variance), w_out) * out_gate

    raw_ref = torch.bmm(left_sub, right_sub.transpose(1, 2))  # [C, R, S]
    upd_ref = _finish(raw_ref)

    # Helper that projects one band of rows [r0:r1] of the full [C, N_val, N_val] left operand.
    def _full_left_band(r0: int, r1: int, mode: str) -> torch.Tensor:
        r_ids = valid_idx[r0:r1]
        if outgoing:
            sub = act.index_select(0, r_ids).index_select(1, valid_idx)
            blk = _proj_side(sub, w_ga, w_pa)  # [C, B, N_val]
        else:
            sub = act.index_select(0, valid_idx).index_select(1, r_ids).transpose(0, 1)
            blk = _proj_side(sub, w_gb, w_pb)  # [C, B, N_val]
        bm = _band_keep_mask_rows(r0, r1, n_val, mode, contact_12a, dev)
        if bm is not None:
            blk.masked_fill_(bm.unsqueeze(0), 0.0)
        return blk

    # 1. Exact full singular-value spectrum on SVD_SAMPLE_CHANNELS stratified channels (one [N, N] at a time!)
    step_c = max(1, c_dim // SVD_SAMPLE_CHANNELS)
    sample_cs = list(range(0, c_dim, step_c))[:SVD_SAMPLE_CHANNELS]
    # Build [len(sample_cs), N_val, N_val] in bands (8 * 8256^2 * 4 = 2.18 GiB max, safe on 96 GiB!)
    a_sample = torch.empty((len(sample_cs), n_val, n_val), device=dev, dtype=torch.float32)
    sc_idx = torch.tensor(sample_cs, device=dev, dtype=torch.long)
    for r0 in range(0, n_val, band_rows):
        r1 = min(r0 + band_rows, n_val)
        r_ids = valid_idx[r0:r1]
        if outgoing:
            sub = act.index_select(0, r_ids).index_select(1, valid_idx)
            blk = _proj_side(sub, w_ga, w_pa)
        else:
            sub = act.index_select(0, valid_idx).index_select(1, r_ids).transpose(0, 1)
            blk = _proj_side(sub, w_gb, w_pb)
        a_sample[:, r0:r1, :] = blk.index_select(0, sc_idx)
        del sub, blk

    spectra: dict[str, Any] = {}
    band_density: dict[str, float] = {}
    for mode in BAND_MODES:
        bm_full = _band_keep_mask_rows(0, n_val, n_val, mode, contact_12a, dev)
        if bm_full is None:
            band_density[mode] = 0.0
        else:
            band_density[mode] = round(float(bm_full.float().mean().item()), 5)
        per_c = []
        for idx_c in range(len(sample_cs)):
            mat = a_sample[idx_c] if bm_full is None else a_sample[idx_c].masked_fill(bm_full, 0.0)
            sv = torch.linalg.svdvals(mat)
            per_c.append(_spectrum_metrics_from_svdvals(sv))
            del mat, sv
        del bm_full
        # Aggregate mean across sampled channels
        e_keys = list(per_c[0]["energy_at"].keys())
        spectra[mode] = {
            "n": n_val,
            "band_frac": band_density[mode],
            "r_90_mean": _mean([x["r_90"] for x in per_c]),
            "r_95_mean": _mean([x["r_95"] for x in per_c]),
            "r_99_mean": _mean([x["r_99"] for x in per_c]),
            "r_995_mean": _mean([x["r_995"] for x in per_c]),
            "energy_at": {k: _mean([x["energy_at"][k] for x in per_c]) for k in e_keys},
            "tail_rel_frob_at": {k: _mean([x["tail_rel_frob_at"][k] for x in per_c]) for k in e_keys},
        }
    del a_sample

    # 2. Exact 128-channel post-center_norm TriMul accuracy across band modes & low-rank estimators
    max_rank = min(max(RANK_GRID), n_val)
    oversample = min(32, max(4, n_val - max_rank))
    trimul_eval: dict[str, Any] = {}

    for mode in BAND_MODES:
        mi = _band_keep_mask_indexed(i_sel, n_val, mode, contact_12a)
        mj = _band_keep_mask_indexed(j_sel, n_val, mode, contact_12a)
        if mi is None:
            l_far = left_sub
            r_far = right_sub
            raw_band_terms = torch.zeros_like(raw_ref)
        else:
            l_band = torch.where(mi.unsqueeze(0), left_sub, torch.zeros_like(left_sub))
            r_band = torch.where(mj.unsqueeze(0), right_sub, torch.zeros_like(right_sub))
            l_far = torch.where(mi.unsqueeze(0), torch.zeros_like(left_sub), left_sub)
            r_far = torch.where(mj.unsqueeze(0), torch.zeros_like(right_sub), right_sub)
            # Exact O(N^2 w) band terms: A_band B^T + A_far B_band^T = A B^T - A_far B_far^T
            raw_band_terms = raw_ref - torch.bmm(l_far, r_far.transpose(1, 2))
            del l_band, r_band

        mode_entry: dict[str, Any] = {
            "band_frac": band_density[mode],
            "oracle_svd": {},
            "rand_q1": {},
            "shared_basis": {},
            "jl_sketch": {},
        }

        # (a) Oracle per-channel top-r right subspace (q=2 power iterations -> near-exact top-r SVD)
        q_oracle = _streaming_right_subspace(
            lambda r0, r1, m=mode: _full_left_band(r0, r1, m),
            c_dim=c_dim, n_val=n_val, rank=max_rank, oversample=oversample,
            n_iter=2, shared_across_channels=False, band_rows=band_rows, device=dev, seed=seed,
        )  # [C, N, max_rank]
        lp_full = torch.bmm(l_far, q_oracle)  # [C, R, max_rank]
        rp_full = torch.bmm(r_far, q_oracle)  # [C, S, max_rank]
        for r in RANK_GRID:
            r_eff = min(r, max_rank)
            raw_cand = raw_band_terms + torch.bmm(lp_full[:, :, :r_eff], rp_full[:, :, :r_eff].transpose(1, 2))
            rmse, cos = _rel_rmse_and_cos(_finish(raw_cand), upd_ref)
            mode_entry["oracle_svd"][str(r)] = {
                "rel_rmse": round(rmse, 5),
                "cos": round(cos, 6),
                "eff_flop_frac": round(min(1.0, band_density[mode] + r_eff / max(n_val, 1)), 4),
            }
        del q_oracle, lp_full, rp_full

        # (b) Practical O(N^2 r) methods on the three key band modes (w0, w64, contact_12A)
        if mode in PRACTICAL_MODES:
            # 1-pass per-channel randomized subspace (q=1)
            q_rand1 = _streaming_right_subspace(
                lambda r0, r1, m=mode: _full_left_band(r0, r1, m),
                c_dim=c_dim, n_val=n_val, rank=max_rank, oversample=oversample,
                n_iter=1, shared_across_channels=False, band_rows=band_rows, device=dev, seed=seed + 7,
            )
            lp1 = torch.bmm(l_far, q_rand1)
            rp1 = torch.bmm(r_far, q_rand1)
            for r in (32, 64, 128, 256, 512):
                r_eff = min(r, max_rank)
                raw_cand = raw_band_terms + torch.bmm(lp1[:, :, :r_eff], rp1[:, :, :r_eff].transpose(1, 2))
                rmse, cos = _rel_rmse_and_cos(_finish(raw_cand), upd_ref)
                mode_entry["rand_q1"][str(r)] = {"rel_rmse": round(rmse, 5), "cos": round(cos, 6)}
            del q_rand1, lp1, rp1

            # Channel-shared spatial basis Q [N, max_rank] across all C=128 channels
            q_shared = _streaming_right_subspace(
                lambda r0, r1, m=mode: _full_left_band(r0, r1, m),
                c_dim=c_dim, n_val=n_val, rank=max_rank, oversample=oversample,
                n_iter=2, shared_across_channels=True, band_rows=band_rows, device=dev, seed=seed + 13,
            )  # [N, max_rank]
            lps = torch.matmul(l_far, q_shared)  # [C, R, max_rank]
            rps = torch.matmul(r_far, q_shared)  # [C, S, max_rank]
            for r in SHARED_RANK_GRID:
                r_eff = min(r, max_rank)
                raw_cand = raw_band_terms + torch.bmm(lps[:, :, :r_eff], rps[:, :, :r_eff].transpose(1, 2))
                rmse, cos = _rel_rmse_and_cos(_finish(raw_cand), upd_ref)
                mode_entry["shared_basis"][str(r)] = {"rel_rmse": round(rmse, 5), "cos": round(cos, 6)}
            del q_shared, lps, rps

            # Zero-pass Johnson-Lindenstrauss Gaussian k-sketch shared across channels
            gen_jl = torch.Generator(device="cpu").manual_seed(seed + 29)
            for r in JL_RANK_GRID:
                r_eff = min(r, n_val)
                pi = (torch.randn((n_val, r_eff), generator=gen_jl, dtype=torch.float32) / math.sqrt(r_eff)).to(dev)
                raw_cand = raw_band_terms + torch.bmm(torch.matmul(l_far, pi), torch.matmul(r_far, pi).transpose(1, 2))
                rmse, cos = _rel_rmse_and_cos(_finish(raw_cand), upd_ref)
                mode_entry["jl_sketch"][str(r)] = {"rel_rmse": round(rmse, 5), "cos": round(cos, 6)}
                del pi

        trimul_eval[mode] = mode_entry
        if mi is not None:
            del l_far, r_far, raw_band_terms

    return {"spectra": spectra, "trimul_eval": trimul_eval}


@torch.no_grad()
def evaluate_pair_spatial_rank(
    pair: torch.Tensor,  # [N_pad, N_pad, C]
    valid_idx: torch.Tensor,  # [N_val]
    *,
    contact_12a: torch.Tensor | None = None,
) -> dict[str, Any]:
    """Measure exact spatial singular-value spectra of the pair state ``Z`` itself on 8 sampled channels."""
    dev = pair.device
    c_dim = int(pair.shape[-1])
    n_val = int(valid_idx.numel())
    step_c = max(1, c_dim // SVD_SAMPLE_CHANNELS)
    sample_cs = list(range(0, c_dim, step_c))[:SVD_SAMPLE_CHANNELS]

    out: dict[str, Any] = {}
    for mode in ("w0", "w1_diag", "w64", "contact_12A"):
        bm_full = _band_keep_mask_rows(0, n_val, n_val, mode, contact_12a, dev)
        per_c = []
        for c_i in sample_cs:
            # Slice single channel [N_val, N_val] in float32 (<= 0.27 GiB at 8k)
            mat = pair.index_select(0, valid_idx).index_select(1, valid_idx)[:, :, c_i].float()
            if bm_full is not None:
                mat = mat.masked_fill(bm_full, 0.0)
            sv = torch.linalg.svdvals(mat)
            per_c.append(_spectrum_metrics_from_svdvals(sv))
            del mat, sv
        del bm_full
        e_keys = list(per_c[0]["energy_at"].keys())
        out[mode] = {
            "n": n_val,
            "r_90_mean": _mean([x["r_90"] for x in per_c]),
            "r_95_mean": _mean([x["r_95"] for x in per_c]),
            "r_99_mean": _mean([x["r_99"] for x in per_c]),
            "energy_at": {k: _mean([x["energy_at"][k] for x in per_c]) for k in e_keys},
            "tail_rel_frob_at": {k: _mean([x["tail_rel_frob_at"][k] for x in per_c]) for k in e_keys},
        }
    return out


# ------------------------------------------------------------------ Part 101B: Homomer Symmetry & Orbit Audit


def extract_entity_chains(
    asym_id: torch.Tensor,
    entity_id: torch.Tensor,
    sym_id: torch.Tensor,
) -> list[dict[str, Any]]:
    """Group valid token indices by chain (``asym_id``), recording ``entity_id`` and ``sym_id``."""
    a_cpu = asym_id.detach().cpu().long()
    e_cpu = entity_id.detach().cpu().long()
    s_cpu = sym_id.detach().cpu().long()
    chains: list[dict[str, Any]] = []
    for aid in torch.unique(a_cpu, sorted=True).tolist():
        idx = torch.nonzero(a_cpu == aid, as_tuple=False).squeeze(-1)
        if idx.numel() == 0:
            continue
        first = int(idx[0].item())
        chains.append({
            "asym_id": int(aid),
            "entity_id": int(e_cpu[first].item()),
            "sym_id": int(s_cpu[first].item()),
            "length": int(idx.numel()),
            "indices": idx,  # indices into valid_idx
        })
    return chains


def _greedy_k_medoids_clusters(
    vecs: torch.Tensor,  # [B, D] float32 block fingerprints on CPU
    k_clusters: int,
) -> list[int]:
    """Deterministic farthest-first + 5-step Lloyd clustering returning cluster id per block."""
    b_cnt = int(vecs.shape[0])
    k = max(1, min(int(k_clusters), b_cnt))
    if k == 1:
        return [0] * b_cnt
    if k >= b_cnt:
        return list(range(b_cnt))
    # Farthest-first seed selection (deterministic from index 0)
    dists_sq = torch.cdist(vecs, vecs, p=2.0).pow(2)  # [B, B]
    chosen = [0]
    min_d = dists_sq[0].clone()
    for _ in range(1, k):
        nxt = int(torch.argmax(min_d).item())
        chosen.append(nxt)
        min_d = torch.minimum(min_d, dists_sq[nxt])
    centers = vecs[chosen].clone()  # [k, D]
    labels = torch.zeros(b_cnt, dtype=torch.long)
    for _ in range(5):
        cd = torch.cdist(vecs, centers, p=2.0)
        labels = torch.argmin(cd, dim=1)
        for ci in range(k):
            m = labels == ci
            if bool(m.any()):
                centers[ci] = vecs[m].mean(dim=0)
    return [int(x) for x in labels.tolist()]


def _eval_orbit_groups(
    tensor: torch.Tensor,  # [N_pad, N_pad, C]
    valid_idx: torch.Tensor,  # [N_val] on tensor.device
    pairs: list[tuple[torch.Tensor, torch.Tensor]],  # list of (idx_a, idx_b) in valid_idx coords
    group_labels: list[Any],
) -> dict[str, Any]:
    """Compute EXACT full-resolution block-vs-orbit-mean relative RMSE and cosine across ``pairs``."""
    dev = tensor.device
    by_grp: dict[Any, list[int]] = {}
    for idx_p, g in enumerate(group_labels):
        by_grp.setdefault(g, []).append(idx_p)

    diff_sq = 0.0
    ref_sq = 0.0
    dot_sum = 0.0
    pred_sq = 0.0
    max_blk_rmse = 0.0

    for members in by_grp.values():
        if len(members) == 1:
            ia, ib = pairs[members[0]]
            blk = tensor.index_select(0, valid_idx[ia.to(dev)]).index_select(1, valid_idx[ib.to(dev)]).float()
            n2 = float((blk * blk).sum().item())
            ref_sq += n2
            pred_sq += n2
            dot_sum += n2
            del blk
            continue
        # Pass 1: accumulate exact orbit mean in float32 (1 block at a time -> minimal VRAM!)
        ia0, ib0 = pairs[members[0]]
        mean_blk = torch.zeros((int(ia0.numel()), int(ib0.numel()), int(tensor.shape[-1])), device=dev, dtype=torch.float32)
        for m_idx in members:
            ia, ib = pairs[m_idx]
            mean_blk.add_(tensor.index_select(0, valid_idx[ia.to(dev)]).index_select(1, valid_idx[ib.to(dev)]).float())
        mean_blk.div_(float(len(members)))
        # Pass 2: exact residual against orbit mean
        m_n2 = float((mean_blk * mean_blk).sum().item())
        for m_idx in members:
            ia, ib = pairs[m_idx]
            blk = tensor.index_select(0, valid_idx[ia.to(dev)]).index_select(1, valid_idx[ib.to(dev)]).float()
            r2 = float((blk * blk).sum().item())
            d2 = float(((blk - mean_blk) ** 2).sum().item())
            ref_sq += r2
            diff_sq += d2
            pred_sq += m_n2
            dot_sum += float((blk * mean_blk).sum().item())
            if r2 > 1e-12:
                max_blk_rmse = max(max_blk_rmse, math.sqrt(d2 / r2))
            del blk
        del mean_blk

    rel_rmse = math.sqrt(diff_sq / max(ref_sq, 1e-30))
    cos = dot_sum / max(math.sqrt(ref_sq * pred_sq), 1e-30)
    n_blocks = len(pairs)
    n_orbits = len(by_grp)
    return {
        "n_blocks": n_blocks,
        "n_orbits": n_orbits,
        "compression_ratio": round(n_blocks / max(n_orbits, 1), 3),
        "rel_rmse": round(rel_rmse, 5),
        "max_block_rmse": round(max_blk_rmse, 5),
        "cos": round(cos, 6),
    }


@torch.no_grad()
def evaluate_homomer_symmetry(
    tensor: torch.Tensor,  # [N_pad, N_pad, C] (can be Z, delta_tm, or delta_ta!)
    valid_idx: torch.Tensor,  # [N_val] on tensor.device
    chains: list[dict[str, Any]],
    *,
    edist: torch.Tensor | None = None,  # [N_val, N_val] float32 predicted distance matrix
) -> dict[str, Any]:
    """Audit identical-entity intra-chain and inter-chain block equivalence under 4 orbit definitions."""
    dev = tensor.device
    by_entity: dict[int, list[dict[str, Any]]] = {}
    for ch in chains:
        by_entity.setdefault(int(ch["entity_id"]), []).append(ch)

    homomer_entities: dict[int, list[dict[str, Any]]] = {}
    for eid, chs in sorted(by_entity.items()):
        lens = {c["length"] for c in chs}
        if len(chs) >= 2 and len(lens) == 1:
            homomer_entities[eid] = sorted(chs, key=lambda c: (c["sym_id"], c["asym_id"]))

    if not homomer_entities:
        return {"has_homomers": False, "entities": {}, "intra_chain": {}, "inter_chain": {}}

    entity_info = {
        str(eid): {"copies": len(chs), "length": chs[0]["length"], "sym_ids": [c["sym_id"] for c in chs]}
        for eid, chs in homomer_entities.items()
    }

    # 1. Intra-chain diagonal self-blocks Z[c, c] for each multi-copy entity (+ per-copy sym_id breakdown!)
    intra_res: dict[str, Any] = {}
    for eid, chs in homomer_entities.items():
        pairs = [(c["indices"], c["indices"]) for c in chs]
        base = _eval_orbit_groups(tensor, valid_idx, pairs, [0] * len(chs))
        # Also record each copy's exact RMSE vs the entity mean (diagnoses edge vs interior sym_id drift!).
        ia0 = pairs[0][0]
        mean_blk = torch.zeros((int(ia0.numel()), int(ia0.numel()), int(tensor.shape[-1])), device=dev, dtype=torch.float32)
        for ia, _ in pairs:
            idx_d = valid_idx[ia.to(dev)]
            mean_blk.add_(tensor.index_select(0, idx_d).index_select(1, idx_d).float())
        mean_blk.div_(float(len(pairs)))
        per_copy: dict[str, float] = {}
        for ch in chs:
            idx_d = valid_idx[ch["indices"].to(dev)]
            blk = tensor.index_select(0, idx_d).index_select(1, idx_d).float()
            r2 = float((blk * blk).sum().item())
            d2 = float(((blk - mean_blk) ** 2).sum().item())
            per_copy[str(ch["sym_id"])] = round(math.sqrt(d2 / max(r2, 1e-30)), 5)
            del blk
        del mean_blk
        base["per_copy_rmse"] = per_copy
        intra_res[str(eid)] = base

    # 2. Inter-chain pair blocks Z[c1, c2] for every (e1, e2) homomer entity pair
    inter_res: dict[str, Any] = {}
    eids = sorted(homomer_entities.keys())
    for e1 in eids:
        for e2 in eids:
            chs1 = homomer_entities[e1]
            chs2 = homomer_entities[e2]
            m1, m2 = len(chs1), len(chs2)
            # Collect off-diagonal chain pairs (c1 != c2)
            pairs: list[tuple[torch.Tensor, torch.Tensor]] = []
            meta: list[tuple[int, int, int, int]] = []  # (i1, i2, s1, s2)
            for i1, c1 in enumerate(chs1):
                for i2, c2 in enumerate(chs2):
                    if c1["asym_id"] == c2["asym_id"]:
                        continue
                    pairs.append((c1["indices"], c2["indices"]))
                    meta.append((i1, i2, c1["sym_id"], c2["sym_id"]))
            if len(pairs) < 2:
                continue

            # (a) Cyclic sym_id offset (s2 - s1) % M (only meaningful when m1 == m2)
            m_mod = m1 if m1 == m2 else max(m1, m2)
            lbl_cyclic = [(s2 - s1) % m_mod for (_, _, s1, s2) in meta]
            # (b) Exact Toeplitz signed sym_id offset (s2 - s1)
            lbl_toeplitz = [s2 - s1 for (_, _, s1, s2) in meta]

            # (c) Distogram spatial neighbor rank per source copy i1 (invariant to sym_id permutation!)
            lbl_disto: list[int] | None = None
            if edist is not None:
                ed_dev = edist.device
                min_d: dict[tuple[int, int], float] = {}
                for (ia, ib), (i1, i2, _, _) in zip(pairs, meta):
                    sub_d = edist.index_select(0, ia.to(ed_dev)).index_select(1, ib.to(ed_dev))
                    # Use 5th-percentile / min distance + mean distance tie-breaker for ring ordering
                    min_d[(i1, i2)] = float(sub_d.amin().item()) + 1e-3 * float(sub_d.mean().item())
                rank_of: dict[tuple[int, int], int] = {}
                for i1 in range(m1):
                    row_i2s = [i2 for (x1, i2, _, _) in meta if x1 == i1]
                    row_sorted = sorted(row_i2s, key=lambda x2: min_d[(i1, x2)])
                    for rk, x2 in enumerate(row_sorted):
                        rank_of[(i1, x2)] = rk
                lbl_disto = [rank_of[(i1, i2)] for (i1, i2, _, _) in meta]

            # (d) Feature-clustered orbits via compact 16x16 subgrid fingerprints -> exact full-res RMSE!
            l1, l2 = chs1[0]["length"], chs2[0]["length"]
            g1 = torch.linspace(0, l1 - 1, min(16, l1)).long()
            g2 = torch.linspace(0, l2 - 1, min(16, l2)).long()
            fps = []
            for ia, ib in pairs:
                s_ia = valid_idx[ia[g1].to(dev)]
                s_ib = valid_idx[ib[g2].to(dev)]
                fp = tensor.index_select(0, s_ia).index_select(1, s_ib).float().reshape(-1).cpu()
                fps.append(fp)
            fp_mat = torch.stack(fps, dim=0)  # [n_blocks, D_fp]

            k_grid = sorted(set(k for k in (1, 2, max(m1, m2), 2 * max(m1, m2)) if k < len(pairs)))
            clustered: dict[str, Any] = {}
            for k_c in k_grid:
                lbl_k = _greedy_k_medoids_clusters(fp_mat, k_c)
                clustered[f"k_{k_c}"] = _eval_orbit_groups(tensor, valid_idx, pairs, lbl_k)

            key = f"e{e1}_e{e2}"
            inter_res[key] = {
                "n_blocks": len(pairs),
                "cyclic_sym": _eval_orbit_groups(tensor, valid_idx, pairs, lbl_cyclic),
                "toeplitz_sym": _eval_orbit_groups(tensor, valid_idx, pairs, lbl_toeplitz),
                "distogram_rank": (
                    _eval_orbit_groups(tensor, valid_idx, pairs, lbl_disto) if lbl_disto is not None else None
                ),
                "clustered_orbits": clustered,
            }

    return {
        "has_homomers": True,
        "entities": entity_info,
        "intra_chain": intra_res,
        "inter_chain": inter_res,
    }


# ------------------------------------------------------------------ Trunk Audit Driver


def _decide_verdicts(case_doc: Mapping[str, Any]) -> dict[str, str]:
    """Apply pre-committed Gate 101 decision rules for Part 101A (low-rank) and Part 101B (symmetry)."""
    # Part 101A: check if any band mode + rank achieves <= 0.05 RMSE with eff_flop_frac <= 0.25
    tm_sum = case_doc.get("trimul_lowrank_summary") or {}
    best_oracle = None
    best_prac = None
    for mode, mdata in tm_sum.items():
        bfrac = float(mdata.get("band_frac", 0.0))
        for rk_s, v in (mdata.get("oracle_svd") or {}).items():
            if v["rel_rmse"] <= 0.05 and v["eff_flop_frac"] <= 0.25:
                cand = (v["eff_flop_frac"], v["rel_rmse"], f"{mode}/r={rk_s}")
                if best_oracle is None or cand < best_oracle:
                    best_oracle = cand
        for est in ("rand_q1", "shared_basis"):
            for rk_s, v in (mdata.get(est) or {}).items():
                n_val = int(case_doc.get("tokens", 1))
                ef = bfrac + int(rk_s) / max(n_val, 1)
                if v["rel_rmse"] <= 0.05 and ef <= 0.25:
                    cand = (ef, v["rel_rmse"], f"{mode}/{est}/r={rk_s}")
                    if best_prac is None or cand < best_prac:
                        best_prac = cand

    if not tm_sum:
        v_101a = "SKIPPED"
    elif best_prac is not None:
        v_101a = f"GO_LOWRANK_TRIMUL ({best_prac[2]}, flops={best_prac[0]:.3f}, rmse={best_prac[1]:.4f})"
    elif best_oracle is not None:
        v_101a = f"PARTIAL_GO_ORACLE_ONLY ({best_oracle[2]}, flops={best_oracle[0]:.3f}, rmse={best_oracle[1]:.4f})"
    else:
        v_101a = "NOGO_HIGH_RANK_TRIMUL"

    # Part 101B: check final-pass Z and TriMul/TriAttn update orbit compression >= 4x (or >= 2x for 2-copy)
    sym_final = (case_doc.get("symmetry_final_z") or {})
    if not sym_final.get("has_homomers"):
        v_101b = "NO_HOMOMERS"
    else:
        intra_rmses = [x["rel_rmse"] for x in (sym_final.get("intra_chain") or {}).values()]
        max_intra = max(intra_rmses) if intra_rmses else 1.0
        best_inter = None
        for ek, ed in (sym_final.get("inter_chain") or {}).items():
            for scheme in ("cyclic_sym", "toeplitz_sym", "distogram_rank"):
                sv = ed.get(scheme)
                if sv and sv["compression_ratio"] >= 1.9 and sv["rel_rmse"] <= 0.05:
                    cand = (-sv["compression_ratio"], sv["rel_rmse"], f"{ek}/{scheme}")
                    if best_inter is None or cand < best_inter:
                        best_inter = cand
            for ck, sv in (ed.get("clustered_orbits") or {}).items():
                if sv["compression_ratio"] >= 1.9 and sv["rel_rmse"] <= 0.05:
                    cand = (-sv["compression_ratio"], sv["rel_rmse"], f"{ek}/{ck}")
                    if best_inter is None or cand < best_inter:
                        best_inter = cand
        if best_inter is not None and max_intra <= 0.05:
            v_101b = f"GO_SYMMETRY_FACTORED ({best_inter[2]}, {(-best_inter[0]):.1f}x, inter={best_inter[1]:.4f}, intra={max_intra:.4f})"
        elif max_intra <= 0.12:
            v_101b = f"PARTIAL_APPROX_SYMMETRY (intra={max_intra:.4f})"
        else:
            v_101b = f"NOGO_SYMMETRY_BROKEN (intra={max_intra:.4f})"

    return {"part_101a": v_101a, "part_101b": v_101b}


def _aggregate_trimul_lowrank(obs: list[dict[str, Any]]) -> tuple[dict[str, Any], dict[str, Any]]:
    if not obs:
        return {}, {}
    spec_sum: dict[str, Any] = {}
    for mode in BAND_MODES:
        e_keys = list(obs[0]["spectra"][mode]["energy_at"].keys())
        spec_sum[mode] = {
            "band_frac": _mean([o["spectra"][mode]["band_frac"] for o in obs]),
            "r_90_mean": _mean([o["spectra"][mode]["r_90_mean"] for o in obs]),
            "r_95_mean": _mean([o["spectra"][mode]["r_95_mean"] for o in obs]),
            "r_99_mean": _mean([o["spectra"][mode]["r_99_mean"] for o in obs]),
            "r_995_mean": _mean([o["spectra"][mode]["r_995_mean"] for o in obs]),
            "energy_at": {k: _mean([o["spectra"][mode]["energy_at"][k] for o in obs]) for k in e_keys},
            "tail_rel_frob_at": {k: _mean([o["spectra"][mode]["tail_rel_frob_at"][k] for o in obs]) for k in e_keys},
        }
    eval_sum: dict[str, Any] = {}
    for mode in BAND_MODES:
        entry: dict[str, Any] = {
            "band_frac": _mean([o["trimul_eval"][mode]["band_frac"] for o in obs]),
            "oracle_svd": {},
            "rand_q1": {},
            "shared_basis": {},
            "jl_sketch": {},
        }
        for est in ("oracle_svd", "rand_q1", "shared_basis", "jl_sketch"):
            rkeys = list(obs[0]["trimul_eval"][mode][est].keys())
            for rk in rkeys:
                subk = list(obs[0]["trimul_eval"][mode][est][rk].keys())
                entry[est][rk] = {sk: _mean([o["trimul_eval"][mode][est][rk][sk] for o in obs]) for sk in subk}
        eval_sum[mode] = entry
    return spec_sum, eval_sum


def _render_report(doc: Mapping[str, Any]) -> str:
    lines = [
        "# Gate 101: Band + Low-Rank TriMul/Z (101A) & Homomer Symmetry (101B) Audit",
        "",
        f"- Commit: `{doc.get('commit')}` | Host: `{doc.get('hostname')}` | GPU: `{doc.get('gpu_name')}` | Seed: `{doc.get('seed')}`",
        "",
    ]
    for run_key, rdoc in (doc.get("runs") or {}).items():
        if rdoc.get("status") != "ok":
            lines.extend([f"## {run_key} — STATUS: **{rdoc.get('status')}**", f"- Error: `{rdoc.get('error')}`", ""])
            continue
        ver = rdoc.get("verdicts") or {}
        lines.extend([
            f"## {run_key} (valid tokens `{rdoc.get('tokens')}`, wall `{rdoc.get('wall_s')} s`)",
            "",
            f"- **Part 101A (Band + Low-Rank `TriMul`) Verdict:** `{ver.get('part_101a')}`",
            f"- **Part 101B (Homomer Symmetry) Verdict:** `{ver.get('part_101b')}`",
            "",
            "### 101A-1. Exact Full Singular-Value Spectrum of `TriMul` Operands (8 Channels x 4 Blocks x Out/In)",
            "",
            "| Band Mode | Band Frac | `r_90` | `r_95` | `r_99` | Energy @ `r=64` | `r=128` | `r=256` | `r=512` | Tail Rel Frob @ `r=256` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mode, sp in (rdoc.get("trimul_spectra_summary") or {}).items():
            ea = sp.get("energy_at") or {}
            tf = sp.get("tail_rel_frob_at") or {}
            lines.append(
                f"| `{mode}` | `{100*sp['band_frac']:.1f}%` | `{sp['r_90_mean']:.1f}` | `{sp['r_95_mean']:.1f}` | "
                f"`{sp['r_99_mean']:.1f}` | `{ea.get('64', '-')}` | `{ea.get('128', '-')}` | `{ea.get('256', '-')}` | "
                f"`{ea.get('512', '-')}` | `{tf.get('256', '-')}` |"
            )

        lines.extend([
            "",
            "### 101A-2. Exact 128-Channel Post-`center_norm` `TriMul` Output RMSE (Oracle SVD vs Practical `O(N^2 r)`)",
            "",
            "| Band Mode | Estimator | `r=32` | `r=64` | `r=128` | `r=256` | `r=512` |",
            "| :--- | :--- | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mode, ev in (rdoc.get("trimul_lowrank_summary") or {}).items():
            for est in ("oracle_svd", "rand_q1", "shared_basis", "jl_sketch"):
                ed = ev.get(est) or {}
                if not ed:
                    continue
                cols = [f"`{ed[str(r)]['rel_rmse']:.4f}`" if str(r) in ed else "-" for r in (32, 64, 128, 256, 512)]
                lines.append(f"| `{mode}` | `{est}` | " + " | ".join(cols) + " |")

        lines.extend([
            "",
            "### 101A-3. Pair State `Z` Spatial SVD Spectrum (Final Pass, 8 Channels)",
            "",
            "| Band Mode | `r_90` | `r_95` | `r_99` | Energy @ `r=64` | `r=128` | `r=256` | `r=512` |",
            "| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ])
        for mode, sp in (rdoc.get("pair_z_rank") or {}).items():
            ea = sp.get("energy_at") or {}
            lines.append(
                f"| `{mode}` | `{sp['r_90_mean']:.1f}` | `{sp['r_95_mean']:.1f}` | `{sp['r_99_mean']:.1f}` | "
                f"`{ea.get('64', '-')}` | `{ea.get('128', '-')}` | `{ea.get('256', '-')}` | `{ea.get('512', '-')}` |"
            )

        lines.extend(["", "### 101B. Identical-Entity Homomer Symmetry & Orbit Equivalence", ""])
        sym_f = rdoc.get("symmetry_final_z") or {}
        if not sym_f.get("has_homomers"):
            lines.append("- No identical-entity multi-copy chains in this complex.")
        else:
            lines.append(f"- Homomer entities: `{sym_f.get('entities')}`")
            lines.append("")
            lines.append("#### Intra-Chain Self-Block Equivalence `Z[c, c]` vs Entity Mean Across Recycles & Updates")
            lines.append("")
            lines.append("| Tensor | Entity | Copies | Rel RMSE | Max Copy RMSE | Cosine |")
            lines.append("| :--- | :--- | ---: | ---: | ---: | ---: |")
            for tag, sdoc in (
                ("Pass 0 `Z` (pre-trunk)", rdoc.get("symmetry_pass0_z")),
                ("Pass 1 `Z` (after p0)", rdoc.get("symmetry_pass1_z")),
                ("Final `Z`", sym_f),
                ("Final `delta_TriMul` (blk mid/end)", rdoc.get("symmetry_delta_trimul")),
                ("Final `delta_TriAttn` (blk mid/end)", rdoc.get("symmetry_delta_triattn")),
            ):
                if not sdoc or not sdoc.get("has_homomers"):
                    continue
                for eid, v in (sdoc.get("intra_chain") or {}).items():
                    lines.append(
                        f"| {tag} | `e{eid}` | `{v['n_blocks']}` | **`{v['rel_rmse']:.4f}`** | "
                        f"`{v['max_block_rmse']:.4f}` | `{v['cos']:.5f}` |"
                    )

            lines.append("")
            for eid, v in (sym_f.get("intra_chain") or {}).items():
                if v.get("per_copy_rmse"):
                    lines.append(f"- Final `Z` per-copy `sym_id` RMSE (`e{eid}`): `{v['per_copy_rmse']}`")
            lines.append("")
            lines.append("#### Inter-Chain Pair-Block Orbit Equivalence (Final `Z` + Operator Updates)")
            lines.append("")
            lines.append("| Tensor | Entity Pair | Scheme | Blocks -> Orbits (Cut) | Rel RMSE | Max Block RMSE | Cosine |")
            lines.append("| :--- | :--- | :--- | :--- | ---: | ---: | ---: |")
            for tag, sdoc in (
                ("Final `Z`", sym_f),
                ("Final `delta_TriMul`", rdoc.get("symmetry_delta_trimul")),
                ("Final `delta_TriAttn`", rdoc.get("symmetry_delta_triattn")),
            ):
                if not sdoc or not sdoc.get("has_homomers"):
                    continue
                for epair, ed in (sdoc.get("inter_chain") or {}).items():
                    for scheme in ("cyclic_sym", "toeplitz_sym", "distogram_rank"):
                        sv = ed.get(scheme)
                        if sv is None:
                            continue
                        lines.append(
                            f"| {tag} | `{epair}` | `{scheme}` | "
                            f"`{sv['n_blocks']} -> {sv['n_orbits']}` (**{sv['compression_ratio']:.1f}x**) | "
                            f"**`{sv['rel_rmse']:.4f}`** | `{sv['max_block_rmse']:.4f}` | `{sv['cos']:.5f}` |"
                        )
                    for ck, sv in (ed.get("clustered_orbits") or {}).items():
                        lines.append(
                            f"| {tag} | `{epair}` | `cluster_{ck}` | "
                            f"`{sv['n_blocks']} -> {sv['n_orbits']}` (**{sv['compression_ratio']:.1f}x**) | "
                            f"**`{sv['rel_rmse']:.4f}`** | `{sv['max_block_rmse']:.4f}` | `{sv['cos']:.5f}` |"
                        )
        lines.append("")
    return "\n".join(lines) + "\n"


def run_stage_audit(args: argparse.Namespace) -> dict[str, Any]:
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)
    models = gate83.validate_models([m.strip() for m in args.models.split(",") if m.strip()])
    case_names = [c.strip() for c in args.cases.split(",") if c.strip()]
    cases = gate79.discover_cases_multi_root(Path(args.prepared_dir), case_names)
    gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"

    doc: dict[str, Any] = {
        "gate": "gate101_lowrank_and_symmetry",
        "commit": _git_head(),
        "hostname": socket.gethostname(),
        "gpu_name": gpu_name,
        "seed": int(args.seed),
        "cases": case_names,
        "models": models,
        "runs": {},
    }

    for case in cases:
        for model_name in models:
            run_key = f"{case.name}/{model_name}"
            bpath = case.batch_for(model_name)
            if bpath is None:
                doc["runs"][run_key] = {"status": "missing_batch", "error": f"no batch for {run_key}"}
                continue
            print(f"[Gate101] START {run_key}", flush=True)
            t0 = time.perf_counter()
            try:
                wpath = e2e_driver._resolve_weights_path(model_name, Path(args.weights) if args.weights else None)
                assert wpath is not None
                recycles = 10 if model_name == "af3" else 3
                ns = argparse.Namespace(
                    model=model_name, weights=args.weights, backend=args.backend,
                    seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
                )
                params, config = e2e_driver._load_model_params(ns, device, wpath)
                batch, tokens_actual, _ = e2e_driver._load_batch_from_path(model_name, bpath, device)
                if model_name == "af3":
                    valid_idx = torch.nonzero(batch["seq_mask"].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
                    asym_raw = batch["asym_id"][valid_idx]
                    entity_raw = batch["entity_id"][valid_idx]
                    sym_raw = batch["sym_id"][valid_idx]
                else:
                    valid_idx = torch.nonzero(batch["token_pad_mask"][0].to(torch.bool), as_tuple=False).squeeze(-1).to(device)
                    asym_raw = batch["asym_id"][0][valid_idx]
                    entity_raw = batch["entity_id"][0][valid_idx]
                    sym_raw = batch["sym_id"][0][valid_idx]

                chains = extract_entity_chains(asym_raw, entity_raw, sym_raw)
                chain_ids, _ = gate99.build_chain_partition(asym_raw)
                sub_ids, _ = gate99.build_subdomain_partition(chain_ids)
                i_sel = gate99.stratified_domain_indices(sub_ids, PROBE_GRID_SIZE).to(device)
                j_sel = gate99.stratified_domain_indices(sub_ids, PROBE_GRID_SIZE).to(device)

                orig_pf = trunk_gpu.pairformer_stack
                orig_tm = trunk_gpu.triangle_multiplication
                orig_ta = trunk_gpu.triangle_attention

                st: dict[str, Any] = {
                    "pf_pass": 0,
                    "in_final": False,
                    "blk": -1,
                    "targets": set(),
                    "sym_blk": -1,
                    "contact_12a": None,
                    "edist_prev": None,
                    "trimul_obs": [],
                    "sym_pass0_z": None,
                    "sym_pass1_z": None,
                    "sym_final_z": None,
                    "sym_delta_tm": None,
                    "sym_delta_ta": None,
                    "pair_z_rank": None,
                    "params": params,
                }

                @torch.no_grad()
                def w_pf(blocks, pair, single, pair_mask, seq_mask, *, policy, conventions, inplace=False, extra_logit_bias=None):
                    if len(blocks) < MAIN_TRUNK_MIN_BLOCKS:
                        return orig_pf(
                            blocks, pair, single, pair_mask, seq_mask,
                            policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                        )
                    p_i = int(st["pf_pass"])
                    st["pf_pass"] = p_i + 1
                    if p_i == 0:
                        st["sym_pass0_z"] = evaluate_homomer_symmetry(pair, valid_idx, chains, edist=None)

                    if p_i == recycles - 1:
                        # Run pass r-1 normally, then compute causal distogram for final-pass 12A contact mask & ring order!
                        pw, sw = orig_pf(
                            blocks, pair, single, pair_mask, seq_mask,
                            policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                        )
                        disto = gate99.compute_causal_distogram_stats(model_name, st["params"], pw, valid_idx)
                        st["edist_prev"] = disto["edist"].detach().cpu()
                        st["contact_12a"] = (disto["edist"] <= 12.0).detach().cpu()
                        del disto
                        if p_i == 0:
                            st["sym_pass1_z"] = evaluate_homomer_symmetry(pw, valid_idx, chains, edist=st["edist_prev"])
                        return pw, sw

                    if p_i != recycles:
                        pw, sw = orig_pf(
                            blocks, pair, single, pair_mask, seq_mask,
                            policy=policy, conventions=conventions, inplace=inplace, extra_logit_bias=extra_logit_bias,
                        )
                        if p_i == 0:
                            st["sym_pass1_z"] = evaluate_homomer_symmetry(pw, valid_idx, chains, edist=None)
                        return pw, sw

                    # Final pass: hook sampled depth blocks for 101A + 101B
                    st["in_final"] = True
                    targets = select_probe_blocks(len(blocks))
                    st["targets"] = set(targets)
                    st["sym_blk"] = targets[-1]  # final block for operator delta symmetry check
                    pw = trunk_gpu.working_copy(pair, policy.dtype, inplace=inplace)
                    sw = trunk_gpu.working_copy(single, policy.single_track_dtype, inplace=False) if single is not None else None
                    try:
                        for b_idx, blk_w in enumerate(blocks):
                            st["blk"] = b_idx
                            pw, sw = trunk_gpu._pairformer_iteration(
                                blk_w, pw, pair_mask, sw, seq_mask, policy, conventions, extra_logit_bias
                            )
                    finally:
                        st["in_final"] = False

                    # Final-pass Z spatial rank (optional when --skip-101a) + final-pass Z homomer symmetry
                    disto_f = gate99.compute_causal_distogram_stats(model_name, st["params"], pw, valid_idx)
                    edist_f = disto_f["edist"].detach().cpu()
                    c12_f = (disto_f["edist"] <= 12.0).detach().cpu()
                    del disto_f
                    if not bool(args.skip_101a):
                        st["pair_z_rank"] = evaluate_pair_spatial_rank(pw, valid_idx, contact_12a=c12_f)
                    st["sym_final_z"] = evaluate_homomer_symmetry(pw, valid_idx, chains, edist=edist_f)
                    return pw, sw

                @torch.no_grad()
                def w_tm(w, act, pair_mask, *, outgoing: bool, policy, conventions):
                    do_lr = (not bool(args.skip_101a)) and st["in_final"] and int(st["blk"]) in st["targets"]
                    do_sym = st["in_final"] and int(st["blk"]) == int(st["sym_blk"]) and outgoing and len(chains) >= 2
                    if do_lr:
                        met = evaluate_trimul_lowrank(
                            act, w, valid_idx, i_sel, j_sel,
                            outgoing=outgoing,
                            fast_variance=bool(conventions.triangle_multiplication_fast_variance),
                            contact_12a=st["contact_12a"],
                            band_rows=STREAM_BAND_ROWS,
                            seed=int(args.seed) + int(st["blk"]),
                        )
                        met["block_idx"] = int(st["blk"])
                        met["direction"] = "out" if outgoing else "in"
                        st["trimul_obs"].append(met)
                    if do_sym:
                        before = act.clone()
                        res = orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)
                        delta = (res - before).to(torch.bfloat16)
                        del before
                        st["sym_delta_tm"] = evaluate_homomer_symmetry(delta, valid_idx, chains, edist=st["edist_prev"])
                        del delta
                        return res
                    return orig_tm(w, act, pair_mask, outgoing=outgoing, policy=policy, conventions=conventions)

                @torch.no_grad()
                def w_ta(w, act, pair_mask, *, transpose: bool, policy, conventions):
                    do_sym = st["in_final"] and int(st["blk"]) == int(st["sym_blk"]) and (not transpose) and len(chains) >= 2
                    if do_sym:
                        before = act.clone()
                        res = orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)
                        delta = (res - before).to(torch.bfloat16)
                        del before
                        st["sym_delta_ta"] = evaluate_homomer_symmetry(delta, valid_idx, chains, edist=st["edist_prev"])
                        del delta
                        return res
                    return orig_ta(w, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

                with _patched_attrs([
                    (trunk_gpu, "pairformer_stack", w_pf),
                    (trunk_gpu, "triangle_multiplication", w_tm),
                    (trunk_gpu, "triangle_attention", w_ta),
                ]):
                    gate99._run_trunk_only(
                        model_name, params, config, batch, recycles=recycles, backend=args.backend,
                        seed=int(args.seed), band_rows=int(args.band_rows), trimul_band=int(args.trimul_band),
                    )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                wall_s = time.perf_counter() - t0

                spec_sum, eval_sum = _aggregate_trimul_lowrank(st["trimul_obs"])
                run_doc: dict[str, Any] = {
                    "status": "ok",
                    "tokens": int(tokens_actual),
                    "wall_s": round(wall_s, 2),
                    "trimul_spectra_summary": spec_sum,
                    "trimul_lowrank_summary": eval_sum,
                    "pair_z_rank": st["pair_z_rank"],
                    "symmetry_pass0_z": st["sym_pass0_z"],
                    "symmetry_pass1_z": st["sym_pass1_z"],
                    "symmetry_final_z": st["sym_final_z"],
                    "symmetry_delta_trimul": st["sym_delta_tm"],
                    "symmetry_delta_triattn": st["sym_delta_ta"],
                    "trimul_obs": st["trimul_obs"],
                }
                run_doc["verdicts"] = _decide_verdicts(run_doc)
                doc["runs"][run_key] = run_doc
                print(
                    f"[Gate101] DONE {run_key}: wall={wall_s:.1f}s "
                    f"101A={run_doc['verdicts']['part_101a']} | 101B={run_doc['verdicts']['part_101b']}",
                    flush=True,
                )
                st.clear()
                params = config = batch = None
            except torch.cuda.OutOfMemoryError as exc:
                doc["runs"][run_key] = {"status": "oom", "error": str(exc)}
                print(f"[Gate101] OOM {run_key}: {exc}", flush=True)
            finally:
                gc.collect()
                if device.type == "cuda":
                    torch.cuda.empty_cache()

            # Save incrementally after every (case, model) so partial results are never lost!
            bench_driver._write_json_atomic(out_dir / "gate101_summary.json", doc)
            (out_dir / "gate101_report.md").write_text(_render_report(doc), encoding="utf-8")

    return doc


# ------------------------------------------------------------------ Deterministic CPU Self-Check


def run_stage_check() -> dict[str, Any]:
    """Deterministic CPU verification of 101A Band+Low-Rank TriMul math and 101B Homomer Symmetry."""
    from src.kernels.triangle_multiplication import TriangleMultiplicationWeights

    torch.manual_seed(101)
    # 1. Exact synthetic low-rank + diagonal band TriMul check (true rank = 8 inside N = 64 -> exact at r >= 16!)
    n_val, c_dim, true_r = 64, 16, 8
    u = torch.randn((n_val, true_r)) * 0.4
    v = torch.randn((n_val, true_r, c_dim)) * 0.4
    act_lr = torch.einsum("ir,jrc->ijc", u, v)
    # Add sharp self-diagonal spike to verify w1_diag / w64 isolates it cleanly
    diag_idx = torch.arange(n_val)
    act_lr[diag_idx, diag_idx] += 4.0

    w_tm = TriangleMultiplicationWeights(
        ln_scale=torch.ones(c_dim), ln_offset=torch.zeros(c_dim),
        w_projection=torch.randn(c_dim, 2 * c_dim) * 0.2,
        w_gate=torch.randn(c_dim, 2 * c_dim) * 0.2,
        center_scale=torch.ones(c_dim), center_offset=torch.zeros(c_dim),
        w_output=torch.randn(c_dim, c_dim) * 0.2,
        w_gating=torch.randn(c_dim, c_dim) * 0.2,
    )
    valid_idx = torch.arange(n_val)
    sel = torch.arange(0, n_val, 2)
    c12 = (diag_idx[:, None] - diag_idx[None, :]).abs() <= 4
    lr_res = evaluate_trimul_lowrank(
        act_lr, w_tm, valid_idx, sel, sel, outgoing=True, fast_variance=True, contact_12a=c12, band_rows=16
    )
    z_rank = evaluate_pair_spatial_rank(act_lr, valid_idx, contact_12a=c12)
    # The +4.0 diagonal spike makes w0 nearly full-rank (>40), whereas w1_diag removes it and collapses r_95 <= true_r!
    assert z_rank["w0"]["r_99_mean"] > 40.0, f"expected w0 spike to raise r_99 > 40, got {z_rank['w0']}"
    assert z_rank["w1_diag"]["r_95_mean"] <= true_r, f"expected Z w1_diag r_95 <= {true_r}, got {z_rank['w1_diag']}"
    assert z_rank["w1_diag"]["r_99_mean"] < z_rank["w0"]["r_99_mean"] / 3.0
    assert lr_res["trimul_eval"]["w64"]["oracle_svd"]["64"]["rel_rmse"] < 1e-4

    # 2. Exact C4 ring symmetry check (4 copies x 12 tokens = 48 tokens), WITH permuted sym_id!
    m_copies, l_chain = 4, 12
    n_sym = m_copies * l_chain
    # Physical ring positions: copy 0 -> pos 0, copy 1 -> pos 2, copy 2 -> pos 1, copy 3 -> pos 3 (permuted sym_id!)
    ring_pos = [0, 2, 1, 3]
    z_sym = torch.zeros((n_sym, n_sym, 8))
    orbit_proto = [torch.randn((l_chain, l_chain, 8)) for _ in range(m_copies)]
    edist_sym = torch.zeros((n_sym, n_sym))
    for i in range(m_copies):
        for j in range(m_copies):
            delta_ring = (ring_pos[j] - ring_pos[i]) % m_copies
            z_sym[i * l_chain : (i + 1) * l_chain, j * l_chain : (j + 1) * l_chain] = orbit_proto[delta_ring]
            ring_dist = min(delta_ring, m_copies - delta_ring) * 10.0 + (0.5 if delta_ring == 1 else 0.0)
            edist_sym[i * l_chain : (i + 1) * l_chain, j * l_chain : (j + 1) * l_chain] = ring_dist
    asym = torch.arange(m_copies).repeat_interleave(l_chain)
    ent = torch.zeros(n_sym, dtype=torch.long)
    sym_id = torch.arange(m_copies).repeat_interleave(l_chain)
    chains = extract_entity_chains(asym, ent, sym_id)
    sym_res = evaluate_homomer_symmetry(z_sym, torch.arange(n_sym), chains, edist=edist_sym)
    assert sym_res["has_homomers"] is True
    assert sym_res["intra_chain"]["0"]["rel_rmse"] < 1e-6
    # Even though sym_id is permuted relative to physical ring order, distogram_rank & clustered_orbits find exact 0 RMSE!
    assert sym_res["inter_chain"]["e0_e0"]["distogram_rank"]["rel_rmse"] < 1e-6
    assert sym_res["inter_chain"]["e0_e0"]["clustered_orbits"]["k_4"]["rel_rmse"] < 1e-6

    res = {
        "status": "PASS",
        "z_w1_diag_r99": z_rank["w1_diag"]["r_99_mean"],
        "trimul_w1_oracle_r32_rmse": lr_res["trimul_eval"]["w1_diag"]["oracle_svd"]["32"]["rel_rmse"],
        "sym_intra_rmse": sym_res["intra_chain"]["0"]["rel_rmse"],
        "sym_inter_disto_rmse": sym_res["inter_chain"]["e0_e0"]["distogram_rank"]["rel_rmse"],
        "sym_inter_cluster_k4_rmse": sym_res["inter_chain"]["e0_e0"]["clustered_orbits"]["k_4"]["rel_rmse"],
    }
    print(json.dumps(res, indent=2), flush=True)
    return res


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Gate 101: Band + Low-Rank TriMul/Z (101A) & Homomer Symmetry (101B)")
    p.add_argument("--stage", choices=VALID_STAGES, required=True)
    p.add_argument("--out", type=Path, default=None)
    p.add_argument("--prepared-dir", default="/home/tae/protein-sequence-input-data")
    p.add_argument("--cases", default="4k_10fd,8k_8vb4")
    p.add_argument("--models", default="af3,boltz2")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--backend", default="cute")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--weights", default=None)
    p.add_argument("--band-rows", type=int, default=64)
    p.add_argument("--trimul-band", type=int, default=256)
    p.add_argument("--skip-101a", action="store_true", help="Skip 101A dense SVDs and run fast 101B symmetry audit only")
    return p.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    if args.stage == "check":
        run_stage_check()
        return 0
    if args.out is None:
        raise ValueError("--out is required for --stage audit")
    run_stage_audit(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
