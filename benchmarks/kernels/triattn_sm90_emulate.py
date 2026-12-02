"""Emulate Hopper and production Triton attention arithmetic on seeded probe inputs.

Commands: README.md. This CPU model does not prove GPU bit identity.

* M2, by chunks of 32 keys: the staged bias over the scale plus q k^T, ``min(S, -2^30)`` on a masked key and -inf
  past the end, a running max that moves only when a chunk raises it by more than ``threshold`` in exp2's domain
  (the kernel's RESCALE_LOG2), one FMA and exp2 with flush to zero, P in BF16, the row sums over that BF16 P, P V
  in float32, a multiply by the reciprocal of the row sum, and O in BF16.
* M2's changes of phase 1 (gate 21, ``triattn_sm90.M2_CHANGES``), each an arm of ``m2``. "b1", the lazy exact max:
  each thread holds 8 keys of a row's chunk, ``8 j + 2 lc + kk``, and tests their max against the running max. A
  warp's 8 rows of one row slot (queries ``8 g`` to ``8 g + 7``) share one vote, and only a vote that opens its branch
  runs today's update of the max and ``neg``. "a", the key mask in the staged bias, for a key mask of rank 1: the
  staged bias holds -2^30 in each column of a masked key, a valid row adds q k^T and applies no mask, and a padded
  row takes ``min(staged, -2^30)`` with no q k^T. ``bits_against_today`` compares an arm with today's arithmetic bit
  for bit on every row, the padded rows too.
* Phase 3's "pf", P V's finish in one test, an arm of ``m2`` on top of "b1": an open inner branch writes alpha for its
  row slot and sets a flag of the warp, a warp's 32 rows of 4 row slots. The multiplies run only in a warp with the
  flag, by the row slot's own vote, and then alpha holds 1 and the flag clears. ``stats`` counts each warp and chunk.
* Ours, by key blocks of 64: an exact running max, the row sums over float32 p, P V over BF16 p, a division, and O in
  BF16.
* The reference: ``reference_attention``'s arithmetic in float32 with AF3's "where" mask.

exp2 runs in float64 and rounds to float32, where the GPU's ex2.approx lies within 2 ulp. The sums follow the CPU's
order. So the emulation is no bit-exact model, and its errors match the measured ones to about 2e-7.

"""

from __future__ import annotations

import argparse
import json

import torch

HEADS, DIMS = 4, 32
PROJ, HD = 4 * HEADS * DIMS, HEADS * DIMS
PADDED_TOKENS = 3
FLOAT32_MIN = -3.4028234663852886e38
LOG2E = 1.4426950408889634
MASKED = -float(2 ** 30)
CHUNK, KEY_TILE, BLOCK_K = 32, 128, 64
FTZ = 2.0 ** -126
F32 = torch.float32


def _f32(x: float) -> float:
    """A Python float rounded to float32."""
    return float(torch.tensor(x, dtype=F32))


def inputs(n: int, band: int, start: int, node: str, mask_key, seed: int = 0):
    """The probe's attention case on the CPU: q, k, v ``[band, H, N, D]`` and the bias ``[H, N, N]`` in BF16 from one
    seeded generator, and AF3's swapped key mask ``[band, N]`` with the last PADDED_TOKENS tokens padded.
    ``mask_key``, a key or a slice of keys, is masked in every row too."""
    pair_mask = torch.ones((n, n), dtype=torch.bool)
    pair_mask[n - PADDED_TOKENS:] = False
    pair_mask[:, n - PADDED_TOKENS:] = False
    key_mask = pair_mask.transpose(0, 1)[start:start + band].contiguous()
    if mask_key is not None:
        key_mask[:, mask_key] = False
    g = torch.Generator().manual_seed(seed)
    shape = (band, n, PROJ) if node == "start" else (n, band, PROJ)
    proj = torch.randn(shape, generator=g).to(torch.bfloat16)
    bias = torch.randn((HEADS, n, n), generator=g).to(torch.bfloat16)

    def by_head(t):
        t = t.unflatten(-1, (HEADS, DIMS))
        return t.permute(0, 2, 1, 3) if node == "start" else t.permute(1, 2, 0, 3)

    q, k, v = (by_head(proj[..., i * HD:(i + 1) * HD]) for i in range(3))
    return q, k, v, bias, key_mask


def reference(qf, kf, vf, biasf, keep, scale):
    logits = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * scale + biasf[None]
    logits = logits.masked_fill(~keep[:, None, None, :], FLOAT32_MIN)
    return torch.einsum("bhqk,bhkd->bhqd", torch.softmax(logits, dim=-1), vf)


def _exp2(x):
    """exp2 of a float32 tensor, in float64, rounded to float32."""
    return torch.exp2(x.double()).float()


def ours(qf, kf, vf, biasf, keep, scale):
    """Our Triton kernel's arithmetic: O in BF16 and O before its rounding."""
    n = kf.shape[2]
    qk_scale = _f32(_f32(scale) * _f32(LOG2E))
    s = (torch.einsum("bhqd,bhkd->bhqk", qf, kf).double() * qk_scale + (biasf * _f32(LOG2E))[None].double()).float()
    s = torch.where(keep[:, None, None, :], s, torch.tensor(FLOAT32_MIN, dtype=F32))
    m_i = torch.full(s.shape[:-1], float("-inf"), dtype=F32)
    l_i = torch.zeros(s.shape[:-1], dtype=F32)
    acc = torch.zeros(s.shape[:-1] + (DIMS,), dtype=F32)
    for k0 in range(0, n, BLOCK_K):
        sb = s[..., k0:k0 + BLOCK_K]
        m_new = torch.maximum(m_i, sb.amax(-1))
        p = _exp2(sb - m_new[..., None])
        alpha = _exp2(m_i - m_new)
        l_i = l_i * alpha + p.sum(-1)
        acc = acc * alpha[..., None] + torch.einsum("bhqk,bhkd->bhqd", p.to(torch.bfloat16).float(),
                                                    vf[:, :, k0:k0 + BLOCK_K])
        m_i = m_new
    pre = acc / l_i[..., None]
    return pre.to(torch.bfloat16).float(), pre


def warp_votes(test):
    """The vote of each warp's row slot: ``test [..., q]`` of each row to the any of its 8 rows, queries ``8 g`` to
    ``8 g + 7``, back on each row. The rows past the last query are absent: they could only open more branches."""
    q = test.shape[-1]
    padded = torch.zeros(test.shape[:-1] + (-(-q // 8) * 8,), dtype=torch.bool)
    padded[..., :q] = test
    return padded.unflatten(-1, (-1, 8)).any(-1).repeat_interleave(8, dim=-1)[..., :q]


def scores(qf, kf, biasf, keep, scale, changes=(), key_valid=None):
    """M2's S of each row, head, query and key before its softmax: the staged bias over the scale plus q k^T, with the
    mask by key bits or, with change A, in the staged bias, and -inf for each key past the end."""
    n = kf.shape[2]
    n_pad = -(-n // KEY_TILE) * KEY_TILE
    if "a" in changes:
        staged = (biasf * _f32(1.0 / _f32(scale))).masked_fill(~key_valid, MASKED)[None]
        valid = keep.any(-1)[:, None, None, None]    # the row's flag
        s = torch.where(valid, staged + torch.einsum("bhqd,bhkd->bhqk", qf, kf),
                        torch.clamp(staged, max=MASKED).expand(qf.shape[0], -1, -1, -1))
    else:
        s = biasf[None] * _f32(1.0 / _f32(scale)) + torch.einsum("bhqd,bhkd->bhqk", qf, kf)   # stage_bias, q k^T
        s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
    if n_pad > n:    # keys past the end: the staged bias's -inf
        s = torch.cat([s, torch.full(s.shape[:-1] + (n_pad - n,), float("-inf"), dtype=F32)], dim=-1)
    return s


def warp_flags(wrote):
    """Change PF's flag of each warp: ``wrote [..., q]`` of each row to the any of its warp's rows, ``[..., warps]``,
    with each row's warp. A warp's row slots differ in the half and in i, so warp ``w4`` of a tile of 128 queries holds
    queries ``16 w4`` to ``16 w4 + 15`` of each half of 64 (the kernel's ``write_scores``). The rows past the last query
    are absent, as in ``warp_votes``."""
    q = torch.arange(wrote.shape[-1])
    warp = q // 128 * 4 + (q % 64) // 16
    count = torch.zeros(wrote.shape[:-1] + (int(warp.max()) + 1,), dtype=torch.int32)
    return count.index_add_(-1, warp, wrote.to(torch.int32)) > 0, warp


def m2(qf, kf, vf, biasf, keep, scale, *, threshold: float, changes=(), stats=None, key_valid=None):
    """M2's arithmetic with the rescale's ``threshold``: O in BF16 and O before its rounding. ``changes`` names the
    arms of phases 1 and 3 (the module's notes). Change A takes ``key_valid [N]``, the keys that some row of the node
    call attends. ``stats``, a dict, gets the votes of change B1: ``votes``, the row slots of each warp and chunk,
    ``fired``, those whose vote opened the branch, and ``missed``, the rows whose max today's code grows outside an
    open branch, which must stay 0. With change PF: ``flags``, the warps of each chunk, ``flagged``, those whose flag
    is set, the rate that decides PF's cut, and ``stale``, the rows that hold an alpha other than 1 in a warp without
    the flag, which must stay 0."""
    n = kf.shape[2]
    n_pad = -(-n // KEY_TILE) * KEY_TILE
    c = _f32(scale * LOG2E)
    s = scores(qf, kf, biasf, keep, scale, changes, key_valid)
    if n_pad > n:    # keys past the end: V filled with zeros by TMA
        vf = torch.cat([vf, torch.zeros(vf.shape[:2] + (n_pad - n, DIMS), dtype=F32)], dim=2)
    m_run = torch.full(s.shape[:-1], float("-inf"), dtype=F32)
    acc_o = torch.zeros(s.shape[:-1] + (DIMS,), dtype=F32)
    acc_l = torch.zeros(s.shape[:-1], dtype=F32)
    neg = torch.zeros_like(m_run)    # change B1 keeps neg: 0 at the start of a tile, today's value at m = -inf
    stats = {} if stats is None else stats
    stats.update(votes=0, fired=0, missed=0, flags=0, flagged=0, stale=0)
    for c0 in range(0, n_pad, CHUNK):
        sc = s[..., c0:c0 + CHUNK]
        old, new = m_run, torch.maximum(m_run, sc.amax(-1))
        grow = (new - old) * c > threshold    # NaN when both are -inf: no growth
        if "b1" in changes:
            # each thread's max of its 8 keys (the 7-FMNMX tree), one FSETP against the running max, one vote
            local = sc.unflatten(-1, (4, 4, 2)).amax(dim=(-3, -1))    # [..., q, lc]: keys 8 j + 2 lc + kk
            fire = warp_votes((local > old[..., None]).any(-1))
            stats["votes"] += fire[..., ::8].numel()    # the first row of each warp's 8 stands for its vote
            stats["fired"] += int(fire[..., ::8].sum())
            stats["missed"] += int((grow & ~fire).sum())
            grow = grow & fire    # only an open branch runs today's update
        alpha = torch.where(grow, _exp2((old - new) * c), torch.ones_like(old))
        m_run = torch.where(grow, new, old)
        if "pf" in changes:
            wrote = warp_votes(grow)    # the inner branch: every row of the slot writes its alpha, 1 where it stays
            alpha_run = torch.where(wrote, alpha, torch.ones_like(alpha))
            flags, warp = warp_flags(wrote)
            flag = flags[..., warp]
            stats["flags"] += flags.numel()
            stats["flagged"] += int(flags.sum())
            stats["stale"] += int(((alpha_run != 1.0) & ~flag).sum())
            opened = warp_votes(alpha_run != 1.0) & flag    # today's 4 votes, in a warp with the flag only
            acc_o = torch.where(opened[..., None], acc_o * alpha_run[..., None], acc_o)
            acc_l = torch.where(opened, acc_l * alpha_run, acc_l)
        else:
            acc_o, acc_l = acc_o * alpha[..., None], acc_l * alpha
        today = torch.where(m_run == float("-inf"), torch.zeros_like(m_run), -m_run * c)
        neg = torch.where(fire, today, neg) if "b1" in changes else today
        p = _exp2((sc.double() * c + neg.double()[..., None]).float())    # one FMA, then ex2
        p = torch.where(p < FTZ, torch.zeros_like(p), p).to(torch.bfloat16).float()
        acc_o = acc_o + torch.einsum("bhqk,bhkd->bhqd", p, vf[:, :, c0:c0 + CHUNK])
        acc_l = acc_l + p.sum(-1)
    pre = acc_o * (1.0 / acc_l)[..., None]
    return pre.to(torch.bfloat16).float(), pre


def case_ratios(n: int, band: int, start: int, node: str, mask_key: int | None, thresholds, seed: int = 0) -> dict:
    """Job C4b's band check emulated: the largest absolute difference of ours and of M2 at each threshold from the
    float32 reference, over the valid rows and query tokens, 8 rows at a time. Returns ours' and each threshold's
    difference and its ratio to ours."""
    q, k, v, bias, key_mask = inputs(n, band, start, node, mask_key, seed)
    scale, biasf = DIMS ** -0.5, bias.float()
    valid = [r for r in range(band) if start + r < n - PADDED_TOKENS]
    queries = slice(0, n - PADDED_TOKENS)
    diffs = {"ours": 0.0, **{t: 0.0 for t in thresholds}}
    for r0 in range(0, len(valid), 8):
        rows = valid[r0:r0 + 8]
        qf, kf, vf, keep = q[rows].float(), k[rows].float(), v[rows].float(), key_mask[rows]
        ref = reference(qf, kf, vf, biasf, keep, scale)
        outs = {"ours": ours(qf, kf, vf, biasf, keep, scale)[0],
                **{t: m2(qf, kf, vf, biasf, keep, scale, threshold=t)[0] for t in thresholds}}
        for name, o in outs.items():
            diffs[name] = max(diffs[name], float((o - ref)[:, :, queries].abs().max()))
    return {"ours": diffs["ours"], **{f"m2_t{t:g}": diffs[t] for t in thresholds},
            **{f"ratio_t{t:g}": diffs[t] / diffs["ours"] for t in thresholds}}


def bits_against_today(n: int, band: int, start: int, node: str, mask_key: int | None, changes, *,
                       threshold: float = 0.0, seed: int = 0) -> dict:
    """An arm of phases 1 or 3 against today's arithmetic on every row of the case, the padded rows too, 8 rows at a
    time: ``equal`` when O before its rounding has the same bits in both, and the votes and flags (``m2``'s stats)."""
    q, k, v, bias, key_mask = inputs(n, band, start, node, mask_key, seed)
    scale, biasf = DIMS ** -0.5, bias.float()
    row_valid, key_valid = key_mask.any(dim=1), key_mask.any(dim=0)
    if "a" in changes and not torch.equal(key_mask, row_valid[:, None] & key_valid[None, :]):
        raise ValueError(f"change A folds a key mask of rank 1 only, and case {(n, band, start, node)} has none")
    rec = {"equal": True, "votes": 0, "fired": 0, "missed": 0, "flags": 0, "flagged": 0, "stale": 0}
    for r0 in range(0, band, 8):
        rows = slice(r0, min(r0 + 8, band))
        args = (q[rows].float(), k[rows].float(), v[rows].float(), biasf, key_mask[rows], scale)
        stats = {}
        today = m2(*args, threshold=threshold)[1]
        arm = m2(*args, threshold=threshold, changes=changes, stats=stats, key_valid=key_valid)[1]
        rec["equal"] = rec["equal"] and torch.equal(today.view(torch.int32), arm.view(torch.int32))
        for key in ("votes", "fired", "missed", "flags", "flagged", "stale"):
            rec[key] += stats[key]
    return rec


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--thresholds", type=float, nargs="+", default=[0.0])
    ap.add_argument("--changes", nargs="+", default=None,
                    help="compare these changes of phases 1 and 3 with today's arithmetic, bit for bit "
                         "(bits_against_today)")
    ap.add_argument("--case", type=str, nargs=5, action="append", metavar=("N", "BAND", "START", "NODE", "MASK_KEY"),
                    help="one case, MASK_KEY none for none; default: job C4b's output cases")
    args = ap.parse_args(argv)
    torch.set_num_threads(8)
    cases = [(int(n), int(b), int(s), node, None if m == "none" else int(m)) for n, b, s, node, m in args.case or []]
    if not cases:
        from tests.core.kernels.test_triattn_sm90 import OUTPUT_CASES, TAIL_CASES
        cases = list(OUTPUT_CASES) + [(*case, 200) for case in TAIL_CASES]
    for case in cases:
        rec = (bits_against_today(*case, args.changes) if args.changes is not None
               else case_ratios(*case, args.thresholds))
        print(json.dumps({"case": case, **rec}), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
