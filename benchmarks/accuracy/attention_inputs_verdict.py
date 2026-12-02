"""Judge attention arithmetic, sparse bias slots and slow paths on recorded input cells.

M2 emulates the kept kernel at rescale threshold zero, including BF16 P and output rounding.
The reference uses float32 attention on the same BF16 inputs. Each vector spans one valid
query's H D output channels; rule 5 bounds each cell's worst-error ratio by 1.25.
Chunk, tile and slot sizes come from the record, and padded groups keep the kernel's warp map.
Arms, agreement rules and output files: benchmarks/accuracy/README-numerical.md.
"""

from __future__ import annotations

import argparse
import csv
import functools
import json
import math
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from benchmarks.accuracy.operation_error import per_vector_errors
from benchmarks.run.update_margin_probe import NODES, bf16_from_bits

__all__ = ["ARMS", "SLOW_VARIANTS", "exp2_fit", "m2", "read_cell", "reference", "scores", "slow_path_counts",
           "verdicts", "vote_status"]

F32 = torch.float32
FLOAT32_MIN = -3.4028234663852886e38
LOG2E = 1.4426950408889634
MASKED = -float(2 ** 30)
FTZ = 2.0 ** -126
E4M3_MAX = 448.0
TAU_IMPORTANCE = 8 * math.log(2)  # 5.55: a weight ratio of 2^-8
TIERS = {"tiers_d1": (8 * math.log(2), 1), "tiers_d2": (3 * math.log(2), 2)}  # tau 5.55 and 2.08
ARMS = ("kept", "tiers_d1", "tiers_d2", "fp8_every_slot", "fp8_unimportant_slots")
EARLIER_ARM = "fp8_earlier_map_slots"  # the FP8 bias on the slots that the first dumped pass marks, at later passes
SLOW_TAUS = (1.0, 2.0, 3.0)
SLOW_VARIANTS = tuple((vote, update, tau) for tau in SLOW_TAUS for vote in ("slot", "warp")
                      for update in ("0", "tau"))
RULE5_BOUND = 1.25
LEVER_2C_SHARE, LEVER_2C_AGREEMENT = 0.25, 0.95
# the predictions' ranges, refuted outside (gate 32, "Predictions")
P8_WORST, P8_MEDIAN, P9_WORST = (1.2, 5.0), (1.00, 1.30), (1.00, 1.10)
P10_EVERY, P10_UNIMPORTANT = (10.0, 60.0), (1.0, 2.0)
P11_SHARE, P12_PASSES, P12_LAYERS = (0.00, 0.10), (0.80, 0.98), (0.30, 0.70)
# P19's ranges by vote, for the update at 0 only; the other variants are context (gate 32's P19,
# 32-own-kernel-step2-gate.md:348 on branch kernel-step2-gate)
P19_SHARE = {("slot", "0", 3.0): (0.02, 0.12), ("slot", "0", 2.0): (0.05, 0.20), ("slot", "0", 1.0): (0.12, 0.35),
             ("warp", "0", 3.0): (0.06, 0.25), ("warp", "0", 2.0): (0.12, 0.40), ("warp", "0", 1.0): (0.30, 0.65)}
# decision rule 8a (32-own-kernel-step2-gate.md:107 on branch kernel-step2-gate): B6b starts only for a variant whose
# real share lies at or below its bar, at tau 2 or 3, with the update at 0 as the chain fix builds it
RULE8A_BAR = {"slot": 0.092, "warp": 0.137}
RULE8A_TAUS = (2.0, 3.0)


def _f32(x: float) -> float:
    return float(torch.tensor(x, dtype=F32))


def slow_name(vote, update, tau):
    return f"slow_{vote}_update-{update}_t{tau:g}"


# ------------------------------------------------------------------ M2's arithmetic and the arms


@functools.lru_cache(maxsize=None)
def exp2_fit(degree, grid=20001, iterations=400):
    """The float32 coefficients ``c_1 .. c_degree`` of ``1 + sum c_k f^k``, Lawson's minimax fit of ``2^f`` on
    ``[0, 1)`` in relative error, the desk's fit."""
    f = np.linspace(0.0, 1.0, grid)
    target = 2.0 ** f
    a = np.stack([f ** k for k in range(1, degree + 1)], axis=1) / target[:, None]
    b = 1.0 - 1.0 / target
    w = np.ones(grid) / grid
    for _ in range(iterations):
        sw = np.sqrt(w)
        coef, *_ = np.linalg.lstsq(a * sw[:, None], b * sw, rcond=None)
        w = w * np.abs(a @ coef - b)
        w = w / w.sum()
    return tuple(float(np.float32(c)) for c in coef)


def poly_exp2(x, degree):
    """``2^x`` of a float32 tensor by the polynomial of :func:`exp2_fit`: clamp at -127, floor, the fraction, Horner
    by FMA (float64 rounded to float32 at each step) and an exponent add, with flush to zero."""
    coef = exp2_fit(degree)
    xc = torch.clamp(x, min=-127.0)
    whole = torch.floor(xc)
    frac = (xc - whole).to(F32)
    p = torch.full_like(frac, coef[-1])
    for c in reversed(coef[:-1]):
        p = (p.double() * frac.double() + c).to(F32)
    p = (p.double() * frac.double() + 1.0).to(F32)
    out = torch.ldexp(p, whole.to(torch.int32))
    return torch.where(out < FTZ, torch.zeros_like(out), out)


def _exp2(x):
    return torch.exp2(x.double()).float()


def staged_bias(biasf, scale):
    """The bias over the scale, as the kernel stages it: ``float32(b) * float32(1 / scale)``."""
    return biasf * _f32(1.0 / _f32(scale))


def fp8_slots(staged, slot_queries, slot_keys):
    """``staged [H, N, N]`` in E4M3 with one scale for each slot of ``slot_queries`` queries by ``slot_keys`` keys,
    each slot's largest magnitude at 448, back in float32."""
    h, n, _ = staged.shape
    nq, nk = -(-n // slot_queries) * slot_queries, -(-n // slot_keys) * slot_keys
    x = F.pad(staged, (0, nk - n, 0, nq - n))
    blocks = x.view(h, nq // slot_queries, slot_queries, nk // slot_keys, slot_keys)
    s8 = blocks.abs().amax(dim=(2, 4), keepdim=True).clamp_min(1e-30) / E4M3_MAX
    q8 = (blocks / s8).to(torch.float8_e4m3fn).float() * s8
    return q8.view(h, nq, nk)[:, :n, :n].contiguous()


def scores(qk, staged, keep, key_tile):
    """M2's S ``[b, H, Q, Kp]``: the staged bias plus ``qk`` ``[b, H, Q, N]``, ``min(S, -2^30)`` on each key that
    ``keep`` ``[b, N]`` masks, and -inf for each key past the last whole key tile."""
    n = qk.shape[-1]
    s = staged[None] + qk
    s = torch.where(keep[:, None, None, :], s, torch.clamp(s, max=MASKED))
    pad = -(-n // key_tile) * key_tile - n
    return F.pad(s, (0, pad), value=float("-inf")) if pad else s


def reference(qf, kf, vf, biasf, keep, scale):
    """AF3's attention in float32: ``[b, H, Q, D]``."""
    logits = torch.einsum("bhqd,bhkd->bhqk", qf, kf) * scale + biasf[None]
    logits = logits.masked_fill(~keep[:, None, None, :], FLOAT32_MIN)
    return torch.einsum("bhqk,bhkd->bhqd", torch.softmax(logits, dim=-1), vf)


def m2(s, vf, c, chunk, cheap=None, degree=None):
    """M2's arithmetic at a rescale threshold of 0 on ``s`` of :func:`scores`: O ``[b, H, Q, D]`` in BF16, as float32.
    ``cheap`` ``[b, H, Q, Kp / chunk]`` marks the rows of each key chunk whose P comes from the polynomial of
    ``degree``."""
    kp = s.shape[-1]
    vf = F.pad(vf, (0, 0, 0, kp - vf.shape[2]))
    m_run = torch.full(s.shape[:-1], float("-inf"), dtype=F32)
    acc_o = torch.zeros(s.shape[:-1] + (vf.shape[-1],), dtype=F32)
    acc_l = torch.zeros(s.shape[:-1], dtype=F32)
    for i, c0 in enumerate(range(0, kp, chunk)):
        sc = s[..., c0:c0 + chunk]
        old, new = m_run, torch.maximum(m_run, sc.amax(-1))
        grow = (new - old) * c > 0.0  # NaN when both are -inf: no growth
        alpha = torch.where(grow, _exp2((old - new) * c), torch.ones_like(old))
        m_run = torch.where(grow, new, old)
        acc_o, acc_l = acc_o * alpha[..., None], acc_l * alpha
        neg = torch.where(m_run == float("-inf"), torch.zeros_like(m_run), -m_run * c)
        x = (sc.double() * c + neg.double()[..., None]).float()  # one FMA, then ex2
        p = _exp2(x)
        p = torch.where(p < FTZ, torch.zeros_like(p), p)
        if cheap is not None:
            p = torch.where(cheap[..., i, None], poly_exp2(x, degree), p)
        p = p.to(torch.bfloat16).float()
        acc_o = acc_o + torch.einsum("bhqk,bhkd->bhqd", p, vf[:, :, c0:c0 + chunk])
        acc_l = acc_l + p.sum(-1)
    pre = acc_o * (1.0 / acc_l)[..., None]
    return pre.to(torch.bfloat16).float()


# ------------------------------------------------------------------ importance and the slow path


def chunk_maxima(s, chunk):
    """Each query's maximum in each key chunk: ``[b, H, Q, Kp / chunk]``."""
    return s.unflatten(-1, (-1, chunk)).amax(-1)


def vote_status(s, entry, scale, tau, chunk_queries, chunk_keys):
    """``(unimportant, has)`` ``[b, H, Qp / cq, Kp / ck]`` of each vote chunk of ``s`` at ``tau``: every valid score
    more than ``tau`` below the running maximum of the earlier key chunks, in logit units, and some valid score.
    ``entry`` ``[b, 1, Q, Kp]`` marks the valid scores."""
    g = chunk_maxima(s, chunk_keys)
    prior = torch.cummax(g, dim=-1).values
    prior = torch.cat([torch.full_like(prior[..., :1], float("-inf")), prior[..., :-1]], dim=-1)
    above = ((prior.repeat_interleave(chunk_keys, dim=-1) - s) * scale > tau) | ~entry
    has = entry.expand_as(above)
    pad = -(-s.shape[2] // chunk_queries) * chunk_queries - s.shape[2]
    above, has = F.pad(above, (0, 0, 0, pad), value=True), F.pad(has, (0, 0, 0, pad), value=False)

    def chunks(t):
        return t.unflatten(-1, (-1, chunk_keys)).unflatten(2, (-1, chunk_queries))

    has = chunks(has).any(dim=(3, 5))
    return chunks(above).all(dim=(3, 5)) & has, has


def _groups(fail, vote, tile, slot_rows):
    """``fail [..., Q]`` of each row to ``(groups [..., G], back [..., Q])``: the any of each group, padded to whole
    query tiles, and each row's group's vote."""
    q = fail.shape[-1]
    padded = F.pad(fail, (0, -(-q // tile) * tile - q), value=False)
    if vote == "slot":
        groups = padded.unflatten(-1, (-1, slot_rows)).any(-1)
        return groups, groups.repeat_interleave(slot_rows, dim=-1)[..., :q]
    # a warp holds 16 queries of each half of 64 (benchmarks/kernels/triattn_sm90_emulate.py:134-142)
    per_half = tile // 8
    groups = padded.unflatten(-1, (-1, 2, 4, per_half)).any(-1).any(-2)
    back = groups[..., :, None, :, None].expand(*groups.shape[:-1], 2, 4, per_half).flatten(-4)
    return groups, back[..., :q]


def slow_path_counts(g, c, tau, vote, update, tile, slot_rows, query_valid=None, chunk_valid=None):
    """The chain fix's slow path on the chunk maxima ``g`` ``[b, H, Q, K / chunk]`` with the kernel's stale maximum
    (``share_probe2.py``), over the key chunks after the first: ``(fired, groups, bucket_fired, bucket_groups)``, each
    ``[b]``. ``update`` is the growth, in exp2's domain, beyond which a row of a group on the slow path takes the
    chunk's maximum. The first pair counts only the groups that hold a valid query of ``query_valid`` ``[Q]`` and the
    key chunks that hold a valid key of ``chunk_valid`` ``[b, K / chunk]``. The second counts every group and chunk
    of the bucket, as share_probe2 does. With neither mask the pairs are equal."""
    b, heads = g.shape[:2]
    query_valid = torch.ones(g.shape[2], dtype=torch.bool) if query_valid is None else query_valid.to(torch.bool)
    chunk_valid = (torch.ones((b, g.shape[-1]), dtype=torch.bool) if chunk_valid is None
                   else chunk_valid.to(torch.bool))
    group_valid = _groups(query_valid, vote, tile, slot_rows)[0]
    m = g[..., 0].clone()
    fired = torch.zeros(b, dtype=torch.int64)
    bucket_fired = torch.zeros(b, dtype=torch.int64)
    total = torch.zeros(b, dtype=torch.int64)
    bucket_total = 0
    for i in range(1, g.shape[-1]):
        gi = g[..., i]
        groups, back = _groups((gi - m) * c > tau, vote, tile, slot_rows)
        bucket_fired += groups.flatten(1).sum(-1)
        bucket_total += groups[0].numel()
        fired += (groups & group_valid).flatten(1).sum(-1) * chunk_valid[:, i]
        total += int(group_valid.sum()) * heads * chunk_valid[:, i]
        new = torch.maximum(m, gi)
        m = torch.where(back & ((new - m) * c > update), new, m)
    return fired, total, bucket_fired, torch.full_like(fired, bucket_total)


# ------------------------------------------------------------------ one cell


def read_cell(q, k, v, bias, key_mask, seq_mask, *, chunk_queries, chunk_keys, tile, key_tile, rows_per_step=2,
              earlier_slot=None):
    """The arms, the statuses and the slow path of one cell. ``q``, ``k`` and ``v`` ``[R, H, N, D]`` and ``bias``
    ``[H, N, N]`` are BF16, ``key_mask`` ``[R, N]`` and ``seq_mask`` ``[N]`` bool. Returns a dict: ``errors``
    ``{arm: per-vector errors}``, ``status`` and ``has`` ``[R, H, Qc, Kc]`` at ``tau`` 5.55, ``slot`` and
    ``slot_has`` ``[H, Qt, Kc]``, ``c`` ``{tau: share}`` and ``slow`` ``{variant: (fired, groups, bucket_fired,
    bucket_groups)}``, each ``[R]`` (:func:`slow_path_counts`)."""
    rows, heads, n, dims = q.shape
    scale = dims ** -0.5
    c = _f32(scale * LOG2E)
    biasf = bias.float()
    staged = staged_bias(biasf, scale)
    kp = -(-n // key_tile) * key_tile
    seq = seq_mask.to(torch.bool)

    def step_inputs(r0, r1):
        qf, kf, keep = q[r0:r1].float(), k[r0:r1].float(), key_mask[r0:r1].to(torch.bool)
        qk = torch.einsum("bhqd,bhkd->bhqk", qf, kf)
        entry = F.pad(keep, (0, kp - n), value=False)[:, None, None, :] & seq[None, None, :, None]
        return qf, kf, keep, qk, entry

    # pass 1: the statuses of every row, which the slot map needs, and the slow path
    status = {tau: [] for tau in {TAU_IMPORTANCE, *(t for t, _ in TIERS.values())}}
    has = []
    slow = {variant: ([], [], [], []) for variant in SLOW_VARIANTS}
    for r0 in range(0, rows, rows_per_step):
        r1 = min(r0 + rows_per_step, rows)
        _, _, keep, qk, entry = step_inputs(r0, r1)
        s = scores(qk, staged, keep, key_tile)
        for tau in status:
            got, got_has = vote_status(s, entry, scale, tau, chunk_queries, chunk_keys)
            status[tau].append(got)
        has.append(got_has)
        g = chunk_maxima(s, chunk_keys)
        chunk_valid = F.pad(keep, (0, kp - n), value=False).unflatten(-1, (-1, chunk_keys)).any(-1)
        for vote, update, tau in SLOW_VARIANTS:
            got = slow_path_counts(g, c, tau, vote, 0.0 if update == "0" else tau, tile, chunk_queries,
                                   query_valid=seq, chunk_valid=chunk_valid)
            for part, value in zip(slow[(vote, update, tau)], got, strict=True):
                part.append(value)
        del s, qk, g
    status = {tau: torch.cat(parts) for tau, parts in status.items()}
    has = torch.cat(has)
    slow = {key: tuple(torch.cat(part) for part in parts) for key, parts in slow.items()}
    per_tile = tile // chunk_queries

    def by_slot(t, value):  # [R, H, Qc, Kc] -> [R, H, Qt, per_tile, Kc], the tail filled with value
        qc = t.shape[2]
        return F.pad(t, (0, 0, 0, -(-qc // per_tile) * per_tile - qc), value=value).unflatten(2, (-1, per_tile))

    unimportant = status[TAU_IMPORTANCE]
    slot_has = by_slot(has, False).any(dim=(0, 3))
    slot = by_slot(unimportant | ~has, True).all(dim=(0, 3)) & slot_has
    # the slot map on the bias: [H, N, N]
    slot_bias = slot.repeat_interleave(tile, dim=1).repeat_interleave(chunk_keys, dim=2)[:, :n, :n]
    staged_every = fp8_slots(staged, tile, chunk_keys)
    staged_by_arm = {"fp8_every_slot": staged_every,
                     "fp8_unimportant_slots": torch.where(slot_bias, staged_every, staged)}
    if earlier_slot is not None:  # an earlier pass's map of the same rows, as lever 2c would read it
        earlier = earlier_slot.repeat_interleave(tile, dim=1).repeat_interleave(chunk_keys, dim=2)[:, :n, :n]
        staged_by_arm[EARLIER_ARM] = torch.where(earlier, staged_every, staged)

    # pass 2: the arms against the reference
    errors = {arm: [] for arm in (*ARMS, *(a for a in staged_by_arm if a not in ARMS))}
    for r0 in range(0, rows, rows_per_step):
        r1 = min(r0 + rows_per_step, rows)
        qf, kf, keep, qk, _ = step_inputs(r0, r1)
        vf = v[r0:r1].float()
        want = reference(qf, kf, vf, biasf, keep, scale)
        s = scores(qk, staged, keep, key_tile)
        outs = {"kept": m2(s, vf, c, chunk_keys)}
        for arm, (tau, degree) in TIERS.items():
            cheap = status[tau][r0:r1].repeat_interleave(chunk_queries, dim=2)[:, :, :n]
            outs[arm] = m2(s, vf, c, chunk_keys, cheap=cheap, degree=degree)
        del s
        for arm, st in staged_by_arm.items():
            outs[arm] = m2(scores(qk, st, keep, key_tile), vf, c, chunk_keys)
        valid = seq[None].expand(r1 - r0, n)
        for arm, got in outs.items():
            errors[arm].append(per_vector_errors(got.transpose(1, 2).flatten(-2), want.transpose(1, 2).flatten(-2),
                                                 valid))
        del want, outs, qk
    errors = {arm: torch.cat(parts) for arm, parts in errors.items()}
    shares = {tau: float(st.sum()) / max(float(has.sum()), 1.0) for tau, st in status.items()}
    return dict(errors=errors, status=unimportant, has=has, slot=slot, slot_has=slot_has, c=shares, slow=slow)


def agreement(a, a_has, b, b_has):
    """``(plain, kept, chance)`` of two status maps: the share with one status among those valid in both, the share
    of those unimportant in ``a`` that stay unimportant in ``b``, and the plain share of two independent maps with
    the same shares ``p`` and ``q`` of unimportant entries, ``p q + (1 - p)(1 - q)``."""
    both = a_has & b_has
    if not bool(both.any()):
        return math.nan, math.nan, math.nan
    plain = float((a == b)[both].float().mean())
    first = a & both
    kept = float((b & first).sum()) / float(first.sum()) if bool(first.any()) else math.nan
    pa, pb = float(a[both].float().mean()), float(b[both].float().mean())
    return plain, kept, pa * pb + (1 - pa) * (1 - pb)


# ------------------------------------------------------------------ the records


def dump_cells(record_path):
    """``(entry, cells)`` of one record with a dump: ``cells`` maps ``(pass, layer, node)`` to the cell's tensors,
    or to its rerun difference when that is not 0: the reader refuses such a cell. A dump with the float32 capture
    of gate 39's record job adds ``<input>_float32``, float32 tensors of the same shapes."""
    entry = json.loads(Path(record_path).read_text())
    if entry.get("dump_mask_mode") not in (None, "where"):
        raise NotImplementedError(f"the reader follows AF3's 'where' mask, got {entry['dump_mask_mode']!r}")
    with np.load(Path(record_path).parent / entry["files"]["dump"]) as data:
        d = {key: data[key] for key in data.files}
    cells = {}
    for i, p in enumerate(d["passes"].tolist()):
        for j, layer in enumerate(d["layers"].tolist()):
            for m, node in enumerate(NODES):
                if not d["present"][i, j, m]:
                    continue
                if d["rerun_max_abs_diff"][i, j, m] != 0.0:  # refused: the flash step on the dump missed the node
                    cells[(p, layer, node)] = float(d["rerun_max_abs_diff"][i, j, m])
                    continue
                cells[(p, layer, node)] = dict(
                    **{name: bf16_from_bits(d[name][i, j, m]) for name in ("q", "k", "v", "bias")},
                    **{f"{name}_float32": torch.from_numpy(d[f"{name}_float32"][i, j, m])
                       for name in ("q", "k", "v", "bias") if f"{name}_float32" in d},
                    key_mask=torch.from_numpy(d["key_mask"][i, j, m]), seq_mask=torch.from_numpy(d["seq_mask"]))
    return entry, cells


def read_records(folder, rows_per_step=2, emit=print):
    """Every record with a dump in ``folder``: ``(cases, agreements, row_shares)``, lists of dicts."""
    cases, agreements, row_shares = [], [], []
    paths = sorted(p for p in Path(folder).glob("*_record.json")
                   if "dump" in json.loads(p.read_text()).get("files", {}))
    if not paths:
        raise FileNotFoundError(f"no record with a dump in {folder}")
    for path in paths:
        entry, cells = dump_cells(path)
        target = entry.get("complex", path.stem)
        sizes = dict(chunk_queries=entry["chunk_queries"], chunk_keys=entry["chunk_keys"], tile=entry["margin_tile"],
                     key_tile=entry["running_max_keys"])
        maps = {}
        first_pass = min(key[0] for key in cells)
        for (p, layer, node), cell in sorted(cells.items(), key=lambda kv: (kv[0][0], kv[0][1], NODES.index(kv[0][2]))):
            if isinstance(cell, float):
                emit(f"REFUSED {target} pass {p} layer {layer} {node}: the flash step on the dumped inputs differs "
                     f"from the node's output by {cell:g}")
                continue
            emit(f"read {target} pass {p} layer {layer} {node}")
            earlier = maps.get((first_pass, layer, node)) if p != first_pass else None
            got = read_cell(cell["q"], cell["k"], cell["v"], cell["bias"], cell["key_mask"], cell["seq_mask"],
                            rows_per_step=rows_per_step, earlier_slot=earlier["slot"] if earlier else None, **sizes)
            maps[(p, layer, node)] = got
            case = {"target": target, "pass": p, "layer": layer, "node": node, "tokens": entry.get("tokens"),
                    "bucket": cell["q"].shape[2], "rows": cell["q"].shape[0]}
            kept = got["errors"]["kept"]
            for arm in (*ARMS, EARLIER_ARM):
                errs = got["errors"].get(arm)
                if errs is None:  # the earlier map's arm at the first pass
                    case[f"worst_{arm}"] = case[f"median_{arm}"] = math.nan
                    case[f"ratio_worst_{arm}"] = case[f"ratio_median_{arm}"] = math.nan
                    continue
                case[f"worst_{arm}"], case[f"median_{arm}"] = float(errs.max()), float(errs.median())
                case[f"ratio_worst_{arm}"] = float(errs.max() / kept.max())
                case[f"ratio_median_{arm}"] = float(errs.median() / kept.median())
            case["c_t5.55"] = got["c"][TAU_IMPORTANCE]
            case["c_t2.08"] = got["c"][TIERS["tiers_d2"][0]]
            case["slot_share"] = float(got["slot"].sum()) / max(float(got["slot_has"].sum()), 1.0)
            for variant, (fired, groups, bucket_fired, bucket_groups) in got["slow"].items():
                name = slow_name(*variant)
                case[name] = float(fired.sum()) / max(float(groups.sum()), 1.0)
                case[name + "_fired"], case[name + "_groups"] = int(fired.sum()), int(groups.sum())
                case[name + "_bucket"] = float(bucket_fired.sum()) / float(bucket_groups.sum())
                case[name + "_bucket_fired"] = int(bucket_fired.sum())
                case[name + "_bucket_groups"] = int(bucket_groups.sum())
            cases.append(case)
            for r in range(cell["q"].shape[0]):
                row = {"target": target, "pass": p, "layer": layer, "node": node, "row": r}
                for variant, (fired, groups, bucket_fired, bucket_groups) in got["slow"].items():
                    row[slow_name(*variant)] = float(fired[r]) / max(float(groups[r]), 1.0)
                    row[slow_name(*variant) + "_bucket"] = float(bucket_fired[r]) / float(bucket_groups[r])
                row_shares.append(row)
        passes = sorted({key[0] for key in maps})
        layers = sorted({key[1] for key in maps})
        for node in NODES:
            pairs = [("passes", (passes[0], layer, node), (passes[-1], layer, node), f"layer {layer}") for layer in layers]
            pairs += [("layers", (p, layers[0], node), (p, layers[-1], node), f"pass {p}") for p in passes]
            for between, a_key, b_key, at in pairs:
                if a_key == b_key or a_key not in maps or b_key not in maps:
                    continue
                a, b = maps[a_key], maps[b_key]
                chunk = agreement(a["status"], a["has"], b["status"], b["has"])
                slot = agreement(a["slot"], a["slot_has"], b["slot"], b["slot_has"])
                agreements.append({"target": target, "node": node, "between": between, "at": at,
                                   **dict(zip(("chunk_agreement", "chunk_kept", "chunk_chance"), chunk, strict=True)),
                                   **dict(zip(("slot_agreement", "slot_kept", "slot_chance"), slot, strict=True))})
    return cases, agreements, row_shares


# ------------------------------------------------------------------ the verdicts


def _range(values):
    finite = [v for v in values if not math.isnan(v)]
    return (min(finite), max(finite)) if finite else (math.nan, math.nan)


def _within(values, bounds):
    lo, hi = _range(values)
    return not math.isnan(lo) and bounds[0] <= lo and hi <= bounds[1]


def _held(values, bounds):
    return "held" if _within(values, bounds) else "refuted"


def _fmt(values):
    lo, hi = _range(values)
    return "none" if math.isnan(lo) else f"{lo:.4g} to {hi:.4g}"


def verdicts(cases, agreements):
    """One verdict for each prediction and rule: a list of dicts with ``id``, ``state`` (``held`` or ``refuted`` for
    a prediction, ``context`` for a variant with no range, ``pass`` or ``fail`` for a rule) and ``line``, the printed
    line. Rule 8a's dict also names the variants at or below their bar by the pooled share (``by_pooled``), which sets
    its state, and by the worst cell (``by_worst``)."""
    def col(key):
        return [case[key] for case in cases]

    out = []

    def add(id_, state, text, **extra):
        out.append({"id": id_, "state": state, "line": f"{id_}: {text}: {state}", **extra})

    worst1, median1 = col("ratio_worst_tiers_d1"), col("ratio_median_tiers_d1")
    add("P8", "held" if _within(worst1, P8_WORST) and _within(median1, P8_MEDIAN) else "refuted",
        f"the tiers at tau 5.55 with degree 1, worst vector over the kept arithmetic's {_fmt(worst1)} (range "
        f"{P8_WORST[0]} to {P8_WORST[1]}), median vector {_fmt(median1)} (range {P8_MEDIAN[0]} to {P8_MEDIAN[1]})")
    worst2 = col("ratio_worst_tiers_d2")
    add("P9", _held(worst2, P9_WORST), f"the tiers at tau 2.08 with degree 2, worst vector over the kept arithmetic's "
        f"{_fmt(worst2)} (range {P9_WORST[0]} to {P9_WORST[1]})")
    every, unimportant = col("ratio_worst_fp8_every_slot"), col("ratio_worst_fp8_unimportant_slots")
    add("P10 every slot", _held(every, P10_EVERY), f"an FP8 bias with a scale for each slot on every slot, worst "
        f"vector over the kept arithmetic's {_fmt(every)} (range {P10_EVERY[0]:g} to {P10_EVERY[1]:g})")
    add("P10 unimportant slots", _held(unimportant, P10_UNIMPORTANT), f"the same on the slots unimportant for all "
        f"sampled rows {_fmt(unimportant)} (range {P10_UNIMPORTANT[0]} to {P10_UNIMPORTANT[1]})")
    shares = col("slot_share")
    add("P11", _held(shares, P11_SHARE), f"the share of bias slots unimportant at tau 5.55 for all sampled rows "
        f"{_fmt(shares)} (range {P11_SHARE[0]:.2f} to {P11_SHARE[1]:.2f})")
    for between, bounds in (("passes", P12_PASSES), ("layers", P12_LAYERS)):
        values = [a["chunk_agreement"] for a in agreements if a["between"] == between]
        kept = [a["chunk_kept"] for a in agreements if a["between"] == between]
        chance = [a["chunk_chance"] for a in agreements if a["between"] == between]
        add(f"P12 {between}", _held(values, bounds), f"the agreement of each vote chunk's status between the "
            f"{between} {_fmt(values)} (range {bounds[0]:.2f} to {bounds[1]:.2f}), against {_fmt(chance)} for two "
            f"independent maps of the same shares; of the unimportant chunks, {_fmt(kept)} stay unimportant")
    for variant in SLOW_VARIANTS:
        vote, update, tau = variant
        name = slow_name(*variant)
        values = col(name)
        pooled = sum(col(name + "_fired")) / max(sum(col(name + "_groups")), 1)
        bucket = sum(col(name + "_bucket_fired")) / max(sum(col(name + "_bucket_groups")), 1)
        bounds = P19_SHARE.get(variant)
        add(f"P19 {vote} vote, update at {update}, tau {tau:g}", _held(values, bounds) if bounds else "context",
            f"the share of groups with a valid query, after a tile's first key chunk and in key chunks with a valid "
            f"key, on the slow path {_fmt(values)}, pooled {pooled:.4f}; over the whole bucket, padding too, "
            f"{_fmt(col(name + '_bucket'))}, pooled {bucket:.4f} "
            + (f"(range {bounds[0]:.2f} to {bounds[1]:.2f})" if bounds else "(no range)"))
    readings, by_pooled, by_worst = [], [], []
    for tau in RULE8A_TAUS:
        for vote, bar in RULE8A_BAR.items():
            name = slow_name(vote, "0", tau)
            pooled = sum(col(name + "_fired")) / max(sum(col(name + "_groups")), 1)
            worst = max(col(name))
            bucket = sum(col(name + "_bucket_fired")) / max(sum(col(name + "_bucket_groups")), 1)
            label = f"{vote} tau {tau:g}"
            readings.append(f"{label} pooled {pooled:.4f}, worst cell {worst:.4f} (whole bucket pooled "
                            f"{bucket:.4f}), bar {bar}")
            by_pooled += [label] if pooled <= bar else []
            by_worst += [label] if worst <= bar else []
    add("rule 8a", "pass" if by_pooled else "fail", "B6b starts for a variant, update at 0, whose share lies at or "
        f"below its bar: {'; '.join(readings)}. At or below by the pooled share: {', '.join(by_pooled) or 'none'}; "
        f"by the worst cell: {', '.join(by_worst) or 'none'}", by_pooled=by_pooled, by_worst=by_worst)
    for arm in (*ARMS[1:], EARLIER_ARM):
        values = [v for v in col(f"ratio_worst_{arm}") if not math.isnan(v)]
        note = ("; pass 10's slot map on pass 11, the cells it reads. A map of the sampled rows stays optimistic "
                "for the grid's other rows that read a slot") if arm == EARLIER_ARM else ""
        add(f"rule 5 {arm}", "pass" if values and max(values) <= RULE5_BOUND else "fail",
            f"the worst vector over the kept arithmetic's at most {RULE5_BOUND} in every cell: {_fmt(values)}{note}")
    between_passes = [a for a in agreements if a["between"] == "passes"]
    slot_pass = [a["slot_agreement"] for a in between_passes]
    ok = (min(shares) >= LEVER_2C_SHARE and bool(slot_pass) and min(slot_pass) >= LEVER_2C_AGREEMENT)
    add("rule 5 lever 2c", "pass" if ok else "fail", f"a slot share of {LEVER_2C_SHARE} or more in every cell "
        f"({_fmt(shares)}, pooled over the cells {sum(shares) / len(shares):.4f}) and a slot agreement of "
        f"{LEVER_2C_AGREEMENT} or more between the passes ({_fmt(slot_pass)}, against "
        f"{_fmt([a['slot_chance'] for a in between_passes])} for independent maps); of pass 10's unimportant slots, "
        f"{_fmt([a['slot_kept'] for a in between_passes])} stay unimportant at pass 11")
    return out


def slow_path_by(cases, key):
    """The slow path's shares pooled over the cells of each target and value of ``key`` (``pass`` or ``layer``)."""
    out = []
    for target, value in sorted({(c["target"], c[key]) for c in cases}):
        cells = [c for c in cases if c["target"] == target and c[key] == value]
        row = {"target": target, "by": key, "value": value}
        for variant in SLOW_VARIANTS:
            name = slow_name(*variant)
            for suffix in ("", "_bucket"):
                row[name + suffix] = (sum(c[name + suffix + "_fired"] for c in cells)
                                      / max(sum(c[name + suffix + "_groups"] for c in cells), 1))
        out.append(row)
    return out


def write_csv(path, rows):
    if not rows:
        return
    with open(path, "w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("records", help="the record job's records/ folder")
    parser.add_argument("--out-dir", required=True)
    parser.add_argument("--rows-per-step", type=int, default=2, help="sampled rows at a time, for the memory")
    args = parser.parse_args(argv)
    cases, agreements, row_shares = read_records(args.records, args.rows_per_step)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    write_csv(out / "cases.csv", cases)
    write_csv(out / "agreement.csv", agreements)
    write_csv(out / "slow_path_rows.csv", row_shares)
    by = slow_path_by(cases, "pass") + slow_path_by(cases, "layer")
    write_csv(out / "slow_path_by_pass_and_layer.csv", by)
    lines = [v["line"] for v in verdicts(cases, agreements)]
    (out / "verdict.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    for row in by:
        print(f"slow path, {row['target']} {row['by']} {row['value']}: " + ", ".join(
            f"{vote} vote update {update} tau {tau:g} {row[slow_name(vote, update, tau)]:.4f}"
            for vote, update, tau in SLOW_VARIANTS))
    return 0


if __name__ == "__main__":
    sys.exit(main())
