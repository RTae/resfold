"""Record trunk updates, softmax-score margins and real attention inputs.

Records read without modifying the pair grid and draw rows with independent CPU generators.
Updates use float32 differences of BF16 grids; margins exclude invalid queries and keys.
Running maxima use preceding chunks or tiles, so the first chunk has no earlier maximum.
Dumps retain production flash inputs, BF16 bits as int16 and a separate float32 capture.
The dry path checks output bits, generator state and replay of captured inputs.

See README.md for record_fold integration and the CPU dry command.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    # Before torch loads, so that PyTorch reads it: StreamFold's default allocator, expandable segments.
    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import contextlib  # noqa: E402
import functools  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import src.ops.triangle as triangle_ops  # noqa: E402
from benchmarks.accuracy.operation_error import _trunk_pairformer, pair_inputs  # noqa: E402
from benchmarks.run.triattn_sparsity import (  # noqa: E402
    DRY_LENGTH,
    DRY_WEIGHTS_SCALE,
    DRY_WEIGHTS_SEED,
    Probe,
    ProbeStack,
    _take_rows,
    dry_policy,
    row_seed,
    sample_rows,
)
from src.kernels.constants import (  # noqa: E402
    QUERY_BLOCK_ROWS,
    SM90_KEY_CHUNK,
    SM90_KEY_TILE,
    SM90_QUERY_TILE,
)
from src.kernels.primitives import full_float32_matmul, layer_norm  # noqa: E402
from src.models.af3 import ParamScope, random_official_params  # noqa: E402
from src.models.af3.fast_trunk import AF3_TRUNK_CONVENTIONS, fast_pairformer_stack  # noqa: E402
from src.models.af3.trunk import TRUNK_PAIRFORMER_SCOPE  # noqa: E402
from src.stacks import gpu  # noqa: E402

__all__ = ["DUMP_LAYERS", "DUMP_PASSES", "MARGIN_PASSES", "RecordProbe", "RecordStack", "UPDATE_LAYERS",
           "bf16_from_bits", "half_bf16_step", "margin_counts", "read_record", "update_stats", "write_record"]

# The settings of the gate's "The run".
UPDATE_LAYERS = (0, 1, 7, 15, 23, 31, 39, 47)
MARGIN_PASSES = (1, 2, 4, 7, 10, 11)
# Gate 32's dump ("The records of the record job")
DUMP_PASSES = (10, 11)
DUMP_LAYERS = (23, 24)
DUMP_INPUTS = ("q", "k", "v")
ROWS = 32
UPDATE_TILE = QUERY_BLOCK_ROWS  # 64 tokens, the flash kernel's tile (src/kernels/constants.py:67)
# The kept build's tiles (src/kernels/constants.py:156-158): query tile 128, key tile 128, key chunk 32. One vote of
# its lazy maximum covers a warp's 8 query rows of one key chunk (branch triattn-sm90,
# src/kernels/_triattn_sm90_cute.py:750-768).
MARGIN_TILE = SM90_QUERY_TILE
CHUNK_QUERIES = 8
CHUNK_KEYS = SM90_KEY_CHUNK
# The grains of the running maximum: the key tiles before a score's own (context), and the key chunks before its
# own (the gate's rule 5), where the kept build updates its maximum (lazy_max_update, branch triattn-sm90, :759-768).
RUNNING_MAX_KEYS = SM90_KEY_TILE
CHUNK_RUNNING_MAX_KEYS = SM90_KEY_CHUNK
WEIGHT_STEPS = (3, 8, 16, 24)
THRESHOLDS = tuple(k * math.log(2) for k in WEIGHT_STEPS)  # 2.08, 5.55, 11.09, 16.64
SCOPES = ("starting", "ending", "layer")
NODES = ("starting", "ending")
MAXIMA = ("running", "final", "running_chunk")
UPDATE_STATS = ("update_sq", "grid_sq", "elements", "under_half_bf16_step")
X_BINS = 100  # each softmax's x on [0, 1] in steps of 0.01
W_DECADES = 12  # each softmax's w: bin 0 holds w = 0, then 10 bins per decade from 1e-12 to 1
W_BINS = 1 + 10 * W_DECADES
RECORDS = ("update", "margins", "dump")
# --dry: 20 tokens with 3 masked, 4 layers and four passes, with tiles and chunks small enough that a chunk can lie
# wholly above a margin
DRY_LAYERS = 4
DRY_PASSES = 4
DRY_UPDATE_LAYERS = (0, 1, 3)
DRY_MARGIN_PASSES = (1, 2, 4)
DRY_DUMP_PASSES = (3, 4)
DRY_DUMP_LAYERS = (2, 3)
DRY_UPDATE_TILE = 4
DRY_MARGIN_TILE = 8
DRY_CHUNK = (2, 4)
DRY_RUNNING_MAX_KEYS = 8   # the dry run's key tile, as its margin tile
DRY_CHUNK_RUNNING_MAX_KEYS = 4
DRY_ROWS = 6
DRY_LOGIT_BYTES = 20_000
DRY_NAME = "dry"


# ------------------------------------------------------------------ the update record


def half_bf16_step(x):
    """Half the BF16 step at each float32 value of ``x``: ``2^(e-9)`` for ``|x| = f 2^e`` with ``f`` in [0.5, 1), as
    BF16 keeps 8 significant bits. Zero at ``x = 0``."""
    _, e = torch.frexp(x)
    half = torch.ldexp(torch.ones_like(x), e - 9)
    return torch.where(x == 0, torch.zeros_like(x), half)


def _tile_sums(values, tile):
    """``values`` ``[S, b, N]`` summed in tiles of ``tile`` rows and columns: ``[S, ceil(b / tile), ceil(N / tile)]``.
    A tail tile holds fewer tokens."""
    s, b, n = values.shape
    rows, cols = -(-b // tile), -(-n // tile)
    padded = F.pad(values, (0, cols * tile - n, 0, rows * tile - b))
    return padded.view(s, rows, tile, cols, tile).sum(dim=(2, 4))


@torch.no_grad()
def update_stats(before, after, pair_mask, tile, band=None):
    """The sums of :data:`UPDATE_STATS` of the update ``after - before`` ``[N, N, C]`` over the valid pairs of
    ``pair_mask``: ``(tiles [4, T, T], tokens [2, 4, N])``, float64. ``tokens[0]`` sums each token's row and
    ``tokens[1]`` its column. The difference runs in float32, in bands of ``band`` rows, a multiple of ``tile``."""
    n, channels = before.shape[0], before.shape[-1]
    band = band or tile
    if band % tile:
        raise ValueError(f"band {band} is no multiple of the tile {tile}")
    count = -(-n // tile)
    tiles = torch.zeros((len(UPDATE_STATS), count, count), dtype=torch.float64, device=before.device)
    tokens = torch.zeros((2, len(UPDATE_STATS), n), dtype=torch.float64, device=before.device)
    valid = pair_mask.to(torch.bool)
    for r0 in range(0, n, band):
        r1 = min(r0 + band, n)
        old = before[r0:r1].float()
        diff = after[r0:r1].float() - old
        mask = valid[r0:r1].to(torch.float64)
        small = (diff.abs() < half_bf16_step(old)).sum(-1, dtype=torch.float64)
        stats = torch.stack([diff.square().sum(-1, dtype=torch.float64), old.square().sum(-1, dtype=torch.float64),
                             torch.full_like(mask, float(channels)), small]) * mask[None]
        del old, diff, small
        tokens[0, :, r0:r1] += stats.sum(-1)
        tokens[1] += stats.sum(-2)
        tiles[:, r0 // tile:r0 // tile + -(-(r1 - r0) // tile)] += _tile_sums(stats, tile)
    return tiles, tokens


# ------------------------------------------------------------------ the margin record


def _hist_w(w):
    """The bin of each softmax mass ``w``: 0 for ``w = 0``, else 10 bins per decade from ``1e-12`` to 1."""
    bins = ((torch.log10(w.clamp_min(1e-300)) + W_DECADES) * 10).floor().long() + 1
    return torch.where(w > 0, bins.clamp(1, W_BINS - 1), torch.zeros_like(bins))


@torch.no_grad()
def margin_counts(logits, key_valid, query_valid, row_tiles, n_row_tiles, *, thresholds=THRESHOLDS,
                  tile=MARGIN_TILE, chunk=(CHUNK_QUERIES, CHUNK_KEYS), run_keys=RUNNING_MAX_KEYS,
                  chunk_run_keys=CHUNK_RUNNING_MAX_KEYS):
    """The counts of the margin record for the scores ``logits`` ``[r, H, Q, K]`` of ``r`` sampled rows.

    ``key_valid`` ``[r, K]`` and ``query_valid`` ``[Q]`` mark the valid keys and queries, and ``row_tiles`` ``[r]``
    the row tile of each sampled row, below ``n_row_tiles``. Returns float64 tensors: ``scores``, ``softmaxes`` and
    ``chunks`` ``[Rt, Qt]``; ``above``, ``mass`` and ``chunks_above`` ``[2, T, Rt, Qt]``, the first axis
    :data:`MAXIMA`; ``x_hist`` ``[3, T, X_BINS]`` and ``w_hist`` ``[3, T, W_BINS]``, each softmax's share and mass.
    ``run_keys`` and ``chunk_run_keys`` are the grains of the ``running`` and the ``running_chunk`` maximum."""
    r, heads, q, k = logits.shape
    cq, ck = chunk
    if tile % cq:
        raise ValueError(f"the query tile {tile} holds no whole chunks of {cq} queries")
    qt = -(-q // tile)
    step = math.lcm(ck, run_keys, chunk_run_keys)
    kp = -(-k // step) * step
    dev = logits.device
    kv = F.pad(key_valid.to(torch.bool), (0, kp - k))
    qv = F.pad(query_valid.to(torch.bool), (0, qt * tile - q))
    s = F.pad(logits.float(), (0, kp - k, 0, qt * tile - q), value=float("-inf"))
    s = s.masked_fill(~kv[:, None, None, :], float("-inf"))
    entry = kv[:, None, None, :] & qv[None, None, :, None]  # [r, 1, Qp, Kp]

    def running(keys):  # the maximum of the groups of ``keys`` keys before each key's own group
        gmax = s.view(r, heads, -1, kp // keys, keys).amax(-1)
        prior = torch.cummax(gmax, dim=-1).values
        prior = torch.cat([torch.full_like(prior[..., :1], float("-inf")), prior[..., :-1]], dim=-1)
        return prior.repeat_interleave(keys, dim=-1)

    maxima = {"running": running(run_keys), "final": s.amax(-1, keepdim=True),
              "running_chunk": running(chunk_run_keys)}
    rows_with_queries = torch.isfinite(s.amax(-1))  # a query with no valid key has no softmax
    weights = torch.softmax(s.masked_fill(~rows_with_queries[..., None], 0.0), dim=-1)
    softmax_valid = qv[None, None, :] & rows_with_queries  # [r, H, Qp]

    def tiles_of(per_query):  # [r, Qp] -> [Rt, Qt]
        per_tile = per_query.view(r, qt, -1).sum(-1)
        return torch.zeros((n_row_tiles, qt), dtype=torch.float64, device=dev).index_add_(0, row_tiles.to(dev),
                                                                                         per_tile)

    def chunked(t):  # [r, H, Qp, Kp] -> [r, H, Qp / cq, cq, Kp / ck, ck]
        return t.reshape(r, heads, -1, cq, kp // ck, ck)

    entry_full = entry.expand(r, heads, -1, -1)
    has = chunked(entry_full).any(dim=(3, 5))  # [r, H, Qp / cq, Kp / ck]
    out = dict(scores=tiles_of(entry_full.sum(dim=(1, 3), dtype=torch.float64)),
               softmaxes=tiles_of(softmax_valid.sum(1, dtype=torch.float64)),
               chunks=tiles_of(has.sum(dim=(1, 3), dtype=torch.float64).repeat_interleave(cq, dim=-1) / cq))
    shape = (len(MAXIMA), len(thresholds), n_row_tiles, qt)
    above_t = torch.zeros(shape, dtype=torch.float64, device=dev)
    mass_t = torch.zeros(shape, dtype=torch.float64, device=dev)
    whole_t = torch.zeros(shape, dtype=torch.float64, device=dev)
    x_hist = torch.zeros((len(MAXIMA), len(thresholds), X_BINS), dtype=torch.float64, device=dev)
    w_hist = torch.zeros((len(MAXIMA), len(thresholds), W_BINS), dtype=torch.float64, device=dev)
    keys = kv.sum(-1).to(torch.float64)[:, None, None]  # valid keys of each softmax
    for m_index, name in enumerate(MAXIMA):
        margin = maxima[name] - s
        for t_index, t in enumerate(thresholds):
            above = (margin > t) & entry_full
            count = above.sum(-1, dtype=torch.float64)  # [r, H, Qp]
            mass = (weights * above).sum(-1, dtype=torch.float64)
            whole = (chunked(above | ~entry_full).all(dim=(3, 5)) & has).sum(dim=(1, 3), dtype=torch.float64)
            above_t[m_index, t_index] = tiles_of((count * softmax_valid).sum(1))
            mass_t[m_index, t_index] = tiles_of((mass * softmax_valid).sum(1))
            whole_t[m_index, t_index] = tiles_of(whole.repeat_interleave(cq, dim=-1) / cq)
            share = (count / keys.clamp_min(1))[softmax_valid]
            x_hist[m_index, t_index] = torch.bincount((share * X_BINS).floor().long().clamp(0, X_BINS - 1),
                                                      minlength=X_BINS).to(torch.float64)
            w_hist[m_index, t_index] = torch.bincount(_hist_w(mass[softmax_valid]),
                                                      minlength=W_BINS).to(torch.float64)
            del above, count, mass, whole
        del margin
    out.update(above=above_t, mass=mass_t, chunks_above=whole_t, x_hist=x_hist, w_hist=w_hist)
    return out


# ------------------------------------------------------------------ the probe and the stack

# The dump's inputs, which gate 39's float32 capture (its item B6) keeps in float32 too
CAPTURED = (*DUMP_INPUTS, "bias")


class RecordProbe(Probe):
    """Both records of one fold. :class:`RecordStack` calls :meth:`block_start`, :meth:`attention` and
    :meth:`stack_end`. It reuses gate 13's probe for its float32 weights and reference (``params32``,
    ``_reference_inputs`` and ``_logits``) and measures nothing of gate 13."""

    def __init__(self, *, name, tokens, bucket, policy, records=RECORDS, passes=11, update_layers=UPDATE_LAYERS,
                 margin_passes=MARGIN_PASSES, dump_passes=DUMP_PASSES, dump_layers=DUMP_LAYERS, rows=ROWS,
                 update_tile=UPDATE_TILE, margin_tile=MARGIN_TILE, chunk=(CHUNK_QUERIES, CHUNK_KEYS),
                 run_keys=RUNNING_MAX_KEYS, chunk_run_keys=CHUNK_RUNNING_MAX_KEYS, thresholds=THRESHOLDS,
                 logit_bytes=512 * 2**20, update_band=None, conventions=AF3_TRUNK_CONVENTIONS):
        super().__init__(name=name, tokens=tokens, bucket=bucket, measures=(), policy=policy, emit_mass=None,
                         emit_error=None, checks=False, rows=rows, tile=update_tile, logit_bytes=logit_bytes,
                         conventions=conventions, passes=())
        unknown = set(records) - set(RECORDS)
        if unknown:
            raise ValueError(f"unknown records {sorted(unknown)}; the records are {', '.join(RECORDS)}")
        self.records = tuple(r for r in RECORDS if r in records)
        self.update_passes = tuple(range(1, passes + 1)) if "update" in self.records else ()
        self.margin_passes = tuple(p for p in margin_passes if p <= passes) if "margins" in self.records else ()
        self.dump_passes = tuple(p for p in dump_passes if p <= passes) if "dump" in self.records else ()
        self.dump_layers = tuple(dump_layers)
        self.update_layers, self.margin_tile = tuple(update_layers), margin_tile
        self.chunk, self.run_keys, self.thresholds = tuple(chunk), run_keys, tuple(thresholds)
        self.chunk_run_keys = chunk_run_keys
        self.update_band = update_band or update_tile
        self.update, self.margins, self.dumps = {}, {}, {}
        self._dump_rows, self._seq_mask, self.mask_mode = {}, None, None
        self._start = None
        self._pair_mask = None
        self.seconds = 0.0

    def probes(self, pass_index):
        return pass_index in self.update_passes or pass_index in self.margin_passes or pass_index in self.dump_passes

    def block_start(self, pass_index, layer, pair):
        self._close_layer(pair)
        if pass_index in self.update_passes and layer in self.update_layers:
            self._start = (pass_index, layer, pair.clone())

    def stack_end(self, pass_index, pair):
        """After the last block of a pass: the end of the last recorded layer."""
        self._close_layer(pair)

    def _close_layer(self, pair):
        if self._start is None:
            return
        pass_index, layer, before = self._start
        self._start = None
        self._record_update(pass_index, layer, "layer", before, pair, self._pair_mask)

    def _record_update(self, pass_index, layer, scope, before, after, pair_mask):
        start = time.perf_counter()
        tiles, tokens = update_stats(before, after, pair_mask, self.tile, self.update_band)
        if not (bool(torch.isfinite(tiles).all()) and bool(torch.isfinite(tokens).all())):
            raise RuntimeError(f"a non-finite value in the grid or its update at pass {pass_index}, layer {layer}, "
                               f"{scope} (stop rule 3)")
        self.update[(pass_index, layer, scope)] = (tiles.cpu(), tokens.cpu())
        self.seconds += time.perf_counter() - start

    @torch.no_grad()
    def attention(self, pass_index, layer, w_att, act, *, transpose, node, params, scope, pair_mask, seq_mask, policy,
                  conventions):
        """The margins before the node, then the production node with the dump's copies, then its update."""
        self._pair_mask = pair_mask
        if pass_index in self.margin_passes and layer in self.update_layers:
            self._record_margins(pass_index, layer, node, act, transpose=transpose, params=params, scope=scope,
                                 pair_mask=pair_mask, seq_mask=seq_mask)
        before = act.clone() if pass_index in self.update_passes and layer in self.update_layers else None
        dump = pass_index in self.dump_passes and layer in self.dump_layers
        with self._dump_flash(pass_index, layer, node, seq_mask, transpose) if dump else contextlib.nullcontext():
            gpu.triangle_attention(w_att, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)
        if before is not None:
            self._record_update(pass_index, layer, node, before, act, pair_mask)

    def dump_rows(self, node, seq_mask):
        """The node's sampled rows of the dump, drawn once for the fold with the margin record's seed at the first
        dump pass and layer."""
        if node not in self._dump_rows:
            seed = row_seed(self.name, self.dump_passes[0], self.dump_layers[0], node)
            self._dump_rows[node] = sample_rows(seq_mask.to(torch.bool), self.rows, seed).cpu()
        return self._dump_rows[node]

    @contextlib.contextmanager
    def _dump_flash(self, pass_index, layer, node, seq_mask, transpose):
        """The production node with a wrapper of its flash step that copies the sampled rows' inputs and output of
        each band's call. The bands come in order of their first row (``src/ops/triangle.py:91-93``).

        A wrapper of the node's projections makes the float32 capture (gate 39's item B6). It runs each call again
        on the same input, scales and weights with a float32 output (``src/ops/triangle.py:151-152,173-174``). The
        first call is the pair bias of the whole grid, and each later one the q, k, v and gate of a band. The Triton
        kernel writes its float32 sum there and drops only its last rounding to BF16
        (``src/kernels/_linear_triton.py:82-85``), and its launch reads the input's dtype, not the output's
        (``:152,159``). The PyTorch backend rounds to BF16 before it writes (``src/kernels/fused_linear.py:51-53``),
        so there the capture is a plain upcast, which ``float32_finer`` shows as 0."""
        idx = self.dump_rows(node, seq_mask)
        at = {int(r): i for i, r in enumerate(idx.tolist())}
        rows = len(at)
        got = {}
        seen = [0]
        original = triangle_ops.flash_attention
        project = triangle_ops.layer_norm_linear
        wide = {}
        projected = [0]

        def capture(x, scale, offset, weight, *, out=None, **kwargs):
            result = project(x, scale, offset, weight, out=out, **kwargs)
            start = time.perf_counter()
            again = functools.partial(project, x, scale, offset, weight, **kwargs)
            if "bias" not in wide:  # the pair bias [N, N, H], written into a view of the bias [H, N, N]
                if out is None:
                    raise RuntimeError(f"the first projection of the node at pass {pass_index}, layer {layer}, {node} "
                                       "is not its pair bias")
                wide["bias"] = again(out=torch.empty(result.shape, dtype=torch.float32, device=x.device))
                wide["bias"] = wide["bias"].permute(2, 0, 1).contiguous().cpu()
            else:  # a band's projection, [R, N, 4 H D], or [N, R, 4 H D] when transposed
                axis = 1 if transpose else 0
                band, r0 = x.shape[axis], projected[0]
                projected[0] += band
                pick = [(b, at[r0 + b]) for b in range(band) if r0 + b in at]
                if pick:
                    full = again(out=torch.empty(result.shape, dtype=torch.float32, device=x.device))
                    taken = full.index_select(axis, torch.tensor([b for b, _ in pick], device=x.device))
                    taken = (taken.transpose(0, 1) if transpose else taken).cpu()  # [picked, N, 4 H D]
                    if "proj" not in wide:
                        wide["proj"] = torch.empty((rows, *taken.shape[1:]), dtype=torch.float32)
                    wide["proj"][torch.tensor([i for _, i in pick])] = taken
                    del full, taken
            self.seconds += time.perf_counter() - start
            return result

        def patched(q, k, v, **kwargs):
            result = original(q, k, v, **kwargs)
            start = time.perf_counter()
            band, r0 = q.shape[0], seen[0]
            seen[0] += band
            pick = [(b, at[r0 + b]) for b in range(band) if r0 + b in at]
            if "bias" not in got:
                got["bias"] = kwargs["bias"][0].detach().cpu().clone()
                for name, t in (("q", q), ("k", k), ("v", v), ("out", kwargs.get("out", result))):
                    got[name] = torch.empty((rows, *t.shape[1:]), dtype=t.dtype)
                got["key_mask"] = torch.zeros((rows, kwargs["key_mask"].shape[-1]), dtype=torch.bool)
                self.mask_mode = kwargs["mask_mode"]
            if pick:
                local = torch.tensor([b for b, _ in pick], device=q.device)
                place = torch.tensor([i for _, i in pick])
                for name, t in (("q", q), ("k", k), ("v", v), ("out", kwargs.get("out", result)),
                                ("key_mask", kwargs["key_mask"])):
                    got[name][place] = t.index_select(0, local).cpu().to(got[name].dtype)
            self.seconds += time.perf_counter() - start
            return result

        triangle_ops.flash_attention = patched
        triangle_ops.layer_norm_linear = capture
        try:
            yield
        finally:
            triangle_ops.flash_attention = original
            triangle_ops.layer_norm_linear = project
        if seen[0] != seq_mask.shape[0] or "bias" not in got:
            raise RuntimeError(f"the dump's flash wrapper saw {seen[0]} rows of {seq_mask.shape[0]} at pass "
                               f"{pass_index}, layer {layer}, {node}")
        if projected[0] != seq_mask.shape[0] or "proj" not in wide:
            raise RuntimeError(f"the float32 capture saw {projected[0]} rows of {seq_mask.shape[0]} at pass "
                               f"{pass_index}, layer {layer}, {node}")
        start = time.perf_counter()
        device = seq_mask.device
        bias = got["bias"]
        again = original(*(got[name].to(device) for name in DUMP_INPUTS),
                         bias=bias.to(device)[None].expand(rows, *bias.shape), key_mask=got["key_mask"].to(device),
                         mask_mode=self.mask_mode, backend=self.policy.backend)
        rerun = float((again.cpu().float() - got.pop("out").float()).abs().max())
        heads, dim = got["q"].shape[1], got["q"].shape[-1]
        proj = wide["proj"].unflatten(-1, (-1, heads, dim)).permute(2, 0, 3, 1, 4)  # [q k v gate, R, H, N, D]
        for i, name in enumerate(DUMP_INPUTS):  # the order of the node's split (src/ops/triangle.py:175)
            got[f"{name}_float32"] = proj[i].contiguous()
        got["bias_float32"] = wide["bias"]
        counts = [float32_capture_counts(got[f"{name}_float32"], got[name]) for name in CAPTURED]
        if self._seq_mask is None:
            self._seq_mask = seq_mask.to(torch.bool).cpu()
        self.dumps[(pass_index, layer, node)] = dict(got, rerun=rerun, float32_mismatches=[m for m, _ in counts],
                                                     float32_finer=[f for _, f in counts])
        self.seconds += time.perf_counter() - start

    def _record_margins(self, pass_index, layer, node, act, *, transpose, params, scope, pair_mask, seq_mask):
        start = time.perf_counter()
        valid = seq_mask.to(torch.bool)
        n = act.shape[0]
        idx = sample_rows(valid, self.rows, row_seed(self.name, pass_index, layer, node))
        rows_in = _take_rows(act, idx, transpose)
        p = ParamScope(self.params32(params), scope, layer).child("pair_attention2" if transpose else "pair_attention1")
        n_row_tiles = -(-n // self.margin_tile)
        totals = None
        with full_float32_matmul():
            ref = self._reference_inputs(p, act, rows_in, idx, pair_mask, transpose)
            heads = ref["bias"].shape[0]
            per_chunk = max(1, self.logit_bytes // (heads * n * n * 4))
            for lo in range(0, idx.numel(), per_chunk):
                hi = min(lo + per_chunk, idx.numel())
                logits = self._logits(ref, lo, hi)
                key_valid = ref["key_mask"][lo:hi]
                entry = key_valid[:, None, None, :] & valid[None, None, :, None]
                if not bool(torch.isfinite(logits.masked_fill(~entry, 0.0)).all()):
                    raise RuntimeError(f"a non-finite score at pass {pass_index}, layer {layer}, {node} "
                                       "(stop rule 3)")
                got = margin_counts(logits, key_valid, valid, idx[lo:hi] // self.margin_tile, n_row_tiles,
                                    thresholds=self.thresholds, tile=self.margin_tile, chunk=self.chunk,
                                    run_keys=self.run_keys, chunk_run_keys=self.chunk_run_keys)
                totals = got if totals is None else {key: totals[key] + got[key] for key in totals}
                del logits, entry
        self.margins[(pass_index, layer, node)] = {key: value.cpu() for key, value in totals.items()}
        self.seconds += time.perf_counter() - start

    # ---- the arrays of the record

    def arrays(self):
        """``{record: {array: numpy}}`` of the records that ran, with the axes of :func:`axes`."""
        out = {}
        if "update" in self.records:
            passes, layers = self.update_passes, self.update_layers
            first = next(iter(self.update.values()), None)
            if first is not None:
                tile_shape, token_shape = first[0].shape, first[1].shape
                tiles = np.zeros((len(passes), len(layers), len(SCOPES), *tile_shape))
                tokens = np.zeros((len(passes), len(layers), len(SCOPES), *token_shape))
                present = np.zeros((len(passes), len(layers), len(SCOPES)), dtype=bool)
                for (p, layer, scope), (t, k) in self.update.items():
                    at = (passes.index(p), layers.index(layer), SCOPES.index(scope))
                    tiles[at], tokens[at], present[at] = t.numpy(), k.numpy(), True
                out["update"] = dict(passes=np.array(passes), layers=np.array(layers), tiles=tiles, tokens=tokens,
                                     present=present)
        if "margins" in self.records:
            passes, layers = self.margin_passes, self.update_layers
            first = next(iter(self.margins.values()), None)
            if first is not None:
                arrays = {key: np.zeros((len(passes), len(layers), len(NODES), *value.shape))
                          for key, value in first.items()}
                present = np.zeros((len(passes), len(layers), len(NODES)), dtype=bool)
                for (p, layer, node), got in self.margins.items():
                    at = (passes.index(p), layers.index(layer), NODES.index(node))
                    for key, value in got.items():
                        arrays[key][at] = value.numpy()
                    present[at] = True
                out["margins"] = dict(passes=np.array(passes), layers=np.array(layers), present=present, **arrays)
        if "dump" in self.records and self.dumps:
            out["dump"] = self._dump_arrays()
        return out

    def _dump_arrays(self):
        passes, layers = self.dump_passes, self.dump_layers
        first = next(iter(self.dumps.values()))
        cells = (len(passes), len(layers), len(NODES))
        arrays = {name: np.zeros((*cells, *first[name].shape), dtype=np.int16) for name in CAPTURED}
        arrays.update({f"{name}_float32": np.zeros((*cells, *first[name].shape), dtype=np.float32)
                       for name in CAPTURED})
        counts = {key: np.zeros((*cells, len(CAPTURED)), dtype=np.int64)
                  for key in ("float32_mismatches", "float32_finer")}
        key_mask = np.zeros((*cells, *first["key_mask"].shape), dtype=bool)
        rerun = np.full(cells, np.nan)
        present = np.zeros(cells, dtype=bool)
        for (p, layer, node), got in self.dumps.items():
            at = (passes.index(p), layers.index(layer), NODES.index(node))
            for name in CAPTURED:
                arrays[name][at] = bf16_bits(got[name])
                arrays[f"{name}_float32"][at] = got[f"{name}_float32"].numpy()
            for key, value in counts.items():
                value[at] = got[key]
            key_mask[at], rerun[at], present[at] = got["key_mask"].numpy(), got["rerun"], True
        rows = np.full((len(NODES), first["q"].shape[0]), -1, dtype=np.int64)
        for node, idx in self._dump_rows.items():
            rows[NODES.index(node)] = idx.numpy()
        return dict(passes=np.array(passes), layers=np.array(layers), present=present, rows=rows, key_mask=key_mask,
                    seq_mask=self._seq_mask.numpy(), rerun_max_abs_diff=rerun, **arrays, **counts)

    def settings(self):
        reruns = [got["rerun"] for got in self.dumps.values()]
        mismatches = [sum(got["float32_mismatches"]) for got in self.dumps.values()]
        finer = [min(got["float32_finer"]) for got in self.dumps.values()]
        # one line of the JSON for each cell, which the record job's log prints (attention_inputs_record.sh)
        by_cell = {f"pass {p} layer {layer} {node}": f"mismatches {m} finer {f}"
                   for (p, layer, node), m, f in zip(self.dumps, mismatches, finer, strict=True)}
        return dict(records=list(self.records), update_passes=list(self.update_passes),
                    margin_passes=list(self.margin_passes), layers=list(self.update_layers), rows=self.rows,
                    update_tile=self.tile, margin_tile=self.margin_tile, chunk_queries=self.chunk[0],
                    chunk_keys=self.chunk[1], running_max_keys=self.run_keys,
                    running_chunk_max_keys=self.chunk_run_keys, maxima=list(MAXIMA), weight_steps=list(WEIGHT_STEPS),
                    thresholds=list(self.thresholds), x_bins=X_BINS, w_bins=W_BINS, w_decades=W_DECADES,
                    dump_passes=list(self.dump_passes), dump_layers=list(self.dump_layers),
                    dump_cells=len(self.dumps), dump_mask_mode=self.mask_mode,
                    dump_rerun_max_abs_diff=max(reruns) if reruns else None, dump_dtype="bfloat16 bits as int16",
                    dump_float32_mismatches=sum(mismatches) if mismatches else None,
                    dump_float32_finer_min=min(finer) if finer else None, dump_float32_cells=by_cell,
                    record_seconds=round(self.seconds, 1))


def bf16_bits(t):
    """The bits of a BF16 tensor as an int16 numpy array, which numpy can hold."""
    if t.dtype != torch.bfloat16:
        raise ValueError(f"the dump keeps the node's BF16 inputs, got {t.dtype}")
    return t.contiguous().view(torch.int16).numpy()


def bf16_from_bits(bits):
    """The BF16 tensor of :func:`bf16_bits`'s int16 array."""
    return torch.from_numpy(np.ascontiguousarray(bits, dtype=np.int16)).view(torch.bfloat16)


def float32_capture_counts(capture, stored):
    """``(mismatches, finer)`` of a float32 ``capture`` of the BF16 tensor ``stored``: the elements whose rounding
    to BF16 does not give ``stored``'s bits, and those that differ from ``stored`` itself. The node's own float32
    sum gives no mismatch and keeps the bits below BF16, so nearly every element is finer. A plain upcast of
    ``stored`` gives none finer."""
    if capture.dtype != torch.float32 or stored.dtype != torch.bfloat16 or capture.shape != stored.shape:
        raise ValueError(f"a float32 capture of a BF16 tensor of one shape, got {capture.dtype} "
                         f"{tuple(capture.shape)} and {stored.dtype} {tuple(stored.shape)}")
    mismatches = int((capture.to(torch.bfloat16).view(torch.int16) != stored.view(torch.int16)).sum())
    return mismatches, int((capture != stored.float()).sum())


def axes():
    """The axes of each array of the records, as the JSON of a record names them."""
    tile = ["pass", "layer", "scope", "stat", "row_tile", "column_tile"]
    margin_tile = ["pass", "layer", "node", "row_tile", "query_tile"]
    by_t = ["pass", "layer", "node", "maximum", "t", "row_tile", "query_tile"]
    return dict(update=dict(tiles=tile, tokens=["pass", "layer", "scope", "side", "stat", "token"],
                            present=["pass", "layer", "scope"], scopes=list(SCOPES), stats=list(UPDATE_STATS),
                            sides=["row", "column"]),
                margins=dict(scores=margin_tile, softmaxes=margin_tile, chunks=margin_tile, above=by_t, mass=by_t,
                             chunks_above=by_t, x_hist=["pass", "layer", "node", "maximum", "t", "bin"],
                             w_hist=["pass", "layer", "node", "maximum", "t", "bin"],
                             present=["pass", "layer", "node"], nodes=list(NODES), maxima=list(MAXIMA)),
                dump=dict(**{name: ["pass", "layer", "node", "row", "head", "token", "channel"] for name in DUMP_INPUTS},
                          **{f"{name}_float32": ["pass", "layer", "node", "row", "head", "token", "channel"]
                             for name in DUMP_INPUTS},
                          bias=["pass", "layer", "node", "head", "query", "key"],
                          bias_float32=["pass", "layer", "node", "head", "query", "key"],
                          float32_mismatches=["pass", "layer", "node", "input"],
                          float32_finer=["pass", "layer", "node", "input"], inputs=list(CAPTURED),
                          key_mask=["pass", "layer", "node", "row", "key"], seq_mask=["token"], rows=["node", "row"],
                          rerun_max_abs_diff=["pass", "layer", "node"], present=["pass", "layer", "node"],
                          nodes=list(NODES)))


DEFINITIONS = dict(
    update="after - before in float32 from the two BF16 grids, over the valid pairs; scope layer is the whole block",
    under_half_bf16_step="elements whose |after - before| is below half the BF16 step of before: the in-place BF16 "
                         "add rounded the update away, so the stored change is zero",
    token_margins="the sums of each token's row (side row) and column (side column) of the grid",
    margin="m - s in natural-log units; m is the maximum of the key tiles of running_max_keys keys before the "
           "score's own tile (running; none for the first tile), the final maximum (final, the bound), or the maximum "
           "of the key chunks of running_chunk_max_keys keys before the score's own chunk (running_chunk)",
    chunk="chunk_queries consecutive queries by the chunk_keys keys of one key chunk, in one sampled row and one head, "
          "aligned at multiples of both from index 0; the sampled rows hold all their queries, so no rows are "
          "regrouped; a chunk with no valid score does not count",
    x="scores with a margin above t over the valid scores", w="the softmax mass of those scores over the softmaxes",
    c="chunks wholly above t over the chunks", rows="each sampled row is a grid row (a column for the ending node), "
    "drawn by sample_rows from a CPU generator seeded with row_seed(name, pass, layer, node)",
    dump="the inputs of the production node's flash step for the dump's sampled rows, copied from each band's call: "
         "q, k and v [R, H, N, D] as the kernel reads them (q not scaled), the bias [H, N, N] and the rows' key mask, "
         "in BF16 bits as int16; seq_mask marks the valid tokens of the bucket",
    dump_rows="the dump's rows of a node are drawn once for the fold by sample_rows with row_seed(name, first dump "
              "pass, first dump layer, node), so every pass and layer of the dump reads the same rows",
    rerun_max_abs_diff="the largest difference between the flash step run again on the dumped inputs and the node's "
                       "own output of the same rows",
    float32_capture="q, k, v and the bias of the dump in float32 (<input>_float32): the node's projection calls run "
                    "again on the same input, scales and weights with a float32 output, so the Triton kernel drops "
                    "only its last rounding to BF16; the PyTorch backend rounds before it writes, so there the "
                    "capture is a plain upcast",
    float32_mismatches="the elements of each input's capture whose rounding to BF16 is not the dumped bits",
    float32_finer="the elements of each input's capture that differ from the dumped BF16 value; 0 for a plain upcast",
    dump_float32_cells="each cell's float32_mismatches summed over q, k, v and the bias, and its smallest "
                       "float32_finer; dump_float32_mismatches sums them over the cells, and dump_float32_finer_min "
                       "takes the smallest",
)


class RecordStack(ProbeStack):
    """:class:`ProbeStack` for ``TrunkOps.pairformer_stack`` that also counts the passes of a fold without a probe.

    With a probe, the trunk pairformer's scope runs :class:`ProbeStack` and then :meth:`RecordProbe.stack_end`.
    Without one, and on every other scope, the production stack runs unchanged."""

    def __init__(self, policy, production, probe=None, conventions=AF3_TRUNK_CONVENTIONS):
        super().__init__(policy, probe, conventions)
        self.production = production

    def __call__(self, params, pair, single, pair_mask, seq_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None,
                 inplace=True):
        if self.probe is None or scope != TRUNK_PAIRFORMER_SCOPE:
            if scope == TRUNK_PAIRFORMER_SCOPE:
                self.passes += 1
            return self.production(params, pair, single, pair_mask, seq_mask, scope=scope, num_layers=num_layers)
        pair, single = super().__call__(params, pair, single, pair_mask, seq_mask, scope=scope,
                                        num_layers=num_layers, inplace=inplace)
        self.probe.stack_end(self.passes, pair)
        return pair, single


# ------------------------------------------------------------------ files


def write_record(folder, name, meta, arrays):
    """``<name>_<record>.npz`` for each record of ``arrays`` and ``<name>_record.json`` with ``meta``, the axes and
    the definitions. Each file goes through a temporary file, and the JSON comes last. The dump's BF16 bits gain
    little from compression, so its file is not compressed."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    files = {}
    for record, data in arrays.items():
        path = folder / f"{name}_{record}.npz"
        tmp = folder / f"{name}_{record}.tmp.npz"
        (np.savez if record == "dump" else np.savez_compressed)(tmp, **data)
        tmp.replace(path)
        files[record] = path.name
    entry = dict(meta, files=files, axes=axes(), definitions=DEFINITIONS)
    tmp = folder / f"{name}_record.json.tmp"
    tmp.write_text(json.dumps(entry, indent=2) + "\n")
    tmp.replace(folder / f"{name}_record.json")
    return entry


def read_record(path):
    """The JSON of a record and ``{record: {array: numpy}}`` of its files."""
    path = Path(path)
    entry = json.loads(path.read_text())
    arrays = {}
    for record, name in entry.get("files", {}).items():
        with np.load(path.parent / name) as data:
            arrays[record] = {key: data[key] for key in data.files}
    return entry, arrays


# ------------------------------------------------------------------ --dry


def dry_passes(stack, params, pair, single, pair_mask, seq_mask, num_layers, passes):
    """``passes`` passes of ``stack``: the first on the random input, each later one on the input plus the last
    output, as the sparsity probe's dry trunk (``benchmarks/run/triattn_sparsity.py:1034-1042``)."""
    out_pair = out_single = None
    for _ in range(passes):
        p_in = pair if out_pair is None else pair + out_pair.float()
        s_in = single if out_single is None else single + out_single.float()
        out_pair, out_single = stack(params, p_in, s_in, pair_mask, seq_mask, scope=TRUNK_PAIRFORMER_SCOPE,
                                     num_layers=num_layers)
    return out_pair, out_single


def dry_layer_norm_linear(x, scale, offset, weight, *, out=None, fast_variance, backend):
    """The dry run's stand-in for the Triton kernel of triangle attention's projections, whose float32 output the
    capture reads. The PyTorch backend rounds its product to BF16 before it writes a float32 ``out``
    (``src/kernels/fused_linear.py:51-53``), so on the CPU its capture is a plain upcast. The stand-in rounds as the
    kernel does (``src/kernels/_linear_triton.py:32-33,82-85``): the LayerNorm in float32, rounded to ``x``'s
    dtype, the products summed in float32, and one rounding to ``out``'s dtype. It takes the keywords of triangle
    attention's calls only (``src/ops/triangle.py:151-152,173-174``), so the LayerNorm keeps its default epsilon."""
    del backend
    normed = layer_norm(x, scale, offset, fast_variance=fast_variance)
    with full_float32_matmul():
        y = (normed.float() @ weight.to(x.dtype).float()).to(x.dtype if out is None else out.dtype)
    return y if out is None else out.copy_(y)


@contextlib.contextmanager
def dry_projections():
    """Triangle attention's projections on :func:`dry_layer_norm_linear` inside the block."""
    production = triangle_ops.layer_norm_linear
    triangle_ops.layer_norm_linear = dry_layer_norm_linear
    try:
        yield
    finally:
        triangle_ops.layer_norm_linear = production


def dry_run(out_dir):
    """The records on the CPU at 20 tokens, with triangle attention's projections on :func:`dry_layer_norm_linear`
    in both runs. The float32 capture must round to the dumped bits in every input of every cell, and it must keep
    bits below BF16 in each, which a plain upcast of the dump does not. Returns the checks."""
    params = _trunk_pairformer(random_official_params(seed=DRY_WEIGHTS_SEED, scale=DRY_WEIGHTS_SCALE))
    pair, single, pair_mask, seq_mask = pair_inputs(DRY_LENGTH, "cpu")
    policy = dry_policy()
    pair_mask, seq_mask = pair_mask.to(policy.dtype), seq_mask.to(policy.dtype)  # as the trunk passes them
    production = functools.partial(fast_pairformer_stack, policy=policy, inplace=True)
    with dry_projections():
        plain = dry_passes(RecordStack(policy, production), params, pair, single, pair_mask, seq_mask, DRY_LAYERS,
                           DRY_PASSES)
        probe = RecordProbe(name=DRY_NAME, tokens=int(seq_mask.sum()), bucket=DRY_LENGTH, policy=policy,
                            passes=DRY_PASSES, update_layers=DRY_UPDATE_LAYERS, margin_passes=DRY_MARGIN_PASSES,
                            dump_passes=DRY_DUMP_PASSES, dump_layers=DRY_DUMP_LAYERS, rows=DRY_ROWS,
                            update_tile=DRY_UPDATE_TILE, margin_tile=DRY_MARGIN_TILE, chunk=DRY_CHUNK,
                            run_keys=DRY_RUNNING_MAX_KEYS, chunk_run_keys=DRY_CHUNK_RUNNING_MAX_KEYS,
                            logit_bytes=DRY_LOGIT_BYTES)
        stack = RecordStack(policy, production, probe)
        rng = torch.get_rng_state()
        probed = dry_passes(stack, params, pair, single, pair_mask, seq_mask, DRY_LAYERS, DRY_PASSES)
    cells = len(DRY_DUMP_PASSES) * len(DRY_DUMP_LAYERS) * len(NODES)
    dumps = probe.dumps.values()
    checks = dict(passes=stack.passes == DRY_PASSES,
                  grid_identical=torch.equal(plain[0], probed[0]) and torch.equal(plain[1], probed[1]),
                  cpu_generator_unmoved=torch.equal(rng, torch.get_rng_state()),
                  dump_reproduces=len(probe.dumps) == cells and all(d["rerun"] == 0.0 for d in dumps),
                  float32_capture=len(probe.dumps) == cells and all(
                      not any(d["float32_mismatches"]) and all(d["float32_finer"]) for d in dumps))
    meta = dict(complex=DRY_NAME, tokens=probe.tokens, bucket=DRY_LENGTH, passes=stack.passes, checks=checks,
                device="cpu", weights=f"random seed {DRY_WEIGHTS_SEED}", **probe.settings())
    write_record(out_dir, DRY_NAME, meta, probe.arrays())
    return checks


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dry", action="store_true", help="the CPU run at 20 tokens with random weights")
    parser.add_argument("--out-dir", required=True)
    args = parser.parse_args(argv)
    if not args.dry:
        parser.error("only --dry runs here; a fold runs the records through benchmarks/run/record_fold.py")
    checks = dry_run(args.out_dir)
    print(f"{DRY_NAME}: checks {json.dumps(checks)}, record in {args.out_dir}")
    return 0 if all(checks.values()) else 3


if __name__ == "__main__":
    sys.exit(main())
