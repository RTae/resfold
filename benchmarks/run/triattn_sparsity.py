"""Probe triangle-attention key mass and sparse-output error without changing the trunk grid.

The probe reads full bias before production bands update in place, using independent CPU row draws.
Selectors share the production BF16 bias; padded keys never enter a selection.
Dropped bias stays finite: float32's minimum would overflow during the flash kernel's LOG2_E scaling.
Mass histograms pool softmaxes rather than medians; M2 and M3 retain their float32 reference protocols.
Checks compare unprobed and probed trunks, repeated references and production-node outputs.

See README.md for real-batch probing, the CPU dry path and verdict/gain commands.
"""

from __future__ import annotations

import os

if __name__ == "__main__":
    from src.runtime.allocator import SCRIPT_DEFAULT, VARIABLES

    # Before torch loads, so that PyTorch reads it: StreamFold's default allocator, expandable segments.
    if not any(name in os.environ for name in VARIABLES):
        os.environ["PYTORCH_CUDA_ALLOC_CONF"] = SCRIPT_DEFAULT

import argparse  # noqa: E402
import collections  # noqa: E402
import contextlib  # noqa: E402
import csv  # noqa: E402
import dataclasses  # noqa: E402
import functools  # noqa: E402
import importlib.metadata  # noqa: E402
import json  # noqa: E402
import math  # noqa: E402
import re  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
import zlib  # noqa: E402
from pathlib import Path  # noqa: E402

import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402

import src.ops.triangle as triangle_ops  # noqa: E402
from benchmarks.accuracy.operation_error import (  # noqa: E402
    DRY_CHUNK_MIB,
    MIB,
    _trunk_pairformer,
    chunk_plan,
    pair_inputs,
    per_vector_errors,
    plain_transition,
    plain_triangle_attention,
    plain_triangle_multiplication,
)
from benchmarks.run.gate_status import commit  # noqa: E402
from src.kernels.constants import ADDITIVE_MASK_VALUE, FLOAT32_MIN, QUERY_BLOCK_ROWS  # noqa: E402
from src.kernels.fused_linear import gated_projection, layer_norm_linear  # noqa: E402
from src.kernels.primitives import full_float32_matmul, linear  # noqa: E402
from src.models.af3 import ParamScope, load_official_params, random_official_params  # noqa: E402
from src.models.af3.fast_trunk import (  # noqa: E402
    AF3_TRUNK_CONVENTIONS,
    fast_pairformer_stack,
    pairformer_block,
)
from src.models.af3.trunk import INCOMING, OUTGOING, TRUNK_PAIRFORMER_SCOPE, _layers, _ln  # noqa: E402
from src.ops.triangle import TriangleAttentionBands  # noqa: E402
from src.runtime.allocator import allocator_in_effect  # noqa: E402
from src.runtime.memory import working_copy  # noqa: E402
from src.runtime.policy import FastPolicy  # noqa: E402
from src.stacks import gpu  # noqa: E402

__all__ = ["ERROR_COLUMNS", "MASS_COLUMNS", "Pool", "Probe", "ProbeStack", "Selections", "chunk_masses",
           "first_keys", "gain_table", "k_count", "main", "masked_bias", "pair_updates", "parse_args", "read_rows",
           "sample_rows", "sparse_attention", "tile_keys", "tile_mass", "verdict"]

ROOT = Path(__file__).resolve().parents[2]
FIGURES = ROOT / "benchmarks" / "figures" / "data" / "streamfold"
FOLD_RECORDS = FIGURES / "tier3_folds.csv"
# The token record of the long-input inputs, which the fold records lack (the attention density gate's B2). The wholes
# take the draw's counts (/mnt/fuse4_data/tae/long_input/draw/targets.csv), which equal the seed-1 lines of their
# featurisation logs. The cores take the seed-1 lines of their folds' logs
# (/mnt/fuse4_data/tae/long_input/run_core/logs).
LONG_INPUT_TOKENS = {"7N5D": 5460, "9OT1": 5839, "9CAP": 5828, "8ZSH": 7664, "9Z6Z": 7560,
                     "7N5D_core": 3138, "9OT1_core": 3436, "8ZSH_core": 3402, "9Z6Z_core": 3584}

# The settings of the gate's "Settings" and "The measures".
ROWS = 32
TRUNK_PASSES = 3
PROBED_PASSES = (1, 3)
K_FRACTIONS = ("1/16", "1/8", "1/4")
TILE = QUERY_BLOCK_ROWS  # 64 queries and 64 keys, the flash kernel's tile (src/kernels/constants.py:67-68)
M3_PASS = 3
M3_LAYERS = (0, 3, 23, 47)
MEASURES = ("M1", "M2", "M3")
SELECTORS = ("token", "tile", "bias_only", "shared_oracle", "row_oracle")
NODES = ("starting", "ending")
SHARES = (0.90, 0.97, 0.99)
DROPPED_BIAS = -ADDITIVE_MASK_VALUE  # finite: the float32 minimum overflows in the kernel (the docstring)
PLAIN_REFERENCE_MAX_TOKENS = 2048  # the plain block peaked at 16.1 GiB at 2048 tokens (the gate's Harness)
HIST_BINS = 10_000
CHUNK_MIB = 512  # the float32 logits of one chunk of sampled rows
FUSED_PLAIN_BAR = 1e-4  # S3: the fused float32 block against the plain one, at the median vector
# --dry: 20 tokens with 3 masked, 4 layers, tiles of 4 so that a tile is smaller than the grid, bands of 7 and 5 rows
# as in the CPU tests, and chunks of 3 sampled rows, so that both halves end in a tail chunk.
DRY_LENGTH = 20
DRY_LAYERS = 4
DRY_TILE = 4
DRY_BAND_ROWS = 7
DRY_TRIMUL_BAND_ROWS = 5
DRY_LOGIT_BYTES = 20_000
DRY_WEIGHTS_SEED = 4
DRY_WEIGHTS_SCALE = 0.05
DRY_NAME = "dry"

# The bars and the stop rules of the gate's "Decision rule" and "Stop rules".
G1_MASS, G1_SHARE = 0.90, 0.90
G2_MEDIAN, G2_WORST, G2_SHARE = 3.0, 5.0, 0.90
G4_BYPASS_SHARE, G4_UPDATE = 0.25, 0.10
S1_CAPTURE, S1_SHARED = 0.80, 0.90
S2_ROW = 0.90
SHORT = ("8APQ", "7TSF")
COMPLEXES = ("8APQ", "7TSF", "21RS", "9RVY", "9Q1E")
M3_COMPLEXES = ("8APQ", "7TSF", "21RS", "9RVY")

# The configuration of every row: the trunk's passes, precision, bands and products, and the run's card and code.
CONFIG_COLUMNS = ["trunk_passes", "trunk_precision", "band_rows", "trimul_band_rows", "trimul_contraction",
                  "trunk_matmul_precision", "gpu", "weights", "allocator", "torch", "triton", "commit", "job", "restart"]
MASS_COLUMNS = ["complex", "tokens", "bucket", "pass", "layer", "node", "head", "selector", "k_fraction", "k", "tile",
                "rows", "softmaxes", "share_90", "share_97", "share_99", "p01", "p10", "p50", "mean",
                "ratio_to_row_oracle_median", "k97_median", "k99_median", "seed", "status", "seconds",
                *CONFIG_COLUMNS]
ERROR_COLUMNS = ["measure", "complex", "tokens", "bucket", "pass", "layer", "node", "arm", "precision", "k_fraction",
                 "k", "tile", "reference", "rows", "vectors", "attention_median", "attention_worst", "update_median",
                 "update_worst", "output_median", "output_worst", "seed", "status", "seconds", *CONFIG_COLUMNS]
MASS_KEY = ("complex", "pass", "layer", "node", "head", "selector", "k_fraction")
ERROR_KEY = ("measure", "complex", "pass", "layer", "node", "arm", "precision", "k_fraction", "reference")
CHECKS = ("tokens_match", "unprobed_identical", "probed_identical", "reference_self_zero",
          "production_rows_identical", "masked_bias_ok", "fused_plain_close")

# ------------------------------------------------------------------ selections


def k_count(n, fraction):
    """``ceil(f n)`` for the fraction ``f`` written as ``"1/16"``."""
    num, den = (int(x) for x in fraction.split("/"))
    return -(-n * num // den)


def row_seed(name, pass_index, layer, node):
    """The seed of the sampled rows of one complex, pass, layer and node."""
    return zlib.crc32(f"{name}/{pass_index}/{layer}/{node}".encode())


def sample_rows(valid, count, seed):
    """``count`` valid tokens in a random order, from a CPU generator of their own: the rows (or columns) to probe."""
    tokens = torch.nonzero(valid.cpu()).flatten()
    order = torch.randperm(tokens.numel(), generator=torch.Generator().manual_seed(seed))[:count]
    return tokens[order].to(valid.device)


def first_keys(order, k, valid):
    """The first ``k`` keys of ``order`` ``[H, N, N]`` for each head and query, as a boolean ``[H, N, N]``. Padded
    keys are never selected."""
    keep = torch.zeros(order.shape, dtype=torch.bool, device=order.device)
    keep.scatter_(-1, order[..., :k], True)
    return keep & valid[None, None, :]


def tile_mass(weights, tile):
    """The weights ``[H, N, N]`` summed in tiles of ``tile`` queries and ``tile`` keys: ``[H, Tq, Tk]``. A tail tile
    holds fewer tokens."""
    heads, n, _ = weights.shape
    tiles = -(-n // tile)
    pad = tiles * tile - n
    padded = F.pad(weights, (0, pad, 0, pad))
    return padded.view(heads, tiles, tile, tiles, tile).sum(dim=(2, 4))


def tile_keys(pooled, k, tile, valid):
    """The ``ceil(k / tile)`` key tiles with the most pooled mass for each head and query tile, as a boolean
    ``[H, N, N]`` of their valid keys."""
    n = valid.shape[0]
    count = min(-(-k // tile), pooled.shape[-1])
    chosen = torch.sort(pooled, dim=-1, descending=True, stable=True).indices[..., :count]
    tiles = torch.zeros(pooled.shape, dtype=torch.bool, device=pooled.device).scatter_(-1, chosen, True)
    keep = tiles.repeat_interleave(tile, dim=1).repeat_interleave(tile, dim=2)[:, :n, :n]
    return keep & valid[None, None, :]


def chunk_masses(weights, order, ks, tile, shared=None):
    """The mass of each selector at each ``K`` for softmax weights ``[r, H, Q, N]`` of ``r`` rows and ``Q`` queries.

    ``order`` ``[H, Q, N]`` sorts the keys by bias, largest first, so the token selector's mass at ``K`` is the sum of
    the first ``K`` weights in that order. The row oracle's is the sum of the ``K`` largest weights. ``tile`` and
    ``shared`` map each fraction to its kept keys ``[H, Q, N]``; without ``shared`` the shared oracle is not scored.
    Returns ``{(selector, f): [r, H, Q]}`` and ``{(selector, 97 or 99): [r, H, Q]}``, the keys that the token selector
    and the row oracle need for 97% and 99% of the mass."""
    n = weights.shape[-1]
    cs_row = weights.sort(dim=-1, descending=True).values.cumsum(-1)
    cs_tok = weights.gather(-1, order[None].expand(weights.shape[0], -1, -1, -1)).cumsum(-1)
    levels = {}
    for name, cs in (("row_oracle", cs_row), ("token", cs_tok)):
        for level in (97, 99):
            levels[(name, level)] = ((cs < level / 100).sum(-1) + 1).clamp(max=n)
    masses = {}
    for f, k in ks:
        # copies, so that a caller who keeps them does not keep the cumulative sums of the chunk
        masses[("row_oracle", f)] = cs_row[..., k - 1].clone()
        masses[("token", f)] = cs_tok[..., k - 1].clone()
        masses[("tile", f)] = (weights * tile[f][None]).sum(-1)
        if shared is not None:
            masses[("shared_oracle", f)] = (weights * shared[f][None]).sum(-1)
    return masses, levels


def masked_bias(bias, keep):
    """``bias`` with every key outside ``keep`` at the finite ``DROPPED_BIAS``, in the bias dtype."""
    return bias.masked_fill(~keep, DROPPED_BIAS)


class Selections:
    """The keys that the token and tile selectors keep at each ``K``, and the bias-only value, from one node's bias
    ``[H, N, N]``. Ties keep the key order (a stable sort)."""

    def __init__(self, bias, valid, ks, tile):
        b = bias.float().masked_fill(~valid[None, None, :], float("-inf"))
        self.order = torch.sort(b, dim=-1, descending=True, stable=True).indices  # largest bias first
        weights = torch.softmax(b, dim=-1)  # the bias-only softmax; a padded key takes no weight
        cum = weights.gather(-1, self.order).cumsum(-1)
        self.bias_only = {f: cum[..., k - 1].clone() for f, k in ks}  # [H, N]
        del cum
        self.token = {f: first_keys(self.order, k, valid) for f, k in ks}
        pooled = tile_mass(weights * valid[None, :, None].to(weights.dtype), tile)  # padded queries add nothing
        self.tile = {f: tile_keys(pooled, k, tile, valid) for f, k in ks}


# ------------------------------------------------------------------ the stack and its arms


@contextlib.contextmanager
def flash_patch(bias=None, *, expect=None, capture=None):
    """Patch the production node's flash step (``src.ops.triangle.flash_attention``), as
    ``benchmarks/kernels/ab_flash_tiles.py:45`` does, and restore it on exit (``ab_flash_tiles.py:60-61``).

    ``bias`` ``[H, N, N]`` replaces the bias of every call. ``expect`` is the bias it was selected from: the first call
    checks that the node passes that bias, so a selection always reads the node's own bias. ``capture``, a list, gets
    the ``out`` of each call: the attention output before the gate."""
    original = triangle_ops.flash_attention
    first = [True]

    def patched(q, k, v, **kwargs):
        if bias is not None:
            incoming = kwargs["bias"]
            if first[0] and expect is not None and not torch.equal(incoming[0], expect):
                raise RuntimeError("the node's flash step got another bias than the one the selection read")
            first[0] = False
            kwargs["bias"] = bias[None].expand(incoming.shape)
        result = original(q, k, v, **kwargs)
        if capture is not None:
            capture.append(kwargs.get("out", result))
        return result

    triangle_ops.flash_attention = patched
    try:
        yield
    finally:
        triangle_ops.flash_attention = original


def pair_updates(w, act, pair_mask, policy: FastPolicy, conventions, attention=None, *, bypass=False):
    """The five pair updates of ``gpu.pair_updates`` (``src/stacks/gpu.py:97-107``) with the same calls, in place.

    ``attention(w_att, act, transpose=..., node=...)`` runs each triangle attention node in place of
    ``gpu.triangle_attention``. ``bypass`` drops both nodes, as arXiv 2511.14781 did."""
    gpu.triangle_multiplication(w.triangle_multiplication_outgoing, act, pair_mask, outgoing=True, policy=policy,
                                conventions=conventions)
    gpu.triangle_multiplication(w.triangle_multiplication_incoming, act, pair_mask, outgoing=False, policy=policy,
                                conventions=conventions)
    if not bypass:
        for w_att, transpose, node in ((w.triangle_attention_starting, False, "starting"),
                                       (w.triangle_attention_ending, True, "ending")):
            if attention is None:
                gpu.triangle_attention(w_att, act, pair_mask, transpose=transpose, policy=policy,
                                       conventions=conventions)
            else:
                attention(w_att, act, transpose=transpose, node=node)
    gpu.transition(w.pair_transition, act, policy, conventions)


def _attention_bands(w_att, act, pair_mask, policy: FastPolicy, conventions):
    """The production node's object and its bias ``[H, N, N]``, built as ``src/ops/triangle.py:85-90`` builds them."""
    if not conventions.bias_from_untransposed:
        raise NotImplementedError("the probe masks the untransposed bias of both nodes, AF3's convention")
    attn = TriangleAttentionBands(pair_mask, w_att, dtype=act.dtype, backend=policy.backend,
                                  **conventions.triangle_attention())
    bias = attn.new_bias(act.shape[0], act.device)
    attn.bias_rows(act, bias, 0)
    return attn, bias


def sparse_attention(w_att, act, pair_mask, *, transpose, policy: FastPolicy, conventions, select):
    """The production node with the keys outside ``select(bias)`` dropped through the bias, in place. ``select`` reads
    the node's own bias, built from ``act`` as the node builds it."""
    _, bias = _attention_bands(w_att, act, pair_mask, policy, conventions)
    masked = masked_bias(bias, select(bias))
    with flash_patch(masked, expect=bias):
        gpu.triangle_attention(w_att, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)


class ProbeStack:
    """The trunk pairformer stack for ``TrunkOps.pairformer_stack``, with the signature of ``fast_pairformer_stack``.

    It counts its calls on the trunk pairformer's scope as the passes. With ``probe`` it calls ``probe.block_start`` at
    each block of a pass and ``probe.attention`` in place of each triangle attention node of a probed pass. Another
    scope, or no probe, runs the production calls only."""

    def __init__(self, policy: FastPolicy, probe=None, conventions=AF3_TRUNK_CONVENTIONS):
        self.policy, self.probe, self.conventions = policy, probe, conventions
        self.passes = 0

    @torch.no_grad()
    def __call__(self, params, pair, single, pair_mask, seq_mask, *, scope=TRUNK_PAIRFORMER_SCOPE, num_layers=None,
                 inplace=True):
        policy, conventions = self.policy, self.conventions
        probe = None
        if scope == TRUNK_PAIRFORMER_SCOPE:
            self.passes += 1
            probe = self.probe
        pass_index = self.passes
        blocks = [pairformer_block(ParamScope(params, scope, layer), single=True)
                  for layer in _layers(params, scope, num_layers)]
        # gpu.pairformer_stack (src/stacks/gpu.py:246-251)
        pair = working_copy(pair, policy.dtype, inplace=inplace)
        single = working_copy(single, policy.single_track_dtype, inplace=False)
        for layer, w in enumerate(blocks):
            attention = None
            if probe is not None:
                probe.block_start(pass_index, layer, pair)
                if probe.probes(pass_index):
                    attention = functools.partial(probe.attention, pass_index, layer, params=params, scope=scope,
                                                  pair_mask=pair_mask, seq_mask=seq_mask, policy=policy,
                                                  conventions=conventions)
            pair_updates(w.pair, pair, pair_mask, policy, conventions, attention)
            # the single track of _pairformer_iteration (src/stacks/gpu.py:150-153)
            pair_logits = gpu.add_extra_logit_bias(gpu._single_pair_logits(w, pair, policy, conventions), None)
            gpu.single_attention(w.single_attention, single, seq_mask, pair_logits, policy, conventions)
            del pair_logits
            gpu.transition(w.single_transition, single, policy, conventions)
        return pair, single


# ------------------------------------------------------------------ statistics


def _quantiles(values):
    q = torch.tensor([0.01, 0.10, 0.50], dtype=torch.float32, device=values.device)
    return [float(x) for x in torch.quantile(values.float(), q)]


def mass_stats(values):
    """The columns of a mass row for the masses ``values`` (one per softmax)."""
    values = values.float().flatten()
    p01, p10, p50 = _quantiles(values)
    shares = [float((values >= s).float().mean()) for s in SHARES]
    return dict(softmaxes=values.numel(), share_90=shares[0], share_97=shares[1], share_99=shares[2], p01=p01,
                p10=p10, p50=p50, mean=float(values.double().mean()))


def _median(values):
    return float(torch.quantile(values.float().flatten(), 0.5)) if values.numel() else math.nan


class Pool:
    """Histograms over a complex: 10^4 bins on [0, 1] for masses and ratios, one bin per key count for ``K97`` and
    ``K99``. A pooled quantile is exact to one bin."""

    def __init__(self):
        self.data = {}

    def add(self, key, values):
        v = values.detach().float().flatten()
        entry = self.data.setdefault(key, dict(hist=torch.zeros(HIST_BINS, dtype=torch.int64), count=0, total=0.0,
                                               ge=[0] * len(SHARES)))
        bins = (v.clamp(0.0, 1.0) * HIST_BINS).long().clamp(max=HIST_BINS - 1)
        entry["hist"] += torch.bincount(bins, minlength=HIST_BINS).cpu()
        entry["count"] += v.numel()
        entry["total"] += float(v.double().sum())
        for i, s in enumerate(SHARES):
            entry["ge"][i] += int((v >= s).sum())

    def add_counts(self, key, counts, n):
        entry = self.data.setdefault(key, dict(hist=torch.zeros(n + 1, dtype=torch.int64), count=0))
        entry["hist"] += torch.bincount(counts.flatten().clamp(0, n), minlength=n + 1).cpu()
        entry["count"] += counts.numel()

    def merged(self, keys):
        """The sum of the entries of ``keys`` that exist, or ``None``."""
        found = [self.data[k] for k in keys if k in self.data]
        if not found:
            return None
        out = dict(hist=sum(e["hist"] for e in found), count=sum(e["count"] for e in found))
        if "ge" in found[0]:
            out.update(total=sum(e["total"] for e in found), ge=[sum(e["ge"][i] for e in found)
                                                               for i in range(len(SHARES))])
        return out

    @staticmethod
    def quantile(entry, q, *, counts=False):
        """The ``q`` quantile of an entry, the value of rank ``ceil(q count)``: a bin centre on [0, 1], or a key
        count."""
        if entry is None or entry["count"] == 0:
            return math.nan
        rank = max(1, math.ceil(q * entry["count"]))
        index = int(torch.searchsorted(entry["hist"].cumsum(0), torch.tensor([rank]))[0])
        return float(index) if counts else (index + 0.5) / HIST_BINS


# ------------------------------------------------------------------ the probe


def _row_major(t, transpose):
    """A tensor in the grid's layout of the sampled rows, ``[N, R, ...]`` for columns, as ``[R, N, ...]``."""
    return t.transpose(0, 1) if transpose else t


def _take_rows(act, idx, transpose):
    """The sampled rows (or columns) of the grid, in the grid's layout, as a new contiguous tensor."""
    return (act[:, idx] if transpose else act[idx]).contiguous()


def _chunks(total, half, rows):
    """Chunks of ``rows`` sampled rows, the first half first, so that no chunk mixes the halves."""
    out = []
    for lo, hi in ((0, half), (half, total)):
        out += [(r0, min(r0 + rows, hi)) for r0 in range(lo, hi, rows)]
    return out


@dataclasses.dataclass
class Arm:
    """The attention output ``[R, N, H*D]``, the update and the output ``[R, N, C]`` of the sampled rows."""

    attention: torch.Tensor
    update: torch.Tensor
    output: torch.Tensor


class Probe:
    """The measures of one complex. :class:`ProbeStack` calls :meth:`block_start` and :meth:`attention`. ``emit_mass``
    and ``emit_error`` take one row each, as a dict of the row's own columns."""

    def __init__(self, *, name, tokens, bucket, measures, policy: FastPolicy, emit_mass, emit_error, checks,
                 rows=ROWS, fractions=K_FRACTIONS, tile=TILE, logit_bytes=CHUNK_MIB * MIB, plain_chunk_mib=CHUNK_MIB,
                 conventions=AF3_TRUNK_CONVENTIONS, passes=PROBED_PASSES, m3_layers=M3_LAYERS):
        self.name, self.tokens, self.bucket, self.measures = name, tokens, bucket, set(measures)
        self.policy, self.conventions, self.emit_mass, self.emit_error = policy, conventions, emit_mass, emit_error
        self.checks, self.rows, self.fractions, self.tile = checks, rows, tuple(fractions), tile
        self.logit_bytes, self.plain_chunk_mib = logit_bytes, plain_chunk_mib
        self.passes, self.m3_layers = tuple(passes), tuple(m3_layers)
        self.grids = {}
        self.pool = Pool()
        self._params32 = None
        self.counts = collections.Counter()

    # ---- hooks of the stack

    def probes(self, pass_index):
        return pass_index in self.passes and bool(self.measures & {"M1", "M2"})

    def block_start(self, pass_index, layer, pair):
        if "M3" in self.measures and pass_index == M3_PASS and layer in self.m3_layers:
            self.grids[layer] = pair.clone()

    def params32(self, params):
        """The trunk pairformer's weights in float32, made once (``benchmarks/accuracy/operation_error.py:404-407``)."""
        if self._params32 is None:
            self._params32 = _trunk_pairformer(params).to(dtype=torch.float32)
        return self._params32

    def _case(self, pass_index, layer, node, seed, k_fraction="", k=""):
        return dict(complex=self.name, tokens=self.tokens, bucket=self.bucket, **{"pass": pass_index}, layer=layer,
                    node=node, seed=seed, tile=self.tile, k_fraction=k_fraction, k=k)

    @torch.no_grad()
    def attention(self, pass_index, layer, w_att, act, *, transpose, node, params, scope, pair_mask, seq_mask, policy,
                  conventions):
        """Measure one node on its sampled rows, run the production node, then compare its rows with today's arm."""
        valid = seq_mask.to(torch.bool)
        seed = row_seed(self.name, pass_index, layer, node)
        idx = sample_rows(valid, self.rows, seed)

        def run():
            gpu.triangle_attention(w_att, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)

        start = time.perf_counter()
        try:
            today = self._measure(pass_index, layer, node, w_att, act, idx, seed, valid, params=params, scope=scope,
                                  pair_mask=pair_mask, transpose=transpose, start=start)
        except torch.OutOfMemoryError:
            today = None
            self._oom_rows(pass_index, layer, node, seed, valid)
        if act.is_cuda:
            torch.cuda.empty_cache()
        run()
        if today is not None:
            got = _row_major(_take_rows(act, idx, transpose), transpose)
            self.counts["production_cases"] += 1
            if not torch.equal(got, today):
                self.counts["production_mismatch"] += 1

    def _oom_rows(self, pass_index, layer, node, seed, valid):
        n = int(valid.sum())
        for f in self.fractions:
            for selector in SELECTORS:
                for head in range(4):
                    self.emit_mass({**self._case(pass_index, layer, node, seed, f, k_count(n, f)), "head": head,
                                    "selector": selector, "status": "oom"})
        for arm, precision, f, reference in self._m2_arms():
            k = k_count(n, f) if f else ""
            self.emit_error({**self._case(pass_index, layer, node, seed, f, k), "measure": "M2", "arm": arm,
                             "precision": precision, "reference": reference, "status": "oom"})

    def _m2_arms(self):
        arms = [("today", "bfloat16", "", "float32"), ("bypass", "bfloat16", "", "float32")]
        for selector in ("token", "tile"):
            for f in self.fractions:
                arms += [(selector, "float32", f, "float32"), (selector, "bfloat16", f, "float32"),
                         (selector, "bfloat16", f, "float32_sparse")]
        if self.checks:
            arms.append(("reference_self", "float32", "", "float32"))
        return arms

    def _bf16_arm(self, attn, rows_in, idx, bias, transpose, masked=None):
        """The production node's ``update`` on the sampled rows, with the flash step patched to read ``masked``.

        ``update`` reads the key mask rows ``[start, start + band)`` (``src/ops/triangle.py:177-187``), so the object
        takes the sampled rows' key mask for the call. The update is the gated projection of the captured attention
        output without the residual (``src/kernels/fused_linear.py:65-93``), with the gate of the same projection."""
        rows = rows_in.clone()
        key_mask = attn.key_mask
        attn.key_mask = key_mask[idx]
        captured = []
        try:
            with flash_patch(masked, expect=bias if masked is not None else None, capture=captured):
                attn.update(rows, 0, bias, transpose=transpose)
        finally:
            attn.key_mask = key_mask
        [view] = captured  # by_head(out): [R, H, N, D] (src/ops/triangle.py:168-171)
        out = view.permute(2, 0, 1, 3).flatten(-2) if transpose else view.permute(0, 2, 1, 3).flatten(-2)
        proj = layer_norm_linear(rows_in, attn.w.norm_scale, attn.w.norm_offset, attn.w_qkvg,
                                 fast_variance=attn.fast_variance, backend=attn.backend)
        gate = proj.split(attn.hd, dim=-1)[3]
        update = gated_projection(out, gate, attn.w_out, backend=attn.backend)
        return Arm(_row_major(out, transpose), _row_major(update, transpose), _row_major(rows, transpose))

    def _reference_inputs(self, p, act, rows_in, idx, pair_mask, transpose):
        """The float32 reference's inputs for the sampled rows: the bias ``[H, N, N]`` of the whole grid, the
        projections and the key mask. ``plain_triangle_attention`` builds the same from the normalised grid
        (``benchmarks/accuracy/operation_error.py:198-206``); here the bias comes in row chunks."""
        n, channels = act.shape[0], act.shape[-1]
        bias_rows = max(1, self.logit_bytes // (n * channels * 4 * 2))
        bias = torch.empty((p.get("pair_bias_projection", "weights").shape[-1], n, n), device=act.device)
        for r0 in range(0, n, bias_rows):
            x = _ln(p, "act_norm", act[r0:r0 + bias_rows].float())
            bias[:, r0:r0 + bias_rows] = linear(x, p.get("pair_bias_projection", "weights")).permute(2, 0, 1)
        rows32 = _row_major(rows_in, transpose).float()
        x = _ln(p, "act_norm", rows32)
        # src/models/af3/trunk.py:115-122: q, k and the gate are stored [out, in], v [in, out]
        q = linear(x, p.get("q_projection", "weights"), transpose=True).transpose(-2, -3)
        k = linear(x, p.get("k_projection", "weights"), transpose=True).transpose(-2, -3)
        v = linear(x, p.get("v_projection", "weights")).transpose(-2, -3)
        gate = linear(x, p.get("gating_query", "weights"), transpose=True)
        key_mask = pair_mask.transpose(-1, -2)[idx].to(torch.bool)  # swapped (src/models/af3/trunk.py:142,:147)
        return dict(bias=bias, q=q, k=k, v=v, gate=gate, key_mask=key_mask, rows32=rows32,
                    out=p.get("output_projection", "weights"))

    @staticmethod
    def _logits(ref, lo, hi):
        """The float32 logits of rows ``[lo, hi)``, as ``primitives.attention`` forms them
        (``src/kernels/primitives.py:161-164``)."""
        q, k = ref["q"][lo:hi], ref["k"][lo:hi]
        scale = 1.0 / math.sqrt(q.shape[-1])
        return torch.einsum("...qd,...kd->...qk", q.float() * scale, k.float()) + ref["bias"][None].float()

    @staticmethod
    def _finish(ref, weights, lo, hi):
        """The attention output, the update and the output of rows ``[lo, hi)`` from their softmax weights
        (``src/kernels/primitives.py:167-169``, ``src/models/af3/trunk.py:119-124``)."""
        v, q = ref["v"][lo:hi], ref["q"][lo:hi]
        out = torch.einsum("...qk,...kd->...qd", weights.to(v.dtype).float(), v.float()).to(q.dtype)
        att = out.transpose(-2, -3)
        att = att.reshape(*att.shape[:-2], -1)
        update = linear(att * torch.sigmoid(ref["gate"][lo:hi]), ref["out"])
        return Arm(att, update, update + ref["rows32"][lo:hi])

    def _measure(self, pass_index, layer, node, w_att, act, idx, seed, valid, *, params, scope, pair_mask, transpose,
                 start):
        """M1 and M2 of one node. Returns today's BF16 output of the sampled rows ``[R, N, C]``."""
        n_valid = int(valid.sum())
        ks = [(f, k_count(n_valid, f)) for f in self.fractions]
        total, half = idx.numel(), idx.numel() // 2
        attn, bias = _attention_bands(w_att, act, pair_mask, self.policy, self.conventions)
        rows_in = _take_rows(act, idx, transpose)
        sel = Selections(bias, valid, ks, self.tile)
        keep = {("token", f): sel.token[f] for f, _ in ks}
        keep.update({("tile", f): sel.tile[f] for f, _ in ks})

        # The BF16 arms on the sampled rows: today's node, the masked bias of each selection, the bypass.
        bf16 = {("today", ""): self._bf16_arm(attn, rows_in, idx, bias, transpose)}
        for (selector, f), kept in keep.items():
            bf16[(selector, f)] = self._bf16_arm(attn, rows_in, idx, bias, transpose, masked_bias(bias, kept))
        nonfinite = sum(not all(bool(torch.isfinite(t).all()) for t in dataclasses.astuple(arm))
                        for arm in bf16.values())
        self.counts["nonfinite_arms"] += nonfinite
        del attn

        p = ParamScope(self.params32(params), scope, layer).child("pair_attention2" if transpose else "pair_attention1")
        errors = collections.defaultdict(lambda: collections.defaultdict(list))
        masses = collections.defaultdict(list)
        ratios = collections.defaultdict(list)
        counts = collections.defaultdict(list)
        qv = valid  # the valid queries
        heads = bias.shape[0]
        shared = None
        with full_float32_matmul():
            ref = self._reference_inputs(p, act, rows_in, idx, pair_mask, transpose)
            again = self._reference_inputs(p, act, rows_in, idx, pair_mask, transpose) if self.checks else None
            rows_per_chunk = max(1, self.logit_bytes // (heads * act.shape[0] ** 2 * 4))
            mean = torch.zeros_like(ref["bias"]) if half else None
            for lo, hi in _chunks(total, half, rows_per_chunk):
                if lo == half and mean is not None:
                    mean = mean.masked_fill(~valid[None, None, :], float("-inf"))
                    order = torch.sort(mean, dim=-1, descending=True, stable=True).indices
                    shared = {f: first_keys(order, k, valid) for f, k in ks}
                    del order, mean
                    mean = None
                logits = self._logits(ref, lo, hi)
                mask = ref["key_mask"][lo:hi, None, None, :]
                weights = torch.softmax(logits.masked_fill(~mask, FLOAT32_MIN), dim=-1)
                want = self._finish(ref, weights, lo, hi)
                vq = qv[None, :].expand(hi - lo, -1)

                def judge(key, got, want=want, vq=vq):
                    for field in ("attention", "update", "output"):
                        errors[key][field].append(per_vector_errors(getattr(got, field), getattr(want, field), vq))

                if lo < half:
                    mean += weights.sum(0)
                # M1 on the valid queries of these rows; the shared oracle scores the second half only
                chunk, levels = chunk_masses(weights[:, :, qv], sel.order[:, qv], ks,
                                             {f: sel.tile[f][:, qv] for f, _ in ks},
                                             {f: shared[f][:, qv] for f, _ in ks} if lo >= half and shared else None)
                for key, values in chunk.items():
                    masses[key].append(values)
                for f, _ in ks:
                    row = chunk[("row_oracle", f)]
                    for selector in ("token", "tile", "shared_oracle"):
                        if (selector, f) in chunk:
                            ratios[(selector, f)].append(chunk[(selector, f)] / row)
                for key, values in levels.items():
                    counts[key].append(values)
                del chunk, levels

                # M2: the float32 arms share these logits; the BF16 arms are judged on the same rows
                judge(("today", "bfloat16", "", "float32"), _slice(bf16[("today", "")], lo, hi))
                # the bypass adds no update: the output is the input
                judge(("bypass", "bfloat16", "", "float32"),
                      Arm(torch.zeros_like(want.attention), torch.zeros_like(want.update), ref["rows32"][lo:hi]))
                for (selector, f), kept in keep.items():
                    arm = torch.softmax(logits.masked_fill(~(mask & kept[None]), FLOAT32_MIN), dim=-1)
                    sparse = self._finish(ref, arm, lo, hi)
                    del arm
                    judge((selector, "float32", f, "float32"), sparse)
                    judge((selector, "bfloat16", f, "float32"), _slice(bf16[(selector, f)], lo, hi))
                    judge((selector, "bfloat16", f, "float32_sparse"), _slice(bf16[(selector, f)], lo, hi), sparse)
                if again is not None:
                    w2 = torch.softmax(self._logits(again, lo, hi).masked_fill(~mask, FLOAT32_MIN), dim=-1)
                    judge(("reference_self", "float32", "", "float32"), self._finish(again, w2, lo, hi))
                    del w2
                del logits, weights, want

        seconds = time.perf_counter() - start
        if "M1" in self.measures:
            self._emit_masses(pass_index, layer, node, seed, ks, masses, ratios, counts, sel, qv, total, half,
                              seconds)
        if "M2" in self.measures:
            self._emit_errors(pass_index, layer, node, seed, ks, errors, total, seconds)
        return bf16[("today", "")].output

    def _emit_masses(self, pass_index, layer, node, seed, ks, masses, ratios, counts, sel, qv, total, half, seconds):
        n = qv.shape[0]
        kk = dict(ks)
        for (selector, f), values in list(masses.items()) + [(("bias_only", f), [sel.bias_only[f][:, qv][None]])
                                                              for f, _ in ks]:
            values = torch.cat(values)  # [rows, H, Nv]
            ratio = torch.cat(ratios[(selector, f)]) if (selector, f) in ratios else None
            for head in range(values.shape[1]):
                mass = values[:, head]
                extra = dict(ratio_to_row_oracle_median=_median(ratio[:, head]) if ratio is not None else "")
                if selector in ("token", "row_oracle"):
                    extra.update(k97_median=_median(torch.cat(counts[(selector, 97)])[:, head].float()),
                                 k99_median=_median(torch.cat(counts[(selector, 99)])[:, head].float()))
                rows = total - half if selector == "shared_oracle" else (0 if selector == "bias_only" else total)
                self.emit_mass({**self._case(pass_index, layer, node, seed, f, kk[f]), "head": head,
                                "selector": selector, "rows": rows, **mass_stats(mass), **extra, "status": "ok",
                                "seconds": f"{seconds:.3f}"})
            self.pool.add((pass_index, node, selector, f, "mass"), values)
            if ratio is not None and selector in ("token", "shared_oracle"):
                self.pool.add((pass_index, node, selector, f, "ratio"), ratio)
        for (selector, level), parts in counts.items():
            self.pool.add_counts((pass_index, node, selector, level), torch.cat(parts), n)

    def _emit_errors(self, pass_index, layer, node, seed, ks, errors, total, seconds):
        kk = dict(ks)
        today_att = None
        for arm, precision, f, reference in self._m2_arms():
            fields = errors[(arm, precision, f, reference)]
            row = {**self._case(pass_index, layer, node, seed, f, kk.get(f, "")), "measure": "M2", "arm": arm,
                   "precision": precision, "reference": reference, "rows": total, "status": "ok",
                   "seconds": f"{seconds:.3f}"}
            for field in ("attention", "update", "output"):
                rel = torch.cat(fields[field])
                row[f"{field}_median"], row[f"{field}_worst"] = float(rel.median()), float(rel.max())
                row["vectors"] = rel.numel()
            if arm == "today":
                today_att = (row["attention_median"], row["attention_worst"])
            if arm == "reference_self":
                self.counts["reference_self_cases"] += 1
                if any(row[f"{x}_worst"] != 0.0 for x in ("attention", "update", "output")):
                    self.counts["reference_self_off"] += 1
            if reference == "float32_sparse":
                self.counts["masked_cases"] += 1
                if not _within(row["attention_median"], row["attention_worst"], *today_att):
                    self.counts["masked_off"] += 1
            self.emit_error(row)

    # ---- M3

    @torch.no_grad()
    def run_m3(self, params, pair_mask, seq_mask, *, scope=TRUNK_PAIRFORMER_SCOPE):
        """M3 on the saved grids, one layer at a time, each grid freed after its rows."""
        valid = seq_mask.to(torch.bool)
        pair_valid = valid[:, None] & valid[None, :]
        n_valid, n = int(valid.sum()), valid.shape[0]
        ks = [(f, k_count(n_valid, f)) for f in self.fractions]
        policy, conventions = self.policy, self.conventions
        plain = n <= PLAIN_REFERENCE_MAX_TOKENS
        reference = "plain_float32" if plain else "fused_float32"
        params32 = self.params32(params)
        for layer in sorted(self.grids):
            grid = self.grids.pop(layer)
            start = time.perf_counter()
            w16 = pairformer_block(ParamScope(params, scope, layer), single=False).pair
            p32 = ParamScope(params32, scope, layer)
            chunks = chunk_plan(p32, n, int(self.plain_chunk_mib * MIB))

            def plain_block(p32=p32, grid=grid, chunks=chunks):
                with full_float32_matmul():
                    return plain_pair_block(p32, grid.float(), pair_mask, chunks)

            def fused_block(p32=p32, grid=grid):
                with full_float32_matmul():
                    act = grid.float()
                    w32 = pairformer_block(p32, single=False).pair
                    pair_updates(w32, act, pair_mask, dataclasses.replace(policy, dtype=torch.float32), conventions)
                    return act

            def bf16_block(attention=None, bypass=False, grid=grid, w16=w16):
                act = grid.clone()
                pair_updates(w16, act, pair_mask, policy, conventions, attention, bypass=bypass)
                return act

            def tile_attention(f, k):
                def select(bias):
                    b = bias.float().masked_fill(~valid[None, None, :], float("-inf"))
                    weights = torch.softmax(b, dim=-1) * valid[None, :, None]
                    return tile_keys(tile_mass(weights, self.tile), k, self.tile, valid)

                def attention(w_att, act, *, transpose, node):
                    sparse_attention(w_att, act, pair_mask, transpose=transpose, policy=policy,
                                     conventions=conventions, select=select)
                return attention

            arms = [("today", "bfloat16", "", bf16_block)]
            arms += [("tile", "bfloat16", f, functools.partial(bf16_block, tile_attention(f, k))) for f, k in ks]
            arms.append(("bypass", "bfloat16", "", functools.partial(bf16_block, bypass=True)))
            if plain:
                arms.append(("fused_float32", "float32", "", fused_block))
                if self.checks:
                    arms.append(("reference_self", "float32", "", plain_block))
            try:
                want = plain_block() if plain else fused_block()
            except torch.OutOfMemoryError:
                want = None
                if grid.is_cuda:
                    torch.cuda.empty_cache()
            kk = dict(ks)
            for arm, precision, f, run in arms:
                row = {**self._case(M3_PASS, layer, "both", "", f, kk.get(f, "")), "measure": "M3", "arm": arm,
                       "precision": precision, "reference": reference, "rows": "", "status": "reference_oom"}
                if want is not None:
                    try:
                        got = run()
                        rel = per_vector_errors(got, want, pair_valid, chunks.error)
                        del got
                        row.update(vectors=rel.numel(), output_median=float(rel.median()),
                                   output_worst=float(rel.max()), status="ok")
                    except torch.OutOfMemoryError:
                        row["status"] = "oom"
                        if grid.is_cuda:
                            torch.cuda.empty_cache()
                row["seconds"] = f"{time.perf_counter() - start:.3f}"
                self.emit_error(row)
                if row["status"] == "ok" and arm == "fused_float32":
                    self.counts["fused_plain_cases"] += 1
                    self.counts["fused_plain_off"] += row["output_median"] > FUSED_PLAIN_BAR
                if row["status"] == "ok" and arm == "reference_self":
                    self.counts["reference_self_cases"] += 1
                    self.counts["reference_self_off"] += row["output_worst"] != 0.0
            # the closures hold the grid, so the next layer's reference starts without it
            del grid, want, arms, plain_block, fused_block, bf16_block
            if valid.is_cuda:
                torch.cuda.empty_cache()

    # ---- pooled rows

    def emit_pooled(self):
        """One row per pass, node (each, and ``all``), selector and ``K``, from the histograms of the complex."""
        n = self.tokens
        for pass_index in self.passes:
            for node in (*NODES, "all"):
                nodes = NODES if node == "all" else (node,)
                for selector in SELECTORS:
                    for f in self.fractions:
                        mass = self.pool.merged([(pass_index, x, selector, f, "mass") for x in nodes])
                        if mass is None:
                            continue
                        ratio = self.pool.merged([(pass_index, x, selector, f, "ratio") for x in nodes])
                        row = {**self._case(pass_index, "all", node, "", f, k_count(n, f)), "head": "all",
                               "selector": selector, "softmaxes": mass["count"],
                               "share_90": mass["ge"][0] / mass["count"], "share_97": mass["ge"][1] / mass["count"],
                               "share_99": mass["ge"][2] / mass["count"], "p01": Pool.quantile(mass, 0.01),
                               "p10": Pool.quantile(mass, 0.10), "p50": Pool.quantile(mass, 0.50),
                               "mean": mass["total"] / mass["count"],
                               "ratio_to_row_oracle_median": Pool.quantile(ratio, 0.5) if ratio else "",
                               "status": "ok"}
                        if selector in ("token", "row_oracle"):
                            for level in (97, 99):
                                entry = self.pool.merged([(pass_index, x, selector, level) for x in nodes])
                                row[f"k{level}_median"] = Pool.quantile(entry, 0.5, counts=True)
                        self.emit_mass(row)

    def check_results(self):
        """The S3 checks that this probe ran: True, False or None (not run)."""
        c = self.counts

        def ok(cases, off):
            return None if c[cases] == 0 else c[off] == 0

        masked = None if c["masked_cases"] == 0 else (c["nonfinite_arms"] == 0
                                                       and c["masked_off"] <= (1 - G2_SHARE) * c["masked_cases"])
        return dict(reference_self_zero=ok("reference_self_cases", "reference_self_off"),
                    production_rows_identical=ok("production_cases", "production_mismatch"),
                    masked_bias_ok=masked, fused_plain_close=ok("fused_plain_cases", "fused_plain_off"))


def _slice(arm, lo, hi):
    return Arm(arm.attention[lo:hi], arm.update[lo:hi], arm.output[lo:hi])


def _within(median, worst, today_median, today_worst):
    """G2's bars: within 3 times today's error at the median vector and 5 times at the worst."""
    if any(isinstance(x, str) or math.isnan(x) for x in (median, worst, today_median, today_worst)):
        return False
    return median <= G2_MEDIAN * today_median and worst <= G2_WORST * today_worst


@torch.no_grad()
def plain_pair_block(p: ParamScope, act, pair_mask, chunks):
    """The five pair updates of ``plain_pairformer_iteration`` (``benchmarks/accuracy/operation_error.py:245-253``), in
    float32 when ``act`` is."""
    act = act + plain_triangle_multiplication(p.child("triangle_multiplication_outgoing"), act, pair_mask,
                                              equation=OUTGOING, rows=chunks.trimul)
    act += plain_triangle_multiplication(p.child("triangle_multiplication_incoming"), act, pair_mask,
                                         equation=INCOMING, rows=chunks.trimul)
    act += plain_triangle_attention(p.child("pair_attention1"), act, pair_mask, transpose=False,
                                    rows=chunks.attention)
    act += plain_triangle_attention(p.child("pair_attention2"), act, pair_mask, transpose=True,
                                    rows=chunks.attention)
    act += plain_transition(p.child("pair_transition"), act, chunks.transition)
    return act


# ------------------------------------------------------------------ runs


def _version(name):
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return ""


class Writer:
    """A CSV in append mode, with its header when new. Each row gets the run columns."""

    def __init__(self, path: Path, columns, run_columns):
        path.parent.mkdir(parents=True, exist_ok=True)
        new = not path.exists() or path.stat().st_size == 0
        self.handle = path.open("a", newline="")
        self.writer = csv.DictWriter(self.handle, fieldnames=columns)
        self.run_columns = run_columns
        if new:
            self.writer.writeheader()

    def __call__(self, row):
        self.writer.writerow({**self.run_columns, **row})
        self.handle.flush()

    def close(self):
        self.handle.close()


def append_checks(path: Path, entry):
    """Append ``entry`` to the JSON list in ``path``, through a temporary file."""
    entries = json.loads(path.read_text()) if path.exists() and path.stat().st_size else []
    entries.append(entry)
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(entries, indent=2) + "\n")
    tmp.replace(path)


def fold_record_tokens(name, path=FOLD_RECORDS, long_input=LONG_INPUT_TOKENS):
    """The token counts of ``name``'s seed-1 StreamFold folds of set A in the fold records, with its count in the
    record of the long-input inputs, ``long_input``. An empty set when neither holds ``name``."""
    tokens = {long_input[name]} if name in long_input else set()
    if path is None or not Path(path).is_file():
        return tokens
    with Path(path).open(newline="") as handle:
        return tokens | {int(r["tokens"]) for r in csv.DictReader(handle)
                         if (r["target"], r["set"], r["seed"]) == (name, "A", "1")
                         and r["program"].startswith("StreamFold") and r["tokens"]}


def _drivers():
    """``benchmarks/run/official_model.py``, which imports its siblings by their own names."""
    here = str(Path(__file__).resolve().parent)
    if here not in sys.path:
        sys.path.insert(0, here)
    import official_model

    return official_model


def _peaks(device):
    if torch.device(device).type != "cuda":
        return "", ""
    return (round(torch.cuda.max_memory_allocated(device) / 2**30, 3),
            round(torch.cuda.max_memory_reserved(device) / 2**30, 3))


def load_complex(batch_path, device):
    """A featurised batch on ``device``, padded to its run bucket as the fold driver pads it
    (``benchmarks/run/fold_target.py:143-155``), and its tokens, buckets and seed."""
    from src.models.af3.features import batch_from_arrays

    drivers = _drivers()
    payload = drivers.load_batch(batch_path)
    arrays, bucket, run_bucket, _ = drivers.padded_batch(payload["batch"])
    batch = batch_from_arrays(arrays, device=device)
    tokens = int(payload.get("num_tokens", int(batch["seq_length"])))
    return batch, dict(batch=str(batch_path), tokens=tokens, bucket=bucket, run_bucket=run_bucket,
                       seed=int(payload["seed"]))


def probe_complex(name, batch, info, measures, *, params, checks, emit_mass, emit_error, chunk_mib=CHUNK_MIB,
                  fold_records=FOLD_RECORDS, fast_policy=None, config=None, **probe_settings):
    """Fold one complex's trunk with the probe, then run M3. Returns its checks entry.

    The model is the fold driver's (``benchmarks/run/fold_target.py:168-176``): the official precision, ``FastPolicy()``
    unless ``fast_policy`` names another, and a generator seeded with the featuriser's seed for each trunk."""
    from src.models.af3 import OfficialAF3Config, PrecisionPolicy
    from src.models.af3.model import Model

    started = time.perf_counter()
    device = batch["seq_mask"].device
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    model = Model(params, config or OfficialAF3Config(), PrecisionPolicy("official"),
                  fast_policy=fast_policy or FastPolicy())
    production = model.trunk_ops

    def trunk(ops):
        model.trunk_ops = ops
        generator = torch.Generator(device=device).manual_seed(info["seed"])
        try:
            return model.run_trunk(batch, num_recycles=TRUNK_PASSES - 1, generator=generator)["pair"]
        finally:
            model.trunk_ops = production

    print(f"{name}: tokens {info['tokens']} bucket {info['bucket']} run bucket {info['run_bucket']} seed "
          f"{info['seed']} measures {','.join(measures)}", flush=True)
    results = dict.fromkeys(CHECKS)
    records = fold_record_tokens(name, fold_records)
    results["tokens_match"] = records == {info["tokens"]}
    first = None
    if checks:
        first = trunk(production)
        second = trunk(production)
        results["unprobed_identical"] = torch.equal(first, second)
        del second
    probe = Probe(name=name, tokens=info["tokens"], bucket=info["run_bucket"], measures=measures,
                  policy=model.fast_policy, emit_mass=emit_mass, emit_error=emit_error, checks=checks,
                  logit_bytes=int(chunk_mib * MIB), **probe_settings)
    stack = ProbeStack(model.fast_policy, probe)
    probed = trunk(dataclasses.replace(production, pairformer_stack=stack))
    if stack.passes != TRUNK_PASSES:
        raise RuntimeError(f"the trunk called the probe stack {stack.passes} times, not {TRUNK_PASSES}")
    if first is not None:
        results["probed_identical"] = torch.equal(probed, first)
    del first, probed
    if device.type == "cuda":
        torch.cuda.empty_cache()
    probe.emit_pooled()
    mask = batch["seq_mask"].to(torch.bool)
    pair_mask = (mask[:, None] & mask[None, :]).to(model.fast_policy.dtype)  # src/models/af3/evoformer.py:310
    probe.run_m3(params, pair_mask, batch["seq_mask"].to(model.fast_policy.dtype))
    results.update(probe.check_results())
    allocated, reserved = _peaks(device)
    return dict(complex=name, **{k: info[k] for k in ("batch", "tokens", "bucket", "run_bucket")},
                fold_record_tokens=sorted(records), measures=list(measures), checks=results,
                counts=dict(probe.counts), peak_allocated_gib=allocated, peak_reserved_gib=reserved,
                seconds=round(time.perf_counter() - started, 1))


def dry_trunk(stack, params, pair, single, pair_mask, seq_mask, num_layers):
    """Three passes of ``stack``: the first on the random input, each later one on the input plus the last output."""
    out_pair = out_single = None
    for _ in range(TRUNK_PASSES):
        p_in = pair if out_pair is None else pair + out_pair.float()
        s_in = single if out_single is None else single + out_single.float()
        out_pair, out_single = stack(params, p_in, s_in, pair_mask, seq_mask, scope=TRUNK_PAIRFORMER_SCOPE,
                                     num_layers=num_layers)
    return out_pair


def dry_policy():
    """The fused BF16 policy of ``--dry``: the PyTorch backend, bands of 7 rows and of 5 for triangle multiplication."""
    return FastPolicy(backend="torch", dtype=torch.bfloat16, band_rows=DRY_BAND_ROWS,
                      trimul_band_rows=DRY_TRIMUL_BAND_ROWS)


def dry_complex(args, *, emit_mass, emit_error):
    """The probe on the CPU with random weights at 20 tokens: every kind of data row."""
    started = time.perf_counter()
    params = _trunk_pairformer(random_official_params(seed=DRY_WEIGHTS_SEED, scale=DRY_WEIGHTS_SCALE))
    pair, single, pair_mask, seq_mask = pair_inputs(DRY_LENGTH, "cpu")
    policy = dry_policy()
    pair_mask, seq_mask = pair_mask.to(policy.dtype), seq_mask.to(policy.dtype)  # as the trunk passes them
    production = functools.partial(fast_pairformer_stack, policy=policy, inplace=True)
    tokens = int(seq_mask.sum())
    checks = dict.fromkeys(CHECKS)
    first = None
    if args.checks:
        first = dry_trunk(production, params, pair, single, pair_mask, seq_mask, DRY_LAYERS)
        checks["unprobed_identical"] = torch.equal(first, dry_trunk(production, params, pair, single, pair_mask,
                                                                    seq_mask, DRY_LAYERS))
    probe = Probe(name=DRY_NAME, tokens=tokens, bucket=DRY_LENGTH, measures=MEASURES, policy=policy,
                  emit_mass=emit_mass, emit_error=emit_error, checks=args.checks, tile=DRY_TILE,
                  logit_bytes=DRY_LOGIT_BYTES, plain_chunk_mib=DRY_CHUNK_MIB)
    probed = dry_trunk(ProbeStack(policy, probe), params, pair, single, pair_mask, seq_mask, DRY_LAYERS)
    if first is not None:
        checks["probed_identical"] = torch.equal(probed, first)
    probe.emit_pooled()
    probe.run_m3(params, pair_mask, seq_mask)
    checks.update(probe.check_results())
    return dict(complex=DRY_NAME, batch="", tokens=tokens, bucket=DRY_LENGTH, run_bucket=DRY_LENGTH,
                fold_record_tokens=[], measures=list(MEASURES), checks=checks, counts=dict(probe.counts),
                peak_allocated_gib="", peak_reserved_gib="", seconds=round(time.perf_counter() - started, 1))


def run_probe(args):
    """The ``probe`` command."""
    job = args.job or os.environ.get("SLURM_JOB_ID") or ("dry" if args.dry else "local")
    restart = os.environ.get("SLURM_RESTART_COUNT", "0")
    if args.dry:
        device, weights = "cpu", f"random seed {DRY_WEIGHTS_SEED}"
    else:
        if not torch.cuda.is_available():
            print("FAIL: no CUDA device; the probe measures on a GPU (or run --dry)", file=sys.stderr)
            return 1
        device, weights = "cuda", Path(args.weights).name
        torch.set_float32_matmul_precision("high")  # as the fold driver (benchmarks/run/fold_target.py:141)
    policy = dry_policy() if args.dry else FastPolicy()
    run_columns = dict(trunk_passes=TRUNK_PASSES, trunk_precision="official", band_rows=policy.band_rows,
                       trimul_band_rows=policy.trimul_band_rows or "whole", trimul_contraction=policy.trimul_contraction,
                       trunk_matmul_precision=torch.get_float32_matmul_precision(),
                       gpu=torch.cuda.get_device_name() if device == "cuda" else "cpu", weights=weights,
                       allocator=allocator_in_effect(), torch=torch.__version__, triton=_version("triton"),
                       commit=commit(), job=job, restart=restart)
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    emit_mass = Writer(out / f"mass_{job}.csv", MASS_COLUMNS, run_columns)
    emit_error = Writer(out / f"error_{job}.csv", ERROR_COLUMNS, run_columns)
    failed = []
    try:
        if args.dry:
            entries = [dry_complex(args, emit_mass=emit_mass, emit_error=emit_error)]
        else:
            params = load_official_params(args.weights).to(device=device)
            entries = []
            for name, batch_path, measures in args.complex:
                batch, info = load_complex(batch_path, device)
                entry = probe_complex(name, batch, info, measures, params=params, checks=args.checks,
                                      emit_mass=emit_mass, emit_error=emit_error, chunk_mib=args.chunk_mib,
                                      fold_records=args.fold_records)
                del batch
                entries.append(entry)
                _record(out / f"checks_{job}.json", entry, job, restart, failed)
                torch.cuda.empty_cache()
        if args.dry:
            _record(out / f"checks_{job}.json", entries[0], job, restart, failed)
    finally:
        emit_mass.close()
        emit_error.close()
    if failed:
        print(f"FAIL: S3 checks failed: {', '.join(failed)}", file=sys.stderr)
        return 3
    return 0


def _record(path, entry, job, restart, failed):
    entry = {**entry, "job": job, "restart": int(restart)}
    append_checks(path, entry)
    off = [k for k, v in entry["checks"].items() if v is False]
    print(f"{entry['complex']}: checks {json.dumps(entry['checks'])} peaks {entry['peak_allocated_gib']} / "
          f"{entry['peak_reserved_gib']} GiB, {entry['seconds']} s", flush=True)
    failed += [f"{entry['complex']} {k}" for k in off]


# ------------------------------------------------------------------ verdict


def _job_key(row):
    job = str(row.get("job", ""))
    return (int(job) if job.isdigit() else -1, int(row.get("restart") or 0))


def read_rows(folder, prefix, key):
    """The rows of every ``<prefix>_<job>.csv`` in ``folder``, the highest job and restart of each case."""
    best = {}
    for path in sorted(Path(folder).glob(f"{prefix}_*.csv")):
        with path.open(newline="") as handle:
            for row in csv.DictReader(handle):
                case = tuple(row[k] for k in key)
                if case not in best or _job_key(row) >= _job_key(best[case]):
                    best[case] = row
    return list(best.values())


def read_checks(folder):
    """The latest checks entry of each complex in every ``checks_<job>.json`` of ``folder``."""
    best = {}
    for path in sorted(Path(folder).glob("checks_*.json")):
        for entry in json.loads(path.read_text()):
            if entry["complex"] not in best or _job_key(entry) >= _job_key(best[entry["complex"]]):
                best[entry["complex"]] = entry
    return best


def _f(row, column):
    try:
        return float(row[column])
    except (TypeError, ValueError):
        return math.nan


def _passes(rows):
    return sorted({r["pass"] for r in rows}, key=int)


class Verdict:
    """The bars and the outcome over the rows of a run folder. Each bar holds on every finished complex and probed
    pass; ``missing`` names the expected complexes without rows, and ``unfinished`` the complexes whose last try has
    rows but no checks entry.

    A complex is finished when a checks entry closes its last try. ``probe_complex`` returns the entry after the
    pooled rows and M3 (``benchmarks/run/triattn_sparsity.py:1022-1028``), and ``run_probe`` writes it only then
    (``benchmarks/run/triattn_sparsity.py:1117``). A try that a time limit or a crash stopped keeps its per-layer
    rows without the entry, and a requeued try that stopped keeps an older entry. The bars leave the rows of an
    unfinished complex out."""

    def __init__(self, folder, *, short=SHORT, complexes=COMPLEXES, m3_complexes=M3_COMPLEXES):
        mass, errors = read_rows(folder, "mass", MASS_KEY), read_rows(folder, "error", ERROR_KEY)
        checks = read_checks(folder)
        self.short, self.m3_complexes = tuple(short), tuple(m3_complexes)
        last = {}
        for r in mass + errors:
            last[r["complex"]] = max(last.get(r["complex"], _job_key(r)), _job_key(r))
        ordered = [c for c in complexes if c in last] + sorted(set(last) - set(complexes))
        self.unfinished = [c for c in ordered if c not in checks or _job_key(checks[c]) < last[c]]
        self.complexes = [c for c in ordered if c not in self.unfinished]
        self.missing = [c for c in complexes if c not in last]
        self.mass = [r for r in mass if r["status"] == "ok" and r["complex"] in self.complexes]
        self.errors = [r for r in errors if r["complex"] in self.complexes]
        self.checks = {c: e for c, e in checks.items() if c not in self.unfinished}
        self.fractions = [f for f in K_FRACTIONS if any(r["k_fraction"] == f for r in self.mass + self.errors)]

    def pooled(self, name, pass_index, selector, f, node="all"):
        for r in self.mass:
            if (r["complex"], r["pass"], r["head"], r["node"], r["selector"], r["k_fraction"]) == (
                    name, str(pass_index), "all", node, selector, f):
                return r
        return None

    def g1(self, selector, f):
        """G1: the share of softmaxes at 90% or more, pooled over layers and heads, for each complex, pass and node.
        Returns (holds, the worst share and where)."""
        pooled = collections.defaultdict(lambda: [0.0, 0])
        for r in self.mass:
            if r["head"] != "all" and r["selector"] == selector and r["k_fraction"] == f:
                entry = pooled[(r["complex"], r["pass"], r["node"])]
                entry[0] += _f(r, "share_90") * _f(r, "softmaxes")
                entry[1] += _f(r, "softmaxes")
        shares = {k: a / b for k, (a, b) in pooled.items() if b}
        if not shares:
            return None, None
        worst = min(shares, key=shares.get)
        return all(v >= G1_SHARE for v in shares.values()), (shares[worst], worst)

    def _cases(self, measure, arm, precision, f, reference_ok):
        out = {}
        for r in self.errors:
            if (r["measure"], r["arm"], r["precision"], r["k_fraction"]) == (measure, arm, precision, f) \
                    and reference_ok(r["reference"]) and r["status"] == "ok":
                out[(r["complex"], r["pass"], r["layer"], r["node"])] = r
        return out

    def bar(self, measure, arm, f):
        """G2 (M2) or G3 (M3): the BF16 arm within G2's bars of today's error in 90% of the cases of each complex and
        pass. Returns (holds, {(complex, pass): share}) or (None, {}) without cases."""
        ref_ok = (lambda x: x == "float32") if measure == "M2" else (lambda x: x != "float32_sparse")
        today = self._cases(measure, "today", "bfloat16", "", ref_ok)
        armed = self._cases(measure, arm, "bfloat16", f, ref_ok)
        groups = collections.defaultdict(list)
        for case, t in today.items():
            a = armed.get(case)
            ok = a is not None and _within(_f(a, "output_median"), _f(a, "output_worst"), _f(t, "output_median"),
                                           _f(t, "output_worst"))
            groups[case[:2]].append(ok)
        shares = {g: sum(v) / len(v) for g, v in groups.items()}
        if not shares:
            return None, {}
        return all(s >= G2_SHARE for s in shares.values()), shares

    def g4(self, f):
        """G4: the bypass misses G2's bars in 25% of the cases of each complex and pass, and in each such case the BF16
        tile arm's median update error is 0.10 or less. Returns (holds, details)."""
        today = self._cases("M2", "today", "bfloat16", "", lambda x: x == "float32")
        bypass = self._cases("M2", "bypass", "bfloat16", "", lambda x: x == "float32")
        tile = self._cases("M2", "tile", "bfloat16", f, lambda x: x == "float32")
        groups = collections.defaultdict(lambda: dict(cases=0, missed=0, updates=[]))
        for case, t in today.items():
            g = groups[case[:2]]
            g["cases"] += 1
            b = bypass.get(case)
            if b is None or not _within(_f(b, "output_median"), _f(b, "output_worst"), _f(t, "output_median"),
                                        _f(t, "output_worst")):
                g["missed"] += 1
                g["updates"].append(_f(tile[case], "update_median") if case in tile else math.nan)
        if not groups:
            return None, {}
        details, holds = {}, True
        for key, g in groups.items():
            updates = [u for u in g["updates"] if not math.isnan(u)]
            over = sum(not (u <= G4_UPDATE) for u in g["updates"])
            share = g["missed"] / g["cases"]
            details[key] = dict(missed_share=share, over=over, missed=g["missed"],
                                median=sorted(updates)[len(updates) // 2] if updates else math.nan)
            holds = holds and share >= G4_BYPASS_SHARE and over == 0
        return holds, details

    def stop_rules(self, out):
        """S1 to S3. Returns the names of the rules that fire, and whether S1 and S2 were judged."""
        fired = []
        present = [c for c in self.short if c in self.complexes]
        s1, s2 = [], []
        for name in present:
            token = self.pooled(name, 3, "token", "1/4")
            shared = self.pooled(name, 3, "shared_oracle", "1/4")
            row = self.pooled(name, 3, "row_oracle", "1/4")
            s1.append(_f(token, "ratio_to_row_oracle_median") if token else math.nan)
            s2.append(_f(row, "p50") if row else math.nan)
            out(f"  {name} pass 3, K = N/4: capture ratio median {s1[-1]:.4f}, shared oracle over row oracle "
                f"{_f(shared, 'ratio_to_row_oracle_median') if shared else math.nan:.4f}, row oracle median "
                f"{s2[-1]:.4f}")
        for name in self.short:
            if name in self.unfinished:
                out(f"  {name}: unfinished, not judged")
        # a missing pooled row gives NaN, and NaN < bar is false, so S1 and S2 need every value to be finite
        judged = bool(len(present) == len(self.short) and present and all(map(math.isfinite, s1 + s2)))
        if judged and all(v < S1_CAPTURE for v in s1):
            fired.append("S1")
        if judged and all(v < S2_ROW for v in s2):
            fired.append("S2")
        word = "not judged (needs finished " + " and ".join(self.short) + " with pooled rows)"
        out(f"S1 the bias decides: {'fires' if 'S1' in fired else ('holds' if judged else word)}")
        out(f"S2 sparsity: {'fires' if 'S2' in fired else ('holds' if judged else word)}")
        bad = {c: [k for k, v in e["checks"].items() if v is False] for c, e in self.checks.items()}
        for name, entry in self.checks.items():
            notrun = [k for k, v in entry["checks"].items() if v is None]
            out(f"  {name}: S3 checks failed {bad[name] or 'none'}, not run {notrun or 'none'}")
        for name in self.unfinished:
            out(f"  {name}: S3 not judged (unfinished)")
        if any(bad.values()):
            fired.append("S3")
        s3 = "fires" if "S3" in fired else ("holds" if self.checks else "no checks")
        if self.unfinished:
            s3 += f"; not judged at {' '.join(self.unfinished)}"
        out(f"S3 the harness: {s3}")
        return fired, judged

    def run(self, out=print):
        """Print the rules, the bars and the outcome. Returns 3 when a stop rule fires, else 4 when a complex is
        unfinished or S1 and S2 are not judged, else 0. S1 and S2 need every complex of ``short`` finished with finite
        pooled values (``benchmarks/run/triattn_sparsity.py:1299``), so a missing or unfinished short complex gives 4.
        A missing complex outside ``short`` keeps 0: after J1 the complexes of J2 are always missing."""
        out(f"complexes: {' '.join(self.complexes) or 'none'}; missing: {' '.join(self.missing) or 'none'}; "
            f"unfinished: {' '.join(self.unfinished) or 'none'}")
        if self.unfinished:
            out(f"  {' '.join(self.unfinished)}: rows without the checks entry of their last try, left out of every "
                f"bar")
        fired, judged = self.stop_rules(out)
        results = {}
        for f in self.fractions:
            g1 = {s: self.g1(s, f) for s in SELECTORS if s != "bias_only"}
            g2 = {s: self.bar("M2", s, f) for s in ("token", "tile")}
            g3 = self.bar("M3", "tile", f)
            g4 = self.g4(f)
            results[f] = dict(g1=g1, g2=g2, g3=g3, g4=g4)
            out(f"K = N/{f.split('/')[1]}:")
            for s, (holds, worst) in g1.items():
                where = f" (lowest {worst[0]:.3f} at {' '.join(worst[1])})" if worst else ""
                out(f"  G1 {s}: {_word(holds)}{where}")
            for s, (holds, shares) in g2.items():
                out(f"  G2 {s}: {_word(holds)} {_shares(shares)}")
            out(f"  G3 tile: {_word(g3[0])} {_shares(g3[1])}; token: not measured (M3 has no token arm)")
            judged3 = {c for c, _ in g3[1]}
            unjudged = [c for c in self.m3_complexes if c in self.complexes and c not in judged3]
            if unjudged:
                out(f"    G3 not judged at {' '.join(unjudged)}")
            for key, d in g4[1].items():
                out(f"    G4 {' pass '.join(key)}: bypass misses {d['missed_share']:.2f} of the cases; tile update "
                    f"median over them {d['median']:.4f}, {d['over']} of {d['missed']} above {G4_UPDATE}")
            out(f"  G4: {_word(g4[0])}")
        outcome = self.outcome(fired, results)
        open_ = [f"{word} {' '.join(names)}" for word, names in (("missing", self.missing),
                                                                  ("unfinished", self.unfinished)) if names]
        open_ += [] if judged else ["S1 and S2 not judged"]
        provisional = f" (provisional: {'; '.join(open_)})" if open_ else ""
        out(f"outcome: {outcome}{provisional}")
        return 3 if fired else (4 if self.unfinished or not judged else 0)

    def outcome(self, fired, results):
        if fired:
            return f"D1, a stop: {' '.join(fired)} fired"
        if not self.fractions:
            return "not judged: no finished complex"

        def g13(selector, f):
            r = results[f]
            return bool(r["g1"][selector][0]) and bool(r["g2"][selector][0]) and (
                selector != "tile" or bool(r["g3"][0]))

        for f in self.fractions:
            if g13("tile", f) and results[f]["g4"][0]:
                return f"D3, a build gate at K = N/{f.split('/')[1]}"
        for f in self.fractions:
            if g13("tile", f):
                return f"D2, level 3 first: the tile selector passes G1 to G3 at K = N/{f.split('/')[1]}, G4 fails"
        for f in self.fractions:
            if g13("token", f):
                return (f"D4, a redesign: the token selector passes G1 and G2 at K = N/{f.split('/')[1]} (G3 not "
                        f"measured for it), the tile selector passes at no K")
        causes = []
        for f in self.fractions:
            g1 = results[f]["g1"]
            if g1["row_oracle"][0] is False:
                cause = "the row oracle fails G1: not sparse enough"
            elif g1["shared_oracle"][0] is False:
                cause = "the shared oracle fails G1 and the row oracle passes: the rows differ"
            elif g1["token"][0] is False or g1["tile"][0] is False:
                cause = "only the bias selectors fail G1: the bias misses a shared key set"
            else:
                cause = "G1 holds, the error bars fail"
            causes.append(f"N/{f.split('/')[1]}: {cause}")
        return "D1, a stop: " + "; ".join(causes)


def _word(holds):
    return {True: "holds", False: "fails", None: "not judged"}[holds]


def _shares(shares):
    return ", ".join(f"{c} pass {p} {s:.2f}" for (c, p), s in sorted(shares.items()))


def verdict(folder, *, short=SHORT, complexes=COMPLEXES, m3_complexes=M3_COMPLEXES, out=print):
    """Print S1 to S3, G1 to G4 at each ``K`` and the outcome. Returns 0, 3 when a stop rule fires, 4 when no stop
    rule fires and a complex is unfinished or S1 and S2 are not judged, as when a complex of ``short`` is missing
    (``Verdict.run``, ``benchmarks/run/triattn_sparsity.py:1321-1360``), or 1 without rows."""
    v = Verdict(folder, short=short, complexes=complexes, m3_complexes=m3_complexes)
    if not v.complexes and not v.unfinished:
        out(f"no rows in {folder}")
        return 1
    return v.run(out)


# ------------------------------------------------------------------ the gain at 8192 tokens

GAIN_TOKENS, GAIN_BASE = 8192, 1024
PROJECTION_MS = 85.0  # each node's projections, a bytes estimate (the gate's "The gain at 8192 tokens")
OPERAND_SHARE_MS = 85.0  # the ending sweep's operand shares, a bytes estimate
SELECTION_MS = 20.0  # sigma, the selection of each node
E_VALUES = (1.0, 0.75, 0.5)


def gain_table(figures=FIGURES):
    """The gate's table: how many times as fast as today's layer the sparse layer runs at 8192 tokens, for each ``K``
    and ``e``, in (b) recompute mode with the diffusion offload and (a) the whole-run offload, and the skip.

    The layer trace (``offload_trace_layer_h100.csv``) gives the layers, the sweeps' kernel and copy times and the
    other passes of (a). The 1024-token operation times (``trunk_operation_times_h100.csv``) give the transition and
    the single track, scaled by token pairs, and the single transition by tokens."""
    with (Path(figures) / "offload_trace_layer_h100.csv").open(newline="") as handle:
        trace = {(r["configuration"], r["pass_id"]): r for r in csv.DictReader(handle)}
    with (Path(figures) / "trunk_operation_times_h100.csv").open(newline="") as handle:
        ops = {r["operation"]: float(r["value"]) for r in csv.DictReader(handle)
               if (r["gpu"], r["n"], r["dtype"], r["band_rows"], r["trimul_band_rows"]) == (
                   "H100 PCIe", str(GAIN_BASE), "bf16", "128", "")}
    whole, diffusion = "S-recompute-offload-pair-trunk-diffusion-confidence", "S-recompute-offload-pair-diffusion"

    def t(config, pass_id, column="time_ms_median"):
        return float(trace[(config, pass_id)][column])

    pairs, tokens = (GAIN_TOKENS / GAIN_BASE) ** 2, GAIN_TOKENS / GAIN_BASE
    transition = ops["pair transition"] * pairs
    single = (ops["single logits"] + ops["single attn"]) * pairs + ops["single transition"] * tokens
    kernels = (t(whole, "U_a1", "kernel_ms_median"), t(whole, "U_a2", "kernel_ms_median"))
    copies = (t(whole, "U_a1", "copy_ms_median"), t(whole, "U_a2", "copy_ms_median"))
    flash = (kernels[0] - PROJECTION_MS, kernels[1] - PROJECTION_MS - transition - single - OPERAND_SHARE_MS)
    big_f = sum(flash)
    layer_b = t(diffusion, "layer")
    layer_a = t(whole, "layer")
    rest_a = t(whole, "R") + t(whole, "U_in") + t(whole, "U_out")
    table = {}
    for f in ("1/16", "1/8", "1/4"):
        share = 1 / int(f.split("/")[1])
        for e in E_VALUES:
            table[(f, "b", e)] = layer_b / (layer_b - big_f + big_f * share / e + 2 * SELECTION_MS)
            sweeps = sum(max(c, k - fl + fl * share / e + SELECTION_MS) for c, k, fl in zip(copies, kernels, flash))
            table[(f, "a", e)] = layer_a / (rest_a + sweeps)
    table[("skip", "b", 1.0)] = layer_b / (layer_b - big_f - 2 * PROJECTION_MS)
    table[("skip", "a", 1.0)] = layer_a / (rest_a + max(copies[1], transition + single + OPERAND_SHARE_MS))
    return dict(table=table, F=big_f, flash=flash, transition=transition, single=single, layer_a=layer_a,
                layer_b=layer_b, rest_a=rest_a, copies=copies)


def print_gain(figures=FIGURES, out=print):
    g = gain_table(figures)
    out(f"F = {g['F']:.0f} ms ({g['flash'][0]:.1f} + {g['flash'][1]:.1f}), transition {g['transition']:.1f} ms, "
        f"single track {g['single']:.1f} ms, layer (b) {g['layer_b']:.1f} ms, layer (a) {g['layer_a']:.1f} ms with "
        f"{g['rest_a']:.1f} ms outside the sweeps and copies of {g['copies'][0]:.1f} and {g['copies'][1]:.1f} ms")
    out("| `K` | (b), e = 1 | (b), e = 0.75 | (b), e = 0.5 | (a), e = 1 | (a), e = 0.75 | (a), e = 0.5 |")
    out("| --- | --- | --- | --- | --- | --- | --- |")
    for f in ("1/16", "1/8", "1/4"):
        cells = [g["table"][(f, side, e)] for side in ("b", "a") for e in E_VALUES]
        out(f"| `N/{f.split('/')[1]}` | " + " | ".join(f"{c:.2f}" for c in cells) + " |")
    out(f"| skip both nodes | {g['table'][('skip', 'b', 1.0)]:.2f} | | | {g['table'][('skip', 'a', 1.0)]:.2f} | | |")


# ------------------------------------------------------------------ command line

_NAME = re.compile(r"[0-9A-Za-z]+(_core)?")   # a long-input core takes the suffix, such as 7N5D_core


def _measures(text):
    items = text.split(",")
    if not items or any(m not in MEASURES for m in items) or len(set(items)) != len(items):
        raise argparse.ArgumentTypeError(f"measures are a comma list of {', '.join(MEASURES)}, got {text!r}")
    return tuple(m for m in MEASURES if m in items)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    sub = parser.add_subparsers(dest="command", required=True)
    probe = sub.add_parser("probe", help="the trunk probe: M1 to M3 and the S3 checks")
    probe.add_argument("--weights", default=os.environ.get("STREAMFOLD_AF3_WEIGHTS"),
                       help="the official af3.bin.zst (default: $STREAMFOLD_AF3_WEIGHTS)")
    probe.add_argument("--complex", nargs=3, action="append", metavar=("NAME", "BATCH", "MEASURES"),
                       help="a complex, its featurised seed-1 batch and its measures, such as M1,M2,M3")
    probe.add_argument("--out-dir", required=True, help="the run folder; rows are appended")
    probe.add_argument("--checks", action="store_true", help="J1's checks: two unprobed trunks, references twice")
    probe.add_argument("--chunk-mib", type=float, default=CHUNK_MIB,
                       help=f"the float32 logits of a chunk of sampled rows in MiB (default {CHUNK_MIB})")
    probe.add_argument("--fold-records", default=str(FOLD_RECORDS), help="the fold records of the token check")
    probe.add_argument("--job", help="the job of the file names (default: $SLURM_JOB_ID)")
    probe.add_argument("--dry", action="store_true", help="CPU, 20 tokens, random weights")
    judge = sub.add_parser("verdict", help="S1 to S3, G1 to G4 and the outcome from a run folder")
    judge.add_argument("folder")
    judge.add_argument("--short", default=",".join(SHORT), help="the short complexes of S1 and S2")
    judge.add_argument("--complexes", default=",".join(COMPLEXES), help="the complexes that the outcome expects")
    judge.add_argument("--m3-complexes", default=",".join(M3_COMPLEXES), help="the complexes with M3")
    gain = sub.add_parser("gain", help="the gain table at 8192 tokens")
    gain.add_argument("--figures", default=str(FIGURES), help="the folder of the two data files")
    sub.add_parser("versions", help="the versions and settings lines of the job record")
    args = parser.parse_args(argv)
    if args.command == "probe":
        if args.dry and args.complex:
            parser.error("--dry takes no --complex")
        if not args.dry and not args.complex:
            parser.error("give --complex NAME BATCH MEASURES, or --dry")
        if not args.dry and not args.weights:
            parser.error("give --weights or set STREAMFOLD_AF3_WEIGHTS")
        if args.chunk_mib <= 0:
            parser.error("--chunk-mib must be positive")
        parsed = []
        for name, batch, measures in args.complex or []:
            if not _NAME.fullmatch(name):
                parser.error(f"--complex: {name!r} is not a complex name")
            try:
                parsed.append((name, batch, _measures(measures)))
            except argparse.ArgumentTypeError as exc:
                parser.error(f"--complex {name}: {exc}")
        if len({n for n, _, _ in parsed}) != len(parsed):
            parser.error("--complex names a complex twice")
        args.complex = parsed
    return args


def main(argv=None):
    args = parse_args(argv)
    if args.command == "probe":
        return run_probe(args)
    if args.command == "verdict":
        return verdict(args.folder, short=args.short.split(","), complexes=args.complexes.split(","),
                       m3_complexes=args.m3_complexes.split(","))
    if args.command == "gain":
        print_gain(args.figures)
        return 0
    cuda = torch.version.cuda or ""
    print(f"python {sys.version.split()[0]} torch {torch.__version__} triton {_version('triton')} cuda {cuda}")
    print(f"settings passes {TRUNK_PASSES} probed {','.join(map(str, PROBED_PASSES))} rows {ROWS} "
          f"k {','.join(K_FRACTIONS)} tile {TILE} m3_layers {','.join(map(str, M3_LAYERS))} "
          f"dropped_bias {DROPPED_BIAS:g} precision official policy {FastPolicy()!r}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
