"""Capture one real trunk cell in memory. Only scalar provenance leaves the process."""
from __future__ import annotations

import dataclasses
import hashlib
import os
import re
import time
from dataclasses import dataclass
from pathlib import Path

import torch

from src.models.af3 import OfficialAF3Config, ParamScope, PrecisionPolicy, load_official_params
from src.models.af3.model import Model
from src.models.af3.weights import OfficialParams
from src.runtime.policy import FastPolicy
from src.stacks import gpu

ROOT = Path(__file__).resolve().parents[2]
REAL_SUMS = ROOT / "benchmarks/cluster/inputs_fuse.sha256"
CAPTURE_PASS, CAPTURE_LAYER = 3, 36
CAPTURE_NODE, CAPTURE_SCOPE = "starting", "pair_attention1"
BAND_ROWS, REAL_MEMORY_GIB = 128, 70.0


@dataclass(frozen=True)
class RealTarget:
    batch: Path
    tokens: int
    bucket: int
    sha256: str = ""


REAL_BATCHES = {
    "L1": "/mnt/fuse4_data/tae/run/accuracy_long_20260924/features/L1/7uxt-assembly1_seed-1_batch.pkl.zst",
    "9RVY": "/mnt/fuse4_data/tae/bench_v2/tier1_inputs_20261002/complexes/9rvy/9rvy_seed-1_batch.pkl.zst",
    "9GK2": "/mnt/fuse4_data/tae/long_input/run_whole/features/9GK2/9gk2_seed-1_batch.pkl.zst",
}
# L1's pin is from benchmarks/cluster/inputs_fuse.sha256 at 240dc2cac.
# Other targets require an independent pin, never a hash generated from this invocation's input.
REAL_TARGETS = {
    "L1": RealTarget(Path(REAL_BATCHES["L1"]), 1872, 2048,
                     "423f7c3edb94ca74d897fe20e18a146e14debbf6daaeefc583f859cb30bb814b"),
    "9RVY": RealTarget(Path(REAL_BATCHES["9RVY"]), 3708, 4096),
    "9GK2": RealTarget(Path(REAL_BATCHES["9GK2"]), 7776, 7808),
}
REAL_TOKENS = {name: target.tokens for name, target in REAL_TARGETS.items()}


class CaptureError(RuntimeError):
    """Missing provenance, unsupported dimensions or invalid captured values."""


class CaptureStop(BaseException):
    """Unwind the trunk before diffusion and release all uncaptured model state."""

    def __init__(self, capture):
        self.capture = capture
        super().__init__("real triangle-attention capture complete")


@dataclass
class RealCapture:
    act: torch.Tensor
    pair_mask: torch.Tensor
    scope: ParamScope
    channels: int
    target: str
    batch: str
    tokens: int
    bucket: int
    run_bucket: int
    seed: int
    pass_index: int
    layer: int
    masked_tokens: int
    fold_s: float
    peak_allocated_gib: str
    peak_reserved_gib: str
    batch_sha256: str = ""
    node: str = CAPTURE_NODE
    natural: bool = False

    @property
    def operation_n(self):
        return self.tokens if self.natural else self.run_bucket

    @property
    def capture_scope(self):
        return "pair_attention1" if self.node == "starting" else "pair_attention2"

    def operation_inputs(self):
        """Remove only verified trailing padding, never mutate the prepared batch."""
        _check_capture(self, float("inf"))
        n = self.operation_n
        return self.scope, self.act[:n, :n].contiguous(), self.pair_mask[:n, :n].contiguous()

    def record(self):
        return dict(target=self.target, batch=self.batch, batch_sha256=self.batch_sha256,
                    tokens=self.tokens, bucket=self.bucket, run_bucket=self.run_bucket, seed=self.seed,
                    capture_pass=self.pass_index, capture_layer=self.layer, capture_scope=self.capture_scope,
                    capture_node=self.node, real_tokens=self.tokens, feature_bucket=self.bucket,
                    capture_bucket=self.run_bucket, operation_n=self.operation_n,
                    masked_tokens=self.masked_tokens, channels=self.channels, fold_s=f"{self.fold_s:.1f}",
                    peak_allocated_gib=self.peak_allocated_gib, peak_reserved_gib=self.peak_reserved_gib)


def clone_scope(scope):
    """Keep only this layer's attention weights, with no views into the full model."""
    tree = {}
    for path, leaves in scope.params.tree.items():
        if path == scope.scope or path.startswith(scope.scope + "/"):
            sub = path[len(scope.scope):].lstrip("/")
            tree[path] = {name: scope.get(sub, name).detach().clone() for name in leaves}
    if not tree:
        raise CaptureError("the capture scope holds no attention weights")
    return ParamScope(OfficialParams(tree), scope.scope)


class CaptureProbe:
    def __init__(self, target, passes=CAPTURE_PASS, layer=CAPTURE_LAYER, node=CAPTURE_NODE):
        if node not in ("starting", "ending"):
            raise CaptureError("unsupported capture node")
        self.target, self.passes, self.layer, self.node = target, passes, layer, node

    def probes(self, pass_index):
        return pass_index == self.passes

    def block_start(self, pass_index, layer, pair):
        pass

    def attention(self, pass_index, layer, w_att, act, *, transpose, node, params, scope, pair_mask, seq_mask,
                  policy, conventions):
        if (pass_index, layer, node) != (self.passes, self.layer, self.node):
            gpu.triangle_attention(w_att, act, pair_mask, transpose=transpose, policy=policy, conventions=conventions)
            return
        if transpose != (node == "ending"):
            raise CaptureError("capture node differs from attention orientation")
        valid = seq_mask.to(torch.bool)
        count, n = int(valid.sum()), act.shape[0]
        if valid.shape != (n,) or not torch.equal(valid, torch.arange(n, device=valid.device) < count):
            raise CaptureError("real capture requires a prefix sequence mask")
        capture = RealCapture(
            act=act.detach().clone(), pair_mask=pair_mask.detach().clone(),
            scope=clone_scope(ParamScope(params, scope, layer=layer).child(
                "pair_attention1" if node == "starting" else "pair_attention2")),
            channels=act.shape[-1], target=self.target, batch="", tokens=0, bucket=0, run_bucket=n, seed=0,
            pass_index=pass_index, layer=layer, masked_tokens=n - count, fold_s=0.0,
            peak_allocated_gib="", peak_reserved_gib="", node=node)
        raise CaptureStop(capture)


def _fold(batch, info, weights, device, probe, passes, layer):
    from benchmarks.run.triattn_sparsity import ProbeStack

    params = load_official_params(weights).to(device=device)
    model = Model(params, OfficialAF3Config(), PrecisionPolicy("official"), fast_policy=FastPolicy())
    production = model.trunk_ops
    model.trunk_ops = dataclasses.replace(production, pairformer_stack=ProbeStack(model.fast_policy, probe))
    generator = torch.Generator(device=torch.device(device)).manual_seed(info["seed"])
    try:
        model.run_trunk(batch, num_recycles=passes - 1, generator=generator)
    except CaptureStop as stop:
        return stop.capture
    finally:
        model.trunk_ops = production
    raise CaptureError(f"no capture at pass {passes} layer {layer}")


def batch_digest(wanted):
    """Verify an independently supplied pin before loading the batch payload."""
    pins = [wanted.sha256] if wanted.sha256 else []
    if os.environ.get("TRIATTN_REAL_SHA256"):
        pins.append(os.environ["TRIATTN_REAL_SHA256"])
    manifest = Path(os.environ.get("TRIATTN_REAL_SUMS", str(REAL_SUMS)))
    if manifest.is_file():
        for line in manifest.read_text().splitlines():
            fields = line.split(maxsplit=1)
            if len(fields) != 2:
                continue
            entry = Path(fields[1].removeprefix("*"))
            if not entry.is_absolute():
                entry = manifest.parent / entry
            if os.path.abspath(entry) == os.path.abspath(wanted.batch):
                pins.append(fields[0])
    if not pins or any(not re.fullmatch(r"[0-9a-fA-F]{64}", pin) for pin in pins):
        raise CaptureError("no valid pinned batch SHA-256: supply TRIATTN_REAL_SHA256 or TRIATTN_REAL_SUMS")
    if len({pin.lower() for pin in pins}) != 1:
        raise CaptureError("conflicting pinned batch SHA-256 values")
    with wanted.batch.open("rb") as stream:
        actual = hashlib.file_digest(stream, "sha256").hexdigest()
    if actual != pins[0].lower():
        raise CaptureError(f"batch SHA-256 mismatch for {wanted.batch}")
    return actual


@torch.no_grad()
def capture_real(target, device="cuda", *, weights=None, passes=CAPTURE_PASS, layer=CAPTURE_LAYER,
                 memory_gib=REAL_MEMORY_GIB, node=CAPTURE_NODE, natural=False):
    from benchmarks.run.triattn_sparsity import fold_record_tokens, load_complex

    if target not in REAL_TARGETS:
        raise CaptureError(f"unknown real target {target!r}")
    if passes < 1 or not 0 <= layer < 48:
        raise CaptureError("capture requires positive passes and layer in [0, 48)")
    wanted = REAL_TARGETS[target]
    if not wanted.batch.is_file():
        raise CaptureError(f"no batch {wanted.batch}")
    digest = batch_digest(wanted)
    weights = weights or os.environ.get("STREAMFOLD_AF3_WEIGHTS", "")
    if not weights or not Path(weights).is_file():
        raise CaptureError("set STREAMFOLD_AF3_WEIGHTS to the AlphaFold 3 checkpoint")
    started = time.perf_counter()
    cuda = torch.device(device).type == "cuda"
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    precision = torch.get_float32_matmul_precision()
    tf32, cudnn_tf32 = torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32
    try:
        torch.set_float32_matmul_precision("high")
        batch, info = load_complex(wanted.batch, device)
        if batch_digest(wanted) != digest:
            raise CaptureError("batch changed while loading")
        if fold_record_tokens(target, long_input=REAL_TOKENS) != {wanted.tokens}:
            raise CaptureError("target token record differs from the pinned token count")
        if (info["tokens"], info["run_bucket"], info["seed"]) != (wanted.tokens, wanted.bucket, 1):
            raise CaptureError("batch tokens, run bucket or seed differ from the pinned target")
        if info["bucket"] < wanted.tokens or info["bucket"] > wanted.bucket:
            raise CaptureError("batch bucket differs from the pinned dimensions")
        capture = _fold(batch, info, weights, device, CaptureProbe(target, passes, layer, node), passes, layer)
        del batch
    finally:
        torch.backends.cuda.matmul.allow_tf32 = tf32
        torch.backends.cudnn.allow_tf32 = cudnn_tf32
        torch.set_float32_matmul_precision(precision)
    if cuda:
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()
    capture.node, capture.natural = node, natural
    capture.batch, capture.batch_sha256 = str(wanted.batch), digest
    capture.tokens, capture.bucket, capture.run_bucket = info["tokens"], info["bucket"], info["run_bucket"]
    capture.seed, capture.fold_s = info["seed"], time.perf_counter() - started
    capture.peak_allocated_gib, capture.peak_reserved_gib = _peaks(capture.act.device)
    _check_capture(capture, memory_gib)
    print("== capture " + " ".join(f"{key}={value}" for key, value in capture.record().items()), flush=True)
    return capture


def _peaks(device):
    if torch.device(device).type != "cuda":
        return "", ""
    return (f"{torch.cuda.max_memory_allocated(device) / 2**30:.3f}",
            f"{torch.cuda.max_memory_reserved(device) / 2**30:.3f}")


def _check_capture(capture, memory_gib):
    n = capture.run_bucket
    if (capture.act.shape != (n, n, 128) or capture.channels != 128 or capture.pair_mask.shape != (n, n)
            or capture.masked_tokens != n - capture.tokens or capture.act.dtype != torch.bfloat16):
        raise CaptureError("captured grid, mask, channels or padding differ from the pinned dimensions")
    for tensor in (capture.act, capture.pair_mask):
        for start in range(0, n, BAND_ROWS):
            if not bool(torch.isfinite(tensor[start:start + BAND_ROWS]).all()):
                raise CaptureError("capture contains a nonfinite grid or mask")
    valid = torch.arange(n, device=capture.pair_mask.device) < capture.tokens
    for start in range(0, n, BAND_ROWS):
        expected = valid[start:start + BAND_ROWS, None] & valid[None, :]
        actual = capture.pair_mask[start:start + BAND_ROWS]
        if capture.natural:
            valid_mask = (actual == 0) | ((actual == 1) & expected)
            matches = bool(valid_mask.all())
        else:
            matches = torch.equal(actual, expected.to(actual.dtype))
        if not matches:
            raise CaptureError("captured pair mask differs from the pinned prefix mask")
    for leaves in capture.scope.params.tree.values():
        if any(not bool(torch.isfinite(tensor).all()) for tensor in leaves.values()):
            raise CaptureError("capture contains nonfinite layer weights")
    if capture.act.is_cuda and torch.cuda.max_memory_allocated(capture.act.device) / 2**30 > memory_gib:
        raise CaptureError(f"capture allocated peak exceeds {memory_gib:g} GiB")
